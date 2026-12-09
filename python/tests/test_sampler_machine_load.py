"""resource-sampler and a busy machine: a noisy or unverifiable machine is NOTM (never PASS), --allow-busy gives WARN,
a crash stays FAIL. Load is simulated with fakes (deterministic) plus one short real CPU-burn test."""
from __future__ import annotations

import math
import os
import subprocess
import re
import sys
import time
from pathlib import Path

import psutil
import pytest

from conftest import ABSENT, CLEAN_STATE, PRESENT, FakeVm, read_envelope
from render_qa import gates, machine, pdh_gpu, resource_sampler, summary

_REAL_PRESENCE = machine.gpu_presence      # the autouse fixture below replaces the module attribute

# the child writes a marker file (so a test can tell whether the command was started), prints two frame events
CHILD = ("import sys, time\n"
         "open(sys.argv[1], 'w').write('ran')\n"
         "print('Saved: a', flush=True)\n"
         "time.sleep(0.7)\n"
         "print('Saved: b', flush=True)\n"
         "time.sleep(0.2)\n"
         "sys.exit(int(sys.argv[2]) if len(sys.argv) > 2 else 0)\n")


@pytest.fixture(autouse=True)
def _coverage_is_not_under_test(request, monkeypatch):
    """The 0.9 watch-coverage rule depends on thread scheduling. Tests that check something else run with a loose
    coverage floor, so a starved CI box cannot flip them; tests marked strict_coverage keep the real value."""
    if request.node.get_closest_marker("strict_coverage") is None:
        monkeypatch.setattr(machine, "LOAD_MIN_COVERAGE", 0.3)


@pytest.fixture(autouse=True)
def _presence_unknown_by_default(monkeypatch):
    """Never let a test depend on the GPU of the machine it runs on: presence is 'cannot tell' unless a test says."""
    monkeypatch.setattr(machine, "gpu_presence", lambda: {"present": None, "evidence": ["test"]})


def _run(tmp_path, *flags, exit_code=0):
    out = tmp_path / "m"
    marker = tmp_path / "marker.txt"
    argv = ["-d", str(out), "--interval", "0.1", "--frame-regex", "Saved: ", *flags, "--",
            sys.executable, "-c", CHILD, str(marker), str(exit_code)]
    rc = resource_sampler.main(argv)
    z = read_envelope(out / "measurement.json")
    doc = gates.read(out / "gate-result.json")          # gates.validate runs inside: strict gate-result/1
    return rc, z, doc, marker, out


def _gate(doc, gid):
    return next(g for g in doc["gates"] if g["id"] == gid)


class StubGpuReader:
    def __init__(self, interval_ms):
        self.last, self.error = (300.0, 0.0), None

    def start(self):
        pass

    def stop(self):
        pass


class FakePdh:
    """Scripted PDH: every collect() is one external process with `ext_pct` engine use on one adapter."""

    def __init__(self, ext_pct=0.0, raises=False):
        self.ext_pct, self.raises = ext_pct, raises

    def collect(self):
        if self.raises:
            raise pdh_gpu.PdhError("scripted failure")
        return {"memory": {(999999, "0x1_0x2"): (200 * 2**20, 0.0)}, "engine": {(999999, "0x1_0x2"): self.ext_pct}}

    def close(self):
        pass


@pytest.fixture
def gpu_watch(monkeypatch):
    """GPU watched (no --no-gpu) without a real nvidia-smi / PDH: the stub reader and a scripted PDH."""
    box = type("Box", (), {})()
    box.pdh = FakePdh()
    box.init_error = None

    def factory():
        if box.init_error:
            raise OSError(box.init_error)
        return box.pdh
    monkeypatch.setattr(resource_sampler, "GpuReader", StubGpuReader)
    monkeypatch.setattr(pdh_gpu, "PdhGpu", factory)
    monkeypatch.setattr(pdh_gpu, "adapter_names", lambda: {})
    return box


# ---------------------------------------------------------------- the clean path

def test_clean_machine_is_pass_with_a_valid_gate_result(tmp_path, quiet_machine):
    rc, z, doc, marker, out = _run(tmp_path, "--no-gpu")
    assert rc == 0 and z["result"] == "PASS" and marker.exists()
    assert gates.overall(doc) == "PASS" and gates.exit_code(doc) == 0
    rs01, rs02 = _gate(doc, "RS01"), _gate(doc, "RS02")
    assert (rs01["status"], rs02["status"]) == ("PASS", "PASS")
    load = rs01["detail"]["machine_load"]
    assert load["label"] == "clean" and load["allow_busy"] is False and load["reasons"] == []
    assert z["data"]["machine_load"] == load                      # same record in both files
    assert set(doc) == {"schema", "tool", "tool_version", "inputs", "gates"}   # closed keys: nothing on top level
    assert {"samples.csv", "log.txt"} <= set(doc["inputs"])
    header = (out / "samples.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("t_s,ws_mb,private_mb,processes")
    assert {"cpu_external_pct", "ext_gpu_engine_pct", "ram_used_pct", "ram_external_mb"} <= set(header.split(","))
    assert z["machine"]["idle"] is True and z["machine"]["load_label"] == "clean"


def test_before_check_is_a_window_and_follows_no_gpu(tmp_path, quiet_machine):
    _run(tmp_path, "--no-gpu")
    # --no-gpu does not stop the machine's GPU check: only the sampling of the measured tree
    assert quiet_machine.calls[0] == {"interval": machine.PRE_INTERVAL_S, "samples": machine.PRE_SAMPLES,
                                      "read_gpu": True}
    assert machine.PRE_SAMPLES >= 2


# ---------------------------------------------------------------- busy or unknown before the run

BUSY_BEFORE = [
    ["CPU 55% (>20)"],
    ["GPU 41% (>20)"],
    ["RAM 95% used (>90)"],
    ["2 render process(es) running"],
    ["application/game is loading the machine: x.exe 9.0%"],
]


@pytest.mark.parametrize("blockers", BUSY_BEFORE)
def test_busy_before_is_notm_and_the_command_is_not_started(tmp_path, quiet_machine, blockers):
    quiet_machine.state = dict(CLEAN_STATE, idle=False, load_label="noisy", blockers=blockers)
    rc, z, doc, marker, out = _run(tmp_path, "--no-gpu")
    assert rc == 1 and z["result"] == "NOTM"
    assert not marker.exists(), "the command must not run on a busy machine"
    assert not (out / "samples.csv").exists() and not (out / "log.txt").exists()
    assert _gate(doc, "RS01")["status"] == "NOTM" and _gate(doc, "RS02")["status"] == "SKIP"
    assert gates.overall(doc) == "NOTM" and gates.exit_code(doc) == 1
    load = z["data"]["machine_load"]
    assert load["label"] == "noisy" and any(blockers[0] in r for r in load["reasons"])
    assert z["data"]["command_run"] is False and "NOT MEASURED" in z["summary"]


def test_unknown_gpu_before_is_notm_not_zero(tmp_path, quiet_machine):
    quiet_machine.state = dict(CLEAN_STATE, idle=False, load_label="unknown", gpu_readable=False,
                               gpu_utilization_peak_pct=None, unknown=["GPU telemetry unreadable (nvidia-smi gone)"])
    rc, z, doc, marker, _ = _run(tmp_path)
    assert rc == 1 and z["result"] == "NOTM" and not marker.exists()
    load = z["data"]["machine_load"]
    assert load["label"] == "unknown" and "unreadable" in load["telemetry_gaps"][0]


def test_machine_check_that_raises_is_unknown_not_clean(tmp_path, quiet_machine, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("psutil exploded")
    monkeypatch.setattr(machine, "machine_state", boom)
    rc, z, doc, marker, _ = _run(tmp_path, "--no-gpu")
    assert rc == 1 and z["result"] == "NOTM" and not marker.exists()
    assert z["data"]["machine_load"]["label"] == "unknown"


# ---------------------------------------------------------------- --no-machine

def test_no_machine_is_notm_without_allow_busy(tmp_path, quiet_machine):
    rc, z, doc, marker, _ = _run(tmp_path, "--no-gpu", "--no-machine")
    assert rc == 1 and z["result"] == "NOTM" and not marker.exists()
    assert z["data"]["machine_load"]["label"] == "unknown"
    assert quiet_machine.calls == [], "--no-machine must not read the machine"


def test_no_machine_with_allow_busy_is_warn_never_pass(tmp_path, quiet_machine):
    rc, z, doc, marker, _ = _run(tmp_path, "--no-gpu", "--no-machine", "--allow-busy")
    assert rc == 0 and z["result"] == "WARN" and marker.exists()
    assert _gate(doc, "RS01")["status"] == "WARN" and gates.overall(doc) == "WARN"
    load = z["data"]["machine_load"]
    assert load["label"] == "unknown" and load["allow_busy"] is True
    assert "[machine load unknown" in z["summary"]


# ---------------------------------------------------------------- --allow-busy

def test_allow_busy_runs_and_marks_noisy_as_warn(tmp_path, quiet_machine):
    quiet_machine.state = dict(CLEAN_STATE, idle=False, load_label="noisy", blockers=["CPU 70% (>20)"])
    rc, z, doc, marker, out = _run(tmp_path, "--no-gpu", "--allow-busy")
    assert marker.exists() and (out / "samples.csv").exists()
    assert rc == 0 and z["result"] == "WARN"                        # the gate-result convention: WARN is exit 0
    assert (_gate(doc, "RS01")["status"], _gate(doc, "RS02")["status"]) == ("WARN", "PASS")
    load = z["data"]["machine_load"]
    assert load["label"] == "noisy" and load["allow_busy"] is True
    assert z["machine"]["idle"] is False and z["machine"]["idle_before"] is False
    assert "--allow-busy" in z["summary"]


def test_allow_busy_on_a_clean_machine_is_still_pass(tmp_path, quiet_machine):
    rc, z, doc, marker, _ = _run(tmp_path, "--no-gpu", "--allow-busy")
    assert rc == 0 and z["result"] == "PASS" and z["data"]["machine_load"]["label"] == "clean"


# ---------------------------------------------------------------- busy during the run (clean before)

def test_busy_during_the_run_is_notm_even_after_a_clean_check(tmp_path, quiet_machine):
    quiet_machine.cpu = lambda: 70.0            # other processes take the CPU once the command runs
    rc, z, doc, marker, out = _run(tmp_path, "--no-gpu")
    assert marker.exists(), "the before-check was clean, so the command ran"
    assert rc == 1 and z["result"] == "NOTM"
    assert (_gate(doc, "RS01")["status"], _gate(doc, "RS02")["status"]) == ("NOTM", "PASS")
    load = z["data"]["machine_load"]
    assert load["label"] == "noisy" and any(r.startswith("during: external CPU") for r in load["reasons"])
    assert z["machine"]["idle"] is False and z["machine"]["idle_before"] is True    # the envelope follows the run
    assert load["during"]["ext_cpu"]["mean"] > machine.LOAD_CPU_PCT
    csv_text = (out / "samples.csv").read_text(encoding="utf-8")
    assert csv_text.count("\n") >= 3 and "cpu_external_pct" in csv_text


def test_busy_during_with_allow_busy_is_warn(tmp_path, quiet_machine):
    quiet_machine.cpu = lambda: 70.0
    rc, z, doc, _, _ = _run(tmp_path, "--no-gpu", "--allow-busy")
    assert rc == 0 and z["result"] == "WARN" and _gate(doc, "RS01")["status"] == "WARN"


def test_one_short_spike_during_the_run_does_not_make_it_noisy(tmp_path, quiet_machine):
    calls = {"n": 0}

    def cpu():
        calls["n"] += 1
        return 45.0 if calls["n"] == 3 else 1.0
    quiet_machine.cpu = cpu
    rc, z, _, _, _ = _run(tmp_path, "--no-gpu")
    assert rc == 0 and z["result"] == "PASS", z["summary"]


def test_ram_pressure_during_the_run_is_noisy(tmp_path, quiet_machine):
    quiet_machine.vm = FakeVm(total_gb=32.0, available_gb=0.5, percent=98.0)
    rc, z, _, _, _ = _run(tmp_path, "--no-gpu")
    assert rc == 1 and z["result"] == "NOTM"
    assert any("RAM pressure" in r for r in z["data"]["machine_load"]["reasons"])


# ---------------------------------------------------------------- GPU of other processes, during the run

def test_external_gpu_load_during_the_run_is_noisy(tmp_path, quiet_machine, gpu_watch):
    gpu_watch.pdh = FakePdh(ext_pct=80.0)
    rc, z, doc, marker, out = _run(tmp_path)
    assert marker.exists() and rc == 1 and z["result"] == "NOTM"
    load = z["data"]["machine_load"]
    assert load["label"] == "noisy" and load["during"]["ext_gpu"]["mean"] == 80.0
    assert "ext_gpu_engine_pct" in (out / "samples.csv").read_text(encoding="utf-8").splitlines()[0]
    assert quiet_machine.calls[0]["read_gpu"] is True


def test_quiet_external_gpu_is_pass(tmp_path, quiet_machine, gpu_watch):
    gpu_watch.pdh = FakePdh(ext_pct=3.0)
    rc, z, _, _, _ = _run(tmp_path)
    assert rc == 0 and z["result"] == "PASS", z["summary"]
    assert z["data"]["machine_load"]["during"]["ext_gpu"]["observed_samples"] >= 2


def test_pdh_read_failure_is_unknown_never_zero(tmp_path, quiet_machine, gpu_watch):
    quiet_machine.presence = PRESENT
    gpu_watch.pdh = FakePdh(raises=True)
    rc, z, doc, _, out = _run(tmp_path)
    assert rc == 1 and z["result"] == "NOTM"
    load = z["data"]["machine_load"]
    assert load["label"] == "unknown" and load["during"]["ext_gpu"] is None
    assert any("could not be observed" in g and "PDH read failed" in g for g in load["telemetry_gaps"])
    first = (out / "samples.csv").read_text(encoding="utf-8").splitlines()
    idx = first[0].split(",").index("ext_gpu_engine_pct")
    assert all(line.split(",")[idx] == "" for line in first[1:]), "an unreadable GPU must be empty, not 0.0"


def test_pdh_unavailable_is_unknown_and_allow_busy_makes_it_warn(tmp_path, quiet_machine, gpu_watch):
    quiet_machine.presence = PRESENT
    gpu_watch.init_error = "no pdh.dll here"
    rc, z, _, _, _ = _run(tmp_path)
    assert rc == 1 and z["result"] == "NOTM" and z["data"]["machine_load"]["label"] == "unknown"
    again = tmp_path / "again"
    again.mkdir()
    rc2, z2, _, _, _ = _run(again, "--allow-busy")
    assert rc2 == 0 and z2["result"] == "WARN"


def test_no_gpu_on_a_machine_without_a_gpu_is_clean_with_evidence(tmp_path, quiet_machine):
    rc, z, _, _, _ = _run(tmp_path, "--no-gpu")
    load = z["data"]["machine_load"]
    assert rc == 0 and z["result"] == "PASS" and load["gpu_watched"] is False and load["gpu"] == "absent"
    assert load["during"]["gpu_presence"]["present"] is False and load["during"]["gpu_presence"]["evidence"]
    assert load["telemetry_gaps"] == [] and "GPU watch absent" in z["summary"]


def test_no_gpu_with_a_gpu_present_is_notm_not_pass(tmp_path, quiet_machine):
    quiet_machine.presence = PRESENT
    rc, z, doc, marker, _ = _run(tmp_path, "--no-gpu")
    load = z["data"]["machine_load"]
    assert marker.exists() and rc == 1 and z["result"] == "NOTM" and load["label"] == "unknown"
    assert load["gpu"] == "not watched" and any("--no-gpu" in g for g in load["telemetry_gaps"])
    assert "GPU watch not watched" in z["summary"]


def test_no_gpu_with_an_unverifiable_gpu_is_unknown_too(tmp_path, quiet_machine):
    quiet_machine.presence = {"present": None, "evidence": ["nvidia-smi exit 9"]}
    rc, z, _, _, _ = _run(tmp_path, "--no-gpu")
    assert rc == 1 and z["result"] == "NOTM"


def test_no_gpu_with_a_gpu_present_and_allow_busy_is_warn(tmp_path, quiet_machine):
    quiet_machine.presence = PRESENT
    rc, z, _, _, _ = _run(tmp_path, "--no-gpu", "--allow-busy")
    assert rc == 0 and z["result"] == "WARN"


def test_no_gpu_does_not_hide_a_busy_gpu_from_the_before_check(tmp_path, quiet_machine):
    """The auditor's scenario: GPU at 95%, low CPU, --no-gpu. The machine's GPU is still read, so it is NOTM."""
    quiet_machine.presence = PRESENT
    quiet_machine.state = dict(CLEAN_STATE, idle=False, load_label="noisy", blockers=["GPU 95% (>20)"],
                               gpu_utilization_peak_pct=95.0)
    rc, z, _, marker, _ = _run(tmp_path, "--no-gpu")
    assert rc == 1 and z["result"] == "NOTM" and not marker.exists()
    assert any("GPU 95%" in r for r in z["data"]["machine_load"]["reasons"])


# ---------------------------------------------------------------- a crash is FAIL, a dirty machine is not

def test_crash_on_a_busy_machine_is_fail(tmp_path, quiet_machine):
    quiet_machine.state = dict(CLEAN_STATE, idle=False, load_label="noisy", blockers=["CPU 70% (>20)"])
    rc, z, doc, marker, _ = _run(tmp_path, "--no-gpu", "--allow-busy", exit_code=3)
    assert marker.exists() and rc == 1 and z["result"] == "FAIL"
    assert (_gate(doc, "RS01")["status"], _gate(doc, "RS02")["status"]) == ("WARN", "FAIL")
    assert gates.overall(doc) == "FAIL"
    assert "[exit code 3]" in z["summary"]


def test_crash_on_a_clean_machine_is_fail(tmp_path, quiet_machine):
    rc, z, doc, _, _ = _run(tmp_path, "--no-gpu", exit_code=2)
    assert rc == 1 and z["result"] == "FAIL" and _gate(doc, "RS01")["status"] == "PASS"


def test_crash_while_busy_during_the_run_is_fail_not_notm(tmp_path, quiet_machine):
    quiet_machine.cpu = lambda: 80.0
    rc, z, doc, _, _ = _run(tmp_path, "--no-gpu", exit_code=5)
    assert z["result"] == "FAIL" and _gate(doc, "RS01")["status"] == "NOTM" and rc == 1


# ---------------------------------------------------------------- machine_state with scripted readings

def _fake_psutil(monkeypatch, cpus, vm=None):
    it = iter(cpus)
    monkeypatch.setattr(psutil, "cpu_percent", lambda *a, **k: next(it))
    monkeypatch.setattr(psutil, "virtual_memory", lambda: vm or FakeVm())


def _gpu_ok(util=0.0):
    return {"name": "GPU", "utilization_pct": util, "memory_mb": 300.0, "memory_total_mb": 8000.0}


def test_machine_state_uses_the_worst_reading_of_the_window(monkeypatch):
    _fake_psutil(monkeypatch, [5.0, 31.0])
    monkeypatch.setattr(machine, "_gpu_query", lambda: _gpu_ok(0.0))
    d = machine.machine_state(0.0, samples=2)
    assert d["cpu_pct"] == 31.0 and d["cpu_mean_pct"] == 18.0 and d["sample_count"] == 2
    assert any(b.startswith("CPU 31%") for b in d["blockers"]) and d["load_label"] == "noisy"


def test_machine_state_single_reading_rule_is_not_loosened(monkeypatch):
    _fake_psutil(monkeypatch, [21.0])
    monkeypatch.setattr(machine, "_gpu_query", lambda: _gpu_ok(0.0))
    assert any(b.startswith("CPU 21%") for b in machine.machine_state(0.0)["blockers"])


@pytest.mark.parametrize("util,blocked", [(21.0, True), (20.0, False), (5.0, False)])
def test_machine_state_gpu_limit(monkeypatch, util, blocked):
    _fake_psutil(monkeypatch, [1.0, 1.0])
    monkeypatch.setattr(machine, "_gpu_query", lambda: _gpu_ok(util))
    d = machine.machine_state(0.0, samples=2)
    assert any(b.startswith("GPU ") for b in d["blockers"]) is blocked
    assert d["gpu_readable"] is True and d["gpu_utilization_peak_pct"] == util


def test_unreadable_gpu_is_unknown_never_zero(monkeypatch):
    _fake_psutil(monkeypatch, [1.0, 1.0])
    monkeypatch.setattr(machine, "_gpu_query", lambda: {"error": "FileNotFoundError: nvidia-smi"})
    monkeypatch.setattr(machine, "_open_pdh", lambda: None)
    d = machine.machine_state(0.0, samples=2)
    assert d["gpu_readable"] is False and d["gpu_utilization_peak_pct"] is None
    assert d["idle"] is False and d["load_label"] in ("unknown", "noisy")
    assert d["unknown"] and "unreadable" in d["unknown"][0]


def test_a_gpu_read_that_fails_midway_is_unknown(monkeypatch):
    _fake_psutil(monkeypatch, [1.0, 1.0])
    reads = iter([_gpu_ok(0.0), _gpu_ok(0.0), {"error": "timeout"}])
    monkeypatch.setattr(machine, "_gpu_query", lambda: next(reads))
    monkeypatch.setattr(machine, "_open_pdh", lambda: None)
    assert machine.machine_state(0.0, samples=2)["gpu_readable"] is False


def test_pdh_rescues_a_missing_nvidia_smi(monkeypatch):
    _fake_psutil(monkeypatch, [1.0, 1.0])
    monkeypatch.setattr(machine, "_gpu_query", lambda: {"error": "no nvidia-smi"})

    class P:
        def collect(self):
            return {"memory": {}, "engine": {(1, "0xa_0xb"): 7.0, (2, "0xa_0xb"): 8.0}}

        def close(self):
            pass
    monkeypatch.setattr(machine, "_open_pdh", lambda: P())
    d = machine.machine_state(0.0, samples=2)
    assert d["gpu_readable"] is True and d["gpu_utilization_peak_pct"] == 15.0


def test_pdh_that_raises_does_not_become_zero(monkeypatch):
    _fake_psutil(monkeypatch, [1.0, 1.0])
    monkeypatch.setattr(machine, "_gpu_query", lambda: {"error": "no nvidia-smi"})

    class P:
        def collect(self):
            raise pdh_gpu.PdhError("broken")

        def close(self):
            pass
    monkeypatch.setattr(machine, "_open_pdh", lambda: P())
    d = machine.machine_state(0.0, samples=2)
    assert d["gpu_readable"] is False and d["gpu_utilization_peak_pct"] is None


def test_machine_state_read_gpu_false_needs_a_measured_absence(monkeypatch):
    _fake_psutil(monkeypatch, [1.0])

    def boom():
        raise AssertionError("GPU must not be read with read_gpu=False")
    monkeypatch.setattr(machine, "_gpu_query", boom)
    monkeypatch.setattr(machine, "gpu_presence", lambda: ABSENT)
    d = machine.machine_state(0.0, read_gpu=False)
    assert d["gpu_readable"] is None and d["unknown"] == [] and d["gpu_processes"] == []
    monkeypatch.setattr(machine, "gpu_presence", lambda: PRESENT)
    _fake_psutil(monkeypatch, [1.0])
    d = machine.machine_state(0.0, read_gpu=False)
    assert d["unknown"] and d["idle"] is False


def test_unreadable_gpu_on_a_machine_without_one_is_not_unknown(monkeypatch):
    _fake_psutil(monkeypatch, [1.0, 1.0])
    monkeypatch.setattr(machine, "_gpu_query", lambda: {"error": "FileNotFoundError: nvidia-smi"})
    monkeypatch.setattr(machine, "_open_pdh", lambda: None)
    monkeypatch.setattr(machine, "gpu_presence", lambda: ABSENT)
    d = machine.machine_state(0.0, samples=2)
    assert d["unknown"] == [] and d["gpu_readable"] is None and d["gpu_utilization_peak_pct"] is None


@pytest.mark.parametrize("vm,blocked", [(FakeVm(32, 20, 95.0), True), (FakeVm(32, 1.0, 80.0), True),
                                        (FakeVm(32, 10, 90.0), False), (FakeVm(32, 2.0, 70.0), False)])
def test_machine_state_ram_pressure(monkeypatch, vm, blocked):
    _fake_psutil(monkeypatch, [1.0], vm)
    monkeypatch.setattr(machine, "_gpu_query", lambda: _gpu_ok(0.0))
    d = machine.machine_state(0.0)
    assert any(b.startswith("RAM ") for b in d["blockers"]) is blocked


def test_idle_is_false_when_anything_is_unknown_even_without_blockers(monkeypatch):
    _fake_psutil(monkeypatch, [1.0])
    monkeypatch.setattr(machine, "_gpu_query", lambda: {"error": "x"})
    monkeypatch.setattr(machine, "_open_pdh", lambda: None)
    d = machine.machine_state(0.0)
    assert d["idle"] is False and d["unknown"]


# ---------------------------------------------------------------- assess_during / machine_load (pure)

def _rows(cpu, gpu=0.0, used=40.0, avail=20000.0, n=None):
    n = n or len(cpu)
    return [{"cpu_external_pct": cpu[i], "ext_gpu_engine_pct": gpu if not isinstance(gpu, list) else gpu[i],
             "ram_used_pct": used, "ram_available_mb": avail, "ram_external_mb": 5000.0} for i in range(n)]


def test_assess_during_flags_a_sustained_run_but_not_a_spike():
    quiet_with_spike = machine.assess_during(_rows([1, 1, 90, 1, 1, 1, 1, 1, 1, 1]), 1.0, gpu_watched=False)
    assert quiet_with_spike["noisy_reasons"] == [] and quiet_with_spike["ext_cpu"]["max"] == 90
    sustained = machine.assess_during(_rows([1, 1, 30, 30, 30, 1, 1, 1, 1, 1, 1, 1]), 1.0, gpu_watched=False)
    assert sustained["ext_cpu"]["sustained_s"] == 3.0 and sustained["noisy_reasons"]
    short_run_mean = machine.assess_during(_rows([60, 60]), 0.1, gpu_watched=False)
    assert short_run_mean["noisy_reasons"]            # a run too short for 2 s in a row: the mean decides


def test_assess_during_does_not_call_exactly_the_limit_noisy():
    assert machine.assess_during(_rows([20.0] * 6), 1.0, gpu_watched=False)["noisy_reasons"] == []


def test_assess_during_gpu_none_is_a_gap_not_zero():
    d = machine.assess_during(_rows([1] * 4, gpu=None), 1.0, gpu_watched=True, gpu_error="PDH unavailable")
    assert d["ext_gpu"] is None and "PDH unavailable" in d["gaps"][0] and d["noisy_reasons"] == []
    part = machine.assess_during(_rows([1] * 4, gpu=[None, 2.0, 2.0, None]), 1.0, gpu_watched=True)
    assert part["ext_gpu"]["observed_samples"] == 2 and any("2 of 4" in g for g in part["gaps"])


def test_assess_during_without_samples_is_a_gap():
    d = machine.assess_during([], 1.0, gpu_watched=False)
    assert d["gaps"] and d["ext_cpu"] is None
    load = machine.machine_load(dict(CLEAN_STATE), d, allow_busy=False, no_machine=False, gpu_watched=False)
    assert load["label"] == "unknown"      # a run nobody watched is never clean


def test_machine_load_noisy_beats_unknown():
    d = machine.assess_during(_rows([90] * 5, gpu=None), 1.0, gpu_watched=True)  # CPU noisy, GPU not observed
    load = machine.machine_load(dict(CLEAN_STATE), d, allow_busy=False, no_machine=False, gpu_watched=True)
    assert load["label"] == "noisy" and load["telemetry_gaps"]


def test_machine_load_record_is_strict_json():
    d = machine.assess_during(_rows([3] * 4, gpu=1.0), 1.0, gpu_watched=True)
    load = machine.machine_load(dict(CLEAN_STATE), d, allow_busy=False, no_machine=False, gpu_watched=True)
    doc = gates.make_result("t", "0", [gates.make_gate("RS01", "n", "PASS", load["label"], None, None,
                                                       {"machine_load": load})])
    gates.validate(doc)
    gates.dumps(doc)
    assert load["thresholds"]["ext_cpu_pct"] == 20.0 and load["thresholds"]["sustained_s"] == 2.0


# ---------------------------------------------------------------- pdh_gpu: a failure is visible

class _FakePdhDll:
    def __init__(self, collect, array):
        self._collect, self._array = collect, array

    def PdhCollectQueryData(self, q):
        return self._collect

    def PdhGetFormattedCounterArrayW(self, h, fmt, size, count, buf):
        return self._array


def _bare_pdh(monkeypatch, collect, array):
    monkeypatch.setattr(pdh_gpu, "_pdh", _FakePdhDll(collect, array))
    g = pdh_gpu.PdhGpu.__new__(pdh_gpu.PdhGpu)
    g.q = None
    g.counters = {"dedicated": None, "shared": None, "engine": None}
    return g


def test_pdh_collect_failure_raises_instead_of_returning_empty(monkeypatch):
    g = _bare_pdh(monkeypatch, 0x800007D0, 0)
    with pytest.raises(pdh_gpu.PdhError):
        g.collect()


def test_pdh_counter_array_failure_raises_instead_of_returning_empty(monkeypatch):
    g = _bare_pdh(monkeypatch, 0, 0xC0000BB8)
    with pytest.raises(pdh_gpu.PdhError):
        g.collect()


def test_pdh_no_data_is_a_real_empty_answer(monkeypatch):
    g = _bare_pdh(monkeypatch, 0, pdh_gpu.PDH_NO_DATA)
    assert g.collect() == {"memory": {}, "engine": {}, "engine_by_type": {}}


# ---------------------------------------------------------------- summary precedence FAIL > NOTM > WARN > PASS

def _rec(tool, result, group="g"):
    return {"file": f"{tool}.json", "tool": tool, "groups": [group], "result": result, "summary": "", "criterion": "",
            "time": "", "machine_idle": None}


@pytest.mark.parametrize("results,expected", [
    (["PASS", "PASS"], "PASS"),
    (["PASS", "WARN"], "WARN"),
    (["PASS", "NOTM"], "NOTM"),
    (["WARN", "NOTM", "PASS"], "NOTM"),
    (["NOTM", "FAIL", "PASS"], "FAIL"),
    (["WARN", "FAIL"], "FAIL"),
    (["NOTM"], "NOTM"),
])
def test_summary_group_precedence(results, expected):
    recs = [_rec(f"t{i}", r) for i, r in enumerate(results)]
    assert summary.group_status(recs)["g"]["status"] == expected


def test_summary_notm_is_never_hidden_by_a_pass_in_strict_mode(tmp_path, capsys):
    from render_qa.common import envelope, write_json
    for name, result in (("a", "PASS"), ("b", "NOTM")):
        write_json(envelope("t", groups=["g"], result=result), tmp_path / "r" / f"{name}.json")
    assert summary.main([str(tmp_path / "r"), "--strict"]) == 1
    assert "not PASS" in capsys.readouterr().err


def test_summary_warn_passes_strict_like_a_gate_result_but_is_named(tmp_path, capsys):
    from render_qa.common import envelope, write_json
    write_json(envelope("t", groups=["g"], result="WARN"), tmp_path / "r" / "a.json")
    assert summary.main([str(tmp_path / "r"), "--strict"]) == 0
    assert "WARN" in capsys.readouterr().err


def test_summary_markdown_lists_notm_and_warn_columns(tmp_path):
    recs = [_rec("a", "NOTM"), _rec("b", "WARN"), _rec("c", "PASS")]
    md = summary.markdown(recs, "t", False)
    assert "| NOTM | WARN |" in md and "| g | **NOTM** | 3 | 0 | 1 | 1 |" in md


def test_real_sampler_output_flows_through_summary(tmp_path, quiet_machine):
    quiet_machine.state = dict(CLEAN_STATE, idle=False, load_label="noisy", blockers=["CPU 70% (>20)"])
    _run(tmp_path, "--no-gpu", "--group", "render")
    assert summary.main([str(tmp_path / "m" / "measurement.json"), "--strict"]) == 1


# ---------------------------------------------------------------- one real, short CPU burn (BelowNormal)

BURN = ("import os, sys, time\n"
        "try:\n    os.nice(10)\nexcept (AttributeError, OSError):\n    pass\n"
        "end = time.time() + float(sys.argv[1])\n"
        "while time.time() < end:\n    pass\n")


def test_real_cpu_burn_during_the_run_is_notm(tmp_path, monkeypatch):
    """Other processes really burn CPU while the command runs; the before-check was clean (faked), so only
    the during-run watch can catch it. Burners run at below-normal priority for a few seconds."""
    monkeypatch.setattr(machine, "machine_state", lambda *a, **k: dict(CLEAN_STATE))
    ncpu = psutil.cpu_count() or 1
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    burners = [subprocess.Popen([sys.executable, "-c", BURN, "4.5"], creationflags=flags,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
               for _ in range(math.ceil(ncpu * 0.35) + 1)]
    try:
        code = ("import sys, time\nopen(sys.argv[1], 'w').write('ran')\nprint('Saved: a', flush=True)\n"
                "time.sleep(3.0)\nprint('Saved: b', flush=True)\n")
        out = tmp_path / "m"
        rc = resource_sampler.main(["-d", str(out), "--interval", "0.25", "--frame-regex", "Saved: ", "--no-gpu",
                                    "--", sys.executable, "-c", code, str(tmp_path / "marker")])
    finally:
        for b in burners:                    # kill all first: one slow reaper must not leave the others alive
            b.kill()
        for b in burners:
            try:
                b.wait(60)
            except subprocess.TimeoutExpired:
                pass
    z = read_envelope(out / "measurement.json")
    assert rc == 1 and z["result"] == "NOTM", z["summary"]
    load = z["data"]["machine_load"]
    assert load["label"] == "noisy" and any("external CPU" in r for r in load["reasons"])
    assert load["during"]["ext_cpu"]["mean"] > machine.LOAD_CPU_PCT


# ---------------------------------------------------------------- external GPU: the busiest engine, not a sum of everything

def test_external_gpu_is_the_busiest_engine_not_the_sum_over_engines():
    data = {"engine": {(10, "L"): 40.0, (11, "L"): 30.0},
            "engine_by_type": {(10, "L", "3D"): 10.0, (10, "L", "Copy"): 30.0, (11, "L", "3D"): 12.0,
                               (11, "L", "VideoDecode"): 18.0}}
    assert machine.external_gpu_pct(data, set()) == 30.0          # 3D 22, Copy 30, VideoDecode 18
    assert machine.external_gpu_pct(data, {10}) == 18.0           # process 10 is the measured tree
    assert machine.external_gpu_pct(data, {10, 11}) == 0.0        # a working table with nothing external is a real 0


def test_external_gpu_sums_processes_on_one_engine_and_caps_at_100():
    data = {"engine": {}, "engine_by_type": {(1, "L", "3D"): 70.0, (2, "L", "3D"): 70.0}}
    assert machine.external_gpu_pct(data, set()) == 100.0


def test_external_gpu_without_any_engine_table_is_none():
    assert machine.external_gpu_pct({"engine": {}, "engine_by_type": {}}, set()) is None
    assert machine.external_gpu_pct({"engine": {}}, set()) is None


def test_external_gpu_falls_back_to_per_process_totals():
    assert machine.external_gpu_pct({"engine": {(1, "L"): 12.0, (2, "L"): 9.0}}, {2}) == 12.0


class TreeBusyPdh(FakePdh):
    """The measured command's own processes (children of this test process) use the GPU heavily; an outside
    process uses 2%. Only the outside process may count as load."""

    seen: set = set()

    def collect(self):
        # a process is reported busy from the second collection on, so a grandchild that was just spawned
        # (a venv launcher starting the real interpreter) cannot race the sampler's own tree snapshot
        kids = {k.pid for k in psutil.Process().children(recursive=True)}
        engine = {(pid, "0x1_0x2"): 90.0 for pid in kids & self.seen}
        self.seen = self.seen | kids
        engine[(999999, "0x1_0x2")] = 2.0
        by_type = {(pid, luid, "3D"): v for (pid, luid), v in engine.items()}
        return {"memory": {}, "engine": engine, "engine_by_type": by_type}


def test_gpu_use_of_the_measured_tree_itself_is_not_external_load(tmp_path, quiet_machine, gpu_watch):
    gpu_watch.pdh = TreeBusyPdh()
    rc, z, _, _, _ = _run(tmp_path)
    load = z["data"]["machine_load"]
    assert rc == 0 and z["result"] == "PASS", z["summary"]
    assert load["during"]["ext_gpu"]["max"] <= 2.0


# ---------------------------------------------------------------- round 1 audit: first / last interval, coverage

def _skip_if_starved(z):
    """These timing tests assume the child starts within a few seconds; on a starved box they cannot judge."""
    m = re.search(r"startup ([0-9.]+)", z.get("summary", ""))
    if m and float(m.group(1)) > 3.0:
        pytest.skip(f"machine too starved for a timing test (child startup {m.group(1)} s)")


def _late_child(flag_at_end: bool, sleep_a: float, sleep_b: float, flag):
    pre = "" if flag_at_end else "pathlib.Path(r'%s').write_text('x')\n" % flag
    post = "pathlib.Path(r'%s').write_text('x')\n" % flag if flag_at_end else ""
    return ("import sys, time, pathlib\n" + pre + "print('Saved: a', flush=True)\ntime.sleep(%s)\n" % sleep_a + post
            + "time.sleep(%s)\nprint('Saved: b', flush=True)\n" % sleep_b)


@pytest.mark.strict_coverage
def test_a_command_shorter_than_the_interval_is_still_watched(tmp_path, quiet_machine):
    flag = tmp_path / "started.txt"
    quiet_machine.cpu = lambda: 95.0 if flag.exists() else 1.0       # load exists only while the command runs
    out = tmp_path / "m"
    argv = ["-d", str(out), "--interval", "1.0", "--frame-regex", "Saved: ", "--", sys.executable, "-c",
            _late_child(False, 0.6, 0.0, flag), str(tmp_path / "marker")]
    rc = resource_sampler.main(argv)
    z = read_envelope(out / "measurement.json")
    _skip_if_starved(z)
    assert rc == 1 and z["result"] == "NOTM", z["summary"]
    assert z["data"]["machine_load"]["during"]["ext_cpu"]["max"] >= 90


@pytest.mark.strict_coverage
def test_load_only_in_the_last_partial_interval_is_seen(tmp_path, quiet_machine):
    flag = tmp_path / "late.txt"
    quiet_machine.cpu = lambda: 95.0 if flag.exists() else 1.0
    out = tmp_path / "m"
    argv = ["-d", str(out), "--interval", "1.0", "--frame-regex", "Saved: ", "--", sys.executable, "-c",
            _late_child(True, 2.2, 0.6, flag), str(tmp_path / "marker")]
    rc = resource_sampler.main(argv)
    z = read_envelope(out / "measurement.json")
    _skip_if_starved(z)
    assert rc == 1 and z["result"] == "NOTM", z["summary"]
    d = z["data"]["machine_load"]["during"]
    assert d["coverage"] >= 0.9 and d["rows_total"] > d["sample_count"] - 1


@pytest.mark.strict_coverage
def test_load_before_the_command_started_is_not_counted(tmp_path, quiet_machine):
    flag = tmp_path / "started.txt"
    quiet_machine.cpu = lambda: 1.0 if flag.exists() else 95.0       # busy only until the command is up
    out = tmp_path / "m"
    child = ("import pathlib, time\npathlib.Path(r'%s').write_text('x')\nprint('Saved: a', flush=True)\n"
             "time.sleep(1.2)\nprint('Saved: b', flush=True)\n" % flag)
    rc = resource_sampler.main(["-d", str(out), "--interval", "0.5", "--frame-regex", "Saved: ", "--no-gpu",
                                "--", sys.executable, "-c", child])
    z = read_envelope(out / "measurement.json")
    _skip_if_starved(z)
    assert rc == 0 and z["result"] == "PASS", z["summary"]


@pytest.mark.strict_coverage
def test_the_first_row_and_slivers_are_not_judged():
    rows = [dict(r, watch_s=w) for r, w in zip(_rows([99, 1, 1, 99]), [0.001, 1.0, 1.0, 0.01])]
    d = machine.assess_during(rows, 1.0, gpu_watched=False, command_s=2.011,
                              gpu_presence_={"present": False, "evidence": ["x"]})
    assert d["sample_count"] == 2 and d["rows_total"] == 4 and d["noisy_reasons"] == [] and d["gaps"] == []


@pytest.mark.strict_coverage
def test_low_coverage_is_a_gap_not_a_pass():
    rows = [dict(r, watch_s=1.0) for r in _rows([1, 1])]
    d = machine.assess_during(rows, 1.0, gpu_watched=False, command_s=4.0, gpu_presence_=ABSENT)
    assert d["coverage"] == 0.5 and any("watched" in g for g in d["gaps"])
    ok = machine.assess_during(rows, 1.0, gpu_watched=False, command_s=2.1, gpu_presence_=ABSENT)
    assert ok["gaps"] == []                         # 2.0 / 2.1 = 0.95 >= 0.9


def test_an_interval_weighted_mean_counts_the_long_interval_more():
    rows = [dict(cpu_external_pct=c, ext_gpu_engine_pct=0.0, ram_used_pct=40.0, ram_available_mb=20000,
                 ram_external_mb=1.0, watch_s=w) for c, w in ((50.0, 0.3), (1.0, 3.0))]
    d = machine.assess_during(rows, 1.0, gpu_watched=True)
    assert d["ext_cpu"]["mean"] < 20 and d["noisy_reasons"] == []


# ---------------------------------------------------------------- one frame event: phase split not measured

def test_a_single_frame_event_is_notm_not_pass(tmp_path, quiet_machine):
    out = tmp_path / "m"
    child = "import time\nprint('Saved: only', flush=True)\ntime.sleep(0.8)\n"
    rc = resource_sampler.main(["-d", str(out), "--interval", "0.1", "--frame-regex", "Saved: ", "--no-gpu", "--",
                                sys.executable, "-c", child])
    z = read_envelope(out / "measurement.json")
    doc = gates.read(out / "gate-result.json")
    rs02 = _gate(doc, "RS02")
    assert rc == 1 and z["result"] == "NOTM" and rs02["status"] == "NOTM"
    assert z["data"]["render_s"] == 0.0 and z["data"]["ms_per_frame"] is None
    assert "phase split not measured" in rs02["detail"]["note"]
    assert _gate(doc, "RS01")["status"] == "PASS"            # the machine was fine; the phases were not measured


def test_a_single_frame_event_stays_notm_with_allow_busy(tmp_path, quiet_machine):
    out = tmp_path / "m"
    child = "import time\nprint('Saved: only', flush=True)\ntime.sleep(0.8)\n"
    rc = resource_sampler.main(["-d", str(out), "--interval", "0.1", "--frame-regex", "Saved: ", "--no-gpu",
                                "--allow-busy", "--", sys.executable, "-c", child])
    assert rc == 1 and read_envelope(out / "measurement.json")["result"] == "NOTM"


# ---------------------------------------------------------------- minors

def test_split_external_gpu_load_is_not_under_counted_when_nvidia_smi_is_readable():
    data = {"engine": {}, "engine_by_type": {(10, "L", "3D"): 15.0, (11, "L", "Compute_0"): 15.0}}
    assert machine.external_gpu_pct(data, set()) == 15.0                     # busiest type alone: 15
    assert machine.external_gpu_pct(data, set(), system_util=30.0) == 30.0    # nvidia-smi sees both


def test_the_trees_own_gpu_use_is_taken_off_the_nvidia_smi_reading():
    data = {"engine": {}, "engine_by_type": {(1, "L", "3D"): 60.0, (11, "L", "3D"): 4.0}}
    # system 62 = tree 60 + outside 2..4: the result stays at the outside processes' 4, not 62
    assert machine.external_gpu_pct(data, {1}, system_util=62.0) == 4.0


def test_real_collect_parses_engine_types_per_instance(monkeypatch):
    g = _bare_pdh(monkeypatch, 0, 0)
    names = {
        "engine": [("pid_10_luid_0x00000000_0x0000AAAA_phys_0_eng_0_engtype_3D", 10.0),
                   ("pid_10_luid_0x00000000_0x0000AAAA_phys_0_eng_1_engtype_Compute_0", 7.0),
                   ("pid_11_luid_0x00000000_0x0000AAAA_phys_0_eng_0_engtype_3D", 5.0),
                   ("pid_11_luid_0x00000000_0x0000AAAA_phys_0_eng_2_engtype_VideoDecode", 2.0)],
        "dedicated": [("pid_10_luid_0x00000000_0x0000AAAA_phys_0", 100.0)],
        "shared": [("pid_10_luid_0x00000000_0x0000AAAA_phys_0", 50.0)]}
    g.counters = {k: k for k in names}
    g._array = lambda h: names[h]
    d = g.collect()
    luid = "0x00000000_0x0000aaaa"
    assert d["engine_by_type"] == {(10, luid, "3D"): 10.0, (10, luid, "Compute_0"): 7.0, (11, luid, "3D"): 5.0,
                                   (11, luid, "VideoDecode"): 2.0}
    assert d["engine"][(10, luid)] == 17.0 and d["memory"][(10, luid)] == (100.0, 50.0)


# ---------------------------------------------------------------- audit mutant gaps: A07, A10

def test_machine_idle_with_an_unreadable_gpu_is_notm_not_fail(monkeypatch, tmp_path):
    monkeypatch.setattr(machine, "_gpu_query", lambda: {"error": "FileNotFoundError: nvidia-smi"})
    monkeypatch.setattr(machine, "_open_pdh", lambda: None)
    monkeypatch.setattr(machine, "gpu_presence", lambda: {"present": None, "evidence": []})
    monkeypatch.setattr(psutil, "cpu_percent", lambda *a, **k: 1.0)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: FakeVm())
    monkeypatch.setattr(machine, "ram_pressure", lambda *a: None)
    out = tmp_path / "idle.json"
    rc = machine.main(["--interval", "0.01", "-o", str(out)])
    z = read_envelope(out)
    if not z["machine"]["blockers"]:                  # a real busy host would add a blocker (then it is FAIL)
        assert rc == 1 and z["result"] == "NOTM"
    assert z["machine"]["unknown"]


def _ram_rows(tight_flags, avail_ok=20000.0, avail_bad=500.0):
    return [dict(cpu_external_pct=1.0, ext_gpu_engine_pct=0.0, ram_used_pct=40.0,
                 ram_available_mb=(avail_bad if t else avail_ok), ram_external_mb=1.0, watch_s=1.0) for t in tight_flags]


def test_ram_pressure_for_two_seconds_in_a_row_is_noisy_even_below_half_the_run():
    flags = [False] * 4 + [True] * 3 + [False] * 5          # 3 of 12 samples (25%), 3 s in a row
    d = machine.assess_during(_ram_rows(flags), 1.0, gpu_watched=True)
    assert any("RAM pressure" in r for r in d["noisy_reasons"])


def test_a_single_tight_ram_sample_is_not_noisy():
    flags = [False] * 5 + [True] + [False] * 6
    assert machine.assess_during(_ram_rows(flags), 1.0, gpu_watched=True)["noisy_reasons"] == []


@pytest.mark.strict_coverage
def test_the_cpu_baseline_is_reset_when_the_command_starts(tmp_path, quiet_machine):
    calls = []
    quiet_machine.cpu = lambda: calls.append(1) or 1.0
    out = tmp_path / "m"
    child = 'import time\nprint("Saved: a", flush=True)\ntime.sleep(0.5)\nprint("Saved: b", flush=True)\n'
    resource_sampler.main(["-d", str(out), "--interval", "0.1", "--frame-regex", "Saved: ", "--no-gpu", "--",
                           sys.executable, "-c", child])
    rows = (out / "samples.csv").read_text(encoding="utf-8").splitlines()[1:]
    assert len(calls) == len(rows) + 2, "one call before the start, one reset after it, then one per row (the last, partial one included)"
    assert rows[-1].rstrip().endswith(",1")           # the last row is the partial interval


@pytest.mark.skipif(sys.platform != "win32", reason="Windows adapter list")
class TestGpuPresence:
    def _run(self, monkeypatch, nvidia, adapters):
        def fake_run(cmd, **k):
            if isinstance(nvidia, Exception):
                raise nvidia
            return subprocess.CompletedProcess(cmd, nvidia[0], nvidia[1], "")
        monkeypatch.setattr(machine.subprocess, "run", fake_run)
        monkeypatch.setattr(pdh_gpu, "adapter_names_checked", lambda: adapters)
        return _REAL_PRESENCE()

    def test_absent_needs_both_measurements(self, monkeypatch):
        r = self._run(monkeypatch, FileNotFoundError("x"), {"0x1": "Microsoft Basic Render Driver"})
        assert r["present"] is False and r["evidence"]

    def test_no_nvidia_smi_but_an_adapter_is_present(self, monkeypatch):
        assert self._run(monkeypatch, FileNotFoundError("x"), {"0x1": "Intel(R) UHD"})["present"] is True

    def test_nvidia_smi_lists_a_gpu(self, monkeypatch):
        assert self._run(monkeypatch, (0, "GPU 0: RTX (UUID: x)\n"), {})["present"] is True

    def test_unreadable_adapter_list_is_unknown_not_absent(self, monkeypatch):
        assert self._run(monkeypatch, FileNotFoundError("x"), None)["present"] is None

    def test_a_failing_nvidia_smi_is_unknown_not_absent(self, monkeypatch):
        assert self._run(monkeypatch, (9, ""), {})["present"] is None

    def test_a_missing_drm_directory_on_linux_is_unknown_not_absent(self, monkeypatch):
        monkeypatch.setattr(machine.sys, "platform", "linux")
        monkeypatch.setattr(machine.Path, "is_dir", lambda self: False)
        r = self._run(monkeypatch, FileNotFoundError("x"), {})
        assert r["present"] is None and any("cannot tell" in e for e in r["evidence"])

    def test_dxgi_enumeration_errors_other_than_not_found_are_unreadable(self):
        assert pdh_gpu.dxgi_enum_step(0) is True
        assert pdh_gpu.dxgi_enum_step(pdh_gpu.DXGI_ERROR_NOT_FOUND - (1 << 32)) is False     # as a signed HRESULT
        assert pdh_gpu.dxgi_enum_step(pdh_gpu.DXGI_ERROR_NOT_FOUND) is False
        for hr in (0x887A0005, 0x80004005, -2147467259):       # DEVICE_REMOVED, E_FAIL (unsigned and signed)
            with pytest.raises(OSError):
                pdh_gpu.dxgi_enum_step(hr)


# ---------------------------------------------------------------- round 2 audit: the final partial row's tree CPU

def _final_row_run(tmp_path, quiet_machine, monkeypatch, *flags):
    """The auditor's repro: the tree uses 50% of a 16-core box, then goes quiet; in the last ~0.8 s an outside
    process adds load (system 60%). The old code copied the tree's 50% into the last row and saw 10% external."""
    flag = tmp_path / "late.txt"
    monkeypatch.setattr(psutil.Process, "cpu_percent", lambda self, interval=None: 0.0 if flag.exists() else 400.0)
    quiet_machine.cpu = lambda: 60.0 if flag.exists() else 50.0
    monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: 16)
    child = ("import sys,time,pathlib\nprint('Saved: a',flush=True)\ntime.sleep(1.1)\nprint('Saved: b',flush=True)\n"
             "pathlib.Path(r'%s').write_text('x')\ntime.sleep(0.7)\n" % flag)
    out = tmp_path / "m"
    rc = resource_sampler.main(["-d", str(out), "--interval", "1.0", "--frame-regex", "Saved: ", "--no-gpu", *flags,
                                "--", sys.executable, "-c", child])
    return rc, read_envelope(out / "measurement.json")


@pytest.mark.skipif(sys.platform != "win32", reason="job object accounting is Windows only")
def test_final_row_tree_cpu_comes_from_the_job_accounting(tmp_path, quiet_machine, monkeypatch):
    rc, z = _final_row_run(tmp_path, quiet_machine, monkeypatch)
    _skip_if_starved(z)
    assert rc == 1 and z["result"] == "NOTM", z["summary"]
    assert z["data"]["machine_load"]["during"]["ext_cpu"]["mean"] > machine.LOAD_CPU_PCT


def test_final_row_without_a_job_never_lowers_the_external_estimate(tmp_path, quiet_machine, monkeypatch):
    rc, z = _final_row_run(tmp_path, quiet_machine, monkeypatch, "--no-job")
    _skip_if_starved(z)
    assert rc == 1 and z["result"] == "NOTM", z["summary"]
    assert z["data"]["machine_load"]["during"]["ext_cpu"]["mean"] > machine.LOAD_CPU_PCT


@pytest.mark.skipif(sys.platform != "win32", reason="job object accounting is Windows only")
def test_job_cpu_seconds_counts_finished_processes():
    from render_qa import winjob
    p, job, mode = winjob.popen_in_job([sys.executable, "-c", "import time\ne=time.time()+0.6\nwhile time.time()<e: pass\n"])
    try:
        p.wait(120)
        assert job is not None and mode == "kill-on-close job"
        assert job.cpu_seconds() > 0.2          # the process is gone, its CPU time is still in the job
    finally:
        job.close()


def test_stored_command_has_no_path_clean_and_not_measured(tmp_path, quiet_machine):
    """The measured command is stored through redact_command (file names only), in both result shapes."""
    from leakcheck import assert_no_leak
    rc, z, doc, marker, out = _run(tmp_path, "--no-gpu")
    assert rc == 0 and marker.exists()
    assert z["data"]["command"].split()[0] == Path(sys.executable).name and "marker.txt" in z["data"]["command"]
    assert_no_leak(z, tmp_path)
    busy = tmp_path / "busy"
    busy.mkdir()
    quiet_machine.state = dict(CLEAN_STATE, idle=False, load_label="noisy", blockers=["CPU 99% (>20)"])
    rc, z, doc, marker, out = _run(busy, "--no-gpu")
    assert rc == 1 and z["result"] == "NOTM" and not marker.exists()
    assert z["data"]["command"].split()[0] == Path(sys.executable).name
    assert_no_leak(z, busy)
