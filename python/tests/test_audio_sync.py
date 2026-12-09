"""Synthetic mix with known offsets: effects are generated here (no audio files from anywhere else)."""
import json

import numpy as np
import pytest
from scipy import signal
from scipy.io import wavfile

from conftest import read_envelope
from render_qa import audio_sync

SR, FPS, DURATION = 48000, 30, 20.0


def _impact(rng):
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    return rng.standard_normal(n) * np.exp(-t / 0.03) * np.minimum(1, t / 0.002)


def _tick(rng):
    n = int(0.05 * SR)
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * 3000 * t) * np.exp(-t / 0.006) + 0.2 * rng.standard_normal(n) * np.exp(-t / 0.004)


def _thud(rng):
    n = int(0.3 * SR)
    t = np.arange(n) / SR
    return (np.sin(2 * np.pi * 90 * t) + 0.4 * rng.standard_normal(n) * np.exp(-t / 0.01)) * np.exp(-t / 0.06)


def _peak_offset(x):
    # peak as audio-sync defines it: argmax of the smoothed amplitude envelope
    return int(np.argmax(audio_sync.amplitude_envelope(x, SR)))


@pytest.fixture
def synthetic_mix(tmp_path):
    rng = np.random.default_rng(1234)
    n = int(DURATION * SR)
    white = rng.standard_normal(n)
    b, a = signal.butter(1, 400, fs=SR)
    mix = 0.03 * signal.lfilter(b, a, white) + 0.01 * np.sin(2 * np.pi * 80 * np.arange(n) / SR) + 0.004 * white
    sounds = {"impact.wav": _impact(rng), "tick.wav": _tick(rng), "thud.wav": _thud(rng)}
    for name, x in sounds.items():
        wavfile.write(tmp_path / name, SR, (x / np.max(np.abs(x)) * 0.9 * 32767).astype(np.int16))
        sounds[name] = wavfile.read(tmp_path / name)[1].astype(np.float64) / 32768.0

    def place(x, t_peak, gain=0.8):
        i = int(round(t_peak * SR)) - _peak_offset(x)
        mix[i:i + len(x)] += gain * x[: max(0, min(len(x), n - i))]

    # (name, source, expected frame, true offset in frames)
    plan = [("impact1", "impact.wav", 120, 0.0), ("tick1", "tick.wav", 160, 2.0), ("thud1", "thud.wav", 228, 0.5),
            ("impact2", "impact.wav", 300, -1.0), ("thud2", "thud.wav", 380, 0.0)]
    events = []
    for name, src, frame, off in plan:
        place(sounds[src], (frame + off) / FPS)
        events.append({"name": name, "frame": frame, "source": src})
    # slow motion: impact at half speed (pitch down); correlation must drop, envelope must still work
    place(signal.resample_poly(sounds["impact.wav"], 2, 1), 450 / FPS)
    events.append({"name": "impact_slow", "frame": 450, "source": "impact.wav"})
    mix = mix / np.max(np.abs(mix)) * 0.89
    wavfile.write(tmp_path / "mix.wav", SR, (mix * 32767).astype(np.int16))
    (tmp_path / "events.json").write_text(json.dumps({"events": events}), encoding="utf-8")
    return tmp_path


def _run(d, *extra):
    out = d / f"out{len(extra)}.json"
    rc = audio_sync.main(["--mix", str(d / "mix.wav"), "--events", str(d / "events.json"), "--no-machine",
                          "-o", str(out), *extra])
    return rc, {e["name"]: e for e in read_envelope(out)["data"]["events"]}


def test_known_offsets_are_recovered(synthetic_mix):
    rc, ev = _run(synthetic_mix)
    assert rc == 1  # "tick1" is 2 frames late
    expected = {"impact1": 0.0, "tick1": 2.0, "thud1": 0.5, "impact2": -1.0, "thud2": 0.0}
    for name, off in expected.items():
        e = ev[name]
        assert e["decision_method"] == "correlation"
        assert e["correlation"]["correlation"] > 0.9
        assert abs(e["offset_frames"] - off) < 0.05, (name, e["offset_frames"])
    assert not ev["tick1"]["passed"]
    assert ev["impact1"]["passed"] and ev["thud1"]["passed"] and ev["impact2"]["passed"]


def test_slowed_sound_falls_back_to_envelope(synthetic_mix):
    _, ev = _run(synthetic_mix)
    e = ev["impact_slow"]
    assert e["decision_method"] == "envelope"
    assert abs(e["offset_frames"]) < 0.5
    assert any("correlation < 0.5" in w for w in e["warnings"])


def test_highpass_keeps_correlation_result(synthetic_mix):
    _, ev = _run(synthetic_mix, "--highpass", "300")
    assert abs(ev["tick1"]["correlation"]["peak_offset_frames"] - 2.0) < 0.05
    assert abs(ev["impact2"]["correlation"]["peak_offset_frames"] + 1.0) < 0.05


def test_stored_result_has_no_absolute_path(synthetic_mix):
    from leakcheck import assert_no_leak
    d = synthetic_mix
    out = d / "res" / "leak.json"
    out.parent.mkdir()
    audio_sync.main(["--mix", str(d / "mix.wav"), "--events", str(d / "events.json"), "--no-machine", "-o", str(out)])
    z = read_envelope(out)
    assert any(e.get("correlation") for e in z["data"]["events"])
    assert_no_leak(z, d)
