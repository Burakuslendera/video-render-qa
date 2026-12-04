//! Process-level tests of the `mjbx` command line: exit codes, no partial output, determinism across
//! processes, working directories and wall-clock time.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use mjbx_io::clipfile::write_clip;
use mjbx_io::npy::NpyArray;
use mjbx_io::npz::{sha256_hex, write_npz};
use mjbx_io::synth::synthetic_clip;
use serde_json::Value;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../mjbx-io/tests/fixtures");

fn exe() -> Command {
    Command::new(env!("CARGO_BIN_EXE_mjbx"))
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mjbx-cli-test-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&str], cwd: &Path) -> Output {
    exe().args(args).current_dir(cwd).output().unwrap()
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn json_of(o: &Output) -> Value {
    serde_json::from_slice(&o.stdout)
        .unwrap_or_else(|e| panic!("stdout is not JSON: {e}\n{}", String::from_utf8_lossy(&o.stdout)))
}

fn fixture(name: &str) -> String {
    format!("{FIXTURES}/{name}")
}

fn entries(d: &Path) -> Vec<String> {
    let mut v: Vec<String> =
        fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}

#[test]
fn usage_errors_exit_2() {
    let d = tmp("usage");
    assert_eq!(code(&run(&[], &d)), 2);
    assert_eq!(code(&run(&["frobnicate"], &d)), 2);
    assert_eq!(code(&run(&["verify"], &d)), 2);
    assert_eq!(code(&run(&["verify", "a.npz", "--nope"], &d)), 2);
    assert_eq!(code(&run(&["verify", "a.npz", "--sidecar"], &d)), 2);
    assert_eq!(code(&run(&["selftest", "extra"], &d)), 2);
    assert_eq!(code(&run(&["import-rec", "--rec", "x"], &d)), 2);
    assert_eq!(code(&run(&["help"], &d)), 0);
}

#[test]
fn missing_file_exits_3_and_malformed_exits_1() {
    let d = tmp("missing");
    for cmd in ["inspect", "verify"] {
        let o = run(&[cmd, "nope.npz"], &d);
        assert_eq!(code(&o), 3, "{cmd}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(o.stdout.is_empty(), "{cmd} printed a result for a file it could not read");
    }
    fs::write(d.join("bad.npz"), b"this is not a zip file at all").unwrap();
    let o = run(&["inspect", "bad.npz"], &d);
    assert_eq!(code(&o), 1);
    assert_eq!(json_of(&o)["valid"], false);
    let o = run(&["verify", "bad.npz"], &d);
    assert_eq!(code(&o), 1);
    let v = json_of(&o);
    assert_eq!(v["gates"][0]["status"], "FAIL");
    assert!(v["gates"].as_array().unwrap().iter().skip(1).all(|g| g["status"] == "NOTM"));
}

#[test]
fn selftest_exits_0_and_prints_a_valid_gate_result() {
    let d = tmp("selftest");
    let o = run(&["selftest"], &d);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stdout));
    let v = json_of(&o);
    assert_eq!(v["schema"], "gate-result/1");
    assert!(v["gates"].as_array().unwrap().iter().all(|g| g["status"] == "PASS"));
    assert_eq!(o.stdout, run(&["selftest"], &d).stdout, "self test output is deterministic");
}

#[test]
fn verify_exit_codes_follow_the_verdict() {
    let d = tmp("verify");
    let npz = fixture("rev1_physanim.npz");
    let o = run(&["verify", &npz], &d);
    assert_eq!(code(&o), 0, "WARN (carried keys) is exit 0");
    assert_eq!(json_of(&o)["gates"][9]["status"], "WARN");
    let o = run(&["verify", &npz, "--no-sidecar"], &d);
    assert_eq!(code(&o), 1, "without the sidecar parts of the file were not checked");
    let v = json_of(&o);
    assert_eq!(v["gates"][1]["status"], "NOTM");
    assert_eq!(code(&run(&["verify", &npz, "--sidecar", &fixture("rev1_physanim.json"), "--no-sidecar"], &d)), 2);
    assert_eq!(code(&run(&["verify", &fixture("object_array.npz")], &d)), 1);
    let o = run(&["inspect", &npz], &d);
    assert_eq!(code(&o), 0);
    let v = json_of(&o);
    assert_eq!((v["valid"].clone(), v["rev"].clone(), v["frames"].clone()), (true.into(), 1.into(), 12.into()));
}

#[test]
fn upgrade_writes_rev2_refuses_overwrite_and_leaves_nothing_on_failure() {
    let d = tmp("upgrade");
    let inp = fixture("rev1_physanim.npz");
    let o = run(&["upgrade", &inp, "out.npz"], &d);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(entries(&d), ["out.json", "out.npz"], "no temporary file is left behind");
    let r = json_of(&o);
    assert_eq!((r["from_rev"].clone(), r["to_rev"].clone(), r["quat_flips"].clone()), (1.into(), 2.into(), 3.into()));
    assert_eq!(code(&run(&["verify", "out.npz"], &d)), 0);
    // the result is a fixed point: upgrading it again gives the same bytes
    let first = (sha256_hex(&fs::read(d.join("out.npz")).unwrap()), sha256_hex(&fs::read(d.join("out.json")).unwrap()));
    assert_eq!(code(&run(&["upgrade", "out.npz", "again.npz"], &d)), 0);
    assert_eq!(
        (sha256_hex(&fs::read(d.join("again.npz")).unwrap()), sha256_hex(&fs::read(d.join("again.json")).unwrap())),
        first
    );
    // overwrite protection
    let o = run(&["upgrade", &inp, "out.npz"], &d);
    assert_eq!(code(&o), 3);
    assert_eq!(code(&run(&["upgrade", &inp, "out.npz", "--overwrite"], &d)), 0);
    // input and output must differ
    assert_eq!(code(&run(&["upgrade", "out.npz", "out.npz", "--overwrite"], &d)), 2);
    // a bad input produces no output files
    fs::write(d.join("bad.npz"), b"nope").unwrap();
    let before = entries(&d);
    let o = run(&["upgrade", "bad.npz", "bad_out.npz"], &d);
    assert_eq!(code(&o), 1);
    assert_eq!(entries(&d), before, "a failed upgrade must not create or change files");
    // a broken sidecar gives no output either
    fs::write(d.join("bad2.json"), b"{\"format\": \"physanim-clip\", \"rev\": 7, \"fps\": 30}").unwrap();
    let o = run(&["upgrade", &inp, "bad2_out.npz", "--sidecar", "bad2.json"], &d);
    assert_eq!(code(&o), 1);
    assert!(!d.join("bad2_out.npz").exists() && !d.join("bad2_out.json").exists());
}

#[test]
fn output_is_byte_identical_across_processes_directories_and_time() {
    let (a, b) = (tmp("det_a"), tmp("det_b"));
    let inp = fixture("rev1_physanim.npz");
    assert_eq!(code(&run(&["upgrade", &inp, "o.npz"], &a)), 0);
    // more than the 2 s resolution of a zip time stamp, so a clock-dependent writer would differ
    std::thread::sleep(std::time::Duration::from_millis(2300));
    assert_eq!(code(&run(&["upgrade", &inp, "o.npz"], &b)), 0);
    assert_eq!(fs::read(a.join("o.npz")).unwrap(), fs::read(b.join("o.npz")).unwrap(), "npz differs between processes");
    assert_eq!(
        fs::read(a.join("o.json")).unwrap(),
        fs::read(b.join("o.json")).unwrap(),
        "sidecar differs between processes"
    );
    // the deflated NumPy input gives the same output bytes as the stored one
    let c = tmp("det_c");
    fs::copy(fixture("rev1_physanim.json"), c.join("rev1_compressed.json")).unwrap();
    assert_eq!(code(&run(&["upgrade", &fixture("rev1_compressed.npz"), "o.npz"], &c)), 0);
    assert_eq!(fs::read(a.join("o.npz")).unwrap(), fs::read(c.join("o.npz")).unwrap());
    // selftest and verify output do not depend on the directory either
    assert_eq!(run(&["selftest"], &a).stdout, run(&["selftest"], &b).stdout);
    assert_eq!(run(&["verify", "o.npz"], &a).stdout, run(&["verify", "o.npz"], &b).stdout);
}

#[test]
fn import_rec_needs_the_foot_flag_decision_and_writes_a_verifiable_clip() {
    let d = tmp("rec");
    let n = 61usize;
    let mut q = Vec::new();
    for i in 0..n {
        let a = 0.05 * i as f64;
        q.extend_from_slice(&[0.01 * i as f64, 0.0, 0.9, a.cos(), 0.0, 0.0, a.sin(), 0.1 * a, 0.2 * a]);
    }
    let mut m = std::collections::BTreeMap::new();
    m.insert("qpos_A".to_string(), NpyArray::from_f64(&[n, 9], &q).unwrap());
    m.insert("t_step".to_string(), NpyArray::from_i64(&[n], &(0..n as i64).collect::<Vec<_>>()).unwrap());
    fs::write(d.join("rec.npz"), write_npz(&m).unwrap()).unwrap();
    fs::write(
        d.join("model.xml"),
        "<mujoco><worldbody><body><joint name='root' type='free'/><body><joint name='knee' axis='0 1 0'/><body><joint name='ankle'/></body></body></body></worldbody></mujoco>",
    )
    .unwrap();
    let base = ["import-rec", "--rec", "rec.npz", "--label", "A", "--model", "model.xml", "--out", "clip.npz"];
    assert_eq!(code(&run(&base, &d)), 2, "--foot-flags is required");
    let mut args = base.to_vec();
    args.extend(["--foot-flags", "none", "--stride", "20"]);
    let o = run(&args, &d);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(json_of(&o)["clip_frames"], 4);
    assert_eq!(code(&run(&["verify", "clip.npz"], &d)), 0);
    let side: Value = serde_json::from_slice(&fs::read(d.join("clip.json")).unwrap()).unwrap();
    assert_eq!(side["import"]["foot_contact_flags"], "none");
    assert_eq!(side["rev"], 2);
    // the sidecar states the hash of the .npz next to it (B6, issue 71 item 4), and the report says the same
    let npz_hash = sha256_hex(&fs::read(d.join("clip.npz")).unwrap());
    assert_eq!(side["clip_npz_sha256"], Value::String(npz_hash.clone()));
    assert_eq!(json_of(&o)["npz_sha256"], Value::String(npz_hash));
    // X02 is measured on an import-rec clip: the clip hash and the source hash both match (no NOTM left in X02) ...
    let c = run(&["check", "clip.npz", "--source", "rec.npz", "--checks", "X02,X03", "--out", "x02.json"], &d);
    let doc: Value = serde_json::from_slice(&fs::read(d.join("x02.json")).unwrap()).unwrap();
    let st = |id: &str| doc["gates"].as_array().unwrap().iter().find(|g| g["id"] == id).unwrap().clone();
    assert_eq!(st("X02")["status"], "PASS", "{}", st("X02"));
    // ... and X03 stays NOTM with its reason: there is no producer of model_digest (no MuJoCo in Rust)
    assert_eq!(st("X03")["status"], "NOTM", "{}", st("X03"));
    assert!(st("X03")["detail"]["not_measured"].to_string().contains("no model_digest"), "{}", st("X03"));
    assert_ne!(code(&c), 0, "X03 NOTM must not exit 0");
    // wrong joint count is rejected and leaves no output
    let o = run(
        &[
            "import-rec",
            "--rec",
            "rec.npz",
            "--label",
            "A",
            "--joints",
            "knee",
            "--foot-flags",
            "none",
            "--out",
            "x.npz",
        ],
        &d,
    );
    assert_eq!(code(&o), 1);
    assert!(!d.join("x.npz").exists());
    // --events: this player's hits become events of the clip; the sidecar and the report say whether they came
    fs::write(
        d.join("events.json"),
        r#"[{"tur": "kontakt", "oyuncu": "A", "t_sim": 0.05}, {"tur": "kontakt", "oyuncu": "B", "t_sim": 0.06}]"#,
    )
    .unwrap();
    args.extend(["--events", "events.json", "--overwrite"]);
    let o = run(&args, &d);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let doc = json_of(&o);
    assert_eq!(
        (doc["events"].as_str(), doc["events_kept"].as_u64(), doc["events_other_player"].as_u64()),
        (Some("imported"), Some(1), Some(1))
    );
    let side: Value = serde_json::from_slice(&fs::read(d.join("clip.json")).unwrap()).unwrap();
    assert_eq!(side["import"]["events"], "imported");
    assert_eq!(side["events"][0]["kind"], "kontakt");
    assert_eq!(code(&run(&["verify", "clip.npz"], &d)), 0, "a clip with events verifies");
    // the events file is an input: it is never overwritten by --out, and a missing one is an error without output
    let o = run(
        &[
            "import-rec",
            "--rec",
            "rec.npz",
            "--label",
            "A",
            "--joints",
            "knee,ankle",
            "--foot-flags",
            "none",
            "--events",
            "missing.json",
            "--out",
            "y.npz",
        ],
        &d,
    );
    assert_ne!(code(&o), 0);
    assert!(!d.join("y.npz").exists());
    let o = run(
        &[
            "import-rec",
            "--rec",
            "rec.npz",
            "--label",
            "A",
            "--joints",
            "knee,ankle",
            "--foot-flags",
            "none",
            "--events",
            "events.json",
            "--out",
            "events.json",
            "--overwrite",
        ],
        &d,
    );
    assert_ne!(code(&o), 0, "the output may not be the events file");
    assert!(fs::read_to_string(d.join("events.json")).unwrap().contains("kontakt"));
}

#[test]
fn a_written_clip_from_the_library_verifies_clean() {
    let d = tmp("lib");
    let (npz, js) = write_clip(&synthetic_clip(8, 2, false, false).unwrap()).unwrap();
    fs::write(d.join("c.npz"), &npz).unwrap();
    fs::write(d.join("c.json"), &js).unwrap();
    let o = run(&["verify", "c.npz"], &d);
    assert_eq!(code(&o), 0);
    assert_eq!(json_of(&o)["gates"][9]["status"], "PASS");
    // flip one payload byte: exit 1 and V01 names the container
    let mut bad = npz.clone();
    bad[200] ^= 0x10;
    fs::write(d.join("bad.npz"), &bad).unwrap();
    fs::copy(d.join("c.json"), d.join("bad.json")).unwrap();
    let o = run(&["verify", "bad.npz"], &d);
    assert_eq!(code(&o), 1);
    assert_eq!(json_of(&o)["gates"][0]["status"], "FAIL");
}

fn copy_fixture(d: &Path, from: &str, to: &str) {
    fs::copy(fixture(from), d.join(to)).unwrap();
}

#[test]
fn an_output_never_replaces_an_input() {
    let d = tmp("noclobber");
    fs::create_dir_all(d.join("sub")).unwrap();
    copy_fixture(&d, "rev1_physanim.npz", "a.npz");
    copy_fixture(&d, "rev1_physanim.json", "a.json");
    let (npz, side) = (fs::read(d.join("a.npz")).unwrap(), fs::read(d.join("a.json")).unwrap());
    // verify --out: the .npz and the sidecar, under three spellings of the same path
    for out in ["a.npz", "./a.npz", "sub/../a.npz", "a.json", "./a.json"] {
        let o = run(&["verify", "a.npz", "--out", out, "--overwrite"], &d);
        assert_eq!(code(&o), 2, "{out}: {}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(fs::read(d.join("a.npz")).unwrap(), npz, "{out}");
        assert_eq!(fs::read(d.join("a.json")).unwrap(), side, "{out}");
    }
    // upgrade: the output's sidecar name is the input's sidecar
    copy_fixture(&d, "rev1_physanim.json", "b.json");
    let o = run(&["upgrade", "a.npz", "b.npz", "--sidecar", "b.json", "--overwrite"], &d);
    assert_eq!(code(&o), 2, "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(fs::read(d.join("b.json")).unwrap(), side);
    assert!(!d.join("b.npz").exists());
    // import-rec: the record and the model
    let n = 20usize;
    let q: Vec<f64> = (0..n).flat_map(|i| [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.01 * i as f64]).collect();
    let mut m = std::collections::BTreeMap::new();
    m.insert("qpos_A".to_string(), NpyArray::from_f64(&[n, 8], &q).unwrap());
    m.insert("t_step".to_string(), NpyArray::from_i64(&[n], &(0..n as i64).collect::<Vec<_>>()).unwrap());
    let rec = write_npz(&m).unwrap();
    fs::write(d.join("rec.npz"), &rec).unwrap();
    fs::write(
        d.join("m.json"),
        "<mujoco><worldbody><body><freejoint/><body><joint name='knee'/></body></body></worldbody></mujoco>",
    )
    .unwrap();
    let model = fs::read(d.join("m.json")).unwrap();
    for (out, model_arg) in [("rec.npz", "m.json"), ("m.npz", "m.json")] {
        let o = run(
            &[
                "import-rec",
                "--rec",
                "rec.npz",
                "--label",
                "A",
                "--model",
                model_arg,
                "--foot-flags",
                "none",
                "--out",
                out,
                "--overwrite",
            ],
            &d,
        );
        assert_eq!(code(&o), 2, "{out}: {}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(fs::read(d.join("rec.npz")).unwrap(), rec);
        assert_eq!(fs::read(d.join("m.json")).unwrap(), model);
    }
}

#[test]
fn a_failed_pair_write_leaves_no_temporary_files_and_names_what_was_replaced() {
    let d = tmp("pair");
    // the sidecar target is a directory, so the second rename cannot succeed
    fs::create_dir_all(d.join("o.json")).unwrap();
    let o = run(&["upgrade", &fixture("rev1_physanim.npz"), "o.npz", "--overwrite"], &d);
    assert_eq!(code(&o), 3, "{}", String::from_utf8_lossy(&o.stderr));
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(err.contains("already replaced"), "{err}");
    assert!(entries(&d).iter().all(|e| !e.contains("mjbx-tmp")), "{:?}", entries(&d));
}

#[test]
fn bytes_after_the_end_record_exit_1() {
    let d = tmp("trailing");
    let mut z = fs::read(fixture("rev1_physanim.npz")).unwrap();
    z.extend_from_slice(&[0u8; 100]);
    fs::write(d.join("t.npz"), &z).unwrap();
    let o = run(&["verify", "t.npz", "--no-sidecar"], &d);
    assert_eq!(code(&o), 1);
    assert!(String::from_utf8_lossy(&o.stdout).contains("bytes follow"));
}

#[cfg(windows)]
#[test]
fn an_output_spelled_through_the_admin_share_never_replaces_an_input() {
    let d = tmp("unc");
    let n = 20usize;
    let q: Vec<f64> = (0..n).flat_map(|i| [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.01 * i as f64]).collect();
    let mut m = std::collections::BTreeMap::new();
    m.insert("qpos_A".to_string(), NpyArray::from_f64(&[n, 8], &q).unwrap());
    m.insert("t_step".to_string(), NpyArray::from_i64(&[n], &(0..n as i64).collect::<Vec<_>>()).unwrap());
    let rec = write_npz(&m).unwrap();
    fs::write(d.join("rec.npz"), &rec).unwrap();
    fs::write(
        d.join("model.xml"),
        "<mujoco><worldbody><body><freejoint/><body><joint name='knee'/></body></body></worldbody></mujoco>",
    )
    .unwrap();
    let s = d.canonicalize().unwrap().to_string_lossy().trim_start_matches(r"\\?\").to_string();
    let drive = s.chars().next().unwrap();
    let rest = &s[2..];
    let spellings = [
        format!(r"\\localhost\{drive}${rest}\rec.npz"),
        format!(r"\\?\UNC\localhost\{drive}${rest}\rec.npz"),
        format!(r"\\?\{s}\rec.npz"),
    ];
    let mut tried = 0;
    for out in &spellings {
        if !Path::new(out).exists() {
            eprintln!("skipped {out}: the share is not reachable on this machine");
            continue;
        }
        tried += 1;
        let o = run(
            &[
                "import-rec",
                "--rec",
                "rec.npz",
                "--label",
                "A",
                "--model",
                "model.xml",
                "--foot-flags",
                "none",
                "--out",
                out,
                "--overwrite",
            ],
            &d,
        );
        assert_eq!(code(&o), 2, "{out}: {}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(fs::read(d.join("rec.npz")).unwrap(), rec, "{out}");
    }
    eprintln!("{tried} of {} spellings were reachable", spellings.len());
}

// ------------------------------------------------------------------------------------------ mjbx check

fn scene_text(map_new: i64) -> String {
    format!(
        r#"{{"schema": "mjbx-scene/1", "blender": "5.0.0",
            "scene": {{"name": "S", "fps": 30, "fps_base": 1.0, "frame_start": 1, "frame_end": 8,
                       "frame_current": 1, "frame_map_old": 1, "frame_map_new": {map_new}}},
            "markers": [], "armatures": [], "empties": [], "animation_data": [], "actions": []}}"#
    )
}

fn check_dir(name: &str) -> PathBuf {
    let d = tmp(name);
    let (npz, js) = write_clip(&synthetic_clip(8, 2, false, false).unwrap()).unwrap();
    fs::write(d.join("c.npz"), npz).unwrap();
    fs::write(d.join("c.json"), js).unwrap();
    fs::write(d.join("scene.json"), scene_text(1)).unwrap();
    d
}

#[test]
fn check_with_no_companions_is_not_a_pass_and_prints_gate_result_1() {
    let d = check_dir("check-bare");
    let o = run(&["check", "c.npz"], &d);
    assert_eq!(code(&o), 1, "{}", String::from_utf8_lossy(&o.stderr));
    let doc = json_of(&o);
    assert_eq!(doc["schema"], "gate-result/1");
    assert_eq!(doc["tool"], "mjbx check");
    let gates = doc["gates"].as_array().unwrap();
    assert_eq!(gates.len(), 10);
    assert!(gates.iter().all(|g| g["status"] != "PASS" || g["id"] == "X06"), "{doc}");
    for g in gates {
        let c = &g["detail"]["coverage"];
        if g["status"] == "PASS" {
            assert_eq!(c["compared"], c["total"]);
        }
    }
    // the same clip is synthetic: that is its own finding
    assert_eq!(gates.iter().find(|g| g["id"] == "X10").unwrap()["status"], "FAIL");
}

#[test]
fn check_runs_only_the_requested_gates_and_derives_the_exit_code_from_them() {
    let d = check_dir("check-x09");
    let o = run(&["check", "c.npz", "--checks", "X09", "--scene", "scene.json"], &d);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stdout));
    let doc = json_of(&o);
    assert_eq!(doc["gates"].as_array().unwrap().len(), 1);
    assert_eq!(doc["gates"][0]["status"], "PASS");
    assert!(doc["inputs"].as_object().unwrap().contains_key("scene.json"));
    fs::write(d.join("scene.json"), scene_text(2)).unwrap();
    let o = run(&["check", "c.npz", "--checks", "X09", "--scene", "scene.json"], &d);
    assert_eq!(code(&o), 1);
    assert_eq!(json_of(&o)["gates"][0]["status"], "FAIL");
    // the same gate without its scene is NOTM, exit 1
    let o = run(&["check", "c.npz", "--checks", "X09"], &d);
    assert_eq!(code(&o), 1);
    assert_eq!(json_of(&o)["gates"][0]["status"], "NOTM");
}

#[test]
fn check_usage_and_strict_inputs() {
    let d = check_dir("check-usage");
    assert_eq!(code(&run(&["check"], &d)), 2);
    assert_eq!(code(&run(&["check", "c.npz", "--nope"], &d)), 2);
    assert_eq!(code(&run(&["check", "c.npz", "--checks", "X11"], &d)), 2);
    assert_eq!(code(&run(&["check", "c.npz", "--checks", "X01,X01"], &d)), 2);
    assert_eq!(code(&run(&["check", "c.npz", "--scene"], &d)), 2);
    assert_eq!(code(&run(&["check", "c.npz", "--scene", "missing.json"], &d)), 3);
    fs::write(d.join("bad.json"), scene_text(1).replace("fps_base", "fps_bass")).unwrap();
    let o = run(&["check", "c.npz", "--scene", "bad.json"], &d);
    assert_eq!(code(&o), 1);
    assert!(String::from_utf8_lossy(&o.stderr).contains("unknown field"));
    assert!(o.stdout.is_empty(), "no partial output on a rejected input");
}

#[test]
fn check_never_replaces_an_input_with_its_report() {
    let d = check_dir("check-out");
    let before = fs::read(d.join("scene.json")).unwrap();
    for target in ["scene.json", "c.npz", "c.json", "./scene.json", "sub/../scene.json"] {
        fs::create_dir_all(d.join("sub")).unwrap();
        let o = run(&["check", "c.npz", "--scene", "scene.json", "--out", target, "--overwrite"], &d);
        assert_eq!(code(&o), 2, "{target}: {}", String::from_utf8_lossy(&o.stderr));
    }
    assert_eq!(fs::read(d.join("scene.json")).unwrap(), before);
    let o = run(&["check", "c.npz", "--checks", "X09", "--scene", "scene.json", "--out", "r.json"], &d);
    assert_eq!(code(&o), 0);
    assert!(o.stdout.is_empty());
    assert_eq!(
        json_of(&Output { stdout: fs::read(d.join("r.json")).unwrap(), ..o.clone() })["schema"],
        "gate-result/1"
    );
    // an existing report needs --overwrite
    let o = run(&["check", "c.npz", "--checks", "X09", "--scene", "scene.json", "--out", "r.json"], &d);
    assert_eq!(code(&o), 3);
}

#[test]
fn check_output_is_byte_identical_across_runs() {
    let d = check_dir("check-det");
    let a = run(&["check", "c.npz", "--scene", "scene.json"], &d);
    let b = run(&["check", "c.npz", "--scene", "scene.json"], &d);
    assert_eq!(a.stdout, b.stdout);
    assert!(!a.stdout.is_empty());
}

fn sample_request() -> Value {
    // two keys one 30 fps frame apart (21 samples on the 600 Hz grid), one hinge, one contact column
    let q0 = [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.0];
    let q1 = [0.1, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.3];
    let data: Vec<f64> = q0.iter().chain(q1.iter()).copied().collect();
    serde_json::json!({
        "t0": 0.0, "n": 21, "key_t": [0.0, 1.0 / 30.0],
        "key_q": {"rows": 2, "cols": 8, "data": data},
        "tangent": "bessel", "qvel_fc_limit": false,
        "contact_flags": {"rows": 21, "cols": 1, "data": vec![true; 21]},
        "contact_names": ["foot"],
        "meta": {"joint_names": ["h1"], "model_profile": {"legs": "athlete", "ranges": "tennis"},
                 "model_digest": null, "clip_sha256": null, "pad_s": {"pre": 0.0, "post": 0.0},
                 "sim_time_of_clip_zero_s": 0.0}
    })
}

#[test]
fn sample_writes_the_sampled_json_and_refuses_bad_requests() {
    let d = tmp("sample");
    let req = d.join("req.json");
    fs::write(&req, sample_request().to_string()).unwrap();
    // stdout form
    let o = run(&["sample", "req.json"], &d);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    let doc = json_of(&o);
    assert_eq!(doc["meta"]["source"], "mjbx-sample");
    assert_eq!(doc["q"]["rows"], 21);
    // --out writes the same bytes; a second write needs --overwrite
    let o2 = run(&["sample", "req.json", "--out", "out.json"], &d);
    assert_eq!(code(&o2), 0);
    assert_eq!(fs::read(d.join("out.json")).unwrap(), o.stdout);
    assert_ne!(code(&run(&["sample", "req.json", "--out", "out.json"], &d)), 0);
    assert_eq!(code(&run(&["sample", "req.json", "--out", "out.json", "--overwrite"], &d)), 0);
    // the output may not be the request
    assert_eq!(code(&run(&["sample", "req.json", "--out", "req.json", "--overwrite"], &d)), 2);
    // a sampler refusal (non-unit quaternion) is exit 1 and writes nothing
    let mut bad = sample_request();
    bad["key_q"]["data"][3] = serde_json::json!(1.05);
    fs::write(d.join("bad.json"), bad.to_string()).unwrap();
    let ob = run(&["sample", "bad.json", "--out", "bad_out.json"], &d);
    assert_eq!(code(&ob), 1);
    assert!(String::from_utf8_lossy(&ob.stderr).contains("sampler error"), "{}", String::from_utf8_lossy(&ob.stderr));
    assert!(!d.join("bad_out.json").exists());
    // an unknown key is refused (deny_unknown_fields), a missing file is exit 3, usage is exit 2
    let mut typo = sample_request();
    typo["strict_span"] = serde_json::json!([]);
    fs::write(d.join("typo.json"), typo.to_string()).unwrap();
    assert_eq!(code(&run(&["sample", "typo.json"], &d)), 1);
    assert_eq!(code(&run(&["sample", "missing.json"], &d)), 3);
    assert_eq!(code(&run(&["sample"], &d)), 2);
}

#[test]
fn sample_refuses_overflowing_shapes_without_a_panic() {
    // key_q {rows: 2, cols: 2^63, data: []}: rows * cols wraps to 0 in release arithmetic; it must be a clean refusal
    let d = tmp("sample_overflow");
    let mut r = sample_request();
    r["key_t"] = serde_json::json!([0.0, 0.5]);
    r["key_q"] = serde_json::json!({"rows": 2, "cols": 9223372036854775808u64, "data": []});
    fs::write(d.join("ov.json"), r.to_string()).unwrap();
    let o = run(&["sample", "ov.json", "--out", "ov_out.json"], &d);
    assert_eq!(code(&o), 1, "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!String::from_utf8_lossy(&o.stderr).contains("internal error"), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!d.join("ov_out.json").exists());
    // the same for the contact-flag matrix: n * columns wraps
    let mut c = sample_request();
    c["n"] = serde_json::json!(9223372036854775808u64);
    c["contact_flags"] = serde_json::json!({"rows": 9223372036854775808u64, "cols": 2, "data": []});
    fs::write(d.join("ov2.json"), c.to_string()).unwrap();
    let o2 = run(&["sample", "ov2.json", "--out", "ov2_out.json"], &d);
    assert_eq!(code(&o2), 1, "{}", String::from_utf8_lossy(&o2.stderr));
    assert!(!String::from_utf8_lossy(&o2.stderr).contains("internal error"));
}

// ------------------------------------------------------------------------------------------ #67 items 1 and 7

#[test]
fn check_scene_frame_start_is_compared_with_the_scene_and_never_a_pass() {
    // a sim clip applied to Blender: no scene_frame_start in its sidecar, the caller says where the scene starts
    let d = check_dir("check-frame-start");
    let x04 = |extra: &[&str]| {
        let mut a = vec!["check", "c.npz", "--checks", "X04", "--scene", "scene.json"];
        a.extend_from_slice(extra);
        let o = run(&a, &d);
        (code(&o), if o.stdout.is_empty() { Value::Null } else { json_of(&o) }, o)
    };
    let not_measured = |doc: &Value| doc["gates"][0]["detail"]["not_measured"].to_string();
    // without the option the start is not compared, and the gate says so
    let (c0, doc, _) = x04(&[]);
    assert_eq!((c0, doc["gates"][0]["status"].as_str()), (1, Some("NOTM")));
    assert!(not_measured(&doc).contains("--scene-frame-start was not given"), "{doc}");
    // the right start compares it (the gap about the start is gone) and the flags keep the gate NOTM, never PASS
    let (c1, doc, _) = x04(&["--scene-frame-start", "1"]);
    assert_eq!((c1, doc["gates"][0]["status"].as_str()), (1, Some("NOTM")));
    assert!(!not_measured(&doc).contains("scene start was not compared"), "{doc}");
    assert_eq!(doc["gates"][0]["detail"]["scene_frame_start_source"], "--scene-frame-start");
    // the wrong start is a FAIL
    let (c2, doc, _) = x04(&["--scene-frame-start", "2"]);
    assert_eq!((c2, doc["gates"][0]["status"].as_str()), (1, Some("FAIL")));
    assert!(doc["gates"][0]["detail"]["failed"].to_string().contains("starts at 1"), "{doc}");
    let (c3, doc, _) = x04(&["--scene-frame-start", "-3"]);
    assert_eq!((c3, doc["gates"][0]["status"].as_str()), (1, Some("FAIL")));
    // not a whole number: usage error, no document
    for bad in ["abc", "1.5", "", "0x1", "9223372036854775808"] {
        let (c, _, o) = x04(&["--scene-frame-start", bad]);
        assert_eq!(c, 2, "{bad:?}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(o.stdout.is_empty(), "{bad:?}");
    }
    // the option is given but X04 does not run (or there is no scene): a note on stderr, the exit code is the gate's
    let note = "--scene-frame-start only matters to gate X04";
    let o = run(&["check", "c.npz", "--checks", "X09", "--scene", "scene.json", "--scene-frame-start", "5"], &d);
    assert!(String::from_utf8_lossy(&o.stderr).contains(note), "{}", String::from_utf8_lossy(&o.stderr));
    let o = run(&["check", "c.npz", "--checks", "X04", "--scene-frame-start", "5"], &d);
    assert!(String::from_utf8_lossy(&o.stderr).contains(note), "{}", String::from_utf8_lossy(&o.stderr));
    // used: no note
    let (_, _, o) = x04(&["--scene-frame-start", "1"]);
    assert!(!String::from_utf8_lossy(&o.stderr).contains(note), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(code(&run(&["check", "c.npz", "--scene-frame-start"], &d)), 2);
    assert_eq!(code(&run(&["check", "c.npz", "--scene-frame-start", "1", "--scene-frame-start", "1"], &d)), 2);
}

#[cfg(not(feature = "test-hooks"))]
#[test]
fn the_panic_hook_is_not_in_a_build_without_the_feature() {
    // the switch exists only with `--features test-hooks`: a default build (debug or release) ignores the variable
    let d = check_dir("no-hook");
    let o = exe().args(["selftest"]).env("MJBX_FORCE_PANIC_FOR_TEST", "1").current_dir(&d).output().unwrap();
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
    assert!(!String::from_utf8_lossy(&o.stderr).contains("internal error"));
    let bin = fs::read(env!("CARGO_BIN_EXE_mjbx")).unwrap();
    assert!(!bin.windows(24).any(|w| w == b"MJBX_FORCE_PANIC_FOR_TEST"), "the binary carries the switch name");
}

#[cfg(feature = "test-hooks")]
#[test]
fn a_forced_panic_exits_4_with_one_line_and_no_stdout() {
    // `run` panics when MJBX_FORCE_PANIC_FOR_TEST is set (feature `test-hooks`); the guard in `main` must turn it into exit 4
    let d = check_dir("forced-panic");
    for args in [vec!["check", "c.npz"], vec!["selftest"], vec![]] {
        let o = exe().args(&args).env("MJBX_FORCE_PANIC_FOR_TEST", "1").current_dir(&d).output().unwrap();
        assert_eq!(code(&o), 4, "{args:?}: {}", String::from_utf8_lossy(&o.stderr));
        assert!(o.stdout.is_empty(), "{args:?}: nothing may reach stdout");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains("mjbx: internal error"), "{err}");
        assert_eq!(err.trim().lines().count(), 1, "one stderr line: {err}");
    }
    // the hook is inert without the variable
    assert_eq!(code(&run(&["selftest", "extra"], &d)), 2);
}

// ------------------------------------------------------------------------------------------ #67 item 5

const RANGE_MODEL: &str = "<mujoco><compiler angle='radian'/><worldbody><body><freejoint/><body><joint name='knee' range='-1 1.5'/>\
    <body><joint name='hip' range='-0.5 0.5'/></body></body></body></worldbody></mujoco>";

fn import_dir(name: &str, model: &str) -> PathBuf {
    let d = tmp(name);
    let n = 20usize;
    let q: Vec<f64> = (0..n).flat_map(|i| [0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.01 * i as f64, 0.0]).collect();
    let mut m = std::collections::BTreeMap::new();
    m.insert("qpos_A".to_string(), NpyArray::from_f64(&[n, 9], &q).unwrap());
    m.insert("t_step".to_string(), NpyArray::from_i64(&[n], &(0..n as i64).collect::<Vec<_>>()).unwrap());
    fs::write(d.join("rec.npz"), write_npz(&m).unwrap()).unwrap();
    fs::write(d.join("model.xml"), model).unwrap();
    d
}

fn import(d: &Path, rig: &[&str]) {
    let mut a = vec!["import-rec", "--rec", "rec.npz", "--label", "A"];
    a.extend_from_slice(rig);
    a.extend_from_slice(&["--foot-flags", "none", "--out", "clip.npz", "--overwrite"]);
    let o = run(&a, d);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stderr));
}

fn x01(d: &Path, model: &str) -> (i32, Value) {
    let o = run(&["check", "clip.npz", "--checks", "X01", "--model", model], d);
    (code(&o), json_of(&o))
}

#[test]
fn import_rec_writes_the_model_ranges_and_x01_measures_them() {
    let d = import_dir("import-ranges", RANGE_MODEL);
    import(&d, &["--model", "model.xml"]);
    let side: Value = serde_json::from_slice(&fs::read(d.join("clip.json")).unwrap()).unwrap();
    assert_eq!(side["joint_ranges"], serde_json::json!({"knee": [-1.0, 1.5], "hip": [-0.5, 0.5]}));
    assert_eq!(side["import"]["joint_ranges"]["written"], serde_json::json!(["hip", "knee"]));
    assert!(side["import"]["joint_ranges"]["model_sha256"].as_str().is_some_and(|h| h.len() == 64), "{side}");
    // the clip ranges were copied from this very model: comparing them with it measures nothing, so X01 is NOTM, never PASS
    let (c, doc) = x01(&d, "model.xml");
    assert_eq!((c, doc["gates"][0]["status"].as_str()), (1, Some("NOTM")), "{doc}");
    assert_eq!(doc["gates"][0]["detail"]["coverage"], serde_json::json!({"compared": 0, "total": 2}));
    assert!(doc["gates"][0]["detail"]["not_measured"].to_string().contains("copied from an MJCF model"), "{doc}");
    // a copy of the import model (a comment added, or CRLF line ends) agrees by construction: NOTM too, never PASS
    for (name, text) in
        [("copy.xml", format!("<!-- another file -->{RANGE_MODEL}")), ("crlf.xml", RANGE_MODEL.replace('\n', "\r\n"))]
    {
        fs::write(d.join(name), text).unwrap();
        let (c, doc) = x01(&d, name);
        assert_eq!((c, doc["gates"][0]["status"].as_str()), (1, Some("NOTM")), "{name}: {doc}");
        assert_eq!(doc["gates"][0]["detail"]["coverage"], serde_json::json!({"compared": 0, "total": 2}));
    }
    // another model with a different range: FAIL
    fs::write(d.join("other.xml"), RANGE_MODEL.replace("-1 1.5", "-1 1.6")).unwrap();
    let (c, doc) = x01(&d, "other.xml");
    assert_eq!((c, doc["gates"][0]["status"].as_str()), (1, Some("FAIL")), "{doc}");
    assert!(doc["gates"][0]["detail"]["failed"].to_string().contains("knee"), "{doc}");
}

#[test]
fn import_rec_without_a_range_to_write_leaves_x01_not_measured() {
    // an unlimited hinge has no range: nothing is written for it, X01 says so (NOTM), the limited one is still compared
    let d = import_dir("import-unlimited", &RANGE_MODEL.replace("range='-0.5 0.5'", "limited='false'"));
    import(&d, &["--model", "model.xml"]);
    let side: Value = serde_json::from_slice(&fs::read(d.join("clip.json")).unwrap()).unwrap();
    assert_eq!(side["joint_ranges"], serde_json::json!({"knee": [-1.0, 1.5]}));
    assert_eq!(side["import"]["joint_ranges"]["unlimited"], serde_json::json!(["hip"]));
    fs::write(
        d.join("copy.xml"),
        format!("<!-- another file -->{}", RANGE_MODEL.replace("range='-0.5 0.5'", "limited='false'")),
    )
    .unwrap();
    let (c, doc) = x01(&d, "copy.xml");
    assert_eq!((c, doc["gates"][0]["status"].as_str()), (1, Some("NOTM")), "{doc}");
    assert_eq!(doc["gates"][0]["detail"]["coverage"], serde_json::json!({"compared": 0, "total": 2}));
    // --joints (no model): no range at all, X01 NOTM, no joint_ranges key
    let d = import_dir("import-joints", RANGE_MODEL);
    import(&d, &["--joints", "knee,hip"]);
    let side: Value = serde_json::from_slice(&fs::read(d.join("clip.json")).unwrap()).unwrap();
    assert!(side.get("joint_ranges").is_none(), "{side}");
    let (c, doc) = x01(&d, "model.xml");
    assert_eq!((c, doc["gates"][0]["status"].as_str()), (1, Some("NOTM")), "{doc}");
    assert_eq!(doc["gates"][0]["detail"]["coverage"], serde_json::json!({"compared": 0, "total": 2}));
}
