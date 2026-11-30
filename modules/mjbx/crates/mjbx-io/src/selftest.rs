//! `mjbx selftest`: positive controls (good data is accepted and written identically) and negative
//! controls (each guard rejects the bad input it exists for, at the stage it belongs to).
//!
//! A negative control that is accepted, or rejected at the wrong stage, fails its gate. So removing a guard
//! from the reader turns the self test red, which is what makes a green self test mean something.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::clipfile::{ClipFile, arrays_of, read_clip, sidecar_of, upgrade_to_rev2, write_clip};
use crate::error::{Class, Stage};
use crate::gate::{Gate, GateDoc, Status};
use crate::json;
use crate::limits::Limits;
use crate::npy::{NpyArray, write_npy};
use crate::npz::{sha256_hex, write_npz, zip_stored};
use crate::synth::{fixture_bytes, synthetic_clip};
use crate::verify::{VerifyInput, verify};

/// Tool name written into the document.
pub const TOOL: &str = "mjbx selftest";

struct Case {
    name: &'static str,
    npz: Vec<u8>,
    sidecar: Option<Vec<u8>>,
    limits: Limits,
    /// Expected stage of the rejection.
    stage: Stage,
    /// Expected class, when it matters.
    class: Option<Class>,
}

fn case(name: &'static str, stage: Stage, npz: Vec<u8>, sidecar: Option<String>) -> Case {
    Case { name, npz, sidecar: sidecar.map(String::into_bytes), limits: Limits::default(), stage, class: None }
}

/// An `.npy` image with an arbitrary header dict text (padded the way NumPy pads) and payload.
fn npy_raw(dict: &str, payload: &[u8]) -> Vec<u8> {
    let mut h = dict.to_string();
    let pad = 64 - ((10 + h.len() + 1) % 64);
    h.push_str(&" ".repeat(pad));
    h.push('\n');
    let mut v = b"\x93NUMPY\x01\x00".to_vec();
    v.extend_from_slice(&(h.len() as u16).to_le_bytes());
    v.extend_from_slice(h.as_bytes());
    v.extend_from_slice(payload);
    v
}

fn one_entry(npy: Vec<u8>) -> Vec<u8> {
    zip_stored(&[("a.npy".to_string(), npy)]).unwrap_or_default()
}

fn mutated(cf: &ClipFile, f: impl FnOnce(&mut BTreeMap<String, NpyArray>)) -> Vec<u8> {
    let mut a = arrays_of(cf).unwrap_or_default();
    f(&mut a);
    write_npz(&a).unwrap_or_default()
}

fn text_with(cf: &ClipFile, f: impl FnOnce(&mut serde_json::Map<String, Value>)) -> String {
    let mut v = sidecar_of(cf).unwrap_or(Value::Null);
    if let Value::Object(m) = &mut v {
        f(m);
    }
    json::dumps(&v)
}

fn run_cases(id: &str, name: &str, cases: Vec<Case>) -> Gate {
    let mut rows = Vec::new();
    let mut bad = 0usize;
    for c in &cases {
        let got = read_clip(&c.npz, c.sidecar.as_deref(), &c.limits);
        let (ok, shown) = match &got {
            Ok(_) => (false, "accepted".to_string()),
            Err(e) => (
                e.stage == c.stage && c.class.is_none_or(|k| k == e.class),
                format!("{:?}/{:?}: {}", e.stage, e.class, e.msg),
            ),
        };
        if !ok {
            bad += 1;
        }
        rows.push(json!({"case": c.name, "expected_stage": format!("{:?}", c.stage), "ok": ok, "result": shown}));
    }
    let status = if bad == 0 && !cases.is_empty() { Status::Pass } else { Status::Fail };
    let mut g = Gate::measured(id, name, status, (cases.len() - bad) as f64)
        .rule("every case rejected at its stage")
        .with("cases", Value::Array(rows));
    g.threshold = Some(format!("{} of {} cases rejected at the expected stage", cases.len(), cases.len()));
    g
}

/// Run the self test and report it as `gate-result/1`.
pub fn selftest() -> GateDoc {
    let mut gates = Vec::new();
    let lim = Limits::default();

    let (good2, good1) = match (synthetic_clip(8, 2, false, false), synthetic_clip(8, 1, true, true)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => {
            gates.push(
                Gate::new("T01", "synthetic clips can be built", Status::Fail).with("error", json!(e.to_string())),
            );
            return GateDoc {
                tool: TOOL.into(),
                tool_version: crate::verify::VERSION.into(),
                inputs: BTreeMap::new(),
                gates,
            };
        }
    };
    let Ok((npz2, js2)) = write_clip(&good2) else {
        gates.push(Gate::new("T01", "synthetic rev 2 clip can be written", Status::Fail));
        return GateDoc {
            tool: TOOL.into(),
            tool_version: crate::verify::VERSION.into(),
            inputs: BTreeMap::new(),
            gates,
        };
    };
    let Ok((npz1, js1)) = fixture_bytes(&good1) else {
        gates.push(Gate::new("T01", "synthetic rev 1 clip can be built", Status::Fail));
        return GateDoc {
            tool: TOOL.into(),
            tool_version: crate::verify::VERSION.into(),
            inputs: BTreeMap::new(),
            gates,
        };
    };

    // ---- positive controls
    let again = read_clip(&npz2, Some(js2.as_bytes()), &lim).and_then(|c| write_clip(&c));
    let t01 = matches!(&again, Ok((n, j)) if *n == npz2 && *j == js2);
    gates.push(
        Gate::new("T01", "rev 2 write, read, write is byte-identical", if t01 { Status::Pass } else { Status::Fail })
            .value(json!(npz2.len()))
            .with("npz_sha256", json!(sha256_hex(&npz2)))
            .with("sidecar_sha256", json!(sha256_hex(js2.as_bytes()))),
    );
    let v2 = verify(
        &VerifyInput {
            npz_name: "synthetic_rev2.npz",
            npz: &npz2,
            sidecar_name: Some("synthetic_rev2.json"),
            sidecar: Some(js2.as_bytes()),
        },
        &lim,
    );
    let v1 = verify(
        &VerifyInput {
            npz_name: "synthetic_rev1.npz",
            npz: &npz1,
            sidecar_name: Some("synthetic_rev1.json"),
            sidecar: Some(js1.as_bytes()),
        },
        &lim,
    );
    let st = |d: &GateDoc| d.overall();
    let t02 =
        st(&v2) == Status::Pass && matches!(st(&v1), Status::Pass | Status::Warn) && v1.gates[7].status == Status::Pass;
    gates.push(
        Gate::new(
            "T02",
            "verify accepts a good rev 2 and a good rev 1 clip",
            if t02 { Status::Pass } else { Status::Fail },
        )
        .with("rev2_overall", json!(st(&v2).as_str()))
        .with("rev1_overall", json!(st(&v1).as_str()))
        .with("rev1_upgrade_flips", v1.gates[7].value.clone().unwrap_or(Value::Null)),
    );
    let upg = read_clip(&npz1, Some(js1.as_bytes()), &lim).and_then(|c| upgrade_to_rev2(&c));
    let w1 = upg.as_ref().ok().map(|(c, _)| write_clip(c));
    let w2 = upg.as_ref().ok().map(|(c, _)| write_clip(c));
    let t03 = matches!((&w1, &w2), (Some(Ok(a)), Some(Ok(b))) if a == b)
        && *w1.as_ref().and_then(|r| r.as_ref().ok()).map(|(n, _)| n.len()).as_ref().unwrap_or(&0) > 0;
    gates.push(Gate::new(
        "T03",
        "an upgraded clip writes the same bytes twice",
        if t03 { Status::Pass } else { Status::Fail },
    ));

    // ---- negative controls: container
    let flip_at = 30 + "contact_frame.npy".len() + 130;
    let mut crc = npz2.clone();
    if let Some(b) = crc.get_mut(flip_at) {
        *b ^= 0x40;
    }
    let mut trunc = npz2.clone();
    trunc.truncate(trunc.len() - 10);
    let f8 = NpyArray::from_f64(&[1], &[1.0]).and_then(|a| write_npy(&a)).unwrap_or_default();
    let dup = zip_stored(&[("a.npy".to_string(), f8.clone()), ("a.npy".to_string(), f8.clone())]).unwrap_or_default();
    gates.push(run_cases(
        "T04",
        "container damage is rejected",
        vec![
            case("empty file", Stage::Container, vec![], None),
            case("random bytes", Stage::Container, (0..200u32).map(|i| (i * 37 % 251) as u8).collect(), None),
            case("truncated archive", Stage::Container, trunc, Some(js2.clone())),
            case("flipped payload byte (CRC)", Stage::Container, crc, Some(js2.clone())),
            case("duplicate entry name", Stage::Container, dup, None),
            case(
                "entry is not .npy",
                Stage::Container,
                zip_stored(&[("a.txt".to_string(), f8.clone())]).unwrap_or_default(),
                None,
            ),
            case(
                "entry name with a path",
                Stage::Container,
                zip_stored(&[("../a.npy".to_string(), f8.clone())]).unwrap_or_default(),
                None,
            ),
            case(
                "directory entry",
                Stage::Container,
                zip_stored(&[("d/".to_string(), vec![])]).unwrap_or_default(),
                None,
            ),
        ],
    ));

    // ---- npy level
    let hdr = |d: &str, s: &str, f: &str| format!("{{'descr': '{d}', 'fortran_order': {f}, 'shape': {s}, }}");
    let p8 = [0u8; 8];
    let mut trailing = f8.clone();
    trailing.extend_from_slice(&[0, 0]);
    let mut bad_version = f8.clone();
    bad_version[6] = 9;
    let mut bad_magic = f8.clone();
    bad_magic[0] = 0;
    gates.push(run_cases(
        "T05",
        "npy damage is rejected",
        vec![
            case("bad magic", Stage::Container, one_entry(bad_magic), None),
            case("format version 9.0", Stage::Container, one_entry(bad_version), None),
            case("payload truncated", Stage::Container, one_entry(npy_raw(&hdr("<f8", "(2,)", "False"), &p8)), None),
            case("payload has trailing bytes", Stage::Container, one_entry(trailing), None),
            case("object dtype (pickle)", Stage::Container, one_entry(npy_raw(&hdr("|O", "(1,)", "False"), &p8)), None),
            case("big-endian dtype", Stage::Container, one_entry(npy_raw(&hdr(">f8", "(1,)", "False"), &p8)), None),
            case("fortran order", Stage::Container, one_entry(npy_raw(&hdr("<f8", "(1,)", "True"), &p8)), None),
            case(
                "structured dtype",
                Stage::Container,
                one_entry(npy_raw("{'descr': [('a', '<f8')], 'fortran_order': False, 'shape': (1,), }", &p8)),
                None,
            ),
            case(
                "unknown header key",
                Stage::Container,
                one_entry(npy_raw("{'descr': '<f8', 'fortran_order': False, 'shape': (1,), 'x': 1, }", &p8)),
                None,
            ),
            case(
                "shape overflows",
                Stage::Container,
                one_entry(npy_raw(&hdr("<f8", "(4294967296, 4294967296, 4294967296)", "False"), &p8)),
                None,
            ),
            case(
                "header text damaged",
                Stage::Container,
                one_entry(npy_raw("{'descr': '<f8', 'fortran_order': False", &p8)),
                None,
            ),
        ],
    ));

    // ---- limits
    let lowered = |f: &dyn Fn(&mut Limits)| {
        let mut l = Limits::default();
        f(&mut l);
        l
    };
    let mut lim_cases = Vec::new();
    for (name, l) in [
        ("max_file_bytes", lowered(&|l| l.max_file_bytes = 100)),
        ("max_entries", lowered(&|l| l.max_entries = 3)),
        ("max_array_bytes", lowered(&|l| l.max_array_bytes = 64)),
        ("max_total_bytes", lowered(&|l| l.max_total_bytes = 500)),
        ("max_header_bytes", lowered(&|l| l.max_header_bytes = 8)),
        ("max_ndim", lowered(&|l| l.max_ndim = 1)),
    ] {
        let mut c = case(name, Stage::Container, npz2.clone(), Some(js2.clone()));
        c.limits = l;
        c.class = Some(Class::Limit);
        lim_cases.push(c);
    }
    let mut c = case("max_sidecar_bytes", Stage::Sidecar, npz2.clone(), Some(js2.clone()));
    c.limits = lowered(&|l| l.max_sidecar_bytes = 10);
    c.class = Some(Class::Limit);
    lim_cases.push(c);
    gates.push(run_cases("T06", "each size limit rejects an input over it", lim_cases));

    // ---- sidecar
    let t2 = |f: &str, to: &str| js2.replacen(f, to, 1);
    let s_case = |name: &'static str, text: String| case(name, Stage::Sidecar, npz2.clone(), Some(text));
    gates.push(run_cases(
        "T07",
        "sidecar damage is rejected",
        vec![
            s_case("duplicate key", t2("\"fps\": 30.0", "\"fps\": 30.0,\n \"fps\": 25.0")),
            s_case("unknown rev 3", t2("\"rev\": 2", "\"rev\": 3")),
            s_case("rev 0", t2("\"rev\": 2", "\"rev\": 0")),
            s_case("wrong format", t2("physanim-clip", "other-clip")),
            s_case("rev 1 carrying rev 2 keys", t2("\"rev\": 2", "\"rev\": 1")),
            s_case("not an object", "[1, 2]".to_string()),
            s_case("NaN literal", t2("\"fps\": 30.0", "\"fps\": NaN")),
            s_case("truncated json", js2[..js2.len() / 2].to_string()),
            s_case("empty text", String::new()),
            s_case(
                "rev 2 without frames",
                text_with(&good2, |m| {
                    m.remove("frames");
                }),
            ),
            s_case(
                "fps missing",
                text_with(&good2, |m| {
                    m.remove("fps");
                }),
            ),
            s_case(
                "event with an extra key",
                text_with(&good2, |m| {
                    if let Some(Value::Array(a)) = m.get_mut("events")
                        && let Some(Value::Object(o)) = a.first_mut()
                    {
                        o.insert("x".into(), json!(1));
                    }
                }),
            ),
            {
                let mut c = case("sidecar bytes are not UTF-8", Stage::Sidecar, npz2.clone(), None);
                c.sidecar = Some(vec![0xff, 0xfe, b'{']);
                c
            },
        ],
    ));
    // ---- structure
    let m = |f: &dyn Fn(&mut BTreeMap<String, NpyArray>)| mutated(&good2, f);
    let j2 = Some(js2.clone());
    let f64a = |shape: &[usize], n: usize| {
        NpyArray::from_f64(shape, &vec![0.5; n]).unwrap_or(NpyArray {
            descr: "<f8".into(),
            shape: vec![],
            data: vec![],
        })
    };
    gates.push(run_cases(
        "T08",
        "required arrays are checked for name, dtype and shape",
        vec![
            case(
                "root_pos missing",
                Stage::Structure,
                m(&|a| {
                    a.remove("root_pos");
                }),
                j2.clone(),
            ),
            case(
                "legacy face_site_pos instead of site_pos",
                Stage::Structure,
                m(&|a| {
                    if let Some(x) = a.remove("site_pos") {
                        a.insert("face_site_pos".into(), x);
                    }
                }),
                j2.clone(),
            ),
            case(
                "t has dtype <f4",
                Stage::Structure,
                m(&|a| {
                    a.insert("t".into(), NpyArray { descr: "<f4".into(), shape: vec![8], data: vec![0; 32] });
                }),
                j2.clone(),
            ),
            case(
                "root_quat has shape (N, 3)",
                Stage::Structure,
                m(&|a| {
                    a.insert("root_quat".into(), f64a(&[8, 3], 24));
                }),
                j2.clone(),
            ),
            case(
                "fps has shape (1,)",
                Stage::Structure,
                m(&|a| {
                    a.insert("fps".into(), f64a(&[1], 1));
                }),
                j2.clone(),
            ),
            case(
                "contact_frame is float",
                Stage::Structure,
                m(&|a| {
                    a.insert("contact_frame".into(), f64a(&[], 1));
                }),
                j2.clone(),
            ),
            case(
                "site_pos mixes NaN and numbers",
                Stage::Structure,
                m(&|a| {
                    a.insert(
                        "site_pos".into(),
                        NpyArray::from_f64(&[3], &[f64::NAN, 1.0, 2.0]).unwrap_or(f64a(&[3], 3)),
                    );
                }),
                j2.clone(),
            ),
            case(
                "foot flag holds the byte 2",
                Stage::Structure,
                m(&|a| {
                    a.insert(
                        "foot_contact_left".into(),
                        NpyArray { descr: "|b1".into(), shape: vec![8], data: vec![2; 8] },
                    );
                }),
                j2.clone(),
            ),
            case(
                "no hinge arrays",
                Stage::Structure,
                m(&|a| {
                    a.retain(|k, _| !k.starts_with("q_"));
                }),
                j2.clone(),
            ),
            case(
                "hinge array has the wrong length",
                Stage::Structure,
                m(&|a| {
                    a.insert("q_hip".into(), f64a(&[7], 7));
                }),
                j2.clone(),
            ),
            case(
                "t_tick has the wrong dtype",
                Stage::Structure,
                m(&|a| {
                    a.insert("t_tick".into(), f64a(&[8], 8));
                }),
                j2.clone(),
            ),
            case(
                "fps is zero",
                Stage::Structure,
                m(&|a| {
                    a.insert("fps".into(), NpyArray::from_f64(&[], &[0.0]).unwrap_or(f64a(&[], 1)));
                }),
                j2.clone(),
            ),
        ],
    ));

    // ---- rules
    let r = |f: &dyn Fn(&mut ClipFile)| {
        let mut c = good2.clone();
        f(&mut c);
        fixture_bytes(&c).map(|(n, _)| n).unwrap_or_default()
    };
    gates.push(run_cases(
        "T09",
        "clip rules reject what breaks them",
        vec![
            case("NaN in root_pos", Stage::Rules, r(&|c| c.clip.root_pos[2][1] = f64::NAN), j2.clone()),
            case(
                "infinite hinge value",
                Stage::Rules,
                r(&|c| {
                    if let Some(v) = c.clip.joints.get_mut("hip") {
                        v[1] = f64::INFINITY;
                    }
                }),
                j2.clone(),
            ),
            case("root_quat is not unit", Stage::Rules, r(&|c| c.clip.root_quat[3].0[0] *= 1.5), j2.clone()),
            case(
                "rev 2 quaternion changes sign",
                Stage::Rules,
                r(&|c| c.clip.root_quat[4] = c.clip.root_quat[4].neg()),
                j2.clone(),
            ),
            case(
                "qvel has the wrong column count",
                Stage::Rules,
                r(&|c| {
                    if let Some(q) = c.clip.qvel.as_mut() {
                        q.cols = 5;
                        q.data.truncate(8 * 5);
                    }
                }),
                j2.clone(),
            ),
            case(
                "t_tick not strictly increasing",
                Stage::Rules,
                r(&|c| {
                    if let Some(t) = c.clip.t_tick.as_mut() {
                        t[3] = t[2];
                    }
                }),
                j2.clone(),
            ),
            case("t is off the 1/fps grid", Stage::Rules, r(&|c| c.clip.t[5] += 0.01), j2.clone()),
            case(
                "contact_frame beyond the clip",
                Stage::Rules,
                r(&|c| c.clip.contact_frame = 99),
                text_with(&good2, |m| {
                    m.insert("contact_frame".into(), json!(99));
                })
                .into(),
            ),
            case(
                "event frame_sub disagrees with t_sim",
                Stage::Rules,
                r(&|c| c.clip.events[0].frame_sub += 1),
                text_with(&good2, |m| {
                    if let Some(Value::Array(a)) = m.get_mut("events")
                        && let Some(Value::Object(o)) = a.first_mut()
                    {
                        o.insert("frame_sub".into(), json!(o["frame_sub"].as_i64().unwrap_or(0) + 1));
                    }
                })
                .into(),
            ),
            case(
                "contact_flags rows do not span t_tick",
                Stage::Rules,
                r(&|c| {
                    if let Some(f) = c.clip.contact_flags.as_mut() {
                        f.rows -= 1;
                        f.data.truncate(f.rows * f.cols);
                    }
                }),
                j2.clone(),
            ),
            case(
                "model_digest hash is not 64 hex",
                Stage::Rules,
                r(&|_| {}),
                text_with(&good2, |m| {
                    m.insert("model_digest".into(), json!({"format": "physanim-model-digest", "rev": 1, "hash": "zz"}));
                })
                .into(),
            ),
        ],
    ));

    // ---- cross checks and optional arrays
    let full1 = {
        let mut c = good1.clone();
        c.clip.rev = 1;
        c
    };
    let (npz_f1, js_f1) = fixture_bytes(&full1).unwrap_or_default();
    let cross = |name: &'static str, f: &dyn Fn(&mut serde_json::Map<String, Value>)| {
        case(name, Stage::Cross, npz2.clone(), Some(text_with(&good2, f)))
    };
    gates.push(run_cases(
        "T10",
        "sidecar and optional arrays are cross-checked",
        vec![
            cross("sidecar fps differs", &|m| {
                m.insert("fps".into(), json!(25.0));
            }),
            cross("sidecar frames differ", &|m| {
                m.insert("frames".into(), json!(9));
            }),
            cross("sidecar contact_frame differs", &|m| {
                m.insert("contact_frame".into(), json!(1));
            }),
            cross("sidecar duration_s differs", &|m| {
                m.insert("duration_s".into(), json!(9.0));
            }),
            cross("sidecar joints list differs from the hinge arrays", &|m| {
                m.insert("joints".into(), json!(["elbow", "hip"]));
            }),
            case(
                "qpos has the wrong row count",
                Stage::Optional,
                {
                    let mut c = full1.clone();
                    c.arrays_extra.insert(
                        "qpos".into(),
                        NpyArray::from_f64(&[7, 10], &[0.0; 70]).unwrap_or(NpyArray {
                            descr: "<f8".into(),
                            shape: vec![],
                            data: vec![],
                        }),
                    );
                    fixture_bytes(&c).map(|(n, _)| n).unwrap_or_default()
                },
                Some(js_f1.clone()),
            ),
            case(
                "site_world has the wrong shape",
                Stage::Optional,
                {
                    let mut c = full1.clone();
                    c.arrays_extra.insert(
                        "site_world".into(),
                        NpyArray::from_f64(&[8, 2], &[0.0; 16]).unwrap_or(NpyArray {
                            descr: "<f8".into(),
                            shape: vec![],
                            data: vec![],
                        }),
                    );
                    fixture_bytes(&c).map(|(n, _)| n).unwrap_or_default()
                },
                Some(js_f1.clone()),
            ),
            case(
                "object array carried as an extra",
                Stage::Container,
                {
                    let mut a = arrays_of(&full1).unwrap_or_default();
                    a.remove("qpos");
                    let mut e: Vec<(String, Vec<u8>)> =
                        a.iter().map(|(k, v)| (format!("{k}.npy"), write_npy(v).unwrap_or_default())).collect();
                    e.push(("extra.npy".into(), npy_raw(&hdr("|O", "(1,)", "False"), &p8)));
                    zip_stored(&e).unwrap_or_default()
                },
                Some(js_f1.clone()),
            ),
        ],
    ));
    let _ = npz_f1;

    // ---- verify must not pass what it could not check
    let mut notes = Vec::new();
    let no_sidecar = verify(&VerifyInput { npz_name: "a.npz", npz: &npz2, sidecar_name: None, sidecar: None }, &lim);
    let mut ok = true;
    let mut chk = |what: &str, cond: bool| {
        notes.push(json!({"check": what, "ok": cond}));
        ok &= cond;
    };
    chk(
        "no sidecar: overall is not PASS and exit code is 1",
        no_sidecar.overall() != Status::Pass && no_sidecar.exit_code() == 1,
    );
    let bad_container =
        verify(&VerifyInput { npz_name: "a.npz", npz: &npz2[..50], sidecar_name: None, sidecar: None }, &lim);
    chk(
        "unreadable container: FAIL, exit code 1, coverage gate not PASS",
        bad_container.overall() == Status::Fail
            && bad_container.exit_code() == 1
            && bad_container.gates[9].status != Status::Pass,
    );
    let mut qp_only = good1.clone();
    qp_only.arrays_extra.remove("joint_names");
    let (n_q, j_q) = fixture_bytes(&qp_only).unwrap_or_default();
    let v_q = verify(
        &VerifyInput { npz_name: "q.npz", npz: &n_q, sidecar_name: Some("q.json"), sidecar: Some(j_q.as_bytes()) },
        &lim,
    );
    chk(
        "qpos without joint_names: V06 NOTM, coverage NOTM, exit code 1",
        v_q.gates[5].status == Status::Notm && v_q.gates[9].status == Status::Notm && v_q.exit_code() == 1,
    );
    let mut wrong = good1.clone();
    if let Some(a) = wrong.arrays_extra.get("qpos").cloned() {
        let mut d = a.f64s().unwrap_or_default();
        d[7 * 4 + 8] += 0.5;
        wrong.arrays_extra.insert("qpos".into(), NpyArray::from_f64(&a.shape, &d).unwrap_or(a));
    }
    let (n_w, j_w) = fixture_bytes(&wrong).unwrap_or_default();
    let v_w = verify(
        &VerifyInput { npz_name: "w.npz", npz: &n_w, sidecar_name: Some("w.json"), sidecar: Some(j_w.as_bytes()) },
        &lim,
    );
    chk(
        "qpos that disagrees with the hinges: V06 FAIL, exit code 1",
        v_w.gates[5].status == Status::Fail && v_w.exit_code() == 1,
    );
    let carried = verify(
        &VerifyInput { npz_name: "c.npz", npz: &npz1, sidecar_name: Some("c.json"), sidecar: Some(js1.as_bytes()) },
        &lim,
    );
    chk(
        "keys the format does not know are carried, reported, and give WARN not PASS",
        carried.gates[9].status == Status::Warn && carried.exit_code() == 0,
    );
    gates.push(
        Gate::new("T11", "verify does not pass what it could not check", if ok { Status::Pass } else { Status::Fail })
            .with("checks", Value::Array(notes)),
    );

    // ---- gate machinery
    let mut notes = Vec::new();
    let mut ok = true;
    let mut chk = |what: &str, cond: bool| {
        notes.push(json!({"check": what, "ok": cond}));
        ok &= cond;
    };
    let doc =
        |gs: Vec<Gate>| GateDoc { tool: "t".into(), tool_version: "0".into(), inputs: BTreeMap::new(), gates: gs };
    chk(
        "PASS and WARN give exit code 0",
        doc(vec![Gate::new("A01", "x", Status::Pass), Gate::new("A02", "x", Status::Warn)]).exit_code() == 0,
    );
    chk(
        "NOTM gives exit code 1",
        doc(vec![Gate::new("A01", "x", Status::Pass), Gate::new("A02", "x", Status::Notm)]).exit_code() == 1,
    );
    chk("a SKIP-only document gives exit code 1", doc(vec![Gate::new("A01", "x", Status::Skip)]).exit_code() == 1);
    chk("an empty document gives exit code 1", doc(vec![]).exit_code() == 1);
    chk(
        "FAIL gives exit code 1",
        doc(vec![Gate::new("A01", "x", Status::Pass), Gate::new("A02", "x", Status::Fail)]).exit_code() == 1,
    );
    chk("a NaN measurement becomes NOTM", Gate::measured("A01", "x", Status::Pass, f64::NAN).status == Status::Notm);
    chk(
        "an infinite measurement becomes NOTM",
        Gate::measured("A01", "x", Status::Pass, f64::INFINITY).status == Status::Notm,
    );
    chk("a bad gate id is refused", doc(vec![Gate::new("a1", "x", Status::Pass)]).validate().is_err());
    chk(
        "a duplicate gate id is refused",
        doc(vec![Gate::new("A01", "x", Status::Pass), Gate::new("A01", "y", Status::Pass)]).validate().is_err(),
    );
    chk(
        "a well-formed document validates",
        doc(vec![Gate::measured("A01", "x", Status::Pass, 1.5)]).validate().is_ok(),
    );
    gates.push(
        Gate::new("T12", "gate-result/1 verdict and exit code rules", if ok { Status::Pass } else { Status::Fail })
            .with("checks", Value::Array(notes)),
    );

    GateDoc { tool: TOOL.into(), tool_version: crate::verify::VERSION.into(), inputs: BTreeMap::new(), gates }
}
