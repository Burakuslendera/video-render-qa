//! `mjbx-blender`: the numeric half of the Blender bridge as a command line.
//!
//! ```text
//! mjbx-blender plan         --rig R --clip C.npz --out-dir D [--scene-fps F] [--frame-start N] [--stride K]
//!                           [--name X] [--sidecar S | --no-sidecar] [--report P] [--overwrite]
//!                           [--joint-range clamp|keep (default clamp; keep needs --mode dense)]
//!                           [--mode dense|adaptive [--eps-mm E] [--alpha A] [--dp-window W] [--blur-subsamples <m> (default 4)] [--blur-declared on|off] [--no-dense-fallback]]
//! mjbx-blender verify-apply --plan-dir D --readback-dir D2 [--out P] [--overwrite]
//! mjbx-blender export-plan  --scene scene.json --density K --out samples.json [--overwrite]
//! mjbx-blender finish       --rig R --raw-dir D --out clip.npz [--name X] [--report P] [--overwrite]
//! mjbx-blender check-transfer --blender W.npz --truth T.npz (--stride K | --no-frame-slices) [--out P] [--overwrite]
//! mjbx-blender check-adaptive --plan-dir D --blender W.npz --truth T.npz (--stride K | --no-frame-slices)
//!                             [--motion-blur MB.json [--blender-shutter B.npz --truth-shutter T.npz]] [--out P]
//! mjbx-blender shutter-plan   --motion-blur MB.json --frame-start N --frame-end M --out samples.json
//! mjbx-blender export-gltf    --rig R --plan-dir D --out preview.glb [--overwrite]
//! mjbx-blender check-gltf     --rig R --plan-dir D --glb preview.glb [--out P] [--overwrite]
//! ```
//!
//! Every command prints a `gate-result/1` document. Exit codes: 0 PASS or WARN, 1 rejected input or FAIL,
//! NOTM or nothing measured, 2 usage, 3 I/O, 4 internal. An output is never an input (compared by file
//! identity), and an existing output needs `--overwrite`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::adaptive::{AdaptiveOpts, AdaptiveOutcome, AdaptivePlan, plan_adaptive};
use crate::atransfer::EventTicks;
use crate::bake::{ExportOpts, SceneRaw, finish_export, gate_doc, parse_raw, sample_frames};
use crate::plan::{ImportOpts, JointRange, Plan, plan_import_with};
use crate::readback::{parse_readback, verify_apply};
use crate::reduce::ReduceOpts;
use crate::rig::RigDesc;
use crate::transfer::check_dense_transfer_slices;
use mjbx_core::time::Fps;
use mjbx_io::clipfile::{read_clip, write_clip};
use mjbx_io::fileid::same_file;
use mjbx_io::gate::{Gate, GateDoc, Status};
use mjbx_io::json;
use mjbx_io::limits::Limits;
use mjbx_io::npz::{read_npz, sha256_hex, write_npz};
use mjbx_io::{IoError, Stage};
use serde_json::json;

const USAGE: &str = "usage:
  mjbx-blender plan --rig <rig.json> --clip <clip.npz> --out-dir <dir> [--scene-fps <fps>] [--frame-start <n>]
                    [--stride <k>] [--name <name>] [--sidecar <file> | --no-sidecar] [--report <file>] [--overwrite]
                    [--joint-range clamp|keep]
                    [--mode dense|adaptive [--eps-mm <mm>] [--alpha <a>] [--dp-window <ticks>] [--r-floor-m <m>]
                     [--no-dense-fallback]]
  mjbx-blender verify-apply --plan-dir <dir> --readback-dir <dir> [--out <report.json>] [--overwrite]
  mjbx-blender export-plan --scene <scene.json> --density <k> [--rig <rig.json>] --out <samples.json> [--overwrite]
  mjbx-blender finish --rig <rig.json> --raw-dir <dir> --out <clip.npz> [--name <name>] [--report <file>] [--overwrite]
  mjbx-blender check-transfer --blender <world.npz> --truth <truth.npz> (--stride <k> | --no-frame-slices) [--out <report.json>]
                      [--overwrite]
  mjbx-blender check-adaptive --plan-dir <dir> --blender <world.npz> --truth <truth.npz> (--stride <k> | --no-frame-slices)
                              [--clip <clip.npz> [--sidecar <file>]]
                      [--motion-blur <mb.json> [--blender-shutter <b.npz> --truth-shutter <t.npz>]]
                      [--allow-unknown-contacts] [--out <report.json>] [--overwrite]
  mjbx-blender shutter-plan --motion-blur <mb.json> --frame-start <n> --frame-end <n> --out <samples.json> [--overwrite]
  mjbx-blender export-gltf --rig <rig.json> --plan-dir <dir> --out <preview.glb> [--expected-out <fk.npz>] [--overwrite]
  mjbx-blender check-gltf-import --blender <import.npz> --truth <fk.npz> [--out <report.json>] [--overwrite]
  mjbx-blender check-gltf --rig <rig.json> --plan-dir <dir> --glb <preview.glb> [--out <report.json>] [--overwrite]";

enum Fail {
    Usage(String),
    Io(IoError),
}

impl From<IoError> for Fail {
    fn from(e: IoError) -> Fail {
        Fail::Io(e)
    }
}

struct Args {
    opt: BTreeMap<String, String>,
    flags: Vec<String>,
}

fn parse(args: &[String], valued: &[&str], flags: &[&str]) -> Result<Args, Fail> {
    let mut a = Args { opt: BTreeMap::new(), flags: vec![] };
    let mut i = 0;
    while i < args.len() {
        let Some(k) = args[i].strip_prefix("--") else {
            return Err(Fail::Usage(format!("unexpected argument {:?}", args[i])));
        };
        if valued.contains(&k) {
            i += 1;
            let v = args.get(i).ok_or_else(|| Fail::Usage(format!("--{k} needs a value")))?;
            if a.opt.insert(k.to_string(), v.clone()).is_some() {
                return Err(Fail::Usage(format!("--{k} given twice")));
            }
        } else if flags.contains(&k) {
            a.flags.push(k.to_string());
        } else {
            return Err(Fail::Usage(format!("unknown option --{k}")));
        }
        i += 1;
    }
    Ok(a)
}

impl Args {
    fn need(&self, k: &str) -> Result<&str, Fail> {
        self.opt.get(k).map(String::as_str).ok_or_else(|| Fail::Usage(format!("--{k} is required")))
    }
    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }
}

fn io_err(what: &str, path: &Path, e: std::io::Error) -> IoError {
    IoError::io(Stage::Container, format!("{what} {}: {e}", path.display()))
}

fn read_file(path: &Path, limit: u64) -> Result<Vec<u8>, IoError> {
    let meta = fs::metadata(path).map_err(|e| io_err("cannot read", path, e))?;
    if !meta.is_file() {
        return Err(IoError::io(Stage::Container, format!("{} is not a file", path.display())));
    }
    if meta.len() > limit {
        return Err(IoError::limit(
            Stage::Container,
            format!("{} is {} bytes, over the limit {limit}", path.display(), meta.len()),
        ));
    }
    fs::read(path).map_err(|e| io_err("cannot read", path, e))
}

fn read_text(path: &Path) -> Result<String, IoError> {
    let b = read_file(path, Limits::default().max_sidecar_bytes)?;
    String::from_utf8(b).map_err(|_| IoError::data(Stage::Sidecar, format!("{} is not UTF-8", path.display())))
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn tmp_name(path: &Path) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().map_or_else(|| "out".into(), std::ffi::OsStr::to_os_string);
    name.push(format!(".{}.{n}.mjbx-tmp", std::process::id()));
    path.with_file_name(name)
}

/// Write every file to a temporary name first, then move them into place; without `overwrite` an existing
/// target is an error and nothing is written.
fn write_all(files: &[(PathBuf, Vec<u8>)], overwrite: bool) -> Result<(), IoError> {
    if !overwrite && let Some((p, _)) = files.iter().find(|(p, _)| p.exists()) {
        return Err(IoError::io(Stage::Write, format!("{} exists; pass --overwrite to replace it", p.display())));
    }
    let mut tmps = Vec::new();
    for (p, bytes) in files {
        let t = tmp_name(p);
        let r = fs::File::create_new(&t)
            .and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
            .map_err(|e| io_err("cannot write", &t, e));
        if let Err(e) = r {
            let _ = fs::remove_file(&t);
            for t in &tmps {
                let _ = fs::remove_file(t);
            }
            return Err(e);
        }
        tmps.push(t);
    }
    for ((p, _), t) in files.iter().zip(&tmps) {
        fs::rename(t, p).map_err(|e| io_err("cannot move into place", p, e))?;
    }
    Ok(())
}

fn refuse_inputs(outputs: &[&Path], inputs: &[&Path]) -> Result<(), Fail> {
    for o in outputs {
        for i in inputs {
            if same_file(o, i) {
                return Err(Fail::Usage(format!(
                    "the output {} is also an input; refusing to overwrite it",
                    o.display()
                )));
            }
        }
    }
    Ok(())
}

thread_local! {
    /// What the running command "printed": the in-process equivalent of stdout (see [`run`]).
    static STDOUT: RefCell<String> = const { RefCell::new(String::new()) };
}

fn emit_line(text: &str) {
    STDOUT.with(|o| {
        let mut o = o.borrow_mut();
        o.push_str(text);
        o.push('\n');
    });
}

fn print_doc(doc: &GateDoc) -> Result<i32, IoError> {
    let text = doc.to_text()?;
    emit_line(&text);
    Ok(doc.exit_code())
}

fn parse_fps(s: &str) -> Result<Fps, Fail> {
    if let Some((a, b)) = s.split_once('/') {
        let n: u32 = a.parse().map_err(|_| Fail::Usage(format!("--scene-fps {s:?}")))?;
        let d: u32 = b.parse().map_err(|_| Fail::Usage(format!("--scene-fps {s:?}")))?;
        return Fps::new(n, d).map_err(|e| Fail::Usage(e.to_string()));
    }
    let x: f64 = s.parse().map_err(|_| Fail::Usage(format!("--scene-fps {s:?} is not a number or n/d")))?;
    Fps::from_f64(x).map(|(f, _)| f).map_err(|e| Fail::Usage(e.to_string()))
}

/// Interior probe points per tick interval of a CLI adaptive plan: the error between ticks is always bounded.
const DEFAULT_PLAN_SUBTICKS: usize = 4;

fn cmd_plan(args: &[String]) -> Result<i32, Fail> {
    let a = parse(
        args,
        &[
            "rig",
            "clip",
            "out-dir",
            "scene-fps",
            "frame-start",
            "stride",
            "name",
            "sidecar",
            "report",
            "mode",
            "eps-mm",
            "alpha",
            "dp-window",
            "r-floor-m",
            "blur-subsamples",
            "blur-declared",
            "joint-range",
        ],
        &["no-sidecar", "overwrite", "no-dense-fallback"],
    )?;
    let (rig_p, clip_p, dir) =
        (PathBuf::from(a.need("rig")?), PathBuf::from(a.need("clip")?), PathBuf::from(a.need("out-dir")?));
    let frame_start: i64 =
        a.opt.get("frame-start").map_or(Ok(0), |s| s.parse()).map_err(|_| Fail::Usage("--frame-start".into()))?;
    let stride: usize = a.opt.get("stride").map_or(Ok(1), |s| s.parse()).map_err(|_| Fail::Usage("--stride".into()))?;
    let side_p = if a.flag("no-sidecar") {
        None
    } else {
        Some(a.opt.get("sidecar").map_or_else(|| clip_p.with_extension("json"), PathBuf::from))
            .filter(|p| p.is_file() || a.opt.contains_key("sidecar"))
    };
    let (plan_json, plan_npz) = (dir.join("plan.json"), dir.join("plan.npz"));
    let report_p = a.opt.get("report").map(PathBuf::from);
    let mut outs: Vec<&Path> = vec![&plan_json, &plan_npz];
    if let Some(r) = &report_p {
        outs.push(r);
    }
    let mut ins: Vec<&Path> = vec![&rig_p, &clip_p];
    if let Some(s) = &side_p {
        ins.push(s);
    }
    refuse_inputs(&outs, &ins)?;
    let rig = RigDesc::from_json(&read_text(&rig_p)?)?;
    let npz = read_file(&clip_p, Limits::default().max_file_bytes)?;
    let side = side_p.as_ref().map(|p| read_file(p, Limits::default().max_sidecar_bytes)).transpose()?;
    let cf = read_clip(&npz, side.as_deref(), &Limits::default())?;
    let scene_fps = match a.opt.get("scene-fps") {
        Some(s) => parse_fps(s)?,
        None if cf.clip.fps.as_f64() <= 120.0 => cf.clip.fps,
        None => {
            return Err(Fail::Usage(format!(
                "the clip runs at {} Hz; --scene-fps is required for a clip above 120 Hz",
                cf.clip.fps.as_f64()
            )));
        }
    };
    let name = a.opt.get("name").cloned();
    let joint_range = match a.opt.get("joint-range") {
        None => JointRange::Clamp,
        Some(s) => {
            JointRange::parse(s).ok_or_else(|| Fail::Usage(format!("--joint-range {s:?}: expected clamp or keep")))?
        }
    };
    let mut inputs = BTreeMap::new();
    inputs.insert("rig".into(), sha256_hex(&read_file(&rig_p, 1 << 30)?));
    inputs.insert("clip".into(), sha256_hex(&npz));
    let mode = a.opt.get("mode").map_or("dense", String::as_str);
    let adaptive_opts = ["eps-mm", "alpha", "dp-window", "r-floor-m", "blur-subsamples", "blur-declared"]
        .iter()
        .any(|k| a.opt.contains_key(*k))
        || a.flag("no-dense-fallback");
    let (files, doc) = match mode {
        "dense" => {
            if adaptive_opts {
                return Err(Fail::Usage(
                    "--eps-mm, --alpha, --dp-window, --r-floor-m, --blur-subsamples, --blur-declared and --no-dense-fallback need --mode adaptive"
                        .into(),
                ));
            }
            let opt = ImportOpts { scene_fps, frame_start, stride, name };
            let plan = plan_import_with(&cf, &rig, &opt, joint_range)?;
            plan_outputs(&plan, &rig, &dir, inputs, None)?
        }
        "adaptive" => {
            if stride != 1 {
                return Err(Fail::Usage("--mode adaptive keys every tick of the clip; --stride must be 1".into()));
            }
            if joint_range == JointRange::Keep {
                return Err(Fail::Usage(
                    "--joint-range keep is not supported by --mode adaptive: its reducer measures against clamped forward kinematics"
                        .into(),
                ));
            }
            let num = |k: &str, d: f64| -> Result<f64, Fail> {
                a.opt
                    .get(k)
                    .map_or(Ok(d), |s| s.parse().map_err(|_| Fail::Usage(format!("--{k} {s:?} is not a number"))))
            };
            let def = ReduceOpts::default();
            let reduce = ReduceOpts {
                eps_mm: num("eps-mm", def.eps_mm)?,
                alpha: num("alpha", def.alpha)?,
                dp_window: a
                    .opt
                    .get("dp-window")
                    .map_or(Ok(def.dp_window), |s| s.parse())
                    .map_err(|_| Fail::Usage("--dp-window".into()))?,
                r_floor_m: num("r-floor-m", def.r_floor_m)?,
                subticks: a
                    .opt
                    .get("blur-subsamples")
                    .map_or(Ok(DEFAULT_PLAN_SUBTICKS), |s| s.parse())
                    .map_err(|_| Fail::Usage("--blur-subsamples".into()))?,
                ..def
            };
            let ao = AdaptiveOpts { reduce, dense_fallback: !a.flag("no-dense-fallback") };
            match plan_adaptive(&cf, &rig, scene_fps, frame_start, name, &ao)? {
                AdaptiveOutcome::Adaptive(mut p) => {
                    // what the gates later hold the measurement against: the clip the plan was made from, and the
                    // blur it assumed
                    let declared = match a.opt.get("blur-declared").map(String::as_str) {
                        None => serde_json::Value::Null,
                        Some(b @ ("on" | "off")) => json!(b),
                        Some(b) => return Err(Fail::Usage(format!("--blur-declared {b:?}: expected on or off"))),
                    };
                    if let Some(o) = p.report.as_object_mut() {
                        o.insert(
                            "identity".into(),
                            json!({"clip_sha256": sha256_hex(&npz), "sidecar_sha256": side.as_ref().map(|b| sha256_hex(b))}),
                        );
                        o.insert("blur_declared".into(), declared);
                    }
                    adaptive_outputs(&p, &rig, &dir, inputs)?
                }
                AdaptiveOutcome::Dense { plan, reason } => {
                    plan_outputs(&plan, &rig, &dir, inputs, Some((&reason, ao.reduce.eps_mm)))?
                }
                AdaptiveOutcome::Failed { reason, max_mm, iters } => {
                    // nothing is written: a failed reduction leaves no plan that looks current
                    let gate = Gate::new("RD01", "adaptive reduction converged", Status::Fail)
                        .rule("every tick within eps_safe of the dense truth; without --no-dense-fallback the dense plan is written instead")
                        .with("reason", json!(reason))
                        .with("max_mm", json!(max_mm))
                        .with("iters", json!(iters));
                    let doc = GateDoc {
                        tool: "mjbx-blender plan".into(),
                        tool_version: env!("CARGO_PKG_VERSION").into(),
                        inputs,
                        gates: vec![gate],
                    };
                    // a plan of an earlier run in this directory is stale now: it must not look current
                    for p in [&plan_json, &plan_npz] {
                        if p.exists() {
                            if !a.flag("overwrite") {
                                return Err(IoError::io(
                                    Stage::Write,
                                    format!(
                                        "{} exists from an earlier run; pass --overwrite to remove it",
                                        p.display()
                                    ),
                                )
                                .into());
                            }
                            fs::remove_file(p).map_err(|e| io_err("cannot remove the stale plan", p, e))?;
                        }
                    }
                    if let Some(r) = &report_p {
                        write_all(&[(r.clone(), doc.to_text()?.into_bytes())], a.flag("overwrite"))?;
                    }
                    return Ok(print_doc(&doc)?);
                }
            }
        }
        other => return Err(Fail::Usage(format!("--mode {other:?}: expected dense or adaptive"))),
    };
    fs::create_dir_all(&dir).map_err(|e| io_err("cannot create", &dir, e))?;
    let mut files = files;
    if let Some(r) = &report_p {
        files.push((r.clone(), doc.to_text()?.into_bytes()));
    }
    write_all(&files, a.flag("overwrite"))?;
    Ok(print_doc(&doc)?)
}

type Outputs = (Vec<(PathBuf, Vec<u8>)>, GateDoc);

/// The IP01-IP06 gates both plan versions report.
fn ip_gates(
    r: &serde_json::Value,
    props: &crate::plan::Props,
    keys_total: usize,
    hinge_values: usize,
) -> Result<Vec<Gate>, IoError> {
    let keep = props.joint_range == JointRange::Keep;
    let (count_key, excess_key) = if keep {
        ("kept_out_of_range_samples_total", "kept_max_excess_rad")
    } else {
        ("clamped_samples_total", "clamp_max_excess_rad")
    };
    let clamped =
        r[count_key].as_u64().ok_or_else(|| IoError::data(Stage::Rules, format!("plan report has no {count_key}")))?;
    let clamp_excess = r
        .get(excess_key)
        .filter(|v| v.is_object())
        .ok_or_else(|| IoError::data(Stage::Rules, format!("plan report has no {excess_key}")))?;
    let ip03 = if keep {
        // the excess is still reported (WARN), only the value is no longer changed
        Gate::new("IP03", "joint range kept out-of-range", if clamped > 0 { Status::Warn } else { Status::Pass })
            .rule("samples outside the MuJoCo range are written as recorded (joint_range keep) and counted; nothing is clamped")
            .with("joint_range", json!("keep"))
            .with("kept_out_of_range", json!(props.kept_out_of_range))
            .with("max_excess_rad", clamp_excess.clone())
            .with("compared", json!(hinge_values))
            .with("total", json!(hinge_values))
    } else {
        Gate::new("IP03", "joint range clamp", if clamped > 0 { Status::Warn } else { Status::Pass })
            .rule("samples outside the MuJoCo range are written at the range edge and counted")
            .with("clamped", json!(props.clamped_at_import))
            .with("max_excess_rad", clamp_excess.clone())
            .with("compared", json!(hinge_values))
            .with("total", json!(hinge_values))
    };
    Ok(vec![
        Gate::new("IP01", "clip and rig accepted", Status::Pass)
            .rule("clip rev 1 or 2 valid, every clip joint is a hinge of the rig")
            .with("keys", r["keys"].clone())
            .with("clip_frames", r["clip_frames"].clone()),
        Gate::new("IP02", "key frames distinct in float32", Status::Pass)
            .rule("strictly increasing after the float32 cast Blender stores")
            .with("compared", json!(keys_total))
            .with("total", json!(keys_total)),
        ip03,
        Gate::new("IP04", "root quaternion hemisphere", Status::Pass)
            .rule("consecutive keys have a non-negative dot product")
            .with("flips", r["quaternion_sign_flips"].clone()),
        Gate::new("IP05", "float32 storage cost", Status::Info)
            .with("frame_max_abs_frames", r["f32_frame_max_abs_frames"].clone())
            .with("value_max_abs", r["f32_value_max_abs"].clone()),
        Gate::new(
            "IP06",
            "tail frames dropped by the stride",
            if r["dropped_tail_frames"].as_u64().unwrap_or(0) > 0 { Status::Warn } else { Status::Pass },
        )
        .with("dropped", r["dropped_tail_frames"].clone()),
    ])
}

fn plan_outputs(
    plan: &Plan,
    rig: &RigDesc,
    dir: &Path,
    inputs: BTreeMap<String, String>,
    fallback: Option<(&str, f64)>,
) -> Result<Outputs, IoError> {
    let header = plan.header_text()?;
    let npz_out = write_npz(&plan.arrays()?)?;
    let mut gates = ip_gates(&plan.report, &plan.props, plan.frames.len(), plan.frames.len() * rig.hinges().len())?;
    if let Some((reason, eps)) = fallback {
        // the reduction did not converge: the dense plan is a valid answer, but it is not what was asked for
        gates.push(
            Gate::new("RD01", "adaptive reduction converged", Status::Warn)
                .rule("every tick within eps_safe of the dense truth; the dense plan was written instead")
                .with("fallback_to_dense", json!(true))
                .with("reason", json!(reason))
                .with("eps_mm", json!(eps)),
        );
    }
    let doc =
        GateDoc { tool: "mjbx-blender plan".into(), tool_version: env!("CARGO_PKG_VERSION").into(), inputs, gates };
    Ok((vec![(dir.join("plan.json"), header.into_bytes()), (dir.join("plan.npz"), npz_out)], doc))
}

fn adaptive_outputs(
    plan: &AdaptivePlan,
    rig: &RigDesc,
    dir: &Path,
    inputs: BTreeMap<String, String>,
) -> Result<Outputs, IoError> {
    let header = plan.header_text()?;
    let npz_out = write_npz(&plan.arrays()?)?;
    let keys: usize = plan.channels.iter().map(|c| c.ticks.len()).sum();
    let mut gates = ip_gates(&plan.report, &plan.props, keys, plan.n_ticks * rig.hinges().len())?;
    let red = &plan.report["reduction"];
    let eps_safe = red["eps_safe_mm"].as_f64().unwrap_or(f64::NAN);
    let final_max = red["final_max_mm_f32_sim"].as_f64().unwrap_or(f64::NAN);
    gates.push(
        Gate::measured("RD01", "adaptive reduction converged", if final_max <= eps_safe { Status::Pass } else { Status::Fail }, final_max)
            .rule("every tick of the clip within eps_safe of the dense truth (float32 simulated); this is the reducer's own closed loop, Blender measures it again (AT01)")
            .with("eps_mm", red["eps_mm"].clone())
            .with("eps_safe_mm", json!(eps_safe))
            .with("fk_iters", red["fk_iters"].clone()),
    );
    gates.push(
        Gate::new("RD02", "keys against dense keys", Status::Info)
            .with("keys", json!(keys))
            .with("dense_keys", red["keys_dense"].clone())
            .with("ratio", json!(plan.report["reduction"]["keys_dense"].as_f64().unwrap_or(0.0) / keys as f64)),
    );
    gates.push(
        Gate::new("RD03", "pinned ticks", Status::Info)
            .with("count", plan.report["pinned"]["count"].clone())
            .with("sources", plan.report["pinned"]["sources"].clone()),
    );
    let doc =
        GateDoc { tool: "mjbx-blender plan".into(), tool_version: env!("CARGO_PKG_VERSION").into(), inputs, gates };
    Ok((vec![(dir.join("plan.json"), header.into_bytes()), (dir.join("plan.npz"), npz_out)], doc))
}

fn read_dir_npz(dir: &Path, name: &str) -> Result<BTreeMap<String, mjbx_io::npy::NpyArray>, IoError> {
    let b = read_file(&dir.join(name), Limits::default().max_file_bytes)?;
    read_npz(&b, &Limits::default())
}

fn cmd_verify_apply(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["plan-dir", "readback-dir", "out"], &["overwrite"])?;
    let (pd, rd) = (PathBuf::from(a.need("plan-dir")?), PathBuf::from(a.need("readback-dir")?));
    let out = a.opt.get("out").map(PathBuf::from);
    if let Some(o) = &out {
        let ins = [pd.join("plan.json"), pd.join("plan.npz"), rd.join("readback.json"), rd.join("readback.npz")];
        let refs: Vec<&Path> = ins.iter().map(PathBuf::as_path).collect();
        refuse_inputs(&[o.as_path()], &refs)?;
    }
    let ptext = read_text(&pd.join("plan.json"))?;
    let plan_arrays = read_dir_npz(&pd, "plan.npz")?;
    let rtext = read_text(&rd.join("readback.json"))?;
    let rb = parse_readback(&rtext)?;
    let arrays = read_dir_npz(&rd, "readback.npz")?;
    let mut inputs = BTreeMap::new();
    inputs.insert("plan.json".into(), sha256_hex(ptext.as_bytes()));
    inputs.insert("readback.json".into(), sha256_hex(rtext.as_bytes()));
    let schema = serde_json::from_str::<serde_json::Value>(&ptext)
        .ok()
        .and_then(|v| v.get("schema").and_then(|s| s.as_str().map(str::to_string)));
    let doc = if schema.as_deref() == Some(crate::adaptive::ADAPTIVE_SCHEMA) {
        let plan = AdaptivePlan::from_parts(&ptext, &plan_arrays)?;
        crate::adaptive::verify_adaptive(&plan, &rb, &arrays, inputs)?
    } else {
        let plan = Plan::from_parts(&ptext, &plan_arrays)?;
        verify_apply(&plan, &rb, &arrays, inputs)?
    };
    if let Some(o) = &out {
        write_all(&[(o.clone(), doc.to_text()?.into_bytes())], a.flag("overwrite"))?;
    }
    Ok(print_doc(&doc)?)
}

fn cmd_export_plan(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["scene", "density", "out", "rig"], &["overwrite"])?;
    let (sp, op) = (PathBuf::from(a.need("scene")?), PathBuf::from(a.need("out")?));
    let rig_p = a.opt.get("rig").map(PathBuf::from);
    let mut ins: Vec<&Path> = vec![sp.as_path()];
    if let Some(r) = &rig_p {
        ins.push(r.as_path());
    }
    refuse_inputs(&[op.as_path()], &ins)?;
    let joint_order: Vec<String> = match &rig_p {
        Some(p) => RigDesc::from_json(&read_text(p)?)?.hinges().iter().map(|h| h.name.clone()).collect(),
        None => Vec::new(),
    };
    let density: u32 = a.need("density")?.parse().map_err(|_| Fail::Usage("--density".into()))?;
    let text = read_text(&sp)?;
    json::parse_strict(&text, Stage::Sidecar)?;
    let scene: SceneRaw =
        serde_json::from_str(&text).map_err(|e| IoError::data(Stage::Rules, format!("scene.json: {e}")))?;
    let frames = sample_frames(&scene, density)?;
    let doc = json!({"schema": "mjbx-blender-samples/1", "density": density, "n": frames.len(), "frames": frames,
                 "joint_order": joint_order});
    write_all(&[(op, json::dumps(&doc).into_bytes())], a.flag("overwrite"))?;
    let gate = Gate::new("SP01", "sample frames planned", Status::Pass)
        .with("samples", json!(frames.len()))
        .with("density", json!(density));
    let g = GateDoc {
        tool: "mjbx-blender export-plan".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        inputs: BTreeMap::new(),
        gates: vec![gate],
    };
    Ok(print_doc(&g)?)
}

fn cmd_finish(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["rig", "raw-dir", "out", "name", "report"], &["overwrite"])?;
    let (rig_p, rd, out) =
        (PathBuf::from(a.need("rig")?), PathBuf::from(a.need("raw-dir")?), PathBuf::from(a.need("out")?));
    let side_out = out.with_extension("json");
    let report_p = a.opt.get("report").map(PathBuf::from);
    let ins = [rig_p.clone(), rd.join("raw.json"), rd.join("raw.npz")];
    let refs: Vec<&Path> = ins.iter().map(PathBuf::as_path).collect();
    let mut outs: Vec<&Path> = vec![out.as_path(), side_out.as_path()];
    if let Some(r) = &report_p {
        outs.push(r);
    }
    refuse_inputs(&outs, &refs)?;
    let rig = RigDesc::from_json(&read_text(&rig_p)?)?;
    let rtext = read_text(&rd.join("raw.json"))?;
    let raw = parse_raw(&rtext)?;
    let arrays = read_dir_npz(&rd, "raw.npz")?;
    let mut ex = finish_export(&raw, &arrays, &rig, &ExportOpts { name: a.opt.get("name").cloned() })?;
    // the sidecar states the hash of the .npz it describes (gate X02 of `mjbx check` measures it); the .npz does
    // not depend on the sidecar, so the second write must give the same bytes
    let (npz0, _) = write_clip(&ex.clip)?;
    ex.clip.meta_extra.insert("clip_npz_sha256".to_string(), json!(sha256_hex(&npz0)));
    let (npz, side) = write_clip(&ex.clip)?;
    if npz != npz0 {
        return Err(IoError::data(Stage::Write, "the clip arrays changed when the sidecar hash was added").into());
    }
    let mut inputs = BTreeMap::new();
    inputs.insert("raw.json".into(), sha256_hex(rtext.as_bytes()));
    inputs.insert("clip.npz".into(), sha256_hex(&npz));
    let mut doc = gate_doc(inputs, ex.gates)?;
    doc.gates.push(Gate::new("E08", "export report", Status::Info).with("report", ex.report));
    // the clip is written only when the verdict lets the exit code be 0; a failed export leaves no clip behind
    let mut files = Vec::new();
    if doc.exit_code() == 0 {
        files.push((out.clone(), npz));
        files.push((side_out.clone(), side.into_bytes()));
    } else {
        // a clip of an earlier run must not stay in place looking current: it is renamed to <name>.stale
        for p in [&out, &side_out] {
            if p.is_file() {
                let mut stale = p.clone().into_os_string();
                stale.push(".stale");
                fs::rename(p, PathBuf::from(stale)).map_err(|e| io_err("cannot mark stale", p, e))?;
            }
        }
    }
    if let Some(r) = &report_p {
        files.push((r.clone(), doc.to_text()?.into_bytes()));
    }
    write_all(&files, a.flag("overwrite"))?;
    Ok(print_doc(&doc)?)
}

fn file_name(p: &Path, fallback: &str) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

fn cmd_check_transfer(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["blender", "truth", "stride", "out"], &["overwrite", "no-frame-slices"])?;
    let (blender_p, truth_p) = (PathBuf::from(a.need("blender")?), PathBuf::from(a.need("truth")?));
    // --no-frame-slices: the ticks are not on a regular whole-tick frame grid; only DT01 is measured
    let stride: Option<usize> = if a.flag("no-frame-slices") {
        if a.opt.contains_key("stride") {
            return Err(Fail::Usage("--stride and --no-frame-slices exclude each other".into()));
        }
        None
    } else {
        let st: usize = a.need("stride")?.parse().map_err(|_| Fail::Usage("--stride".into()))?;
        if st < 1 {
            return Err(IoError::data(Stage::Rules, "--stride must be at least 1").into());
        }
        Some(st)
    };
    let out = a.opt.get("out").map(PathBuf::from);
    if let Some(o) = &out {
        refuse_inputs(&[o.as_path()], &[blender_p.as_path(), truth_p.as_path()])?;
    }
    let limits = Limits::default();
    let blender_bytes = read_file(&blender_p, limits.max_file_bytes)?;
    let truth_bytes = read_file(&truth_p, limits.max_file_bytes)?;
    let (blender_key, truth_key) = {
        let bk = file_name(&blender_p, "blender.npz");
        let tk = file_name(&truth_p, "truth.npz");
        if bk == tk { ("blender.npz".to_string(), "truth.npz".to_string()) } else { (bk, tk) }
    };
    let mut inputs = BTreeMap::new();
    inputs.insert(blender_key, sha256_hex(&blender_bytes));
    inputs.insert(truth_key, sha256_hex(&truth_bytes));
    let blender_npz = read_npz(&blender_bytes, &limits)?;
    let truth_npz = read_npz(&truth_bytes, &limits)?;
    let doc = check_dense_transfer_slices(&blender_npz, &truth_npz, stride, inputs)?;
    if let Some(o) = &out {
        write_all(&[(o.clone(), doc.to_text()?.into_bytes())], a.flag("overwrite"))?;
    }
    Ok(print_doc(&doc)?)
}

fn read_motion_blur(path: &Path) -> Result<crate::atransfer::MotionBlurState, IoError> {
    let text = read_text(path)?;
    json::parse_strict(&text, Stage::Sidecar)?;
    serde_json::from_str(&text).map_err(|e| IoError::data(Stage::Rules, format!("{}: {e}", path.display())))
}

fn cmd_shutter_plan(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["motion-blur", "frame-start", "frame-end", "out"], &["overwrite"])?;
    let (mp, op) = (PathBuf::from(a.need("motion-blur")?), PathBuf::from(a.need("out")?));
    refuse_inputs(&[op.as_path()], &[mp.as_path()])?;
    let int = |k: &str| -> Result<i64, Fail> { a.need(k)?.parse().map_err(|_| Fail::Usage(format!("--{k}"))) };
    let (fs, fe) = (int("frame-start")?, int("frame-end")?);
    let mb = read_motion_blur(&mp)?;
    let (status, frames, reason) = match mb.use_motion_blur {
        None => (Status::Notm, vec![], Some("use_motion_blur could not be read from the scene".to_string())),
        Some(false) => (Status::Skip, vec![], Some("the scene reports use_motion_blur = false".to_string())),
        Some(true) => match crate::atransfer::shutter_times(fs, fe, &mb) {
            Ok(t) => (Status::Pass, t, None),
            Err(why) => (Status::Notm, vec![], Some(why)),
        },
    };
    let doc = json!({"schema": "mjbx-blender-shutter/1", "n": frames.len(), "frames": frames, "reason": reason});
    write_all(&[(op, json::dumps(&doc).into_bytes())], a.flag("overwrite"))?;
    let mut gate = Gate::new("SP02", "shutter sample times defined", status).with("samples", json!(frames.len()));
    if let Some(r) = reason {
        gate = gate.with("reason", json!(r));
    }
    let g = GateDoc {
        tool: "mjbx-blender shutter-plan".into(),
        tool_version: env!("CARGO_PKG_VERSION").into(),
        inputs: BTreeMap::new(),
        gates: vec![gate],
    };
    Ok(print_doc(&g)?)
}

fn cmd_check_adaptive(args: &[String]) -> Result<i32, Fail> {
    let a = parse(
        args,
        &[
            "plan-dir",
            "blender",
            "truth",
            "stride",
            "motion-blur",
            "blender-shutter",
            "truth-shutter",
            "clip",
            "sidecar",
            "out",
        ],
        &["overwrite", "no-frame-slices", "allow-unknown-contacts"],
    )?;
    let pd = PathBuf::from(a.need("plan-dir")?);
    let (bp, tp) = (PathBuf::from(a.need("blender")?), PathBuf::from(a.need("truth")?));
    let stride: Option<usize> = if a.flag("no-frame-slices") {
        if a.opt.contains_key("stride") {
            return Err(Fail::Usage("--stride and --no-frame-slices exclude each other".into()));
        }
        None
    } else {
        let st: usize = a.need("stride")?.parse().map_err(|_| Fail::Usage("--stride".into()))?;
        if st < 1 {
            return Err(IoError::data(Stage::Rules, "--stride must be at least 1").into());
        }
        Some(st)
    };
    let mb_p = a.opt.get("motion-blur").map(PathBuf::from);
    let (bs_p, ts_p) = (a.opt.get("blender-shutter").map(PathBuf::from), a.opt.get("truth-shutter").map(PathBuf::from));
    if bs_p.is_some() != ts_p.is_some() {
        return Err(Fail::Usage("--blender-shutter and --truth-shutter go together".into()));
    }
    let out = a.opt.get("out").map(PathBuf::from);
    let clip_p = a.opt.get("clip").map(PathBuf::from);
    let side_p = clip_p.as_ref().and_then(|c| {
        Some(a.opt.get("sidecar").map_or_else(|| c.with_extension("json"), PathBuf::from))
            .filter(|p| p.is_file() || a.opt.contains_key("sidecar"))
    });
    if clip_p.is_none() && a.opt.contains_key("sidecar") {
        return Err(Fail::Usage("--sidecar needs --clip".into()));
    }
    if let Some(o) = &out {
        let mut ins: Vec<&Path> = vec![&bp, &tp];
        for p in [&clip_p, &side_p].into_iter().flatten() {
            ins.push(p);
        }
        for p in [&mb_p, &bs_p, &ts_p].into_iter().flatten() {
            ins.push(p);
        }
        refuse_inputs(&[o.as_path()], &ins)?;
    }
    let ptext = read_text(&pd.join("plan.json"))?;
    let plan = AdaptivePlan::from_parts(&ptext, &read_dir_npz(&pd, "plan.npz")?)?;
    let limits = Limits::default();
    let (bb, tb) = (read_file(&bp, limits.max_file_bytes)?, read_file(&tp, limits.max_file_bytes)?);
    let blender = read_npz(&bb, &limits)?;
    let truth = read_npz(&tb, &limits)?;
    let shutter = match (&bs_p, &ts_p) {
        (Some(b), Some(t)) => Some((
            read_npz(&read_file(b, limits.max_file_bytes)?, &limits)?,
            read_npz(&read_file(t, limits.max_file_bytes)?, &limits)?,
        )),
        _ => None,
    };
    let motion_blur = mb_p.as_deref().map(read_motion_blur).transpose()?;
    let sources = &plan.report["pinned"]["sources"];
    let contact_pins: usize =
        ["contact", "events", "foot_edges"].iter().map(|k| sources[*k].as_u64().unwrap_or(0) as usize).sum();
    let mut inputs = BTreeMap::new();
    inputs.insert("plan.json".into(), sha256_hex(ptext.as_bytes()));
    inputs.insert("blender.npz".into(), sha256_hex(&bb));
    inputs.insert("truth.npz".into(), sha256_hex(&tb));
    let events = match &clip_p {
        None => EventTicks::Unknown("no --clip was given, so the clip's hit ticks were not checked".into()),
        Some(cp) => {
            let npz = read_file(cp, limits.max_file_bytes)?;
            let side = side_p.as_ref().map(|p| read_file(p, limits.max_sidecar_bytes)).transpose()?;
            let cf = read_clip(&npz, side.as_deref(), &limits)?;
            inputs.insert("clip.npz".into(), sha256_hex(&npz));
            if cf.clip.n() != plan.n_ticks {
                return Err(IoError::data(
                    Stage::Cross,
                    format!("the clip has {} ticks, the plan {}: not the plan's clip", cf.clip.n(), plan.n_ticks),
                )
                .into());
            }
            // the plan names the clip it was made from; a different clip or sidecar (fewer events) is not it
            let ident = &plan.report["identity"];
            let (want_c, want_s) = (ident["clip_sha256"].as_str(), ident["sidecar_sha256"].as_str());
            let got_s = side.as_ref().map(|b| sha256_hex(b));
            match want_c {
                None => EventTicks::Unknown(
                    "the plan records no clip identity, so the clip given cannot be tied to it".into(),
                ),
                Some(c) if c != sha256_hex(&npz) || want_s != got_s.as_deref() => {
                    return Err(IoError::data(
                        Stage::Cross,
                        "the clip or its sidecar is not the one the plan was made from (the sha256 differs)",
                    )
                    .into());
                }
                Some(_) => crate::atransfer::expected_event_ticks(&cf),
            }
        }
    };
    let ch0 = plan.channels.first().ok_or_else(|| IoError::data(Stage::Rules, "the plan has no channel"))?;
    let (f_first, f_last) = (ch0.frames[0], ch0.frames[ch0.frames.len() - 1]);
    let grid = crate::atransfer::PlanGrid {
        n_ticks: plan.n_ticks,
        frames_per_tick: (f_last - f_first) / (plan.n_ticks - 1) as f64,
        frame_start: plan.scene.frame_start,
        frame_end: plan.scene.frame_end,
    };
    let inp = crate::atransfer::AdaptiveInput {
        blender: &blender,
        truth: &truth,
        plan: grid,
        events,
        stride,
        pinned: &plan.pinned_ticks,
        contact_pins,
        foot_flags_known: plan.props.foot_flags_known,
        allow_unknown_contacts: a.flag("allow-unknown-contacts"),
        frame_range: (plan.scene.frame_start, plan.scene.frame_end),
        motion_blur,
        plan_blur: plan.report["blur_declared"].as_str().map(str::to_string),
        plan_subticks: plan.report["reduction"]["subticks"].as_u64().unwrap_or(0) as usize,
        shutter: shutter.as_ref().map(|(b, t)| (b, t)),
    };
    let doc = crate::atransfer::evaluate_adaptive(&inp, inputs)?;
    if let Some(o) = &out {
        write_all(&[(o.clone(), doc.to_text()?.into_bytes())], a.flag("overwrite"))?;
    }
    Ok(print_doc(&doc)?)
}

/// Poses of the plan in `dir` at its render frames, the scene rate and the clip name.
fn plan_poses(dir: &Path, fk: &crate::fk::Fk) -> Result<(Vec<crate::gltf::PoseSample>, f64, String, String), Fail> {
    let ptext = read_text(&dir.join("plan.json"))?;
    let arrays = read_dir_npz(dir, "plan.npz")?;
    let schema = serde_json::from_str::<serde_json::Value>(&ptext)
        .ok()
        .and_then(|v| v.get("schema").and_then(|s| s.as_str().map(str::to_string)));
    if schema.as_deref() == Some(crate::adaptive::ADAPTIVE_SCHEMA) {
        let plan = AdaptivePlan::from_parts(&ptext, &arrays)?;
        let fps = f64::from(plan.scene.fps_num) / f64::from(plan.scene.fps_den);
        Ok((crate::gltf::samples_from_adaptive(&plan, fk)?, fps, plan.name.clone(), sha256_hex(ptext.as_bytes())))
    } else {
        let plan = Plan::from_parts(&ptext, &arrays)?;
        let fps = f64::from(plan.scene.fps_num) / f64::from(plan.scene.fps_den);
        Ok((crate::gltf::samples_from_dense(&plan, fk)?, fps, plan.name.clone(), sha256_hex(ptext.as_bytes())))
    }
}

fn cmd_export_gltf(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["rig", "plan-dir", "out", "expected-out"], &["overwrite"])?;
    let (rig_p, pd, out) =
        (PathBuf::from(a.need("rig")?), PathBuf::from(a.need("plan-dir")?), PathBuf::from(a.need("out")?));
    let expected_p = a.opt.get("expected-out").map(PathBuf::from);
    let ins = [rig_p.clone(), pd.join("plan.json"), pd.join("plan.npz")];
    let refs: Vec<&Path> = ins.iter().map(PathBuf::as_path).collect();
    let mut outs: Vec<&Path> = vec![out.as_path()];
    if let Some(e) = &expected_p {
        outs.push(e.as_path());
    }
    refuse_inputs(&outs, &refs)?;
    let rig_text = read_text(&rig_p)?;
    let rig = RigDesc::from_json(&rig_text)?;
    let fk = crate::fk::Fk::new(&rig)?;
    let (samples, fps, name, plan_hash) = plan_poses(&pd, &fk)?;
    let glb = crate::gltf::write_glb(&fk, &name, &samples, fps)?;
    // the check reads the bytes again; nothing from the writer is reused
    let read = crate::gltf::read_glb(&glb)?;
    let mut inputs = BTreeMap::new();
    inputs.insert("rig".into(), sha256_hex(rig_text.as_bytes()));
    inputs.insert("plan.json".into(), plan_hash);
    inputs.insert("glb".into(), sha256_hex(&glb));
    let mut doc = crate::gltf::check_gltf(&read, &fk, &samples, fps, inputs)?;
    doc.gates.push(
        Gate::new("GT03", "glTF written", Status::Info)
            .with("bytes", json!(glb.len()))
            .with("samples", json!(samples.len()))
            .with("objects", json!(fk.objects.len())),
    );
    doc.validate()?;
    // a preview that fails its round trip is not written
    if doc.exit_code() == 0 {
        let mut files = vec![(out, glb)];
        if let Some(e) = &expected_p {
            // the poses' forward kinematics, for a second reader (Blender's own glTF importer) to compare with
            let pos: Vec<f64> =
                crate::gltf::expected_positions(&fk, &samples).into_iter().flatten().flatten().collect();
            let mut arr = BTreeMap::new();
            arr.insert("names".to_string(), mjbx_io::npy::NpyArray::from_strings(&fk.keys())?);
            arr.insert(
                "pos".to_string(),
                mjbx_io::npy::NpyArray::from_f64(&[samples.len(), fk.objects.len(), 3], &pos)?,
            );
            let fr: Vec<f64> = samples.iter().map(|s| s.frame).collect();
            arr.insert("frames".to_string(), mjbx_io::npy::NpyArray::from_f64(&[fr.len()], &fr)?);
            // the plan's scene rate: a reader that imports the file must run its scene at this rate, not at a guess
            arr.insert("fps".to_string(), mjbx_io::npy::NpyArray::from_f64(&[1], &[fps])?);
            files.push((e.clone(), write_npz(&arr)?));
        }
        write_all(&files, a.flag("overwrite"))?;
    }
    Ok(print_doc(&doc)?)
}

fn cmd_check_gltf(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["rig", "plan-dir", "glb", "out"], &["overwrite"])?;
    let (rig_p, pd, glb_p) =
        (PathBuf::from(a.need("rig")?), PathBuf::from(a.need("plan-dir")?), PathBuf::from(a.need("glb")?));
    let out = a.opt.get("out").map(PathBuf::from);
    if let Some(o) = &out {
        refuse_inputs(&[o.as_path()], &[rig_p.as_path(), glb_p.as_path()])?;
    }
    let rig_text = read_text(&rig_p)?;
    let fk = crate::fk::Fk::new(&RigDesc::from_json(&rig_text)?)?;
    let (samples, fps, _, plan_hash) = plan_poses(&pd, &fk)?;
    let glb = read_file(&glb_p, Limits::default().max_file_bytes)?;
    let read = crate::gltf::read_glb(&glb)?;
    let mut inputs = BTreeMap::new();
    inputs.insert("rig".into(), sha256_hex(rig_text.as_bytes()));
    inputs.insert("plan.json".into(), plan_hash);
    inputs.insert("glb".into(), sha256_hex(&glb));
    let doc = crate::gltf::check_gltf(&read, &fk, &samples, fps, inputs)?;
    if let Some(o) = &out {
        write_all(&[(o.clone(), doc.to_text()?.into_bytes())], a.flag("overwrite"))?;
    }
    Ok(print_doc(&doc)?)
}

fn cmd_check_gltf_import(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["blender", "truth", "out"], &["overwrite"])?;
    let (bp, tp) = (PathBuf::from(a.need("blender")?), PathBuf::from(a.need("truth")?));
    let out = a.opt.get("out").map(PathBuf::from);
    if let Some(o) = &out {
        refuse_inputs(&[o.as_path()], &[bp.as_path(), tp.as_path()])?;
    }
    let limits = Limits::default();
    let (bb, tb) = (read_file(&bp, limits.max_file_bytes)?, read_file(&tp, limits.max_file_bytes)?);
    let mut inputs = BTreeMap::new();
    inputs.insert("blender.npz".into(), sha256_hex(&bb));
    inputs.insert("truth.npz".into(), sha256_hex(&tb));
    let doc = crate::gltf::gate_import(&read_npz(&bb, &limits)?, &read_npz(&tb, &limits)?, inputs)?;
    if let Some(o) = &out {
        write_all(&[(o.clone(), doc.to_text()?.into_bytes())], a.flag("overwrite"))?;
    }
    Ok(print_doc(&doc)?)
}

fn real_main(args: &[String]) -> Result<i32, Fail> {
    let Some((cmd, rest)) = args.split_first() else {
        return Err(Fail::Usage("no command".into()));
    };
    match cmd.as_str() {
        "plan" => cmd_plan(rest),
        "verify-apply" => cmd_verify_apply(rest),
        "export-plan" => cmd_export_plan(rest),
        "finish" => cmd_finish(rest),
        "check-transfer" => cmd_check_transfer(rest),
        "check-adaptive" => cmd_check_adaptive(rest),
        "shutter-plan" => cmd_shutter_plan(rest),
        "export-gltf" => cmd_export_gltf(rest),
        "check-gltf" => cmd_check_gltf(rest),
        "check-gltf-import" => cmd_check_gltf_import(rest),
        // proves the panic mapping: a panic is exit 4, not 101 (see `main`)
        "selftest-panic" => panic!("selftest-panic"),
        "--help" | "-h" | "help" => {
            emit_line(USAGE);
            Ok(0)
        }
        other => Err(Fail::Usage(format!("unknown command {other:?}"))),
    }
}

/// What one command invocation produced: the process exit code and the text it wrote to stdout and stderr.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    /// The exit code (0 PASS or WARN, 1 rejected input or FAIL/NOTM, 2 usage, 3 I/O, 4 internal).
    pub code: u8,
    /// The `gate-result/1` document (or the usage text of `--help`), newline terminated.
    pub stdout: String,
    /// The one-line diagnostic of a failure; empty on success.
    pub stderr: String,
}

fn dispatch(args: &[String]) -> Output {
    let (code, stderr) = match real_main(args) {
        Ok(code) => (u8::try_from(code).unwrap_or(4), String::new()),
        Err(Fail::Usage(m)) => (2, format!("mjbx-blender: {m}\n{USAGE}\n")),
        Err(Fail::Io(e)) => (u8::try_from(e.exit_code()).unwrap_or(4), format!("mjbx-blender: {e}\n")),
    };
    Output { code, stdout: STDOUT.with(|o| std::mem::take(&mut *o.borrow_mut())), stderr }
}

/// Run one `mjbx-blender` command (`args` without the program name) in this process.
///
/// This is the only implementation of the command line: the `mjbx-blender` executable and the Python
/// extension module (`mjbx._native`, crate `mjbx-py`) both call it, so the two cannot disagree. A panic is an
/// internal error: exit 4 with a one-line message (`docs/GATE_RESULT.md`), never an unwind into the caller.
#[must_use]
pub fn run(args: &[String]) -> Output {
    STDOUT.with(|o| o.borrow_mut().clear());
    let r = std::panic::catch_unwind(|| dispatch(args));
    r.unwrap_or_else(|_| {
        STDOUT.with(|o| o.borrow_mut().clear());
        Output { code: 4, stdout: String::new(), stderr: "mjbx-blender: internal error\n".into() }
    })
}
