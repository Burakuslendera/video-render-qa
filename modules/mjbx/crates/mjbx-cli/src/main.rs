//! The `mjbx` command line.
//!
//! Exit codes (`docs/GATE_RESULT.md`): 0 success (for `verify` and `selftest`: verdict PASS or WARN),
//! 1 rejected input or verdict FAIL / NOTM / nothing measured, 2 usage error, 3 I/O error, 4 internal error.
//! Machine-readable output goes to stdout (or `--out`); messages for people go to stderr.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

use mjbx_core::time::Fps;
use mjbx_io::check::{CheckInput, NamedBytes, check as run_check};
use mjbx_io::clipfile::{ClipFile, UpgradeReport, read_clip, sidecar_normalised_keys, upgrade_to_rev2, write_clip};
use mjbx_io::fileid::same_file;
use mjbx_io::json;
use mjbx_io::limits::Limits;
use mjbx_io::npz::{content_sha256, read_npz, sha256_hex};
use mjbx_io::rec::{RecOptions, import_rec, joint_names_from_mjcf};
use mjbx_io::selftest::selftest;
use mjbx_io::verify::{VerifyInput, verify_checked};
use mjbx_io::{Class, IoError, Stage};
use serde_json::{Value, json};

const USAGE: &str = "usage:
  mjbx inspect <clip.npz> [--sidecar <file>] [--no-sidecar]
  mjbx verify <clip.npz> [--sidecar <file>] [--no-sidecar] [--out <report.json>] [--overwrite]
  mjbx check <clip.npz> [--sidecar <file>] [--no-sidecar] [--model <model.xml>] [--model-digest <digest.json>]
             [--model-digest-hash <sha256>] [--scene <scene.json>] [--com <com.npy>] [--source <rec.npz>]
             [--bin <x.sha8.bin>] [--bin-json <file>] [--axis-test <result.json>] [--allow-synthetic]
             [--scene-frame-start <n>]
             [--checks X01,X02,...] [--out <report.json>] [--overwrite]
  mjbx selftest [--out <report.json>] [--overwrite]
  mjbx sample <request.json> [--out <sampled.json>] [--overwrite]
  mjbx upgrade <in.npz> <out.npz> [--sidecar <file>] [--no-sidecar] [--overwrite]
  mjbx import-rec --rec <rec.npz> --label <L> (--model <model.xml> | --joints <a,b,c>) --foot-flags none [--events <events.json>]
                  --out <out.npz> [--stride <k>] [--name <name>] [--overwrite]";

struct Args {
    pos: Vec<String>,
    opt: BTreeMap<String, String>,
    flags: Vec<String>,
}

enum Fail {
    Usage(String),
    Io(IoError),
}

impl From<IoError> for Fail {
    fn from(e: IoError) -> Fail {
        Fail::Io(e)
    }
}

fn parse(args: &[String], valued: &[&str], flags: &[&str]) -> Result<Args, Fail> {
    let mut a = Args { pos: vec![], opt: BTreeMap::new(), flags: vec![] };
    let mut i = 0;
    while i < args.len() {
        let s = &args[i];
        if let Some(k) = s.strip_prefix("--") {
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
        } else {
            a.pos.push(s.clone());
        }
        i += 1;
    }
    Ok(a)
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

fn file_name(p: &Path) -> String {
    p.file_name().map_or_else(|| "file".to_string(), |s| s.to_string_lossy().into_owned())
}

/// The sidecar to use: `--sidecar`, else `<stem>.json` beside the `.npz` when it exists, unless `--no-sidecar`.
fn sidecar_for(npz: &Path, a: &Args) -> Result<Option<(PathBuf, Vec<u8>)>, Fail> {
    if a.flags.iter().any(|f| f == "no-sidecar") {
        if a.opt.contains_key("sidecar") {
            return Err(Fail::Usage("--sidecar and --no-sidecar together".into()));
        }
        return Ok(None);
    }
    let path = match a.opt.get("sidecar") {
        Some(p) => PathBuf::from(p),
        None => {
            let p = npz.with_extension("json");
            if !p.is_file() {
                return Ok(None);
            }
            p
        }
    };
    let bytes = read_file(&path, Limits::default().max_sidecar_bytes)?;
    Ok(Some((path, bytes)))
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A temporary name next to `path` that no other process or call shares (process id and a counter).
fn tmp_name(path: &Path) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().map_or_else(|| "out".into(), std::ffi::OsStr::to_os_string);
    name.push(format!(".{}.{n}.mjbx-tmp", std::process::id()));
    path.with_file_name(name)
}

fn write_tmp(path: &Path, bytes: &[u8]) -> Result<PathBuf, IoError> {
    let tmp = tmp_name(path);
    let res = fs::File::create_new(&tmp)
        .and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
        .map_err(|e| io_err("cannot write", &tmp, e));
    match res {
        Ok(()) => Ok(tmp),
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// Write files so that either all temporary files were written completely or nothing replaced an
/// existing file: every temporary file is written first, then the files are renamed in the order given.
/// (A rename that fails after another one succeeded cannot be undone; the error says which files were
/// already replaced.) Without `overwrite` an existing target is an error.
fn write_atomic_all(files: &[(&Path, &[u8])], overwrite: bool) -> Result<(), IoError> {
    if !overwrite && let Some((p, _)) = files.iter().find(|(p, _)| p.exists()) {
        return Err(IoError::io(Stage::Write, format!("{} exists; pass --overwrite to replace it", p.display())));
    }
    let mut tmps: Vec<PathBuf> = Vec::new();
    for (p, bytes) in files {
        match write_tmp(p, bytes) {
            Ok(t) => tmps.push(t),
            Err(e) => {
                for t in &tmps {
                    let _ = fs::remove_file(t);
                }
                return Err(e);
            }
        }
    }
    for (i, ((p, _), t)) in files.iter().zip(&tmps).enumerate() {
        if let Err(e) = fs::rename(t, p) {
            for t in &tmps[i..] {
                let _ = fs::remove_file(t);
            }
            let done: Vec<String> = files[..i].iter().map(|(p, _)| p.display().to_string()).collect();
            let note =
                if done.is_empty() { String::new() } else { format!(" (already replaced: {})", done.join(", ")) };
            let mut err = io_err("cannot move into place", p, e);
            err.msg.push_str(&note);
            return Err(err);
        }
    }
    Ok(())
}

fn write_atomic(path: &Path, bytes: &[u8], overwrite: bool) -> Result<(), IoError> {
    write_atomic_all(&[(path, bytes)], overwrite)
}

/// An output may never be one of the inputs, whatever the spelling of the path.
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

fn emit(a: &Args, text: &str, inputs: &[&Path]) -> Result<(), Fail> {
    match a.opt.get("out") {
        Some(p) => {
            refuse_inputs(&[Path::new(p)], inputs)?;
            Ok(write_atomic(Path::new(p), text.as_bytes(), a.flags.iter().any(|f| f == "overwrite"))?)
        }
        None => {
            print!("{text}");
            Ok(())
        }
    }
}

fn cmd_verify(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["sidecar", "out"], &["no-sidecar", "overwrite"])?;
    let [npz] = a.pos.as_slice() else { return Err(Fail::Usage("verify takes one .npz".into())) };
    let npz = Path::new(npz);
    let lim = Limits::default();
    let bytes = read_file(npz, lim.max_file_bytes)?;
    let side = sidecar_for(npz, &a)?;
    let name = file_name(npz);
    let sname = side.as_ref().map(|(p, _)| file_name(p));
    let doc = verify_checked(
        &VerifyInput {
            npz_name: &name,
            npz: &bytes,
            sidecar_name: sname.as_deref(),
            sidecar: side.as_ref().map(|(_, b)| b.as_slice()),
        },
        &lim,
    )?;
    let mut inputs: Vec<&Path> = vec![npz];
    if let Some((p, _)) = &side {
        inputs.push(p);
    }
    emit(&a, &doc.to_text()?, &inputs)?;
    Ok(doc.exit_code())
}

/// A file given by option `key`, read with the standard size limit.
fn opt_file(a: &Args, key: &str) -> Result<Option<(PathBuf, Vec<u8>)>, Fail> {
    match a.opt.get(key) {
        Some(p) => {
            let p = PathBuf::from(p);
            let b = read_file(&p, Limits::default().max_file_bytes)?;
            Ok(Some((p, b)))
        }
        None => Ok(None),
    }
}

fn named<'a>(name: Option<&'a str>, f: &'a Option<(PathBuf, Vec<u8>)>) -> Option<NamedBytes<'a>> {
    name.zip(f.as_ref()).map(|(name, (_, b))| NamedBytes { name, bytes: b.as_slice() })
}

fn cmd_check(args: &[String]) -> Result<i32, Fail> {
    let a = parse(
        args,
        &[
            "sidecar",
            "out",
            "model",
            "model-digest",
            "model-digest-hash",
            "scene",
            "com",
            "source",
            "bin",
            "bin-json",
            "axis-test",
            "checks",
            "scene-frame-start",
        ],
        &["no-sidecar", "overwrite", "allow-synthetic"],
    )?;
    let [npz] = a.pos.as_slice() else { return Err(Fail::Usage("check takes one .npz".into())) };
    let npz = Path::new(npz);
    let lim = Limits::default();
    let bytes = read_file(npz, lim.max_file_bytes)?;
    let side = sidecar_for(npz, &a)?;
    let model = opt_file(&a, "model")?;
    let digest = opt_file(&a, "model-digest")?;
    let scene = opt_file(&a, "scene")?;
    let com = opt_file(&a, "com")?;
    let source = opt_file(&a, "source")?;
    let bin = opt_file(&a, "bin")?;
    let axis = opt_file(&a, "axis-test")?;
    // the JSON beside a .bin: given, or <stem>.json when it exists
    let bin_json = match (a.opt.get("bin-json"), &bin) {
        (Some(_), _) => opt_file(&a, "bin-json")?,
        (None, Some((p, _))) => {
            let j = p.with_extension("json");
            if j.is_file() { Some((j.clone(), read_file(&j, lim.max_file_bytes)?)) } else { None }
        }
        _ => None,
    };
    let npz_name = file_name(npz);
    let nm = |f: &Option<(PathBuf, Vec<u8>)>| f.as_ref().map(|(p, _)| file_name(p));
    let (n_side, n_model, n_digest, n_scene, n_com, n_source, n_bin, n_bjson, n_axis) =
        (nm(&side), nm(&model), nm(&digest), nm(&scene), nm(&com), nm(&source), nm(&bin), nm(&bin_json), nm(&axis));
    let checks: Vec<String> = match a.opt.get("checks") {
        Some(c) => c.split(',').map(|s| s.trim().to_string()).collect(),
        None => vec![],
    };
    mjbx_io::check::requested(&checks).map_err(|e| Fail::Usage(e.msg))?;
    // a sim clip applied to Blender has no scene_frame_start in its sidecar: the caller says where the scene starts
    let scene_frame_start =
        match a.opt.get("scene-frame-start") {
            None => None,
            Some(v) => Some(v.parse::<i64>().map_err(|_| {
                Fail::Usage(format!("--scene-frame-start {v:?} is not a whole number (negative allowed)"))
            })?),
        };
    if scene_frame_start.is_some() && (!checks.is_empty() && !checks.iter().any(|c| c == "X04") || scene.is_none()) {
        eprintln!("mjbx: --scene-frame-start only matters to gate X04, and X04 needs --scene: it was not used");
    }
    let input = CheckInput {
        npz: Some(NamedBytes { name: &npz_name, bytes: &bytes }),
        sidecar: named(n_side.as_deref(), &side),
        model: named(n_model.as_deref(), &model),
        model_digest: named(n_digest.as_deref(), &digest),
        model_digest_hash: a.opt.get("model-digest-hash").map(String::as_str),
        scene: named(n_scene.as_deref(), &scene),
        com: named(n_com.as_deref(), &com),
        source: named(n_source.as_deref(), &source),
        bin: named(n_bin.as_deref(), &bin),
        bin_json: named(n_bjson.as_deref(), &bin_json),
        axis_test: named(n_axis.as_deref(), &axis),
        scene_frame_start,
        allow_synthetic: a.flags.iter().any(|f| f == "allow-synthetic"),
        checks,
    };
    let doc = run_check(&input, &lim)?;
    let mut inputs: Vec<&Path> = vec![npz];
    for f in [&side, &model, &digest, &scene, &com, &source, &bin, &bin_json, &axis].into_iter().flatten() {
        inputs.push(&f.0);
    }
    emit(&a, &doc.to_text()?, &inputs)?;
    Ok(doc.exit_code())
}

/// `mjbx sample`: one `mjbx_sample::SampleRequest` (JSON) in, the `Sampled` result (JSON, same bytes as the
/// `sample_json` example writes) out. Exit 0 written, 1 the sampler refused the request (message on stderr; nothing is
/// written), 2 usage, 3 I/O. A request that does not parse is a rejected input (exit 1), never a partial result.
fn cmd_sample(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["out"], &["overwrite"])?;
    let [req_path] = a.pos.as_slice() else { return Err(Fail::Usage("sample takes one request .json".into())) };
    let req_path = Path::new(req_path);
    let bytes = read_file(req_path, Limits::default().max_file_bytes)?;
    let req: mjbx_sample::SampleRequest = serde_json::from_slice(&bytes)
        .map_err(|e| Fail::Io(IoError::data(Stage::Structure, format!("request is not a SampleRequest: {e}"))))?;
    let out =
        mjbx_sample::sample(&req).map_err(|e| Fail::Io(IoError::data(Stage::Rules, format!("sampler error: {e}"))))?;
    let text = serde_json::to_string(&out)
        .map_err(|e| Fail::Io(IoError::internal(Stage::Write, format!("cannot serialise the result: {e}"))))?;
    emit(&a, &text, &[req_path])?;
    Ok(0)
}

fn cmd_selftest(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["out"], &["overwrite"])?;
    if !a.pos.is_empty() {
        return Err(Fail::Usage("selftest takes no arguments".into()));
    }
    let doc = selftest();
    emit(&a, &doc.to_text()?, &[])?;
    Ok(doc.exit_code())
}

fn fps_json(f: f64) -> Value {
    match Fps::from_f64(f) {
        Ok((r, _)) => json!({"stored": f, "num": r.num(), "den": r.den()}),
        Err(_) => json!({"stored": f}),
    }
}

fn cmd_inspect(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["sidecar"], &["no-sidecar"])?;
    let [npz] = a.pos.as_slice() else { return Err(Fail::Usage("inspect takes one .npz".into())) };
    let npz = Path::new(npz);
    let lim = Limits::default();
    let bytes = read_file(npz, lim.max_file_bytes)?;
    let side = sidecar_for(npz, &a)?;
    let mut out = serde_json::Map::new();
    out.insert("file".into(), json!(file_name(npz)));
    out.insert("npz_sha256".into(), json!(sha256_hex(&bytes)));
    out.insert(
        "sidecar".into(),
        side.as_ref().map_or(Value::Null, |(p, b)| json!({"file": file_name(p), "sha256": sha256_hex(b)})),
    );
    let arrays = read_npz(&bytes, &lim);
    match &arrays {
        Ok(m) => {
            out.insert("content_sha256".into(), json!(content_sha256(m)));
            let list: Vec<Value> =
                m.iter().map(|(k, v)| json!({"name": k, "dtype": v.descr, "shape": v.shape})).collect();
            out.insert("arrays".into(), Value::Array(list));
        }
        Err(e) => {
            out.insert("arrays".into(), Value::Null);
            out.insert(
                "error".into(),
                json!({"stage": format!("{:?}", e.stage), "class": format!("{:?}", e.class), "message": e.msg}),
            );
            out.insert("valid".into(), json!(false));
            print!("{}", json::dumps(&Value::Object(out)));
            return Ok(1);
        }
    }
    match read_clip(&bytes, side.as_ref().map(|(_, b)| b.as_slice()), &lim) {
        Ok(cf) => {
            let c = &cf.clip;
            out.insert("valid".into(), json!(true));
            out.insert("rev".into(), json!(c.rev));
            out.insert("name".into(), json!(cf.name));
            out.insert("frames".into(), json!(c.n()));
            out.insert("fps".into(), fps_json(c.fps_stored));
            out.insert("duration_s".into(), json!((c.n() - 1) as f64 / c.fps_stored));
            out.insert("hinges".into(), json!(c.joints.keys().collect::<Vec<_>>()));
            out.insert("contact_frame".into(), json!(c.contact_frame));
            out.insert("has_site".into(), json!(c.site_pos.is_some()));
            out.insert("events".into(), json!(c.events.len()));
            out.insert("synthetic".into(), json!(c.synthetic));
            out.insert("has_sidecar".into(), json!(cf.has_sidecar));
            out.insert("carried_arrays".into(), json!(cf.arrays_extra.keys().collect::<Vec<_>>()));
            out.insert("carried_sidecar_keys".into(), json!(cf.meta_extra.keys().collect::<Vec<_>>()));
            print!("{}", json::dumps(&Value::Object(out)));
            Ok(0)
        }
        Err(e) => {
            out.insert("valid".into(), json!(false));
            out.insert(
                "error".into(),
                json!({"stage": format!("{:?}", e.stage), "class": format!("{:?}", e.class), "message": e.msg}),
            );
            print!("{}", json::dumps(&Value::Object(out)));
            Ok(e.exit_code())
        }
    }
}

fn save_clip(cf: &ClipFile, out: &Path, overwrite: bool, inputs: &[&Path]) -> Result<(String, String), Fail> {
    let (npz, text) = write_clip(cf)?;
    let side = out.with_extension("json");
    if side == out {
        return Err(Fail::Usage("the output must not end in .json".into()));
    }
    refuse_inputs(&[out, &side], inputs)?;
    if !overwrite && (out.exists() || side.exists()) {
        return Err(Fail::Io(IoError::io(
            Stage::Write,
            format!("{} or its sidecar exists; pass --overwrite to replace", out.display()),
        )));
    }
    // both temporary files are complete before the first rename; the arrays go first, the sidecar last
    write_atomic_all(&[(out, &npz), (&side, text.as_bytes())], true)?;
    Ok((sha256_hex(&npz), sha256_hex(text.as_bytes())))
}

fn cmd_upgrade(args: &[String]) -> Result<i32, Fail> {
    let a = parse(args, &["sidecar"], &["no-sidecar", "overwrite"])?;
    let [inp, outp] = a.pos.as_slice() else { return Err(Fail::Usage("upgrade takes <in.npz> <out.npz>".into())) };
    let (inp, outp) = (Path::new(inp), Path::new(outp));
    if same_file(inp, outp) {
        return Err(Fail::Usage("the output must differ from the input".into()));
    }
    let lim = Limits::default();
    let bytes = read_file(inp, lim.max_file_bytes)?;
    let side = sidecar_for(inp, &a)?;
    let cf = read_clip(&bytes, side.as_ref().map(|(_, b)| b.as_slice()), &lim)?;
    let (up, rep): (ClipFile, UpgradeReport) = upgrade_to_rev2(&cf)?;
    // keys the canonical sidecar form drops or rewrites (null, empty list, false, 30 -> 30.0) are listed
    let normalised: Vec<String> = match side.as_ref().map(|(_, b)| std::str::from_utf8(b)) {
        Some(Ok(t)) => match json::parse_strict(t, Stage::Sidecar)? {
            Value::Object(o) => sidecar_normalised_keys(&o),
            _ => vec![],
        },
        _ => vec![],
    };
    let mut inputs: Vec<&Path> = vec![inp];
    if let Some((p, _)) = &side {
        inputs.push(p);
    }
    let (n, s) = save_clip(&up, outp, a.flags.iter().any(|f| f == "overwrite"), &inputs)?;
    let doc = json!({"command": "upgrade", "from_rev": cf.clip.rev, "to_rev": 2, "frames": up.clip.n(),
                     "quat_flips": rep.quat_flips, "qpos_adjusted": rep.qpos_adjusted,
                     "had_sidecar": cf.has_sidecar, "sidecar_keys_normalised": normalised,
                     "npz_sha256": n, "sidecar_sha256": s});
    print!("{}", json::dumps(&doc));
    Ok(0)
}

fn cmd_import_rec(args: &[String]) -> Result<i32, Fail> {
    let a = parse(
        args,
        &["rec", "label", "model", "joints", "foot-flags", "events", "out", "stride", "name"],
        &["overwrite"],
    )?;
    if !a.pos.is_empty() {
        return Err(Fail::Usage("import-rec takes only options".into()));
    }
    let need = |k: &str| a.opt.get(k).ok_or_else(|| Fail::Usage(format!("--{k} is required")));
    let rec = Path::new(need("rec")?);
    let label = need("label")?;
    let out = Path::new(need("out")?);
    let foot = need("foot-flags")?;
    if foot != "none" {
        return Err(Fail::Usage("--foot-flags accepts only 'none'".into()));
    }
    let stride: usize = match a.opt.get("stride") {
        Some(s) => s.parse().map_err(|_| Fail::Usage("--stride must be a positive integer".into()))?,
        None => 1,
    };
    let mut model_xml = None;
    let (names, source) = match (a.opt.get("model"), a.opt.get("joints")) {
        (Some(m), None) => {
            let xml = String::from_utf8(read_file(Path::new(m), 64 << 20)?)
                .map_err(|_| Fail::Io(IoError::data(Stage::Structure, "model.xml is not UTF-8")))?;
            let names = joint_names_from_mjcf(&xml)?;
            model_xml = Some(xml);
            (names, format!("model:{}", file_name(Path::new(m))))
        }
        (None, Some(j)) => (j.split(',').map(str::to_string).collect::<Vec<_>>(), "joints option".to_string()),
        _ => return Err(Fail::Usage("give exactly one of --model and --joints".into())),
    };
    let default_name = out.file_stem().map_or_else(|| "clip".to_string(), |s| s.to_string_lossy().into_owned());
    let name = a.opt.get("name").cloned().unwrap_or(default_name);
    let lim = Limits::default();
    let bytes = read_file(rec, lim.max_file_bytes)?;
    let events_text = match a.opt.get("events") {
        Some(p) => Some(
            String::from_utf8(read_file(Path::new(p), 64 << 20)?)
                .map_err(|_| Fail::Io(IoError::data(Stage::Structure, "events.json is not UTF-8")))?,
        ),
        None => None,
    };
    let (mut cf, rep) = import_rec(
        &bytes,
        &RecOptions {
            label,
            joint_names: names,
            joint_source: source,
            stride,
            name: &name,
            foot_flags_none: true,
            events_json: events_text.as_deref(),
        },
        &lim,
    )?;
    let mut inputs: Vec<&Path> = vec![rec];
    if let Some(e) = a.opt.get("events") {
        inputs.push(Path::new(e));
    }
    if let Some(m) = a.opt.get("model") {
        inputs.push(Path::new(m));
    }
    // the hinge ranges of the model go into the sidecar (`joint_ranges`), so `mjbx check` X01 can measure them; without a
    // model (`--joints`) there is no range to write and X01 stays NOTM for the clip
    if let Some(xml) = &model_xml {
        mjbx_io::rec::add_joint_ranges_from_mjcf(&mut cf, xml);
    }
    // the sidecar states the hash of the .npz it describes (gate X02 of `mjbx check` measures it); the .npz does not
    // depend on the sidecar, so the second write must give the same bytes
    let (npz0, _) = write_clip(&cf)?;
    cf.meta_extra.insert("clip_npz_sha256".to_string(), json!(sha256_hex(&npz0)));
    // checked before anything is written (as `mjbx-blender finish` does): no clip with a wrong hash reaches the disk
    let (npz1, _) = write_clip(&cf)?;
    if npz1 != npz0 {
        return Err(Fail::Io(IoError::data(Stage::Write, "the clip arrays changed when the sidecar hash was added")));
    }
    let (n, s) = save_clip(&cf, out, a.flags.iter().any(|f| f == "overwrite"), &inputs)?;
    let doc = json!({"command": "import-rec", "label": label, "rec_frames": rep.rec_frames, "clip_frames": rep.clip_frames,
                     "dropped_tail": rep.dropped_tail, "quat_flips": rep.quat_flips, "qvel_imported": rep.qvel_imported,
                     "rec_sha256": rep.rec_sha256, "events": if events_text.is_some() { "imported" } else { "none" },
                     "events_kept": rep.events_kept, "events_other_player": rep.events_other,
                     "events_outside_clip": rep.events_outside,
                     "events_unattributed": rep.events_unattributed, "npz_sha256": n, "sidecar_sha256": s});
    print!("{}", json::dumps(&doc));
    Ok(0)
}

fn run(argv: Vec<String>) -> i32 {
    // test hook, compiled in only with the cargo feature `test-hooks` (off by default, so no binary of a normal build, debug or
    // release, has the switch): the CLI-level test that a panic anywhere below exits 4 needs a panic, and no real path panics
    #[cfg(feature = "test-hooks")]
    if std::env::var_os("MJBX_FORCE_PANIC_FOR_TEST").is_some() {
        panic!("forced panic (MJBX_FORCE_PANIC_FOR_TEST)");
    }
    let Some(cmd) = argv.first() else {
        eprintln!("{USAGE}");
        return 2;
    };
    let rest = &argv[1..];
    let res = match cmd.as_str() {
        "inspect" => cmd_inspect(rest),
        "verify" => cmd_verify(rest),
        "check" => cmd_check(rest),
        "selftest" => cmd_selftest(rest),
        "sample" => cmd_sample(rest),
        "upgrade" => cmd_upgrade(rest),
        "import-rec" => cmd_import_rec(rest),
        "--help" | "-h" | "help" => {
            println!("{USAGE}");
            return 0;
        }
        other => Err(Fail::Usage(format!("unknown command {other:?}"))),
    };
    match res {
        Ok(code) => code,
        Err(Fail::Usage(m)) => {
            eprintln!("mjbx: {m}\n{USAGE}");
            2
        }
        Err(Fail::Io(e)) => {
            eprintln!("mjbx: {e}");
            match e.class {
                Class::Io => 3,
                Class::Internal => 4,
                _ => 1,
            }
        }
    }
}

/// Run `f` and turn its result into the process exit code: a panic is an internal error (exit 4; the one stderr line comes from
/// the panic hook `main` installs; nothing on stdout), and so is a code that does not fit a process status. No path of the program is known to
/// panic, so the contract is tested through this function and through the whole binary
/// (`MJBX_FORCE_PANIC_FOR_TEST`, see `run`, with `--features test-hooks`).
fn guarded<F: FnOnce() -> i32 + std::panic::UnwindSafe>(f: F) -> u8 {
    match std::panic::catch_unwind(f) {
        Ok(code) => u8::try_from(code).unwrap_or(4),
        Err(_) => 4,
    }
}

fn main() -> ExitCode {
    // a panic prints exactly one line on stderr (message and place), then `guarded` turns it into exit 4
    std::panic::set_hook(Box::new(|info| {
        let place = info.location().map_or(String::new(), |l| {
            format!(
                " ({}:{})",
                std::path::Path::new(l.file()).file_name().map_or(String::new(), |f| f.to_string_lossy().into_owned()),
                l.line()
            )
        });
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_default();
        eprintln!("mjbx: internal error: {}{place}", msg.replace(['\n', '\r'], " "));
    }));
    let argv: Vec<String> = std::env::args().skip(1).collect();
    ExitCode::from(guarded(|| run(argv)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mjbx-main-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_panic_is_exit_4_and_a_code_that_does_not_fit_is_exit_4() {
        assert_eq!(guarded(|| 0), 0);
        assert_eq!(guarded(|| 1), 1);
        assert_eq!(guarded(|| 3), 3);
        assert_eq!(guarded(|| -> i32 { panic!("boom") }), 4);
        assert_eq!(guarded(|| 256), 4, "a status that does not fit a byte is an internal error, not 0");
        assert_eq!(guarded(|| -1), 4);
    }

    #[test]
    fn same_file_is_decided_by_identity_not_by_spelling() {
        let d = scratch("same");
        fs::create_dir_all(d.join("sub")).unwrap();
        let f = d.join("a.npz");
        fs::write(&f, b"x").unwrap();
        fs::write(d.join("b.npz"), b"x").unwrap();
        assert!(same_file(&f, &f));
        assert!(same_file(&f, &d.join("sub").join("..").join("a.npz")));
        assert!(!same_file(&f, &d.join("b.npz")), "equal content is not the same file");
        // paths that do not exist yet: same parent and name
        assert!(same_file(&d.join("new.npz"), &d.join("sub").join("..").join("new.npz")));
        assert!(!same_file(&d.join("new.npz"), &d.join("other.npz")));
        assert!(!same_file(&d.join("new.npz"), &f), "a new output is not an existing input");
        fs::hard_link(&f, d.join("link.npz")).unwrap();
        assert!(same_file(&f, &d.join("link.npz")), "a hard link is the same file");
        #[cfg(windows)]
        {
            assert!(
                same_file(&f, &PathBuf::from(f.to_string_lossy().to_uppercase()))
                    || !PathBuf::from(f.to_string_lossy().to_uppercase()).exists()
            );
            let s = f.to_string_lossy().into_owned();
            let drive = s.chars().next().unwrap();
            let rest = &s[2..];
            for unc in [
                format!(r"\\localhost\{drive}${rest}"),
                format!(r"\\?\UNC\localhost\{drive}${rest}"),
                format!(r"\\?\{s}"),
            ] {
                if !Path::new(&unc).exists() {
                    eprintln!("skipped {unc}: not reachable on this machine");
                    continue;
                }
                assert!(same_file(&f, Path::new(&unc)), "{unc}");
            }
        }
    }
}
