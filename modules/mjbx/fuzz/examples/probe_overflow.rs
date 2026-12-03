//! Probe of the overflow and recursion candidates of the D8 plan (checked by hand, not a fuzz target).
//! `cargo run --example probe_overflow` (debug: overflow checks on) and `--release` (checks off).
use mjbx_io::check::digest::Digest3;
use mjbx_io::check::mjcf::Model;
use mjbx_io::check::xml::parse_xml;
use mjbx_sample::SampleRequest;
use serde_json::json;
use std::panic::catch_unwind;

fn report(name: &str, r: std::thread::Result<String>) {
    match r {
        Ok(s) => println!("{name}: returned {s}"),
        Err(_) => println!("{name}: PANIC"),
    }
}

fn main() {
    let rq = |rows: u64, cols: u64| {
        json!({"t0": 0.0, "n": 3, "key_t": [0.0, 0.001], "key_q": {"rows": rows, "cols": cols, "data": []},
               "tangent": "bessel", "qvel_fc_limit": true, "contact_flags": {"rows": 3, "cols": 1, "data": [true, true, true]},
               "contact_names": ["foot"],
               "meta": {"joint_names": [], "model_profile": {"legs": "u", "ranges": "u"}, "model_digest": null, "clip_sha256": null,
                        "pad_s": {"pre": 0.0, "post": 0.0}, "sim_time_of_clip_zero_s": 0.0}})
        .to_string()
    };
    for (rows, cols) in [(9_223_372_036_854_775_808u64, 2u64), (4_294_967_296, 4_294_967_296), (18_446_744_073_709_551_615, 2)] {
        let text = rq(rows, cols);
        let r = catch_unwind(|| match serde_json::from_str::<SampleRequest>(&text) {
            Ok(req) => format!("parsed; validate = {:?}", req.validate().map(|_| "ok").map_err(|e| e.to_string())),
            Err(e) => format!("parse error {e}"),
        });
        report(&format!("sample_request key_q {rows}x{cols}"), r);
    }
    let row: Vec<f64> = vec![0.0, 0.0, 0.9, 1.0, 0.0, 0.0, 0.0, 0.1];
    let both = [row.clone(), row.clone()].concat();
    let three = [row.clone(), row.clone(), row.clone()].concat();
    let base = || {
        let mut v: serde_json::Value = serde_json::from_str(&rq(2, 8)).expect("json");
        v["key_t"] = json!([0.0, 0.01]);
        v["meta"]["joint_names"] = json!(["a"]);
        v["key_q"] = json!({"rows": 2, "cols": 8, "data": both});
        v
    };
    let run = |name: &str, v: serde_json::Value| {
        let text = v.to_string();
        let r = catch_unwind(|| match serde_json::from_str::<SampleRequest>(&text) {
            Ok(req) => format!("parsed; validate = {:?}", req.validate().map(|_| "ok").map_err(|e| e.to_string())),
            Err(e) => format!("parse error {e}"),
        });
        report(name, r);
    };
    run("valid request (control)", base());
    for k0 in [18_446_744_073_709_551_615u64, 18_446_744_073_709_551_614] {
        let mut v = base();
        v["strict_spans"] = json!([{"label": "x", "k0": k0, "q": {"rows": 3, "cols": 8, "data": three}}]);
        run(&format!("strict span k0 = {k0}"), v);
    }
    let mut v = base();
    v["n"] = json!(9_223_372_036_854_775_808u64);
    v["contact_flags"] = json!({"rows": 9_223_372_036_854_775_808u64, "cols": 1, "data": []});
    run("n = 2^63 with empty flags", v);
    let dig = json!({"format": "physanim-model-digest", "rev": 1, "floats": {"a": {"shape": [4294967296u64, 4294967296u64], "data": []}},
                     "exact": {}, "names": {}})
        .to_string();
    report("digest shape 2^32 x 2^32", catch_unwind(|| format!("{:?}", Digest3::parse(&dig).map(|_| "accepted"))));
    for (what, depth) in [("parse_xml", 200_000usize), ("Model::parse", 200_000), ("parse_xml", 60_000), ("Model::parse", 60_000), ("Model::parse", 20_000)] {
        let text = format!("<mujoco>{}{}</mujoco>", "<a>".repeat(depth), "</a>".repeat(depth));
        let name = format!("{what} nesting {depth}");
        let h = std::thread::Builder::new().stack_size(8 << 20).spawn(move || {
            let t = text;
            if what == "parse_xml" {
                format!("{:?}", parse_xml(&t).map(|_| "parsed").map_err(|e| e.chars().take(50).collect::<String>()))
            } else {
                format!("{:?}", Model::parse(&t).map(|_| "model").map_err(|e| e.chars().take(50).collect::<String>()))
            }
        });
        match h.expect("spawn").join() {
            Ok(s) => println!("{name}: {s}"),
            Err(_) => println!("{name}: PANIC"),
        }
    }
}
