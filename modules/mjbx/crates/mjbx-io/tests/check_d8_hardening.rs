//! D8 (sanitizers and fuzzing) regression tests: inputs found by the overflow and recursion probe of the fuzz
//! workspace (`fuzz/examples/probe_overflow.rs`). Each of them used to panic (debug), wrap silently (release)
//! or overflow the stack; each must now be a plain error.

use std::time::Instant;

use mjbx_io::check::digest::Digest3;
use mjbx_io::check::kink;
use mjbx_io::check::xml::{MAX_DEPTH, parse_xml};
use serde_json::json;

fn digest(shape: serde_json::Value) -> String {
    json!({"format": "physanim-model-digest", "rev": 1, "floats": {"a": {"shape": shape, "data": []}}, "exact": {}, "names": {}})
        .to_string()
}

#[test]
fn digest_shape_product_overflow_is_an_error() {
    // 2^32 * 2^32 wraps to 0 in a release build, which used to match an empty data list
    for shape in [json!([4294967296u64, 4294967296u64]), json!([18446744073709551615u64, 2]), json!([4294967296u64, 4294967296u64, 0])] {
        let r = Digest3::parse(&digest(shape.clone()));
        let e = r.err().unwrap_or_else(|| panic!("shape {shape} was accepted"));
        assert!(e.contains("overflow") || e.contains("needs"), "{e}");
    }
    // a zero dimension is a legitimate empty array; the multiplication must not trip on it
    assert!(Digest3::parse(&digest(json!([0, 5]))).is_ok());
}

#[test]
fn xml_nesting_is_capped_exactly_at_max_depth() {
    // `<mujoco>` plus `d` levels of `<a>` is `d + 1` open elements at the deepest point
    let nest = |d: usize| format!("<mujoco>{}{}</mujoco>", "<a>".repeat(d), "</a>".repeat(d));
    assert!(parse_xml(&nest(MAX_DEPTH - 1)).is_ok(), "exactly MAX_DEPTH open elements is accepted");
    let e = parse_xml(&nest(MAX_DEPTH)).err().expect("one more is refused");
    assert!(e.contains("nested deeper"), "{e}");
    assert!(parse_xml(&nest(MAX_DEPTH - 2)).is_ok() && parse_xml(&nest(MAX_DEPTH + 1)).is_err());
    // 200k levels used to abort the process with a stack overflow in the recursive drop of the tree
    let h = std::thread::Builder::new().stack_size(1 << 20).spawn(move || parse_xml(&nest(200_000)).is_err()).unwrap();
    assert!(h.join().expect("no stack overflow"));
}

#[test]
fn xml_declarations_scan_linearly() {
    // `<!x>` repeated: each one used to rescan the whole rest of the document for a '['. Wall-clock bounds depend on the
    // machine (and on Valgrind), and a single ratio on a noisy one, so: 4x the declarations must cost about 4x, not 16x, in
    // the best of 5 runs, and the whole measurement may be repeated up to 3 times (a quadratic scan fails every attempt:
    // it measured 15.8x on the old code).
    let best = |n: usize| {
        let doc = format!("{}<mujoco/>", "<!x>".repeat(n));
        (0..5)
            .map(|_| {
                let t = Instant::now();
                assert!(parse_xml(&doc).is_ok());
                t.elapsed()
            })
            .min()
            .unwrap()
    };
    let mut ratios = Vec::new();
    for _ in 0..3 {
        let (small, large) = (best(40_000), best(160_000));
        let ratio = large.as_secs_f64() / small.as_secs_f64().max(1e-9);
        ratios.push(ratio);
        if ratio < 9.0 {
            break;
        }
    }
    assert!(ratios.last().is_some_and(|r| *r < 9.0), "4x the declarations cost {ratios:?}x: not linear");
    assert!(parse_xml("<!DOCTYPE a [<!ENTITY e \"x\">]><mujoco/>").is_err());
}

#[test]
fn kink_flag_count_cannot_overflow() {
    let com = vec![[0.0, 0.0, 1.0]; 4];
    let e = kink::com_accel_kink(&com, &[true, false], usize::MAX).err().expect("huge feet");
    assert!(e.contains("contact flags"), "{e}");
}
