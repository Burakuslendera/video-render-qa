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
fn xml_nesting_is_capped() {
    let nest = |d: usize| format!("<mujoco>{}{}</mujoco>", "<a>".repeat(d), "</a>".repeat(d));
    assert!(parse_xml(&nest(MAX_DEPTH - 2)).is_ok());
    let e = parse_xml(&nest(MAX_DEPTH + 1)).err().expect("too deep");
    assert!(e.contains("nested deeper"), "{e}");
    // 200k levels used to abort the process with a stack overflow in the recursive drop of the tree
    let h = std::thread::Builder::new().stack_size(1 << 20).spawn(move || parse_xml(&nest(200_000)).is_err()).unwrap();
    assert!(h.join().expect("no stack overflow"));
}

#[test]
fn xml_declarations_scan_linearly() {
    // `<!x>` repeated: each one used to rescan the whole rest of the document for a '['. A wall-clock bound would
    // depend on the machine (and on Valgrind), so compare the growth: 4x the input must cost about 4x, not 16x.
    let best = |n: usize| {
        let doc = format!("{}<mujoco/>", "<!x>".repeat(n));
        (0..3)
            .map(|_| {
                let t = Instant::now();
                assert!(parse_xml(&doc).is_ok());
                t.elapsed()
            })
            .min()
            .unwrap()
    };
    let (small, large) = (best(25_000), best(100_000));
    let ratio = large.as_secs_f64() / small.as_secs_f64().max(1e-9);
    assert!(ratio < 9.0, "4x the declarations cost {ratio:.1}x ({small:?} -> {large:?}): not linear");
    assert!(parse_xml("<!DOCTYPE a [<!ENTITY e \"x\">]><mujoco/>").is_err());
}

#[test]
fn kink_flag_count_cannot_overflow() {
    let com = vec![[0.0, 0.0, 1.0]; 4];
    let e = kink::com_accel_kink(&com, &[true, false], usize::MAX).err().expect("huge feet");
    assert!(e.contains("contact flags"), "{e}");
}
