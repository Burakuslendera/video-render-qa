#![no_main]
//! The model digest document, the Blender scene document and the CoM kink metric (shape products, `n * feet`).
use libfuzzer_sys::fuzz_target;
use mjbx_io::check::digest::Digest3;
use mjbx_io::check::kink::{com_accel_kink, series};
use mjbx_io::check::scene::Scene;

fn f64_at(b: &[u8], i: usize) -> f64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[i * 8..i * 8 + 8]);
    f64::from_le_bytes(a)
}

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data) {
        if let Ok(d) = Digest3::parse(text) {
            let _ = d.hash();
            let _ = d.compare(&d);
        }
        let _ = Scene::parse(text);
    }
    // numeric half: `[feet][flags...][3 f64 per sample]`
    if data.len() < 2 {
        return;
    }
    let feet = usize::from(data[0]) % 5;
    let rest = &data[1..];
    let n = rest.len() / 25; // 1 flag byte + 3 f64
    let com: Vec<[f64; 3]> = (0..n.min(2048)).map(|k| {
        let b = &rest[n..];
        [f64_at(b, 3 * k), f64_at(b, 3 * k + 1), f64_at(b, 3 * k + 2)]
    }).collect();
    let flags: Vec<bool> = (0..com.len() * feet).map(|i| rest[i % n.max(1)] & 1 == 1).collect();
    let _ = series(&com);
    let _ = com_accel_kink(&com, &flags, feet);
});
