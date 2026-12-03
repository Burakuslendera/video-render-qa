#![no_main]
//! `.npz` container, clip reader and record importer. Input: `[u16 sidecar length][sidecar][npz bytes]`.
use libfuzzer_sys::fuzz_target;
use mjbx_io::Limits;
use mjbx_io::clipfile::read_clip;
use mjbx_io::npz::read_npz;
use mjbx_io::rec::{RecOptions, import_rec};

fn limits() -> Limits {
    Limits { max_file_bytes: 1 << 22, max_entries: 64, max_array_bytes: 1 << 20, max_total_bytes: 1 << 22, max_header_bytes: 1 << 12,
             max_ndim: 8, max_sidecar_bytes: 1 << 16 }
}

fuzz_target!(|data: &[u8]| {
    let lim = limits();
    let (sidecar, npz) = if data.len() >= 2 {
        let n = (usize::from(data[0]) << 8 | usize::from(data[1])).min(data.len() - 2);
        (Some(&data[2..2 + n]), &data[2 + n..])
    } else {
        (None, data)
    };
    let _ = read_npz(npz, &lim);
    let _ = read_clip(npz, sidecar, &lim);
    let opt = RecOptions { label: "A", joint_names: vec!["j0".to_string(), "j1".to_string()], joint_source: "fuzz".to_string(),
                           stride: 20, name: "fuzz", foot_flags_none: true, events_json: sidecar.and_then(|s| std::str::from_utf8(s).ok()) };
    let _ = import_rec(npz, &opt, &lim);
});
