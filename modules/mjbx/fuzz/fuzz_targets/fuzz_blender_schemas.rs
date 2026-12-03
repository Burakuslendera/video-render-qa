#![no_main]
//! The Blender bridge documents: rig description, readback, raw export samples, and the plan containers.
//! Input: `[u16 header length][header text][npz bytes]`.
use libfuzzer_sys::fuzz_target;
use mjbx_blender::adaptive::AdaptivePlan;
use mjbx_blender::bake::parse_raw;
use mjbx_blender::plan::Plan;
use mjbx_blender::readback::parse_readback;
use mjbx_blender::rig::RigDesc;
use mjbx_io::Limits;
use mjbx_io::npz::read_npz;

fuzz_target!(|data: &[u8]| {
    let lim = Limits { max_file_bytes: 1 << 22, max_entries: 64, max_array_bytes: 1 << 20, max_total_bytes: 1 << 22,
                       max_header_bytes: 1 << 12, max_ndim: 8, max_sidecar_bytes: 1 << 16 };
    if let Ok(text) = std::str::from_utf8(data) {
        if let Ok(r) = RigDesc::from_json(text) {
            let _ = r.validate();
            let _ = r.hinges().len();
        }
        let _ = parse_readback(text);
        let _ = parse_raw(text);
    }
    if data.len() < 2 {
        return;
    }
    let n = (usize::from(data[0]) << 8 | usize::from(data[1])).min(data.len() - 2);
    let (head, npz) = (&data[2..2 + n], &data[2 + n..]);
    if let (Ok(header), Ok(arrays)) = (std::str::from_utf8(head), read_npz(npz, &lim)) {
        let _ = Plan::from_parts(header, &arrays);
        let _ = AdaptivePlan::from_parts(header, &arrays);
    }
});
