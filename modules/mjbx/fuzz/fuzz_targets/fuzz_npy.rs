#![no_main]
//! `.npy` parser: header dictionary, dtype, shape, payload length. Small limits so that a header that claims a huge
//! array is refused by the limit and not by the operating system; the default limits are exercised by the unit tests.
use libfuzzer_sys::fuzz_target;
use mjbx_io::Limits;
use mjbx_io::npy::{parse_npy, write_npy};

fn limits() -> Limits {
    Limits { max_array_bytes: 1 << 20, max_total_bytes: 1 << 21, max_header_bytes: 1 << 12, max_ndim: 8, ..Limits::default() }
}

fuzz_target!(|data: &[u8]| {
    if let Ok(a) = parse_npy(data, &limits()) {
        let _ = a.f64s();
        let _ = a.i64s();
        let _ = a.bools();
        let _ = a.strings();
        let _ = a.len();
        let _ = write_npy(&a);
    }
});
