#![no_main]
//! The reference sampler's request: JSON schema, matrix shapes (`rows * cols`), validation, and the sampler itself
//! on requests small enough to run (the size cap bounds time only; an oversized request is still parsed and validated).
use libfuzzer_sys::fuzz_target;
use mjbx_sample::{SampleRequest, sample};

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    let Ok(req) = serde_json::from_str::<SampleRequest>(text) else { return };
    if req.validate().is_err() {
        return;
    }
    if req.n <= 4096 && req.key_t.len() <= 64 {
        let _ = sample(&req);
    }
});
