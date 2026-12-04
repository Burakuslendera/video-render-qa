#![no_main]
//! Selfcheck of the fuzz harness (package D8): a planted bug that libFuzzer must find within seconds. If this target
//! does not crash, the harness cannot be trusted to report a crash of a real target, and the fuzz gate is NOTM.
//! It is not part of the 10-minute run and never touches library code.
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() >= 4 && data[0] == b'F' && data[1] == b'U' && data[2] == b'Z' && data[3] == b'Z' {
        let boom: Option<u8> = data.get(4).copied();
        assert!(boom.is_none(), "planted bug: the fuzzer found the four byte prefix and a fifth byte");
    }
});
