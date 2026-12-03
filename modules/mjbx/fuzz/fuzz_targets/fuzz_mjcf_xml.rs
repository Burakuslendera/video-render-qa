#![no_main]
//! The small XML reader and the MJCF model reader built on it (recursion depth, attribute parsing, FK setup).
use libfuzzer_sys::fuzz_target;
use mjbx_io::check::mjcf::Model;
use mjbx_io::check::xml::parse_xml;
use mjbx_io::rec::joint_names_from_mjcf;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    let _ = parse_xml(text);
    let _ = joint_names_from_mjcf(text);
    if let Ok(m) = Model::parse(text) {
        let _ = m.hinges().len();
        let _ = m.has_site("s");
    }
});
