#![no_main]
//! The numeric primitives of `mjbx-core`: quaternion algebra and continuity, the time base, and the sidecar meta.
use libfuzzer_sys::fuzz_target;
use mjbx_core::clipdata::ClipMeta;
use mjbx_core::quat::{Quat, check_continuous, check_hemisphere, hemisphere_fix, make_continuous, unwrap_angles};
use mjbx_core::time::{Fps, Tick, frame_sub_of, grid_time};

struct Rd<'a>(&'a [u8]);
impl Rd<'_> {
    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let mut a = [0u8; N];
        let n = N.min(self.0.len());
        a[..n].copy_from_slice(&self.0[..n]);
        self.0 = &self.0[n..];
        a
    }
    fn f(&mut self) -> f64 { f64::from_le_bytes(self.bytes::<8>()) }
    fn i(&mut self) -> i64 { i64::from_le_bytes(self.bytes::<8>()) }
    fn u(&mut self) -> u32 { u32::from_le_bytes(self.bytes::<4>()) }
    fn q(&mut self) -> Quat { Quat::new(self.f(), self.f(), self.f(), self.f()) }
}

fuzz_target!(|data: &[u8]| {
    if let Ok(t) = std::str::from_utf8(data) {
        if let Ok(m) = ClipMeta::from_json(t) {
            let _ = m.to_json();
        }
    }
    let mut r = Rd(data);
    let (a, b) = (r.q(), r.q());
    let t = r.f();
    let _ = (a.normalized(), a.slerp(b, t), a.nlerp(b, t), a.angle_to(b), a.log(), a.yaw(), a.mul(b).conj().neg(), a.dot(b), a.norm());
    let _ = Quat::exp([r.f(), r.f(), r.f()]);
    let _ = Quat::from_axis_angle([r.f(), r.f(), r.f()], r.f());
    let mut track: Vec<Quat> = (0..(data.len() / 32).min(256)).map(|_| r.q()).collect();
    let _ = make_continuous(&mut track);
    let _ = check_continuous(&track);
    let _ = hemisphere_fix(&mut track);
    let _ = check_hemisphere(&track);
    let mut ang: Vec<f64> = (0..(data.len() / 8).min(256)).map(|_| r.f()).collect();
    let _ = unwrap_angles(&mut ang);
    if let Ok(fps) = Fps::new(r.u(), r.u()) {
        let k = r.i();
        let _ = (fps.frame_to_tick(k), fps.frame_to_tick_pos(k), fps.frame_to_seconds(k), fps.seconds_to_frame(t));
        let _ = (fps.tick_to_frame_exact(Tick(k)), fps.tick_to_frame_floor(Tick(k)), fps.as_f64());
    }
    let _ = Fps::from_blender(r.u(), r.f());
    let _ = Fps::from_f64(r.f());
    let _ = (grid_time(r.f(), r.i()), frame_sub_of(r.f(), r.f()));
});
