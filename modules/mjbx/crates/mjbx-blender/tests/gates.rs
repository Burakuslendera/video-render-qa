#![allow(missing_docs)]
//! Package D7 gates. Rule under test: what was not measured is `NOTM` (or `FAIL`), never `PASS`.

use std::collections::BTreeMap;

use mjbx_blender::adaptive::{AdaptiveOpts, AdaptiveOutcome, AdaptivePlan, verify_adaptive};
use mjbx_blender::atransfer::{
    AdaptiveInput, Archive, EventTicks, MotionBlurState, PlanGrid, classify_adaptive, evaluate_adaptive,
    min_shutter_steps, shutter_times,
};
use mjbx_blender::fk::Fk;
use mjbx_blender::gltf::{
    GltfRead, PoseSample, check_gltf, expected_positions, gate_import, read_glb, samples_from_adaptive,
    samples_from_dense, write_glb,
};
use mjbx_blender::readback::Readback;
use mjbx_blender::reduce::ReduceOpts;
use mjbx_io::gate::{GateDoc, Status};
use mjbx_io::npy::NpyArray;
use serde_json::{Value, json};

mod common;
use common::{chain_rig, f32_array, parse_rb, u8_array, wiggly_clip};

fn status(doc: &GateDoc, id: &str) -> Status {
    doc.gates.iter().find(|g| g.id == id).unwrap_or_else(|| panic!("no gate {id}")).status
}

fn plan(n: usize) -> AdaptivePlan {
    match mjbx_blender::adaptive::plan_adaptive(
        &wiggly_clip(n),
        &chain_rig(),
        mjbx_core::time::Fps::F30,
        2,
        None,
        &AdaptiveOpts { reduce: ReduceOpts::default(), dense_fallback: true },
    )
    .unwrap()
    {
        AdaptiveOutcome::Adaptive(p) => *p,
        other => panic!("{other:?}"),
    }
}

// --- classification ----------------------------------------------------------------------------------------------

#[test]
fn adaptive_error_has_no_warn_band_and_no_pass_without_a_measurement() {
    assert_eq!(classify_adaptive(Some(0.0), 4, 4), Status::Pass);
    assert_eq!(classify_adaptive(Some(1.0), 4, 4), Status::Pass, "exactly 1 mm passes");
    assert_eq!(classify_adaptive(Some(1.0000001), 4, 4), Status::Fail);
    assert_eq!(classify_adaptive(Some(0.021), 4, 4), Status::Pass, "the dense WARN band (0.02 mm) does not exist here");
    assert_eq!(classify_adaptive(Some(0.5), 3, 4), Status::Notm, "a partial comparison is not a pass");
    assert_eq!(classify_adaptive(Some(0.5), 0, 0), Status::Notm);
    assert_eq!(classify_adaptive(None, 4, 4), Status::Notm);
    assert_eq!(classify_adaptive(Some(f64::NAN), 4, 4), Status::Notm);
    assert_eq!(classify_adaptive(Some(f64::INFINITY), 4, 4), Status::Notm);
    assert_eq!(classify_adaptive(Some(-1.0), 4, 4), Status::Notm);
}

// --- shutter samples ---------------------------------------------------------------------------------------------

fn mb(on: Option<bool>, shutter: Option<f64>, pos: Option<&str>, steps: Option<u32>) -> MotionBlurState {
    MotionBlurState {
        use_motion_blur: on,
        shutter,
        position: pos.map(str::to_string),
        steps,
        engine: None,
        source: None,
    }
}

#[test]
fn shutter_times_follow_the_position_and_refuse_a_state_they_cannot_define() {
    let t = shutter_times(10, 11, &mb(Some(true), Some(0.5), Some("CENTER"), Some(3))).unwrap();
    assert_eq!(t, vec![9.75, 10.0, 10.25, 10.75, 11.0, 11.25]);
    let t = shutter_times(10, 10, &mb(Some(true), Some(0.5), Some("START"), Some(2))).unwrap();
    assert_eq!(t, vec![10.0, 10.5]);
    let t = shutter_times(10, 10, &mb(Some(true), Some(0.5), Some("END"), Some(2))).unwrap();
    assert_eq!(t, vec![9.5, 10.0]);
    for bad in [
        mb(Some(true), None, Some("CENTER"), Some(3)),
        mb(Some(true), Some(0.0), Some("CENTER"), Some(3)),
        mb(Some(true), Some(-1.0), Some("CENTER"), Some(3)),
        mb(Some(true), Some(f64::NAN), Some("CENTER"), Some(3)),
        mb(Some(true), Some(99.0), Some("CENTER"), Some(3)),
        mb(Some(true), Some(0.5), None, Some(3)),
        mb(Some(true), Some(0.5), Some("MIDDLE"), Some(3)),
        mb(Some(true), Some(0.5), Some("CENTER"), None),
        mb(Some(true), Some(0.5), Some("CENTER"), Some(0)),
        mb(Some(true), Some(0.5), Some("CENTER"), Some(1000)),
    ] {
        assert!(shutter_times(1, 2, &bad).is_err(), "{bad:?}");
    }
    assert!(shutter_times(5, 4, &mb(Some(true), Some(0.5), Some("CENTER"), Some(3))).is_err());
}

// --- check-adaptive ----------------------------------------------------------------------------------------------

const NAMES: [&str; 2] = ["a", "b"];

fn world(n: usize, pos: &[f64]) -> BTreeMap<String, NpyArray> {
    let owned: Vec<String> = NAMES.iter().map(|s| (*s).to_string()).collect();
    let mut m = BTreeMap::new();
    m.insert("names".to_string(), NpyArray::from_strings(&owned).unwrap());
    m.insert("pos".to_string(), NpyArray::from_f64(&[n, NAMES.len(), 3], pos).unwrap());
    m
}

fn shutter_arch(frames: &[f64], pos: &[f64]) -> BTreeMap<String, NpyArray> {
    let mut m = world(frames.len(), pos);
    m.insert("frames".to_string(), NpyArray::from_f64(&[frames.len()], frames).unwrap());
    m
}

struct Fixture {
    truth: BTreeMap<String, NpyArray>,
    blender: BTreeMap<String, NpyArray>,
}

/// 7 ticks, stride 3 (render frames at ticks 0, 3, 6). `bump_mm` is added to object `a` at tick `bump_tick`.
fn fixture(bump_tick: usize, bump_mm: f64) -> Fixture {
    let n = 7;
    let truth_pos: Vec<f64> = (0..n * NAMES.len() * 3).map(|i| i as f64 * 0.01).collect();
    let mut b = truth_pos.clone();
    b[bump_tick * NAMES.len() * 3] += bump_mm / 1000.0;
    let mut blender = world(n, &b);
    let frames: Vec<f64> = (0..n).map(|t| 1.0 + t as f64 / 3.0).collect();
    blender.insert("frames".to_string(), NpyArray::from_f64(&[n], &frames).unwrap());
    Fixture { truth: world(n, &truth_pos), blender }
}

/// The plan grid of the fixture: 7 ticks, 3 per scene frame, frames 1..=3.
fn grid() -> PlanGrid {
    PlanGrid { n_ticks: 7, frames_per_tick: 1.0 / 3.0, frame_start: 1, frame_end: 3 }
}

fn input<'a>(f: &'a Fixture, shutter: Option<(&'a Archive, &'a Archive)>) -> AdaptiveInput<'a> {
    AdaptiveInput {
        blender: &f.blender,
        truth: &f.truth,
        stride: Some(3),
        plan: grid(),
        events: EventTicks::Known(vec![4]),
        pinned: &[0, 4, 6],
        contact_pins: 1,
        foot_flags_known: true,
        allow_unknown_contacts: false,
        frame_range: (1, 3),
        motion_blur: Some(mb(Some(false), None, None, None)),
        plan_blur: Some("on".into()),
        plan_subticks: 4,
        shutter,
    }
}

fn run(inp: &AdaptiveInput) -> GateDoc {
    evaluate_adaptive(inp, BTreeMap::new()).unwrap()
}

#[test]
fn at01_judges_render_frames_only_and_at03_is_information() {
    // 0.8 mm on a render frame passes, 1.5 mm fails, 1.5 mm between render frames does not fail AT01
    let f = fixture(3, 0.8);
    let d = run(&input(&f, None));
    assert_eq!(status(&d, "AT01"), Status::Pass);
    assert_eq!(status(&d, "AT03"), Status::Info);
    let f = fixture(3, 1.5);
    assert_eq!(status(&run(&input(&f, None)), "AT01"), Status::Fail);
    let f = fixture(2, 1.5);
    let d = run(&input(&f, None));
    assert_eq!(status(&d, "AT01"), Status::Pass, "an error between render frames is not rendered");
    assert_eq!(status(&d, "AT03"), Status::Info, "and the all-tick view only informs");
}

#[test]
fn at01_is_notm_without_a_render_frame_grid() {
    let f = fixture(3, 0.1);
    let mut i = input(&f, None);
    i.stride = None;
    assert_eq!(status(&run(&i), "AT01"), Status::Notm);
}

#[test]
fn at01_checks_stride_tick_count_and_frame_set_against_the_plan() {
    let f = fixture(3, 0.1);
    let good = input(&f, None);
    assert_eq!(status(&run(&good), "AT01"), Status::Pass);
    let notm = |i: &AdaptiveInput, what: &str| {
        let d = run(i);
        assert_eq!(status(&d, "AT01"), Status::Notm, "{what}");
        gate(&d, "AT01").detail["reason"].as_str().unwrap().to_string()
    };
    // a stride the plan does not have: the "render frames" would be other ticks
    let mut i = input(&f, None);
    i.stride = Some(1);
    assert!(notm(&i, "stride 1 against a 3 ticks per frame plan").contains("stride"));
    i.stride = Some(2);
    notm(&i, "stride 2");
    // the plan has more ticks than the archive holds
    let mut i = input(&f, None);
    i.plan.n_ticks = 9;
    assert!(notm(&i, "tick count").contains("tick"));
    // a plan frame range that is not where the tick grid ends
    let mut i = input(&f, None);
    i.plan.frame_end = 5;
    notm(&i, "frame range");
    // the frames were not recorded at all
    let mut g = fixture(3, 0.1);
    g.blender.remove("frames");
    let i = input(&g, None);
    assert!(notm(&i, "frames not recorded").contains("not recorded"));
    // one tick measured at another frame than the plan has it
    let mut g = fixture(3, 0.1);
    let mut fr = g.blender["frames"].f64s().unwrap();
    fr[4] += 0.5;
    g.blender.insert("frames".into(), NpyArray::from_f64(&[7], &fr).unwrap());
    assert!(notm(&input(&g, None), "shifted frame").contains("tick 4"));
    // a recorded list of the wrong length is a malformed archive
    let mut g = fixture(3, 0.1);
    g.blender.insert("frames".into(), NpyArray::from_f64(&[6], &[0.0; 6]).unwrap());
    assert!(evaluate_adaptive(&input(&g, None), BTreeMap::new()).is_err());
    // the plan's own grid: 4 ticks per frame is not 3
    assert_eq!(grid().ticks_per_frame(), Some(3));
    assert_eq!(PlanGrid { frames_per_tick: 0.3, ..grid() }.ticks_per_frame(), None);
    assert_eq!(PlanGrid { frames_per_tick: f64::NAN, ..grid() }.ticks_per_frame(), None);
    assert_eq!(PlanGrid { frames_per_tick: 0.0, ..grid() }.ticks_per_frame(), None);
}

#[test]
fn at02_pins_and_the_contact_source_rules() {
    let f = fixture(4, 1.5);
    assert_eq!(status(&run(&input(&f, None)), "AT02"), Status::Fail, "a pinned tick above 1 mm fails");
    let f = fixture(4, 0.2);
    assert_eq!(status(&run(&input(&f, None)), "AT02"), Status::Pass);
    // no contact source: SKIP only when the flags were measured, else NOTM unless the run accepts it
    let mut i = input(&f, None);
    i.contact_pins = 0;
    i.events = EventTicks::Known(vec![]);
    assert_eq!(status(&run(&i), "AT02"), Status::Skip, "the clip lists nothing to pin and its flags were measured");
    i.foot_flags_known = false;
    assert_eq!(status(&run(&i), "AT02"), Status::Notm, "unknown flags must not be skipped silently");
    i.allow_unknown_contacts = true;
    assert_eq!(status(&run(&i), "AT02"), Status::Warn, "the flag never turns a gap into a pass or a skip");
}

fn gate<'d>(d: &'d GateDoc, id: &str) -> &'d mjbx_io::gate::Gate {
    d.gates.iter().find(|g| g.id == id).unwrap()
}

#[test]
fn at02_every_expected_event_tick_must_be_pinned() {
    // the plan pins 0, 4, 6; the clip says hits at 4 and 5: tick 5 is a hit nobody pinned (the P2/P3 second hit)
    let f = fixture(5, 0.4);
    let mut i = input(&f, None);
    i.events = EventTicks::Known(vec![4, 5]);
    let d = run(&i);
    assert_eq!(status(&d, "AT02"), Status::Fail, "an unpinned hit is a failure even when its error is small");
    assert_eq!(gate(&d, "AT02").detail["missing_event_ticks"], json!([5]));
    i.events = EventTicks::Known(vec![4]);
    assert_eq!(status(&run(&i), "AT02"), Status::Pass);
    // a contact frame outside the plan's pins is the same failure
    i.events = EventTicks::Known(vec![1, 4]);
    assert_eq!(status(&run(&i), "AT02"), Status::Fail);
}

#[test]
fn at02_without_the_clips_events_it_is_notm_and_the_allow_flag_makes_it_warn_never_pass() {
    let f = fixture(4, 0.2);
    let mut i = input(&f, None);
    i.events = EventTicks::Unknown("import without events".into());
    let d = run(&i);
    assert_eq!(status(&d, "AT02"), Status::Notm, "pins exist but the hits are unknown: not a pass");
    assert!(gate(&d, "AT02").detail["reason"].as_str().unwrap().contains("not available"));
    i.allow_unknown_contacts = true;
    let d = run(&i);
    assert_eq!(status(&d, "AT02"), Status::Warn);
    let why = gate(&d, "AT02").detail["reason"].as_str().unwrap();
    assert!(why.contains("NOT pinned"), "{why}");
    assert_eq!(gate(&d, "AT02").detail["hits_pinned"], json!(false));
}

#[test]
fn at02_a_pin_outside_the_clip_is_an_error_not_a_pass() {
    let f = fixture(4, 0.2);
    let mut i = input(&f, None);
    i.pinned = &[0, 99];
    assert!(evaluate_adaptive(&i, BTreeMap::new()).is_err());
}

#[test]
fn nan_and_mismatched_positions_never_pass() {
    let mut f = fixture(3, 0.1);
    let mut pos = f.blender["pos"].f64s().unwrap();
    pos[3] = f64::NAN;
    f.blender.insert("pos".into(), NpyArray::from_f64(&[7, 2, 3], &pos).unwrap());
    assert!(evaluate_adaptive(&input(&f, None), BTreeMap::new()).is_err(), "NaN positions are an error");
    let f = fixture(3, 0.1);
    let mut short = f.blender.clone();
    short.insert("pos".into(), NpyArray::from_f64(&[6, 2, 3], &vec![0.0; 36]).unwrap());
    let g = Fixture { truth: f.truth.clone(), blender: short };
    assert!(evaluate_adaptive(&input(&g, None), BTreeMap::new()).is_err(), "tick counts differ");
}

fn mb_on() -> MotionBlurState {
    mb(Some(true), Some(0.5), Some("CENTER"), Some(4))
}

fn shutter_pair(good_frames: bool, bump_mm: f64) -> (BTreeMap<String, NpyArray>, BTreeMap<String, NpyArray>) {
    let frames = shutter_times(1, 3, &mb_on()).unwrap();
    let pos: Vec<f64> = (0..frames.len() * 6).map(|i| 0.5 + i as f64 * 0.001).collect();
    let mut b = pos.clone();
    b[0] += bump_mm / 1000.0;
    let fr: Vec<f64> = if good_frames { frames } else { frames.iter().map(|f| f + 0.125).collect() };
    (shutter_arch(&fr, &b), shutter_arch(&fr, &pos))
}

#[test]
fn mb01_every_unmeasured_case_is_notm_and_blur_off_is_skip() {
    let f = fixture(3, 0.1);
    // blur off
    assert_eq!(status(&run(&input(&f, None)), "MB01"), Status::Skip);
    // blur state not read at all
    let mut i = input(&f, None);
    i.motion_blur = None;
    assert_eq!(status(&run(&i), "MB01"), Status::Notm);
    // use_motion_blur unreadable
    i.motion_blur = Some(mb(None, Some(0.5), Some("CENTER"), Some(4)));
    assert_eq!(status(&run(&i), "MB01"), Status::Notm);
    // blur on, samples never measured
    i.motion_blur = Some(mb_on());
    assert_eq!(status(&run(&i), "MB01"), Status::Notm, "blur on without a measurement must not pass");
    // blur on, but the shutter or the position could not be read
    let (b, t) = shutter_pair(true, 0.0);
    i.shutter = Some((&b, &t));
    for bad in [
        mb(Some(true), None, Some("CENTER"), Some(4)),
        mb(Some(true), Some(0.5), None, Some(4)),
        mb(Some(true), Some(0.0), Some("CENTER"), Some(4)),
        mb(Some(true), Some(0.5), Some("CENTER"), Some(0)),
    ] {
        i.motion_blur = Some(bad);
        assert_eq!(status(&run(&i), "MB01"), Status::Notm);
    }
}

#[test]
fn mb01_needs_a_sample_every_half_tick() {
    // 3 ticks per frame, 0.5 frame shutter: ceil(2 * 0.5 * 3) + 1 = 4 samples
    assert_eq!(min_shutter_steps(0.5, 3), 4);
    assert_eq!(min_shutter_steps(1.0, 20), 41);
    assert_eq!(min_shutter_steps(0.01, 1), 3, "never fewer than 3 samples: the two ends and the middle");
    let f = fixture(3, 0.1);
    let mut i = input(&f, None);
    // 2 samples per frame (what a scene default of a few samples gives) cannot see between ticks
    i.motion_blur = Some(mb(Some(true), Some(0.5), Some("CENTER"), Some(2)));
    let frames = shutter_times(1, 3, i.motion_blur.as_ref().unwrap()).unwrap();
    let pos: Vec<f64> = vec![0.5; frames.len() * 6];
    let (b, t) = (shutter_arch(&frames, &pos), shutter_arch(&frames, &pos));
    i.shutter = Some((&b, &t));
    let d = run(&i);
    assert_eq!(status(&d, "MB01"), Status::Notm, "fewer samples than the plan needs is never a pass");
    assert_eq!(gate(&d, "MB01").detail["min_steps"], json!(4));
    // exactly the minimum passes, one fewer does not
    i.motion_blur = Some(mb(Some(true), Some(0.5), Some("CENTER"), Some(4)));
    let frames = shutter_times(1, 3, i.motion_blur.as_ref().unwrap()).unwrap();
    let pos: Vec<f64> = vec![0.5; frames.len() * 6];
    let (b, t) = (shutter_arch(&frames, &pos), shutter_arch(&frames, &pos));
    i.shutter = Some((&b, &t));
    assert_eq!(status(&run(&i), "MB01"), Status::Pass);
    i.motion_blur = Some(mb(Some(true), Some(0.5), Some("CENTER"), Some(3)));
    let frames = shutter_times(1, 3, i.motion_blur.as_ref().unwrap()).unwrap();
    let pos: Vec<f64> = vec![0.5; frames.len() * 6];
    let (b, t) = (shutter_arch(&frames, &pos), shutter_arch(&frames, &pos));
    i.shutter = Some((&b, &t));
    assert_eq!(status(&run(&i), "MB01"), Status::Notm);
    // without a whole-tick frame grid the density cannot be set
    i.stride = None;
    assert_eq!(status(&run(&i), "MB01"), Status::Notm);
}

#[test]
fn mb01_pass_fail_and_a_shifted_or_short_sample_list() {
    let f = fixture(3, 0.1);
    let mut i = input(&f, None);
    i.motion_blur = Some(mb_on());
    let (b, t) = shutter_pair(true, 0.9);
    i.shutter = Some((&b, &t));
    assert_eq!(status(&run(&i), "MB01"), Status::Pass);
    let (b, t) = shutter_pair(true, 1.4);
    i.shutter = Some((&b, &t));
    assert_eq!(status(&run(&i), "MB01"), Status::Fail, "an error only at a shutter sample must fail");
    let (b, t) = shutter_pair(false, 0.0);
    i.shutter = Some((&b, &t));
    assert_eq!(status(&run(&i), "MB01"), Status::Notm, "samples taken at other times than the shutter defines");
    // a short list: drop the last sample from both archives
    let frames = shutter_times(1, 3, &mb_on()).unwrap();
    let m = frames.len() - 1;
    let pos: Vec<f64> = vec![0.5; m * 6];
    let (b, t) = (shutter_arch(&frames[..m], &pos), shutter_arch(&frames[..m], &pos));
    i.shutter = Some((&b, &t));
    assert_eq!(status(&run(&i), "MB01"), Status::Notm, "fewer samples than the shutter defines");
}

// --- verify-apply for adaptive plans -----------------------------------------------------------------------------

fn adaptive_readback(plan: &AdaptivePlan) -> (Readback, BTreeMap<String, NpyArray>) {
    let mut arrays = BTreeMap::new();
    let mut curves = Vec::new();
    for (i, (c, ch)) in plan.curves.iter().zip(&plan.channels).enumerate() {
        let m = ch.ticks.len();
        let co: Vec<f32> = (0..m).flat_map(|k| [ch.frames[k] as f32, ch.values[k] as f32]).collect();
        let hl: Vec<f32> = ch.hl.iter().flat_map(|h| [h[0] as f32, h[1] as f32]).collect();
        let hr: Vec<f32> = ch.hr.iter().flat_map(|h| [h[0] as f32, h[1] as f32]).collect();
        arrays.insert(format!("c{i}_co"), f32_array(&[m, 2], &co));
        arrays.insert(format!("c{i}_interp"), u8_array(&vec![2u8; m]));
        arrays.insert(format!("c{i}_hl"), f32_array(&[m, 2], &hl));
        arrays.insert(format!("c{i}_hr"), f32_array(&[m, 2], &hr));
        arrays.insert(format!("c{i}_hlt"), u8_array(&vec![0u8; m]));
        arrays.insert(format!("c{i}_hrt"), u8_array(&vec![0u8; m]));
        curves.push(json!({"path": c.path, "index": c.index, "n_keys": m}));
    }
    let tables = json!({
        "interpolation": [["CONSTANT",0],["LINEAR",1],["BEZIER",2],["BACK",3],["BOUNCE",4],["CIRC",5],["CUBIC",6],["ELASTIC",7],["EXPO",8],["QUAD",9],["QUART",10],["QUINT",11],["SINE",12]],
        "handle_type": [["FREE",0],["AUTO",1],["VECTOR",2],["ALIGNED",3],["AUTO_CLAMPED",4]],
        "easing": [["AUTO",0],["EASE_IN",1],["EASE_OUT",2],["EASE_IN_OUT",3]],
    });
    let markers: Vec<Value> = plan.markers.iter().map(|m| json!({"name": m.name, "frame": m.frame})).collect();
    let rb = json!({
        "schema": "mjbx-blender-readback/1", "blender": "5.3.0", "enum_tables": tables,
        "scene": {"fps": plan.scene.fps, "fps_base": plan.scene.fps_base, "frame_start": plan.scene.frame_start, "frame_end": plan.scene.frame_end},
        "curves": curves, "markers": markers, "write_seconds": 0.01,
        "write_order": ["co", "interpolation", "handle_types", "handles", "update", "readback"],
    });
    (parse_rb(&rb), arrays)
}

fn verify(plan: &AdaptivePlan, rb: &Readback, arrays: &BTreeMap<String, NpyArray>) -> GateDoc {
    verify_adaptive(plan, rb, arrays, BTreeMap::new()).unwrap()
}

#[test]
fn a_perfect_adaptive_readback_passes_w01_to_w13() {
    let p = plan(90);
    let (rb, arrays) = adaptive_readback(&p);
    let d = verify(&p, &rb, &arrays);
    for id in ["W01", "W02", "W03", "W04", "W05", "W06", "W07", "W08", "W11", "W12", "W13"] {
        assert_eq!(status(&d, id), Status::Pass, "{id}");
    }
    assert_eq!(status(&d, "W09"), Status::Info);
    assert_eq!(status(&d, "W10"), Status::Info, "self-attested write order is information only");
}

#[test]
fn w11_auto_handles_fail_because_update_would_move_them() {
    let p = plan(90);
    let (rb, mut arrays) = adaptive_readback(&p);
    let m = p.channels[2].ticks.len();
    arrays.insert("c2_hlt".into(), u8_array(&vec![1u8; m])); // AUTO
    assert_eq!(status(&verify(&p, &rb, &arrays), "W11"), Status::Fail);
}

#[test]
fn w12_a_moved_handle_fails() {
    let p = plan(90);
    let (rb, mut arrays) = adaptive_readback(&p);
    let m = p.channels[4].ticks.len();
    let mut hr: Vec<f32> =
        arrays["c4_hr"].data.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    hr[1] += 1e-3;
    arrays.insert("c4_hr".into(), f32_array(&[m, 2], &hr));
    assert_eq!(status(&verify(&p, &rb, &arrays), "W12"), Status::Fail);
}

#[test]
fn w13_a_pinned_tick_that_lost_its_key_fails() {
    let p = plan(90);
    let (rb, mut arrays) = adaptive_readback(&p);
    // move the frame of the contact key of curve 0 off its tick (the key count stays the same)
    let mid = p.pinned_ticks[1];
    let pos = p.channels[0].ticks.binary_search(&mid).unwrap();
    let m = p.channels[0].ticks.len();
    let mut co: Vec<f32> =
        arrays["c0_co"].data.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    co[2 * pos] += 0.25;
    arrays.insert("c0_co".into(), f32_array(&[m, 2], &co));
    let d = verify(&p, &rb, &arrays);
    assert_eq!(status(&d, "W13"), Status::Fail);
    assert_eq!(status(&d, "W03"), Status::Fail, "and the frame itself no longer equals the plan");
}

#[test]
fn missing_arrays_are_notm_not_pass() {
    let p = plan(90);
    let (rb, _) = adaptive_readback(&p);
    let d = verify(&p, &rb, &BTreeMap::new());
    for id in ["W03", "W04", "W05", "W11", "W12", "W13"] {
        assert_eq!(status(&d, id), Status::Notm, "{id} without any array");
    }
    // one curve without its handle arrays: the groups compare fewer than all keys and cannot pass
    let (rb, mut arrays) = adaptive_readback(&p);
    arrays.remove("c3_hl");
    let d = verify(&p, &rb, &arrays);
    assert_ne!(status(&d, "W12"), Status::Pass);
    assert_ne!(status(&d, "W03"), Status::Pass);
}

#[test]
fn a_wrong_interpolation_or_key_count_fails() {
    let p = plan(90);
    let (rb, mut arrays) = adaptive_readback(&p);
    let m = p.channels[1].ticks.len();
    arrays.insert("c1_interp".into(), u8_array(&vec![1u8; m])); // LINEAR
    assert_eq!(status(&verify(&p, &rb, &arrays), "W05"), Status::Fail);
    let (rb0, arrays0) = adaptive_readback(&p);
    let mut p2 = p.clone();
    p2.curves[0].n_keys += 1;
    assert_eq!(status(&verify(&p2, &rb0, &arrays0), "W02"), Status::Fail);
}

// --- glTF --------------------------------------------------------------------------------------------------------

fn gltf_fixture() -> (Fk, Vec<PoseSample>, Vec<u8>) {
    let p = plan(90);
    let fk = Fk::new(&chain_rig()).unwrap();
    let samples = samples_from_adaptive(&p, &fk).unwrap();
    let glb = write_glb(&fk, "test", &samples, 30.0).unwrap();
    (fk, samples, glb)
}

#[test]
fn gltf_round_trip_is_within_1e_minus_5_and_deterministic() {
    let (fk, samples, glb) = gltf_fixture();
    let read = read_glb(&glb).unwrap();
    let d = check_gltf(&read, &fk, &samples, 30.0, BTreeMap::new()).unwrap();
    assert_eq!(status(&d, "GT01"), Status::Pass);
    assert_eq!(status(&d, "GT02"), Status::Pass);
    let max = d.gates.iter().find(|g| g.id == "GT01").unwrap().value.as_ref().unwrap().as_f64().unwrap();
    assert!(max <= 1e-5, "{max}");
    assert_eq!(glb, write_glb(&fk, "test", &samples, 30.0).unwrap(), "the same poses must give the same bytes");
}

#[test]
fn gltf_missing_objects_samples_or_interpolation_are_not_a_pass() {
    let (fk, samples, glb) = gltf_fixture();
    let good = read_glb(&glb).unwrap();
    // a leaf missing from the file
    let mut r: GltfRead = good.clone();
    let drop = r.keys.remove(1);
    for row in &mut r.positions {
        row.remove(1);
    }
    let d = check_gltf(&r, &fk, &samples, 30.0, BTreeMap::new()).unwrap();
    assert_eq!(status(&d, "GT01"), Status::Notm, "missing {drop}");
    // fewer samples than expected
    let mut r = good.clone();
    r.positions.pop();
    r.times.pop();
    assert_eq!(status(&check_gltf(&r, &fk, &samples, 30.0, BTreeMap::new()).unwrap(), "GT01"), Status::Notm);
    // a NaN
    let mut r = good.clone();
    r.positions[2][0] = [f64::NAN; 3];
    assert_eq!(status(&check_gltf(&r, &fk, &samples, 30.0, BTreeMap::new()).unwrap(), "GT01"), Status::Notm);
    // a position off by 1 mm fails
    let mut r = good.clone();
    r.positions[2][0][1] += 1e-3;
    assert_eq!(status(&check_gltf(&r, &fk, &samples, 30.0, BTreeMap::new()).unwrap(), "GT01"), Status::Fail);
    // a Z-up reading of a Y-up file (the conversion skipped) cannot match
    let mut r = good.clone();
    for row in &mut r.positions {
        for p in row.iter_mut() {
            *p = [p[0], p[2], -p[1]];
        }
    }
    assert_eq!(status(&check_gltf(&r, &fk, &samples, 30.0, BTreeMap::new()).unwrap(), "GT01"), Status::Fail);
    // interpolation: a STEP sampler, none at all, and a shifted time axis
    let mut r = good.clone();
    r.interpolations[0] = "STEP".into();
    assert_eq!(status(&check_gltf(&r, &fk, &samples, 30.0, BTreeMap::new()).unwrap(), "GT02"), Status::Fail);
    let mut r = good.clone();
    r.interpolations.clear();
    assert_eq!(status(&check_gltf(&r, &fk, &samples, 30.0, BTreeMap::new()).unwrap(), "GT02"), Status::Notm);
    let mut r = good.clone();
    r.times[1] += 0.01;
    assert_eq!(status(&check_gltf(&r, &fk, &samples, 30.0, BTreeMap::new()).unwrap(), "GT02"), Status::Fail);
}

#[test]
fn gltf_reader_rejects_damaged_files() {
    let (_, _, glb) = gltf_fixture();
    assert!(read_glb(&glb[..glb.len() - 7]).is_err());
    assert!(read_glb(&glb[..10]).is_err());
    let mut bad = glb.clone();
    bad[0] ^= 0xff;
    assert!(read_glb(&bad).is_err());
    assert!(read_glb(&[]).is_err());
}

#[test]
fn gltf_writer_refuses_no_samples_and_a_bad_rate() {
    let (fk, samples, _) = gltf_fixture();
    assert!(write_glb(&fk, "x", &[], 30.0).is_err());
    assert!(write_glb(&fk, "x", &samples, 0.0).is_err());
    assert!(write_glb(&fk, "x", &samples, f64::NAN).is_err());
    let mut s = samples.clone();
    s[0].theta.pop();
    assert!(write_glb(&fk, "x", &s, 30.0).is_err());
}

#[test]
fn gltf_dense_samples_equal_the_dense_plan_poses() {
    let fk = Fk::new(&chain_rig()).unwrap();
    let dense = mjbx_blender::plan::plan_import(
        &wiggly_clip(60),
        &chain_rig(),
        &mjbx_blender::plan::ImportOpts { scene_fps: mjbx_core::time::Fps::F30, frame_start: 2, stride: 1, name: None },
    )
    .unwrap();
    let s = samples_from_dense(&dense, &fk).unwrap();
    assert_eq!(s.len(), 60);
    let e = expected_positions(&fk, &s);
    assert_eq!(e.len(), 60);
    assert_eq!(e[0].len(), fk.objects.len());
}

#[test]
fn gltf_dense_samples_keep_the_recorded_angle_only_for_a_keep_plan() {
    use mjbx_blender::plan::{ImportOpts, JointRange, plan_import_with};
    let fk = Fk::new(&chain_rig()).unwrap();
    let mut c = wiggly_clip(60);
    let name = c.clip.joints.keys().next().unwrap().clone();
    let h = fk.hinges.iter().position(|h| h.name == name).unwrap();
    let hi = fk.hinges[h].range[1];
    c.clip.joints.get_mut(&name).unwrap()[10] = hi + 0.5;
    let o = ImportOpts { scene_fps: mjbx_core::time::Fps::F30, frame_start: 0, stride: 1, name: None };
    let keep = plan_import_with(&c, &chain_rig(), &o, JointRange::Keep).unwrap();
    let clamp = plan_import_with(&c, &chain_rig(), &o, JointRange::Clamp).unwrap();
    let sk = samples_from_dense(&keep, &fk).unwrap();
    let sc = samples_from_dense(&clamp, &fk).unwrap();
    let q0 = fk.hinges[h].qpos0;
    assert!((sk[10].theta[h] + q0 - (hi + 0.5)).abs() < 1e-12, "keep shows the recorded angle");
    assert!((sc[10].theta[h] + q0 - hi).abs() < 1e-12, "clamp shows the range edge");
    // every other sample is the same under both
    for i in (0..60).filter(|&i| i != 10) {
        assert_eq!(sk[i].theta, sc[i].theta, "sample {i}");
    }
}

#[test]
fn gt04_blender_import_nan_means_notm_and_a_shift_fails() {
    let (fk, samples, _) = gltf_fixture();
    let exp = expected_positions(&fk, &samples);
    let (ns, no) = (samples.len(), fk.objects.len());
    let flat: Vec<f64> = exp.iter().flat_map(|r| r.iter().flat_map(|p| p.iter().copied())).collect();
    let mk = |v: &[f64]| {
        let mut m = BTreeMap::new();
        m.insert("names".to_string(), NpyArray::from_strings(&fk.keys()).unwrap());
        m.insert("pos".to_string(), NpyArray::from_f64(&[ns, no, 3], v).unwrap());
        m
    };
    assert_eq!(status(&gate_import(&mk(&flat), &mk(&flat), BTreeMap::new()).unwrap(), "GT04"), Status::Pass);
    let mut nan = flat.clone();
    nan[0] = f64::NAN;
    nan[1] = f64::NAN;
    nan[2] = f64::NAN;
    assert_eq!(
        status(&gate_import(&mk(&nan), &mk(&flat), BTreeMap::new()).unwrap(), "GT04"),
        Status::Notm,
        "an object the importer did not make"
    );
    let mut shifted = flat.clone();
    shifted[5] += 1e-4;
    assert_eq!(status(&gate_import(&mk(&shifted), &mk(&flat), BTreeMap::new()).unwrap(), "GT04"), Status::Fail);
    let all_nan = vec![f64::NAN; flat.len()];
    assert_eq!(status(&gate_import(&mk(&all_nan), &mk(&flat), BTreeMap::new()).unwrap(), "GT04"), Status::Notm);
    // a NaN in the truth is an error, never a pass
    assert!(gate_import(&mk(&flat), &mk(&all_nan), BTreeMap::new()).is_err());
}

fn put_nan(arrays: &mut BTreeMap<String, NpyArray>, name: &str, at: usize) {
    let a = arrays.get_mut(name).unwrap();
    a.data[at * 4..at * 4 + 4].copy_from_slice(&f32::NAN.to_le_bytes());
}

#[test]
fn a_nan_in_the_adaptive_readback_fails_w03_w04_and_w12() {
    let p = plan(90);
    for (array, at, gate) in [("c1_co", 2, "W03"), ("c1_co", 3, "W04"), ("c3_hl", 1, "W12"), ("c3_hr", 0, "W12")] {
        let (rb, mut arrays) = adaptive_readback(&p);
        put_nan(&mut arrays, array, at);
        let d = verify(&p, &rb, &arrays);
        assert_eq!(status(&d, gate), Status::Fail, "{array}[{at}] -> {gate}");
        assert_eq!(gate_of(&d, gate).detail["non_finite_readback"], true);
    }
    // the last value of the last curve
    let (rb, mut arrays) = adaptive_readback(&p);
    let last = p.curves.len() - 1;
    let m = p.channels[last].ticks.len();
    put_nan(&mut arrays, &format!("c{last}_co"), 2 * m - 1);
    assert_eq!(status(&verify(&p, &rb, &arrays), "W04"), Status::Fail);
}

fn gate_of<'d>(d: &'d GateDoc, id: &str) -> &'d mjbx_io::gate::Gate {
    d.gates.iter().find(|g| g.id == id).unwrap()
}

#[test]
fn mb01_the_plan_must_have_been_made_for_the_blur_the_scene_has() {
    let f = fixture(3, 0.1);
    let (b, t) = shutter_pair(true, 0.0);
    let mut i = input(&f, Some((&b, &t)));
    i.motion_blur = Some(mb_on());
    // a plan made for blur, with the between-tick bound: measured
    assert_eq!(status(&run(&i), "MB01"), Status::Pass);
    // a plan that declared blur off, a scene that has it: the assumption does not cover this render
    i.plan_blur = Some("off".into());
    let d = run(&i);
    assert_eq!(status(&d, "MB01"), Status::Notm, "blur off in the plan, blur on in the scene");
    assert!(gate(&d, "MB01").detail["reason"].as_str().unwrap().contains("off"));
    // a plan that does not say
    i.plan_blur = None;
    assert_eq!(status(&run(&i), "MB01"), Status::Notm);
    // a plan reduced without the between-tick bound, whatever it declared
    i.plan_blur = Some("on".into());
    i.plan_subticks = 0;
    assert_eq!(status(&run(&i), "MB01"), Status::Notm, "no bound between ticks");
    // blur off in the scene stays a SKIP, and the reason says whose statement it is
    let mut j = input(&f, None);
    j.plan_blur = Some("off".into());
    let mut st = mb(Some(false), None, None, None);
    st.source = Some("input".into());
    j.motion_blur = Some(st);
    let d = run(&j);
    assert_eq!(status(&d, "MB01"), Status::Skip);
    let g = gate(&d, "MB01");
    assert!(g.detail["reason"].as_str().unwrap().contains("caller stated"), "{}", g.detail["reason"]);
    assert_eq!(g.detail["state_source"], "input");
}
