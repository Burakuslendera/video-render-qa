//! Golden vectors produced by the physanim and motion_archive Python references
//! (`tools/gen_golden.py` and `tools/gen_timebase_golden.py`).
//! Sign-only and rational-time operations must match exactly; numeric ones to 1e-12.

#![forbid(unsafe_code)]

use mjbx_core::quat::{self, Quat};
use mjbx_core::time::{self, Fps, RateSpelling, Tick};
use serde_json::Value;

const TOL: f64 = 1e-12;

fn doc() -> Value {
    // include_str! (not a file read) so the test also runs under Miri's isolation; Miri gets the cut-down copy
    let text = if cfg!(miri) {
        include_str!("golden/physanim_golden_small.json")
    } else {
        include_str!("golden/physanim_golden.json")
    };
    serde_json::from_str(text).expect("golden json")
}

fn quats(v: &Value) -> Vec<Quat> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let r = r.as_array().unwrap();
            Quat::new(r[0].as_f64().unwrap(), r[1].as_f64().unwrap(), r[2].as_f64().unwrap(), r[3].as_f64().unwrap())
        })
        .collect()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn max_diff(a: &[Quat], b: &[Quat]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).flat_map(|(x, y)| (0..4).map(move |i| (x.0[i] - y.0[i]).abs())).fold(0.0, f64::max)
}

#[test]
fn golden_file_is_the_expected_kind() {
    let d = doc();
    assert_eq!(d["format"], "mjbx-core-golden");
    assert!(d["cases"]["tracks"].as_array().unwrap().len() >= if cfg!(miri) { 3 } else { 8 });
}

#[test]
fn continuous_and_hemisphere_fix_match_physanim_exactly() {
    let d = doc();
    let mut flips_total = 0;
    for (i, case) in d["cases"]["tracks"].as_array().unwrap().iter().enumerate() {
        let input = quats(&case["input"]);
        let mut c = input.clone();
        flips_total += quat::make_continuous(&mut c).unwrap();
        assert_eq!(max_diff(&c, &quats(&case["continuous"])), 0.0, "continuous_quats, track {i}");
        let mut h = input.clone();
        quat::hemisphere_fix(&mut h).unwrap();
        assert_eq!(max_diff(&h, &quats(&case["hemisphere_fix"])), 0.0, "hemisphere_fix, track {i}");
        // the fixed track passes the rule checks (unit-length is not required for the sign rule)
        quat::check_hemisphere(&h).unwrap_or_else(|e| panic!("track {i}: {e}"));
    }
    assert!(flips_total > if cfg!(miri) { 5 } else { 50 }, "golden tracks must actually contain flips ({flips_total})");
}

#[test]
fn d1_flip_scenario_is_repaired_to_the_unflipped_track() {
    let d = doc();
    let case = &d["cases"]["d1_scenario"];
    let (unflipped, mut flipped) = (quats(&case["unflipped"]), quats(&case["flipped"]));
    quat::make_continuous(&mut flipped).unwrap();
    assert_eq!(max_diff(&unflipped, &flipped), 0.0);
}

#[test]
fn frame_sub_and_grid_time_match_physanim() {
    let d = doc();
    let cases = d["cases"]["frame_sub"].as_array().unwrap();
    assert!(cases.len() >= if cfg!(miri) { 10 } else { 30 });
    for c in cases {
        let (t, t0) = (c["t_sim"].as_f64().unwrap(), c["t0"].as_f64().unwrap());
        assert_eq!(time::frame_sub_of(t, t0).unwrap(), c["frame_sub"].as_i64().unwrap(), "t={t} t0={t0}");
    }
    for c in d["cases"]["grid_t"].as_array().unwrap() {
        let t0 = c["t0"].as_f64().unwrap();
        for (k, want) in floats(&c["t"]).into_iter().enumerate() {
            assert!((time::grid_time(t0, k as i64) - want).abs() <= TOL, "grid t0={t0} k={k}");
        }
    }
}

#[test]
fn qmul_matches_physanim() {
    let d = doc();
    let c = &d["cases"]["qmul"];
    let (a, b, ab) = (quats(&c["a"]), quats(&c["b"]), quats(&c["ab"]));
    let got: Vec<Quat> = a.iter().zip(&b).map(|(x, y)| x.mul(*y)).collect();
    let m = max_diff(&got, &ab);
    assert!(m <= TOL, "qmul max diff {m:e}");
}

#[test]
fn log_exp_angle_slerp_match_numpy_reference() {
    let d = doc();
    let c = &d["cases"]["log"];
    let (q, want) = (quats(&c["q"]), c["log"].as_array().unwrap());
    let mut worst: f64 = 0.0;
    for (q, w) in q.iter().zip(want) {
        let w = floats(w);
        let g = q.log();
        for i in 0..3 {
            worst = worst.max((g[i] - w[i]).abs());
        }
    }
    assert!(worst <= TOL, "log max diff {worst:e}");

    let c = &d["cases"]["exp"];
    let (v, want) = (c["v"].as_array().unwrap(), quats(&c["q"]));
    let got: Vec<Quat> = v
        .iter()
        .map(|r| {
            let r = floats(r);
            Quat::exp([r[0], r[1], r[2]])
        })
        .collect();
    let m = max_diff(&got, &want);
    assert!(m <= TOL, "exp max diff {m:e}");

    let c = &d["cases"]["angle"];
    let (a, b, want) = (quats(&c["a"]), quats(&c["b"]), floats(&c["angle"]));
    let m = a.iter().zip(&b).zip(&want).map(|((x, y), w)| (x.angle_to(*y) - w).abs()).fold(0.0, f64::max);
    assert!(m <= TOL, "angle max diff {m:e}");

    let c = &d["cases"]["slerp"];
    let (a, b, t, want) = (quats(&c["a"]), quats(&c["b"]), floats(&c["t"]), quats(&c["q"]));
    let got: Vec<Quat> = (0..a.len()).map(|i| a[i].slerp(b[i], t[i])).collect();
    let m = max_diff(&got, &want);
    assert!(m <= TOL, "slerp max diff {m:e}");
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
    0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
    0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            h: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (slot, chunk) in w[..16].iter_mut().zip(block.chunks_exact(4)) {
            *slot = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for (&k_i, &w_i) in SHA256_K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(k_i).wrapping_add(w_i);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        while !data.is_empty() {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.h, &block);
                self.buf_len = 0;
            }
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len * 8;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.h, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.h, &block);
        let mut out = String::with_capacity(64);
        for word in self.h {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn timebase_doc() -> Value {
    serde_json::from_str(include_str!("golden/timebase_golden.json")).expect("timebase golden json")
}

fn blender_fps_doc() -> Value {
    serde_json::from_str(include_str!("golden/blender_fps_252_golden.json")).expect("blender fps golden json")
}

#[test]
fn timebase_frame_to_tick_pos_golden_vectors() {
    let d = timebase_doc();
    assert_eq!(d["format"], "mjbx-timebase-golden");
    assert_eq!(d["rev"], 1);
    let vectors = d["vectors"].as_array().expect("vectors array");
    assert_eq!(vectors.len(), 810);

    for (i, row) in vectors.iter().enumerate() {
        let r = row.as_array().expect("vector tuple");
        let num = r[0].as_u64().unwrap() as u32;
        let den = r[1].as_u64().unwrap() as u32;
        let k = r[2].as_i64().unwrap();
        let want_floor = r[3].as_i64().unwrap();
        let want_rem = r[4].as_u64().unwrap() as u32;
        let want_div = r[5].as_u64().unwrap() as u32;

        let fps = Fps::new(num, den).expect("valid rate");
        let (got_tick, got_rem, got_div) = fps.frame_to_tick_pos(k).expect("frame_to_tick_pos");
        assert_eq!(
            (got_tick, got_rem, got_div),
            (Tick(want_floor), want_rem, want_div),
            "vector {i}: fps={num}/{den} k={k}"
        );
    }
}

#[test]
fn timebase_frame_to_tick_pos_full_sweep_matches_golden_sha256() {
    if cfg!(miri) {
        return;
    }
    let d = timebase_doc();
    assert_eq!(d["format"], "mjbx-timebase-golden");
    assert_eq!(d["rev"], 1);

    let rates: Vec<(u32, u32)> = d["rates"]
        .as_array()
        .expect("rates array")
        .iter()
        .map(|r| {
            let pair = r.as_array().unwrap();
            (pair[0].as_u64().unwrap() as u32, pair[1].as_u64().unwrap() as u32)
        })
        .collect();
    assert_eq!(rates.len(), 10);

    let sweep = &d["sweep"];
    let seed = sweep["seed"].as_u64().unwrap();
    let pos_min = sweep["pos_min"].as_i64().unwrap();
    let pos_max = sweep["pos_max"].as_i64().unwrap();
    let neg_min = sweep["neg_min"].as_i64().unwrap();
    let neg_max = sweep["neg_max"].as_i64().unwrap();
    let rand_count = sweep["rand_count"].as_u64().unwrap() as usize;
    let rand_max = sweep["rand_max"].as_u64().unwrap();
    let want_total = sweep["total_cases"].as_u64().unwrap();
    let want_sha256 = sweep["sha256"].as_str().unwrap();

    let mut state = seed;
    let modulus = rand_max + 1;
    let mut rand_ks = Vec::with_capacity(rand_count);
    for _ in 0..rand_count {
        rand_ks.push((splitmix64_next(&mut state) % modulus) as i64);
    }

    let mut hasher = Sha256::new();
    let mut total_cases = 0u64;
    let mut hash_eval = |num: u32, den: u32, fps: Fps, k: i64| {
        let (Tick(floor), rem, div) = fps.frame_to_tick_pos(k).expect("frame_to_tick_pos");
        let mut row = [0u8; 32];
        row[0..4].copy_from_slice(&num.to_le_bytes());
        row[4..8].copy_from_slice(&den.to_le_bytes());
        row[8..16].copy_from_slice(&k.to_le_bytes());
        row[16..24].copy_from_slice(&floor.to_le_bytes());
        row[24..28].copy_from_slice(&rem.to_le_bytes());
        row[28..32].copy_from_slice(&div.to_le_bytes());
        hasher.update(&row);
        total_cases += 1;
    };

    for (num, den) in rates {
        let fps = Fps::new(num, den).expect("valid rate");
        for k in pos_min..=pos_max {
            hash_eval(num, den, fps, k);
        }
        for &k in &rand_ks {
            hash_eval(num, den, fps, k);
        }
        for k in neg_min..=neg_max {
            hash_eval(num, den, fps, k);
        }
    }

    assert_eq!(total_cases, want_total);
    assert_eq!(hasher.finalize_hex(), want_sha256);
}

#[test]
fn blender_fps_252_pairs_match_golden() {
    let d = blender_fps_doc();
    assert_eq!(d["format"], "mjbx-blender-fps-252-golden");
    assert_eq!(d["rev"], 1);

    let pairs = d["pairs"].as_array().expect("pairs array");
    assert_eq!(pairs.len(), 252);
    for (i, entry) in pairs.iter().enumerate() {
        let fps = entry["fps"].as_u64().unwrap() as u32;
        let fps_base = entry["fps_base"].as_f64().unwrap();
        let want_num = entry["num"].as_u64().unwrap() as u32;
        let want_den = entry["den"].as_u64().unwrap() as u32;
        let want_approx = entry["approx"].as_bool().unwrap();

        let (got_fps, got_approx) =
            Fps::from_blender(fps, fps_base).unwrap_or_else(|e| panic!("pair {i} ({fps}, {fps_base}): {e}"));
        assert_eq!(
            (got_fps.num(), got_fps.den(), got_approx),
            (want_num, want_den, want_approx),
            "pair {i}: fps={fps} fps_base={fps_base}"
        );
        // the classified entry point gives the same fraction, and a kind that follows the fraction itself (the
        // golden `approx` flag keeps its legacy meaning "not one of the 4 known rates")
        let (cf, kind) = Fps::classify_blender(fps, fps_base).unwrap();
        assert_eq!(cf, got_fps, "pair {i}");
        let exact_ntsc = want_den != 1 && (want_num as u64 * 1001) % (want_den as u64 * 1000) == 0;
        let want_kind = if want_den == 1 {
            RateSpelling::Integer
        } else if exact_ntsc {
            RateSpelling::Ntsc
        } else {
            RateSpelling::Approx
        };
        assert_eq!(kind, want_kind, "pair {i}: fps={fps} fps_base={fps_base}");
    }

    let error_cases = d["error_cases"].as_array().expect("error_cases array");
    assert!(!error_cases.is_empty());
    for (i, entry) in error_cases.iter().enumerate() {
        let fps = entry["fps"].as_u64().unwrap() as u32;
        let fps_base = entry["fps_base"].as_f64().unwrap();
        assert!(
            Fps::from_blender(fps, fps_base).is_err(),
            "error_case {i}: expected Err for fps={fps} fps_base={fps_base}"
        );
    }
}
