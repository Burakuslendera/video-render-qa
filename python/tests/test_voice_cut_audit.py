"""voice-cut-audit: every detector against a scenario with known ground truth (synthetic audio, see synth_voice.py).

The scenario matrix (expected vs measured) is the first block of each section; thresholds are the provisional
defaults of ``voice_cut_audit.Thresholds`` and the margins to them are written next to the cases.
"""
import json
import wave

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

import synth_voice as sv
from render_qa import gates as G
from render_qa import voice_cut_audit as V
from render_qa.word_timings import WordTiming

TH = V.Thresholds()
SR = sv.SR
BASE = sv.cached_speech()


def aud(x, bits=16):
    x = sv.quantize(x, bits)
    return V.Audio(SR, x[:, None] if x.ndim == 1 else x, bits)


def mid(c):
    return (c["start_s"] + c["end_s"]) / 2


# ---------------------------------------------------------------- reading

@pytest.mark.parametrize("bits", [8, 16, 24, 32])
def test_read_wav_all_integer_widths(tmp_path, bits):
    x = BASE[: SR]
    p = sv.write_wav(tmp_path / "a.wav", x, bits)
    a = V.read_wav(p)
    assert a.sr == SR and a.bits == bits and a.n == SR and a.x.shape == (SR, 1)
    assert np.max(np.abs(a.x[:, 0] - sv.quantize(x, bits))) < 1e-9
    st = sv.write_wav(tmp_path / "s.wav", sv.cached_speech(1, True)[:1000], bits)
    assert V.read_wav(st).x.shape == (1000, 2)


def test_read_wav_refuses_float_garbage_and_empty(tmp_path):
    f = sv.write_float_wav(tmp_path / "f.wav", np.zeros(100))
    with pytest.raises(V.AudioError, match="not readable"):
        V.read_wav(f)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav at all")
    with pytest.raises(V.AudioError):
        V.read_wav(bad)
    empty = sv.write_wav(tmp_path / "e.wav", np.zeros(0))
    with pytest.raises(V.AudioError, match="no audio"):
        V.read_wav(empty)


# ---------------------------------------------------------------- VA01 digital zero

def test_clean_speech_has_no_candidate_of_any_kind():
    a = aud(BASE)
    for fn in (V.digital_zero, V.level_jumps, V.clipping, V.plosives):
        assert fn(a, TH)[0] == []
    # margins to the thresholds on this signal: conservative jump 0 (< 3 dB), plosive excess 5.5 dB (< 12 dB)
    assert V.level_jumps(a, TH)[1]["max_abs_jump_db"] < TH.jump_db
    assert V.plosives(a, TH)[1]["max_excess_db"] < TH.plosive_burst_db - 4


@pytest.mark.parametrize("seed,level,stereo", [(2, -30.0, False), (3, -15.0, True), (4, -20.0, True)])
def test_clean_speech_stays_clean_for_other_seeds_levels_and_stereo(seed, level, stereo):
    a = aud(sv.speech(seed=seed, level_dbfs=level, stereo=stereo))
    for fn in (V.digital_zero, V.level_jumps, V.clipping, V.plosives):
        assert fn(a, TH)[0] == []


@pytest.mark.parametrize("ms,at", [(20, 2.45), (200, 4.5), (3, 6.5)])
def test_digital_zero_gap_inside_speech_is_a_candidate(ms, at):
    c, _ = V.digital_zero(aud(sv.zero_gap(BASE, at, ms)), TH)
    assert len(c) == 1 and c[0]["kind"] == "digital_zero"
    assert abs(c[0]["start_s"] - at) < 0.001 and abs(c[0]["value"] - ms) <= 1.0
    assert c[0]["flank_before_dbfs"] > -30 and c[0]["flank_after_dbfs"] > -30  # speech level, -20 dBFS signal


def test_a_zero_run_below_the_minimum_is_not_a_candidate():
    assert V.digital_zero(aud(sv.zero_gap(BASE, 6.5, 1.5)), TH)[0] == []


@pytest.mark.parametrize("floor", [-75.0, -90.0, -100.0])
def test_natural_pause_with_a_low_noise_floor_is_not_a_zero_candidate(floor):
    x = sv.speech(floor_dbfs=floor)
    c, info = V.digital_zero(aud(x), TH)
    assert c == [] and info["zero_runs_total"] == 0  # not even a 2 ms run of exact zeros at -100 dBFS


def test_exact_digital_silence_between_words_is_a_candidate_per_pause():
    c, _ = V.digital_zero(aud(sv.speech(floor_dbfs=-140.0)), TH)
    assert len(c) == 7 and all(abs(x["value"] - 300) < 2 for x in c)  # a gated pause: the ear decides


def test_zero_run_at_the_file_edges_is_not_inside_speech():
    assert V.digital_zero(aud(sv.zero_gap(BASE, 0.0, 100)), TH)[0] == []
    assert V.digital_zero(aud(sv.zero_gap(BASE, 7.9, 100)), TH)[0] == []


def test_digital_zero_needs_every_channel_and_works_at_24_bit():
    st = sv.quantize(sv.cached_speech(1, True)).copy()
    a0 = int(2.45 * SR)
    both = st.copy()
    both[a0:a0 + 960, :] = 0
    left = st.copy()
    left[a0:a0 + 960, 0] = 0
    assert len(V.digital_zero(aud(both), TH)[0]) == 1
    assert V.digital_zero(aud(left), TH)[0] == []
    assert len(V.digital_zero(aud(sv.zero_gap(BASE, 2.45, 20), 24), TH)[0]) == 1


# ---------------------------------------------------------------- VA02 level jump

@pytest.mark.parametrize("db", [6.0, -6.0])
def test_permanent_level_step_at_a_join_is_a_candidate(db):
    c, _ = V.level_jumps(aud(sv.level_step(BASE, 4.15, db)), TH)
    assert len(c) == 1 and np.sign(c[0]["value"]) == np.sign(db)
    # the join lies in a 0.3 s pause (4.0-4.3) where no active window can show the step: +-0.35 s is the resolution
    assert abs(c[0]["at_s"] - 4.15) <= 0.35
    assert abs(c[0]["median_step_db"] - db) <= 1.0   # the median step reads the true 6 dB
    assert abs(c[0]["value"]) >= TH.jump_db           # the conservative gap reads about 4.3-4.5 dB


def test_step_in_the_middle_of_a_word_is_located():
    c, _ = V.level_jumps(aud(sv.level_step(BASE, 3.0, -6.0)), TH)
    assert len(c) == 1 and abs(c[0]["at_s"] - 3.0) <= 0.25


def test_short_loud_words_and_small_steps_are_not_jumps():
    for x in (sv.loud_word(BASE, 4.3, 5.0, 10.0), sv.loud_word(BASE, 2.3, 3.0, 12.0), sv.level_step(BASE, 4.15, 3.0)):
        assert V.level_jumps(aud(x), TH)[0] == []


def test_a_word_loud_after_a_real_step_does_not_hide_it():
    x = sv.loud_word(sv.level_step(BASE, 4.15, 6.0), 6.3, 7.0, 10.0)
    c, _ = V.level_jumps(aud(x), TH)
    assert len(c) == 1 and abs(c[0]["at_s"] - 4.15) <= 0.35


def test_short_audio_is_info_with_a_reason_not_an_error():
    c, info = V.level_jumps(aud(BASE[: 3 * SR]), TH)
    assert c == [] and "audio shorter" in info["reason"]


# ---------------------------------------------------------------- VA03 clipping

def test_hard_clip_at_full_scale_is_one_candidate():
    c, info = V.clipping(aud(sv.hard_clip(BASE, 2.4, 0.15, 8.0)), TH)
    assert len(c) == 1 and 2.35 < c[0]["start_s"] < 2.6 and c[0]["runs"] > 50 and c[0]["longest_run"] >= 3
    assert info["peak_near_full_scale"] and info["peak_dbfs"] > -0.01


def test_limiter_ceiling_at_minus_0_1_dbfs_is_not_clipping():
    c, info = V.clipping(aud(sv.limit(BASE, 2.4, 0.15, 8.0, -0.1)), TH)
    assert c == [] and info["peak_near_full_scale"] and -0.2 < info["peak_dbfs"] <= -0.09


def test_hard_clip_at_a_minus_0_1_dbfs_ceiling_is_clipping():
    c, _ = V.clipping(aud(sv.hard_clip(BASE, 2.4, 0.15, 8.0, ceiling=10 ** (-0.1 / 20))), TH)
    assert len(c) == 1


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_normalised_clean_file_peaking_at_minus_0_2_dbfs_is_not_clipping(seed):
    x = sv.speech(seed=seed, level_dbfs=-12.0)
    x = x / np.max(np.abs(x)) * 10 ** (-0.2 / 20)   # measured: 0 of 40 seeds report a run
    c, info = V.clipping(aud(x), TH)
    assert c == [] and info["peak_near_full_scale"]


def test_clipped_but_quiet_file_is_outside_the_near_full_scale_rule():
    c, info = V.clipping(aud(sv.hard_clip(BASE, 2.4, 0.15, 8.0) * 10 ** (-10 / 20)), TH)
    assert c == [] and not info["peak_near_full_scale"]  # documented limit: a clipped-then-attenuated file


def test_clipping_is_measured_per_channel():
    st = sv.quantize(sv.cached_speech(1, True)).copy()
    st[:, 1] = sv.hard_clip(st[:, 1], 2.4, 0.15, 8.0)
    c, _ = V.clipping(aud(st), TH)
    assert len(c) == 1 and c[0]["channels"] == [1]


# ---------------------------------------------------------------- VA04 plosive

@pytest.mark.parametrize("at", [2.28, 3.6, 3.05])  # onset of a word, inside a word, in a pause
# measured excess over the speech median: 15-16 dB for the 30 ms burst (threshold 12), 5-6 dB for clean speech
def test_150_hz_burst_of_30_ms_is_a_plosive(at):
    c, _ = V.plosives(aud(sv.pop(BASE, at)), TH)
    assert len(c) == 1 and abs(c[0]["start_s"] - at) < 0.02
    assert c[0]["value"] >= TH.plosive_burst_db + 2 and c[0]["band_fraction"] >= 0.9
    assert TH.plosive_min_ms <= c[0]["duration_ms"] <= TH.plosive_max_ms


@pytest.mark.parametrize("name,x", [
    ("voiced vowel after a pause", sv.vowel(BASE, 5.05)),
    ("voiced vowel, F0 120, in a pause", sv.vowel(BASE, 1.02, 0.25, 120.0)),
    ("weak burst", sv.pop(BASE, 3.6, amp=0.05)),
    ("150 ms burst (voiced length)", sv.pop(BASE, 3.6, ms=150.0)),
    ("5 ms click", sv.pop(BASE, 3.6, ms=5.0)),
])
def test_normal_voiced_audio_and_weak_or_long_bursts_are_not_plosives(name, x):
    assert V.plosives(aud(x), TH)[0] == [], name


# ---------------------------------------------------------------- VA05 word timings

def _words(ws):
    return [WordTiming(max(0.0, s), min(e, 7.99), "w") for s, e in ws]


def _err_ms(new, truth):
    return max(abs(a - b) for (ns, ne), (ts, te) in zip(new, truth) for a, b in ((ns, ts), (ne, te))) * 1000


@pytest.mark.parametrize("name,ws", [
    ("exact", sv.WORDS),
    ("+150 ms", sv.shifted(sv.WORDS, 0.15)),
    ("-120 ms", sv.shifted(sv.WORDS, -0.12)),
    ("alternating", [(s + (0.15 if i % 2 == 0 else -0.12), e + (0.15 if i % 2 == 0 else -0.12))
                     for i, (s, e) in enumerate(sv.WORDS)]),
    ("starts only", [(s + 0.15, e) for s, e in sv.WORDS]),
])
def test_shifted_word_timings_are_corrected_to_the_envelope(name, ws):
    edges = V.activity_edges(aud(BASE), TH)
    assert len(edges["rise"]) == len(edges["fall"]) == 8
    new = V.snap_words(_words(ws), edges, TH, sv.DUR)
    assert _err_ms(new, sv.WORDS) <= 25.0, name           # measured: 2.5 ms
    assert all(n[0] < n[1] for n in new) and all(new[i][1] <= new[i + 1][0] for i in range(7))


def test_a_shift_beyond_the_snap_window_is_not_corrected():
    edges = V.activity_edges(aud(BASE), TH)
    new = V.snap_words(_words(sv.shifted(sv.WORDS, 0.25)), edges, TH, sv.DUR)
    assert _err_ms(new, sv.WORDS) > 200.0  # +-200 ms window: the nearest edge is another word's, or none within reach


def test_snap_never_reorders_or_introduces_an_overlap():
    edges = V.activity_edges(aud(BASE), TH)
    tight = [(0.28, 1.12), (1.2, 2.1), (2.11, 3.0), (3.05, 4.1), (4.15, 5.0), (5.2, 6.0), (6.1, 7.0), (7.05, 7.9)]
    new = V.snap_words(_words(tight), edges, TH, sv.DUR)
    assert all(n[0] < n[1] for n in new) and all(new[i][1] <= new[i + 1][0] + 1e-9 for i in range(7))
    ov = [(0.3, 1.2), (1.0, 2.0)]  # overlapping on input: allowed, and the order stays
    new = V.snap_words(_words(ov), edges, TH, sv.DUR)
    assert new[0][0] < new[1][0] and all(n[0] < n[1] for n in new)


def test_snap_fix_up_never_yields_an_inverted_word():
    edges = {"rise": [1.00], "fall": [1.10]}
    new = V.snap_words(_words([(1.05, 1.15), (1.15, 1.25)]), edges, TH, 8.0)
    assert all(s_ <= e_ for s_, e_ in new) and new[0][0] <= new[1][0] and new[0][1] <= new[1][0]


def test_abutting_words_inside_one_phrase_keep_their_inner_boundaries():
    # one activity run 0.3-1.0 s holds three words that touch each other; the run edges are 0.1 s away from the input
    edges = V.activity_edges(aud(BASE), TH)
    ws = [(0.4, 0.6), (0.6, 0.8), (0.8, 0.9)]
    new = V.snap_words(_words(ws), edges, TH, sv.DUR)
    assert abs(new[0][0] - 0.3) < 0.01 and abs(new[2][1] - 1.0) < 0.01       # outer edges snap to the run
    assert new[0][1] == 0.6 and new[1] == (0.6, 0.8) and new[2][0] == 0.8   # inner boundaries stay where they were
    ws = [(0.35, 0.45), (0.45, 1.05)]   # the second start is within the window of the run start: undone, no overlap
    new = V.snap_words(_words(ws), edges, TH, sv.DUR)
    assert new[0][1] <= new[1][0] and all(a_ < b_ for a_, b_ in new)


@settings(max_examples=150, deadline=None)
@given(st.lists(st.tuples(st.floats(0.0, 7.0), st.floats(0.0, 1.0)), min_size=1, max_size=8),
       st.lists(st.floats(0.0, 8.0), max_size=8), st.lists(st.floats(0.0, 8.0), max_size=8))
def test_snap_invariants_hold_for_any_words_and_edges(spans, rises, falls):
    ws = sorted((s_, s_ + d) for s_, d in spans)
    words = [WordTiming(s_, e_, "w") for s_, e_ in ws]
    edges = {"rise": sorted(rises), "fall": sorted(falls)}
    new = V.snap_words(words, edges, TH, 8.0)
    assert len(new) == len(ws)
    for (a_, b_), (s_, e_) in zip(new, ws):
        assert a_ <= b_ and 0.0 <= a_ and b_ <= 8.0 + 1e-9
        assert (a_, b_) == (s_, e_) or b_ - a_ >= TH.snap_min_word_ms / 1000.0 - 1e-9
    for i in range(len(ws) - 1):
        assert new[i][0] <= new[i + 1][0]                                    # start order kept
        if ws[i][1] <= ws[i + 1][0]:
            assert new[i][1] <= new[i + 1][0] + 1e-12                       # no new overlap
    from render_qa.word_timings import load_word_timings
    load_word_timings({"words": [{"start_s": a_, "end_s": b_, "word": "w"} for a_, b_ in new]})  # the output file loads


def test_an_envelope_without_pauses_is_not_snapped():
    flat = sv.speech(words=[(0.0, 7.99)], seed=3)  # speech all the way: no pause to snap to
    edges = V.activity_edges(aud(flat), TH)
    assert "reason" in edges and edges["rise"] == []


def test_word_snap_gate_and_corrected_file_keep_text_out_of_the_report(tmp_path):
    wav = sv.write_wav(tmp_path / "n.wav", BASE)
    words = [{"start_s": s + 0.15, "end_s": e + 0.15, "word": f"SECRETWORD{i}"} for i, (s, e) in enumerate(sv.WORDS)]
    wj = tmp_path / "w.json"
    wj.write_text(json.dumps({"schema": "word-timings/1", "words": words}), encoding="utf-8")
    out = tmp_path / "fixed" / "w2.json"
    doc = V.run(wav, wj, out)
    g = {x["id"]: x for x in doc["gates"]}["VA05"]
    assert g["status"] == "INFO" and g["detail"]["words_moved"] == 8 and g["detail"]["words_out"] == "w2.json"
    assert 100 <= g["detail"]["median_abs_shift_ms"] <= 160 and "SECRETWORD" not in G.dumps(doc)
    fixed = json.loads(out.read_text(encoding="utf-8"))
    assert fixed["schema"] == "word-timings/1" and [w["word"] for w in fixed["words"]] == [f"SECRETWORD{i}" for i in range(8)]
    assert max(abs(w["start_s"] - s) for w, (s, e) in zip(fixed["words"], sv.WORDS)) < 0.025
    assert "VA05" not in {x["id"] for x in V.run(wav)["gates"]}  # no words: no VA05
    with pytest.raises(ValueError, match="--words"):
        V.run(wav, None, out)


# ---------------------------------------------------------------- VA06 changed ranges

def test_alignment_finds_a_whole_file_offset_and_the_edited_region():
    v1, v2, edit = sv.edited_pair()
    a1, a2 = aud(v1), aud(v2)
    off, score = V.align_offset(a1, a2, TH)
    assert abs(off - 0.037) < 0.001 and score > TH.align_min_score + 0.2
    ranges = V.changed_ranges(a1, a2, off, TH)
    assert len(ranges) == 1 and abs(ranges[0]["start_s"] - edit[0]) <= 0.1 and abs(ranges[0]["end_s"] - edit[1]) <= 0.1


def test_a_negative_offset_is_found_with_the_right_sign():
    v1 = sv.zero_gap(BASE, 1.5, 40)
    a1 = aud(v1)
    cut = aud(v1[int(0.037 * SR):])    # the new file starts 37 ms into the old one: it is earlier
    off, score = V.align_offset(a1, cut, TH)
    assert abs(off + 0.037) < 0.001 and score > 0.9
    assert V.changed_ranges(a1, cut, off, TH) == []     # the 37 ms of the old file that the new one lacks is below 100 ms


def test_offset_only_and_gain_change_and_unrelated_files():
    v1 = sv.zero_gap(BASE, 1.5, 40)
    a1 = aud(v1)
    pad = np.random.default_rng(7).standard_normal(int(0.037 * SR)) * 10 ** (-75 / 20)
    a3 = aud(np.concatenate([pad, v1])[: len(v1)])
    off, _ = V.align_offset(a1, a3, TH)
    assert abs(off - 0.037) < 0.001 and V.changed_ranges(a1, a3, off, TH) == []
    a4 = aud(sv.level_step(v1, 5.0, 4.0))
    off4, _ = V.align_offset(a1, a4, TH)
    r4 = V.changed_ranges(a1, a4, off4, TH)
    assert abs(off4) < 0.002 and len(r4) == 1 and abs(r4[0]["start_s"] - 5.0) < 0.1 and abs(r4[0]["end_s"] - 8.0) < 0.1
    other = aud(sv.speech(words=[(0.5, 1.1), (1.9, 2.3), (3.2, 4.4), (5.0, 5.4), (6.1, 7.7)], seed=9))
    assert V.align_offset(a1, other, TH)[1] < TH.align_min_score  # measured 0.28


def test_a_short_strong_edit_is_a_changed_range_and_a_short_weak_blip_is_not():
    a1 = aud(BASE)
    strong = aud(sv.zero_gap(BASE, 2.45, 20))                     # one 20 ms frame, 100 dB apart
    r = V.changed_ranges(a1, strong, 0.0, TH)
    assert len(r) == 1 and abs(r[0]["start_s"] - 2.45) < 0.03 and r[0]["end_s"] - r[0]["start_s"] < 0.05
    weak = BASE.copy()
    weak[int(2.45 * SR):int(2.47 * SR)] *= 10 ** (4 / 20)          # +4 dB for one 20 ms frame: above 3 dB, below 12 dB
    assert V.changed_ranges(a1, aud(weak), 0.0, TH) == []


def test_run_keeps_only_candidates_in_changed_ranges(tmp_path):
    v1, v2, edit = sv.edited_pair()
    p1, p2 = sv.write_wav(tmp_path / "v1.wav", v1), sv.write_wav(tmp_path / "v2.wav", v2)
    plain = {g["id"]: g for g in V.run(p2)["gates"]}["VA01"]
    assert plain["detail"]["candidate_count"] == 2   # 1.54 s (in both files) and 3.54 s (edited)
    doc = V.run(p2, previous=p1)
    g = {x["id"]: x for x in doc["gates"]}
    assert g["VA01"]["detail"]["candidate_count"] == 1 and g["VA01"]["detail"]["candidates_before_filter"] == 2
    assert edit[0] < g["VA01"]["detail"]["candidates"][0]["start_s"] < edit[1]
    v6 = g["VA06"]
    assert v6["status"] == "INFO" and abs(v6["detail"]["offset_ms"] - 37.0) <= 1.0 and v6["detail"]["aligned"]
    assert v6["detail"]["changed_range_count"] == 1
    # the same file against itself: nothing changed, nothing reported
    same = {x["id"]: x for x in V.run(p2, previous=p2)["gates"]}
    assert same["VA06"]["status"] == "PASS" and same["VA01"]["detail"]["candidate_count"] == 0


def test_unaligned_previous_audio_filters_nothing(tmp_path):
    v1, _, _ = sv.edited_pair()
    other = sv.speech(words=[(0.5, 1.1), (1.9, 2.3), (3.2, 4.4), (5.0, 5.4), (6.1, 7.7)], seed=9)
    doc = V.run(sv.write_wav(tmp_path / "new.wav", sv.zero_gap(BASE, 2.45, 20)), previous=sv.write_wav(tmp_path / "old.wav", other))
    g = {x["id"]: x for x in doc["gates"]}
    assert g["VA06"]["detail"]["aligned"] is False and g["VA06"]["status"] == "INFO"
    assert g["VA01"]["detail"]["candidate_count"] == 1  # not filtered


def test_previous_report_mode_lists_only_new_candidates(tmp_path):
    p_old = sv.write_wav(tmp_path / "old.wav", sv.zero_gap(BASE, 1.5, 40))
    p_new = sv.write_wav(tmp_path / "new.wav", sv.zero_gap(sv.zero_gap(BASE, 1.5, 40), 4.5, 30))
    old_report = tmp_path / "old.json"
    G.write(old_report, V.run(p_old))
    doc = V.run(p_new, previous=old_report)
    g = {x["id"]: x for x in doc["gates"]}
    assert g["VA01"]["detail"]["candidate_count"] == 1 and abs(g["VA01"]["detail"]["candidates"][0]["start_s"] - 4.5) < 0.01
    assert g["VA06"]["detail"]["mode"] == "report" and g["VA06"]["detail"]["aligned"] is None
    junk = tmp_path / "junk.json"
    junk.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        V.run(p_new, previous=junk)


def test_previous_wav_at_another_sample_rate_is_a_usage_error(tmp_path):
    new = sv.write_wav(tmp_path / "n.wav", BASE[: 2 * SR])
    old = sv.write_wav(tmp_path / "o.wav", BASE[: 2 * SR], sr=44100)
    with pytest.raises(V.AudioError, match="resample"):
        V.run(new, previous=old)


# ---------------------------------------------------------------- listening clips

def _clips(tmp_path, x, **kw):
    wav = sv.write_wav(tmp_path / "in.wav", x)
    cd = tmp_path / "clips"
    return V.run(wav, clips_dir=cd, **kw), cd


def test_clips_are_3_s_16_bit_centred_on_the_candidate_and_named_by_id(tmp_path):
    x = sv.zero_gap(sv.pop(BASE, 3.6), 5.5, 200)
    doc, cd = _clips(tmp_path, x)
    names = sorted(p.name for p in cd.iterdir())
    assert "zero-001.wav" in names and "plosive-001.wav" in names
    assert all(n.split("-")[0] in ("zero", "plosive") and n.endswith(".wav") for n in names)
    for n in names:
        with wave.open(str(cd / n), "rb") as w:
            assert w.getnframes() == 3 * SR and w.getsampwidth() == 2 and w.getnchannels() == 1 and w.getframerate() == SR
    with wave.open(str(cd / "zero-001.wav"), "rb") as w:
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    assert np.all(a[SR * 3 // 2 - 4000:SR * 3 // 2 + 4000] == 0) and np.any(a[: SR] != 0)  # the 200 ms gap is in the middle
    g = {x["id"]: x for x in doc["gates"]}
    assert g["VA01"]["detail"]["candidates"][0]["clip"] == "zero-001.wav"
    assert any(c.get("clip") == "plosive-001.wav" for c in g["VA04"]["detail"]["candidates"])


def test_max_clips_limits_the_files_and_ranks_by_severity(tmp_path):
    x = BASE
    for at, ms in ((1.5, 10), (3.5, 60), (5.5, 30)):
        x = sv.zero_gap(x, at, ms)
    doc, cd = _clips(tmp_path, x, max_clips=2)
    cands = {c["id"]: c for c in {g["id"]: g for g in doc["gates"]}["VA01"]["detail"]["candidates"]}
    assert len(cands) == 3 and len(list(cd.iterdir())) == 2
    assert cands["zero-002"]["rank"] == 1 and cands["zero-002"].get("clip")      # the longest gap first
    assert cands["zero-003"]["rank"] == 2 and cands["zero-003"].get("clip")
    assert not cands["zero-001"].get("clip")
    assert V.run(sv.write_wav(tmp_path / "z.wav", x), clips_dir=tmp_path / "none", max_clips=0) and not (tmp_path / "none").exists()


def test_clip_near_the_file_edge_stays_inside_the_file_and_a_short_file_is_whole(tmp_path):
    x = sv.zero_gap(BASE, 0.4, 30)
    _, cd = _clips(tmp_path, x)
    with wave.open(str(cd / "zero-001.wav"), "rb") as w:
        assert w.getnframes() == 3 * SR
    short = sv.zero_gap(BASE, 0.4, 30)[: 2 * SR]
    wav = sv.write_wav(tmp_path / "short.wav", short)
    V.run(wav, clips_dir=tmp_path / "c2")
    with wave.open(str(tmp_path / "c2" / "zero-001.wav"), "rb") as w:
        assert w.getnframes() == 2 * SR


def test_stereo_clip_keeps_both_channels(tmp_path):
    st = sv.quantize(sv.cached_speech(1, True)).copy()
    st[int(2.45 * SR):int(2.45 * SR) + 960, :] = 0
    wav = sv.write_wav(tmp_path / "s.wav", st)
    V.run(wav, clips_dir=tmp_path / "c")
    with wave.open(str(tmp_path / "c" / "zero-001.wav"), "rb") as w:
        assert w.getnchannels() == 2


# ---------------------------------------------------------------- gate statuses, CLI

def test_report_only_statuses_and_the_warn_flag(tmp_path):
    clean = V.run(sv.write_wav(tmp_path / "c.wav", BASE))
    assert {g["status"] for g in clean["gates"]} == {"PASS"} and G.exit_code(clean) == 0
    assert [g["id"] for g in clean["gates"]] == ["VA00", "VA01", "VA02", "VA03", "VA04"]
    assert clean["gates"][0]["detail"]["sample_rate"] == SR and clean["gates"][0]["value"] == 8.0
    wav = sv.write_wav(tmp_path / "z.wav", sv.hard_clip(sv.level_step(sv.pop(sv.zero_gap(BASE, 1.5, 40), 2.28), 4.15, -6.0),
                                                        7.4, 0.15, 16.0))
    info = V.run(wav)
    assert {g["id"]: g["status"] for g in info["gates"]} == {"VA00": "PASS", "VA01": "INFO", "VA02": "INFO",
                                                              "VA03": "INFO", "VA04": "INFO"}
    assert G.validation_errors(info) == [] and G.overall(info) == "PASS" and G.exit_code(info) == 0
    out = tmp_path / "info.json"
    assert V.main(["--audio", str(wav), "-o", str(out)]) == 0   # every detector gate INFO: VA00 keeps overall PASS
    warn = V.run(wav, warn=True)
    assert {g["id"]: g["status"] for g in warn["gates"]}["VA03"] == "WARN" and G.exit_code(warn) == 0
    assert {g["status"] for g in warn["gates"] if g["id"] != "VA00"} == {"WARN"} and G.overall(warn) == "WARN"
    for doc in (clean, info, warn):
        assert all(g["status"] not in ("FAIL", "NOTM") for g in doc["gates"])


def test_cli_exit_codes_and_output(tmp_path, capsys):
    wav = sv.write_wav(tmp_path / "in.wav", sv.zero_gap(BASE, 2.45, 20))
    out = tmp_path / "r.json"
    assert V.main(["--audio", str(wav), "-o", str(out), "--clips-dir", str(tmp_path / "cl"), "--max-clips", "3"]) == 0
    doc = G.read(out)
    assert doc["tool"] == V.TOOL and G.validation_errors(doc) == [] and (tmp_path / "cl" / "zero-001.wav").exists()
    assert V.main(["--audio", str(wav), "--warn"]) == 0
    capsys.readouterr()
    assert V.main(["--audio", str(tmp_path / "missing.wav")]) == 3
    f = sv.write_float_wav(tmp_path / "f.wav", np.zeros(1000))
    assert V.main(["--audio", str(f)]) == 2
    err = capsys.readouterr().err
    assert "usage error" in err and str(tmp_path) not in err
    for extra in (["--words", ""], ["--words", "  "], ["--previous", ""], ["--words-out", str(tmp_path / "o.json")],
                  ["--max-clips", "-1"]):
        assert V.main(["--audio", str(wav), *extra]) == 2
    capsys.readouterr()
    assert V.main(["--audio", str(wav), "--words", str(tmp_path / "nope.json")]) == 3
    badw = tmp_path / "w.json"
    badw.write_text("{oops", encoding="utf-8")
    assert V.main(["--audio", str(wav), "--words", str(badw)]) == 2
    assert V.main(["--audio", str(wav), "--previous", str(tmp_path / "nope.wav")]) == 3
    with pytest.raises(SystemExit) as e:
        V.main([])
    assert e.value.code == 2
    # the module also runs as a script
    import subprocess
    import sys
    p = subprocess.run([sys.executable, "-m", "render_qa.voice_cut_audit", "--audio", str(wav)], capture_output=True, text=True)
    assert p.returncode == 0 and json.loads(p.stdout)["tool"] == V.TOOL


def test_candidate_lists_are_capped_and_counted(tmp_path):
    th = V.Thresholds(max_candidates=2)
    x = BASE
    for at in (1.5, 2.5, 3.5, 4.5):
        x = sv.zero_gap(x, at, 5)
    doc = V.run(sv.write_wav(tmp_path / "c.wav", x), th=th)
    d = {g["id"]: g for g in doc["gates"]}["VA01"]
    assert d["value"] == 4 and len(d["detail"]["candidates"]) == 2 and d["detail"]["candidates_not_listed"] == 2
