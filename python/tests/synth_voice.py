"""Synthetic speech-like audio for the voice-cut-audit tests: nothing is downloaded, nothing is committed.

Speech-like signal = band-limited noise (100-4000 Hz) plus a harmonic voiced component (F0 about 140 Hz with
vibrato, harmonics up to about 3.3 kHz), both multiplied by a syllable envelope (3-6 Hz amplitude modulation, deepest
dip 0.35) inside each word and silent (room tone only) between words. Everything is built from seeded numpy
generators, so a scenario is bit-identical on every run.
"""
from __future__ import annotations

import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import signal

SR = 48000
DUR = 8.0
# eight words, 0.7 s long, 0.3 s apart (pauses are [1.0, 1.3], [2.0, 2.3], ...)
WORDS = [(0.3 + k * 1.0, 1.0 + k * 1.0) for k in range(8)]


def _bp_noise(rng, n: int, lo: float = 100.0, hi: float = 4000.0) -> np.ndarray:
    sos = signal.butter(4, [lo, hi], btype="bandpass", fs=SR, output="sos")
    y = signal.sosfilt(sos, rng.standard_normal(n))
    return y / np.sqrt(np.mean(y * y))


def _voiced(n: int, f0: float = 140.0, vib: float = 25.0) -> np.ndarray:
    t = np.arange(n) / SR
    phase = 2 * np.pi * np.cumsum(f0 + vib * np.sin(2 * np.pi * 0.7 * t)) / SR
    y = sum(np.sin(k * phase) / k for k in range(1, 21))
    return y / np.sqrt(np.mean(y * y))


def _ramp_env(n: int, s: int, e: int, ramp: int) -> np.ndarray:
    env = np.zeros(n)
    env[s:e] = 1.0
    r = np.hanning(2 * ramp)
    env[s:s + ramp] = r[:ramp]
    env[e - ramp:e] = r[ramp:]
    return env


def speech(words=WORDS, dur: float = DUR, seed: int = 1, level_dbfs: float = -20.0, floor_dbfs: float = -75.0,
           stereo: bool = False):
    """Float signal in [-1, 1]: mono (n,) or stereo (n, 2). Level is the RMS over the words."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    src = 0.85 * _voiced(n) + 0.35 * _bp_noise(rng, n)
    env = np.zeros(n)
    for s, e in words:
        i0, i1 = int(s * SR), int(e * SR)
        f = rng.uniform(3.0, 6.0)
        am = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(2 * np.pi * f * (t[i0:i1] - s) + rng.uniform(0, 6.28)))
        env[i0:i1] = am * _ramp_env(n, i0, i1, int(0.015 * SR))[i0:i1]
    sp = src * env
    active = env > 0
    sp *= 10 ** (level_dbfs / 20) / np.sqrt(np.mean(sp[active] ** 2))
    chans = 2 if stereo else 1
    out = []
    for c in range(chans):
        floor = rng.standard_normal(n) * 10 ** (floor_dbfs / 20)
        out.append((sp * (1.0 if c == 0 else 0.8)) + floor)
    return np.stack(out, axis=1) if stereo else out[0]


def quantize(x: np.ndarray, bits: int = 16) -> np.ndarray:
    """Round to the integer grid of ``bits`` (kept as float in [-1, 1))."""
    q = 2 ** (bits - 1)
    return np.clip(np.round(x * q), -q, q - 1) / q


def write_wav(path: Path | str, x: np.ndarray, bits: int = 16, sr: int = SR) -> Path:
    """Write float [-1, 1] as integer PCM with the stdlib wave module (8/16/24/32 bit)."""
    x = quantize(np.atleast_1d(x), bits)
    if x.ndim == 1:
        x = x[:, None]
    q = 2 ** (bits - 1)
    ints = np.round(x * q).astype(np.int64)
    ints = np.clip(ints, -q, q - 1)
    if bits == 16:
        raw = ints.astype("<i2").tobytes()
    elif bits == 32:
        raw = ints.astype("<i4").tobytes()
    elif bits == 8:
        raw = (ints + 128).astype(np.uint8).tobytes()
    elif bits == 24:
        i = ints.reshape(-1).astype(np.int64) & 0xFFFFFF
        raw = np.stack([i & 0xFF, (i >> 8) & 0xFF, (i >> 16) & 0xFF], axis=1).astype(np.uint8).tobytes()
    else:
        raise ValueError(bits)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(bits // 8)
        w.setframerate(sr)
        w.writeframes(raw)
    return Path(path)


def write_float_wav(path: Path | str, x: np.ndarray, sr: int = SR) -> Path:
    """A 32-bit float WAV (format tag 3) written by hand: the stdlib wave module cannot read it."""
    import struct
    data = np.asarray(x, "<f4").tobytes()
    hdr = (b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 3, 1, sr, sr * 4, 4, 32)
           + b"data" + struct.pack("<I", len(data)))
    Path(path).write_bytes(hdr + data)
    return Path(path)


# ---------------------------------------------------------------- defects

def zero_gap(x: np.ndarray, at_s: float, ms: float) -> np.ndarray:
    y = quantize(x).copy()
    a = int(at_s * SR)
    y[a:a + int(ms * SR / 1000)] = 0.0
    return y


def level_step(x: np.ndarray, at_s: float, db: float) -> np.ndarray:
    y = x.copy()
    y[int(at_s * SR):] *= 10 ** (db / 20)
    return y


def loud_word(x: np.ndarray, start_s: float, end_s: float, db: float) -> np.ndarray:
    y = x.copy()
    y[int(start_s * SR):int(end_s * SR)] *= 10 ** (db / 20)
    return y


def hard_clip(x: np.ndarray, at_s: float, dur_s: float, gain: float, ceiling: float = 1.0) -> np.ndarray:
    """Boost a stretch by ``gain`` and hard-clip the whole signal at ``ceiling``."""
    y = x.copy()
    a, b = int(at_s * SR), int((at_s + dur_s) * SR)
    y[a:b] *= gain
    return np.clip(y, -ceiling, ceiling)


def limit(x: np.ndarray, at_s: float, dur_s: float, gain: float, ceiling_db: float = -0.1, look_ms: float = 5.0):
    """Boost a stretch by ``gain`` and bring the peaks to the ceiling with a smooth look-ahead gain (a limiter)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    y = x.copy()
    a, b = int(at_s * SR), int((at_s + dur_s) * SR)
    y[a:b] *= gain
    ceil = 10 ** (ceiling_db / 20)
    m = np.abs(y) if y.ndim == 1 else np.max(np.abs(y), axis=1)
    need = np.minimum(1.0, ceil / np.maximum(m, 1e-9))
    look = int(look_ms * SR / 1000)
    g = uniform_filter1d(minimum_filter1d(need, size=2 * look + 1), size=look + 1)
    g = np.minimum(g, need)  # never above what a sample needs
    return y * (g if y.ndim == 1 else g[:, None])


def pop(x: np.ndarray, at_s: float, amp: float = 0.7, ms: float = 30.0, hz: float = 150.0) -> np.ndarray:
    """A plosive-like burst: a Hann-windowed sine added at ``at_s`` (the burst starts there)."""
    y = x.copy()
    n = int(ms * SR / 1000)
    a = int(at_s * SR)
    t = np.arange(n) / SR
    burst = amp * np.hanning(n) * np.sin(2 * np.pi * hz * t)
    if y.ndim == 1:
        y[a:a + n] += burst
    else:
        y[a:a + n, :] += burst[:, None]
    return y


def vowel(x: np.ndarray, at_s: float, dur_s: float = 0.25, f0: float = 150.0, level_dbfs: float = -18.0) -> np.ndarray:
    """A steady voiced vowel (harmonics of ``f0``) with 10 ms ramps, added at ``at_s``."""
    y = x.copy()
    n = int(dur_s * SR)
    a = int(at_s * SR)
    t = np.arange(n) / SR
    v = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 21))
    v = v / np.sqrt(np.mean(v * v)) * 10 ** (level_dbfs / 20)
    v *= _ramp_env(n, 0, n, int(0.01 * SR))
    if y.ndim == 1:
        y[a:a + n] += v
    else:
        y[a:a + n, :] += v[:, None]
    return y


def shifted(words, dt: float):
    return [(s + dt, e + dt) for s, e in words]


def edited_pair(seed: int = 1, offset_ms: float = 37.0):
    """(v1, v2, edit_range_in_v2): v2 = v1 with 3.3-4.6 s replaced by other speech-like audio (a re-take: other word timing, 6 dB louder) plus a 100 ms zero
    gap inside the edit, the whole file moved later by ``offset_ms`` (room tone in front)."""
    v1 = zero_gap(speech(seed=seed), 1.5, 40)  # a zero gap in both files: not a change
    other = speech(words=[(0.3, 1.0), (3.4, 3.9), (4.1, 4.55)], seed=seed + 100, level_dbfs=-14.0)  # a re-take: other timing, 6 dB louder
    v2 = v1.copy()
    a, b = int(3.3 * SR), int(4.6 * SR)
    v2[a:b] = other[a:b]
    v2 = zero_gap(v2, 3.5, 100)
    pad = np.random.default_rng(7).standard_normal(int(offset_ms * SR / 1000)) * 10 ** (-75 / 20)
    v2 = np.concatenate([pad, v2])[: len(v1)]
    off = offset_ms / 1000.0
    return v1, v2, (3.3 + off, 4.6 + off)


@lru_cache(maxsize=None)
def cached_speech(seed: int = 1, stereo: bool = False):
    x = speech(seed=seed, stereo=stereo)
    x.setflags(write=False)
    return x
