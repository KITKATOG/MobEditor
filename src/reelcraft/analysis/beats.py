"""Beat and tempo detection.

Uses librosa (ISC) when installed. Otherwise falls back to a small numpy
implementation: spectral-flux onset envelope, autocorrelation tempo estimate
and dynamic-programming beat tracking (Ellis, 2007).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..ffmpeg import read_mono_pcm

SR = 22050
HOP = 512
N_FFT = 2048


def onset_envelope(y: np.ndarray) -> np.ndarray:
    if len(y) < N_FFT:
        return np.zeros(1, dtype=np.float32)
    n_frames = 1 + (len(y) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = y[idx] * np.hanning(N_FFT)[None, :]
    mag = np.log1p(np.abs(np.fft.rfft(frames, axis=1)) * 10)
    flux = np.maximum(0.0, np.diff(mag, axis=0)).sum(axis=1)
    flux = np.concatenate([[0.0], flux])
    # remove slow trend, normalise
    kernel = np.ones(16) / 16
    flux = np.maximum(0.0, flux - np.convolve(flux, kernel, mode="same"))
    peak = flux.max()
    return (flux / peak).astype(np.float32) if peak > 0 else flux.astype(np.float32)


def estimate_tempo(env: np.ndarray, *, bpm_min: float = 70, bpm_max: float = 180) -> float:
    fps = SR / HOP
    env = env - env.mean()
    ac = np.correlate(env, env, mode="full")[len(env) - 1:]
    lag_min = int(fps * 60 / bpm_max)
    lag_max = min(len(ac) - 1, int(fps * 60 / bpm_min))
    if lag_max <= lag_min:
        return 120.0
    lags = np.arange(lag_min, lag_max + 1)
    bpms = 60 * fps / lags
    # prefer tempi near 120 BPM (log-Gaussian prior), as most pop music sits there
    prior = np.exp(-0.5 * (np.log2(bpms / 120.0) / 0.9) ** 2)
    best = lags[np.argmax(ac[lags] * prior)]
    return float(60 * fps / best)


def track_beats(env: np.ndarray, bpm: float, *, tightness: float = 100.0) -> np.ndarray:
    fps = SR / HOP
    period = 60 * fps / bpm
    n = len(env)
    score = env.astype(np.float64).copy()
    back = np.full(n, -1, dtype=np.int64)
    lo, hi = int(round(period / 2)), int(round(period * 2))
    for t in range(n):
        start, end = max(0, t - hi), t - lo
        if end <= start:
            continue
        prev = np.arange(start, end)
        penalty = -tightness * np.log((t - prev) / period) ** 2
        cand = score[prev] + penalty
        k = int(np.argmax(cand))
        score[t] = env[t] + cand[k]
        back[t] = prev[k]
    # start from the best-scoring frame in the final beat period
    tail = max(0, n - int(period))
    t = tail + int(np.argmax(score[tail:])) if n else 0
    beats = []
    while t >= 0:
        beats.append(t)
        t = int(back[t])
    return np.array(beats[::-1], dtype=np.int64)


def detect_beats(ffmpeg: str, path: Path) -> dict:
    y = read_mono_pcm(ffmpeg, path, SR)
    duration = len(y) / SR
    if duration < 2:
        return {"bpm": None, "beats": [], "downbeats": [], "method": "none"}
    try:
        import librosa  # type: ignore[import-not-found]

        tempo, frames = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP)
        bpm = float(np.atleast_1d(tempo)[0])
        times = librosa.frames_to_time(frames, sr=SR, hop_length=HOP)
        method = "librosa"
    except ImportError:
        env = onset_envelope(y)
        bpm = estimate_tempo(env)
        frames = track_beats(env, bpm)
        times = frames * HOP / SR
        method = "numpy-dp"
    beats = [round(float(t), 3) for t in times]
    # assume 4/4: every 4th beat is a bar start (good enough for cut placement)
    return {"bpm": round(bpm, 1), "beats": beats, "downbeats": beats[::4], "method": method}


def energy_curve(ffmpeg: str, path: Path, *, window: float = 0.5) -> list[float]:
    """Loudness per window, 0..1. Used to find exciting moments and the music's build-ups."""
    y = read_mono_pcm(ffmpeg, path, SR)
    win = int(SR * window)
    if len(y) < win:
        return [0.0]
    n = len(y) // win
    rms = np.sqrt((y[: n * win].reshape(n, win) ** 2).mean(axis=1))
    peak = rms.max()
    return [round(float(v), 3) for v in (rms / peak if peak > 0 else rms)]
