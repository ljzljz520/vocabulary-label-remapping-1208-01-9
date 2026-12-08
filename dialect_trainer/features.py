"""log-mel 特征提取：每条一秒样本得到 80 维向量（40 维均值 + 40 维标准差）。"""
from __future__ import annotations

import numpy as np

N_FFT = 512
N_MELS = 40
WIN = 400
HOP = 160

_fb_cache: dict[tuple, np.ndarray] = {}


def mel_filterbank(sr: int, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    key = (sr, n_fft, n_mels)
    if key in _fb_cache:
        return _fb_cache[key]

    def h2m(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def m2h(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(h2m(0.0), h2m(sr / 2), n_mels + 2)
    freqs = m2h(mels)
    bins = np.clip(((n_fft + 1) * freqs / sr).astype(int), 0, n_fft // 2)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        center = min(center, n_fft // 2)
        right = min(right, n_fft // 2)
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / max(1, right - center)
    _fb_cache[key] = fb
    return fb


def logmel_features(x: np.ndarray, sr: int) -> np.ndarray:
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    n_frames = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hamming(WIN)
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    mel = power @ mel_filterbank(sr).T
    logmel = np.log(mel + 1e-10)
    return np.concatenate([logmel.mean(axis=0), logmel.std(axis=0)])


def extract_batch(signals: list[np.ndarray], sr: int) -> np.ndarray:
    return np.vstack([logmel_features(s, sr) for s in signals])
