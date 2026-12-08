"""合成方言读音样本与 WAV 读写（16kHz 单声道 16bit PCM）。"""
from __future__ import annotations

import wave

import numpy as np

SAMPLE_RATE = 16000
DURATION = 1.0


def synth_utterance(label: int, rng: np.random.Generator,
                    sr: int = SAMPLE_RATE, dur: float = DURATION) -> np.ndarray:
    """按类别生成一秒合成读音：基频 + 谐波 + 类相关共振峰，加抖动与噪声。"""
    n = int(sr * dur)
    t = np.arange(n) / sr
    f0 = (160.0 + 23.0 * label) * rng.uniform(0.97, 1.03)
    f1 = (500.0 + 37.0 * label) * rng.uniform(0.99, 1.01)
    sig = (np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
           + 0.5 * np.sin(2 * np.pi * 2 * f0 * t)
           + 0.3 * np.sin(2 * np.pi * 3 * f0 * t)
           + 0.6 * np.sin(2 * np.pi * f1 * t + rng.uniform(0, 2 * np.pi)))
    env = np.minimum(1.0, t / 0.05) * np.exp(-0.4 * t)
    sig = sig * env + rng.normal(0.0, 0.02, n)
    sig *= 0.8 / max(1e-9, float(np.abs(sig).max()))
    return (sig * 32767).astype(np.int16)


def write_wav(path, samples: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.asarray(samples, dtype=np.int16).tobytes())


def read_wav(path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    return x, sr
