from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fftpack import dct
from scipy.signal import butter, filtfilt, fftconvolve, resample_poly, stft


def _safe_stats(values: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0, 0.0
    return float(np.mean(arr)), float(np.std(arr))


def _read_audio_mono(path: Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(str(path), always_2d=False)
    if isinstance(y, np.ndarray) and y.ndim > 1:
        y = np.mean(y, axis=1)
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        raise ValueError("无法读取音频")
    m = np.max(np.abs(y))
    if m > 0:
        y = y / m
    return y, int(sr)


def _frame_signal(y: np.ndarray, frame: int = 1024, hop: int = 512) -> np.ndarray:
    if y.size < frame:
        y = np.pad(y, (0, frame - y.size))
    n = 1 + (len(y) - frame) // hop
    idx = np.tile(np.arange(frame), (n, 1)) + np.tile(np.arange(n) * hop, (frame, 1)).T
    return y[idx]


def _zero_crossing_rate(frames: np.ndarray) -> np.ndarray:
    signs = np.sign(frames)
    return np.mean(np.abs(np.diff(signs, axis=1)) > 0, axis=1).astype(np.float32)


def _bpm_estimate(y: np.ndarray, sr: int) -> float:
    b, a = butter(2, [25 / (sr / 2), 180 / (sr / 2)], btype="band")
    filtered = filtfilt(b, a, y)
    envelope = np.abs(filtered)
    envelope = envelope - np.mean(envelope)
    ds = max(1, sr // 250)
    env_ds = envelope[::ds]
    sr_ds = sr / ds
    ac = fftconvolve(env_ds, env_ds[::-1], mode="full")[len(env_ds) - 1 :]
    min_lag = int(sr_ds * 60 / 180)
    max_lag = int(sr_ds * 60 / 35)
    if max_lag >= ac.size:
        max_lag = ac.size - 1
    if min_lag >= max_lag:
        return 72.0
    lag = np.argmax(ac[min_lag:max_lag]) + min_lag
    return float(np.clip(60.0 * sr_ds / max(lag, 1), 35.0, 180.0))


def extract_74_features(audio_path: Path) -> tuple[np.ndarray, dict]:
    y, sr = _read_audio_mono(audio_path)
    if y.size < sr:
        raise ValueError("录音时长太短，请至少录制1秒以上")
    duration = float(y.shape[0] / sr)
    frames = _frame_signal(y)
    rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-10)
    zcr = _zero_crossing_rate(frames)

    f, _, z = stft(y, fs=sr, window="hann", nperseg=1024, noverlap=512, boundary=None)
    s = np.abs(z).astype(np.float32) + 1e-10
    p = s ** 2
    p_sum = np.sum(p, axis=0) + 1e-10
    centroid = np.sum(f[:, None] * p, axis=0) / p_sum
    bandwidth = np.sqrt(np.sum(((f[:, None] - centroid[None, :]) ** 2) * p, axis=0) / p_sum)
    cdf = np.cumsum(p, axis=0) / p_sum
    rolloff_idx = np.argmax(cdf >= 0.85, axis=0)
    rolloff = f[rolloff_idx]
    flatness = np.exp(np.mean(np.log(s), axis=0)) / (np.mean(s, axis=0) + 1e-10)
    spec_mean = np.mean(p, axis=1)
    dominant_freq = float(f[int(np.argmax(spec_mean))]) if spec_mean.size else 0.0
    low_mask = (f >= 20) & (f < 150)
    mid_mask = (f >= 150) & (f < 600)
    high_mask = (f >= 600) & (f <= 1200)
    low_energy = float(np.mean(spec_mean[low_mask])) if np.any(low_mask) else 0.0
    mid_energy = float(np.mean(spec_mean[mid_mask])) if np.any(mid_mask) else 0.0
    high_energy = float(np.mean(spec_mean[high_mask])) if np.any(high_mask) else 0.0
    band_total = low_energy + mid_energy + high_energy + 1e-10

    bands = np.array_split(np.arange(len(f)), 7)
    contrast_rows = []
    for band in bands:
        band_mag = s[band, :]
        hi = np.percentile(band_mag, 90, axis=0)
        lo = np.percentile(band_mag, 10, axis=0) + 1e-10
        contrast_rows.append(np.log1p(hi / lo))
    contrast = np.asarray(contrast_rows, dtype=np.float32)

    log_spec = np.log(np.maximum(p, 1e-10))
    mfcc_like = dct(log_spec, axis=0, norm="ortho")[:12, :]

    chroma_map = np.zeros((11, len(f)), dtype=np.float32)
    for i, hz in enumerate(f):
        if hz <= 0:
            continue
        midi = int(round(69 + 12 * np.log2(hz / 440.0)))
        chroma_map[midi % 11, i] += 1.0
    chroma = chroma_map @ p
    chroma = chroma / (np.sum(chroma, axis=0, keepdims=True) + 1e-10)

    tempo_val = _bpm_estimate(y, sr)

    features: list[float] = [duration]
    features.extend(_safe_stats(rms))
    features.extend(_safe_stats(zcr))
    features.extend(_safe_stats(centroid))
    features.extend(_safe_stats(bandwidth))
    features.extend(_safe_stats(rolloff))
    features.extend(_safe_stats(flatness))
    for row in contrast:
        features.extend(_safe_stats(row))
    for row in chroma:
        features.extend(_safe_stats(row))
    for row in mfcc_like:
        features.extend(_safe_stats(row))
    features.append(float(tempo_val))

    arr = np.asarray(features, dtype=np.float32)
    if arr.shape[0] != 74:
        raise ValueError(f"特征维度错误，期望74，实际{arr.shape[0]}")

    bpm_est = float(np.clip(tempo_val if tempo_val > 0 else 72.0, 35.0, 180.0))
    high = y - np.convolve(y, np.ones(7, dtype=np.float32) / 7, mode="same")
    noise_level = float(np.clip(np.std(high), 0.0, 1.0))
    quality_score = float(np.clip(1.0 - noise_level * 1.6, 0.0, 1.0))
    rhythm_var = float(np.std(np.diff(rms)))
    rhythm_regular = float(np.clip(1.0 - rhythm_var * 4.0, 0.0, 1.0))

    meta = {
        "duration_sec": round(duration, 2),
        "bpm_estimate": round(bpm_est, 1),
        "quality_score": round(quality_score, 3),
        "rhythm_regular_score": round(rhythm_regular, 3),
        "noise_db": round(float(30 * noise_level), 1),
        "dominant_freq_hz": round(dominant_freq, 1),
        "low_band_ratio": round(low_energy / band_total, 3),
        "mid_band_ratio": round(mid_energy / band_total, 3),
        "high_band_ratio": round(high_energy / band_total, 3),
    }
    return arr, meta


def _safe_bandpass(y: np.ndarray, sr: int, low_hz: float = 20.0, high_hz: float = 700.0) -> np.ndarray:
    if y.size < 16:
        return y.astype(np.float32)
    nyq = sr / 2.0
    low = max(5.0, min(low_hz, nyq * 0.45))
    high = min(high_hz, nyq * 0.95)
    if high <= low + 1.0:
        return y.astype(np.float32)
    try:
        b, a = butter(4, [low / nyq, high / nyq], btype="band")
        return filtfilt(b, a, y).astype(np.float32)
    except Exception:
        return y.astype(np.float32)


def _robust_normalize(y: np.ndarray) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float32)
    if arr.size == 0:
        return arr
    med = float(np.median(arr))
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    if iqr > 1e-6:
        out = (arr - med) / iqr
    else:
        std = float(np.std(arr))
        out = (arr - med) / (std + 1e-6)
    return np.clip(out, -6.0, 6.0).astype(np.float32)


def _select_energy_window(y: np.ndarray, target_length: int) -> np.ndarray:
    if y.size <= target_length:
        return y
    window = min(target_length, max(256, target_length // 2))
    kernel = np.ones(window, dtype=np.float32) / float(window)
    energy = np.convolve(np.square(y).astype(np.float32), kernel, mode="same")
    center = int(np.argmax(energy))
    start = max(0, center - target_length // 2)
    end = start + target_length
    if end > y.size:
        end = y.size
        start = end - target_length
    return y[start:end]


def extract_cnn_inference_input(
    audio_path: Path,
    target_sr: int = 2000,
    target_length: int = 8000,
) -> np.ndarray:
    y, sr = _read_audio_mono(audio_path)
    if sr != target_sr:
        gcd = int(np.gcd(sr, target_sr))
        up = target_sr // max(gcd, 1)
        down = sr // max(gcd, 1)
        y = resample_poly(y, up, down).astype(np.float32)
    y = y - float(np.mean(y))
    y = _safe_bandpass(y, target_sr, low_hz=20.0, high_hz=700.0)
    y = _robust_normalize(y)
    y = _select_energy_window(y, target_length=target_length)
    if y.size < target_length:
        y = np.pad(y, (0, target_length - y.size), mode="constant")
    elif y.size > target_length:
        y = y[:target_length]
    return np.asarray(y, dtype=np.float32)
