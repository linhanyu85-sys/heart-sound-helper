from __future__ import annotations

from pathlib import Path
from collections import Counter

import librosa
import numpy as np
import pywt
from scipy.signal import butter, lfilter, welch


def clean_nan_inf(arr: np.ndarray) -> np.ndarray:
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def butter_bandpass_filter(data: np.ndarray, lowcut: float, highcut: float, fs: int, order: int = 5) -> np.ndarray:
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    low = max(low, 1e-5)
    high = min(high, 0.99999)
    if high <= low:
        return data.astype(np.float32)
    b, a = butter(order, [low, high], btype="band")
    return lfilter(b, a, data).astype(np.float32)


def load_and_preprocess_for_training_compat(audio_path: Path, sample_rate: int = 2000) -> np.ndarray:
    signal, _ = librosa.load(str(audio_path), sr=sample_rate)
    signal = butter_bandpass_filter(signal, 20.0, 700.0, sample_rate, order=5)
    signal = signal / (np.max(np.abs(signal)) + 1e-10)
    return clean_nan_inf(signal.astype(np.float32))


def adaptive_wavelet_denoising(signal: np.ndarray) -> np.ndarray:
    wavelet = "db4"
    max_level = pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)
    level = min(3, max_level)
    if level <= 0:
        return signal.astype(np.float32)
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745 if len(coeffs[-1]) else 0.0
    thresholded = []
    for i, coeff in enumerate(coeffs):
        if i == 0:
            thresholded.append(coeff)
        else:
            thr = sigma * np.sqrt(2 * np.log(max(len(signal), 2)))
            thresholded.append(pywt.threshold(coeff, thr, mode="soft"))
    denoised = pywt.waverec(thresholded, wavelet)
    if len(denoised) > len(signal):
        denoised = denoised[: len(signal)]
    elif len(denoised) < len(signal):
        denoised = np.pad(denoised, (0, len(signal) - len(denoised)), mode="constant")
    return clean_nan_inf(denoised.astype(np.float32))


def heart_sound_segmentation(signal: np.ndarray, sample_rate: int) -> tuple[list[tuple[int, int]], np.ndarray | None]:
    try:
        window_size = int(0.02 * sample_rate)
        window_size = max(window_size, 1)
        energy = np.convolve(np.square(signal), np.ones(window_size) / window_size, mode="same")
        threshold = np.mean(energy) + 0.5 * np.std(energy)
        peak_indices = np.where(energy > threshold)[0]
        if len(peak_indices) == 0:
            segment_length = int(0.5 * sample_rate)
            segments = []
            for i in range(0, len(signal), segment_length):
                end = min(i + segment_length, len(signal))
                segments.append((i, end))
            return segments, energy
        segments = []
        start_idx = int(peak_indices[0])
        for i in range(1, len(peak_indices)):
            if peak_indices[i] - peak_indices[i - 1] > 0.1 * sample_rate:
                end_idx = int(peak_indices[i - 1] + int(0.05 * sample_rate))
                segments.append((start_idx, min(end_idx, len(signal))))
                start_idx = int(peak_indices[i])
        if start_idx < len(signal):
            end_idx = int(min(peak_indices[-1] + int(0.05 * sample_rate), len(signal)))
            segments.append((start_idx, end_idx))
        if len(segments) < 2:
            segment_length = int(len(signal) / 3) if len(signal) >= 3 else len(signal)
            segments = [
                (0, min(segment_length, len(signal))),
                (segment_length, min(2 * segment_length, len(signal))),
            ]
        segments = [(max(0, s), max(s + 1, min(e, len(signal)))) for s, e in segments if s < len(signal)]
        if not segments:
            segments = [(0, len(signal))]
        return segments, energy
    except Exception:
        segment_length = int(0.5 * sample_rate)
        segments = []
        for i in range(0, len(signal), segment_length):
            end = min(i + segment_length, len(signal))
            segments.append((i, end))
        if not segments:
            segments = [(0, len(signal))]
        return segments, None


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    max_val = np.max(np.abs(signal))
    if max_val == 0:
        return signal.astype(np.float32)
    return (signal / max_val).astype(np.float32)


def permutation_entropy(signal: np.ndarray, order: int = 3, delay: int = 1) -> float:
    n = len(signal)
    if n <= (order - 1) * delay + 1:
        return 0.0
    perms: list[tuple[int, ...]] = []
    for i in range(n - (order - 1) * delay):
        embed = [signal[i + j * delay] for j in range(order)]
        perm = np.argsort(embed)
        perms.append(tuple(int(x) for x in perm))
    count = Counter(perms)
    probs = [p / len(perms) for p in count.values()]
    return float(-sum(p * np.log2(p) for p in probs if p > 0))


def wavelet_bispectrum(signal: np.ndarray) -> np.ndarray:
    wavelet = "db4"
    level = 3
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    features: list[float] = []
    for i in range(1, level + 1):
        c = coeffs[i]
        if len(c) < 10:
            features.extend([0.0, 0.0, 0.0])
            continue
        f, p = welch(c, nperseg=min(256, len(c)))
        peak_idx = int(np.argmax(p))
        features.extend([float(f[peak_idx]), float(p[peak_idx]), float(np.sum(p))])
    return clean_nan_inf(np.asarray(features, dtype=np.float32))


def extract_nonlinear_features(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    features: list[float] = []
    features.append(permutation_entropy(signal, order=3))
    features.append(permutation_entropy(signal, order=4))

    wb = wavelet_bispectrum(signal)
    features.extend(wb.tolist())

    nperseg = min(1024, max(32, len(signal)))
    f, p = welch(signal, fs=sample_rate, nperseg=nperseg)
    peak_freq = float(f[int(np.argmax(p))]) if len(f) else 0.0
    features.append(peak_freq)

    features.append(float(np.mean(signal)))
    features.append(float(np.std(signal)))
    features.append(float(np.max(signal)))
    features.append(float(np.min(signal)))
    features.append(float(np.median(np.abs(signal))))

    zero_crossings = float(np.sum(np.diff(np.sign(signal)) > 0))
    features.append(zero_crossings)

    if len(features) < 38:
        features.extend([0.0] * (38 - len(features)))
    else:
        features = features[:38]
    return clean_nan_inf(np.asarray(features, dtype=np.float32))


def build_training_compatible_inputs(
    audio_path: Path,
    sample_rate: int = 2000,
    target_cnn_length: int = 8000,
    expected_feature_length: int = 74,
) -> tuple[np.ndarray, np.ndarray]:
    signal = load_and_preprocess_for_training_compat(audio_path=audio_path, sample_rate=sample_rate)
    denoised = adaptive_wavelet_denoising(signal)
    segments, _ = heart_sound_segmentation(denoised, sample_rate)

    if segments:
        longest = max(segments, key=lambda x: x[1] - x[0])
        processed_segment = denoised[longest[0] : longest[1]]
    else:
        processed_segment = denoised

    normalized = normalize_signal(processed_segment)
    features = extract_nonlinear_features(normalized, sample_rate)

    if len(features) != expected_feature_length:
        if len(features) > expected_feature_length:
            features = features[:expected_feature_length]
        else:
            features = np.pad(features, (0, expected_feature_length - len(features)), mode="constant")

    cnn_input = normalized
    if len(cnn_input) > target_cnn_length:
        cnn_input = cnn_input[:target_cnn_length]
    elif len(cnn_input) < target_cnn_length:
        cnn_input = np.pad(cnn_input, (0, target_cnn_length - len(cnn_input)), mode="constant")

    return clean_nan_inf(features.astype(np.float32)), clean_nan_inf(cnn_input.astype(np.float32))
