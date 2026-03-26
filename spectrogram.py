from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf


matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_spectrogram_image(audio_path: Path, output_path: Path) -> None:
    y, sr = sf.read(str(audio_path), always_2d=False)
    if isinstance(y, np.ndarray) and y.ndim > 1:
        y = np.mean(y, axis=1)
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        raise ValueError("音频为空")
    m = float(np.max(np.abs(y)))
    if m > 0:
        y = y / m
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 4), dpi=120)
    plt.specgram(
        y,
        Fs=sr,
        NFFT=1024,
        noverlap=768,
        cmap="magma",
        scale="dB",
        mode="psd",
    )
    plt.ylim(0, min(1200, sr / 2))
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
