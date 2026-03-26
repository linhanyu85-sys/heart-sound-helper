from __future__ import annotations

from pathlib import Path
import subprocess
import uuid

import imageio_ffmpeg


def convert_to_wav(input_path: Path, work_dir: Path) -> Path:
    if input_path.suffix.lower() == ".wav":
        return input_path
    output = work_dir / f"{uuid.uuid4().hex}.wav"
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "22050",
        "-f",
        "wav",
        str(output),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not output.exists() or output.stat().st_size == 0:
        raise ValueError("无法解析该媒体文件，请上传可播放的音频或视频文件")
    return output
