from __future__ import annotations

import os
from pathlib import Path


def load_secrets_file(base_dir: Path) -> Path:
    secrets_path = Path(os.getenv("HEART_SECRETS_FILE", str(base_dir / ".heart_secrets"))).resolve()
    if not secrets_path.exists():
        return secrets_path
    for raw in secrets_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and not os.getenv(key):
            os.environ[key] = value
    return secrets_path
