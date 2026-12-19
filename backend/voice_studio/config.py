from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("VOICE_STUDIO_DATA", ROOT / "studio_data")).resolve()
VOICES_DIR = DATA_ROOT / "voices"
ARTIFACTS_DIR = DATA_ROOT / "artifacts"
UPLOADS_DIR = DATA_ROOT / "uploads"
F5_ROOT = Path(os.environ.get("F5_TTS_ROOT", ROOT / "F5-TTS")).resolve()
MAX_UPLOAD_BYTES = int(os.environ.get("VOICE_STUDIO_MAX_UPLOAD_BYTES", 20 * 1024 * 1024))
MAX_TEXT_CHARS = int(os.environ.get("VOICE_STUDIO_MAX_TEXT_CHARS", 2000))
MAX_PENDING_JOBS = int(os.environ.get("VOICE_STUDIO_MAX_PENDING_JOBS", 12))
API_TOKEN = os.environ.get("VOICE_STUDIO_API_TOKEN", "")


def ensure_storage() -> None:
    for path in (VOICES_DIR, ARTIFACTS_DIR, UPLOADS_DIR):
        path.mkdir(parents=True, exist_ok=True)
