from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ARTIFACTS_DIR, VOICES_DIR, ensure_storage


_ID = re.compile(r"^[a-f0-9]{32}$")


def make_id() -> str:
    return uuid.uuid4().hex


def valid_id(value: str) -> bool:
    return bool(_ID.fullmatch(value))


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def voice_path(voice_id: str) -> Path:
    if not valid_id(voice_id):
        raise ValueError("Invalid voice id")
    return VOICES_DIR / f"{voice_id}.json"


def get_voice(voice_id: str) -> dict[str, Any] | None:
    return read_json(voice_path(voice_id))


def list_voices() -> list[dict[str, Any]]:
    ensure_storage()
    result = []
    for path in VOICES_DIR.glob("*.json"):
        profile = read_json(path)
        if profile:
            result.append({k: v for k, v in profile.items() if k != "audio_path"})
    return sorted(result, key=lambda row: row.get("created_at", ""), reverse=True)


def create_artifact(path: Path, *, kind: str, filename: str, voice_id: str | None = None,
                    metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    artifact_id = path.stem
    item = {
        "id": artifact_id,
        "kind": kind,
        "filename": Path(filename).name,
        "media_type": "video/mp4" if path.suffix.lower() == ".mp4" else "audio/wav",
        "size_bytes": path.stat().st_size,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "voice_id": voice_id,
        "metadata": metadata or {},
    }
    write_json(ARTIFACTS_DIR / f"{artifact_id}.json", item)
    return item


def get_artifact(artifact_id: str) -> tuple[dict[str, Any], Path] | None:
    if not valid_id(artifact_id):
        return None
    meta = read_json(ARTIFACTS_DIR / f"{artifact_id}.json")
    if not meta:
        return None
    path = ARTIFACTS_DIR / f"{artifact_id}{'.mp4' if meta.get('kind') == 'video' else '.wav'}"
    return (meta, path) if path.is_file() else None


def list_artifacts() -> list[dict[str, Any]]:
    ensure_storage()
    result = []
    for path in ARTIFACTS_DIR.glob("*.json"):
        item = read_json(path)
        if item and get_artifact(item.get("id", "")):
            result.append(item)
    return sorted(result, key=lambda row: row.get("created_at", ""), reverse=True)


def delete_voice(voice_id: str) -> bool:
    import json

    path = voice_path(voice_id)
    profile = read_json(path)
    if not profile:
        return False
    audio_path = Path(profile.get("audio_path", "")).resolve()
    if audio_path.parent == VOICES_DIR.resolve() and audio_path.is_file():
        audio_path.unlink()
    path.unlink(missing_ok=True)
    # Remove generated speech linked to the deleted voice to satisfy profile deletion.
    for meta_path in ARTIFACTS_DIR.glob("*.json"):
        item = read_json(meta_path)
        if item and item.get("voice_id") == voice_id:
            suffix = ".mp4" if item.get("kind") == "video" else ".wav"
            (ARTIFACTS_DIR / f"{item['id']}{suffix}").unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
    return True
