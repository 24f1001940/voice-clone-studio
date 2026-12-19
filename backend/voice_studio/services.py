from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import soundfile as sf
from fastapi import HTTPException, UploadFile
from pydub import AudioSegment, effects

from .config import ARTIFACTS_DIR, F5_ROOT, MAX_UPLOAD_BYTES, UPLOADS_DIR, VOICES_DIR, ensure_storage
from .engines.f5 import f5_engine
from .storage import create_artifact, get_voice, make_id, write_json


AUDIO_MIME = {"audio/wav", "audio/x-wav", "audio/mpeg", "audio/mp4", "audio/aac", "audio/flac", "audio/ogg"}
IMAGE_MIME = {"image/png", "image/jpeg", "image/webp"}


async def save_upload(upload: UploadFile, *, allowed_mime: set[str], suffixes: set[str]) -> Path:
    ensure_storage()
    suffix = Path(upload.filename or "").suffix.lower()
    if upload.content_type not in allowed_mime or suffix not in suffixes:
        raise HTTPException(status_code=415, detail="Unsupported media type")
    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload exceeds configured size limit")
    if not content:
        raise HTTPException(status_code=400, detail="Empty upload")
    target = UPLOADS_DIR / f"{make_id()}{suffix}"
    target.write_bytes(content)
    return target


def create_voice_profile(*, name: str, reference_text: str, source: Path, consent_confirmed: bool) -> dict[str, Any]:
    ensure_storage()
    if not consent_confirmed:
        raise HTTPException(status_code=400, detail="Speaker authorization must be confirmed")
    if not name.strip() or len(name) > 80:
        raise HTTPException(status_code=422, detail="Voice name must be 1 to 80 characters")
    if not reference_text.strip() or len(reference_text) > 1200:
        raise HTTPException(status_code=422, detail="Reference transcript must be 1 to 1200 characters")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise HTTPException(status_code=503, detail="FFmpeg is required to normalize voice audio")
    voice_id = make_id()
    audio_path = VOICES_DIR / f"{voice_id}.wav"
    try:
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "24000",
             "-t", "600", "-af", "loudnorm=I=-20:TP=-2:LRA=11", "-c:a", "pcm_s16le", str(audio_path)],
            check=True, capture_output=True, timeout=120,
        )
        info = sf.info(audio_path)
        if not 2 <= info.duration <= 600:
            raise ValueError("Reference audio must be between 2 seconds and 10 minutes")
    except Exception as exc:
        audio_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail="Could not normalize or validate the uploaded voice recording") from exc
    profile = {
        "id": voice_id,
        "name": name.strip(),
        "reference_text": reference_text.strip(),
        "audio_path": str(audio_path),
        "consent_confirmed": True,
        "consent_recorded_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "duration_seconds": round(float(info.duration), 3),
        "sample_rate_hz": 24000,
        "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
    }
    write_json(VOICES_DIR / f"{voice_id}.json", profile)
    return {k: v for k, v in profile.items() if k != "audio_path"}


def run_speech(*, voice_id: str, text: str, speed: float, update, cancelled) -> dict:
    profile = get_voice(voice_id)
    if not profile or not profile.get("consent_confirmed"):
        raise RuntimeError("Authorized voice profile not found")
    source = Path(profile["audio_path"]).resolve()
    if source.parent != VOICES_DIR.resolve() or not source.is_file():
        raise RuntimeError("Voice profile audio is missing or invalid")
    if cancelled.is_set():
        return {}
    artifact_id = make_id()
    output = ARTIFACTS_DIR / f"{artifact_id}.wav"
    update(5, "Loading local F5-TTS model")
    engine_metadata = f5_engine.synthesize(
        reference_audio=source,
        reference_text=profile["reference_text"],
        text=text,
        output=output,
        speed=speed,
        seed=42,
    )
    if cancelled.is_set():
        output.unlink(missing_ok=True)
        return {}
    info = sf.info(output)
    item = create_artifact(
        output, kind="audio", filename="generated_speech.wav", voice_id=voice_id,
        metadata={**engine_metadata, "duration_seconds": round(float(info.duration), 3),
                  "synthetic_media": True, "lip_sync": False},
    )
    return {"artifact_id": artifact_id, "artifact": item}


def run_story(*, request: dict, update, cancelled) -> dict:
    lines = request["lines"]
    audio = AudioSegment.empty()
    metadata_lines = []
    used_voice_ids: set[str] = set()
    for index, line in enumerate(lines):
        if cancelled.is_set():
            return {}
        progress = int(index / max(1, len(lines)) * 90)
        update(progress, f"Rendering line {index + 1} of {len(lines)}")
        if line["kind"] == "pause":
            audio += AudioSegment.silent(duration=line["pause_ms"] or 500)
            metadata_lines.append({"kind": "pause", "pause_ms": line["pause_ms"] or 500})
            continue
        text = line["text"].strip()
        if not text:
            continue
        voice_id = line.get("voice_id")
        profile = get_voice(voice_id or "")
        if not profile or not profile.get("consent_confirmed"):
            raise RuntimeError(f"Authorized voice profile is missing for line {index + 1}")
        used_voice_ids.add(voice_id)
        with tempfile.TemporaryDirectory(prefix="voice-studio-") as temp_dir:
            wav = Path(temp_dir) / "line.wav"
            f5_engine.synthesize(
                reference_audio=Path(profile["audio_path"]), reference_text=profile["reference_text"],
                text=text, output=wav, speed=request["speed"], seed=42 + index,
            )
            audio += AudioSegment.from_wav(wav)
        audio += AudioSegment.silent(duration=line["pause_ms"])
        metadata_lines.append({"kind": line["kind"], "voice_id": voice_id, "text": text,
                              "emotion": line.get("emotion"), "pause_ms": line["pause_ms"]})
    if len(audio) == 0:
        raise RuntimeError("Story did not contain renderable dialogue")
    audio = effects.normalize(audio, headroom=2.0)
    artifact_id = make_id()
    output = ARTIFACTS_DIR / f"{artifact_id}.wav"
    audio.export(output, format="wav")
    item = create_artifact(
        output, kind="audio", filename=f"{request['title']}.wav", voice_id=None,
        metadata={"story_title": request["title"], "duration_seconds": len(audio) / 1000,
                  "lines": metadata_lines, "voice_ids": sorted(used_voice_ids), "synthetic_media": True},
    )
    return {"artifact_id": artifact_id, "artifact": item}


def make_static_avatar_video(*, audio_artifact: dict, audio_path: Path, image_path: Path) -> dict:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required for video assembly")
    artifact_id = make_id()
    output = ARTIFACTS_DIR / f"{artifact_id}.mp4"
    subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-loop", "1", "-framerate", "25", "-i", str(image_path), "-i", str(audio_path),
         "-c:v", "libx264", "-preset", "ultrafast", "-tune", "stillimage", "-pix_fmt", "yuv420p", "-c:a", "aac",
         "-shortest", "-movflags", "+faststart", str(output)],
        check=True, capture_output=True, timeout=600,
    )
    # Validate a playable audio/video container before exposing it as an artifact.
    ffprobe = shutil.which("ffprobe")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type,width,height,r_frame_rate,sample_rate", "-of", "json", str(output)],
        check=True, capture_output=True, text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if not any(s.get("codec_type") == "video" for s in streams) or not any(s.get("codec_type") == "audio" for s in streams):
        output.unlink(missing_ok=True)
        raise RuntimeError("FFmpeg output failed stream validation")
    return create_artifact(
        output, kind="video", filename="static_avatar_video.mp4", voice_id=audio_artifact.get("voice_id"),
        metadata={"video_streams": streams, "lip_sync": False, "renderer": "ffmpeg-static-image-fallback",
                  "source_audio_artifact_id": audio_artifact["id"], "synthetic_media": True},
    )
