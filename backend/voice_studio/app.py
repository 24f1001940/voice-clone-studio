from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from . import config
from .config import ARTIFACTS_DIR, DATA_ROOT, F5_ROOT, MAX_TEXT_CHARS, ensure_storage
from .engines.f5 import f5_engine
from .jobs import jobs
from .schemas import SpeechRequest, StoryRequest
from .security import require_token
from .services import AUDIO_MIME, IMAGE_MIME, create_voice_profile, make_static_avatar_video, run_speech, run_story, save_upload
from .storage import delete_voice, get_artifact, get_voice, list_artifacts, list_voices, valid_id


app = FastAPI(title="Voice Clone Studio", version="0.1.0", description="Local-first, consent-based speech and story rendering")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)
logger = logging.getLogger(__name__)


@app.on_event("startup")
def startup() -> None:
    ensure_storage()
    if not os.environ.get("VOICE_STUDIO_API_TOKEN"):
        token_file = DATA_ROOT / ".api-token"
        token = token_file.read_text(encoding="utf-8").strip() if token_file.is_file() else ""
        if not token:
            token = secrets.token_urlsafe(32)
            token_file.write_text(token + "\n", encoding="utf-8")
        os.environ["VOICE_STUDIO_API_TOKEN"] = token
        logger.info("Local API token for this user session: %s", token)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "Voice Clone Studio",
        "tts_engine": "F5-TTS v1 Base",
        "local_checkpoint_available": f5_engine.available,
        "device": f5_engine.device_status,
        "cuda_available": f5_engine.cuda_status,
        "trained_voice_checkpoint_available": f5_engine.trained_checkpoint_available,
        "transcription_model": "deepdml/faster-whisper-large-v3-turbo-ct2 (available in current environment)",
        "languages": {"en": "supported by local English dataset", "hi": "not enabled", "ur": "not enabled", "hinglish": "not enabled"},
        "avatar": {"static_image_video": bool(shutil.which("ffmpeg")), "musetalk": False, "liveportrait": False, "lip_sync": False},
        "limits": {"max_text_characters": MAX_TEXT_CHARS, "max_upload_bytes": config.MAX_UPLOAD_BYTES},
    }


@app.get("/api/voices", dependencies=[Depends(require_token)])
def voices() -> list[dict]:
    return list_voices()


@app.post("/api/voices", dependencies=[Depends(require_token)])
async def add_voice(
    name: str = Form(...),
    reference_text: str = Form(...),
    consent_confirmed: bool = Form(...),
    file: UploadFile = File(...),
) -> dict:
    source = await save_upload(file, allowed_mime=AUDIO_MIME, suffixes={".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"})
    try:
        return create_voice_profile(name=name, reference_text=reference_text, source=source, consent_confirmed=consent_confirmed)
    finally:
        source.unlink(missing_ok=True)


@app.delete("/api/voices/{voice_id}", dependencies=[Depends(require_token)])
def remove_voice(voice_id: str) -> dict:
    if not valid_id(voice_id) or not delete_voice(voice_id):
        raise HTTPException(status_code=404, detail="Voice profile not found")
    return {"deleted": True, "voice_id": voice_id, "associated_audio_and_generated_artifacts_removed": True}


@app.post("/api/tts", dependencies=[Depends(require_token)])
def create_tts(request: SpeechRequest) -> dict:
    if not get_voice(request.voice_id):
        raise HTTPException(status_code=404, detail="Voice profile not found")
    try:
        job_id = jobs.submit(
            "speech",
            lambda update, cancelled: run_speech(
                voice_id=request.voice_id, text=request.text, speed=request.speed, update=update, cancelled=cancelled
            ),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {"job_id": job_id, "status": "queued"}


@app.post("/api/stories", dependencies=[Depends(require_token)])
def create_story(request: StoryRequest) -> dict:
    for i, line in enumerate(request.lines):
        if line.kind != "pause" and not line.text:
            raise HTTPException(status_code=422, detail=f"Story line {i + 1} needs text")
        if line.kind != "pause" and not line.voice_id:
            raise HTTPException(status_code=422, detail=f"Story line {i + 1} needs an authorized voice")
        if line.voice_id and not get_voice(line.voice_id):
            raise HTTPException(status_code=422, detail=f"Voice profile on line {i + 1} was not found")
    try:
        job_id = jobs.submit("story", lambda update, cancelled: run_story(
            request=request.model_dump(), update=update, cancelled=cancelled
        ))
    except RuntimeError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}", dependencies=[Depends(require_token)])
def get_job(job_id: str) -> dict:
    job = jobs.get(job_id) if valid_id(job_id) else None
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    # Keep filesystem paths out of client responses.
    result = job.pop("result", None)
    if result:
        job["artifact"] = result.get("artifact")
    return job


@app.delete("/api/jobs/{job_id}", dependencies=[Depends(require_token)])
def cancel_job(job_id: str) -> dict:
    if not valid_id(job_id) or not jobs.cancel(job_id):
        raise HTTPException(status_code=404, detail="Job is not active")
    return {"cancelled": True, "job_id": job_id}


@app.get("/api/artifacts", dependencies=[Depends(require_token)])
def artifacts() -> list[dict]:
    return list_artifacts()


@app.get("/api/artifacts/{artifact_id}/download", dependencies=[Depends(require_token)])
def download_artifact(artifact_id: str) -> FileResponse:
    result = get_artifact(artifact_id)
    if not result:
        raise HTTPException(status_code=404, detail="Artifact not found")
    meta, path = result
    return FileResponse(path, media_type=meta["media_type"], filename=meta["filename"])


@app.delete("/api/artifacts/{artifact_id}", dependencies=[Depends(require_token)])
def remove_artifact(artifact_id: str) -> dict:
    result = get_artifact(artifact_id)
    if not result:
        raise HTTPException(status_code=404, detail="Artifact not found")
    meta, path = result
    path.unlink(missing_ok=True)
    (ARTIFACTS_DIR / f"{artifact_id}.json").unlink(missing_ok=True)
    return {"deleted": True, "artifact_id": artifact_id}


@app.post("/api/render/static-avatar", dependencies=[Depends(require_token)])
async def render_static_avatar(
    audio_artifact_id: str = Form(...),
    image: UploadFile = File(...),
) -> dict:
    audio = get_artifact(audio_artifact_id)
    if not audio:
        raise HTTPException(status_code=404, detail="Audio artifact not found")
    source = await save_upload(image, allowed_mime=IMAGE_MIME, suffixes={".png", ".jpg", ".jpeg", ".webp"})
    try:
        # Decode image before FFmpeg; malformed or oversized pixel dimensions are rejected.
        from PIL import Image

        with Image.open(source) as img:
            img.verify()
        with Image.open(source) as img:
            width, height = img.size
            if width < 64 or height < 64 or width * height > 20_000_000:
                raise HTTPException(status_code=422, detail="Image dimensions are outside supported limits")
        metadata, audio_path = audio
        item = make_static_avatar_video(audio_artifact=metadata, audio_path=audio_path, image_path=source)
        return {"artifact": item, "lip_sync": False, "note": "Static image video; no mouth movement is generated."}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Static avatar render failed; check media format and server log") from exc
    finally:
        source.unlink(missing_ok=True)
