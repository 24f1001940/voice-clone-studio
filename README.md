# Voice Clone Studio

A local-first personal voice and storytelling studio. It combines consented voice profiles, F5-TTS speech generation, multi-character audio assembly, and an FFmpeg still-image video fallback. The web interface and API are designed for a single local user; this is not a public SaaS deployment.

The curated source and processed-data package is [Voice_Clone_Studio.zip](artifacts/Voice_Clone_Studio.zip). It contains processed personal voice audio; see [the archive manifest](docs/ARCHIVE_MANIFEST.md) before sharing it.

## What is verified in this workspace

- The supplied recordings were inspected and preserved. The M4A declares 725.521 seconds; direct decoding yields 621.931 seconds. Timestamp-aware resampling is used to restore a 725.466-second timeline with the gap represented as silence.
- Silero VAD produced 97 clips with source-time intervals. Faster-Whisper transcription was too slow in this CPU-only environment, so all clips are explicitly `not_transcribed`; no Arrow training dataset was made from empty text.
- The local F5-TTS source checkout is at commit `2f866649b779881af8bd644e76b9a6d95053da29`; its local pretrained v1 Base checkpoint is present. A personalized checkpoint is not present.
- The host has Python 3.14.6 and PyTorch 2.14.1 CPU-only. Fine-tuning is blocked. No personalized checkpoint or generated F5 sample is included.
- English is the only language exposed by the app. Hindi, Urdu, and Hinglish are not enabled because no spoken-language evaluation has been run for this installation.
- The video route creates a verified static-image MP4 only. MuseTalk and LivePortrait weights are not installed, so no lip-sync is claimed.

See [docs/STATUS.md](docs/STATUS.md), `artifacts/audio_audit.json`, and the dataset validation report for measured results.

## Local launch

The API creates a random local bearer token on first start and prints it in the private server console. Copy it into the UI for the current browser session. Uploaded data and generated output go under `studio_data/`, which is excluded from source archives.

From the project root, start the API with the workspace Python environment:

```powershell
.\venv\Scripts\python.exe -m backend.voice_studio
```

The API binds to `127.0.0.1:8000`. Start the UI in another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Then open `http://localhost:3000`. The frontend sends requests only to the local API and uses system fonts without third-party font calls.

## Main features

- Voice profiles require a consent confirmation and a spoken-word reference transcript.
- Audio uploads are size-limited, decoded through FFmpeg argument arrays, normalized to mono 24 kHz, duration-checked, and stored locally.
- Speech generation and story rendering use a one-worker queue with status, progress, cancellation, per-request character limits, and bounded pending jobs.
- A story is an editable sequence of narration, dialogue, emotion notes, and pauses. Each speech line must use an authorized profile; emotion notes are saved as metadata and do not alter the current engine's vocal delivery.
- Profile deletion removes its source audio and artifacts tied to that profile. Artifacts can also be deleted individually.
- Static avatar video is assembled with FFmpeg and checked for audio and video streams. It uses a still frame; it does not animate a face.
- Health and status routes are public. Voice, job, artifact, and render routes require the local bearer token.

## Audio dataset

The preparation workflow writes a timestamp-reconciled mono 24 kHz WAV, clip WAVs, `metadata.csv`, `transcripts.json`, and a machine-readable validation report beneath `artifacts/dataset/`. Source intervals are recorded for every clip. The original files are not modified. The current clips have no generated transcripts, so the Arrow converter intentionally does not run and fine-tuning cannot start until transcription and review produce usable text.

The requested transcription model is `deepdml/faster-whisper-large-v3-turbo-ct2`, available in the local Hugging Face cache. A CPU pass produced 20 of 103 machine transcripts before throughput became impractical; 83 clips remain explicitly `not_transcribed`. `--cpu-threads` and `--beam-size` options are available to resume later. Review every transcript before training.

Training configuration is in [configs/training.yaml](configs/training.yaml). The inspected CLI accepts `--last_per_updates`; `batch_size_per_gpu=1600` uses `batch_size_type=frame` (mel frames), with up to 16 samples and gradient accumulation of 2. The checked-out trainer uses `num_workers=0` on this Windows environment. It hard-codes shuffle seed 666 and exposes no seed CLI argument; the config records that upstream behavior separately from `PYTHONHASHSEED=42`.

Run the compatibility report with `python scripts/model_compat_report.py`. Fine-tuning is gated on a CUDA GPU and a populated, reviewed Arrow dataset. A dry-run validates the launch command without training: `python 2_train_model.py --dry-run`.

To generate a standalone F5 sample later, place an authorized reference WAV in the workspace and supply its exact spoken transcript: `python scripts/transcribe_reference.py --reference-audio .\my_ref_voice_backup.wav`, review the unverified text, then run `python 3_generate_voice.py --reference-audio .\my_ref_voice_backup.wav --reference-text "exact words spoken in the reference recording"`. Neither script guesses the transcript.

## Model licensing and deployment

The F5-TTS source repository uses the MIT license, while the official F5-TTS v1 Base weights are published under CC BY-NC 4.0. This personal project keeps weights outside source archives. Do not use those weights for commercial SaaS without separate rights. Model and project owners should review the official [F5-TTS repository](https://github.com/SWivid/F5-TTS) and [model card](https://huggingface.co/SWivid/F5-TTS).

The Docker files are templates and have not been built in this environment. Compose binds both services to loopback and mounts the local F5-TTS checkout read-only. The ZIP excludes model weights; download the F5-TTS v1 Base checkpoint separately under its noncommercial license terms. Do not expose the API to a public network without adding real user authentication, per-user authorization, durable job storage, rate limiting, and deployment-specific privacy controls.

## Project files

- `backend/voice_studio/`: FastAPI API, consent-aware file storage, F5 adapter, background jobs, story rendering, and static video assembly.
- `frontend/`: responsive Next.js workspace.
- `scripts/`: source audio audit, dataset preparation, and model compatibility checks.
- `configs/`: checked training parameters.
- `tests/`: unit and API-security tests.
- `docs/`: architecture and task ledger.
- `artifacts/`: audit, dataset, model compatibility report, and generated samples when available.

