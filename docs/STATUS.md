# Task ledger

This ledger records operations completed in the local workspace. It distinguishes code, machine-generated data, and measured outputs from features that remain blocked or unverified.

| Work item | Status | Evidence / blocker |
|---|---|---|
| Inspect supplied reference and story audio | Completed | `artifacts/audio_audit.json`; originals were preserved. |
| Reconcile long M4A timeline and create processed audio | Completed | `artifacts/dataset/standardized_long_24k.wav` is 725.466 seconds against 725.521 seconds declared by the M4A audio stream. Timestamp-aware resampling represents packet gaps in the timeline. |
| VAD clip preparation | Completed | 103 Silero VAD clips, each 2.8–10 seconds, with source intervals and deterministic train/validation/test blocks. `validation_check.json` confirms all 103 WAVs and no split leakage. |
| Faster-Whisper transcription | Partial | 20 of 103 English clips have machine-generated text; 83 are `not_transcribed`. The cached large-v3-turbo model was stopped because CPU throughput was impractical. All text remains unreviewed. |
| F5 Arrow data and vocabulary compatibility | Partial | F5-TTS v1 Base checkpoint tensor and local vocabularies match. No Arrow data was created because ASR is partial and transcripts need human review. |
| Fine-tune personal voice checkpoint | Blocked | PyTorch is CPU-only and CUDA is unavailable. No personalized `model_last.pt` exists. |
| Generate F5 voice sample | Not run | The reference WAV transcript has not been verified. The sample script requires exact reference text rather than guessing it. |
| Local FastAPI backend | Implemented | Consent-aware voice profiles, local bearer token, upload limits, jobs, TTS/story routes, artifact deletion, and static-image video route. |
| Backend checks | Completed | 7 unit tests pass. Live loopback smoke test: health returned `ok`, missing token returned 401, test token returned an empty voice list. |
| Next.js frontend | Completed | `npm run typecheck` and `npm run build` pass with Next.js 16.4.1. |
| Multi-character story authoring | Partial | Editable user-written narration/dialogue and pauses render as one track. Emotion tags are saved as metadata; they do not alter delivery. No LLM story-writing provider is configured. |
| Talking-avatar lip-sync | Blocked | MuseTalk/LivePortrait weights and supported GPU runtime are absent. A static-image MP4 fallback is implemented; it does not animate a face. |
| Hindi, Urdu, Hinglish synthesis | Blocked | No locally evaluated voice engine/profile is available for those languages; the UI exposes English only. |
| Docker build or deployment | Not run | Docker is unavailable and there is no deployment target. Docker files are local templates only. |
| ZIP source and processed dataset | Completed | Curated 247-file ZIP passed CRC and content checks. It contains 103 processed clips and 20 unreviewed transcripts; raw recordings, tokens, environments, weights, and local user paths are excluded. |
