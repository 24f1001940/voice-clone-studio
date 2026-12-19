# Architecture

The system is a single-user local application. The Next.js browser interface talks to a loopback FastAPI server with a bearer token. The API stores voice profiles and artifacts under `studio_data/`, keeps local filesystem paths out of API responses, and submits synthesis and story work to one bounded background worker.

Voice profile creation requires a speaker authorization confirmation. Uploaded audio is decoded with FFmpeg, normalized to mono 24 kHz, checked for duration, and written beneath the private voice directory. F5-TTS is loaded lazily from the local checkout and local checkpoint; no runtime model download is attempted.

The story renderer accepts structured, editable dialogue, narration, emotion tags, and pauses. It synthesizes each line with its authorized voice and joins the WAV segments. Story prose generation is not wired to an LLM provider. The video renderer accepts an audio artifact and user-authorized image and creates a static-frame MP4. It explicitly records `lip_sync: false`.

The data pipeline reconciles the M4A packet timestamps with `aresample=async` so the decoded mono 24 kHz timeline remains close to the stream's declared duration. It uses Silero VAD with an explicitly reported energy fallback, clips 2.5–10 second segments, resamples each clip to mono 16 kHz float32 for Faster-Whisper, and records source intervals and transcript uncertainty. The F5 dataset uses the checkout's pinyin vocabulary and Arrow preparation script after text is available.

The API token and user media are local private data. The ZIP artifact excludes the token directory, original source recordings, dependency environments, and model weights.
