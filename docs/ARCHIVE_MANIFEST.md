# Archive contents

`artifacts/Voice_Clone_Studio.zip` is a source and processed-data package. It contains the FastAPI backend, Next.js source and lockfile, project scripts, configs, tests, documentation, selected F5-TTS source files, the compatible pinyin vocabulary, and the current processed audio dataset and audit reports.

The dataset contains the timestamp-reconciled mono 24 kHz recording and 103 VAD clips with source intervals. It currently includes 20 unreviewed machine transcripts and 83 clips marked `not_transcribed`; no F5 Arrow training dataset was created. The validation reports record these limits. All transcript text must be checked before training.

The archive includes processed personal voice audio. Treat it as private and share it only with the speaker's permission.

Excluded files include the original M4A/WAV recordings, API token and `studio_data/`, `.env` files, Python and Node environments, build output, Git metadata, temporary probe media, and model weights. The F5-TTS v1 Base checkpoint must be downloaded separately under its published license terms; the archive does not claim to contain a personalized model.
