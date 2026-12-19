"""Check the ZIP has the intended processed dataset and excludes private raw assets."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "artifacts" / "Voice_Clone_Studio.zip"


def main() -> int:
    failures: list[str] = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = set(archive.namelist())
        if archive.testzip():
            failures.append("ZIP CRC check failed")
        if "Recording (3).m4a" in names or "my_ref_voice_backup.wav" in names:
            failures.append("raw source recording was included")
        if any(name.lower().endswith((".safetensors", ".pt", ".pth", ".ckpt")) for name in names):
            failures.append("model weights were included")
        if any("transcripts.partial" in name or "f5_metadata_absolute" in name for name in names):
            failures.append("temporary or machine-local path metadata was included")
        if not any(name.startswith("F5-TTS/src/f5_tts/") for name in names):
            failures.append("F5-TTS source code is missing")
        clip_names = [name for name in names if name.startswith("artifacts/dataset/wavs/clip_") and name.endswith(".wav")]
        if len(clip_names) != 103:
            failures.append(f"expected 103 processed clips, found {len(clip_names)}")
        rows = json.loads(archive.read("artifacts/dataset/transcripts.json"))
        transcribed = sum(bool(row["text"]) for row in rows)
        not_transcribed = sum(row["transcription_status"] == "not_transcribed" for row in rows)
        if (len(rows), transcribed, not_transcribed) != (103, 20, 83):
            failures.append(f"unexpected transcript counts: {len(rows)} total, {transcribed} text, {not_transcribed} not transcribed")
        marker = b"C:\\Users\\mohd saqib"
        for name in names:
            if name.lower().endswith((".json", ".md", ".csv", ".yaml", ".yml", ".txt")):
                if marker in archive.read(name):
                    failures.append(f"local user path leaked through {name}")
                    break
    result = {"archive": str(ARCHIVE.relative_to(ROOT)), "files": len(names), "transcribed": transcribed,
              "not_transcribed": not_transcribed, "processed_audio_clips": len(clip_names), "passed": not failures,
              "failures": failures}
    print(json.dumps(result, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
