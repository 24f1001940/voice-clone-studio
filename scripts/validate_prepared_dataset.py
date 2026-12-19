"""Verify file, duration, split, transcript-status, and training-manifest consistency."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "artifacts" / "dataset"


def main() -> int:
    rows = json.loads((DEST / "transcripts.json").read_text(encoding="utf-8"))
    report = json.loads((DEST / "validation_report.json").read_text(encoding="utf-8"))
    split_by_block: dict[int, set[str]] = defaultdict(set)
    invalid_audio = []
    invalid_status = []
    source_duration = float(report["source_audio_duration_seconds"])
    for row in rows:
        path = DEST / row["audio_file"]
        info = sf.info(path) if path.is_file() else None
        if (
            info is None
            or info.samplerate != 24000
            or info.channels != 1
            or not 2.5 <= info.duration <= 10.0
            or abs(float(info.duration) - float(row["duration_seconds"])) > 0.02
        ):
            invalid_audio.append(row["clip_id"])
        if row["source_start_seconds"] < 0 or row["source_end_seconds"] > source_duration + 0.02:
            invalid_audio.append(row["clip_id"])
        if row["transcription_status"] == "not_transcribed" and row["text"]:
            invalid_status.append(row["clip_id"])
        if row["transcription_status"] == "asr_generated_unreviewed" and not row["text"]:
            invalid_status.append(row["clip_id"])
        split_by_block[int(float(row["source_start_seconds"]) // 20)].add(row["split"])
    with (DEST / "f5_metadata.csv").open(newline="", encoding="utf-8") as file:
        f5_rows = list(csv.DictReader(file, delimiter="|"))
    eligible = [row for row in rows if row["text"] and row["language"] == "en"]
    absolute_paths = [row["audio_file"] for row in f5_rows if Path(row["audio_file"]).is_absolute()]
    result = {
        "clips": len(rows),
        "audio_files_found_and_valid": len(rows) - len(set(invalid_audio)),
        "invalid_audio_rows": sorted(set(invalid_audio)),
        "invalid_transcription_status_rows": sorted(set(invalid_status)),
        "clip_split_blocks_leaking": sorted(block for block, splits in split_by_block.items() if len(splits) > 1),
        "eligible_english_transcripts": len(eligible),
        "f5_metadata_rows": len(f5_rows),
        "f5_metadata_absolute_paths": absolute_paths,
        "passed": not invalid_audio and not invalid_status and all(len(s) == 1 for s in split_by_block.values())
        and len(f5_rows) == len(eligible) and not absolute_paths,
    }
    output = DEST / "validation_check.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
