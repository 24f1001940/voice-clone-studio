"""Merge completed ASR checkpoints into a full clip manifest without hiding gaps."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "artifacts" / "dataset"


def main() -> int:
    transcripts_path = DEST / "transcripts.json"
    report_path = DEST / "validation_report.json"
    checkpoint_path = DEST / "transcripts.partial.json"
    rows = json.loads(transcripts_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.is_file() else []
    by_id = {row["clip_id"]: row for row in checkpoint}
    transcript_fields = ("text", "language", "avg_logprob", "max_no_speech_probability", "uncertain", "transcription_status")
    for row in rows:
        saved = by_id.get(row["clip_id"])
        if saved:
            for field in transcript_fields:
                row[field] = saved.get(field)
    languages = sorted({row["language"] for row in rows if row["language"]})
    language_counts = {language: sum(row["language"] == language for row in rows) for language in languages}
    transcribed = [row for row in rows if row["text"]]
    english = [row for row in transcribed if row["language"] == "en"]

    with (DEST / "metadata.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="|")
        writer.writeheader()
        writer.writerows(rows)
    with (DEST / "f5_metadata.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter="|")
        writer.writerow(["audio_file", "text"])
        writer.writerows([[row["audio_file"], row["text"]] for row in english])
    transcripts_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    report.update({
        "transcription_model_loaded": True,
        "transcription_cpu_threads": 4,
        "transcription_beam_size": 1,
        "transcription_completed": len(transcribed) == len(rows),
        "transcription_clips_completed": len(transcribed),
        "transcription_clips_total": len(rows),
        "language_counts": language_counts,
        "transcripts_needing_review": len(rows),
        "transcripts_flagged_uncertain": sum(bool(row["uncertain"]) for row in rows),
        "english_transcripts_eligible_for_arrow": len(english),
        "arrow_dataset_created": False,
        "arrow_skip_reason": "partial_asr_not_reviewed",
    })
    report["notes"] = [
        f"ASR is partial: {len(transcribed)} of {len(rows)} clips have machine-generated text; all text is unreviewed.",
        "The remaining clips are explicitly marked not_transcribed. The large-v3-turbo CPU pass was stopped because throughput was impractical.",
        "Review every transcript before training; no Arrow training dataset was created from this partial run.",
        "Source intervals refer to the timestamp-reconciled 24 kHz audio; declared-versus-decoded duration is recorded above.",
        "No evaluation split contains clips from the same 20-second source-time block as another split.",
    ]
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "clips": len(rows),
        "transcribed": len(transcribed),
        "not_transcribed": len(rows) - len(transcribed),
        "language_counts": language_counts,
        "arrow_dataset_created": False,
        "resume_checkpoint": str(checkpoint_path.relative_to(ROOT)),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
