"""Create consented-speaker clips, aligned transcripts, and an F5-TTS Arrow set."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

os.environ["PYTHONHASHSEED"] = "42"  # Effective for child processes; this interpreter was already initialized.


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Recording (3).m4a"
DEST = ROOT / "artifacts" / "dataset"
F5_ROOT = ROOT / "F5-TTS"
MODEL_ID = "deepdml/faster-whisper-large-v3-turbo-ct2"


def _speech_intervals(audio_16k: np.ndarray) -> tuple[list[tuple[float, float]], str]:
    """Prefer Silero. Use a deterministic energy VAD only when Silero cannot load."""
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad

        model = load_silero_vad()
        stamps = get_speech_timestamps(
            torch.from_numpy(audio_16k),
            model,
            sampling_rate=16000,
            min_speech_duration_ms=350,
            min_silence_duration_ms=350,
            speech_pad_ms=100,
            max_speech_duration_s=10.0,
            return_seconds=True,
        )
        return [(float(s["start"]), float(s["end"])) for s in stamps], "silero_vad"
    except Exception as exc:
        # Fallback is explicit in the dataset report; do not present it as Silero.
        print(f"Silero VAD unavailable ({type(exc).__name__}: {exc}); using energy VAD.", file=sys.stderr)
        frame = 320  # 20 ms
        usable = audio_16k[: len(audio_16k) // frame * frame].reshape(-1, frame)
        rms = np.sqrt(np.mean(np.square(usable, dtype=np.float64), axis=1))
        active = rms >= 0.008  # about -42 dBFS
        # Fill only gaps up to 200 ms to avoid chopping brief unvoiced consonants.
        gap_frames = int(0.2 / 0.02)
        edges = np.diff(np.r_[False, active, False].astype(np.int8))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        for left_end, right_start in zip(ends[:-1], starts[1:]):
            if right_start - left_end <= gap_frames:
                active[left_end:right_start] = True
        edges = np.diff(np.r_[False, active, False].astype(np.int8))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        return [(float(a * 0.02), float(b * 0.02)) for a, b in zip(starts, ends)], "energy_vad_fallback"


def _group_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    groups: list[list[float]] = []
    for start, end in intervals:
        if groups and start - groups[-1][1] <= 0.45 and end - groups[-1][0] <= 10.0:
            groups[-1][1] = end
        else:
            groups.append([start, end])
    # Attach a short final phrase to its neighbor when that still respects the cap.
    if len(groups) > 1 and groups[-1][1] - groups[-1][0] < 2.5:
        if groups[-1][1] - groups[-2][0] <= 10.0:
            groups[-2][1] = groups[-1][1]
            groups.pop()
    # Split any residual long span near the lowest-energy local boundary.
    result: list[tuple[float, float]] = []
    for start, end in groups:
        if end - start <= 10.0:
            result.append((start, end))
            continue
        pos = start
        while end - pos > 10.0:
            cut = min(pos + 9.5, end - 1.0)
            result.append((pos, cut))
            pos = cut
        result.append((pos, end))
    return [(a, b) for a, b in result if b - a >= 1.2]


def _transcriber(model_id: str, cpu_threads: int):
    from faster_whisper import WhisperModel

    return WhisperModel(
        model_id, device="cpu", compute_type="int8", cpu_threads=cpu_threads,
        num_workers=1, local_files_only=True
    )


def _transcribe(model, clip: np.ndarray, beam_size: int) -> dict:
    audio_16k = librosa.resample(clip, orig_sr=24000, target_sr=16000).astype(np.float32, copy=False)
    segments, info = model.transcribe(audio_16k, beam_size=beam_size, vad_filter=False)
    segments = list(segments)
    text = " ".join(s.text.strip() for s in segments).strip()
    logprobs = [float(s.avg_logprob) for s in segments if s.avg_logprob is not None]
    no_speech = [float(s.no_speech_prob) for s in segments if s.no_speech_prob is not None]
    uncertain = (not text) or (bool(logprobs) and min(logprobs) < -0.8) or (bool(no_speech) and max(no_speech) > 0.5)
    return {
        "text": text,
        "language": getattr(info, "language", None),
        "avg_logprob": float(np.mean(logprobs)) if logprobs else None,
        "max_no_speech_probability": max(no_speech) if no_speech else None,
        "uncertain": bool(uncertain),
        "transcription_status": "needs_review" if uncertain else "asr_generated_unreviewed",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-asr", action="store_true", help="Prepare clips and flag every transcript for review")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--without-arrow", action="store_true", help="Skip F5-TTS Arrow conversion")
    parser.add_argument("--output", type=Path, default=DEST, help="Dataset output directory")
    parser.add_argument("--resume", action="store_true", help="Reuse a prior output directory")
    parser.add_argument("--cpu-threads", type=int, default=4, help="CPU threads for Faster-Whisper")
    parser.add_argument("--beam-size", type=int, default=1, help="Whisper beam size; lower values run faster")
    args = parser.parse_args()
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    destination = args.output.resolve()
    if args.cpu_threads < 1 or args.beam_size < 1:
        raise ValueError("--cpu-threads and --beam-size must be positive integers")
    if destination.exists() and any(destination.iterdir()) and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing generated dataset: {destination}; pass --resume to reuse it")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to decode the source recording")
    ffprobe = shutil.which("ffprobe")
    source_probe: dict = {}
    if ffprobe:
        source_probe = json.loads(subprocess.check_output(
            [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(SOURCE)],
            text=True,
        ))
    source_stream = next((s for s in source_probe.get("streams", []) if s.get("codec_type") == "audio"), {})
    declared_audio_duration = float(source_stream.get("duration") or source_probe.get("format", {}).get("duration") or 0)
    wav_dir = destination / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    standardized = destination / "standardized_long_24k.wav"
    reuse_audio = False
    ffprobe = shutil.which("ffprobe")
    if args.resume and standardized.is_file():
        info = sf.info(standardized)
        old_report_path = destination / "validation_report.json"
        try:
            old_report = json.loads(old_report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old_report = {}
        reuse_audio = (
            info.samplerate == 24000
            and info.channels == 1
            and old_report.get("source_file") == SOURCE.name
            and declared_audio_duration > 0
            and abs(float(info.duration) - declared_audio_duration) <= 0.1
        )
    if not reuse_audio:
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(SOURCE), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "24000",
             "-af", "aresample=async=48000:first_pts=0,loudnorm=I=-20:TP=-2:LRA=11", "-c:a", "pcm_s16le", str(standardized)],
            check=True,
        )
    else:
        print(f"Reusing validated standardized audio: {standardized}", flush=True)
    audio_24k, sample_rate = sf.read(standardized, dtype="float32", always_2d=False)
    if sample_rate != 24000 or audio_24k.ndim != 1:
        raise RuntimeError("FFmpeg output did not validate as mono 24 kHz WAV")
    audio_16k = librosa.resample(audio_24k, orig_sr=24000, target_sr=16000).astype(np.float32, copy=False)
    intervals, vad_engine = _speech_intervals(audio_16k)
    groups = _group_intervals(intervals)
    if not groups:
        raise RuntimeError("No speech regions found; dataset was not created")

    model = None if args.skip_asr else _transcriber(args.model_id, args.cpu_threads)
    rows: list[dict] = []
    partial_path = destination / "transcripts.partial.json"
    reusable: dict[str, dict] = {}
    resume_source = partial_path if partial_path.is_file() else destination / "transcripts.json"
    if args.resume and not args.skip_asr and resume_source.is_file():
        try:
            saved_rows = json.loads(resume_source.read_text(encoding="utf-8"))
            reusable = {row["clip_id"]: row for row in saved_rows if row.get("text")}
        except (ValueError, KeyError, TypeError):
            print("Ignoring invalid partial transcript checkpoint.", file=sys.stderr)
    total = len(audio_24k) / 24000
    for index, (raw_start, raw_end) in enumerate(groups):
        padding_budget = max(0.0, 10.0 - (raw_end - raw_start))
        left_padding = min(0.08, padding_budget / 2)
        start = max(0.0, raw_start - left_padding)
        right_padding = min(0.12, max(0.0, 10.0 - (raw_end - start)))
        end = min(total, raw_end + right_padding)
        clip = audio_24k[int(start * 24000) : int(end * 24000)]
        clip_name = f"clip_{index:04d}.wav"
        sf.write(wav_dir / clip_name, clip, 24000, subtype="PCM_16")
        saved = reusable.get(clip_name[:-4])
        transcript = (
            {key: saved.get(key) for key in ("text", "language", "avg_logprob", "max_no_speech_probability", "uncertain", "transcription_status")}
            if saved is not None
            else _transcribe(model, clip, args.beam_size)
            if model is not None
            else {"text": "", "language": None, "avg_logprob": None, "max_no_speech_probability": None,
                  "uncertain": True, "transcription_status": "not_transcribed"}
        )
        row = {
            "clip_id": clip_name[:-4],
            "audio_file": f"wavs/{clip_name}",
            **transcript,
            "source_file": SOURCE.name,
            "source_start_seconds": round(start, 3),
            "source_end_seconds": round(end, 3),
            "duration_seconds": round(len(clip) / 24000, 3),
            "sample_rate_hz": 24000,
            "split": "train",  # replaced by deterministic source-time blocks below
        }
        rows.append(row)
        if model is not None and (index % 5 == 4 or index + 1 == len(groups)):
            # OneDrive can deny replace() while it indexes a just-written file.
            # Checkpoints are helpful, but must not abort dataset preparation.
            try:
                partial_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            except OSError as exc:
                print(f"Could not save ASR resume checkpoint ({type(exc).__name__}); continuing.", file=sys.stderr)
        print(f"[{index + 1}/{len(groups)}] {clip_name}: {row['duration_seconds']:.1f}s; {transcript['transcription_status']}", flush=True)

    # Neighboring clips stay together by assigning contiguous 20-second source blocks.
    block_ids = [int(float(row["source_start_seconds"]) // 20) for row in rows]
    unique_blocks = sorted(set(block_ids))
    split_by_block: dict[int, str] = {}
    n_blocks = max(1, len(unique_blocks))
    for i, block in enumerate(unique_blocks):
        fraction = i / n_blocks
        split_by_block[block] = "train" if fraction < 0.8 else ("validation" if fraction < 0.9 else "test")
    for row, block in zip(rows, block_ids):
        row["split"] = split_by_block[block]

    metadata = destination / "metadata.csv"
    fields = list(rows[0].keys())
    with metadata.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="|")
        writer.writeheader()
        writer.writerows(rows)
    f5_csv = destination / "f5_metadata.csv"
    f5_rows = [row for row in rows if row["text"] and row["language"] == "en"]
    with f5_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="|")
        writer.writerow(["audio_file", "text"])
        for row in f5_rows:
            writer.writerow([row["audio_file"], row["text"]])

    durations = [r["duration_seconds"] for r in rows]
    report = {
        "source_file": SOURCE.name,
        "source_audio_duration_seconds": round(float(sf.info(standardized).duration), 3),
        "source_audio_declared_duration_seconds": round(declared_audio_duration, 3) if declared_audio_duration else None,
        "source_audio_duration_discrepancy_seconds": round(declared_audio_duration - float(sf.info(standardized).duration), 3) if declared_audio_duration else None,
        "source_file_bytes": SOURCE.stat().st_size,
        "output_audio": "standardized_long_24k.wav",
        "output_sample_rate_hz": 24000,
        "output_channels": 1,
        "vad_engine": vad_engine,
        "transcription_model_requested": args.model_id,
        "transcription_model_loaded": not args.skip_asr,
        "transcription_cpu_threads": args.cpu_threads if not args.skip_asr else None,
        "transcription_beam_size": args.beam_size if not args.skip_asr else None,
        "transcription_language_policy": "automatic per clip",
        "language_counts": {language: sum(r["language"] == language for r in rows) for language in sorted({r["language"] for r in rows if r["language"]})},
        "clips": len(rows),
        "total_clip_seconds": round(float(sum(durations)), 3),
        "duration_min_seconds": min(durations),
        "duration_max_seconds": max(durations),
        "clips_outside_2_5_to_10_seconds": sum(not 2.5 <= d <= 10 for d in durations),
        "transcripts_needing_review": len(rows),
        "transcripts_flagged_uncertain": sum(bool(r["uncertain"]) for r in rows),
        "english_transcripts_eligible_for_arrow": len(f5_rows),
        "arrow_dataset_created": False,
        "arrow_skip_reason": None,
        "split_counts": {name: sum(r["split"] == name for r in rows) for name in ("train", "validation", "test")},
        "notes": [
            "Machine-generated transcripts remain unreviewed; review all text before training." if not args.skip_asr else "Transcripts were not generated in this run; every clip requires transcription or human review.",
            "Source intervals refer to the decoded 24 kHz audio. Compare the declared audio duration and decoded duration fields for container discrepancies.",
            "No evaluation split contains clips from the same 20-second source-time block as another split.",
        ],
    }
    discrepancy = report["source_audio_duration_discrepancy_seconds"]
    if discrepancy is not None and abs(discrepancy) > 0.5:
        report["notes"].insert(
            0,
            f"Source audio duration differs from its declared stream duration by {discrepancy:.3f} seconds; inspect the original media before assuming all source content was decoded.",
        )
    (destination / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (destination / "transcripts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.without_arrow:
        report["arrow_skip_reason"] = "disabled_by_user_flag"
    elif not f5_rows:
        report["arrow_skip_reason"] = "no_supported_english_transcripts"
    else:
        if not F5_ROOT.is_dir():
            raise RuntimeError(f"F5-TTS source checkout not found: {F5_ROOT}")
        dataset_name = "voice_studio_en_pinyin"
        arrow_dir = F5_ROOT / "data" / dataset_name
        if arrow_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing F5 Arrow data: {arrow_dir}")
        absolute_csv = destination / "f5_metadata_absolute.csv"
        with absolute_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="|")
            writer.writerow(["audio_file", "text"])
            for row in f5_rows:
                writer.writerow([str((destination / row["audio_file"]).resolve()), row["text"]])
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "42"
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(F5_ROOT / "src"), env.get("PYTHONPATH")]))
        prepare_script = F5_ROOT / "src" / "f5_tts" / "train" / "datasets" / "prepare_csv_wavs.py"
        subprocess.run(
            [sys.executable, str(prepare_script), str(absolute_csv), str(arrow_dir), "--workers", "4"],
            cwd=F5_ROOT,
            env=env,
            check=True,
        )
        absolute_csv.unlink(missing_ok=True)
        (destination / "f5_dataset_path.txt").write_text(f"F5-TTS/data/{dataset_name}\n", encoding="utf-8")
        report["arrow_dataset_created"] = True

    (destination / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (destination / "transcripts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    partial_path.unlink(missing_ok=True)
    partial_path.with_suffix(".json.tmp").unlink(missing_ok=True)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
