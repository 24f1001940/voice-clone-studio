"""Transcribe the short reference WAV locally for a later F5-TTS sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from prepare_dataset import MODEL_ID, _transcriber


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "generated" / "reference_transcript.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Create an unreviewed local ASR transcript for an authorized voice sample.")
    parser.add_argument("--reference-audio", type=Path, default=ROOT / "my_ref_voice_backup.wav")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    source = args.reference_audio.resolve()
    if not source.is_file():
        raise SystemExit(f"Reference audio not found: {source}")
    audio, sample_rate = sf.read(source, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000).astype(np.float32, copy=False)
    model = _transcriber(MODEL_ID, cpu_threads=4)
    segments, info = model.transcribe(audio, beam_size=1, vad_filter=False)
    rows = list(segments)
    text = " ".join(segment.text.strip() for segment in rows).strip()
    logprobs = [float(segment.avg_logprob) for segment in rows if segment.avg_logprob is not None]
    no_speech = [float(segment.no_speech_prob) for segment in rows if segment.no_speech_prob is not None]
    uncertain = not text or (bool(logprobs) and min(logprobs) < -0.8) or (bool(no_speech) and max(no_speech) > 0.5)
    result = {
        "source_file": source.name,
        "language": info.language,
        "text": text,
        "avg_logprob": float(np.mean(logprobs)) if logprobs else None,
        "max_no_speech_probability": max(no_speech) if no_speech else None,
        "uncertain": bool(uncertain),
        "transcription_status": "needs_review" if uncertain else "asr_generated_unreviewed",
        "model": MODEL_ID,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
