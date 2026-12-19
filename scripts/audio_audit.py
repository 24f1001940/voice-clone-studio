"""Inspect provided recordings and emit reproducible technical measurements."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "audio_audit.json"
INPUTS = (ROOT / "my_ref_voice_backup.wav", ROOT / "Recording (3).m4a")


def probe(path: Path) -> dict:
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        raise RuntimeError("ffmpeg and ffprobe must be on PATH")
    info = json.loads(
        subprocess.run(
            [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    stream = next(s for s in info["streams"] if s.get("codec_type") == "audio")
    # Decode a consistent mono 16 kHz float stream for signal statistics.
    decoded = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", "16000",
         "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"],
        check=True,
        capture_output=True,
    ).stdout
    samples = np.frombuffer(decoded, dtype="<f4")
    if samples.size == 0:
        raise RuntimeError(f"No decodable audio samples in {path.name}")
    reconciled = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", "16000",
         "-af", "aresample=async=48000:first_pts=0", "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"],
        check=True,
        capture_output=True,
    ).stdout
    reconciled_samples = np.frombuffer(reconciled, dtype="<f4")
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    frame = 160  # 10 ms at 16 kHz
    usable = samples[: samples.size // frame * frame].reshape(-1, frame)
    frame_rms = np.sqrt(np.mean(np.square(usable, dtype=np.float64), axis=1)) if usable.size else np.array([])
    decoded_duration = float(samples.size / 16000)
    declared_duration = float(info["format"]["duration"])
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "codec": stream.get("codec_name"),
        "sample_rate_hz": int(stream["sample_rate"]),
        "channels": int(stream["channels"]),
        "duration_seconds": declared_duration,
        "decoded_audio_duration_seconds": round(decoded_duration, 3),
        "declared_minus_decoded_seconds": round(declared_duration - decoded_duration, 3),
        "timestamp_reconciled_audio_duration_seconds": round(float(reconciled_samples.size / 16000), 3),
        "decoded_analysis": "mono float32 at 16000 Hz",
        "decoded_samples": int(samples.size),
        "peak_amplitude": peak,
        "rms_amplitude": rms,
        "dc_offset": float(np.mean(samples, dtype=np.float64)),
        "samples_at_or_above_0_9999_percent": float(np.mean(np.abs(samples) >= 0.9999) * 100),
        "10ms_frames_below_minus_60_dbfs_percent": float(np.mean(frame_rms < 0.001) * 100) if frame_rms.size else None,
    }


def main() -> int:
    missing = [p.name for p in INPUTS if not p.is_file()]
    if missing:
        print(f"Missing recordings: {', '.join(missing)}", file=sys.stderr)
        return 2
    report = {"analysis_version": 1, "recordings": [probe(p) for p in INPUTS]}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
