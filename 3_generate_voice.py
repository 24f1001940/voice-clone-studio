"""Generate a real F5-TTS sample from the authorized local reference recording."""

import os
os.environ["PYTHONHASHSEED"] = "42"

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
F5 = ROOT / "F5-TTS"
DEFAULT_REFERENCE = ROOT / "artifacts" / "dataset" / "reference_voice_24k.wav"
if not DEFAULT_REFERENCE.is_file():
    DEFAULT_REFERENCE = ROOT / "my_ref_voice_backup.wav"
BASE_CHECKPOINT = F5 / "ckpts" / "my_voice" / "pretrained_model_1250000.safetensors"
CUSTOM_CHECKPOINT = F5 / "ckpts" / "my_voice" / "model_last.pt"
VOCAB = F5 / "data" / "Emilia_ZH_EN_pinyin" / "vocab.txt"
OUTPUT = ROOT / "artifacts" / "generated" / "f5_v1_base_sample.wav"
GEN_TEXT = "This is a locally generated sample from my voice studio. I am checking the pronunciation and pacing before using it in a story."


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate an F5-TTS sample using an exact reference transcript.")
    parser.add_argument("--reference-audio", type=Path, default=DEFAULT_REFERENCE, help="Authorized reference WAV")
    parser.add_argument("--reference-text", required=True, help="Exact words spoken in the reference recording")
    parser.add_argument("--text", default=GEN_TEXT, help="Text to synthesize")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    import torch

    if not args.reference_audio.is_file() or not VOCAB.is_file():
        raise SystemExit("The reference WAV or compatible F5-TTS vocabulary is missing")
    checkpoint = CUSTOM_CHECKPOINT if CUSTOM_CHECKPOINT.is_file() else BASE_CHECKPOINT
    if not checkpoint.is_file():
        raise SystemExit("No local F5-TTS checkpoint is available; no download was attempted")
    sys.path.insert(0, str(F5 / "src"))
    from f5_tts.api import F5TTS

    engine = F5TTS(
        model="F5TTS_v1_Base", ckpt_file=str(checkpoint), vocab_file=str(VOCAB),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        engine.infer(
            ref_file=str(args.reference_audio), ref_text=args.reference_text, gen_text=args.text,
            file_wave=str(args.output), nfe_step=16, speed=1.0, remove_silence=True, seed=42,
        )
    if not args.output.is_file() or args.output.stat().st_size <= 44:
        raise SystemExit("F5-TTS did not produce a valid WAV")
    print(f"Generated sample: {args.output}")
    print(f"Checkpoint used: {checkpoint}")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
