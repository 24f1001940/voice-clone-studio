"""Preflight and launch F5-TTS fine-tuning without modifying its source checkout."""

import os
os.environ["PYTHONHASHSEED"] = "42"  # Must be set before this script starts for interpreter hash randomization.
os.environ.setdefault("WANDB_MODE", "disabled")

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
F5 = ROOT / "F5-TTS"
CHECKPOINT = F5 / "ckpts" / "my_voice" / "pretrained_model_1250000.safetensors"
OUTPUT = F5 / "ckpts" / "my_voice"


def find_dataset() -> tuple[str, Path]:
    candidates = ("voice_studio_en_pinyin", "my_voice_pinyin")
    for name in candidates:
        dataset = F5 / "data" / name
        if (dataset / "raw.arrow").is_file() and (dataset / "vocab.txt").is_file():
            return name.removesuffix("_pinyin"), dataset
    raise SystemExit(
        "No complete Arrow dataset was found. Run `python 1_prepare_dataset.py` "
        "and review all transcripts before training."
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print the exact launch command")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow extremely slow CPU fine-tuning")
    parser.add_argument("--epochs", type=int, default=25, help="Number of fine-tuning epochs")
    args = parser.parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")
    dataset_name, dataset = find_dataset()
    expected_vocab = F5 / "data" / "Emilia_ZH_EN_pinyin" / "vocab.txt"
    if not expected_vocab.is_file() or (dataset / "vocab.txt").read_bytes() != expected_vocab.read_bytes():
        raise SystemExit("Dataset vocabulary does not exactly match the F5-TTS pinyin tokenizer vocabulary")
    if not CHECKPOINT.is_file():
        raise SystemExit("Pretrained F5-TTS v1 Base checkpoint is missing")
    trainer = F5 / "src" / "f5_tts" / "model" / "trainer.py"
    if "def train(self, train_dataset: Dataset, num_workers=0" not in trainer.read_text(encoding="utf-8"):
        raise SystemExit("The inspected trainer does not use the Windows-safe num_workers=0 configuration")
    sys.path.insert(0, str(F5 / "src"))
    import torch
    if not torch.cuda.is_available() and not args.dry_run and not args.allow_cpu:
        raise SystemExit(
            "Fine-tuning blocked: this environment has a CPU-only PyTorch build. "
            "Use a CUDA environment, or explicitly pass --allow-cpu."
        )
    accelerate = shutil.which("accelerate") or str(Path(sys.executable).parent / ("accelerate.exe" if os.name == "nt" else "accelerate"))
    if not Path(accelerate).is_file():
        raise SystemExit("accelerate CLI is unavailable in this Python environment")
    cli = F5 / "src" / "f5_tts" / "train" / "finetune_cli.py"
    # The checked-out CLI supports --last_per_updates and treats frame batch sizes as mel-frame budgets.
    command = [
        accelerate, "launch", "--num_processes=1", "--num_machines=1", "--mixed_precision=fp16", "--dynamo_backend=no",
        str(cli), "--exp_name", "F5TTS_v1_Base", "--dataset_name", dataset_name, "--learning_rate", "1e-5",
        "--batch_size_per_gpu", "1600", "--batch_size_type", "frame", "--max_samples", "16",
        "--grad_accumulation_steps", "2", "--max_grad_norm", "1.0", "--epochs", str(args.epochs),
        "--num_warmup_updates", "50", "--save_per_updates", "2000", "--last_per_updates", "250",
        "--finetune", "--pretrain", str(CHECKPOINT), "--tokenizer", "pinyin",
    ]
    if args.dry_run:
        print("Dry run only; no training was started.")
        print(f"Dataset: {dataset}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        print("Validated launch command:")
        print(subprocess.list2cmdline(command))
        return 0
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "42"
    env["WANDB_MODE"] = "disabled"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(F5 / "src"), env.get("PYTHONPATH")]))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Partial checkpoints are deliberately retained if a later run fails.
    subprocess.run(command, cwd=F5, env=env, check=True)
    print(f"Training finished. Inspect the checkpoint under {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
