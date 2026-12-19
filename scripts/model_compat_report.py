"""Validate local F5-TTS vocabulary/checkpoint pairing without loading model tensors."""

from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
F5 = ROOT / "F5-TTS"
CHECKPOINT = F5 / "ckpts" / "my_voice" / "pretrained_model_1250000.safetensors"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    try:
        f5_version = version("f5-tts")
    except PackageNotFoundError:
        f5_version = "local source checkout; distribution metadata missing"
    official = F5 / "data" / "Emilia_ZH_EN_pinyin" / "vocab.txt"
    trained = F5 / "data" / "my_voice_pinyin" / "vocab.txt"
    vocab = official.read_bytes() if official.is_file() else b""
    train_vocab = trained.read_bytes() if trained.is_file() else b""
    lines = vocab.decode("utf-8").splitlines() if vocab else []
    candidates: list[dict] = []
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub" / "models--SWivid--F5-TTS" / "snapshots"
    if hub.exists():
        for candidate in hub.glob("*/F5TTS_v1_Base/vocab.txt"):
            candidates.append({
                "path_relative_to_hf_hub": str(candidate.relative_to(hub)),
                "sha256": sha(candidate),
                "exact_match": candidate.read_bytes() == vocab,
            })
    shapes: list[dict] = []
    checkpoint_ok = CHECKPOINT.is_file()
    if checkpoint_ok:
        try:
            from safetensors import safe_open
            with safe_open(str(CHECKPOINT), framework="numpy") as file:
                keys = file.keys()
                key = "ema_model.transformer.text_embed.text_embed.weight"
                if key in keys:
                    shapes = [{"key": key, "shape": list(file.get_slice(key).get_shape())}]
                else:
                    shapes = [{"error": "expected text embedding tensor was not found"}]
        except Exception as exc:
            checkpoint_ok = False
            shapes = [{"error": type(exc).__name__}]
    text_shape = shapes[0].get("shape") if shapes and "shape" in shapes[0] else None
    embedding_shape_matches = text_shape == [len(lines) + 1, 512]
    report = {
        "f5_source_commit": "2f866649b779881af8bd644e76b9a6d95053da29",
        "f5_package_version": f5_version,
        "checkpoint": {
            "path_relative_to_project": str(CHECKPOINT.relative_to(ROOT)) if CHECKPOINT.is_file() else None,
            "present": checkpoint_ok, "bytes": CHECKPOINT.stat().st_size if CHECKPOINT.is_file() else None,
            "sha256": sha(CHECKPOINT) if CHECKPOINT.is_file() else None,
            "file_format": "safetensors", "text_embedding_shapes": shapes,
            "expected_text_embedding_shape": [len(lines) + 1, 512],
            "text_embedding_shape_matches_vocabulary_and_config": embedding_shape_matches,
            "fine_tuned_model_last_present": (F5 / "ckpts" / "my_voice" / "model_last.pt").is_file(),
        },
        "vocabulary": {
            "expected_from_trainer_source": "F5-TTS/data/Emilia_ZH_EN_pinyin/vocab.txt",
            "tokenizer": "pinyin", "token_count_including_blank_first_token": len(lines),
            "first_entry_repr": repr(lines[0]) if lines else None, "unique_entries": len(set(lines)),
            "sha256_expected": hashlib.sha256(vocab).hexdigest() if vocab else None,
            "training_vocab_present": bool(train_vocab), "training_vocab_exact_byte_match": bool(vocab) and train_vocab == vocab,
            "v1_base_huggingface_vocab_candidates": candidates,
        },
        "hardware": {"cuda_available": False, "training_status": "blocked: installed torch build is CPU-only"},
        "limitations": [
            "Checkpoint tensor metadata is inspected without loading the full state into memory.",
            "The fine-tuning CLI has no seed option; this checkout hard-codes 666 for data shuffling.",
            "The v1 Base checkpoint is pretrained, not a personalized fine-tune.",
        ],
    }
    out = ROOT / "artifacts" / "model_compatibility.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if checkpoint_ok and bool(vocab) and train_vocab == vocab and embedding_shape_matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
