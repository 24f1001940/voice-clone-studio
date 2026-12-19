from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

from ..config import F5_ROOT


class F5Engine:
    """Lazy F5-TTS v1 Base adapter; never downloads model weights implicitly."""

    def __init__(self) -> None:
        self._engine = None
        self._lock = threading.Lock()
        self._device: str | None = None

    @property
    def device_status(self) -> str:
        return self._device or "not_loaded"

    @property
    def cuda_status(self) -> bool | None:
        if self._device is None:
            return None
        return self._device == "cuda"

    @property
    def checkpoint(self) -> Path:
        custom = F5_ROOT / "ckpts" / "my_voice" / "model_last.pt"
        return custom if custom.is_file() else F5_ROOT / "ckpts" / "my_voice" / "pretrained_model_1250000.safetensors"

    @property
    def trained_checkpoint_available(self) -> bool:
        return (F5_ROOT / "ckpts" / "my_voice" / "model_last.pt").is_file()

    @property
    def available(self) -> bool:
        return self.checkpoint.is_file() and (F5_ROOT / "src" / "f5_tts" / "api.py").is_file()

    def _load(self):
        if not self.available:
            raise RuntimeError("F5-TTS source or local base checkpoint is missing; no implicit download was attempted")
        with self._lock:
            if self._engine is None:
                os.environ.setdefault("PYTHONHASHSEED", "42")
                source = str(F5_ROOT / "src")
                if source not in sys.path:
                    sys.path.insert(0, source)
                import torch
                from f5_tts.api import F5TTS

                vocab = F5_ROOT / "data" / "Emilia_ZH_EN_pinyin" / "vocab.txt"
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self._engine = F5TTS(
                    model="F5TTS_v1_Base",
                    ckpt_file=str(self.checkpoint),
                    vocab_file=str(vocab),
                    device=device,
                )
                self._device = device
        return self._engine

    def synthesize(self, *, reference_audio: Path, reference_text: str, text: str, output: Path,
                   speed: float = 1.0, seed: int = 42) -> dict:
        import torch

        engine = self._load()
        with torch.inference_mode():
            engine.infer(
                ref_file=str(reference_audio), ref_text=reference_text, gen_text=text,
                file_wave=str(output), nfe_step=16, speed=speed, remove_silence=True, seed=seed,
            )
        if not output.is_file() or output.stat().st_size < 44:
            raise RuntimeError("F5-TTS returned without a valid WAV output")
        return {
            "engine": "F5-TTS v1 Base",
            "checkpoint": "fine_tuned" if self.trained_checkpoint_available else "pretrained_base",
            "seed": seed,
            "sample_rate_hz": 24000,
        }


f5_engine = F5Engine()
