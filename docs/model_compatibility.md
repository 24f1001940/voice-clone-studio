# F5-TTS compatibility report

This report reflects the local checkout and cached files inspected on 2026-10-18.

- Source checkout: F5-TTS `2f866649b779881af8bd644e76b9a6d95053`; the local source and installed distribution report version `1.1.22`.
- Local checkpoint: `F5-TTS/ckpts/my_voice/pretrained_model_1250000.safetensors`, 1,348,435,761 bytes, SHA-256 `670900fd14e6c458b95da6e9ed317cdb20dbaf7a1c02ac06a05475a9d32b6a38`.
- This is the pretrained v1 Base checkpoint. No `model_last.pt` fine-tuned checkpoint is present.
- The trainer source resolves its pinyin vocabulary from `F5-TTS/data/Emilia_ZH_EN_pinyin/vocab.txt`. The file has 2,545 unique ordered entries, starts with a space at index 0, and its SHA-256 is `2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c`.
- The cached official `F5TTS_v1_Base/vocab.txt`, the trainer vocabulary, and the pre-existing `my_voice_pinyin/vocab.txt` are byte-identical.
- The checkpoint tensor `ema_model.transformer.text_embed.text_embed.weight` has shape `[2546, 512]`. The local DiT implementation builds the table with `text_num_embeds + 1` rows (the additional row is the filler token), so this matches 2,545 vocabulary entries and the configured 512-wide text embedding.
- `F5TTS.infer` in this checkout accepts `seed`; the current adapter passes `seed=42`. The fine-tuning CLI accepts `--last_per_updates`, but hard-codes data shuffle seed `666` and has no seed argument.
- The trainer API in the current local checkout uses `num_workers=0`; the wrapper verifies that setting and does not patch vendor source.
- The local runtime is Python 3.14.6 and PyTorch 2.14.1+cpu; CUDA is unavailable. Fine-tuning is blocked by hardware.

The machine-readable measurements are in [`../artifacts/model_compatibility.json`](../artifacts/model_compatibility.json). The pretrained checkpoint and the official v1 Base model inherit CC BY-NC 4.0; keep weights outside redistributed ZIP files and do not use them commercially without separate rights. See the [official F5-TTS repository](https://github.com/SWivid/F5-TTS) and the [official v1 Base model files](https://huggingface.co/SWivid/F5-TTS/tree/main/F5TTS_v1_Base).
