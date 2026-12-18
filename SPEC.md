# Avette MLX Pack Specification (`avette-mlx-pack/1`)

This document specifies the on-disk format Avette expects when loading a local MLX speech pack folder on Apple Silicon.

## 1. Folder layout

A valid pack folder contains:

| File | Required | Purpose |
|---|---|---|
| `model.safetensors` | Yes (or chunked `layout.json`) | 16 KiB-aligned safetensors archive with `__metadata__.format == "avette-mlx-pack/1"`. |
| `vocab.json` | Yes | JSON object mapping Qwen2/Qwen3 byte-level BPE tokens to integer token IDs. |
| `merges.txt` | Optional | Byte-level BPE merge rules. If omitted, Avette uses its bundled Qwen2 merge table. |
| `pack.json` | Optional | Pack metadata (`avette-pack-meta/1`) declaring `display_name` and `supported_languages`. |
| `config.json` | Optional | Source Hugging Face `config.json` (Avette reads `support_languages` if `pack.json` does not declare languages). |
| `SHA256SUMS` | Optional | Standard `sha256sum` manifest for integrity verification. |

## 2. `model.safetensors` binary layout

Avette memory-maps `model.safetensors` directly into Metal GPU buffers on Apple Silicon (`AlignedSafetensors`). Every tensor's start offset in the file must therefore be a multiple of the Apple Silicon VM page size (**16,384 bytes / 16 KiB**):

1. Bytes `0..8`: little-endian `uint64` header length `H`.
2. Bytes `8..(8 + H)`: UTF-8 JSON header padded with trailing ASCII space (`0x20`) bytes so that `8 + H` is a multiple of `16384`.
3. Each tensor's `data_offsets = [start, end]` (relative to `8 + H`) must satisfy `start % 16384 == 0`. Padding between `end` and the next tensor's `start` is zero-filled (`0x00`).
4. Tensor keys are written in canonical sorted order (`decoder.*`, `encoder.*`, optional `draft.*`).

### `__metadata__` header keys

Required:

- `format`: `"avette-mlx-pack/1"`

Recommended (written by `convert_hf_qwen3_asr.py`):

- `model_architecture`: `"qwen3-asr-1.7b"` (decoder hidden `2048`, encoder dim `1024`) or `"qwen3-asr-0.6b"` (decoder hidden `1024`, encoder dim `896`)
- `decoder_quant`: quantization spec string (`"8"`, `"8g32"`, `"6"`, `"6g32"`, `"4g32"`, `"4"`, or `"none"`)
- `encoder_quant`: quantization spec string
- `display_name`: human-readable pack label
- `supported_languages`: JSON-encoded string array of exact prompt language names (e.g. `["Norwegian","Norwegian Nynorsk","English"]`)
- `source`: source checkpoint identifier

## 3. Weight mapping from Hugging Face Qwen3-ASR

Prefix remapping:

| Hugging Face prefix | Avette pack prefix |
|---|---|
| `thinker.model.*` | `decoder.*` |
| `thinker.audio_tower.*` | `encoder.*` |
| `thinker.lm_head.weight` | *(omitted — tied to `decoder.embed_tokens.weight`)* |

### Convolution layout

PyTorch stores 2D convolution weights in `[out_channels, in_channels, kH, kW]` order; MLX expects `[out_channels, kH, kW, in_channels]`.

For `encoder.conv2d1.weight`, `encoder.conv2d2.weight`, and `encoder.conv2d3.weight`, transpose axes `(0, 2, 3, 1)` before writing in `BF16`.

### Encoder sinusoidal positional embedding

Hugging Face Qwen3-ASR checkpoints compute the audio encoder's Whisper-style sinusoidal positional table at runtime rather than serializing it, while Avette's strict `MLXPack` loader requires every module parameter to be present in `model.safetensors`.

Synthesize `encoder.positionalEmbedding.embedding` (`F32`, shape `[113, d_model]`, where `113 = maxPostCNN (13) + 100` and `d_model` is `1024` for 1.7B or `896` for 0.6B):

```text
half = d_model / 2
inv[i] = exp(-(ln(10000.0) / (half - 1)) * i)   for i in 0..half
embedding[pos] = [sin(pos * inv[0..half]), cos(pos * inv[0..half])]   for pos in 0..113
```

## 4. Affine quantization (`MLX.quantized`)

Quantized 2D linear and embedding weights (`[out, in]`) are stored as three sibling tensors replacing `<name>.weight`:

- `<name>.weight`: `U32`, shape `[out, in * bits / 32]` — little-endian bit-packed unsigned `bits`-bit integers (`bits ∈ {4, 6, 8}`, `group_size ∈ {32, 64}`)
- `<name>.scales`: `BF16`, shape `[out, in / group_size]`
- `<name>.biases`: `BF16`, shape `[out, in / group_size]`

Each group of `group_size` weights along the input dimension is edge-aligned quantized in `float32`:

```text
w_min = min(group)
w_max = max(group)
max_q = (1 << bits) - 1
scale = (w_max - w_min) / max_q          (or 1.0 if span == 0)
scale_bf16 = round_bf16(scale)
bias_bf16  = round_bf16(w_min)
q = clamp(round_nearest_even((group - bias_bf16) / scale_bf16), 0, max_q)
```

Dequantization in MLX is `w_hat = q * scale + bias`.

### Which tensors are quantized

When `--decoder-quant` is not `none`:
- `decoder.embed_tokens.weight`
- `decoder.layers.*.self_attn.{q,k,v,o}_proj.weight`
- `decoder.layers.*.mlp.{gate,up,down}_proj.weight`

When `--encoder-quant` is not `none`:
- `encoder.{conv_out,proj1,proj2}.weight`
- `encoder.layers.*.self_attn.{q,k,v,out}_proj.weight`
- `encoder.layers.*.fc{1,2}.weight`

Norms, biases, and `encoder.conv2d*.weight` always remain `BF16` (1D/conv tensors are never quantized). Any 2D weight whose input dimension is not divisible by `group_size` also remains `BF16`.

## 5. `pack.json` (`avette-pack-meta/1`)

```json
{
  "format": "avette-pack-meta/1",
  "pack_format": "avette-mlx-pack/1",
  "display_name": "Nordlyd 1.7B",
  "model_architecture": "qwen3-asr-1.7b",
  "decoder_quant": "8",
  "encoder_quant": "8",
  "supported_languages": [
    "Norwegian",
    "Norwegian Nynorsk",
    "English"
  ]
}
```

### Supported languages precedence

Avette resolves a pack's supported languages in this order:

1. `pack.json` (or `pack-manifest.json`): `supported_languages` or `support_languages`
2. `config.json`: `support_languages`
3. `model.safetensors` `__metadata__["supported_languages"]`

Each entry is the exact language name that appears after `language ` in the Qwen3-ASR assistant header (for example, `"Norwegian"`, `"Norwegian Nynorsk"`, `"Northern Sami"`, `"Lule Sami"`, `"Southern Sami"`, `"English"`). Avette dynamically BPE-tokenizes `" " + name` using the pack's own `vocab.json` + `merges.txt`, so multi-word and multi-token language names work automatically.

### Optional preserve-language system token (`<notranslate>`)

Some fine-tuned checkpoints (such as NbAiLab's Nordlyd) treat `language <X><asr_text>` as a forced output/translation target and require a custom system-turn token (e.g. `<notranslate>`, token ID `151684`) to keep spoken languages untranslated during multi-language dictation.

A pack may opt in via `pack.json` (or `model.safetensors` `__metadata__`):

```json
{
  "preserve_language_token": "<notranslate>",
  "preserve_language_token_id": 151684,
  "preserve_language_default_target": "Norwegian"
}
```

When present and the user has multiple languages (or Automatic) selected, Avette prepends `<|im_start|>system\n<token_id><|im_end|>\n`, sets the assistant language header to the user's selected non-English language (falling back to `preserve_language_default_target`), and strips inline special language markers (e.g. `<lang_no>`, `<lang_en>`) while preserving clean word spacing. Ordinary packs that omit these fields are completely unaffected.

## 6. Validation rules on load

When a user selects a folder via **Avette Settings → Pack and mods → Load a pack folder**, Avette verifies:

1. The path exists and is a directory.
2. `model.safetensors` (or a complete chunked `layout.json` with all chunks) is present.
3. The safetensors header parses, declares `format == "avette-mlx-pack/1"`, and matches a supported Qwen3-ASR architecture (`1.7B` or `0.6B`).
4. `vocab.json` exists and parses as valid JSON.
5. `merges.txt` is present or Avette's bundled Qwen2 merge table is available.
