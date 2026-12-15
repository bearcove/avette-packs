# avette-packs

Tools and format specification for building custom **Avette** MLX speech packs (`avette-mlx-pack/1`) from Hugging Face **Qwen3-ASR** (`1.7B` or `0.6B`) checkpoints.

Avette runs quantized Qwen3-ASR speech models locally on Apple Silicon. With this repository, you can convert any compatible Qwen3-ASR fine-tune — such as the National Library of Norway's **Nordlyd** (Norwegian Bokmål & Nynorsk) or community/minority-language models (e.g. Northern, Lule, or Southern Sámi) — into a local Avette pack folder and load it straight into Avette.

## Hosted community packs (no conversion needed)

Ready-to-use packs hosted on Avette's CDN (`models.avette.eu`) can be installed directly inside **Avette 1.0.10+**:

- **Nordlyd 1.7B (Norwegian)** — converted from [NbAiLab/nordlyd-asr-qwen1.7b-dec26preview](https://huggingface.co/NbAiLab/nordlyd-asr-qwen1.7b-dec26preview) (National Library of Norway / Nasjonalbiblioteket, Apache-2.0; upstream `LICENSE` and `NOTICE` bundled). Supports **Norwegian (Bokmål)**, **Norwegian (Nynorsk)**, and **English**.
  1. Open **Avette Settings → Pack and mods**.
  2. Click **Change** next to the active pack and pick **Nordlyd 1.7B (Norwegian)**.
  3. Open **Avette Settings → Languages** and add **Norsk (bokmål)** and/or **Norsk (nynorsk)**.

![Selecting Nordlyd 1.7B (Norwegian) in Avette Settings](./docs/images/choose-nordlyd.png)

## Quickstart: converting your own Hugging Face checkpoint

`convert_hf_qwen3_asr.py` is a standalone, pure-NumPy converter with PEP 723 metadata — no PyTorch or MLX runtime is required (tested on macOS `arm64`, Linux `x86_64`, and Linux `aarch64`).

### Run directly with `uv`

```bash
uv run https://raw.githubusercontent.com/bearcove/avette-packs/main/convert_hf_qwen3_asr.py \
  NbAiLab/nordlyd-asr-qwen1.7b-dec26preview \
  --out ~/AvettePacks/nordlyd-1.7b-q8 \
  --display-name "Nordlyd 1.7B" \
  --languages "Norwegian,Norwegian Nynorsk,English"
```

### Or clone and run locally

```bash
git clone https://github.com/bearcove/avette-packs.git
cd avette-packs

uv run ./convert_hf_qwen3_asr.py \
  NbAiLab/nordlyd-asr-qwen1.7b-dec26preview \
  --out ~/AvettePacks/nordlyd-1.7b-q8 \
  --display-name "Nordlyd 1.7B" \
  --languages "Norwegian,Norwegian Nynorsk,English"
```

You can also pass a local directory instead of a Hugging Face repo ID:

```bash
uv run ./convert_hf_qwen3_asr.py \
  ./my-local-qwen3-asr-checkpoint \
  --out ~/AvettePacks/my-pack \
  --decoder-quant 4g32 --encoder-quant 8 \
  --display-name "My Language 1.7B" \
  --languages "Northern Sami,Norwegian,English"
```

## Loading a local pack folder in Avette

1. Open **Avette Settings → Pack and mods**.
2. Click **Choose…** next to **Load a pack folder** and select your converted folder.
3. Avette validates the pack header, architecture, and tokenizer, then switches to it live without restarting.
4. Open **Avette Settings → Languages** to search for and select the languages your pack supports (e.g. `bokmål`, `nynorsk`, `sámi`, or any custom language name declared in `pack.json` / `config.json`).
5. Click **Use default** on the **Load a pack folder** row at any time to switch back to Avette's built-in pack.

![Load a pack folder in Avette Settings](./docs/images/load-pack-folder.png)

> **Note:** Built-in CDN pack switching (`Change → Nordlyd 1.7B (Norwegian)`), custom pack folder loading, and pack-declared / multi-word languages (such as `"Norwegian"` and `"Norwegian Nynorsk"`) require **Avette 1.0.10** or later (**Avette Settings → Updates → Check for Updates…**).

## Converter options

| Flag | Default | Description |
|---|---|---|
| `source` | *(required)* | Local directory path or Hugging Face repo ID (`org/model`). |
| `--out` | *(required)* | Output pack directory. |
| `--decoder-quant` | `8` | Decoder affine quantization: `8` (8-bit g64), `8g32`, `6`, `6g32`, `4g32`, `4`, or `none` (BF16). |
| `--encoder-quant` | `8` | Audio encoder affine quantization (same options as above). |
| `--languages` | from `config.json` | Comma-separated or JSON array of exact prompt language names (what follows `language ` in the Qwen3-ASR prompt). |
| `--display-name` | derived | Friendly name displayed in Avette's Pack row. |
| `--revision` | default branch | Hugging Face branch, tag, or commit hash. |
| `--no-verify` | verify on | Skip post-write verification of alignment and metadata. |

## Pack folder structure & language metadata

A converted pack folder contains:

- `model.safetensors` — 16 KiB-aligned safetensors (`format: "avette-mlx-pack/1"`), canonical key order, MLX conv2d layout, affine-quantized linear/embedding weights.
- `vocab.json` — Qwen2/Qwen3 byte-level BPE vocabulary.
- `merges.txt` *(optional)* — BPE merge table (Avette falls back to its bundled Qwen2 merge table if omitted).
- `pack.json` *(optional)* — friendly `display_name` and `supported_languages`.
- `config.json` *(optional)* — copied from the source checkpoint when present.
- `SHA256SUMS` — SHA-256 checksums for every file in the folder.

Avette discovers a pack's supported languages in this order:

1. `pack.json` (or `pack-manifest.json`): `supported_languages` / `support_languages`
2. `config.json`: `support_languages`
3. `model.safetensors` `__metadata__["supported_languages"]`

Any language name declared by a pack — including multi-word names like `"Norwegian Nynorsk"`, `"Northern Sami"`, `"Lule Sami"`, or `"Southern Sami"` — is tokenized dynamically with the pack's own vocabulary and offered in **Avette Settings → Languages**.

See [SPEC.md](./SPEC.md) for the complete binary, quantization, and metadata specification.

## Running tests

```bash
uv run --with numpy python3 -m unittest discover -s . -p "test_*.py" -v
```

## Contributing

Issues and pull requests are welcome — especially compatibility fixes for new Qwen3-ASR fine-tunes, quantization helpers, or language metadata improvements.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](./LICENSE-APACHE))
- MIT license ([LICENSE-MIT](./LICENSE-MIT))

at your option.
