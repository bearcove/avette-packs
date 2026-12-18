#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "huggingface_hub>=0.25",
# ]
# ///
"""Convert a Hugging Face Qwen3-ASR checkpoint into an Avette MLX pack (`avette-mlx-pack/1`).

Standalone, pure-NumPy converter with zero PyTorch/MLX runtime requirement and zero internal
dependencies. Produces 16 KiB-aligned `model.safetensors` (matching Apple Silicon VM page
alignment for zero-copy Metal mmap in `AlignedSafetensors.load`), copies `vocab.json` /
`merges.txt` / `config.json`, and writes pack metadata (`pack.json` + safetensors
`__metadata__["supported_languages"]`) so Avette automatically exposes the model's languages.

Examples:
    # Convert Nordlyd (Norwegian Bokmål + Nynorsk) directly from Hugging Face:
    uv run ./convert_hf_qwen3_asr.py \\
        NbAiLab/nordlyd-asr-qwen1.7b-dec26preview \\
        --out ~/AvettePacks/nordlyd-1.7b-q8 \\
        --display-name "Nordlyd 1.7B" \\
        --languages "Norwegian,Norwegian Nynorsk,English"

    # Convert a local Hugging Face checkpoint directory at 4-bit g32 decoder + 8-bit encoder:
    uv run ./convert_hf_qwen3_asr.py ./my-sami-qwen3-asr \\
        --out ./my-sami-pack \\
        --decoder-quant 4g32 --encoder-quant 8 \\
        --display-name "Divvun Northern Sámi" \\
        --languages "Northern Sami,Norwegian,English"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ALIGNMENT = 16384  # Apple Silicon VM page size required by MLX AlignedSafetensors.load
PACK_FORMAT = "avette-mlx-pack/1"
PACK_META_FORMAT = "avette-pack-meta/1"

DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
}

DECODER_QUANT_SUFFIXES = (
    "embed_tokens.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)

ENCODER_QUANT_EXACT = frozenset({"conv_out.weight", "proj1.weight", "proj2.weight"})
ENCODER_QUANT_SUFFIXES = (
    ".fc1.weight",
    ".fc2.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.out_proj.weight",
)


def parse_affine_quant(spec: str) -> tuple[int, int] | None:
    """Parse an Avette affine quantization spec: 'none', '8', '8g32', '6', '4g32', etc."""
    text = spec.strip().lower()
    if text == "none":
        return None
    parts = text.split("g")
    if len(parts) not in (1, 2) or not parts[0].isdigit():
        raise ValueError(f"Unsupported quant spec {spec!r} (expected e.g. '8', '4g32', '6', or 'none')")
    bits = int(parts[0])
    group = 64 if len(parts) == 1 else (int(parts[1]) if parts[1].isdigit() else -1)
    if bits not in (4, 6, 8) or group not in (32, 64, 128):
        raise ValueError(f"Unsupported affine quant {spec!r} (bits in {{4, 6, 8}}, group in {{32, 64, 128}})")
    return bits, group


def format_affine_quant(spec: tuple[int, int] | None) -> str:
    if spec is None:
        return "none"
    bits, group = spec
    return str(bits) if group == 64 else f"{bits}g{group}"


def bf16_round_f32(x: np.ndarray) -> np.ndarray:
    """Round float32 array to nearest-even BF16, returned as float32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).astype(np.uint32)
    return r.view(np.float32)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(bf16_round_f32(x)).view(np.uint32)
    return (u >> np.uint32(16)).astype("<u2")


def raw_to_f32(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    """Decode raw safetensors bytes (BF16/F16/F32) to float32 ndarray."""
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    raise ValueError(f"Cannot quantize tensor of dtype {dtype}")


def pack_codes_u32(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack integer codes [rows, cols] into MLX little-endian uint32 layout."""
    rows, cols = codes.shape
    if (cols * bits) % 32 != 0:
        raise ValueError(f"bits={bits} * cols={cols} must be divisible by 32")
    if bits == 8:
        return np.ascontiguousarray(codes, dtype=np.uint8).view("<u4")
    if bits == 4:
        c = np.ascontiguousarray(codes, dtype=np.uint8)
        return np.ascontiguousarray(c[:, ::2] | (c[:, 1::2] << np.uint8(4))).view("<u4")
    if bits == 6:
        c = codes.astype(np.uint32).reshape(rows, cols // 16, 16)
        w0 = (
            c[..., 0]
            | (c[..., 1] << 6)
            | (c[..., 2] << 12)
            | (c[..., 3] << 18)
            | (c[..., 4] << 24)
            | ((c[..., 5] & 0x3) << 30)
        )
        w1 = (
            (c[..., 5] >> 2)
            | (c[..., 6] << 4)
            | (c[..., 7] << 10)
            | (c[..., 8] << 16)
            | (c[..., 9] << 22)
            | ((c[..., 10] & 0xF) << 28)
        )
        w2 = (
            (c[..., 10] >> 4)
            | (c[..., 11] << 2)
            | (c[..., 12] << 8)
            | (c[..., 13] << 14)
            | (c[..., 14] << 20)
            | (c[..., 15] << 26)
        )
        return np.stack((w0, w1, w2), axis=-1).reshape(rows, (cols * 3) // 16).astype("<u4")
    raise ValueError(f"Unsupported affine bit width: {bits}")


def quantize_affine_mlx(w_f32: np.ndarray, *, bits: int, group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edge-aligned MLX affine quantization matching Avette Lynx byte-for-byte.

    Returns:
        packed_weight: uint32 [out, (in * bits) / 32]
        scales_bf16:   uint16 (BF16 bits) [out, in / group]
        biases_bf16:   uint16 (BF16 bits) [out, in / group]
    """
    if w_f32.ndim != 2:
        raise ValueError(f"Expected 2D matrix to quantize, got shape {w_f32.shape}")
    rows, cols = w_f32.shape
    if cols % group != 0:
        raise ValueError(f"Input dimension {cols} is not divisible by group size {group}")
    n_bins = np.float32((1 << bits) - 1)
    g = w_f32.reshape(rows, cols // group, group)
    w_max = g.max(axis=-1, keepdims=True)
    w_min = g.min(axis=-1, keepdims=True)
    eps = np.float32(1e-7)
    delta = (np.maximum(w_max - w_min, eps) / n_bins).astype(np.float32)
    mask = np.abs(w_min) > np.abs(w_max)
    scales = np.where(mask, delta, -delta).astype(np.float32)
    edge = np.where(mask, w_min, w_max).astype(np.float32)
    q0 = np.rint(edge / scales)
    scales = np.where(q0 != 0, edge / np.where(q0 != 0, q0, np.float32(1.0)), scales).astype(np.float32)
    biases = np.where(q0 == 0, np.float32(0.0), edge).astype(np.float32)
    codes = np.clip(np.rint((g - biases) / scales), 0, n_bins).astype(np.uint8).reshape(rows, cols)
    packed = pack_codes_u32(codes, bits)
    return packed, f32_to_bf16_bits(scales[..., 0]), f32_to_bf16_bits(biases[..., 0])


class SafetensorsReader:
    """Minimal safetensors reader supporting both contiguous HF shards and 16 KiB-aligned packs."""

    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"{path}: truncated safetensors header")
            header_len = struct.unpack("<Q", raw_len)[0]
            header_bytes = f.read(header_len)
            if len(header_bytes) != header_len:
                raise ValueError(f"{path}: truncated safetensors JSON")
        self.data_offset = 8 + header_len
        raw_header = json.loads(header_bytes.decode("utf-8"))
        self.metadata: dict[str, str] = raw_header.pop("__metadata__", {})
        self.tensors: dict[str, dict[str, Any]] = raw_header

    def read_raw(self, name: str) -> bytes:
        entry = self.tensors[name]
        start, end = entry["data_offsets"]
        with self.path.open("rb") as f:
            f.seek(self.data_offset + start)
            data = f.read(end - start)
        if len(data) != end - start:
            raise ValueError(f"{self.path}: truncated tensor {name}")
        return data


def _pad(n: int) -> int:
    return ((n + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT


def write_aligned_safetensors(
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str],
    out_path: Path,
) -> None:
    """Write a 16 KiB-aligned safetensors file in canonical sorted tensor-name order."""
    names = sorted(tensors.keys())
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(sorted(metadata.items()))
    offsets: list[tuple[int, int]] = []
    offset = 0
    for name in names:
        dtype, shape, payload = tensors[name]
        offset = _pad(offset)
        end = offset + len(payload)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        offsets.append((offset, end))
        offset = end

    json_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pad_len = _pad(8 + len(json_bytes)) - 8 - len(json_bytes)
    padded_json = json_bytes + (b" " * pad_len)

    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(padded_json)))
        f.write(padded_json)
        written = 0
        for name, (start, end) in zip(names, offsets):
            if start > written:
                f.write(b"\x00" * (start - written))
            _, _, payload = tensors[name]
            if len(payload) != end - start:
                raise AssertionError(f"{name}: payload length mismatch")
            f.write(payload)
            written = end


def is_decoder_quant_target(rel_key: str) -> bool:
    return rel_key == "embed_tokens.weight" or rel_key.endswith(DECODER_QUANT_SUFFIXES)


def is_encoder_quant_target(rel_key: str) -> bool:
    return rel_key in ENCODER_QUANT_EXACT or rel_key.endswith(ENCODER_QUANT_SUFFIXES)


def sinusoidal_position_embedding(max_len: int, d_model: int, max_timescale: float = 10000.0) -> np.ndarray:
    """Whisper-convention sinusoidal position table (`[sin..., cos...]`, F32) matching MLXQwen3."""
    half = d_model // 2
    log_inc = np.float32(np.log(np.float32(max_timescale)) / np.float32(half - 1))
    inv = np.exp(-log_inc * np.arange(half, dtype=np.float32)).astype(np.float32)
    angles = np.arange(max_len, dtype=np.float32)[:, None] * inv[None, :]
    return np.ascontiguousarray(np.concatenate([np.sin(angles), np.cos(angles)], axis=1), dtype=np.float32)


def detect_architecture(decoder_hidden: int, encoder_d_model: int, encoder_layers: int) -> str:
    if decoder_hidden == 2048:
        return "qwen3-asr-1.7b"
    if decoder_hidden == 1024 and encoder_d_model == 1024 and encoder_layers == 24:
        return "qwen3-asr-1.7b-enc-0.6b-dec"
    if decoder_hidden == 1024:
        return "qwen3-asr-0.6b"
    raise ValueError(
        f"Unsupported Qwen3-ASR geometry: decoder_hidden={decoder_hidden}, "
        f"encoder_d_model={encoder_d_model}, encoder_layers={encoder_layers}"
    )


def extract_languages_from_config(config_path: Path) -> list[str] | None:
    if not config_path.is_file():
        return None
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    for container in (cfg, cfg.get("thinker_config") if isinstance(cfg.get("thinker_config"), dict) else {}):
        for key in ("support_languages", "supported_languages"):
            val = container.get(key)
            if isinstance(val, list):
                langs = [str(x).strip() for x in val if isinstance(x, str) and str(x).strip()]
                if langs:
                    return _dedupe_preserve_order(langs)
    return None


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = item.strip()
        if not s:
            continue
        k = s.lower()
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def parse_languages_arg(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    trimmed = raw.strip()
    if not trimmed:
        return None
    if trimmed.startswith("["):
        parsed = json.loads(trimmed)
        if not isinstance(parsed, list):
            raise ValueError("--languages JSON must be a list of strings")
        return _dedupe_preserve_order([str(x) for x in parsed])
    return _dedupe_preserve_order(trimmed.split(","))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_pack(pack_dir: Path) -> dict[str, Any]:
    """Verify an Avette MLX pack directory matches `AlignedSafetensors` & `MLXPack` invariants."""
    model_path = pack_dir / "model.safetensors"
    vocab_path = pack_dir / "vocab.json"
    if not model_path.is_file():
        raise ValueError(f"Missing {model_path}")
    if not vocab_path.is_file():
        raise ValueError(f"Missing {vocab_path}")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"{vocab_path}: expected non-empty JSON token dictionary")

    reader = SafetensorsReader(model_path)
    if reader.data_offset % ALIGNMENT != 0:
        raise ValueError(f"Header end offset {reader.data_offset} is not {ALIGNMENT}-byte aligned")

    meta = reader.metadata
    if meta.get("format") != PACK_FORMAT:
        raise ValueError(f"Unexpected format {meta.get('format')!r}, expected {PACK_FORMAT!r}")
    for key in ("model_architecture", "decoder_quant", "encoder_quant"):
        if not meta.get(key):
            raise ValueError(f"Missing required __metadata__ key {key!r}")

    keys = list(reader.tensors.keys())
    if keys != sorted(keys):
        raise ValueError("Tensor keys are not in canonical sorted order")

    for name, entry in reader.tensors.items():
        if not (name.startswith("decoder.") or name.startswith("encoder.") or name.startswith("draft.")):
            raise ValueError(f"Tensor {name!r} outside decoder./encoder./draft.")
        start, end = entry["data_offsets"]
        if start % ALIGNMENT != 0:
            raise ValueError(f"Tensor {name!r} starts at unaligned offset {start}")
        if end < start:
            raise ValueError(f"Tensor {name!r} has negative length")

    pos_entry = reader.tensors.get("encoder.positionalEmbedding.embedding")
    if pos_entry is None or pos_entry.get("dtype") != "F32" or len(pos_entry.get("shape", [])) != 2:
        raise ValueError("Missing required F32 2D tensor 'encoder.positionalEmbedding.embedding'")

    pack_meta = None
    pack_json = pack_dir / "pack.json"
    if pack_json.is_file():
        pack_meta = json.loads(pack_json.read_text(encoding="utf-8"))

    return {
        "tensors": len(reader.tensors),
        "metadata": meta,
        "pack_json": pack_meta,
        "model_bytes": model_path.stat().st_size,
    }


def resolve_source_dir(source: str, revision: str | None = None) -> tuple[Path, str]:
    """Accept either a local checkpoint directory or a Hugging Face repo ID."""
    local = Path(source).expanduser()
    if local.is_dir():
        return local.resolve(), local.name
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            f"{source!r} is not a local directory and huggingface_hub is not installed. "
            "Run with `uv run convert_hf_qwen3_asr.py ...` or `pip install huggingface_hub`."
        ) from exc
    downloaded = Path(
        snapshot_download(
            repo_id=source,
            revision=revision,
            allow_patterns=[
                "*.safetensors",
                "vocab.json",
                "merges.txt",
                "added_tokens.json",
                "config.json",
                "generation_config.json",
                "LICENSE",
                "LICENSE.*",
                "NOTICE",
                "NOTICE.*",
            ],
        )
    )
    return downloaded, source


def convert_checkpoint(
    source_dir: Path,
    out_dir: Path,
    *,
    decoder_quant: str = "8",
    encoder_quant: str = "8",
    display_name: str | None = None,
    languages: list[str] | None = None,
    source_label: str | None = None,
    overwrite: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    """Convert a Hugging Face Qwen3-ASR directory into an Avette MLX pack directory."""
    dec_spec = parse_affine_quant(decoder_quant)
    enc_spec = parse_affine_quant(encoder_quant)

    shards = sorted(source_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {source_dir}")
    vocab_src = source_dir / "vocab.json"
    if not vocab_src.is_file():
        raise FileNotFoundError(f"Missing required {vocab_src}")

    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {out_dir} (pass --overwrite to replace)")
        shutil.rmtree(out_dir)

    resolved_languages = languages
    if resolved_languages is None:
        resolved_languages = extract_languages_from_config(source_dir / "config.json")

    added_tokens_path = source_dir / "added_tokens.json"
    preserve_tok_name: str | None = None
    preserve_tok_id: int | None = None
    if added_tokens_path.is_file():
        try:
            added_tokens = json.loads(added_tokens_path.read_text(encoding="utf-8"))
            if isinstance(added_tokens, dict) and isinstance(added_tokens.get("<notranslate>"), int):
                preserve_tok_name = "<notranslate>"
                preserve_tok_id = int(added_tokens["<notranslate>"])
        except Exception:
            pass
    preserve_default_target: str | None = None
    if preserve_tok_id is not None and resolved_languages:
        preserve_default_target = next(
            (lang for lang in resolved_languages if lang.lower() != "english"),
            resolved_languages[0],
        )

    out_tensors: dict[str, tuple[str, list[int], bytes]] = {}
    decoder_hidden: int | None = None
    encoder_d_model: int | None = None
    encoder_layer_indices: set[int] = set()

    for shard_path in shards:
        reader = SafetensorsReader(shard_path)
        for key, entry in reader.tensors.items():
            dtype = entry["dtype"]
            shape = list(entry["shape"])

            if key.startswith("thinker.model."):
                rel = key[len("thinker.model.") :]
                if rel == "norm.weight" and len(shape) == 1:
                    decoder_hidden = shape[0]
                raw = reader.read_raw(key)
                if dec_spec is not None and is_decoder_quant_target(rel):
                    bits, group = dec_spec
                    w_f32 = raw_to_f32(raw, dtype, shape)
                    packed, scales, biases = quantize_affine_mlx(w_f32, bits=bits, group=group)
                    prefix = "decoder." + rel[: -len(".weight")]
                    out_tensors[f"{prefix}.weight"] = ("U32", list(packed.shape), packed.tobytes())
                    out_tensors[f"{prefix}.scales"] = ("BF16", list(scales.shape), scales.tobytes())
                    out_tensors[f"{prefix}.biases"] = ("BF16", list(biases.shape), biases.tobytes())
                else:
                    out_tensors["decoder." + rel] = (dtype, shape, raw)

            elif key.startswith("thinker.audio_tower."):
                rel = key[len("thinker.audio_tower.") :]
                if rel == "ln_post.weight" and len(shape) == 1:
                    encoder_d_model = shape[0]
                if rel.startswith("layers."):
                    parts = rel.split(".")
                    if len(parts) >= 2 and parts[1].isdigit():
                        encoder_layer_indices.add(int(parts[1]))
                raw = reader.read_raw(key)
                if "conv2d" in rel and rel.endswith(".weight") and len(shape) == 4:
                    # Transpose PyTorch [out, in, kH, kW] -> MLX [out, kH, kW, in]
                    elem_bytes = DTYPE_SIZES[dtype]
                    arr = np.frombuffer(raw, dtype=f"V{elem_bytes}").reshape(shape)
                    transposed = np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))
                    out_tensors["encoder." + rel] = (dtype, list(transposed.shape), transposed.tobytes())
                elif enc_spec is not None and is_encoder_quant_target(rel):
                    bits, group = enc_spec
                    w_f32 = raw_to_f32(raw, dtype, shape)
                    packed, scales, biases = quantize_affine_mlx(w_f32, bits=bits, group=group)
                    prefix = "encoder." + rel[: -len(".weight")]
                    out_tensors[f"{prefix}.weight"] = ("U32", list(packed.shape), packed.tobytes())
                    out_tensors[f"{prefix}.scales"] = ("BF16", list(scales.shape), scales.tobytes())
                    out_tensors[f"{prefix}.biases"] = ("BF16", list(biases.shape), biases.tobytes())
                else:
                    out_tensors["encoder." + rel] = (dtype, shape, raw)
            else:
                # Tied thinker.lm_head.weight and any non-ASR keys are omitted by MLXPack.
                continue

    if decoder_hidden is None or encoder_d_model is None:
        raise ValueError(
            "Checkpoint did not contain expected Qwen3-ASR thinker.model.norm.weight and "
            "thinker.audio_tower.ln_post.weight tensors."
        )

    # Emit the audio encoder's fixed Whisper sinusoidal position table (maxPostCNN=13 + 100 = 113 rows),
    # which Hugging Face Qwen3-ASR checkpoints compute at runtime rather than serializing.
    pos_emb = sinusoidal_position_embedding(max_len=113, d_model=encoder_d_model)
    out_tensors["encoder.positionalEmbedding.embedding"] = ("F32", list(pos_emb.shape), pos_emb.tobytes())

    arch = detect_architecture(decoder_hidden, encoder_d_model, len(encoder_layer_indices))
    dec_label = format_affine_quant(dec_spec)
    enc_label = format_affine_quant(enc_spec)

    metadata: dict[str, str] = {
        "format": PACK_FORMAT,
        "model_architecture": arch,
        "decoder_quant": dec_label,
        "encoder_quant": enc_label,
    }
    if source_label:
        metadata["source_model"] = source_label
    if display_name:
        metadata["display_name"] = display_name.strip()
    if resolved_languages:
        metadata["supported_languages"] = json.dumps(resolved_languages, ensure_ascii=False)
    if preserve_tok_id is not None:
        metadata["preserve_language_token_id"] = str(preserve_tok_id)
        if preserve_tok_name:
            metadata["preserve_language_token"] = preserve_tok_name
        if preserve_default_target:
            metadata["preserve_language_default_target"] = preserve_default_target

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent, prefix=".avette-pack-stage-") as tmp:
        stage = Path(tmp) / "pack"
        stage.mkdir()
        model_out = stage / "model.safetensors"
        write_aligned_safetensors(out_tensors, metadata, model_out)

        copied_files = ["model.safetensors"]
        for companion in (
            "vocab.json",
            "merges.txt",
            "added_tokens.json",
            "config.json",
            "generation_config.json",
            "LICENSE",
            "LICENSE.txt",
            "LICENSE.md",
            "NOTICE",
            "NOTICE.txt",
        ):
            src = source_dir / companion
            if src.is_file():
                shutil.copyfile(src, stage / companion)
                copied_files.append(companion)

        pack_meta: dict[str, Any] = {
            "format": PACK_META_FORMAT,
            "pack_format": PACK_FORMAT,
            "model_architecture": arch,
            "decoder_quant": dec_label,
            "encoder_quant": enc_label,
        }
        if display_name:
            pack_meta["display_name"] = display_name.strip()
        if source_label:
            pack_meta["source_model"] = source_label
        if resolved_languages:
            pack_meta["supported_languages"] = resolved_languages
        if preserve_tok_id is not None:
            pack_meta["preserve_language_token_id"] = preserve_tok_id
            if preserve_tok_name:
                pack_meta["preserve_language_token"] = preserve_tok_name
            if preserve_default_target:
                pack_meta["preserve_language_default_target"] = preserve_default_target
        (stage / "pack.json").write_text(json.dumps(pack_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        copied_files.append("pack.json")

        sums_lines = [f"{sha256_file(stage / name)}  {name}" for name in sorted(copied_files)]
        (stage / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

        os.rename(stage, out_dir)

    summary = verify_pack(out_dir) if verify else {"tensors": len(out_tensors), "metadata": metadata}
    summary["out_dir"] = str(out_dir)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a Hugging Face Qwen3-ASR checkpoint into an Avette MLX pack (`avette-mlx-pack/1`).",
    )
    parser.add_argument(
        "source",
        help="Local Hugging Face checkpoint directory or Hugging Face repo ID (e.g. NbAiLab/nordlyd-asr-qwen1.7b-dec26preview)",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output Avette pack directory")
    parser.add_argument("--revision", default=None, help="Optional Hugging Face git revision / branch / tag")
    parser.add_argument(
        "--decoder-quant",
        default="8",
        help="Decoder affine quantization: 8 (default, Lynx), 8g32, 6, 6g32, 4g32, 4, or none",
    )
    parser.add_argument(
        "--encoder-quant",
        default="8",
        help="Encoder Linear affine quantization: 8 (default, Lynx), 8g32, 6, 6g32, 4g32, 4, or none",
    )
    parser.add_argument(
        "--display-name",
        default=None,
        help="Human-readable pack name shown in Avette (e.g. 'Nordlyd 1.7B')",
    )
    parser.add_argument(
        "--languages",
        default=None,
        help="Comma-separated or JSON list of prompt language names (e.g. 'Norwegian,Norwegian Nynorsk,English'). "
        "Defaults to config.json's support_languages if present.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite --out if it already exists")
    parser.add_argument("--no-verify", action="store_true", help="Skip post-write alignment and metadata check")
    args = parser.parse_args(argv)

    source_dir, source_label = resolve_source_dir(args.source, revision=args.revision)
    languages = parse_languages_arg(args.languages)
    summary = convert_checkpoint(
        source_dir,
        args.out.expanduser().resolve(),
        decoder_quant=args.decoder_quant,
        encoder_quant=args.encoder_quant,
        display_name=args.display_name,
        languages=languages,
        source_label=source_label,
        overwrite=args.overwrite,
        verify=not args.no_verify,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
