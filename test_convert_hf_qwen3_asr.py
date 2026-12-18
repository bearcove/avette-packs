#!/usr/bin/env python3
"""Unit tests for the standalone HF Qwen3-ASR -> Avette MLX pack converter."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from convert_hf_qwen3_asr import (
    ALIGNMENT,
    PACK_FORMAT,
    SafetensorsReader,
    convert_checkpoint,
    f32_to_bf16_bits,
    quantize_affine_mlx,
    verify_pack,
)


def _write_contiguous_safetensors(tensors: dict[str, tuple[str, list[int], bytes]], out_path: Path) -> None:
    header: dict[str, object] = {}
    offset = 0
    order = sorted(tensors.keys())
    for name in order:
        dtype, shape, payload = tensors[name]
        end = offset + len(payload)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        offset = end
    json_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(json_bytes)))
        f.write(json_bytes)
        for name in order:
            f.write(tensors[name][2])


def _bf16_bytes(arr: np.ndarray) -> bytes:
    return f32_to_bf16_bits(arr.astype(np.float32)).tobytes()


class ConvertHFQwen3ASRTests(unittest.TestCase):
    def _make_fake_hf_checkpoint(self, root: Path, *, support_languages: list[str] | None = None) -> None:
        root.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(42)

        # Minimal synthetic Qwen3-ASR 1.7B-shaped header tensors (decoder hidden=2048, encoder d=1024).
        tensors: dict[str, tuple[str, list[int], bytes]] = {
            "thinker.model.embed_tokens.weight": ("BF16", [16, 2048], _bf16_bytes(rng.normal(size=(16, 2048)))),
            "thinker.model.layers.0.self_attn.q_proj.weight": (
                "BF16",
                [128, 2048],
                _bf16_bytes(rng.normal(size=(128, 2048))),
            ),
            "thinker.model.layers.0.self_attn.q_norm.weight": ("BF16", [128], _bf16_bytes(np.ones(128))),
            "thinker.model.layers.0.mlp.down_proj.weight": (
                "BF16",
                [2048, 128],
                _bf16_bytes(rng.normal(size=(2048, 128))),
            ),
            "thinker.model.norm.weight": ("BF16", [2048], _bf16_bytes(np.ones(2048))),
            "thinker.lm_head.weight": ("BF16", [16, 2048], _bf16_bytes(rng.normal(size=(16, 2048)))),
            # Encoder conv2d1 in PyTorch [out, in, kH, kW] = [4, 1, 3, 3]
            "thinker.audio_tower.conv2d1.weight": (
                "BF16",
                [4, 1, 3, 3],
                _bf16_bytes(np.arange(36, dtype=np.float32).reshape(4, 1, 3, 3)),
            ),
            "thinker.audio_tower.conv2d1.bias": ("BF16", [4], _bf16_bytes(np.zeros(4))),
            "thinker.audio_tower.conv_out.weight": (
                "BF16",
                [1024, 128],
                _bf16_bytes(rng.normal(size=(1024, 128))),
            ),
            "thinker.audio_tower.layers.0.self_attn.q_proj.weight": (
                "BF16",
                [1024, 1024],
                _bf16_bytes(rng.normal(size=(1024, 1024))),
            ),
            "thinker.audio_tower.layers.0.self_attn.q_proj.bias": ("BF16", [1024], _bf16_bytes(np.zeros(1024))),
            "thinker.audio_tower.layers.0.fc1.weight": (
                "BF16",
                [128, 1024],
                _bf16_bytes(rng.normal(size=(128, 1024))),
            ),
            "thinker.audio_tower.ln_post.weight": ("BF16", [1024], _bf16_bytes(np.ones(1024))),
            "thinker.audio_tower.ln_post.bias": ("BF16", [1024], _bf16_bytes(np.zeros(1024))),
        }
        _write_contiguous_safetensors(tensors, root / "model-00001-of-00001.safetensors")
        (root / "vocab.json").write_text(json.dumps({"ĠEnglish": 6364, "ĠNorwegian": 20000}), encoding="utf-8")
        (root / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        cfg: dict[str, object] = {"model_type": "qwen3_asr"}
        if support_languages is not None:
            cfg["support_languages"] = support_languages
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    def test_q8_conversion_alignment_transpose_and_languages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "hf"
            out = tmp_path / "pack"
            self._make_fake_hf_checkpoint(src, support_languages=["Norwegian", "Norwegian Nynorsk", "English"])

            summary = convert_checkpoint(
                src,
                out,
                decoder_quant="8",
                encoder_quant="8",
                display_name="Nordlyd 1.7B",
                source_label="NbAiLab/nordlyd-asr-qwen1.7b-dec26preview",
            )
            self.assertEqual(summary["metadata"]["format"], PACK_FORMAT)
            self.assertEqual(summary["metadata"]["model_architecture"], "qwen3-asr-1.7b")
            self.assertEqual(summary["metadata"]["decoder_quant"], "8")
            self.assertEqual(summary["metadata"]["encoder_quant"], "8")
            self.assertEqual(summary["metadata"]["display_name"], "Nordlyd 1.7B")
            self.assertEqual(
                json.loads(summary["metadata"]["supported_languages"]),
                ["Norwegian", "Norwegian Nynorsk", "English"],
            )

            reader = SafetensorsReader(out / "model.safetensors")
            self.assertEqual(reader.data_offset % ALIGNMENT, 0)
            # Tied lm_head must be omitted.
            self.assertNotIn("thinker.lm_head.weight", reader.tensors)
            self.assertNotIn("decoder.lm_head.weight", reader.tensors)

            # Quantized decoder & encoder projections must carry U32 weight + BF16 scales/biases.
            self.assertEqual(reader.tensors["decoder.embed_tokens.weight"]["dtype"], "U32")
            self.assertEqual(reader.tensors["decoder.embed_tokens.weight"]["shape"], [16, 2048 // 4])
            self.assertEqual(reader.tensors["decoder.embed_tokens.scales"]["shape"], [16, 2048 // 64])
            self.assertEqual(reader.tensors["encoder.layers.0.self_attn.q_proj.weight"]["dtype"], "U32")
            self.assertEqual(reader.tensors["encoder.layers.0.self_attn.q_proj.weight"]["shape"], [1024, 1024 // 4])

            # Norms & biases stay unquantized.
            self.assertEqual(reader.tensors["decoder.norm.weight"]["dtype"], "BF16")
            self.assertEqual(reader.tensors["encoder.layers.0.self_attn.q_proj.bias"]["dtype"], "BF16")

            # Conv2d must be transposed [4, 1, 3, 3] -> [4, 3, 3, 1].
            self.assertEqual(reader.tensors["encoder.conv2d1.weight"]["shape"], [4, 3, 3, 1])

            # Synthesized encoder sinusoidal positional embedding (F32 [113, 1024]).
            pos_entry = reader.tensors["encoder.positionalEmbedding.embedding"]
            self.assertEqual(pos_entry["dtype"], "F32")
            self.assertEqual(pos_entry["shape"], [113, 1024])
            pos_arr = np.frombuffer(reader.read_raw("encoder.positionalEmbedding.embedding"), dtype=np.float32).reshape(
                113, 1024
            )
            self.assertTrue(np.allclose(pos_arr[0, :512], 0.0))
            self.assertTrue(np.allclose(pos_arr[0, 512:], 1.0))

            # pack.json & SHA256SUMS written and valid.
            pack_json = json.loads((out / "pack.json").read_text(encoding="utf-8"))
            self.assertEqual(pack_json["display_name"], "Nordlyd 1.7B")
            self.assertEqual(pack_json["supported_languages"], ["Norwegian", "Norwegian Nynorsk", "English"])
            self.assertTrue((out / "SHA256SUMS").is_file())
            verify_pack(out)

    def test_4g32_quantization_shapes(self) -> None:
        rng = np.random.default_rng(7)
        w = rng.normal(size=(64, 256)).astype(np.float32)
        packed, scales, biases = quantize_affine_mlx(w, bits=4, group=32)
        self.assertEqual(packed.dtype, np.uint32)
        self.assertEqual(packed.shape, (64, 256 // 8))
        self.assertEqual(scales.shape, (64, 256 // 32))
        self.assertEqual(biases.shape, (64, 256 // 32))

    def test_language_override_wins_over_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "hf"
            out = tmp_path / "pack"
            self._make_fake_hf_checkpoint(src, support_languages=["English"])
            summary = convert_checkpoint(
                src,
                out,
                languages=["Northern Sami", "Lule Sami", "Norwegian Nynorsk"],
            )
            self.assertEqual(
                json.loads(summary["metadata"]["supported_languages"]),
                ["Northern Sami", "Lule Sami", "Norwegian Nynorsk"],
            )

    def test_notranslate_token_detected_from_added_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "hf"
            out = tmp_path / "pack"
            self._make_fake_hf_checkpoint(src, support_languages=["Norwegian", "Norwegian Nynorsk", "English"])
            (src / "added_tokens.json").write_text(
                json.dumps({"<notranslate>": 151684, "<lang_no>": 151685, "<lang_en>": 151687}),
                encoding="utf-8",
            )
            summary = convert_checkpoint(src, out, display_name="Nordlyd 1.7B")
            self.assertEqual(summary["metadata"]["preserve_language_token_id"], "151684")
            self.assertEqual(summary["metadata"]["preserve_language_token"], "<notranslate>")
            self.assertEqual(summary["metadata"]["preserve_language_default_target"], "Norwegian")
            pack_json = json.loads((out / "pack.json").read_text(encoding="utf-8"))
            self.assertEqual(pack_json["preserve_language_token_id"], 151684)
            self.assertEqual(pack_json["preserve_language_token"], "<notranslate>")
            self.assertEqual(pack_json["preserve_language_default_target"], "Norwegian")
            self.assertTrue((out / "added_tokens.json").is_file())


if __name__ == "__main__":
    unittest.main()
