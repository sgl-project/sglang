"""Checks for the CPU-only MiniMax DSpark converter. No checkpoint required."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from sglang.srt.hardware_backend.npu.prepare_minimax_m31_dspark import (
    PREFIX,
    bf16_rows,
    fold_fc,
    member,
    prepare,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDraftConversion(unittest.TestCase):
    def test_blockwise_fc_direction(self):
        rng = torch.Generator().manual_seed(23)
        width = 16
        x = torch.randn(3, 5, width, generator=rng)
        fc = torch.randn(width, 5 * width, generator=rng)
        q = torch.linalg.qr(torch.randn(width, width, generator=rng))[0]
        actual = (x @ q).flatten(1) @ fold_fc(fc, q).T
        expected = x.flatten(1) @ fc.T
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)
        with self.assertRaises(ValueError):
            fold_fc(fc[:, :-1], q)

    def test_per_row_and_block_exponents(self):
        x = torch.tensor([[1.5] * 64, [-2] * 64]).to(torch.float8_e4m3fn)
        scales = torch.tensor([[127, 128], [126, 130]], dtype=torch.uint8)
        out = bf16_rows(x, scales)
        expected = torch.tensor([[1.5] * 32 + [3.0] * 32, [-1.0] * 32 + [-16.0] * 32])
        torch.testing.assert_close(out, expected.bfloat16(), rtol=0, atol=0)

    def test_invalid_e8m0_scale(self):
        x = torch.ones(1, 32).to(torch.float8_e4m3fn)
        with self.assertRaisesRegex(ValueError, "Reserved"):
            bf16_rows(x, torch.tensor([[255]], dtype=torch.uint8))
        with self.assertRaisesRegex(ValueError, "one E8M0"):
            bf16_rows(x, torch.tensor([[127, 127]], dtype=torch.uint8))

    def test_conversion_and_missing_alignment(self):
        """Run the complete safetensors path on a tiny non-symmetric rotation."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original, target = root / "original", root / "target"
            draft = original / "dspark"
            draft.mkdir(parents=True)
            target.mkdir()
            q = torch.eye(32).roll(5, dims=1)
            embed = torch.arange(64).reshape(2, 32).bfloat16()
            head = embed.flip(1).contiguous()
            norm = torch.ones(32, dtype=torch.bfloat16)
            embed_key = "language_model.model.embed_tokens.weight"
            head_key = "language_model.lm_head.weight"

            def write_weights(directory, values, index="model.safetensors.index.json"):
                save_file(values, str(directory / "shard.safetensors"))
                (directory / index).write_text(
                    json.dumps(
                        {"weight_map": dict.fromkeys(values, "shard.safetensors")}
                    )
                )

            write_weights(
                original,
                {
                    "language_model.model.norm.weight": norm,
                    embed_key: embed,
                    head_key: head,
                },
            )
            quant = {
                embed_key: (embed.float() @ q).bfloat16(),
                head_key: (2 * head.float() @ q).bfloat16(),
            }
            target_index = "quant_model_weights.safetensors.index.json"
            write_weights(target, quant, target_index)
            save_file({"global_rotation": q}, str(target / "q.safetensors"))
            (target / "quant_model_description.json").write_text(
                json.dumps(
                    {
                        "optional": {
                            "quarot": {
                                "rotation_map": {"global_rotation": "q.safetensors"}
                            }
                        }
                    }
                )
            )
            cfg = {
                "architectures": ["DSparkMiniMaxDraftModel"],
                "text_config": {"hidden_size": 32, "quantization_config": {}},
                "quantization_config": {},
            }
            (draft / "config.json").write_text(json.dumps(cfg))
            (draft / "tokenizer_config.json").write_text("{}")
            fc = torch.arange(32 * 160).reshape(32, 160).bfloat16()
            params = {PREFIX + "fc.weight": fc}
            for i in range(26):
                params[PREFIX + f"norm{i}.weight"] = norm.clone()
            for i in range(35):
                n = PREFIX + f"projection{i}.weight"
                params[n] = torch.full((2, 32), 1.5).to(torch.float8_e4m3fn)
                params[n + "_scale_inv"] = torch.full((2, 1), 128, dtype=torch.uint8)
            write_weights(draft, params)
            out = root / "bf16"
            prepare(original, target, out)
            actual = {}
            for f in out.glob("*.safetensors"):
                actual.update(load_file(str(f)))
            self.assertEqual(len(actual), 64)
            self.assertTrue(all(v.dtype == torch.bfloat16 for v in actual.values()))
            self.assertTrue(torch.equal(actual[PREFIX + "embed_tokens.weight"], embed))
            self.assertTrue(torch.equal(actual[PREFIX + "lm_head.weight"], head))
            self.assertTrue(torch.all(actual[PREFIX + "projection5.weight"] == 3.0))
            self.assertTrue(
                torch.equal(
                    actual[PREFIX + "fc.weight"],
                    fc.view(32, 5, 32).roll(5, dims=2).view_as(fc),
                )
            )
            new_cfg = json.loads((out / "config.json").read_text())
            for body in (new_cfg, new_cfg["text_config"]):
                self.assertIs(body["dspark_use_local_vocab"], True)
                self.assertNotIn("quantization_config", body)
            self.assertEqual(json.loads((draft / "config.json").read_text()), cfg)
            self.assertEqual((out / "tokenizer_config.json").read_text(), "{}")
            quant[head_key] = (head.float() @ q).bfloat16()
            write_weights(target, quant, target_index)
            with self.assertRaisesRegex(ValueError, "original language_model.lm_head"):
                prepare(original, target, root / "mismatch")
            self.assertFalse((root / "mismatch").exists())
            save_file({"global_rotation": q * 2}, str(target / "q.safetensors"))
            with self.assertRaisesRegex(ValueError, "Q.T @ Q"):
                prepare(original, target, root / "nonorthogonal")
            self.assertFalse((root / "nonorthogonal").exists())

    def test_input_and_existing_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source"
            src.mkdir()
            outside = src.parent / "outside"
            outside.write_text("immutable")
            with self.assertRaises(ValueError):
                member(src, "../outside")
            with self.assertRaises(FileExistsError):
                prepare(src, src, outside)
            self.assertEqual(outside.read_text(), "immutable")


if __name__ == "__main__":
    unittest.main()
