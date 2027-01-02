"""Unit tests for Ascend NPU DFlash/DFlash2 bidirectional SWA, 3D RoPE, and Triton paths."""

import ast
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.models.dflash import DFlashAttention
from sglang.test.ci.ci_register import register_cpu_ci, register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_npu_ci(est_time=20, suite="extra-a-test-npu")


class TestNpuDFlashRopeAndSwa(CustomTestCase):
    def test_apply_k_rope_reshapes_2d_to_3d_on_npu(self):
        attn = DFlashAttention.__new__(DFlashAttention)
        nn.Module.__init__(attn)
        attn.num_kv_heads = 4
        attn.head_dim = 8
        seen_shapes = []

        def fake_rope(positions, q, k):
            seen_shapes.append((tuple(q.shape), tuple(k.shape)))
            return q, k + 1.0

        attn.rotary_emb = fake_rope
        k_2d = torch.zeros((6, 32), dtype=torch.bfloat16)
        pos = torch.arange(6, dtype=torch.long)

        with patch("sglang.srt.models.dflash._is_npu", True):
            out = attn.apply_k_rope(pos, k_2d)
        self.assertEqual(seen_shapes, [((6, 4, 8), (6, 4, 8))])
        self.assertEqual(tuple(out.shape), (6, 32))
        self.assertTrue(torch.equal(out, torch.ones_like(k_2d)))

    def test_ascend_forward_mtp_encoder_only_swa_bounds(self):
        # Verify the exact ENCODER_ONLY bidirectional SWA dispatch logic in
        # ascend_backend.py without requiring NPU hardware.
        spec = importlib.util.find_spec(
            "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.origin)
        src = Path(spec.origin).read_text(encoding="utf-8")
        tree = ast.parse(src)
        bidir_val = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "_BIDIR_SWA_NEXT_TOKENS"
                    ):
                        bidir_val = ast.literal_eval(node.value)
        self.assertIsNotNone(bidir_val)
        self.assertGreaterEqual(bidir_val, 1024)
        # Must stay well below INT32_MAX to prevent CANN TND sparse_mode=4 overflow.
        self.assertLess(bidir_val, 2**31 - 10_000_000)
        self.assertIn('fia_kwargs["pre_tokens"] = pre_tokens', src)
        self.assertIn('fia_kwargs["next_tokens"] = next_tokens', src)


class TestNpuDFlashTritonAcceptBonus(CustomTestCase):
    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "requires Ascend NPU"
    )
    def test_dflash_accept_bonus_triton_on_npu(self):
        from sglang.kernels.ops.speculative.dflash import (
            _compute_dflash_accept_bonus_triton_unchecked,
        )

        bs, block_size = 4, 8
        cand = torch.arange(bs * block_size, device="npu", dtype=torch.int64).view(
            bs, block_size
        )
        tgt = cand.clone()
        tgt[:, :-1] = cand[:, 1:]
        for i in range(bs):
            tgt[i, i] = tgt[i, i] + 999  # mismatch at position i
        matches = cand[:, 1:] == tgt[:, :-1]
        expected_nc = matches.to(torch.int32).cumprod(dim=1).sum(dim=1)
        expected_bonus = tgt[
            torch.arange(bs, device="npu"), expected_nc.to(torch.long)
        ]

        nc = torch.empty(bs, dtype=torch.int32, device="npu")
        accept_lens = torch.empty(bs, dtype=torch.int32, device="npu")
        bonus = torch.empty(bs, dtype=torch.int64, device="npu")
        out_tokens = torch.empty_like(cand)
        prefix_lens = torch.arange(bs, device="npu", dtype=torch.int32) + 100
        new_seq_lens = torch.empty(bs, dtype=torch.int32, device="npu")
        _compute_dflash_accept_bonus_triton_unchecked(
            candidates=cand,
            target_top1=tgt,
            num_correct_drafts_out=nc,
            num_accept_tokens_out=accept_lens,
            bonus_tokens_out=bonus,
            out_tokens=out_tokens,
            prefix_lens=prefix_lens,
            new_seq_lens_out=new_seq_lens,
        )
        self.assertTrue(torch.equal(nc, expected_nc))
        self.assertTrue(torch.equal(accept_lens, expected_nc + 1))
        self.assertTrue(torch.equal(bonus, expected_bonus))
        expected_out = torch.zeros_like(cand)
        expected_out[:, :-1] = cand[:, 1:]
        expected_out.scatter_(
            1, expected_nc.to(torch.long).unsqueeze(1), expected_bonus.unsqueeze(1)
        )
        self.assertTrue(torch.equal(out_tokens, expected_out))
        self.assertTrue(torch.equal(new_seq_lens, prefix_lens + expected_nc + 1))


if __name__ == "__main__":
    unittest.main()
