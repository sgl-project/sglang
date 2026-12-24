"""Weighted pooling across chunk boundaries and packed FP8 index scores."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.ling.csa_metadata import _extend_write_plan
from sglang.srt.layers.attention.ling.csa_mxfp8_reference import (
    group32_logits,
    pack_key_scales,
    unpack_key_scales,
)
from sglang.srt.layers.attention.ling.csa_ops import update_extend_pending
from sglang.srt.mem_cache.ling_csa_cache import LingCSAPending
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestLingCSAMath(CustomTestCase):
    def test_weighted_chunks_preserve_three_axis_anchors(self):
        rng = torch.Generator().manual_seed(42)
        keys, gates = torch.randn(2, 10, 8, generator=rng).bfloat16()
        bias = torch.randn(4, 8, generator=rng)
        pos = torch.arange(30).view(3, 10)
        table = torch.arange(20).view(2, 10)

        def pool(lengths):
            pending = LingCSAPending(
                keys.new_zeros(2, 4, 8),
                gates.new_zeros(2, 4, 8),
                pos.new_zeros(2, 3),
                *torch.zeros(3, 2, dtype=torch.long),
            )
            start, blocks, anchors = 0, [], []
            for length in lengths:
                rows = slice(start, start + length)
                plan = _extend_write_plan(1, [start], [length], [True], 4, "cpu")
                meta = SimpleNamespace(
                    request_slots=torch.tensor([1]),
                    request_generations=torch.tensor([7]),
                    active_request_mask=torch.tensor([True]),
                    prefix_lens=torch.tensor([start]),
                    extend_lens=torch.tensor([length]),
                    write_plan=plan,
                )
                result = update_extend_pending(
                    keys[rows], gates[rows], bias, pos[:, rows], meta, pending, table, 4
                )
                blocks.append(result.raw_key)
                anchors.append(result.rope_positions)
                start += length
            torch.testing.assert_close(torch.cat(anchors, dim=1), pos[:, [0, 4]])
            torch.testing.assert_close(pending.block_start_position[1], pos[:, 8])
            return torch.cat(blocks)

        torch.testing.assert_close(pool([3, 2, 5]), pool([10]))

    def test_group32_scale_and_causal_logits(self):
        scales = torch.tensor([[0.5, 1.0, 2.0, 4.0], [4.0, 2.0, 1.0, 0.5]])
        words = pack_key_scales(scales)
        self.assertTrue(torch.equal(unpack_key_scales(words), scales))
        keys = torch.ones(2, 128).to(torch.float8_e4m3fn)
        query = torch.zeros(2, 1, 128, dtype=torch.bfloat16)
        query[:, :, 0] = 1
        logits = group32_logits(
            query,
            keys,
            words,
            torch.ones(2, 1),
            torch.tensor([0, 0]),
            torch.tensor([1, 2]),
        )
        self.assertEqual(logits.tolist(), [[0.5, -torch.inf], [0.5, 4.0]])


if __name__ == "__main__":
    unittest.main()
