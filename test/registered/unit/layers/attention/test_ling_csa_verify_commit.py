"""A rejected suffix must never enter a later compressed block."""

import unittest
from copy import deepcopy
from functools import partial
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.ling import csa_ops as ops
from sglang.srt.layers.attention.ling.csa_attention import LingCSAVerifyWorkspace
from sglang.srt.layers.attention.ling.csa_pending import LingCSAPendingCache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestVerifyCommit(CustomTestCase):
    def test_partial_accept_then_replace_across_page_boundary(self):
        slots, generations = torch.tensor([1, 0]), torch.tensor([7, -1])
        active = slots > 0
        meta = SimpleNamespace(
            request_slots=slots,
            request_generations=generations,
            active_request_mask=active,
            verify_window=6,
        )
        table = torch.zeros(2, 128, dtype=torch.int32)
        table[1] = torch.cat([torch.arange(192, 256), torch.arange(64, 128)])
        config = SimpleNamespace(
            compress_ratio=4, index_head_dim=1, position_axes=1, weighted_pooling=False
        )
        pool = ReqToTokenPool(1, 128, "cpu", False)
        pending = LingCSAPendingCache(config, [7], pool, "cpu").pending[7]
        pending.block_start_position[1] = 60
        pending.valid_count[1] = 3
        pending.expected_prefix[1] = 63
        pending.generation[1] = 7
        pending.raw_key[1, :3, 0] = torch.arange(60, 63)
        reference = deepcopy(pending)
        workspace = LingCSAVerifyWorkspace.allocate(pending, 6)
        commit_args = (workspace, pending, None, table, 4)
        commit = partial(
            ops.update_verify_pending,
            *commit_args,
            request_slots=slots,
            generations=generations,
            active=active,
        )

        for prefix, accepted, offset in [(63, 2, 0), (65, 4, 100)]:
            positions = torch.arange(prefix, prefix + 6).repeat(2)
            keys = (positions + offset).bfloat16()[:, None]
            meta.prefix_lens = torch.tensor([prefix, 0])
            args = (keys, None, None, positions, meta, pending, table, 4)
            ops.prepare_verify_blocks(*args, workspace=workspace)
            lengths = torch.tensor([accepted, 0])
            result = commit(prefix_lens=meta.prefix_lens, commit_lens=lengths)
            with self.assertRaisesRegex(RuntimeError, "stash"):
                commit(prefix_lens=meta.prefix_lens, commit_lens=lengths)
            written = result.token_slots[result.active_mask].tolist()
            self.assertEqual(written, [252 if prefix == 63 else 64])
            for i in range(accepted):
                meta.prefix_lens = torch.tensor([prefix + i, 0])
                step = ops.update_decode_pending(
                    keys[i::6], None, None, positions[i::6], meta, reference, table, 4
                )
                if step.active_mask[0]:
                    pooled = result.raw_key[result.active_mask]
                    torch.testing.assert_close(pooled, step.raw_key[:1])
            self.assertEqual(pending.expected_prefix.tolist(), [-1, prefix + accepted])
            self.assertEqual(pending.valid_count.tolist(), [0, 1])
            torch.testing.assert_close(pending.raw_key[1, 0], reference.raw_key[1, 0])


if __name__ == "__main__":
    unittest.main()
