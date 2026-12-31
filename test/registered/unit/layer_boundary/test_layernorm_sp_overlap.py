"""The two token blocks of an overlapped LayerNorm SP pass (srt/layers/layernorm_sp_overlap):
the second continues the first, and together they leave the prefix cache's KDA snapshots at
the depths of the uncut pass."""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.mamba_utils import SnapshotGrid
from sglang.srt.layers import layernorm_sp_overlap as overlap
from sglang.srt.layers.attention.mamba.prefill_track_metadata import (
    build_prefill_track_plan,
    encode_track_seqlen,
)
from sglang.srt.mem_cache.prefill_checkpoint import PrefillCheckpoint
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# As served: the KDA kernel leaves a state every 64 tokens, and the prefix cache keeps
# those at the ends of its 256-token pages.
STATE_CHUNK = 64
CACHE_CHUNK = 256


def extend_batch(prefixes, lens, tracked, encoded):
    total, count = sum(lens), len(lens)
    starts = [sum(lens[:i]) for i in range(count)]
    ends = [prefix + length for prefix, length in zip(prefixes, lens)]
    tokens = torch.arange(total)
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=count,
        input_ids=tokens,
        positions=tokens + 1,
        req_pool_indices=torch.arange(count) + 7,
        seq_lens=torch.tensor(ends),
        seq_lens_cpu=torch.tensor(ends),
        seq_lens_sum=sum(ends),
        out_cache_loc=tokens + 2,
        extend_num_tokens=total,
        extend_start_loc=torch.tensor(starts, dtype=torch.int32),
        extend_seq_lens=torch.tensor(lens, dtype=torch.int32),
        extend_prefix_lens=torch.tensor(prefixes, dtype=torch.int32),
        extend_seq_lens_cpu=lens,
        extend_prefix_lens_cpu=prefixes,
        mamba_track_indices=torch.arange(count) + 100,
        mamba_track_mask=torch.tensor(tracked),
        mamba_track_seqlens=torch.tensor(encoded),
        mamba_prefill_track_mask_cpu=tracked,
        mamba_track_seqlens_cpu=encoded,
    )


def encoded_checkpoint(rnd, prefix, length):
    """A state the scheduler asks this extend to keep: at the end of its last whole page, or
    of an earlier one where another request branches off. -1: none."""
    pages = length // CACHE_CHUNK
    depth = None
    if pages and rnd.random() < 0.7:
        page = pages if rnd.random() < 0.5 else rnd.randint(1, pages)
        depth = prefix + CACHE_CHUNK * page
    return encode_track_seqlen(
        PrefillCheckpoint(position=0, depth=depth),
        SimpleNamespace(prefix_len=prefix, extend_end=prefix + length),
        snapshots=SnapshotGrid(STATE_CHUNK),
    )


def snapshots(batch):
    """Track slot -> depth of the KDA state that the pass writes into it."""
    lens, prefixes = batch.extend_seq_lens_cpu, batch.extend_prefix_lens_cpu
    plan = build_prefill_track_plan(
        batch.mamba_prefill_track_mask_cpu,
        batch.mamba_track_seqlens_cpu,
        lens,
        prefixes,
        STATE_CHUNK,
        mamba2=False,
    )
    depths = {row: prefixes[row] + lens[row] for row in plan.final_rows}
    for row in plan.unaligned_rows:
        depths[row] = prefixes[row] + STATE_CHUNK * plan.chunk_indices[row]
        # The kernel keeps the state before each chunk, so one has to follow.
        assert depths[row] < prefixes[row] + lens[row]
    return {int(batch.mamba_track_indices[row]): at for row, at in depths.items()}


class TestTokenBlocks(CustomTestCase):
    def test_blocks_continue_each_other(self):
        rnd = random.Random(0)
        for _ in range(300):
            count = rnd.choice([1, 1, 2, 3, 5])
            prefixes = [CACHE_CHUNK * rnd.randrange(500) for _ in range(count)]
            lens = [rnd.randrange(1, 9000) for _ in range(count)]
            encoded = [
                encoded_checkpoint(rnd, prefix, length)
                for prefix, length in zip(prefixes, lens)
            ]
            tracked = [seqlen >= 0 for seqlen in encoded]
            whole = extend_batch(prefixes, lens, tracked, encoded)
            total = sum(lens)
            with patch.object(
                overlap, "mamba_cache_chunk_size", return_value=CACHE_CHUNK
            ):
                cut = overlap.cut_position(lens)
                self.assertLessEqual(abs(cut - total // 2), CACHE_CHUNK // 2)
                if cut in (0, total):
                    continue
                blocks = [
                    overlap.batch_token_range(whole, 0, cut),
                    overlap.batch_token_range(whole, cut, total),
                ]

            for name in ("input_ids", "positions", "out_cache_loc"):
                joined = torch.cat([getattr(block, name) for block in blocks])
                torch.testing.assert_close(joined, getattr(whole, name))
            depth = {i + 7: prefix for i, prefix in enumerate(prefixes)}
            taken = {}
            for block in blocks:
                self.assertEqual(block.batch_size, len(block.extend_seq_lens_cpu))
                self.assertEqual(block.extend_num_tokens, len(block.input_ids))
                lens_cpu = block.extend_seq_lens_cpu
                starts = [sum(lens_cpu[:row]) for row in range(len(lens_cpu))]
                self.assertEqual(block.extend_seq_lens.tolist(), lens_cpu)
                self.assertEqual(block.extend_start_loc.tolist(), starts)
                self.assertEqual(
                    block.extend_prefix_lens.tolist(), block.extend_prefix_lens_cpu
                )
                self.assertEqual(block.seq_lens_cpu.tolist(), block.seq_lens.tolist())
                for request, prefix, end in zip(
                    block.req_pool_indices.tolist(),
                    block.extend_prefix_lens_cpu,
                    block.seq_lens.tolist(),
                ):
                    self.assertEqual(depth[request], prefix)
                    self.assertEqual(prefix % CACHE_CHUNK, 0)
                    depth[request] = end
                for slot, at in snapshots(block).items():
                    self.assertNotIn(slot, taken)
                    taken[slot] = at
            self.assertEqual(list(depth.values()), whole.seq_lens.tolist())
            self.assertEqual(taken, snapshots(whole))


if __name__ == "__main__":
    unittest.main()
