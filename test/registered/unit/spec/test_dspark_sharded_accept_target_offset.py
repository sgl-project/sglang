"""The sharded DSpark accept reads the target logits at ``target_col_offset``: a vocab shard held at column 0 gives
bitwise the outcome of the whole-vocab logits read at ``vocab_start``."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")

BS, SLOTS, GAMMA = 6, 4, 3


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestShardedAcceptTargetOffset(CustomTestCase):
    def _run(self, *, vocab, start, width, align, temps):
        from sglang.kernels.ops.speculative.dspark.sharded_accept_hip import (
            accept_sampling_sharded,
        )

        gen = torch.Generator(device="cuda").manual_seed(7)
        full = torch.randn(BS * SLOTS, vocab, device="cuda", generator=gen) * 3
        draft = torch.randn(BS, GAMMA, width, device="cuda", generator=gen) * 3
        cand = torch.randint(
            start, start + width, (BS, SLOTS), device="cuda", generator=gen
        )
        temps = torch.tensor(temps, device="cuda", dtype=torch.float32)
        shard = full[:, start : start + width].contiguous()
        kw = dict(
            candidates=cand,
            draft_logits=draft,
            temperatures=temps,
            vocab_start=start,
            width=width,
            gather_stacked=lambda x: x,  # one emulated rank
            key=1234567,
            offset=torch.tensor([3], dtype=torch.int64, device="cuda"),
        )
        want = accept_sampling_sharded(target_logits=full, **kw)
        got = accept_sampling_sharded(
            target_logits=shard, target_col_offset=0, target_row_align=align, **kw
        )
        for a, b in zip(want, got):
            self.assertTrue(torch.equal(a, b))

    def test_shard_matches_whole_vocab(self):
        temps = [1.0, 0.6, 1.4, 1.0, 1.0, 0.8]
        # width % 16 == 0: the shard's row stride is already 16-aligned, no hint
        self._run(vocab=2048, start=512, width=512, align=1, temps=temps)
        # width % 16 != 0 on a 16-aligned gathered row: hint 8 gives the shard the gathered rows' vectorization
        self._run(vocab=2016, start=0, width=504, align=8, temps=temps)

    def _accept(self, **kw):
        from sglang.kernels.ops.speculative.dspark.sharded_accept_hip import (
            accept_sampling_sharded,
        )

        args = dict(
            candidates=torch.zeros(1, 2, dtype=torch.int64, device="cuda"),
            target_logits=torch.zeros(2, 8, device="cuda"),
            draft_logits=torch.zeros(1, 1, 8, device="cuda"),
            temperatures=torch.ones(1, device="cuda"),
            vocab_start=4,
            width=8,
            gather_stacked=lambda x: x,
            key=1,
            offset=torch.zeros(1, dtype=torch.int64, device="cuda"),
        )
        return accept_sampling_sharded(**{**args, **kw})

    def test_default_reads_whole_vocab_at_vocab_start(self):
        with self.assertRaises(AssertionError):
            self._accept()

    def test_rejects_negative_offset_and_row_align_below_one(self):
        with self.assertRaises(AssertionError):
            self._accept(vocab_start=0, target_col_offset=-4, width=4)
        for align in (0, -8):
            with self.assertRaises(AssertionError):
                self._accept(vocab_start=0, target_col_offset=0, target_row_align=align)


if __name__ == "__main__":
    unittest.main()
