"""seg_la's speculative verify on state and scratch strided by a whole state entry,
as a unified pool lays them out: rows past 2**31 elements, request units that are
neither batch positions nor state slots, and a padded request."""

import unittest

import torch

from sglang.kernels.ops.attention.linear.seg_la import SegLaMeta, seg_la_fwd
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")

_H, _D, _T = 1, 64, 3
_STATE = _H * _D * _D
# Four entries, the last starting past 2**31 elements; a multiple of 16 elements.
_ENTRY = ((2**31 // 3) // 16 + 1) * 16
_ROWS = 4


def _views(raw):
    """Per-entry state at the entry's start, then ``_T`` steps of scratch."""
    state = raw.as_strided((_ROWS, _H, _D, _D), (_ENTRY, _D * _D, _D, 1))
    scratch = raw.as_strided(
        (_ROWS, _T, _H, _D, _D), (_ENTRY, _STATE, _D * _D, _D, 1), _STATE
    )
    return state, scratch


def _verify(q, k, v, state, scratch, slots, units):
    bs = slots.shape[0]
    meta = SegLaMeta(
        batch_size=bs,
        max_q_length=_T,
        q_offsets=torch.arange(0, (bs + 1) * _T, _T, dtype=torch.int32, device="cuda"),
        s_offsets=slots,
        q_lengths=torch.full((bs,), _T, dtype=torch.int32, device="cuda"),
        s_scales=torch.ones(bs, dtype=torch.int32, device="cuda"),
    )
    decay = torch.full((_H,), 0.1, dtype=torch.float32, device="cuda")
    return seg_la_fwd(q, k, v, state, decay, meta, caches=scratch, cache_indices=units)


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestSegLaEntryStridedVerify(CustomTestCase):
    def test_matches_compact_state_and_scratch(self):
        torch.manual_seed(0)
        if torch.cuda.mem_get_info()[0] < 12 * 2**30:
            self.skipTest("needs 12 GiB of free device memory")
        # Request 0 reads slot 3 and writes unit 1; request 1 the reverse; request
        # 2 is padding (no slot), its scratch row the sink unit 0.
        slots = torch.tensor([3, 1, -1], dtype=torch.int32, device="cuda")
        units = torch.tensor([1, 3, 0], dtype=torch.int32, device="cuda")
        bs = slots.shape[0]
        q, k, v = (
            torch.randn(bs * _T, _H, _D, dtype=torch.bfloat16, device="cuda")
            for _ in range(3)
        )

        compact_state = torch.randn(_ROWS, _H, _D, _D, device="cuda")
        compact_scratch = torch.zeros(_ROWS, _T, _H, _D, _D, device="cuda")
        expected = _verify(q, k, v, compact_state, compact_scratch, slots, units)

        raw = torch.zeros(_ROWS * _ENTRY, dtype=torch.float32, device="cuda")
        state, scratch = _views(raw)
        self.assertGreater(state.storage_offset() + 3 * state.stride(0), 2**31)
        state.copy_(compact_state)
        out = _verify(q, k, v, state, scratch, slots, units)

        torch.testing.assert_close(out[: 2 * _T], expected[: 2 * _T], rtol=0, atol=0)
        for unit in (1, 3):
            torch.testing.assert_close(
                scratch[unit], compact_scratch[unit], rtol=0, atol=0
            )
        # The committed states are only read.
        torch.testing.assert_close(state, compact_state, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
