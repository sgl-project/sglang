"""Padding-safety invariants of the KDA fused-accept verify index builder.

``build_fused_accept_indices`` produces the scratch-row-indexed ``[N, T]``
``ssm_state_indices`` and the per-row ``num_accepted_tokens`` gather that
flashinfer ``recurrent_kda`` consumes in fused-accept mode. The kernel's
padding contract is: a row is inactive iff its raw index is negative. Padded
sglang rows carry scratch row 0 (eager) or mamba slot ``-1`` (cuda graph), so
EVERY derived index ``-1 * scratch_pitch + step`` must stay negative for all
``step < draft_token_num <= scratch_pitch`` -- an arithmetic reorder (e.g. adding the step before
the multiply) would silently activate padded rows and corrupt neighbor state.
The nat gather must stay in-bounds and keep real rows' accept lengths intact;
the stored count is zero-based and the kernel seeds from step ``nat - 1``,
so ``nat = count + 1`` is clamped to ``[1, T]``.

CPU tensors only -- the invariants are pure index arithmetic.
"""

import unittest

import torch

from sglang.srt.layers.attention.linear.kernels.kda_flashinfer import (
    build_fused_accept_indices,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=11, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")


class TestBuildFusedAcceptIndices(CustomTestCase):
    def test_real_rows_address_their_scratch_rows(self):
        """Indices follow the request row, never the mamba slot, which can be
        larger than the scratch (``--max-mamba-cache-size``)."""
        for scratch_steps, draft_token_num in ((4, 4), (8, 4), (33, 33)):
            rows = torch.tensor([1, 3, 7], dtype=torch.int64)
            slots = torch.tensor([40, 12, 95], dtype=torch.int32)
            pool = torch.tensor([0, 0, 1, 3, 0, 0, 0, 2], dtype=torch.int32)
            indices, nat = build_fused_accept_indices(
                scratch_rows=rows,
                slots=slots,
                scratch_pitch=scratch_steps,
                draft_token_num=draft_token_num,
                accept_count=pool,
            )
            self.assertEqual(indices.shape, (3, draft_token_num))
            self.assertEqual(indices.dtype, torch.int32)
            step = torch.arange(draft_token_num, dtype=torch.int32)
            expected = rows.to(torch.int32)[:, None] * scratch_steps + step[None, :]
            self.assertTrue(torch.equal(indices, expected))
            self.assertEqual(nat.dtype, torch.int32)
            self.assertEqual(nat.tolist(), [1, 4, 3])

    def test_padded_rows_stay_fully_negative(self):
        """Both padding forms: graph replay (slot -1) and eager padding (request
        row 0 with the reserved slot 0, which a slot-sign test misses)."""
        # T == scratch_steps is the tight case: the largest step must still
        # land below zero.
        for scratch_steps, draft_token_num in ((4, 4), (8, 8), (8, 4), (33, 33)):
            rows = torch.tensor([2, 0, 5, 3, 0], dtype=torch.int64)
            slots = torch.tensor([9, -1, 11, -1, 0], dtype=torch.int32)
            pool = torch.full((8,), 3, dtype=torch.int32)
            indices, nat = build_fused_accept_indices(
                scratch_rows=rows,
                slots=slots,
                scratch_pitch=scratch_steps,
                draft_token_num=draft_token_num,
                accept_count=pool,
            )
            padded = torch.tensor([False, True, False, True, True])
            self.assertTrue(
                (indices[padded] < 0).all(),
                f"padded row leaked a non-negative index "
                f"({scratch_steps=}, {draft_token_num=}): {indices.tolist()}",
            )
            self.assertTrue((indices[~padded] >= 0).all())
            self.assertEqual(nat.shape[0], 5)

    def test_nat_is_clamped_to_the_draft_window(self):
        """The kernel seeds from step ``nat - 1`` of a ``[T]`` row; a stray
        stored count must not index outside it."""
        rows = torch.tensor([1, 2, 3, 0], dtype=torch.int64)
        slots = torch.tensor([1, 2, 3, 0], dtype=torch.int32)
        pool = torch.tensor([-5, -1, 1, 99], dtype=torch.int32)
        _, nat = build_fused_accept_indices(
            scratch_rows=rows,
            slots=slots,
            scratch_pitch=4,
            draft_token_num=4,
            accept_count=pool,
        )
        self.assertEqual(nat.tolist(), [1, 2, 4, 1])

    def test_nonzero_padding_row_stays_inactive_and_off_unit_zero(self):
        """Under unified memory, the request sub-pool's padding unit is > 0
        (past other sub-pools' unit 0): rows at or below ``padding_row`` must
        yield negative indices and read ``accept_count[padding_row]`` rather
        than unit 0."""
        rows = torch.tensor([5, 2, 7, 2, 0, -1], dtype=torch.int32)
        slots = torch.tensor([9, 0, 11, -1, 0, 0], dtype=torch.int32)
        pool = torch.tensor([99, 99, 0, 0, 0, 1, 0, 2], dtype=torch.int32)
        for pad in (2, torch.tensor([2], dtype=torch.int32), torch.tensor(2)):
            indices, nat = build_fused_accept_indices(
                scratch_rows=rows,
                slots=slots,
                scratch_pitch=4,
                draft_token_num=4,
                accept_count=pool,
                padding_row=pad,
            )
            padded = torch.tensor([False, True, False, True, True, True])
            self.assertTrue((indices[padded] < 0).all())
            self.assertTrue((indices[~padded] >= 0).all())
            self.assertEqual(nat.tolist(), [2, 1, 3, 1, 1, 1])


class TestFusedAcceptPerForwardCache(CustomTestCase):
    """The verify indices are built once per forward and shared by every KDA
    layer. That sharing is only sound while the cache dies with the forward: a
    cache that outlived it would seed the next batch from the previous batch's
    request rows, which is a silent wrong-state bug (no shape or index error).
    """

    @staticmethod
    def _build(rows, pool_values, draft_token_num=4, scratch_steps=4):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return build_fused_accept_indices(
            scratch_rows=torch.tensor(rows, dtype=torch.int64, device=device),
            slots=torch.tensor(rows, dtype=torch.int32, device=device),
            scratch_pitch=scratch_steps,
            draft_token_num=draft_token_num,
            accept_count=torch.tensor(pool_values, dtype=torch.int32, device=device),
        )

    def test_shared_build_matches_a_per_layer_build(self):
        """What every layer reuses must equal what it would have built itself."""
        pool = [0] * 8
        pool[3], pool[5] = 1, 3
        first_idx, first_nat = self._build([3, 5], pool)
        second_idx, second_nat = self._build([3, 5], pool)
        self.assertTrue(torch.equal(first_idx, second_idx))
        self.assertTrue(torch.equal(first_nat, second_nat))

    def test_a_different_batch_builds_different_rows(self):
        """Guards the staleness mode: reusing a previous forward's tensor would
        address the previous forward's rows, and the values must differ so the
        cache-reset is observable rather than accidentally correct."""
        pool = [0] * 8
        pool[3], pool[5], pool[6] = 1, 3, 2
        idx_a, nat_a = self._build([3, 5], pool)
        idx_b, nat_b = self._build([6, 5], pool)
        self.assertFalse(torch.equal(idx_a, idx_b))
        self.assertFalse(torch.equal(nat_a, nat_b))

    def test_metadata_starts_uncached(self):
        """A forward's metadata must arrive with no indices carried over: the
        backend keys 'build once' on these being None."""
        from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata

        metadata = ForwardMetadata(
            query_start_loc=torch.zeros(2, dtype=torch.int32),
            mamba_cache_indices=torch.zeros(1, dtype=torch.int32),
        )
        self.assertIsNone(metadata.fused_accept_state_indices)
        self.assertIsNone(metadata.fused_accept_num_accepted)


if __name__ == "__main__":
    unittest.main()
