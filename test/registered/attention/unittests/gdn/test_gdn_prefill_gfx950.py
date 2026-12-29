"""gfx950 Gluon GDN chunk prefill through ``TritonGDNKernel.extend``.

``TritonGDNKernel.extend`` takes the ported gfx950 Gluon chunk prefill in
``kernels/ops/attention/linear/gdn_prefill_gluon_gfx950.py`` (with its KDA helpers) under
``SGLANG_ROCM_GFX950_GDN_PREFILL`` and serves prefix-cache tracking with packed state
checkpoints. Each case compares the same inputs against the FLA chunk path (flag off).
"""

import itertools
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kernels import gdn_triton
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

_ON_GFX950 = is_hip() and torch.cuda.is_available() and is_gfx95_supported()
# Qwen3.8-Flash-Next GDN layer: 16 q/k heads, 48 v heads, K = V = 128, bf16 state pool.
_HQ, _HV, _D, _CHUNK = 16, 48, 128, 64
_LENS = [300, 1000, 64, 777, 512]
_POOL_ROWS = [3, 5, 1, 2, 6]
_POOL_SIZE = 8


def _inputs(seed, lens=_LENS):
    torch.manual_seed(seed)
    total = sum(lens)
    q = torch.randn(1, total, _HQ, _D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, total, _HQ, _D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, total, _HV, _D, device="cuda", dtype=torch.bfloat16) * 0.5
    g = -torch.nn.functional.softplus(torch.randn(1, total, _HV, device="cuda")) * 0.1
    beta = torch.sigmoid(torch.randn(1, total, _HV, device="cuda")).to(torch.bfloat16)
    pool = (torch.randn(_POOL_SIZE, _HV, _D, _D, device="cuda") * 0.05).to(
        torch.bfloat16
    )
    return q, k, v, g, beta, pool


def _extend(enabled, inputs, pool, lens=_LENS, **kwargs):
    q, k, v, g, beta, _ = inputs
    rows = torch.tensor(_POOL_ROWS[: len(lens)], device="cuda", dtype=torch.int32)
    cu = torch.tensor(
        [0, *itertools.accumulate(lens)], device="cuda", dtype=torch.int32
    )
    gdn_triton._gfx950_gdn_prefill_enabled.cache_clear()
    with envs.SGLANG_ROCM_GFX950_GDN_PREFILL.override(enabled):
        return gdn_triton.TritonGDNKernel().extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=pool,
            cache_indices=rows,
            query_start_loc=cu,
            **kwargs,
        )


def _relative_error(actual, expected):
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).abs().max() / expected.abs().max()).item()


@unittest.skipUnless(_ON_GFX950, "gfx950 GPU required")
class TestGDNPrefillGfx950(CustomTestCase):
    def tearDown(self):
        gdn_triton._gfx950_gdn_prefill_enabled.cache_clear()

    def test_prefill_matches_fla_and_updates_only_the_batch_rows(self):
        inputs = _inputs(seed=0)
        pool = inputs[-1]
        fla_pool, gfx950_pool = pool.clone(), pool.clone()
        fla_out = _extend(False, inputs, fla_pool)[0]
        gfx950_out, _, gfx950_checkpoints = _extend(True, inputs, gfx950_pool)
        self.assertIsNone(gfx950_checkpoints)
        self.assertLess(_relative_error(gfx950_out, fla_out), 1e-2)
        self.assertLess(
            _relative_error(gfx950_pool[_POOL_ROWS], fla_pool[_POOL_ROWS]), 1e-2
        )
        untouched = [row for row in range(_POOL_SIZE) if row not in _POOL_ROWS]
        self.assertTrue(torch.equal(gfx950_pool[untouched], pool[untouched]))

    def test_split_sequence_does_not_read_stale_lds(self):
        """A sequence walked in time groups matches FLA whatever an earlier prefill,
        here of NaN values, left in LDS."""
        from sglang.kernels.ops.attention.linear import (
            gdn_prefill_gluon_gfx950 as gluon,
        )

        # Only a split walk masks elements of whole chunks. The planner's choice
        # depends on the CU count: MI350P would not split this sequence.
        groups = 5
        summary = MagicMock()
        summary.__getitem__.side_effect = (
            gluon.gluon_gdn_chunk_prefill_summary_gfx950.__getitem__
        )
        lens = [7296]
        inputs = _inputs(seed=2, lens=lens)
        q, k, v, g, beta, pool = inputs
        fla_pool, gfx950_pool = pool.clone(), pool.clone()
        fla_out = _extend(False, inputs, fla_pool, lens=lens)[0]
        stale = (q, k, torch.full_like(v, torch.nan), g, beta, pool)
        with (
            patch.dict(gluon._WALK_CONFIG, groups=groups),
            patch.object(gluon, "gluon_gdn_chunk_prefill_summary_gfx950", summary),
        ):
            _extend(True, stale, pool.clone(), lens=lens)
            gfx950_out = _extend(True, inputs, gfx950_pool, lens=lens)[0]
        # Both prefills were split: one summary each, of every group but the last.
        grids = [call.args[0] for call in summary.__getitem__.call_args_list]
        self.assertEqual([grid[-1] for grid in grids], [groups - 1] * 2)
        self.assertLess(_relative_error(gfx950_out, fla_out), 1e-2)
        self.assertLess(_relative_error(gfx950_pool, fla_pool), 1e-2)

    def test_state_checkpoints_match_fla_chunk_states(self):
        inputs = _inputs(seed=1)
        fla_pool = inputs[-1].clone()
        fla_chunk_states = _extend(False, inputs, fla_pool)[2]
        counts = torch.tensor([length // _CHUNK for length in _LENS])
        cu_starts = torch.zeros(len(_LENS) + 1, dtype=torch.int64)
        cu_starts[1:] = counts.cumsum(0)
        checkpoints = _extend(
            True,
            inputs,
            inputs[-1].clone(),
            state_checkpoint_cu_starts=cu_starts.cuda(),
            num_state_checkpoints=int(cu_starts[-1]),
            state_checkpoint_every_n_tokens=_CHUNK,
        )[2]
        self.assertEqual(checkpoints.shape[1], int(cu_starts[-1]))
        num_chunks = [-(-length // _CHUNK) for length in _LENS]
        chunk_offsets = [0, *itertools.accumulate(num_chunks)]
        for seq, length in enumerate(_LENS):
            for j in range(length // _CHUNK):
                # Checkpoint j is the state after j + 1 chunks: FLA's state at the start
                # of the next chunk, or the final state when the sequence ends there.
                if j + 1 < num_chunks[seq]:
                    expected = fla_chunk_states[0, chunk_offsets[seq] + j + 1]
                else:
                    expected = fla_pool[_POOL_ROWS[seq]]
                actual = checkpoints[0, int(cu_starts[seq]) + j]
                self.assertLess(_relative_error(actual, expected), 1e-2)


class TestGDNPrefillGfx950Switch(CustomTestCase):
    def tearDown(self):
        gdn_triton._gfx950_gdn_prefill_enabled.cache_clear()

    def test_switch_off_keeps_fla_per_chunk_tracking(self):
        gdn_triton._gfx950_gdn_prefill_enabled.cache_clear()
        with envs.SGLANG_ROCM_GFX950_GDN_PREFILL.override(False):
            self.assertFalse(gdn_triton.TritonGDNKernel().uses_state_checkpoints)

    @unittest.skipUnless(_ON_GFX950, "gfx950 GPU required")
    def test_switch_on_uses_packed_checkpoints_on_gfx950(self):
        gdn_triton._gfx950_gdn_prefill_enabled.cache_clear()
        with envs.SGLANG_ROCM_GFX950_GDN_PREFILL.override(True):
            self.assertTrue(gdn_triton.TritonGDNKernel().uses_state_checkpoints)

    def test_instance_patch_pins_and_restores_the_switch(self):
        # test_gdn_prefill_graph.py pins the attribute on an instance with patch.object.
        gdn_triton._gfx950_gdn_prefill_enabled.cache_clear()
        with envs.SGLANG_ROCM_GFX950_GDN_PREFILL.override(False):
            kernel = gdn_triton.TritonGDNKernel()
            for pinned in (True, False):
                with patch.object(kernel, "uses_state_checkpoints", pinned):
                    self.assertIs(kernel.uses_state_checkpoints, pinned)
                self.assertFalse(kernel.uses_state_checkpoints)
            self.assertFalse(gdn_triton.TritonGDNKernel().uses_state_checkpoints)


if __name__ == "__main__":
    unittest.main()
