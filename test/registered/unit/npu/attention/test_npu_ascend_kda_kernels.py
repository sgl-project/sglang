"""Unit tests for Ascend KDA kernel and hybrid state update helpers."""

import sys
import types
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=9, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_kda_backend as kda_mod,
)
from sglang.srt.hardware_backend.npu.attention.ascend_kda_backend import (  # noqa: E402
    AscendKDAAttnBackend,
    AscendKDAHybridLinearAttnBackend,
    _AscendKDAExtendKernel,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (  # noqa: E402
    HybridLinearAttnBackend,
)


class TestAscendKDAExtendKernel(CustomTestCase):
    def _kernel_inputs(self, num_sequences=2, seq_len=6, heads=2, dim=4):
        q = torch.randn(seq_len, heads, dim)
        k = torch.randn(seq_len, heads, dim)
        v = torch.randn(seq_len, heads, dim)
        g = torch.randn(seq_len, heads)
        beta = torch.randn(seq_len, heads)
        ssm_states = torch.zeros(4, heads, dim, dim)
        return q, k, v, g, beta, ssm_states, num_sequences

    def _run(self, cache_indices, return_intermediate_states):
        (
            q,
            k,
            v,
            g,
            beta,
            ssm_states,
            num_sequences,
        ) = self._kernel_inputs()
        out = torch.zeros(6, 2, 4)
        final_state = torch.ones(num_sequences, 2, 4, 4)
        chunk_states = torch.zeros(2, 2, 4, 4)
        outputs = [out, final_state] + [None] * 8 + [chunk_states]
        query_start_loc = torch.tensor([0, 3, 6], dtype=torch.int32)
        with (
            patch.object(kda_mod, "l2norm_fwd", MagicMock(side_effect=lambda t: t)),
            patch.object(
                kda_mod, "chunk_kda_fwd", MagicMock(return_value=outputs)
            ) as fwd,
        ):
            result = _AscendKDAExtendKernel().extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=return_intermediate_states,
            )
        return result, fwd, ssm_states

    def test_extend_scatters_final_state_and_returns_out(self):
        result, fwd, ssm_states = self._run(
            torch.tensor([1, 2], dtype=torch.int32), False
        )
        out = result
        self.assertEqual(out.shape, (6, 2, 4))
        kwargs = fwd.call_args.kwargs
        self.assertEqual(kwargs["cu_seqlens"].dtype, torch.int64)
        self.assertEqual(kwargs["layout"], "BSND")
        self.assertFalse(kwargs["output_h"])
        # Both slots were written back.
        self.assertTrue(torch.equal(ssm_states[1], torch.ones(2, 4, 4)))
        self.assertTrue(torch.equal(ssm_states[0], torch.zeros(2, 4, 4)))

    def test_extend_skips_padded_slot_and_returns_states(self):
        result, fwd, ssm_states = self._run(
            torch.tensor([1, -1], dtype=torch.int32), True
        )
        out, chunk_states = result
        self.assertEqual(out.shape, (6, 2, 4))
        self.assertEqual(chunk_states.shape, (2, 2, 4, 4))
        self.assertTrue(fwd.call_args.kwargs["output_h"])
        # The -1 padded row is gathered from slot 0 but never written back.
        self.assertTrue(torch.equal(ssm_states[2], torch.zeros(2, 4, 4)))


class TestScatterHelpers(CustomTestCase):
    def test_scatter_tokens_to_dense(self):
        value = torch.tensor([[1.0], [2.0], [3.0]])
        indices = torch.tensor([2, 0, 1])
        dense = AscendKDAAttnBackend._scatter_tokens_to_dense(value, indices, 3)
        self.assertEqual(dense.shape, (3, 1))
        self.assertTrue(torch.equal(dense[:, 0], torch.tensor([2.0, 3.0, 1.0])))

    def test_scatter_gate_squeezes_leading_singleton(self):
        value = torch.tensor([[1.0, 2.0, 3.0]])
        indices = torch.tensor([1, 0, 2])
        dense = AscendKDAAttnBackend._scatter_gate_to_dense(value, indices, 3)
        self.assertEqual(dense.shape, (1, 3))
        self.assertTrue(torch.equal(dense, torch.tensor([[2.0, 1.0, 3.0]])))

    def test_scatter_gate_keeps_unbatched_shape(self):
        value = torch.tensor([1.0, 2.0, 3.0])
        indices = torch.tensor([0, 1, 2])
        dense = AscendKDAAttnBackend._scatter_gate_to_dense(value, indices, 3)
        self.assertEqual(dense.shape, (3,))
        self.assertTrue(torch.equal(dense, value))


class TestAscendKDAHybridLinearAttnBackend(CustomTestCase):
    def setUp(self):
        self.mamba_mod = types.ModuleType("sgl_kernel_npu.operators.mamba")
        setattr(self.mamba_mod, "causal_conv1d", MagicMock())
        setattr(self.mamba_mod, "conv_state_rollback", MagicMock())
        setattr(self.mamba_mod, "move_intermediate_cache", MagicMock())
        setattr(self.mamba_mod, "move_intermediate_cache_kda", MagicMock())
        setattr(self.mamba_mod, "speculative_state_scatter", MagicMock())
        patcher = patch.dict(
            sys.modules, {"sgl_kernel_npu.operators.mamba": self.mamba_mod}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _make_instance(
        self,
        *,
        supports_conv_snapshots,
        working,
        track=None,
        draft_token_num=3,
    ):
        linear_backend: Any = SimpleNamespace(
            supports_speculative_conv_state_snapshots=supports_conv_snapshots,
            state_pool=SimpleNamespace(
                get_speculative_mamba2_params_all_layers=lambda: SimpleNamespace(
                    conv=[torch.zeros(4, 4, 8)],
                    temporal=torch.zeros(4, 2, 4, 4),
                    # shape[2] is the speculative window (draft_token_num).
                    intermediate_ssm=torch.zeros(4, 1, draft_token_num, 2, 4, 4),
                    intermediate_conv_window=[torch.zeros(4, draft_token_num, 4, 8)],
                )
            ),
        )
        with patch.object(
            HybridLinearAttnBackend, "__init__", lambda self, *a, **k: None
        ):
            backend = AscendKDAHybridLinearAttnBackend(MagicMock(), linear_backend, [0])
        backend.linear_attn_backend = linear_backend
        backend.forward_state_slots = MagicMock(
            return_value=SimpleNamespace(working=working, track=track)
        )
        return backend

    def test_no_track_no_snapshots_rolls_back_working_only(self):
        backend = self._make_instance(
            supports_conv_snapshots=False, working=torch.tensor([0, 1])
        )
        backend.update_mamba_state_after_mtp_verify(
            torch.tensor([2, 1]), None, None, model=None
        )
        self.mamba_mod.conv_state_rollback.assert_called_once()
        # conv_state_rollback(conv_states, dst, last_steps, draft_token_num)
        self.assertEqual(self.mamba_mod.conv_state_rollback.call_args.args[3], 3)

    def test_track_without_snapshots_rolls_back_both(self):
        backend = self._make_instance(
            supports_conv_snapshots=False,
            working=torch.tensor([0, 1]),
            track=torch.tensor([2, 3]),
        )
        backend.update_mamba_state_after_mtp_verify(
            torch.tensor([2, 1]),
            torch.tensor([2, 3]),
            torch.tensor([1, 0]),
            model=None,
        )
        self.assertEqual(self.mamba_mod.conv_state_rollback.call_count, 2)

    def test_track_with_snapshots_scatters_and_moves(self):
        backend = self._make_instance(
            supports_conv_snapshots=True,
            working=torch.tensor([0, 1]),
            track=torch.tensor([2, 3]),
        )
        backend.update_mamba_state_after_mtp_verify(
            torch.tensor([2, 1]),
            torch.tensor([2, 3]),
            torch.tensor([1, 0]),
            model=None,
        )
        self.assertEqual(self.mamba_mod.speculative_state_scatter.call_count, 2)
        self.assertEqual(self.mamba_mod.move_intermediate_cache_kda.call_count, 2)
        self.mamba_mod.conv_state_rollback.assert_not_called()

    def test_explicit_state_slots_skip_forward_state_slots(self):
        backend = self._make_instance(
            supports_conv_snapshots=False, working=torch.tensor([0, 1])
        )
        state_slots = SimpleNamespace(
            working=torch.tensor([1, 0]), track=torch.tensor([2, 3])
        )
        backend.update_mamba_state_after_mtp_verify(
            torch.tensor([1, 0]),
            torch.tensor([2, 3]),
            torch.tensor([0, 1]),
            model=None,
            state_slots=state_slots,
        )
        backend.forward_state_slots.assert_not_called()

    def test_empty_working_slots_skip_rollback(self):
        backend = self._make_instance(
            supports_conv_snapshots=False,
            working=torch.tensor([], dtype=torch.int64),
        )
        backend.update_mamba_state_after_mtp_verify(
            torch.tensor([], dtype=torch.int64), None, None, model=None
        )
        self.mamba_mod.conv_state_rollback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
