"""Unit tests for the Ascend KDA linear attention backend and kernels."""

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

register_npu_ci(est_time=10, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_kda_backend as kda_mod,
)
from sglang.srt.hardware_backend.npu.attention.ascend_kda_backend import (  # noqa: E402
    AscendKDAAttnBackend,
    AscendKDAHybridLinearAttnBackend,
    _AscendKDAExtendKernel,
    scatter_final_ssm_state,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (  # noqa: E402
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.kda_backend import (  # noqa: E402
    KDAAttnBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


class _Dispatcher:
    def __init__(self, packed=False):
        self.supports_packed_decode = packed
        self.decode = MagicMock(return_value=torch.zeros(6, 2, 4))
        self.packed_decode = MagicMock(return_value=torch.zeros(2, 2, 4))
        self.extend = MagicMock(return_value=torch.zeros(6, 2, 4))
        self.extend_kernel = MagicMock()


def _make_layer(**overrides) -> Any:
    layer = SimpleNamespace(
        layer_id=0,
        conv_weights=torch.randn(24, 4),
        bias=torch.randn(24),
        q_dim=8,
        k_dim=8,
        v_dim=8,
        num_q_heads=2,
        head_q_dim=4,
        num_k_heads=2,
        head_k_dim=4,
        num_v_heads=2,
        head_v_dim=4,
        A_log=torch.randn(2),
        dt_bias=torch.randn(2),
        lower_bound=None,
    )
    for key, value in overrides.items():
        setattr(layer, key, value)
    return layer


def _make_layer_cache():
    return SimpleNamespace(
        conv=[torch.zeros(4, 4, 24)],
        temporal=torch.zeros(4, 2, 4, 4),
        intermediate_ssm=torch.zeros(4, 1, 3, 2, 4, 4),
        # ReplaySSM buffers passed straight through by packed decode.
        replayssm_d=torch.zeros(4, 2, 4),
        replayssm_k=torch.zeros(4, 2, 4),
        replayssm_g=torch.zeros(4, 2),
    )


def _make_metadata(**overrides) -> Any:
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        mamba_cache_indices=torch.tensor([0, 1], dtype=torch.int32),
        has_mamba_track_mask=False,
        track_conv_indices=None,
        conv_states_mask_indices=None,
        track_ssm_h_src=None,
    )
    for key, value in overrides.items():
        setattr(metadata, key, value)
    return metadata


def _make_backend(dispatcher=None, layer_cache=None):
    backend = object.__new__(AscendKDAAttnBackend)
    backend.kernel_dispatcher = dispatcher or _Dispatcher()
    backend.forward_metadata = _make_metadata()
    backend.verify_intermediate_state_indices = torch.arange(8, dtype=torch.int32)
    backend.conv_states_shape = torch.Size((4, 24, 4))
    backend.state_layer_cache = MagicMock(
        return_value=layer_cache or _make_layer_cache()
    )
    backend._track_mamba_state_decode = MagicMock()
    backend._track_mamba_state_extend = MagicMock()
    return backend


class TestInit(CustomTestCase):
    def test_conv_shape_is_transposed_and_extend_kernel_installed(self):
        conv = torch.zeros(2, 3, 5)
        dispatcher = _Dispatcher()
        model_runner: Any = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(
                mamba_pool=SimpleNamespace(
                    mamba_cache=SimpleNamespace(conv=[conv]),
                )
            )
        )

        def _base_init(self, model_runner):
            self.kernel_dispatcher = dispatcher

        with patch.object(KDAAttnBackend, "__init__", _base_init):
            backend = AscendKDAAttnBackend(model_runner)

        self.assertEqual(backend.conv_states_shape, torch.Size((2, 5, 3)))
        self.assertIsInstance(
            backend.kernel_dispatcher.extend_kernel, _AscendKDAExtendKernel
        )


class TestGetConvWeightsT(CustomTestCase):
    def test_transposes_and_casts_once(self):
        backend = _make_backend()
        layer = _make_layer()
        first = backend._get_conv_weights_t(layer, torch.bfloat16)
        second = backend._get_conv_weights_t(layer, torch.bfloat16)
        self.assertIs(first, second)
        self.assertEqual(first.shape, (4, 24))
        self.assertEqual(first.dtype, torch.bfloat16)
        self.assertTrue(
            torch.equal(first, layer.conv_weights.transpose(0, 1).bfloat16())
        )


class TestForwardDecode(CustomTestCase):
    def test_packed_decode_branch(self):
        dispatcher = _Dispatcher(packed=True)
        backend = _make_backend(dispatcher)
        layer = _make_layer()
        with patch.object(
            kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(2, 24))
        ):
            out = backend.forward_decode(
                layer,
                SimpleNamespace(batch_size=2),
                torch.zeros(2, 24),
                torch.zeros(2),
                torch.zeros(2),
            )
        self.assertEqual(out.shape, (2, 2, 4))
        kwargs = dispatcher.packed_decode.call_args.kwargs
        self.assertEqual(kwargs["num_v_heads"], 2)
        self.assertEqual(kwargs["head_v_dim"], 4)
        backend._track_mamba_state_decode.assert_called_once()
        # The layer id is forwarded for the fused per-layer track launch.
        self.assertEqual(
            backend._track_mamba_state_decode.call_args.args[-1],
            layer.layer_id,
        )

    def test_packed_decode_requires_one_token_per_sequence(self):
        dispatcher = _Dispatcher(packed=True)
        backend = _make_backend(dispatcher)
        with (
            patch.object(
                kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(3, 24))
            ),
            self.assertRaises(AssertionError),
        ):
            backend.forward_decode(
                _make_layer(),
                SimpleNamespace(batch_size=2),
                torch.zeros(3, 24),
                torch.zeros(3),
                torch.zeros(3),
            )

    def test_unpacked_decode_splits_and_views(self):
        dispatcher = _Dispatcher(packed=False)
        backend = _make_backend(dispatcher)
        with patch.object(
            kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(2, 24))
        ):
            out = backend.forward_decode(
                _make_layer(),
                SimpleNamespace(batch_size=2),
                torch.zeros(2, 24),
                torch.zeros(2),
                torch.zeros(2),
            )
        self.assertEqual(out.shape, (6, 2, 4))
        kwargs = dispatcher.decode.call_args.kwargs
        self.assertEqual(kwargs["q"].shape, (1, 2, 2, 4))
        self.assertEqual(kwargs["k"].shape, (1, 2, 2, 4))


class TestPrepareExtendGateInputs(CustomTestCase):
    def setUp(self):
        self.backend = _make_backend()
        self.layer = _make_layer()

    def test_3d_gate_is_unflattened(self):
        with patch.object(
            kda_mod, "fused_kda_gate", MagicMock(return_value=torch.zeros(6, 2))
        ) as gate:
            g, beta, a_log, dt_bias = self.backend._prepare_extend_gate_inputs(
                self.layer, torch.randn(6, 2, 4), torch.zeros(6, 2)
            )
        self.assertEqual(g.shape, (6, 2))
        self.assertEqual(gate.call_args.args[0].shape, (6, 2, 4))
        self.assertIsNone(a_log)
        self.assertIsNone(dt_bias)
        self.assertTrue(torch.all(beta > 0) and torch.all(beta < 1))

    def test_2d_gate_is_used_as_is(self):
        with patch.object(
            kda_mod, "fused_kda_gate", MagicMock(return_value=torch.zeros(6, 2))
        ) as gate:
            self.backend._prepare_extend_gate_inputs(
                self.layer, torch.randn(6, 8), torch.zeros(6, 2)
            )
        # A 2D gate is not unflattened; flatten(-2) collapses both dims.
        self.assertEqual(gate.call_args.args[0].numel(), 48)


class TestForwardExtend(CustomTestCase):
    def _forward_batch(self, mode, **overrides) -> Any:
        forward_batch = SimpleNamespace(
            forward_mode=mode,
            extend_prefix_lens=torch.tensor([0, 1]),
            extend_seq_lens_cpu=[3, 3],
        )
        for key, value in overrides.items():
            setattr(forward_batch, key, value)
        return forward_batch

    def test_target_verify_delegates(self):
        backend = _make_backend()
        backend._forward_target_verify = MagicMock(return_value="verify_out")
        out = backend.forward_extend(
            _make_layer(),
            self._forward_batch(ForwardMode.TARGET_VERIFY),
            torch.zeros(6, 24),
            torch.zeros(6),
            torch.zeros(6),
        )
        self.assertEqual(out, "verify_out")
        backend._forward_target_verify.assert_called_once()

    def test_missing_prefix_lens_raises(self):
        backend = _make_backend()
        forward_batch = self._forward_batch(ForwardMode.EXTEND, extend_prefix_lens=None)
        with self.assertRaises(RuntimeError):
            backend.forward_extend(
                _make_layer(),
                forward_batch,
                torch.zeros(6, 24),
                torch.zeros(6),
                torch.zeros(6),
            )

    def test_prefill_without_track(self):
        backend = _make_backend()
        with (
            patch.object(
                kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
            ) as conv,
            patch.object(
                kda_mod, "fused_kda_gate", MagicMock(return_value=torch.zeros(6, 2))
            ),
        ):
            out = backend.forward_extend(
                _make_layer(),
                self._forward_batch(ForwardMode.EXTEND),
                torch.zeros(6, 24),
                torch.zeros(6, 8),
                torch.zeros(6, 8),
            )
        self.assertEqual(out.shape, (6, 2, 4))
        self.assertEqual(conv.call_args.kwargs["run_mode"], 0)
        backend._track_mamba_state_extend.assert_not_called()

    def test_prefill_with_track_returns_states(self):
        backend = _make_backend()
        backend.forward_metadata = _make_metadata(
            has_mamba_track_mask=True,
            track_conv_indices=torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]),
            conv_states_mask_indices=torch.tensor([0, 1]),
        )
        backend.kernel_dispatcher.extend.return_value = (
            torch.zeros(6, 2, 4),
            torch.zeros(2, 2, 4, 4),
        )
        with (
            patch.object(
                kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
            ),
            patch.object(
                kda_mod, "fused_kda_gate", MagicMock(return_value=torch.zeros(6, 2))
            ),
        ):
            out = backend.forward_extend(
                _make_layer(),
                self._forward_batch(ForwardMode.EXTEND),
                torch.zeros(6, 24),
                torch.zeros(6, 8),
                torch.zeros(6, 8),
            )
        self.assertEqual(out.shape, (6, 2, 4))
        kwargs = backend.kernel_dispatcher.extend.call_args.kwargs
        self.assertTrue(kwargs["return_intermediate_states"])
        backend._track_mamba_state_extend.assert_called_once()

    def test_prefill_with_empty_track_ssm_h_src_skips_intermediate_states(self):
        backend = _make_backend()
        empty_h_src = torch.empty(0, dtype=torch.long)
        backend.forward_metadata = _make_metadata(
            has_mamba_track_mask=True,
            track_conv_indices=torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]),
            conv_states_mask_indices=torch.tensor([0, 1]),
            track_ssm_h_src=empty_h_src,
        )
        expected_out = torch.zeros(6, 2, 4)
        backend.kernel_dispatcher.extend.return_value = expected_out
        with (
            patch.object(
                kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
            ),
            patch.object(
                kda_mod, "fused_kda_gate", MagicMock(return_value=torch.zeros(6, 2))
            ),
        ):
            out = backend.forward_extend(
                _make_layer(),
                self._forward_batch(ForwardMode.EXTEND),
                torch.zeros(6, 24),
                torch.zeros(6, 8),
                torch.zeros(6, 8),
            )
        self.assertIs(out, expected_out)
        kwargs = backend.kernel_dispatcher.extend.call_args.kwargs
        self.assertFalse(kwargs["return_intermediate_states"])
        self.assertIs(kwargs["track_ssm_h_src"], empty_h_src)
        backend._track_mamba_state_extend.assert_called_once()
        self.assertIsNone(backend._track_mamba_state_extend.call_args.args[1])

    def test_prefill_with_nonempty_track_ssm_h_src_requests_intermediate_states(self):
        backend = _make_backend()
        h_src = torch.tensor([1], dtype=torch.long)
        backend.forward_metadata = _make_metadata(
            has_mamba_track_mask=True,
            track_conv_indices=torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]),
            conv_states_mask_indices=torch.tensor([0, 1]),
            track_ssm_h_src=h_src,
        )
        expected_out = torch.zeros(6, 2, 4)
        expected_h = torch.zeros(2, 2, 4, 4)
        backend.kernel_dispatcher.extend.return_value = (expected_out, expected_h)
        with (
            patch.object(
                kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
            ),
            patch.object(
                kda_mod, "fused_kda_gate", MagicMock(return_value=torch.zeros(6, 2))
            ),
        ):
            out = backend.forward_extend(
                _make_layer(),
                self._forward_batch(ForwardMode.EXTEND),
                torch.zeros(6, 24),
                torch.zeros(6, 8),
                torch.zeros(6, 8),
            )
        self.assertIs(out, expected_out)
        kwargs = backend.kernel_dispatcher.extend.call_args.kwargs
        self.assertTrue(kwargs["return_intermediate_states"])
        self.assertIs(kwargs["track_ssm_h_src"], h_src)
        backend._track_mamba_state_extend.assert_called_once()
        self.assertIs(backend._track_mamba_state_extend.call_args.args[1], expected_h)


class TestForwardTargetVerify(CustomTestCase):
    def _backend(self, include_intermediate: bool = True):
        layer_cache = _make_layer_cache()
        layer_cache.intermediate_ssm = MagicMock() if include_intermediate else None
        backend = _make_backend(layer_cache=layer_cache)
        return backend

    def _forward_batch(self, ragged_layout=None) -> Any:
        return SimpleNamespace(
            spec_info=SimpleNamespace(draft_token_num=3),
            ragged_verify_layout=ragged_layout,
        )

    def _patches(self, out):
        return (
            patch.object(
                kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
            ),
            patch.object(
                kda_mod, "fused_kda_gate", MagicMock(return_value=torch.zeros(6, 2))
            ),
            patch.object(kda_mod, "kda_target_verify", MagicMock(return_value=out)),
        )

    def test_empty_verify_returns_empty_output_without_state_access(self):
        backend = self._backend(include_intermediate=False)
        backend.state_layer_cache = MagicMock(
            side_effect=AssertionError("empty verify must not access state")
        )
        inputs = torch.empty((0, 24), dtype=torch.bfloat16)
        result = backend._forward_target_verify(
            _make_layer(), self._forward_batch(), inputs, torch.empty(0), torch.empty(0)
        )
        self.assertEqual(result.shape, (1, 0, 2, 4))
        self.assertEqual(result.dtype, inputs.dtype)
        self.assertEqual(result.device, inputs.device)
        backend.state_layer_cache.assert_not_called()

    def test_missing_intermediate_state_raises(self):
        backend = self._backend(include_intermediate=False)
        with self.assertRaises(RuntimeError):
            backend._forward_target_verify(
                _make_layer(),
                self._forward_batch(),
                torch.zeros(6, 24),
                torch.zeros(6),
                torch.zeros(6),
            )

    def test_dense_layout_returns_kernel_output(self):
        backend = self._backend()
        out = torch.zeros(1, 6, 2, 4)
        p1, p2, p3 = self._patches(out)
        with p1, p2, p3 as kernel:
            result = backend._forward_target_verify(
                _make_layer(),
                self._forward_batch(),
                torch.zeros(6, 24),
                # 3D gate exercises the unflatten branch.
                torch.zeros(1, 6, 8),
                torch.zeros(6, 8),
            )
        self.assertIs(result, out)
        kwargs = kernel.call_args.kwargs
        self.assertTrue(kwargs["gates_are_preactivated"])
        self.assertEqual(kwargs["cache_steps"], 3)

    def test_ragged_layout_gathers_dense_indices(self):
        backend = self._backend()
        out = torch.zeros(1, 6, 2, 4)
        indices = torch.tensor([0, 1, 2, 3, 4, 5])
        p1, p2, p3 = self._patches(out)
        with (
            p1,
            p2,
            p3,
            patch.object(
                kda_mod,
                "ragged_verify_dense_scatter_indices",
                MagicMock(return_value=indices),
            ),
        ):
            result = backend._forward_target_verify(
                _make_layer(),
                self._forward_batch(ragged_layout="layout"),
                torch.zeros(6, 24),
                torch.zeros(6, 8),
                torch.zeros(6, 8),
            )
        self.assertEqual(result.shape, (1, 6, 2, 4))
        self.assertTrue(torch.equal(result, torch.zeros(1, 6, 2, 4)))


class TestAscendKDAPrefillPlan(CustomTestCase):
    def _init(self, lengths, *, split=None, mode=ForwardMode.EXTEND):
        backend = _make_backend()
        batch = SimpleNamespace(
            forward_mode=mode,
            extend_seq_lens_cpu=lengths,
            tbo_parent_token_range=split,
        )
        with patch.object(KDAAttnBackend, "init_forward_metadata"):
            backend.init_forward_metadata(batch)
        return backend.forward_metadata.kda_prefill_plan

    def test_plan_is_per_forward_and_skips_unsupported_batches(self):
        prepare = MagicMock(side_effect=lambda ref, lengths: object())
        with patch.object(kda_mod, "torch") as api:
            api.classes.npu.KdaPrefillPlan = prepare
            first = self._init([3, 3])
            second = self._init([2, 4])
            self.assertIsNot(first, second)
            self.assertIsNone(self._init([6]))
            self.assertIsNone(self._init(None))
            self.assertIsNone(self._init([1, 2, 3]))
            self.assertIsNone(self._init([3, 3], split=(0, 6)))
            self.assertIsNone(self._init([3, 3], mode=ForwardMode.TARGET_VERIFY))
            self.assertEqual(prepare.call_count, 2)
            self.assertEqual(prepare.call_args.args[1], [2, 4])
            api.ops.npu = SimpleNamespace()
            self.assertIsNone(self._init([3, 3]))

    def test_prepared_extend_reuses_plan_and_preserves_checkpoints(self):
        plan = object()
        q = torch.randn(1, 6, 2, 4)
        states = torch.zeros(4, 2, 4, 4)
        final = torch.ones(2, 2, 4, 4)
        h = torch.randn(1, 2, 2, 4, 4)
        prepared = MagicMock(return_value=(q, final, h))
        with (
            patch.object(kda_mod, "l2norm_fwd", side_effect=lambda t: t),
            patch.object(kda_mod, "chunk_kda_fwd") as legacy,
            patch.object(
                torch.ops.npu, "chunk_kda_fwd_prepared", prepared, create=True
            ),
        ):
            for _ in range(2):
                out, checkpoints = _AscendKDAExtendKernel().extend(
                    q,
                    q,
                    q,
                    q.float(),
                    torch.randn(1, 6, 2),
                    ssm_states=states,
                    cache_indices=torch.tensor([1, -1]),
                    query_start_loc=torch.tensor([0, 2, 6]),
                    return_intermediate_states=True,
                    prefill_plan=plan,
                )
                self.assertIs(out, q)
                self.assertIs(checkpoints, h)
                self.assertIs(prepared.call_args.args[6], plan)
        legacy.assert_not_called()
        self.assertEqual(prepared.call_count, 2)
        self.assertTrue(torch.equal(states[1], final[0]))
        self.assertEqual(torch.count_nonzero(states[[0, 2, 3]]).item(), 0)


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

    def test_single_sequence_extend_passes_none_cu_seqlens(self):
        q = torch.randn(1, 6, 2, 4)
        k = torch.randn(1, 6, 2, 4)
        v = torch.randn(1, 6, 2, 4)
        g = torch.randn(1, 6, 2, 4)
        beta = torch.randn(1, 6, 2)
        ssm_states = torch.zeros(4, 2, 4, 4).transpose(-1, -2)
        final_state = torch.ones(1, 2, 4, 4)
        outputs = [torch.zeros(1, 6, 2, 4), final_state] + [None] * 8 + [None]
        query_start_loc = torch.tensor([0, 6], dtype=torch.int32)
        cache_indices = torch.tensor([2], dtype=torch.int32)
        with (
            patch.object(kda_mod, "l2norm_fwd", MagicMock(side_effect=lambda t: t)),
            patch.object(
                kda_mod, "chunk_kda_fwd", MagicMock(return_value=outputs)
            ) as fwd,
        ):
            _AscendKDAExtendKernel().extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=False,
            )
        self.assertIsNone(fwd.call_args.kwargs["cu_seqlens"])
        self.assertTrue(torch.equal(ssm_states[2], torch.ones(2, 4, 4)))

    def test_extend_empty_and_nonempty_track_ssm_h_src_toggle_output_h(self):
        q, k, v, g, beta, ssm_states, num_sequences = self._kernel_inputs()
        out = torch.zeros(6, 2, 4)
        final_state = torch.ones(num_sequences, 2, 4, 4)
        h = torch.zeros(2, 2, 4, 4)
        query_start_loc = torch.tensor([0, 3, 6], dtype=torch.int32)
        cache_indices = torch.tensor([1, 2], dtype=torch.int32)
        plan = object()

        with (
            patch.object(kda_mod, "l2norm_fwd", side_effect=lambda t: t),
            patch.object(
                kda_mod,
                "chunk_kda_fwd",
                MagicMock(return_value=[out, final_state] + [None] * 8 + [None]),
            ) as fwd,
            patch.object(
                torch.ops.npu,
                "chunk_kda_fwd_prepared",
                MagicMock(return_value=(out, final_state, None)),
                create=True,
            ) as prepared,
        ):
            res_out, res_h = _AscendKDAExtendKernel().extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=True,
                track_ssm_h_src=torch.empty(0, dtype=torch.long),
            )
            self.assertIs(res_out, out)
            self.assertIsNone(res_h)
            self.assertFalse(fwd.call_args.kwargs["output_h"])

            res_out, res_h = _AscendKDAExtendKernel().extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=True,
                prefill_plan=plan,
                track_ssm_h_src=torch.empty(0, dtype=torch.long),
            )
            self.assertIs(res_out, out)
            self.assertIsNone(res_h)
            self.assertFalse(prepared.call_args.args[8])

        with (
            patch.object(kda_mod, "l2norm_fwd", side_effect=lambda t: t),
            patch.object(
                kda_mod,
                "chunk_kda_fwd",
                MagicMock(return_value=[out, final_state] + [None] * 8 + [h]),
            ) as fwd,
            patch.object(
                torch.ops.npu,
                "chunk_kda_fwd_prepared",
                MagicMock(return_value=(out, final_state, h)),
                create=True,
            ) as prepared,
        ):
            res_out, res_h = _AscendKDAExtendKernel().extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=True,
                track_ssm_h_src=torch.tensor([0], dtype=torch.long),
            )
            self.assertIs(res_out, out)
            self.assertIs(res_h, h)
            self.assertTrue(fwd.call_args.kwargs["output_h"])

            res_out, res_h = _AscendKDAExtendKernel().extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=True,
                prefill_plan=plan,
                track_ssm_h_src=torch.tensor([0], dtype=torch.long),
            )
            self.assertIs(res_out, out)
            self.assertIs(res_h, h)
            self.assertTrue(prepared.call_args.args[8])


class TestScatterFinalSSMState(CustomTestCase):
    def test_cpu_fallback_respects_transposed_strides_and_skips_padding(self):
        ssm_states = torch.zeros((4, 2, 5, 3), dtype=torch.bfloat16).transpose(-1, -2)
        final_state = torch.arange(2 * 2 * 3 * 5, dtype=torch.float32).reshape(
            2, 2, 3, 5
        )
        scatter_final_ssm_state(
            ssm_states,
            final_state,
            torch.tensor([3, -1], dtype=torch.int64),
        )
        torch.testing.assert_close(ssm_states[3], final_state[0].to(torch.bfloat16))
        self.assertTrue(torch.equal(ssm_states[0], torch.zeros_like(ssm_states[0])))

    def test_npu_dispatches_triton_kernel_with_real_strides(self):
        ssm_states = MagicMock()
        ssm_states.device = SimpleNamespace(type="npu")
        ssm_states.stride.return_value = (128, 32, 1, 8)
        final_state = MagicMock()
        final_state.numel.return_value = 2 * 4 * 128 * 128
        final_state.shape = (2, 4, 128, 128)
        final_state.stride.return_value = (65536, 16384, 128, 1)
        source_indices = torch.tensor([5, -1], dtype=torch.int64)

        launcher = MagicMock()
        kernel_mock = MagicMock()
        kernel_mock.__getitem__.return_value = launcher

        with patch.object(kda_mod, "_scatter_final_ssm_state_kernel", kernel_mock):
            scatter_final_ssm_state(ssm_states, final_state, source_indices)

        kernel_mock.__getitem__.assert_called_once_with((2, 4))
        launcher.assert_called_once()
        args = launcher.call_args.args
        kwargs = launcher.call_args.kwargs
        self.assertEqual(args[3:7], (128, 32, 1, 8))
        self.assertEqual(args[7:11], (65536, 16384, 128, 1))
        self.assertEqual(args[11:13], (128, 128))
        self.assertEqual(kwargs["BLOCK_K"], 128)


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
        conv_states = torch.arange(2 * 4 * 8, dtype=torch.bfloat16).reshape(2, 4, 8)
        expected_working0 = conv_states[:, 0].clone()
        expected_track3 = conv_states[:, 3].clone()
        backend = self._make_instance(
            supports_conv_snapshots=False,
            working=torch.tensor([0, 1]),
            track=torch.tensor([2, 3]),
        )
        backend.linear_attn_backend.state_pool.get_speculative_mamba2_params_all_layers = (
            lambda: SimpleNamespace(
                conv=[conv_states],
                temporal=torch.zeros(2, 4, 2, 4, 4),
                intermediate_ssm=torch.zeros(2, 2, 3, 2, 4, 4),
                intermediate_conv_window=[torch.zeros(2, 2, 3, 8)],
            )
        )
        backend.update_mamba_state_after_mtp_verify(
            torch.tensor([2, 1]),
            torch.tensor([2, 3]),
            torch.tensor([1, -1]),
            model=None,
        )
        self.assertEqual(self.mamba_mod.conv_state_rollback.call_count, 2)
        torch.testing.assert_close(conv_states[:, 2], expected_working0)
        torch.testing.assert_close(conv_states[:, 3], expected_track3)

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
