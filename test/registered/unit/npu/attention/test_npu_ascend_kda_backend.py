"""Unit tests for the Ascend KDA linear attention backend and kernels."""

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
    _AscendKDAExtendKernel,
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
        self.extend_kernel.flash_kda = None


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
    backend.track_mamba_state_decode = MagicMock()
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
        backend.track_mamba_state_decode.assert_called_once()
        # The layer id is forwarded for the fused per-layer track launch.
        self.assertEqual(
            backend.track_mamba_state_decode.call_args.args[-1],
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


class TestForwardExtend(CustomTestCase):
    def _forward_batch(self, mode, **overrides) -> Any:
        forward_batch = SimpleNamespace(
            forward_mode=mode,
            extend_prefix_lens=torch.tensor([0, 1]),
            extend_seq_lens_cpu=[3, 3],
            tbo_parent_token_range=None,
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
        with patch.object(
            kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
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
        with patch.object(
            kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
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

    def test_prefill_forwards_total_chunks_only_when_token_count_matches(self):
        qsl_i64 = torch.tensor([0, 3, 6], dtype=torch.int64)
        backend = _make_backend()
        backend.forward_metadata = _make_metadata(
            query_start_loc_i64=qsl_i64,
            kda_total_chunks=2,
            kda_total_tokens=6,
        )
        with patch.object(
            kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
        ):
            backend.forward_extend(
                _make_layer(),
                self._forward_batch(ForwardMode.EXTEND),
                torch.zeros(6, 24),
                torch.zeros(6, 8),
                torch.zeros(6, 8),
            )
        kwargs = backend.kernel_dispatcher.extend.call_args.kwargs
        self.assertEqual(kwargs["total_chunks"], 2)
        self.assertIs(kwargs["query_start_loc_i64"], qsl_i64)

        backend.forward_metadata.kda_total_tokens = 5
        with patch.object(
            kda_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
        ):
            backend.forward_extend(
                _make_layer(),
                self._forward_batch(ForwardMode.EXTEND),
                torch.zeros(6, 24),
                torch.zeros(6, 8),
                torch.zeros(6, 8),
            )
        self.assertIsNone(
            backend.kernel_dispatcher.extend.call_args.kwargs["total_chunks"]
        )


class TestInitForwardMetadataTotalChunks(CustomTestCase):
    def _run_init(self, mode, lengths, qsl, tbo_range=None):
        backend = _make_backend()
        backend.forward_metadata = _make_metadata(query_start_loc=qsl)
        fb = SimpleNamespace(
            forward_mode=mode,
            extend_seq_lens_cpu=lengths,
            tbo_parent_token_range=tbo_range,
        )
        with patch.object(KDAAttnBackend, "init_forward_metadata"):
            backend.init_forward_metadata(fb)
        return backend.forward_metadata

    def test_computes_total_chunks_for_multi_and_single_seq_extend(self):
        meta = self._run_init(
            ForwardMode.EXTEND, [65, 63], torch.tensor([0, 65, 128], dtype=torch.int32)
        )
        self.assertEqual(meta.kda_total_chunks, 3)
        self.assertEqual(meta.kda_total_tokens, 128)

        single = self._run_init(
            ForwardMode.EXTEND, [128], torch.tensor([0, 128], dtype=torch.int32)
        )
        self.assertEqual(single.kda_total_chunks, 2)
        self.assertEqual(single.kda_total_tokens, 128)

    def test_skips_non_extend_tbo_mismatch_and_empty_batches(self):
        qsl2 = torch.tensor([0, 65, 128], dtype=torch.int32)
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            meta = self._run_init(mode, [65, 63], qsl2)
            self.assertIsNone(meta.kda_total_chunks)
            self.assertIsNone(meta.kda_total_tokens)

        tbo = self._run_init(ForwardMode.EXTEND, [65, 63], qsl2, tbo_range=(0, 64))
        self.assertIsNone(tbo.kda_total_chunks)

        mismatch = self._run_init(
            ForwardMode.EXTEND, [65, 63], torch.tensor([0, 128], dtype=torch.int32)
        )
        self.assertIsNone(mismatch.kda_total_chunks)

        zeros = self._run_init(
            ForwardMode.EXTEND, [0, 0], torch.tensor([0, 0, 0], dtype=torch.int32)
        )
        self.assertIsNone(zeros.kda_total_chunks)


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


class TestAscendKDAExtendKernel(CustomTestCase):
    def _kernel_inputs(self, num_sequences=2, seq_len=6, heads=2, dim=4):
        q = torch.randn(1, seq_len, heads, dim)
        k = torch.randn(1, seq_len, heads, dim)
        v = torch.randn(1, seq_len, heads, dim)
        g = torch.randn(1, seq_len, heads * dim)
        beta = torch.zeros(1, seq_len, heads)
        ssm_states = torch.zeros(4, heads, dim, dim)
        return q, k, v, g, beta, ssm_states, num_sequences

    def _run(self, cache_indices, return_intermediate_states, layer_states=None):
        (
            q,
            k,
            v,
            g,
            beta,
            ssm_states,
            num_sequences,
        ) = self._kernel_inputs()
        if layer_states is not None:
            ssm_states = layer_states
        out = torch.zeros(6, 2, 4)
        final_state = torch.ones(num_sequences, 2, 4, 4, device=ssm_states.device)
        chunk_states = torch.zeros(2, 2, 4, 4)
        outputs = [out, final_state] + [None] * 8 + [chunk_states]
        query_start_loc = torch.tensor([0, 3, 6], dtype=torch.int32)
        with (
            patch.object(
                kda_mod, "fused_kda_gate", return_value=torch.randn_like(q)
            ) as gate,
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
                A_log=torch.randn(2),
                dt_bias=torch.randn(8),
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=return_intermediate_states,
            )
        return result, fwd, ssm_states, gate

    def test_extend_gathers_from_later_layer_view(self):
        device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cpu"
        original = torch.arange(3 * 4 * 2 * 4 * 4).reshape(3, 4, 2, 4, 4).bfloat16()
        pool = original.to(device, copy=True)
        indices = torch.tensor([3, -1], device=device, dtype=torch.int32)
        _, fwd, _, _ = self._run(indices, False, layer_states=pool[2])
        torch.testing.assert_close(
            fwd.call_args.kwargs["initial_state"].cpu(), original[2, [3, 0]].float()
        )
        original[2, 3].fill_(1)
        torch.testing.assert_close(pool.cpu(), original)

    def test_extend_scatters_final_state_and_returns_out(self):
        result, fwd, ssm_states, gate = self._run(
            torch.tensor([1, 2], dtype=torch.int32), False
        )
        self.assertEqual(gate.call_args.args[0].shape, (1, 6, 8))
        self.assertIs(fwd.call_args.args[3], gate.return_value)
        torch.testing.assert_close(fwd.call_args.args[4], torch.full((1, 6, 2), 0.5))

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
        result, fwd, ssm_states, _ = self._run(
            torch.tensor([1, -1], dtype=torch.int32), True
        )
        out, chunk_states = result
        self.assertEqual(out.shape, (6, 2, 4))
        self.assertEqual(chunk_states.shape, (2, 2, 4, 4))
        self.assertTrue(fwd.call_args.kwargs["output_h"])
        # The -1 padded row is gathered from slot 0 but never written back.
        self.assertTrue(torch.equal(ssm_states[2], torch.zeros(2, 4, 4)))

    def test_extend_passes_total_chunks_and_reuses_int64_query_start_loc(self):
        q, k, v, g, beta, ssm_states, num_sequences = self._kernel_inputs()
        out = torch.zeros(6, 2, 4)
        final_state = torch.ones(num_sequences, 2, 4, 4)
        outputs = [out, final_state] + [None] * 8 + [None]
        qsl_i32 = torch.tensor([0, 3, 6], dtype=torch.int32)
        qsl_i64 = torch.tensor([0, 3, 6], dtype=torch.int64)
        cache_indices = torch.tensor([1, 2], dtype=torch.int32)

        with (
            patch.object(kda_mod, "fused_kda_gate", return_value=torch.randn_like(q)),
            patch.object(kda_mod, "l2norm_fwd", side_effect=lambda t: t),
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
                A_log=torch.randn(2),
                dt_bias=torch.randn(8),
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=qsl_i32,
                query_start_loc_i64=qsl_i64,
                total_chunks=2,
            )
        kwargs = fwd.call_args.kwargs
        self.assertEqual(kwargs["total_chunks"], 2)
        self.assertIs(kwargs["cu_seqlens"], qsl_i64)

    def test_extend_omits_total_chunks_for_legacy_kernel_signature(self):
        q, k, v, g, beta, ssm_states, num_sequences = self._kernel_inputs()
        out = torch.zeros(6, 2, 4)
        final_state = torch.ones(num_sequences, 2, 4, 4)
        outputs = [out, final_state] + [None] * 8 + [None]
        recorded = {}

        def _legacy_fwd(
            q,
            k,
            v,
            g,
            beta,
            scale=1.0,
            initial_state=None,
            output_final_state=True,
            cu_seqlens=None,
            chunk_size=64,
            layout="BSND",
            safe_gate=False,
            use_gate_in_kernel=False,
            state_v_first=False,
            output_h=False,
        ):
            recorded["output_h"] = output_h
            return outputs

        with (
            patch.object(kda_mod, "fused_kda_gate", return_value=torch.randn_like(q)),
            patch.object(kda_mod, "l2norm_fwd", side_effect=lambda t: t),
            patch.object(kda_mod, "chunk_kda_fwd", _legacy_fwd),
        ):
            _AscendKDAExtendKernel().extend(
                q,
                k,
                v,
                g,
                beta,
                A_log=torch.randn(2),
                dt_bias=torch.randn(8),
                ssm_states=ssm_states,
                cache_indices=torch.tensor([1, 2], dtype=torch.int32),
                query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
                total_chunks=2,
            )
        self.assertFalse(recorded["output_h"])

    def test_extend_empty_and_nonempty_track_ssm_h_src_toggle_output_h(self):
        q, k, v, g, beta, ssm_states, num_sequences = self._kernel_inputs()
        out = torch.zeros(6, 2, 4)
        final_state = torch.ones(num_sequences, 2, 4, 4)
        h = torch.zeros(2, 2, 4, 4)
        query_start_loc = torch.tensor([0, 3, 6], dtype=torch.int32)
        cache_indices = torch.tensor([1, 2], dtype=torch.int32)

        with (
            patch.object(kda_mod, "fused_kda_gate", return_value=torch.randn_like(q)),
            patch.object(kda_mod, "l2norm_fwd", side_effect=lambda t: t),
            patch.object(
                kda_mod,
                "chunk_kda_fwd",
                MagicMock(return_value=[out, final_state] + [None] * 8 + [None]),
            ) as fwd,
        ):
            res_out, res_h = _AscendKDAExtendKernel().extend(
                q,
                k,
                v,
                g,
                beta,
                A_log=torch.randn(2),
                dt_bias=torch.randn(8),
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=True,
                total_chunks=2,
                track_ssm_h_src=torch.empty(0, dtype=torch.long),
            )
            self.assertIs(res_out, out)
            self.assertIsNone(res_h)
            self.assertFalse(fwd.call_args.kwargs["output_h"])
            self.assertEqual(fwd.call_args.kwargs["total_chunks"], 2)

        with (
            patch.object(kda_mod, "fused_kda_gate", return_value=torch.randn_like(q)),
            patch.object(kda_mod, "l2norm_fwd", side_effect=lambda t: t),
            patch.object(
                kda_mod,
                "chunk_kda_fwd",
                MagicMock(return_value=[out, final_state] + [None] * 8 + [h]),
            ) as fwd,
        ):
            res_out, res_h = _AscendKDAExtendKernel().extend(
                q,
                k,
                v,
                g,
                beta,
                A_log=torch.randn(2),
                dt_bias=torch.randn(8),
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=True,
                total_chunks=2,
                track_ssm_h_src=torch.tensor([0], dtype=torch.long),
            )
            self.assertIs(res_out, out)
            self.assertIs(res_h, h)
            self.assertTrue(fwd.call_args.kwargs["output_h"])
            self.assertEqual(fwd.call_args.kwargs["total_chunks"], 2)

            res_out, res_h = _AscendKDAExtendKernel().extend(
                q,
                k,
                v,
                g,
                beta,
                A_log=torch.randn(2),
                dt_bias=torch.randn(8),
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=True,
                total_chunks=None,
                track_ssm_h_src=torch.tensor([0], dtype=torch.long),
            )
            self.assertIs(res_out, out)
            self.assertIs(res_h, h)
            self.assertTrue(fwd.call_args.kwargs["output_h"])
            self.assertNotIn("total_chunks", fwd.call_args.kwargs)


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


if __name__ == "__main__":
    unittest.main()
