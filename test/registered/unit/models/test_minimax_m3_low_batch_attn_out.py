"""Host-side decisions of the MiniMax-M3 low-batch attention output
(``SGLANG_MINIMAX_M3_LOW_BATCH_OPROJ``): every call the low-latency o_proj does
not take must reach the stock linear as BF16, and the decode attention may
write MXFP8 only when that o_proj can read it."""

import unittest
import unittest.mock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.minimax_sparse import msa_v1_backend
from sglang.srt.layers.attention.minimax_sparse.metadata import (
    MiniMaxSparseForwardMetadata,
)
from sglang.srt.layers.attention.minimax_sparse_ops import msa_plan
from sglang.srt.layers.quantization import mxfp8_input
from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.models import minimax_m3
from sglang.srt.models.minimax_common.nvidia.low_batch_attn_out import layer
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SWITCH = envs.SGLANG_MINIMAX_M3_LOW_BATCH_OPROJ
Q_SIZE = 64


def _mxfp8(rows, columns=Q_SIZE, seed=0):
    """Random E4M3 rows with UE8M0 scales, the scales in canonical
    [rows, columns // 32] order and in the 128x4 swizzled layout of one
    128-row tile (written here from the layout's definition)."""
    g = torch.Generator().manual_seed(seed)
    data = (torch.randn(rows, columns, generator=g) * 4).to(torch.float8_e4m3fn)
    blocks = columns // 32
    canonical = torch.randint(120, 134, (rows, blocks), dtype=torch.uint8, generator=g)
    swizzled = torch.zeros(128 * ((blocks + 3) // 4 * 4), dtype=torch.uint8)
    for row in range(rows):
        for block in range(blocks):
            at = (block // 4) * 512 + (row % 32) * 16 + (row // 32) * 4 + block % 4
            swizzled[at] = canonical[row, block]
    value = data.float().view(rows, blocks, 32) * torch.exp2(
        canonical.float() - 127.0
    ).unsqueeze(-1)
    return data, swizzled, value.view(rows, columns)


class _Linear:
    """Records what the stock o_proj is called with."""

    def __init__(self, **attrs):
        self.calls = []
        self.__dict__.update(attrs)

    def __call__(self, x):
        self.calls.append(x)
        rows = (x[0] if isinstance(x, tuple) else x).shape[0]
        return torch.zeros(rows, 8), None


def _attention(o_proj, on=False):
    """A MiniMaxM3Attention stand-in; ``on`` is the switch as read at init."""
    return SimpleNamespace(
        o_proj=o_proj, attn=SimpleNamespace(layer_id=5), low_batch_attn_out=on
    )


def _o_proj(attn, x):
    return minimax_m3._attention_o_proj(attn, x)


class TestOProjDispatch(CustomTestCase):
    def test_switch_is_off_by_default(self):
        self.assertFalse(SWITCH.get())
        self.assertFalse(envs.SGLANG_MINIMAX_M3_LOW_BATCH_OPROJ_COMPARE.get())
        self.assertFalse(layer.enabled())

    def test_deterministic_modes_turn_the_switch_off(self):
        with SWITCH.override(True):
            for deterministic in (False, True):
                with patch.object(
                    mxfp8_input,
                    "batch_invariant_or_deterministic",
                    return_value=deterministic,
                ):
                    self.assertEqual(layer.enabled(), not deterministic)

    def test_switch_is_read_at_init_not_per_call(self):
        attn = _attention(_Linear())
        x = torch.zeros(4, Q_SIZE, dtype=torch.bfloat16)
        with (
            SWITCH.override(True),
            patch.object(type(SWITCH), "get", side_effect=AssertionError) as get,
            patch.object(layer, "get_low_batch_o_proj") as build,
        ):
            _o_proj(attn, x)
        get.assert_not_called()
        build.assert_not_called()
        self.assertIs(attn.o_proj.calls[0], x)

    def test_other_fp8_pairs_reach_the_stock_linear_unchanged(self):
        # Another attention backend's FP8 output with a per-row FP32 scale is
        # the stock linear's input, with the switch off or on.
        pair = (
            torch.zeros(32, 2048, dtype=torch.float8_e4m3fn),
            torch.ones(32, 1, dtype=torch.float32),
        )
        for on in (False, True):
            attn = _attention(_Linear(), on=on)
            with (
                patch.object(layer, "dequant_mxfp8") as dequant,
                patch.object(layer, "get_low_batch_o_proj") as build,
            ):
                _o_proj(attn, pair)
            dequant.assert_not_called()
            build.assert_not_called()
            self.assertIs(attn.o_proj.calls[0], pair)

    def test_off_calls_the_stock_linear_with_the_same_tensor(self):
        attn = _attention(_Linear())
        x = torch.zeros(4, Q_SIZE, dtype=torch.bfloat16)
        with patch.object(layer, "get_low_batch_o_proj") as build:
            _o_proj(attn, x)
        build.assert_not_called()
        self.assertIs(attn.o_proj.calls[0], x)

    def test_rows_out_of_range_keep_the_stock_linear(self):
        self.assertTrue(layer.serves(1, 2048))
        self.assertTrue(layer.serves(layer.MAX_ROWS, 2048))
        self.assertFalse(layer.serves(0, 2048))
        self.assertFalse(layer.serves(layer.MAX_ROWS + 1, 2048))
        attn = _attention(_Linear(), on=True)
        x = torch.zeros(layer.MAX_ROWS + 1, Q_SIZE, dtype=torch.bfloat16)
        with patch.object(layer, "get_low_batch_o_proj") as build:
            _o_proj(attn, x)
        build.assert_not_called()
        self.assertIs(attn.o_proj.calls[0], x)

    def test_attention_dp_dispatch_at_tile_boundary(self):
        attn = _attention(_Linear(), on=True)
        fast = Mock()
        attn._low_batch_o_proj = fast
        x = torch.zeros(64, 8192, dtype=torch.bfloat16)
        with patch.object(layer, "_announced", True):
            _o_proj(attn, x)
            _o_proj(attn, torch.zeros(65, 8192, dtype=torch.bfloat16))
        fast.run.assert_called_once_with(x)
        self.assertEqual(len(attn.o_proj.calls), 1)
        self.assertEqual(attn.o_proj.calls[0].shape, (65, 8192))

    def test_layer_that_does_not_fit_keeps_the_stock_linear(self):
        # No swizzled weight scale: not a FlashInfer CUTLASS / CuTe DSL MXFP8 linear.
        attn = _attention(_Linear(weight=torch.zeros(4, 4), bias=None), on=True)
        x = torch.zeros(4, Q_SIZE, dtype=torch.bfloat16)
        with self.assertLogs(layer.logger, "WARNING") as logs:
            _o_proj(attn, x)
            _o_proj(attn, x)
        self.assertEqual(len(logs.records), 1)  # once per layer
        self.assertIsNone(attn._low_batch_o_proj)
        self.assertEqual(len(attn.o_proj.calls), 2)
        self.assertIs(attn.o_proj.calls[0], x)

    def test_mxfp8_pair_is_dequantized_for_the_stock_linear(self):
        # The attention wrote MXFP8 for a low-batch o_proj this layer does not
        # have; with the switch off the pair must still not reach the linear.
        data, swizzled, value = _mxfp8(5)
        for on in (True, False):
            attn = _attention(_Linear(), on=on)
            attn._low_batch_o_proj = None
            _o_proj(attn, Mxfp8SwizzledInput(data, swizzled))
            (got,) = attn.o_proj.calls
            self.assertEqual(got.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(got, value.to(torch.bfloat16)))

    def test_low_batch_o_proj_takes_the_call_and_logs_once(self):
        seen = []
        fast = SimpleNamespace(
            run=lambda x: seen.append(x) or torch.ones(x.shape[0], 8)
        )
        attn = _attention(_Linear(), on=True)
        attn._low_batch_o_proj = fast
        x = torch.zeros(8, Q_SIZE, dtype=torch.bfloat16)
        with patch.object(layer, "_announced", False):
            with self.assertLogs(layer.logger, "INFO") as logs:
                out = _o_proj(attn, x)
                _o_proj(attn, x)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("layer 5, 8 rows", logs.output[0])
        self.assertEqual(len(seen), 2)
        self.assertIs(seen[0], x)
        self.assertEqual(attn.o_proj.calls, [])
        self.assertTrue(torch.equal(out, torch.ones(8, 8)))

    def test_compare_runs_the_stock_linear_on_bf16(self):
        data, swizzled, value = _mxfp8(3)
        attn = _attention(_Linear(), on=True)
        attn._low_batch_o_proj = SimpleNamespace(run=lambda x: torch.zeros(3, 8))
        with (
            envs.SGLANG_MINIMAX_M3_LOW_BATCH_OPROJ_COMPARE.override(True),
            patch.object(minimax_m3, "get_is_capture_mode", return_value=False),
            patch.object(layer, "log_compare") as log,
        ):
            _o_proj(attn, Mxfp8SwizzledInput(data, swizzled))
        log.assert_called_once()
        (ref_input,) = attn.o_proj.calls
        self.assertTrue(torch.equal(ref_input, value.to(torch.bfloat16)))


class TestUnsupportedReason(CustomTestCase):
    def _linear(self, q_size, **over):
        attrs = dict(
            bias=None,
            weight=torch.zeros(layer.HIDDEN, q_size, dtype=torch.float8_e4m3fn),
            weight_scale_inv_swizzled=torch.zeros(
                layer.HIDDEN * q_size // 32, dtype=torch.uint8
            ),
        )
        attrs.update(over)
        return SimpleNamespace(**attrs)

    def test_tp4_tp8_and_attention_dp_rank_shapes_fit(self):
        with override_platform(is_sm100=True):
            for q_size in layer.Q_SIZES:
                self.assertIsNone(layer._unsupported_reason(self._linear(q_size)))

    def test_other_devices_are_refused_before_compiling(self):
        from sglang.srt.models.minimax_common.nvidia.low_batch_attn_out import (
            o_proj,
        )

        attn = _attention(self._linear(2048), on=True)
        with (
            override_platform(is_sm100=False),
            patch.object(o_proj, "compile_all") as compile_all,
            self.assertLogs(layer.logger, "WARNING"),
        ):
            self.assertIn("SM100", layer._unsupported_reason(attn.o_proj))
            self.assertIsNone(layer.get_low_batch_o_proj(attn))
        compile_all.assert_not_called()

    def test_other_layers_are_refused(self):
        refused = (
            self._linear(2048, bias=torch.zeros(1)),
            self._linear(2048, weight_scale_inv_swizzled=None),
            self._linear(4096),
            self._linear(2048, weight=torch.zeros(layer.HIDDEN, 2048)),
            self._linear(2048, weight_scale_inv_swizzled=torch.zeros(8)),
        )
        with override_platform(is_sm100=True):
            for linear in refused:
                self.assertIsInstance(layer._unsupported_reason(linear), str)


class TestAttentionWritesMxfp8(CustomTestCase):
    def _backend(self, qmul4=True, on=True, num_q_heads=16):
        return SimpleNamespace(
            _msa_v1_low_batch_attn_out=on,
            _msa_v1_q8kv4_decode_available=qmul4,
            _msa_v1_num_q_heads=num_q_heads,
            _msa_v1_o_proj_takes_mxfp8=None,
        )

    def _asks(self, backend, rows):
        return msa_v1_backend.MiniMaxMSAV1AttnBackend._msa_v1_output_mxfp8(
            backend, rows
        )

    def test_only_with_the_switch_in_range_on_a_fitting_backend(self):
        with (
            patch.object(layer, "dense_backend_fits", return_value=True) as fits,
            patch.object(type(SWITCH), "get", side_effect=AssertionError),
        ):
            self.assertFalse(self._asks(self._backend(on=False), 8))
            fits.assert_not_called()
            backend = self._backend()
            self.assertTrue(self._asks(backend, 8))
            self.assertTrue(self._asks(backend, 32))
            fits.assert_called_once()  # resolved once per backend
            self.assertFalse(self._asks(backend, 33))
            self.assertFalse(self._asks(self._backend(qmul4=False), 8))
        with patch.object(layer, "dense_backend_fits", return_value=False):
            self.assertFalse(self._asks(self._backend(), 8))

    def test_only_for_an_o_proj_width_the_low_batch_o_proj_takes(self):
        # 16 / 8 / 64 query heads per rank at attention TP4 / TP8 / attention
        # DP; at TP2 the stock o_proj would get a dequantized copy of the
        # MXFP8 output.
        with patch.object(layer, "dense_backend_fits", return_value=True):
            for num_q_heads, writes in (
                (16, True),
                (8, True),
                (64, True),
                (32, False),
            ):
                backend = self._backend(num_q_heads=num_q_heads)
                self.assertEqual(self._asks(backend, 8), writes)

    def test_attention_dp_takes_up_to_64_rows(self):
        with patch.object(layer, "dense_backend_fits", return_value=True):
            backend = self._backend(num_q_heads=64)
            self.assertTrue(self._asks(backend, 64))
            self.assertFalse(self._asks(backend, 65))
            self.assertFalse(self._asks(self._backend(num_q_heads=16), 33))

    def test_output_format_is_chosen_only_when_a_plan_is_built(self):
        mode = unittest.mock.Mock(**{"is_target_verify.return_value": False})
        forward_batch = SimpleNamespace(
            forward_mode=mode,
            seq_lens=torch.ones(4, dtype=torch.int32),
            req_pool_indices=torch.zeros(4, dtype=torch.int32),
        )
        backend = SimpleNamespace(
            speculative_num_draft_tokens=4,
            page_size=64,
            _msa_v1_attention_workspace=torch.empty(1),
            _msa_v1_q8kv4_decode_available=True,
            _msa_v1_num_q_heads=16,
            _msa_v1_num_kv_heads=1,
            _msa_v1_cuda_graph_plans={},
            _msa_v1_cuda_graph_attention_plans={},
            _msa_v1_announced_mxfp8=True,
            _refresh_msa_v1_decode_plan=lambda **kwargs: None,
            forward_metadata=SimpleNamespace(),
            _msa_v1_output_mxfp8=unittest.mock.Mock(return_value=False),
        )
        key = (mode, 4, 1, 1)
        backend._msa_v1_cuda_graph_plans[key] = SimpleNamespace()
        backend._msa_v1_cuda_graph_attention_plans[key] = SimpleNamespace(
            fp8_attention=None, output_mxfp8=False
        )
        with patch.object(type(SWITCH), "get", side_effect=AssertionError):
            for _ in range(2):
                msa_v1_backend.MiniMaxMSAV1AttnBackend._prepare_msa_v1_decode_plan(
                    backend, forward_batch, use_cuda_graph=True, max_seq_len=64
                )
        backend._msa_v1_output_mxfp8.assert_not_called()

    def test_dense_backend_fit(self):
        from sglang.srt.layers.quantization import fp8_utils

        backends = fp8_utils.Mxfp8DenseGemmBackend
        with override_platform(is_sm100=True):
            for backend, fits in (
                (backends.FLASHINFER_CUTLASS, True),
                (backends.FLASHINFER_CUTEDSL, True),
                (backends.FLASHINFER_TRTLLM, False),
                (backends.DEEP_GEMM, False),
            ):
                with patch.object(
                    fp8_utils, "resolve_mxfp8_dense_gemm_backend", return_value=backend
                ):
                    self.assertEqual(layer.dense_backend_fits(), fits)
            with patch.object(
                fp8_utils, "resolve_mxfp8_dense_gemm_backend", side_effect=RuntimeError
            ):
                self.assertFalse(layer.dense_backend_fits())
        with (
            override_platform(is_sm100=False),
            patch.object(
                fp8_utils,
                "resolve_mxfp8_dense_gemm_backend",
                return_value=backends.FLASHINFER_CUTLASS,
            ),
        ):
            self.assertFalse(layer.dense_backend_fits())

    def test_padded_rows_of_an_mxfp8_output(self):
        data, swizzled, _ = _mxfp8(2)
        plan = SimpleNamespace(batch_size=2, query_length=1)
        backend = SimpleNamespace(
            forward_metadata=MiniMaxSparseForwardMetadata(msa_v1_decode_plan=plan),
            _run_msa_v1_decode_indexer=lambda idx_q, layer: None,
            _run_msa_v1_decode_attention=lambda q, topk, layer: (data, swizzled),
        )
        q = torch.zeros(3, 1, 4)
        idx_o, out = msa_v1_backend.MiniMaxMSAV1AttnBackend._forward(
            backend, q, None, None, None, None, False, idx_q=q, idx_k=None
        )
        self.assertIsNone(idx_o)
        self.assertIsInstance(out, Mxfp8SwizzledInput)
        self.assertEqual(tuple(out.data.shape), (3, Q_SIZE))
        self.assertTrue(torch.equal(out.data[:2].float(), data.float()))
        self.assertEqual(out.data[2].float().abs().max().item(), 0.0)
        self.assertIs(out.scales, swizzled)


class _Wrapper:
    seen = None

    def plan(self, topk, page_table, seq_lens, *, output_mode="bf16", **kwargs):
        type(self).seen = output_mode


class _OldWrapper:
    seen = None

    def plan(self, topk, page_table, seq_lens, **kwargs):
        type(self).seen = kwargs


class TestDecodePlanOutputMode(CustomTestCase):
    def _plan(self, wrapper, **kwargs):
        with patch.object(msa_plan, "_DecodeAttentionWrapper", wrapper):
            return msa_plan.MSAV1DecodeAttentionPlan(
                batch_size=2,
                query_length=1,
                max_pages=4,
                num_q_heads=16,
                num_kv_heads=1,
                device=torch.device("cpu"),
                sm_scale=1.0,
                prefer_qmul4=True,
                **kwargs,
            )

    def test_default_plan_is_bf16(self):
        plan = self._plan(_Wrapper)
        self.assertFalse(plan.output_mxfp8)
        self.assertEqual(_Wrapper.seen, "bf16")

    def test_mxfp8_is_requested_from_a_wrapper_that_has_it(self):
        plan = self._plan(_Wrapper, output_mxfp8=True)
        self.assertTrue(plan.output_mxfp8)
        self.assertEqual(_Wrapper.seen, "mxfp8")

    def test_wrapper_without_the_option_stays_bf16(self):
        plan = self._plan(_OldWrapper, output_mxfp8=True)
        self.assertFalse(plan.output_mxfp8)
        self.assertNotIn("output_mode", _OldWrapper.seen)
        self.assertTrue(plan.uses_qmul4)


if __name__ == "__main__":
    unittest.main()
