"""Unit tests for the Kimi-K3.1 SDMA MoE flag (SGLANG_ROCM_K3_SDMA_MOE) in kimi_k3_amd."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.models.kimi_k3_amd import env_defaults
from sglang.srt.models.kimi_k3_amd import moe as k3_moe
from sglang.srt.utils.common import temp_set_env
from sglang.test.test_utils import CustomTestCase


def _aiter_mode(**values):
    """AITER's SiTU variables, unset unless in `values`."""
    return temp_set_env(
        **{"AITER_SITUV2_A4W4": None, "AITER_SITUV2_A8W4": None, **values}
    )


def _make_hip(*, tp_size: int = 8, w13_rows: int = 1024):
    """A KimiK3MoEHip over a K3.1-shaped layer, built from the current environment."""
    method = mock.Mock(spec=Mxfp4MoEMethod, hidden_pad=0, intermediate_pad=0)
    experts = SimpleNamespace(
        quant_method=method,
        moe_runner_config=SimpleNamespace(activation="situ", gemm1_clamp_limit=7.0),
        num_local_experts=256,
        num_experts=256,
        w13_weight=SimpleNamespace(shape=(2, w13_rows, 4)),
    )
    moe = SimpleNamespace(
        experts=experts,
        topk=SimpleNamespace(topk_config=SimpleNamespace(top_k=16)),
        routed_scaling_factor=1.0,
        tp_size=tp_size,
    )
    return k3_moe.KimiK3MoEHip(moe)


class TestSdmaReserve(CustomTestCase):
    """The op starves HSA queue scratch at 128K, so the flag reserves 22 GiB
    unless 0 (opt-out) or already 22+."""

    def _reserve(self, flag: str, reserve: str | None = None):
        with (
            mock.patch.dict(os.environ),
            temp_set_env(
                AITER_CONFIG_GEMM_BF16="unused"
            ),  # skips the GEMM table install
            envs.SGLANG_ROCM_K3_SDMA_MOE.override(flag),
        ):
            envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.clear()
            if reserve is not None:
                envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.set(reserve)
            env_defaults.apply_kimi_k31_rocm_env_defaults()
            return envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.get()

    def test_flag_reserves_22_gib_unless_opted_out(self):
        self.assertEqual(self._reserve("0"), 0.0)
        self.assertEqual(self._reserve("1"), 22.0)
        self.assertEqual(self._reserve("yes"), 22.0)
        # cookbook 6/10 is below 22: bump
        with self.assertLogs(env_defaults.logger.name, level="WARNING"):
            self.assertEqual(self._reserve("1", reserve="8"), 22.0)
        # explicit opt-out
        self.assertEqual(self._reserve("1", reserve="0"), 0.0)
        # already enough
        self.assertEqual(self._reserve("1", reserve="30"), 30.0)


class TestSdmaActivationDtype(CustomTestCase):
    """Activations follow AITER's SiTU mode: A8W4 wins over A4W4, and neither gives MXFP4."""

    def test_dtype_follows_aiter_mode(self):
        cases = [
            ({}, "fp8"),
            ({"AITER_SITUV2_A4W4": "1"}, "fp4"),
            ({"AITER_SITUV2_A4W4": "1", "AITER_SITUV2_A8W4": "1"}, "fp8"),
        ]
        for aiter_env, expected in cases:
            with (
                self.subTest(aiter_env=aiter_env),
                _aiter_mode(**aiter_env),
                envs.SGLANG_ROCM_K3_SDMA_MOE.override("1"),
            ):
                self.assertEqual(_make_hip()._sdma_dtype, expected)


class TestSdmaBatchRange(CustomTestCase):
    """With the flag the op takes batches from 1025 tokens: AITER ignores gate_mode from 2048 up."""

    def test_op_takes_batches_from_1025_tokens(self):
        with (
            envs.SGLANG_ROCM_K3_SDMA_MOE.override("1"),
            mock.patch.object(k3_moe, "_use_aiter", True),
            mock.patch.object(k3_moe, "_is_gfx95", True),
            mock.patch(
                "sglang.srt.layers.quantization.mxfp4._aiter_situ_uses_a8w4",
                return_value=False,
            ),
        ):
            self.assertEqual(_make_hip()._a8w4_moe_min_tokens, 1025)

    def test_flag_off_keeps_a8w4_min_2048(self):
        with (
            envs.SGLANG_ROCM_K3_SDMA_MOE.override("0"),
            mock.patch.object(k3_moe, "_use_aiter", True),
            mock.patch.object(k3_moe, "_is_gfx95", True),
            mock.patch(
                "sglang.srt.layers.quantization.mxfp4._aiter_situ_uses_a8w4",
                return_value=True,
            ),
        ):
            self.assertEqual(_make_hip()._a8w4_moe_min_tokens, 2048)

    def test_max_tokens_follows_chunked_prefill_size(self):
        with (
            envs.SGLANG_ROCM_K3_SDMA_MOE.override("1"),
            mock.patch.object(
                k3_moe,
                "get_schedule",
                return_value=SimpleNamespace(chunked_prefill_size=16384),
            ),
        ):
            self.assertEqual(_make_hip()._a8w4_moe_max_tokens, 16384)

    def test_ineligible_layer_asserts_when_flag_on(self):
        with (
            envs.SGLANG_ROCM_K3_SDMA_MOE.override("1"),
            mock.patch.object(k3_moe, "_use_aiter", True),
            mock.patch.object(k3_moe, "_is_gfx95", True),
        ):
            with self.assertRaisesRegex(AssertionError, "eligible"):
                _ = _make_hip(w13_rows=1)._a8w4_moe_min_tokens

    def test_unsupported_tp_size_asserts_when_flag_on(self):
        with (
            envs.SGLANG_ROCM_K3_SDMA_MOE.override("1"),
            mock.patch.object(k3_moe, "_use_aiter", True),
            mock.patch.object(k3_moe, "_is_gfx95", True),
        ):
            with self.assertRaisesRegex(AssertionError, "eligible"):
                _ = _make_hip(tp_size=1)._a8w4_moe_min_tokens


class TestSdmaContext(CustomTestCase):
    """TpAsmContext must be built outside CUDA-graph capture."""

    def test_ctx_refuses_graph_capture(self):
        with (
            envs.SGLANG_ROCM_K3_SDMA_MOE.override("1"),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ),
        ):
            with self.assertRaisesRegex(AssertionError, "outside CUDA graph capture"):
                _make_hip()._ensure_sdma_ctx()


class TestSdmaWeightLayout(CustomTestCase):
    def test_op_gets_the_weight_layout(self):
        """The op reads the loaded weight layout: GU-interleaved when tagged."""
        hip = _make_hip()
        hip._sdma_ctx, hip._sdma_dtype = SimpleNamespace(max_tokens=8), "fp8"
        experts = hip.moe.experts
        experts.w13_weight = experts.w2_weight = mock.MagicMock()
        experts.w13_weight_scale = experts.w2_weight_scale = mock.MagicMock()
        for interleaved in (True, False):
            experts.situ_gate_up_interleaved = interleaved
            with (
                mock.patch.object(k3_moe, "TpMoeCall", create=True) as call,
                mock.patch.object(k3_moe, "tp_moe_layer_asm", create=True),
            ):
                hip._sdma_op(torch.zeros(4, 2), None, None, None, "raw_bf16", None)
            self.assertIs(call.call_args.kwargs["gu_interleave"], interleaved)


if __name__ == "__main__":
    unittest.main()
