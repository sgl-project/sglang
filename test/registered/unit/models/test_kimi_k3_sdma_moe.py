"""Unit tests for the Kimi-K3.1 SDMA MoE flag (SGLANG_ROCM_K3_SDMA_MOE) in kimi_k3_amd."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.distributed import measured_reserve
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.models.kimi_k3_amd import env_defaults
from sglang.srt.models.kimi_k3_amd import moe as k3_moe
from sglang.srt.utils.common import temp_set_env
from sglang.test.test_utils import CustomTestCase

GIB = 1 << 30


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
    """The flag sets no static reserve; an explicit value is kept, with a warning below 22."""

    def _reserve(self, reserve: str | None = None) -> tuple[bool, float]:
        with (
            mock.patch.dict(os.environ),
            temp_set_env(
                AITER_CONFIG_GEMM_BF16="unused"
            ),  # skips the GEMM table install
            envs.SGLANG_ROCM_K3_SDMA_MOE.override("1"),
        ):
            envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.clear()
            if reserve is not None:
                envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.set(reserve)
            env_defaults.apply_kimi_k31_rocm_env_defaults()
            return (
                envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.is_set(),
                envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.get(),
            )

    def test_no_static_reserve_by_default(self):
        self.assertEqual(self._reserve(), (False, 0.0))
        self.assertEqual(self._reserve("30"), (True, 30.0))
        with self.assertLogs(env_defaults.logger.name, level="WARNING"):
            self.assertEqual(self._reserve("8"), (True, 8.0))


class TestMeasuredReserve(CustomTestCase):
    """Measured mode: on with the flag and no explicit reserve. The cap only tightens and never drops below allocated."""

    def _enabled(self, flag="1", reserve=None, measured="1") -> bool:
        with (
            mock.patch.dict(os.environ),
            envs.SGLANG_ROCM_K3_SDMA_MOE.override(flag),
            envs.SGLANG_ROCM_MEASURED_RESERVE.override(measured),
            mock.patch.object(
                measured_reserve, "is_gfx95_supported", return_value=True
            ),
        ):
            envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.clear()
            if reserve is not None:
                envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.set(reserve)
            return measured_reserve.is_enabled()

    def test_enabled_unless_turned_off_or_static_set(self):
        self.assertTrue(self._enabled())
        self.assertFalse(self._enabled(flag="0"))
        self.assertFalse(self._enabled(measured="0"))
        self.assertFalse(self._enabled(reserve="22"))
        self.assertFalse(self._enabled(reserve="0"))

    def test_cap_tightens_only_and_keeps_allocated(self):
        total = 256 * GIB
        mem = {"free": total - 25 * GIB, "reserved": 10 * GIB, "allocated": 8 * GIB}
        with (
            mock.patch.object(measured_reserve, "is_enabled", return_value=True),
            mock.patch.object(measured_reserve, "_cap", None),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(
                torch.cuda, "mem_get_info", side_effect=lambda: (mem["free"], total)
            ),
            mock.patch.object(
                torch.cuda, "memory_reserved", side_effect=lambda: mem["reserved"]
            ),
            mock.patch.object(
                torch.cuda, "memory_allocated", side_effect=lambda: mem["allocated"]
            ),
            mock.patch.object(
                torch.cuda, "set_per_process_memory_fraction"
            ) as set_fraction,
        ):
            # 15 GiB outside torch, headroom max(2, 2% of 256) = 5.12 GiB
            measured_reserve.after_extend_forward()
            measured_reserve.after_extend_forward()  # no change: not called again
            self.assertEqual(set_fraction.call_count, 1)
            self.assertAlmostEqual(
                set_fraction.call_args.args[0] * 256, 256 - 15 - 5.12, places=2
            )
            mem["free"] -= GIB  # non-torch grows by 1 GiB: tighten
            measured_reserve.after_extend_forward()
            self.assertEqual(set_fraction.call_count, 2)
            self.assertAlmostEqual(
                set_fraction.call_args.args[0] * 256, 256 - 16 - 5.12, places=2
            )
        # allocated memory is the floor of the cap
        mem["allocated"] = 240 * GIB
        with (
            mock.patch.object(measured_reserve, "is_enabled", return_value=True),
            mock.patch.object(measured_reserve, "_cap", None),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(
                torch.cuda, "mem_get_info", side_effect=lambda: (mem["free"], total)
            ),
            mock.patch.object(
                torch.cuda, "memory_reserved", side_effect=lambda: mem["reserved"]
            ),
            mock.patch.object(
                torch.cuda, "memory_allocated", side_effect=lambda: mem["allocated"]
            ),
            mock.patch.object(
                torch.cuda, "set_per_process_memory_fraction"
            ) as set_fraction,
        ):
            measured_reserve.after_extend_forward()
            self.assertAlmostEqual(set_fraction.call_args.args[0] * 256, 240, places=2)

    def test_warmup_is_chunk_sized_only_when_enabled(self):
        schedule = SimpleNamespace(chunked_prefill_size=16384)
        with mock.patch.object(measured_reserve, "get_schedule", return_value=schedule):
            with mock.patch.object(measured_reserve, "is_enabled", return_value=True):
                self.assertEqual(measured_reserve.warmup_prefill_len(), 16384)
            with mock.patch.object(measured_reserve, "is_enabled", return_value=False):
                self.assertIsNone(measured_reserve.warmup_prefill_len())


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


if __name__ == "__main__":
    unittest.main()
