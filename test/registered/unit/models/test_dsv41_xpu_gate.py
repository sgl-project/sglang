"""The DeepSeek-V4.1 XPU optimizations turn on for that model on XPU only."""

import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.models.deepseek_common import dsv41_xpu
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

V41 = SimpleNamespace(model_type="deepseek_v41")
OTHER = SimpleNamespace(model_type="qwen3_moe")
V4 = SimpleNamespace(model_type="deepseek_v4")


class TestDsv41XpuGate(CustomTestCase):
    def setUp(self):
        self._state = patch.multiple(dsv41_xpu, _enabled=False, _cp_enabled=False)
        self._state.start()
        self.addCleanup(self._state.stop)

    def _configure(self, hf_config, *, xpu=True, cp=False):
        # sgl_kernel may be absent here; the gate must not depend on it.
        with (
            patch.object(dsv41_xpu, "is_xpu", return_value=xpu),
            patch.dict("sys.modules", {"sgl_kernel": None}),
        ):
            dsv41_xpu.configure(hf_config=hf_config, enable_prefill_cp=cp)

    def test_other_model_or_platform_stays_off(self):
        for hf_config, xpu in ((OTHER, True), (V41, False)):
            self._configure(hf_config, xpu=xpu, cp=True)
            self.assertFalse(dsv41_xpu.enabled())
            self.assertFalse(dsv41_xpu.cp_enabled())
            self.assertFalse(dsv41_xpu.mxfp8_deepklox_gemm_enabled())
            self.assertFalse(dsv41_xpu.indexer_tp_shard_enabled())
            self.assertFalse(dsv41_xpu.fp8_direct_prefill_enabled())

    def test_dsv41_xpu_defaults(self):
        self._configure(V41)
        self.assertTrue(dsv41_xpu.enabled())
        self.assertFalse(dsv41_xpu.cp_enabled())
        self.assertTrue(dsv41_xpu.mxfp8_deepklox_gemm_enabled())
        self.assertTrue(dsv41_xpu.indexer_tp_shard_enabled())
        self.assertTrue(dsv41_xpu.fp8_direct_prefill_enabled())
        self.assertFalse(dsv41_xpu.cp_fp8_comm_enabled())

    def test_dsv41_xpu_cp(self):
        self._configure(V41, cp=True)
        self.assertTrue(dsv41_xpu.cp_enabled())
        self.assertTrue(dsv41_xpu.cp_fp8_comm_enabled())
        # The bf16 workspace path is kept under CP.
        self.assertFalse(dsv41_xpu.fp8_direct_prefill_enabled())
        with envs.SGLANG_OPT_DSV41_XPU_CP_FP8_COMM.override(False):
            self.assertFalse(dsv41_xpu.cp_fp8_comm_enabled())

    def test_explicit_setting_wins(self):
        self._configure(V41)
        with envs.SGLANG_OPT_XPU_MXFP8_DEEPKLOX_GEMM.override(False):
            self.assertFalse(dsv41_xpu.mxfp8_deepklox_gemm_enabled())
        self._state.stop()
        self._state.start()
        with envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(True):
            self.assertTrue(dsv41_xpu.indexer_tp_shard_enabled())

    def test_next_engine_resets_kernel_switches(self):
        """A process that builds DSv4.1 + CP, then another DSv4 model, must not
        keep the DSv4.1 kernel paths; switches are re-applied each time."""
        calls = []
        kernel = types.ModuleType("sgl_kernel")
        kernel.deepklox_moe_act_quant = SimpleNamespace(
            set_moe_fused_quant=lambda on: calls.append(("fused", on)),
            set_moe_no_host_sync=lambda on: calls.append(("no_sync", on)),
        )
        kernel.moe_combine_triton = SimpleNamespace(
            set_triton_combine=lambda on: calls.append(("combine", on))
        )
        kernel.ccl = SimpleNamespace(
            deepsymm_reduce_scatter_supported=lambda: True,
            set_deepsymm_reduce_scatter=lambda on, fp8: calls.append(("rs", on, fp8)),
        )
        with (
            patch.object(dsv41_xpu, "is_xpu", return_value=True),
            patch.dict("sys.modules", {"sgl_kernel": kernel}),
        ):
            dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=True)
            self.assertIn(("rs", True, True), calls)
            calls.clear()
            # The MTP draft shares the target's config: nothing to re-apply.
            dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=True)
            self.assertEqual(calls, [])
            dsv41_xpu.configure(hf_config=V4, enable_prefill_cp=False)
        self.assertFalse(dsv41_xpu.enabled() or dsv41_xpu.cp_enabled())
        self.assertEqual(
            sorted(calls),
            [
                ("combine", False),
                ("fused", False),
                ("no_sync", False),
                ("rs", False, False),
            ],
        )


if __name__ == "__main__":
    unittest.main()
