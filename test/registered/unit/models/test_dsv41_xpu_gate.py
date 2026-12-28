"""The DeepSeek-V4.1 XPU optimizations turn on for that model on XPU only."""

import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import shared_expert_tp1_enabled
from sglang.srt.models.deepseek_common import dsv41_xpu
from sglang.srt.runtime_context import get_context, reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

V41 = SimpleNamespace(model_type="deepseek_v41")
OTHER = SimpleNamespace(model_type="qwen3_moe")
V4 = SimpleNamespace(model_type="deepseek_v4")


class TestDsv41XpuGate(CustomTestCase):
    def setUp(self):
        state = get_context().flags.xpu.override(
            dsv41=False,
            dsv41_prefill_cp=False,
            dsv41_moe_mxfp4_input=False,
            dsv41_kernel_switches_on=False,
        )
        state.__enter__()
        self.addCleanup(state.__exit__, None, None, None)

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
            self.assertFalse(dsv41_xpu.mxfp8_prepacked_linear_enabled())
            self.assertFalse(dsv41_xpu.indexer_tp_shard_enabled())
            self.assertFalse(dsv41_xpu.fp8_direct_prefill_enabled())

    def test_dsv41_xpu_defaults(self):
        self._configure(V41)
        self.assertTrue(dsv41_xpu.enabled())
        self.assertFalse(dsv41_xpu.cp_enabled())
        self.assertTrue(dsv41_xpu.mxfp8_prepacked_linear_enabled())
        self.assertTrue(dsv41_xpu.indexer_tp_shard_enabled())
        self.assertTrue(dsv41_xpu.fp8_direct_prefill_enabled())
        self.assertFalse(dsv41_xpu.cp_fp8_comm_enabled())

    def test_dsv41_xpu_cp(self):
        self._configure(V41, cp=True)
        self.assertTrue(dsv41_xpu.cp_enabled())
        self.assertTrue(dsv41_xpu.cp_fp8_comm_enabled())
        # Under CP the workspace holds MXFP8 rows for the same kernel.
        self.assertTrue(dsv41_xpu.fp8_direct_prefill_enabled())

    def test_explicit_indexer_setting_wins(self):
        self._configure(V41)
        with envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(False):
            self.assertFalse(dsv41_xpu.indexer_tp_shard_enabled())
        self._configure(OTHER)
        with envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(True):
            self.assertTrue(dsv41_xpu.indexer_tp_shard_enabled())

    @staticmethod
    def _kernel(calls, *, mxfp4_act_input=True, push_reduce_scatter=True):
        kernel = types.ModuleType("sgl_kernel")
        kernel.fused_experts_features = lambda: SimpleNamespace(
            mxfp4_act_input=mxfp4_act_input
        )
        kernel.mxfp4_act_quant = SimpleNamespace(
            set_moe_fused_quant=lambda on: calls.append(("fused", on)),
            set_moe_no_host_sync=lambda on: calls.append(("no_sync", on)),
        )
        kernel.moe_combine_triton = SimpleNamespace(
            set_triton_combine=lambda on: calls.append(("combine", on))
        )
        kernel.ccl = SimpleNamespace(
            push_reduce_scatter_supported=lambda: push_reduce_scatter,
            set_push_reduce_scatter=lambda on, fp8: calls.append(("rs", on, fp8)),
        )
        return kernel

    def test_moe_switches_need_mxfp4_act_input(self):
        """With an sgl-kernel-xpu whose fused_experts takes no MXFP4 activations,
        the combine never writes the CP FP8 target; the MoE switches and the CP
        MXFP4 gather must stay off, or the reduce-scatter sums zero blocks."""
        calls = []
        with (
            patch.object(dsv41_xpu, "is_xpu", return_value=True),
            patch.dict(
                "sys.modules",
                {"sgl_kernel": self._kernel(calls, mxfp4_act_input=False)},
            ),
        ):
            dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=True)
        self.assertTrue(dsv41_xpu.cp_enabled())
        self.assertFalse(dsv41_xpu.moe_mxfp4_input_enabled())
        self.assertIn(("combine", False), calls)
        self.assertIn(("fused", False), calls)
        self.assertIn(("no_sync", False), calls)

    def test_fp8_reduce_scatter_follows_push_reduce_scatter(self):
        """Where ccl.push_reduce_scatter_supported() is False every rank must take
        the bf16 oneCCL reduce-scatter: the FP8 switch follows the push one, so no
        rank pushes e4m3 blocks the others do not expect."""
        calls = []
        kernel = self._kernel(calls, push_reduce_scatter=False)
        with (
            patch.object(dsv41_xpu, "is_xpu", return_value=True),
            patch.dict("sys.modules", {"sgl_kernel": kernel}),
        ):
            dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=True)
        self.assertIn(("rs", False, False), calls)

    def test_next_engine_resets_kernel_switches(self):
        """A process that builds DSv4.1 + CP, then another DSv4 model, must not
        keep the DSv4.1 kernel paths; switches are re-applied each time."""
        calls = []
        kernel = self._kernel(calls)
        with (
            patch.object(dsv41_xpu, "is_xpu", return_value=True),
            patch.dict("sys.modules", {"sgl_kernel": kernel}),
        ):
            dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=True)
            self.assertIn(("rs", True, True), calls)
            self.assertIn(("combine", True), calls)
            self.assertTrue(dsv41_xpu.moe_mxfp4_input_enabled())
            calls.clear()
            # The MTP draft shares the target's config: nothing to re-apply.
            dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=True)
            self.assertEqual(calls, [])
            dsv41_xpu.configure(hf_config=V4, enable_prefill_cp=False)
        self.assertFalse(
            dsv41_xpu.enabled()
            or dsv41_xpu.cp_enabled()
            or dsv41_xpu.moe_mxfp4_input_enabled()
        )
        self.assertEqual(
            sorted(calls),
            [
                ("combine", False),
                ("fused", False),
                ("no_sync", False),
                ("rs", False, False),
            ],
        )

    def test_reset_context_clears_state_and_kernel_switches(self):
        calls = []
        kernel = self._kernel(calls)
        with (
            patch.object(dsv41_xpu, "is_xpu", return_value=True),
            patch.dict("sys.modules", {"sgl_kernel": kernel}),
            envs.SGLANG_SHARED_EXPERT_TP1.override(None),
        ):
            envs.SGLANG_SHARED_EXPERT_TP1.clear()
            dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=True)
            self.assertTrue(shared_expert_tp1_enabled())
            with envs.SGLANG_SHARED_EXPERT_TP1.override(False):
                self.assertFalse(shared_expert_tp1_enabled())
            calls.clear()
            reset_context()
            self.assertFalse(
                dsv41_xpu.enabled()
                or dsv41_xpu.cp_enabled()
                or dsv41_xpu.moe_mxfp4_input_enabled()
                or shared_expert_tp1_enabled()
            )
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
