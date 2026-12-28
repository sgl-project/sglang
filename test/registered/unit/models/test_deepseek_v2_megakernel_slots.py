"""DeepSeek-V2 MoE gate and dense MLP megakernel slots: the router's tiny-GEMM cutoff
and the gate_up + SiLU-mul of the plain unquantized MLP on a covered step."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSlots
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models import deepseek_v2
from sglang.srt.runtime_context import get_context, get_forward
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestRouterTinyGemmRows(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _route(self, rows, slots):
        gate = SimpleNamespace(
            weight=torch.zeros(8, 4, dtype=torch.bfloat16),
            tiny_router_gemm_max_tokens=16,
        )
        tiny = MagicMock(return_value="tiny")
        with (
            patch.object(deepseek_v2, "tiny_gemm_bf16", tiny, create=True),
            get_forward().scoped(megakernel_slots=slots),
        ):
            deepseek_v2.MoEGate.forward(
                gate, torch.zeros(rows, 4, dtype=torch.bfloat16)
            )
        return tiny.called

    def test_a_covered_step_takes_its_own_cutoff(self):
        covered = MegakernelSlots(router_tiny_gemm_max_rows=160)
        self.assertTrue(self._route(100, covered))
        self.assertFalse(self._route(161, covered))
        self.assertFalse(self._route(100, None))  # the gate's own cutoff, 16
        self.assertTrue(self._route(16, MegakernelSlots()))


class TestMlpGateUpAct(CustomTestCase):
    def _mlp(self, **overrides):
        mlp = SimpleNamespace(
            is_replicated=False,
            gate_up_proj=MagicMock(quant_method=UnquantizedLinearMethod()),
            act_fn=SiluAndMul(),
            swiglu_limit=None,
            allow_fused_down=False,
            down_proj=MagicMock(side_effect=lambda x: (x + 1, None)),
        )
        mlp.__dict__.update(overrides)
        return mlp

    def _forward(self, mlp, slot):
        with get_forward().scoped(
            megakernel_slots=MegakernelSlots(mlp_gate_up_act=slot)
        ):
            return deepseek_v2.DeepseekV2MLP.forward(mlp, torch.zeros(2, 4))

    def test_the_slot_replaces_gate_up_and_silu_mul(self):
        mlp, act = self._mlp(), torch.ones(2, 3)
        slot = MagicMock(return_value=act)
        out = self._forward(mlp, slot)
        mlp.gate_up_proj.assert_not_called()
        self.assertIs(slot.call_args.args[0], mlp)
        self.assertTrue(torch.equal(out, act + 1))

    def test_only_the_plain_path_offers_it(self):
        """A clamped SwiGLU or a quantized gate_up computes something the slot's
        fused SiLU-mul does not."""
        for name, mlp in (
            ("clamped", self._mlp(swiglu_limit=7.0)),
            ("quantized", self._mlp(gate_up_proj=MagicMock(quant_method=object()))),
        ):
            with self.subTest(name):
                slot = MagicMock(return_value=torch.ones(2, 3))
                mlp.gate_up_proj.side_effect = RuntimeError("stock gate_up")
                with self.assertRaisesRegex(RuntimeError, "stock gate_up"):
                    self._forward(mlp, slot)
                slot.assert_not_called()


class TestMoeSharedOutputFold(CustomTestCase):
    def _moe(self, **overrides):
        """A MoE whose shared experts run inline and whose experts return 1s."""
        moe = SimpleNamespace(
            _fuse_shared_experts_inside_sbo=False,
            is_nextn=False,
            num_fused_shared_experts=0,
            alt_stream=None,
            gate=MagicMock(),
            topk=MagicMock(),
            experts=MagicMock(return_value=torch.ones(2, 4), reduce_results=False),
            _forward_shared_experts=lambda x: torch.full((2, 4), 2.0),
            routed_scaling_factor=2.5,
            routed_scaling_factor_fused_in_topk=True,
        )
        moe.__dict__.update(overrides)
        return moe

    def _forward(self, moe, slot):
        with get_forward().scoped(
            megakernel_slots=MegakernelSlots(moe_shared_output_fold=slot)
        ):
            return deepseek_v2.DeepseekV2MoE.forward_deepep(
                moe, torch.zeros(2, 4), None
            )

    def test_a_done_fold_returns_the_shared_output_it_added_into(self):
        def fold(moe, shared_output, ready_event):
            self.assertIsNone(ready_event)  # inline shared experts: nothing to join
            shared_output.add_(1.0)
            return SimpleNamespace(done=True, joined=True)

        out = self._forward(self._moe(), fold)
        self.assertTrue(torch.equal(out, torch.full((2, 4), 3.0)))

        # A fold that did not take the call leaves SGLang's add.
        out = self._forward(
            self._moe(), lambda *a: SimpleNamespace(done=False, joined=False)
        )
        self.assertTrue(torch.equal(out, torch.full((2, 4), 3.0)))

    def test_only_an_unscaled_unreduced_add_is_offered(self):
        """SGLang scales the routed output itself unless the scale is fused into
        top-k, and a reduced MoE output would add the shared output once per rank."""
        for name, moe in (
            ("scaled", self._moe(routed_scaling_factor_fused_in_topk=False)),
            (
                "reduced",
                self._moe(
                    experts=MagicMock(
                        return_value=torch.ones(2, 4), reduce_results=True
                    )
                ),
            ),
        ):
            with self.subTest(name):
                offered = []
                out = self._forward(moe, lambda *args: offered.append(args))
                self.assertEqual(offered, [])
                self.assertTrue(torch.equal(out, self._forward(moe, None)))


if __name__ == "__main__":
    unittest.main()
