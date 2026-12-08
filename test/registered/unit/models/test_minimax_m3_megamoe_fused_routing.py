"""Unit tests for the MiniMax-M3 MegaMoE fused routing gate
(SGLANG_OPT_MEGAMOE_FUSED_ROUTING) -- no server, no model loading, no kernel."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.moe import megamoe_route_stage
from sglang.srt.environ import envs
from sglang.srt.layers.moe import mega_moe
from sglang.srt.models import minimax_m3
from sglang.srt.models.minimax_m3 import MiniMaxM3MoE
from sglang.test.test_utils import CustomTestCase

ROWS, EXPERTS, HIDDEN, TOP_K = 4, 128, 512, 4


def _moe(**topk_overrides):
    topk_config = SimpleNamespace(
        top_k=TOP_K,
        scoring_func="sigmoid",
        renormalize=True,
        use_grouped_topk=False,
        num_shared_topk_slots=0,
        custom_routing_function=None,
        torch_native=False,
        allow_routed_experts_capture=True,
        routed_scaling_factor=None,
        apply_routed_scaling_factor_on_output=True,
    )
    for key, value in topk_overrides.items():
        setattr(topk_config, key, value)
    return SimpleNamespace(
        layer_id=3,
        e_score_correction_bias=SimpleNamespace(data=torch.zeros(EXPERTS)),
        experts=SimpleNamespace(
            _mega_moe_nvfp4=True,
            _mega_moe_w4a4=False,
            _minimax_activation="swigluoai",
        ),
        topk=SimpleNamespace(topk_config=topk_config, is_draft=False),
        config=SimpleNamespace(
            hidden_size=HIDDEN, intermediate_size=2 * HIDDEN, num_experts_per_tok=TOP_K
        ),
    )


class TestMegaMoEFusedRoutingGate(CustomTestCase):
    def setUp(self):
        self.hidden = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16)
        self.logits = torch.zeros(ROWS, EXPERTS)
        self.batch = SimpleNamespace(num_token_non_padded=None)
        self.buf = SimpleNamespace(topk_idx=torch.zeros(16, TOP_K, dtype=torch.int32))
        self.recorder = mock.Mock()
        self.stage = mock.Mock()
        patches = [
            mock.patch.object(
                minimax_m3,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(enable_eplb=False, ep_dispatch_algorithm=None)
                ),
            ),
            mock.patch.object(
                minimax_m3,
                "get_global_expert_distribution_recorder",
                return_value=self.recorder,
            ),
            mock.patch.object(mega_moe, "mega_moe_symm_buffer", return_value=self.buf),
            mock.patch.object(megamoe_route_stage, "covered", return_value=True),
            mock.patch.object(megamoe_route_stage, "route_and_stage_nvfp4", self.stage),
            mock.patch(
                "sglang.srt.layers.moe.topk.resolve_routing_inputs",
                return_value=(None, None),
            ),
            mock.patch(
                "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
                return_value=None,
            ),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def _run(self, moe, *, switch=True):
        with envs.SGLANG_OPT_MEGAMOE_FUSED_ROUTING.override(switch):
            return MiniMaxM3MoE._route_and_stage_mega_moe(
                moe, self.hidden, self.logits, self.batch
            )

    def test_off_by_default(self):
        self.assertFalse(envs.SGLANG_OPT_MEGAMOE_FUSED_ROUTING.get())
        self.assertFalse(self._run(_moe(), switch=False))
        self.stage.assert_not_called()

    def test_stages_and_records_the_selection(self):
        self.assertTrue(self._run(_moe()))
        self.stage.assert_called_once()
        args, kwargs = self.stage.call_args
        self.assertIs(args[0], self.logits)
        self.assertIs(args[2], self.hidden)
        self.assertIs(args[3], self.buf)
        self.assertEqual(args[4], TOP_K)
        self.assertEqual(kwargs["routed_scaling_factor"], 1.0)
        self.assertTrue(kwargs["renormalize"])
        self.assertTrue(kwargs["apply_routed_scaling_factor_on_output"])
        # The recorder sees the ids the kernel stored for this rank's rows.
        recorded = self.recorder.on_select_experts.call_args.kwargs["topk_ids"]
        self.assertEqual(tuple(recorded.shape), (ROWS, TOP_K))

    def test_configs_the_kernel_does_not_cover(self):
        for overrides in (
            dict(scoring_func="softmax"),
            dict(renormalize=False),
            dict(use_grouped_topk=True),
            dict(num_shared_topk_slots=1),
            dict(custom_routing_function=lambda *a: None),
            dict(torch_native=True),
        ):
            with self.subTest(**{k: str(v) for k, v in overrides.items()}):
                self.assertFalse(self._run(_moe(**overrides)))
        self.stage.assert_not_called()

    def test_other_expert_formats_and_missing_bias(self):
        moe = _moe()
        moe.experts._mega_moe_nvfp4 = False
        moe.experts._mega_moe_w4a4 = True
        self.assertFalse(self._run(moe))
        moe = _moe()
        moe.e_score_correction_bias = None
        self.assertFalse(self._run(moe))
        self.stage.assert_not_called()

    def test_eplb_and_capture_keep_the_stock_chain(self):
        with mock.patch.object(
            minimax_m3,
            "get_exec",
            return_value=SimpleNamespace(moe=SimpleNamespace(enable_eplb=True)),
        ):
            self.assertFalse(self._run(_moe()))
        with mock.patch(
            "sglang.srt.state_capturer.routed_experts.get_global_experts_capturer",
            return_value=object(),
        ):
            self.assertFalse(self._run(_moe()))
            # A layer that never captures is not held back by the capturer.
            self.assertTrue(self._run(_moe(allow_routed_experts_capture=False)))
        with envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.override(True):
            self.assertFalse(self._run(_moe()))
        self.assertEqual(self.stage.call_count, 1)

    def test_expert_placement_and_uncovered_inputs(self):
        with mock.patch(
            "sglang.srt.layers.moe.topk.resolve_routing_inputs",
            return_value=(None, object()),
        ):
            self.assertFalse(self._run(_moe()))
        with mock.patch.object(megamoe_route_stage, "covered", return_value=False):
            self.assertFalse(self._run(_moe()))
        self.stage.assert_not_called()


class TestCovered(CustomTestCase):
    def _covered(self, logits, bias, hidden, top_k=TOP_K, *, sm=10):
        arch = SimpleNamespace(is_sm_at_least=lambda major: sm >= major)
        with mock.patch.object(megamoe_route_stage, "current_arch", return_value=arch):
            return megamoe_route_stage.covered(logits, bias, hidden, top_k)

    def test_shapes_and_dtypes(self):
        logits = torch.zeros(ROWS, EXPERTS)
        bias = torch.zeros(EXPERTS)
        hidden = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16)
        self.assertTrue(self._covered(logits, bias, hidden))
        self.assertFalse(self._covered(logits, bias, hidden, sm=9))
        self.assertFalse(self._covered(logits, bias, hidden, top_k=33))
        self.assertFalse(self._covered(logits.double(), bias, hidden))
        self.assertFalse(self._covered(logits, bias.half(), hidden))
        self.assertFalse(self._covered(logits, bias, hidden.float()))
        # Expert counts outside the routing kernel's range.
        self.assertFalse(self._covered(torch.zeros(ROWS, 96), torch.zeros(96), hidden))
        self.assertFalse(
            self._covered(torch.zeros(ROWS, 1024), torch.zeros(1024), hidden)
        )
        # Hidden sizes the quantizer's row layout does not take.
        for width in (384, 8448):
            self.assertFalse(
                self._covered(
                    logits, bias, torch.zeros(ROWS, width, dtype=torch.bfloat16)
                )
            )
        self.assertFalse(
            self._covered(
                logits, bias, torch.zeros(ROWS + 1, HIDDEN, dtype=torch.bfloat16)
            )
        )


if __name__ == "__main__":
    unittest.main()
