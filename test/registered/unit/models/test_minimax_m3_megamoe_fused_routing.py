"""Unit tests for when MiniMax-M3 MegaMoE routes and stages its inputs in one
launch -- no server, no model loading, no kernel."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.moe import megamoe_route_stage
from sglang.kernels.spec import KernelBackend
from sglang.srt.environ import envs
from sglang.srt.layers.moe import mega_moe
from sglang.srt.models import minimax_m3
from sglang.srt.models.minimax_m3 import MiniMaxM3MoE
from sglang.test.test_utils import CustomTestCase

ROWS, EXPERTS, HIDDEN, TOP_K = 4, 128, 512, 4


def _exec(**moe_overrides):
    moe = dict(enable_eplb=False, ep_dispatch_algorithm=None)
    moe.update(moe_overrides)
    return SimpleNamespace(
        moe=SimpleNamespace(**moe),
        features=SimpleNamespace(enable_return_routed_experts=False),
    )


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
        topk=SimpleNamespace(
            topk_config=topk_config, is_draft=False, moe_load_balancer=None
        ),
        config=SimpleNamespace(
            hidden_size=HIDDEN, intermediate_size=2 * HIDDEN, num_experts_per_tok=TOP_K
        ),
    )


class _StructurePatches:
    """SM100, the MegaMoE a2a backend and default server args: a layer the
    fused path supports unless a test changes one of them."""

    def _patch_structure(self):
        self.exec = _exec()
        self.platform = SimpleNamespace(is_sm100=True)
        self.a2a = SimpleNamespace(is_megamoe=lambda: True)
        patches = [
            mock.patch.object(minimax_m3, "get_exec", side_effect=lambda: self.exec),
            mock.patch.object(
                minimax_m3, "get_platform", side_effect=lambda: self.platform
            ),
            mock.patch.object(
                minimax_m3, "get_moe_a2a_backend", side_effect=lambda: self.a2a
            ),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def _supported(self, moe):
        # What __init__ stores (None: supported, pending the expert format).
        return MiniMaxM3MoE._mega_moe_fused_routing_supported(moe)


class TestMegaMoEFusedRoutingGate(_StructurePatches, CustomTestCase):
    """The load-time gate: on for a supported layer, off for each condition
    the fused kernel does not cover."""

    def setUp(self):
        self._patch_structure()

    def test_on_when_supported(self):
        self.assertTrue(self._supported(_moe()))

    def test_off_without_the_hardware_or_megamoe(self):
        self.platform = SimpleNamespace(is_sm100=False)
        self.assertFalse(self._supported(_moe()))
        self.platform = SimpleNamespace(is_sm100=True)
        self.a2a = SimpleNamespace(is_megamoe=lambda: False)
        self.assertFalse(self._supported(_moe()))

    def test_off_for_routing_the_kernel_does_not_cover(self):
        for overrides in (
            dict(scoring_func="softmax"),
            dict(renormalize=False),
            dict(use_grouped_topk=True),
            dict(num_shared_topk_slots=1),
            dict(custom_routing_function=lambda *a: None),
            dict(torch_native=True),
        ):
            with self.subTest(**{k: str(v) for k, v in overrides.items()}):
                self.assertFalse(self._supported(_moe(**overrides)))
        moe = _moe()
        moe.e_score_correction_bias = None
        self.assertFalse(self._supported(moe))
        moe = _moe()
        moe.topk.moe_load_balancer = object()
        self.assertFalse(self._supported(moe))

    def test_off_with_eplb_or_expert_dispatch(self):
        self.exec = _exec(enable_eplb=True)
        self.assertFalse(self._supported(_moe()))
        self.exec = _exec(ep_dispatch_algorithm="static")
        self.assertFalse(self._supported(_moe()))
        # A draft layer never dispatches through the expert placement.
        moe = _moe()
        moe.topk.is_draft = True
        self.assertTrue(self._supported(moe))

    def test_off_with_routed_experts_capture(self):
        self.exec.features.enable_return_routed_experts = True
        self.assertFalse(self._supported(_moe()))
        # A layer that never captures is not held back by the server setting.
        self.assertTrue(self._supported(_moe(allow_routed_experts_capture=False)))

    def test_off_with_routing_simulation(self):
        with envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.override(True):
            self.assertFalse(self._supported(_moe()))
        with envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.override(True):
            self.assertFalse(self._supported(_moe()))


class TestRouteAndStage(CustomTestCase):
    """The per-batch step of a supported layer."""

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
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def _run(self, moe):
        return MiniMaxM3MoE._route_and_stage_mega_moe(
            moe, self.hidden, self.logits, self.batch
        )

    def test_stages_and_records_the_selection(self):
        self.assertIs(self._run(_moe()), self.buf)
        self.stage.assert_called_once()
        args, kwargs = self.stage.call_args
        self.assertIs(args[0], self.logits)
        self.assertIs(args[2], self.hidden)
        self.assertIs(args[3], self.buf)
        self.assertEqual(args[4], TOP_K)
        self.assertEqual(kwargs["routed_scaling_factor"], 1.0)
        self.assertTrue(kwargs["renormalize"])
        self.assertTrue(kwargs["apply_routed_scaling_factor_on_output"])
        self.assertEqual(
            mega_moe.mega_moe_symm_buffer.call_args.kwargs["mma_type"], "nvfp4xnvfp4"
        )
        # The recorder sees the ids the kernel stored for this rank's rows.
        recorded = self.recorder.on_select_experts.call_args.kwargs["topk_ids"]
        self.assertEqual(tuple(recorded.shape), (ROWS, TOP_K))

    def test_forced_fused_op_backend_keeps_the_router(self):
        for backend in (KernelBackend.TORCH, KernelBackend.TRITON):
            with (
                self.subTest(backend=backend.value),
                mock.patch(
                    "sglang.kernels.fused_op.get_fused_op_backend", return_value=backend
                ),
            ):
                self.assertIsNone(self._run(_moe()))
        self.stage.assert_not_called()
        with mock.patch(
            "sglang.kernels.fused_op.get_fused_op_backend", return_value=None
        ):
            self.assertIs(self._run(_moe()), self.buf)

    def test_expert_placement_and_uncovered_inputs(self):
        with mock.patch(
            "sglang.srt.layers.moe.topk.resolve_routing_inputs",
            return_value=(None, object()),
        ):
            self.assertIsNone(self._run(_moe()))
        with mock.patch.object(megamoe_route_stage, "covered", return_value=False):
            self.assertIsNone(self._run(_moe()))
        self.stage.assert_not_called()


class TestForwardMegaMoEStaging(CustomTestCase):
    """forward_mega_moe resolves the expert format once, hands the staged
    buffer to the runner, and keeps the stock chain everywhere else."""

    def setUp(self):
        self.hidden = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16)
        self.batch = self._batch(decode=True)
        self.runner = mock.Mock(return_value=torch.ones(ROWS, HIDDEN))
        patches = [
            mock.patch.object(mega_moe, "is_mega_moe_experts_ready", return_value=True),
            mock.patch.object(mega_moe, "run_mega_routed_experts", self.runner),
            mock.patch.object(minimax_m3, "get_is_capture_mode", return_value=False),
            mock.patch.object(minimax_m3, "get_exec", return_value=_exec()),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def _batch(decode):
        return SimpleNamespace(
            num_token_non_padded=None,
            forward_mode=SimpleNamespace(is_decode=lambda: decode),
        )

    def _moe(self, fused_routing, staged, *, trtllm_decode=False):
        moe = _moe()
        moe.mega_moe_fused_routing = fused_routing
        moe.alt_stream = None
        moe.shared_experts = None
        moe.trtllm_decode_with_mega_moe = trtllm_decode
        moe.config.swiglu_limit = None
        moe._forward_shared_experts = lambda h: None
        moe._compute_router_logits = lambda h: torch.zeros(ROWS, EXPERTS)
        moe._add_shared = lambda out, shared, forked: out
        moe._forward_trtllm_decode = mock.Mock(return_value=torch.ones(ROWS, HIDDEN))
        moe._route_and_stage_mega_moe = mock.Mock(return_value=staged)
        moe.topk = mock.Mock(
            return_value=SimpleNamespace(
                topk_ids=torch.zeros(ROWS, TOP_K, dtype=torch.int32),
                topk_weights=torch.zeros(ROWS, TOP_K),
            )
        )
        return moe

    def _forward(self, moe, batch=None):
        MiniMaxM3MoE.forward_mega_moe(moe, self.hidden, batch or self.batch)

    def _assert_stock(self, moe):
        moe._route_and_stage_mega_moe.assert_not_called()
        moe.topk.assert_called_once()
        kwargs = self.runner.call_args.kwargs
        self.assertIsNone(kwargs["buf"])
        self.assertFalse(kwargs["inputs_staged"])

    def test_unsupported_layer_does_not_call_the_staging_method(self):
        moe = self._moe(fused_routing=False, staged=object())
        self._forward(moe)
        self._assert_stock(moe)

    def test_nvfp4_experts_turn_it_on_once(self):
        buf = object()
        moe = self._moe(fused_routing=None, staged=buf)
        self._forward(moe)
        self.assertIs(moe.mega_moe_fused_routing, True)
        moe._route_and_stage_mega_moe.assert_called_once()
        moe.topk.assert_not_called()
        args, kwargs = self.runner.call_args
        self.assertIsNone(args[2])
        self.assertIs(kwargs["buf"], buf)
        self.assertTrue(kwargs["inputs_staged"])
        # Resolved once: a later change to the experts is not read again.
        moe.experts._mega_moe_nvfp4 = False
        self._forward(moe)
        self.assertEqual(moe._route_and_stage_mega_moe.call_count, 2)

    def test_other_expert_formats_keep_the_stock_chain(self):
        moe = self._moe(fused_routing=None, staged=object())
        moe.experts._mega_moe_nvfp4 = False
        moe.experts._mega_moe_w4a4 = True
        self._forward(moe)
        self.assertIs(moe.mega_moe_fused_routing, False)
        self._assert_stock(moe)

    def test_trtllm_decode_keeps_the_stock_router(self):
        moe = self._moe(fused_routing=True, staged=object(), trtllm_decode=True)
        self._forward(moe)
        moe._route_and_stage_mega_moe.assert_not_called()
        moe.topk.assert_called_once()
        moe._forward_trtllm_decode.assert_called_once()
        # Its prefill still runs MegaMoE, so it still takes the fused path.
        moe = self._moe(fused_routing=True, staged=object(), trtllm_decode=True)
        self._forward(moe, self._batch(decode=False))
        moe._route_and_stage_mega_moe.assert_called_once()

    def test_fallback_when_not_staged(self):
        moe = self._moe(fused_routing=True, staged=None)
        self._forward(moe)
        moe.topk.assert_called_once()
        kwargs = self.runner.call_args.kwargs
        self.assertIsNone(kwargs["buf"])
        self.assertFalse(kwargs["inputs_staged"])


class TestMegaMoESymmBufferArgs(CustomTestCase):
    def _call(self, **kwargs):
        experts = SimpleNamespace(
            num_experts=EXPERTS, _mega_moe_nvfp4=True, _mega_moe_w4a4=False
        )
        parallel = SimpleNamespace(moe_ep_group=SimpleNamespace(device_group="g"))
        with (
            mock.patch.object(mega_moe, "_get_mega_moe_symm_buffer") as get_buf,
            mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=parallel
            ),
        ):
            mega_moe.mega_moe_symm_buffer(
                experts,
                hidden_size=HIDDEN,
                intermediate_size=2 * HIDDEN,
                top_k=TOP_K,
                **kwargs,
            )
        return get_buf.call_args.kwargs

    def test_caller_values_are_used(self):
        kwargs = self._call(num_max_tokens_per_rank=7, mma_type="fp8xfp4")
        self.assertEqual(kwargs["num_max_tokens_per_rank"], 7)
        self.assertEqual(kwargs["mma_type"], "fp8xfp4")

    def test_defaults_resolve_from_env_and_experts(self):
        with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(9):
            kwargs = self._call()
        self.assertEqual(kwargs["num_max_tokens_per_rank"], 9)
        self.assertEqual(kwargs["mma_type"], "nvfp4xnvfp4")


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

    def _covered_hidden(self, width):
        return self._covered(
            torch.zeros(ROWS, EXPERTS),
            torch.zeros(EXPERTS),
            torch.zeros(ROWS, width, dtype=torch.bfloat16),
        )

    def test_hidden_size_bound_is_the_block_size(self):
        # 8192 needs 1024 quantization threads plus the routing warp: stock path.
        self.assertGreater(
            megamoe_route_stage.block_threads(8192),
            megamoe_route_stage.MAX_BLOCK_THREADS,
        )
        self.assertFalse(self._covered_hidden(8192))
        # The largest multiple of 256 whose block fits, and common model widths.
        self.assertEqual(megamoe_route_stage.block_threads(7936), 1024)
        for width in (256, 3072, 4096, 6144, 7168, 7936):
            with self.subTest(hidden=width):
                self.assertTrue(self._covered_hidden(width))

    def test_block_constants_match_the_kernel(self):
        cuh = (
            Path(megamoe_route_stage.__file__).resolve().parents[2]
            / "jit/csrc/moe/megamoe_route_stage.cuh"
        ).read_text()

        def kernel_constant(name):
            match = re.search(rf"constexpr uint32_t {name} = (\d+);", cuh)
            self.assertIsNotNone(match, name)
            return int(match.group(1))

        self.assertEqual(
            kernel_constant("kHiddenPerThread"), megamoe_route_stage.HIDDEN_PER_THREAD
        )
        self.assertEqual(
            kernel_constant("kRouteThreads"), megamoe_route_stage.ROUTE_THREADS
        )
        self.assertEqual(
            kernel_constant("kMaxBlockThreads"), megamoe_route_stage.MAX_BLOCK_THREADS
        )
        # The block the kernel launches and bounds is built from those constants.
        self.assertIn("kBlockThreads = kQuantThreads<kHidden> + kRouteThreads;", cuh)
        self.assertIn("kQuantThreads = kHidden / kHiddenPerThread;", cuh)
        self.assertIn("kBlockThreads<kHidden> <= kMaxBlockThreads", cuh)


if __name__ == "__main__":
    unittest.main()
