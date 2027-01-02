"""DeepSeek-V4 MegaMoE router front (SGLANG_HIP_DSV4_MEGA_MOE_ROUTER) on CPU: when
_run_mega_routed takes it, when the quantized input reaches MegaMoEV2.forward_prequant,
and which EPLB map / recorder ids it hands the routing launch (the launch is stubbed)."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang.srt.layers.moe.mega_moe_dsv4_router as router
import sglang.srt.layers.moe.mega_moe_flydsl as mega
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import _ExpertDistributionRecorderNoop
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# DeepSeek-V4-Pro's hidden width: the split-K gate tiles it at decode row counts
EXPERTS, TOPK, HIDDEN = 384, 6, 7168
LARGE, DECODE = 16384, 512


def _topk(**overrides):
    cfg = dict(
        top_k=TOPK,
        layer_id=3,
        is_draft=False,
        renormalize=True,
        scoring_func="sqrtsoftplus",
        correction_bias=torch.zeros(EXPERTS, dtype=torch.bfloat16),
        routed_scaling_factor=2.5,
        output_format=TopKOutputFormat.STANDARD,
        allow_routed_experts_capture=False,
        shared_experts=SharedExpertsConfig(),
    )
    cfg.update(overrides)
    return TopK(**cfg)


def _moe(topk=None, *, deepseek_v4=True, experts=EXPERTS, fused_shared=0):
    gate = Mock(
        side_effect=lambda h, forward_batch=None: torch.zeros(
            h.shape[0], EXPERTS, dtype=torch.bfloat16
        )
    )
    gate.is_deepseek_v4 = deepseek_v4
    gate.weight = torch.zeros(EXPERTS, HIDDEN, dtype=torch.bfloat16)
    gate.tiny_router_gemm_max_tokens = -1
    gate.e_score_correction_bias_vl = None
    gate.rocm_router_max_tokens = 0  # the split-K decode router declines
    return SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=HIDDEN,
            num_experts_per_tok=TOPK,
            moe_intermediate_size=HIDDEN,
            swiglu_limit=0.0,
            num_hidden_layers=4,
        ),
        gate=gate,
        topk=topk if topk is not None else _topk(),
        is_hash=False,
        is_nextn=False,
        layer_id=3,
        num_fused_shared_experts=fused_shared,
        experts=SimpleNamespace(
            num_experts=experts,
            w13_weight=None,
            w2_weight=None,
            w13_weight_scale_inv=torch.ones(1),
            w2_weight_scale_inv=torch.ones(1),
        ),
        routed_scaling_factor=2.5,
        routed_scaling_factor_fused_in_topk=True,
    )


def _launch_result(m, *, quantize, record_ids):
    ids = torch.full((m, TOPK), 7, dtype=torch.int32)
    a1 = torch.zeros(m, HIDDEN, dtype=torch.float8_e4m3fn) if quantize else None
    a1_scale = torch.zeros(m, HIDDEN // 32, dtype=torch.uint8) if quantize else None
    rec = torch.zeros_like(ids) if record_ids else None
    logits = torch.zeros(m, EXPERTS, dtype=torch.bfloat16)
    return logits, torch.ones(m, TOPK), ids, a1, a1_scale, rec


class _FakeMega:
    def __init__(self, *, fixed_slot, a_dtype="fp8"):
        self._s1_fixed_slot = fixed_slot
        self._a_dtype = a_dtype
        self._a_torch_dtype = torch.float8_e4m3fn
        self._a_view_dim = HIDDEN
        self._s1_scale_dim = HIDDEN // 32
        self.calls = []

    def forward(self, x, weights, ids, slice_output=False, **kwargs):
        self.calls.append(("forward", x, ids, kwargs))
        return torch.zeros(x.shape[0], HIDDEN)

    def forward_prequant(self, a1, a1_scale, weights, ids, slice_output=False):
        self.calls.append(("forward_prequant", a1, ids))
        return torch.zeros(a1.shape[0], HIDDEN)


class TestRunMegaRoutedDispatch(CustomTestCase):
    """_run_mega_routed: flag / arch gating and the forward vs forward_prequant choice."""

    def _run(
        self, *, flag, rows=4, extend=False, gfx1250=False, fixed_slot=True, bound=False
    ):
        fake = _FakeMega(fixed_slot=fixed_slot)
        launch = Mock(
            side_effect=lambda **kw: _launch_result(
                rows, quantize=kw["quantize"], record_ids=kw["record_ids"]
            )
        )
        moe = _moe()
        moe.topk.routing_inputs = lambda: (None, None)
        # the stock chain, reached when the fused front is off or declines
        stock_topk = Mock(
            return_value=SimpleNamespace(
                topk_ids=torch.zeros(rows, TOPK, dtype=torch.int64),
                topk_weights=torch.ones(rows, TOPK),
            )
        )
        stock_topk.routing_inputs.return_value = (None, None)
        if not flag or gfx1250:
            moe.topk = stock_topk
        gfx1250_mega = Mock()
        gfx1250_mega.forward.return_value = torch.zeros(rows, HIDDEN)
        mode = ForwardMode.EXTEND if extend else ForwardMode.TARGET_VERIFY
        with (
            envs.SGLANG_HIP_DSV4_MEGA_MOE_ROUTER.override(flag),
            envs.SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR.override(LARGE),
            envs.SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR.override(DECODE),
            envs.SGLANG_AMD_FLYDSL_MEGA_QUANT.override("a8w4"),
            patch.object(mega, "_is_gfx1250", gfx1250),
            patch.object(mega, "get_is_capture_mode", lambda: False),
            patch.object(mega, "get_is_extend_in_batch", lambda: extend),
            patch.object(mega, "_get_or_build_mega_moe", lambda *a, **k: fake),
            patch.object(
                mega, "_get_or_build_mega_moe_gfx1250", lambda *a, **k: gfx1250_mega
            ),
            patch.object(mega, "_ep_rank_world", lambda: (0, 8)),
            patch.object(mega, "_recv_token_bound", lambda *a: None),
            patch.object(
                mega,
                "_row_bound_kwargs",
                lambda m, rows, mtpr: {"max_tokens": rows} if bound else {},
            ),
            patch.object(mega, "_swap_layer_weights", lambda *a: None),
            patch.object(topk_module, "_use_aiter", True),
            patch.object(router, "dsv4_mega_route_quant", launch),
            patch.object(router, "get_global_experts_capturer", lambda: None),
            patch.object(
                router,
                "get_global_expert_distribution_recorder",
                lambda: _ExpertDistributionRecorderNoop(),
            ),
            patch.object(topk_module, "is_expert_remapping_enabled", lambda: False),
            patch.object(router, "get_exec", self._exec),
        ):
            hidden = torch.randn(rows, HIDDEN).bfloat16()
            batch = SimpleNamespace(
                forward_mode=mode, contains_image_inputs=lambda: False
            )
            self.output = mega._run_mega_routed(moe, hidden, batch, None)
        return fake, launch, moe

    @staticmethod
    def _exec():
        return SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )

    def test_flag_off_or_gfx1250_keeps_the_stock_router(self):
        for kwargs in (dict(flag=False), dict(flag=True, gfx1250=True)):
            with self.subTest(**kwargs):
                fake, launch, moe = self._run(**kwargs)
                launch.assert_not_called()
                moe.gate.assert_called_once()
                moe.topk.assert_called_once()
                # the stock routes reach the expert call: gfx1250 has its own instance
                expected = [] if kwargs.get("gfx1250") else ["forward"]
                self.assertEqual([c[0] for c in fake.calls], expected)
                self.assertEqual(tuple(self.output.shape), (4, HIDDEN))

    def test_decode_fixed_slot_takes_forward_prequant(self):
        fake, launch, _ = self._run(flag=True)
        self.assertTrue(launch.call_args.kwargs["quantize"])
        # decode rows fit the split-K gate: the launch computes the logits itself
        self.assertIsNotNone(launch.call_args.kwargs["gate_weight"])
        self.assertEqual([c[0] for c in fake.calls], ["forward_prequant"])

    def test_prefill_skips_the_quant_and_runs_forward(self):
        fake, launch, moe = self._run(flag=True, rows=600, extend=True)
        self.assertFalse(launch.call_args.kwargs["quantize"])
        self.assertIsNone(launch.call_args.kwargs["gate_weight"])
        moe.gate.assert_called_once()
        self.assertEqual([c[0] for c in fake.calls], ["forward"])
        self.assertTrue((fake.calls[0][2] == 7).all())

    def test_compact_instance_never_takes_the_prequant_input(self):
        # forward(x) quantizes on its own: the launch skips the quant it would discard
        fake, launch, _ = self._run(flag=True, fixed_slot=False)
        self.assertFalse(launch.call_args.kwargs["quantize"])
        self.assertEqual([c[0] for c in fake.calls], ["forward"])

    def test_route_bound_skips_the_quant(self):
        # an aiter that takes max_tokens runs forward(x, max_tokens=...), not forward_prequant
        fake, launch, _ = self._run(flag=True, bound=True)
        self.assertFalse(launch.call_args.kwargs["quantize"])
        self.assertEqual([c[0] for c in fake.calls], ["forward"])
        self.assertEqual(fake.calls[0][3], {"max_tokens": 4})


class TestMegaPrequantInputs(CustomTestCase):
    def test_only_the_fixed_slot_fp8_instance_accepts_the_quant(self):
        route = router.MegaRoute(
            router_logits=torch.zeros(2, EXPERTS, dtype=torch.bfloat16),
            topk_ids=torch.zeros(2, TOPK, dtype=torch.int32),
            topk_weights=torch.zeros(2, TOPK),
            a1=torch.zeros(2, HIDDEN, dtype=torch.float8_e4m3fn),
            a1_scale=torch.zeros(2, HIDDEN // 32, dtype=torch.uint8),
        )
        self.assertIsNotNone(
            router.mega_prequant_inputs(_FakeMega(fixed_slot=True), route, 2)
        )
        for fake in (
            _FakeMega(fixed_slot=False),
            _FakeMega(fixed_slot=True, a_dtype="fp4"),
        ):
            self.assertIsNone(router.mega_prequant_inputs(fake, route, 2))
        no_quant = router.MegaRoute(
            router_logits=route.router_logits,
            topk_ids=route.topk_ids,
            topk_weights=route.topk_weights,
        )
        self.assertIsNone(
            router.mega_prequant_inputs(_FakeMega(fixed_slot=True), no_quant, 2)
        )


class TestRouteEligibility(CustomTestCase):
    def test_unsupported_layers_fall_back_before_any_gate_call(self):
        cases = {
            "not_dsv4": _moe(deepseek_v4=False),
            "fused_shared": _moe(fused_shared=1),
            "256_experts": _moe(experts=256),
            "grouped": _moe(
                _topk(use_grouped_topk=True, topk_group=1, num_expert_group=1)
            ),
            "log1p": _moe(_topk(sqrtsoftplus_log1p=True)),
            "bias_shape": _moe(_topk(correction_bias=torch.zeros(256))),
        }
        hidden = torch.zeros(600, HIDDEN, dtype=torch.bfloat16)
        with patch.object(topk_module, "_use_aiter", True):
            for name, moe in cases.items():
                with self.subTest(name):
                    self.assertIsNone(
                        router.dsv4_mega_route(moe, hidden, None, quantize=False)
                    )
                    moe.gate.assert_not_called()


class TestRoutingInputs(CustomTestCase):
    """The EPLB map follows _post_process_topk_ids's HIP branch."""

    def _inputs(self, *, remap, load_buffer, algorithm="static"):
        dmap = torch.arange(EXPERTS, dtype=torch.int32)
        info = SimpleNamespace(
            ep_dispatch_algorithm=algorithm,
            partial_logical_to_rank_dispatch_physical_map=dmap,
        )
        topk = _topk()
        topk.routing_inputs = lambda: (torch.tensor([3], dtype=torch.int32), info)
        recorder = Mock()
        recorder.get_current_pass_count_buffer.return_value = load_buffer
        fused_record = load_buffer is not None
        with (
            envs.SGLANG_AITER_MEGA_EPLB_PREFILL_ONLY.override(fused_record),
            envs.SGLANG_AITER_MEGA_EPLB_FUSED_MAP_RECORD.override(fused_record),
            envs.SGLANG_AITER_MEGA_RANK_SYNC.override(fused_record),
            patch.object(
                router,
                "get_moe_a2a_backend",
                lambda: SimpleNamespace(is_megamoe=lambda: True),
            ),
            patch.object(
                router, "get_global_expert_distribution_recorder", lambda: recorder
            ),
            patch.object(topk_module, "is_expert_remapping_enabled", lambda: remap),
        ):
            return router._topk_routing_inputs(topk, device=torch.device("cpu")), dmap

    def test_map_only_under_remapping_or_the_fused_record(self):
        inputs, _ = self._inputs(remap=False, load_buffer=None)
        self.assertIsNone(inputs.dispatch_map)
        inputs, dmap = self._inputs(remap=True, load_buffer=None)
        self.assertIs(inputs.dispatch_map, dmap)
        buf = torch.zeros(EXPERTS, dtype=torch.int32)
        inputs, dmap = self._inputs(remap=False, load_buffer=buf)
        self.assertIs(inputs.dispatch_map, dmap)
        self.assertIs(inputs.load_buffer, buf)

    def test_non_static_dispatch_falls_back(self):
        for algorithm in ("dynamic", "fake", "lp"):
            inputs, _ = self._inputs(remap=True, load_buffer=None, algorithm=algorithm)
            self.assertIsNone(inputs, algorithm)

    def test_recorder_ids_only_for_a_real_recorder_with_padding(self):
        ntnp = torch.tensor([3])
        with patch.object(
            router,
            "get_global_expert_distribution_recorder",
            lambda: _ExpertDistributionRecorderNoop(),
        ):
            self.assertFalse(router._record_ids_needed(ntnp))
        with patch.object(router, "get_global_expert_distribution_recorder", Mock):
            self.assertTrue(router._record_ids_needed(ntnp))
            self.assertFalse(router._record_ids_needed(None))


if __name__ == "__main__":
    unittest.main()
