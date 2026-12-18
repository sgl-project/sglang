import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.kernels.ops.attention.ernie55.swapab_attention import _mla_splits
from sglang.kernels.ops.gemm.ernie55_skinny_gemm import (
    skinny_config,
    skinny_linear_bf16,
)
from sglang.kernels.ops.speculative.dspark.ernie55_markov_block import (
    fused_markov_eligible,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe.ernie55_low_latency_moe import Ernie5_5LowLatencyMoE
from sglang.srt.layers.quantization import ernie55_low_latency_gemm as ll_gemm
from sglang.srt.layers.quantization.ernie55_low_latency_gemm import (
    Ernie5_5LowLatencyGemm,
    _swizzle_act_sf,
    _unswizzle_act_sf,
    is_swizzled_sf,
)
from sglang.srt.layers.quantization.halops_mxfp8 import swizzle_scale_to_sfatom
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import ernie55_low_latency_attention as attention
from sglang.srt.models import ernie55_low_latency_mhc as ll_mhc
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestErnie55LowLatencyLowl27Port(CustomTestCase):
    def test_max_tokens_config_and_moe_cap(self):
        with envs.SGLANG_ERNIE55_LOW_LATENCY_MAX_TOKENS.override(32):
            self.assertEqual(Ernie5_5LowLatencyGemm.max_tokens(), 32)
        with envs.SGLANG_ERNIE55_LOW_LATENCY_MAX_TOKENS.override(16):
            self.assertEqual(Ernie5_5LowLatencyGemm.max_tokens(), 16)
        with envs.SGLANG_ERNIE55_LOW_LATENCY_MAX_TOKENS.override(64):
            self.assertEqual(Ernie5_5LowLatencyGemm.max_tokens(), 32)

        moe = Ernie5_5LowLatencyMoE.__new__(Ernie5_5LowLatencyMoE)
        moe.prepared = True
        with (
            envs.SGLANG_ERNIE55_LOW_LATENCY_MAX_TOKENS.override(32),
            patch(
                "sglang.srt.layers.moe.ernie55_low_latency_moe.get_is_extend_in_batch",
                return_value=False,
            ),
        ):
            self.assertTrue(moe.should_run(1))
            self.assertTrue(moe.should_run(16))
            self.assertTrue(moe.should_run(17))
            self.assertTrue(moe.should_run(32))
            self.assertFalse(moe.should_run(33))
        with (
            envs.SGLANG_ERNIE55_LOW_LATENCY_MAX_TOKENS.override(16),
            patch(
                "sglang.srt.layers.moe.ernie55_low_latency_moe.get_is_extend_in_batch",
                return_value=False,
            ),
        ):
            self.assertTrue(moe.should_run(16))
            self.assertFalse(moe.should_run(17))

        calls = []
        moe._fc1_plan = None

        def fake_chunk(x_chunk, out_chunk, ws):
            calls.append((int(x_chunk.shape[0]), ws))
            out_chunk.copy_(x_chunk)

        moe._workspaces = ("narrow", "wide0", "wide1")
        moe._run_chunk = fake_chunk
        for m, expected in (
            (8, [(8, "narrow")]),
            (16, [(16, "wide0")]),
            (17, [(9, "wide0"), (8, "narrow")]),
            (28, [(14, "wide0"), (14, "wide1")]),
            (32, [(16, "wide0"), (16, "wide1")]),
        ):
            calls.clear()
            x = torch.randn(m, 8, dtype=torch.bfloat16)
            out = moe.run(x)
            self.assertEqual(calls, expected)
            self.assertTrue(torch.equal(out, x))

    def test_act_sf_swizzle_roundtrip_matches_sfatom(self):
        for m in (1, 6, 8, 16, 24, 32):
            for k in (1024, 4096):
                cols = k // 32
                sf = torch.randint(1, 250, (m, cols), dtype=torch.uint8)
                swz = _swizzle_act_sf(sf, m)
                self.assertEqual(tuple(swz.shape), (128, cols))
                self.assertTrue(is_swizzled_sf(swz, m))
                self.assertFalse(is_swizzled_sf(sf, m))
                restored = _unswizzle_act_sf(swz, m)
                self.assertTrue(torch.equal(restored, sf))

                padded = torch.full((128, cols), 127, dtype=torch.uint8)
                padded[:m].copy_(sf)
                ref = swizzle_scale_to_sfatom(padded)
                self.assertTrue(torch.equal(_unswizzle_act_sf(ref, m), sf))

    def test_ll_gemm_tc_and_dense_fallback_dispatch(self):
        n, k = 4096, 4096
        w = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
        sfb = torch.full((n, k // 32), 127, dtype=torch.uint8)
        sfb_swz = swizzle_scale_to_sfatom(sfb)
        plan = Ernie5_5LowLatencyGemm(w, sfb, sfb_swz)

        q = torch.zeros((32, k), dtype=torch.float8_e4m3fn)
        sfa_swz = torch.full((128, k // 32), 127, dtype=torch.uint8)
        with (
            envs.SGLANG_ERNIE55_LL_TC.override(True),
            envs.SGLANG_ERNIE55_LL_TC_MIN_M.override(9),
            patch.object(ll_gemm, "_tc_runner", return_value=(object(), object())),
            patch.object(ll_gemm, "_tc_gemm") as mock_tc,
        ):
            self.assertTrue(Ernie5_5LowLatencyGemm.tc_swizzle_ready(32, plan))
            out = plan.run((q, sfa_swz))
            self.assertEqual(tuple(out.shape), (32, n))
            mock_tc.assert_called_once()

        fake_halops = SimpleNamespace(
            dense_gemm=Mock(),
            low_latency_mma_gemm=Mock(),
            group_wise_quant=Mock(),
        )
        with (
            envs.SGLANG_ERNIE55_LL_TC.override(False),
            patch.dict(sys.modules, halops=fake_halops),
        ):
            out = plan.run((q, sfa_swz))
            self.assertEqual(tuple(out.shape), (32, n))
            fake_halops.dense_gemm.assert_called_once()
            fake_halops.low_latency_mma_gemm.assert_not_called()

        q6 = torch.zeros((6, k), dtype=torch.float8_e4m3fn)
        fake_halops.dense_gemm.reset_mock()
        fake_halops.low_latency_mma_gemm.reset_mock()
        with (
            envs.SGLANG_ERNIE55_LL_TC.override(True),
            envs.SGLANG_ERNIE55_LL_TC_MIN_M.override(9),
            patch.dict(sys.modules, halops=fake_halops),
        ):
            out = plan.run((q6, sfa_swz))
            self.assertEqual(tuple(out.shape), (6, n))
            fake_halops.low_latency_mma_gemm.assert_called_once()
            passed_sfa = fake_halops.low_latency_mma_gemm.call_args.args[2]
            self.assertEqual(tuple(passed_sfa.shape), (6, k // 32))

    def test_hca_dispatch_supports_32_tokens(self):
        comm = Mock(
            spec=attention.CustomAllReduceV2, disabled=False, _max_push_size=524288
        )
        group = SimpleNamespace(ca_comm=comm, world_size=4)
        parallel = SimpleNamespace(attn_tp_size=4)
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        hca = attention.Ernie5_5LowLatencyHcaAttention
        parent = attention.Ernie5_5HcaAttention

        def init_projections(layer, *_):
            torch.nn.Module.__init__(layer)
            layer.n_local_heads, layer.head_dim = 16, 512
            layer.wo_a_fp8 = True
            layer.fuse_wqa_wkv = True
            layer.wo_a = Mock(quant_method=Mock(process_weights_after_loading=Mock()))

        with (
            envs.SGLANG_ERNIE55_LOW_LATENCY_MAX_TOKENS.override(32),
            override_platform(is_sm100=True),
            patch.object(attention, "get_tp_group", return_value=group),
            patch.object(attention, "get_parallel", return_value=parallel),
            patch.object(attention, "get_is_capture_mode", return_value=True),
            patch.object(parent, "__init__", init_projections),
            patch.object(parent, "forward") as stock,
            patch.object(hca, "_low_latency_forward") as fused,
        ):
            attn = hca(None, 0, None, "", alt_streams=[object()])
            self.assertEqual(attn._max_tokens, 32)
            self.assertIs(attn(torch.empty(32, 1), None, batch), fused.return_value)
            self.assertIs(attn(torch.empty(33, 1), None, batch), stock.return_value)

    def test_mla_splits_off_gpu_and_scaling(self):
        cpu = torch.device("cpu")
        self.assertEqual(_mla_splits(1, 40, cpu), 40)
        self.assertEqual(_mla_splits(8, 40, cpu), 40)
        self.assertLess(_mla_splits(16, 40, cpu), 40)
        self.assertLess(_mla_splits(32, 40, cpu), 40)
        self.assertGreaterEqual(_mla_splits(32, 40, cpu), 1)

    def test_skinny_gemm_configs_and_cpu_fallback(self):
        for shape in ((1024, 4096), (192, 4096), (50304, 4096)):
            cfg16, bm16 = skinny_config(16, *shape)
            cfg32, bm32 = skinny_config(32, *shape)
            self.assertIsNotNone(cfg16)
            self.assertEqual(bm16, 16)
            self.assertIsNotNone(cfg32)
            self.assertEqual(bm32, 32)
        self.assertIsNone(skinny_config(33, 1024, 4096))
        x = torch.zeros((16, 4096), dtype=torch.bfloat16)
        w = torch.zeros((1024, 4096), dtype=torch.bfloat16)
        self.assertIsNone(skinny_linear_bf16(x, w, torch.float32))

    def test_markov_eligible_guards(self):
        head = SimpleNamespace(
            _tp_shard=SimpleNamespace(org_vocab_start=0, org_vocab_end=1024),
            _shard_group=SimpleNamespace(world_size=4),
            _opt_markov_w2_bf16=True,
            markov_rank=256,
            markov_w1=SimpleNamespace(
                weight=torch.zeros((4096, 256), dtype=torch.bfloat16)
            ),
            markov_w2=SimpleNamespace(
                weight=torch.zeros((4096, 256), dtype=torch.bfloat16)
            ),
            step_logits_activation=None,
            step_softcap=None,
            step_vocab_limit=None,
        )
        base_cpu = torch.zeros((4, 7, 1024), dtype=torch.bfloat16)
        with envs.SGLANG_ERNIE55_LOW_LATENCY_DECODE.override(True):
            self.assertFalse(fused_markov_eligible(head, base_cpu))
        with envs.SGLANG_ERNIE55_LOW_LATENCY_DECODE.override(False):
            self.assertFalse(fused_markov_eligible(head, base_cpu))

    def test_mhc_chain_uses_configured_max_tokens(self):
        layer = SimpleNamespace(config=SimpleNamespace(hidden_size=4096))
        fake_halops = SimpleNamespace(get_workspace_for_mhc=Mock(return_value="ws"))
        fake_group = SimpleNamespace(
            cpu_group=SimpleNamespace(group_name="tp"), rank_in_group=0, world_size=4
        )
        with (
            envs.SGLANG_ERNIE55_LOW_LATENCY_MAX_TOKENS.override(32),
            patch.dict(sys.modules, halops=fake_halops),
            patch.object(ll_mhc.Ernie5_5LowLatencyMhcChain, "_workspaces", {}),
            patch.object(
                ll_mhc,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_group=fake_group),
            ),
            patch("torch.cuda.Stream", return_value=object()),
        ):
            ll_mhc.Ernie5_5LowLatencyMhcChain([layer], [0])
            self.assertEqual(fake_halops.get_workspace_for_mhc.call_args.args[0], 32)

    def test_hca_per_plan_swizzle_ready_and_chunked_ll_fallback(self):
        """Per-plan SM budgets allow swizzle when q_plan needs > gate_sms tiles."""
        k = 1024
        q_w = torch.zeros((8192, k), dtype=torch.float8_e4m3fn)
        q_sfb = torch.full((8192, k // 32), 127, dtype=torch.uint8)
        q_plan = Ernie5_5LowLatencyGemm(q_w, q_sfb, swizzle_scale_to_sfatom(q_sfb))
        g_w = torch.zeros((2048, k), dtype=torch.float8_e4m3fn)
        g_sfb = torch.full((2048, k // 32), 127, dtype=torch.uint8)
        g_plan = Ernie5_5LowLatencyGemm(g_w, g_sfb, swizzle_scale_to_sfatom(g_sfb))
        with (
            envs.SGLANG_ERNIE55_LL_TC.override(True),
            envs.SGLANG_ERNIE55_LL_TC_MIN_M.override(9),
            patch.object(ll_gemm, "_tc_runner", return_value=(object(), object())),
        ):
            self.assertFalse(
                Ernie5_5LowLatencyGemm.tc_swizzle_ready(32, q_plan, g_plan, sm_count=62)
            )
            self.assertTrue(
                Ernie5_5LowLatencyGemm.tc_swizzle_ready(32, q_plan, sm_count=116)
            )
            self.assertTrue(
                Ernie5_5LowLatencyGemm.tc_swizzle_ready(32, g_plan, sm_count=62)
            )

        n_unaligned, k_mla = 1600, 4096
        w_mla = torch.zeros((n_unaligned, k_mla), dtype=torch.float8_e4m3fn)
        sfb_mla = torch.full((n_unaligned, k_mla // 32), 127, dtype=torch.uint8)
        plan_mla = Ernie5_5LowLatencyGemm(w_mla, sfb_mla, None)
        q_mla = torch.zeros((28, k_mla), dtype=torch.float8_e4m3fn)
        sfa_mla = torch.full((28, k_mla // 32), 127, dtype=torch.uint8)
        fake_halops = SimpleNamespace(
            dense_gemm=Mock(),
            low_latency_mma_gemm=Mock(),
        )
        with (
            envs.SGLANG_ERNIE55_LL_TC.override(False),
            patch.dict(sys.modules, halops=fake_halops),
        ):
            out = plan_mla.run((q_mla, sfa_mla))
            self.assertEqual(tuple(out.shape), (28, n_unaligned))
            self.assertEqual(fake_halops.low_latency_mma_gemm.call_count, 2)
            self.assertEqual(
                fake_halops.low_latency_mma_gemm.call_args_list[0].args[0].shape[0], 16
            )
            self.assertEqual(
                fake_halops.low_latency_mma_gemm.call_args_list[1].args[0].shape[0], 12
            )

    def test_mla_one_wave_splits_and_hc_head_cluster_guard(self):
        """MLA split-KV fits one wave on 148 SMs and hc_head cluster rejects CPU."""
        from sglang.kernels.ops.layernorm.ernie55_hc_head import (
            can_use_hc_head_cluster,
        )

        cpu = torch.device("cpu")
        self.assertEqual(_mla_splits(32, 34, cpu), 4)
        self.assertEqual(_mla_splits(16, 34, cpu), 9)
        self.assertFalse(
            can_use_hc_head_cluster(torch.empty((4, 4, 4096), dtype=torch.bfloat16), 32)
        )

    def test_moe_can_defer_all_reduce_guards(self):
        from sglang.srt.layers.moe import ernie55_low_latency_moe as ll_moe

        moe = Ernie5_5LowLatencyMoE.__new__(Ernie5_5LowLatencyMoE)
        moe.prepared = True
        moe._fc1_shared_plan = object()
        moe._fc2_shared_plan = object()
        moe._router_done = object()
        with (
            envs.SGLANG_ERNIE55_LOW_LATENCY_MAX_TOKENS.override(32),
            patch.object(ll_moe, "get_is_extend_in_batch", return_value=False),
            patch.object(ll_moe, "_get_w4a8_moe_ops", return_value=(Mock(), Mock())),
        ):
            self.assertFalse(moe.can_defer_all_reduce(16))
            self.assertTrue(moe.can_defer_all_reduce(17))
            self.assertTrue(moe.can_defer_all_reduce(32))
            self.assertFalse(moe.can_defer_all_reduce(33))
        with (
            envs.SGLANG_ERNIE55_LOW_LATENCY_MAX_TOKENS.override(32),
            patch.object(ll_moe, "get_is_extend_in_batch", return_value=False),
            patch.object(ll_moe, "_get_w4a8_moe_ops", return_value=None),
        ):
            self.assertFalse(moe.can_defer_all_reduce(32))

    def test_dspark_ll_guards(self):
        from sglang.srt.models import ernie55_dspark as dspark_mod

        with (
            envs.SGLANG_ERNIE55_LOW_LATENCY_DECODE.override(True),
            envs.SGLANG_ERNIE55_LOW_LATENCY_MAX_TOKENS.override(32),
            patch.object(dspark_mod, "get_is_capture_mode", return_value=True),
        ):
            self.assertTrue(dspark_mod.Ernie5_5DSparkAttention._ll_active(28))
            self.assertFalse(dspark_mod.Ernie5_5DSparkAttention._ll_active(33))
        with (
            envs.SGLANG_ERNIE55_LOW_LATENCY_DECODE.override(True),
            patch.object(dspark_mod, "get_is_capture_mode", return_value=False),
        ):
            self.assertFalse(dspark_mod.Ernie5_5DSparkAttention._ll_active(28))

        model = dspark_mod.Ernie5_5_MoeForCausalLMDSpark.__new__(
            dspark_mod.Ernie5_5_MoeForCausalLMDSpark
        )
        model._ll_lm_head_plan = None
        model._use_fp32_lm_head = False
        model.lm_head = SimpleNamespace(
            weight=torch.zeros((128, 128), dtype=torch.bfloat16), quant_method=None
        )
        with envs.SGLANG_ERNIE55_LOW_LATENCY_DECODE.override(True):
            self.assertIsNone(model._ensure_ll_lm_head_plan())


if __name__ == "__main__":
    unittest.main()
