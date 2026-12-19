import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups import moe_hook
from sglang.srt.hardware_backend.npu.moe import deepgemm_mega_moe as adapter
from sglang.srt.layers.moe.moe_runner.base import FusedOpPool, MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestAscendDeepGemm(unittest.TestCase):
    def test_fused_path_preserves_remote_routes_and_enters_kernel_when_idle(self):
        config = MoeRunnerConfig(
            num_experts=8, num_local_experts=4, num_fused_shared_experts=0
        )
        with (
            patch(
                "sglang.srt.layers.moe.token_dispatcher.standard.get_parallel",
                return_value=SimpleNamespace(moe_ep_size=2, moe_ep_rank=0),
            ),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.standard.get_lora",
                return_value=SimpleNamespace(enable_lora=False, lora_paths=None),
            ),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.standard.should_use_flashinfer_cutlass_moe_fp4_allgather",
                return_value=False,
            ),
        ):
            dispatcher = StandardDispatcher(config, keep_global_expert_ids=True)
        self.assertFalse(dispatcher.prebuild_pending)

        buffer = SimpleNamespace(
            x=torch.empty((2, 64), dtype=torch.float8_e4m3fn),
            x_sf=torch.empty((2, 1), dtype=torch.int16),
            topk_idx=torch.empty((2, 2), dtype=torch.int64),
            topk_weights=torch.empty((2, 2), dtype=torch.float32),
        )
        config.layer = SimpleNamespace(_ascend_deepgemm_buffer=buffer)
        weights = SimpleNamespace(
            w13_weight=None, w2_weight=None, w13_weight_scale=None, w2_weight_scale=None
        )
        quant = ModuleType("sgl_kernel_npu.operators.quant")
        quant.dynamic_mx_quant = Mock(
            return_value=(
                torch.ones(2, 64).to(torch.float8_e4m3fn),
                torch.tensor([[[123, 129]], [[124, 130]]], dtype=torch.uint8),
            )
        )
        kernel = Mock(side_effect=lambda out, *_: out.fill_(7))
        fused = FusedOpPool.get_fused_func("ascend_deepgemm", "ascend")

        with (
            patch.dict("sys.modules", {quant.__name__: quant}),
            patch.object(
                adapter,
                "_deepgemm",
                return_value=SimpleNamespace(fp8_fp4_mega_moe=kernel),
            ),
        ):
            x = torch.ones((2, 64), dtype=torch.bfloat16)
            routes = StandardTopKOutput(
                torch.tensor([[0.5, 0.5], [0.25, 0.75]]),
                torch.tensor([[5, 1], [6, 7]]),
                None,
            )
            result = fused(dispatcher.dispatch(x, routes), weights, config)
            self.assertIsNone(dispatcher.local_expert_mapping)
            self.assertEqual(buffer.topk_idx.tolist(), [[5, 1], [6, 7]])
            self.assertEqual(buffer.topk_weights[0].tolist(), [0.5, 0.5])
            self.assertEqual(buffer.x_sf[0].view(torch.uint8).tolist(), [123, 129])
            self.assertTrue(
                torch.equal(dispatcher.combine(result), torch.full_like(x, 7))
            )

            # Replay can reuse the same bucket and IDs with fewer live rows.
            routes.topk_weights[1].zero_()
            fused(dispatcher.dispatch(x, routes), weights, config)
            self.assertEqual(buffer.topk_idx.tolist(), [[5, 1], [-1, -1]])
            self.assertEqual(routes.topk_ids[1].tolist(), [6, 7])
            self.assertEqual(kernel.call_args.args[0].shape, (2, 64))

            empty_routes = StandardTopKOutput(
                routes.topk_weights[:0], routes.topk_ids[:0], None
            )
            result = fused(dispatcher.dispatch(x[:0], empty_routes), weights, config)
            self.assertEqual(dispatcher.combine(result).shape, (0, 64))
            self.assertEqual(kernel.call_count, 3)
            self.assertEqual(kernel.call_args.args[0].shape, (1, 64))
            self.assertEqual(buffer.topk_idx[0].tolist(), [-1, -1])
            self.assertEqual(buffer.topk_weights[0].tolist(), [0.0, 0.0])
            self.assertEqual(quant.dynamic_mx_quant.call_count, 2)

    def test_startup_accepts_decode_graph_and_bounds_prefill_capture(self):
        eager = SimpleNamespace(backend=Backend.DISABLED)
        cfg = SimpleNamespace(
            moe_a2a_backend="ascend_deepgemm",
            ep_size=8,
            dcp_size=2,
            attn_cp_size=1,
            enable_torch_compile=False,
            moe_runner_backend="ascend",
            speculative_algorithm=None,
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
            enable_eplb=False,
            ep_num_redundant_experts=0,
            init_expert_location="trivial",
            enable_lora=False,
            lora_paths=None,
            enable_prefill_cp=False,
            cuda_graph_config=SimpleNamespace(prefill=eager, decode=eager),
            chunked_prefill_size=9,
            max_prefill_tokens=9,
            max_running_requests=4,
            enable_mixed_chunk=False,
        )
        model = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"]),
            dtype=torch.bfloat16,
        )
        with (
            patch.object(moe_hook, "resolved_view", return_value=cfg),
            patch.object(moe_hook, "model_config_of", return_value=model),
            patch.object(
                moe_hook, "get_platform", return_value=SimpleNamespace(is_npu=True)
            ),
            patch.object(moe_hook, "attn_tp_size_of", return_value=8),
            patch.object(moe_hook, "max_prefill_buffer_tokens", return_value=9),
            moe_hook.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                15
            ),
        ):
            with self.assertRaisesRegex(ValueError, "16 padded rows"):
                moe_hook.validate_ascend_deepgemm(cfg)
            capacity = (
                moe_hook.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK
            )
            cfg.cuda_graph_config.decode = SimpleNamespace(backend=Backend.FULL)
            with capacity.override(16):
                moe_hook.validate_ascend_deepgemm(cfg)
                cfg.cuda_graph_config.prefill = SimpleNamespace(
                    backend=Backend.BREAKABLE, bs=[8, 24], max_bs=24
                )
                with self.assertRaisesRegex(ValueError, "DCP requires"):
                    moe_hook.validate_ascend_deepgemm(cfg)
                cfg.dcp_size = 1
                with self.assertRaisesRegex(ValueError, "24 padded rows"):
                    moe_hook.validate_ascend_deepgemm(cfg)
            with capacity.override(24):
                moe_hook.validate_ascend_deepgemm(cfg)
                cfg.enable_torch_compile = True
                with self.assertRaisesRegex(
                    ValueError, "requires torch.compile disabled"
                ):
                    moe_hook.validate_ascend_deepgemm(cfg)


if __name__ == "__main__":
    unittest.main()
