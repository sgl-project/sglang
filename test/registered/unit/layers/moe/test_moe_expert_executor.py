"""CPU-only tests for out-of-tree MoE expert executor selection."""

import ast
import pathlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.platforms as platforms_module
from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.ep_moe import layer as ep_moe_layer
from sglang.srt.layers.moe.expert_executor import (
    MoeExpertExecutorContext,
    build_moe_expert_executor_context,
)
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


def _context(model_family: str = "gemma4") -> MoeExpertExecutorContext:
    return MoeExpertExecutorContext(
        model_family=model_family,
        layer_id=3,
        num_experts=4,
        num_redundant_experts=0,
        hidden_size=8,
        intermediate_size=16,
        top_k=2,
        activation="gelu",
        reduce_results=True,
        quant_config=None,
        prefix="model.layers.3.moe.experts",
        tp_size=2,
        moe_tp_size=1,
        moe_ep_size=2,
    )


class _FakeExecutor(torch.nn.Module):
    """Minimal #41635-compliant OOT executor (no FusedMoE-internal attributes)."""

    last_instance = None

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = dict(kwargs)
        self.runner_backend = MoeRunnerBackend.TRITON
        self.w13_weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.w2_weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.w13_weight.weight_loader = mock.Mock()
        self.w2_weight.weight_loader = mock.Mock()
        self.topk_output = None
        _FakeExecutor.last_instance = self

    def forward(self, hidden_states, topk_output):
        self.topk_output = topk_output
        return hidden_states + 1


class _FakeTopK(torch.nn.Module):
    last_instance = None

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.topk_config = SimpleNamespace(output_format=None)
        self.output = SimpleNamespace(format=None)
        self.inputs = None
        self.runner_backend = None
        self.routing_method_type = None
        _FakeTopK.last_instance = self

    def bind_runner_backend(self, runner_backend, routing_method_type=None):
        self.runner_backend = runner_backend
        self.routing_method_type = routing_method_type

    def forward(self, hidden_states, router_logits, **kwargs):
        self.inputs = (hidden_states, router_logits)
        return self.output


class _FakeLinear(torch.nn.Module):
    def __init__(self, input_size, output_size, *args, **kwargs):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.weight = torch.nn.Parameter(
            torch.zeros(output_size, input_size), requires_grad=False
        )
        self.bias = None
        self.skip_bias_add = False

    def forward(self, x):
        return torch.zeros(x.shape[0], self.output_size, dtype=x.dtype), None


class _FakeGate(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.e_score_correction_bias = None

    def forward(self, x, *args, **kwargs):
        return torch.zeros(x.shape[0], 8, dtype=x.dtype)


class _FakeSharedMLP(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.gate_up_proj = SimpleNamespace(
            quant_method=SimpleNamespace(), weight=torch.zeros(1)
        )

    def forward(self, x, *args, **kwargs):
        return torch.zeros_like(x)


class _OutOfTreePlatformWithoutExecutor(SRTPlatform):
    _enum = PlatformEnum.OOT


class _RecordingOOTPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT
    device_name = "ref_oot"
    device_type = "ref_oot"

    def __init__(self, executor_cls=_FakeExecutor) -> None:
        self.contexts: list[MoeExpertExecutorContext] = []
        self._executor_cls = executor_cls

    def get_moe_expert_executor_cls(self, context: MoeExpertExecutorContext):
        self.contexts.append(context)
        return self._executor_cls


class _StandardA2ABackend:
    def is_mori_epv2(self):
        return False

    def is_mori(self):
        return False

    def is_deepep(self):
        return False

    def is_deepep_v2(self):
        return False

    def is_mooncake(self):
        return False

    def is_nixl(self):
        return False

    def is_pplx(self):
        return False

    def is_none(self):
        return True

    def is_megamoe(self):
        return False

    def is_flashinfer_megamoe(self):
        return False

    def is_ascend_ops(self):
        return False

    def is_ascend_fuseep(self):
        return False

    def is_flashinfer(self):
        return False

    def is_mscclpp(self):
        return False

    def is_ep_a2a(self):
        return False


class _DeepEPA2ABackend(_StandardA2ABackend):
    def is_deepep(self):
        return True

    def is_none(self):
        return False


class TestMoeExpertExecutorResolution(CustomTestCase):
    def test_external_executor_selection_is_model_scoped(self):
        platform = mock.Mock(spec=SRTPlatform)
        platform.is_out_of_tree.return_value = True
        platform.get_moe_expert_executor_cls.side_effect = lambda context: (
            _FakeExecutor if context.model_family == "gemma4" else None
        )
        with (
            mock.patch.object(ep_moe_layer, "current_platform", platform),
            mock.patch.object(
                ep_moe_layer,
                "get_moe_a2a_backend",
                return_value=_StandardA2ABackend(),
            ),
        ):
            gemma_executor = ep_moe_layer.get_moe_impl_class(
                None, context=_context("gemma4")
            )
            qwen_executor = ep_moe_layer.get_moe_impl_class(
                None, context=_context("qwen")
            )

        self.assertIs(gemma_executor, _FakeExecutor)
        self.assertIs(qwen_executor, ep_moe_layer.FusedMoE)
        self.assertEqual(
            platform.get_moe_expert_executor_cls.call_args_list,
            [mock.call(_context("gemma4")), mock.call(_context("qwen"))],
        )

    def test_out_of_tree_platform_decline_preserves_builtin_backend_selection(self):
        platform = _OutOfTreePlatformWithoutExecutor()

        with (
            mock.patch.object(ep_moe_layer, "current_platform", platform),
            mock.patch.object(
                ep_moe_layer,
                "get_moe_a2a_backend",
                return_value=_DeepEPA2ABackend(),
            ),
        ):
            actual = ep_moe_layer.get_moe_impl_class(None, context=_context())

        self.assertIs(actual, ep_moe_layer.DeepEPMoE)

    def test_dynamic_platforms_patch_allow_deepep_and_cuda_invariance(self):
        """Patching platforms/ep_moe_layer current_platform works; CUDA ignores hook; allow_deepep=False keeps FusedMoE."""
        self.assertIsInstance(ep_moe_layer.current_platform, SRTPlatform)

        oot = _RecordingOOTPlatform()
        with (
            mock.patch.object(platforms_module, "current_platform", oot),
            mock.patch.object(
                ep_moe_layer,
                "get_moe_a2a_backend",
                return_value=_DeepEPA2ABackend(),
            ),
        ):
            self.assertIs(
                ep_moe_layer.get_moe_impl_class(
                    None, context=_context("llama4"), allow_deepep=False
                ),
                _FakeExecutor,
            )

        # String-path patch and method-level patch on ep_moe_layer.current_platform both work.
        with mock.patch("sglang.srt.layers.moe.ep_moe.layer.current_platform", oot):
            self.assertIs(
                ep_moe_layer.get_moe_impl_class(None, context=_context("mixtral")),
                _FakeExecutor,
            )
        with (
            mock.patch.object(platforms_module, "current_platform", oot),
            mock.patch.object(
                ep_moe_layer.current_platform,
                "get_moe_expert_executor_cls",
                return_value=_FakeExecutor,
            ) as mock_hook,
        ):
            self.assertIs(
                ep_moe_layer.get_moe_impl_class(None, context=_context("gpt_oss")),
                _FakeExecutor,
            )
            mock_hook.assert_called_once()

        # In-tree CUDA never consults get_moe_expert_executor_cls and preserves
        # DeepEPMoE (allow_deepep=True) vs FusedMoE (allow_deepep=False).
        cuda = CudaSRTPlatform()
        with (
            mock.patch.object(platforms_module, "current_platform", cuda),
            mock.patch.object(
                cuda,
                "get_moe_expert_executor_cls",
                side_effect=AssertionError("in-tree platform must not be queried"),
            ),
            mock.patch.object(
                ep_moe_layer,
                "get_moe_a2a_backend",
                return_value=_DeepEPA2ABackend(),
            ),
        ):
            self.assertIs(
                ep_moe_layer.get_moe_impl_class(None, context=_context("deepseek_v3")),
                ep_moe_layer.DeepEPMoE,
            )
            self.assertIs(
                ep_moe_layer.get_moe_impl_class(
                    None, context=_context("llama4"), allow_deepep=False
                ),
                ep_moe_layer.FusedMoE,
            )

    def test_build_context_reads_parallel_and_keeps_legacy_abi_and_defaults(self):
        # 14-positional-argument construction from #41635 stays intact.
        legacy = MoeExpertExecutorContext(
            "gemma4",
            3,
            4,
            0,
            8,
            16,
            2,
            "gelu",
            True,
            None,
            "model.layers.3.moe.experts",
            2,
            1,
            2,
        )
        self.assertEqual(legacy, _context("gemma4"))

        with get_parallel().override(tp_size=8, moe_tp_size=2, moe_ep_size=4):
            ctx = build_moe_expert_executor_context(
                model_family="gpt_oss",
                layer_id=5,
                num_experts=32,
                num_redundant_experts=2,
                hidden_size=2880,
                intermediate_size=2880,
                top_k=4,
                activation="swiglu",
                prefix="model.layers.5.mlp.experts",
                with_bias=True,
            )
        self.assertEqual(ctx.tp_size, 8)
        self.assertEqual(ctx.moe_tp_size, 2)
        self.assertEqual(ctx.moe_ep_size, 4)
        self.assertFalse(ctx.reduce_results)
        self.assertTrue(ctx.with_bias)
        self.assertTrue(ctx.is_gated)
        self.assertFalse(ctx.apply_router_weight_on_input)
        self.assertEqual(ctx.num_fused_shared_experts, 0)
        self.assertIsNone(ctx.routed_scaling_factor)
        self.assertTrue(ctx.gate_up_interleaved)

    def test_frontier_moe_models_instantiate_and_forward_minimal_oot_executor(self):
        """All 15 newly wired frontier MoE blocks pass accurate contexts and run with a minimal #41635 executor."""
        from sglang.srt.models import (
            deepseek_v2,
            exaone_moe,
            glm4_moe,
            glm4_moe_lite,
            gpt_oss,
            kimi_k3,
            kimi_linear,
            llama4,
            mimo_v2,
            minimax_m2,
            minimax_m3,
            mixtral,
            nemotron_h,
            qwen2_moe,
            qwen3_moe,
        )

        x = torch.zeros(2, 16)

        with (
            get_context().override_server_args(model_path="dummy"),
            get_parallel().override(
                tp_size=1,
                tp_group=None,
                moe_tp_size=1,
                moe_tp_rank=1,
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_ep_group=SimpleNamespace(
                    device_group=SimpleNamespace(rank=lambda: 0, size=lambda: 1)
                ),
            ),
            mock.patch.object(
                torch,
                "mm",
                side_effect=lambda a, b, out_dtype=None: (a @ b).to(
                    out_dtype or a.dtype
                ),
            ),
        ):
            # 1. GPT-OSS: with_bias=True, reduce_results=False, no use_weight_loader_fused,
            # plus weight loader falls back to get_parallel().moe_tp_rank on w2_weight_bias.
            oot = _RecordingOOTPlatform()
            cfg = SimpleNamespace(
                model_type="gpt_oss",
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=0,
                num_local_experts=4,
                num_experts_per_tok=2,
                hidden_act="silu",
                swiglu_limit=7.0,
                dtype=torch.bfloat16,
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(gpt_oss, "TopK", _FakeTopK),
                mock.patch.object(gpt_oss, "TinyGemmLinear", _FakeLinear),
                mock.patch.object(
                    gpt_oss,
                    "get_moe_a2a_backend",
                    return_value=_StandardA2ABackend(),
                ),
            ):
                block = gpt_oss.GptOssSparseMoeBlock(
                    layer_id=1, config=cfg, prefix="model.layers.1.mlp"
                )
                out = block.forward_normal(x)
            self.assertEqual(out.shape, x.shape)
            self.assertEqual(oot.contexts[-1].model_family, "gpt_oss")
            self.assertFalse(oot.contexts[-1].reduce_results)
            self.assertTrue(oot.contexts[-1].with_bias)
            self.assertNotIn("use_weight_loader_fused", block.experts.kwargs)

            # Verify GptOssForCausalLM._load_normal_weights handles minimal executor
            # without experts.moe_tp_rank (zeros w2_weight_bias on moe_tp_rank=1).
            with (
                get_parallel().override(
                    pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
                    enable_dp_lm_head=False,
                ),
                mock.patch.object(
                    gpt_oss,
                    "GptOssModel",
                    side_effect=lambda *a, **k: torch.nn.Module(),
                ),
                mock.patch.object(
                    gpt_oss,
                    "ParallelLMHead",
                    side_effect=lambda *a, **k: torch.nn.Module(),
                ),
                mock.patch.object(
                    gpt_oss,
                    "LogitsProcessor",
                    side_effect=lambda *a, **k: torch.nn.Module(),
                ),
            ):
                dummy_model = gpt_oss.GptOssForCausalLM(cfg)
            dummy_experts = _FakeExecutor()
            bias_param = torch.nn.Parameter(torch.zeros(4, 16), requires_grad=False)
            seen_bias = []
            bias_param.weight_loader = lambda p, w, name, shard_id=None: (
                seen_bias.append(w.clone())
            )
            dummy_experts.w2_weight_bias = bias_param
            dummy_model.experts = dummy_experts
            dummy_model._load_normal_weights(
                [("experts.down_proj_bias", torch.ones(4, 16))],
                is_nextn=False,
                weight_name_mapping={},
            )
            self.assertEqual(len(seen_bias), 1)
            self.assertTrue(torch.all(seen_bias[0] == 0))

            # 2. Llama4: allow_deepep=False, reduce_results=False, apply_router_weight_on_input=True.
            oot = _RecordingOOTPlatform()
            cfg_l4 = SimpleNamespace(
                model_type="llama4_text",
                hidden_size=16,
                intermediate_size=32,
                num_local_experts=4,
                num_experts_per_tok=1,
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(llama4, "TopK", _FakeTopK),
                mock.patch.object(llama4, "ReplicatedLinear", _FakeLinear),
                mock.patch.object(llama4, "LlamaMLP", _FakeSharedMLP),
            ):
                block_l4 = llama4.Llama4MoE(
                    config=cfg_l4, layer_id=2, prefix="model.layers.2.feed_forward"
                )
                shared_out, routed_out = block_l4._forward_core_normal(x)
            self.assertEqual((shared_out + routed_out).shape, x.shape)
            self.assertEqual(oot.contexts[-1].model_family, "llama4_text")
            self.assertFalse(oot.contexts[-1].reduce_results)
            self.assertTrue(oot.contexts[-1].apply_router_weight_on_input)

            # 3. Mixtral: allow_deepep=False.
            oot = _RecordingOOTPlatform()
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(mixtral, "TopK", _FakeTopK),
                mock.patch.object(mixtral, "ReplicatedLinear", _FakeLinear),
            ):
                block_mix = mixtral.MixtralMoE(
                    num_experts=8,
                    top_k=2,
                    hidden_size=16,
                    intermediate_size=32,
                    layer_id=0,
                    prefix="model.layers.0.block_sparse_moe",
                )
                out_mix = block_mix(x)
            self.assertEqual(out_mix.shape, x.shape)
            self.assertEqual(oot.contexts[-1].model_family, "mixtral")
            self.assertFalse(oot.contexts[-1].reduce_results)

            # 4. Qwen3-MoE: instantiation + forward.
            oot = _RecordingOOTPlatform()
            cfg_q3 = SimpleNamespace(
                model_type="qwen3_moe",
                hidden_size=16,
                moe_intermediate_size=32,
                num_experts=8,
                num_experts_per_tok=2,
                norm_topk_prob=True,
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(qwen3_moe, "TopK", _FakeTopK),
                mock.patch.object(qwen3_moe, "ReplicatedLinear", _FakeLinear),
                mock.patch.object(
                    qwen3_moe, "is_deepep_class_backend", return_value=False
                ),
            ):
                block_q3 = qwen3_moe.Qwen3MoeSparseMoeBlock(
                    layer_id=0, config=cfg_q3, prefix="model.layers.0.mlp"
                )
                out_q3 = block_q3.forward_normal(x)
            self.assertEqual(out_q3.shape, x.shape)
            self.assertEqual(oot.contexts[-1].model_family, "qwen3_moe")

            # 5. Qwen2-MoE / Qwen3.5-MoE: instantiation + forward.
            oot = _RecordingOOTPlatform()
            cfg_q35 = SimpleNamespace(
                model_type="qwen3_5_moe_text",
                hidden_size=16,
                moe_intermediate_size=32,
                shared_expert_intermediate_size=0,
                num_experts=8,
                num_experts_per_tok=2,
                norm_topk_prob=True,
                hidden_act="silu",
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(qwen2_moe, "TopK", _FakeTopK),
                mock.patch.object(qwen2_moe, "ReplicatedLinear", _FakeLinear),
                mock.patch.object(
                    qwen2_moe,
                    "current_shared_experts",
                    return_value=SimpleNamespace(
                        num_fused_shared_experts=0, appended_by_layer=True
                    ),
                ),
            ):
                block_q35 = qwen2_moe.Qwen2MoeSparseMoeBlock(
                    config=cfg_q35, layer_id=0, prefix="model.layers.0.mlp"
                )
                out_q35 = block_q35(x)
            self.assertEqual(out_q35.shape, x.shape)
            self.assertEqual(oot.contexts[-1].model_family, "qwen3_5_moe_text")
            self.assertFalse(block_q35.supports_deferred_finalize)

            # 6. Nemotron-H: non-gated (is_gated=False), reduce_results=False + forward.
            oot = _RecordingOOTPlatform()
            cfg_nem = SimpleNamespace(
                model_type="nemotron_h",
                hidden_size=16,
                moe_latent_size=None,
                moe_intermediate_size=32,
                n_routed_experts=8,
                num_experts_per_tok=2,
                n_group=1,
                topk_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=2.0,
                mlp_hidden_act="relu2",
                n_shared_experts=0,
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(nemotron_h, "TopK", _FakeTopK),
                mock.patch.object(nemotron_h, "ReplicatedLinear", _FakeLinear),
                mock.patch.object(
                    nemotron_h,
                    "get_moe_a2a_backend",
                    return_value=_StandardA2ABackend(),
                ),
            ):
                block_nem = nemotron_h.NemotronHMoE(
                    config=cfg_nem, layer_idx=3, prefix="model.layers.3.mixer"
                )
                out_nem = block_nem(x)
            self.assertEqual(out_nem.shape, x.shape)
            self.assertEqual(oot.contexts[-1].model_family, "nemotron_h")
            self.assertFalse(oot.contexts[-1].is_gated)
            self.assertFalse(oot.contexts[-1].reduce_results)
            self.assertEqual(oot.contexts[-1].activation, "relu2")

            # 7. EXAONE-MoE: instantiation + forward.
            oot = _RecordingOOTPlatform()
            cfg_ex = SimpleNamespace(
                model_type="exaone_moe",
                hidden_size=16,
                moe_intermediate_size=32,
                num_experts=8,
                num_experts_per_tok=2,
                n_group=1,
                topk_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=1.0,
                num_shared_experts=1,
                hidden_act="silu",
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(exaone_moe, "TopK", _FakeTopK),
                mock.patch.object(exaone_moe, "ReplicatedLinear", _FakeLinear),
                mock.patch.object(exaone_moe, "ExaoneMoEMLP", _FakeSharedMLP),
            ):
                block_ex = exaone_moe.ExaoneMoESparseMoEBlock(
                    config=cfg_ex, layer_id=0, prefix="model.layers.0.mlp"
                )
                out_ex = block_ex(x)
            self.assertEqual(out_ex.shape, x.shape)
            self.assertEqual(oot.contexts[-1].model_family, "exaone_moe")

            # 8. MiniMax-M2: instantiation + forward.
            oot = _RecordingOOTPlatform()
            cfg_mm2 = SimpleNamespace(
                model_type="minimax_m2",
                hidden_size=16,
                intermediate_size=32,
                num_local_experts=8,
                num_experts_per_tok=2,
                scoring_func="sigmoid",
                use_routing_bias=False,
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(minimax_m2, "TopK", _FakeTopK),
                mock.patch.object(minimax_m2, "ReplicatedLinear", _FakeLinear),
            ):
                block_mm2 = minimax_m2.MiniMaxM2MoE(
                    layer_id=0, config=cfg_mm2, prefix="model.layers.0.block_sparse_moe"
                )
                out_mm2 = block_mm2.forward_normal(x)
            self.assertEqual(out_mm2.shape, x.shape)
            self.assertEqual(oot.contexts[-1].model_family, "minimax_m2")

            # 9. MiniMax-M3: gate_up_interleaved=False + forward_normal (no pre_quant_input TypeError).
            oot = _RecordingOOTPlatform()
            cfg_mm3 = SimpleNamespace(
                model_type="minimax_m3",
                hidden_size=16,
                intermediate_size=32,
                num_local_experts=8,
                num_experts_per_tok=2,
                scoring_func="sigmoid",
                use_routing_bias=False,
                routed_scaling_factor=1.0,
                swiglu_alpha=1.0,
                swiglu_limit=7.0,
                hidden_act="silu",
                n_shared_experts=1,
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(minimax_m3, "TopK", _FakeTopK),
                mock.patch.object(minimax_m3, "ReplicatedLinear", _FakeLinear),
                mock.patch.object(minimax_m3, "MiniMaxM3MLP", _FakeSharedMLP),
                mock.patch.object(
                    minimax_m3, "get_num_fused_shared_experts", return_value=0
                ),
                mock.patch.object(
                    minimax_m3,
                    "get_moe_a2a_backend",
                    return_value=_StandardA2ABackend(),
                ),
                mock.patch.object(
                    minimax_m3,
                    "get_moe_runner_backend",
                    return_value=MoeRunnerBackend.TRITON,
                ),
            ):
                block_mm3 = minimax_m3.MiniMaxM3MoE(
                    layer_id=0, config=cfg_mm3, prefix="model.layers.0.block_sparse_moe"
                )
                out_mm3 = block_mm3.forward_normal(x)
            self.assertEqual(out_mm3.shape, x.shape)
            self.assertEqual(oot.contexts[-1].model_family, "minimax_m3")
            self.assertFalse(oot.contexts[-1].gate_up_interleaved)

            # 10. DeepSeek-V2/V3/V4 family: no routed_scaling_factor double-scaling on OOT.
            oot = _RecordingOOTPlatform()
            cfg_ds = SimpleNamespace(
                model_type="deepseek_v3",
                hidden_size=16,
                moe_intermediate_size=32,
                n_routed_experts=8,
                n_shared_experts=None,
                num_experts_per_tok=2,
                n_group=1,
                topk_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=2.5,
                scoring_func="sigmoid",
                hidden_act="silu",
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(deepseek_v2, "TopK", _FakeTopK),
                mock.patch.object(deepseek_v2, "MoEGate", _FakeGate),
                mock.patch.object(
                    deepseek_v2, "get_num_fused_shared_experts", return_value=0
                ),
                mock.patch.object(
                    deepseek_v2,
                    "get_moe_a2a_backend",
                    return_value=_StandardA2ABackend(),
                ),
                mock.patch.object(
                    deepseek_v2,
                    "get_moe_runner_backend",
                    return_value=MoeRunnerBackend.TRITON,
                ),
                mock.patch.object(
                    deepseek_v2,
                    "is_routed_scaling_factor_fused_in_topk",
                    return_value=False,
                ),
            ):
                block_ds = deepseek_v2.DeepseekV2MoE(
                    config=cfg_ds,
                    layer_id=4,
                    quant_config=None,
                    prefix="model.layers.4.mlp",
                )
                out_ds = block_ds.forward_normal(x, skip_shared_experts=True)
            # _FakeExecutor returns x + 1 (=1.0); must NOT be post-multiplied by 2.5.
            self.assertTrue(torch.allclose(out_ds, torch.ones_like(x)))
            self.assertEqual(oot.contexts[-1].model_family, "deepseek_v3")
            self.assertFalse(oot.contexts[-1].reduce_results)
            self.assertEqual(oot.contexts[-1].routed_scaling_factor, 2.5)

            # 11. GLM-4 MoE: instantiation + forward_normal (no double-scaling on OOT).
            oot = _RecordingOOTPlatform()
            cfg_glm4 = SimpleNamespace(
                model_type="glm4_moe",
                hidden_size=16,
                moe_intermediate_size=32,
                n_routed_experts=8,
                n_shared_experts=1,
                num_experts_per_tok=2,
                n_group=1,
                topk_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=2.5,
                hidden_act="silu",
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(glm4_moe, "TopK", _FakeTopK),
                mock.patch.object(glm4_moe, "Glm4MoeGate", _FakeGate),
                mock.patch.object(glm4_moe, "Glm4MoeMLP", _FakeSharedMLP),
                mock.patch.object(
                    glm4_moe, "get_num_fused_shared_experts", return_value=0
                ),
                mock.patch.object(
                    glm4_moe,
                    "get_moe_a2a_backend",
                    return_value=_StandardA2ABackend(),
                ),
                mock.patch.object(
                    glm4_moe,
                    "is_routed_scaling_factor_fused_in_topk",
                    return_value=False,
                ),
            ):
                block_glm4 = glm4_moe.Glm4MoeSparseMoeBlock(
                    config=cfg_glm4, layer_id=0, prefix="model.layers.0.mlp"
                )
                out_glm4 = block_glm4.forward_normal(x)
            self.assertTrue(torch.allclose(out_glm4, torch.ones_like(x)))
            self.assertEqual(oot.contexts[-1].model_family, "glm4_moe")

            # 12. GLM-4 MoE Lite: instantiation + forward_normal (no double-scaling on OOT).
            oot = _RecordingOOTPlatform()
            cfg_glm4l = SimpleNamespace(
                model_type="glm4_moe_lite",
                hidden_size=16,
                moe_intermediate_size=32,
                n_routed_experts=8,
                n_shared_experts=1,
                num_experts_per_tok=2,
                n_group=1,
                topk_group=1,
                norm_topk_prob=True,
                routed_scaling_factor=2.5,
                hidden_act="silu",
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(glm4_moe_lite, "TopK", _FakeTopK),
                mock.patch.object(glm4_moe_lite, "Glm4MoeLiteGate", _FakeGate),
                mock.patch.object(glm4_moe_lite, "Glm4MoeLiteMLP", _FakeSharedMLP),
                mock.patch.object(
                    glm4_moe_lite, "get_num_fused_shared_experts", return_value=0
                ),
                mock.patch.object(
                    glm4_moe_lite,
                    "get_moe_a2a_backend",
                    return_value=_StandardA2ABackend(),
                ),
            ):
                block_glm4l = glm4_moe_lite.Glm4MoeLiteSparseMoeBlock(
                    config=cfg_glm4l, layer_id=0, prefix="model.layers.0.mlp"
                )
                out_glm4l = block_glm4l.forward_normal(x)
            self.assertTrue(torch.allclose(out_glm4l, torch.ones_like(x)))
            self.assertEqual(oot.contexts[-1].model_family, "glm4_moe_lite")

            # 13. MiMo-V2: instantiation + forward_normal.
            oot = _RecordingOOTPlatform()
            cfg_mimo = SimpleNamespace(
                model_type="mimo_v2_flash",
                hidden_size=16,
                moe_intermediate_size=32,
                n_routed_experts=8,
                num_experts_per_tok=2,
                n_group=1,
                topk_group=1,
                norm_topk_prob=True,
                scoring_func="sigmoid",
                hidden_act="silu",
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(mimo_v2, "TopK", _FakeTopK),
                mock.patch.object(mimo_v2, "MoEGate", _FakeGate),
                mock.patch.object(
                    mimo_v2,
                    "get_moe_a2a_backend",
                    return_value=_StandardA2ABackend(),
                ),
            ):
                block_mimo = mimo_v2.MiMoV2MoE(
                    config=cfg_mimo, layer_id=0, prefix="model.layers.0.mlp"
                )
                out_mimo = block_mimo.forward_normal(x)
            self.assertEqual(out_mimo.shape, x.shape)
            self.assertEqual(oot.contexts[-1].model_family, "mimo_v2_flash")

            # 14. Kimi-K3 (standard and latent MoE): instantiation + forward.
            for latent_size in (None, 8):
                with self.subTest(kimi_k3_latent_size=latent_size):
                    oot = _RecordingOOTPlatform()
                    cfg_k3 = SimpleNamespace(
                        model_type="kimi_k3",
                        hidden_size=16,
                        routed_expert_hidden_size=latent_size,
                        moe_intermediate_size=32,
                        num_experts=8,
                        n_routed_experts=8,
                        num_experts_per_token=2,
                        num_expert_group=1,
                        topk_group=1,
                        moe_renormalize=True,
                        routed_scaling_factor=1.0,
                        moe_router_activation_func="sigmoid",
                        hidden_act="silu",
                        activation_situ_beta=1.0,
                        activation_situ_linear_beta=1.0,
                        num_shared_experts=0,
                        latent_moe_use_norm=False,
                        rms_norm_eps=1e-6,
                    )
                    with (
                        mock.patch.object(platforms_module, "current_platform", oot),
                        mock.patch.object(kimi_k3, "TopK", _FakeTopK),
                        mock.patch.object(kimi_k3, "MoEGate", _FakeGate),
                        mock.patch.object(kimi_k3, "ReplicatedLinear", _FakeLinear),
                        mock.patch.object(
                            kimi_k3,
                            "get_moe_a2a_backend",
                            return_value=_StandardA2ABackend(),
                        ),
                        mock.patch.object(
                            kimi_k3,
                            "get_moe_runner_backend",
                            return_value=MoeRunnerBackend.TRITON,
                        ),
                    ):
                        block_k3 = kimi_k3.KimiK3MoE(
                            config=cfg_k3,
                            layer_idx=1,
                            prefix="model.layers.1.mlp",
                        )
                        out_k3 = block_k3(x)
                    self.assertEqual(out_k3.shape, x.shape)
                    self.assertEqual(oot.contexts[-1].model_family, "kimi_k3")
                    self.assertEqual(oot.contexts[-1].hidden_size, latent_size or 16)
                    self.assertFalse(oot.contexts[-1].gate_up_interleaved)

            # 15. Kimi-Linear: instantiation + forward.
            oot = _RecordingOOTPlatform()
            cfg_kl = SimpleNamespace(
                model_type="kimi_linear",
                hidden_size=16,
                intermediate_size=32,
                moe_intermediate_size=32,
                num_experts=8,
                n_routed_experts=8,
                num_experts_per_token=2,
                num_expert_group=1,
                topk_group=1,
                moe_renormalize=True,
                routed_scaling_factor=1.0,
                hidden_act="silu",
                activation_situ_beta=1.0,
                activation_situ_linear_beta=1.0,
                num_shared_experts=None,
            )
            with (
                mock.patch.object(platforms_module, "current_platform", oot),
                mock.patch.object(kimi_linear, "TopK", _FakeTopK),
                mock.patch.object(kimi_linear, "ReplicatedLinear", _FakeLinear),
            ):
                block_kl = kimi_linear.KimiMoE(
                    config=cfg_kl,
                    layer_idx=0,
                    prefix="model.layers.0.mlp",
                )
                out_kl = block_kl(x)
            self.assertEqual(out_kl.shape, x.shape)
            self.assertEqual(oot.contexts[-1].model_family, "kimi_linear")

    def test_wired_frontier_models_always_pass_context_to_get_moe_impl_class(self):
        """Guard that all wired frontier MoE files pass context= to get_moe_impl_class."""
        models_dir = (
            pathlib.Path(__file__).resolve().parents[5]
            / "python"
            / "sglang"
            / "srt"
            / "models"
        )
        wired_files = [
            "deepseek_v2.py",
            "exaone_moe.py",
            "gemma4_causal.py",
            "glm4_moe.py",
            "glm4_moe_lite.py",
            "gpt_oss.py",
            "kimi_k3.py",
            "kimi_linear.py",
            "llama4.py",
            "mimo_v2.py",
            "minimax_m2.py",
            "minimax_m3.py",
            "mixtral.py",
            "nemotron_h.py",
            "qwen2_moe.py",
            "qwen3_moe.py",
        ]
        for filename in wired_files:
            with self.subTest(file=filename):
                tree = ast.parse((models_dir / filename).read_text())
                calls = [
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "get_moe_impl_class"
                ]
                self.assertGreater(
                    len(calls), 0, f"{filename} must call get_moe_impl_class"
                )
                for call in calls:
                    kw_names = {kw.arg for kw in call.keywords}
                    self.assertIn(
                        "context",
                        kw_names,
                        f"{filename}:{call.lineno} missing context= in get_moe_impl_class()",
                    )


if __name__ == "__main__":
    unittest.main()
