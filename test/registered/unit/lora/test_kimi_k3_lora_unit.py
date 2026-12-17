"""CPU-only unit tests for Kimi-K3 / Kimi-K3.1 LoRA contracts."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.kernels.ops.lora.moe.activation import ActivationFn, resolve_situ_params
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.lora.layers import (
    BaseLayerWithLoRA,
    FusedMoEWithLoRA,
    RowParallelLinearWithLoRA,
)
from sglang.srt.lora.lora_config import LoRAConfig, get_normalized_target_modules
from sglang.srt.lora.mem_pool import LoRAMemoryPool
from sglang.srt.lora.moe.families import family_of_layer
from sglang.srt.lora.moe.runner import MoeLoraRunner
from sglang.srt.lora.utils import get_default_hidden_dim, shared_experts_count
from sglang.srt.models import kimi_k3
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestKimiK3LoRAUnit(CustomTestCase):
    def test_kimi_k3_target_module_normalization_and_pool_support(self):
        for cls in (
            kimi_k3.KimiK3LinearForCausalLM,
            kimi_k3.KimiK3ForConditionalGeneration,
        ):
            with self.subTest(model_cls=cls.__name__):
                self.assertEqual(
                    cls.get_lora_target_module_name("model.layers.1.mlp.experts.0.w1"),
                    "gate_proj",
                )
                self.assertEqual(
                    cls.get_lora_target_module_name("experts.0.w2"), "down_proj"
                )
                self.assertEqual(cls.get_lora_target_module_name("w3"), "up_proj")
                # Non-expert qualified projections stay unchanged.
                self.assertEqual(
                    cls.get_lora_target_module_name("self_attn.w1"), "self_attn.w1"
                )
                self.assertEqual(
                    get_normalized_target_modules(
                        [
                            "model.layers.1.mlp.experts.0.w1",
                            "model.layers.1.mlp.experts.0.w2",
                            "model.layers.1.mlp.experts.0.w3",
                            "q_a_proj",
                            "o_proj",
                        ],
                        base_model=cls,
                    ),
                    {
                        "gate_up_proj",
                        "down_proj",
                        "fused_qkv_a_proj_with_mqa",
                        "o_proj",
                    },
                )

                pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
                pool.base_model = cls
                pool.max_lora_rank = 32
                pool.lora_added_tokens_size = 0
                pool.target_modules = {"gate_up_proj", "down_proj"}
                cfg = LoRAConfig.from_dict(
                    {
                        "target_modules": [
                            "block_sparse_moe.experts.0.w1",
                            "block_sparse_moe.experts.0.w2",
                            "block_sparse_moe.experts.0.w3",
                        ],
                        "r": 16,
                        "lora_alpha": 32,
                    }
                )
                self.assertTrue(pool.can_support(cfg))

    def test_shared_experts_count_and_latent_moe_hidden_dims(self):
        cfg = SimpleNamespace(
            hidden_size=7168,
            num_attention_heads=96,
            v_head_dim=128,
            intermediate_size=18432,
            moe_intermediate_size=192,
            first_k_dense_replace=1,
            moe_layer_freq=1,
            num_shared_experts=24,
            routed_expert_hidden_size=3584,
        )
        self.assertEqual(shared_experts_count(cfg), 24)
        self.assertEqual(
            shared_experts_count(SimpleNamespace(n_shared_experts=2)),
            2,
        )
        # Dense layer 0 uses intermediate_size; MoE layer 1 uses moe_intermediate_size * num_shared_experts.
        self.assertEqual(get_default_hidden_dim("gate_up_proj", cfg, 0), (7168, 36864))
        self.assertEqual(get_default_hidden_dim("down_proj", cfg, 0), (18432, 7168))
        self.assertEqual(get_default_hidden_dim("gate_up_proj", cfg, 1), (7168, 9216))
        self.assertEqual(get_default_hidden_dim("down_proj", cfg, 1), (4608, 7168))
        # Routed experts operate in routed_expert_hidden_size (Latent MoE).
        self.assertEqual(
            get_default_hidden_dim("gate_up_proj_moe", cfg, 1), (3584, 384)
        )
        self.assertEqual(get_default_hidden_dim("down_proj_moe", cfg, 1), (192, 3584))

    def test_row_parallel_lora_applies_input_transform(self):
        calls: list[tuple[str, torch.Tensor]] = []

        class _FakeQuantMethod:
            def apply(self, _layer, x, bias=None):
                calls.append(("base", x.clone()))
                return x + 10.0

        class _FakeBackend:
            supports_lora_a_overlap = True

            def get_batch_info(self):
                return SimpleNamespace(has_active_lora=True)

            skip_inactive_lora_batches = False
            skip_inactive_dense_lora = False

            def start_lora_a_overlap(self, x, _a):
                calls.append(("overlap", x.clone()))

            def forward_with_base(
                self,
                _layer,
                x,
                base_fn,
                _lora_a,
                _lora_b,
                _output_offset,
                _lora_offsets,
                all_reduce=None,
            ):
                calls.append(("forward_with_base", x.clone()))
                return base_fn() + 1.0

        base = nn.Module()
        base.tp_group = SimpleNamespace(rank_in_group=0, world_size=1)
        base.input_is_parallel = True
        base.reduce_results = False
        base.skip_bias_add = False
        base.use_dp_attention_reduce = False
        base.bias = None
        base.quant_method = _FakeQuantMethod()
        base.lora_input_transform = lambda t: t * 2.0

        wrapper = RowParallelLinearWithLoRA.__new__(RowParallelLinearWithLoRA)
        nn.Module.__init__(wrapper)
        wrapper.base_layer = base
        wrapper.lora_backend = _FakeBackend()
        wrapper.set_lora = True
        wrapper.A_buffer = torch.zeros(1)
        wrapper.lora_a = torch.zeros(1)
        wrapper.lora_b = torch.zeros(1)
        wrapper.output_offset = torch.zeros(1)
        wrapper.lora_offsets = (0, 2)

        x = torch.tensor([[1.0, 3.0]])
        out, out_bias = wrapper.forward(x)
        self.assertIsNone(out_bias)
        torch.testing.assert_close(out, torch.tensor([[13.0, 17.0]]))
        self.assertEqual(
            [name for name, _ in calls], ["overlap", "forward_with_base", "base"]
        )
        for _, seen in calls:
            torch.testing.assert_close(seen, torch.tensor([[2.0, 6.0]]))

    def test_situ_param_validation_and_runner_admission(self):
        self.assertEqual(
            resolve_situ_params(
                ActivationFn.SITU, num_slices=2, situ_beta=None, situ_linear_beta=None
            ),
            (4.0, 0.0, False),
        )
        self.assertEqual(
            resolve_situ_params(
                ActivationFn.SITU, num_slices=2, situ_beta=4.0, situ_linear_beta=25.0
            ),
            (4.0, 25.0, True),
        )
        with self.assertRaisesRegex(ValueError, "gated"):
            resolve_situ_params(
                ActivationFn.SITU, num_slices=1, situ_beta=4.0, situ_linear_beta=None
            )
        with self.assertRaisesRegex(ValueError, "situ_beta must be positive"):
            resolve_situ_params(
                ActivationFn.SITU, num_slices=2, situ_beta=0.0, situ_linear_beta=None
            )
        with self.assertRaisesRegex(ValueError, "situ_linear_beta must be positive"):
            resolve_situ_params(
                ActivationFn.SITU, num_slices=2, situ_beta=4.0, situ_linear_beta=-1.0
            )

        def _make_layer(runner_config: MoeRunnerConfig):
            dispatcher = StandardDispatcher.__new__(StandardDispatcher)
            dispatcher.skip_local_expert_mapping = False
            quant_method = Mxfp4MoEMethod.__new__(Mxfp4MoEMethod)
            return SimpleNamespace(
                quant_method=quant_method,
                params_dtype=torch.bfloat16,
                dispatcher=dispatcher,
                should_fuse_routed_scaling_factor_in_topk=False,
                with_bias=False,
                moe_runner_config=runner_config,
            )

        k3_cfg = MoeRunnerConfig(
            activation="situ",
            is_gated=True,
            gemm1_alpha=4.0,
            gemm1_clamp_limit=25.0,
            gate_up_interleaved=False,
        )
        k3_layer = _make_layer(k3_cfg)
        self.assertEqual(family_of_layer(k3_layer), "mxfp4")
        self.assertEqual(MoeLoraRunner._admit(k3_layer), "mxfp4")

        for bad_cfg in (
            MoeRunnerConfig(
                activation="situ",
                is_gated=False,
                gemm1_alpha=4.0,
                gate_up_interleaved=False,
            ),
            MoeRunnerConfig(
                activation="situ",
                is_gated=True,
                gemm1_alpha=4.0,
                gate_up_interleaved=True,
            ),
            MoeRunnerConfig(
                activation="silu",
                is_gated=True,
                gemm1_alpha=1.702,
                gate_up_interleaved=False,
            ),
        ):
            with self.subTest(bad_cfg=bad_cfg):
                with self.assertRaises(NotImplementedError):
                    MoeLoraRunner._admit(_make_layer(bad_cfg))

    def test_mxfp4_moe_method_lora_marlin_contract(self):
        with (
            patch(
                "sglang.srt.layers.quantization.mxfp4.get_moe_runner_backend",
                return_value=MoeRunnerBackend.LORA_MARLIN,
            ),
            patch(
                "sglang.srt.layers.quantization.mxfp4.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_megamoe=lambda: False),
            ),
            patch(
                "sglang.srt.layers.quantization.mxfp4.get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(flashinfer_mxfp4_moe_precision="default")
                ),
            ),
        ):
            method = Mxfp4MoEMethod(prefix="layers.1.mlp.experts")
            self.assertTrue(method.use_marlin)
            self.assertFalse(method.fuse_routed_scaling_factor_in_topk)
            method.create_moe_runner(SimpleNamespace(), MoeRunnerConfig())
            self.assertIsNone(method.runner)
            self.assertEqual(
                method.get_moe_runner_backend(SimpleNamespace()),
                MoeRunnerBackend.LORA_MARLIN,
            )

    def test_fused_moe_with_lora_interleaved_gate_up_respects_flag(self):
        def _build_interleaved_flag(gate_up_interleaved: bool) -> bool:
            base = nn.Module()
            base.quant_method = SimpleNamespace()
            base.moe_runner_config = MoeRunnerConfig(
                activation="situ",
                is_gated=True,
                gemm1_alpha=4.0,
                gemm1_clamp_limit=25.0,
                gate_up_interleaved=gate_up_interleaved,
            )
            base.dispatcher = SimpleNamespace()
            base.num_local_experts = 2
            base.should_fuse_routed_scaling_factor_in_topk = False
            base.moe_tp_size = 1
            base.moe_tp_rank = 0
            base.intermediate_size_per_partition = 192
            base.runner = None
            base.run_moe_core = lambda *args, **kwargs: None
            backend = SimpleNamespace(
                name="triton_v2", is_moe_lora=False, lora_workspace=None
            )
            with (
                patch(
                    "sglang.srt.layers.moe.utils.get_moe_runner_backend",
                    return_value=MoeRunnerBackend.LORA_MARLIN,
                ),
                patch.object(
                    MoeLoraRunner,
                    "from_layer",
                    return_value=SimpleNamespace(derived_base_weights=None),
                ),
            ):
                wrapper = FusedMoEWithLoRA(base, backend)
            return wrapper._uses_interleaved_gate_up

        self.assertFalse(_build_interleaved_flag(False))
        self.assertTrue(_build_interleaved_flag(True))

    def test_kimi_k3_shared_lora_uses_forward_with_base_and_unwraps_experts(self):
        # Backend exposing only forward_with_base (like TritonV2LoRABackend).
        seen_calls = []

        class _V2StyleBackend:
            def forward_with_base(
                self,
                layer,
                x,
                base_fn,
                lora_a,
                lora_b,
                output_offset,
                lora_offsets,
            ):
                base_out = base_fn()
                seen_calls.append((layer, x.dtype, base_out.dtype, base_out.data_ptr()))
                base_out.add_(1.0)
                return base_out

        backend = _V2StyleBackend()
        gate_up_proj = SimpleNamespace(
            lora_active=True,
            lora_backend=backend,
            lora_a=None,
            lora_b=None,
            output_offset=None,
            lora_offsets=(0, 4),
        )
        down_proj = SimpleNamespace(
            lora_active=True,
            lora_backend=backend,
            lora_a=None,
            lora_b=None,
            output_offset=None,
            lora_offsets=(0, 2),
            weight=torch.ones((2, 2), dtype=torch.bfloat16),
        )
        moe = kimi_k3.KimiK3MoE.__new__(kimi_k3.KimiK3MoE)
        nn.Module.__init__(moe)
        moe.shared_experts = SimpleNamespace(
            gate_up_proj=gate_up_proj,
            down_proj=down_proj,
            act_fn=lambda t: t[:, :2],
        )

        hidden = torch.ones((1, 2), dtype=torch.bfloat16)
        gate_up_fp32 = torch.zeros((1, 4), dtype=torch.float32)
        gate_up = moe._add_shared_gate_up_lora(gate_up_fp32, hidden)
        self.assertEqual(gate_up.dtype, torch.bfloat16)
        torch.testing.assert_close(gate_up, torch.ones((1, 4), dtype=torch.bfloat16))

        shared_out = torch.zeros((1, 2), dtype=torch.bfloat16)
        shared_ptr = shared_out.data_ptr()

        def _fake_bf16_gemm(a, w, out=None):
            res = a @ w.t()
            out.copy_(res)
            return out

        with patch.object(kimi_k3, "_k3_bf16_gemm", side_effect=_fake_bf16_gemm):
            moe._forward_shared(gate_up, shared_out)
        self.assertEqual(shared_out.data_ptr(), shared_ptr)
        torch.testing.assert_close(
            shared_out, torch.full((1, 2), 3.0, dtype=torch.bfloat16)
        )
        self.assertEqual(len(seen_calls), 2)

        # _o_proj_takes_output disables all_reduce_fusion whenever LoRA is enabled.
        with patch.object(
            kimi_k3,
            "get_lora",
            return_value=SimpleNamespace(enable_lora=True),
        ):
            self.assertFalse(kimi_k3._o_proj_takes_output(SimpleNamespace()))

        # _moe_front_needs_dense_bf16 unwraps BaseLayerWithLoRA around self.experts.
        inner_experts = nn.Module()
        inner_experts.quant_method = SimpleNamespace()
        inner_experts.runner = None
        moe.experts = BaseLayerWithLoRA(inner_experts, SimpleNamespace())
        self.assertTrue(moe._moe_front_needs_dense_bf16)


if __name__ == "__main__":
    unittest.main()
