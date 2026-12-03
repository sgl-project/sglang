"""CPU unit tests for NVFP4 fused-MoE backend dispatch in ModelOptNvFp4FusedMoEMethod.apply.

apply() picks the kernel path from the backend the method resolved in
__init__, not from the process-wide MoE runner backend, which
speculative decoding changes after the weights were prepared. These tests pin
that for the FlashInfer TRT-LLM path, which serves the regular and the routed
TRT-LLM backend from one weight prep.

The platform check and the runner are stubbed and the layer is a bag of small
tensors, so the tests stay on CPU; the kernels are covered on-device.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

# Import modelopt_quant before flashinfer_trtllm (see
# test_modelopt_nvfp4_moe_scales.py for the circular-import reason).
# isort: off

# isort: on
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeRunnerBackend,
    RoutingMethodType,
)
from sglang.test.test_utils import CustomTestCase

NUM_EXPERTS = 8
HIDDEN = 64
INTERMEDIATE = 32


class TestNvFp4MoeDispatch(CustomTestCase):
    def test_hybrid_nvfp4_dispatches_draft_experts(self):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.moe.utils import initialize_moe_config
        from sglang.srt.layers.quantization import fp8, modelopt_quant
        from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
            Mxfp4FlashinferTrtllmMoEMethod,
        )
        from sglang.srt.layers.quantization.mxfp4_marlin_moe import (
            Mxfp4MarlinMoEMethod,
        )
        from sglang.test.test_utils import published_topology

        config = modelopt_quant.HybridFp8NvFp4Config(
            fp8.Fp8Config(is_fp4_experts=True),
            modelopt_quant.ModelOptFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                group_size=16,
                exclude_modules=["stages.*"],
            ),
        )
        layer = FusedMoE.__new__(FusedMoE)
        draft_prefix = "stages.0.mlp.experts"

        with (
            published_topology(moe_runner_backend="marlin"),
            mock.patch.object(modelopt_quant, "get_platform") as get_platform,
            mock.patch.object(modelopt_quant, "ModelOptNvFp4FusedMoEMethod") as nvfp4,
        ):
            initialize_moe_config()
            self.assertIs(
                config.get_quant_method(layer, "model.layers.0.mlp.experts"),
                nvfp4.return_value,
            )
            nvfp4.assert_called_once_with(config.nvfp4_config)

            for arch, expected in (
                ("sm90", Mxfp4MarlinMoEMethod),
                ("sm120", Mxfp4MarlinMoEMethod),
                ("sm100", Mxfp4FlashinferTrtllmMoEMethod),
            ):
                with self.subTest(arch=arch):
                    get_platform.return_value = SimpleNamespace(
                        is_sm90=arch == "sm90", is_sm120=arch == "sm120"
                    )
                    self.assertIsInstance(
                        config.get_quant_method(layer, draft_prefix), expected
                    )

    def test_hybrid_nvfp4_draft_experts_skip_trtllm_off_sm100(self):
        """With a non-Marlin MoE runner, the MXFP4 draft experts of an NVFP4 checkpoint
        on SM90/SM120 must not take the TRT-LLM method, whose cubins are SM100-only;
        the server then failed at draft graph capture. The worker's own GPU decides,
        not device 0 (a Hopper GPU here)."""
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.moe.utils import initialize_moe_config
        from sglang.srt.layers.quantization import (
            fp8,
            modelopt_quant,
            mxfp4_flashinfer_cutlass_moe,
        )
        from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
            Mxfp4FlashinferTrtllmMoEMethod,
        )
        from sglang.srt.layers.quantization.mxfp4_marlin_moe import (
            Mxfp4MarlinMoEMethod,
        )
        from sglang.test.test_utils import published_topology

        config = modelopt_quant.HybridFp8NvFp4Config(
            fp8.Fp8Config(is_fp4_experts=True),
            modelopt_quant.ModelOptFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                group_size=16,
                exclude_modules=["stages.*"],
            ),
        )
        layer = FusedMoE.__new__(FusedMoE)
        layer.intermediate_size_per_partition = 256
        layer.use_flashinfer_trtllm_moe = False
        capabilities = {"sm90": (9, 0), "sm100": (10, 0), "sm120": (12, 0)}
        # The CUTLASS method needs FlashInfer at construction, so it is stubbed on CPU.
        with (
            published_topology(moe_runner_backend="flashinfer_cutlass"),
            mock.patch.object(
                modelopt_quant,
                "get_platform",
                return_value=SimpleNamespace(is_sm90=True, is_sm120=False),
            ),
            mock.patch.object(modelopt_quant, "is_cuda", return_value=True),
            mock.patch.object(
                modelopt_quant, "_worker_device_capability"
            ) as worker_capability,
            mock.patch.object(
                mxfp4_flashinfer_cutlass_moe, "Mxfp4FlashinferCutlassMoEMethod"
            ) as cutlass,
        ):
            initialize_moe_config()
            for arch in ("sm90", "sm120", "sm100"):
                with self.subTest(arch=arch):
                    worker_capability.return_value = capabilities[arch]
                    method = config.get_quant_method(layer, "stages.0.mlp.experts")
                    if arch == "sm100":
                        self.assertIsInstance(method, Mxfp4FlashinferTrtllmMoEMethod)
                    else:
                        self.assertIs(method, cutlass.return_value)
            # 576 per rank (TP4 without EP) breaks CUTLASS's 128 alignment.
            layer.intermediate_size_per_partition = 576
            for arch in ("sm90", "sm120"):
                with self.subTest(arch=arch, width=576):
                    worker_capability.return_value = capabilities[arch]
                    method = config.get_quant_method(layer, "stages.0.mlp.experts")
                    self.assertIsInstance(method, Mxfp4MarlinMoEMethod)
            # A TRT-LLM-configured FusedMoE pads 192 to 256 before create_weights,
            # which CUTLASS accepts.
            layer.intermediate_size_per_partition = 192
            layer.use_flashinfer_trtllm_moe = True
            worker_capability.return_value = capabilities["sm120"]
            method = config.get_quant_method(layer, "stages.0.mlp.experts")
            self.assertIs(method, cutlass.return_value)

    def test_rdma_requires_static_fp4_dispatch_without_nvlink_configuration(self):
        from sglang.srt.layers.quantization import modelopt_quant

        backend = MoeA2ABackend("flashinfer_rdma")
        self.assertFalse(backend.is_flashinfer())
        with (
            mock.patch.object(
                modelopt_quant, "get_moe_a2a_backend", return_value=backend
            ),
            mock.patch.object(modelopt_quant, "MOE_NVFP4_DISPATCH", False),
            mock.patch.object(
                modelopt_quant, "get_flashinfer_a2a_dispatch_type"
            ) as nvlink,
        ):
            self.assertTrue(modelopt_quant._use_nvfp4_dispatch())
            nvlink.assert_not_called()

    def test_cutlass_prescales_top1_router_weights(self):
        """Llama 4's router weight belongs on the MoE input. The CUTLASS runner
        scales each token's hidden states by its top-1 weight and passes unit
        final scales, so the weight is applied once and before the experts."""
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
            _prescale_router_weight_on_input,
        )

        hidden = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
        weights = torch.tensor([[0.5], [2.0], [0.25]], dtype=torch.float32)
        ids = torch.tensor([[1], [0], [3]], dtype=torch.int32)
        dispatch_output = StandardDispatchOutput(
            hidden_states=hidden,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(weights, ids, torch.zeros(3, NUM_EXPERTS)),
        )
        config = SimpleNamespace(apply_router_weight_on_input=True)

        out = _prescale_router_weight_on_input(dispatch_output, config)

        torch.testing.assert_close(out.hidden_states, hidden * weights.to(hidden.dtype))
        self.assertEqual(out.topk_output.topk_weights.dtype, torch.float32)
        torch.testing.assert_close(
            out.topk_output.topk_weights, torch.ones_like(weights)
        )
        self.assertIs(out.topk_output.topk_ids, ids)

    def test_materialized_router_weights_reach_fp8_and_bf16_routed_kernels(self):
        """Materialized custom weights must not be sent to a logits router or normalized again."""
        from sglang.srt.layers.moe import topk as topk_module
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            _fuses_routed_scaling_factor_in_topk,
        )
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as kernels
        from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
        from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
        from sglang.srt.runtime_context import get_parallel

        logits = torch.tensor([[0.0, 1.0, -2.0, 2.0]])
        ids = torch.tensor([[3, 1]], dtype=torch.int32)
        routed_scale = 2.5
        weights = torch.sigmoid(logits).gather(1, ids.long())
        weights = weights / weights.sum(dim=-1, keepdim=True) * routed_scale
        hidden = torch.zeros((1, 4), dtype=torch.bfloat16)
        config = MoeRunnerConfig(
            top_k=2,
            activation="silu",
            num_local_experts=4,
            num_fused_shared_experts=0,
            intermediate_size_per_partition=128,
            routed_scaling_factor=routed_scale,
        )
        expected = (ids.float() * weights).sum(dim=-1, keepdim=True).expand_as(hidden)
        fake_flashinfer = ModuleType("flashinfer.fused_moe")
        fake_flashinfer.Fp8QuantizationType = SimpleNamespace(MxFp8=1, DeepSeekFp8=0)
        fake_core = ModuleType("flashinfer.fused_moe.core")
        fake_core.ActivationType = SimpleNamespace(
            Swiglu=SimpleNamespace(value=0),
            Geglu=SimpleNamespace(value=1),
            Situ=SimpleNamespace(value=2),
        )

        def routed_result(kwargs):
            self.assertEqual(kwargs["routing_method_type"], RoutingMethodType.TopK)
            routing = kwargs["topk_ids"]
            if isinstance(routing, tuple):
                seen_ids, seen_weights = routing
            else:
                seen_ids, seen_weights = routing, kwargs["topk_weights"]
            torch.testing.assert_close(seen_ids, ids)
            torch.testing.assert_close(seen_weights, weights)
            return (
                (seen_ids.float() * seen_weights)
                .sum(dim=-1, keepdim=True)
                .expand_as(hidden)
                .to(hidden.dtype)
            )

        def fp8_kernel(**kwargs):
            kwargs["output"].copy_(routed_result(kwargs))

        def bf16_kernel(**kwargs):
            return routed_result(kwargs)

        fake_flashinfer.trtllm_bf16_routed_moe = bf16_kernel
        common = dict(
            w13_weight=torch.zeros((4, 256, 4)),
            w2_weight=torch.zeros((4, 4, 128)),
            global_num_experts=4,
            local_num_experts=4,
            local_expert_offset=0,
            routing_method_type=None,
            intermediate_size=128,
        )
        quant_info = SimpleNamespace(
            **common,
            block_quant=True,
            use_mxfp8=False,
            weight_block_k=128,
            w13_weight_scale_inv=torch.ones((4, 2, 1)),
            w2_weight_scale_inv=torch.ones((4, 1, 1)),
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=None,
            activation_type=None,
        )
        bf16_info = kernels.FlashInferTrtllmBf16MoeQuantInfo(
            gemm1_weights=common["w13_weight"],
            gemm2_weights=common["w2_weight"],
            global_num_experts=4,
            local_expert_offset=0,
        )
        with (
            get_parallel().override(tp_group=None),
            mock.patch.dict(
                sys.modules,
                {
                    "flashinfer.fused_moe": fake_flashinfer,
                    "flashinfer.fused_moe.core": fake_core,
                },
            ),
            mock.patch.object(kernels, "is_allocation_symmetric", return_value=False),
            mock.patch.object(kernels, "trtllm_moe_enable_pdl", return_value=False),
            mock.patch.object(
                kernels,
                "per_token_group_quant_fp8",
                return_value=(hidden, torch.ones((1, 1))),
            ),
            mock.patch.object(
                kernels, "trtllm_fp8_block_scale_routed_moe_out_wrapper", fp8_kernel
            ),
        ):
            for method_type, kernel, info in (
                (
                    Fp8MoEMethod,
                    kernels.fused_experts_none_to_flashinfer_trtllm_fp8,
                    quant_info,
                ),
                (
                    UnquantizedFusedMoEMethod,
                    kernels.fused_experts_none_to_flashinfer_trtllm_bf16,
                    bf16_info,
                ),
            ):
                with self.subTest(method=method_type.__name__):
                    fold_scale = _fuses_routed_scaling_factor_in_topk(
                        object.__new__(method_type), MoeRunnerBackend.FLASHINFER_TRTLLM
                    )
                    produced_weights, produced_ids = (
                        topk_module.biased_grouped_topk_impl.__wrapped__(
                            hidden,
                            logits,
                            torch.zeros(4),
                            topk=2,
                            renormalize=True,
                            num_expert_group=1,
                            topk_group=1,
                            routed_scaling_factor=routed_scale,
                            apply_routed_scaling_factor_on_output=fold_scale,
                        )
                    )
                    dispatch = StandardDispatchOutput(
                        hidden,
                        None,
                        StandardTopKOutput(
                            produced_weights, produced_ids.to(torch.int32), None
                        ),
                    )
                    output = kernel(dispatch, info, config)
                    torch.testing.assert_close(
                        output.hidden_states, expected.to(hidden.dtype)
                    )


if __name__ == "__main__":
    unittest.main()
