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

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

import sys
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

# Import modelopt_quant before flashinfer_trtllm (see
# test_modelopt_nvfp4_moe_scales.py for the circular-import reason).
# isort: off
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
    FlashInferTrtllmFp4MoeQuantInfo,
)

# isort: on
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import (
    BypassedTopKOutput,
    PackedTopKOutput,
    StandardTopKOutput,
    TopKConfig,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend, RoutingMethodType
from sglang.test.test_utils import CustomTestCase

NUM_EXPERTS = 8
HIDDEN = 64
INTERMEDIATE = 32


class _Runner:
    """Records the quant_info apply() hands to the runner."""

    def __init__(self):
        self.calls = []

    def run(self, dispatch_output, quant_info):
        self.calls.append((dispatch_output, quant_info))
        return "combine-input"


def _trtllm_prepared_layer() -> SimpleNamespace:
    """A layer as align_fp4_moe_weights_for_flashinfer_trtllm leaves it: packed FP4
    weights, FP8 block scales and the TRT-LLM output scalars, incl. g1_scale_c."""

    def p(t: torch.Tensor) -> torch.nn.Parameter:
        return torch.nn.Parameter(t, requires_grad=False)

    return SimpleNamespace(
        w13_weight=p(
            torch.zeros(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2, dtype=torch.uint8)
        ),
        w2_weight=p(
            torch.zeros(NUM_EXPERTS, HIDDEN, INTERMEDIATE // 2, dtype=torch.uint8)
        ),
        w13_weight_scale=p(
            torch.zeros(
                NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 16, dtype=torch.float8_e4m3fn
            )
        ),
        w2_weight_scale=p(
            torch.zeros(
                NUM_EXPERTS, HIDDEN, INTERMEDIATE // 16, dtype=torch.float8_e4m3fn
            )
        ),
        g1_scale_c=p(torch.full((NUM_EXPERTS,), 0.25, dtype=torch.float32)),
        g1_alphas=p(torch.full((NUM_EXPERTS,), 0.5, dtype=torch.float32)),
        g2_alphas=p(torch.full((NUM_EXPERTS,), 0.75, dtype=torch.float32)),
        w13_input_scale_quant=torch.tensor(2.0, dtype=torch.float32),
        num_experts=NUM_EXPERTS,
        num_local_experts=NUM_EXPERTS,
        moe_ep_rank=0,
        intermediate_size_per_partition=INTERMEDIATE,
        # The weight alignment sets this; HIDDEN needs no padding.
        trtllm_padded_hidden_size=HIDDEN,
        # FusedMoE.__init__ sets this; apply() reads it to reject the fused
        # fallback for MegaMoE experts.
        _mega_moe_nvfp4=False,
    )


@contextmanager
def _live_backend(backend: MoeRunnerBackend):
    """The process-wide MoE runner backend, as the method sees it."""
    with mock.patch.object(
        modelopt_quant, "get_moe_runner_backend", return_value=backend
    ):
        yield


def _method_set_up_for(backend: MoeRunnerBackend) -> ModelOptNvFp4FusedMoEMethod:
    """A method constructed and given its runner while ``backend`` was the live one."""
    with (
        _live_backend(backend),
        mock.patch.object(
            modelopt_quant,
            "get_platform",
            return_value=SimpleNamespace(is_blackwell=True),
        ),
        mock.patch.object(modelopt_quant, "is_cuda", return_value=False),
        # The backends here are passed explicitly.
        mock.patch.object(
            modelopt_quant, "is_moe_runner_backend_explicit", return_value=True
        ),
    ):
        method = ModelOptNvFp4FusedMoEMethod(
            SimpleNamespace(use_per_token_activation=False, is_w4a16=False)
        )
        method.create_moe_runner(
            SimpleNamespace(),
            MoeRunnerConfig(
                num_experts=NUM_EXPERTS,
                num_local_experts=NUM_EXPERTS,
                hidden_size=HIDDEN,
                intermediate_size_per_partition=INTERMEDIATE,
                activation="silu",
                is_gated=True,
            ),
        )
    method.runner = _Runner()
    return method


class TestNvFp4MoeDispatch(CustomTestCase):
    def test_routed_trtllm_takes_the_trtllm_path(self):
        for backend in (
            MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED,
            MoeRunnerBackend.FLASHINFER_TRTLLM,
        ):
            with self.subTest(backend=backend.value):
                method = _method_set_up_for(backend)
                layer = _trtllm_prepared_layer()
                dispatch_output = object()

                with _live_backend(backend):
                    out = method.apply(layer, dispatch_output)

                self.assertEqual(out, "combine-input")
                ((seen_dispatch, quant_info),) = method.runner.calls
                self.assertIs(seen_dispatch, dispatch_output)
                self.assertIsInstance(quant_info, FlashInferTrtllmFp4MoeQuantInfo)
                self.assertEqual(
                    quant_info.g1_scale_c.data_ptr(), layer.g1_scale_c.data_ptr()
                )
                self.assertEqual(
                    quant_info.g1_alphas.data_ptr(), layer.g1_alphas.data_ptr()
                )
                self.assertEqual(quant_info.local_num_experts, NUM_EXPERTS)
                self.assertEqual(
                    quant_info.intermediate_size_per_partition, INTERMEDIATE
                )

    def test_cutlass_takes_router_weights_on_input(self):
        """Llama 4 applies its top-1 router weight to the MoE input. The FlashInfer
        CUTLASS runner pre-scales the hidden states for that (#35504; it still
        rejects activations quantized before dispatch), so apply() must hand
        such a layer to the runner rather than reject it."""
        method = _method_set_up_for(MoeRunnerBackend.FLASHINFER_CUTLASS)
        method.moe_runner_config.apply_router_weight_on_input = True
        layer = _trtllm_prepared_layer()
        layer._cutlass_swiglu_params = (None, None, None)
        layer.w13_blockscale_swizzled = layer.w13_weight_scale
        layer.w2_blockscale_swizzled = layer.w2_weight_scale
        layer.w2_input_scale_quant = torch.tensor(2.0, dtype=torch.float32)
        dispatch_output = object()

        with _live_backend(MoeRunnerBackend.AUTO):
            out = method.apply(layer, dispatch_output)

        self.assertEqual(out, "combine-input")
        ((seen_dispatch, quant_info),) = method.runner.calls
        self.assertIs(seen_dispatch, dispatch_output)
        self.assertEqual(quant_info.quant_type, "fp4")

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

    def test_dispatch_follows_the_backend_the_runner_was_created_for(self):
        method = _method_set_up_for(MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED)
        for live in (
            MoeRunnerBackend.AUTO,
            MoeRunnerBackend.FLASHINFER_CUTLASS,
            MoeRunnerBackend.FLASHINFER_CUTEDSL,
        ):
            with self.subTest(live=live.value):
                method.runner = _Runner()

                with _live_backend(live):
                    method.apply(_trtllm_prepared_layer(), object())

                ((_, quant_info),) = method.runner.calls
                self.assertIsInstance(quant_info, FlashInferTrtllmFp4MoeQuantInfo)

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

    def test_fp8_default_routing_policy_keeps_zero_enum(self):
        """The native softmax selector's zero value must not select grouped sigmoid routing."""
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as kernels
        from sglang.srt.layers.quantization import fp8

        method = object.__new__(fp8.Fp8MoEMethod)
        method.is_fp4_expert = False
        method.block_quant = True
        method.quant_config = SimpleNamespace(
            use_mxfp8=False, weight_block_size=[128, 128]
        )
        method.moe_runner_config = MoeRunnerConfig(activation="silu")
        method.runner = SimpleNamespace(
            runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM,
            run=lambda dispatch, quant_info: quant_info.routing_method_type,
        )
        layer = SimpleNamespace(
            num_experts=4,
            num_local_experts=4,
            moe_ep_rank=0,
            w13_weight=torch.zeros((4, 256, 4)),
            w2_weight=torch.zeros((4, 4, 128)),
            w13_weight_scale_inv=torch.ones((4, 2, 1)),
            w2_weight_scale_inv=torch.ones((4, 1, 1)),
            _flashinfer_trtllm_gemm1_alpha=None,
            _flashinfer_trtllm_gemm1_beta=None,
            _flashinfer_trtllm_gemm1_clamp_limit=None,
        )
        with (
            mock.patch.object(fp8, "use_intel_amx_backend", return_value=False),
            mock.patch.object(fp8, "is_xpu", return_value=False),
            mock.patch.object(
                fp8,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.FLASHINFER_TRTLLM,
            ),
            mock.patch.object(kernels, "get_activation_type", return_value=0),
        ):
            for policy, expected in (
                (RoutingMethodType.Default, 0),
                (RoutingMethodType.Renormalize, 1),
                (None, 2),
            ):
                with self.subTest(policy=policy):
                    layer.routing_method_type = method.get_moe_routing_method_type(
                        layer, policy
                    )
                    self.assertEqual(
                        method.apply(
                            layer, SimpleNamespace(hidden_states=torch.zeros((1, 4)))
                        ),
                        expected,
                    )

    def test_missing_trtllm_prep_names_the_missing_field(self):
        method = _method_set_up_for(MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED)
        layer = _trtllm_prepared_layer()
        del layer.g1_scale_c

        with _live_backend(MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED):
            with self.assertRaises(AttributeError) as ctx:
                method.apply(layer, object())

        self.assertIn("g1_scale_c", str(ctx.exception))
        self.assertEqual(method.runner.calls, [])

    def test_regular_trtllm_runner_routes_every_materialized_topk(self):
        """The regular TRT-LLM FP4 runner takes the routed kernel for a top-k that a
        model already computed, packed (Inkling's gate packs it for quantized
        experts) as well as standard; only the bypassed logits reach the router
        kernel. A packed top-k used to fail its bypassed-format assert."""
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as kernels

        calls = []

        def kernel(name):
            def run(**kwargs):
                calls.append((name, kwargs))
                return (kwargs["output"],)

            return run

        fused = ModuleType("flashinfer.fused_moe")
        fused.trtllm_fp4_block_scale_moe = kernel("logits")
        fused.trtllm_fp4_block_scale_routed_moe = kernel("routed")
        byte, one = torch.zeros(1, dtype=torch.uint8), torch.ones(1)
        quant_info = FlashInferTrtllmFp4MoeQuantInfo(
            *[byte] * 4, *[one] * 4, NUM_EXPERTS, 0, NUM_EXPERTS, INTERMEDIATE, None
        )
        rows, top_k = 3, 2
        # FP4 activations and their scales, as an NVFP4 dispatcher delivers them.
        hidden = torch.zeros(rows, HIDDEN // 2, dtype=torch.uint8)
        scale = torch.zeros(rows, HIDDEN // 16, dtype=torch.uint8)
        experts = torch.tensor([[1, 5], [7, 2], [3, 6]], dtype=torch.int32)
        weights = torch.full((rows, top_k), 0.5)
        # FlashInfer's packed layout: expert id in the high 16 bits, bf16 weight bits
        # in the low 16 (0x3F00 is 0.5).
        packed = (experts << 16) | 0x3F00
        no_logits = torch.empty(rows, 0)
        cases = (
            ("packed", PackedTopKOutput(packed, no_logits), "routed"),
            ("standard", StandardTopKOutput(weights, experts, no_logits), "routed"),
            (
                "bypassed",
                BypassedTopKOutput(
                    hidden, torch.zeros(rows, NUM_EXPERTS), TopKConfig(top_k=top_k)
                ),
                "logits",
            ),
        )
        with (
            mock.patch.dict(sys.modules, {"flashinfer.fused_moe": fused}),
            mock.patch.object(kernels, "get_activation_type", return_value=0),
            mock.patch.object(kernels, "trtllm_moe_enable_pdl", return_value=False),
            mock.patch.object(
                kernels,
                "_get_fp4_moe_output_buffer",
                side_effect=lambda num_tokens, hidden_size, dtype, **_: torch.empty(
                    num_tokens, hidden_size, dtype=dtype
                ),
            ),
        ):
            for form, topk_output, want_kernel in cases:
                with self.subTest(topk=form):
                    calls.clear()
                    kernels.fused_experts_none_to_flashinfer_trtllm_fp4(
                        StandardDispatchOutput(hidden, scale, topk_output),
                        quant_info,
                        MoeRunnerConfig(),
                    )
                    ((name, kwargs),) = calls
                    self.assertEqual(name, want_kernel)
                    self.assertEqual(kwargs["top_k"], top_k)
                    if form == "packed":
                        # The packed ids go to the kernel as they are, weights inside.
                        self.assertIs(kwargs["topk_ids"], packed)
                    elif form == "standard":
                        ids, routed_weights = kwargs["topk_ids"]
                        self.assertTrue(torch.equal(ids, experts))
                        self.assertTrue(torch.equal(routed_weights, weights))


if __name__ == "__main__":
    unittest.main()
