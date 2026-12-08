import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization import moe_wna16
from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config, MoeWNA16Method
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

EXPERTS, HIDDEN, INTERMEDIATE, TOP_K = 8, 512, 256, 2
GPTQ_CONFIG = {
    "quant_method": "gptq",
    "bits": 4,
    "group_size": 128,
    "sym": True,
    "desc_act": False,
}


def _param(tensor):
    return torch.nn.Parameter(tensor, requires_grad=False)


@unittest.skipUnless(torch.xpu.is_available(), "needs an Intel GPU")
class TestMoeWNA16XPUKernelSelection(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def _uses_native_kernel(self, supported=True, group_size=128, **runner_options):
        method = MoeWNA16Method(MoeWNA16Config.from_config(GPTQ_CONFIG))
        method.moe_runner_config = MoeRunnerConfig(**runner_options)
        with (
            mock.patch.object(
                moe_wna16, "get_moe_runner_backend", return_value=MoeRunnerBackend.AUTO
            ),
            mock.patch.object(
                moe_wna16, "_xpu_int4_moe_kernel_supported", return_value=supported
            ),
        ):
            return method._use_xpu_int4_kernel(SimpleNamespace(group_size=group_size))

    def test_selects_native_kernel_for_gated_silu(self):
        self.assertTrue(self._uses_native_kernel())

    def test_falls_back_on_unsupported_device(self):
        self.assertFalse(self._uses_native_kernel(supported=False))

    def test_falls_back_for_unsupported_group_size(self):
        for group_size in (16, 512):
            with self.subTest(group_size=group_size):
                self.assertFalse(self._uses_native_kernel(group_size=group_size))

    def test_falls_back_for_unsupported_runner_options(self):
        for options in (
            {"is_gated": False},
            {"apply_router_weight_on_input": True},
            {"no_combine": True},
            {"gemm1_alpha": 1.702},
            {"gemm1_beta": 1.0},
            {"gemm1_clamp_limit": 7.0},
            {"swiglu_limit": 7.0},
        ):
            with self.subTest(**options):
                self.assertFalse(self._uses_native_kernel(**options))

    def test_falls_back_for_lora_paged_experts_and_eplb(self):
        for flags, options in (
            (get_lora(), {"enable_lora": True}),
            (get_lora(), {"lora_paths": ["adapter"]}),
            (get_exec().moe, {"enable_paged_experts": True}),
            (get_exec().moe, {"enable_eplb": True}),
        ):
            with self.subTest(**options), flags.override(**options):
                self.assertFalse(self._uses_native_kernel())


@unittest.skipUnless(
    torch.xpu.is_available() and moe_wna16._xpu_int4_moe_kernel_supported(),
    "needs an Intel GPU supported by the sgl-kernel-xpu int4 MoE kernel",
)
class TestMoeWNA16XPUNativeInt4(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        tp_group = SimpleNamespace(world_size=1, device=torch.device("xpu"))
        enter_scope(self, get_parallel().override(tp_group=tp_group))

    def _run(
        self,
        quant_config,
        group_size,
        has_zp,
        drop_slots=False,
        tokens=16,
        lora=False,
        strided=False,
    ):
        device = torch.device("xpu")
        torch.manual_seed(0)
        config = MoeWNA16Config.from_config(quant_config)
        method = MoeWNA16Method(config)

        layer = torch.nn.Module()
        layer.group_size = group_size
        dense = {}
        for name, (n, k) in (
            ("w13", (2 * INTERMEDIATE, HIDDEN)),
            ("w2", (HIDDEN, INTERMEDIATE)),
        ):
            codes = torch.randint(0, 16, (EXPERTS, n, k), device=device)
            scales = torch.rand(EXPERTS, n, k // group_size, device=device) * 0.02
            scales = (scales + 0.005).to(torch.bfloat16)
            if has_zp:
                zeros = torch.randint(0, 16, scales.shape, device=device)
            else:
                zeros = torch.full(scales.shape, 8, device=device)
            packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
            setattr(layer, f"{name}_qweight", _param(packed.to(torch.uint8)))
            setattr(layer, f"{name}_scales", _param(scales))
            if has_zp:
                packed_zeros = zeros[:, 0::2] | (zeros[:, 1::2] << 4)
                setattr(layer, f"{name}_qzeros", _param(packed_zeros.to(torch.uint8)))
            dense[name] = (
                codes.float() - zeros.float().repeat_interleave(group_size, -1)
            ) * scales.float().repeat_interleave(group_size, -1)

        with (
            mock.patch.object(
                moe_wna16, "get_moe_runner_backend", return_value=MoeRunnerBackend.AUTO
            ),
            get_lora().override(enable_lora=lora),
        ):
            method.create_moe_runner(
                layer,
                MoeRunnerConfig(
                    num_experts=EXPERTS,
                    num_local_experts=EXPERTS,
                    hidden_size=HIDDEN,
                    intermediate_size_per_partition=INTERMEDIATE,
                    top_k=TOP_K,
                    params_dtype=torch.bfloat16,
                    activation="silu",
                    is_gated=True,
                    inplace=False,
                ),
            )
            method.process_weights_after_loading(layer)

            width = 2 * HIDDEN if strided else HIDDEN
            x = torch.randn(tokens, width, device=device, dtype=torch.bfloat16) * 0.5
            if strided:
                x = x[:, ::2]
            logits = torch.randn(tokens, EXPERTS, device=device)
            weights, ids = torch.topk(torch.softmax(logits, -1), TOP_K, dim=-1)
            weights = weights / weights.sum(-1, keepdim=True)
            if drop_slots:
                ids[::3, 1] = -1
            dispatch_output = StandardDispatchOutput(
                hidden_states=x,
                hidden_states_scale=None,
                topk_output=StandardTopKOutput(weights, ids.to(torch.int32), logits),
            )
            if lora:
                quant_info = method.get_triton_quant_info(layer)
                output = method.runner.run(dispatch_output, quant_info).hidden_states
            else:
                output = method.apply(layer, dispatch_output).hidden_states
                with self.assertRaises(RuntimeError):
                    method.get_triton_quant_info(layer)

        if tokens == 0:
            self.assertEqual(tuple(output.shape), (0, HIDDEN))
            return
        expected = torch.zeros(tokens, HIDDEN, device=device)
        for t in range(tokens):
            for j in range(TOP_K):
                e = int(ids[t, j])
                if e < 0:
                    continue
                gate_up = dense["w13"][e] @ x[t].float()
                act = F.silu(gate_up[:INTERMEDIATE]) * gate_up[INTERMEDIATE:]
                expected[t] += float(weights[t, j]) * (dense["w2"][e] @ act)
        error = (output.float() - expected).norm() / expected.norm()
        self.assertLess(float(error), 2e-2)

    def test_gptq_symmetric(self):
        for group_size in (32, 64, 128):
            with self.subTest(group_size=group_size):
                self._run(
                    {
                        "quant_method": "gptq",
                        "bits": 4,
                        "group_size": group_size,
                        "sym": True,
                        "desc_act": False,
                    },
                    group_size,
                    has_zp=False,
                )

    def test_awq_zero_point(self):
        for group_size in (32, 64, 128):
            with self.subTest(group_size=group_size):
                self._run(
                    {
                        "quant_method": "awq",
                        "bits": 4,
                        "group_size": group_size,
                        "zero_point": True,
                    },
                    group_size,
                    has_zp=True,
                )

    def test_skips_dropped_expert_slots(self):
        self._run(GPTQ_CONFIG, 128, has_zp=False, drop_slots=True)

    def test_empty_batch(self):
        self._run(GPTQ_CONFIG, 128, has_zp=False, tokens=0)

    def test_strided_hidden_states(self):
        self._run(GPTQ_CONFIG, 128, has_zp=False, strided=True)

    def test_lora_keeps_triton_weight_layout(self):
        for config, has_zp in (
            (GPTQ_CONFIG, False),
            (
                {
                    "quant_method": "awq",
                    "bits": 4,
                    "group_size": 128,
                    "zero_point": True,
                },
                True,
            ),
        ):
            with self.subTest(has_zp=has_zp):
                self._run(config, 128, has_zp=has_zp, lora=True)


if __name__ == "__main__":
    unittest.main()
