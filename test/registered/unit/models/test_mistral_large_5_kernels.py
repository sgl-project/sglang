"""Mistral 5 GPU paths: packed MXFP4 experts on FlashInfer's CuTe-DSL MoE in
W4A8 mode vs a dequantized reference."""

import types
import unittest

import torch
from torch.nn import Parameter

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="extra-b", runner_config="4-gpu-b200")

E, TOP_K, HIDDEN, INTER, CLAMP, BLOCK = 16, 4, 768, 1024, 16.0, 32
# E2M1 magnitudes by the low three bits; bit 3 is the sign.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _supported() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


def _mxfp4_weight(experts, rows, cols):
    """Checkpoint-packed MXFP4 (two E2M1 per byte, first element in the low
    nibble) with row-major UE8M0 block-32 scales, and their dequantization."""
    packed = torch.randint(
        0, 256, (experts, rows, cols // 2), device="cuda", dtype=torch.uint8
    )
    nibbles = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(
        experts, rows, cols
    )
    table = torch.tensor(_E2M1, device="cuda")
    values = table[(nibbles & 7).long()] * torch.where(nibbles >= 8, -1.0, 1.0)
    exponents = torch.randint(
        120, 125, (experts, rows, cols // BLOCK), device="cuda", dtype=torch.uint8
    )
    scale = torch.exp2(exponents.float() - 127.0).repeat_interleave(BLOCK, dim=-1)
    return packed, exponents, values * scale


def _qdq(x, block):
    """E4M3 quantize-dequantize with power-of-two scales per block."""
    blocks = x.float().reshape(*x.shape[:-1], -1, block)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(x.shape)


@unittest.skipUnless(_supported(), "needs SM100 and FlashInfer >= 0.7.7 (w4a8)")
class TestMxfp4W4A8Experts(CustomTestCase):
    def test_matches_dequantized_reference(self):
        from flashinfer import ActivationType, CuteDslMoEWrapper

        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
            CuteDslFp4MoeQuantInfo,
            fused_experts_none_to_flashinfer_cutedsl_fp4,
            use_cutedsl_moe_swap_ab,
        )
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        from sglang.srt.layers.quantization.mistral5_mx import (
            Mxfp4W4A8CuteDslMoEMethod,
        )

        torch.manual_seed(0)
        w1, s1, w1_ref = _mxfp4_weight(E, INTER, HIDDEN)
        w2, s2, w2_ref = _mxfp4_weight(E, HIDDEN, INTER)
        layer = types.SimpleNamespace(
            w13_weight=Parameter(w1, requires_grad=False),
            w13_weight_scale=Parameter(s1, requires_grad=False),
            w2_weight=Parameter(w2, requires_grad=False),
            w2_weight_scale=Parameter(s2, requires_grad=False),
        )
        Mxfp4W4A8CuteDslMoEMethod().process_weights_after_loading(layer)

        ones = torch.ones(E, dtype=torch.float32, device="cuda")
        wrapper = CuteDslMoEWrapper(
            num_experts=E,
            top_k=TOP_K,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            use_cuda_graph=False,
            max_num_tokens=256,
            num_local_experts=E,
            local_expert_offset=0,
            output_dtype=torch.bfloat16,
            device="cuda",
            activation_type=ActivationType.ClampedRelu2,
            quant_mode="w4a8",
            swap_ab=use_cutedsl_moe_swap_ab(torch.device("cuda")),
            clamped_relu2_limit=torch.tensor([CLAMP], device="cuda"),
        )
        quant_info = CuteDslFp4MoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            w13_weight_sf=layer.w13_weight_scale,
            w2_weight_sf=layer.w2_weight_scale,
            w1_alpha=ones,
            w2_alpha=ones,
            a1_scale=None,
            a2_scale=None,
            wrapper=wrapper,
            quant_mode="w4a8",
        )
        config = MoeRunnerConfig(activation="relu2", is_gated=False)
        for tokens, x_scale in ((1, 1.0), (37, 1.0), (128, 8.0)):
            x = (torch.randn(tokens, HIDDEN, device="cuda") * x_scale).to(
                torch.bfloat16
            )
            ids = torch.stack(
                [torch.randperm(E, device="cuda")[:TOP_K] for _ in range(tokens)]
            ).to(torch.int32)
            weights = torch.softmax(torch.randn(tokens, TOP_K, device="cuda"), -1)
            dispatch = StandardDispatchOutput(
                hidden_states=x,
                hidden_states_scale=None,
                topk_output=StandardTopKOutput(
                    topk_weights=weights, topk_ids=ids, router_logits=None
                ),
            )
            out = fused_experts_none_to_flashinfer_cutedsl_fp4(
                dispatch, quant_info, config
            ).hidden_states.float()

            ref = torch.zeros(tokens, HIDDEN, device="cuda")
            xr = _qdq(x, BLOCK)
            for e in ids.unique().tolist():
                tok, slot = (ids == e).nonzero(as_tuple=True)
                z = xr[tok] @ w1_ref[e].T
                h = torch.relu(CLAMP * torch.tanh(z / CLAMP)) ** 2
                ref.index_add_(
                    0, tok, (_qdq(h, BLOCK) @ w2_ref[e].T) * weights[tok, slot, None]
                )
            rel = ((out - ref).norm() / ref.norm()).item()
            self.assertLess(rel, 3e-2, f"{tokens} tokens, x scale {x_scale}")


if __name__ == "__main__":
    unittest.main()
