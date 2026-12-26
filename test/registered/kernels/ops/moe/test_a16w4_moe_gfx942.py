"""gfx942 A16W4 MoE: MXFP4 experts with a clamped SwiGLU must match a dequantized
torch reference, through SGLang's weight pre-shuffle and AITER runner entry."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

SWIGLU_LIMIT = 10.0


def _gfx942_with_kernel() -> bool:
    if not (
        torch.version.hip
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942")
    ):
        return False
    try:
        from aiter.ops.flydsl.kernels.moe_2stage_a16wmix import (  # noqa: F401
            flydsl_a16w4_moe,
        )
    except ImportError:
        return False
    return True


def _quantize_mxfp4(weight: torch.Tensor):
    """[E, rows, cols] bf16 -> packed MXFP4 [E, rows, cols / 2] uint8, E8M0 scales
    [E, rows, cols / 32] uint8 and the dequantized bf16 weight."""
    import aiter
    from aiter import QuantType, dtypes
    from aiter.utility.fp4_utils import e8m0_to_f32, mxfp4_to_f32

    experts, rows, cols = weight.shape
    quantize = aiter.get_torch_quant(QuantType.per_1x32)
    packed = torch.empty(
        (experts, rows, cols // 2), dtype=torch.uint8, device=weight.device
    )
    scales = torch.empty(
        (experts, rows, cols // 32), dtype=torch.uint8, device=weight.device
    )
    dequantized = torch.empty_like(weight)
    for e in range(experts):
        q, s = quantize(weight[e], quant_dtype=dtypes.fp4x2)
        packed[e].copy_(q.view(torch.uint8).reshape(rows, -1))
        scales[e].copy_(s.view(torch.uint8).reshape(rows, -1))
        dequantized[e].copy_(
            (
                mxfp4_to_f32(packed[e]).view(rows, -1, 32)
                * e8m0_to_f32(scales[e]).unsqueeze(-1)
            ).reshape(rows, cols)
        )
    return packed, scales, dequantized


def _reference(hidden, w13, w2, topk_ids, topk_weights, logical_inter):
    """Clamped SwiGLU MoE in fp32 on the dequantized weights; the gate/up GEMM output
    is rounded to bf16 before the activation, as the kernel's activation_bf16 does."""
    out = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
    for e in range(w13.shape[0]):
        token_ids, slots = torch.where(topk_ids == e)
        if token_ids.numel() == 0:
            continue
        projected = (hidden[token_ids].float() @ w13[e].float().T).bfloat16().float()
        gate, up = projected.chunk(2, dim=-1)
        act = torch.nn.functional.silu(gate.clamp(max=SWIGLU_LIMIT)) * up.clamp(
            -SWIGLU_LIMIT, SWIGLU_LIMIT
        )
        act = act[:, :logical_inter].bfloat16().float()
        out.index_add_(
            0,
            token_ids,
            (act @ w2[e, :, :logical_inter].float().T)
            * topk_weights[token_ids, slots, None],
        )
    return out


class _Layer(torch.nn.Module):
    def __init__(self, w13, w13_scale, w2, w2_scale):
        super().__init__()
        param = lambda t: torch.nn.Parameter(t, requires_grad=False)  # noqa: E731
        self.w13_weight = param(w13)
        self.w13_weight_scale_inv = param(w13_scale)
        self.w2_weight = param(w2)
        self.w2_weight_scale_inv = param(w2_scale)


@unittest.skipUnless(_gfx942_with_kernel(), "needs gfx942 and AITER flydsl_a16w4_moe")
class TestA16W4MoeGfx942(CustomTestCase):
    def _run_case(self, *, tokens, experts, topk, hidden, inter, logical_inter):
        from sglang.srt.layers.moe.moe_runner.aiter import (
            AiterMoeQuantInfo,
            AiterQuantType,
            AiterRunnerInput,
        )
        from sglang.srt.layers.moe.moe_runner.aiter_a16w4_gfx942 import (
            run_a16w4_moe,
            shuffle_experts_for_a16w4,
        )

        g = torch.Generator(device="cuda").manual_seed(tokens * 131 + inter)
        bf16 = dict(dtype=torch.bfloat16, device="cuda", generator=g)
        x = torch.randn(tokens, hidden, **bf16)
        w13 = torch.randn(experts, 2 * inter, hidden, **bf16) * 0.05
        w2 = torch.randn(experts, hidden, inter, **bf16) * 0.05
        # SGLang zero-pads the intermediate to a multiple of 128 in both halves of
        # w13 and in w2's columns; the kernel must ignore the padded tail.
        w13[:, logical_inter:inter] = 0
        w13[:, inter + logical_inter :] = 0
        w2[:, :, logical_inter:] = 0
        w13_q, w13_s, w13_ref = _quantize_mxfp4(w13)
        w2_q, w2_s, w2_ref = _quantize_mxfp4(w2)

        scores = torch.rand(tokens, experts, device="cuda", generator=g)
        topk_weights, topk_ids = scores.topk(topk, dim=1)
        topk_weights = (topk_weights / topk_weights.sum(1, keepdim=True)).float()
        topk_ids = topk_ids.to(torch.int32)

        layer = _Layer(w13_q, w13_s, w2_q, w2_s)
        shuffle_experts_for_a16w4(layer)
        fp4 = torch.float4_e2m1fn_x2
        quant_info = AiterMoeQuantInfo(
            w13_weight=layer.w13_weight.view(fp4),
            w2_weight=layer.w2_weight.view(fp4),
            quant_type=AiterQuantType.PER_1X32,
            w13_scale=layer.w13_weight_scale_inv,
            w2_scale=layer.w2_weight_scale_inv,
            intermediate_pad=inter - logical_inter,
            swiglu_limit=SWIGLU_LIMIT,
            use_a16w4_moe=True,
        )
        runner_input = AiterRunnerInput(
            hidden_states=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            quant_type=AiterQuantType.PER_1X32,
        )
        out = run_a16w4_moe(runner_input=runner_input, quant_info=quant_info)
        ref = _reference(x, w13_ref, w2_ref, topk_ids, topk_weights, logical_inter)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertFalse(out.isnan().any().item())
        rel = (out.float() - ref).norm() / ref.norm()
        self.assertLess(rel.item(), 1e-2, f"relative L2 error {rel.item():.3e}")

    def test_tp_shards(self):
        # DeepSeek-V4-Flash at TP4 / TP2 (intermediate 512 / 1024 per rank) and
        # DeepSeek-V4.1-Flash at TP4 (768), with a reduced hidden size and expert count.
        for inter in (512, 768, 1024):
            for tokens in (1, 7, 64, 513):
                with self.subTest(inter=inter, tokens=tokens):
                    self._run_case(
                        tokens=tokens,
                        experts=16,
                        topk=6,
                        hidden=1024,
                        inter=inter,
                        logical_inter=inter,
                    )

    def test_padded_intermediate(self):
        # A logical intermediate of 704 is padded to 768 (fp4_k_align = 128).
        for tokens in (1, 33):
            with self.subTest(tokens=tokens):
                self._run_case(
                    tokens=tokens,
                    experts=8,
                    topk=4,
                    hidden=512,
                    inter=768,
                    logical_inter=704,
                )

    def test_eligibility(self):
        from sglang.srt.layers.moe.moe_runner.aiter_a16w4_gfx942 import (
            use_gfx942_a16w4_moe,
        )
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

        clamped = MoeRunnerConfig(activation="silu", swiglu_limit=SWIGLU_LIMIT)
        self.assertTrue(use_gfx942_a16w4_moe(moe_ep_size=1, moe_runner_config=clamped))
        # The kernel takes no expert mask, no unclamped SiLU and no uncombined output.
        self.assertFalse(use_gfx942_a16w4_moe(moe_ep_size=8, moe_runner_config=clamped))
        for config in (
            MoeRunnerConfig(activation="silu"),
            MoeRunnerConfig(activation="gelu", swiglu_limit=SWIGLU_LIMIT),
            MoeRunnerConfig(
                activation="silu", swiglu_limit=SWIGLU_LIMIT, no_combine=True
            ),
        ):
            with self.subTest(config=config):
                self.assertFalse(
                    use_gfx942_a16w4_moe(moe_ep_size=1, moe_runner_config=config)
                )


if __name__ == "__main__":
    unittest.main()
