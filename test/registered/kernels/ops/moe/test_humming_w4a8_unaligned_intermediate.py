"""Check Humming SM90 W4A8 accuracy for aligned and unaligned MoE shards."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

try:
    from sglang.srt.layers.moe.moe_runner import humming as humming_runner
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.quantization import humming_utils

    _HAS_HUMMING = True
except ImportError:
    _HAS_HUMMING = False

_E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
_HIDDEN, _EXPERTS, _TOP_K, _TOKENS = 1024, 8, 2, 33


def _dequant_mxfp4(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1, device=q.device)
    v = torch.stack([lut[(q & 0xF).long()], lut[(q >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, -1)


def _fake_quant_fp8_g32(x: torch.Tensor) -> torch.Tensor:
    g = x.float().reshape(*x.shape[:-1], -1, 32)
    scale = g.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 448
    return ((g / scale).to(torch.float8_e4m3fn).float() * scale).reshape(x.shape)


@unittest.skipUnless(_HAS_HUMMING, "requires the humming package")
class TestHummingW4A8UnalignedIntermediate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or get_device_sm() != 90:
            raise unittest.SkipTest("the fused-e8m0 W4A8 path is SM90-only")

    def _prepare(self, intermediate: int, *, align_intermediate: bool):
        gen = torch.Generator(device="cuda").manual_seed(intermediate)
        e, h, i = _EXPERTS, _HIDDEN, intermediate

        def rand_q(*shape):
            return torch.randint(
                0, 256, shape, generator=gen, device="cuda", dtype=torch.uint8
            )

        # Scale codes 114 through 124 fit in Humming's exponent window
        # without additional rounding.
        def rand_s(*shape):
            return torch.randint(
                114, 125, shape, generator=gen, device="cuda", dtype=torch.uint8
            )

        w13, w13_s = rand_q(e, 2 * i, h // 2), rand_s(e, 2 * i, h // 32)
        w2, w2_s = rand_q(e, h, i // 2), rand_s(e, h, i // 32)

        layer = torch.nn.Module()
        layer.quant_config = SimpleNamespace(
            is_fp4_experts=True, requires_aligned_moe_intermediate=align_intermediate
        )
        layer.num_local_experts = e
        layer.hidden_size = h
        layer.intermediate_size_per_partition = i
        layer.params_dtype = torch.bfloat16
        layer.with_bias = False
        layer.layer_name = "model.layers.0.mlp.experts"
        for name, t in (
            ("w13_weight", w13),
            ("w13_weight_scale", w13_s),
            ("w2_weight", w2),
            ("w2_weight_scale", w2_s),
        ):
            setattr(layer, name, torch.nn.Parameter(t.clone(), requires_grad=False))
        with (
            patch.object(
                humming_utils.envs.SGLANG_HUMMING_INPUT_QUANT_CONFIG,
                "get",
                return_value={"a_dtype": "float8e4m3", "input_scale_group_size": 32},
            ),
            patch.object(
                humming_utils,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_deepep=lambda: False),
            ),
        ):
            humming_utils.prepare_humming_moe_layer(layer, {"quant_method": "mxfp4"})

        return layer, gen, w13, w13_s, w2, w2_s

    def test_default_mxfp4_keeps_standard_padding(self):
        layer, *_ = self._prepare(320, align_intermediate=False)
        self.assertFalse(hasattr(layer, "humming_padded_intermediate_size"))
        # N=640 rounds up to 768, K=320 rounds up to 384.
        self.assertEqual(layer.humming_metas["w13"].pad_shape_n, 128)
        self.assertEqual(layer.humming_metas["w2"].pad_shape_k, 64)

    def _run(self, intermediate: int):
        e, h, i = _EXPERTS, _HIDDEN, intermediate
        layer, gen, w13, w13_s, w2, w2_s = self._prepare(i, align_intermediate=True)
        self.assertEqual(layer.intermediate_size_per_partition, i)
        self.assertEqual(layer.humming_padded_intermediate_size, 192 if i == 160 else i)
        runner = humming_runner.HummingRunnerCore(
            MoeRunnerConfig(
                num_experts=e,
                num_local_experts=e,
                hidden_size=h,
                intermediate_size_per_partition=i,
                top_k=_TOP_K,
                params_dtype=torch.bfloat16,
                activation="silu",
                is_gated=True,
                gate_up_interleaved=False,
            )
        )
        runner.layer = layer
        x = torch.randn(_TOKENS, h, generator=gen, device="cuda").to(torch.bfloat16)
        logits = torch.randn(_TOKENS, e, generator=gen, device="cuda")
        vals, ids = logits.topk(_TOP_K, dim=-1)
        weights = torch.softmax(vals, -1)
        out = runner._run_indexed_gemm(
            hidden_states=x,
            topk_weights=weights,
            topk_ids=ids.int(),
            apply_routed_scaling_factor=False,
        ).float()

        w13_f, w2_f = _dequant_mxfp4(w13, w13_s), _dequant_mxfp4(w2, w2_s)
        xq = _fake_quant_fp8_g32(x)
        ref = torch.zeros(_TOKENS, h, device="cuda")
        for t in range(_TOKENS):
            for k in range(_TOP_K):
                ex = int(ids[t, k])
                # Match the runner's BF16 gate/up and post-activation buffers.
                gu = (w13_f[ex] @ xq[t]).bfloat16().float()
                act = (torch.nn.functional.silu(gu[:i]) * gu[i:]).bfloat16()
                ref[t] += weights[t, k] * (w2_f[ex] @ _fake_quant_fp8_g32(act))
        err = ((out - ref).norm() / ref.norm()).item()
        pads = {
            sub: (
                layer.humming_metas[sub].pad_shape_n,
                layer.humming_metas[sub].pad_shape_k,
            )
            for sub in ("w13", "w2")
        }
        return err, pads

    def test_tp8_shard_matches_tp4_accuracy(self):
        # Check each shard width against its own reference on a single GPU.
        err_aligned, _ = self._run(320)
        err_padded, pads = self._run(160)
        print(f"rel err vs fp32: I=320 {err_aligned:.4f}, I=160 {err_padded:.4f}")
        self.assertLess(err_aligned, 0.01)
        self.assertLess(err_padded, 0.01)
        # The 160-wide shard was padded to 192 before Humming packed the weights.
        self.assertEqual(pads, {"w13": (0, 0), "w2": (0, 0)})


if __name__ == "__main__":
    unittest.main()
