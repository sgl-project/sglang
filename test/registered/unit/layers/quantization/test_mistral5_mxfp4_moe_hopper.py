"""Mistral 5 routed experts on Hopper: packed MXFP4 with the non-gated
soft-clamped squared ReLU on Humming (W4A8, the default) and Marlin (W4A16),
vs a dequantized reference."""

import unittest

import torch

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.mistral5_quant import Mistral5QuantConfig
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")

# Flash's latent width and per-rank expert width at TP4, fewer experts.
E, TOPK, LATENT, INTER, CLAMP, BLOCK = 16, 4, 1536, 1792, 16.0, 32
DEVICE = torch.device("cuda")
# E2M1 magnitudes by the low three bits; bit 3 is the sign.
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _mxfp4_weight(rows, cols, gen):
    """Checkpoint-packed MXFP4 (two E2M1 per byte, first element in the low
    nibble) with row-major UE8M0 block-32 scales, and their dequantization."""
    codes = torch.randint(0, 16, (rows, cols), device=DEVICE, generator=gen)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    values = torch.tensor(E2M1, device=DEVICE)[codes & 7]
    values = values * torch.where(codes >= 8, -1.0, 1.0)
    exponents = torch.randint(
        120, 125, (rows, cols // BLOCK), device=DEVICE, generator=gen
    ).to(torch.uint8)
    scale = torch.exp2(exponents.float() - 127.0).repeat_interleave(BLOCK, dim=1)
    return packed, exponents, values * scale


def _reference(x, w1, w2, topk_weights, topk_ids):
    """Eager expert math: FP32 GEMM, the soft clamp in FP32 rounded to BF16,
    then the square rounded to BF16 (the Triton runner's relu2 branch)."""
    out = torch.zeros(x.shape[0], LATENT, device=DEVICE)
    for e in topk_ids.unique().tolist():
        tok, slot = (topk_ids == e).nonzero(as_tuple=True)
        up = (x[tok].float() @ w1[e].T).bfloat16()
        h = (CLAMP * torch.tanh(up.float() / CLAMP)).bfloat16()
        h = torch.square(torch.relu(h))
        out.index_add_(0, tok, (h.float() @ w2[e].T) * topk_weights[tok, slot, None])
    return out


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
    "Humming and Marlin serve Mistral 5 MXFP4 experts on SM90",
)
class TestMistral5Mxfp4MoEHopper(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29641)
        gen = torch.Generator(device=DEVICE).manual_seed(0)
        cls.checkpoint, cls.w1_ref, cls.w2_ref = [], [], []
        for _ in range(E):
            w1, s1, w1_dq = _mxfp4_weight(INTER, LATENT, gen)
            w2, s2, w2_dq = _mxfp4_weight(LATENT, INTER, gen)
            cls.checkpoint.append({("w13", "w1"): (w1, s1), ("w2", "w2"): (w2, s2)})
            cls.w1_ref.append(w1_dq)
            cls.w2_ref.append(w2_dq)

    def _check(self, backend, expected_backend, tolerance):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        with (
            get_context().override_server_args(model_path="dummy"),
            get_flags().moe.override(runner_backend=backend),
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
            ),
            torch.device("cuda"),
        ):
            model = torch.nn.Module()
            model.experts = FusedMoE(
                num_experts=E,
                hidden_size=LATENT,
                intermediate_size=INTER,
                layer_id=0,
                top_k=TOPK,
                params_dtype=torch.bfloat16,
                quant_config=Mistral5QuantConfig(),
                prefix="model.layers.0.moe.experts",
                activation="relu2",
                is_gated=False,
                gemm1_clamp_limit=CLAMP,
            )
            self.assertIs(type(model.experts.quant_method), Mxfp4MoEMethod)
            for expert_id, tensors in enumerate(self.checkpoint):
                for (prefix, shard_id), (weight, scale) in tensors.items():
                    for suffix, tensor in (("weight", weight), ("weight_scale", scale)):
                        name = f"{prefix}_{suffix}"
                        model.experts.weight_loader(
                            getattr(model.experts, name),
                            tensor,
                            name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
            DefaultModelLoader.postprocess_weights(model, DEVICE)
            self.assertEqual(model.experts._mxfp4_backend, expected_backend)

            torch.manual_seed(0)
            # x scale 8 drives most GEMM1 outputs past the clamp.
            for tokens, x_scale in ((1, 1.0), (37, 1.0), (128, 8.0)):
                x = (torch.randn(tokens, LATENT) * x_scale).bfloat16()
                ids = torch.stack([torch.randperm(E)[:TOPK] for _ in range(tokens)]).to(
                    torch.int32
                )
                weights = torch.softmax(torch.randn(tokens, TOPK), dim=-1)
                # Under sequence parallelism Mistral 5 gathers the top-k ids and
                # weights but keeps this rank's router logits (TP4: a quarter).
                topk_output = StandardTopKOutput(
                    topk_weights=weights,
                    topk_ids=ids,
                    router_logits=torch.zeros((tokens + 3) // 4, E),
                )
                out = model.experts.forward(x.clone(), topk_output).float()
                ref = _reference(x, self.w1_ref, self.w2_ref, weights, ids)
                rel = ((out - ref).norm() / ref.norm()).item()
                self.assertLess(rel, tolerance, f"{tokens} tokens, x scale {x_scale}")

    def test_humming_w4a8_soft_clamped_relu2(self):
        """Humming must run the non-gated soft-clamped relu2 between its GEMMs;
        FP8 activations stay within the error of Blackwell's MXFP8 W4A8 path."""
        self._check(MoeRunnerBackend.HUMMING, "humming", tolerance=6e-2)

    def test_marlin_w4a16_soft_clamped_relu2(self):
        """Without the soft clamp Marlin squares the raw GEMM1 output: inputs
        that push it past c = 16 then blow up instead of saturating at c^2.
        Marlin must also route by the top-k ids when the router logits hold
        only this rank's rows (it asserted on them and failed graph capture)."""
        self._check(MoeRunnerBackend.MARLIN, "marlin", tolerance=2e-2)


if __name__ == "__main__":
    unittest.main()
