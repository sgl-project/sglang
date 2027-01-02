"""With AITER on, experts must keep their limit after SiLU (Step-3.5-Flash, Ling-3.x)."""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.runtime_context import get_context, get_flags
from sglang.srt.utils.aiter import use_aiter
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

EXPERTS, HIDDEN, INTERMEDIATE, TOKENS, TOP_K = 4, 512, 768, 64, 2
BLOCK_SIZE = [128, 128]

# The arguments of FusedMoE, and what each expert must then compute.
PLAIN = ({}, lambda gate, up: F.silu(gate) * up)
LIMIT_AFTER_SILU = (
    {"gemm1_clamp_limit": 10.0},
    lambda gate, up: F.silu(gate).clamp(max=10) * up.clamp(-10, 10),
)
LIMIT_BEFORE_SILU = (
    {"swiglu_limit": 10.0},
    lambda gate, up: F.silu(gate.clamp(max=10)) * up.clamp(-10, 10),
)


@unittest.skipUnless(use_aiter(), "requires a ROCm build with SGLANG_USE_AITER=1")
class TestMoeClampWithAiter(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29641)
        generator = torch.Generator("cuda").manual_seed(0)

        def normal(shape, std):
            tensor = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
            return tensor.normal_(std=std, generator=generator)

        # Gate and up have a standard deviation of 14, so the limit of 10 matters.
        gate_shape, down_shape = (INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE)
        cls.weights = [
            [normal(shape, 0.25) for shape in (gate_shape, gate_shape, down_shape)]
            for _ in range(EXPERTS)
        ]
        cls.hidden_states = normal((TOKENS, HIDDEN), 2.5)
        cls.router_logits = normal((TOKENS, EXPERTS), 1.0).float()

    def _load(self, experts, fp8):
        from sglang.srt.layers.quantization.fp8_utils import quant_weight_ue8m0

        for expert_id, weights in enumerate(self.weights):
            for shard_id, weight in zip(("w1", "w3", "w2"), weights):
                name = "w2_weight" if shard_id == "w2" else "w13_weight"
                tensors = {name: weight}
                if fp8:
                    codes, scale = quant_weight_ue8m0(weight, BLOCK_SIZE)
                    tensors = {name: codes, f"{name}_scale_inv": scale}
                for key, value in tensors.items():
                    param = getattr(experts, key)
                    param.weight_loader(
                        param, value, key, shard_id=shard_id, expert_id=expert_id
                    )

    def _expected(self, expert_fn, topk_weights, topk_ids):
        hidden_states = self.hidden_states.float()
        expected = torch.zeros_like(hidden_states)
        for expert_id, weights in enumerate(self.weights):
            gate_proj, up_proj, down_proj = (weight.float() for weight in weights)
            token, slot = torch.where(topk_ids == expert_id)
            x = hidden_states[token]
            out = expert_fn(x @ gate_proj.T, x @ up_proj.T) @ down_proj.T
            expected.index_add_(0, token, out * topk_weights[token, slot, None])
        return expected

    def _run(self, fp8, backend, case):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.moe.topk import TopKConfig, select_experts
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.model_loader.loader import DefaultModelLoader

        moe_kwargs, expert_fn = case
        with (
            get_context().override_server_args(model_path="dummy"),
            get_flags().moe.override(runner_backend=backend),
            torch.inference_mode(),
        ):
            model = torch.nn.Module()
            model.experts = FusedMoE(
                num_experts=EXPERTS,
                top_k=TOP_K,
                hidden_size=HIDDEN,
                intermediate_size=INTERMEDIATE,
                layer_id=0,
                quant_config=Fp8Config(
                    is_checkpoint_fp8_serialized=True, weight_block_size=BLOCK_SIZE
                )
                if fp8
                else None,
                params_dtype=torch.bfloat16,
                prefix="model.layers.0.mlp.experts",
                **moe_kwargs,
            ).cuda()
            self._load(model.experts, fp8)
            DefaultModelLoader.postprocess_weights(model, torch.device("cuda"))
            topk_output = select_experts(
                self.hidden_states,
                self.router_logits,
                TopKConfig(top_k=TOP_K, renormalize=True),
            )
            expected = self._expected(
                expert_fn, topk_output.topk_weights, topk_output.topk_ids
            )
            output = model.experts(self.hidden_states.clone(), topk_output)
        error = (output.float() - expected).norm() / expected.norm()
        return error.item(), model.experts.runner_backend

    def test_limit_after_silu(self):
        auto, aiter = MoeRunnerBackend.AUTO, MoeRunnerBackend.AITER
        for fp8, backend in ((False, auto), (True, auto), (True, aiter)):
            with self.subTest(fp8=fp8, backend=backend.value):
                error, runner = self._run(fp8, backend, LIMIT_AFTER_SILU)
                self.assertLess(error, 0.15, f"computed by {runner}")

    def test_other_experts_stay_on_aiter(self):
        for fp8, case in ((False, PLAIN), (True, PLAIN), (True, LIMIT_BEFORE_SILU)):
            with self.subTest(fp8=fp8, **case[0]):
                error, runner = self._run(fp8, MoeRunnerBackend.AUTO, case)
                self.assertTrue(runner.is_aiter(), f"computed by {runner}")
                self.assertLess(error, 0.15)


if __name__ == "__main__":
    unittest.main()
