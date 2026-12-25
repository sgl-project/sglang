import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

# isort: off
# Model first: importing flashinfer_trtllm first hits a circular import.
from sglang.srt.models.kimi_k3 import KimiK3ForConditionalGeneration
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm

# isort: on
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.triton_utils import next_power_of_2
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HIDDEN = 3584
INTERMEDIATE = 768
NUM_EXPERTS = 128
NUM_LOCAL = 64
TOPK = 16
# Arbitrary small prefill ceiling; NUM_TOKENS shares its top bucket.
MAX_PREFILL_TOKENS = 1024
NUM_TOKENS = 1000
_OP = "flashinfer::trtllm_fp4_block_scale_moe"


def _situ_moe_layer():
    g = torch.Generator(device="cuda").manual_seed(0)

    def u8(*shape: int, lo: int = 0, hi: int = 256) -> torch.Tensor:
        return torch.randint(lo, hi, shape, generator=g, device="cuda").to(torch.uint8)

    def per_expert(value: float) -> torch.Tensor:
        return torch.full((NUM_LOCAL,), value, dtype=torch.float32, device="cuda")

    method = Mxfp4MoEMethod.__new__(Mxfp4MoEMethod)
    method.use_flashinfer = True
    method.use_marlin = False
    method.use_mega_moe = False
    method._fi_kernel = "trtllm_sm100"
    method.flashinfer_mxfp4_moe_precision = "default"
    method.moe_runner_config = MoeRunnerConfig(activation="situ")
    method.hidden_size = HIDDEN
    method.intermediate_size_per_partition = INTERMEDIATE
    fp8 = torch.float8_e4m3fn
    return SimpleNamespace(
        quant_method=method,
        w13_weight=u8(NUM_LOCAL, 2 * INTERMEDIATE, HIDDEN // 2),
        w2_weight=u8(NUM_LOCAL, HIDDEN, INTERMEDIATE // 2),
        w13_weight_scale=u8(
            NUM_LOCAL, 2 * INTERMEDIATE, HIDDEN // 32, lo=121, hi=125
        ).view(fp8),
        w2_weight_scale=u8(NUM_LOCAL, HIDDEN, INTERMEDIATE // 32, lo=121, hi=125).view(
            fp8
        ),
        w13_weight_bias=None,
        w2_weight_bias=None,
        gemm1_alpha=per_expert(4.0),
        gemm1_beta=per_expert(1.0),
        gemm1_clamp_limit=per_expert(25.0),
        num_experts=NUM_EXPERTS,
        num_local_experts=NUM_LOCAL,
        moe_ep_rank=1,
        top_k=TOPK,
        use_cuda_mxfp4_decode_moe=False,
        use_cuda_mxfp4_prefill_moe=False,
    )


class TestKimiK3PrefillMoeAutotuneKey(CustomTestCase):
    """One prefill tuning call must cover every runtime lookup of the routed MoE op
    (packed, (ids, fp32 weights), prepared bf16/fp32); a drifted key silently runs
    FlashInfer's untuned default tactic."""

    def setUp(self):
        super().setUp()
        scope = get_context().override_server_args()
        scope.install()
        self.addCleanup(scope.restore)
        from flashinfer.autotuner import AutoTuner

        self.tuner = AutoTuner.get()
        self.tuner.clear_cache()
        self.addCleanup(self.tuner.clear_cache)

    def _runtime_tactics(self, layer) -> dict:
        from flashinfer import mxfp8_quantize
        from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe

        tactics = []
        choose_one = self.tuner.choose_one

        def spy(op, *args, **kwargs):
            runner, tactic = choose_one(op, *args, **kwargs)
            if op == _OP:
                tactics.append(tactic)
            return runner, tactic

        quant_info = layer.quant_method.trtllm_gen_quant_info(layer)
        x = torch.randn(NUM_TOKENS, HIDDEN, dtype=torch.bfloat16, device="cuda")
        x_q, x_scale = mxfp8_quantize(x, False)
        x_scale = x_scale.view(torch.float8_e4m3fn).reshape(NUM_TOKENS, -1)
        ids = torch.stack(
            [
                torch.randperm(NUM_EXPERTS, device="cuda")[:TOPK]
                for _ in range(NUM_TOKENS)
            ]
        ).to(torch.int32)
        weights = torch.softmax(torch.randn(NUM_TOKENS, TOPK, device="cuda"), dim=-1)
        packed = (ids << 16) | (
            weights.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        )
        out = torch.empty(NUM_TOKENS, HIDDEN, dtype=torch.bfloat16, device="cuda")
        found = {}
        with patch.object(self.tuner, "choose_one", spy):
            # Mirrors the runtime standard SiTU call.
            for name, routing in (("packed", packed), ("ids_fp32", (ids, weights))):
                tactics.clear()
                trtllm_fp4_block_scale_routed_moe(
                    topk_ids=routing,
                    hidden_states=x_q,
                    hidden_states_scale=x_scale,
                    top_k=TOPK,
                    tune_max_num_tokens=next_power_of_2(NUM_TOKENS),
                    output=out,
                    do_finalize=True,
                    enable_pdl=flashinfer_trtllm.trtllm_moe_enable_pdl(NUM_TOKENS),
                    **flashinfer_trtllm._situ_routed_moe_kwargs(quant_info),
                )
                torch.cuda.synchronize()
                found[name] = tactics[-1]
            for name, dtype in (
                ("prepared_bf16", torch.bfloat16),
                ("prepared_fp32", torch.float32),
            ):
                body = flashinfer_trtllm.select_trtllm_routed_body(
                    layer, x, TOPK, dtype
                )
                self.assertIsNotNone(body, name)
                found[name] = body.tactic
        return found

    def test_prefill_tuning_covers_every_runtime_lookup(self):
        from flashinfer.autotuner import autotune

        layer = _situ_moe_layer()
        model = SimpleNamespace(_situ_routed_moe_layers=[layer])
        # Guards the assertion below: untuned lookups do fall back to the default.
        self.assertEqual(self._runtime_tactics(layer)["packed"], -1)

        with autotune(True):
            tuned = KimiK3ForConditionalGeneration.autotune_prefill_kernels(
                model, MAX_PREFILL_TOKENS, dtype=torch.bfloat16
            )
        self.assertEqual(tuned, 1)
        for name, tactic in self._runtime_tactics(layer).items():
            with self.subTest(name):
                self.assertNotEqual(tactic, -1)


if __name__ == "__main__":
    unittest.main()
