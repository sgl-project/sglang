"""gfx950 component checks for GLM-5.3 shared-expert AITER fusion."""

import importlib.util
import unittest

import aiter
import torch
import torch.nn.functional as F
from aiter import dtypes, pertoken_quant
from aiter.fused_moe import fused_topk, moe_sorting
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.shuffle import shuffle_weight
from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul
from einops import rearrange

from sglang.srt.layers.moe.moe_runner.aiter import (
    AiterMoeQuantInfo,
    AiterQuantType,
    AiterRunnerCore,
    AiterRunnerInput,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.srt.utils.aiter import aiter_block_fp8_moe_applies_swiglu_limit
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, empty_gpu_cache

# backend-specific: exercises AITER's gfx950 block-FP8 fused-MoE path.
register_amd_ci(est_time=100, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    is_hip() and is_gfx95_supported(),
    "GLM-5.3 shared-expert fusion is validated only on gfx950",
)
class TestGlm53SharedExpertFusion(CustomTestCase):
    NUM_ROUTED_EXPERTS = 288
    NUM_FUSED_EXPERTS = 289
    HIDDEN_SIZE = 4096
    BLOCK_SIZE = 128
    ROUTED_TOPK = 8
    TOKEN_BUCKETS = (1, 8, 128, 2048, 8192, 16384)
    SWIGLU_LIMIT = 10.0
    # Constant hidden row per token, both signs: with the clamp case's shared
    # rows they put gate and up preactivations on both sides of the limit.
    TOKEN_LEVELS = (1.0, -1.0, 2.0, -2.0, 0.5, 1.5, -0.5, 0.25)

    def _block_quantize(self, weight):
        experts, out_features, in_features = weight.shape
        blocks = rearrange(
            weight.view(
                experts,
                out_features // self.BLOCK_SIZE,
                self.BLOCK_SIZE,
                in_features // self.BLOCK_SIZE,
                self.BLOCK_SIZE,
            ),
            "e nb_n b_n nb_k b_k -> e nb_n nb_k (b_n b_k)",
        ).contiguous()
        quantized, scale = pertoken_quant(blocks, quant_dtype=dtypes.fp8)
        quantized = rearrange(
            quantized.view(
                experts,
                out_features // self.BLOCK_SIZE,
                in_features // self.BLOCK_SIZE,
                self.BLOCK_SIZE,
                self.BLOCK_SIZE,
            ),
            "e nb_n nb_k b_n b_k -> e (nb_n b_n) (nb_k b_k)",
        ).contiguous()
        return (
            quantized,
            scale.view(
                experts,
                out_features // self.BLOCK_SIZE,
                in_features // self.BLOCK_SIZE,
            ).contiguous(),
        )

    def _quantize_weight(self, weight):
        quantized, scale = self._block_quantize(weight)
        return shuffle_weight(quantized, (16, 16)), scale

    def _dequantize_weight(self, quantized, scale):
        return quantized.float() * scale.repeat_interleave(
            self.BLOCK_SIZE, dim=-2
        ).repeat_interleave(self.BLOCK_SIZE, dim=-1)

    def _make_weights(self, tp_size):
        intermediate_size = 2048 // tp_size
        torch.manual_seed(20260921 + tp_size)
        gate_up = (
            torch.randn(
                self.NUM_FUSED_EXPERTS,
                intermediate_size * 2,
                self.HIDDEN_SIZE,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.01
        )
        down = (
            torch.randn(
                self.NUM_FUSED_EXPERTS,
                self.HIDDEN_SIZE,
                intermediate_size,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.01
        )
        gate_up_q, gate_up_scale = self._quantize_weight(gate_up)
        down_q, down_scale = self._quantize_weight(down)
        del gate_up, down
        return gate_up_q, down_q, gate_up_scale, down_scale

    def _fmoe(self, x_q, x_scale, ids, weights, w1, w2, w1_scale, w2_scale):
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid, output = moe_sorting(
            ids,
            weights,
            w1.shape[0],
            self.HIDDEN_SIZE,
            torch.bfloat16,
        )
        aiter.fmoe_fp8_blockscale_g1u1(
            output,
            x_q,
            w1,
            w2,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid,
            ids.shape[1],
            x_scale.t().contiguous(),
            w1_scale,
            w2_scale,
            "",
            self.BLOCK_SIZE,
            self.BLOCK_SIZE,
            None,
        )
        return output

    def _inputs(self, tokens, tp_size):
        torch.manual_seed(1000 + tokens + tp_size)
        hidden = (
            torch.randn(
                tokens,
                self.HIDDEN_SIZE,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.1
        )
        scores = torch.randn(
            tokens,
            self.NUM_ROUTED_EXPERTS,
            device="cuda",
            dtype=torch.bfloat16,
        )
        routed_weights, routed_ids = fused_topk(hidden, scores, self.ROUTED_TOPK, True)
        hidden_q, hidden_scale = pertoken_quant(
            hidden.view(tokens, self.HIDDEN_SIZE // self.BLOCK_SIZE, self.BLOCK_SIZE),
            quant_dtype=dtypes.fp8,
        )
        return (
            hidden_q.view(tokens, self.HIDDEN_SIZE),
            hidden_scale.squeeze(-1),
            routed_ids,
            routed_weights,
        )

    def _separate_and_fused(self, inputs, weights):
        hidden_q, hidden_scale, routed_ids, routed_weights = inputs
        w1, w2, w1_scale, w2_scale = weights
        routed = self._fmoe(
            hidden_q,
            hidden_scale,
            routed_ids,
            routed_weights,
            w1[:-1],
            w2[:-1],
            w1_scale[:-1],
            w2_scale[:-1],
        )
        gate_up = aiter.gemm_a8w8_blockscale_bpreshuffle(
            hidden_q,
            w1[-1],
            hidden_scale.t().contiguous(),
            w1_scale[-1],
            torch.bfloat16,
        )
        activated_q, activated_scale = fused_clamp_act_mul(
            gate_up,
            dtype_quant=dtypes.fp8,
            transpose_scale=True,
            quant_block_size=self.BLOCK_SIZE,
        )
        shared = aiter.gemm_a8w8_blockscale_bpreshuffle(
            activated_q,
            w2[-1],
            activated_scale,
            w2_scale[-1],
            torch.bfloat16,
        )
        separate = routed + shared
        fused_ids = torch.cat(
            (
                routed_ids,
                torch.full(
                    (routed_ids.shape[0], 1),
                    self.NUM_ROUTED_EXPERTS,
                    device="cuda",
                    dtype=routed_ids.dtype,
                ),
            ),
            dim=1,
        )
        fused_weights = torch.cat(
            (
                routed_weights,
                torch.ones(
                    (routed_weights.shape[0], 1),
                    device="cuda",
                    dtype=routed_weights.dtype,
                ),
            ),
            dim=1,
        )
        fused = self._fmoe(
            hidden_q,
            hidden_scale,
            fused_ids,
            fused_weights,
            w1,
            w2,
            w1_scale,
            w2_scale,
        )
        return separate, fused

    def _assert_matches_separate_path(self, separate, fused):
        self.assertTrue(torch.isfinite(fused).all())
        cosine = F.cosine_similarity(
            fused.float().flatten(),
            separate.float().flatten(),
            dim=0,
        ).item()
        self.assertGreaterEqual(cosine, 0.999)
        torch.testing.assert_close(fused, separate, rtol=0.05, atol=0.02)

    @torch.inference_mode()
    def test_tp4_tp8_retained_buckets_match_separate_reference(self):
        """A wrong appended ID, non-unit shared weight, or incompatible weight
        layout silently changes model output while every operator still runs."""
        for tp_size in (4, 8):
            weights = self._make_weights(tp_size)
            for tokens in self.TOKEN_BUCKETS:
                with self.subTest(tp_size=tp_size, tokens=tokens):
                    separate, fused = self._separate_and_fused(
                        self._inputs(tokens, tp_size), weights
                    )
                    self._assert_matches_separate_path(separate, fused)
            del weights
            empty_gpu_cache()

    @torch.inference_mode()
    def test_fused_operator_replays_under_cuda_graph(self):
        """The serving path captures decode; eager-only correctness would miss
        graph-unsafe allocations or stale shared routing tensors."""
        for tp_size in (4, 8):
            weights = self._make_weights(tp_size)
            inputs = self._inputs(8, tp_size)
            _, eager = self._separate_and_fused(inputs, weights)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _, captured = self._separate_and_fused(inputs, weights)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, eager, rtol=0.05, atol=0.02)
            del graph, captured, eager, inputs, weights
            empty_gpu_cache()

    def _block_fp8_quant_info(self, w1, w2, w1_scale, w2_scale):
        """The quant info the block-FP8 method hands the AITER runner on gfx950."""
        w1.is_shuffled = True
        w2.is_shuffled = True
        return AiterMoeQuantInfo(
            w13_weight=w1,
            w2_weight=w2,
            quant_type=AiterQuantType.PER_128X128,
            w13_scale=w1_scale,
            w2_scale=w2_scale,
            swiglu_limit=self.SWIGLU_LIMIT,
            fused_moe_kwargs={"gate_mode": GateMode.SEPARATED.value},
        )

    def _shared_expert_clamp_case(self, tp_size):
        """Fused weights whose shared slot has gate and up rows constant along K,
        so a token whose hidden row is the constant s gets gate and up
        preactivations of s times -32 to 32. Returns the quant info of all 289
        experts and of the 288 routed ones, and the shared expert's dequantized
        gate_up and down weights."""
        intermediate_size = 2048 // tp_size
        w1, w2, w1_scale, w2_scale = self._make_weights(tp_size)
        levels = torch.linspace(-32.0, 32.0, intermediate_size, device="cuda")
        rows = torch.cat((levels, levels.roll(intermediate_size // 4)))
        shared_gate_up = (
            (rows / self.HIDDEN_SIZE)[:, None]
            .expand(-1, self.HIDDEN_SIZE)
            .to(torch.bfloat16)
            .contiguous()
        )
        torch.manual_seed(20261216 + tp_size)
        shared_down = (
            torch.randn(
                self.HIDDEN_SIZE,
                intermediate_size,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.01
        )
        gate_up_q, gate_up_scale = self._block_quantize(shared_gate_up[None])
        down_q, down_scale = self._block_quantize(shared_down[None])
        w1[-1] = shuffle_weight(gate_up_q, (16, 16))[0]
        w1_scale[-1] = gate_up_scale[0]
        w2[-1] = shuffle_weight(down_q, (16, 16))[0]
        w2_scale[-1] = down_scale[0]
        fused_info = self._block_fp8_quant_info(w1, w2, w1_scale, w2_scale)
        routed_info = self._block_fp8_quant_info(
            w1[:-1], w2[:-1], w1_scale[:-1], w2_scale[:-1]
        )
        shared = (
            self._dequantize_weight(gate_up_q, gate_up_scale)[0],
            self._dequantize_weight(down_q, down_scale)[0],
        )
        return fused_info, routed_info, shared

    def _with_shared_slot(self, routed_ids, routed_weights):
        """Appends the shared slot with weight 1, as the fused router does."""
        tokens = routed_ids.shape[0]
        ids = torch.cat(
            (
                routed_ids,
                torch.full(
                    (tokens, 1),
                    self.NUM_ROUTED_EXPERTS,
                    device="cuda",
                    dtype=routed_ids.dtype,
                ),
            ),
            dim=1,
        )
        weights = torch.cat(
            (
                routed_weights,
                torch.ones((tokens, 1), device="cuda", dtype=routed_weights.dtype),
            ),
            dim=1,
        )
        return ids, weights

    def _shared_expert_only_inputs(self, tokens):
        """Constant hidden rows, eight routed experts with routing weight 0, and
        the shared slot."""
        levels = torch.tensor(self.TOKEN_LEVELS, device="cuda")
        token = torch.arange(tokens, device="cuda")
        hidden = (
            levels[token % len(levels)][:, None]
            .expand(-1, self.HIDDEN_SIZE)
            .to(torch.bfloat16)
            .contiguous()
        )
        routed_ids = (
            token[:, None] * self.ROUTED_TOPK
            + torch.arange(self.ROUTED_TOPK, device="cuda")
        ) % self.NUM_ROUTED_EXPERTS
        return (
            hidden,
            *self._with_shared_slot(
                routed_ids.to(torch.int32),
                torch.zeros(tokens, self.ROUTED_TOPK, device="cuda"),
            ),
        )

    def _routed_expert_inputs(self, tokens):
        """Random hidden rows with their mean set to 0.002, and top-8 routing.
        The routed experts see the random part; the shared slot's rows,
        constant along K, see only the mean. Both then add a similar share
        of the output, and no preactivation reaches the limit."""
        torch.manual_seed(2000 + tokens)
        noise = torch.randn(tokens, self.HIDDEN_SIZE, device="cuda") * 0.1
        hidden = (noise - noise.mean(dim=1, keepdim=True) + 0.002).to(torch.bfloat16)
        scores = torch.randn(
            tokens,
            self.NUM_ROUTED_EXPERTS,
            device="cuda",
            dtype=torch.bfloat16,
        )
        routed_weights, routed_ids = fused_topk(hidden, scores, self.ROUTED_TOPK, True)
        return hidden, routed_ids, routed_weights

    def _fp8_round_trip(self, x):
        tokens, width = x.shape
        quantized, scale = pertoken_quant(
            x.view(tokens, width // self.BLOCK_SIZE, self.BLOCK_SIZE),
            quant_dtype=dtypes.fp8,
        )
        return (quantized.float() * scale).view(tokens, width)

    def _shared_expert_reference(self, hidden, shared, swiglu_limit):
        """The shared expert in FP32 from its dequantized weights, with gate
        clamped above and up on both sides at swiglu_limit (None: no clamp),
        and the activations rounded through per-128 FP8 as the kernel does."""
        gate_up, down = shared
        preactivation = self._fp8_round_trip(hidden) @ gate_up.t()
        gate, up = preactivation.chunk(2, dim=1)
        if swiglu_limit is not None:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(-swiglu_limit, swiglu_limit)
        activated = self._fp8_round_trip((F.silu(gate) * up).to(torch.bfloat16))
        return (activated @ down.t()).to(torch.bfloat16), preactivation

    @staticmethod
    def _dispatch(runner, quant_info, hidden, ids, weights):
        runner_input = AiterRunnerInput(
            hidden_states=hidden,
            topk_ids=ids,
            topk_weights=weights,
            quant_type=quant_info.quant_type,
        )
        return runner.run(runner_input, quant_info, {}).hidden_states

    @staticmethod
    def _relative_error(actual, expected):
        expected = expected.float()
        return ((actual.float() - expected).norm() / expected.norm()).item()

    @torch.inference_mode()
    def test_tp2_dispatch_clamps_where_aiter_advertises_it(self):
        """At TP2 fusion moves the shared expert, which the separate path clamps
        at swiglu_limit, into expert 288 of the production fused_moe dispatch.
        With the routed experts weighted 0 the output is the shared expert alone.
        Where AITER advertises the clamp (the gate fuses) it must be clamped. A
        build without `aiter.ops.moe_limits` predates ROCm/aiter#7019, which
        added the clamp, and runs it unclamped: the reason the gate keeps the
        shared expert separate there. A build in between may clamp without
        advertising it; its gate decision is tested on CPU
        (test_hip_tp2_block_fp8_fusion_needs_an_advertised_aiter_clamp)."""
        if aiter_block_fp8_moe_applies_swiglu_limit():
            aiter_clamps = True
        elif importlib.util.find_spec("aiter.ops.moe_limits") is None:
            aiter_clamps = False
        else:
            self.skipTest(
                "this AITER may clamp without listing it (ROCm/aiter#7019 "
                "before #7361), so which reference applies is unknown"
            )
        fused_info, _, shared = self._shared_expert_clamp_case(tp_size=2)
        runner = AiterRunnerCore(MoeRunnerConfig(activation="silu"))
        for tokens in self.TOKEN_BUCKETS:
            with self.subTest(tokens=tokens):
                hidden, ids, weights = self._shared_expert_only_inputs(tokens)
                clamped, preactivation = self._shared_expert_reference(
                    hidden, shared, self.SWIGLU_LIMIT
                )
                unclamped, _ = self._shared_expert_reference(hidden, shared, None)
                # The case crosses the limit, and the comparison tells clamped
                # from unclamped output.
                gate, up = preactivation.chunk(2, dim=1)
                for crossed in (gate > self.SWIGLU_LIMIT, up.abs() > self.SWIGLU_LIMIT):
                    self.assertGreater(crossed.float().mean().item(), 0.25)
                self.assertGreater(self._relative_error(unclamped, clamped), 1.0)
                actual = self._dispatch(runner, fused_info, hidden, ids, weights)
                expected = clamped if aiter_clamps else unclamped
                self.assertLess(self._relative_error(actual, expected), 0.05)

    @torch.inference_mode()
    def test_tp2_fused_dispatch_matches_the_separate_path(self):
        """Where the gate fuses at TP2, the production fused_moe dispatch must
        match the separate path with the routed experts active, and replay
        under a CUDA graph with the shared expert clamped."""
        if not aiter_block_fp8_moe_applies_swiglu_limit():
            self.skipTest(
                "this AITER does not advertise a block-FP8 clamp, so the gate "
                "keeps the TP2 shared expert separate"
            )
        fused_info, routed_info, shared = self._shared_expert_clamp_case(tp_size=2)
        runner = AiterRunnerCore(MoeRunnerConfig(activation="silu"))
        for tokens in self.TOKEN_BUCKETS:
            with self.subTest(tokens=tokens):
                hidden, routed_ids, routed_weights = self._routed_expert_inputs(tokens)
                routed = self._dispatch(
                    runner, routed_info, hidden, routed_ids, routed_weights
                ).float()
                shared_output = self._shared_expert_reference(
                    hidden, shared, self.SWIGLU_LIMIT
                )[0].float()
                separate = routed + shared_output
                # Each part carries a fifth of the output or more, so losing
                # either one fails the comparison.
                for part in (routed, shared_output):
                    self.assertGreater(self._relative_error(part, separate), 0.2)
                actual = self._dispatch(
                    runner,
                    fused_info,
                    hidden,
                    *self._with_shared_slot(routed_ids, routed_weights),
                )
                self.assertLess(self._relative_error(actual, separate), 0.05)

        hidden, ids, weights = self._shared_expert_only_inputs(8)
        self._dispatch(runner, fused_info, hidden, ids, weights)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = self._dispatch(runner, fused_info, hidden, ids, weights)
        # Replay reads the live input: flipped signs move which entries clamp.
        hidden.neg_()
        graph.replay()
        torch.cuda.synchronize()
        expected, _ = self._shared_expert_reference(hidden, shared, self.SWIGLU_LIMIT)
        self.assertLess(self._relative_error(captured, expected), 0.05)


if __name__ == "__main__":
    unittest.main()
