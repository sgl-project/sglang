"""megamoe_route_stage against the chain it replaces: moe_fused_gate (sigmoid,
route_warp), the padded-row id mask, deep_gemm.mega_moe_pre_dispatch (nvfp4).
Every byte of the staged buffer must match."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.moe import megamoe_route_stage, sigmoid_topk_nvfp4_quant
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=50, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HIDDEN, NUM_EXPERTS, TOP_K, RSF = 6144, 128, 4, 2.0
ROWS = 256  # buffer rows (num_max_tokens_per_rank)


def _buffer(device):
    return SimpleNamespace(
        x=torch.full((ROWS, HIDDEN // 2), 0x5A, dtype=torch.uint8, device=device),
        x_sf=torch.full(
            (ROWS, HIDDEN // 64), 0x3C3C3C3C, dtype=torch.int32, device=device
        ),
        x_scales=torch.full((ROWS,), 7.0, device=device),
        topk_idx=torch.full((ROWS, TOP_K), 77, dtype=torch.int64, device=device),
        topk_weights=torch.full((ROWS, TOP_K), 3.0, device=device),
    )


def _inputs(num_tokens, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    scale = torch.logspace(-3, 2, num_tokens, device=device)[:, None]
    hidden = (
        torch.randn(num_tokens, HIDDEN, device=device, generator=gen) * scale
    ).bfloat16()
    logits = torch.randn(num_tokens, NUM_EXPERTS, device=device, generator=gen) * 2
    if num_tokens >= 8:
        hidden[1] = 0  # all-zero row: clamped outer scale
        hidden[2, :16] = 1e-38  # subnormal group
        hidden[3, 100] = 3.0e38  # one huge value
        logits[4] = (
            torch.randint(-3, 4, (NUM_EXPERTS,), device=device, generator=gen) * 0.5
        )  # ties
        logits[5, :7] = float("nan")
        logits[6, ::3] = -float("inf")
    bias = torch.randn(NUM_EXPERTS, device=device, generator=gen) * 0.05
    bias[1:4] = bias[0]  # tied biases
    return logits, bias, hidden


def _stock(logits, bias, hidden, non_padded, buf):
    import deep_gemm

    weights, ids = moe_fused_gate(
        logits,
        bias,
        TOP_K,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=RSF,
        apply_routed_scaling_factor_on_output=True,
    )
    if non_padded is not None:
        rows = torch.arange(ids.shape[0], device=ids.device)[:, None]
        ids = torch.where(rows < non_padded, ids, -1)
    deep_gemm.mega_moe_pre_dispatch(
        hidden,
        ids,
        weights,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        num_tokens=hidden.shape[0],
        group_size=16,
        mma_type="nvfp4xnvfp4",
        buf_x_scales=buf.x_scales,
    )


def _fused(logits, bias, hidden, non_padded, buf):
    megamoe_route_stage.route_and_stage_nvfp4(
        logits,
        bias,
        hidden,
        buf.x,
        buf.x_sf,
        buf.x_scales,
        buf.topk_idx,
        buf.topk_weights,
        TOP_K,
        renormalize=True,
        routed_scaling_factor=RSF,
        apply_routed_scaling_factor_on_output=True,
        num_token_non_padded=non_padded,
    )


class TestMegaMoERouteStage(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
            raise unittest.SkipTest("NVFP4 MegaMoE staging needs SM10x")
        try:
            import deep_gemm  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("needs deep_gemm for the reference pre-dispatch")

    def _assert_same_bytes(self, got, ref, num_tokens):
        n = num_tokens
        torch.testing.assert_close(got.topk_idx, ref.topk_idx, rtol=0, atol=0)
        self.assertTrue(
            torch.equal(
                got.topk_weights.view(torch.int32), ref.topk_weights.view(torch.int32)
            )
        )
        self.assertTrue(
            torch.equal(
                got.x_scales[:n].view(torch.int32), ref.x_scales[:n].view(torch.int32)
            )
        )
        self.assertTrue(torch.equal(got.x_sf[:n], ref.x_sf[:n]), "group scales")
        self.assertTrue(torch.equal(got.x[:n], ref.x[:n]), "e2m1 payload")

    def test_matches_stock_chain(self):
        device = torch.device("cuda")
        for num_tokens in (1, 7, 48, 64, 80, 160, ROWS):
            for pad in (None, max(num_tokens - 3, 0)):
                with self.subTest(num_tokens=num_tokens, pad=pad):
                    logits, bias, hidden = _inputs(num_tokens, num_tokens, device)
                    self.assertTrue(
                        megamoe_route_stage.is_supported(NUM_EXPERTS, TOP_K, HIDDEN)
                    )
                    non_padded = (
                        None
                        if pad is None
                        else torch.tensor([pad], dtype=torch.int32, device=device)
                    )
                    ref, got = _buffer(device), _buffer(device)
                    _stock(logits, bias, hidden, non_padded, ref)
                    _fused(logits, bias, hidden, non_padded, got)
                    torch.cuda.synchronize()
                    self._assert_same_bytes(got, ref, num_tokens)

    def test_routing_against_fp64(self):
        # The stock router is itself the reference above; this pins the semantics.
        device = torch.device("cuda")
        logits, bias, hidden = _inputs(64, 1, device)
        logits = logits.nan_to_num(nan=0.0, neginf=-30.0)
        buf = _buffer(device)
        _fused(logits, bias, hidden, None, buf)
        scores = logits.double().sigmoid()
        ids = (scores + bias.double()).topk(TOP_K, dim=-1).indices
        weights = scores.gather(1, ids)
        weights = weights / weights.sum(-1, keepdim=True) * RSF
        got_ids, order = buf.topk_idx[:64].sort(dim=-1)
        ref_ids, ref_order = ids.sort(dim=-1)
        torch.testing.assert_close(got_ids, ref_ids)
        torch.testing.assert_close(
            buf.topk_weights[:64].gather(1, order).double(),
            weights.gather(1, ref_order),
            rtol=1e-5,
            atol=1e-6,
        )

    def test_cuda_graph_replay(self):
        device = torch.device("cuda")
        num_tokens = 48
        logits, bias, hidden = _inputs(num_tokens, 3, device)
        non_padded = torch.tensor([num_tokens], dtype=torch.int32, device=device)
        got = _buffer(device)
        _fused(logits, bias, hidden, non_padded, got)  # JIT outside capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _fused(logits, bias, hidden, non_padded, got)
        for seed, bound in ((5, 48), (6, 40), (7, 1)):
            new_logits, _, new_hidden = _inputs(num_tokens, seed, device)
            logits.copy_(new_logits)
            hidden.copy_(new_hidden)
            non_padded.fill_(bound)
            graph.replay()
            ref = _buffer(device)
            _stock(logits, bias, hidden, non_padded, ref)
            torch.cuda.synchronize()
            self._assert_same_bytes(got, ref, num_tokens)

    def test_sigmoid_topk_nvfp4_quant_bit_exact(self):
        from flashinfer import fp4_quantize

        self.assertTrue(sigmoid_topk_nvfp4_quant._dimensions_in_range(256, 268435440))
        self.assertFalse(sigmoid_topk_nvfp4_quant._dimensions_in_range(256, 268435456))

        device = torch.device("cuda")
        h = 6144
        for m in (1, 16, 128):
            for score_dtype in (torch.float32, torch.bfloat16):
                with self.subTest(m=m, score_dtype=score_dtype):
                    g = torch.Generator(device=device).manual_seed(
                        7000 + m + (1 if score_dtype == torch.float32 else 2)
                    )
                    scores = torch.randn(
                        (m, 256), dtype=score_dtype, device=device, generator=g
                    )
                    bias = (
                        torch.randn(
                            (256,), dtype=torch.float32, device=device, generator=g
                        )
                        * 0.1
                    ).contiguous()
                    x = (
                        torch.randn(
                            (m, h), dtype=torch.bfloat16, device=device, generator=g
                        )
                        * 1.5
                    ).contiguous()
                    x[0, :16] = 0
                    global_scale = torch.tensor(
                        [1.75], dtype=torch.float32, device=device
                    )
                    self.assertTrue(
                        sigmoid_topk_nvfp4_quant.covered(
                            scores, bias, 8, x, global_scale
                        )
                    )

                    ref_w, ref_i = moe_fused_gate(
                        scores,
                        bias,
                        8,
                        scoring_func="sigmoid",
                        num_fused_shared_experts=0,
                        renormalize=True,
                        routed_scaling_factor=2.5,
                        apply_routed_scaling_factor_on_output=True,
                        aot_gate_numerics=True,
                    )
                    ref_q_bytes, ref_s_bytes = fp4_quantize(
                        x, global_scale, 16, False, False
                    )
                    got_w, got_i, got_q, got_s = (
                        sigmoid_topk_nvfp4_quant.sigmoid_topk_nvfp4_quant(
                            scores,
                            bias,
                            x,
                            global_scale,
                            renormalize=True,
                            routed_scaling_factor=2.5,
                            apply_scale=True,
                        )
                    )
                    torch.cuda.synchronize()
                    self.assertTrue(
                        torch.equal(got_i, ref_i) and torch.equal(got_w, ref_w)
                    )
                    self.assertTrue(
                        torch.equal(
                            got_s.view(torch.uint8),
                            ref_s_bytes.view(torch.uint8).reshape(m, h // 16),
                        )
                    )
                    self.assertTrue(torch.equal(got_q, ref_q_bytes.reshape(m, h // 2)))


if __name__ == "__main__":
    unittest.main()
