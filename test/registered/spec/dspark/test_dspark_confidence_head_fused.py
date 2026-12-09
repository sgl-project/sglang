"""Numerical parity, CUDA-Graph replay, and latency tests for the fused
Triton DSparkConfidenceHead projection and single-kernel predict operators."""

import unittest
from typing import Optional, Tuple

import torch

from sglang.kernels.ops.speculative.dspark.confidence_head import (
    fused_dspark_confidence_predict,
)
from sglang.srt.models.deepseek_v4_dspark import DSparkV4MarkovHead
from sglang.srt.models.dspark import (
    BaseDSparkMarkovHead,
    DSparkConfidenceHead,
    VanillaMarkov,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


def _reference_forward(
    head: DSparkConfidenceHead,
    hidden_states: torch.Tensor,
    markov_embed_stack: Optional[torch.Tensor],
) -> torch.Tensor:
    if head.with_markov:
        assert markov_embed_stack is not None
        features = torch.cat(
            [hidden_states, markov_embed_stack.to(dtype=hidden_states.dtype)],
            dim=-1,
        )
    else:
        features = hidden_states
    features = features.to(dtype=head.proj.weight.dtype)
    return head.proj(features).squeeze(-1)


def _reference_predict(
    head: DSparkConfidenceHead,
    features: torch.Tensor,
    *,
    anchor_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    markov_head: BaseDSparkMarkovHead,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bs, gamma = draft_tokens.shape
    if head.with_markov:
        prev_tokens = torch.cat(
            [anchor_tokens.view(-1, 1), draft_tokens[:, : gamma - 1]], dim=1
        )
        markov_embed_stack = markov_head.get_prev_embeddings(prev_tokens)
    else:
        markov_embed_stack = None
    confidence_raw = _reference_forward(
        head, features.view(bs, gamma, features.shape[-1]), markov_embed_stack
    )
    confidence = torch.sigmoid(confidence_raw.float() / head.sts_temperatures)
    return confidence, confidence_raw


class _CustomScaledMarkov(VanillaMarkov):
    """Subclass overriding get_prev_embeddings; must safely bypass w1 fast-path."""

    def get_prev_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        return 0.5 * super().get_prev_embeddings(token_ids)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel test")
class TestDSparkConfidenceHeadFused(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda")
        torch.manual_seed(2026)

    def test_forward_parity_across_shapes_dtypes_and_strides(self):
        for hidden_size, markov_rank in ((256, 64), (1536, 128), (5120, 256)):
            for with_markov in (True, False):
                for bias in (True, False):
                    for proj_dtype in (torch.float32, torch.bfloat16, torch.float16):
                        head = DSparkConfidenceHead(
                            hidden_size=hidden_size,
                            markov_rank=markov_rank,
                            with_markov=with_markov,
                            bias=bias,
                            dtype=proj_dtype,
                        ).to(self.device)
                        for hidden_dtype in (
                            torch.bfloat16,
                            torch.float16,
                            torch.float32,
                        ):
                            for bs, gamma in ((0, 5), (1, 5), (8, 5), (24, 6)):
                                h_full = torch.randn(
                                    bs * 2 + 1,
                                    gamma,
                                    hidden_size,
                                    device=self.device,
                                    dtype=hidden_dtype,
                                )
                                # Exercise non-contiguous outer stride via [::2][:bs]
                                h = h_full[::2][:bs]
                                m = (
                                    torch.randn(
                                        bs,
                                        gamma,
                                        markov_rank,
                                        device=self.device,
                                        dtype=(
                                            torch.float32
                                            if hidden_dtype == torch.bfloat16
                                            and bs == 1
                                            else hidden_dtype
                                        ),
                                    )
                                    if with_markov
                                    else None
                                )
                                ref = _reference_forward(head, h, m)
                                got = head(h, m)
                                self.assertEqual(got.shape, ref.shape)
                                self.assertEqual(got.dtype, ref.dtype)
                                if bs == 0:
                                    continue
                                atol = 2e-2 if proj_dtype != torch.float32 else 5e-4
                                rtol = 2e-2 if proj_dtype != torch.float32 else 1e-4
                                torch.testing.assert_close(
                                    got, ref, atol=atol, rtol=rtol
                                )

    def test_predict_parity_vanilla_and_dsv4_markov_and_sts_calibration(self):
        with get_parallel().override(tp_group=None):
            self._run_predict_parity_sweep()

    def _run_predict_parity_sweep(self):
        vocab_size = 4096
        hidden_size = 5120
        markov_rank = 256

        vanilla = VanillaMarkov(vocab_size=vocab_size, markov_rank=markov_rank).to(
            device=self.device, dtype=torch.bfloat16
        )

        v4_markov = DSparkV4MarkovHead(
            vocab_size=vocab_size, markov_rank=markov_rank, is_dsv41=True
        ).to(device=self.device, dtype=torch.bfloat16)

        custom_markov = _CustomScaledMarkov(
            vocab_size=vocab_size, markov_rank=markov_rank
        ).to(device=self.device, dtype=torch.bfloat16)
        self.assertIsNotNone(vanilla.prev_embedding_weight())
        self.assertIsNotNone(v4_markov.prev_embedding_weight())
        self.assertIsNone(custom_markov.prev_embedding_weight())

        for markov_head in (vanilla, v4_markov, custom_markov):
            for with_markov in (True, False):
                for bias in (False, True):
                    head = DSparkConfidenceHead(
                        hidden_size=hidden_size,
                        markov_rank=markov_rank,
                        with_markov=with_markov,
                        bias=bias,
                        dtype=torch.float32,
                    ).to(self.device)
                    for idx_dtype in (torch.int32, torch.int64):
                        for bs, gamma in ((0, 5), (1, 5), (7, 5), (32, 5)):
                            for per_pos_sts in (False, True):
                                head.sts_temperatures = (
                                    torch.linspace(
                                        0.85,
                                        1.45,
                                        gamma,
                                        device=self.device,
                                        dtype=torch.float32,
                                    )
                                    if per_pos_sts
                                    else torch.tensor(
                                        1.15, device=self.device, dtype=torch.float32
                                    )
                                )
                                features = torch.randn(
                                    bs * gamma,
                                    hidden_size,
                                    device=self.device,
                                    dtype=torch.bfloat16,
                                )
                                anchor = torch.randint(
                                    0,
                                    vocab_size,
                                    (bs,),
                                    device=self.device,
                                    dtype=idx_dtype,
                                )
                                draft_pad = torch.randint(
                                    0,
                                    vocab_size,
                                    (bs, gamma + 2),
                                    device=self.device,
                                    dtype=idx_dtype,
                                )
                                draft = draft_pad[:, :gamma]  # strided view!

                                ref_conf, ref_raw = _reference_predict(
                                    head,
                                    features,
                                    anchor_tokens=anchor,
                                    draft_tokens=draft,
                                    markov_head=markov_head,
                                )
                                got_conf, got_raw = head.predict(
                                    features,
                                    anchor_tokens=anchor,
                                    draft_tokens=draft,
                                    markov_head=markov_head,
                                )
                                self.assertEqual(got_conf.shape, (bs, gamma))
                                self.assertEqual(got_raw.shape, (bs, gamma))
                                if bs == 0:
                                    continue
                                torch.testing.assert_close(
                                    got_raw, ref_raw, atol=3e-4, rtol=1e-4
                                )
                                torch.testing.assert_close(
                                    got_conf, ref_conf, atol=1e-4, rtol=1e-4
                                )

    def test_cuda_graph_capture_replay_and_microbenchmark(self):
        bs, gamma, hidden_size, markov_rank, vocab_size = 20, 5, 5120, 256, 129280
        markov_head = VanillaMarkov(vocab_size=vocab_size, markov_rank=markov_rank).to(
            device=self.device, dtype=torch.bfloat16
        )
        head = DSparkConfidenceHead(
            hidden_size=hidden_size,
            markov_rank=markov_rank,
            with_markov=True,
            bias=False,
            dtype=torch.float32,
        ).to(self.device)
        head.sts_temperatures = torch.tensor(
            [0.9, 1.0, 1.1, 1.2, 1.3], device=self.device, dtype=torch.float32
        )

        features = torch.randn(
            bs * gamma, hidden_size, device=self.device, dtype=torch.bfloat16
        )
        anchor = torch.randint(
            0, vocab_size, (bs,), device=self.device, dtype=torch.int32
        )
        draft = torch.randint(
            0, vocab_size, (bs, gamma), device=self.device, dtype=torch.int32
        )

        # Warmup before CUDA Graph capture
        for _ in range(3):
            head.predict(
                features,
                anchor_tokens=anchor,
                draft_tokens=draft,
                markov_head=markov_head,
            )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_conf, g_raw = head.predict(
                features,
                anchor_tokens=anchor,
                draft_tokens=draft,
                markov_head=markov_head,
            )

        # Mutate inputs + temperature in-place and replay graph
        features.normal_()
        anchor.random_(0, vocab_size)
        draft.random_(0, vocab_size)
        head.sts_temperatures.copy_(
            torch.tensor([1.05, 1.10, 1.15, 1.20, 1.25], device=self.device)
        )
        graph.replay()
        torch.cuda.synchronize()

        ref_conf, ref_raw = _reference_predict(
            head,
            features,
            anchor_tokens=anchor,
            draft_tokens=draft,
            markov_head=markov_head,
        )
        torch.testing.assert_close(g_raw, ref_raw, atol=3e-4, rtol=1e-4)
        torch.testing.assert_close(g_conf, ref_conf, atol=1e-4, rtol=1e-4)

        # Microbenchmark eager 9-op reference vs single-kernel fused Triton
        iters = 400
        for _ in range(25):
            _reference_predict(
                head,
                features,
                anchor_tokens=anchor,
                draft_tokens=draft,
                markov_head=markov_head,
            )
            fused_dspark_confidence_predict(
                features,
                anchor_tokens=anchor,
                draft_tokens=draft,
                markov_w1_weight=markov_head.prev_embedding_weight(),
                weight=head.proj.weight,
                bias=head.proj.bias,
                sts_temperatures=head.sts_temperatures,
                with_markov=True,
            )
        torch.cuda.synchronize()

        s0, e0 = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        s0.record()
        for _ in range(iters):
            _reference_predict(
                head,
                features,
                anchor_tokens=anchor,
                draft_tokens=draft,
                markov_head=markov_head,
            )
        e0.record()

        s1, e1 = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        s1.record()
        for _ in range(iters):
            fused_dspark_confidence_predict(
                features,
                anchor_tokens=anchor,
                draft_tokens=draft,
                markov_w1_weight=markov_head.prev_embedding_weight(),
                weight=head.proj.weight,
                bias=head.proj.bias,
                sts_temperatures=head.sts_temperatures,
                with_markov=True,
            )
        e1.record()
        torch.cuda.synchronize()

        eager_us = (s0.elapsed_time(e0) * 1000.0) / iters
        fused_us = (s1.elapsed_time(e1) * 1000.0) / iters

        eager_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(eager_graph):
            _reference_predict(
                head,
                features,
                anchor_tokens=anchor,
                draft_tokens=draft,
                markov_head=markov_head,
            )
        for _ in range(25):
            eager_graph.replay()
            graph.replay()
        torch.cuda.synchronize()

        sg0, eg0 = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        sg0.record()
        for _ in range(iters):
            eager_graph.replay()
        eg0.record()

        sg1, eg1 = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        sg1.record()
        for _ in range(iters):
            graph.replay()
        eg1.record()
        torch.cuda.synchronize()

        eager_graph_us = (sg0.elapsed_time(eg0) * 1000.0) / iters
        fused_graph_us = (sg1.elapsed_time(eg1) * 1000.0) / iters
        print(
            f"\n[DSparkConfidenceHead H200 microbench bs={bs}, gamma={gamma}] "
            f"dispatch: eager={eager_us:.2f} us vs fused={fused_us:.2f} us "
            f"({eager_us / max(fused_us, 1e-6):.2f}x) | "
            f"cuda_graph: eager={eager_graph_us:.2f} us vs fused={fused_graph_us:.2f} us "
            f"({eager_graph_us / max(fused_graph_us, 1e-6):.2f}x)"
        )


@unittest.skipUnless(
    torch.cuda.is_available(), "CUDA required for SM90 mHC fusion test"
)
class TestDeepSeekV41Sm90MhcFusion(CustomTestCase):
    def test_sm90_mhc_decode_and_prefill_post_combine_norm_fusion(self):
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.models import deepseek_v4_mhc as mhc
        from sglang.srt.runtime_context import override_platform

        device = torch.device("cuda")
        torch.manual_seed(1234)
        cfg = mhc.HcConfig(
            mult=4,
            sinkhorn_iters=4,
            eps=1e-6,
            rms_eps=1e-6,
            hidden=5120,
            pre_from_prev=True,
            cp_prefill=False,
        )
        norm = RMSNorm(5120, eps=1e-6).to(device=device, dtype=torch.bfloat16)
        dummy_param = torch.zeros(1, device=device, dtype=torch.bfloat16)
        hc = mhc.HcSubLayer(
            cfg=cfg, fn=dummy_param, scale=dummy_param, base=dummy_param, norm=norm
        )
        next_boundary = mhc.HcNextBoundary(
            norm=norm,
            accepts_mxfp8=False,
            norm_fusable=True,
            hc=hc,
        )

        # Cover Split=4 (1..128), the 129..132 132-SM boundary (130), Split=2 (144, 192),
        # and fused prefill (8192) on SM90.
        for rows in (1, 6, 48, 96, 130, 144, 192, 8192):
            with self.subTest(rows=rows):
                y = torch.randn(rows, 5120, device=device, dtype=torch.bfloat16)
                res = torch.randn(rows, 4, 5120, device=device, dtype=torch.bfloat16)
                pre = torch.randn(rows, 4, device=device, dtype=torch.float32)
                post_mix = torch.randn(rows, 4, device=device, dtype=torch.float32)
                comb = torch.randn(rows, 4, 4, device=device, dtype=torch.float32)

                with (
                    override_platform(
                        is_cuda=True,
                        is_hip=False,
                        is_sm90=True,
                        is_sm100=False,
                        is_blackwell=False,
                    ),
                    get_parallel().override(attn_dp_size=4),
                ):
                    state = mhc._post_fusion(
                        hc, y, res, (pre, post_mix, comb), next_boundary
                    )

                self.assertIsInstance(state.input, mhc.HcNormed)
                ref_upd = (
                    post_mix.unsqueeze(-1) * y.float().unsqueeze(1)
                    + (comb.unsqueeze(-1) * res.float().unsqueeze(2)).sum(dim=1)
                ).to(torch.bfloat16)
                ref_comb = (
                    (ref_upd.float() * pre.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
                )
                ref_norm = norm(ref_comb)
                torch.testing.assert_close(
                    state.streams.float(), ref_upd.float(), atol=7e-2, rtol=2e-2
                )
                torch.testing.assert_close(
                    state.input.rows.float(),
                    ref_norm.float(),
                    atol=5e-2,
                    rtol=2e-2,
                )


if __name__ == "__main__":
    unittest.main()
