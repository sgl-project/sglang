# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 fused router and grouped expert GEMMs against torch references, and the
request gate that decides which MoE path runs."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
    Magi2MultiHeadMoE,
    Magi2MultiHeadRouter,
)

# Small problems, but each expert row is one real MoE head wide (3072 / 12).
HEADS, EXPERTS, HEAD_DIM, INTER, TOP_K = 3, 16, 256, 384, 4


def _ranked_supported(head_dim=HEAD_DIM, inter=INTER) -> bool:
    if not torch.cuda.is_available():
        return False
    from sglang.kernels.ops.diffusion import magi2_moe_ranked_supported

    return magi2_moe_ranked_supported(torch.device("cuda"), head_dim, inter)


def _swiglu7(gate, up):
    gate = gate.clamp(max=SWIGLU7_LIMIT)
    up = up.clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT)
    return gate * torch.sigmoid(SWIGLU7_ALPHA * gate) * (up + 1)


def moe_reference(tokens, ids, weights, w13, w2):
    """fp32 per-expert loop; w13 rows interleave gate and up, as the module stores them."""
    out = torch.zeros(
        tokens.shape[0], w2.shape[1], dtype=torch.float32, device=tokens.device
    )
    x = tokens.float()
    for e in ids.unique().tolist():
        rows, slot = (ids == e).nonzero(as_tuple=True)
        h = x[rows] @ w13[e].float().T
        y = _swiglu7(h[:, 0::2], h[:, 1::2]) @ w2[e].float().T
        out.index_add_(0, rows, y * weights[rows, slot, None].float())
    return out


def _problem(tokens, n_exp=HEADS * EXPERTS, d=HEAD_DIM, inter=INTER, k=TOP_K):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(tokens, d, device=dev, generator=g).bfloat16()
    w13 = (torch.randn(n_exp, 2 * inter, d, device=dev, generator=g) / 16).bfloat16()
    w2 = (torch.randn(n_exp, d, inter, device=dev, generator=g) / 20).bfloat16()
    ids = torch.stack(
        [torch.randperm(n_exp, device=dev, generator=g)[:k] for _ in range(tokens)]
    )
    weights = torch.rand(tokens, k, device=dev, generator=g)
    return x, ids, weights, w13, w2


def _ranks(ids, num_experts, shuffle=False):
    """A valid rank assignment: each slot a distinct position below its expert's
    count. ``shuffle`` permutes them within each expert, as the router's atomics may."""
    flat = ids.reshape(-1).long()
    counts = torch.bincount(flat, minlength=num_experts)
    order = torch.argsort(flat, stable=True)
    start = torch.cumsum(counts, 0) - counts
    ranks = torch.empty_like(flat)
    ranks[order] = torch.arange(flat.numel(), device=ids.device) - start[flat[order]]
    ranks = ranks.view(ids.shape)
    if shuffle:
        g = torch.Generator(device=ids.device).manual_seed(1)
        for e in range(num_experts):
            hit = ids == e
            perm = torch.randperm(int(hit.sum()), device=ids.device, generator=g)
            ranks[hit] = ranks[hit][perm]
    return ranks.int(), counts.int()


def _router(num_heads=HEADS, num_experts=EXPERTS, head_dim=HEAD_DIM):
    router = Magi2MultiHeadRouter(
        num_heads=num_heads,
        num_experts=num_experts,
        head_dim=head_dim,
        top_k=TOP_K,
        route_scale=2.5,
    )
    with torch.no_grad():
        router.gate.normal_(std=0.05)
        router.expert_bias.normal_(std=0.01)
    return router


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestMagi2FusedRouter(unittest.TestCase):
    def test_ranked_gemm_without_nvidia_cuda(self):
        from sglang.kernels.ops.diffusion import magi2_moe_ranked_supported

        with mock.patch.object(torch.version, "cuda", None):
            self.assertEqual(
                magi2_moe_ranked_supported(torch.device("cuda"), HEAD_DIM, INTER),
                torch.version.hip is not None,
            )

    def test_matches_the_torch_router(self):
        router = _router().cuda()
        tokens = torch.randn(1029, HEADS, HEAD_DIM, device="cuda").bfloat16()
        ids, w = router(tokens)
        r_ids, r_w, ranks, counts = router.route_ranked(tokens)
        # Exact-fp32 gate GEMM on both sides: the same experts per row. The torch
        # router's top-k is unsorted, so compare in expert order.
        order, r_order = ids.argsort(-1), r_ids.long().argsort(-1)
        self.assertTrue(
            torch.equal(r_ids.long().gather(-1, r_order), ids.gather(-1, order))
        )
        torch.testing.assert_close(
            r_w.gather(-1, r_order), w.gather(-1, order), rtol=1e-6, atol=1e-6
        )
        self.assertTrue(
            torch.equal(
                counts.long(),
                torch.bincount(ids.view(-1), minlength=HEADS * EXPERTS),
            )
        )
        # Per expert, the ranks are exactly 0..count-1 (slots in the fused order).
        flat_ids = r_ids.view(-1).long()
        key = flat_ids * flat_ids.numel() + ranks.view(-1).long()
        self.assertEqual(key.unique().numel(), flat_ids.numel())
        self.assertTrue(bool((ranks.view(-1).long() < counts.long()[flat_ids]).all()))

    def test_declines_what_it_cannot_route(self):
        router = _router().cuda()
        tokens = torch.randn(9, HEADS, HEAD_DIM, device="cuda")
        self.assertIsNone(router.route_ranked(tokens))  # fp32 tokens
        self.assertIsNone(router.cpu().route_ranked(tokens.cpu().bfloat16()))

    @unittest.skipUnless(torch.version.cuda, "requires the CUDA Base router")
    def test_base_span_ranks(self):
        """A sliced A16 span must rank each head independently from zero."""
        from sglang.kernels.ops.diffusion.routing.magi2_route_triton import (
            _head_expert_ranks,
        )

        # Distinct experts per head, with 65 rows spanning two rank CTAs.
        ids = torch.arange(HEADS * 8, device="cuda", dtype=torch.int32)
        span = ids.view(HEADS, 1, 8).repeat(1, 73, 1)[:, 5:70]
        ranks, counts = _head_expert_ranks(span, 256)
        for h in range(HEADS):
            expected, histogram = _ranks(span[h], 256)
            self.assertTrue(torch.equal(counts[h], histogram))
            self.assertTrue(torch.equal(ranks[h].sort(dim=0).values, expected))


@unittest.skipUnless(_ranked_supported(), "requires sm90 with Gluon or sm100")
class TestMagi2MoeRanked(unittest.TestCase):
    def _run(self, x, ids, w, w13, w2, shuffle=True):
        from sglang.kernels.ops.diffusion import magi2_moe_bf16_ranked

        ranks, counts = _ranks(ids, w13.shape[0], shuffle=shuffle)
        got = magi2_moe_bf16_ranked(
            x, ids.int(), ranks, counts, w, w13, w2, SWIGLU7_ALPHA, SWIGLU7_LIMIT
        )
        ref = moe_reference(x, ids, w, w13, w2)
        return ((got.float() - ref).norm() / ref.norm()).item()

    def test_matches_the_fp32_reference(self):
        # fp32 accumulate; only the bf16 h between the GEMMs and the output round.
        for tokens in (300, 1, 2000):
            with self.subTest(tokens=tokens):
                self.assertLess(self._run(*_problem(tokens)), 4e-3)

    def test_rank_order_within_an_expert_does_not_change_the_bits(self):
        from sglang.kernels.ops.diffusion import magi2_moe_bf16_ranked

        x, ids, w, w13, w2 = _problem(300)
        outs = []
        for shuffle in (False, True):
            ranks, counts = _ranks(ids, w13.shape[0], shuffle=shuffle)
            outs.append(
                magi2_moe_bf16_ranked(
                    x,
                    ids.int(),
                    ranks,
                    counts,
                    w,
                    w13,
                    w2,
                    SWIGLU7_ALPHA,
                    SWIGLU7_LIMIT,
                )
            )
        self.assertTrue(torch.equal(*outs))

    def test_past_the_align_limit(self):
        # 12 heads x 256 experts in one call; moe_align_block_size stops at 1023.
        self.assertLess(
            self._run(*_problem(600, n_exp=12 * 256, d=128, inter=128)), 4e-3
        )

    def test_head_dim_128(self):
        self.assertLess(self._run(*_problem(900, n_exp=64, d=128, inter=256)), 4e-3)


def _moe():
    moe = Magi2MultiHeadMoE(
        num_heads=HEADS,
        num_experts=EXPERTS,
        hidden_size=HEADS * HEAD_DIM,
        intermediate_size=INTER,
        top_k=TOP_K,
        route_scale=2.5,
    ).cuda()
    with torch.no_grad():
        moe.router.gate.normal_(std=0.05)
        moe.router.expert_bias.normal_(std=0.01)
        moe.experts.w13_weight.normal_(std=1 / 16)
        moe.experts.w2.normal_(std=1 / 20)
    moe = moe.to(torch.bfloat16)
    moe.router.float()  # the gate and bias stay fp32, as the loader keeps them
    return moe


def _request(quality):
    return SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))


@unittest.skipUnless(_ranked_supported(), "requires sm90 with Gluon or sm100")
class TestMagi2MoeQualityGate(unittest.TestCase):
    """The grouped GEMMs do not sum in the order of ``fused_experts``, so only a
    request that allows lossless may take them; anything else, including a call
    with no request in sight, keeps the unfused path."""

    def _path(self, moe, x, context):
        unfused = torch.zeros(x.shape[0] * HEADS, HEAD_DIM, device="cuda").bfloat16()
        with (
            mock.patch.object(moe.experts, "forward", return_value=unfused) as fwd,
            mock.patch.object(
                moe.experts, "forward_ranked", wraps=moe.experts.forward_ranked
            ) as ranked,
        ):
            if context is None:
                moe(x)
            else:
                with set_forward_context(0, None, forward_batch=_request(context)):
                    moe(x)
        return ("ranked" if ranked.called else None), (
            "unfused" if fwd.called else None
        )

    def test_paths_by_request(self):
        moe = _moe()
        x = torch.randn(64, HEADS * HEAD_DIM, device="cuda").bfloat16()
        with torch.no_grad():
            self.assertEqual(self._path(moe, x, None), (None, "unfused"))
            self.assertEqual(self._path(moe, x, "exact"), (None, "unfused"))
            self.assertEqual(self._path(moe, x, "lossless"), ("ranked", None))
            self.assertEqual(self._path(moe, x, "high"), ("ranked", None))

    def test_ranked_module_matches_the_reference(self):
        moe = _moe()
        x = torch.randn(517, HEADS * HEAD_DIM, device="cuda").bfloat16()
        with (
            torch.no_grad(),
            set_forward_context(0, None, forward_batch=_request("lossless")),
        ):
            got = moe(x)
            owned = x.view(-1, HEADS, HEAD_DIM)
            ids, w = moe.router(owned)
            ref = moe_reference(
                owned.reshape(-1, HEAD_DIM),
                ids,
                w,
                moe.experts.w13_weight,
                moe.experts.w2,
            ).view(-1, HEADS * HEAD_DIM)
        self.assertLess(((got.float() - ref).norm() / ref.norm()).item(), 4e-3)


if __name__ == "__main__":
    unittest.main()
