"""NVFP4 verify index scorer on gfx950: with the scale tile loaded once and with the Gluon
warp-per-block scorer, scores and selected top-k blocks are compared bitwise against the
previous kernel on the shapes below (plus init/local blocks, two query heads per index head, fp16
and block-boundary lengths, and repeated replays); the Gluon request-count bound (64) is checked
at 64/65/128."""

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")

PAGE = 128
# per page: 64 B payload x 128 rows, then 8 B scales x 128 rows
ROW_BYTES = PAGE * 64 + PAGE * 8
NUM_DRAFT = 8
TOPK = 16
INIT_BLOCKS = 0
LOCAL_BLOCKS = 1
SM_SCALE = 128**-0.5
CTX_LEN = 1048576  # max context the served graphs are captured for


def _make_inputs(
    prefix_lens, seed, device="cuda", ctx_len=CTX_LEN, dtype=torch.bfloat16, heads=1
):
    gen = torch.Generator().manual_seed(seed)
    num_reqs = len(prefix_lens)
    need = [-(-(p + NUM_DRAFT) // PAGE) for p in prefix_lens]
    num_pages = sum(need) + 64
    slab = torch.randint(
        0, 256, (num_pages, ROW_BYTES), generator=gen, dtype=torch.uint8
    )
    # E4M3 block scales (one per 16 dims) of roughly 2^-2.5 .. 2^0.5
    sc = torch.exp2(torch.rand((num_pages, PAGE * 8), generator=gen) * 3 - 2.5)
    slab[:, PAGE * 64 :] = sc.to(torch.float8_e4m3fn).view(torch.uint8)
    perm = torch.randperm(num_pages, generator=gen)
    r2t = torch.zeros((num_reqs + 1, ctx_len + 1024), dtype=torch.int32)
    used = 0
    for i, n in enumerate(need):
        pages = perm[used : used + n]
        used += n
        slots = (pages[:, None] * PAGE + torch.arange(PAGE)[None, :]).reshape(-1)
        r2t[i + 1, : n * PAGE] = slots.to(torch.int32)
    seq_lens = (
        torch.tensor(prefix_lens, dtype=torch.int32)[:, None]
        + torch.arange(1, NUM_DRAFT + 1, dtype=torch.int32)[None, :]
    ).reshape(-1)
    slot_ids = torch.arange(1, num_reqs + 1, dtype=torch.int64).repeat_interleave(
        NUM_DRAFT
    )
    q = torch.randn((num_reqs * NUM_DRAFT, heads, 128), generator=gen).to(dtype)
    return [t.to(device) for t in (slab, q, r2t, seq_lens, slot_ids)]


def _cache_of(slab):
    from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache

    n = slab.shape[0]
    return Nvfp4Cache(
        payload=slab[:, : PAGE * 64].view(n, PAGE, 64),
        scales=slab[:, PAGE * 64 :].view(n, PAGE, 8),
    )


# Served contexts per rank (one index head per rank at TP4, 8 draft rows per request).
SCORE_CASES = [
    ("1req_32k", [32000]),
    ("1req_138k", [137856]),
    ("1req_365k", [364544]),
    ("2req_36k_131k", [36000, 131000]),
    ("2req_180k_310k", [180000, 310000]),
]
TOPK_CASES = [
    ("3req_200k", [150000, 200000, 250000]),
    ("4req_98k", [60000, 90000, 110000, 132000]),
    ("5req_60k", [30000, 45000, 60000, 80000, 85000]),
    ("8req_40k", [20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000]),
]


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
class TestVerifyScoreNvfp4Gfx950(CustomTestCase):
    def _score(
        self,
        inputs,
        scale_once,
        gfx950,
        ctx_len=CTX_LEN,
        init_blocks=INIT_BLOCKS,
        local_blocks=LOCAL_BLOCKS,
    ):
        from sglang.kernels.ops.attention.minimax_sparse.decode import (
            verify_topk_idx as vt,
        )

        slab, q, r2t, seq_lens, slot_ids = inputs
        score = torch.full(
            (1, q.shape[0], -(-ctx_len // PAGE)),
            -7.0,
            dtype=torch.float32,
            device="cuda",
        )
        with envs.SGLANG_VERIFY_SCORE_SCALE_ONCE.override(scale_once):
            vt._verify_score_nvfp4(
                q=q,
                k_cache=_cache_of(slab),
                req_to_token=r2t,
                score=score,
                seq_lens=seq_lens,
                slot_ids=slot_ids,
                num_draft=NUM_DRAFT,
                block_size=PAGE,
                topk=TOPK,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                sm_scale=SM_SCALE,
                skip_trivial_topk_score=True,
                use_gfx950=gfx950,
            )
        torch.cuda.synchronize()
        return score

    def _ids(self, inputs, scale_once, gfx950, ctx_len=CTX_LEN):
        from sglang.kernels.ops.attention.minimax_sparse.decode import (
            verify_topk_idx as vt,
        )

        slab, q, r2t, seq_lens, slot_ids = inputs
        with (
            envs.SGLANG_VERIFY_SCORE_SCALE_ONCE.override(scale_once),
            envs.SGLANG_VERIFY_SCORE_GLUON.override(gfx950),
        ):
            ids = vt.verify_topk_idx(
                q=q,
                k_cache=_cache_of(slab),
                req_to_token=r2t,
                seq_lens=seq_lens,
                max_seqlen=ctx_len,
                slot_ids=slot_ids,
                num_draft=NUM_DRAFT,
                block_size=PAGE,
                topk=TOPK,
                init_blocks=INIT_BLOCKS,
                local_blocks=LOCAL_BLOCKS,
                sm_scale=SM_SCALE,
                q_scale=None,
                k_scale=None,
                page_size=PAGE,
            )
        torch.cuda.synchronize()
        return ids

    def test_scores_match_previous_scorer_bitwise(self):
        for name, ctx in SCORE_CASES:
            with self.subTest(case=name):
                inputs = _make_inputs(ctx, seed=len(ctx) + ctx[0])
                # previous kernel: per-column scale gather, Triton scorer
                ref = self._score(inputs, scale_once=False, gfx950=False)
                once = self._score(inputs, scale_once=True, gfx950=False)
                gluon = self._score(inputs, scale_once=True, gfx950=True)
                self.assertTrue((ref != -7.0).any(), "scorer wrote nothing")
                self.assertTrue(torch.isfinite(ref[ref != -7.0]).all())
                torch.testing.assert_close(once, ref, rtol=0, atol=0)
                torch.testing.assert_close(gluon, ref, rtol=0, atol=0)

    def test_scores_match_previous_scorer_other_settings(self):
        # init blocks > 0, local blocks > 1, two query heads per index head, fp16 queries and
        # prefix lengths whose last draft row ends exactly on / just past a block boundary.
        cases = [
            ("init2_local1", dict(init_blocks=2), {}, [131000]),
            ("init0_local4", dict(local_blocks=4), {}, [131000]),
            (
                "init2_local4_2req",
                dict(init_blocks=2, local_blocks=4),
                {},
                [36000, 99000],
            ),
            ("gqa2", {}, dict(heads=2), [64000]),
            ("fp16", {}, dict(dtype=torch.float16), [64000]),
            ("block_edge", {}, {}, [32768 - NUM_DRAFT, 32768 - NUM_DRAFT + 1]),
        ]
        for name, kw, make_kw, ctx in cases:
            with self.subTest(case=name):
                inputs = _make_inputs(ctx, seed=3 + ctx[0], **make_kw)
                ref = self._score(inputs, scale_once=False, gfx950=False, **kw)
                gluon = self._score(inputs, scale_once=True, gfx950=True, **kw)
                self.assertTrue((ref != -7.0).any(), "scorer wrote nothing")
                torch.testing.assert_close(gluon, ref, rtol=0, atol=0)

    def test_repeated_replays_bitwise(self):
        # The pipelined block prefetch must give the same scores on every launch.
        ctx = SCORE_CASES[3][1]
        inputs = _make_inputs(ctx, seed=5)
        ref = self._score(inputs, scale_once=False, gfx950=False)
        for i in range(200):
            new = self._score(inputs, scale_once=True, gfx950=True)
            self.assertTrue(torch.equal(new, ref), f"replay {i} differs")

    def test_negative_control_perturbed_scale_differs(self):
        # The comparison above must be able to fail: doubling every block scale changes scores.
        ctx = SCORE_CASES[0][1]
        inputs = _make_inputs(ctx, seed=11)
        ref = self._score(inputs, scale_once=True, gfx950=True)
        slab = inputs[0].clone()
        sc = slab[:, PAGE * 64 :].view(torch.float8_e4m3fn).to(torch.float32) * 2.0
        slab[:, PAGE * 64 :] = sc.to(torch.float8_e4m3fn).view(torch.uint8)
        perturbed = self._score(
            (slab,) + tuple(inputs[1:]), scale_once=True, gfx950=True
        )
        self.assertFalse(torch.equal(ref, perturbed))

    def test_selected_blocks_match_previous_scorer(self):
        # Selected block ids with the new scorers match the previous kernels.
        for name, ctx in SCORE_CASES[:1] + SCORE_CASES[3:4] + TOPK_CASES:
            with self.subTest(case=name):
                inputs = _make_inputs(ctx, seed=7 + len(ctx))
                ref = self._ids(inputs, scale_once=False, gfx950=False)
                new = self._ids(inputs, scale_once=True, gfx950=True)
                self.assertEqual(ref.shape, new.shape)
                self.assertTrue(
                    torch.equal(ref.sort(dim=-1).values, new.sort(dim=-1).values),
                    f"selected block ids differ for {name}",
                )

    def test_gluon_request_bound(self):
        # The Gluon scorer lays requests out over 64 lanes (R_P2 <= 64 * W): 64 requests
        # take it, 65 and 128 fall back to the Triton scorer; all match the previous kernel.
        from sglang.kernels.ops.attention.minimax_sparse.decode import (
            verify_topk_idx as vt,
        )

        ctx_len = 8192
        for n, expect_gluon in ((64, True), (65, False), (128, False)):
            with self.subTest(num_reqs=n):
                inputs = _make_inputs(
                    [3000 + 16 * i for i in range(n)], seed=n, ctx_len=ctx_len
                )
                _, q, _, _, _ = inputs
                self.assertEqual(
                    vt._can_score_nvfp4_gfx950(
                        q, _cache_of(inputs[0]), NUM_DRAFT, LOCAL_BLOCKS, PAGE
                    ),
                    expect_gluon,
                )
                ref = self._score(inputs, False, False, ctx_len)
                new = self._score(inputs, True, True, ctx_len)
                self.assertTrue((ref != -7.0).any())
                torch.testing.assert_close(new, ref, rtol=0, atol=0)

    def test_switch_validation(self):
        with self.assertRaises(ValueError):
            envs.SGLANG_VERIFY_SCORE_GLUON.parse("garbage")


if __name__ == "__main__":
    unittest.main()
