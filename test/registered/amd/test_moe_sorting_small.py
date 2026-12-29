"""Small-batch MoE sorting patch (sglang.kernels.ops.moe.moe_sorting_small) vs stock aiter sorting."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


def _scale_rows(scale):
    """[rows, groups] e8m0 bytes of a scale in aiter's swizzled MX GEMM tile layout."""
    from aiter.ops.shuffle import shuffle_scale

    rows, groups = scale.shape
    ids = torch.arange(-(-rows // 256) * 256 * groups, device=scale.device)
    swizzled = shuffle_scale(ids.to(torch.int32).view(-1, groups)).view(-1).long()
    address = torch.empty_like(ids)
    address[swizzled] = ids
    return scale.view(torch.uint8).view(-1)[address[: rows * groups]].view(rows, groups)


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestMoeSortingSmall(CustomTestCase):
    # Qwen3.5: 512 routed experts + fused shared expert, top-10 + shared slot
    E, TOPK, DIM = 513, 11, 4096

    @classmethod
    def setUpClass(cls):
        import aiter.fused_moe as fm

        from sglang.kernels.ops.moe import moe_sorting_small as S

        cls.S = S
        cls.fm = fm
        orig_sort = fm._moe_sorting_impl
        orig_quant = fm.fused_dynamic_mxfp8_quant_moe_sort
        if not S.apply_aiter_small_moe_sort_patch():
            raise unittest.SkipTest("the pinned aiter keeps its own MoE sort")
        if fm._moe_sorting_impl is orig_sort:
            # an earlier import already patched aiter; recover the originals
            orig_sort = fm._moe_sorting_impl.__wrapped__
            orig_quant = fm.fused_dynamic_mxfp8_quant_moe_sort.__wrapped__
        cls.orig_sort = staticmethod(orig_sort)
        cls.orig_quant = staticmethod(orig_quant)
        cls.dev = torch.device("cuda", 0)

    def _routing(self, m, seed, E=E, topk=TOPK):
        g = torch.Generator(device="cpu").manual_seed(seed)
        ids = torch.stack(
            [torch.randperm(E - 1, generator=g)[: topk - 1] for _ in range(m)]
        )
        ids = torch.cat([ids, torch.full((m, 1), E - 1)], 1)
        ids = ids.to(torch.int32).to(self.dev).contiguous()
        return ids, torch.rand(m, topk, generator=g).to(self.dev)

    def _sort(self, fn, ids, w, bs, E=E):
        return fn(ids, w, E, self.DIM, torch.bfloat16, bs, None, None, 0, True)

    def _emitted_quant(self, ids, w, x, bs, E):
        S = self.S
        tok = S._pending_quant_input.set(x)
        etok = S._emitted_quant.set(None)
        try:
            self._sort(self.fm._moe_sorting_impl, ids, w, bs, E)
            return S._emitted_quant.get()
        finally:
            S._emitted_quant.reset(etok)
            S._pending_quant_input.reset(tok)

    def _assert_same_sort(self, a, b, bs, msg):
        na, nb = int(a[3][0]), int(b[3][0])
        self.assertTrue(torch.equal(a[3].cpu(), b[3].cpu()), msg)
        self.assertTrue(
            torch.equal(a[2][: na // bs].cpu(), b[2][: nb // bs].cpu()), msg
        )
        ia, wa = a[0][:na].tolist(), a[1][:na].tolist()
        ib, wb = b[0][:nb].tolist(), b[1][:nb].tolist()
        # the order of pairs inside one expert block is not part of the contract
        for i in range(0, na, bs):
            self.assertEqual(
                sorted(zip(ia[i : i + bs], wa[i : i + bs])),
                sorted(zip(ib[i : i + bs], wb[i : i + bs])),
                f"{msg} block {i // bs}",
            )

    def test_sort_matches_aiter(self):
        # compact at E=513; distributed at MiniMax-M3's E=129 / top-4 + shared
        cases = [(513, 11, m) for m in (1, 2, 4, 5)] + [
            (129, 5, m) for m in (13, 25, 51)
        ]
        for bs in (32, 64):
            for E, topk, m in cases:
                ids, w = self._routing(m, m, E, topk)
                self._assert_same_sort(
                    self._sort(self.orig_sort, ids, w, bs, E),
                    self._sort(self.fm._moe_sorting_impl, ids, w, bs, E),
                    bs,
                    f"E={E} m={m} bs={bs}",
                )

    def test_fused_mxfp8_quant_matches_aiter(self):
        bs = 32
        # compact at E=513; distributed at MiniMax-M3's E=129 / top-4 + shared
        for E, topk, m in ((513, 11, 1), (513, 11, 5), (129, 5, 16), (129, 5, 51)):
            ids, w = self._routing(m, m, E, topk)
            x = torch.randn(m, self.DIM, dtype=torch.bfloat16, device=self.dev)
            sid, sw, _, nv, _ = self._sort(self.orig_sort, ids, w, bs, E)
            ref_q, _ = self.orig_quant(
                x,
                sorted_ids=sid,
                num_valid_ids=nv,
                token_num=m,
                topk=topk,
                block_size=bs,
                sorted_weights=sw,
                num_experts_upper_bound=E,
            )
            emitted = self._emitted_quant(ids, w, x, bs, E)
            self.assertIsNotNone(emitted, f"E={E} m={m}")
            self.assertTrue(
                torch.equal(ref_q.view(torch.uint8), emitted[0].view(torch.uint8)),
                f"E={E} m={m}",
            )

    def test_k3_sorted_emit_matches_aiter_quant_and_scales(self):
        """Kimi-K3.1 decode (E=896, top-16, > 64 pairs) takes the histogram-sort emit:
        its fp8 rows and the e8m0 scale of every real sorted row must be what aiter
        quantizes for that sort, read off a row-strided slice of the fused front."""
        E, topk, dim = 896, 16, 3584  # 3584 % 2048 != 0: 512-column quant chunks
        # [shared gate_up (TP8) | router logits | routed input] of the fused front GEMM
        front_width, routed_start = 1536 + E + dim, 1536 + E
        # 256 pairs on 64 experts: several ranks per expert and padded blocks
        bs, m, hot = 32, 16, 64
        g = torch.Generator(device="cpu").manual_seed(m * 1000 + hot)
        ids = torch.stack([torch.randperm(hot, generator=g)[:topk] for _ in range(m)])
        ids = (ids + E - hot).to(torch.int32).to(self.dev)
        w = torch.rand(m, topk, generator=g).to(self.dev)
        front = torch.randn(m, front_width, generator=g).to(self.dev, torch.bfloat16)
        x = front[:, routed_start:]
        self.assertTrue(self.S._small_sort_supported(ids, bs, None, None, E))
        emitted = self._emitted_quant(ids, w, x, bs, E)
        self.assertIsNotNone(emitted)
        # the quant CTAs ride the same sort CTA as this no-quant launch
        sort = self._sort(self.fm._moe_sorting_impl, ids, w, bs, E)
        self._assert_same_sort(self._sort(self.orig_sort, ids, w, bs, E), sort, bs, "")
        sid, sw, _, nv, _ = sort
        ref_q, ref_scale = self.orig_quant(
            x.contiguous(),
            sorted_ids=sid,
            num_valid_ids=nv,
            token_num=m,
            topk=topk,
            block_size=bs,
            sorted_weights=sw,
            num_experts_upper_bound=E,
        )
        self.assertTrue(
            torch.equal(ref_q.view(torch.uint8), emitted[0].view(torch.uint8))
        )
        # padding rows of a block hold no pair and are never read
        real = sid[: int(nv[0])]
        real = torch.nonzero((real & 0xFFFFFF) < m).flatten()
        self.assertEqual(real.numel(), m * topk)
        self.assertTrue(
            torch.equal(_scale_rows(ref_scale)[real], _scale_rows(emitted[1])[real])
        )

    def test_falls_back_to_aiter_from_1024_experts(self):
        # past 64 pairs the histogram sort serves E < 1024 (E_POW2 <= 1024)
        m = 6
        ids, _ = self._routing(m, m)
        self.assertFalse(self.S._small_sort_supported(ids, 32, None, None, 1024))


def _reference(ids, w, num_experts, block_size):
    m, topk = ids.shape
    flat = ids.flatten().tolist()
    sorted_ids, sorted_w, expert_ids = [], [], []
    for e in range(num_experts):
        pairs = [p for p, x in enumerate(flat) if x == e]
        if not pairs:
            continue
        n = -(-len(pairs) // block_size) * block_size
        sorted_ids += [((p % topk) << 24) | (p // topk) for p in pairs]
        sorted_ids += [(topk << 24) | m] * (n - len(pairs))
        sorted_w += [w.flatten()[p].item() for p in pairs] + [0.0] * (n - len(pairs))
        expert_ids += [e] * (n // block_size)
    return sorted_ids, sorted_w, expert_ids


@unittest.skipUnless(torch.cuda.is_available() and torch.version.hip, "ROCm only")
class TestMoeSortingSmallNoQuant(CustomTestCase):
    """No-quant path of _run_small_sort (incl. the histogram + bitonic kernel for
    32 < P <= 256) vs a torch reference of the aiter moe_sorting layout."""

    def _check(self, m, topk, num_experts, block_size, hot):
        from sglang.kernels.ops.moe.moe_sorting_small import _run_small_sort

        g = torch.Generator().manual_seed(m * 1000 + topk)
        ids = torch.stack(
            [torch.randperm(hot, generator=g)[:topk] for _ in range(m)]
        ).to(torch.int32)
        ids = (ids + num_experts - hot).cuda()  # hot = the top `hot` expert ids
        w = torch.rand(m, topk, generator=g).cuda()
        max_padded = m * topk + num_experts * block_size - topk
        sorted_ids = torch.full((max_padded,), -7, dtype=torch.int32, device="cuda")
        sorted_w = torch.full((max_padded,), -7.0, device="cuda")
        expert_ids = torch.full(
            (-(-max_padded // block_size),), -7, dtype=torch.int32, device="cuda"
        )
        num_valid = torch.full((2,), -7, dtype=torch.int32, device="cuda")
        moe_buf = torch.ones(m, 7168, dtype=torch.bfloat16, device="cuda")
        args = (sorted_ids, sorted_w, expert_ids, num_valid, moe_buf, block_size)
        _run_small_sort(ids, w, *args, None, num_experts)
        ref_ids, ref_w, ref_e = _reference(ids.cpu(), w.cpu(), num_experts, block_size)
        n = len(ref_ids)
        self.assertEqual(num_valid.tolist(), [n, m])
        self.assertEqual(sorted_ids[:n].tolist(), ref_ids)
        self.assertEqual(sorted_w[:n].tolist(), ref_w)
        self.assertEqual(expert_ids[: n // block_size].tolist(), ref_e)
        self.assertTrue(bool((moe_buf == 0).all()))

    def test_no_quant(self):
        for num_experts, topk, block_size in ((385, 7, 32), (257, 9, 32), (129, 8, 16)):
            for m in range(1, 256 // topk + 1):
                for hot in (num_experts, 12):  # uniform and skewed routing
                    with self.subTest(e=num_experts, topk=topk, m=m, hot=hot):
                        self._check(m, topk, num_experts, block_size, hot)


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestMoeSortQuant(CustomTestCase):
    """The one-launch sort (+ MXFP4 stage1 quant) must equal aiter's two-phase sort and
    fused_dynamic_mxfp4_quant_moe_sort byte for byte (MiniMax-M3.1 TP4: 128 experts, top-4)."""

    E, TOPK, DIM = 128, 4, 6144

    @classmethod
    def setUpClass(cls):
        import aiter.fused_moe as fm

        from sglang.kernels.ops.moe import moe_sorting_small as S

        if not S.apply_aiter_small_moe_sort_patch():
            raise unittest.SkipTest("the pinned aiter keeps its own MoE sort")
        if not hasattr(fm.fused_dynamic_mxfp4_quant_moe_sort, "__wrapped__"):
            raise unittest.SkipTest(
                "the pinned aiter has no MXFP4 stage1 quant to emit"
            )
        cls.S = S
        cls.fm = fm
        cls.orig_sort = staticmethod(fm._moe_sorting_impl.__wrapped__)
        cls.orig_fp4_quant = staticmethod(
            fm.fused_dynamic_mxfp4_quant_moe_sort.__wrapped__
        )
        cls.dev = torch.device("cuda", 0)

    def _routing(self, m, seed, padded=0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        ids = torch.stack(
            [torch.randperm(self.E, generator=g)[: self.TOPK] for _ in range(m)]
        )
        w = torch.rand(m, self.TOPK, generator=g) + 0.05
        # graph-padded rows past moe_num_token_non_padded: -1 ids, zero weights
        if padded:
            ids[m - padded :] = -1
            w[m - padded :] = 0.0
        return ids.to(torch.int32).to(self.dev), w.to(self.dev)

    def _aiter_sort(self, ids, w, bs):
        return self.orig_sort(
            ids,
            w,
            self.E,
            self.DIM,
            torch.bfloat16,
            bs,
            None,
            None,
            2,
            True,
            accumulate=False,
        )

    def test_sort_matches_aiter(self):
        from sglang.kernels.ops.moe.moe_sort_quant import moe_sort_quant

        empty = torch.empty((0, 0), dtype=torch.bfloat16, device=self.dev)
        for bs in (16, 32, 64):
            for m, padded in ((17, 0), (64, 0), (200, 0), (384, 0), (1000, 0),
                              (64, 9), (1000, 337)):  # fmt: skip
                ids, w = self._routing(m, m + bs, padded)
                ref = self._aiter_sort(ids, w, bs)
                out = moe_sort_quant(ids, w, self.E, bs, empty)
                nv = int(ref[3][0])
                msg = f"m={m} padded={padded} bs={bs}"
                self.assertTrue(torch.equal(ref[3], out[3]), msg)
                self.assertTrue(torch.equal(ref[0][:nv], out[0][:nv]), msg)
                self.assertTrue(torch.equal(ref[1][:nv], out[1][:nv]), msg)
                self.assertTrue(
                    torch.equal(ref[2][: nv // bs], out[2][: nv // bs]), msg
                )

    def test_fp4_quant_matches_aiter(self):
        from sglang.kernels.ops.moe.moe_sort_quant import moe_sort_quant

        empty = torch.empty((0, 0), dtype=torch.bfloat16, device=self.dev)
        for m, bs, padded in ((256, 32, 0), (384, 32, 0), (1000, 64, 0), (384, 32, 61)):
            ids, w = self._routing(m, m, padded)
            x = torch.randn(m, self.DIM, dtype=torch.bfloat16, device=self.dev)
            sid, sw, _, nv, _ = self._aiter_sort(ids, w, bs)
            ref_q, ref_s = self.orig_fp4_quant(
                x,
                sorted_ids=sid,
                num_valid_ids=nv,
                token_num=m,
                topk=self.TOPK,
                block_size=bs,
                sorted_weights=sw,
                num_experts_upper_bound=self.E,
            )
            out = moe_sort_quant(ids, w, self.E, bs, empty, x=x)
            msg = f"m={m} padded={padded} bs={bs}"
            # aiter skips the codes of padded tokens, which no sorted row reads
            live = m - padded
            self.assertTrue(
                torch.equal(
                    ref_q.view(torch.uint8)[:live], out[4].view(torch.uint8)[:live]
                ),
                msg,
            )
            # aiter leaves the scale rows of padding slots unwritten; compare the real ones
            n = int(nv[0])
            rows = torch.arange(n, device=self.dev)[(sid[:n] & 0xFFFFFF) < m][:, None]
            y = torch.arange(self.DIM // 32, device=self.dev)[None, :]
            addr = (
                (rows // 32) * (192 * 32)
                + (y // 8) * 256
                + (y % 4) * 64
                + (rows % 16) * 4
                + ((y % 8) // 4) * 2
                + (rows % 32) // 16
            )
            self.assertTrue(
                torch.equal(
                    ref_s.view(torch.uint8).flatten()[addr],
                    out[5].view(torch.uint8).flatten()[addr],
                ),
                msg,
            )

    def test_patched_sort_hands_its_quant_to_aiter(self):
        """The patched sort emits the stage1 quant, which the patched quant call returns."""
        m, bs = 384, 32
        ids, w = self._routing(m, 1)
        x = torch.randn(m, self.DIM, dtype=torch.bfloat16, device=self.dev)
        S = self.S
        tok = S._pending_fp4_input.set(x)
        etok = S._emitted_fp4_quant.set(None)
        try:
            sid, sw, _, nv, _ = self.fm._moe_sorting_impl(
                ids,
                w,
                self.E,
                self.DIM,
                torch.bfloat16,
                bs,
                None,
                None,
                2,
                True,
                accumulate=False,
            )
            emitted = S._emitted_fp4_quant.get()
            self.assertIsNotNone(emitted)
            q, scale = self.fm.fused_dynamic_mxfp4_quant_moe_sort(
                x,
                sorted_ids=sid,
                num_valid_ids=nv,
                token_num=m,
                topk=self.TOPK,
                block_size=bs,
                sorted_weights=sw,
                num_experts_upper_bound=self.E,
            )
            self.assertIs(q, emitted[0])
            self.assertIs(scale, emitted[1])
        finally:
            S._emitted_fp4_quant.reset(etok)
            S._pending_fp4_input.reset(tok)


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestMoeSortingEp(CustomTestCase):
    """EP (expert_mask) sort in one launch, plus the per-1x128 fp8 input quant it hands to aiter's 1-stage path
    (GLM-5 DEP8: 256 experts, 32 on this rank, top-8, hidden 6144)."""

    E, TOPK, DIM, LO = 256, 8, 6144, 64

    @classmethod
    def setUpClass(cls):
        import aiter.fused_moe as fm

        from sglang.kernels.ops.moe import moe_sorting_small as S

        cls.S, cls.fm = S, fm
        orig_sort, orig_get_quant = fm._moe_sorting_impl, fm.get_quant
        if not S.apply_aiter_small_moe_sort_patch():
            raise unittest.SkipTest("the pinned aiter keeps its own MoE sort")
        if fm._moe_sorting_impl is orig_sort:  # patched by an earlier import
            orig_sort = fm._moe_sorting_impl.__wrapped__
            orig_get_quant = fm.get_quant.__wrapped__
        cls.orig_sort = staticmethod(orig_sort)
        cls.orig_get_quant = staticmethod(orig_get_quant)
        cls.dev = torch.device("cuda", 0)
        cls.mask = torch.zeros(cls.E, dtype=torch.int32, device=cls.dev)
        cls.mask[cls.LO : cls.LO + 32] = 1

    def _routing(self, m, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        ids = torch.stack(
            [torch.randperm(self.E, generator=g)[: self.TOPK] for _ in range(m)]
        )
        wts = torch.rand(m, self.TOPK, generator=g)
        return ids.to(self.dev, torch.int32), wts.to(self.dev)

    def _segments(self, ret, bm):
        si, sw, se, nv = ret[:4]
        n = int(nv[0])
        e = se[: n // bm].repeat_interleave(bm)
        # rows of one expert may come in any order: compare each expert's (id, weight) multiset
        return (
            nv.tolist(),
            se[: n // bm].tolist(),
            {
                int(x): sorted(zip(si[:n][e == x].tolist(), sw[:n][e == x].tolist()))
                for x in torch.unique(e)
            },
        )

    def test_ep_sort_rechecks_a_reloaded_mask_at_the_same_address(self):
        from sglang.kernels.ops.moe.ep_moe_sort_gfx950 import _local_count

        mask = self.mask.clone()
        self.assertEqual(_local_count(mask), 32)
        reloaded = mask.detach()
        reloaded.fill_(1)
        self.assertEqual(_local_count(reloaded), self.E)

    def test_ep_sort_matches_aiter(self):
        for m in (1, 4, 33, 128, 256):
            for bm in (16, 32):
                ids, wts = self._routing(m, m + bm)
                args = (
                    ids,
                    wts,
                    self.E,
                    self.DIM,
                    torch.bfloat16,
                    bm,
                    self.mask,
                    None,
                    2,
                    True,
                )
                ref = self.orig_sort(*args)
                got = self.fm._moe_sorting_impl(*args)
                self.assertEqual(
                    self._segments(got, bm), self._segments(ref, bm), f"m={m} bm={bm}"
                )
                self.assertEqual(got[4].abs().max().item(), 0.0)

    def test_ep_sort_drops_dp_pad_rows(self):
        """dp-attention MAX_LEN padding: the sort drops pad rows' pairs itself, like aiter's sort on ids masked by
        mask_dp_pad_moe_topk_ids (pad rows routed to an expert of another EP rank)."""
        from sglang.kernels.ops.moe.ep_moe_sort_gfx950 import ep_moe_sort

        for max_len, real in (
            (4, (4, 0, 1, 0, 0, 0, 0, 2)),
            (16, (16, 3, 0, 0, 7, 0, 0, 0)),
        ):
            m = 8 * max_len
            ids, wts = self._routing(m, max_len)
            counts = torch.tensor(real, dtype=torch.int32, device=self.dev)
            pad = torch.tensor(
                [r % max_len >= real[r // max_len] for r in range(m)], device=self.dev
            )
            masked = torch.where(
                pad[:, None], torch.zeros_like(ids), ids
            )  # expert 0: not local here
            ref = self.orig_sort(
                masked,
                wts,
                self.E,
                self.DIM,
                torch.bfloat16,
                32,
                self.mask,
                None,
                2,
                True,
            )
            mp = ids.numel() + self.E * 32 - self.TOPK
            got = (
                torch.empty(mp, dtype=torch.int32, device=self.dev),
                torch.empty(mp, device=self.dev),
                torch.empty((mp + 31) // 32, dtype=torch.int32, device=self.dev),
                torch.empty(2, dtype=torch.int32, device=self.dev),
                torch.ones(m, self.DIM, dtype=torch.bfloat16, device=self.dev),
            )
            ep_moe_sort(ids, wts, self.mask, 32, *got, dp_pad=(counts, max_len))
            self.assertEqual(
                self._segments(got, 32), self._segments(ref, 32), f"max_len={max_len}"
            )
            self.assertEqual(got[4].abs().max().item(), 0.0)

    def test_ep_sort_hands_fp8_quant_to_aiter(self):
        from aiter import QuantType, dtypes

        m = 128
        ids, wts = self._routing(m, 7)
        x = torch.randn(m, self.DIM, device=self.dev).bfloat16()
        x[5] = 0
        ref_q, ref_s = self.orig_get_quant(QuantType.per_1x128)(
            x, scale=None, quant_dtype=dtypes.fp8, transpose_scale=True, num_rows=None
        )
        tok_in = self.S._pending_fp8_input.set(x)
        tok_out = self.S._emitted_fp8_quant.set(None)
        try:
            self.fm._moe_sorting_impl(
                ids, wts, self.E, self.DIM, torch.bfloat16, 32, self.mask, None, 2, True
            )
            self.assertIsNotNone(self.S._emitted_fp8_quant.get())
            q, s = self.fm.get_quant(QuantType.per_1x128)(
                x,
                scale=None,
                quant_dtype=dtypes.fp8,
                transpose_scale=True,
                num_rows=None,
            )
            self.assertIsNone(self.S._emitted_fp8_quant.get())  # consumed once
        finally:
            self.S._emitted_fp8_quant.reset(tok_out)
            self.S._pending_fp8_input.reset(tok_in)
        self.assertTrue(torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8)))
        self.assertTrue(torch.equal(s.flatten(), ref_s.flatten()))


if __name__ == "__main__":
    unittest.main()
