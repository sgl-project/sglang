"""Numerical checks for all four gfx950 fused DSA indexer kernels and an
end-to-end M=64 check against the unfused reference."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci

HEAD_DIM = 128
N_HEADS = 32
PAGE_SIZE = 64
TOPK = 2048
Q_LORA_RANK = 2048
HIDDEN_SIZE = 6144
KW_ROWS = HEAD_DIM + N_HEADS  # [wk ; weights_proj] merged output width
ROPE_DIM = 64
CACHE_TOK_STRIDE = 132
FP8 = torch.float8_e4m3fn


def _skip_reason():
    if not torch.cuda.is_available():
        return "no GPU"
    arch = str(torch.cuda.get_device_properties(0).gcnArchName).split(":")[0]
    if arch != "gfx950":
        return f"kernels are gfx950-only, got {arch}"
    try:
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader
    except ImportError as exc:  # pragma: no cover - build-environment dependent
        return f"extension package unavailable: {exc}"
    if loader.modules_or_none() is None:
        return "gfx950 fused indexer modules failed to build"
    return None


SKIP = _skip_reason()


def _rope_interleaved(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    lo = x[..., :ROPE_DIM].reshape(*x.shape[:-1], ROPE_DIM // 2, 2)
    even, odd = lo[..., 0], lo[..., 1]
    out_even = even * cos - odd * sin
    out_odd = even * sin + odd * cos
    rotated = (
        torch.stack((out_even, out_odd), dim=-1)
        .reshape(*x.shape[:-1], ROPE_DIM)
        .to(torch.bfloat16)
        .float()
    )
    return torch.cat((rotated, x[..., ROPE_DIM:]), dim=-1)


def _hadamard128(x: torch.Tensor) -> torch.Tensor:
    y = x
    for s in range(7):
        d = 1 << s
        y = y.reshape(*x.shape[:-1], -1, 2, d)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
    return y * (HEAD_DIM**-0.5)


def _preshuffle_offsets(block_offsets: torch.Tensor) -> torch.Tensor:
    token_tile = block_offsets // 16
    token_in_tile = block_offsets % 16
    dims = torch.arange(HEAD_DIM, device=block_offsets.device)
    col_tile = dims // 16
    col_in_tile = dims % 16
    return (
        token_tile[:, None] * (16 * HEAD_DIM)
        + col_tile[None, :] * (16 * 16)
        + token_in_tile[:, None] * 16
        + col_in_tile[None, :]
    )


def _ref_qk_rope_hadamard_quant_and_cache(
    q_proj: torch.Tensor,
    weights: torch.Tensor,
    k: torch.Tensor,
    kv_cache_init: torch.Tensor,
    slot_mapping: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    positions: torch.Tensor,
    cos2d: torch.Tensor,
    sin2d: torch.Tensor,
    eps: float,
    weights_scale: float,
):
    fp8_max = float(torch.finfo(FP8).max)
    pos = positions.clamp(0, cos2d.shape[0] - 1)
    cos = cos2d[pos].float()
    sin = sin2d[pos].float()

    q = _rope_interleaved(q_proj.float(), cos[:, None, :], sin[:, None, :])
    q = _hadamard128(q).to(torch.bfloat16).float()
    q_amax = q.abs().amax(dim=-1, keepdim=True)
    q_scale = torch.exp2(torch.ceil(torch.log2(q_amax.clamp(min=1e-10) / fp8_max)))
    q_fp8 = (q / q_scale).to(FP8)

    head_scale = N_HEADS**-0.5
    w_head = (weights.float() * head_scale).to(torch.bfloat16).float()
    softmax_scale = weights_scale / head_scale
    head_gate = w_head * q_scale.squeeze(-1) * softmax_scale

    kf = k.float()
    mean = kf.mean(dim=-1, keepdim=True)
    centered = kf - mean
    inv_std = torch.rsqrt(centered.pow(2).mean(dim=-1, keepdim=True) + eps)
    kn = (centered * inv_std * norm_w + norm_b).to(torch.bfloat16).float()
    kn = _rope_interleaved(kn, cos, sin)
    kn = _hadamard128(kn).to(torch.bfloat16).float()
    k_amax = kn.abs().amax(dim=-1, keepdim=True)
    k_scale = torch.exp2(torch.ceil(torch.log2(k_amax.clamp(min=1e-4) / fp8_max)))
    k_fp8 = (kn / k_scale).to(FP8)

    kv_ref = kv_cache_init.clone()
    kv_u8 = kv_ref.view(-1, PAGE_SIZE * CACHE_TOK_STRIDE).view(torch.uint8)
    valid = slot_mapping >= 0
    slots = slot_mapping[valid]
    page_idx = slots // PAGE_SIZE
    block_off = slots % PAGE_SIZE
    dst_off = _preshuffle_offsets(block_off)
    kv_u8[page_idx[:, None], dst_off] = k_fp8[valid].view(torch.uint8)
    scales = kv_u8[:, PAGE_SIZE * HEAD_DIM :].view(torch.float32)
    scales[page_idx, block_off] = k_scale[valid].squeeze(-1)
    return q_fp8, head_gate, kv_ref, k_fp8, k_scale.squeeze(-1)


def _unpack_preshuffled_kv(kv_cache: torch.Tensor):
    kv_u8 = kv_cache.view(-1, PAGE_SIZE * CACHE_TOK_STRIDE).view(torch.uint8)
    offs = _preshuffle_offsets(torch.arange(PAGE_SIZE, device=kv_cache.device))
    k_all = kv_u8[:, offs].view(FP8).float()  # [num_pages, PAGE_SIZE, HEAD_DIM]
    scales = kv_u8[:, PAGE_SIZE * HEAD_DIM :].view(torch.float32)
    return k_all, scales


def _snr_db(ref: torch.Tensor, got: torch.Tensor) -> float:
    ref = ref.float()
    err = got.float() - ref
    power = ref.pow(2).mean()
    noise = err.pow(2).mean()
    if noise == 0:
        return float("inf")
    return float(10 * torch.log10(power / noise))


# Lives under the amd vendor tree rather than test/registered/kernel/ so it can
# name a gfx950 suite: the taxonomy check requires a *-kernel-* suite for the
# kernel kind, and every AMD one of those dispatches to
# linux-{mi300,mi325}-1gpu-sglang -- gfx942, where _skip_reason() below would
# skip the whole class. stage-b runs on linux-mi35x-gpu-1, which is the hardware
# these kernels are written for.
register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipIf(SKIP is not None, SKIP or "")
class TestGfx950FusedIndexerKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader

        cls.loader = loader
        cls.gemv, cls.qk, cls.logits_mod, cls.topk_mod = loader.modules()
        cls.dev = torch.device("cuda", 0)
        torch.manual_seed(0)

    # -- node 1 --------------------------------------------------------------
    def test_dual_gemv_matches_torch_mm(self):
        """One launch, two independent projections; torch.mm on the same operands is
        the reference."""
        for rows in (1, 2, 3, 4, 5, 8, 9, 16, 17, 24, 33, 48, 64):
            with self.subTest(rows=rows):
                q_lora = torch.randn(
                    rows, Q_LORA_RANK, dtype=torch.bfloat16, device=self.dev
                )
                w_q_b = torch.randn(
                    N_HEADS * HEAD_DIM,
                    Q_LORA_RANK,
                    dtype=torch.bfloat16,
                    device=self.dev,
                )
                x = torch.randn(
                    rows, HIDDEN_SIZE, dtype=torch.bfloat16, device=self.dev
                )
                w_kw = torch.randn(
                    KW_ROWS, HIDDEN_SIZE, dtype=torch.bfloat16, device=self.dev
                )
                q_proj = torch.empty(
                    rows, N_HEADS * HEAD_DIM, dtype=torch.bfloat16, device=self.dev
                )
                kw = torch.empty(rows, KW_ROWS, dtype=torch.bfloat16, device=self.dev)

                self.gemv.dual_gemv_bf16(q_lora, w_q_b, q_proj, x, w_kw, kw)
                torch.cuda.synchronize()

                self.assertGreater(
                    _snr_db(q_lora.float() @ w_q_b.float().t(), q_proj), 35.0
                )
                self.assertGreater(_snr_db(x.float() @ w_kw.float().t(), kw), 35.0)

    def test_dual_gemv_rejects_rows_over_max(self):
        """dual_gemv_bf16 supports up to kMaxRows=64 and must reject 65 rows."""
        rows = 65
        q_lora = torch.randn(rows, Q_LORA_RANK, dtype=torch.bfloat16, device=self.dev)
        w_q_b = torch.randn(
            N_HEADS * HEAD_DIM, Q_LORA_RANK, dtype=torch.bfloat16, device=self.dev
        )
        x = torch.randn(rows, HIDDEN_SIZE, dtype=torch.bfloat16, device=self.dev)
        w_kw = torch.randn(KW_ROWS, HIDDEN_SIZE, dtype=torch.bfloat16, device=self.dev)
        q_proj = torch.empty(
            rows, N_HEADS * HEAD_DIM, dtype=torch.bfloat16, device=self.dev
        )
        kw = torch.empty(rows, KW_ROWS, dtype=torch.bfloat16, device=self.dev)
        with self.assertRaisesRegex(
            RuntimeError, r"dual_gemv supports M in \[1,\s*64\],\s*got\s*65"
        ):
            self.gemv.dual_gemv_bf16(q_lora, w_q_b, q_proj, x, w_kw, kw)

    # -- node 4 --------------------------------------------------------------
    def _fused_logits(
        self, rows: int, ctx: int, pt_width: int = 0, launch: tuple | None = None
    ):
        """Logits and the paired histogram from node 3, for the node-4 tests.  The cache
        content is synthetic; only node 4's selection is asserted, which is sound
        because both sides of that comparison read the same logits."""
        pages_per_row = ctx // PAGE_SIZE
        total_pages = rows * pages_per_row
        q_fp8 = torch.randn(
            rows, N_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=self.dev
        ).to(FP8)
        kv = torch.randn(
            total_pages, PAGE_SIZE * 132, dtype=torch.bfloat16, device=self.dev
        ).to(FP8)
        gate = torch.rand(rows, N_HEADS, dtype=torch.float32, device=self.dev)
        seqlens = torch.full((rows,), ctx, dtype=torch.int32, device=self.dev)
        page_table_64 = (
            torch.arange(total_pages, dtype=torch.int32, device=self.dev)
            .reshape(rows, pages_per_row)
            .contiguous()
        )
        if pt_width > pages_per_row:
            # As in a captured graph: the table is as wide as the graph, the row
            # is as long as seqlens says.  Columns past the row are never read.
            wide = torch.zeros(rows, pt_width, dtype=torch.int32, device=self.dev)
            wide[:, :pages_per_row] = page_table_64
            page_table_64 = wide.contiguous()
        logits = torch.zeros(rows, ctx, dtype=torch.float32, device=self.dev)
        ghist = torch.zeros(
            rows, self.topk_mod.hist_stride(), dtype=torch.int32, device=self.dev
        )
        self.logits_mod.logits_hist(
            q_fp8,
            kv,
            gate,
            seqlens,
            page_table_64,
            logits,
            ghist,
            *(launch or self.loader.logits_launch(rows, page_table_64.shape[1], 1)),
        )
        torch.cuda.synchronize()
        return logits, ghist, (q_fp8, kv, gate, seqlens, page_table_64, ctx)

    # -- node 3, sibling-group kernel ----------------------------------------
    def _verify_rows(self, ctxs, pt_width, share=True):
        """MTP verify rows: LOGITS_GROUP_ROWS rows per request, consecutive, with
        lengths ctx-5..ctx and (when ``share``) one page table per request, as
        _gfx950_fused_decode broadcasts it."""
        g = self.loader.LOGITS_GROUP_ROWS
        rows = g * len(ctxs)
        gen = torch.Generator(device=self.dev).manual_seed(1234 + rows)
        max_pages = max(-(-c // PAGE_SIZE) for c in ctxs)
        total_pages = max_pages * rows
        kv = torch.randn(
            total_pages, PAGE_SIZE * 132, generator=gen, device=self.dev
        ).to(FP8)
        perm = torch.randperm(total_pages, generator=gen, device=self.dev).int()
        page_table_64 = torch.zeros(rows, pt_width, dtype=torch.int32, device=self.dev)
        seqlens = torch.empty(rows, dtype=torch.int32, device=self.dev)
        for i, c in enumerate(ctxs):
            n = -(-c // PAGE_SIZE)
            for j in range(g):
                r = i * g + j
                src = i * max_pages if share else r * max_pages
                page_table_64[r, :n] = perm[src : src + n]
                seqlens[r] = c - (g - 1) + j
        q_fp8 = torch.randn(rows, N_HEADS, HEAD_DIM, generator=gen, device=self.dev).to(
            FP8
        )
        gate = torch.rand(rows, N_HEADS, generator=gen, device=self.dev)
        return q_fp8, kv, gate, seqlens, page_table_64

    def _logits(self, inputs, cols, variant, blocks_per_row):
        q_fp8, kv, gate, seqlens, page_table_64 = inputs
        rows = q_fp8.shape[0]
        logits = torch.zeros(rows, cols, dtype=torch.float32, device=self.dev)
        ghist = torch.zeros(
            rows, self.topk_mod.hist_stride(), dtype=torch.int32, device=self.dev
        )
        self.logits_mod.logits_hist(
            q_fp8,
            kv,
            gate,
            seqlens,
            page_table_64,
            logits,
            ghist,
            blocks_per_row,
            variant,
        )
        torch.cuda.synchronize()
        return logits, ghist

    def _select(self, logits, ghist, seqlens, page_table_64):
        rows, cols = logits.shape
        cap = max(TOPK, cols)
        out = torch.empty(rows, TOPK, dtype=torch.int32, device=self.dev)
        self.topk_mod.topk_transform(
            logits,
            seqlens,
            page_table_64,
            out,
            ghist,
            torch.zeros(rows, 32, dtype=torch.int32, device=self.dev),
            torch.empty(rows, cap, dtype=torch.int32, device=self.dev),
            torch.empty(rows, cap, dtype=torch.float32, device=self.dev),
            self.loader.TOPK_G,
            PAGE_SIZE,
        )
        torch.cuda.synchronize()
        return [set(r) - {-1} for r in out.tolist()]

    def _assert_variants_agree(self, ctxs, pt_width, share=True):
        """All three logits kernels: bit-identical logits on every row's valid
        columns, and the same node-4 selection from each one's histogram (which
        may differ below the bins node 4 reads, see the gated flush)."""
        inputs = self._verify_rows(ctxs, pt_width, share=share)
        seqlens, page_table_64 = inputs[3], inputs[4]
        rows = seqlens.shape[0]
        cols = pt_width * PAGE_SIZE
        _, variant = self.loader.logits_launch(
            rows, pt_width, self.loader.LOGITS_GROUP_ROWS
        )
        self.assertEqual(variant, 2, "expected the sibling-group kernel")
        short_bpr = max(
            self.loader.LOGITS_SHORT_BLOCKS_PER_ROW,
            -(-pt_width // (8 * 64 * 8)) * 8,
        )
        runs = {
            "m": self._logits(inputs, cols, 0, self.loader.LOGITS_BLOCKS_PER_ROW),
            "s": self._logits(inputs, cols, 1, short_bpr),
            "grp": self._logits(inputs, cols, 2, 0),
        }
        # topk_transform zeroes the histogram it reads, so select once per run.
        ref_l = runs["m"][0]
        selections = {
            name: self._select(lg, hg, seqlens, page_table_64)
            for name, (lg, hg) in runs.items()
        }
        for name, (lg, _) in runs.items():
            for r in range(rows):
                n = int(seqlens[r])
                self.assertTrue(
                    torch.equal(lg[r, :n], ref_l[r, :n]),
                    f"{name} row {r}: logits differ from logits_hist_m",
                )
            self.assertEqual(selections[name], selections["m"], name)

    def test_group_logits_match_per_row(self):
        g = self.loader.LOGITS_GROUP_ROWS
        n_req = -(-self.loader.LOGITS_GROUP_MIN_ROWS // g)
        for ctxs in (
            [65536] * n_req,
            [131072 - 4096 * i for i in range(n_req)],
            [4096, 200000] + [70000] * (n_req - 2),
            [300000] * (48 // g),
            # One request's siblings straddle 2048 (lengths 2045..2050), so a group
            # mixes binned and unbinned rows; another group sits wholly at <= 2048.
            [2050, 2000] + [65536] * (n_req - 2),
        ):
            with self.subTest(ctxs=ctxs):
                self._assert_variants_agree(ctxs, pt_width=8192)

    def test_group_logits_unshared_tables_stay_exact(self):
        """Rows grouped by position whose page tables differ take the kernel's
        general path; the result must still match the per-row kernel."""
        n_req = -(-self.loader.LOGITS_GROUP_MIN_ROWS // self.loader.LOGITS_GROUP_ROWS)
        self._assert_variants_agree([32768] * n_req, pt_width=1024, share=False)

    def test_logits_launch_selection(self):
        launch = self.loader.logits_launch
        L = self.loader
        g, lo = L.LOGITS_GROUP_ROWS, L.LOGITS_GROUP_MIN_ROWS
        self.assertEqual(launch(48, 16386, g), (0, 2))
        self.assertEqual(launch(60, 16386, g), (0, 2))
        self.assertEqual(launch(64, 16386, g), (L.LOGITS_BLOCKS_PER_ROW, 0))
        self.assertEqual(launch(64, 16386, 4), (L.LOGITS_BLOCKS_PER_ROW, 0))
        self.assertEqual(launch(lo, 16386, g), (0, 2))
        self.assertEqual(launch(48, 16386, 1), (L.LOGITS_BLOCKS_PER_ROW, 0))
        self.assertEqual(launch(48, 16386, 4), (L.LOGITS_BLOCKS_PER_ROW, 0))
        self.assertNotEqual(launch(lo - g, 16386, g)[1], 2)
        self.assertEqual(launch(L.LOGITS_SHORT_MAX_ROWS + g, 16386, 1)[1], 0)
        for rows, pages in ((8, 16386), (12, 128), (12, 40000)):
            b, variant = launch(rows, pages, 1)
            self.assertEqual(variant, 1)
            self.assertEqual(b % 8, 0)
            self.assertLessEqual(-(-pages // (b * 8)), 64)

    def _assert_matches_standard_path(self, rows, ctx, pt_width=0, launch=None):
        """Node 4 against the path it replaces, on identical logits.

        The reference is sglang's own v2 paged transform -- the one
        ``_topk_transform_v2_paged`` routes to -- rather than
        ``aiter.dsa_topk_transform``: both emit physical page_size=1 slots from
        the same compact table, but aiter only grew that op recently, so a
        container with an older aiter skipped this check instead of running it.
        Compared as sets: neither side fixes the order.
        """
        from sglang.kernels.ops.attention.dsv4.topk import (
            plan_topk_v2,
            topk_transform_paged_v2,
        )

        logits, ghist, (_, _, _, seqlens, page_table_64, _) = self._fused_logits(
            rows, ctx, pt_width=pt_width, launch=launch
        )
        if pt_width:
            self.assertEqual(page_table_64.shape[1], pt_width)

        cap = max(TOPK, ctx)
        out = torch.empty(rows, TOPK, dtype=torch.int32, device=self.dev)
        self.topk_mod.topk_transform(
            logits,
            seqlens,
            page_table_64,
            out,
            ghist,
            torch.zeros(rows, 32, dtype=torch.int32, device=self.dev),
            torch.empty(rows, cap, dtype=torch.int32, device=self.dev),
            torch.empty(rows, cap, dtype=torch.float32, device=self.dev),
            self.loader.TOPK_G,
            PAGE_SIZE,
        )
        ref = logits.new_full((rows, TOPK), -1, dtype=torch.int32)
        topk_transform_paged_v2(
            logits, seqlens, page_table_64, ref, PAGE_SIZE, plan_topk_v2(seqlens)
        )
        torch.cuda.synchronize()

        for r in range(rows):
            got_r = set(out[r].tolist()) - {-1}
            ref_r = set(ref[r].tolist()) - {-1}
            self.assertEqual(
                len(got_r), min(TOPK, ctx), f"row {r}: {len(got_r)} distinct slots"
            )
            self.assertEqual(got_r, ref_r, f"row {r}: different slots from the v2 path")

    def test_topk_transform_matches_standard_path(self):
        self._assert_matches_standard_path(rows=8, ctx=8192)

    def test_topk_transform_at_graph_width(self):
        """k_scatter is selected on the page-table width, and GLM-5.2 captures wider
        than the LDS window, so this is the form serving traffic."""
        self._assert_matches_standard_path(rows=8, ctx=8192, pt_width=16384)

    def test_topk_transform_after_per_row_kernel_at_small_rows(self):
        """hist_topk_paged pairs logits_hist_m with node 4 at any row count, while the
        fused path sends <= 12 rows to logits_hist_s; cover that pairing too."""
        self._assert_matches_standard_path(
            rows=8,
            ctx=8192,
            pt_width=16384,
            launch=(self.loader.LOGITS_BLOCKS_PER_ROW, 0),
        )

    def test_topk_transform_restores_its_histogram(self):
        """The zero-in/zero-out invariant: one ghist serves all 79 layers back to back,
        so a kernel that leaves it dirty corrupts the next layer, not this test."""
        rows, ctx = 4, 4096
        logits, ghist, (_, _, _, seqlens, page_table_64, _) = self._fused_logits(
            rows, ctx
        )
        cap = max(TOPK, ctx)
        self.topk_mod.topk_transform(
            logits,
            seqlens,
            page_table_64,
            torch.empty(rows, TOPK, dtype=torch.int32, device=self.dev),
            ghist,
            torch.zeros(rows, 32, dtype=torch.int32, device=self.dev),
            torch.empty(rows, cap, dtype=torch.int32, device=self.dev),
            torch.empty(rows, cap, dtype=torch.float32, device=self.dev),
            self.loader.TOPK_G,
            PAGE_SIZE,
        )
        torch.cuda.synchronize()
        self.assertEqual(
            int(ghist.abs().sum()), 0, "topk_transform left its histogram dirty"
        )

    # -- full pipeline (nodes 1 -> 2 -> 3 -> 4) at M = 64 --------------------
    def test_e2e_fused_indexer_m64_matches_reference(self):
        """Full 4-kernel pipeline at M=64 (B16 EAGLE 3/1/4): checks node 1 vs
        torch.mm, node 2 (Q FP8, head gate, preshuffled K-cache and fp32 scales)
        vs the unfused reference, exact same-logits top-k selection, and FP32 recall >= 0.995."""
        torch.manual_seed(42)
        rows = 64
        ctx = 4096
        pages_per_row = ctx // PAGE_SIZE
        total_pages = rows * pages_per_row
        max_pos = 128
        eps = 1e-6
        weights_scale = (N_HEADS**-0.5) * (HEAD_DIM**-0.5)

        q_lora = torch.randn(rows, Q_LORA_RANK, dtype=torch.bfloat16, device=self.dev)
        w_q_b = torch.randn(
            N_HEADS * HEAD_DIM, Q_LORA_RANK, dtype=torch.bfloat16, device=self.dev
        )
        x = torch.randn(rows, HIDDEN_SIZE, dtype=torch.bfloat16, device=self.dev)
        w_kw = torch.randn(KW_ROWS, HIDDEN_SIZE, dtype=torch.bfloat16, device=self.dev)
        q_proj = torch.empty(
            rows, N_HEADS * HEAD_DIM, dtype=torch.bfloat16, device=self.dev
        )
        kw = torch.empty(rows, KW_ROWS, dtype=torch.bfloat16, device=self.dev)

        self.gemv.dual_gemv_bf16(q_lora, w_q_b, q_proj, x, w_kw, kw)
        torch.cuda.synchronize()
        self.assertGreater(_snr_db(q_lora.float() @ w_q_b.float().t(), q_proj), 35.0)
        self.assertGreater(_snr_db(x.float() @ w_kw.float().t(), kw), 35.0)

        norm_w = torch.randn(HEAD_DIM, dtype=torch.float32, device=self.dev)
        norm_b = torch.randn(HEAD_DIM, dtype=torch.float32, device=self.dev)
        angles = torch.arange(max_pos, dtype=torch.float32, device=self.dev)[
            :, None
        ] / (10000.0 ** (torch.arange(0, ROPE_DIM, 2, device=self.dev) / ROPE_DIM))
        cos2d = angles.cos().to(torch.bfloat16).contiguous()
        sin2d = angles.sin().to(torch.bfloat16).contiguous()
        positions = torch.randint(0, max_pos, (rows,), dtype=torch.int64, device=self.dev)

        # Populate preshuffled cache with valid fp8 K bytes and positive power-of-2 scales.
        kv_fused = torch.empty(
            total_pages, PAGE_SIZE, CACHE_TOK_STRIDE, dtype=FP8, device=self.dev
        )
        kv_u8 = kv_fused.view(total_pages, PAGE_SIZE * CACHE_TOK_STRIDE).view(
            torch.uint8
        )
        kv_u8[:, : PAGE_SIZE * HEAD_DIM] = (
            torch.randn(total_pages, PAGE_SIZE * HEAD_DIM, device=self.dev)
            .to(FP8)
            .view(torch.uint8)
        )
        init_scales = torch.exp2(
            torch.randint(-2, 3, (total_pages, PAGE_SIZE), device=self.dev).float()
        )
        kv_u8[:, PAGE_SIZE * HEAD_DIM :].view(torch.float32).copy_(init_scales)
        kv_init = kv_fused.clone()

        # Distinct slot per row covering all four 16-row tiles inside a page.
        row_ids = torch.arange(rows, device=self.dev, dtype=torch.int64)
        out_cache_loc = row_ids * pages_per_row * PAGE_SIZE + ((row_ids * 7 + 3) % PAGE_SIZE)

        q_fp8 = torch.empty(rows, N_HEADS, HEAD_DIM, dtype=FP8, device=self.dev)
        head_gate = torch.empty(rows, N_HEADS, dtype=torch.float32, device=self.dev)
        k_in, w_in = kw[:, :HEAD_DIM], kw[:, HEAD_DIM:]

        self.qk.indexer_qk_rope_hadamard_quant_and_cache(
            q_proj.view(rows, N_HEADS, HEAD_DIM),
            q_fp8,
            w_in,
            head_gate,
            k_in,
            kv_fused,
            out_cache_loc,
            norm_w,
            norm_b,
            positions,
            cos2d,
            sin2d,
            eps,
            weights_scale,
        )

        page_table_64 = (
            torch.arange(total_pages, dtype=torch.int32, device=self.dev)
            .reshape(rows, pages_per_row)
            .contiguous()
        )
        seqlens = torch.full((rows,), ctx, dtype=torch.int32, device=self.dev)
        logits = torch.empty(rows, ctx, dtype=torch.float32, device=self.dev)
        ghist = torch.zeros(
            rows, self.topk_mod.hist_stride(), dtype=torch.int32, device=self.dev
        )
        topk_out = torch.empty(rows, TOPK, dtype=torch.int32, device=self.dev)
        cap = max(TOPK, ctx)

        self.logits_mod.logits_hist(
            q_fp8,
            kv_fused.view(total_pages, PAGE_SIZE * CACHE_TOK_STRIDE),
            head_gate,
            seqlens,
            page_table_64,
            logits,
            ghist,
            *self.loader.logits_launch(rows, pages_per_row, 1),
        )
        self.topk_mod.topk_transform(
            logits,
            seqlens,
            page_table_64,
            topk_out,
            ghist,
            torch.zeros(rows, 32, dtype=torch.int32, device=self.dev),
            torch.empty(rows, cap, dtype=torch.int32, device=self.dev),
            torch.empty(rows, cap, dtype=torch.float32, device=self.dev),
            self.loader.TOPK_G,
            PAGE_SIZE,
        )
        torch.cuda.synchronize()

        ref_q_fp8, ref_head_gate, ref_kv, ref_k_fp8, ref_k_scale = (
            _ref_qk_rope_hadamard_quant_and_cache(
                q_proj.view(rows, N_HEADS, HEAD_DIM),
                w_in,
                k_in,
                kv_init,
                out_cache_loc,
                norm_w,
                norm_b,
                positions,
                cos2d,
                sin2d,
                eps,
                weights_scale,
            )
        )
        self.assertGreater(_snr_db(ref_q_fp8.float(), q_fp8.float()), 40.0)
        torch.testing.assert_close(head_gate, ref_head_gate, rtol=1e-4, atol=1e-5)

        got_k_all, got_scales = _unpack_preshuffled_kv(kv_fused)
        ref_k_all, ref_scales = _unpack_preshuffled_kv(ref_kv)
        w_pages = out_cache_loc // PAGE_SIZE
        w_offs = out_cache_loc % PAGE_SIZE
        torch.testing.assert_close(
            got_scales[w_pages, w_offs], ref_k_scale, rtol=1e-5, atol=1e-6
        )
        self.assertGreater(
            _snr_db(ref_k_fp8.float(), got_k_all[w_pages, w_offs]), 40.0
        )
        untouched = torch.ones(
            (total_pages, PAGE_SIZE), dtype=torch.bool, device=self.dev
        )
        untouched[w_pages, w_offs] = False
        self.assertTrue(torch.equal(got_k_all[untouched], ref_k_all[untouched]))
        self.assertTrue(torch.equal(got_scales[untouched], ref_scales[untouched]))

        # Unfused fp32 MQA logits from the reference Q/K/gate and top-k recall.
        ref_logits = torch.empty(rows, ctx, dtype=torch.float32, device=self.dev)
        ref_q_f32 = ref_q_fp8.float()
        for r in range(rows):
            pgs = page_table_64[r].long()
            k_row = ref_k_all[pgs].reshape(ctx, HEAD_DIM)
            s_row = ref_scales[pgs].reshape(ctx)
            dots = torch.matmul(ref_q_f32[r], k_row.t())
            ref_logits[r] = (
                torch.relu(dots) * ref_head_gate[r, :, None]
            ).sum(dim=0) * s_row

        self.assertGreater(_snr_db(ref_logits, logits), 40.0)
        for r in range(rows):
            got_set = set(topk_out[r].tolist()) - {-1}
            self.assertEqual(len(got_set), TOPK, f"row {r}: duplicate/missing slots")
            # Exact top-k selection on Node 3's logits (same-logits exactness).
            row_logits = logits[r]
            cutoff = torch.topk(row_logits, TOPK).values[-1].item()
            above_idx = torch.nonzero(row_logits > cutoff, as_tuple=False).flatten()
            above_set = {
                int(page_table_64[r, int(p) // PAGE_SIZE]) * PAGE_SIZE
                + (int(p) % PAGE_SIZE)
                for p in above_idx.tolist()
            }
            self.assertTrue(
                above_set.issubset(got_set),
                f"row {r}: missed {len(above_set - got_set)} strictly-above-cutoff slots",
            )
            # End-to-end recall against unfused FP32 reference logits (FP8 vs FP32 boundary).
            ref_idx = torch.topk(ref_logits[r], TOPK).indices
            ref_set = {
                int(page_table_64[r, int(p) // PAGE_SIZE]) * PAGE_SIZE
                + (int(p) % PAGE_SIZE)
                for p in ref_idx.tolist()
            }
            recall = len(got_set & ref_set) / TOPK
            self.assertGreaterEqual(recall, 0.995, f"row {r}: recall={recall}")


if __name__ == "__main__":
    unittest.main()
