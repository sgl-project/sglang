"""Numerical test of the MiniMax-M3 low-batch sparse decode attention
(``SGLANG_MINIMAX_M3_LOW_BATCH_SPARSE_ATTN``, SM100 only).

Random NVFP4 main and index page rows in the pool's layout (K codes, K scales,
V codes, V scales; linear scales), random E4M3 queries, and page tables that
map logical pages to physical pages with repeats. Each case runs the low-batch
kernels (page list, index scores, ranking + attention + MXFP8 output) and
checks o_proj's MXFP8 input against

- an FP64 reference of the contract: per row the top 15 history pages by
  index score (ties to the lower page) and the local page, attended causally,
  rounded to BF16; and
- the stock three-launch MSA-v1 path (indexer GEMM, top-k, Q8KV4 FMHA), when
  the MSA package is installed.

The cases cover every ranking path (no ranking, one pair a thread, the bounded
selection, the extraction past 256 survivors), rows on both sides of a page
boundary, padding and negative positions, the 8192-page limit and a CUDA graph
replayed at other lengths, the 8-head rank geometry and the cluster kernel.
"""

import unittest

import torch

from sglang.srt.models.minimax_common.nvidia.low_batch_attn_out.layer import (
    dequant_mxfp8,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

PAGE, DIM, HEADS = 128, 128, 16
CODE_BYTES, SCALE_BYTES = PAGE * DIM // 2, PAGE * DIM // 16
SLOT_BYTES = CODE_BYTES + SCALE_BYTES
SM_SCALE = DIM**-0.5
PHYSICAL_PAGES = 640
HOT_PAGES = 24


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


def _e4m3_bytes(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float8_e4m3fn).view(torch.uint8)


def _slot(pages: int, level: torch.Tensor, generator, device) -> torch.Tensor:
    """A random NVFP4 slot [pages, SLOT_BYTES] on ``device``: uniform E2M1
    codes and E4M3 scales of ``level`` [pages] times U(0.5, 1) per token and
    dim group."""
    codes = torch.randint(
        0, 256, (pages, CODE_BYTES), dtype=torch.uint8, generator=generator
    )
    jitter = 0.5 + 0.5 * torch.rand(pages, SCALE_BYTES, generator=generator)
    scale = (level[:, None] * jitter).to(device)
    return torch.cat((codes.to(device), _e4m3_bytes(scale)), dim=1)


def _decode(slot: torch.Tensor) -> torch.Tensor:
    """FP64 values [pages, 128, 128] of an NVFP4 slot as the kernels read it:
    code times scale, rounded to E4M3."""
    pages = slot.shape[0]
    codes = slot[:, :CODE_BYTES].view(pages, PAGE, DIM // 2)
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).view(pages, PAGE, DIM)
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=slot.device
    )
    value = table[(nibbles & 7).long()] * torch.where(nibbles & 8 > 0, -1.0, 1.0)
    scale = slot[:, CODE_BYTES:].view(torch.float8_e4m3fn).float()
    scale = scale.view(pages, PAGE, DIM // 16).repeat_interleave(16, dim=-1)
    return (value * scale).to(torch.float8_e4m3fn).float().double()


@unittest.skipUnless(_sm100(), "needs an SM100 GPU")
class TestLowBatchSparseAttention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.models.minimax_common.nvidia.low_batch_sparse_attn import (
            layer,
        )

        cls.layer = layer
        cls.device = torch.device("cuda", torch.cuda.current_device())
        g = torch.Generator().manual_seed(0)
        # Index keys: a few hot pages a factor 0.8 apart, the rest cold, so
        # the top-15 boundary is far wider than any rounding difference.
        level = 0.05 + 0.15 * torch.rand(PHYSICAL_PAGES, generator=g)
        cls.hot = torch.randperm(PHYSICAL_PAGES, generator=g)[:HOT_PAGES]
        level[cls.hot] = 4.0 * 0.8 ** torch.arange(HOT_PAGES)
        index = _slot(PHYSICAL_PAGES, level, g, cls.device)
        flat = torch.ones(PHYSICAL_PAGES)
        main = torch.cat(
            (
                _slot(PHYSICAL_PAGES, 0.75 * flat, g, cls.device),
                _slot(PHYSICAL_PAGES, flat, g, cls.device),
            ),
            dim=1,
        )
        # Page rows wider than their slots, as the pool pads them.
        cls.index_rows = torch.zeros(
            PHYSICAL_PAGES, SLOT_BYTES + 128, dtype=torch.uint8, device=cls.device
        )
        cls.index_rows[:, :SLOT_BYTES] = index
        cls.main_rows = torch.zeros(
            PHYSICAL_PAGES, 2 * SLOT_BYTES + 256, dtype=torch.uint8, device=cls.device
        )
        cls.main_rows[:, : 2 * SLOT_BYTES] = main
        cls.index_k = _decode(cls.index_rows[:, :SLOT_BYTES])
        cls.main_k = _decode(cls.main_rows[:, :SLOT_BYTES])
        cls.main_v = _decode(cls.main_rows[:, SLOT_BYTES : 2 * SLOT_BYTES])
        cls.global_scale = torch.ones(1, dtype=torch.float32, device=cls.device)
        cls.attention = layer.LowBatchSparseAttention(
            cls.device, SM_SCALE, cls.global_scale
        )
        cls.generator = g

    # -- cache views, as the pool hands them to the backend ------------------

    def _views(self):
        n = PHYSICAL_PAGES

        def slot(rows, offset, heads):
            codes = rows[:, offset : offset + CODE_BYTES]
            scales = rows[:, offset + CODE_BYTES : offset + SLOT_BYTES]
            return (
                codes.view(n, *heads, PAGE, DIM // 2),
                scales.view(n, *heads, PAGE, DIM // 16).view(torch.float8_e4m3fn),
            )

        kv = (*slot(self.main_rows, 0, (1,)), *slot(self.main_rows, SLOT_BYTES, (1,)))
        return kv, slot(self.index_rows, 0, ())

    # -- inputs ---------------------------------------------------------------

    def _queries(self, rows: int):
        g = self.generator
        q = torch.randn(rows, HEADS, DIM, generator=g).to(self.device)
        index_q = torch.randn(rows, 1, DIM, generator=g).to(self.device)
        return q.to(torch.float8_e4m3fn), index_q.to(torch.float8_e4m3fn)

    def _page_table(self, num_reqs: int, width: int, tied: bool = False):
        """Random physical pages with repeats. ``tied`` maps two thirds of the
        logical pages to one hot physical page, so hundreds of pages tie for
        the top score."""
        g = self.generator
        table = torch.randint(0, PHYSICAL_PAGES, (num_reqs, width), generator=g)
        if tied:
            hit = torch.rand(num_reqs, width, generator=g) < 2 / 3
            table[hit] = int(self.hot[0])
        return table.to(torch.int32).to(self.device)

    # -- reference ------------------------------------------------------------

    def _reference(self, q, index_q, page_table, seq_lens, query_len):
        """BF16-rounded attention output [rows, 2048] in FP32."""
        rows = q.shape[0]
        out = torch.zeros(rows, HEADS, DIM, dtype=torch.float64, device=self.device)
        q64 = q.float().double()
        iq64 = index_q.float().double().view(rows, DIM)
        for row in range(rows):
            b, i = divmod(row, query_len)
            length = int(seq_lens[b])
            pos = length - query_len + i
            if length <= 0 or pos < 0:
                continue
            local = pos // PAGE
            table = page_table[b, : local + 1].long()
            history = torch.arange(local, device=self.device)
            if local > 15:
                score = (self.index_k[table[:local]] @ iq64[row]).amax(dim=1)
                # Stable sort: ties go to the lower logical page.
                history = torch.sort(score, descending=True, stable=True).indices[:15]
            keys = self.main_k[table[history]].reshape(-1, DIM)
            values = self.main_v[table[history]].reshape(-1, DIM)
            last = pos % PAGE + 1
            keys = torch.cat((keys, self.main_k[table[local], :last]))
            values = torch.cat((values, self.main_v[table[local], :last]))
            prob = torch.softmax(q64[row] @ keys.T * SM_SCALE, dim=-1)
            out[row] = prob @ values
        return out.to(torch.bfloat16).float().view(rows, HEADS * DIM)

    def _stock(self, q, index_q, page_table, seq_lens, query_len):
        """The MSA-v1 indexer + top-k + Q8KV4 output in FP32, or None when the
        MSA package or its Q8KV4 kernels are not available."""
        try:
            from sglang.srt.layers.attention.minimax_sparse_ops.msa_plan import (
                MSAV1DecodeAttentionPlan,
                MSAV1DecodeIndexerPlan,
                msa_v1_qmul4_decode_capability,
            )
        except ImportError:
            return None
        if not msa_v1_qmul4_decode_capability()[0]:
            return None
        num_reqs, width = page_table.shape
        shape = dict(
            batch_size=num_reqs,
            query_length=query_len,
            max_pages=width,
            device=self.device,
            prefer_qmul4=True,
        )
        indexer = MSAV1DecodeIndexerPlan(
            **shape, use_cuda_graph=False, num_index_heads=1
        )
        attention = MSAV1DecodeAttentionPlan(
            **shape,
            num_q_heads=HEADS,
            num_kv_heads=1,
            sm_scale=SM_SCALE,
            output_mxfp8=True,
        )
        indexer.plan(page_table, seq_lens)
        attention.plan(page_table, seq_lens)
        kv, index = self._views()
        topk = indexer.run(
            index_q,
            index[0],
            index[1],
            self.global_scale,
            out=attention.topk_qht.permute(1, 0, 2),
        )
        out = attention.run(q, topk, kv[0], kv[2], kv[1], kv[3], self.global_scale)
        if isinstance(out, tuple):
            return dequant_mxfp8(out[0].reshape(q.shape[0], -1), out[1])
        return out.float().reshape(q.shape[0], -1)

    # -- checks ---------------------------------------------------------------

    def _assert_close(self, out, ref, what):
        """MXFP8 against FP32: one E4M3 step of a block is at most 1/8 of its
        largest value, so a wrong page or scale fails and a rounding tie
        does not."""
        scale = ref.abs().amax(dim=1, keepdim=True)
        self.assertTrue(
            bool(((out - ref).abs() <= 0.14 * scale + 1e-6).all()),
            f"{what}: max error {(out - ref).abs().max().item():.4g}",
        )
        live = scale.squeeze(1) > 0
        if live.any():
            cos = torch.nn.functional.cosine_similarity(out[live], ref[live], dim=1)
            self.assertGreater(cos.min().item(), 0.998, what)
        # A row with no live page is exactly zero.
        self.assertEqual(out[~live].abs().sum().item(), 0.0, what)

    def _run(self, step, q, index_q):
        kv, index = self._views()
        out = self.attention.run(step, q, index_q, kv, index)
        self.assertIsNotNone(out)
        return dequant_mxfp8(out[0], out[1]).clone()

    def _case(self, lens, query_len, width=None, tied=False, stock=True):
        num_reqs = len(lens)
        seq_lens = torch.tensor(lens, dtype=torch.int32, device=self.device)
        width = width or max(1, (max(lens) + PAGE - 1) // PAGE)
        page_table = self._page_table(num_reqs, width, tied)
        q, index_q = self._queries(num_reqs * query_len)
        self.assertTrue(self.layer.accepts(num_reqs, query_len, width))
        step = self.attention.new_step(num_reqs, query_len)
        self.attention.prepare(step, page_table, seq_lens)
        out = self._run(step, q, index_q)
        what = f"lens={lens} query_len={query_len} tied={tied}"
        ref = self._reference(q, index_q, page_table, seq_lens, query_len)
        self._assert_close(out, ref, what)
        # The MSA-v1 indexer needs every request to hold its whole query.
        if stock and min(lens) >= query_len:
            ref = self._stock(q, index_q, page_table, seq_lens, query_len)
            if ref is not None:
                self._assert_close(out, ref, what + " (stock)")

    def test_no_ranking(self):
        # Negative positions, one page, exactly 15 history pages.
        self._case([5], 8)
        self._case([1], 1)
        self._case([1000], 8)
        self._case([15 * PAGE + 8], 8)
        self._case([15 * PAGE + 1], 1)

    def test_page_boundary(self):
        # The first rows have 15 history pages (unranked), the last 16.
        self._case([16 * PAGE + 3], 8)
        self._case([16 * PAGE + 1], 1)
        self._case([17 * PAGE], 8)

    def test_rank_one_pair_a_thread(self):
        self._case([8192 + 5], 8)
        self._case([257 * PAGE - 1], 8)  # 256 history pages
        self._case([100 * PAGE + 9], 8, tied=True)

    def test_rank_bounded_selection(self):
        self._case([258 * PAGE + 70], 8)  # 258 history pages
        self._case([40000], 8)
        self._case([1000 * PAGE + 17], 1)

    def test_rank_extraction(self):
        # Two thirds of 600 pages tie at the top: more than 256 survivors.
        self._case([600 * PAGE + 31], 8, tied=True)
        self._case([3000 * PAGE + 5], 1, tied=True)

    def test_page_limit(self):
        self._case([8192 * PAGE], 8)
        self._case([8192 * PAGE - 3], 8, tied=True)

    def test_batches(self):
        self._case([300 * PAGE + 77, 9000], 8)
        self._case([40 * PAGE + 2, 700, 2500 * PAGE + 100, 16 * PAGE + 5], 8)
        self._case([3, 20000, 0, 5000], 8, width=200, stock=False)  # padding
        self._case([64 * PAGE + i * 977 for i in range(1, 33)], 1)
        self._case([(i + 1) * 3 * PAGE + i for i in range(16)], 2)
        self._case([20 * PAGE + 5] * 3, 4)

    def test_eight_heads(self):
        """A TP8 rank's 8 heads are the first 8 of a 16-head row, bit for
        bit: MXFP8 data [rows, 1024] and its scales."""
        eight = self.layer.LowBatchSparseAttention(
            self.device, SM_SCALE, self.global_scale, heads=8
        )
        kv, index = self._views()
        for lens, query_len in (
            ([1000], 8),
            ([40 * PAGE + 2, 700, 300 * PAGE + 100, 16 * PAGE + 5], 8),
            ([(i + 1) * 3 * PAGE + i for i in range(16)], 2),
        ):
            num_reqs, rows = len(lens), len(lens) * query_len
            seq_lens = torch.tensor(lens, dtype=torch.int32, device=self.device)
            width = (max(lens) + PAGE - 1) // PAGE
            page_table = self._page_table(num_reqs, width)
            q, index_q = self._queries(rows)
            step = self.attention.new_step(num_reqs, query_len)
            self.attention.prepare(step, page_table, seq_lens)
            data, scale = self.attention.run(step, q, index_q, kv, index)
            want = data.view(torch.uint8)[:, : 8 * DIM].clone()
            want_value = dequant_mxfp8(data, scale)[:, : 8 * DIM].clone()
            q8 = q[:, :8].contiguous()
            data, scale = eight.run(step, q8, index_q, kv, index)
            self.assertEqual(tuple(data.shape), (rows, 8 * DIM))
            self.assertEqual(scale.numel(), 128 * 8 * DIM // 32)
            self.assertTrue(torch.equal(data.view(torch.uint8), want), str(lens))
            got_value = dequant_mxfp8(data, scale)
            self.assertTrue(torch.equal(got_value, want_value), str(lens))
            self.assertGreater(got_value.abs().max().item(), 0.0)

    def test_cluster(self):
        """The cluster kernel's MXFP8 data and scales equal the per-CTA
        kernel's bit for bit, at 16 and 8 heads: short rows, every ranking
        regime up to the page limit, tied pages, batches and padding."""
        kv, index = self._views()
        cases = (
            ([5], 8, None, False),
            ([15 * PAGE + 8], 8, None, False),
            ([16 * PAGE + 3], 8, None, False),
            ([200 * PAGE + 7], 8, None, False),
            ([300 * PAGE + 9], 8, None, True),
            ([2500 * PAGE + 100], 8, None, False),
            ([8192 * PAGE - 3], 8, 8192, False),
            ([8192 * PAGE - 3], 8, 8192, True),
            ([40 * PAGE + 2, 700, 2500 * PAGE + 100, 16 * PAGE + 5], 8, None, False),
            ([(i + 1) * 3 * PAGE + i for i in range(16)], 2, None, False),
        )
        for heads in (HEADS, 8):
            plain = self.layer.LowBatchSparseAttention(
                self.device, SM_SCALE, self.global_scale, heads=heads
            )
            cluster = self.layer.LowBatchSparseAttention(
                self.device, SM_SCALE, self.global_scale, heads=heads, cluster=True
            )
            self.assertIsNot(plain.kernels.attention, cluster.kernels.attention)
            for lens, query_len, width, tied in cases:
                what = f"heads={heads} lens={lens} query_len={query_len} tied={tied}"
                num_reqs, rows = len(lens), len(lens) * query_len
                seq_lens = torch.tensor(lens, dtype=torch.int32, device=self.device)
                width = width or max(1, (max(lens) + PAGE - 1) // PAGE)
                page_table = self._page_table(num_reqs, width, tied)
                q, index_q = self._queries(rows)
                q = q[:, :heads].contiguous()
                step = plain.new_step(num_reqs, query_len)
                plain.prepare(step, page_table, seq_lens)
                data, scale = plain.run(step, q, index_q, kv, index)
                want = data.view(torch.uint8).clone()
                want_value = dequant_mxfp8(data, scale).clone()
                # Both kernels write the same device scratch: poison it first.
                cluster.scratch.act.fill_(0x5A)
                cluster.scratch.act_scale.fill_(0x5A)
                data, scale = cluster.run(step, q, index_q, kv, index)
                self.assertTrue(torch.equal(data.view(torch.uint8), want), what)
                got = dequant_mxfp8(data, scale)
                self.assertTrue(torch.equal(got, want_value), what)

    def test_cuda_graph_replay(self):
        """One graph serves other lengths and page tables written in place."""
        num_reqs, query_len, width = 2, 8, 400
        rows = num_reqs * query_len
        seq_lens = torch.zeros(num_reqs, dtype=torch.int32, device=self.device)
        page_table = torch.zeros(num_reqs, width, dtype=torch.int32, device=self.device)
        q, index_q = self._queries(rows)
        step = self.attention.new_step(num_reqs, query_len)
        kv, index = self._views()

        def fill(lens):
            seq_lens.copy_(torch.tensor(lens, dtype=torch.int32))
            page_table.copy_(self._page_table(num_reqs, width))

        fill([30 * PAGE + 1, 50])
        self.attention.prepare(step, page_table, seq_lens)
        self.attention.run(step, q, index_q, kv, index)  # warm up
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            data, scale = self.attention.run(step, q, index_q, kv, index)
        for lens in ([30 * PAGE + 1, 50], [399 * PAGE + 120, 17 * PAGE], [9, 2000]):
            fill(lens)
            new_q, new_index_q = self._queries(rows)
            q.copy_(new_q)
            index_q.copy_(new_index_q)
            self.attention.prepare(step, page_table, seq_lens)
            graph.replay()
            out = dequant_mxfp8(data, scale)
            ref = self._reference(q, index_q, page_table, seq_lens, query_len)
            self._assert_close(out, ref, f"replay lens={lens}")

    def test_declines_foreign_layout(self):
        """Caches that are not page rows of linear slots launch nothing."""
        kv, index = self._views()
        step = self.attention.new_step(1, 8)
        q, index_q = self._queries(8)
        detached = (kv[0], kv[1], kv[2].clone(), kv[3].clone())
        self.assertIsNone(self.attention.run(step, q, index_q, detached, index))
        self.assertFalse(self.layer.accepts(5, 8, 100))  # 40 rows
        self.assertFalse(self.layer.accepts(1, 16, 100))
        self.assertFalse(self.layer.accepts(1, 8, 8193))


if __name__ == "__main__":
    unittest.main()
