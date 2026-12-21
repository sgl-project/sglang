"""SDSA sparse attention (indexer -> top-k page-table transform -> token-sparse
MQA on FlashInfer) vs a PyTorch reference of the indexer and attention."""

import math
import types
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="extra-b", runner_config="4-gpu-b200")


def _has_sdsa() -> bool:
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10):
        return False
    try:
        import flashinfer.sdsa  # noqa: F401
    except ImportError:
        return False
    return True


HEADS, HEAD_DIM, INDEX_DIM, TOPK, PAGE = 16, 256, 128, 2048, 64
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dequant_e2m1(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """NVFP4 bytes [..., d / 2] (low nibble first) times their E4M3 scales
    [..., d / 16], as FP32 [..., d]."""
    lut = torch.tensor(_E2M1 + tuple(-x for x in _E2M1), device=packed.device)
    values = torch.stack([lut[(packed & 0xF).long()], lut[(packed >> 4).long()]], -1)
    values = values.flatten(-2).unflatten(-1, (scales.shape[-1], -1))
    return (values * scales.float().unsqueeze(-1)).flatten(-2)


def _unswizzle_v_scales(scales: torch.Tensor) -> torch.Tensor:
    """TRT-LLM's four-token interleaved V scales [pages, 1, page, n] to linear."""
    page, n = scales.shape[-2:]
    t = torch.arange(page, device=scales.device)[:, None]
    j = torch.arange(n, device=scales.device)[None, :]
    src = ((t // 4) * 4 + j // (n // 4)) * n + (j % (n // 4)) * 4 + t % 4
    return scales.flatten(-2)[..., src.flatten()].view(scales.shape)


@unittest.skipUnless(_has_sdsa(), "needs SM100 and FlashInfer >= 0.7.4 (sdsa)")
class TestSdsaSparseAttention(CustomTestCase):
    def setUp(self):
        from sglang.srt.layers.attention.sdsa_backend import SdsaAttnBackend, SdsaRows

        torch.manual_seed(0)
        self.rows_cls = SdsaRows
        # Request lengths around index_topk: below, at, just above and well above.
        self.lens = [1, 100, 2048, 2049, 3000]
        num_pages = sum(-(-n // PAGE) for n in self.lens) + 1
        slots = num_pages * PAGE
        self.k = torch.randn(slots, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        self.v = torch.randn(slots, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        self.index_k = torch.randn(
            slots, INDEX_DIM, device="cuda", dtype=torch.bfloat16
        )
        width = -(-max(self.lens) // PAGE) * PAGE
        # Whole pages per request in a shuffled order, slot 0's page unused.
        pages = (torch.randperm(num_pages - 1) + 1).tolist()
        # The batch's requests sit at shuffled rows of a larger pool.
        self.pool_rows = [5, 0, 3, 6, 1]
        self.req_to_token = torch.zeros(7, width, dtype=torch.int32, device="cuda")
        for row, n in zip(self.pool_rows, self.lens):
            own = torch.tensor([pages.pop() for _ in range(-(-n // PAGE))])
            toks = (own[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)[:n]
            self.req_to_token[row, :n] = toks.to(torch.int32)

        backend = SdsaAttnBackend.__new__(SdsaAttnBackend)
        backend.data_type = torch.bfloat16
        backend.kv_is_nvfp4 = False
        backend.index_is_nvfp4 = False
        backend.index_topk = TOPK
        backend.req_to_token = self.req_to_token
        backend.score_width = width
        backend.extend_rows = backend.extend_select = None
        backend.workspace_buffer = torch.zeros(
            256 << 20, dtype=torch.uint8, device="cuda"
        )
        # kv_layers reads the pool's layer router.
        backend.token_to_kv_pool = types.SimpleNamespace(
            layer_router=types.SimpleNamespace(
                read=lambda layer_id: types.SimpleNamespace(kv=lambda: (self.k, self.v))
            )
        )
        backend.index_pool = types.SimpleNamespace(
            get_index_k_buffer=lambda layer_id: self.index_k
        )
        self.backend = backend
        self.layer = types.SimpleNamespace(
            layer_id=0,
            tp_q_head_num=HEADS,
            head_dim=HEAD_DIM,
            scaling=1 / math.sqrt(HEAD_DIM),
        )

    def _reference(self, q, index_q, request, context_len):
        slots = self.req_to_token[self.pool_rows[request], :context_len].long()
        index_k = self.index_k
        if self.backend.index_is_nvfp4:
            index_q = _dequant_e2m1(
                *self.backend._index_queries(self.layer, index_q[None])
            )
            index_k = self.index_k_dequant
        scores = index_q.float() @ index_k[slots].float().T
        keep = slots[scores.flatten().topk(min(TOPK, context_len)).indices]
        if self.backend.data_type == torch.float8_e4m3fn or self.backend.kv_is_nvfp4:
            q = q.to(torch.float8_e4m3fn)
        attn = torch.softmax(
            q.float() @ self.k[keep].float().T / math.sqrt(HEAD_DIM), dim=-1
        )
        return attn @ self.v[keep].float()

    def _use_fp8_cache(self):
        self.k = self.k.to(torch.float8_e4m3fn)
        self.v = self.v.to(torch.float8_e4m3fn)
        self.backend.data_type = torch.float8_e4m3fn

    def _use_nvfp4_cache(self, launch_rows=2):
        """Quantize K/V to the pool's native NVFP4 pages; the reference attends
        to their dequantized values."""
        from flashinfer import nvfp4_quantize_paged_kv_cache

        from sglang.srt.layers.attention import sdsa_backend

        # One KV head: [slots, d] is already HND [pages, 1, page, d].
        paged = [x.view(-1, 1, PAGE, HEAD_DIM) for x in (self.k, self.v)]
        (k_fp4, v_fp4), (k_sf, v_sf), k_scale, v_scale = nvfp4_quantize_paged_kv_cache(
            *paged, kv_layout="HND"
        )
        self.k = (_dequant_e2m1(k_fp4, k_sf) * k_scale).view(-1, HEAD_DIM)
        self.v = (_dequant_e2m1(v_fp4, _unswizzle_v_scales(v_sf)) * v_scale).view(
            -1, HEAD_DIM
        )
        # The pool's layout: data [slots, 1, d / 2], scales [pages, 1, page, d / 16].
        native = (k_fp4.view(-1, 1, HEAD_DIM // 2), v_fp4.view(-1, 1, HEAD_DIM // 2))
        patcher = patch.object(
            sdsa_backend,
            "_trtllm_native_nvfp4_kv_buffer",
            lambda pool, layer_id: (*native, k_sf, v_sf),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        backend = self.backend
        backend.kv_is_nvfp4 = backend.is_nvfp4_kvcache = True
        backend.data_type = torch.float4_e2m1fn_x2
        backend.kv_cache_quant_method = types.SimpleNamespace(
            get_bmm_scales=lambda layer_id: (k_scale, v_scale)
        )
        # Few rows per conversion + attention launch, so launch boundaries are
        # crossed.
        backend.nvfp4_workspace = sdsa_backend._Nvfp4Workspace.allocate(
            converted_rows=launch_rows,
            attention_rows=launch_rows,
            top_k=TOPK,
            head_dim=HEAD_DIM,
            device="cuda",
        )

    def _use_nvfp4_index(self):
        """Write the index keys through the backend's NVFP4 store."""
        slots = self.index_k.shape[0]
        keys = torch.zeros(slots, INDEX_DIM // 2, dtype=torch.uint8, device="cuda")
        scales = torch.zeros(
            slots, INDEX_DIM // 16, dtype=torch.float8_e4m3fn, device="cuda"
        )
        self.backend.index_is_nvfp4 = True
        self.backend.index_pool = types.SimpleNamespace(
            get_index_k_buffer=lambda layer_id: keys,
            get_index_k_scale_buffer=lambda layer_id: scales,
        )
        self.backend._store_index_keys(
            self.layer, torch.arange(slots, device="cuda"), self.index_k
        )
        self.index_k_dequant = _dequant_e2m1(keys, scales)

    def _check(self, requests, context_lens, tol=2e-2, spans=None, fused=False):
        from sglang.srt.layers.attention import sdsa_backend

        rows = len(requests)
        q = torch.randn(rows, HEADS * HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        index_q = torch.randn(rows, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
        sdsa_rows = self.rows_cls(
            requests=torch.tensor(requests, dtype=torch.int32, device="cuda"),
            context_lens=torch.tensor(context_lens, dtype=torch.int32, device="cuda"),
        )
        batch = types.SimpleNamespace(
            req_pool_indices=torch.tensor(self.pool_rows, device="cuda")
        )
        union = None
        if spans is not None:
            chunk_rows = self.backend._score_chunk_rows(rows, self.backend.score_width)
            if fused:
                # The fused selector takes the batch's extend rows in one chunk.
                self.backend.extend_rows = sdsa_rows
                self.backend.extend_select = sdsa_backend._SelectPlan.build(
                    seq_lens=[k + n - 1 for _, n, k in spans],
                    extend_lens=[n for _, n, _ in spans],
                    top_k=TOPK,
                    index_head_dim=INDEX_DIM,
                    generator=torch.Generator("cuda").manual_seed(0),
                    device=torch.device("cuda"),
                    nvfp4=self.backend.index_is_nvfp4,
                )
                chunk_rows = rows
            if self.backend.kv_is_nvfp4:
                union = self.backend._union_plan(spans=spans, chunk_rows=chunk_rows)
        out = self.backend._sparse_attention(
            q, self.layer, batch, index_q, sdsa_rows, union=union
        )
        self.assertEqual(out.dtype, torch.bfloat16)
        for i, (r, n) in enumerate(zip(requests, context_lens)):
            ref = self._reference(q[i].view(HEADS, HEAD_DIM), index_q[i], r, n)
            err = (out[i].float().view(HEADS, HEAD_DIM) - ref).norm() / ref.norm()
            self.assertLess(err.item(), tol, f"row {i} (request {r}, {n} keys)")

    def test_decode_rows(self):
        self._check(list(range(len(self.lens))), self.lens)

    def test_extend_rows_in_score_chunks(self):
        # Several causal rows per request; a tiny score budget forces one row
        # per chunk, so every chunk boundary is crossed.
        requests = [0, 2, 2, 3, 3, 4, 4, 4]
        context_lens = [1, 2047, 2048, 2048, 2049, 1, 2500, 3000]
        with patch("sglang.srt.layers.attention.sdsa_backend._SCORE_CHUNK_BYTES", 1):
            self._check(requests, context_lens)

    def test_fp8_kv_cache(self):
        # The query is cast to the cache's E4M3; the output stays BF16. The
        # kernel also rounds the probabilities to E4M3, hence the wider bound.
        self._use_fp8_cache()
        self._check(list(range(len(self.lens))), self.lens, tol=5e-2)

    def test_nvfp4_kv_cache(self):
        # The gather rounds the dequantized K/V to E4M3, hence the wider bound.
        self._use_nvfp4_cache()
        self._check(list(range(len(self.lens))), self.lens, tol=8e-2)
        requests = [0, 2, 3, 3, 4, 4, 4]
        context_lens = [1, 2048, 2048, 2049, 1, 2500, 3000]
        with patch("sglang.srt.layers.attention.sdsa_backend._SCORE_CHUNK_BYTES", 1):
            self._check(requests, context_lens, tol=8e-2)

    def test_nvfp4_kv_cache_extend_groups(self):
        # Causal extend rows of every request. Groups of up to 2 rows and room
        # for 2 top-k rows split groups and launches; a request's last group of
        # one row past index_topk keys takes the union (not dense) conversion.
        self._use_nvfp4_cache(launch_rows=2)
        spans = [(0, 1, 1), (1, 2, 99), (3, 3, 2046), (6, 2, 2048), (8, 3, 2998)]
        requests = [r for r, (_, n, _) in enumerate(spans) for _ in range(n)]
        context_lens = [k + j for _, n, k in spans for j in range(n)]
        self._check(requests, context_lens, tol=8e-2, spans=spans)
        # Score chunks of 3 rows clip groups at chunk boundaries.
        width = self.backend.score_width
        with patch(
            "sglang.srt.layers.attention.sdsa_backend._SCORE_CHUNK_BYTES",
            3 * 4 * width,
        ):
            self._check(requests, context_lens, tol=8e-2, spans=spans)

    def test_nvfp4_fused_extend_select(self):
        # NVFP4 index keys and KV: extend rows take the fused selector; rows of
        # requests below, at and above index_topk keys, in tiles of one request.
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes

        self._use_nvfp4_index()
        self._use_nvfp4_cache(launch_rows=2)
        self.backend.select_topk_workspace = torch.zeros(
            workspace_bytes() // 4, dtype=torch.int32, device="cuda"
        )
        spans = [(0, 1, 1), (1, 2, 99), (3, 3, 2046), (6, 2, 2048), (8, 3, 2998)]
        requests = [r for r, (_, n, _) in enumerate(spans) for _ in range(n)]
        context_lens = [k + j for _, n, k in spans for j in range(n)]
        self._check(requests, context_lens, tol=8e-2, spans=spans, fused=True)

    def _check_fused_extend_select(self, tol):
        # BF16 or NVFP4 index keys take the fused selector with any KV cache; a
        # tiny chunk budget crosses attention chunk boundaries.
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes

        self.backend.select_topk_workspace = torch.zeros(
            workspace_bytes() // 4, dtype=torch.int32, device="cuda"
        )
        spans = [(0, 1, 1), (1, 2, 99), (3, 3, 2046), (6, 2, 2048), (8, 3, 2998)]
        requests = [r for r, (_, n, _) in enumerate(spans) for _ in range(n)]
        context_lens = [k + j for _, n, k in spans for j in range(n)]
        self.backend.extend_score_width = self.backend.score_width
        slot_rows = "sglang.srt.layers.attention.sdsa_backend._SLOT_CHUNK_ROWS"
        with patch(slot_rows, 3):
            self._check(requests, context_lens, tol=tol, spans=spans, fused=True)

    def test_bf16_index_keys_fused_extend_select(self):
        self._check_fused_extend_select(tol=2e-2)

    def test_bf16_index_keys_fused_extend_select_fp8_kv(self):
        self._use_fp8_cache()
        self._check_fused_extend_select(tol=5e-2)

    def test_bf16_index_keys_fused_extend_select_nvfp4_kv(self):
        self._use_nvfp4_cache(launch_rows=2)
        self._check_fused_extend_select(tol=8e-2)

    def test_nvfp4_index_keys_fused_extend_select_fp8_kv(self):
        self._use_nvfp4_index()
        self._use_fp8_cache()
        self._check_fused_extend_select(tol=5e-2)

    def test_nvfp4_index_keys(self):
        self._use_nvfp4_index()
        self._check(list(range(len(self.lens))), self.lens)
        self._use_nvfp4_cache(launch_rows=32)
        self._check(list(range(len(self.lens))), self.lens, tol=8e-2)


@unittest.skipUnless(_has_sdsa(), "needs SM100 and FlashInfer >= 0.7.4 (sdsa)")
class TestSdsaFusedExtendSelect(CustomTestCase):
    """The fused extend selector picks each row's exact top-k keys, up to keys
    tied at the top-k-th score, by the indexer's own scores."""

    def setUp(self):
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes

        torch.manual_seed(0)
        # (cached keys, new rows): rows under top-k keys, rows crossing it, a
        # long context past a tile of rows, and a single row.
        self.spans = [(0, 5), (2040, 20), (30000, 130), (9000, 1)]
        self.seq_lens = [p + n for p, n in self.spans]
        pages = [-(-n // PAGE) for n in self.seq_lens]
        # Shuffled pages, page 0 unused; requests at rows 0.. of the page table.
        order = (torch.randperm(sum(pages)) + 1).to(torch.int32)
        self.page_table = torch.zeros(len(pages), max(pages), dtype=torch.int32)
        for r, n in enumerate(pages):
            self.page_table[r, :n], order = order[:n], order[n:]
        self.page_table = self.page_table.cuda()
        num_pages = sum(pages) + 1
        self.keys = torch.zeros(
            num_pages, PAGE, INDEX_DIM // 2, dtype=torch.uint8, device="cuda"
        )
        self.scales = torch.zeros(
            num_pages, PAGE, INDEX_DIM // 16, dtype=torch.float8_e4m3fn, device="cuda"
        )
        rows = sum(n for _, n in self.spans)
        self.index_q = torch.randn(rows, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
        # The keys, and the queries in plain rows for the dense reference.
        self.query = torch.empty(rows, INDEX_DIM // 2, dtype=torch.uint8, device="cuda")
        self.query_scales = torch.empty(
            rows, INDEX_DIM // 16, dtype=torch.float8_e4m3fn, device="cuda"
        )
        self._quantize(
            torch.randn(
                num_pages * PAGE, INDEX_DIM, device="cuda", dtype=torch.bfloat16
            ),
            self.index_q,
            torch.arange(rows, device="cuda"),
            self.query,
            self.query_scales,
        )
        self.workspace = torch.zeros(
            workspace_bytes() // 4, dtype=torch.int32, device="cuda"
        )

    def _quantize(self, keys, queries, query_rows, packed, query_scales):
        from flashinfer.sdsa import quantize_write_index_qk_nvfp4

        quantize_write_index_qk_nvfp4(
            keys,
            torch.arange(keys.shape[0], device="cuda"),
            queries,
            query_rows,
            key_cache=self.keys,
            key_scales=self.scales,
            packed_query=packed,
            query_scales=query_scales,
        )

    def _select(self) -> torch.Tensor:
        from sglang.srt.layers.attention.sdsa_backend import _SelectPlan

        plan = _SelectPlan.build(
            seq_lens=self.seq_lens,
            extend_lens=[n for _, n in self.spans],
            top_k=TOPK,
            index_head_dim=INDEX_DIM,
            generator=torch.Generator("cuda").manual_seed(0),
            device=torch.device("cuda"),
        )
        no_keys = self.index_q[:0]
        self._quantize(
            no_keys, self.index_q, plan.token_rows, plan.query, plan.query_scales
        )
        return plan.select(
            key_cache=self.keys,
            key_scales=self.scales,
            page_table=self.page_table,
            topk_workspace=self.workspace,
        )

    def _check(self, positions):
        from flashinfer.sdsa import indexer_scores

        def scales(x, row):
            return None if x is None else x[row : row + 1]

        row = 0
        for request, (cached, new) in enumerate(self.spans):
            for i in range(new):
                context = cached + i + 1
                scores = torch.empty(1, -(-context // PAGE) * PAGE, device="cuda")
                indexer_scores(
                    self.query[row : row + 1],
                    self.keys,
                    self.page_table,
                    torch.tensor([context], dtype=torch.int32, device="cuda"),
                    requests=torch.tensor([request], dtype=torch.int32, device="cuda"),
                    scores=scores,
                    query_scales=scales(self.query_scales, row),
                    key_scales=self.scales,
                )
                scores = scores[0, :context]
                picked = positions[row]
                n = min(TOPK, context)
                kth = scores.topk(n).values[-1]
                keys_picked = picked[:n].long()
                msg = f"row {row} (request {request}, {context} keys)"
                # n distinct keys of the row, -1 after them.
                self.assertTrue((picked[n:] == -1).all(), msg)
                self.assertEqual(keys_picked.unique().numel(), n, msg)
                self.assertTrue((keys_picked < context).all(), msg)
                # Each at least the k-th score, and every key above it picked.
                self.assertTrue((scores[keys_picked] >= kth).all(), msg)
                self.assertEqual(
                    (scores[keys_picked] > kth).sum(), (scores > kth).sum(), msg
                )
                row += 1

    def test_matches_dense_top_k(self):
        self._check(self._select())

    def test_rows_that_miss_are_swept_again(self):
        # A threshold at the largest sample leaves rows short of top-k; one at
        # the 400th overflows a capacity of top-k - 1 candidates. Either way the
        # select sweeps the row again at its own top-k-th score.
        for rank in (1, 400):
            with (
                self.subTest(rank=rank),
                patch(
                    "sglang.srt.layers.attention.sdsa_backend._RANK_AND_CAPACITY",
                    {TOPK: (rank, TOPK - 1)},
                ),
            ):
                self._check(self._select())


@unittest.skipUnless(_has_sdsa(), "needs SM100 and FlashInfer >= 0.7.4 (sdsa)")
class TestSdsaFusedExtendSelectBf16(TestSdsaFusedExtendSelect):
    """The same, over BF16 index keys (no scales)."""

    def setUp(self):
        super().setUp()
        self.keys = torch.randn(
            self.keys.shape[0], PAGE, INDEX_DIM, device="cuda", dtype=torch.bfloat16
        )
        self.scales = self.query_scales = None
        self.query = self.index_q

    def _select(self) -> torch.Tensor:
        from sglang.srt.layers.attention.sdsa_backend import _SelectPlan

        plan = _SelectPlan.build(
            seq_lens=self.seq_lens,
            extend_lens=[n for _, n in self.spans],
            top_k=TOPK,
            index_head_dim=INDEX_DIM,
            generator=torch.Generator("cuda").manual_seed(0),
            device=torch.device("cuda"),
            nvfp4=False,
        )
        plan.query.index_copy_(0, plan.token_rows, self.index_q)
        return plan.select(
            key_cache=self.keys,
            key_scales=None,
            page_table=self.page_table,
            topk_workspace=self.workspace,
        )


if __name__ == "__main__":
    unittest.main()
