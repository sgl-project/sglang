"""dsa_verify_input_pack against the launches it replaces, bit for bit."""

import unittest

import torch

from sglang.kernels.ops.attention.dsa.transform_index import (
    transform_index_page_table_prefill,
)
from sglang.kernels.ops.attention.dsa.verify_input_pack import (
    bf16_cast_table,
    dsa_verify_input_pack,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

# GLM-5.3-Flash at TP4: 16 heads of a 512-wide NoPE latent, 6 verify rows per
# request, index_topk 2048 plus up to index_kpool - 1 = 3 open-tail tokens.
HEADS, DIM, DRAFT_TOKENS = 16, 512, 6
KPOOL_TOPK = 2051
INDEX_BLOCK = 64
# around one token, the 64-token page, the top-k and k-pool widths, the
# index_topk * index_kpool pooling bound, and long prefixes
CONTEXTS = [1, 63, 64, 65, 2047, 2048, 2049, 2051, 2052, 8191, 8192, 8193, 70000]
LONG_CONTEXT = 200000


def _bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


def _separate_launches(q, topk_indices, page_table, extend_lens, cu_seqlens_q, dtype):
    """forward_extend's PAGED transform, _forward_tilelang's padding and
    tilelang_sparse_fwd's query cast, as a target-verify layer runs them."""
    table = transform_index_page_table_prefill(
        page_table=page_table,
        topk_indices=topk_indices,
        extend_lens_cpu=extend_lens,
        page_size=1,
        output_num_tokens=q.shape[0],
        page_table_is_expanded=True,
        cu_seqlens_q=cu_seqlens_q,
    )
    padding = (-table.shape[-1]) % INDEX_BLOCK
    if padding:
        table = torch.cat(
            (table, table.new_full((*table.shape[:-1], padding), -1)), dim=-1
        )
    return q.to(dtype), table


def _heads_first(q):
    """The same query as a rows-first view of a contiguous [heads, rows, dim]
    tensor, the layout the absorbed query has in serving."""
    return q.transpose(0, 1).contiguous().transpose(0, 1)


def _verify_inputs(rows, context, topk=KPOOL_TOPK, heads=HEADS, dim=DIM):
    """Query rows over one expanded page table. Row r sees context - rows + 1 + r
    tokens, selects up to topk of them and leaves the rest -1."""
    q = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    page_table = torch.randint(
        0, 2**31 - 1, (rows, context), device="cuda", dtype=torch.int32
    )
    topk_indices = torch.full((rows, topk), -1, device="cuda", dtype=torch.int32)
    for r in range(rows):
        visible = max(context - rows + 1 + r, 1)
        count = min(visible, topk)
        topk_indices[r, :count] = torch.randperm(visible, device="cuda")[:count].int()
        # the first and the last visible token
        topk_indices[r, 0] = visible - 1
        if count > 1:
            topk_indices[r, count - 1] = 0
    # holes inside the live prefix, as an indexer that drops a candidate leaves
    topk_indices[:, 5::97] = -1
    cu_seqlens_q = torch.arange(rows + 1, device="cuda", dtype=torch.int32)
    return q, topk_indices, page_table, cu_seqlens_q


@unittest.skipUnless(torch.cuda.is_available(), "GPU required")
class TestDsaVerifyInputPack(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.table = bf16_cast_table("cuda", fp8_dtype)

    def tearDown(self):
        torch.cuda.empty_cache()

    def _assert_matches(self, q, topk_indices, page_table, cu_seqlens_q, extend_lens):
        want_q, want_table = _separate_launches(
            q, topk_indices, page_table, extend_lens, cu_seqlens_q, fp8_dtype
        )
        got_q, got_table = dsa_verify_input_pack(
            q, topk_indices, page_table, cu_seqlens_q, self.table, fp8_dtype
        )
        self.assertTrue(got_q.is_contiguous() and got_table.is_contiguous())
        self.assertTrue(_bytes_equal(got_q, want_q))
        self.assertTrue(_bytes_equal(got_table, want_table))
        return got_q, got_table

    def test_cast_table_is_built_once(self):
        self.assertEqual(self.table.shape, (65536,))
        self.assertEqual(self.table.dtype, torch.uint8)
        self.assertIs(bf16_cast_table(torch.device("cuda"), fp8_dtype), self.table)
        self.assertIs(bf16_cast_table(self.table.device, fp8_dtype), self.table)

    def test_every_bf16_pattern_casts_as_torch(self):
        """Signed zeros, subnormals, values past the FP8 range, infinities and
        NaN payloads included: 8 * 16 * 512 elements are the 65,536 patterns."""
        for dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            with self.subTest(dtype=dtype):
                table = bf16_cast_table("cuda", dtype)
                bits = torch.arange(65536, device="cuda", dtype=torch.int32)
                # bit patterns 0x8000.. as the negative int16 that holds them
                bits = torch.where(bits >= 32768, bits - 65536, bits).to(torch.int16)
                q = bits.view(torch.bfloat16).view(8, HEADS, DIM)
                # a different order, so position and bit pattern do not coincide
                q = q.flip(0).contiguous()
                _, topk_indices, page_table, cu_seqlens_q = _verify_inputs(8, 4096)
                got_q, _ = dsa_verify_input_pack(
                    q, topk_indices, page_table, cu_seqlens_q, table, dtype
                )
                self.assertTrue(_bytes_equal(got_q, q.to(dtype)))
                # the same patterns through a heads-first view
                q_view = _heads_first(q)
                got_q, _ = dsa_verify_input_pack(
                    q_view, topk_indices, page_table, cu_seqlens_q, table, dtype
                )
                self.assertTrue(got_q.is_contiguous())
                self.assertTrue(_bytes_equal(got_q, q.to(dtype)))

    def test_matches_separate_launches_b1_to_b3(self):
        for requests in (1, 2, 3):
            rows = requests * DRAFT_TOKENS
            for context in CONTEXTS:
                with self.subTest(requests=requests, context=context):
                    q, topk_indices, page_table, cu_seqlens_q = _verify_inputs(
                        rows, context
                    )
                    # eager metadata: one entry per request
                    _, table = self._assert_matches(
                        q,
                        topk_indices,
                        page_table,
                        cu_seqlens_q,
                        [DRAFT_TOKENS] * requests,
                    )
                    # CUDA-graph metadata: one entry per row
                    self._assert_matches(
                        q, topk_indices, page_table, cu_seqlens_q, [1] * rows
                    )
                    self.assertEqual(table.shape, (rows, 2112))
                    self.assertEqual(table.dtype, torch.int32)
                    self.assertTrue(torch.all(table[:, KPOOL_TOPK:] == -1))

    def test_long_prefix(self):
        for requests in (1, 3):
            with self.subTest(requests=requests):
                self._assert_matches(
                    *_verify_inputs(requests * DRAFT_TOKENS, LONG_CONTEXT),
                    [DRAFT_TOKENS] * requests,
                )

    def test_other_shapes(self):
        """Nothing in the kernel is tied to 2051 columns, 16 heads or 6 rows."""
        for rows, topk, heads, dim in (
            (6, 2048, 16, 512),  # no k-pool tail: already a multiple of 64
            (6, 2112, 16, 512),
            (6, 2113, 16, 512),
            (6, 1, 16, 512),
            (6, 64, 8, 512),
            (5, 257, 16, 256),
            (1, KPOOL_TOPK, 32, 512),
            (36, KPOOL_TOPK, 16, 512),
            (288, KPOOL_TOPK, 16, 512),  # 48 requests
            # 96 requests, the largest batch the dispatch packs
            (576, KPOOL_TOPK, 16, 512),
            (7, 300, 3, 37),  # a query that does not fill its last block
        ):
            with self.subTest(rows=rows, topk=topk, heads=heads, dim=dim):
                _, table = self._assert_matches(
                    *_verify_inputs(rows, 5000, topk=topk, heads=heads, dim=dim),
                    [1] * rows,
                )
                self.assertEqual(table.shape[1], -(-topk // 64) * 64)

    def test_empty_and_full_rows(self):
        rows = 2 * DRAFT_TOKENS
        q, topk_indices, page_table, cu_seqlens_q = _verify_inputs(rows, 4096)
        topk_indices[1] = -1
        topk_indices[2] = torch.randint(
            0, 4096, (KPOOL_TOPK,), device="cuda", dtype=torch.int32
        )
        topk_indices[3, :] = -1
        topk_indices[3, -1] = 4095
        _, table = self._assert_matches(
            q, topk_indices, page_table, cu_seqlens_q, [DRAFT_TOKENS] * 2
        )
        self.assertTrue(torch.all(table[1] == -1))
        self.assertTrue(torch.all(table[2, :KPOOL_TOPK] >= 0))
        self.assertEqual(table[3, KPOOL_TOPK - 1].item(), page_table[3, 4095].item())

    def test_rows_past_the_last_live_row_select_nothing(self):
        """Rows the transform masks: those at or after cu_seqlens_q[-1], which
        the kernel reads on the device."""
        rows = 3 * DRAFT_TOKENS
        for real_rows in (0, 1, DRAFT_TOKENS, rows - 1):
            with self.subTest(real_rows=real_rows):
                q, topk_indices, page_table, _ = _verify_inputs(rows, 3000)
                cu_seqlens_q = torch.arange(
                    real_rows + 1, device="cuda", dtype=torch.int32
                )
                want_q, want_table = _separate_launches(
                    q,
                    topk_indices,
                    page_table,
                    [1] * real_rows,
                    cu_seqlens_q,
                    fp8_dtype,
                )
                got_q, got_table = dsa_verify_input_pack(
                    q, topk_indices, page_table, cu_seqlens_q, self.table, fp8_dtype
                )
                self.assertTrue(_bytes_equal(got_q, want_q))
                self.assertTrue(_bytes_equal(got_table, want_table))
                self.assertTrue(torch.all(got_table[real_rows:] == -1))

    def test_strided_tables(self):
        """The CUDA-graph page table is the leading rows of a wider buffer, and
        the indexer may hand over a view."""
        rows = 2 * DRAFT_TOKENS
        q, topk_indices, page_table, cu_seqlens_q = _verify_inputs(rows, 6000)

        wide_pages = torch.randint(
            0, 2**31 - 1, (2 * rows + 4, 8192), device="cuda", dtype=torch.int32
        )
        wide_pages[:rows, :6000] = page_table
        self._assert_matches(
            q, topk_indices, wide_pages[:rows], cu_seqlens_q, [1] * rows
        )
        wide_pages[::2][:rows, :6000] = page_table
        self._assert_matches(
            q, topk_indices, wide_pages[::2][:rows, :6000], cu_seqlens_q, [1] * rows
        )

        wide_topk = torch.full(
            (2 * rows, 2 * KPOOL_TOPK + 7), -7, device="cuda", dtype=torch.int32
        )
        wide_topk[::2, 3 : 3 + 2 * KPOOL_TOPK : 2] = topk_indices
        view = wide_topk[::2, 3 : 3 + 2 * KPOOL_TOPK : 2]
        self.assertFalse(view.is_contiguous())
        self._assert_matches(q, view, page_table, cu_seqlens_q, [1] * rows)

    def test_query_views(self):
        """The absorbed query reaches forward_extend as a rows-first view of a
        [heads, rows, dim] tensor; any other dense view is read through its
        strides as well."""
        for requests in (1, 3, 48):
            rows = requests * DRAFT_TOKENS
            q, topk_indices, page_table, cu_seqlens_q = _verify_inputs(rows, 6000)
            wide = torch.randn(
                2 * rows + 3, HEADS, 2 * DIM, device="cuda", dtype=torch.bfloat16
            )
            views = {
                "heads first": _heads_first(q),
                "dim first": q.permute(2, 0, 1).contiguous().permute(1, 2, 0),
                "every other element": wide[:rows, :, ::2],
                "every other row": wide[1::2, :, :DIM][:rows],
                "offset rows": wide[3 : 3 + rows, :, DIM:],
            }
            for name, view in views.items():
                with self.subTest(requests=requests, view=name):
                    self.assertFalse(view.is_contiguous())
                    self.assertEqual(view.shape, q.shape)
                    got_q, _ = self._assert_matches(
                        view, topk_indices, page_table, cu_seqlens_q, [1] * rows
                    )
                    self.assertTrue(
                        _bytes_equal(got_q, view.contiguous().to(fp8_dtype))
                    )

    def test_inputs_are_not_modified(self):
        q, topk_indices, page_table, cu_seqlens_q = _verify_inputs(DRAFT_TOKENS, 3000)
        before = [t.clone() for t in (q, topk_indices, page_table, cu_seqlens_q)]
        table_before = self.table.clone()
        dsa_verify_input_pack(
            q, topk_indices, page_table, cu_seqlens_q, self.table, fp8_dtype
        )
        for tensor, saved in zip(
            (q, topk_indices, page_table, cu_seqlens_q), before, strict=True
        ):
            self.assertTrue(_bytes_equal(tensor, saved))
        self.assertTrue(torch.equal(self.table, table_before))

    def test_cuda_graph_replay_matches_eager(self):
        """Captured once per batch size, replayed over inputs rewritten in
        place, as the decode graph runner rewrites its metadata buffers."""
        for requests, heads_first in ((1, False), (2, False), (3, False), (2, True)):
            rows = requests * DRAFT_TOKENS
            with self.subTest(requests=requests, heads_first=heads_first):
                q, topk_indices, page_table, cu_seqlens_q = _verify_inputs(rows, 9000)
                if heads_first:
                    q = _heads_first(q)
                # compile outside the capture
                dsa_verify_input_pack(
                    q, topk_indices, page_table, cu_seqlens_q, self.table, fp8_dtype
                )
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    got_q, got_table = dsa_verify_input_pack(
                        q, topk_indices, page_table, cu_seqlens_q, self.table, fp8_dtype
                    )
                for step, context in enumerate((9000, 1, 2051, 70)):
                    new_q, new_topk, new_pages, _ = _verify_inputs(rows, context)
                    q.copy_(new_q)
                    topk_indices.copy_(new_topk)
                    page_table.zero_()
                    page_table[:, :context] = new_pages
                    graph.replay()
                    torch.cuda.synchronize()
                    want_q, want_table = _separate_launches(
                        q, topk_indices, page_table, [1] * rows, cu_seqlens_q, fp8_dtype
                    )
                    self.assertTrue(_bytes_equal(got_q, want_q), f"{step=}")
                    self.assertTrue(_bytes_equal(got_table, want_table), f"{step=}")


if __name__ == "__main__":
    unittest.main()
