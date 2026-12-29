import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsa import metadata as dsa_metadata
from sglang.kernels.ops.attention.dsa.metadata import (
    fused_dsa_decode_metadata,
    fused_dsa_draft_extend_metadata,
    fused_dsa_target_verify_metadata,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-large-amd")


def _cu_seqlens(seqlens: torch.Tensor) -> torch.Tensor:
    out = torch.empty(seqlens.numel() + 1, dtype=torch.int32, device=seqlens.device)
    out[:1].zero_()
    out[1:].copy_(torch.cumsum(seqlens.to(torch.int32), dim=0, dtype=torch.int32))
    return out


def _dsa_seqlens(seqlens: torch.Tensor, topk: int) -> torch.Tensor:
    return torch.minimum(
        seqlens.to(torch.int32), torch.tensor(topk, device=seqlens.device)
    )


def _real_page_table(
    page_table_1: torch.Tensor, physical_page_size: int
) -> torch.Tensor:
    if physical_page_size == 1:
        return page_table_1
    return page_table_1[:, ::physical_page_size] // physical_page_size


def _make_req_to_token(
    pool_size: int, max_len: int, device: torch.device
) -> torch.Tensor:
    # Row-dependent values catch accidental row reuse, while monotonic columns make
    # real-page-table checks easy to reason about.
    cols = torch.arange(max_len, dtype=torch.int32, device=device)
    rows = torch.arange(pool_size, dtype=torch.int32, device=device).view(-1, 1)
    return rows * (max_len + 17) + cols


def _assert_equal(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)


def _v2p_reference(vals: torch.Tensor, v2p, physical_page_size: int) -> torch.Tensor:
    if v2p is None:
        return vals.to(torch.int32)
    vals_i64 = vals.to(torch.int64)
    page = vals_i64 // physical_page_size
    keep = (vals_i64 >= 0) & (page < v2p.shape[0])
    phys = v2p[torch.where(keep, page, torch.zeros_like(page))]
    ids = (phys * physical_page_size + vals_i64 % physical_page_size).clamp(min=0)
    return torch.where(keep, ids, torch.zeros_like(ids)).to(torch.int32)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestDSAMetadataKernels(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda")

    def _check_decode(
        self,
        seq_lens_values,
        *,
        max_len: int,
        dsa_index_topk: int,
        physical_page_size: int,
    ):
        bs = len(seq_lens_values)
        pool_size = max(bs + 3, 8)
        seq_lens = torch.tensor(seq_lens_values, dtype=torch.int64, device=self.device)
        req_pool_indices = torch.arange(bs, dtype=torch.int64, device=self.device) * 2
        req_to_token = _make_req_to_token(pool_size * 2, max_len, self.device)

        cache_seqlens = torch.empty(bs, dtype=torch.int32, device=self.device)
        cu_seqlens_k = torch.empty(bs + 1, dtype=torch.int32, device=self.device)
        page_table_1 = torch.empty((bs, max_len), dtype=torch.int32, device=self.device)
        dsa_cache_seqlens = torch.empty(bs, dtype=torch.int32, device=self.device)
        dsa_cu_seqlens_k = torch.empty(bs + 1, dtype=torch.int32, device=self.device)
        real_page_table = (
            torch.empty(
                (bs, (max_len + physical_page_size - 1) // physical_page_size),
                dtype=torch.int32,
                device=self.device,
            )
            if physical_page_size > 1
            else page_table_1
        )

        fused_dsa_decode_metadata(
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            req_to_token=req_to_token,
            cache_seqlens=cache_seqlens,
            cu_seqlens_k=cu_seqlens_k,
            page_table_1=page_table_1,
            dsa_cache_seqlens=dsa_cache_seqlens,
            dsa_cu_seqlens_k=dsa_cu_seqlens_k,
            real_page_table=real_page_table,
            bs=bs,
            max_len=max_len,
            dsa_index_topk=dsa_index_topk,
            physical_page_size=physical_page_size,
        )

        expected_cache = seq_lens.to(torch.int32)
        expected_page_table = req_to_token[req_pool_indices, :max_len].contiguous()
        expected_dsa = _dsa_seqlens(expected_cache, dsa_index_topk)

        # Compare only the live prefix [:seq_len]: whole blocks starting past
        # the kv length are skipped (keep stale values), while the last
        # partially live block still writes lanes past it -- the tail is
        # unspecified either way, and consumers never read past cache_seqlens.
        cols = torch.arange(max_len, dtype=torch.int32, device=self.device)
        live_mask = cols.view(1, -1) < expected_cache.view(-1, 1)

        _assert_equal(cache_seqlens, expected_cache, "decode cache_seqlens")
        _assert_equal(cu_seqlens_k, _cu_seqlens(expected_cache), "decode cu_seqlens_k")
        _assert_equal(
            page_table_1[live_mask],
            expected_page_table[live_mask],
            "decode page_table_1 (live [:seq_len] prefix)",
        )
        _assert_equal(dsa_cache_seqlens, expected_dsa, "decode dsa_cache_seqlens")
        _assert_equal(
            dsa_cu_seqlens_k, _cu_seqlens(expected_dsa), "decode dsa_cu_seqlens_k"
        )
        if physical_page_size > 1:
            real_width = real_page_table.shape[1]
            real_cols = torch.arange(real_width, dtype=torch.int32, device=self.device)
            real_live_mask = (
                real_cols.view(1, -1) * physical_page_size
            ) < expected_cache.view(-1, 1)
            expected_real = _real_page_table(expected_page_table, physical_page_size)
            _assert_equal(
                real_page_table[real_live_mask],
                expected_real[real_live_mask],
                "decode real_page_table (live [:seq_len] prefix)",
            )

    def _check_target_verify(
        self,
        seq_lens_values,
        *,
        max_seqlen_k: int,
        dsa_index_topk: int,
        physical_page_size: int,
        next_n: int,
        fill_ctx_lens: bool,
    ):
        bs = len(seq_lens_values)
        expanded_size = bs * next_n
        pool_size = max(bs + 5, 8)
        seq_lens = torch.tensor(seq_lens_values, dtype=torch.int64, device=self.device)
        req_pool_indices = torch.arange(bs, dtype=torch.int64, device=self.device) + 1
        req_to_token = _make_req_to_token(pool_size + 2, max_seqlen_k, self.device)

        cache_seqlens = torch.empty(bs, dtype=torch.int32, device=self.device)
        cu_seqlens_k = torch.empty(bs + 1, dtype=torch.int32, device=self.device)
        page_table_1 = torch.empty(
            (expanded_size, max_seqlen_k), dtype=torch.int32, device=self.device
        )
        seqlens_expanded = torch.empty(
            expanded_size, dtype=torch.int32, device=self.device
        )
        dsa_cache_seqlens = torch.empty(
            expanded_size, dtype=torch.int32, device=self.device
        )
        dsa_cu_seqlens_k = torch.empty(
            expanded_size + 1, dtype=torch.int32, device=self.device
        )
        real_page_table = (
            torch.empty(
                (
                    expanded_size,
                    (max_seqlen_k + physical_page_size - 1) // physical_page_size,
                ),
                dtype=torch.int32,
                device=self.device,
            )
            if physical_page_size > 1
            else page_table_1
        )
        paged_mqa_ctx_lens_2d = (
            torch.empty((bs, next_n), dtype=torch.int32, device=self.device)
            if fill_ctx_lens
            else None
        )

        fused_dsa_target_verify_metadata(
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            req_to_token=req_to_token,
            cache_seqlens=cache_seqlens,
            cu_seqlens_k=cu_seqlens_k,
            page_table_1=page_table_1,
            seqlens_expanded=seqlens_expanded,
            dsa_cache_seqlens=dsa_cache_seqlens,
            dsa_cu_seqlens_k=dsa_cu_seqlens_k,
            real_page_table=real_page_table,
            bs=bs,
            max_seqlen_k=max_seqlen_k,
            dsa_index_topk=dsa_index_topk,
            physical_page_size=physical_page_size,
            next_n=next_n,
            paged_mqa_ctx_lens_2d=paged_mqa_ctx_lens_2d,
        )

        expected_cache = (seq_lens + next_n).to(torch.int32)
        base_page_table = req_to_token[req_pool_indices, :max_seqlen_k].contiguous()
        expected_page_table = torch.repeat_interleave(
            base_page_table, repeats=next_n, dim=0
        ).contiguous()
        draft_offsets = torch.arange(next_n, dtype=torch.int32, device=self.device)
        expected_expanded = seq_lens.to(torch.int32).view(-1, 1) + draft_offsets + 1
        expected_expanded = expected_expanded.reshape(-1).contiguous()
        expected_dsa = _dsa_seqlens(expected_expanded, dsa_index_topk)

        # Compare only the live prefix [:seq_len + next_n] per expanded row:
        # whole blocks starting past the kv length are skipped, the last
        # partially live block may still write past it -- the tail is
        # unspecified, and consumers never read past cache_seqlens.
        row_kv_lens = torch.repeat_interleave(expected_cache, next_n)
        cols = torch.arange(max_seqlen_k, dtype=torch.int32, device=self.device)
        live_mask = cols.view(1, -1) < row_kv_lens.view(-1, 1)

        _assert_equal(cache_seqlens, expected_cache, "target cache_seqlens")
        _assert_equal(cu_seqlens_k, _cu_seqlens(expected_cache), "target cu_seqlens_k")
        _assert_equal(
            page_table_1[live_mask],
            expected_page_table[live_mask],
            "target page_table_1 (live [:seq_len + next_n] prefix)",
        )
        _assert_equal(seqlens_expanded, expected_expanded, "target seqlens_expanded")
        _assert_equal(dsa_cache_seqlens, expected_dsa, "target dsa_cache_seqlens")
        _assert_equal(
            dsa_cu_seqlens_k, _cu_seqlens(expected_dsa), "target dsa_cu_seqlens_k"
        )
        if physical_page_size > 1:
            real_width = real_page_table.shape[1]
            real_cols = torch.arange(real_width, dtype=torch.int32, device=self.device)
            real_live_mask = (
                real_cols.view(1, -1) * physical_page_size
            ) < row_kv_lens.view(-1, 1)
            expected_real = _real_page_table(expected_page_table, physical_page_size)
            _assert_equal(
                real_page_table[real_live_mask],
                expected_real[real_live_mask],
                "target real_page_table (live [:seq_len + next_n] prefix)",
            )
        if fill_ctx_lens:
            expected_ctx = expected_cache.view(bs, 1).expand(bs, next_n).contiguous()
            _assert_equal(
                paged_mqa_ctx_lens_2d, expected_ctx, "target paged_mqa_ctx_lens_2d"
            )

    def _check_draft_extend(
        self,
        seq_lens_values,
        extend_seq_lens_values,
        *,
        max_seqlen_k: int,
        dsa_index_topk: int,
        physical_page_size: int,
        max_extend_len: int,
        max_total_len: int,
        static_extend_len: bool,
    ):
        bs = len(seq_lens_values)
        total_len = sum(extend_seq_lens_values)
        pool_size = max(bs + 4, 8)
        seq_lens = torch.tensor(seq_lens_values, dtype=torch.int64, device=self.device)
        extend_seq_lens = torch.tensor(
            extend_seq_lens_values, dtype=torch.int32, device=self.device
        )
        req_pool_indices = torch.arange(bs, dtype=torch.int64, device=self.device) + 2
        req_to_token = _make_req_to_token(pool_size + 4, max_seqlen_k, self.device)

        cache_seqlens = torch.empty(bs, dtype=torch.int32, device=self.device)
        cu_seqlens_k = torch.empty(bs + 1, dtype=torch.int32, device=self.device)
        page_table_1 = torch.empty(
            (max_total_len, max_seqlen_k), dtype=torch.int32, device=self.device
        )
        seqlens_expanded = torch.empty(
            max_total_len, dtype=torch.int32, device=self.device
        )
        dsa_cache_seqlens = torch.empty(
            max_total_len, dtype=torch.int32, device=self.device
        )
        dsa_cu_seqlens_k = torch.empty(
            max_total_len + 1, dtype=torch.int32, device=self.device
        )
        real_page_table = (
            torch.empty(
                (
                    max_total_len,
                    (max_seqlen_k + physical_page_size - 1) // physical_page_size,
                ),
                dtype=torch.int32,
                device=self.device,
            )
            if physical_page_size > 1
            else page_table_1
        )

        fused_dsa_draft_extend_metadata(
            seq_lens=seq_lens,
            extend_seq_lens=extend_seq_lens,
            req_pool_indices=req_pool_indices,
            req_to_token=req_to_token,
            cache_seqlens=cache_seqlens,
            cu_seqlens_k=cu_seqlens_k,
            page_table_1=page_table_1,
            seqlens_expanded=seqlens_expanded,
            dsa_cache_seqlens=dsa_cache_seqlens,
            dsa_cu_seqlens_k=dsa_cu_seqlens_k,
            real_page_table=real_page_table,
            bs=bs,
            total_len=total_len,
            max_seqlen_k=max_seqlen_k,
            dsa_index_topk=dsa_index_topk,
            physical_page_size=physical_page_size,
            max_extend_len=max_extend_len,
            max_total_len=max_total_len,
            static_extend_len=static_extend_len,
        )

        expected_cache = seq_lens.to(torch.int32)
        base_page_table = req_to_token[req_pool_indices, :max_seqlen_k].contiguous()
        expected_page_table = torch.repeat_interleave(
            base_page_table, repeats=extend_seq_lens, dim=0
        ).contiguous()
        expanded_parts = []
        for seq_len, qo_len in zip(seq_lens, extend_seq_lens, strict=True):
            expanded_parts.append(
                torch.arange(
                    seq_len.item() - qo_len.item() + 1,
                    seq_len.item() + 1,
                    dtype=torch.int32,
                    device=self.device,
                )
            )
        expected_expanded = (
            torch.cat(expanded_parts, dim=0)
            if expanded_parts
            else torch.empty(0, dtype=torch.int32, device=self.device)
        )
        expected_dsa = _dsa_seqlens(expected_expanded, dsa_index_topk)

        # Compare only the live prefix [:kv_len]: whole blocks starting past
        # kv_len are skipped, the last partially live block may still write
        # past it -- the tail is unspecified, and consumers never read past
        # cache_seqlens. All expanded rows of a request share its kv length.
        row_kv_lens = torch.repeat_interleave(seq_lens.to(torch.int32), extend_seq_lens)
        cols = torch.arange(max_seqlen_k, dtype=torch.int32, device=self.device)
        live_mask = cols.view(1, -1) < row_kv_lens.view(-1, 1)

        _assert_equal(cache_seqlens, expected_cache, "draft cache_seqlens")
        _assert_equal(cu_seqlens_k, _cu_seqlens(expected_cache), "draft cu_seqlens_k")
        _assert_equal(
            page_table_1[:total_len][live_mask],
            expected_page_table[live_mask],
            "draft page_table_1 (live [:kv_len] prefix)",
        )
        _assert_equal(
            seqlens_expanded[:total_len], expected_expanded, "draft seqlens_expanded"
        )
        _assert_equal(
            dsa_cache_seqlens[:total_len], expected_dsa, "draft dsa_cache_seqlens"
        )
        _assert_equal(
            dsa_cu_seqlens_k[: total_len + 1],
            _cu_seqlens(expected_dsa),
            "draft dsa_cu_seqlens_k",
        )
        if physical_page_size > 1:
            # Real-page column real_col maps to source column real_col*physical_page_size.
            real_width = real_page_table.shape[1]
            real_cols = torch.arange(real_width, dtype=torch.int32, device=self.device)
            real_live_mask = (
                real_cols.view(1, -1) * physical_page_size
            ) < row_kv_lens.view(-1, 1)
            expected_real = _real_page_table(expected_page_table, physical_page_size)
            _assert_equal(
                real_page_table[:total_len][real_live_mask],
                expected_real[real_live_mask],
                "draft real_page_table (live [:kv_len] prefix)",
            )

    def test_decode_matches_eager_reference(self):
        for physical_page_size in (1, 64):
            with self.subTest(physical_page_size=physical_page_size):
                self._check_decode(
                    [1, 7, 65, 513],
                    max_len=769,
                    dsa_index_topk=64,
                    physical_page_size=physical_page_size,
                )

    def test_target_verify_matches_eager_reference(self):
        for physical_page_size, fill_ctx_lens in ((1, False), (64, True)):
            with self.subTest(
                physical_page_size=physical_page_size, fill_ctx_lens=fill_ctx_lens
            ):
                self._check_target_verify(
                    [5, 63, 128],
                    max_seqlen_k=257,
                    dsa_index_topk=64,
                    physical_page_size=physical_page_size,
                    next_n=4,
                    fill_ctx_lens=fill_ctx_lens,
                )

    def test_target_verify_long_context_and_dcp_pages(self):
        for page_size in (1, 64, 512):
            with self.subTest(page_size=page_size):
                self._check_target_verify(
                    [0, 8193, 1048576 - 8],
                    max_seqlen_k=1048576,
                    dsa_index_topk=2048,
                    physical_page_size=page_size,
                    next_n=8,
                    fill_ctx_lens=True,
                )

    def test_draft_extend_static_width_matches_eager_reference(self):
        self._check_draft_extend(
            [16, 31, 80],
            [4, 4, 4],
            max_seqlen_k=193,
            dsa_index_topk=64,
            physical_page_size=1,
            max_extend_len=4,
            max_total_len=12,
            static_extend_len=True,
        )

    def test_draft_extend_variable_width_defensive_path(self):
        # The production draft-extend-v2 replay path uses static_extend_len=True.
        # Keep this case to guard the generic variable-width kernel branch.
        self._check_draft_extend(
            [12, 31, 80],
            [3, 5, 2],
            max_seqlen_k=193,
            dsa_index_topk=64,
            physical_page_size=64,
            max_extend_len=5,
            max_total_len=10,
            static_extend_len=False,
        )

    def test_draft_extend_partial_fill(self):
        self._check_draft_extend(
            [12, 31, 80],
            [3, 5, 2],
            max_seqlen_k=193,
            dsa_index_topk=64,
            physical_page_size=64,
            max_extend_len=5,
            max_total_len=16,
            static_extend_len=False,
        )

    def test_empty_batch(self):
        self._check_decode(
            [],
            max_len=8,
            dsa_index_topk=64,
            physical_page_size=64,
        )
        self._check_target_verify(
            [],
            max_seqlen_k=8,
            dsa_index_topk=64,
            physical_page_size=64,
            next_n=4,
            fill_ctx_lens=True,
        )
        self._check_draft_extend(
            [],
            [],
            max_seqlen_k=8,
            dsa_index_topk=64,
            physical_page_size=64,
            max_extend_len=1,
            max_total_len=0,
            static_extend_len=True,
        )

    def test_target_verify_programs_stride_over_row_blocks(self):
        """Few programs per row (48 requests x 8 draft rows) over many live
        column blocks of varying length, as in a large-batch verify."""
        seq_lens = (torch.arange(48, dtype=torch.int64) * 677 % 30000 + 1).tolist()
        self._check_target_verify(
            seq_lens,
            max_seqlen_k=32768,
            dsa_index_topk=2048,
            physical_page_size=512,
            next_n=8,
            fill_ctx_lens=False,
        )

    def test_large_shape_coverage(self):
        max_len = 1_000_003
        self._check_decode(
            [1_000_000, 999_983],
            max_len=max_len,
            dsa_index_topk=4096,
            physical_page_size=64,
        )
        self._check_target_verify(
            [1_000_000],
            max_seqlen_k=max_len,
            dsa_index_topk=4096,
            physical_page_size=64,
            next_n=2,
            fill_ctx_lens=True,
        )
        self._check_draft_extend(
            [1_000_000],
            [4],
            max_seqlen_k=max_len,
            dsa_index_topk=4096,
            physical_page_size=64,
            max_extend_len=4,
            max_total_len=4,
            static_extend_len=True,
        )

    def test_large_batch_coverage(self):
        bs = 16 * 1024
        seq_lens = (torch.arange(bs, dtype=torch.int64) % 257 + 1).tolist()
        self._check_decode(
            seq_lens,
            max_len=1,
            dsa_index_topk=64,
            physical_page_size=1,
        )
        self._check_target_verify(
            seq_lens,
            max_seqlen_k=1,
            dsa_index_topk=64,
            physical_page_size=1,
            next_n=1,
            fill_ctx_lens=False,
        )
        self._check_draft_extend(
            seq_lens,
            [1] * bs,
            max_seqlen_k=1,
            dsa_index_topk=64,
            physical_page_size=1,
            max_extend_len=1,
            max_total_len=bs,
            static_extend_len=True,
        )

    def test_decode_page_stepped_without_wide_table(self):
        dev = self.device
        i32 = dict(dtype=torch.int32, device=dev)
        seq_vals = [0, 1, 63, 64, 65, 8192, 8193, 16385, 20000]
        bs = len(seq_vals)
        seq_lens = torch.tensor(seq_vals, dtype=torch.int64, device=dev)
        req_pool_indices = torch.arange(bs, dtype=torch.int64, device=dev) * 2 + 1
        expected_cache = seq_lens.to(torch.int32)
        expected_dsa = _dsa_seqlens(expected_cache, 2048)

        for page_size, max_len in ((64, 0), (64, 130), (64, 16385), (512, 131073)):
            width = max(max_len, 1)
            req_to_token = _make_req_to_token(bs * 2 + 2, width, dev)
            num_v_pages = max(
                1, (int(req_to_token.max().item()) + page_size) // page_size
            )
            v2p_perm = (
                (torch.arange(num_v_pages, dtype=torch.int64, device=dev) * 7 + 3)
                % num_v_pages
            ).contiguous()
            n_pages = (width + page_size - 1) // page_size

            for v2p in (None, v2p_perm):
                with self.subTest(
                    page_size=page_size, max_len=max_len, has_v2p=v2p is not None
                ):
                    cache_seqlens = torch.empty(bs, **i32)
                    cu_seqlens_k = torch.empty(bs + 1, **i32)
                    dsa_cache_seqlens = torch.empty(bs, **i32)
                    dsa_cu_seqlens_k = torch.empty(bs + 1, **i32)
                    real_page_table = torch.full((bs, n_pages), -7, **i32)
                    grids = []
                    orig_kernel = dsa_metadata._fused_dsa_decode_metadata_kernel

                    class _GridSpy:
                        def __getitem__(self, grid):
                            grids.append(grid)
                            return orig_kernel[grid]

                    with mock.patch.object(
                        dsa_metadata, "_fused_dsa_decode_metadata_kernel", _GridSpy()
                    ):
                        fused_dsa_decode_metadata(
                            seq_lens=seq_lens,
                            req_pool_indices=req_pool_indices,
                            req_to_token=req_to_token,
                            cache_seqlens=cache_seqlens,
                            cu_seqlens_k=cu_seqlens_k,
                            page_table_1=None,
                            dsa_cache_seqlens=dsa_cache_seqlens,
                            dsa_cu_seqlens_k=dsa_cu_seqlens_k,
                            real_page_table=real_page_table,
                            bs=bs,
                            max_len=max_len,
                            dsa_index_topk=2048,
                            physical_page_size=page_size,
                            v2p=v2p,
                        )

                    unit_span = 128 * page_size
                    expected_blocks = (max_len + unit_span - 1) // unit_span
                    self.assertEqual(grids, [(1 + bs * expected_blocks,)])
                    _assert_equal(cache_seqlens, expected_cache, "cache_seqlens")
                    _assert_equal(
                        cu_seqlens_k, _cu_seqlens(expected_cache), "cu_seqlens_k"
                    )
                    _assert_equal(dsa_cache_seqlens, expected_dsa, "dsa_cache_seqlens")
                    _assert_equal(
                        dsa_cu_seqlens_k, _cu_seqlens(expected_dsa), "dsa_cu_seqlens_k"
                    )
                    if max_len == 0:
                        continue
                    live_len = torch.minimum(
                        expected_cache, torch.tensor(max_len, **i32)
                    )
                    pages = torch.arange(n_pages, dtype=torch.int64, device=dev)
                    live_pages = (pages.view(1, -1) * page_size) < live_len.view(-1, 1)
                    tok = req_to_token[req_pool_indices][:, pages * page_size]
                    expected_real = _v2p_reference(tok, v2p, page_size) // page_size
                    _assert_equal(
                        real_page_table[live_pages],
                        expected_real[live_pages],
                        "page-stepped real_page_table",
                    )

    def test_decode_int64_offset_no_overflow(self):
        # 2048 * 1_048_576 == 2**31 overflows signed int32 if req_idx stays int32.
        dev = self.device
        i32 = dict(dtype=torch.int32, device=dev)
        row_idx = 2048
        req_to_token = torch.empty(
            (row_idx + 1, 1_048_576), dtype=torch.uint8, device=dev
        )
        req_to_token[row_idx, :64] = 64
        req_to_token[row_idx, 64:128] = 192

        seq_lens = torch.tensor([128], dtype=torch.int64, device=dev)
        req_pool_indices = torch.tensor([row_idx], **i32)
        expected_real = torch.tensor([[1, 3]], **i32)
        expected_wide = torch.cat(
            [torch.full((1, 64), 64, **i32), torch.full((1, 64), 192, **i32)], dim=1
        )

        for with_wide in (False, True):
            with self.subTest(with_wide=with_wide):
                page_table_1 = torch.empty((1, 128), **i32) if with_wide else None
                real_page_table = torch.empty((1, 2), **i32)
                fused_dsa_decode_metadata(
                    seq_lens=seq_lens,
                    req_pool_indices=req_pool_indices,
                    req_to_token=req_to_token,
                    cache_seqlens=torch.empty(1, **i32),
                    cu_seqlens_k=torch.empty(2, **i32),
                    page_table_1=page_table_1,
                    dsa_cache_seqlens=torch.empty(1, **i32),
                    dsa_cu_seqlens_k=torch.empty(2, **i32),
                    real_page_table=real_page_table,
                    bs=1,
                    max_len=128,
                    dsa_index_topk=64,
                    physical_page_size=64,
                )
                _assert_equal(real_page_table, expected_real, "int64 real_page_table")
                if with_wide:
                    _assert_equal(page_table_1, expected_wide, "int64 page_table_1")
        del req_to_token


if __name__ == "__main__":
    unittest.main()
