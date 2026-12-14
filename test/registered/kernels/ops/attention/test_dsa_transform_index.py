import unittest
from unittest.mock import patch

import torch

import sglang.kernels.ops.attention.dsa.transform_index as transform_index_module
from sglang.kernels.ops.attention.dsa.transform_index import (
    transform_index_page_table_decode,
    transform_index_page_table_prefill,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.dsa_transform_index import (
    transform_index_page_table_prefill_ref,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=9, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=9, suite="base-b-test-1-gpu-small-amd-mi35x")

TOPK = 2048
# k-pool appends up to index_kpool - 1 open-tail tokens to index_topk, so the
# width the indexer hands over is not a power of two: 2048 + 4 - 1 for
# GLM-5.3-Flash. See get_dsa_mtp_topk_width() in srt/configs/model_config.py.
KPOOL_TOPK = 2051


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestDSATransformIndex(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda")

    def tearDown(self):
        torch.cuda.empty_cache()
        super().tearDown()

    def _make_page_table(self, rows: int, context_length: int) -> torch.Tensor:
        columns = torch.arange(context_length, dtype=torch.int32, device=self.device)
        row_bias = (
            torch.arange(rows, dtype=torch.int32, device=self.device).unsqueeze(1) * 17
        )
        return columns.unsqueeze(0) + row_bias

    def _make_topk(
        self, rows: int, context_length: int, topk_width: int = TOPK
    ) -> torch.Tensor:
        topk = (
            torch.arange(topk_width, dtype=torch.int64, device=self.device)
            .remainder(context_length)
            .repeat(rows, 1)
        )
        if rows > 0:
            topk[:, 0] = 0
            topk[:, 1] = context_length - 1
            topk[:, 257::257] = -1
        return topk

    def _expected(
        self,
        page_table: torch.Tensor,
        topk_indices: torch.Tensor,
        extend_lens_cpu: list[int],
        output_num_tokens: int,
        page_table_is_expanded: bool,
        topk_width: int = TOPK,
    ) -> torch.Tensor:
        real_num_tokens = sum(extend_lens_cpu)
        expected = torch.full(
            (output_num_tokens, topk_width),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        if real_num_tokens == 0:
            return expected

        if page_table_is_expanded:
            source_rows = page_table[:real_num_tokens]
        else:
            request_ids = torch.repeat_interleave(
                torch.arange(
                    len(extend_lens_cpu), dtype=torch.int64, device=self.device
                ),
                torch.tensor(extend_lens_cpu, dtype=torch.int64, device=self.device),
            )
            source_rows = page_table[request_ids]

        real_topk = topk_indices[:real_num_tokens]
        torch.gather(
            source_rows,
            dim=1,
            index=real_topk.clamp(min=0),
            out=expected[:real_num_tokens],
        )
        expected[:real_num_tokens][real_topk < 0] = -1
        return expected

    def _check_decode_case(
        self,
        batch_size: int,
        context_length: int,
        *,
        zero_row_stride: bool = False,
        provide_result: bool = False,
        topk_width: int = TOPK,
    ) -> None:
        if zero_row_stride:
            page_table = self._make_page_table(1, context_length).expand(batch_size, -1)
        else:
            page_table = self._make_page_table(batch_size, context_length)
        topk_indices = self._make_topk(batch_size, context_length, topk_width)
        expected = torch.empty(
            (batch_size, topk_width), dtype=torch.int32, device=self.device
        )
        torch.gather(
            page_table,
            dim=1,
            index=topk_indices.clamp(min=0),
            out=expected,
        )
        expected[topk_indices < 0] = -1
        result = torch.empty_like(expected) if provide_result else None

        actual = transform_index_page_table_decode(
            page_table=page_table,
            topk_indices=topk_indices,
            result=result,
        )
        torch.cuda.synchronize()
        if result is not None:
            self.assertIs(actual, result)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def _check_case(
        self,
        extend_lens_cpu: list[int],
        context_length: int,
        *,
        page_table_is_expanded: bool,
        topk_padding: int = 0,
        output_padding: int = 0,
        topk_width: int = TOPK,
    ) -> None:
        real_num_tokens = sum(extend_lens_cpu)
        page_table_rows = (
            real_num_tokens if page_table_is_expanded else len(extend_lens_cpu)
        )
        topk_num_tokens = real_num_tokens + topk_padding
        output_num_tokens = topk_num_tokens + output_padding
        page_table = self._make_page_table(page_table_rows, context_length)
        topk_indices = self._make_topk(topk_num_tokens, context_length, topk_width)
        expected = self._expected(
            page_table,
            topk_indices,
            extend_lens_cpu,
            output_num_tokens,
            page_table_is_expanded,
            topk_width,
        )

        actual = transform_index_page_table_prefill(
            page_table=page_table,
            topk_indices=topk_indices,
            extend_lens_cpu=extend_lens_cpu,
            output_num_tokens=output_num_tokens,
            page_table_is_expanded=page_table_is_expanded,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_prefill_uses_dedicated_kernel(self):
        extend_lens_cpu = [2, 1]
        context_length = 4096
        page_table = self._make_page_table(len(extend_lens_cpu), context_length)
        topk_indices = self._make_topk(sum(extend_lens_cpu), context_length)

        with patch.object(
            transform_index_module,
            "transform_index_page_table_decode",
            side_effect=AssertionError("prefill must not launch decode per request"),
        ):
            transform_index_page_table_prefill(
                page_table=page_table,
                topk_indices=topk_indices,
                extend_lens_cpu=extend_lens_cpu,
            )

    def test_prefill_uses_device_cu_seqlens(self):
        extend_lens_cpu = [2, 1]
        context_length = 4096
        page_table = self._make_page_table(len(extend_lens_cpu), context_length)
        topk_indices = self._make_topk(sum(extend_lens_cpu), context_length)
        cu_seqlens_q = torch.tensor([0, 2, 3], dtype=torch.int32, device=self.device)

        with patch.object(
            transform_index_module.torch,
            "tensor",
            side_effect=AssertionError("must reuse device-side metadata"),
        ):
            transform_index_page_table_prefill(
                page_table=page_table,
                topk_indices=topk_indices,
                extend_lens_cpu=extend_lens_cpu,
                cu_seqlens_q=cu_seqlens_q,
            )

    def test_prefill_page_table_row_stride_is_not_specialized(self):
        kernel = transform_index_module.transform_index_page_table_prefill_kernel
        stride_param = next(
            param for param in kernel.params if param.name == "page_table_stride_0"
        )

        self.assertFalse(stride_param.is_constexpr)
        self.assertTrue(stride_param.do_not_specialize)

    def test_prefill_dynamic_page_table_row_strides(self):
        context_lengths = (4096, 4160, 4224)
        kernel = transform_index_module.transform_index_page_table_prefill_kernel

        self._check_case(
            [2, 1],
            context_lengths[0],
            page_table_is_expanded=True,
        )
        kernel_cache = kernel.device_caches[torch.cuda.current_device()][0]
        specialization_count = len(kernel_cache)

        for context_length in context_lengths[1:]:
            with self.subTest(context_length=context_length):
                self._check_case(
                    [2, 1],
                    context_length,
                    page_table_is_expanded=True,
                )
                self.assertEqual(len(kernel_cache), specialization_count)

    def test_mixed_lengths_padding_and_empty_batch(self):
        self._check_case(
            [0, 3, 1, 0, 4],
            8192,
            page_table_is_expanded=False,
            topk_padding=5,
            output_padding=7,
        )
        self._check_case(
            [0, 0],
            16,
            page_table_is_expanded=False,
            output_padding=8,
        )

    def test_prefill_kpool_tail_width(self):
        extend_lens_cpu = [0, 3, 1, 0, 4]
        real_num_tokens = sum(extend_lens_cpu)
        topk_num_tokens = real_num_tokens + 5
        output_num_tokens = topk_num_tokens + 7
        context_length = 8192

        # KPool can append three tail positions after the 2048 history indices.
        tail_indices = torch.tensor(
            [context_length - 3, context_length - 2, context_length - 1],
            dtype=torch.int64,
            device=self.device,
        ).repeat(topk_num_tokens, 1)
        topk_indices = torch.cat(
            [self._make_topk(topk_num_tokens, context_length), tail_indices], dim=1
        )
        topk_indices[0, -1] = -1
        self.assertEqual(topk_indices.shape[1], 2051)

        for page_table_is_expanded in (False, True):
            with self.subTest(page_table_is_expanded=page_table_is_expanded):
                page_table_rows = (
                    real_num_tokens if page_table_is_expanded else len(extend_lens_cpu)
                )
                page_table = self._make_page_table(page_table_rows, context_length)
                kwargs = dict(
                    page_table=page_table,
                    topk_indices=topk_indices,
                    extend_lens_cpu=extend_lens_cpu,
                    output_num_tokens=output_num_tokens,
                    page_table_is_expanded=page_table_is_expanded,
                )
                expected = transform_index_page_table_prefill_ref(**kwargs)
                actual = transform_index_page_table_prefill(**kwargs)
                torch.cuda.synchronize()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_large_batch_size(self):
        self._check_case(
            [1] * 8192,
            4096,
            page_table_is_expanded=False,
        )

    def test_large_context_lengths(self):
        for context_length, page_table_is_expanded in (
            (640_000, True),
            (1_000_000, False),
        ):
            with self.subTest(
                context_length=context_length,
                page_table_is_expanded=page_table_is_expanded,
            ):
                self._check_case(
                    [2, 1],
                    context_length,
                    page_table_is_expanded=page_table_is_expanded,
                )

    def test_decode_fast_correctness_and_strides(self):
        self._check_decode_case(17, 8192, provide_result=True)
        self._check_decode_case(17, 8192, zero_row_stride=True)

    def test_decode_fast_extreme_shapes(self):
        self._check_decode_case(8192, 4096)
        self._check_decode_case(2, 1_000_000)

    def test_decode_fast_kpool_widths(self):
        # 2051 is the GLM-5.3-Flash k-pool width; the others cover a partial
        # trailing tile and a width below one tile.
        for topk_width in (KPOOL_TOPK, 515, 257):
            with self.subTest(topk_width=topk_width):
                self._check_decode_case(17, 8192, topk_width=topk_width)
                self._check_decode_case(
                    17, 8192, topk_width=topk_width, provide_result=True
                )

    def test_prefill_kpool_widths(self):
        for topk_width in (KPOOL_TOPK, 515, 257):
            with self.subTest(topk_width=topk_width):
                self._check_case(
                    [2, 1],
                    4096,
                    page_table_is_expanded=False,
                    topk_width=topk_width,
                )

    def test_out_of_range_topk_indices_map_to_minus_one(self):
        """Indices at or past the page-table width have no page-table entry and
        must come back as -1, as the decode docstring says. Reading them
        instead returns the next row's KV slots (or memory past the table)."""
        rows, context_length = 3, 4096
        page_table = self._make_page_table(rows, context_length)
        for topk_width in (TOPK, KPOOL_TOPK):
            with self.subTest(path="decode", topk_width=topk_width):
                topk = self._make_topk(rows, context_length, topk_width)
                topk[:, 2] = context_length
                topk[:, 3] = context_length + 7
                actual = transform_index_page_table_decode(page_table, topk)
                torch.cuda.synchronize()
                self.assertTrue((actual[:, 2:4] == -1).all())
                in_range = topk.clone()
                in_range[:, 2:4] = -1
                torch.testing.assert_close(
                    actual,
                    transform_index_page_table_decode(page_table, in_range),
                    rtol=0,
                    atol=0,
                )
        with self.subTest(path="prefill"):
            topk = self._make_topk(rows, context_length)
            topk[:, 2] = context_length
            actual = transform_index_page_table_prefill(
                page_table=page_table,
                topk_indices=topk,
                extend_lens_cpu=[1, 1, 1],
            )
            torch.cuda.synchronize()
            self.assertTrue((actual[:, 2] == -1).all())

    def test_decode_2048_honors_strided_views(self):
        """The 2048-wide fast path indexes rows as req_id * 2048. A sliced
        topk_indices or result row stride must not shift later rows."""
        rows, context_length = 5, 8192
        page_table = self._make_page_table(rows, context_length)
        backing = torch.full(
            (rows, TOPK + 52), -7, dtype=torch.int64, device=self.device
        )
        backing[:, :TOPK] = self._make_topk(rows, context_length)
        topk_view = backing[:, :TOPK]
        result_backing = torch.full(
            (rows, TOPK + 52), 12345, dtype=torch.int32, device=self.device
        )
        result_view = result_backing[:, :TOPK]

        actual = transform_index_page_table_decode(
            page_table, topk_view, result=result_view
        )
        torch.cuda.synchronize()

        expected = transform_index_page_table_decode(page_table, topk_view.contiguous())
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # The padding columns past each row are left alone.
        self.assertTrue((result_backing[:, TOPK:] == 12345).all())

    def test_page_table_offsets_past_int32(self):
        """row * row_stride passes 2**31 once a page table holds that many
        entries (e.g. an expanded verify table on long contexts); int32
        offsets wrap and read before the table."""
        context_length = 1 << 18
        rows = (1 << 31) // context_length + 1
        free, _ = torch.cuda.mem_get_info()
        if free < rows * context_length * 4 * 1.5:
            self.skipTest("needs about 13 GiB of free GPU memory")
        page_table = torch.zeros(
            (rows, context_length), dtype=torch.int32, device=self.device
        )
        last = rows - 1
        page_table[last, :TOPK] = torch.arange(
            1, TOPK + 1, dtype=torch.int32, device=self.device
        )
        topk = torch.full((rows, TOPK), -1, dtype=torch.int32, device=self.device)
        topk[last] = torch.arange(TOPK, dtype=torch.int32, device=self.device)

        for topk_width in (TOPK, KPOOL_TOPK):
            with self.subTest(path="decode", topk_width=topk_width):
                width_topk = torch.full(
                    (rows, topk_width), -1, dtype=torch.int32, device=self.device
                )
                width_topk[:, :TOPK] = topk
                actual = transform_index_page_table_decode(page_table, width_topk)
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    actual[last, :TOPK], page_table[last, :TOPK], rtol=0, atol=0
                )
        with self.subTest(path="prefill_expanded"):
            actual = transform_index_page_table_prefill(
                page_table=page_table,
                topk_indices=topk,
                extend_lens_cpu=[rows],
                page_table_is_expanded=True,
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(
                actual[last], page_table[last, :TOPK], rtol=0, atol=0
            )
        del page_table


if __name__ == "__main__":
    unittest.main()
