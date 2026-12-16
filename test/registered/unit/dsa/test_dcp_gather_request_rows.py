"""The ROCm DCP prefill gather must rebuild every request's rows in position order from the ranks' interleaved shares."""

import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.dsa import dsa_dcp_sharded_hip as sharded
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa_backend import DSAMetadata
from sglang.srt.layers.dcp.layout import get_dcp_lens
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _shares(rows, lens, size):
    """Each rank's rows, request by request, positions p with p % size == rank."""
    starts = torch.cumsum(lens, 0) - lens
    return [
        torch.cat(
            [rows[s + r : s + n : size] for s, n in zip(starts.tolist(), lens.tolist())]
        )
        for r in range(size)
    ]


class _Group:
    def __init__(self, sends, rank):
        self.sends, self.rank = sends, rank

    def all_gather_into_tensor(self, out, inp):
        sends = list(self.sends)
        sends[self.rank] = inp
        out.copy_(torch.cat(sends))


class TestDCPGatherRequestRows(CustomTestCase):
    def setUp(self):
        sharded._REQUEST_ROWS_PLAN.clear()

    def _check(self, lens, size, width, page_size=1):
        lens = torch.tensor(lens)
        rows = torch.randint(0, 256, (int(lens.sum()), width), dtype=torch.uint8)
        shares = _shares(rows, lens, size)
        plans = [
            sharded.request_rows_plan(lens, size, r, torch.device("cpu"))
            for r in range(size)
        ]
        for r, (send, _, num_slots) in enumerate(plans):
            self.assertEqual(shares[r].shape[0], int(get_dcp_lens(lens, size, r).sum()))
            self.assertEqual(send.shape[0], num_slots)
        sends = [
            s[p[0]] if s.shape[0] else s.new_empty((p[2], width))
            for s, p in zip(shares, plans)
        ]
        expected = torch.cat(
            [rows, rows.new_zeros((-rows.shape[0] % page_size, width))]
        )
        for r in range(size):
            sharded._REQUEST_ROWS_PLAN.clear()
            parallel = SimpleNamespace(
                dcp_size=size, dcp_rank=r, dcp_group=_Group(sends, r)
            )
            with mock.patch.object(sharded, "get_parallel", return_value=parallel):
                out = sharded.dcp_gather_request_rows(
                    shares[r], lens, page_size=page_size
                )
                # the cache-rows form: this rank's rows scattered through a larger table
                table = torch.randint(
                    0, 256, (shares[r].shape[0] * 2 + 3, width), dtype=torch.uint8
                )
                ids = torch.randperm(table.shape[0])[: shares[r].shape[0]]
                table[ids] = shares[r]
                by_ids = sharded.dcp_gather_request_rows(
                    table, lens, row_ids=ids, page_size=page_size
                )
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            torch.testing.assert_close(by_ids, expected, rtol=0, atol=0)

    def test_short_and_ragged_requests(self):
        # DCP8 KV rows (656 bytes, page 64); requests shorter than the group leave
        # some ranks with no rows at all
        self._check([1, 3, 7, 8, 9, 16, 37], size=8, width=656, page_size=64)

    def test_chunked_gather_matches_single_shot_and_bounds_staging(self):
        """Chunking large multi-request DCP gathers must match single-shot bit for bit
        and cap each all_gather staging tensor to the configured byte budget."""
        # Leading short requests [1, 2, 3] form a short-only chunk (padded 24 <= 40)
        # where ranks 3..7 own zero rows; later requests split across additional chunks.
        lens = torch.tensor([1, 2, 3, 25, 9, 16, 37, 24])
        size, width, page_size = 8, 656, 64
        rows = torch.randint(0, 256, (int(lens.sum()), width), dtype=torch.uint8)
        shares = _shares(rows, lens, size)
        expected = torch.cat(
            [rows, rows.new_zeros((-rows.shape[0] % page_size, width))]
        )
        # Cap at 40 padded gathered rows; every request's padded size <= 40.
        max_chunk_rows = 40
        chunk_cap = max_chunk_rows * width
        chunk_plans = [
            sharded._chunked_rows_plan(
                seq_lens_cpu=lens,
                dcp_size=size,
                dcp_rank=r,
                device=torch.device("cpu"),
                max_chunk_rows=max_chunk_rows,
                by_width=None,
            )
            for r in range(size)
        ]
        # Verify the first chunk actually leaves ranks 3..7 with zero owned rows.
        self.assertEqual(chunk_plans[3][0][3], chunk_plans[3][0][4])
        self.assertGreater(len(chunk_plans[0]), 1)

        class _ChunkedGroup:
            def __init__(self, rank):
                self.rank = rank
                self.call_idx = 0
                self.max_gathered_rows = 0

            def all_gather_into_tensor(self, out, inp):
                idx = self.call_idx
                self.call_idx += 1
                sends = []
                for r in range(size):
                    send_idx, _, num_slots, ow0, ow1, _, _ = chunk_plans[r][idx]
                    sub = shares[r][ow0:ow1]
                    sends.append(
                        sub[send_idx]
                        if sub.shape[0]
                        else sub.new_empty((num_slots, width))
                    )
                sends[self.rank] = inp
                self.max_gathered_rows = max(self.max_gathered_rows, out.shape[0])
                out.copy_(torch.cat(sends))

        for r in range(size):
            grp = _ChunkedGroup(r)
            with (
                get_parallel().override(dcp_size=size, dcp_rank=r, dcp_group=grp),
                mock.patch.object(sharded, "_GATHER_CHUNK_MAX_BYTES", chunk_cap),
            ):
                out = sharded.dcp_gather_request_rows(
                    shares[r], lens, page_size=page_size
                )
                self.assertEqual(grp.call_idx, len(chunk_plans[r]))
                self.assertLessEqual(grp.max_gathered_rows, max_chunk_rows)

            grp2 = _ChunkedGroup(r)
            table = torch.randint(
                0, 256, (shares[r].shape[0] * 2 + 3, width), dtype=torch.uint8
            )
            ids = torch.randperm(table.shape[0])[: shares[r].shape[0]]
            table[ids] = shares[r]
            with (
                get_parallel().override(dcp_size=size, dcp_rank=r, dcp_group=grp2),
                mock.patch.object(sharded, "_GATHER_CHUNK_MAX_BYTES", chunk_cap),
            ):
                by_ids = sharded.dcp_gather_request_rows(
                    table, lens, row_ids=ids, page_size=page_size
                )
                self.assertEqual(grp2.call_idx, len(chunk_plans[r]))
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            torch.testing.assert_close(by_ids, expected, rtol=0, atol=0)

    def test_chunked_gather_handles_strided_byte_rows_and_preserves_width_plans(self):
        """Alternating row widths reuse their plans until the batch metadata is dropped."""
        size, width, stride = 2, 8, 9
        lens = torch.tensor([2, 2], dtype=torch.int32)
        chunk_cap = 16
        raw = torch.arange(4 * stride, dtype=torch.uint8).reshape(4, stride)
        rows = raw[:, :width]
        shares = [
            torch.cat([rows[r:2:size], rows[2 + r : 4 : size]], dim=0)
            for r in range(size)
        ]
        strided_buf = torch.zeros((2, stride), dtype=torch.uint8)
        strided_buf[:, :width] = shares[0]
        strided_r0 = strided_buf[:, :width]

        chunk_plans = [
            sharded._chunked_rows_plan(
                seq_lens_cpu=lens,
                dcp_size=size,
                dcp_rank=r,
                device=torch.device("cpu"),
                max_chunk_rows=2,
                by_width=None,
            )
            for r in range(size)
        ]

        class _StridedGroup:
            def __init__(self):
                self.call_idx = 0

            def all_gather_into_tensor(self, out, inp):
                idx = self.call_idx
                self.call_idx += 1
                sends = []
                for r in range(size):
                    send_idx, _, _, ow0, ow1, _, _ = chunk_plans[r][idx]
                    sends.append(shares[r][ow0:ow1][send_idx])
                sends[0] = inp
                out.copy_(torch.cat(sends))

        grp = _StridedGroup()
        with (
            get_parallel().override(dcp_size=size, dcp_rank=0, dcp_group=grp),
            mock.patch.object(sharded, "_GATHER_CHUNK_MAX_BYTES", chunk_cap),
        ):
            out = sharded.dcp_gather_request_rows(strided_r0, lens, page_size=1)
        torch.testing.assert_close(out, rows, rtol=0, atol=0)

        # Alternating widths share one DSAMetadata plan cache and free it when dropped.
        lengths = torch.tensor([2], dtype=torch.int32)
        offsets = torch.tensor([0, 2], dtype=torch.int32)
        pages = torch.arange(2, dtype=torch.int32).view(1, 2)
        dsa_meta = DSAMetadata(
            page_size=1,
            cache_seqlens_int32=lengths,
            max_seq_len_q=2,
            max_seq_len_k=2,
            cu_seqlens_q=offsets,
            cu_seqlens_k=offsets,
            page_table_1=pages,
            real_page_table=pages,
            dsa_cache_seqlens_int32=lengths,
            dsa_cu_seqlens_q=offsets,
            dsa_cu_seqlens_k=offsets,
            dsa_extend_seq_lens_list=[2],
            dsa_seqlens_expanded=lengths,
        )
        idx_meta = DSAIndexerMetadata(
            attn_metadata=dsa_meta, topk_transform_method=TopkTransformMethod.RAGGED
        )
        plans = sharded.dcp_gather_plans(dsa_meta)
        self.assertIs(plans, sharded.dcp_gather_plans(idx_meta))

        rows_w8 = torch.zeros((2, 8), dtype=torch.uint8)
        rows_w4 = torch.zeros((2, 4), dtype=torch.uint8)

        class _EchoGroup:
            def all_gather_into_tensor(self, out, inp):
                out.zero_()

        echo_grp = _EchoGroup()
        # One fixed 16-byte cap: 8-byte rows chunk (2 rows/chunk), 4-byte rows run single-shot.
        with (
            get_parallel().override(dcp_size=size, dcp_rank=0, dcp_group=echo_grp),
            mock.patch.object(sharded, "_GATHER_CHUNK_MAX_BYTES", 16),
            mock.patch.object(
                sharded,
                "_build_request_rows_plan",
                wraps=sharded._build_request_rows_plan,
            ) as build_spy,
        ):
            sharded.dcp_gather_request_rows(rows_w8, lens, page_size=1, plans=plans)
            sharded.dcp_gather_request_rows(rows_w4, lens, page_size=1, plans=plans)
            builds_after_both = build_spy.call_count
            sharded.dcp_gather_request_rows(rows_w4, lens, page_size=1, plans=plans)
            sharded.dcp_gather_request_rows(rows_w8, lens, page_size=1, plans=plans)
            self.assertEqual(build_spy.call_count, builds_after_both)
        self.assertEqual(sharded._REQUEST_ROWS_PLAN, {})

        chunked_entry = next(v for k, v in plans.items() if k[0] != "single")
        single_entry = next(v for k, v in plans.items() if k[0] == "single")
        chunked_ref = weakref.ref(next(iter(chunked_entry[2].values()))[0][0])
        single_ref = weakref.ref(single_entry[0])
        del chunked_entry, single_entry, plans, idx_meta, dsa_meta
        gc.collect()
        self.assertIsNone(chunked_ref())
        self.assertIsNone(single_ref())


if __name__ == "__main__":
    unittest.main()
