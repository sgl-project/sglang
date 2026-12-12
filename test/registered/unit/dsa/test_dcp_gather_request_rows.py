"""The ROCm DCP prefill gather must rebuild every request's rows in position order from the ranks' interleaved shares."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.dsa import dsa_dcp_sharded_hip as sharded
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

    def test_dcp_gather_kv_cache_preserves_trailing_shape(self):
        from sglang.srt.layers.attention.dsa import dsa_backend_hip

        rows = torch.tensor([1, 2, 3, 0], dtype=torch.uint8).view(4, 1, 1)
        expected = rows.expand(4, 1, 400)
        pool = expected[::2].contiguous()
        # Rank 1 sends its one row twice to match rank 0's two slots.
        peer = torch.full((2, 400), 2, dtype=torch.uint8)
        backend = SimpleNamespace(kv_cache_dim=400, physical_page_size=4)
        fb = SimpleNamespace(seq_lens_cpu=torch.tensor([3]))
        meta = SimpleNamespace(dcp_local_kv_rows=torch.tensor([0, 1]))
        with get_parallel().override(
            dcp_size=2, dcp_rank=0, dcp_group=_Group((pool.flatten(1), peer), 0)
        ):
            got = dsa_backend_hip.dcp_gather_kv_cache(backend, pool, fb, meta)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_mixed_topk_transform_depends_on_index_sharding(self):
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
        from sglang.srt.model_executor.forward_mode import ForwardMode

        for shards, expected in (
            (True, TopkTransformMethod.RAGGED),
            (False, TopkTransformMethod.PAGED),
        ):
            backend = SimpleNamespace(
                dsa_kv_cache_store_fp8=False,
                dsa_prefill_impl="triton",
                dsa_shards_index_k=shards,
            )
            with self.subTest(shards=shards):
                self.assertEqual(
                    DeepseekSparseAttnBackend.get_topk_transform_method(
                        backend, ForwardMode.MIXED
                    ),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
