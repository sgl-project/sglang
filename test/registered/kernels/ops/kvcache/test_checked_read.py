"""Compare captured physical reads to an independent pointwise oracle."""

import unittest

import torch

from sglang.kernels.ops.kvcache.checked_read import prepare_physical_read
from sglang.kernels.ops.kvcache.physical_ids import (
    COMPLETE,
    AddressError,
    AddressSource,
    PhysicalRows,
    ReadBinding,
    SlotBounds,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.physical_ids import check_reference
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestCheckedRead(CustomTestCase):
    def _run(self, src, rows, table, requests, ends, **kwargs):
        result = prepare_physical_read(
            source=src,
            binding=ReadBinding(rows),
            status=torch.empty((len(requests), 8), device="cuda", dtype=torch.int64),
            table=table,
            requests=requests,
            ends=ends,
            **kwargs,
        )
        return result.lanes

    def test_tables_and_packed(self):
        table = torch.tensor(
            [[0] * 8, [8, 9, 10, 11, 20, 21, 22, 23]], device="cuda", dtype=torch.int32
        )
        requests = torch.tensor([1, 0, 2, -2, 1], device="cuda")
        ends = torch.tensor([8, 0, 5, 6, 9], device="cuda")
        b = SlotBounds(128)
        page_map = torch.tensor([0, -1, 10, 0, 0, 20, -1], device="cuda")
        token_map = torch.arange(25, device="cuda")
        token_map[8:12] += 32
        token_map[20:24] += 60
        for src in (
            AddressSource(b),
            AddressSource(b, page_map, 4, 6),
            AddressSource(b, token_map, 1, 24),
        ):
            for csr in (True, False):
                if csr:
                    rows = PhysicalRows(
                        torch.empty(8, device="cuda", dtype=torch.int64),
                        torch.tensor([0, 8], device="cuda", dtype=torch.int32),
                    )
                else:
                    rows = PhysicalRows(
                        torch.empty(1, 2, device="cuda", dtype=torch.int32), page_size=4
                    )
                lanes = self._run(src, rows, table, requests, ends, build=True)
                self.assertEqual(lanes[:, 3].tolist(), [COMPLETE, COMPLETE, 2, 2, 1])
                self.assertEqual(
                    lanes[:, 3].tolist(),
                    [
                        check_reference(src, rows, table, request, lane, 0, end)
                        for lane, (request, end) in enumerate(
                            zip(requests.tolist(), ends.tolist())
                        )
                    ],
                )
                rows.ids.view(-1)[-1] += 1
                lanes = self._run(src, rows, table, requests, ends)
                self.assertEqual(
                    lanes[0, 3].item(), check_reference(src, rows, table, 1, 0, 0, 8)
                )

    def test_build_matches_tensor_resolver(self):
        raw = torch.arange(-4, 133, dtype=torch.int64, device="cuda")
        table = torch.stack([torch.zeros_like(raw), raw])
        req = torch.ones(1, device="cuda", dtype=torch.int32)
        ends = req * raw.numel()
        mapping = torch.tensor([0, 3, 4, -1, 127, 0, 32, 2**62, 8], device="cuda")
        for source in (
            AddressSource.for_static(128, 4),
            AddressSource.for_static(128, 4, swa_map=mapping),
            AddressSource.for_allocator_map(SlotBounds(128, first=4), mapping, 4),
        ):
            with self.subTest(unit=source.map_unit, length=source.map_length):
                rows = PhysicalRows(torch.empty_like(table[:1]))
                status = self._run(source, rows, table, req, ends, build=True)
                expected = source.resolve(raw, missing=0)
                self.assertTrue(torch.equal(rows.ids[0], expected))
                self.assertEqual(status[0, 4].item(), (expected == 0).sum().item())

    def test_lane_contract_matches_reference(self):
        src = AddressSource.for_static(32, 4)
        table = torch.tensor([[0] * 4, [4, 5, 6, 7]], device="cuda")
        ids = torch.tensor([[1], [1], [1]], device="cuda")
        origins = torch.tensor([1, -4, 8], device="cuda")
        rows = PhysicalRows(ids, page_size=4, origin=origins)
        requests = torch.tensor([1, 1, 1, 1, 1, 0, 2], device="cuda")
        for length in (0, 1):
            ends = torch.tensor([length, length, length, 1, 0, 5, 5], device="cuda")
            status = self._run(src, rows, table, requests, ends)
            self.assertEqual(
                status[:, 3].tolist(),
                [
                    check_reference(src, rows, table, request, lane, 0, end)
                    for lane, (request, end) in enumerate(
                        zip(requests.tolist(), ends.tolist())
                    )
                ],
            )

    def test_static_store_authority_and_reserved_page(self):
        from sglang.kernels.ops.kvcache.checked_read import bind_physical_stores

        def ids(data):
            return torch.tensor(data, device="cuda", dtype=torch.int64)

        for page in (1, 64):
            limit = 3 * page
            mapping = torch.arange(limit + 1, device="cuda")
            mapping[page] = 2 * page
            mapping[page - 1] = page
            mapping[limit] = page
            table = ids([[0] * 3, [page - 1, page, limit - 1], [page, limit, page]])
            req = ids([1, 2, 0])
            ends = ids([3, 2, 0])
            writes = ids([page, limit - 1, page - 1, limit, -1])
            for window in (False, True):
                src = AddressSource.for_static(
                    limit, page, swa_map=mapping if window else None
                )
                actual = ids([2 * page, limit - 1, page, page, -1]) if window else None
                dest = torch.empty_like(writes)
                seeds, previous, starts = (torch.empty_like(ends) for _ in range(3))

                def bind():
                    bind_physical_stores(
                        source=src,
                        table=table,
                        requests=req,
                        ends=ends,
                        window=2 if window else 0,
                        starts=starts,
                        previous=previous,
                        seeds=seeds,
                        writes=writes,
                        actual=actual,
                        destinations=dest,
                    )

                bind()
                self.assertEqual(
                    dest.tolist(), [2 * page if window else page, limit - 1, -2, -2, -2]
                )
                self.assertEqual(seeds.tolist(), [limit - 1, -2, -1])
                self.assertEqual(previous.tolist(), [0 if window else -1, -1, -1])
                rows = PhysicalRows(
                    torch.zeros((3, 3), device="cuda", dtype=torch.int32)
                )
                result = self._run(src, rows, table, req, ends, build=True)
                self.assertEqual(
                    result[:, 3].tolist(),
                    [AddressError.UNBOUND, (1 << 8) | AddressError.UNBOUND, COMPLETE],
                )
                if window:
                    actual[0] = page
                    bind()
                    self.assertEqual(dest[0].item(), -2)
                    actual = actual[:1]
                    with self.assertRaisesRegex(ValueError, "write slice"):
                        bind()
                else:
                    # Full writes have a single authority, out_cache_loc.
                    writes[0] = 2 * page
                    bind()
                    self.assertEqual(dest[0].item(), 2 * page)
                    writes[0] = page

    def test_missing_validation_and_reordered_rows_across_graph_buckets(self):
        from unittest.mock import patch

        from sglang.kernels.ops.kvcache import checked_read
        from sglang.srt.mem_cache.kv.alloc.prepared_read import (
            bind_forward_addresses,
        )

        n = 128
        table = torch.arange(n + 1, device="cuda", dtype=torch.int32).view(-1, 1)
        requests = torch.arange(1, n + 1, device="cuda")
        ids = table[1:].clone()
        ends = torch.ones_like(requests)
        scratch = torch.empty((4, n), device="cuda", dtype=torch.int64)
        status = torch.empty((n, 8), device="cuda", dtype=torch.int64)

        def run(size):
            return bind_forward_addresses(
                reader=None,
                key="full",
                source=AddressSource.for_static(n + 1, 1),
                binding=ReadBinding.table(ids[:size], 1),
                table=table,
                requests=requests[:size],
                ends=ends[:size],
                window=0,
                starts=scratch[0, :size],
                previous=scratch[1, :size],
                seeds=scratch[2, :size],
                status=status[:size],
                writes=requests[:size],
                destinations=scratch[3, :size],
            )

        def ok(size):
            self.assertEqual(status[:size, 3].tolist(), [COMPLETE] * size)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(n)
            ok(n)
            graphs = {}
            for size in (40, n):
                run(size)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    run(size)
                graphs[size] = graph
            graphs[40].replay()
            ok(40)
            with patch.object(checked_read, "_checked_read"):
                run(40)
            self.assertEqual(status[:40, 3:5].tolist(), [[-1, 0]] * 40)
            graphs[40].replay()
            ok(40)
            with patch.object(checked_read, "bind_physical_stores"):
                run(40)
            self.assertEqual(status[:40, 3].tolist(), [AddressError.STORE] * 40)
            # A skipped native refill leaves the previous order in attention.
            requests.copy_(requests.flip(0))
            graphs[n].replay()
            self.assertEqual(status[:, 3].tolist(), [AddressError.PROJECTION] * n)
            ids.copy_(table.index_select(0, requests))
            run(n)
            ok(n)
            requests.zero_()
            graphs[n].replay()
            ok(n)
            self.assertFalse(status[:, :3].any().item())
        torch.cuda.current_stream().wait_stream(stream)

    def test_bounded_errors_across_tiles(self):
        src = AddressSource(SlotBounds(2048))
        table = torch.arange(1024, device="cuda", dtype=torch.int32).view(2, 512)
        rows = PhysicalRows(table[1:].clone())
        bad = [2, 251, 258, 400, 503]
        table[1, bad] = 0
        req = torch.tensor([1], device="cuda")
        status = self._run(src, rows, table, req, req * 512)
        self.assertEqual(status[0, 4].item(), len(bad))
        self.assertEqual(
            status[0, 5:].tolist(), [(p << 8) | AddressError.UNBOUND for p in bad[:3]]
        )

    def test_replay_replaces_error_and_selection(self):
        src = AddressSource(SlotBounds(128))
        rows = PhysicalRows(
            torch.tensor([[10, 20]], device="cuda", dtype=torch.int32), page_size=4
        )
        table = torch.tensor(
            [[0] * 8, [40, 41, 42, 43, 80, 81, 82, 83]],
            device="cuda",
            dtype=torch.int32,
        )
        req = torch.tensor([1], device="cuda")
        end = torch.tensor([8], device="cuda")
        status = torch.empty((1, 8), device="cuda", dtype=torch.int64)

        def run():
            return prepare_physical_read(
                source=src,
                binding=ReadBinding(rows),
                status=status,
                table=table,
                requests=req,
                ends=end,
                window=4,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.current_stream().wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            result = run()
        for p, val, want in (
            (6, 85, 6 << 8 | AddressError.PROJECTION),
            (5, -1, 5 << 8 | AddressError.UNBOUND),
            (5, 81, 6 << 8 | AddressError.PROJECTION),
            (6, 82, COMPLETE),
        ):
            table[1, p] = val
            g.replay()
            self.assertEqual(int(result.lanes[0, 3]), want)
        # Refilling the same native buffer invalidates a prior success.
        rows.ids[0, 1] = 21
        g.replay()
        self.assertEqual(result.lanes[0, 3].item(), (4 << 8) | AddressError.PROJECTION)
        rows.ids[0, 1] = 20
        g.replay()
        self.assertEqual(result.lanes[0, 3].item(), COMPLETE)
        req.zero_()
        g.replay()
        self.assertEqual(result.lanes[:, :5].tolist(), [[0, 0, 0, COMPLETE, 0]])

    def test_reject_alias_and_bad_indptr(self):
        src = AddressSource(SlotBounds(128))
        table = torch.tensor([[0], [12]], device="cuda", dtype=torch.int32)
        req = torch.tensor([1], device="cuda")
        with self.assertRaises(ValueError):
            self._run(src, PhysicalRows(table[1:]), table, req, req)
        rows = PhysicalRows(
            torch.tensor([12], device="cuda"), torch.tensor([-1, 1], device="cuda")
        )
        self.assertEqual(
            self._run(src, rows, table, req, req, build=True)[0, 3].item(),
            AddressError.SHAPE,
        )
        self.assertEqual(rows.ids.item(), 12)


if __name__ == "__main__":
    unittest.main()
