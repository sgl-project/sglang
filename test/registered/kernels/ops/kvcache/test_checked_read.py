"""Compare captured physical reads to an independent pointwise oracle."""

import unittest

import torch

from sglang.kernels.ops.kvcache.checked_read import prepare_physical_read
from sglang.kernels.ops.kvcache.physical_ids import (
    COMPLETE,
    AddressError,
    AddressSource,
    DraftProjection,
    PhysicalRows,
    ReadBinding,
    SlotBounds,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.physical_ids import check_reference
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestCheckedRead(CustomTestCase):
    def _run(self, src, rows, table, requests, ends, *, draft=None, **kwargs):
        result = prepare_physical_read(
            source=src,
            binding=ReadBinding(rows, draft=draft),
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

    def test_native_storage_at_the_last_reader(self):
        from types import SimpleNamespace as NS

        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )
        from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
        from sglang.srt.mem_cache.kv.alloc.prepared_read import bind_forward_addresses

        def ids(data):
            return torch.tensor(data, device="cuda", dtype=torch.int64)

        # Reserved page zero, a partial final page, and a separate window
        # with an evicted predecessor. The window carries its actual writes.
        table = ids([[0] * 8, [4, 5, 6, 7, 8, 9, 10, 11]])
        mapping = ids([0, 0, 0, 0, 0, 0, 14, 15, 8, 9, 10, 11, -1])
        full = ids([[1, 2]])
        blocks = ids([[3, 2]])
        packed = ids([14, 15, 8, 9, 10, 0, 0, 0])
        ptr = ids([0, 5])
        stores = ids([11])
        wrapper = NS(_paged_kv_indices_buf=packed, _paged_kv_indptr_buf=ptr)
        rail = NS(
            kv_indices=packed, kv_indptr=ptr, kv_offsets=ids([2]), out_cache_loc=stores
        )
        meta = NS(
            page_table=full,
            swa_page_table=blocks,
            swa_out_cache_loc=stores,
            prefill_wrappers=[wrapper, None],
            windows={"swa": rail},
        )
        backend = NS(
            forward_metadata=meta, page_size=4, runner_ids=NS(window_storage="swa")
        )
        source = AddressSource.for_static(16, 4, swa_map=mapping)
        status = torch.empty((1, 8), device="cuda", dtype=torch.int64)
        scratch = torch.empty((4, 1), device="cuda", dtype=torch.int64)
        req, ends, writes = ids([1]), ids([7]), ids([11])

        def bind(binding):
            return bind_forward_addresses(
                reader=None,
                key="swa",
                source=source,
                binding=binding,
                table=table,
                requests=req,
                ends=ends,
                window=5,
                starts=scratch[0],
                previous=scratch[1],
                seeds=scratch[2],
                status=status,
                writes=writes,
                destinations=scratch[3],
            )

        original = mapping.clone()
        scheduler = torch.cuda.Stream()
        for cls in (
            FlashInferAttnBackend,
            TritonAttnBackend,
            FlashAttentionBackend,
            TRTLLMHAAttnBackend,
        ):
            with self.subTest(backend=cls.__name__):
                mapping.copy_(original)
                binding = cls.read_binding(backend, None, window=True)
                if cls in (FlashInferAttnBackend, TritonAttnBackend):
                    self.assertEqual(binding.rows.indptr.data_ptr(), ptr.data_ptr())
                    expected = packed
                else:
                    expected = blocks
                    self.assertEqual(
                        cls.read_binding(backend, None).rows.ids.data_ptr(),
                        full.data_ptr(),
                    )
                self.assertEqual(binding.rows.ids.data_ptr(), expected.data_ptr())
                self.assertEqual(binding.stores.data_ptr(), stores.data_ptr())
                result = bind(binding)
                # The scheduler is allowed to reuse its map after the marker.
                # Enforce the adverse order rather than relying on a sleep.
                scheduler.wait_event(torch.cuda.current_stream().record_event())
                with torch.cuda.stream(scheduler):
                    mapping.zero_()
                torch.cuda.current_stream().wait_stream(scheduler)
                self.assertEqual(result.lanes[0, 3].item(), COMPLETE)
                self.assertEqual(scratch.flatten().tolist(), [2, 0, 10, 11])
                self.assertEqual(result.rows.ids.data_ptr(), expected.data_ptr())
                # A marker before validation would expose the overwritten map.
                bind(binding)
                self.assertEqual(status[0, 3].item(), (2 << 8) | AddressError.UNBOUND)
                self.assertEqual(scratch[3].item(), -2)
                mapping.copy_(original)
                stores[0] = 10
                bind(binding)
                self.assertEqual(scratch[3].item(), -2)
                stores[0] = 11
                from dataclasses import replace

                with self.assertRaisesRegex(ValueError, "window write slice"):
                    bind(replace(binding, stores=None))

    def test_draft_clipping_graph_refills_beyond_the_capture_length(self):
        from types import SimpleNamespace

        from sglang.srt.layers.attention.triton_backend import (
            TritonMultiStepDraftBackend,
        )

        table = torch.arange(32, dtype=torch.int32, device="cuda").view(2, 16)
        req = torch.tensor([1], dtype=torch.int32, device="cuda")
        source = SimpleNamespace(
            ids=table, row_ids=req, row_stride=16, entry_page_size=1, v2p=None
        )
        step = SimpleNamespace()
        backend = SimpleNamespace(
            cuda_graph_kv_indices=torch.zeros(
                (2, 16), device="cuda", dtype=torch.int64
            ),
            cuda_graph_window_kv_indices=None,
            topk=1,
            speculative_num_steps=2,
            page_size=1,
            draft_window_size=3,
            draft_sink_size=1,
            checked_draft=True,
            checked_draft_limit=32,
            draft_read_status=torch.empty((1, 8), device="cuda", dtype=torch.int64),
            runner_ids=SimpleNamespace(read_source=lambda *a, **kw: source),
            attn_backends=[step],
            window_rail=False,
            kv_indptr=torch.zeros((2, 2), device="cuda", dtype=torch.int32),
        )
        batch = SimpleNamespace(
            batch_size=1,
            seq_lens_sum=1,
            iteration_ids=None,
            req_pool_indices=req,
            seq_lens=req.clone(),
            positions=req.clone(),
            spec_info=SimpleNamespace(),
        )
        captured = []

        def capture(i, fb):
            captured.append(
                PhysicalRows(fb.spec_info.kv_indices, fb.spec_info.kv_indptr)
            )

        TritonMultiStepDraftBackend.common_template(backend, batch, None, capture)
        draft = step.draft_projection
        # The native kernel uses positions for cumulative offsets and
        # seq_lens for the selected token IDs. Refresh both graph inputs.
        batch.seq_lens.fill_(9)
        batch.positions.fill_(9)
        batch.seq_lens_sum = 9
        TritonMultiStepDraftBackend.common_template(backend, batch, None, None)
        projection = captured[0]
        self.assertEqual(projection.indptr.tolist(), [0, 5])
        self.assertEqual(projection.ids[:5].tolist(), [16, 22, 23, 24, 25])
        self.assertEqual(
            projection.ids.data_ptr(), backend.cuda_graph_kv_indices[0].data_ptr()
        )
        status = self._run(
            AddressSource(SlotBounds(32)),
            projection,
            table,
            req,
            batch.seq_lens,
            draft=draft,
        )
        self.assertEqual(status[0, 3].item(), COMPLETE)

    def test_draft_clipping_preserves_unselected_positions(self):
        from types import SimpleNamespace

        from sglang.kernels.ops.speculative.cache_locs import (
            generate_draft_decode_kv_indices,
        )
        from sglang.srt.mem_cache.kv.alloc.prepared_read import prepare_draft_table

        req = torch.tensor([1], device="cuda", dtype=torch.int32)
        lengths = torch.tensor([8], device="cuda", dtype=torch.int32)
        table = torch.tensor(
            [[0] * 12, [40, 41, 42, 43, 80, 81, 82, 83, 94, 95, 96, 97]],
            device="cuda",
            dtype=torch.int32,
        )
        src = SimpleNamespace(ids=table, row_ids=req, entry_page_size=1, v2p=None)
        for dtype in (torch.int32, torch.int64):
            buffers = torch.zeros((3, 12), device="cuda", dtype=dtype)
            offsets = torch.zeros((3, 2), device="cuda", dtype=torch.int32)
            status = torch.empty((4, 8), dtype=torch.int64, device="cuda")
            common = prepare_draft_table(
                src, buffers, lengths, 128, page_size=1, status=status
            )
            self.assertEqual(common.lanes.data_ptr(), status.data_ptr())
            self.assertEqual(common.rows.ids.data_ptr(), buffers[-1].data_ptr())

            def project():
                generate_draft_decode_kv_indices[(3, 1, 1)](
                    req,
                    common.rows.ids,
                    lengths,
                    buffers,
                    offsets,
                    lengths,
                    12,
                    12,
                    2,
                    1,
                    4,
                    1,
                    4,
                    3,
                    1,
                    PROJECT=True,
                    producer_lanes=common.lanes,
                )

            project()
            self.assertEqual(buffers[1, :6].tolist(), [40, 81, 82, 83, 94, 95])
            self.assertEqual(common.rows.ids[0, :10].tolist(), table[1, :10].tolist())
            projection = PhysicalRows(buffers[1], offsets[1])

            def first():
                return self._run(
                    AddressSource(SlotBounds(128)),
                    PhysicalRows(buffers[0], offsets[0]),
                    table,
                    req,
                    lengths,
                    draft=DraftProjection(common, sink=1, recent=3, step=0),
                )[0, 3].item()

            def refill():
                prepare_draft_table(
                    src, buffers, lengths, 128, page_size=1, status=status
                )
                project()
                self.assertEqual(first(), COMPLETE)

            def issue():
                return self._run(
                    AddressSource(SlotBounds(128)),
                    projection,
                    table,
                    torch.tensor([1, 0, 0], device="cuda"),
                    torch.tensor([9, 0, 0], device="cuda"),
                    draft=DraftProjection(common, sink=1, recent=3, step=1),
                )[0, 3].item()

            self.assertEqual(issue(), AddressError.PROJECTION)  # skipped step zero
            refill()
            self.assertEqual(issue(), COMPLETE)
            project()  # no full producer
            self.assertEqual(first(), AddressError.PROJECTION)
            prepare_draft_table(src, buffers, lengths, 128, page_size=1, status=status)
            self.assertEqual(first(), AddressError.PROJECTION)  # no projection
            refill()
            self.assertEqual(issue(), COMPLETE)
            self.assertEqual(issue(), AddressError.PROJECTION)  # stale step
            from sglang.kernels.ops.kvcache.checked_read import bind_physical_stores

            def destination():
                dest = torch.empty_like(lengths, dtype=torch.int64)
                bind_physical_stores(
                    source=AddressSource(SlotBounds(128)),
                    table=table,
                    requests=req,
                    ends=lengths + 1,
                    window=0,
                    starts=torch.empty_like(dest),
                    previous=torch.empty_like(dest),
                    seeds=torch.empty_like(dest),
                    writes=table[1, 9:10],
                    actual=None,
                    destinations=dest,
                    projection=projection,
                )
                return dest.item()

            self.assertEqual(destination(), 95)
            refill()
            buffers[1, 5] = 100
            self.assertEqual(issue(), 9 << 8 | AddressError.PROJECTION)
            self.assertEqual(destination(), -2)
            buffers[1, 5] = 95
            common.lanes[0, 3] = 4 << 8 | AddressError.COVERAGE
            self.assertEqual(issue(), 4 << 8 | AddressError.COVERAGE)
            refill()
            buffers[1, 2] = 85
            self.assertEqual(issue(), 6 << 8 | AddressError.PROJECTION)
            refill()
            table[1, 2] = 0
            self.assertEqual(issue(), 2 << 8 | AddressError.UNBOUND)
            # A later out-of-graph refill must update the original
            # captured pointer, even after a failed launch.
            prepare_draft_table(src, buffers, lengths, 128, page_size=1, status=status)
            self.assertEqual(common.lanes[0, 3].item(), 2 << 8 | AddressError.UNBOUND)
            table[1, 2] = 42
            prepare_draft_table(src, buffers, lengths, 128, page_size=1, status=status)
            self.assertEqual(common.lanes[0, 3].item(), COMPLETE)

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
