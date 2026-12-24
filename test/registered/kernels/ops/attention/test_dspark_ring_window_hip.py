"""ROCm Triton ring-window index kernel parity and validation tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.attention.dspark_ring_window_hip import (
    fill_dspark_ring_window_buffer_hip,
)
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    draft_kv_ring_rows_per_req,
)
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

POOL = 16


def _reference(min_pos, rows_per_req, req_pool_indices, seq_lens, window):
    """Per request: keys [start, len) with start = max(min_pos[slot], len - window, 0),
    each read from ring row 1 + slot * rows_per_req + pos % rows_per_req."""
    indptr, indices, kv_lens, starts = [0], [], [], []
    for slot, length in zip(req_pool_indices.tolist(), seq_lens.tolist()):
        start = max(int(min_pos[slot]), length - window, 0)
        kv_len = max(length - start, 0)
        indices += [
            1 + slot * rows_per_req + pos % rows_per_req
            for pos in range(start, start + kv_len)
        ]
        indptr.append(indptr[-1] + kv_len)
        kv_lens.append(kv_len)
        starts.append(start)
    return indptr, indices, kv_lens, starts


@unittest.skipUnless(is_hip(), "ROCm-only kernel")
class TestDSparkRingWindowHip(CustomTestCase):
    def test_ring_window_indices_match_reference(self):
        for window in (64, 600):
            for extra_rows in (0, 37):
                with self.subTest(window=window, extra_rows=extra_rows):
                    rows_per_req = window + extra_rows
                    seq_lens = torch.tensor(
                        [window // 2, window + 5, 3 * window, 10, 5 * window + 3],
                        dtype=torch.int64,
                    )
                    req_pool_indices = torch.tensor(
                        [3, 0, 7, 12, 15], dtype=torch.int64
                    )
                    min_pos = torch.zeros(POOL, dtype=torch.int32)
                    min_pos[7] = 3 * window - window // 3
                    min_pos[12] = 50
                    bs = seq_lens.numel()
                    indptr_buf = torch.full(
                        (bs + 4,), -7, dtype=torch.int32, device="cuda"
                    )
                    indptr, indices, kv_lens, starts = (
                        fill_dspark_ring_window_buffer_hip(
                            min_pos=min_pos.cuda(),
                            rows_per_req=rows_per_req,
                            dcp_size=1,
                            window_kv_indptr=indptr_buf,
                            req_pool_indices=req_pool_indices.cuda(),
                            seq_lens=seq_lens.cuda(),
                            bs=bs,
                            sliding_window_size=window,
                        )
                    )
                    ref_indptr, ref_indices, ref_kv_lens, ref_starts = _reference(
                        min_pos, rows_per_req, req_pool_indices, seq_lens, window
                    )
                    self.assertEqual(indptr.cpu().tolist(), ref_indptr)
                    self.assertEqual(indices.cpu().tolist(), ref_indices)
                    self.assertEqual(kv_lens.cpu().tolist(), ref_kv_lens)
                    self.assertEqual(starts.cpu().tolist(), ref_starts)

    def test_preallocated_graph_buffer_is_filled_in_place(self):
        window, rows_per_req = 64, 64
        seq_lens = torch.tensor([10, 200], dtype=torch.int64)
        req_pool_indices = torch.tensor([1, 2], dtype=torch.int64)
        min_pos = torch.zeros(POOL, dtype=torch.int32)
        buf = torch.full((2 * window + 7,), -1, dtype=torch.int64, device="cuda")
        indptr, indices, _, _ = fill_dspark_ring_window_buffer_hip(
            min_pos=min_pos.cuda(),
            rows_per_req=rows_per_req,
            dcp_size=1,
            window_kv_indptr=torch.zeros(4, dtype=torch.int32, device="cuda"),
            req_pool_indices=req_pool_indices.cuda(),
            seq_lens=seq_lens.cuda(),
            bs=2,
            sliding_window_size=window,
            window_kv_indices=buf,
        )
        ref_indptr, ref_indices, _, _ = _reference(
            min_pos, rows_per_req, req_pool_indices, seq_lens, window
        )
        self.assertEqual(indices.data_ptr(), buf.data_ptr())
        self.assertEqual(indptr.cpu().tolist(), ref_indptr)
        self.assertEqual(buf[: ref_indptr[-1]].cpu().tolist(), ref_indices)
        self.assertTrue((buf[ref_indptr[-1] :] == -1).all())

    def test_empty_batch_writes_only_indptr(self):
        indptr, indices, kv_lens, _ = fill_dspark_ring_window_buffer_hip(
            min_pos=torch.zeros(POOL, dtype=torch.int32, device="cuda"),
            rows_per_req=64,
            dcp_size=1,
            window_kv_indptr=torch.full((3,), 9, dtype=torch.int32, device="cuda"),
            req_pool_indices=torch.zeros(2, dtype=torch.int64, device="cuda"),
            seq_lens=torch.ones(2, dtype=torch.int64, device="cuda"),
            bs=0,
            sliding_window_size=64,
        )
        self.assertEqual(indptr.cpu().tolist(), [0])
        self.assertEqual(indices.numel(), 0)
        self.assertEqual(kv_lens.numel(), 0)

    def test_window_longer_than_the_ring_is_rejected(self):
        """A ring shorter than the window would map distinct live keys to one row."""
        for window, rows_per_req in ((0, 64), (64, 63)):
            with self.subTest(window=window, rows_per_req=rows_per_req):
                with self.assertRaisesRegex(ValueError, "at least"):
                    fill_dspark_ring_window_buffer_hip(
                        min_pos=torch.zeros(POOL, dtype=torch.int32, device="cuda"),
                        rows_per_req=rows_per_req,
                        dcp_size=1,
                        window_kv_indptr=torch.zeros(
                            2, dtype=torch.int32, device="cuda"
                        ),
                        req_pool_indices=torch.zeros(
                            1, dtype=torch.int64, device="cuda"
                        ),
                        seq_lens=torch.ones(1, dtype=torch.int64, device="cuda"),
                        bs=1,
                        sliding_window_size=window,
                    )

    def test_short_and_non_contiguous_graph_buffers_and_dcp_rejected(self):
        """Buffers shorter than bs x window, non-contiguous buffers, and dcp_size > 1 fail before launch."""
        with self.assertRaisesRegex(ValueError, "fewer than"):
            fill_dspark_ring_window_buffer_hip(
                min_pos=torch.zeros(POOL, dtype=torch.int32, device="cuda"),
                rows_per_req=64,
                dcp_size=1,
                window_kv_indptr=torch.zeros(3, dtype=torch.int32, device="cuda"),
                req_pool_indices=torch.zeros(2, dtype=torch.int64, device="cuda"),
                seq_lens=torch.ones(2, dtype=torch.int64, device="cuda"),
                bs=2,
                sliding_window_size=64,
                window_kv_indices=torch.empty(127, dtype=torch.int64, device="cuda"),
            )
        expanded = torch.empty(1, dtype=torch.int64, device="cuda").expand(256)
        with self.assertRaisesRegex(ValueError, "contiguous 1-D int64"):
            fill_dspark_ring_window_buffer_hip(
                min_pos=torch.zeros(POOL, dtype=torch.int32, device="cuda"),
                rows_per_req=64,
                dcp_size=1,
                window_kv_indptr=torch.zeros(3, dtype=torch.int32, device="cuda"),
                req_pool_indices=torch.zeros(2, dtype=torch.int64, device="cuda"),
                seq_lens=torch.ones(2, dtype=torch.int64, device="cuda"),
                bs=2,
                sliding_window_size=64,
                window_kv_indices=expanded,
            )
        with self.assertRaisesRegex(ValueError, "dcp_size == 1"):
            fill_dspark_ring_window_buffer_hip(
                min_pos=torch.zeros(POOL, dtype=torch.int32, device="cuda"),
                rows_per_req=64,
                dcp_size=2,
                window_kv_indptr=torch.zeros(2, dtype=torch.int32, device="cuda"),
                req_pool_indices=torch.zeros(1, dtype=torch.int64, device="cuda"),
                seq_lens=torch.ones(1, dtype=torch.int64, device="cuda"),
                bs=1,
                sliding_window_size=64,
            )

    def test_window_reads_the_rows_the_ring_wrote(self):
        """Prefill and partially accepted verify writes must be what the window reads back across the ring seam."""
        window, block = 64, 6
        rows = draft_kv_ring_rows_per_req(
            window_left=window, block_size=block, dcp_size=1
        )
        ring = DFlashDraftKVRing(
            rows_per_req=rows,
            dcp_size=1,
            req_to_token_rows=POOL,
            device=torch.device("cuda"),
            window_left=window,
            dcp_rank=0,
            pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
        )
        kv = torch.full((1 + POOL * rows,), -1, dtype=torch.int64, device="cuda")

        def tag(slots, positions):
            return slots.to(torch.int64) * 100_000 + positions.to(torch.int64)

        slots = torch.tensor([3, 9], dtype=torch.int64, device="cuda")
        seq_lens = torch.tensor([2 * rows + 17, 40], dtype=torch.int64, device="cuda")
        # Prefill one chunk per request; the first is longer than the ring and wraps.
        token_slots = torch.repeat_interleave(slots, seq_lens)
        positions = torch.cat([torch.arange(int(n), device="cuda") for n in seq_lens])
        prefill_locs = ring.extend_locs(
            req_pool_indices=slots,
            positions=positions,
            extend_lens=seq_lens,
            seq_ends=seq_lens,
        )
        kept = prefill_locs != 0
        kv[prefill_locs[kept]] = tag(token_slots, positions)[kept]
        # A verify block where only the first two tokens are accepted.
        block_pos = (seq_lens[:, None] + torch.arange(block, device="cuda")).reshape(-1)
        block_locs = ring.block_locs(slots, block_pos, block_size=block).view(2, block)
        block_tags = tag(slots[:, None].expand(2, block), block_pos.view(2, block))
        kv[block_locs[:, :2].reshape(-1)] = block_tags[:, :2].reshape(-1)
        seq_lens = seq_lens + 2

        indptr, indices, _, starts = fill_dspark_ring_window_buffer_hip(
            min_pos=ring.min_pos,
            rows_per_req=ring.rows_per_req,
            dcp_size=1,
            window_kv_indptr=torch.zeros(3, dtype=torch.int32, device="cuda"),
            req_pool_indices=slots,
            seq_lens=seq_lens,
            bs=2,
            sliding_window_size=window,
        )
        for b in range(2):
            read = indices[indptr[b] : indptr[b + 1]]
            positions = torch.arange(int(starts[b]), int(seq_lens[b]), device="cuda")
            self.assertEqual(positions.numel(), min(window, int(seq_lens[b])))
            written = ring.locs(slots[b].repeat(positions.numel()), positions)
            self.assertTrue(torch.equal(read, written))
            self.assertEqual(read.unique().numel(), read.numel())
            self.assertTrue(torch.equal(read[-2:], block_locs[b, :2]))
            self.assertTrue(
                torch.equal(kv[read], tag(slots[b].expand_as(positions), positions))
            )

    def test_ring_window_fill_rejects_malformed_inputs(self):
        """Strided, short, wrong-dtype, mismatched-device, or int32-overflow inputs must fail before launch."""
        ok = torch.zeros(4, dtype=torch.int32)
        for name, bad in (
            ("req_pool_indices", torch.zeros(8, dtype=torch.int32)[::2]),
            ("window_kv_indptr", torch.zeros(8, dtype=torch.int32)[::2]),
            ("req_pool_indices", torch.zeros(2, dtype=torch.int32)),
            ("seq_lens", torch.zeros(2, dtype=torch.int32)),
            ("window_kv_indptr", torch.zeros(3, dtype=torch.int32)),
            ("seq_lens", torch.zeros(2, 2, dtype=torch.int32)),
            ("window_kv_indptr", torch.zeros(4, dtype=torch.int8)),
        ):
            with self.subTest(name=name, shape=tuple(bad.shape), dtype=bad.dtype):
                kwargs = dict(
                    req_pool_indices=torch.zeros(4, dtype=torch.int32),
                    seq_lens=torch.zeros(4, dtype=torch.int32),
                    window_kv_indptr=torch.zeros(4, dtype=torch.int32),
                )
                kwargs[name] = bad
                with self.assertRaisesRegex(ValueError, name):
                    fill_dspark_ring_window_buffer_hip(
                        min_pos=ok,
                        rows_per_req=64,
                        dcp_size=1,
                        bs=3,
                        sliding_window_size=64,
                        **kwargs,
                    )
        for name, changes in (
            ("seq_lens", dict(seq_lens=torch.zeros(4))),
            (
                "req_pool_indices",
                dict(req_pool_indices=torch.zeros(4, dtype=torch.uint8)),
            ),
            ("min_pos", dict(min_pos=torch.zeros(4, 4, dtype=torch.int32))),
            (
                "one device",
                dict(seq_lens=torch.zeros(4, dtype=torch.int32, device="meta")),
            ),
        ):
            with self.subTest(case=name):
                args = dict(
                    min_pos=ok,
                    rows_per_req=64,
                    dcp_size=1,
                    req_pool_indices=torch.zeros(4, dtype=torch.int32),
                    seq_lens=torch.zeros(4, dtype=torch.int32),
                    window_kv_indptr=torch.zeros(4, dtype=torch.int32),
                    bs=3,
                    sliding_window_size=64,
                )
                args.update(changes)
                with self.assertRaisesRegex(ValueError, name):
                    fill_dspark_ring_window_buffer_hip(**args)
        with self.assertRaisesRegex(ValueError, "bs >= 0"):
            fill_dspark_ring_window_buffer_hip(
                min_pos=ok,
                rows_per_req=64,
                dcp_size=1,
                req_pool_indices=torch.zeros(4, dtype=torch.int32),
                seq_lens=torch.zeros(4, dtype=torch.int32),
                window_kv_indptr=torch.zeros(4, dtype=torch.int32),
                bs=-1,
                sliding_window_size=64,
            )
        with self.assertRaisesRegex(ValueError, "overflow int32"):
            fill_dspark_ring_window_buffer_hip(
                min_pos=ok,
                rows_per_req=1 << 30,
                dcp_size=1,
                req_pool_indices=torch.zeros(4, dtype=torch.int32),
                seq_lens=torch.zeros(4, dtype=torch.int32),
                window_kv_indptr=torch.zeros(4, dtype=torch.int32),
                bs=3,
                sliding_window_size=1 << 30,
            )

    def test_ring_window_offsets_stay_in_bound_for_any_seq_len(self):
        """Lengths past int32 or negative lengths must not wrap the stored offsets."""
        min_pos = torch.zeros(4, dtype=torch.int32)
        min_pos[1] = (1 << 31) - 1
        indptr = torch.zeros(3, dtype=torch.int32)
        with patch(
            "sglang.kernels.ops.attention.dspark_ring_window_hip."
            "_dspark_ring_window_kv_indices_kernel",
            MagicMock(),
        ):
            _, _, kv_lens, _ = fill_dspark_ring_window_buffer_hip(
                min_pos=min_pos,
                rows_per_req=64,
                dcp_size=1,
                window_kv_indptr=indptr,
                req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
                seq_lens=torch.tensor([(1 << 32) - 2, 64], dtype=torch.int64),
                bs=2,
                sliding_window_size=64,
                window_kv_indices=torch.empty(128, dtype=torch.int64),
            )
        self.assertEqual(kv_lens.tolist(), [64, 64])
        self.assertEqual(indptr.tolist(), [0, 64, 128])
        with patch(
            "sglang.kernels.ops.attention.dspark_ring_window_hip."
            "_dspark_ring_window_kv_indices_kernel",
            MagicMock(),
        ):
            _, _, kv_lens, _ = fill_dspark_ring_window_buffer_hip(
                min_pos=torch.full((4,), 128, dtype=torch.int32),
                rows_per_req=64,
                dcp_size=1,
                window_kv_indptr=indptr,
                req_pool_indices=torch.tensor([1], dtype=torch.int64),
                seq_lens=torch.tensor([-(1 << 63) + 64], dtype=torch.int64),
                bs=1,
                sliding_window_size=64,
                window_kv_indices=torch.empty(64, dtype=torch.int64),
            )
        self.assertEqual(kv_lens.tolist(), [0])
        self.assertEqual(indptr[:2].tolist(), [0, 0])

    def test_overlapping_inputs_and_outputs_are_rejected(self):
        """Outputs sharing storage with any input tensor must be rejected before launch."""
        buf = torch.zeros(64, dtype=torch.int64)
        indptr = torch.zeros(4, dtype=torch.int32)
        for pair, kwargs in (
            (
                "window_kv_indptr and window_kv_indices",
                dict(window_kv_indptr=buf.view(torch.int32)[:4]),
            ),
            ("window_kv_indices and req_pool_indices", dict(req_pool_indices=buf[:4])),
            ("window_kv_indices and seq_lens", dict(seq_lens=buf[4:8])),
            (
                "window_kv_indptr and req_pool_indices",
                dict(req_pool_indices=indptr.view(torch.int64)[:2], bs=1),
            ),
            ("window_kv_indptr and min_pos", dict(min_pos=indptr)),
            ("window_kv_indices and min_pos", dict(min_pos=buf)),
        ):
            with self.subTest(pair=pair):
                args = dict(
                    min_pos=torch.zeros(4, dtype=torch.int32),
                    rows_per_req=8,
                    dcp_size=1,
                    window_kv_indptr=indptr,
                    req_pool_indices=torch.zeros(4, dtype=torch.int64),
                    seq_lens=torch.zeros(4, dtype=torch.int64),
                    bs=3,
                    sliding_window_size=8,
                    window_kv_indices=buf,
                )
                args.update(kwargs)
                with self.assertRaisesRegex(ValueError, f"{pair} share storage"):
                    fill_dspark_ring_window_buffer_hip(**args)

    def test_graph_capture_and_zero_host_sync(self):
        """Preallocated ring-window fill must capture in a HIP graph without host-to-device syncs."""
        window = 512
        rows_per_req = 528
        bs = 2
        device = torch.device("cuda")
        min_pos = torch.zeros(POOL, dtype=torch.int32, device=device)
        min_pos[3] = 200
        req_pool_indices = torch.tensor([1, 3], dtype=torch.int64, device=device)
        seq_lens = torch.tensor([128, 900], dtype=torch.int64, device=device)
        indptr_buf = torch.full((bs + 1,), -1, dtype=torch.int32, device=device)
        indices_buf = torch.full((bs * window,), -1, dtype=torch.int64, device=device)

        # Warmup Triton compilation before graph capture.
        fill_dspark_ring_window_buffer_hip(
            min_pos=min_pos,
            rows_per_req=rows_per_req,
            dcp_size=1,
            window_kv_indptr=indptr_buf,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            bs=bs,
            sliding_window_size=window,
            window_kv_indices=indices_buf,
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            indptr, indices, kv_lens, starts = fill_dspark_ring_window_buffer_hip(
                min_pos=min_pos,
                rows_per_req=rows_per_req,
                dcp_size=1,
                window_kv_indptr=indptr_buf,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                bs=bs,
                sliding_window_size=window,
                window_kv_indices=indices_buf,
            )

        seq_lens.copy_(torch.tensor([700, 1200], dtype=torch.int64, device=device))
        graph.replay()
        torch.cuda.synchronize()

        ref_indptr, ref_indices, ref_kv_lens, ref_starts = _reference(
            min_pos.cpu(),
            rows_per_req,
            req_pool_indices.cpu(),
            seq_lens.cpu(),
            window,
        )
        self.assertEqual(indptr.cpu().tolist(), ref_indptr)
        self.assertEqual(indices[: ref_indptr[-1]].cpu().tolist(), ref_indices)
        self.assertEqual(kv_lens.cpu().tolist(), ref_kv_lens)
        self.assertEqual(starts.cpu().tolist(), ref_starts)

        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            fill_dspark_ring_window_buffer_hip(
                min_pos=min_pos,
                rows_per_req=rows_per_req,
                dcp_size=1,
                window_kv_indptr=indptr_buf,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                bs=bs,
                sliding_window_size=window,
                window_kv_indices=indices_buf,
            )
            torch.cuda.synchronize()
        runtime_names = {
            ev.key
            for ev in prof.key_averages()
            if "Memcpy" in ev.key or "memcpy" in ev.key
        }
        self.assertEqual(runtime_names, set())

    def test_strided_min_pos_matches_reference(self):
        """1-D strided min_pos must index by stride(0), not contiguous slot offset."""
        device = torch.device("cuda")
        base = torch.tensor([0, 900, 20, 900], dtype=torch.int32, device=device)
        min_pos = base[::2]
        req_pool_indices = torch.tensor([1, 0], dtype=torch.int64, device=device)
        seq_lens = torch.tensor([50, 40], dtype=torch.int64, device=device)
        window = 64
        rows_per_req = 64
        indptr_buf = torch.full((3,), -1, dtype=torch.int32, device=device)
        indices_buf = torch.full((2 * window,), -1, dtype=torch.int64, device=device)

        indptr, indices, kv_lens, starts = fill_dspark_ring_window_buffer_hip(
            min_pos=min_pos,
            rows_per_req=rows_per_req,
            dcp_size=1,
            window_kv_indptr=indptr_buf,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            bs=2,
            sliding_window_size=window,
            window_kv_indices=indices_buf,
        )
        ref_indptr, ref_indices, ref_kv_lens, ref_starts = _reference(
            min_pos.cpu(),
            rows_per_req,
            req_pool_indices.cpu(),
            seq_lens.cpu(),
            window,
        )
        self.assertEqual(starts.cpu().tolist(), [20, 0])
        self.assertEqual(starts.cpu().tolist(), ref_starts)
        self.assertEqual(kv_lens.cpu().tolist(), ref_kv_lens)
        self.assertEqual(indptr.cpu().tolist(), ref_indptr)
        self.assertEqual(indices[: ref_indptr[-1]].cpu().tolist(), ref_indices)


if __name__ == "__main__":
    unittest.main()
