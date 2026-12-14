"""Request-window copies preserve data, scales, padding and graph addresses."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.kvcache.dsv4_request_window_copy import (
    commit_packed_rows,
    copy_packed_rows,
)
from sglang.srt.mem_cache.dsv41_request_window import (
    RequestWindowSpec,
    copy_packed_tokens,
    window_layout,
)
from sglang.srt.mem_cache.kv.memory.request_window import RequestWindowMemory
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


def reference(src, dst, source, target, page, layout):
    # Independent scalar row slicing also checks every untouched padding byte.
    result = dst.clone()
    for s, d in zip(source.tolist(), target.tolist()):
        if layout.is_interleaved:
            rows = ((layout.bytes_per_token, 0),)
        else:
            rows = (
                (layout.data_bytes, 0),
                (layout.scale_bytes, page * layout.data_bytes),
            )
        for width, base in rows:
            result[
                d // page, base + d % page * width : base + (d % page + 1) * width
            ] = src[s // page, base + s % page * width : base + (s % page + 1) * width]
    return result


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestRequestWindowCopy(CustomTestCase):
    def test_layouts_pages_and_strides(self):
        for layout in KVLayout:
            for page in (16, 64, 256):
                for count in (0, 1, 17, 129):
                    with self.subTest(layout=layout, page=page, count=count):
                        width = layout.page_bytes(page)
                        src = torch.randint(
                            0, 256, (12, width + 64), dtype=torch.uint8
                        )[:, :width]
                        dst = torch.full((12, width + 128), 193, dtype=torch.uint8)[
                            :, :width
                        ]
                        source = (torch.arange(count) * 7 + page - 1) % (12 * page)
                        target = torch.randperm(12 * page)[:count]
                        expected = reference(src, dst, source, target, page, layout)
                        sg = torch.empty(
                            (12, width + 64), dtype=torch.uint8, device="cuda"
                        )[:, :width]
                        dg = torch.empty(
                            (12, width + 128), dtype=torch.uint8, device="cuda"
                        )[:, :width]
                        sg.copy_(src)
                        dg.copy_(dst)
                        # Non-contiguous location arrays, mixed integer widths.
                        sl = torch.zeros(count * 2, dtype=torch.int32, device="cuda")[
                            ::2
                        ]
                        dl = torch.zeros(count * 2, dtype=torch.int64, device="cuda")[
                            ::2
                        ]
                        sl.copy_(source)
                        dl.copy_(target)
                        copy_packed_tokens(
                            sg, dg, sl, dl, page_size=page, layout=layout
                        )
                        torch.testing.assert_close(dg.cpu(), expected, rtol=0, atol=0)

    def test_graph_replay_refreshes_locations(self):
        page, layout = 64, KVLayout.V41
        src = torch.randint(
            0, 256, (8, layout.page_bytes(page)), dtype=torch.uint8, device="cuda"
        )
        dst = torch.full_like(src, 193)
        source = torch.arange(128, dtype=torch.int64, device="cuda")
        target = source.clone()
        copy_packed_tokens(src, dst, source, target, page_size=page, layout=layout)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            copy_packed_tokens(src, dst, source, target, page_size=page, layout=layout)
        for offset in (63, 127, 256):
            source.copy_(torch.arange(128, device="cuda") + offset)
            target.copy_(torch.arange(128, device="cuda") + 128)
            dst.fill_(193)
            expected = reference(
                src.cpu(), dst.cpu(), source.cpu(), target.cpu(), page, layout
            )
            graph.replay()
            torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)

    def test_commit_retained_rows(self):
        for fmt in KVLayout:
            for lens in ([1, 17, 257], [16384], [300, 37, 600]):
                with self.subTest(layout=fmt, lengths=lens):
                    self._check_commit(fmt, lens, graph=False)

    def test_commit_graph_refreshes_metadata(self):
        for fmt in KVLayout:
            self._check_commit(fmt, [300, 37, 600], graph=True)

    def _check_commit(self, fmt, lens, graph):
        page, capacity = 64, 256

        spec = RequestWindowSpec.create(
            num_slots=8,
            layers=2,
            page_size=page,
            capacity=capacity,
            workspace_rows=sum(lens) + len(lens) * 128,
            kv_layout=fmt,
        )
        memory = RequestWindowMemory(spec, dtype=torch.uint8, device="cuda")
        window = memory.view

        def metadata(lengths, shift):
            req = torch.cat(
                [
                    torch.full((n,), i + 1, dtype=torch.int64, device="cuda")
                    for i, n in enumerate(lengths)
                ]
            )
            pos = torch.cat(
                [torch.arange(n, device="cuda") + 191 + shift for n in lengths]
            )
            return window_layout(
                req,
                pos,
                zero_row=window.zero_row,
                capacity=capacity,
                num_groups=len(lengths),
            )

        active = metadata(lens, 0)
        window.activate(active)
        src = window.workspace.kv_buffer[0]
        src.random_(0, 256)
        # History preparation is already complete: test the real commit method.
        window.prepared = (1, False)
        window.commit(1)
        captured = None
        if graph:
            captured = torch.cuda.CUDAGraph()
            window.prepared = (1, True)
            with torch.cuda.graph(captured):
                window.commit(1)
        for iteration in range(3):
            lengths = [17, 320, 600] if graph and iteration % 2 else lens
            active.copy_(metadata(lengths, iteration * 137))
            src.random_(0, 256)
            window.state.kv_buffer[1].fill_(193)
            window.tags.fill_(-1)
            keep = active.commit_mask.cpu()
            source = active.write_loc.cpu()[keep]
            positions = active.pos.cpu()[keep]
            target = active.req.cpu()[keep] * capacity + positions % capacity
            expected = reference(
                src.cpu(), window.state.kv_buffer[1].cpu(), source, target, page, fmt
            )
            expected_tags = window.tags[1].cpu().clone()
            expected_tags[target] = positions
            if captured is None:
                window.prepared = (1, False)
                window.commit(1)
            else:
                captured.replay()
            torch.testing.assert_close(
                window.state.kv_buffer[1].cpu(), expected, rtol=0, atol=0
            )
            torch.testing.assert_close(
                window.tags[1].cpu(), expected_tags, rtol=0, atol=0
            )
            self.assertTrue(torch.all(window.tags[0] == -1).item())

    def test_aliased_overlapping_shift_cyclic_and_cuda_graph(self):
        layout, page_size, num_pages, n = KVLayout.V41, 64, 128, 4096
        width = layout.page_bytes(page_size)
        src_loc = torch.arange(0, n, dtype=torch.int32, device="cuda")
        dst_loc = torch.arange(1, n + 1, dtype=torch.int32, device="cuda")

        for _ in range(10):
            buf = torch.randint(
                0, 256, (num_pages, width), dtype=torch.uint8, device="cuda"
            )
            ref = buf.clone()
            expected = ref.clone()
            copy_packed_rows(
                ref, expected, src_loc, dst_loc, page_size=page_size, layout=layout
            )
            copy_packed_rows(
                buf, buf, src_loc, dst_loc, page_size=page_size, layout=layout
            )
            torch.testing.assert_close(buf, expected, rtol=0, atol=0)

        # Overlapping views via DLPack and sliced storage (distinct UntypedStorage bases).
        dl_slab = torch.randint(0, 256, (6, width), dtype=torch.uint8, device="cuda")
        dl_idx = torch.arange(0, 256, dtype=torch.int32, device="cuda")
        for make_dst in (
            lambda s: torch.from_dlpack(s[1:6]),
            lambda s: torch.empty(0, dtype=torch.uint8, device="cuda").set_(
                s.untyped_storage()[width:], 0, (5, width), (width, 1)
            ),
        ):
            work = dl_slab.clone()
            expected_dl = work[1:6].clone()
            copy_packed_rows(
                dl_slab[:5],
                expected_dl,
                dl_idx,
                dl_idx,
                page_size=page_size,
                layout=layout,
            )
            dst_alias = make_dst(work)
            copy_packed_rows(
                work[:5], dst_alias, dl_idx, dl_idx, page_size=page_size, layout=layout
            )
            torch.testing.assert_close(dst_alias, expected_dl, rtol=0, atol=0)

        # Single-row intra-row byte-shifted overlap across warps.
        shift_backing = torch.randint(
            0, 256, (2, width + 128), dtype=torch.uint8, device="cuda"
        )
        shift_ref = shift_backing.clone()
        one = torch.tensor([0], dtype=torch.int32, device="cuda")
        exp_one = shift_ref[:, 128 : width + 128].clone()
        copy_packed_rows(
            shift_ref[:, :width], exp_one, one, one, page_size=page_size, layout=layout
        )
        copy_packed_rows(
            shift_backing[:, :width],
            shift_backing[:, 128 : width + 128],
            one,
            one,
            page_size=page_size,
            layout=layout,
        )
        torch.testing.assert_close(
            shift_backing[:, 128 : width + 128], exp_one, rtol=0, atol=0
        )

        # Cyclic permutation with negative sentinel rows.
        small_buf = torch.randint(0, 256, (4, width), dtype=torch.uint8, device="cuda")
        ref_small = small_buf.clone()
        cyc_src = torch.tensor([0, 1, 2, -1, 4, 5], dtype=torch.int32, device="cuda")
        cyc_dst = torch.tensor([1, 2, 0, 7, -1, 4], dtype=torch.int32, device="cuda")
        expected_small = reference(
            ref_small.cpu(),
            ref_small.cpu(),
            torch.tensor([0, 1, 2, 5]),
            torch.tensor([1, 2, 0, 4]),
            page_size,
            layout,
        )
        copy_packed_rows(
            small_buf, small_buf, cyc_src, cyc_dst, page_size=page_size, layout=layout
        )
        torch.testing.assert_close(small_buf.cpu(), expected_small, rtol=0, atol=0)

        # Overlapping views of the same backing storage inside CUDA graph capture/replay.
        slab = torch.randint(0, 256, (6, width), dtype=torch.uint8, device="cuda")
        src_view = slab[:5]
        dst_view = slab[1:6]
        g_src = torch.arange(0, 256, dtype=torch.int32, device="cuda")
        g_dst = torch.arange(0, 256, dtype=torch.int32, device="cuda")
        copy_packed_rows(
            src_view, dst_view, g_src, g_dst, page_size=page_size, layout=layout
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            copy_packed_rows(
                src_view, dst_view, g_src, g_dst, page_size=page_size, layout=layout
            )
        slab.random_(0, 256)
        snap = slab.clone()
        exp_dst = snap[1:6].clone()
        copy_packed_rows(
            snap[:5], exp_dst, g_src, g_dst, page_size=page_size, layout=layout
        )
        graph.replay()
        torch.testing.assert_close(dst_view, exp_dst, rtol=0, atol=0)

    def test_negative_sentinels_leave_guard_memory_untouched(self):
        layout, page_size, capacity = KVLayout.V41, 64, 64
        width = layout.page_bytes(page_size)
        slab_s = torch.randint(0, 256, (5, width), dtype=torch.uint8, device="cuda")
        slab_d = torch.full((5, width), 0xB7, dtype=torch.uint8, device="cuda")
        d_before0, d_before4 = slab_d[0].clone(), slab_d[4].clone()

        src_loc = torch.tensor([-1, 3, 5, -7], dtype=torch.int32, device="cuda")
        dst_loc = torch.tensor([2, -1, 8, -3], dtype=torch.int32, device="cuda")
        expected = reference(
            slab_s[1:-1].cpu(),
            slab_d[1:-1].cpu(),
            torch.tensor([5]),
            torch.tensor([8]),
            page_size,
            layout,
        )
        copy_packed_rows(
            slab_s[1:-1],
            slab_d[1:-1],
            src_loc,
            dst_loc,
            page_size=page_size,
            layout=layout,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(slab_d[0], d_before0, rtol=0, atol=0)
        torch.testing.assert_close(slab_d[4], d_before4, rtol=0, atol=0)
        torch.testing.assert_close(slab_d[1:-1].cpu(), expected, rtol=0, atol=0)

        # Negative write_loc / req / pos sentinels in commit_packed_rows.
        slab_c = torch.full((5, width), 0xC9, dtype=torch.uint8, device="cuda")
        c_before0, c_before4 = slab_c[0].clone(), slab_c[4].clone()
        tags_slab = torch.full((3 * capacity,), -99, dtype=torch.int64, device="cuda")
        tags_before0 = tags_slab[:capacity].clone()
        tags_view = tags_slab[capacity : 2 * capacity]
        window = SimpleNamespace(
            write_loc=torch.tensor([-1, 4, 5, 6], dtype=torch.int32, device="cuda"),
            req=torch.tensor([0, -1, 0, 0], dtype=torch.int64, device="cuda"),
            pos=torch.tensor([1, 2, -1, 9], dtype=torch.int64, device="cuda"),
            commit_mask=torch.tensor(
                [True, True, True, True], dtype=torch.bool, device="cuda"
            ),
        )
        expected_c = reference(
            slab_s[1:-1].cpu(),
            slab_c[1:-1].cpu(),
            torch.tensor([6]),
            torch.tensor([9]),
            page_size,
            layout,
        )
        commit_packed_rows(
            slab_s[1:-1],
            slab_c[1:-1],
            tags_view,
            window,
            page_size=page_size,
            capacity=capacity,
            layout=layout,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(slab_c[0], c_before0, rtol=0, atol=0)
        torch.testing.assert_close(slab_c[4], c_before4, rtol=0, atol=0)
        torch.testing.assert_close(tags_slab[:capacity], tags_before0, rtol=0, atol=0)
        torch.testing.assert_close(slab_c[1:-1].cpu(), expected_c, rtol=0, atol=0)
        self.assertEqual(tags_view[9].item(), 9)
        self.assertTrue(torch.all(tags_view[:9] == -99).item())
        self.assertTrue(torch.all(tags_view[10:] == -99).item())

    def test_commit_packed_rows_strided_views_and_aliasing(self):
        layout, page_size, capacity = KVLayout.V41, 64, 64
        width = layout.page_bytes(page_size)
        src_backing = torch.randint(
            0, 256, (4, width + 64), dtype=torch.uint8, device="cuda"
        )
        dst_backing = torch.full(
            (4, width + 128), 0x42, dtype=torch.uint8, device="cuda"
        )
        src, dst = src_backing[:, :width], dst_backing[:, :width]
        dst_pad_before = dst_backing[:, width:].clone()

        tags_backing = torch.full(
            (2 * capacity * 2,), -7, dtype=torch.int64, device="cuda"
        )
        tags = tags_backing[::2]
        tags_odd_before = tags_backing[1::2].clone()

        wloc_backing = torch.tensor(
            [3, 99, 7, 99, 11, 99], dtype=torch.int32, device="cuda"
        )
        req_backing = torch.tensor(
            [0, 99, 1, 99, 1, 99], dtype=torch.int64, device="cuda"
        )
        pos_backing = torch.tensor(
            [5, 99, 12, 99, 13, 99], dtype=torch.int64, device="cuda"
        )
        keep_backing = torch.tensor(
            [True, False, False, True, True, False], dtype=torch.bool, device="cuda"
        )
        window = SimpleNamespace(
            write_loc=wloc_backing[::2],
            req=req_backing[::2],
            pos=pos_backing[::2],
            commit_mask=keep_backing[::2],
        )
        expected = reference(
            src.cpu(),
            dst.cpu(),
            torch.tensor([3, 11]),
            torch.tensor([5, capacity + 13]),
            page_size,
            layout,
        )
        commit_packed_rows(
            src,
            dst,
            tags,
            window,
            page_size=page_size,
            capacity=capacity,
            layout=layout,
        )
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            dst_backing[:, width:], dst_pad_before, rtol=0, atol=0
        )
        torch.testing.assert_close(tags_backing[1::2], tags_odd_before, rtol=0, atol=0)
        self.assertEqual(tags[5].item(), 5)
        self.assertEqual(tags[capacity + 13].item(), 13)
        self.assertEqual(tags[capacity + 12].item(), -7)

        # Aliased commit_packed_rows (in-place shift within same buffer).
        alias_buf = torch.randint(0, 256, (8, width), dtype=torch.uint8, device="cuda")
        alias_ref = alias_buf.clone()
        alias_tags = torch.full((512,), -1, dtype=torch.int64, device="cuda")
        n_rows = 256
        alias_window = SimpleNamespace(
            write_loc=torch.arange(0, n_rows, dtype=torch.int32, device="cuda"),
            req=torch.zeros(n_rows, dtype=torch.int64, device="cuda"),
            pos=torch.arange(1, n_rows + 1, dtype=torch.int64, device="cuda"),
            commit_mask=torch.ones(n_rows, dtype=torch.bool, device="cuda"),
        )
        exp_alias = alias_ref.clone()
        exp_tags = alias_tags.clone()
        commit_packed_rows(
            alias_ref,
            exp_alias,
            exp_tags,
            alias_window,
            page_size=page_size,
            capacity=512,
            layout=layout,
        )
        commit_packed_rows(
            alias_buf,
            alias_buf,
            alias_tags,
            alias_window,
            page_size=page_size,
            capacity=512,
            layout=layout,
        )
        torch.testing.assert_close(alias_buf, exp_alias, rtol=0, atol=0)
        torch.testing.assert_close(alias_tags, exp_tags, rtol=0, atol=0)

    def test_empty_batches_and_validation(self):
        layout, page_size = KVLayout.V41, 64
        width = layout.page_bytes(page_size)
        src = torch.zeros((2, width), dtype=torch.uint8, device="cuda")
        dst = torch.full((2, width), 0x55, dtype=torch.uint8, device="cuda")
        dst_before = dst.clone()
        empty = torch.empty((0,), dtype=torch.int32, device="cuda")
        tags = torch.full((64,), -1, dtype=torch.int64, device="cuda")

        copy_packed_rows(src, dst, empty, empty, page_size=page_size, layout=layout)
        torch.testing.assert_close(dst, dst_before, rtol=0, atol=0)

        empty_win = SimpleNamespace(
            write_loc=empty,
            req=torch.empty((0,), dtype=torch.int64, device="cuda"),
            pos=torch.empty((0,), dtype=torch.int64, device="cuda"),
            commit_mask=torch.empty((0,), dtype=torch.bool, device="cuda"),
        )
        commit_packed_rows(
            src, dst, tags, empty_win, page_size=page_size, capacity=64, layout=layout
        )
        torch.testing.assert_close(dst, dst_before, rtol=0, atol=0)

        with self.assertRaises(ValueError):
            copy_packed_rows(
                src,
                dst,
                torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                torch.tensor([0], dtype=torch.int32, device="cuda"),
                page_size=page_size,
                layout=layout,
            )
        with self.assertRaises(ValueError):
            copy_packed_rows(src, dst, empty, empty, page_size=0, layout=layout)
        with self.assertRaises(ValueError):
            commit_packed_rows(
                src,
                dst,
                tags,
                empty_win,
                page_size=page_size,
                capacity=0,
                layout=layout,
            )
        with self.assertRaises(ValueError):
            copy_packed_rows(
                src.t(), dst, empty, empty, page_size=page_size, layout=layout
            )
        with self.assertRaises(ValueError):
            copy_packed_rows(
                torch.zeros((2, width // 2), dtype=torch.uint8, device="cuda"),
                dst,
                empty,
                empty,
                page_size=page_size,
                layout=layout,
            )
        with self.assertRaises(ValueError):
            copy_packed_rows(
                src,
                dst,
                torch.empty(0, dtype=torch.float32, device="cuda"),
                empty,
                page_size=page_size,
                layout=layout,
            )
        with self.assertRaises(ValueError):
            commit_packed_rows(
                src,
                dst,
                torch.zeros(64, dtype=torch.bool, device="cuda"),
                empty_win,
                page_size=page_size,
                capacity=64,
                layout=layout,
            )
        with self.assertRaises(ValueError):
            commit_packed_rows(
                src,
                dst,
                tags,
                SimpleNamespace(
                    write_loc=empty,
                    req=empty,
                    pos=empty,
                    commit_mask=torch.empty(0, dtype=torch.int32, device="cuda"),
                ),
                page_size=page_size,
                capacity=64,
                layout=layout,
            )


if __name__ == "__main__":
    unittest.main()
