"""Edge-case regression tests for DeepSeek-V4.1 request-window packed KV copy/commit."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.kvcache.dsv4_request_window_copy import (
    commit_packed_rows,
    copy_packed_rows,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference_copy(src, dst, src_loc, dst_loc, page_size, layout):
    res = dst.clone()
    for s, d in zip(src_loc.tolist(), dst_loc.tolist()):
        if s < 0 or d < 0:
            continue
        if layout.is_interleaved:
            segments = ((layout.bytes_per_token, 0),)
        else:
            segments = (
                (layout.data_bytes, 0),
                (layout.scale_bytes, page_size * layout.data_bytes),
            )
        for width, base in segments:
            res[
                d // page_size,
                base + (d % page_size) * width : base + (d % page_size + 1) * width,
            ] = src[
                s // page_size,
                base + (s % page_size) * width : base + (s % page_size + 1) * width,
            ]
    return res


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDsv4RequestWindowCopyEdgeCases(CustomTestCase):
    def test_aliased_overlapping_shift_and_cyclic_permutation_race_free(self):
        page_size = 64
        num_pages = 128
        n = 4096
        for layout in (KVLayout.V41, KVLayout.V41_NEW):
            width = layout.page_bytes(page_size)
            for pattern in ("shift_by_1", "cyclic_perm"):
                with self.subTest(layout=layout, pattern=pattern):
                    buf = torch.randint(
                        0, 256, (num_pages, width), dtype=torch.uint8, device="cuda"
                    )
                    if pattern == "shift_by_1":
                        src_loc = torch.arange(0, n, dtype=torch.int32, device="cuda")
                        dst_loc = torch.arange(
                            1, n + 1, dtype=torch.int32, device="cuda"
                        )
                    else:
                        perm = torch.randperm(n, dtype=torch.int32, device="cuda")
                        src_loc = perm
                        dst_loc = torch.roll(perm, shifts=1)
                    expected = _reference_copy(
                        buf.cpu(),
                        buf.cpu(),
                        src_loc.cpu(),
                        dst_loc.cpu(),
                        page_size,
                        layout,
                    )
                    copy_packed_rows(
                        buf, buf, src_loc, dst_loc, page_size=page_size, layout=layout
                    )
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(buf.cpu(), expected))

    def test_aliased_overlap_cuda_graph_safe(self):
        layout = KVLayout.V41
        page_size = 64
        width = layout.page_bytes(page_size)
        n = 512
        buf = torch.randint(0, 256, (16, width), dtype=torch.uint8, device="cuda")
        src_loc = torch.arange(0, n, dtype=torch.int32, device="cuda")
        dst_loc = torch.arange(1, n + 1, dtype=torch.int32, device="cuda")
        # Warmup before capture
        copy_packed_rows(buf, buf, src_loc, dst_loc, page_size=page_size, layout=layout)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            copy_packed_rows(
                buf, buf, src_loc, dst_loc, page_size=page_size, layout=layout
            )

        buf.random_(0, 256)
        expected = _reference_copy(
            buf.cpu(), buf.cpu(), src_loc.cpu(), dst_loc.cpu(), page_size, layout
        )
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(buf.cpu(), expected))

    def test_negative_sentinels_skipped_without_oob(self):
        layout = KVLayout.V41
        page = 16
        width = layout.page_bytes(page)
        src_backing = torch.full((6, width), 0x33, dtype=torch.uint8, device="cuda")
        dst_backing = torch.full((6, width), 0x77, dtype=torch.uint8, device="cuda")
        src = src_backing[2:4]
        dst = dst_backing[2:4]

        copy_packed_rows(
            src,
            dst,
            torch.tensor([-1, 2], dtype=torch.int32, device="cuda"),
            torch.tensor([1, -1], dtype=torch.int32, device="cuda"),
            page_size=page,
            layout=layout,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.all(dst_backing == 0x77).item())

        tags_backing = torch.full((128,), -5, dtype=torch.int64, device="cuda")
        tags = tags_backing[32:96]
        win = SimpleNamespace(
            write_loc=torch.tensor([-1, 0, 1], dtype=torch.int32, device="cuda"),
            req=torch.tensor([0, -1, 0], dtype=torch.int64, device="cuda"),
            pos=torch.tensor([1, 2, -3], dtype=torch.int64, device="cuda"),
            commit_mask=torch.tensor(
                [True, True, True], dtype=torch.bool, device="cuda"
            ),
        )
        commit_packed_rows(
            src, dst, tags, win, page_size=page, capacity=16, layout=layout
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.all(dst_backing == 0x77).item())
        self.assertTrue(torch.all(tags_backing == -5).item())

    def test_commit_strided_window_tensors_and_tags(self):
        layout = KVLayout.V41
        page = 16
        capacity = 16
        width = layout.page_bytes(page)
        src = torch.randint(0, 255, (4, width), dtype=torch.uint8, device="cuda")
        dst = torch.full((4, width), 0xAA, dtype=torch.uint8, device="cuda")
        tags_full = torch.full((128,), -1, dtype=torch.int64, device="cuda")
        tags = tags_full[::2]

        win = SimpleNamespace(
            write_loc=torch.tensor([1, 99, 5, 99], dtype=torch.int32, device="cuda")[
                ::2
            ],
            req=torch.tensor([0, 99, 1, 99], dtype=torch.int64, device="cuda")[::2],
            pos=torch.tensor([3, 99, 7, 99], dtype=torch.int64, device="cuda")[::2],
            commit_mask=torch.tensor(
                [True, False, True, False], dtype=torch.bool, device="cuda"
            )[::2],
        )
        commit_packed_rows(
            src, dst, tags, win, page_size=page, capacity=capacity, layout=layout
        )
        torch.cuda.synchronize()

        self.assertEqual(tags[3].item(), 3)
        self.assertEqual(tags[16 + 7].item(), 7)
        self.assertTrue(torch.all(tags_full[1::2] == -1).item())
        self.assertTrue(
            torch.equal(dst[0, 3 * 512 : 4 * 512], src[0, 1 * 512 : 2 * 512])
        )
        self.assertTrue(
            torch.equal(dst[1, 7 * 512 : 8 * 512], src[0, 5 * 512 : 6 * 512])
        )

    def test_empty_and_validation(self):
        layout = KVLayout.V41
        page = 16
        width = layout.page_bytes(page)
        src = torch.zeros((2, width), dtype=torch.uint8, device="cuda")
        dst = torch.full((2, width), 0x55, dtype=torch.uint8, device="cuda")
        empty = torch.empty((0,), dtype=torch.int32, device="cuda")
        copy_packed_rows(src, dst, empty, empty, page_size=page, layout=layout)
        tags = torch.full((32,), -1, dtype=torch.int64, device="cuda")
        empty_win = SimpleNamespace(
            write_loc=empty,
            req=torch.empty((0,), dtype=torch.int64, device="cuda"),
            pos=torch.empty((0,), dtype=torch.int64, device="cuda"),
            commit_mask=torch.empty((0,), dtype=torch.bool, device="cuda"),
        )
        commit_packed_rows(
            src, dst, tags, empty_win, page_size=page, capacity=16, layout=layout
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.all(dst == 0x55).item())

        with self.assertRaises(ValueError):
            copy_packed_rows(
                src,
                dst,
                torch.zeros((2,), dtype=torch.int32, device="cuda"),
                torch.zeros((3,), dtype=torch.int32, device="cuda"),
                page_size=page,
                layout=layout,
            )
        with self.assertRaises(ValueError):
            copy_packed_rows(src, dst, empty, empty, page_size=0, layout=layout)
        with self.assertRaises(ValueError):
            commit_packed_rows(
                src, dst, tags, empty_win, page_size=page, capacity=0, layout=layout
            )


if __name__ == "__main__":
    unittest.main()
