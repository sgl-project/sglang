"""Unit tests for ``NPUPagedTokenToKVPoolAllocator``.

Covers CPU-mirror page counting in ``alloc_extend`` (avoiding a blocking
device-to-host ``.item()`` sync) and the zero-new-pages fast path in
``alloc_decode`` (skipping redundant device ops when no page boundary is
crossed).
"""

import sys
import types
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.allocator_npu import (
    NPUPagedTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class _NoSyncTensor(torch.Tensor):
    """Device-tensor stand-in that fails if host-blocking sync methods are called."""

    def item(self, *args, **kwargs):
        raise AssertionError("device tensor .item() sync must not be called")

    def cpu(self, *args, **kwargs):
        raise AssertionError("device tensor .cpu() sync must not be called")


@contextmanager
def _patch_alloc_extend_indices(fake_fn):
    """Inject mock ``sgl_kernel_npu.operators.mem_cache`` without the wheel."""
    pkg = types.ModuleType("sgl_kernel_npu")
    ops = types.ModuleType("sgl_kernel_npu.operators")
    mem_cache = types.ModuleType("sgl_kernel_npu.operators.mem_cache")
    mem_cache.alloc_extend_indices = fake_fn
    ops.mem_cache = mem_cache
    pkg.operators = ops
    with patch.dict(
        sys.modules,
        {
            "sgl_kernel_npu": pkg,
            "sgl_kernel_npu.operators": ops,
            "sgl_kernel_npu.operators.mem_cache": mem_cache,
        },
    ):
        yield


def _make_allocator(num_pages: int = 32, page_size: int = 128):
    kvcache = SimpleNamespace(
        device="cpu",
        size=num_pages * page_size,
    )
    return NPUPagedTokenToKVPoolAllocator(
        size=num_pages * page_size,
        page_size=page_size,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=kvcache,
        need_sort=False,
    )


class TestNPUPagedTokenToKVPoolAllocator(unittest.TestCase):
    def test_alloc_extend_uses_cpu_mirrors_without_device_sync(self):
        alloc = _make_allocator(num_pages=256, page_size=128)
        prefix_lens_cpu = torch.tensor([0, 64, 128], dtype=torch.int32)
        seq_lens_cpu = torch.tensor([128, 256, 300], dtype=torch.int32)
        prefix_lens_dev = _NoSyncTensor(prefix_lens_cpu.clone())
        seq_lens_dev = _NoSyncTensor(seq_lens_cpu.clone())
        last_loc = torch.tensor([-1, 63, 255], dtype=torch.int32)
        extend_num_tokens = int((seq_lens_cpu - prefix_lens_cpu).sum().item())
        initial_free = len(alloc.free_pages)
        received_calls = []

        def fake_alloc_extend_indices(
            p_lens,
            s_lens,
            l_loc,
            free_pages,
            page_size,
            out_indices,
            max_ext,
            *,
            num_new_pages=None,
        ):
            received_calls.append((max_ext, num_new_pages))
            out_indices.copy_(torch.arange(extend_num_tokens, dtype=out_indices.dtype))

        with (
            patch(
                "sglang.srt.hardware_backend.npu.allocator_npu.get_num_new_pages",
                wraps=get_num_new_pages,
            ) as mock_count,
            _patch_alloc_extend_indices(fake_alloc_extend_indices),
        ):
            out = alloc.alloc_extend(
                prefix_lens=prefix_lens_dev,
                prefix_lens_cpu=prefix_lens_cpu,
                seq_lens=seq_lens_dev,
                seq_lens_cpu=seq_lens_cpu,
                last_loc=last_loc,
                extend_num_tokens=extend_num_tokens,
            )

        # Expected new pages: req0=(1-0)=1, req1=(2-1)=1, req2=(3-1)=2 -> total 4.
        mock_count.assert_called_once()
        self.assertEqual(received_calls, [(extend_num_tokens, 4)])
        self.assertEqual(len(alloc.free_pages), initial_free - 4)
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(out.numel(), extend_num_tokens)

    def test_alloc_extend_fallback_when_cpu_mirrors_none(self):
        alloc = _make_allocator(num_pages=256, page_size=128)
        prefix_lens = torch.tensor([0, 128], dtype=torch.int32)
        seq_lens = torch.tensor([100, 260], dtype=torch.int32)
        last_loc = torch.tensor([-1, 255], dtype=torch.int32)
        extend_num_tokens = int((seq_lens - prefix_lens).sum().item())
        initial_free = len(alloc.free_pages)

        def fake_alloc_extend_indices(
            p_lens, s_lens, l_loc, free_pages, page_size, out_indices, max_ext
        ):
            out_indices.copy_(torch.arange(extend_num_tokens, dtype=out_indices.dtype))

        with _patch_alloc_extend_indices(fake_alloc_extend_indices):
            out = alloc.alloc_extend(
                prefix_lens=prefix_lens,
                prefix_lens_cpu=None,
                seq_lens=seq_lens,
                seq_lens_cpu=None,
                last_loc=last_loc,
                extend_num_tokens=extend_num_tokens,
            )

        # Expected new pages: req0=(1-0)=1, req1=(3-1)=2 -> total 3.
        self.assertEqual(len(alloc.free_pages), initial_free - 3)
        self.assertEqual(out.numel(), extend_num_tokens)

    def test_alloc_extend_explicit_zero_new_pages_skips_count_and_slice(self):
        alloc = _make_allocator(num_pages=16, page_size=128)
        prefix_lens = _NoSyncTensor(torch.tensor([10, 20], dtype=torch.int32))
        seq_lens = _NoSyncTensor(torch.tensor([30, 40], dtype=torch.int32))
        last_loc = torch.tensor([9, 147], dtype=torch.int32)
        free_before = alloc.free_pages

        def fake_alloc_extend_indices(
            p_lens, s_lens, l_loc, free_pages, page_size, out_indices, max_ext
        ):
            out_indices.copy_(torch.arange(40, dtype=out_indices.dtype))

        with (
            patch(
                "sglang.srt.hardware_backend.npu.allocator_npu.get_num_new_pages",
                side_effect=AssertionError("get_num_new_pages must not be called"),
            ),
            _patch_alloc_extend_indices(fake_alloc_extend_indices),
        ):
            out = alloc.alloc_extend(
                prefix_lens=prefix_lens,
                prefix_lens_cpu=None,
                seq_lens=seq_lens,
                seq_lens_cpu=None,
                last_loc=last_loc,
                extend_num_tokens=40,
                num_new_pages=0,
            )

        self.assertEqual(out.numel(), 40)
        self.assertIs(alloc.free_pages, free_before)

    def test_alloc_extend_returns_none_when_insufficient_free_pages(self):
        alloc = _make_allocator(num_pages=2, page_size=128)
        prefix_lens_cpu = torch.tensor([0], dtype=torch.int32)
        seq_lens_cpu = torch.tensor([512], dtype=torch.int32)
        free_before = alloc.free_pages

        out = alloc.alloc_extend(
            prefix_lens=_NoSyncTensor(prefix_lens_cpu.clone()),
            prefix_lens_cpu=prefix_lens_cpu,
            seq_lens=_NoSyncTensor(seq_lens_cpu.clone()),
            seq_lens_cpu=seq_lens_cpu,
            last_loc=torch.tensor([-1], dtype=torch.int32),
            extend_num_tokens=512,
        )

        self.assertIsNone(out)
        self.assertIs(alloc.free_pages, free_before)

    def test_alloc_decode_zero_new_pages_skips_cumsum(self):
        alloc = _make_allocator(num_pages=16, page_size=128)
        seq_lens = torch.tensor([2, 64, 128, 256], dtype=torch.int32)
        last_loc = torch.tensor([128, 190, 254, 510], dtype=torch.int32)
        free_before = alloc.free_pages

        with patch("torch.cumsum", side_effect=AssertionError("cumsum must not run")):
            out = alloc.alloc_decode(
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens,
                last_loc=last_loc,
            )

        self.assertTrue(torch.equal(out, (last_loc + 1).int()))
        self.assertIs(alloc.free_pages, free_before)

    def test_alloc_decode_crossing_page_boundary(self):
        alloc = _make_allocator(num_pages=16, page_size=128)
        # req 0 & req 2 cross into a new page (seq_len % 128 == 1); req 1 does not.
        seq_lens = torch.tensor([129, 64, 257], dtype=torch.int32)
        last_loc = torch.tensor([255, 190, 511], dtype=torch.int32)
        expected_pages = alloc.free_pages[:2].clone()
        initial_free = len(alloc.free_pages)

        out = alloc.alloc_decode(
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            last_loc=last_loc,
        )

        expected = torch.tensor(
            [
                int(expected_pages[0].item()) * 128,
                191,
                int(expected_pages[1].item()) * 128,
            ],
            dtype=torch.int32,
        )
        self.assertTrue(torch.equal(out, expected))
        self.assertEqual(len(alloc.free_pages), initial_free - 2)


if __name__ == "__main__":
    unittest.main()
