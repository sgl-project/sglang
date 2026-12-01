"""Exercise the NPU allocator on both sides of the small-page dispatch threshold."""

import unittest
from unittest.mock import patch

import torch
from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices

from sglang.srt.hardware_backend.npu.allocator_npu import NPUPagedTokenToKVPoolAllocator
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=90, suite="extra-b-test-1-npu-a3")


class TestNpuPagedAllocator(CustomTestCase):
    def test_alloc_extend(self):
        page_size = 128
        for new_pages in (0, 1, 199, 200):
            with self.subTest(new_pages=new_pages):
                allocator = NPUPagedTokenToKVPoolAllocator(
                    size=(new_pages + 2) * page_size,
                    page_size=page_size,
                    dtype=torch.float16,
                    device="npu",
                    kvcache=None,
                    need_sort=False,
                )
                # Finish the first request's existing page and allocate new pages for the second.
                first_page = allocator.alloc(page_size)
                last = torch.stack((first_page[-2], first_page.new_tensor(-1)))
                prefix = torch.tensor([page_size - 1, 0], dtype=torch.int64)
                seq = torch.tensor(
                    [page_size, new_pages * page_size], dtype=torch.int64
                )
                with patch(
                    "sgl_kernel_npu.operators.mem_cache.alloc_extend_indices",
                    wraps=alloc_extend_indices,
                ) as public_op:
                    slots = allocator.alloc_extend(
                        prefix.npu(),
                        prefix,
                        seq.npu(),
                        seq,
                        last,
                        1 + new_pages * page_size,
                        num_new_pages=new_pages,
                    )
                if new_pages < 200:
                    public_op.assert_called_once()
                    self.assertEqual(
                        public_op.call_args.kwargs["impl"], "triton_small_page"
                    )
                else:
                    public_op.assert_not_called()

                expected = torch.arange(
                    2 * page_size - 1, (2 + new_pages) * page_size, dtype=torch.int32
                )
                torch.testing.assert_close(slots.cpu(), expected)
                self.assertEqual(allocator.free_pages.cpu().tolist(), [new_pages + 2])


if __name__ == "__main__":
    unittest.main()
