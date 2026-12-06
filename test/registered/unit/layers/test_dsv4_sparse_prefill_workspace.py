"""Sparse-prefill scratch replacement must not retain its old allocation."""

import gc
import unittest
import weakref
from unittest import mock

import torch

from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
    SparsePrefillKVBuffer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _AllocationTracker:
    def __init__(self):
        self.real_empty = torch.empty
        self.storage_refs = []
        self.live_before_counts = []
        self.live_counts = []
        self.max_live_buffers = 0

    def __call__(self, *args, **kwargs):
        gc.collect()
        live_before_alloc = sum(r() is not None for r in self.storage_refs)
        self.live_before_counts.append(live_before_alloc)
        result = self.real_empty(*args, **kwargs)
        self.storage_refs.append(weakref.ref(result.untyped_storage()))
        gc.collect()
        live_count = sum(storage_ref() is not None for storage_ref in self.storage_refs)
        self.live_counts.append(live_count)
        self.max_live_buffers = max(self.max_live_buffers, live_count)
        return result


class TestSparsePrefillKVBuffer(CustomTestCase):
    def _assert_valid_view(self, *, owner, view, num_tokens, dtype):
        self.assertEqual(view.shape, (num_tokens, 1, 512))
        self.assertEqual(view.stride(), (512, 512, 1))
        self.assertEqual(view.dtype, dtype)
        self.assertEqual(view.storage_offset(), 0)
        self.assertEqual(view.data_ptr(), owner.data_ptr())
        self.assertEqual(
            view.untyped_storage().data_ptr(), owner.untyped_storage().data_ptr()
        )
        self.assertEqual(
            view.untyped_storage().nbytes(), owner.untyped_storage().nbytes()
        )

    def test_replacement_releases_previous_storage_before_allocating(self):
        """Growth must not need simultaneous old and new scratch buffers."""

        buffer = SparsePrefillKVBuffer(torch.device("cpu"))
        tracker = _AllocationTracker()
        head_source = (11, 22, 2)

        with mock.patch.object(torch, "empty", new=tracker):
            view, head_filled = buffer.get_with_head(2, head_source=head_source)
            self.assertFalse(head_filled)
            view, head_filled = buffer.get_with_head(2, head_source=head_source)
            self.assertTrue(head_filled)

            # Storage weakrefs stay live through any retained view, not just its owner.
            head = view[:1]
            tail = view[1:]
            del view, head, tail

            grown, head_filled = buffer.get_with_head(8, head_source=head_source)
            self.assertFalse(head_filled)
            self._assert_valid_view(
                owner=buffer._buffer,
                view=grown,
                num_tokens=8,
                dtype=torch.bfloat16,
            )
            del grown

            resized = buffer.get(5, dtype=torch.float16)
            self._assert_valid_view(
                owner=buffer._buffer,
                view=resized,
                num_tokens=5,
                dtype=torch.float16,
            )
            self.assertIsNone(buffer._head_source)

        self.assertEqual(tracker.live_before_counts, [0, 0, 0])
        self.assertEqual(tracker.live_counts, [1, 1, 1])
        self.assertEqual(tracker.max_live_buffers, 1)

    def test_failed_growth_is_empty_and_retryable(self):
        """Allocation failure must not leave stale capacity or head metadata."""

        buffer = SparsePrefillKVBuffer(torch.device("cpu"))
        head_source = (33, 44, 3)
        view, head_filled = buffer.get_with_head(3, head_source=head_source)
        self.assertFalse(head_filled)
        del view

        with mock.patch.object(
            torch, "empty", side_effect=RuntimeError("out of memory")
        ):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                buffer.get_with_head(9, head_source=head_source)

        capacity = buffer._buffer.shape[0] if buffer._buffer is not None else 0
        self.assertEqual(capacity, 0)
        self.assertIsNone(buffer._buffer)
        self.assertIsNone(buffer._head_source)
        self.assertFalse(
            any(isinstance(value, torch.Tensor) for value in vars(buffer).values())
        )

        retried, head_filled = buffer.get_with_head(5, head_source=head_source)
        self.assertFalse(head_filled)
        self._assert_valid_view(
            owner=buffer._buffer,
            view=retried,
            num_tokens=5,
            dtype=torch.bfloat16,
        )


if __name__ == "__main__":
    unittest.main()
