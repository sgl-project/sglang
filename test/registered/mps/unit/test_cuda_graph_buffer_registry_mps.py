"""MPS-only regression: graph fill copies KV slots despite a data_ptr collision."""

import dataclasses
import unittest
from unittest.mock import patch

import torch

from sglang.srt.model_executor import cuda_graph_buffer_registry as registry_module
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    GraphSlot,
    PaddingPolicy,
)
from sglang.test.ci.ci_register import register_mps_ci

register_mps_ci(est_time=1, suite="extra-unit-test-mps")


@dataclasses.dataclass
class _MiniForwardBatch:
    out_cache_loc: torch.Tensor


class TestMpsKvSlotFill(unittest.TestCase):
    def test_fill_copies_mps_kv_slots_despite_matching_data_ptr(self):
        registry = CudaGraphBufferRegistry(
            device=torch.device("cpu"), max_bs=4, max_num_tokens=8
        )
        registry.register_slot(
            GraphSlot(
                name="out_cache_loc",
                shape_fn=lambda bs, mt: (mt,),
                dtype=torch.int64,
                axis="tokens",
                padding_policy=PaddingPolicy.ZERO,
            )
        )
        dst = registry.get_slot("out_cache_loc").buffer[:2]
        dst.copy_(torch.tensor([1, 2]))
        src = torch.arange(1, 5)[2:]
        fb = _MiniForwardBatch(out_cache_loc=src)

        # Reproduce an MPS handle + byte offset collision without depending
        # on which buffers the allocator reuses.
        with (
            patch.object(
                registry_module,
                "same_tensor_view",
                registry_module._same_tensor_view_mps,
            ),
            patch.object(torch.Tensor, "is_mps", True),
            patch.object(src, "data_ptr", return_value=dst.data_ptr()),
        ):
            registry.fill_from(
                fb, raw_bs=2, padded_bs=2, raw_num_tokens=2, padded_num_tokens=2
            )
        self.assertEqual(dst.tolist(), [3, 4])

    def test_empty_cpu_slots_skip_offset_checks(self):
        # An idle DP rank can have two empty views with null data pointers.
        dst = torch.empty(0, dtype=torch.int64)
        src = torch.arange(4)[2:2]
        with (
            patch.object(
                registry_module,
                "same_tensor_view",
                registry_module._same_tensor_view_mps,
            ),
            patch.object(torch.Tensor, "storage_offset") as offset,
        ):
            self.assertTrue(registry_module.same_tensor_view(dst, src))
            offset.assert_not_called()


if __name__ == "__main__":
    unittest.main()
