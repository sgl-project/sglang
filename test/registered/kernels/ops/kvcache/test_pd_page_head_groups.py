"""The MoRI whole-page receive path must only rewrite transferred KV and SWA pages."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.kernels.ops.kvcache import pd_page_head_groups
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.page_head_groups import reorder_landed_pages
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


class TestPageHeadGroups(CustomTestCase):
    def test_reorder_landed_pages(self):
        device = torch.device("cuda")
        groups, rows = 4, 64
        kv_pages = np.array([5, 1, 3], dtype=np.int32)
        swa_pages = np.array([4, 2], dtype=np.int32)
        tensors = []
        expected = []

        def buffer(chunk, pages):
            data = np.arange(6 * groups * rows * chunk, dtype=np.int32).reshape(
                6, groups, rows, chunk
            )
            data += len(tensors) * 1000000
            tensors.append(torch.tensor(data, device=device))
            # Build the reference from token rows across all groups.
            result = data.copy()
            result[pages] = data[pages].transpose(0, 2, 1, 3).reshape(data[pages].shape)
            expected.append(result)
            return tensors[-1].data_ptr(), data[0].nbytes

        key, value = buffer(32, kv_pages), buffer(32, kv_pages)
        window = buffer(16, swa_pages)
        other = buffer(16, [])
        args = SimpleNamespace(
            page_size=rows,
            kv_data_ptrs=[key[0], value[0]],
            kv_item_lens=[key[1], value[1]],
            state_types=[StateType.MAMBA, StateType.SWA],
            state_data_ptrs=[[other[0]], [window[0]]],
            state_item_lens=[[other[1]], [window[1]]],
        )
        # Force multiple launches, including one spanning the two KV buffers.
        with patch.object(pd_page_head_groups, "_SCRATCH_BYTES", 2 * key[1]):
            reorder_landed_pages(args, groups, kv_pages, [kv_pages, swa_pages], device)
        for tensor, reference in zip(tensors, expected):
            np.testing.assert_array_equal(tensor.cpu().numpy(), reference)


if __name__ == "__main__":
    unittest.main()
