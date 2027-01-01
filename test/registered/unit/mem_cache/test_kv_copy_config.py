import sys
from unittest.mock import patch

import pytest
import torch

from sglang.srt.mem_cache import memory_pool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _CustomTilingPool(memory_pool.MHATokenToKVPool):
    def _get_kv_copy_config(self, stride_bytes):
        return {
            "bytes_per_tile": 64,
            "byte_tiles": stride_bytes // 64,
            "num_warps": 2,
            "num_locs_upper": 32,
        }


def test_kv_copy_runs_with_the_subclass_tiling():
    copies = []

    def record_copy(ptrs, strides, tgt, src, num_locs, num_locs_upper, config):
        copies.append((len(tgt), num_locs_upper, config))

    with patch.object(memory_pool, "copy_all_layer_kv_cache_func", record_copy):
        _CustomTilingPool(
            size=1,
            page_size=1,
            dtype=torch.float16,
            head_num=4,
            head_dim=128,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
            enable_kv_cache_copy=True,
        )

    tiling = {
        "bytes_per_tile": 64,
        "byte_tiles": 16,
        "num_warps": 2,
        "num_locs_upper": 32,
    }
    assert copies == [(32, 32, tiling)]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
