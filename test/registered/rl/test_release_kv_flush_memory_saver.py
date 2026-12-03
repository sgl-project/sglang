"""CUDA regression test for releasing KV memory with a device-writing aux pool."""

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

try:
    import torch_memory_saver
except ImportError:
    torch_memory_saver = None


def _run_child_verification():
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
    from sglang.srt.layers.attention.minicpm.cache import attach_compressed_cache
    from sglang.srt.managers import scheduler as scheduler_mod
    from sglang.srt.managers.io_struct import (
        ReleaseMemoryOccupationReqInput,
        ResumeMemoryOccupationReqInput,
    )
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components import (
        weight_updater as weight_updater_mod,
    )
    from sglang.srt.managers.scheduler_components.weight_updater import (
        SchedulerWeightUpdaterManager,
    )
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

    adapter = TorchMemorySaverAdapter.create(enable=True)
    assert adapter.enabled, "torch_memory_saver preload hook must be enabled"

    class _DummyKV:
        pass

    req_pool = ReqToTokenPool(
        size=64, row_width=4096, device="cuda", enable_memory_saver=True
    )
    allocator = PagedTokenToKVPoolAllocator(
        size=4096,
        page_size=1,
        dtype=torch.bfloat16,
        device="cuda",
        kvcache=_DummyKV(),
        need_sort=False,
    )
    attach_compressed_cache(
        req_pool,
        allocator,
        kernel_size=32,
        kernel_stride=16,
        enable_memory_saver=True,
    )

    scheduler = object.__new__(Scheduler)
    scheduler.pause_state = SimpleNamespace(paused=True)
    scheduler.is_fully_idle = lambda ignore_waiting=False: True
    scheduler.cur_batch_for_debug = None
    scheduler.last_batch = None
    scheduler.uocr_runtime = None
    scheduler.tree_cache = MagicMock()
    scheduler.req_to_token_pool = req_pool
    scheduler.token_to_kv_pool_allocator = allocator
    scheduler.grammar_manager = MagicMock()
    scheduler.metrics_reporter = SimpleNamespace(
        reset_metrics=MagicMock(), is_stats_logging_rank=False
    )
    scheduler.draft_worker = None
    scheduler.invariant_checker = MagicMock()
    scheduler.gc_freezer = MagicMock()
    scheduler.waiting_queue = []
    scheduler.running_batch = SimpleNamespace(reqs=[])
    scheduler.disaggregation_mode = None
    scheduler.request_lists = lambda: {}

    updater = object.__new__(SchedulerWeightUpdaterManager)
    updater.scheduler = scheduler
    updater.is_fully_idle = scheduler.is_fully_idle
    updater.memory_saver_adapter = adapter
    updater.flush_cache = scheduler.flush_cache
    updater.offload_tags = set()
    runner = SimpleNamespace(req_to_token_pool=req_pool)
    updater.tp_worker = SimpleNamespace(
        weight_update_runners=lambda: [("target", runner)]
    )
    updater.draft_worker = None
    scheduler.weight_updater = updater

    torch.cuda.synchronize()
    with (
        patch.object(
            weight_updater_mod,
            "control_request_all_gather_object",
            side_effect=lambda x: [x],
        ),
        patch.object(weight_updater_mod, "control_request_barrier"),
        patch.object(weight_updater_mod, "assert_empty"),
    ):
        rel = updater.release_memory_occupation(
            ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
        )
        assert rel.success, rel.message
        torch.cuda.synchronize()

        # External flush_cache while KV region is paused must not fault and must
        # still drop cached multimodal embeddings.
        with patch.object(scheduler_mod, "clear_mm_embedding_cache") as clear_mm:
            assert scheduler.flush_cache() is True
            assert clear_mm.call_count == 1
        torch.cuda.synchronize()

        res = updater.resume_memory_occupation(
            ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
        )
        assert GPU_MEMORY_TYPE_KV_CACHE not in updater.offload_tags, res
        torch.cuda.synchronize()

        # Exercise the first production MiniCPM compressed-cache allocation and
        # free directly after resume, before any post-resume flush_cache().
        rows = req_pool.alloc_rows(1)
        assert rows and len(rows) == 1
        req_pool.alloc_aux_to_lengths(
            req_pool_indices_cpu=torch.tensor(rows, dtype=torch.int64),
            target_seq_lens_cpu=torch.tensor([256], dtype=torch.int64),
        )
        torch.cuda.synchronize()
        k1_len = req_pool._aux_cache.allocated_lens[0][rows[0]]
        k2_len = req_pool._aux_cache.allocated_lens[1][rows[0]]
        assert k1_len > 0 and k2_len > 0
        assert bool((req_pool.req_to_sparse_k1_token[rows[0], :k1_len] > 0).all())
        assert bool((req_pool.req_to_sparse_k2_token[rows[0], :k2_len] > 0).all())
        req_pool.free_rows(rows)
        torch.cuda.synchronize()

        # Post-resume full flush_cache writes to the remapped aux pool cleanly.
        assert scheduler.flush_cache() is True
        torch.cuda.synchronize()


@unittest.skipUnless(
    torch.cuda.is_available() and torch_memory_saver is not None,
    "CUDA and torch_memory_saver are required",
)
class TestReleaseKVFlushMemorySaver(CustomTestCase):
    def test_release_and_paused_flush_do_not_fault_aux_kv_pool(self):
        with torch_memory_saver.configure_subprocess():
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--child"],
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertEqual(
            proc.returncode,
            0,
            f"child process failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )


if __name__ == "__main__":
    if "--child" in sys.argv:
        _run_child_verification()
    else:
        unittest.main()
