"""Shared compact-PD manager setup and resident-row stress case for NPU tests."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.srt.disaggregation.decode import DecodeReqToTokenPool
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_manager import (
    FusedSparseKVCacheManager,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ascend.sparse_kv_offload.fixtures import (
    IndexPool,
    bind_budget,
    cleanup_manager,
    make_budget,
    single_rank_parallel_context,
)


@contextmanager
def compact_pd_manager():
    torch.npu.set_device(0)
    device = "npu"
    context = 4096
    pages = context // 128 + 2
    key = torch.zeros((pages, 128, 1, 128), dtype=torch.bfloat16, device=device)
    pool = DecodeReqToTokenPool(2, context, device, False, pre_alloc_size=4)
    index_pool = IndexPool(key, num_layers=1)
    budget = make_budget(
        request_rows=7,
        resident_rows=3,
        context_len=context,
        cache_tokens=2048,
        num_layers=1,
        copy_sfa_query_heads=4,
        max_query_width=1,
    )
    bind_budget(budget, index_pool)
    manager = None
    try:
        with (
            single_rank_parallel_context(),
            get_context().override_server_args(disaggregation_mode="null"),
        ):
            manager = FusedSparseKVCacheManager(pool, 2048, index_k_pool=index_pool)
            yield manager, pool
    finally:
        cleanup_manager(manager)


def run_release_admit_reuse_stress():
    if not torch.npu.is_available():
        pytest.skip("NPU is required")
    with compact_pd_manager() as (manager, pool):
        resident = manager.resident_pool
        lifecycle = pool.resident_row_lifecycle
        mapping = resident.request_to_resident
        for round_idx in range(50):
            lifecycle.admit([5, 4])
            expected = resident._request_to_resident_cpu.copy()
            assert resident.available() == 0
            # Free-list tail allocation can swap which resident row each
            # request gets across rounds; assert legality/uniqueness instead of
            # a fixed identity.
            assert {expected[5], expected[4]} == {1, 2}
            assert expected[:4] == [0] * 4
            assert expected[6] == 0
            if round_idx % 10 == 9:
                torch.npu.synchronize()
                assert mapping.cpu().tolist() == expected
            lifecycle.release(5)
            lifecycle.release(4)
            assert resident.available() == 2
            assert resident._request_to_resident_cpu == [0] * 7
        lifecycle.admit([5, 4])
        expected = resident._request_to_resident_cpu.copy()
        assert resident.available() == 0
        assert {expected[5], expected[4]} == {1, 2}
        torch.npu.synchronize()
        assert mapping.cpu().tolist() == expected
