"""Resident-row lifecycle and request-to-resident publication on Ascend NPU."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload.resident_cases import compact_pd_manager
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_compact_pd_release_admit_and_capacity_failure():
    with compact_pd_manager() as (manager, pool):
        resident = manager.resident_pool
        lifecycle = pool.resident_row_lifecycle
        mapping = resident.request_to_resident
        assert lifecycle is resident
        assert mapping is not None
        assert resident.available() == 2
        assert mapping.cpu().tolist() == [0] * 7

        lifecycle.admit([5, 4])
        torch.npu.synchronize()
        expected = [0, 0, 0, 0, 2, 1, 0]
        assert resident.available() == 0
        assert resident._request_to_resident_cpu == expected
        assert mapping.cpu().tolist() == expected

        # Repeated admit is idempotent and does not consume more rows.
        lifecycle.admit([5, 4])
        torch.npu.synchronize()
        assert resident.available() == 0
        assert resident._request_to_resident_cpu == expected
        assert mapping.cpu().tolist() == expected

        # release only updates CPU ownership; the device mapping is allowed to
        # retain the old value until the next successful admit publishes it.
        lifecycle.release(5)
        assert resident.available() == 1
        assert resident._request_to_resident_cpu[5] == 0
        assert mapping.cpu().tolist() == expected
        lifecycle.release(5)
        assert resident.available() == 1

        # The next admit reuses the freed row and publishes both the old
        # binding removal and the new binding together.
        lifecycle.admit([6])
        torch.npu.synchronize()
        expected_after = [0, 0, 0, 0, 2, 0, 1]
        assert resident.available() == 0
        assert resident._request_to_resident_cpu == expected_after
        assert mapping.cpu().tolist() == expected_after

        lifecycle.release(6)
        lifecycle.release(6)
        assert resident.available() == 1
        with pytest.raises(
            RuntimeError,
            match="PD decode admitted more requests than resident KV rows",
        ):
            lifecycle.admit([3, 2])
        # A failed admit must leave both CPU ownership and device publication
        # untouched.
        assert resident.available() == 1
        assert resident._request_to_resident_cpu == [0, 0, 0, 0, 2, 0, 0]
        assert mapping.cpu().tolist() == expected_after


def test_reset_rows_uses_request_and_resident_indexes():
    with compact_pd_manager() as (manager, pool):
        resident = manager.resident_pool
        lifecycle = pool.resident_row_lifecycle
        lifecycle.admit([5, 4])
        torch.npu.synchronize()

        resident.short_resident_end[:, 5] = 11
        resident.short_resident_end[:, 6] = 13
        resident.device_slot_map[0][1].fill_(7)
        resident.device_slot_map[0][2].fill_(9)
        resident.last_prefix[1] = 12
        resident.last_prefix[2] = 21

        # Request 5 maps to resident row 1: short_resident_end is indexed by
        # request id while slot_map/last_prefix are indexed by resident id.
        resident.reset_rows([5], resident_ids=[1])
        torch.npu.synchronize()
        assert resident.short_resident_end[:, 5].cpu().tolist() == [-1]
        assert torch.all(resident.device_slot_map[0][1] == -1)
        assert resident.last_prefix[1].item() == -1
        # The untouched request column and unrelated resident row stay intact.
        assert resident.short_resident_end[:, 6].item() == 13
        assert torch.all(resident.device_slot_map[0][2] == 9)
        assert resident.last_prefix[2].item() == 21

        resident.reset_rows([4, 5], resident_ids=[2, 1])
        torch.npu.synchronize()
        assert resident.short_resident_end[:, 4:6].cpu().tolist() == [[-1, -1]]
        assert torch.all(resident.device_slot_map[0][1] == -1)
        assert torch.all(resident.device_slot_map[0][2] == -1)
        assert resident.last_prefix[1].item() == -1
        assert resident.last_prefix[2].item() == -1


def test_graph_replay_reads_updated_device_mapping():
    with compact_pd_manager() as (manager, pool):
        resident = manager.resident_pool
        lifecycle = pool.resident_row_lifecycle
        mapping = resident.request_to_resident
        observed = torch.zeros_like(mapping)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            observed.copy_(mapping)

        # Do not insert an extra all-device sync between admit() and replay():
        # admit publishes the device mapping with non_blocking=True on the
        # current stream and replay must observe the same-stream ordering.
        lifecycle.admit([5, 4])
        graph.replay()
        torch.npu.synchronize()
        assert observed.cpu().tolist() == [0, 0, 0, 0, 2, 1, 0]

        lifecycle.release(5)
        lifecycle.admit([6])
        graph.replay()
        torch.npu.synchronize()
        assert observed.cpu().tolist() == [0, 0, 0, 0, 2, 0, 1]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
