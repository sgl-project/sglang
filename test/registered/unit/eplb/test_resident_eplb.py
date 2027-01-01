# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dormant weights remain loadable but cannot receive tokens before publication."""

import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist

from sglang.srt.eplb import expert_distribution as distribution
from sglang.srt.eplb.eplb_algorithms.resident import solve_resident
from sglang.srt.eplb.eplb_manager import EPLBManager
from sglang.srt.eplb.expert_location import (
    ModelConfigForExpertLocation,
    set_global_expert_location_metadata,
)
from sglang.srt.eplb.expert_location_updater import ExpertLocationUpdater
from sglang.srt.eplb.resident_state import ResidentState, plan_resident_transfer
from sglang.srt.runtime_context import get_exec, get_parallel, publish
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.common import LazyValue
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


def test_primary_placement_reuses_dormant_weights_and_protects_tail():
    old = np.array([[0, 1, 2, 2, 3, 0]] * 3)
    primary = np.array([[True, True, False] * 2] * 3)
    history = np.array([[[320, 0, 0, 0], [320, 0, 0, 0], [32, 32, 0, 0]]], np.int32)
    args = (16,) * 3, (False, True, False), 2
    slots, live = solve_resident(history, old, primary, *args)
    np.testing.assert_array_equal(slots[:2], old[:2])
    np.testing.assert_array_equal(slots[2], [2, 1, 0, 0, 3, 2])
    primary[0, 5] = True
    np.testing.assert_array_equal(live, primary)
    history[0, 0, 0] = 16
    cold, active = solve_resident(history, slots, live, *args)
    assert not active[0, 5] and cold[0, 5] == 0
    history[0, 0, 0] = 320
    warm, active = solve_resident(history, cold, active, *args)
    np.testing.assert_array_equal(warm[0], old[0])
    assert active[0, 5]


def test_resident_prefix_prefers_local_dormant_weights():
    old = torch.tensor([[0, 1, 2, 2, 3, 0]] * 3)
    new = old.clone()
    new[0] = torch.tensor([2, 1, 0, 0, 3, 2])
    new[1, 2] = 3
    new[2, 1] = 3
    left, right = (plan_resident_transfer(old, new, 0, r, 3) for r in range(2))
    assert left.end == right.end == 2
    assert left.sends == [(0, 2, 0, 0), (0, 0, 0, 1)]
    assert right.sends == [(0, 2, 1, 0), (0, 0, 1, 1), (1, 1, 0, 2)]
    assert left.rows[1] == ([2], [2])


def test_split_descriptor_bytes():
    state = ResidentState(1, 384, 400, 8)
    slots = state.host_map[0]
    primary = torch.where(state.primary)[0].tolist()
    spare = torch.where(~state.primary)[0].flip(0).tolist()
    for n in range(17):
        active = state.primary.clone()
        active[spare[:n]] = True
        inverse, counts = state.maps(slots, active)
        assert counts.sum() == 384 + n
        cfg = state._split_cfg(inverse)
        routes = [p * 513 for p in primary]
        edges = []
        for k, p in enumerate(sorted(spare[:n], key=lambda p: slots[p].item()), 1):
            e = slots[p].item()
            lo, hi = sorted((p, primary[e]))
            routes[e] = lo + 512 * hi + 262144 * k
            edges.append(lo + 512 * hi + 262144 * (p == lo))
        edges.extend(511 * 512 + p for p in sorted(spare[n:]))
        edges[0] += (1 if n else 255) << 24
        assert cfg.dtype == torch.int32
        assert cfg.numpy().tobytes() == struct.pack("<400I", *routes, *edges)


def _cycle(rank, path):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=path)
    publish(
        ServerArgs(
            model_path="dummy",
            device="cpu",
            tp_size=2,
            ep_size=2,
            attn_dp_size=2,
            enable_eplb=True,
            eplb_algorithm="resident",
            ep_num_redundant_experts=2,
            expert_distribution_recorder_mode="stat",
            expert_distribution_recorder_buffer_size=2,
            eplb_rebalance_num_iterations=2,
            eplb_rebalance_layers_per_chunk=1,
        ),
        role="test",
    )
    ep = SimpleNamespace(
        cpu_group=dist.group.WORLD,
        device_group=dist.group.WORLD,
        rank_in_group=rank,
        world_size=2,
    )
    get_parallel().override_permanently(moe_ep_group=ep, moe_ep_rank=rank)
    with get_exec().moe.override(ep_dispatch_algorithm="dynamic"):
        _run_cycle(rank)
    dist.destroy_process_group()


def _run_cycle(rank):
    meta = ResidentState.initialize(
        dict(
            model_config_for_expert_location=ModelConfigForExpertLocation(2, 4),
            num_physical_experts=6,
            ep_size=2,
        ),
        rank,
    )
    set_global_expert_location_metadata(meta)
    state = meta.resident
    local = slice(3 * rank, 3 * rank + 3)
    weights = {
        i: [row[local].float().clone(), row[local].byte() + 10]
        for i, row in enumerate(state.host_map)
    }
    recorder = distribution.ExpertDistributionRecorder.init_new(meta, rank)
    distribution.set_global_expert_distribution_recorder(recorder)
    updater = ExpertLocationUpdater()
    manager = EPLBManager(
        model_config=None,
        get_model=lambda: SimpleNamespace(
            routed_experts_weights_of_layer=LazyValue(lambda: weights)
        ),
        get_expert_location_updater=lambda: updater,
        get_expert_backup_client=lambda: None,
        get_weight_updater=lambda: None,
    )
    initial = state.host_map.clone()
    cached, _ = meta.mega_gate_maps("dynamic")
    for i in weights:
        state.split_route_cfg[i] = state._split_cfg(cached[i, :, :2])
    for n, prefill in ((7, False), (8, False), (rank, True)):
        batch = SimpleNamespace(
            original_global_num_tokens_cpu=[n], is_extend_in_batch=prefill
        )
        with recorder.with_forward_pass(n, batch):
            with recorder.with_current_layer(0):
                recorder.on_select_experts(
                    torch.tensor(
                        [0, 1] * 16 if n == 8 else [3] * 320 if n == 7 else [],
                        dtype=torch.int32,
                    )
                )
            with recorder.with_current_layer(1):
                recorder.on_select_experts(
                    torch.tensor([4] * 160 if prefill else [], dtype=torch.int32)
                )
        assert distribution.should_advance_eplb_counter(batch) == (prefill or n == 8)

    target = torch.tensor([[2, 1, 0, 0, 3, 2], [0, 1, 3, 2, 3, 0]])
    updates = manager.rebalance()
    next(updates)
    assert torch.equal(state.host_map, initial)
    # Record a pass before chunk 0 commits; slot 0 still maps to expert 0.
    with recorder.with_forward_pass(10, batch), recorder.with_current_layer(0):
        recorder.on_select_experts(torch.tensor([0]))
    for layer in weights:
        next(updates, None)
        assert torch.equal(state.host_map[layer], target[layer])
        w, s = weights[layer]
        assert torch.equal(w, target[layer, local])
        assert torch.equal(s, target[layer, local] + 10)
    window = recorder.dump_record("object")["logical_count"]
    assert window[:, 0, 0].sum() == window.sum() == 2
    assert cached[1, 3, :2].tolist() == [2, 4]
    assert state.active_slot_mask[1, 2]
    assert state.split_route_cfg[1][3].item() == 2 | (4 << 9) | (1 << 18)
    # Empty observation window preserves the active replica.
    new, mask = state.plan(torch.zeros(2, 2, 4, dtype=torch.int32), rank)
    list(
        updater.update_resident(LazyValue(lambda: weights), meta, new, mask, rank, None)
    )
    assert cached[1, 3, :2].tolist() == [2, 4]


def test_resident_cycle(tmp_path, monkeypatch):
    monkeypatch.setattr(distribution, "get_device", lambda: "cpu")
    torch.multiprocessing.start_processes(
        _cycle,
        args=((tmp_path / "gloo").as_uri(),),
        nprocs=2,
        start_method="fork",
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
