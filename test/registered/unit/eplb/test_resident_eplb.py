# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dormant weights remain loadable but cannot receive tokens before publication."""

import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.overrides import TorchFunctionMode

from sglang.srt.eplb import expert_distribution as distribution
from sglang.srt.eplb.eplb_algorithms.resident import solve_resident
from sglang.srt.eplb.eplb_manager import EPLBManager
from sglang.srt.eplb.expert_location import (
    ModelConfigForExpertLocation,
    set_global_expert_location_metadata,
)
from sglang.srt.eplb.expert_location_updater import ExpertLocationUpdater
from sglang.srt.eplb.resident_state import ResidentState, plan_resident_transfer
from sglang.srt.eplb.symm_dispatch import SymmSplitDispatch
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
    for row in slots.reshape(-1, 3):
        assert len(set(row)) == 3
    history[0, 0, 0] = 16
    cold, active = solve_resident(history, slots, live, *args)
    assert not active[0, 5] and cold[0, 5] == 0
    history[0, 0, 0] = 320
    warm, active = solve_resident(history, cold, active, *args)
    np.testing.assert_array_equal(warm[0], old[0])
    assert active[0, 5]


def test_resident_empty_window_keeps_active_replicas():
    old = np.array([[0, 1, 2, 2, 3, 0]])
    active = np.array([[True, True, False, True, True, True]])
    history = np.zeros((4, 1, 4), dtype=np.int32)
    slots, live = solve_resident(history, old, active, (16,), (False,), 2)
    np.testing.assert_array_equal(slots, old)
    np.testing.assert_array_equal(live, active)


def test_marginal_spare_and_overflow_fallback():
    old = np.array([[0, 1, 2, 2, 3, 0]])
    primary = np.array([[True, True, False] * 2])
    history = np.array([[[48, 16, 16, 16]]] * 32, np.int32)
    args = history, old, primary, (16,), (False,), 2
    _, ordinary = solve_resident(*args)
    _, short = solve_resident(history[:-1], *args[1:], (True,), 96)
    np.testing.assert_array_equal(short, ordinary)
    slots, live = solve_resident(*args, (True,), 96)
    np.testing.assert_array_equal(slots, old)
    assert live[0, 5] and not ordinary[0, 5]
    # One sample with 8192 tiles forces the whole layer onto the fallback.
    history[0] = 2048 * 16
    fallback = solve_resident(*args)
    for result, expected in zip(solve_resident(*args, (True,), 96), fallback):
        np.testing.assert_array_equal(result, expected)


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
        # Independent little-endian encoding of vLLM #76909's 9:9:6:8 layout.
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


def _cycle(rank, path, dispatch):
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
    with get_exec().moe.override(ep_dispatch_algorithm=dispatch):
        _run_cycle(rank, dispatch)
    dist.destroy_process_group()


def _run_cycle(rank, dispatch):
    eligible = torch.tensor([1, rank], dtype=torch.int32)
    assert SymmSplitDispatch.create(torch.device("cpu"), eligible) is None
    assert not eligible.any()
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
    assert state.host_map[0].tolist() == [0, 1, 2, 2, 3, 0]
    assert meta.logical_to_all_physical(0, 0) == [0, 5]
    assert meta.logical_to_all_physical_map_num_valid.eq(1).all()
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
    gate, _ = meta.mega_gate_maps(dispatch)
    for i in weights:
        state.split_route_cfg[i] = state._split_cfg(cached[i, :, :2])
    for counts in ([15, 0], [0, 16]):
        batch = SimpleNamespace(
            original_global_num_tokens_cpu=counts, is_extend_in_batch=False
        )
        assert distribution.should_record_forward_pass(batch) == (sum(counts) == 16)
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

    class BeforeRoute(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if (
                func in (torch.Tensor.__setitem__, torch.Tensor.copy_)
                and args[0].data_ptr() in routes
            ):
                routes.discard(args[0].data_ptr())
                w, s = weights[layer]
                assert torch.equal(w, target[layer, local])
                assert torch.equal(s, target[layer, local] + 10)
            return func(*args, **(kwargs or {}))

    updates = manager.rebalance()
    next(updates)
    assert torch.equal(state.host_map, initial)
    # Record a real pass before the swap commits. Slot 0 still means expert 0.
    with recorder.with_forward_pass(10, batch), recorder.with_current_layer(0):
        recorder.on_select_experts(torch.tensor([0]))
    for layer in weights:
        routes = {
            t.data_ptr()
            for t in (
                meta.logical_to_all_physical_map,
                cached,
                state.split_route_cfg[layer],
            )
        }
        with BeforeRoute():
            next(updates, None)
        assert not routes
        assert torch.equal(state.host_map[layer], target[layer])
    window = recorder.dump_record("object")["logical_count"]
    assert window[:, 0, 0].sum() == window.sum() == 2
    assert cached[1, 3, :2].tolist() == [2, 4]
    if dispatch == "static":
        assert gate[1, 3, 0] == (2, 4)[rank]
    assert state.active_slot_mask[1, 2]
    assert state.split_route_cfg[1][3].item() == 2 | (4 << 9) | (1 << 18)
    # A synchronous all-zero window must preserve the just-published replica.
    new, mask = state.plan(torch.zeros(2, 2, 4, dtype=torch.int32), rank)
    list(updater.update_resident(weights, meta, new, mask, rank, None))
    assert cached[1, 3, :2].tolist() == [2, 4]
    _check_mega_receives(rank, meta, recorder)

    mask = state.primary.expand_as(initial)
    new = state.metadata(initial, mask, rank)
    list(updater.update_resident(weights, meta, new, mask, rank, None))
    for i, (w, scale) in weights.items():
        assert torch.equal(w, initial[i, local])
        assert torch.equal(scale, initial[i, local] + 10)
    assert cached[1, 3, :2].tolist() == [4, -1]
    assert gate[1, 3, 0] == 4


def _check_mega_receives(rank, meta, recorder):
    from sglang.srt.layers.moe import mega_moe
    from sglang.srt.layers.moe.utils import MoeA2ABackend

    # Expert 3 is resident in slots 2 and 4. The ordinary gate sends to 4.
    rows = torch.ones(8192, 1)
    buf = SimpleNamespace(
        topk_idx=torch.empty_like(rows, dtype=torch.long),
        topk_weights=torch.empty_like(rows),
        hidden=1,
        intermediate_hidden=1,
        num_topk=1,
        num_shared_experts=1,
    )

    def topk(x, logits):
        ids = logits.long()
        ids[-1] = -1
        recorder.on_select_experts(ids)
        return SimpleNamespace(topk_ids=ids, topk_weights=x)

    class CpuSplit:
        private_ids = torch.empty_like(buf.topk_idx)

        def dispatch(self, ids, padding, cfg, out):
            assert ids.data_ptr() != out.data_ptr()
            self.done = (out, (cfg[ids] & 511).masked_fill(padding[:, None], -1))
            return self

        def wait_event(self, result):
            dst, src = result
            dst.copy_(src)

    def receive(
        experts,
        x,
        ids,
        weights,
        *,
        buf,
        routing_in_buffer,
        eplb_load_row,
        routed_scaling_factor=1.0,
        **kw,
    ):
        if routing_in_buffer:
            ids, weights = buf.topk_idx, buf.topk_weights
        counts = torch.bincount(ids[ids >= 0], minlength=6).int()
        dist.all_reduce(counts)
        eplb_load_row.add_(counts.view(2, 3)[rank])
        return (
            x * weights * routed_scaling_factor * meta.physical_to_logical_map[1, ids]
        ).masked_fill(ids < 0, 0)

    moe = SimpleNamespace(
        moe_a2a_backend=MoeA2ABackend.MEGAMOE,
        alt_stream=None,
        mega_shared_l1_weights=(),
        mega_shared_l2_weights=(),
        n_shared_experts=1,
        num_fused_shared_experts=0,
        is_hash=False,
        gate=lambda x, forward_batch: x * 4,
        topk=topk,
        config=SimpleNamespace(
            hidden_size=1, moe_intermediate_size=1, num_experts_per_tok=1
        ),
        experts=SimpleNamespace(
            num_experts=6,
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            w13_weight=rows.byte(),
            moe_runner_config=SimpleNamespace(swiglu_limit=None),
        ),
        routed_scaling_factor_fused_in_topk=False,
        routed_scaling_factor=2.0,
        split_dispatch=CpuSplit(),
        split_route_cfg=meta.resident.split_route_cfg[1],
        physical_to_logical=meta.physical_to_logical_map[1],
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mega_moe, "_mega_moe_buffer", lambda moe: buf)
        patch.setattr(mega_moe, "get_dp_global_num_tokens", lambda: [8192] * 8)
        patch.setattr(mega_moe, "run_mega_routed_experts", receive)
        for forward, slot in (
            (mega_moe._run_split_routed, 2),
            (mega_moe._run_mega_routed, 4),
        ):
            if forward is mega_moe._run_mega_routed:
                del moe.split_dispatch, moe.split_route_cfg, moe.physical_to_logical
                patch.setattr(meta, "resident", None)
            moe.mega_routed_forward = forward
            with (
                recorder.with_forward_pass(0, SimpleNamespace(is_extend_in_batch=True)),
                recorder.with_current_layer(1),
            ):
                y = mega_moe.forward_mega_moe(moe, rows)
                assert y[:-1].eq(6).all() and y[-1] == 0
                counts = recorder.get_current_pass_count_buffer().clone()
                dist.all_reduce(counts)
                assert counts[slot] == counts.sum() == 2 * (len(rows) - 1)


@pytest.mark.parametrize("dispatch", ["static", "dynamic"])
def test_resident_cycle(tmp_path, monkeypatch, dispatch):
    monkeypatch.setattr(distribution, "get_device", lambda: "cpu")
    torch.multiprocessing.start_processes(
        _cycle,
        args=((tmp_path / "gloo").as_uri(), dispatch),
        nprocs=2,
        start_method="fork",
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
