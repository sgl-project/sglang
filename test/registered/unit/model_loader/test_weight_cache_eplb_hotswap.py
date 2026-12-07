# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Phase 2 dynamic EPLB chunk-isolated VMM hot-swap.

Covers:
1. VMM static vs moe_routed allocation isolation + delta pinned pack without dummy static tensors
2. classify_routed_expert_storages excluding static/shared/router weights
3. Deterministic EP=2 row migration planner (swap + redundant expert duplication) & row exchange
4. Pure EPLB certification (is_eplb_only_swap) -> 0 KV flush & 0 graph recapture,
   while any static/scalar change forces KV flush; LPLB (ep_dispatch_algorithm='lp') rejected
5. 2-rank end-to-end daemon _rebalance_experts_impl reusing static & unchanged-layer alloc_ids
   zero-copy in VmmAllocationPool + async rebalance_experts Unix socket RPC
"""

from __future__ import annotations

import os
import socket
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.managers.io_struct import UpdateWeightsFromCacheReqInput
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.weight_cache import coordinator, load_diff, validator
from sglang.srt.weight_cache.daemon import WeightCacheDaemon
from sglang.srt.weight_cache.daemon_loader import (
    CacheDaemonLoader,
    DaemonRegistry,
    PreparedRunnerHotswap,
)
from sglang.srt.weight_cache.eplb_hotswap import (
    build_rebalanced_manifest,
    classify_routed_expert_storages,
    compute_eplb_rebalance_plan,
    execute_eplb_row_exchange,
)
from sglang.srt.weight_cache.hotswap import (
    HotswapIncompatibleError,
    diff_manifest_hotswap,
    preflight_hotswap_expert_map,
)
from sglang.srt.weight_cache.load_diff_format import (
    ExpertMap,
    decode_manifest,
    expert_map_digest,
)
from sglang.srt.weight_cache.protocol import handshake_with_daemon, recv_msg, send_msg
from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transport import (
    VMM_FD_BACKEND,
    VmmAllocationPool,
    VmmFdTransport,
    VmmFdTransportBackend,
)
from sglang.srt.weight_cache.vmm_layout import (
    PinnedVmmLayout,
    plan_vmm_pack,
    plan_vmm_pack_pinned,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

CPU = torch.device("cpu")


class _ToyMoEModel(nn.Module):
    """2-layer MoE model with static attn/shared_expert/router and routed experts."""

    def __init__(self, num_local_experts: int = 2, hidden: int = 8):
        super().__init__()
        self.attn = nn.Linear(hidden, hidden, bias=False)
        self.shared_expert = nn.Linear(hidden, hidden, bias=False)
        self.router = nn.Linear(hidden, 4, bias=False)
        self.l0_w13 = nn.Parameter(torch.zeros(num_local_experts, hidden, hidden))
        self.l1_w13 = nn.Parameter(torch.zeros(num_local_experts, hidden, hidden))

    @property
    def routed_experts_weights_of_layer(self):
        return {
            0: [self.l0_w13],
            1: [self.l1_w13],
        }


def _make_moe_spec(*, ep_rank: int = 0, ep_size: int = 2) -> LoadSpec:
    return LoadSpec(
        checkpoint_id="toy-moe",
        model_arch="ToyMoEModel",
        model_class="ToyMoEModel",
        hf_config_hash="hf-moe",
        dtype="float32",
        role="target",
        draft_model_idx=None,
        quant_method="",
        quant_config_hash="",
        quant_files_hash="",
        weight_files="",
        tp_size=ep_size,
        pp_size=1,
        dp_size=1,
        ep_size=ep_size,
        moe_dp_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        moe_cp_size=1,
        moe_dense_tp_size=None,
        enable_dp_lm_head=False,
        pp_layer_partition=None,
        tp_rank=ep_rank,
        pp_rank=0,
        moe_dp_rank=0,
        moe_ep_rank=ep_rank,
        ep_num_redundant_experts=0,
        enable_eplb=True,
        init_expert_location="trivial",
        expert_placement="ep0",
        moe_a2a_backend="none",
        moe_runner_backend="auto",
        fp4_gemm_runner_backend="auto",
        fp8_gemm_runner_backend="auto",
        bf16_gemm_backend="auto",
        flashinfer_cutedsl_swap_ab=None,
        enable_fp32_lm_head=False,
        device_capability="cpu",
        torch_version="2.0",
    )


class TestVmmRoleIsolation(unittest.TestCase):
    def test_static_and_moe_routed_isolated_into_disjoint_allocations(self):
        s0 = torch.zeros(1024, dtype=torch.uint8)
        s1 = torch.zeros(1024, dtype=torch.uint8)
        r0 = torch.ones(1024, dtype=torch.uint8)
        r1 = torch.full((1024,), 2, dtype=torch.uint8)
        roles = {"s0": "static", "s1": "static", "r0": "moe_routed", "r1": "moe_routed"}

        plan = plan_vmm_pack(
            {"s0": (s0, True), "r0": (r0, True), "s1": (s1, True), "r1": (r1, True)},
            device=CPU,
            granularity=4096,
            max_alloc_bytes=8192,
            storage_roles=roles,
        )
        # Even though all 4 fit inside 8192B, static and moe_routed MUST NOT mix!
        self.assertEqual(plan.alloc_roles, ["static", "moe_routed"])
        self.assertEqual(plan.entries["s0"]["alloc_index"], 0)
        self.assertEqual(plan.entries["s1"]["alloc_index"], 0)
        self.assertEqual(plan.entries["r0"]["alloc_index"], 1)
        self.assertEqual(plan.entries["r1"]["alloc_index"], 1)

        pinned = PinnedVmmLayout.from_plan(plan)
        self.assertEqual(pinned.alloc_roles, ("static", "moe_routed"))

        # Delta pinned pack requires ONLY the changed moe_routed tensors (no dummy static tensors!)
        new_r0 = torch.full((1024,), 7, dtype=torch.uint8)
        new_r1 = torch.full((1024,), 8, dtype=torch.uint8)
        delta_plan = plan_vmm_pack_pinned(
            {"r0": (new_r0, True), "r1": (new_r1, True)},
            pinned=pinned,
            device=CPU,
            changed_alloc_indices=[1],
        )
        self.assertEqual([s.alloc_index for s in delta_plan.slots], [1, 1])
        self.assertEqual(delta_plan.alloc_roles, ["static", "moe_routed"])
        self.assertEqual(delta_plan.entries, pinned.entries)

    def test_overlapping_static_and_routed_raises(self):
        base = torch.zeros(2048, dtype=torch.uint8)
        a = base[:1024]
        b = base[512:1536]
        with self.assertRaises(ValueError):
            plan_vmm_pack(
                {"a": (a, True), "b": (b, True)},
                device=CPU,
                granularity=4096,
                max_alloc_bytes=8192,
                storage_roles={"a": "static", "b": "moe_routed"},
            )


class TestClassifyAndEp2RowExchange(unittest.TestCase):
    def test_classify_excludes_static_shared_and_router_and_exchanges_ep2_rows(self):
        # Build EP=2 rank 0 (logical experts [0, 1]) and rank 1 (logical experts [2, 3])
        models = [_ToyMoEModel(num_local_experts=2, hidden=8) for _ in range(2)]
        storages_by_rank = []
        indices_by_rank = []

        for rank, m in enumerate(models):
            base = load_diff.record_construction(m)
            with torch.no_grad():
                m.attn.weight.fill_(10.0 + rank)
                m.shared_expert.weight.fill_(20.0 + rank)
                m.router.weight.fill_(30.0 + rank)
                # Fill each logical expert with unique tag: layer*100 + logical_id + 1
                for local_slot in range(2):
                    lid = rank * 2 + local_slot
                    m.l0_w13[local_slot].fill_(float(0 * 100 + lid + 1))
                    m.l1_w13[local_slot].fill_(float(1 * 100 + lid + 1))
            spec = _make_moe_spec(ep_rank=rank, ep_size=2)
            fake_emap = ExpertMap(
                num_logical_experts=4,
                ep_size=2,
                rows=[[0, 1, 2, 3], [0, 1, 2, 3]],
                digest=expert_map_digest([[0, 1, 2, 3], [0, 1, 2, 3]]),
            )
            with mock.patch(
                "sglang.srt.weight_cache.load_diff.export_expert_map",
                return_value=fake_emap,
            ):
                storages, _ = load_diff.export(model=m, constructed=base, spec=spec)
            idx = classify_routed_expert_storages(m, storages)
            self.assertIsNotNone(idx)
            # Only the 2 routed storages (l0_w13, l1_w13) are moe_routed; attn/shared/router are static
            routed_names = [k for k, r in idx.storage_roles.items() if r == "moe_routed"]
            static_names = [k for k, r in idx.storage_roles.items() if r == "static"]
            self.assertEqual(len(routed_names), 2)
            self.assertEqual(len(static_names), 3)
            storages_by_rank.append(storages)
            indices_by_rank.append(idx)

        # Rebalance ONLY layer 1: [0, 1, 2, 3] -> [2, 0, 3, 1] (cross-rank move, full logical coverage!)
        old_rows = [[0, 1, 2, 3], [0, 1, 2, 3]]
        new_rows = [[0, 1, 2, 3], [2, 0, 3, 1]]
        # Missing logical expert 1 ([2, 0, 3, 2]) MUST be rejected by planner!
        with self.assertRaises(ValueError):
            compute_eplb_rebalance_plan(
                old_rows, [[0, 1, 2, 3], [2, 0, 3, 2]], ep_size=2, ep_rank=0, num_logical_experts=4
            )
        plans = [
            compute_eplb_rebalance_plan(
                old_rows, new_rows, ep_size=2, ep_rank=r, num_logical_experts=4
            )
            for r in range(2)
        ]
        self.assertEqual(plans[0].changed_layers, (1,))
        self.assertEqual(plans[1].changed_layers, (1,))

        # Simulate 2-rank P2P exchange in-process
        mailboxes: dict[tuple[int, int], list[torch.Tensor]] = {}
        barrier = threading.Barrier(2)
        lock = threading.Lock()
        dst_by_rank = [
            {k: t.clone() for k, t in storages_by_rank[r].items()} for r in range(2)
        ]

        def _worker(rank: int):
            def _exchange(sends, recvs):
                with lock:
                    for dst_r, tensor in sends:
                        mailboxes.setdefault((rank, dst_r), []).append(tensor.clone())
                barrier.wait(timeout=5.0)
                with lock:
                    for src_r, buf in recvs:
                        got = mailboxes[(src_r, rank)].pop(0)
                        buf.copy_(got)

            execute_eplb_row_exchange(
                plan=plans[rank],
                routed_index=indices_by_rank[rank],
                src_storages=storages_by_rank[rank],
                dst_storages=dst_by_rank[rank],
                exchange_fn=_exchange,
            )

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(2)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)

        # Verify every physical slot in layer 1 holds its exact target logical expert's value!
        for rank in range(2):
            desc = indices_by_rank[rank].tensors_by_layer[1][0]
            st = dst_by_rank[rank][desc.storage_name]
            view = torch.empty(0, dtype=torch.float32).set_(
                st.untyped_storage(),
                desc.byte_offset // 4,
                list(desc.shape),
                list(desc.stride),
            )
            expected_lids = new_rows[1][rank * 2 : (rank + 1) * 2]
            for slot, lid in enumerate(expected_lids):
                want = float(100 + lid + 1)
                self.assertTrue(
                    torch.allclose(view[slot], torch.full((8, 8), want)),
                    f"rank {rank} slot {slot}: got {view[slot][0,0].item()}, want {want}",
                )


class TestEplbCertificationAndSchedulerKvPreservation(unittest.TestCase):
    def test_pure_eplb_certifies_kv_preservation_while_static_change_forces_flush(self):
        m = _ToyMoEModel(num_local_experts=2, hidden=8)
        base = load_diff.record_construction(m)
        with torch.no_grad():
            m.attn.weight.fill_(1.0)
            m.l0_w13.fill_(2.0)
            m.l1_w13.fill_(3.0)
        spec = _make_moe_spec(ep_rank=0, ep_size=1)
        old_rows = [[0, 1], [0, 1]]
        new_rows = [[0, 1], [1, 0]]
        old_emap = ExpertMap(
            num_logical_experts=2,
            ep_size=1,
            rows=old_rows,
            digest=expert_map_digest(old_rows),
        )
        with mock.patch(
            "sglang.srt.weight_cache.load_diff.export_expert_map",
            return_value=old_emap,
        ):
            storages, ld = load_diff.export(model=m, constructed=base, spec=spec)
        idx = classify_routed_expert_storages(m, storages)
        assert idx is not None

        plan = plan_vmm_pack(
            {k: (t, True) for k, t in storages.items()},
            device=CPU,
            granularity=4096,
            max_alloc_bytes=2048,
            storage_roles=idx.storage_roles,
        )
        pinned = PinnedVmmLayout.from_plan(plan)

        decoded = decode_manifest(ld)
        metas = {
            str(sid): StorageMeta(
                nbytes=e.nbytes,
                device="cpu",
                sharing="shared_ro",
                digest=f"blake3:{e.digest.hex()}",
            )
            for sid, e in enumerate(decoded.storages)
            if e.nbytes > 0
        }
        old_manifest = SnapshotManifest(
            version="v0",
            spec_digest=spec.digest(),
            policy_digest="pol",
            source={"kind": VMM_FD_BACKEND},
            storages=metas,
            load_diff=ld,
            attestation=b"",
        )

        # Case 1: pure EPLB rebalance modifying ONLY layer 1 routed storage
        l1_name = idx.tensors_by_layer[1][0].storage_name
        updated_l1 = storages[l1_name].clone()
        updated_l1[0] = (int(updated_l1[0].item()) + 1) % 256
        eplb_manifest = build_rebalanced_manifest(
            parent_manifest=old_manifest,
            new_version="v1_eplb",
            new_rows=new_rows,
            num_logical_experts=2,
            ep_size=1,
            updated_storages={l1_name: updated_l1},
        )
        diff_eplb = diff_manifest_hotswap(
            old_manifest, eplb_manifest, pinned_layout=pinned
        )
        self.assertTrue(diff_eplb.is_eplb_only_swap)
        self.assertFalse(diff_eplb.need_graph_recapture)
        self.assertTrue(diff_eplb.expert_map_changed)

        # Case 2: if a STATIC storage also changed, is_eplb_only_swap MUST be False!
        static_name = next(k for k, r in idx.storage_roles.items() if r == "static")
        updated_static = storages[static_name].clone()
        updated_static[0] = (int(updated_static[0].item()) + 1) % 256
        mixed_manifest = build_rebalanced_manifest(
            parent_manifest=old_manifest,
            new_version="v1_mixed",
            new_rows=new_rows,
            num_logical_experts=2,
            ep_size=1,
            updated_storages={l1_name: updated_l1, static_name: updated_static},
        )
        diff_mixed = diff_manifest_hotswap(
            old_manifest, mixed_manifest, pinned_layout=pinned
        )
        self.assertFalse(diff_mixed.is_eplb_only_swap)

        # Case 3: LP dispatch rejected in preflight_hotswap_expert_map, static/dynamic allowed
        fake_tensor = torch.tensor(new_rows, dtype=torch.int64)
        with (
            mock.patch(
                "sglang.srt.weight_cache.expert_map.check_expert_map",
                return_value=fake_tensor,
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=SimpleNamespace(moe=SimpleNamespace(ep_dispatch_algorithm="lp")),
            ),
        ):
            with self.assertRaises(HotswapIncompatibleError):
                preflight_hotswap_expert_map(eplb_manifest, include_expert_map=True)

        with (
            mock.patch(
                "sglang.srt.weight_cache.expert_map.check_expert_map",
                return_value=fake_tensor,
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(ep_dispatch_algorithm="dynamic")
                ),
            ),
        ):
            got = preflight_hotswap_expert_map(eplb_manifest, include_expert_map=True)
            self.assertIs(got, fake_tensor)

    def test_scheduler_skips_kv_flush_only_for_certified_eplb_swap(self):
        flushes = [0]

        class _Loader:
            supports_vmm_hotswap = True

            def __init__(self, is_eplb: bool):
                self.is_eplb = is_eplb

            def prepare_hotswap(self, **_kw):
                return PreparedRunnerHotswap(
                    manifest=SnapshotManifest(
                        version="v1",
                        spec_digest="s",
                        policy_digest="p",
                        source={},
                        storages={},
                        load_diff=b"",
                        attestation=b"",
                    ),
                    diff=SimpleNamespace(ops_changed=False, need_graph_recapture=False),
                    vmm_swap=SimpleNamespace(abort=lambda: None),
                    version_changed=True,
                    need_graph_recapture=False,
                    is_eplb_only_swap=self.is_eplb,
                )

            def apply_hotswap(self, prep, *, model=None):
                pass

            def post_remap_sync(self, prep, *, model=None):
                pass

            def commit_hotswap(self, prep):
                pass

            def abort_hotswap(self, prep):
                pass

        for is_eplb, want_flushes in ((True, 0), (False, 1)):
            flushes[0] = 0
            runner = SimpleNamespace(
                loader=_Loader(is_eplb),
                model=nn.Linear(2, 2),
                decode_cuda_graph_runner=None,
                prefill_cuda_graph_runner=None,
            )
            mgr = SchedulerWeightUpdaterManager.__new__(SchedulerWeightUpdaterManager)
            mgr.tp_worker = SimpleNamespace(
                model_runner=runner,
                weight_update_runners=lambda: [("target", runner)],
            )
            mgr.draft_worker = None
            mgr.memory_saver_adapter = None
            mgr.flush_cache = lambda **kw: (flushes.__setitem__(0, flushes[0] + 1) or True)
            mgr.is_fully_idle = lambda **kw: True
            mgr.scheduler = None
            mgr.metrics_collector = None
            mgr.offload_tags = set()
            mgr.stashed_model_static_state = None
            mgr._session = None
            mgr._plugin_state = {}
            mgr._vmm_weights_suspended = False
            mgr._vmm_weights_corrupted = False
            mgr._vmm_hotswap_in_progress = False
            mgr.tp_cpu_group = None

            with mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                side_effect=lambda obj: [obj],
            ):
                out = mgr.update_weights_from_cache(
                    UpdateWeightsFromCacheReqInput(op_id="op-eplb")
                )
            self.assertTrue(out.success)
            self.assertEqual(flushes[0], want_flushes)


class TestDaemonEndToEndEp2RebalanceAndPoolReuse(unittest.TestCase):
    def test_ep2_daemon_rebalance_reuses_static_and_unchanged_layer_alloc_ids(self):
        """End-to-end 2-rank daemon rebalance: verifies static + layer 0 alloc_ids
        are reused zero-copy, ONLY layer 1 gets a fresh alloc_id, and evicting v0
        frees ONLY layer 1's superseded handle."""
        old_rows = [[0, 1, 2, 3], [0, 1, 2, 3]]
        new_rows = [[0, 1, 2, 3], [2, 0, 3, 1]]
        old_emap = ExpertMap(
            num_logical_experts=4,
            ep_size=2,
            rows=old_rows,
            digest=expert_map_digest(old_rows),
        )

        class _FakeDeltaBackend(VmmFdTransportBackend):
            _counter = 100

            def __init__(self):
                super().__init__(
                    device=CPU, prop=None, granularity=4096, max_alloc_bytes=2048
                )

            def prepare_export(self, state_tensors, *, storage_roles=None):
                plan = plan_vmm_pack(
                    state_tensors,
                    device=CPU,
                    granularity=4096,
                    max_alloc_bytes=2048,
                    storage_roles=storage_roles,
                )
                state_tensors.clear()
                self._alloc_sizes = list(plan.alloc_sizes)
                self._handles = []
                for _ in plan.alloc_sizes:
                    _FakeDeltaBackend._counter += 1
                    self._handles.append(f"H{_FakeDeltaBackend._counter}")
                self._owned_handle_indices = set(range(len(self._handles)))
                self._pinned_layout = PinnedVmmLayout.from_plan(plan)
                return plan.entries

            def prepare_export_pinned(
                self,
                state_tensors,
                pinned,
                *,
                changed_alloc_indices=None,
                reuse_handles=None,
                release_owner_va=True,
            ):
                plan = plan_vmm_pack_pinned(
                    state_tensors,
                    pinned=pinned,
                    device=CPU,
                    changed_alloc_indices=changed_alloc_indices,
                )
                state_tensors.clear()
                changed_set = set(changed_alloc_indices or [])
                self._alloc_sizes = list(pinned.alloc_sizes)
                self._handles = []
                for i in range(len(pinned.alloc_sizes)):
                    if i in changed_set:
                        _FakeDeltaBackend._counter += 1
                        self._handles.append(f"H_new_{_FakeDeltaBackend._counter}")
                    else:
                        assert reuse_handles is not None
                        self._handles.append(reuse_handles[i])
                self._owned_handle_indices = set(changed_set)
                self._pinned_layout = pinned
                return plan.entries, sorted(changed_set)

            def unmap_owner_va(self):
                pass

            def close(self):
                self._handles.clear()

        # Publish v0 on both ranks
        daemons = []
        released_by_rank: list[list[str]] = [[], []]
        storages_by_rank = []
        v0_versions = []
        v0_alloc_ids = []
        load_cfg = LoadConfig()
        dev_cfg = DeviceConfig(device="cpu")

        for rank in range(2):
            m = _ToyMoEModel(num_local_experts=2, hidden=8)
            base = load_diff.record_construction(m)
            with torch.no_grad():
                m.attn.weight.fill_(10.0 + rank)
                m.shared_expert.weight.fill_(20.0 + rank)
                m.router.weight.fill_(30.0 + rank)
                for s in range(2):
                    lid = rank * 2 + s
                    m.l0_w13[s].fill_(float(lid + 1))
                    m.l1_w13[s].fill_(float(100 + lid + 1))
            spec = _make_moe_spec(ep_rank=rank, ep_size=2)
            tag = spec.digest()

            d = WeightCacheDaemon.__new__(WeightCacheDaemon)
            d.gpu_id = rank
            d.tp_rank = rank
            d.transport_name = VMM_FD_BACKEND
            d.transport_requested = VMM_FD_BACKEND
            d._transport_backends = []
            d._models = []
            d.model = None
            d.daemon_instance_id = f"eplb-r{rank}"
            d.allocation_pool = VmmAllocationPool(
                release_fn=lambda h, r=rank: released_by_rank[r].append(h)
            )
            d.registry = DaemonRegistry(
                on_stage=d._on_registry_stage,
                on_withdraw=d._on_registry_withdraw,
            )

            owner = CacheDaemonLoader(load_cfg, owner=True, registry=d.registry)
            owner._prepared_spec = spec
            owner._prepared_group = None
            owner._constructed = (
                __import__("weakref").ref(m),
                (base, validator.record_construction(m)),
            )
            with mock.patch(
                "sglang.srt.weight_cache.load_diff.export_expert_map",
                return_value=old_emap,
            ):
                exp = owner.export_snapshot(model=m)
            # Keep CPU copy for read_storages_fn test double
            storages_copy = {k: t.clone() for k, t in exp.storages.items()}
            ridx = classify_routed_expert_storages(m, exp.storages)
            assert ridx is not None
            del m

            class _RoleT(VmmFdTransport):
                def publish(self, *, storages, metas=None, **_kw):
                    return super().publish(
                        storages=storages,
                        metas=metas,
                        storage_roles=ridx.storage_roles,
                    )

            with mock.patch(
                "sglang.srt.weight_cache.transport._on_host", return_value=False
            ):
                t0 = _RoleT(backend=_FakeDeltaBackend())
                man0 = owner.publish_snapshot(exported=exp, transport=t0, group=None)
            # Register group_tag for multi-rank lookup
            grp_tag = spec.digest(include_rank=False)
            d.registry.show(grp_tag, man0.version)
            aids0 = d.allocation_pool.version_alloc_ids((tag, man0.version))
            assert aids0 is not None
            v0_versions.append(man0.version)
            v0_alloc_ids.append(aids0)
            storages_by_rank.append(storages_copy)

            d._reload_ctx_by_role = {
                "target": {
                    "model_config": SimpleNamespace(model_path="/ckpt/moe"),
                    "load_config": load_cfg,
                    "device_config": dev_cfg,
                    "group": SimpleNamespace(world_size=2, rank_in_group=rank),
                    "spec": spec,
                    "tag": tag,
                    "routed_index": ridx,
                }
            }
            daemons.append(d)

        # Force identical v0 version string across both ranks for multi-rank parent check
        shared_v0 = v0_versions[0]
        if v0_versions[1] != shared_v0:
            # Re-bind rank 1's visible version under shared_v0 for the mock 2-rank setup
            d1 = daemons[1]
            spec1 = d1._reload_ctx_by_role["target"]["spec"]
            tag1 = spec1.digest()
            grp_tag = spec1.digest(include_rank=False)
            m1_orig = d1.registry.find(tag1, grp_tag)
            t1_orig = d1.registry.transport(tag1, v0_versions[1])
            m1_same = __import__("msgspec").structs.replace(m1_orig, version=shared_v0)
            aids1_orig = d1.allocation_pool.version_alloc_ids((tag1, v0_versions[1]))
            d1.allocation_pool.register_version(
                (tag1, shared_v0),
                [
                    (t1_orig.backend._handles[i], t1_orig.backend._alloc_sizes[i], aids1_orig[i])
                    for i in range(len(aids1_orig))
                ],
            )
            d1.registry.stage(tag1, m1_same, t1_orig)
            d1.registry.show(grp_tag, shared_v0)
            d1.registry.evict(tag=tag1, version=v0_versions[1])
            d1.allocation_pool.unpin_version((tag1, v0_versions[1]))
            v0_alloc_ids[1] = d1.allocation_pool.version_alloc_ids((tag1, shared_v0))

        # Run 2-rank _rebalance_experts_impl concurrently!
        vote_barrier = threading.Barrier(2)
        p2p_barrier = threading.Barrier(2)
        vote_lock = threading.Lock()
        p2p_lock = threading.Lock()
        vote_rounds: list[list] = []
        mailboxes: dict[tuple[int, int], list[torch.Tensor]] = {}
        results: list = [None, None]
        errors: list = [None, None]

        def _fake_vote(*, group, ballot):
            with vote_lock:
                if not vote_rounds or len(vote_rounds[-1]) == 2:
                    vote_rounds.append([])
                bucket = vote_rounds[-1]
                bucket.append(ballot)
            vote_barrier.wait(timeout=5.0)
            errs = [b.error for b in bucket if b.error is not None]
            if errs:
                raise RuntimeError(" | ".join(errs))
            if len({b.agree for b in bucket}) != 1:
                raise RuntimeError("ballots disagreed")
            return list(bucket)

        def _run_rank(rank: int):
            def _exchange(sends, recvs):
                with p2p_lock:
                    for dst_r, tensor in sends:
                        mailboxes.setdefault((rank, dst_r), []).append(tensor.clone())
                p2p_barrier.wait(timeout=5.0)
                with p2p_lock:
                    for src_r, buf in recvs:
                        buf.copy_(mailboxes[(src_r, rank)].pop(0))

            try:
                results[rank] = daemons[rank]._rebalance_experts_impl(
                    new_physical_to_logical_map=new_rows,
                    op_id="op-eplb-ep2",
                    parent_version=shared_v0,
                    exchange_fn=_exchange,
                    read_storages_fn=lambda names, r=rank: {
                        n: storages_by_rank[r][n] for n in names
                    },
                )
            except Exception as exc:
                errors[rank] = exc

        with (
            mock.patch(
                "sglang.srt.weight_cache.transport._on_host", return_value=False
            ),
            mock.patch(
                "sglang.srt.weight_cache.daemon.create_daemon_transport_backend",
                side_effect=lambda *a, **kw: (VMM_FD_BACKEND, _FakeDeltaBackend()),
            ),
            mock.patch.object(coordinator, "vote", side_effect=_fake_vote),
        ):
            ths = [threading.Thread(target=_run_rank, args=(r,)) for r in range(2)]
            for th in ths:
                th.start()
            for th in ths:
                th.join(timeout=10.0)

        self.assertEqual(errors, [None, None])
        self.assertEqual(results[0]["version"], results[1]["version"])
        new_ver = results[0]["version"]

        for rank in range(2):
            d = daemons[rank]
            tag = d._reload_ctx_by_role["target"]["tag"]
            aids_v1 = d.allocation_pool.version_alloc_ids((tag, new_ver))
            assert aids_v1 is not None
            changed = set(results[rank]["changed_allocs"])
            reused = set(results[rank]["reused_allocs"])
            self.assertTrue(len(changed) >= 1)
            self.assertTrue(len(reused) >= 1)
            # Every reused allocation MUST keep the exact same physical alloc_id!
            for idx in reused:
                self.assertEqual(aids_v1[idx], v0_alloc_ids[rank][idx])
            # Every changed allocation MUST get a fresh physical alloc_id!
            for idx in changed:
                self.assertNotEqual(aids_v1[idx], v0_alloc_ids[rank][idx])

            # Evict v0 -> releases ONLY the changed_allocs from v0; static & layer 0 stay live!
            freed = d.allocation_pool.unpin_version((tag, shared_v0))
            self.assertEqual(freed, len(changed))
            self.assertEqual(len(released_by_rank[rank]), len(changed))

    def test_rebalance_experts_unix_socket_rpc_is_async_and_nonblocking(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = os.path.join(tmpdir, "daemon.sock")
            ready_path = os.path.join(tmpdir, "daemon.ready")
            daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
            daemon.gpu_id = 0
            daemon.tp_rank = 0
            daemon.socket_path = sock_path
            daemon.ready_path = ready_path
            daemon.config = {}
            daemon.transport_name = VMM_FD_BACKEND
            daemon.registry = DaemonRegistry()
            daemon.packings = {}
            daemon._packings_by_tag = {}
            daemon.preloaded_weights_bytes = 0
            daemon._preloaded_bytes_by_tag = {}
            daemon.allocation_pool = VmmAllocationPool(release_fn=lambda h: None)
            daemon._selector = None
            daemon._ingest_worker = None
            daemon._ingest_futures = {}
            daemon._reload_fn = None
            daemon._running = False
            daemon._reload_ctx_by_role = {"target": {"routed_index": object()}}
            daemon._rebalance_experts_impl = lambda **kw: {
                "version": "v_eplb_rpc",
                "op_id": kw["op_id"],
            }

            t = threading.Thread(target=daemon.serve, daemon=True)
            t.start()
            try:
                deadline = time.monotonic() + 5.0
                while not os.path.exists(ready_path) and time.monotonic() < deadline:
                    time.sleep(0.02)
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(sock_path)
                with s:
                    handshake_with_daemon(s)
                    send_msg(
                        s,
                        {
                            "type": "rebalance_experts",
                            "op_id": "op-rpc-eplb",
                            "new_physical_to_logical_map": [[1, 0]],
                        },
                    )
                    acc = recv_msg(s)
                self.assertEqual(acc["status"], "accepted")
                self.assertEqual(acc["op_id"], "op-rpc-eplb")

                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    s2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s2.connect(sock_path)
                    with s2:
                        handshake_with_daemon(s2)
                        send_msg(s2, {"type": "status", "op_id": "op-rpc-eplb"})
                        st = recv_msg(s2)
                    if st.get("op_status") == "succeeded":
                        break
                    time.sleep(0.02)
                self.assertEqual(st["op_status"], "succeeded")
                self.assertEqual(st["op_result"]["version"], "v_eplb_rpc")
            finally:
                daemon._running = False
                t.join(timeout=5.0)


class TestEplbEdgeCasesAndSafety(unittest.TestCase):
    """Regression tests for dynamic EPLB edge cases, OOM safety, and Warm Standby."""

    def test_asymmetric_rank0_only_swap_preserves_kv_uniformly_and_skips_rank1_alloc(
        self,
    ):
        """P0-1 + P1-3: [0,1,2,3] -> [1,0,2,3] changes ONLY rank 0; rank 1 has
        0 changed_alloc_indices, BOTH ranks certify is_eplb_only_swap=True, and
        Vote 1 ANDs preserve_kv across ranks."""
        old_rows = [[0, 1, 2, 3], [0, 1, 2, 3]]
        new_rows = [[0, 1, 2, 3], [1, 0, 2, 3]]
        layer_allocs = {0: (1,), 1: (2,)}
        p0 = compute_eplb_rebalance_plan(
            old_rows, new_rows, ep_size=2, ep_rank=0, num_logical_experts=4, layer_to_alloc_indices=layer_allocs
        )
        p1 = compute_eplb_rebalance_plan(
            old_rows, new_rows, ep_size=2, ep_rank=1, num_logical_experts=4, layer_to_alloc_indices=layer_allocs
        )
        self.assertEqual(p0.changed_alloc_indices, (2,))
        # Rank 1's own slots [2, 3] did NOT change -> 0 new allocations on rank 1!
        self.assertEqual(p1.changed_alloc_indices, ())

        # On rank 1, changed_storages is empty, yet diff_manifest_hotswap MUST still
        # certify is_eplb_only_swap=True so rank 0 and rank 1 agree on preserving KV!
        m = _ToyMoEModel(num_local_experts=2, hidden=8)
        base = load_diff.record_construction(m)
        spec = _make_moe_spec(ep_rank=1, ep_size=2)
        old_emap = ExpertMap(
            num_logical_experts=4,
            ep_size=2,
            rows=old_rows,
            digest=expert_map_digest(old_rows),
        )
        with mock.patch(
            "sglang.srt.weight_cache.load_diff.export_expert_map",
            return_value=old_emap,
        ):
            storages, ld = load_diff.export(model=m, constructed=base, spec=spec)
        idx = classify_routed_expert_storages(m, storages)
        assert idx is not None
        pack = plan_vmm_pack(
            {k: (t, True) for k, t in storages.items()},
            device=CPU,
            granularity=4096,
            max_alloc_bytes=2048,
            storage_roles=idx.storage_roles,
        )
        pinned = PinnedVmmLayout.from_plan(pack)
        decoded = decode_manifest(ld)
        metas = {
            str(sid): StorageMeta(
                nbytes=e.nbytes,
                device="cpu",
                sharing="shared_ro",
                digest=f"blake3:{e.digest.hex()}",
            )
            for sid, e in enumerate(decoded.storages)
            if e.nbytes > 0
        }
        v0 = SnapshotManifest(
            version="v0",
            spec_digest=spec.digest(),
            policy_digest="pol",
            source={"kind": VMM_FD_BACKEND},
            storages=metas,
            load_diff=ld,
            attestation=b"",
        )
        # Rank 1 has empty updated_storages (its local bytes didn't change)
        v1 = build_rebalanced_manifest(
            parent_manifest=v0,
            new_version="v1",
            new_rows=new_rows,
            num_logical_experts=4,
            ep_size=2,
            updated_storages={},
        )
        diff_r1 = diff_manifest_hotswap(v0, v1, pinned_layout=pinned)
        self.assertTrue(diff_r1.is_eplb_only_swap)

        # P0-2: Skipping an intermediate RL version (v0 -> v1_rl -> v2_eplb)
        # MUST NOT certify is_eplb_only_swap when installed is v0 != v1_rl!
        v1_rl = SnapshotManifest(
            version="v1_rl",
            spec_digest=spec.digest(),
            policy_digest="pol",
            source={"kind": VMM_FD_BACKEND},
            storages=metas,
            load_diff=ld,
            attestation=b"",
        )
        v2_from_v1 = build_rebalanced_manifest(
            parent_manifest=v1_rl,
            new_version="v2_eplb",
            new_rows=new_rows,
            num_logical_experts=4,
            ep_size=2,
            updated_storages={},
        )
        diff_skip = diff_manifest_hotswap(v0, v2_from_v1, pinned_layout=pinned)
        self.assertFalse(diff_skip.is_eplb_only_swap)

    def test_lazy_value_qwen3_moe_and_reduced_per_tensor_fp8_detection(self):
        """P0-5 (LazyValue unwrap for Qwen3-MoE) & P0-6 (static per-tensor FP8 scale)."""

        class _FakeLazyValue:
            def __init__(self, val):
                self.value = val

        class _Qwen3LikeMoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.Linear(8, 8, bias=False)
                self.w13_weight = nn.Parameter(torch.ones(2, 8, 8))
                # Static per-tensor FP8 reduced scalar scale across 2 local experts
                self.register_buffer("w13_input_scale", torch.tensor(0.5))
                self.routed_experts_weights_of_layer = _FakeLazyValue(
                    {0: [self.w13_weight]}
                )

        m = _Qwen3LikeMoE()
        base = load_diff.record_construction(m)
        spec = _make_moe_spec(ep_rank=0, ep_size=2)
        with mock.patch(
            "sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None
        ):
            storages, _ = load_diff.export(model=m, constructed=base, spec=spec)
        idx = classify_routed_expert_storages(m, storages)
        self.assertIsNotNone(idx)
        self.assertEqual(len(idx.tensors_by_layer), 1)
        self.assertTrue(idx.has_reduced_per_tensor_fp8_scale)

    def test_rebalanced_attestation_passes_cold_start_validator_install(self):
        """P0-4: A brand-new Warm Standby engine cold-starting on a rebalanced
        version MUST pass full load_diff.install() + validator.validate()."""
        m = _ToyMoEModel(num_local_experts=2, hidden=8)
        base_ld = load_diff.record_construction(m)
        base_val = validator.record_construction(m)
        with torch.no_grad():
            m.attn.weight.fill_(1.0)
            m.l0_w13[0].fill_(10.0)
            m.l0_w13[1].fill_(20.0)
            m.l1_w13[0].fill_(30.0)
            m.l1_w13[1].fill_(40.0)
        spec = _make_moe_spec(ep_rank=0, ep_size=1)
        old_rows = [[0, 1], [0, 1]]
        new_rows = [[0, 1], [1, 0]]
        old_emap = ExpertMap(
            num_logical_experts=2,
            ep_size=1,
            rows=old_rows,
            digest=expert_map_digest(old_rows),
        )
        with (
            mock.patch(
                "sglang.srt.weight_cache.load_diff.export_expert_map",
                return_value=old_emap,
            ),
            mock.patch(
                "sglang.srt.weight_cache.validator._expert_map", return_value=None
            ),
        ):
            storages, ld = load_diff.export(model=m, constructed=base_ld, spec=spec)
            att0 = validator.attest(
                model=m,
                storages=storages,
                constructed=base_val,
                include_expert_map=False,
            )
        idx = classify_routed_expert_storages(m, storages)
        assert idx is not None
        decoded = decode_manifest(ld)
        metas = {
            str(sid): StorageMeta(
                nbytes=e.nbytes,
                device="cpu",
                sharing="shared_ro",
                digest=f"blake3:{e.digest.hex()}",
            )
            for sid, e in enumerate(decoded.storages)
            if e.nbytes > 0
        }
        v0 = SnapshotManifest(
            version="v0",
            spec_digest=spec.digest(),
            policy_digest="pol",
            source={"kind": VMM_FD_BACKEND},
            storages=metas,
            load_diff=ld,
            attestation=att0,
        )

        # Swap layer 1 slots 0 <-> 1
        l1_name = idx.tensors_by_layer[1][0].storage_name
        new_storages = {k: t.clone() for k, t in storages.items()}
        plan = compute_eplb_rebalance_plan(
            old_rows, new_rows, ep_size=1, ep_rank=0, num_logical_experts=2
        )
        execute_eplb_row_exchange(
            plan=plan,
            routed_index=idx,
            src_storages=storages,
            dst_storages=new_storages,
        )
        v1 = build_rebalanced_manifest(
            parent_manifest=v0,
            new_version="v1_eplb",
            new_rows=new_rows,
            num_logical_experts=2,
            ep_size=1,
            updated_storages={l1_name: new_storages[l1_name]},
        )

        # Cold-start second reader installs v1 and runs REAL validator.validate()!
        with torch.device("meta"):
            skel = _ToyMoEModel(num_local_experts=2, hidden=8)
        skel_val = validator.record_construction(skel)
        installed = load_diff.install(
            skeleton=skel,
            manifest=v1,
            storages=new_storages,
            include_expert_map=False,
        )
        validator.validate(
            model=installed,
            storages=new_storages,
            attestation=v1.attestation,
            constructed=skel_val,
            include_expert_map=False,
        )
        self.assertTrue(torch.allclose(installed.l1_w13[0], torch.full((8, 8), 40.0)))
        self.assertTrue(torch.allclose(installed.l1_w13[1], torch.full((8, 8), 30.0)))

    def test_internal_pin_blocks_concurrent_evict_until_released(self):
        """P1-2: VmmAllocationPool.pin_internal keeps parent blocks alive across concurrent evict."""
        released: list[str] = []
        pool = VmmAllocationPool(release_fn=lambda h: released.append(h))
        pool.register_version(("tag", "v0"), [("H0", 4096, None)])
        pin = pool.pin_internal(("tag", "v0"))
        # Concurrent evict unpins version_refs -> 0, but pin_internal keeps H0 alive!
        self.assertEqual(pool.unpin_version(("tag", "v0")), 0)
        self.assertEqual(released, [])
        # Once rebalance finishes and releases pin_internal, H0 is reclaimed!
        self.assertEqual(pool.unpin_internal(pin), 1)
        self.assertEqual(released, ["H0"])

    def test_ep2_pre_p2p_buffer_oom_fails_both_ranks_without_entering_p2p(self):
        """If rank 0 OOMs during prepare_eplb_exchange_buffers, Pre-P2P
        Gloo vote aborts both ranks cleanly and exchange_fn is NEVER entered."""
        old_rows = [[0, 1, 2, 3], [0, 1, 2, 3]]
        new_rows = [[0, 1, 2, 3], [2, 0, 3, 1]]
        old_emap = ExpertMap(
            num_logical_experts=4,
            ep_size=2,
            rows=old_rows,
            digest=expert_map_digest(old_rows),
        )
        load_cfg = LoadConfig()
        dev_cfg = DeviceConfig(device="cpu")
        daemons = []
        storages_by_rank = []

        for rank in range(2):
            m = _ToyMoEModel(num_local_experts=2, hidden=8)
            base = load_diff.record_construction(m)
            spec = _make_moe_spec(ep_rank=rank, ep_size=2)
            tag = spec.digest()
            grp_tag = spec.digest(include_rank=False)
            with mock.patch(
                "sglang.srt.weight_cache.load_diff.export_expert_map",
                return_value=old_emap,
            ):
                storages, ld = load_diff.export(model=m, constructed=base, spec=spec)
            ridx = classify_routed_expert_storages(m, storages)
            assert ridx is not None
            pack = plan_vmm_pack(
                {k: (t, True) for k, t in storages.items()},
                device=CPU,
                granularity=4096,
                max_alloc_bytes=2048,
                storage_roles=ridx.storage_roles,
            )
            pinned = PinnedVmmLayout.from_plan(pack)
            backend = VmmFdTransportBackend(
                device=CPU, prop=None, granularity=4096, max_alloc_bytes=2048
            )
            backend._alloc_sizes = list(pinned.alloc_sizes)
            backend._handles = [f"H_{rank}_{i}" for i in range(len(pinned.alloc_sizes))]
            backend._pinned_layout = pinned
            t0 = VmmFdTransport(backend=backend)
            t0._entries = dict(pinned.entries)
            t0._pinned_layout = pinned
            decoded = decode_manifest(ld)
            metas = {
                str(sid): StorageMeta(
                    nbytes=e.nbytes,
                    device="cpu",
                    sharing="shared_ro",
                    digest=f"blake3:{e.digest.hex()}",
                )
                for sid, e in enumerate(decoded.storages)
                if e.nbytes > 0
            }
            man0 = SnapshotManifest(
                version="shared_v0",
                spec_digest=tag,
                policy_digest="pol",
                source={"kind": VMM_FD_BACKEND},
                storages=metas,
                load_diff=ld,
                attestation=b"",
            )
            d = WeightCacheDaemon.__new__(WeightCacheDaemon)
            d.gpu_id = rank
            d.tp_rank = rank
            d.transport_name = VMM_FD_BACKEND
            d.transport_requested = VMM_FD_BACKEND
            d._transport_backends = []
            d._models = []
            d.model = None
            d.daemon_instance_id = f"oom-r{rank}"
            d.allocation_pool = VmmAllocationPool(release_fn=lambda h: None)
            d.registry = DaemonRegistry(
                on_stage=d._on_registry_stage,
                on_withdraw=d._on_registry_withdraw,
            )
            d.registry.stage(tag, man0, t0)
            d.registry.show(grp_tag, "shared_v0")
            d._reload_ctx_by_role = {
                "target": {
                    "model_config": SimpleNamespace(model_path="/ckpt/moe"),
                    "load_config": load_cfg,
                    "device_config": dev_cfg,
                    "group": SimpleNamespace(world_size=2, rank_in_group=rank),
                    "spec": spec,
                    "tag": tag,
                    "routed_index": ridx,
                }
            }
            daemons.append(d)
            storages_by_rank.append(storages)

        vote_barrier = threading.Barrier(2)
        vote_lock = threading.Lock()
        vote_rounds: list[list] = []
        p2p_entered = [0]
        errors: list[Exception | None] = [None, None]

        def _fake_vote(*, group, ballot):
            with vote_lock:
                if not vote_rounds or len(vote_rounds[-1]) == 2:
                    vote_rounds.append([])
                bucket = vote_rounds[-1]
                bucket.append(ballot)
            vote_barrier.wait(timeout=5.0)
            errs = [b.error for b in bucket if b.error is not None]
            if errs:
                raise RuntimeError(" | ".join(errs))
            return list(bucket)

        from sglang.srt.weight_cache import eplb_hotswap

        orig_prep = eplb_hotswap.prepare_eplb_exchange_buffers

        def _oom_on_rank0(*, plan, **kw):
            if plan.ep_rank == 0:
                raise RuntimeError("CUDA out of memory allocating recv buffer")
            return orig_prep(plan=plan, **kw)

        def _run_rank(rank: int):
            try:
                daemons[rank]._rebalance_experts_impl(
                    new_physical_to_logical_map=new_rows,
                    op_id="op-oom",
                    parent_version="shared_v0",
                    exchange_fn=lambda s, r: p2p_entered.__setitem__(0, p2p_entered[0] + 1),
                    read_storages_fn=lambda names, r=rank: {
                        n: storages_by_rank[r][n] for n in names
                    },
                )
            except Exception as exc:
                errors[rank] = exc

        with (
            mock.patch.object(
                eplb_hotswap, "prepare_eplb_exchange_buffers", side_effect=_oom_on_rank0
            ),
            mock.patch.object(coordinator, "vote", side_effect=_fake_vote),
        ):
            ths = [threading.Thread(target=_run_rank, args=(r,)) for r in range(2)]
            for th in ths:
                th.start()
            for th in ths:
                th.join(timeout=10.0)

        self.assertEqual(p2p_entered[0], 0)
        self.assertIsNotNone(errors[0])
        self.assertIsNotNone(errors[1])
        self.assertIn("out of memory", str(errors[1]))

    def test_warm_standby_attestation_validates_new_ep2_expert_map_and_rejects_old(
        self,
    ):
        """update_attestation_for_eplb updates expert_map facts so a
        cold-start Warm Standby reader passes with new_rows and rejects old_rows."""
        from sglang.srt.eplb.expert_location import (
            ExpertLocationMetadata,
            _compute_logical_to_all_physical_map,
        )

        old_rows = [[0, 1, 2, 3], [0, 1, 2, 3]]
        new_rows = [[0, 1, 2, 3], [2, 0, 3, 1]]

        def _make_meta(rows):
            p2l = torch.tensor(rows, dtype=torch.int32)
            with mock.patch(
                "sglang.srt.eplb.expert_location.get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(
                        moe_a2a_backend="none",
                        ep_dispatch_algorithm="dynamic",
                    )
                ),
            ):
                l2p = _compute_logical_to_all_physical_map(
                    physical_to_logical_map=p2l,
                    num_logical_experts=4,
                    ep_size=2,
                    moe_ep_rank=0,
                )
                return ExpertLocationMetadata._init_raw(
                    ep_size=2,
                    physical_to_logical_map=p2l,
                    logical_to_all_physical_map=l2p,
                    moe_ep_rank=0,
                )

        old_meta = _make_meta(old_rows)
        new_meta = _make_meta(new_rows)

        m = _ToyMoEModel(num_local_experts=2, hidden=8)
        base_ld = load_diff.record_construction(m)
        base_val = validator.record_construction(m)
        spec = _make_moe_spec(ep_rank=0, ep_size=2)
        old_emap = ExpertMap(
            num_logical_experts=4,
            ep_size=2,
            rows=old_rows,
            digest=expert_map_digest(old_rows),
        )
        with (
            mock.patch(
                "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
                return_value=old_meta,
            ),
            mock.patch(
                "sglang.srt.weight_cache.load_diff.export_expert_map",
                return_value=old_emap,
            ),
        ):
            storages, ld = load_diff.export(model=m, constructed=base_ld, spec=spec)
            att0 = validator.attest(
                model=m, storages=storages, constructed=base_val, include_expert_map=True
            )

        decoded = decode_manifest(ld)
        metas = {
            str(sid): StorageMeta(
                nbytes=e.nbytes,
                device="cpu",
                sharing="shared_ro",
                digest=f"blake3:{e.digest.hex()}",
            )
            for sid, e in enumerate(decoded.storages)
            if e.nbytes > 0
        }
        v0 = SnapshotManifest(
            version="v0",
            spec_digest=spec.digest(),
            policy_digest="pol",
            source={"kind": VMM_FD_BACKEND},
            storages=metas,
            load_diff=ld,
            attestation=att0,
        )
        v1 = build_rebalanced_manifest(
            parent_manifest=v0,
            new_version="v1_ep2",
            new_rows=new_rows,
            num_logical_experts=4,
            ep_size=2,
            updated_storages={},
            new_expert_map_metadata=new_meta,
        )

        # Warm Standby cold-start with NEW expert map PASSES validator.validate(include_expert_map=True)!
        with torch.device("meta"):
            skel = _ToyMoEModel(num_local_experts=2, hidden=8)
        skel_val = validator.record_construction(skel)
        installed = load_diff.install(
            skeleton=skel, manifest=v1, storages=storages, include_expert_map=False
        )
        with mock.patch(
            "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
            return_value=new_meta,
        ):
            validator.validate(
                model=installed,
                storages=storages,
                attestation=v1.attestation,
                constructed=skel_val,
                include_expert_map=True,
            )

        # Cold-start with STALE old expert map MUST FAIL validator.validate(include_expert_map=True)!
        with mock.patch(
            "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
            return_value=old_meta,
        ):
            with self.assertRaises(validator.ValidationError):
                validator.validate(
                    model=installed,
                    storages=storages,
                    attestation=v1.attestation,
                    constructed=skel_val,
                    include_expert_map=True,
                )

    def test_recorder_reset_invoked_before_adopt_and_single_expert_fp8_detected(self):
        """Verifies recorder.reset() runs before adopt and 1-local-expert FP8 is detected."""
        from sglang.srt.weight_cache.hotswap import validate_post_hotswap

        events: list[str] = []
        fake_rec = SimpleNamespace(reset=lambda: events.append("reset"))
        m = _ToyMoEModel(num_local_experts=1, hidden=8)
        m.w13_weight = nn.Parameter(torch.ones(1, 8, 8))
        m.register_buffer("w13_input_scale", torch.tensor(0.25))
        base = load_diff.record_construction(m)
        spec = _make_moe_spec(ep_rank=0, ep_size=2)
        with mock.patch(
            "sglang.srt.weight_cache.load_diff.export_expert_map", return_value=None
        ):
            storages, _ = load_diff.export(model=m, constructed=base, spec=spec)
        # 1-local-expert static FP8 reduced scalar MUST be detected!
        idx = classify_routed_expert_storages(m, storages)
        self.assertIsNotNone(idx)
        self.assertTrue(idx.has_reduced_per_tensor_fp8_scale)

        empty_manifest = SnapshotManifest(
            version="v1",
            spec_digest="s",
            policy_digest="p",
            source={},
            storages={},
            load_diff=b"",
            attestation=b"",
        )
        with (
            mock.patch(
                "sglang.srt.eplb.expert_distribution.get_global_expert_distribution_recorder",
                return_value=fake_rec,
            ),
            mock.patch(
                "sglang.srt.weight_cache.expert_map.adopt_expert_map",
                side_effect=lambda t: events.append("adopt"),
            ),
        ):
            validate_post_hotswap(
                m,
                {},
                empty_manifest,
                expert_map_tensor=torch.tensor([[1, 0]]),
                include_expert_map=True,
            )
        self.assertEqual(events, ["reset", "adopt"])


if __name__ == "__main__":
    unittest.main()
