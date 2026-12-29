"""Ascend paged experts: device routing, mapped host rows and decode graph replay."""

import unittest
import weakref
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from test_paged_experts_kernels import _Reference

from sglang.kernels.ops.moe.paged_experts import paged_experts_decide
from sglang.srt.hardware_backend.npu.moe.expert_pool import ExpertPool
from sglang.srt.hardware_backend.npu.moe.expert_store import (
    MemFabricPageIn,
    NpuExpertStore,
    TritonPageIn,
)
from sglang.srt.hardware_backend.npu.moe.paged_experts import (
    AscendRunnerContract,
    NpuMoEFormat,
)
from sglang.srt.layers.moe.paged_experts import PagedExpertsMoEMethod
from sglang.srt.layers.moe.paged_experts.formats import UnquantizedFormat, format_for
from sglang.srt.layers.moe.paged_experts.residency import DeviceResidency
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")

E, K = 8, 4
ROUTER_WEIGHTS = (0.25, 0.75)


def _expert_slots(residents, num_experts):
    slots = [-1] * num_experts
    for slot, expert in enumerate(residents):
        slots[expert] = slot
    return slots


@unittest.skipUnless(is_npu(), "requires an Ascend NPU")
class TestAscendFormat(CustomTestCase):
    def test_both_projections_select_the_format(self):
        from sglang.srt.layers.quantization.modelslim.modelslim import (
            ModelSlimFusedMoEMethod,
        )
        from sglang.srt.layers.quantization.modelslim.schemes import (
            ModelSlimW4A4Int4MoE,
            ModelSlimW8A8Int8MoE,
        )

        method = ModelSlimFusedMoEMethod(None)
        layer = SimpleNamespace(w13_scheme=ModelSlimW8A8Int8MoE({}, "w13"))
        # A single scheme cannot substitute for a missing W2 projection.
        layer.scheme = layer.w13_scheme
        self.assertIsNone(format_for(layer, method))
        for scheme in (ModelSlimW8A8Int8MoE, ModelSlimW4A4Int4MoE):
            with self.subTest(scheme=scheme):
                layer.w2_scheme = scheme({}, "w2")
                self.assertIsInstance(format_for(layer, method), NpuMoEFormat)

    def test_mx_layout_rejects_auto_sizing_and_graphs(self):
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUMXFP8MoEMethod,
        )

        for auto, graphs in ((True, False), (False, True)):
            layer = SimpleNamespace(
                quant_method=SimpleNamespace(auto_size=auto, graphs=graphs),
                w2_kernel=Mock(spec=NPUMXFP8MoEMethod),
            )
            with (
                self.subTest(auto=auto, graphs=graphs),
                self.assertRaisesRegex(RuntimeError, "MXFP"),
            ):
                AscendRunnerContract().check_layer(layer, NpuMoEFormat())


@unittest.skipUnless(is_npu(), "requires an Ascend NPU")
class TestAscendDecide(CustomTestCase):
    def _check_steps(self, routes, num_experts=E, num_slots=K):
        state = DeviceResidency(num_experts, num_slots, "npu")
        ref = _Reference(num_slots)
        for step, ids in enumerate(routes, start=1):
            with self.subTest(step=step, ids=ids):
                topk = torch.tensor(ids, dtype=torch.int32, device="npu")
                weights = torch.linspace(0.1, 0.9, len(ids), dtype=torch.float32)
                run_ids = torch.empty_like(topk)
                run_w = torch.empty_like(weights, device="npu")
                paged_experts_decide(
                    topk,
                    weights.to("npu"),
                    state.step,
                    state.slot_expert,
                    state.expert_slot,
                    state.slot_lastuse,
                    state.src,
                    state.dst,
                    state.count,
                    run_ids,
                    run_w,
                )

                # The shared reference uses -1 for all out-of-range routes.
                valid = [e if 0 <= e < num_experts else -1 for e in ids]
                plan = ref.decide(valid)
                slots = _expert_slots(ref.slot_expert, num_experts)
                self.assertEqual(state.step.item(), step)
                self.assertEqual(state.slot_expert.tolist(), ref.slot_expert)
                self.assertEqual(state.expert_slot.tolist(), slots)
                self.assertEqual(state.slot_lastuse.tolist(), ref.slot_lastuse)
                count = state.count.item()
                self.assertEqual(count, len(plan))
                sources = state.src[:count].tolist()
                destinations = state.dst[:count].tolist()
                self.assertEqual(list(zip(sources, destinations)), plan)
                self.assertEqual(
                    run_ids.tolist(), [slots[e] if e >= 0 else 0 for e in valid]
                )
                weights[torch.tensor(valid) < 0] = 0
                torch.testing.assert_close(run_w.cpu(), weights, atol=0, rtol=0)

    def test_hits_duplicate_misses_and_eviction(self):
        self._check_steps([[0, 1, 2, 3], [4, 4, -1, 2], [0, 5, 6, 7], [7, 0, 4, 7]])

    def test_mixed_invalid_ids_and_all_padding(self):
        self._check_steps([[E, 6, -1, E + 5], [-1, -1, -1, -1], [7, 6, E, -1]])

    def test_decide_rejects_more_entries_than_slots(self):
        state = DeviceResidency(E, K, "npu")
        ids = torch.arange(K + 1, dtype=torch.int32, device="npu")
        weights = torch.ones_like(ids, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "at most 4 routed entries"):
            paged_experts_decide(
                *state.decide_args(ids, weights, ids.clone(), weights.clone())
            )

    def test_model_size_routing(self):
        generator = torch.Generator().manual_seed(17)
        routes = torch.randint(256, (8, 32), generator=generator)
        self._check_steps(routes.tolist(), num_experts=256, num_slots=64)


class _WeightedRows:
    """A combining runner that exposes exactly which rows the slots held."""

    def apply(self, layer, dispatch_output):
        topk = dispatch_output.topk_output
        ids = topk.topk_ids
        rows = layer.weight.index_select(0, ids.flatten().long()).view(*ids.shape, -1)
        return SimpleNamespace(
            hidden_states=(rows * topk.topk_weights.unsqueeze(-1)).sum(1)
        )


def _dispatch(ids, width):
    topk = torch.tensor(ids, dtype=torch.int32, device="npu").view(-1, 2)
    weights = torch.tensor(ROUTER_WEIGHTS, device="npu").repeat(len(topk), 1)
    return StandardDispatchOutput(
        hidden_states=torch.zeros(len(topk), width, device="npu"),
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=weights, topk_ids=topk, router_logits=None
        ),
    )


@unittest.skipUnless(is_npu(), "requires an Ascend NPU")
class TestAscendPageIn(CustomTestCase):
    def _store(self, rows, *, memfabric):
        if memfabric:
            if find_spec("memfabric_hybrid") is None:
                self.skipTest("MemFabric is not installed")
            store = NpuExpertStore(rows, E, ExpertPool.instance())
            self.assertIsInstance(
                store.backend,
                MemFabricPageIn,
                "MemFabric unexpectedly fell back to ACL",
            )
        else:
            # Isolate the failed initialization from the process-wide MemFabric pool.
            pool = ExpertPool()
            with patch.dict("sys.modules", {"memfabric_hybrid": None}):
                self.assertIsNone(pool.allocate(64))
            store = NpuExpertStore(rows, E, pool)
            self.assertIsInstance(store.backend, TritonPageIn)
        for index, host in enumerate(store.host.values()):
            values = torch.arange(host.numel()).view_as(host) + 1 + index * 1000
            host.copy_(values)
        return store

    def _check_gather(self, *, memfabric):
        rows = {"weight": ((4096,), torch.float32), "scale": ((17,), torch.int16)}
        store = self._store(rows, memfabric=memfabric)
        layer = SimpleNamespace(
            **{
                name: torch.empty_like(host[:K], device="npu")
                for name, host in store.host.items()
            }
        )
        store.bind(layer, device_planned=True)
        state = DeviceResidency(E, K, "npu")
        for plan in ([(7, 2), (4, 0)], [], [(1, 3), (6, 1), (5, 0)]):
            with self.subTest(plan=plan):
                # Refill even for count=0 so replaying the previous copy is visible.
                for table in vars(layer).values():
                    table.fill_(-1)
                for i, (expert, slot) in enumerate(plan):
                    state.src[i] = expert
                    state.dst[i] = slot
                state.count.fill_(len(plan))
                store.gather(state.src, state.dst, state.count)
                for name, host in store.host.items():
                    expected = torch.full_like(host[:K], -1)
                    for expert, slot in plan:
                        expected[slot].copy_(host[expert])
                    actual = getattr(layer, name).cpu()
                    torch.testing.assert_close(
                        actual.view(torch.uint8),
                        expected.view(torch.uint8),
                        msg=lambda detail: f"{name}: {detail}",
                    )

    def test_strided_eager_page_in(self):
        # Keep only one ACL-fallback store per process until sgl-kernel-npu
        # unregisters freed mmap host blocks (covered by replay test below).
        store = self._store({"scale": ((8, 4), torch.float32)}, memfabric=True)
        scale = torch.full((K, 4, 8), -1.0, device="npu").transpose(1, 2)
        store.page_in(SimpleNamespace(scale=scale), [(6, 3), (7, 1)])
        expected = torch.full_like(store.host["scale"][:K], -1)
        expected[3] = store.host["scale"][6]
        expected[1] = store.host["scale"][7]
        torch.testing.assert_close(scale.cpu(), expected)

    def test_bound_memfabric_store_releases_its_host_rows(self):
        store = self._store({"weight": ((16,), torch.float32)}, memfabric=True)
        layer = SimpleNamespace(weight=torch.empty(K, 16, device="npu"))
        store.bind(layer, device_planned=True)
        host = weakref.ref(store.host["weight"])
        del store
        # A bound callback retaining the store would require cyclic GC.
        self.assertIsNone(host())

    def test_memfabric_gather(self):
        self._check_gather(memfabric=True)

    def _check_replay(self, *, memfabric):
        width = 16
        store = self._store({"weight": ((width,), torch.float32)}, memfabric=memfabric)
        full = store.host["weight"]
        layer = SimpleNamespace(weight=full[:K].to("npu"))
        method = PagedExpertsMoEMethod(
            _WeightedRows(), UnquantizedFormat(), E, K, graphs=True
        )
        method.contract = AscendRunnerContract()
        method.store = store
        method._build(layer)
        state = method.device_executor.residency

        def check(routes, output, residents):
            self.assertEqual(state.slot_expert.tolist(), residents)
            self.assertEqual(state.expert_slot.tolist(), _expert_slots(residents, E))
            torch.testing.assert_close(
                layer.weight.cpu(), full[residents], atol=0, rtol=0
            )
            # Use the original logical routes even if a kernel overwrites its inputs.
            ids = torch.tensor(routes).view(-1, 2)
            weights = torch.tensor(ROUTER_WEIGHTS).repeat(len(ids), 1)
            invalid = (ids < 0) | (ids >= E)
            weights[invalid] = 0
            expected = (full[ids.masked_fill(invalid, 0)] * weights.unsqueeze(-1)).sum(
                1
            )
            torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)

        decode = _dispatch([0, 1, 2, 3], width)
        # Even the first MemFabric decision must prepare its own descriptors.
        with patch.object(store, "gather", wraps=store.gather) as standalone:
            method.apply(layer, decode)
            if memfabric:
                standalone.assert_not_called()
            else:
                standalone.assert_called_once()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = method.apply(layer, decode).hidden_states

        def replay(ids, residents):
            routes = decode.topk_output.topk_ids
            routes.copy_(torch.tensor(ids, dtype=routes.dtype).view_as(routes))
            graph.replay()
            check(ids, output, residents)

        replay([4, 4, -1, 2], [4, 1, 2, 3])
        replay([-1, -1, -1, -1], [4, 1, 2, 3])

        # Six distinct experts force two host waves. The first and third tokens
        # have one route in each wave, so a missing partial sum changes the output.
        overflow = [0, 6, 4, 5, 1, 7, -2, E + 5]
        eager = method.apply(layer, _dispatch(overflow, width)).hidden_states
        check(overflow, eager, [7, 6, 5, 0])
        # Expert 7 was loaded by eager, 4 was evicted and must replace the LRU (0).
        replay([7, 4, 6, 4], [7, 6, 5, 4])

    def test_replay_across_eager_waves_after_acl_fallback(self):
        self._check_replay(memfabric=False)

    def test_memfabric_replay_across_eager_waves(self):
        self._check_replay(memfabric=True)


@unittest.skipUnless(is_npu(), "requires an Ascend NPU")
class TestAscendPagedExpertsExtensions(CustomTestCase):
    def test_prior_seeding_and_frequency_protected_eviction(self):
        from sglang.srt.layers.moe.paged_experts.residency import (
            FrequencyProtectedLRUPolicy,
        )

        # Seed slots with prior experts [7, 5, 3, 1] instead of 0..3.
        prior = [7, 5, 3, 1]
        state = DeviceResidency(
            E, K, "npu", initial_experts=prior, use_freq=True, prior_seeded=True
        )
        self.assertEqual(state.slot_expert.tolist(), prior)
        self.assertEqual(state.expert_slot.tolist(), _expert_slots(prior, E))
        # Hit expert 7 repeatedly so it accumulates high frequency protection.
        from sglang.kernels.ops.moe import paged_experts_npu as npu

        w = torch.ones(2, dtype=torch.float32, device="npu")
        run_ids = torch.empty(2, dtype=torch.int32, device="npu")
        run_w = torch.empty(2, dtype=torch.float32, device="npu")
        for _ in range(6):
            npu.paged_experts_decide(
                torch.tensor([7, 5], dtype=torch.int32, device="npu"),
                w,
                state.step,
                state.slot_expert,
                state.expert_slot,
                state.slot_lastuse,
                state.src,
                state.dst,
                state.count,
                run_ids,
                run_w,
                slot_freq=state.slot_freq,
                use_freq=True,
                stats=state.stats,
            )
        # Introduce cold bursts on other experts; hot expert 7 must remain resident
        # ahead of lower-frequency experts.
        for cold_pair in ([0, 2], [4, 6]):
            npu.paged_experts_decide(
                torch.tensor(cold_pair, dtype=torch.int32, device="npu"),
                w,
                state.step,
                state.slot_expert,
                state.expert_slot,
                state.slot_lastuse,
                state.src,
                state.dst,
                state.count,
                run_ids,
                run_w,
                slot_freq=state.slot_freq,
                use_freq=True,
                stats=state.stats,
            )
        self.assertGreaterEqual(int(state.expert_slot[7].item()), 0)
        stats = state.stats.cpu().tolist()
        self.assertEqual(stats[0], 16)  # 8 steps * 2 routed entries
        self.assertEqual(stats[1], 12)  # 6 steps * 2 hits
        self.assertEqual(stats[2], 4)  # 4 unique cold misses
        self.assertEqual(stats[3], 8)  # 8 steps

        # Host FrequencyProtectedLRUPolicy matches hot-expert preservation.
        host_policy = FrequencyProtectedLRUPolicy(
            K, initial_experts=prior, prior_seeded=True
        )
        for _ in range(6):
            host_policy.place([7, 5])
        host_policy.place([0, 2])
        host_policy.place([4, 6])
        self.assertIn(7, host_policy.resident)

    def test_npu_precopy_plan_and_tally(self):
        from sglang.kernels.ops.moe import paged_experts_npu as npu

        state = DeviceResidency(E, K, "npu")
        src = torch.zeros(K, dtype=torch.int32, device="npu")
        dst = torch.zeros(K, dtype=torch.int32, device="npu")
        count = torch.zeros(1, dtype=torch.int32, device="npu")
        last = torch.full((K,), -1, dtype=torch.int32, device="npu")
        last_stamp = torch.zeros(1, dtype=torch.int32, device="npu")
        counts = torch.zeros(4, dtype=torch.int32, device="npu")

        # Predict top-2 = [6, 7] (both cold), max_copies = 2.
        logits = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0, 6.0],
            dtype=torch.bfloat16,
            device="npu",
        )
        npu.paged_experts_precopy_plan(
            logits,
            2,
            0.0,
            2,
            state.step,
            state.slot_expert,
            state.expert_slot,
            state.slot_lastuse,
            src,
            dst,
            count,
            last,
            last_stamp,
            counts,
        )
        self.assertEqual(int(count.item()), 2)
        self.assertEqual(src[:2].tolist(), [6, 7])
        self.assertGreaterEqual(int(state.expert_slot[6].item()), 0)
        self.assertGreaterEqual(int(state.expert_slot[7].item()), 0)

        # Next decide uses expert 6 (hit!) and misses on 5 (expert 7 was unused).
        w = torch.ones(2, dtype=torch.float32, device="npu")
        run_ids = torch.empty(2, dtype=torch.int32, device="npu")
        run_w = torch.empty(2, dtype=torch.float32, device="npu")
        npu.paged_experts_decide(
            torch.tensor([6, 5], dtype=torch.int32, device="npu"),
            w,
            state.step,
            state.slot_expert,
            state.expert_slot,
            state.slot_lastuse,
            state.src,
            state.dst,
            state.count,
            run_ids,
            run_w,
        )
        # Second precopy tallies the first: 1 used (6), 1 wasted (7).
        npu.paged_experts_precopy_plan(
            logits,
            2,
            0.0,
            2,
            state.step,
            state.slot_expert,
            state.expert_slot,
            state.slot_lastuse,
            src,
            dst,
            count,
            last,
            last_stamp,
            counts,
        )
        planned, used, wasted, _skipped = counts.tolist()
        self.assertGreaterEqual(planned, 2)
        self.assertEqual(used, 1)
        self.assertEqual(wasted, 1)


if __name__ == "__main__":
    unittest.main()
