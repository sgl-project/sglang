"""The KT adaptive placement engine: its planner, its routing ops and its move protocol.

The protocol runs on CPU tensors here, with one rank and with two gloo ranks whose loaders stage
at different speeds. Every forward checks that each expert the slot tables map to the GPU has its
own weights in its slot, and with two ranks that both ranks read the same tables.
"""

import multiprocessing
import time
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.layers.moe import kt_adaptive_placement as kap
from sglang.srt.utils.network import get_open_port
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

_JOIN_TIMEOUT_S = 120
# Experts, GPU slots, intermediate and hidden size, MoE layers of the simulated model.
_E, _S, _I, _H, _L = 32, 6, 4, 8, 3
_FORWARDS = 2000
_PHASE_FORWARDS = 500


class _FakeSource:
    """Expert (layer, e) of rank r is filled with layer * 1000 + e + r / 2 (w13) and its negative
    (w2), so a slot's first element names the expert it holds."""

    def __init__(self, *, rank: int = 0, load_delay_s: float = 0.0):
        self.rank = rank
        self.load_delay_s = load_delay_s

    def tag(self, layer: int, expert: int) -> float:
        return layer * 1000 + expert + 0.5 * self.rank

    def load(self, *, layer, expert, w13_out, w2_out):
        time.sleep(self.load_delay_s)
        w13_out.fill_(self.tag(layer, expert))
        w2_out.fill_(-self.tag(layer, expert))


def _on_cpu():
    # torch.cpu.Stream takes no device argument; torch.compile would need a C++ toolchain.
    return (
        patch.object(kap, "create_device_stream", lambda device: torch.cpu.Stream()),
        patch.object(kap, "_route_ops", kap._route_ops_eager),
    )


def _registered_engine(source: _FakeSource, **kwargs) -> kap.PlacementEngine:
    engine = kap.PlacementEngine(source=source, **kwargs)
    for layer in range(_L):
        w13 = torch.empty(_S, 2 * _I, _H)
        w2 = torch.empty(_S, _H, _I)
        for slot in range(_S):
            source.load(layer=layer, expert=slot, w13_out=w13[slot], w2_out=w2[slot])
        engine.register_layer(layer=layer, w13=w13, w2=w2, num_experts=_E)
    return engine


def _wrong_slots(engine: kap.PlacementEngine, source: _FakeSource) -> int:
    wrong = 0
    for layer in range(_L):
        st = engine._layers[layer]
        for expert, slot in enumerate(st.slot_of.tolist()):
            if slot >= 0:
                wrong += int(st.w13[slot, 0, 0].item() != source.tag(layer, expert))
                wrong += int(st.w2[slot, 0, 0].item() != -source.tag(layer, expert))
    return wrong


def _drive(engine: kap.PlacementEngine, source: _FakeSource, on_forward=None) -> dict:
    """Routes 80% of the pairs to a hot set of _S experts that changes every _PHASE_FORWARDS
    forwards; the same seed gives every rank the same routing."""
    generator = torch.Generator().manual_seed(0)
    wrong = 0
    for forward in range(_FORWARDS):
        phase = (forward // _PHASE_FORWARDS) % 2
        hot = torch.arange(_S) + phase * _S
        for layer in range(_L):
            pick = torch.randint(0, _S, (16, 4), generator=generator)
            cold = torch.randint(0, _E, (16, 4), generator=generator)
            take_hot = torch.rand(16, 4, generator=generator) < 0.8
            engine.route(layer, torch.where(take_hot, hot[pick], cold))
        wrong += _wrong_slots(engine, source)
        if on_forward is not None:
            on_forward()
        time.sleep(0.0005)
    return dict(
        moves=engine._moves_done,
        wrong_slots=wrong,
        tables=[engine._layers[layer].logical_of_slot for layer in range(_L)],
    )


def _tp_worker(rank: int, port: int, out) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        stream_patch, route_patch = _on_cpu()
        with stream_patch, route_patch:
            source = _FakeSource(rank=rank, load_delay_s=0.003 if rank == 1 else 0.0)
            engine = _registered_engine(
                source,
                interval_s=0.02,
                min_count=1.0,
                tp_rank=rank,
                tp_size=2,
                tp_group=dist.group.WORLD,
            )
            differing = [0]

            def compare_tables():
                tables = torch.stack([engine._layers[l].slot_of for l in range(_L)])
                gathered = [torch.empty_like(tables) for _ in range(2)]
                dist.all_gather(gathered, tables)
                differing[0] += int(not torch.equal(gathered[0], gathered[1]))

            result = _drive(engine, source, on_forward=compare_tables)
            result["differing_forwards"] = differing[0]
        out.put((rank, result))
    finally:
        dist.destroy_process_group()


class TestPlanLayer(CustomTestCase):
    def test_hottest_missing_experts_replace_the_coldest_residents(self):
        score = [0.0] * 8
        score[:4] = [9.0, 1.0, 30.0, 4.0]  # GPU residents, slots 0-3
        score[4:] = [6.0, 40.0, 3.0, 14.0]
        swaps = kap._plan_layer(
            score=score,
            logical_of_slot=[0, 1, 2, 3],
            busy=set(),
            min_count=2.0,
            hysteresis=0.5,
        )
        # 40 against 1, then 14 against 4; expert 4 (6) is not among the four hottest.
        self.assertEqual(swaps, [(39.0, 1, 1, 5), (10.0, 3, 3, 7)])

    def test_a_swap_needs_the_hysteresis_margin_and_min_count(self):
        def swaps(in_score, min_count):
            return kap._plan_layer(
                score=[4.0, in_score],
                logical_of_slot=[0],
                busy=set(),
                min_count=min_count,
                hysteresis=0.5,
            )

        self.assertEqual(swaps(6.0, 1.0), [])  # exactly 1.5 times: stays
        self.assertEqual(swaps(6.5, 1.0), [(2.5, 0, 0, 1)])
        self.assertEqual(swaps(6.5, 7.0), [])

    def test_experts_of_unfinished_moves_and_filling_slots_are_left_alone(self):
        # Slot 1 is being filled (-1); expert 0 and expert 3 belong to a move in flight.
        swaps = kap._plan_layer(
            score=[1.0, 2.0, 0.0, 50.0, 40.0],
            logical_of_slot=[0, -1, 2],
            busy={0, 3},
            min_count=1.0,
            hysteresis=0.5,
        )
        self.assertEqual(swaps, [(40.0, 2, 2, 4)])


class TestRouteOps(CustomTestCase):
    def test_one_table_read_gives_each_pair_to_exactly_one_side(self):
        slot_of = torch.tensor([-1, 0, -1, 1], dtype=torch.int32)
        topk_ids = torch.tensor([[1, 2], [3, 0], [-1, -1]])  # the last row is padding
        routed_counts = torch.zeros(4)
        gpu_counts = torch.zeros(4)
        gpu_ids, cpu_ids = kap._route_ops_eager(
            slot_of, topk_ids, routed_counts, gpu_counts
        )
        self.assertEqual(gpu_ids.dtype, topk_ids.dtype)
        self.assertEqual(gpu_ids.tolist(), [[0, -1], [1, -1], [-1, -1]])
        self.assertEqual(cpu_ids.tolist(), [[-1, 2], [-1, 0], [-1, -1]])
        self.assertEqual(routed_counts.tolist(), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(gpu_counts.tolist(), [0.0, 1.0, 0.0, 1.0])


class TestPlacementEngine(CustomTestCase):
    def test_moves_follow_the_traffic_and_slots_always_hold_their_expert(self):
        source = _FakeSource()
        stream_patch, route_patch = _on_cpu()
        with stream_patch, route_patch:
            engine = _registered_engine(source, interval_s=0.02, min_count=1.0)
            result = _drive(engine, source)
        self.assertEqual(result["wrong_slots"], 0)
        # The hot set changes three times, each moving every slot of every layer; the margin
        # leaves room for a slow runner.
        self.assertGreaterEqual(result["moves"], 2 * _S * _L)

    def test_startup_stops_when_the_checkpoint_differs_from_the_loaded_slots(self):
        class _OtherSource(_FakeSource):
            def load(self, *, layer, expert, w13_out, w2_out):
                super().load(layer=layer, expert=expert, w13_out=w13_out, w2_out=w2_out)
                w2_out.add_(1.0)

        stream_patch, route_patch = _on_cpu()
        engine = kap.PlacementEngine(source=_OtherSource())
        w13 = torch.empty(_S, 2 * _I, _H)
        w2 = torch.empty(_S, _H, _I)
        for slot in range(_S):
            _FakeSource().load(layer=0, expert=slot, w13_out=w13[slot], w2_out=w2[slot])
        with stream_patch, route_patch, self.assertRaisesRegex(RuntimeError, "differs"):
            engine.register_layer(layer=0, w13=w13, w2=w2, num_experts=_E)


class TestTensorParallelAgreement(CustomTestCase):
    def test_ranks_switch_together_while_one_stages_slower(self):
        """Rank 1 stages each expert 3 ms later than rank 0. A rank that evicted or published as
        soon as its own copy was ready would read other tables than its peer at that forward."""
        context = multiprocessing.get_context("spawn")
        out = context.Queue()
        port = get_open_port()
        processes = [
            context.Process(target=_tp_worker, args=(rank, port, out))
            for rank in range(2)
        ]
        for process in processes:
            process.start()
        results = dict(out.get(timeout=_JOIN_TIMEOUT_S) for _ in processes)
        for process in processes:
            process.join(timeout=_JOIN_TIMEOUT_S)
            self.assertEqual(process.exitcode, 0)

        for rank in (0, 1):
            self.assertEqual(results[rank]["differing_forwards"], 0)
            self.assertEqual(results[rank]["wrong_slots"], 0)
            self.assertGreaterEqual(results[rank]["moves"], 2 * _S * _L)
        self.assertEqual(results[0]["moves"], results[1]["moves"])
        self.assertEqual(results[0]["tables"], results[1]["tables"])


if __name__ == "__main__":
    unittest.main()
