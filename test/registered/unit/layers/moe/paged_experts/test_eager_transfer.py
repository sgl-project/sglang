"""Exercise paged expert DMA fences by advancing individual streams out of order."""

import random
import re
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.paged_experts import transfer as transfer_module
from sglang.srt.layers.moe.paged_experts.budget import (
    DeviceBudgetInput,
    plan_device_budgets,
)
from sglang.srt.layers.moe.paged_experts.residency import LRUPolicy, plan_waves
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore
from sglang.srt.layers.moe.paged_experts.transfer import EagerTransfer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Stream:
    def __init__(self):
        self.work = []
        self.finished = 0

    def wait_event(self, event):
        self.work.append(event.synchronize)

    def synchronize(self):
        _Event(self).synchronize()


class _Event:
    def __init__(self, stream):
        self.stream = stream
        self.offset = len(stream.work)

    def query(self):
        return self.stream.finished >= self.offset

    def synchronize(self):
        while not self.query():
            self.stream.work[self.stream.finished]()
            self.stream.finished += 1


class _Copies:
    row_bytes = 32

    def __init__(self, slots):
        self.table = list(range(slots))
        self.main = _Stream()
        self.demand = _Stream()
        self.speculative = _Stream()
        self.initial = _Event(self.main)

    def compute(self):
        return self.main

    def record(self, stream):
        return _Event(stream)

    def copy(self, stream, expert, dst, src=None):
        def write():
            self.table[dst] = expert if src is None else self.table[src]

        stream.work.append(write)
        return self.record(stream)


class TestTransfer(CustomTestCase):
    def setUp(self):
        self.io = _Copies(3)
        self.policy = LRUPolicy(2)
        self.transfer = EagerTransfer(self.policy, 8, 1, self.io)
        self.addCleanup(self.transfer.close)

    def run_step(self, *experts):
        with self.transfer.demand():
            waves = plan_waves(self.policy.fork(), list(dict.fromkeys(experts)))
            for wave in waves:
                with self.transfer.wave(wave):

                    def read(wave=wave):
                        self.assertEqual(
                            [self.io.table[s] for s in wave.slots], wave.experts
                        )

                    self.io.main.work.append(read)

    def test_staging_fences_and_metrics(self):
        t = self.transfer
        self.assertEqual(t.prefetch([0, -1, 8, 7, 7]), 1)
        self.assertEqual(t.prefetch([7, 5]), 0)
        self.assertEqual(list(self.policy.resident), [0, 1])
        self.assertEqual(t.snapshot()["inflight_bytes"], 32)
        self.run_step(7, 1)
        self.run_step(7)
        self.assertEqual(t.prefetch([6]), 0)  # D2D still reads staging slot 2
        # Force the demand stream ahead of compute. D2D must see the staged bytes.
        self.io.demand.synchronize()
        self.assertEqual(t.prefetch([6]), 1)
        self.io.speculative.synchronize()
        self.assertEqual(t.prefetch([5]), 1)  # 6 never used
        self.run_step(7)
        t.close()
        t.close()
        stats = t.snapshot()
        self.assertEqual(stats["requested_pages"], 4)
        self.assertEqual(stats["ready_hits"], 2)
        self.assertEqual(stats["demand_misses"], 2)
        self.assertEqual(stats["demand_h2d_bytes"], 0)
        self.assertEqual(stats["prefetch_h2d_bytes"], 3 * 32)
        self.assertEqual(stats["d2d_bytes"], 32)
        self.assertEqual(stats["prefetch_used"], 1)
        self.assertEqual(stats["prefetch_unused"], 2)
        self.assertEqual(stats["prefetch_pending"], 0)
        self.assertEqual(stats["wait_events"], 2)
        self.assertEqual(stats["inflight_bytes"], 0)
        self.assertEqual(
            stats["resident_bytes"] + stats["staging_bytes"], stats["budget_bytes"]
        )
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.run_step(2)

    def test_cancelled_step_only_commits_submitted_wave(self):
        t = self.transfer
        with self.assertRaisesRegex(ValueError, "cancel"):
            with t.demand():
                waves = plan_waves(self.policy.fork(), [0, 1, 5, 6])
                with t.wave(waves[0]):
                    self.io.main.work.append(
                        lambda: self.assertEqual(self.io.table[:2], [0, 1])
                    )
                    raise ValueError("cancel")
        self.assertEqual(list(self.policy.resident), [0, 1])
        self.run_step(5, 6)
        self.io.demand.synchronize()  # writers must advance the cancelled call's readers first
        self.assertEqual(self.io.table[:2], [5, 6])
        self.assertEqual(t.snapshot()["demand_h2d_bytes"], 64)
        self.assertEqual(t.snapshot()["prefetch_submitted"], 0)

    def test_all_padding_protects_zero(self):
        self.run_step(2, 3)
        with self.transfer.demand():
            with self.transfer.wave(self.policy.fork().place([])):
                self.io.main.work.append(lambda: self.assertEqual(self.io.table[0], 2))
        self.run_step(4, 5)
        self.io.demand.synchronize()

    def test_parallel_reader_streams_and_demand_priority(self):
        t = self.transfer
        self.run_step(1)
        self.io.main = _Stream()
        self.run_step(1)
        # Simulate another request arriving while a routed call holds its lease.
        with t.demand():
            done = []
            th = threading.Thread(target=lambda: done.append(t.prefetch([7])))
            th.start()
            th.join(2)
            self.assertEqual(done, [0])
        self.run_step(5, 6)
        self.io.demand.synchronize()
        self.assertEqual(t.snapshot()["prefetch_submitted"], 0)

    def test_next_layer_prefetch_isolated_at_equal_budget(self):
        # Both layers have active=2 and staging=1. Speculating for layer B
        # while A computes must not change the owners or values of A's rows.
        io_b = _Copies(3)
        policy_b = LRUPolicy(2)
        layer_b = EagerTransfer(policy_b, 8, 1, io_b)
        self.addCleanup(layer_b.close)
        with self.transfer.demand():
            with self.transfer.wave(self.policy.fork().place([3])):
                self.assertEqual(layer_b.prefetch([3]), 1)
                self.io.main.work.append(lambda: self.assertEqual(self.io.table[0], 3))
        self.assertNotIn(3, policy_b.resident)
        with layer_b.demand():
            with layer_b.wave(policy_b.fork().place([3])):
                io_b.main.work.append(lambda: self.assertEqual(io_b.table[0], 3))
        layer_b.close()
        self.transfer.close()
        a, b = self.transfer.snapshot(), layer_b.snapshot()
        self.assertEqual(a["budget_bytes"], b["budget_bytes"])
        self.assertEqual(a["staging_bytes"], b["staging_bytes"])
        self.assertEqual((a["prefetch_h2d_bytes"], a["d2d_bytes"]), (0, 0))
        self.assertEqual((b["prefetch_h2d_bytes"], b["d2d_bytes"]), (32, 32))

    def test_worker_close_drains_paged_layers(self):
        from sglang.srt.layers.moe.paged_experts.telemetry import close_npu_paging

        second = EagerTransfer(LRUPolicy(2), 8, 1, _Copies(3))
        self.addCleanup(second.close)
        layers = [SimpleNamespace(), SimpleNamespace(quant_method=None)]
        for layer_id, transfer in enumerate((self.transfer, second)):
            executor = SimpleNamespace(transfer=transfer)
            layers.append(
                SimpleNamespace(
                    layer_id=layer_id, quant_method=SimpleNamespace(executor=executor)
                )
            )
            self.assertEqual(transfer.prefetch([5]), 1)
        self.run_step(4)
        model = SimpleNamespace(modules=lambda: iter(layers))
        close_npu_paging(model)
        close_npu_paging(model)
        for transfer in (self.transfer, second):
            stats = transfer.snapshot()
            self.assertEqual(stats["prefetch_unused"], 1)
            self.assertEqual(stats["prefetch_pending"], 0)
            self.assertEqual(stats["inflight_bytes"], 0)

    def test_partial_copy_failure_drains_and_fails_closed(self):
        def fail(stream, expert, dst, src=None):
            stream.work.append(lambda: self.io.table.__setitem__(dst, "partial"))
            raise RuntimeError("dma submission failed")

        self.io.copy = fail
        with self.assertRaisesRegex(RuntimeError, "submission failed"):
            self.transfer.prefetch([7])
        self.assertEqual(self.io.table[2], "partial")
        self.assertEqual(self.transfer.snapshot()["prefetch_submitted"], 0)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.run_step(7)

    def test_random_multistep_output_under_slot_reuse(self):
        rng = random.Random(451)
        for _ in range(100):
            self.transfer.prefetch([rng.randrange(8) for _ in range(4)])
            self.run_step(*(rng.randrange(8) for _ in range(6)))
            rng.choice(
                [self.io.main, self.io.speculative, self.io.demand]
            ).synchronize()
            stats = self.transfer.snapshot()
            self.assertLessEqual(stats["inflight_bytes"], stats["budget_bytes"])
            self.assertEqual(
                stats["prefetch_submitted"],
                stats["prefetch_used"]
                + stats["prefetch_unused"]
                + stats["prefetch_pending"],
            )


class TestTensorPages(CustomTestCase):
    def test_every_tensor_of_a_page_is_copied(self):
        # Actual torch copy_ and production page_in on CPU. torch.cpu.Stream
        # takes no device argument and its operations complete synchronously.
        class Store(HostExpertStore):
            def _alloc(self, shape, dtype):
                return torch.empty(shape, dtype=dtype)

        store = Store(
            {"weight": ((8,), torch.bfloat16), "scale": ((2,), torch.float32)}, 5
        )
        for expert in range(5):
            store.host["weight"][expert].fill_(expert + 1)
            store.host["scale"][expert].fill_(expert * 10)
        layer = SimpleNamespace(
            **{name: host[:3].clone() for name, host in store.host.items()}
        )
        policy = LRUPolicy(2)
        with patch(
            "sglang.srt.layers.moe.paged_experts.transfer._copy_streams",
            return_value=(torch.cpu.Stream(), torch.cpu.Stream()),
        ):
            transfer = EagerTransfer.for_layer(store, policy, layer, 5, 1)
        self.addCleanup(transfer.close)
        self.assertEqual(transfer.prefetch([4]), 1)
        with transfer.demand():
            for wave in plan_waves(policy.fork(), [4, 0, 3]):
                with transfer.wave(wave):
                    for expert, slot in zip(wave.experts, wave.slots):
                        for name, host in store.host.items():
                            self.assertTrue(
                                torch.equal(getattr(layer, name)[slot], host[expert])
                            )
        transfer.close()
        stats = transfer.snapshot()
        self.assertEqual(stats["page_bytes"], 24)
        self.assertEqual(
            (
                stats["prefetch_h2d_bytes"],
                stats["demand_h2d_bytes"],
                stats["d2d_bytes"],
            ),
            (24, 24, 24),
        )


class TestProfileMarkers(CustomTestCase):
    """Opt-in copy/wait markers: default off, paired keys, regex-compatible format."""

    KEY = re.compile(
        r"(?:on-demand|next-layer)/\d+/\d+/(?:demand_h2d|prefetch_h2d|promote_d2d)/\d+"
    )

    def setUp(self):
        self.io = _Copies(3)
        self.transfer = EagerTransfer(LRUPolicy(2), 8, 1, self.io)
        self.transfer.marker_base = "on-demand/0"
        self.addCleanup(self.transfer.close)

    def run_step(self, *experts):
        with self.transfer.demand():
            waves = plan_waves(
                self.transfer.policy.fork(), list(dict.fromkeys(experts))
            )
            for wave in waves:
                with self.transfer.wave(wave):
                    self.io.main.work.append(lambda wave=wave: None)

    def write_keys(self):
        return sorted(
            event._paged_writer
            for event in self.transfer._writes
            if getattr(event, "_paged_writer", None) is not None
        )

    def test_off_leaves_events_unlabeled(self):
        with patch.object(transfer_module, "MARKERS", False):
            self.run_step(3)
            self.run_step(4)
        self.assertEqual(self.write_keys(), [])

    def test_unnamed_transfer_never_labels(self):
        self.transfer.marker_base = ""
        with patch.object(transfer_module, "MARKERS", True):
            self.run_step(3)
        self.assertEqual(self.write_keys(), [])

    def test_demand_and_prefetch_kinds_with_monotonic_sequence(self):
        with patch.object(transfer_module, "MARKERS", True):
            self.run_step(3)  # a miss without staging: demand H2D
            self.assertEqual(self.transfer.prefetch([7]), 1)  # prefetch H2D
        keys = self.write_keys()
        self.assertEqual(len(keys), 2)
        for key in keys:
            self.assertRegex(key, self.KEY)
        self.assertEqual(
            [key.split("/")[3] for key in keys], ["demand_h2d", "prefetch_h2d"]
        )
        self.assertEqual([int(key.split("/")[2]) for key in keys], [1, 2])
        self.assertEqual([key.split("/")[:2] for key in keys], [["on-demand", "0"]] * 2)

    def test_write_and_wait_markers_pair_on_one_key(self):
        self.assertEqual(self.transfer.prefetch([7]), 1)
        spans = []
        with patch.object(transfer_module, "MARKERS", True), patch.object(
            transfer_module,
            "record_function",
            lambda name: spans.append(name) or _noop_record(name),
        ):
            self.run_step(7)  # staged expert: promote D2D, then the compute wait
        keys = self.write_keys()
        self.assertEqual(len(keys), 1)
        self.assertRegex(keys[0], self.KEY)
        self.assertEqual(keys[0].split("/")[3], "promote_d2d")
        self.assertEqual(
            spans,
            [
                f"paged_experts/write/{keys[0]}",
                f"paged_experts/wait/{keys[0]}",
            ],
        )


def _noop_record(name):
    from torch.profiler import record_function

    return record_function(name)


class TestDeviceBudget(CustomTestCase):
    def test_caps_whole_pages_and_marginal_load(self):
        a = DeviceBudgetInput(10, 30, 1, 2, [50, 40, 10])
        b = DeviceBudgetInput(20, 60, 1, 1, [50, 45, 5])
        # Remaining 25 bytes buy two pages on a (0.08 then 0.02 share/byte).
        # After the first page, b's better scoring 20-byte page no longer fits.
        self.assertEqual(plan_device_budgets({"a": a, "b": b}, 55), {"a": 3, "b": 1})
        self.assertEqual(plan_device_budgets({"a": a, "b": b}, 60), {"a": 2, "b": 2})
        self.assertEqual(plan_device_budgets({"a": a, "b": b}, 999), {"a": 3, "b": 3})
        with self.assertRaisesRegex(ValueError, "shared byte budget"):
            plan_device_budgets({"a": a, "b": b}, 29)

    def test_invalid_local_minimum_and_cold_device(self):
        with self.assertRaisesRegex(ValueError, "capacity"):
            plan_device_budgets({"a": DeviceBudgetInput(8, 15, 2, 1, [1, 1])}, 200)
        self.assertEqual(
            plan_device_budgets({"a": DeviceBudgetInput(8, 32, 1, 0, [1, 1])}, 200),
            {"a": 1},
        )


if __name__ == "__main__":
    unittest.main()
