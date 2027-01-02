"""Packed rows and published routes must agree at every forward boundary."""

import os
import tempfile
import threading
import unittest
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from test_flash_rebalance import _mock_nccl

from sglang.srt.eplb import eplb_algorithms, eplb_manager, flash_rebalance
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    ModelConfigForExpertLocation,
)
from sglang.srt.eplb.expert_location_updater import ExpertLocationUpdater
from sglang.srt.eplb.symm_mem_transfer import (
    SymmMemPackedCommunicator,
    plan_all_packed_transfers,
    source_slots_for_dst,
)
from sglang.srt.runtime_context import get_context, get_parallel, get_resources
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


def _weights(ids):
    data = ids[:, None] * 100 + torch.arange(12)
    banks = torch.empty(2, 5, 6, dtype=torch.int64)[:, :4].transpose(0, 1)
    banks.copy_(data.view(4, 2, 6))
    return [ids.clone(), data.int().view(4, 3, 4).mT, banks]


def _stream(events, name):
    return SimpleNamespace(
        cuda_stream=0,
        wait_stream=lambda _: events.append(name),
        synchronize=lambda: events.append("sync"),
        record_event=lambda: SimpleNamespace(synchronize=lambda: events.append("done")),
    )


@contextmanager
def _runtime(config, events, world, rank=0):
    with (
        get_context().override_server_args(
            device="cpu",
            tp_size=world,
            ep_size=world,
            eplb_algorithm="deepseek",
            ep_dispatch_algorithm="dynamic",
            eplb_rebalance_num_iterations=2,
            expert_distribution_recorder_buffer_size=2,
        ),
        get_parallel().override(tp_rank=rank),
        patch.object(
            ModelConfigForExpertLocation, "from_model_config", return_value=config
        ),
        patch.object(
            torch.cuda, "current_stream", return_value=_stream(events, "compute")
        ),
        patch.object(torch.cuda, "Stream", return_value=_stream(events, "side")),
        patch.object(torch.cuda, "stream", nullcontext),
    ):
        meta = ExpertLocationMetadata.init_trivial(config, rank)
        with get_resources().override(expert_location_metadata=meta):
            yield meta


class TestAsyncRebalance(CustomTestCase):
    def test_pack_limits_and_replica_sources(self):
        old = np.tile(np.arange(8), (4, 1))
        new = old.copy()
        new[0, [0, 2, 4, 6]] = [4, 6, 0, 2]
        new[2, :2] = [1, 0]
        new[3, [0, 4]] = [4, 0]
        for rank in range(2):
            batches = plan_all_packed_transfers(old, new, range(4), rank, 4)
            self.assertEqual([b.layer_ids for b in batches], [[0, 2], [3]])
            self.assertFalse(batches[0].layers[0].contiguous)
            self.assertTrue(batches[1].layers[0].contiguous)
        chunks = plan_all_packed_transfers(old, new, range(4), 0, 4, 1)
        self.assertEqual([b.layer_ids for b in chunks], [[0], [2], [3]])

        before = np.array([0, 1, 2, 0, 3, 4])
        after = np.array([0, 1, 0, 2, 3, 0])
        sources = source_slots_for_dst(before, after, np.array([2, 5]), 2)
        self.assertEqual(sources.tolist(), [3, 0])

        pinned = [[0, 1, 2, 3, 0, 4]]
        swapped = [[0, 3, 2, 1, 0, 4]]
        for rank, send in enumerate(((0, 1, 1, 0), (0, 0, 0, 0))):
            (batch,) = plan_all_packed_transfers(pinned, swapped, [0], rank, 3)
            self.assertEqual(batch.sends, [send])

    def test_discontiguous_batches_own_their_indices(self):
        old = np.tile(np.arange(8), (2, 1))
        new = old.copy()
        new[0, [0, 2, 4, 6]] = [4, 6, 0, 2]
        new[1, [1, 3, 5, 7]] = [5, 7, 1, 3]
        first, second = plan_all_packed_transfers(old, new, [0, 1], 0, 4, 1)
        weights = [[torch.arange(4)] for _ in range(2)]
        comm = SimpleNamespace(local_views=weights[0], scatter=[None])
        first.prepare_indices(weights, comm)
        second.prepare_indices(weights, comm)
        self.assertNotEqual(first.indices.data_ptr(), second.indices.data_ptr())
        self.assertEqual(first.indices.tolist(), [0, 2, 0, 1])
        self.assertEqual(second.indices.tolist(), [1, 3, 0, 1])

    def test_storage_order_and_packed_offsets(self):
        old = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 0, 1]])
        new = torch.tensor([[4, 1, 6, 3, 0, 5, 2, 7], [3, 0, 2, 3, 4, 5, 1, 2]])
        weights, rows, buffers, batches = [], [], [], []
        for rank in range(2):
            local = old[:, rank * 4 : rank * 4 + 4]
            weights.append([_weights(ids) for ids in local])
            rows.append([flash_rebalance._storage_rows(w) for w in weights[-1]])
            buffers.append([torch.empty_like(t) for t in rows[-1][0]])
            (batch,) = plan_all_packed_transfers(old, new, [0, 1], rank, 4)
            batches.append(batch)
        for rank, batch in enumerate(batches):
            for layer, src, peer, row in batch.sends:
                for d, s in zip(buffers[peer], rows[rank][layer]):
                    d[row].copy_(s[src])
        for rank, batch in enumerate(batches):
            buf = buffers[rank]
            batch.prepare_indices(
                rows[rank], SimpleNamespace(local_views=buf, scatter=[None] * len(buf))
            )
            batch.commit(rows[rank], buf, 0)
            for layer, actual in enumerate(weights[rank]):
                expected = _weights(new[layer, rank * 4 : rank * 4 + 4])
                for dst, ref in zip(actual, expected):
                    self.assertTrue(torch.equal(dst, ref))

    def test_push_yield_commit_and_close(self):
        events = []
        config = ModelConfigForExpertLocation(2, 4)
        with _runtime(config, events, 2) as old:
            new = ExpertLocationMetadata.init_by_mapping(config, [[1, 0, 2, 3]] * 2)
            weights = {i: [torch.arange(2)] for i in range(2)}
            buf = torch.empty(2, dtype=torch.int64)
            updater = ExpertLocationUpdater()

            def push(sends, pointers, stream):
                events.append("push")
                for layer, src, peer, row in sends:
                    buf[row] = weights[layer][0][src]

            def create(template, fmt, vote):
                return SimpleNamespace(
                    fmt=fmt,
                    local_views=[buf.view(torch.int32).view(2, 2)],
                    push_packed=push,
                    barrier=barrier,
                )

            publish = old.update

            def checked_update(target, update_layer_ids):
                self.assertEqual(events[-1], 0)
                self.assertEqual(weights[update_layer_ids[0]][0].tolist(), [1, 0])
                publish(target, update_layer_ids)

            def barrier(channel):
                if channel == 0:
                    for i in weights:
                        self.assertTrue(
                            torch.equal(
                                weights[i][0], old.physical_to_logical_map_cpu[i, :2]
                            )
                        )
                events.append(channel)

            def move(**kwargs):
                return updater.update_async(weights, new, [0, 1], rank=0, **kwargs)

            with (
                _mock_nccl(2, lambda out, local: out.copy_(local.repeat(2))),
                patch.object(old, "update", checked_update),
                patch.object(SymmMemPackedCommunicator, "try_create", create),
            ):
                for nodes, flat, flag in [
                    (2, False, None),
                    (1, True, None),
                    (1, False, "CANARY"),
                    (1, False, "LOG_METRICS"),
                ]:
                    env = (
                        {"SGLANG_EXPERT_LOCATION_UPDATER_" + flag: "1"} if flag else {}
                    )
                    with (
                        patch.dict(os.environ, env),
                        self.assertRaises(StopIteration) as stop,
                    ):
                        next(move(nnodes=nodes, use_flat_topology=flat))
                    self.assertIs(stop.exception.value, False)
                gen = move(nnodes=1, on_batch_committed=events.append)
                next(gen)
                self.assertEqual(events, ["side", "push"])
                self.assertEqual(weights[0][0].tolist(), [0, 1])
                self.assertEqual(old.physical_to_logical_map_cpu[:, 0].tolist(), [0, 0])
                next(gen)
                self.assertEqual(events[2:], ["compute", 0, [0], "side", 1, "push"])
                gen.close()
                self.assertEqual(events[-1], "sync")
                self.assertEqual(weights[1][0].tolist(), [0, 1])
                self.assertEqual(old.physical_to_logical_map_cpu[:, 0].tolist(), [1, 0])
                retry = move(nnodes=1)
                next(retry)
                with self.assertRaises(StopIteration) as stop:
                    next(retry)
                self.assertIs(stop.exception.value, True)
                self.assertTrue(
                    torch.equal(
                        old.physical_to_logical_map_cpu, new.physical_to_logical_map_cpu
                    )
                )

    @contextmanager
    def _planning_manager(self, events, rank, world):
        config = ModelConfigForExpertLocation(1, 4)
        counts = torch.tensor([[[1, 3, 4, 2]]])
        recorder = SimpleNamespace(
            recording=True,
            dump_record=lambda output_mode: dict(
                logical_count=counts, average_utilization_rate_over_window=None
            ),
        )
        weights = torch.arange(4).chunk(world)[rank]
        model = SimpleNamespace(routed_experts_weights_of_layer={0: [weights]})
        updater = ExpertLocationUpdater()
        with (
            _runtime(config, events, world, rank) as meta,
            get_resources().override(expert_distribution_recorder=recorder),
            patch.object(
                eplb_manager, "get_device", return_value=SimpleNamespace(device="cuda")
            ),
            patch.object(
                torch,
                "get_device_module",
                return_value=SimpleNamespace(empty_cache=lambda: None),
            ),
        ):
            manager = eplb_manager.EPLBManager(
                model_config=config,
                get_model=lambda: model,
                get_expert_location_updater=lambda: updater,
                get_expert_backup_client=lambda: None,
                get_weight_updater=lambda: SimpleNamespace(
                    update_weights_from_disk=None
                ),
            )
            try:
                yield manager, weights, meta
            finally:
                manager.reset_generator()

    def test_planning_reset_interval_and_stock_fallback(self):
        events = []
        workers = []
        policy = eplb_algorithms.rebalance_experts

        def plan(**kwargs):
            workers.append(threading.current_thread())
            self.assertEqual(kwargs["tokens_per_expert"].device.type, "cpu")
            return policy(**kwargs)

        with (
            self._planning_manager(events, 0, 1) as (manager, weights, meta),
            patch.object(dist, "get_world_size", return_value=1),
            patch.object(eplb_algorithms, "rebalance_experts", plan),
        ):
            for steps, planned in ((3, 0), (4, 1)):
                events.clear()
                for _ in range(steps):
                    manager.on_forward_pass_end()
                manager.reset_generator()
                self.assertEqual(events, ["side", "done"])
                self.assertEqual(len(workers), planned)
                self.assertEqual(weights.tolist(), [0, 1, 2, 3])
            self.assertFalse(workers[0].is_alive())
            for _ in range(5):
                manager.on_forward_pass_end()
            self.assertIsNot(workers[-1], threading.current_thread())
            self.assertEqual(weights.tolist(), [2, 1, 3, 0])
            self.assertTrue(torch.equal(weights, meta.physical_to_logical_map_cpu[0]))
            manager.on_forward_pass_end()
            self.assertEqual(events[-1], "done")
            manager.on_forward_pass_end()
            self.assertEqual(events[-1], "side")

    def test_peer_planning_failure(self):
        """One failed plan must skip transfers on every rank for just that cycle."""
        with tempfile.TemporaryDirectory() as directory:
            fork_ranks(
                self._check_planning_failure,
                args=(f"file://{directory}/rendezvous",),
                nprocs=2,
            )

    def _check_planning_failure(self, rank, init_method):
        timeout = timedelta(seconds=30)
        dist.init_process_group(
            "gloo", rank=rank, world_size=2, init_method=init_method, timeout=timeout
        )
        try:
            cpu_group = dist.new_group(backend="gloo", timeout=timeout)
            for tp_group, expected in (
                (SimpleNamespace(cpu_group=cpu_group), cpu_group),
                (SimpleNamespace(), dist.group.WORLD),
            ):
                with (
                    self._planning_manager([], rank, 2) as (manager, weights, meta),
                    get_parallel().override(tp_group=tp_group),
                ):
                    self._run_failed_cycle(manager, rank, expected)
                    layout = meta.physical_to_logical_map_cpu[0]
                    self.assertEqual(layout.tolist(), [0, 1, 2, 3])
                    self.assertTrue(torch.equal(weights, layout.chunk(2)[rank]))
                    for _ in range(4):
                        manager.on_forward_pass_end()
                    self.assertEqual(layout.tolist(), [2, 0, 1, 3])
                    self.assertTrue(torch.equal(weights, layout.chunk(2)[rank]))
        finally:
            dist.destroy_process_group()

    def _run_failed_cycle(self, manager, rank, expected_group):
        plan_async = manager._plan_async
        all_reduce = dist.all_reduce
        plans, votes = [], []

        def observe_plan(counts):
            result = yield from plan_async(counts)
            plans.append(result)
            return result

        def vote(status, op, group):
            votes.append((group, status.item()))
            return all_reduce(status, op=op, group=group)

        failure = (
            patch.object(eplb_algorithms, "rebalance_experts", side_effect=RuntimeError)
            if rank == 0
            else nullcontext()
        )
        with (
            failure,
            patch.object(manager, "_plan_async", observe_plan),
            patch.object(dist, "all_reduce", vote),
            patch.object(eplb_manager, "get_eplb_group", return_value=dist.group.WORLD),
            patch.object(
                ExpertLocationUpdater,
                "update_async",
                side_effect=AssertionError("unexpected transfer"),
            ),
        ):
            for _ in range(5):
                manager.on_forward_pass_end()
        self.assertEqual(plans, [None])
        self.assertEqual(votes, [(expected_group, rank)])

    def test_reset_at_transfer_yield_preserves_updated_weights(self):
        events = []
        with (
            self._planning_manager(events, 0, 2) as (manager, weights, meta),
            get_parallel().override(tp_group=SimpleNamespace()),
            patch.object(dist, "is_initialized", return_value=True),
            patch.object(dist, "get_world_size", return_value=2),
            patch.object(dist, "all_reduce", side_effect=lambda *a, **kw: None),
            patch.object(eplb_manager, "get_eplb_group", return_value=None),
        ):
            buf = torch.empty(2, dtype=torch.int64)

            def push(sends, pointers, stream):
                events.append("push")
                for layer, src, peer, row in sends:
                    buf[row] = weights[src]

            def create(template, fmt, vote):
                return SimpleNamespace(
                    fmt=fmt,
                    local_views=[buf.view(torch.int32).view(2, 2)],
                    push_packed=push,
                    barrier=lambda channel: events.append(channel),
                )

            with (
                _mock_nccl(2, lambda out, local: out.copy_(local.repeat(2))),
                patch.object(SymmMemPackedCommunicator, "try_create", create),
            ):
                # Advance through the rebalance interval, async plan, and push yield.
                for _ in range(5):
                    manager.on_forward_pass_end()
                self.assertEqual(events[-1], "push")
                # Online weight update resets the generator before loading new weights.
                manager.reset_generator()
                self.assertEqual(events[-1], "sync")
                weights.copy_(torch.tensor([100, 101]))
                manager.on_forward_pass_end()
                self.assertEqual(weights.tolist(), [100, 101])
                self.assertEqual(
                    meta.physical_to_logical_map_cpu[0].tolist(), [0, 1, 2, 3]
                )


if __name__ == "__main__":
    unittest.main()
