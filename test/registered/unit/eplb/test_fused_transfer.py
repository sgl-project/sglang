"""Validate replica selection and staging independently of the CUDA kernel."""

import os
import random
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.eplb import expert_location_updater, fused_transfer
from sglang.srt.eplb.fused_transfer_plan import plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@contextmanager
def _mock_nccl(world, gather):
    with (
        patch.object(fused_transfer.dist, "get_world_size", return_value=world),
        patch.object(fused_transfer.dist, "get_backend", return_value="nccl"),
        patch.object(fused_transfer.dist, "get_rank", return_value=0),
        patch.object(fused_transfer.dist, "all_gather_into_tensor", side_effect=gather),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(torch, "device", return_value=torch.device("cpu")),
        patch.object(torch.version, "hip", None),
    ):
        yield


class TestFusedTransfer(CustomTestCase):
    def test_replica_and_free_rider(self):
        # Two ranks per node. Expert 0 lives on ranks 0 and 2. Rank 3
        # must receive it only once from rank 2 and install two copies.
        old = [0, 1, 2, 3, 4, 5, 6, 7, 0, 8, 9, 10, 11, 12, 13, 14]
        new = [13, 1, 2, 3, 4, 5, 6, 7, 14, 8, 9, 10, 11, 12, 0, 0]
        p = plan(old, new, 3, 4, 2)
        self.assertEqual(p.recv_counts, [0, 0, 1, 0])
        self.assertEqual(p.incoming, [0, 0])
        self.assertEqual(p.dst, [2, 3])
        self.assertEqual(plan(old, new, 2, 4, 2).src, [0])

    def test_rank_pairs(self):
        rng = random.Random(37)
        for world in (2, 4, 8, 16):
            for ppn in (world, world // 2):
                before = list(range(3 * world)) + list(range(world))
                for i in range(15):
                    after = before.copy()
                    if i:
                        rng.shuffle(after)
                    plans = [plan(before, after, r, 4, ppn) for r in range(world)]
                    for rank, p in enumerate(plans):
                        stream = []
                        for peer, other in enumerate(plans):
                            count = other.send_counts[rank]
                            self.assertEqual(count, p.recv_counts[peer])
                            offset = sum(other.send_counts[:rank])
                            stream.extend(
                                before[peer * 4 + x]
                                for x in other.src[offset : offset + count]
                            )
                        slots = before[rank * 4 : rank * 4 + 4]
                        for dst, src in zip(p.dst, p.incoming, strict=True):
                            slots[dst] = stream[src]
                        self.assertEqual(slots, after[rank * 4 : rank * 4 + 4])
                    before = after

    def test_two_node_ep16(self):
        # Move every expert across nodes and reverse the local slot order.
        capacity = 5
        before = list(range(16 * capacity))
        after = [
            (rank ^ 8) * capacity + slot
            for rank in range(16)
            for slot in reversed(range(capacity))
        ]
        plans = [plan(before, after, r, capacity, 8) for r in range(16)]
        for rank, p in enumerate(plans):
            peer = rank ^ 8
            self.assertEqual(sum(p.send_counts), capacity)
            self.assertEqual(p.recv_counts[peer], capacity)
            src = [before[peer * capacity + i] for i in plans[peer].src]
            slots = [None] * capacity
            for dst, index in zip(p.dst, p.incoming, strict=True):
                slots[dst] = src[index]
            self.assertEqual(slots, after[rank * capacity : (rank + 1) * capacity])

    def test_two_node_pipeline_orders_buffer_reuse(self):
        # A fully idle rank issues no P2P traffic and skips the no-op layer.
        old = torch.arange(32).repeat(5, 1)
        new = old.clone()
        new[1:, [2, 20]] = old[1:, [20, 2]]
        weights = {i: [torch.empty(2, 1024, dtype=torch.int32)] for i in range(5)}
        events = []

        def exchange(p, rank, send, recv):
            self.assertEqual(send.numel(), 0)
            self.assertEqual(recv.numel(), 0)
            self.assertEqual(p.send_counts, [0] * 16)
            self.assertEqual(p.recv_counts, [0] * 16)
            events.append("exchange")
            return [SimpleNamespace(wait=lambda: events.append("wait"))]

        def copy(*args, install):
            events.append("install" if install else "pack")

        with (
            patch.object(fused_transfer.dist, "all_reduce"),
            patch.object(fused_transfer, "_exchange", exchange),
            patch.object(fused_transfer, "_indices", return_value=(None,) * 3),
            patch("sglang.kernels.ops.moe.eplb_copy_rows.eplb_copy_rows", copy),
        ):
            self.assertTrue(
                fused_transfer._run_chunk(
                    weights, old, new, range(5), 0, 8, torch.ones(1)
                )
            )
        self.assertEqual(
            events,
            ["pack", "exchange"]
            + ["pack", "exchange", "wait", "install"] * 3
            + ["wait", "install"],
        )

    def test_peer_oom_falls_back_before_exchange(self):
        old = torch.arange(32).view(1, -1)
        weights = {0: [torch.empty(2, 1024, dtype=torch.int32)]}
        with (
            patch.object(
                fused_transfer.dist,
                "all_reduce",
                side_effect=lambda ready, op: ready.zero_(),
            ),
            patch.object(fused_transfer, "_indices", return_value=(None,) * 3),
            patch.object(fused_transfer, "_exchange") as exchange,
        ):
            self.assertFalse(
                fused_transfer._run_chunk(
                    weights, old, old.flip(1), [0], 0, 8, torch.ones(1)
                )
            )
            exchange.assert_not_called()

    def test_larger_second_layer_oom_precedes_first_install(self):
        # The first local swap needs two rows in each direction, the next four.
        empty = torch.empty

        def limited_empty(shape, **kwargs):
            if shape[-2] >= 4:
                raise torch.cuda.OutOfMemoryError
            return empty(shape, **kwargs)

        for world in (8, 16):
            old = torch.arange(world * 4).repeat(2, 1)
            if world == 16:
                old[:, -1] = 0  # Exercise EP16 with replicas.
            new = old.clone()
            new[0, :2] = old[0, :2].flip(0)
            new[1, :4] = old[1, :4].flip(0)
            before = SimpleNamespace(
                ep_size=world,
                num_local_physical_experts=4,
                physical_to_logical_map_cpu=old,
            )
            after = SimpleNamespace(ep_size=world, physical_to_logical_map_cpu=new)
            weights = {i: [torch.zeros(4, 1024, dtype=torch.int32)] for i in range(2)}
            with (
                self.subTest(world=world),
                _mock_nccl(world, lambda out, local: out.copy_(local.repeat(world))),
                patch.object(torch, "empty", side_effect=limited_empty),
                patch.object(fused_transfer, "_indices", return_value=(None,) * 3),
                patch.object(fused_transfer.dist, "all_reduce") as vote,
                patch.object(fused_transfer, "_exchange") as exchange,
                patch("sglang.kernels.ops.moe.eplb_copy_rows.eplb_copy_rows") as copy,
            ):
                self.assertFalse(
                    fused_transfer.try_fused_transfer(
                        weights, before, after, [0, 1], world // 8, 0
                    )
                )
                vote.assert_called_once()
                exchange.assert_not_called()
                copy.assert_not_called()

    def test_dense_layout_and_fallback(self):
        matrix = torch.zeros((4, 32, 32), dtype=torch.int32)

        def fmt(t):
            return fused_transfer._wire_format([t], 4, t.device)

        self.assertIsNotNone(fmt(matrix))
        self.assertIsNotNone(fmt(matrix.mT))
        self.assertNotEqual(fmt(matrix), fmt(matrix.mT))
        self.assertIsNone(fmt(matrix[:, :, ::2]))
        self.assertIsNone(fmt(matrix[:, :1].expand_as(matrix)))
        self.assertIsNone(fmt(torch.empty(4, 11)))

    def test_metrics_on_one_rank_selects_stock_on_both(self):
        meta = SimpleNamespace(
            ep_size=2,
            num_local_physical_experts=4,
            physical_to_logical_map_cpu=torch.arange(8).view(1, 8),
        )
        votes = []

        def gather(out, local):
            votes.append(local[0].item())
            out.copy_(local.repeat(2))
            out[3] = int(log_here)

        with (
            envs.SGLANG_EPLB_FUSED_TRANSFER.override(True),
            _mock_nccl(2, gather),
            patch.object(
                expert_location_updater, "update_expert_weights_single_layer"
            ) as stock,
            patch.object(fused_transfer, "_exchange") as exchange,
        ):
            tensors = {0: [torch.zeros((4, 32, 32), dtype=torch.int32)]}
            for log_here in (True, False):
                with patch.dict(
                    os.environ,
                    {"SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS": str(log_here)},
                ):
                    expert_location_updater._update_expert_weights_raw(
                        tensors, meta, meta, [0], 1, 0
                    )
                self.assertEqual(stock.call_args.kwargs["log_metrics"], log_here)
            self.assertEqual(votes, [0, 1])
            self.assertEqual(stock.call_count, 2)
            exchange.assert_not_called()

    def test_rank_mismatch_precedes_peer_traffic(self):
        meta = SimpleNamespace(
            ep_size=2,
            num_local_physical_experts=4,
            physical_to_logical_map_cpu=torch.arange(8).view(1, 8),
        )

        def gather(out, local):
            out.copy_(local.repeat(2))
            out[3 + field] ^= 1

        with (
            _mock_nccl(2, gather),
            patch.object(fused_transfer, "_run_chunk") as move,
        ):
            tensors = {0: [torch.zeros((4, 32, 32), dtype=torch.int32)]}
            for field in (0, 2):
                self.assertFalse(
                    fused_transfer.try_fused_transfer(tensors, meta, meta, [0], 1, 0)
                )
            field = 1
            with self.assertRaisesRegex(RuntimeError, "disagree"):
                fused_transfer.try_fused_transfer(tensors, meta, meta, [0], 1, 0)
            move.assert_not_called()

    def test_startup_env_check_rejects_mismatch(self):
        def run_check(enabled, total):
            def reduce_sum(tensor, op):
                self.assertEqual(op, fused_transfer.dist.ReduceOp.SUM)
                self.assertEqual(tensor.item(), int(enabled))
                tensor.fill_(total)

            with (
                envs.SGLANG_EPLB_FUSED_TRANSFER.override(enabled),
                patch.object(fused_transfer.dist, "is_available", return_value=True),
                patch.object(fused_transfer.dist, "is_initialized", return_value=True),
                patch.object(fused_transfer.dist, "get_world_size", return_value=8),
                patch.object(fused_transfer.dist, "get_backend", return_value="nccl"),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(torch, "device", return_value=torch.device("cpu")),
                patch.object(
                    fused_transfer.dist, "all_reduce", side_effect=reduce_sum
                ) as reduce_call,
            ):
                fused_transfer.validate_fused_transfer_env()
                reduce_call.assert_called_once()

        run_check(False, 0)
        run_check(True, 8)
        for enabled in (False, True):
            with self.assertRaisesRegex(ValueError, "uniformly.*4/8"):
                run_check(enabled, 4)

    def test_eplb_manager_validates_fused_transfer_env_for_static_ep(self):
        from sglang.srt.eplb import eplb_manager

        recorder = SimpleNamespace(recording=True)
        for elastic_backend, should_check in ((None, True), ("mooncake", False)):
            exec_ctx = SimpleNamespace(
                moe=SimpleNamespace(
                    eplb_rebalance_layers_per_chunk=None,
                    eplb_rebalance_num_iterations=16,
                    expert_distribution_recorder_buffer_size=8,
                    elastic_ep_backend=elastic_backend,
                )
            )
            with (
                self.subTest(elastic_backend=elastic_backend),
                patch.object(eplb_manager, "get_exec", return_value=exec_ctx),
                patch.object(
                    eplb_manager,
                    "get_global_expert_distribution_recorder",
                    return_value=recorder,
                ),
                patch.object(fused_transfer, "validate_fused_transfer_env") as check,
            ):
                eplb_manager.EPLBManager(
                    model_config=None,
                    get_model=lambda: None,
                    get_expert_location_updater=lambda: None,
                    get_expert_backup_client=lambda: None,
                    get_weight_updater=lambda: None,
                )
                self.assertEqual(check.call_count, int(should_check))


if __name__ == "__main__":
    unittest.main()
