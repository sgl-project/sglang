"""Validate replica selection and staging independently of the CUDA kernel."""

import os
import random
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
from sglang.srt.eplb import expert_location_updater, flash_rebalance
from sglang.srt.eplb.flash_rebalance_plan import build_rebalance_plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@contextmanager
def _mock_nccl(world, gather):
    with (
        patch.object(flash_rebalance.dist, "is_available", return_value=True),
        patch.object(flash_rebalance.dist, "is_initialized", return_value=True),
        patch.object(flash_rebalance.dist, "get_world_size", return_value=world),
        patch.object(flash_rebalance.dist, "get_backend", return_value="nccl"),
        patch.object(flash_rebalance.dist, "get_rank", return_value=0),
        patch.object(
            flash_rebalance.dist, "all_gather_into_tensor", side_effect=gather
        ),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "current_device", return_value=0),
        patch.object(torch, "device", return_value=torch.device("cpu")),
        patch.object(torch.version, "hip", None),
        patch.object(
            flash_rebalance.importlib.util, "find_spec", return_value=object()
        ),
    ):
        yield


class TestFlashRebalance(CustomTestCase):
    def test_replica_and_free_rider(self):
        # Two ranks per node. Expert 0 lives on ranks 0 and 2. Rank 3
        # must receive it only once from rank 2 and install two copies.
        old = [0, 1, 2, 3, 4, 5, 6, 7, 0, 8, 9, 10, 11, 12, 13, 14]
        new = [13, 1, 2, 3, 4, 5, 6, 7, 14, 8, 9, 10, 11, 12, 0, 0]
        p = build_rebalance_plan(old, new, 3, 4, 2)
        self.assertEqual(p.recv_counts, [0, 0, 1, 0])
        self.assertEqual(p.incoming, [0, 0])
        self.assertEqual(p.dst, [2, 3])
        self.assertEqual(build_rebalance_plan(old, new, 2, 4, 2).src, [0])

    def test_rank_pairs(self):
        rng = random.Random(37)
        for world in (2, 4, 8, 16, 32):
            for ppn in sorted({world, max(1, world // 2), min(8, world)}):
                if world % ppn:
                    continue
                before = list(range(3 * world)) + list(range(world))
                for i in range(10):
                    after = before.copy()
                    if i:
                        rng.shuffle(after)
                    plans = [
                        build_rebalance_plan(before, after, r, 4, ppn)
                        for r in range(world)
                    ]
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

    def test_four_node_ep32_with_replicas(self):
        # Four nodes x 8 ranks with replicated experts across slots.
        world, nnodes, ppn, capacity = 32, 4, 8, 6
        num_logical = 160
        num_redundant = world * capacity - num_logical
        rng = random.Random(103)
        before = list(range(num_logical)) + [
            rng.randrange(num_logical) for _ in range(num_redundant)
        ]
        after = list(range(num_logical)) + [
            rng.randrange(num_logical) for _ in range(num_redundant)
        ]
        rng.shuffle(before)
        rng.shuffle(after)

        plans = [
            build_rebalance_plan(before, after, r, capacity, ppn) for r in range(world)
        ]
        for rank, p in enumerate(plans):
            stream = []
            for peer, other in enumerate(plans):
                count = other.send_counts[rank]
                self.assertEqual(count, p.recv_counts[peer])
                offset = sum(other.send_counts[:rank])
                stream.extend(
                    before[peer * capacity + x]
                    for x in other.src[offset : offset + count]
                )
            slots = before[rank * capacity : (rank + 1) * capacity]
            for dst, src in zip(p.dst, p.incoming, strict=True):
                slots[dst] = stream[src]
            self.assertEqual(slots, after[rank * capacity : (rank + 1) * capacity])

        # Verify try_flash_rebalance accepts 4x8 EP32 and pipelines multi-layer chunks.
        old_t = torch.tensor([before, before], dtype=torch.int64)
        new_t = torch.tensor([after, after], dtype=torch.int64)
        before_meta = SimpleNamespace(
            ep_size=world,
            num_local_physical_experts=capacity,
            physical_to_logical_map_cpu=old_t,
        )
        after_meta = SimpleNamespace(ep_size=world, physical_to_logical_map_cpu=new_t)
        weights = {
            i: [torch.zeros(capacity, 1024, dtype=torch.int32)] for i in range(2)
        }
        events = []

        def exchange(p, rank, send, recv):
            events.append("exchange")
            return [SimpleNamespace(wait=lambda: events.append("wait"))]

        def copy(*args, install):
            events.append("install" if install else "pack")

        with (
            _mock_nccl(world, lambda out, local: out.copy_(local.repeat(world))),
            patch.object(flash_rebalance.dist, "all_reduce"),
            patch.object(flash_rebalance, "_exchange", exchange),
            patch.object(flash_rebalance, "_indices", return_value=(None,) * 3),
            patch("sglang.kernels.ops.moe.eplb_copy_rows.eplb_copy_rows", copy),
        ):
            self.assertTrue(
                flash_rebalance.try_flash_rebalance(
                    weights, before_meta, after_meta, [0, 1], nnodes, 0
                )
            )
        self.assertEqual(
            events,
            [
                "pack",
                "exchange",
                "pack",
                "exchange",
                "wait",
                "install",
                "wait",
                "install",
            ],
        )

    def test_pipeline_oom_falls_back_to_single_buffer(self):
        # On 4x8 EP32, if depth=2 OOMs but depth=1 fits, retry with depth=1.
        world, nnodes, capacity = 32, 4, 2
        old = torch.arange(world * capacity).repeat(2, 1)
        new = old.clone()
        new[:, [0, 16]] = old[:, [16, 0]]
        weights = {
            i: [torch.zeros(capacity, 1024, dtype=torch.int32)] for i in range(2)
        }
        empty = torch.empty
        events = []

        def no_double_buffer(shape, **kwargs):
            if len(shape) == 3 and shape[0] == 2:
                raise torch.cuda.OutOfMemoryError
            return empty(shape, **kwargs)

        def exchange(p, rank, send, recv):
            events.append("exchange")
            return [SimpleNamespace(wait=lambda: events.append("wait"))]

        def copy(*args, install):
            events.append("install" if install else "pack")

        with (
            patch.object(torch, "empty", side_effect=no_double_buffer),
            patch.object(flash_rebalance.dist, "all_reduce"),
            patch.object(flash_rebalance, "_exchange", exchange),
            patch.object(flash_rebalance, "_indices", return_value=(None,) * 3),
            patch("sglang.kernels.ops.moe.eplb_copy_rows.eplb_copy_rows", copy),
        ):
            self.assertTrue(
                flash_rebalance._run_chunk(
                    weights, old, new, [0, 1], 0, world // nnodes, torch.ones(1)
                )
            )
        self.assertEqual(
            events,
            [
                "pack",
                "exchange",
                "wait",
                "install",
                "pack",
                "exchange",
                "wait",
                "install",
            ],
        )

    def test_two_node_ep16(self):
        # Move every expert across nodes and reverse the local slot order.
        capacity = 5
        before = list(range(16 * capacity))
        after = [
            (rank ^ 8) * capacity + slot
            for rank in range(16)
            for slot in reversed(range(capacity))
        ]
        plans = [build_rebalance_plan(before, after, r, capacity, 8) for r in range(16)]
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
            patch.object(flash_rebalance.dist, "all_reduce"),
            patch.object(flash_rebalance, "_exchange", exchange),
            patch.object(flash_rebalance, "_indices", return_value=(None,) * 3),
            patch("sglang.kernels.ops.moe.eplb_copy_rows.eplb_copy_rows", copy),
        ):
            self.assertTrue(
                flash_rebalance._run_chunk(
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
                flash_rebalance.dist,
                "all_reduce",
                side_effect=lambda ready, op: ready.zero_(),
            ),
            patch.object(flash_rebalance, "_indices", return_value=(None,) * 3),
            patch.object(flash_rebalance, "_exchange") as exchange,
        ):
            self.assertFalse(
                flash_rebalance._run_chunk(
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

        for world in (8, 16, 32):
            old = torch.arange(world * 4).repeat(2, 1)
            if world >= 16:
                old[:, -1] = 0  # Exercise multi-node EP with replicas.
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
                patch.object(flash_rebalance, "_indices", return_value=(None,) * 3),
                patch.object(flash_rebalance.dist, "all_reduce") as vote,
                patch.object(flash_rebalance, "_exchange") as exchange,
                patch("sglang.kernels.ops.moe.eplb_copy_rows.eplb_copy_rows") as copy,
            ):
                self.assertFalse(
                    flash_rebalance.try_flash_rebalance(
                        weights, before, after, [0, 1], world // 8, 0
                    )
                )
                self.assertEqual(vote.call_count, 1 if world == 8 else 2)
                exchange.assert_not_called()
                copy.assert_not_called()

    def test_dense_layout_and_fallback(self):
        matrix = torch.zeros((4, 32, 32), dtype=torch.int32)

        def fmt(t):
            return flash_rebalance._wire_format([t], 4, t.device)

        self.assertIsNotNone(fmt(matrix))
        self.assertIsNotNone(fmt(matrix.mT))
        self.assertNotEqual(fmt(matrix), fmt(matrix.mT))
        self.assertIsNone(fmt(matrix[:, :, ::2]))
        self.assertIsNone(fmt(matrix[:, :1].expand_as(matrix)))
        # Non-4KiB 4-byte-aligned tensors and 1D scalars are valid;
        # sub-4-byte row widths and overlapping/aliased views are rejected.
        self.assertIsNotNone(fmt(torch.empty((4, 24, 16), dtype=torch.float32)))
        self.assertIsNotNone(fmt(torch.empty((4,), dtype=torch.int64)))
        self.assertIsNone(fmt(torch.empty((4, 11), dtype=torch.uint8)))
        self.assertIsNone(
            flash_rebalance._wire_format([matrix, matrix], 4, matrix.device)
        )

    def test_localized_domain_layout(self):
        # Domain-localized (E, D, ...) weights: contiguous banks and padded-stride banks.
        cap = 6
        bank_bytes = 4096
        contig_loc = torch.zeros(
            (2, cap, 64, bank_bytes // 64), dtype=torch.uint8
        ).transpose(0, 1)
        pad_bytes = 4096
        padded_backing = torch.zeros(
            2 * (cap * bank_bytes + pad_bytes), dtype=torch.uint8
        )
        padded_loc = padded_backing.as_strided(
            (cap, 2, 64, bank_bytes // 64),
            (bank_bytes, cap * bank_bytes + pad_bytes, bank_bytes // 64, 1),
        )
        scale_a = torch.zeros((cap, 16, 64), dtype=torch.int32).mT
        scale_b = torch.zeros((cap, 16, 32), dtype=torch.int32).mT

        tensors = [contig_loc, padded_loc, scale_a, scale_b]
        fmt = flash_rebalance._wire_format(tensors, cap, contig_loc.device)
        self.assertIsNotNone(fmt)
        self.assertEqual(len(fmt), 6)
        rows = flash_rebalance._storage_rows(tensors)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0].data_ptr(), contig_loc[:, 0].data_ptr())
        self.assertEqual(rows[1].data_ptr(), contig_loc[:, 1].data_ptr())
        self.assertEqual(rows[2].data_ptr(), padded_loc[:, 0].data_ptr())
        self.assertEqual(rows[3].data_ptr(), padded_loc[:, 1].data_ptr())

        # Overlapping domain stride (< cap * stride(0)) must be rejected.
        bad_loc = padded_backing.as_strided(
            (cap, 2, 64, bank_bytes // 64),
            (bank_bytes, (cap - 1) * bank_bytes, bank_bytes // 64, 1),
        )
        self.assertIsNone(flash_rebalance._wire_format([bad_loc], cap, bad_loc.device))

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
            _mock_nccl(2, gather),
            patch.object(
                expert_location_updater, "update_expert_weights_single_layer"
            ) as stock,
            patch.object(flash_rebalance, "_exchange") as exchange,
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
            patch.object(flash_rebalance, "_run_chunk") as move,
        ):
            tensors = {0: [torch.zeros((4, 32, 32), dtype=torch.int32)]}
            for field in (0, 2):
                self.assertFalse(
                    flash_rebalance.try_flash_rebalance(tensors, meta, meta, [0], 1, 0)
                )
            field = 1
            with self.assertRaisesRegex(RuntimeError, "disagree"):
                flash_rebalance.try_flash_rebalance(tensors, meta, meta, [0], 1, 0)
            move.assert_not_called()

    def test_auto_detection_runtime_gates(self):
        meta = SimpleNamespace(
            ep_size=8,
            num_local_physical_experts=4,
            physical_to_logical_map_cpu=torch.arange(32).view(1, 32),
        )
        tensors = {0: [torch.zeros((4, 32, 32), dtype=torch.int32)]}
        cases = [
            ("not_initialized", {"dist_init": False}, 1, [0]),
            ("gloo_backend", {"backend": "gloo"}, 1, [0]),
            ("no_cuda", {"cuda": False}, 1, [0]),
            ("rocm", {"hip": "6.3"}, 1, [0]),
            ("no_triton", {"triton": None}, 1, [0]),
            ("world_lt_2", {"world": 1}, 1, [0]),
            ("nnodes_lt_1", {}, 0, [0]),
            ("non_divisible_nnodes", {"world": 8}, 3, [0]),
            ("empty_layers", {}, 1, []),
        ]
        for name, cfg, nnodes, layers in cases:
            with (
                self.subTest(case=name),
                patch.object(flash_rebalance.dist, "is_available", return_value=True),
                patch.object(
                    flash_rebalance.dist,
                    "is_initialized",
                    return_value=cfg.get("dist_init", True),
                ),
                patch.object(
                    flash_rebalance.dist,
                    "get_world_size",
                    return_value=cfg.get("world", 8),
                ),
                patch.object(
                    flash_rebalance.dist,
                    "get_backend",
                    return_value=cfg.get("backend", "nccl"),
                ),
                patch.object(
                    torch.cuda, "is_available", return_value=cfg.get("cuda", True)
                ),
                patch.object(torch.version, "hip", cfg.get("hip", None)),
                patch.object(
                    flash_rebalance.importlib.util,
                    "find_spec",
                    return_value=cfg.get("triton", object()),
                ),
                patch.object(flash_rebalance.dist, "all_gather_into_tensor") as gather,
            ):
                self.assertFalse(
                    flash_rebalance.try_flash_rebalance(
                        tensors, meta, meta, layers, nnodes, 0
                    )
                )
                gather.assert_not_called()

    def test_missing_source_logical_expert_falls_back_to_stock(self):
        before = SimpleNamespace(
            ep_size=2,
            num_local_physical_experts=4,
            physical_to_logical_map_cpu=torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]]),
        )
        # Logical expert 99 has no source owner in `before`.
        after = SimpleNamespace(
            ep_size=2,
            num_local_physical_experts=4,
            physical_to_logical_map_cpu=torch.tensor([[99, 1, 2, 3, 4, 5, 6, 7]]),
        )
        tensors = {0: [torch.zeros((4, 32, 32), dtype=torch.int32)]}
        votes = []

        def gather(out, local):
            votes.append(local[0].item())
            out.copy_(local.repeat(2))

        with (
            _mock_nccl(2, gather),
            patch.object(flash_rebalance, "_run_chunk") as move,
        ):
            self.assertFalse(
                flash_rebalance.try_flash_rebalance(tensors, before, after, [0], 1, 0)
            )
            self.assertEqual(votes, [0])
            move.assert_not_called()

    def test_auto_dispatch_skips_elastic_ep(self):
        meta = SimpleNamespace(
            ep_size=2,
            num_local_physical_experts=4,
            physical_to_logical_map_cpu=torch.arange(8).view(1, 8),
        )
        tensors = {0: [torch.zeros((4, 32, 32), dtype=torch.int32)]}

        # Static EP automatically invokes try_flash_rebalance without any env var.
        with (
            patch.object(ElasticEPStateManager, "instance", return_value=None),
            patch.object(
                flash_rebalance, "try_flash_rebalance", return_value=True
            ) as fused_call,
            patch.object(
                expert_location_updater, "update_expert_weights_single_layer"
            ) as stock,
        ):
            out = expert_location_updater._update_expert_weights_raw(
                tensors, meta, meta, [0], 1, 0
            )
            self.assertEqual(out, {})
            fused_call.assert_called_once()
            stock.assert_not_called()

        # Elastic EP bypasses try_flash_rebalance completely.
        with (
            patch.object(ElasticEPStateManager, "instance", return_value=object()),
            patch.object(
                flash_rebalance, "try_flash_rebalance", return_value=True
            ) as fused_call,
            patch.object(
                expert_location_updater.torch.distributed,
                "get_world_size",
                return_value=2,
            ),
            patch.object(
                expert_location_updater, "update_expert_weights_single_layer"
            ) as stock,
        ):
            expert_location_updater._update_expert_weights_raw(
                tensors, meta, meta, [0], 1, 0
            )
            fused_call.assert_not_called()
            stock.assert_called_once()

    def test_disable_flash_rebalance_cli_flag_and_dispatch(self):
        import argparse

        from sglang.srt.server_args import ServerArgs

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)

        default_args = ServerArgs.from_cli_args(parser.parse_args(["--model", "dummy"]))
        self.assertFalse(default_args.disable_flash_rebalance)

        disabled_args = ServerArgs.from_cli_args(
            parser.parse_args(["--model", "dummy", "--disable-flash-rebalance"])
        )
        self.assertTrue(disabled_args.disable_flash_rebalance)

        meta = SimpleNamespace(
            ep_size=2,
            num_local_physical_experts=4,
            physical_to_logical_map_cpu=torch.arange(8).view(1, 8),
        )
        tensors = {0: [torch.zeros((4, 32, 32), dtype=torch.int32)]}
        fake_ctx = SimpleNamespace(is_config_namespace_published=lambda name: True)

        # Explicitly disabled via --disable-flash-rebalance -> passes enabled=False
        # into the collective vote and falls back cleanly to the standard updater.
        with (
            patch.object(ElasticEPStateManager, "instance", return_value=None),
            patch.object(expert_location_updater, "get_context", return_value=fake_ctx),
            patch.object(
                expert_location_updater,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(disable_flash_rebalance=True)
                ),
            ),
            patch.object(
                flash_rebalance, "try_flash_rebalance", return_value=False
            ) as fused_call,
            patch.object(
                expert_location_updater.torch.distributed,
                "get_world_size",
                return_value=2,
            ),
            patch.object(
                expert_location_updater, "update_expert_weights_single_layer"
            ) as stock,
        ):
            expert_location_updater._update_expert_weights_raw(
                tensors, meta, meta, [0], 1, 0
            )
            fused_call.assert_called_once()
            self.assertFalse(fused_call.call_args.kwargs["enabled"])
            stock.assert_called_once()

        # Default (disable_flash_rebalance=False) -> invokes FlashRebalance with enabled=True.
        with (
            patch.object(ElasticEPStateManager, "instance", return_value=None),
            patch.object(expert_location_updater, "get_context", return_value=fake_ctx),
            patch.object(
                expert_location_updater,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(disable_flash_rebalance=False)
                ),
            ),
            patch.object(
                flash_rebalance, "try_flash_rebalance", return_value=True
            ) as fused_call,
            patch.object(
                expert_location_updater, "update_expert_weights_single_layer"
            ) as stock,
        ):
            out = expert_location_updater._update_expert_weights_raw(
                tensors, meta, meta, [0], 1, 0
            )
            self.assertEqual(out, {})
            fused_call.assert_called_once()
            self.assertTrue(fused_call.call_args.kwargs["enabled"])
            stock.assert_not_called()

        # Mismatched opt-out (enabled=False on rank 0, True on rank 1) joins the
        # collective vote so both ranks fall back together without deadlocking.
        votes = []

        def gather_mismatch(out, local):
            votes.append(local[0].item())
            peer = local.clone()
            peer[0] = 1 - local[0]
            out.copy_(torch.cat([local, peer]))

        with (
            _mock_nccl(2, gather_mismatch),
            patch.object(flash_rebalance, "_run_chunk") as move,
        ):
            self.assertFalse(
                flash_rebalance.try_flash_rebalance(
                    tensors, meta, meta, [0], 1, 0, enabled=False
                )
            )
            self.assertFalse(
                flash_rebalance.try_flash_rebalance(
                    tensors, meta, meta, [0], 1, 0, enabled=True
                )
            )
            self.assertEqual(votes, [0, 1])
            move.assert_not_called()

    def test_sub_world_ep_pp_skips_world_collective(self):
        # Reproduce TP2/EP2/PP2 (world=4, ep_size=2) with stage-local layer IDs
        # [0] and [1]: every rank must return False before entering the WORLD gather.
        meta = SimpleNamespace(
            ep_size=2,
            num_local_physical_experts=4,
            physical_to_logical_map_cpu=torch.arange(8).repeat(2, 1),
        )
        tensors = {
            0: [torch.zeros((4, 32, 32), dtype=torch.int32)],
            1: [torch.zeros((4, 32, 32), dtype=torch.int32)],
        }
        with (
            patch.object(flash_rebalance.dist, "is_available", return_value=True),
            patch.object(flash_rebalance.dist, "is_initialized", return_value=True),
            patch.object(flash_rebalance.dist, "get_backend", return_value="nccl"),
            patch.object(flash_rebalance.dist, "get_world_size", return_value=4),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.version, "hip", None),
            patch.object(
                flash_rebalance.importlib.util, "find_spec", return_value=object()
            ),
            patch.object(flash_rebalance.dist, "all_gather_into_tensor") as gather,
            patch.object(flash_rebalance, "_run_chunk") as move,
        ):
            for rank, layers in ((0, [0]), (1, [0]), (2, [1]), (3, [1])):
                self.assertFalse(
                    flash_rebalance.try_flash_rebalance(
                        tensors, meta, meta, layers, 1, rank
                    )
                )
            gather.assert_not_called()
            move.assert_not_called()

    def test_explicit_p2p_batch_chunk_size_falls_back_collectively(self):
        from sglang.srt.environ import envs

        meta = SimpleNamespace(
            ep_size=2,
            num_local_physical_experts=4,
            physical_to_logical_map_cpu=torch.arange(8).view(1, 8),
        )
        tensors = {0: [torch.zeros((4, 32, 32), dtype=torch.int32)]}
        votes = []

        def gather(out, local):
            votes.append(local[0].item())
            peer = local.clone()
            peer[0] = 1
            out.copy_(torch.cat([local, peer]))

        with (
            envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE.override(1),
            _mock_nccl(2, gather),
            patch.object(flash_rebalance, "_run_chunk") as move,
        ):
            self.assertFalse(
                flash_rebalance.try_flash_rebalance(tensors, meta, meta, [0], 1, 0)
            )
            self.assertEqual(votes, [0])
            move.assert_not_called()


if __name__ == "__main__":
    unittest.main()
