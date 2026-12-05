"""Bounded migration must preserve cycles, logical coordinates and live storage."""

import tempfile
import unittest
import weakref
from collections import defaultdict
from datetime import timedelta
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.profiler import ProfilerActivity, profile
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
from sglang.srt.environ import envs
from sglang.srt.eplb import expert_location_updater as elu
from sglang.srt.eplb.expert_transfer_plan import (
    align_workspace,
    build_expert_transfer_plan,
    plan_transfer_tiles,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _weights(mapping, rank, slots, layout):
    ids = torch.tensor(mapping[rank * slots : (rank + 1) * slots])
    tensors = []
    for shape, dtype in (
        ((), torch.int64),
        ((37,), torch.bfloat16),
        ((3, 5), torch.float8_e4m3fn),
        ((2, 3, 7), torch.float32),
        ((3, 2), torch.bfloat16),
    ):
        numel = 1
        for size in shape:
            numel *= size
        # Arbitrary encodings also catch accidental casts (including FP8 NaNs).
        bits = (torch.arange(numel * dtype.itemsize)[None, :] + ids[:, None] * 17).to(
            torch.uint8
        )
        tensor = bits.view(dtype).reshape(slots, *shape)
        if shape and layout == "strided":
            storage = torch.empty(
                (*tensor.shape[:-1], tensor.shape[-1] * 2), dtype=dtype
            )
            tensor = storage[..., ::2].copy_(tensor)
        elif len(shape) >= 2 and layout == "transposed":
            tensor = tensor.transpose(-1, -2)
        elif len(shape) >= 2 and layout == "domain_strided":
            storage = torch.empty((shape[0], slots + 3, *shape[1:]), dtype=dtype)
            tensor = storage[:, :slots].transpose(0, 1).copy_(tensor)
        tensors.append(tensor)
    return tensors


def _assert_placement(weights, new, rank, slots, layout, pointers):
    expected = _weights(new, rank, slots, layout)
    for weight, wanted, pointer in zip(weights, expected, pointers):
        assert weight.data_ptr() == pointer
        assert (weight.shape, weight.stride(), weight.dtype) == (
            wanted.shape,
            wanted.stride(),
            wanted.dtype,
        )
        assert torch.equal(
            weight.contiguous().view(torch.uint8),
            wanted.contiguous().view(torch.uint8),
        ), (rank, layout, weight.shape, weight.dtype)


def _migrate(weights, old, new, rank, slots, ranks_per_node, budget):
    workspace = elu._MigrationWorkspace(budget) if budget > 0 else None
    received_bytes = 0
    batches = 0
    batch = dist.batch_isend_irecv

    def record_batch(ops):
        nonlocal received_bytes, batches
        received_bytes += sum(op.tensor.nbytes for op in ops if op.op == dist.irecv)
        batches += 1
        if budget > 0:
            # One message per direction/peer, including all compact tensors.
            assert len({(op.op, op.peer) for op in ops}) == len(ops)
            assert all(op.tensor.data_ptr() % 16 == 0 for op in ops)
            chunk_size = envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE.get()
            world_size = len(old) // slots
            chunks = {
                (
                    ((op.peer - rank) if op.op == dist.isend else (rank - op.peer))
                    % world_size
                    - 1
                )
                // chunk_size
                for op in ops
            }
            assert len(chunks) == 1
        return batch(ops)

    with envs.SGLANG_EPLB_MIGRATION_WORKSPACE_MB.override(
        256 if budget > 0 else budget
    ), patch.object(dist, "batch_isend_irecv", record_batch):
        elu.update_expert_weights_single_layer(
            routed_experts_weights=weights,
            temp_buffers=None,
            old_physical_to_logical_map=old,
            new_physical_to_logical_map=new,
            num_local_physical_experts=slots,
            num_gpu_per_node=ranks_per_node,
            rank=rank,
            world_size=len(old) // slots,
            workspace=workspace,
        )
    if workspace is not None and workspace.buffer is not None:
        assert workspace.buffer.numel() <= budget
    if budget > 0:
        plan = build_expert_transfer_plan(old, new, slots, ranks_per_node)
        payload = len(plan.ranks[rank].remote_recvs) * sum(
            t[0].numel() * t.element_size() for t in weights
        )
        # At most 15 bytes of alignment padding per tensor in each peer message.
        assert (
            payload
            <= received_bytes
            <= payload + 15 * len(weights) * batches * len(plan.ranks[rank].recv_peers)
        )
        if budget == 1 << 20:
            # A whole compact layer shares one batch for small EP.
            chunk_size = envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE.get()
            assert batches <= (len(plan.ranks) - 2 + chunk_size) // chunk_size
    return workspace


def _distributed_migrations(rank, world_size, init_method):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
        timeout=timedelta(seconds=60),
    )
    try:
        slots = 5
        initial = list(range(world_size * slots))
        local_cycle = [
            initial[start + (offset + 1) % slots]
            for start in range(0, len(initial), slots)
            for offset in range(slots)
        ]
        cross_cycle = initial[slots:] + initial[:slots]
        mixed_cycle = initial[1:] + initial[:1]
        # One recv on rank zero, followed by fanout into three destinations.
        replicas = [slots] * 3 + initial[3:]
        for layout in ("contiguous", "transposed", "strided", "domain_strided"):
            for budget in (160, 1 << 20, 0):
                # The unchanged legacy dense-transpose path sends strided P2P
                # views directly, which Gloo rejects.
                if layout == "transposed" and budget == 0:
                    continue
                for ranks_per_node in (world_size, world_size // 2):
                    weights = _weights(initial, rank, slots, layout)
                    pointers = [t.data_ptr() for t in weights]
                    old = initial
                    for new in (
                        initial,
                        local_cycle,
                        cross_cycle,
                        mixed_cycle,
                        initial,
                        replicas,
                    ):
                        _migrate(weights, old, new, rank, slots, ranks_per_node, budget)
                        _assert_placement(weights, new, rank, slots, layout, pointers)
                        old = new
        # Exactly 5% churn (2/40), with ranks 2 and 3 entirely idle. Strides
        # deliberately differ by rank: tile boundaries must still agree.
        initial = list(range(world_size * 10))
        sparse = initial.copy()
        sparse[0], sparse[10] = sparse[10], sparse[0]
        layout = "strided" if rank % 2 else "contiguous"
        weights = _weights(initial, rank, 10, layout)
        pointers = [t.data_ptr() for t in weights]
        for budget in (80, 1 << 20, 0):
            old, new = (initial, sparse) if budget != 1 << 20 else (sparse, initial)
            _migrate(weights, old, new, rank, 10, world_size, budget)
            _assert_placement(weights, new, rank, 10, layout, pointers)
        # Exercise EVERY directed distance, plus sends replicated to three peers.
        # An endpoint-dependent chunk assignment deadlocks these real exchanges.
        slots = 6
        initial = list(range(world_size * slots))
        all_peers = [
            ((dst + 1 + slot % (world_size - 1)) % world_size) * slots + slot
            for dst in range(world_size)
            for slot in range(slots)
        ]
        for chunk_size in (1, 2, 3):
            with envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE.override(chunk_size):
                for new in (all_peers, list(range(slots)) * world_size):
                    for budget in (256, 1 << 20):
                        weights = _weights(initial, rank, slots, "transposed")
                        pointers = [t.data_ptr() for t in weights]
                        _migrate(weights, initial, new, rank, slots, world_size, budget)
                        _assert_placement(
                            weights, new, rank, slots, "transposed", pointers
                        )
        # Removing an inactive peer must leave the other peers' packed byte
        # order intact. Rank 1 does no migration at all; active edges still match.
        for chunk_size in (1, 2):
            with envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE.override(chunk_size):
                for budget in (256, 1 << 20):
                    if rank == 1:
                        continue
                    weights = _weights(initial, rank, slots, "transposed")
                    pointers = [t.data_ptr() for t in weights]
                    missing = []
                    plan = build_expert_transfer_plan(
                        initial, all_peers, slots, world_size
                    )
                    expected = all_peers.copy()
                    for recv in plan.ranks[rank].remote_recvs:
                        if recv.src_rank == 1:
                            for slot in recv.dst_slots:
                                pos = rank * slots + slot
                                expected[pos] = initial[pos]
                    with patch.object(
                        ElasticEPStateManager,
                        "instance",
                        return_value=SimpleNamespace(
                            active_ranks_cpu=[True, False, True, True]
                        ),
                    ):
                        elu.update_expert_weights_single_layer(
                            weights,
                            None,
                            initial,
                            all_peers,
                            slots,
                            world_size,
                            rank,
                            world_size=world_size,
                            missing_logical_experts_info=missing,
                            workspace=elu._MigrationWorkspace(budget),
                        )
                    assert sorted(missing) == sorted(
                        recv.logical_id
                        for recv in plan.ranks[rank].remote_recvs
                        if recv.src_rank == 1
                    )
                    _assert_placement(
                        weights, expected, rank, slots, "transposed", pointers
                    )
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestExpertTransferPlan(CustomTestCase):
    def test_peer_order_and_replicated_send_capacity(self):
        old = list(range(24))
        new = [
            ((rank + 1 + slot % 3) % 4) * 6 + slot
            for rank in range(4)
            for slot in range(6)
        ]
        for placement in (new, list(range(6)) * 4):
            plan = build_expert_transfer_plan(old, placement, 6, 4)
            for src, sender in enumerate(plan.ranks):
                self.assertEqual(
                    [(s.dst_rank, s.logical_id) for s in sender.remote_sends],
                    sorted((s.dst_rank, s.logical_id) for s in sender.remote_sends),
                )
                for dst, sends in sender.send_peers:
                    recvs = dict(plan.ranks[dst].recv_peers)[src]
                    self.assertEqual(
                        [s.logical_id for s in sends], [r.logical_id for r in recvs]
                    )
                    self.assertEqual(
                        [s.logical_id for s in sends],
                        sorted(s.logical_id for s in sends),
                    )
            if placement != new:
                # Rank 0 must pack each of its six experts once PER peer.
                self.assertEqual(plan.max_staged_slots, 18)
                self.assertEqual(len(plan.ranks[0].send_slots), 6)

    def test_peer_padding_and_row_aligned_tiles(self):
        sizes = [(221, 4), (37, 2)]
        counts = [[2, 3, 5], [7, 1]]
        for budget in (160, 1024, 1 << 20):
            positions = [0, 0]
            for tiles in plan_transfer_tiles(
                sizes, 10, budget, row_sizes=[13, 1], stage_counts=counts
            ):
                for rank_counts in counts:
                    self.assertLessEqual(
                        sum(
                            align_workspace(count * (end - start) * sizes[i][1])
                            for count in rank_counts
                            for i, start, end in tiles
                        ),
                        budget,
                    )
                for i, start, end in tiles:
                    self.assertEqual(start, positions[i])
                    positions[i] = end
                    if i == 0 and budget >= 1024:
                        self.assertEqual(start % 13, 0)
                        self.assertEqual(end % 13, 0)
            self.assertEqual(positions, [221, 37])

    def test_vectorized_rectangles_and_no_tensor_scratch(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for layout, fanout in product(
                ("contiguous", "transposed", "strided", "domain_strided"), (False, True)
            ):
                with self.subTest(device=device, layout=layout, fanout=fanout):
                    storage = (
                        torch.arange(5 * 17 * 26, device=device)
                        .to(torch.uint8)
                        .view(5, 17, 26)
                    )
                    if layout == "transposed":
                        weight = storage.transpose(1, 2)
                    elif layout == "strided":
                        weight = storage[..., ::2]
                    elif layout == "domain_strided":
                        weight = storage.transpose(0, 1)
                    else:
                        weight = storage
                    slots = weight.shape[0]
                    old = list(range(slots))
                    new = old[1:] + old[:1]
                    if fanout:
                        new[1:3] = [new[0]] * 2
                    index_count = 2 * len(
                        {dst for src, dst in zip(old, new) if src != dst}
                    )
                    expected = weight[new].clone()
                    pointer = weight.data_ptr()
                    budget = 1024
                    workspace = elu._MigrationWorkspace(budget)
                    workspace.reserve(budget, weight.device)
                    allowed = {
                        weight.untyped_storage().data_ptr(),
                        workspace.buffer.untyped_storage().data_ptr(),
                    }
                    calls = defaultdict(int)

                    class WorkspaceOnly(TorchDispatchMode):
                        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                            result = func(*args, **(kwargs or {}))
                            calls[str(func)] += 1
                            for tensor in (
                                result
                                if isinstance(result, (tuple, list))
                                else [result]
                            ):
                                if isinstance(tensor, torch.Tensor):
                                    # Only the once-per-layer HOST index list may
                                    # own new storage; device indices use scratch.
                                    host_indices = (
                                        str(func) == "aten.lift_fresh.default"
                                        and tensor.device.type == "cpu"
                                        and tensor.dtype == torch.int64
                                        and tensor.numel() == index_count
                                    )
                                    assert (
                                        host_indices
                                        or tensor.untyped_storage().data_ptr()
                                        in allowed
                                    ), str(func)
                            return result

                    if device == "cuda":
                        torch.cuda.synchronize()
                        baseline = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                    with profile(
                        activities=[ProfilerActivity.CPU], profile_memory=True
                    ) as memory, WorkspaceOnly(), patch.object(
                        elu,
                        "_copy_expert_tile",
                        side_effect=AssertionError("per-expert fallback"),
                    ):
                        elu.update_expert_weights_single_layer(
                            [weight], None, old, new, slots, 1, 0, workspace=workspace
                        )
                    self.assertGreater(calls["aten.index_select.out"], 0)
                    # This matrix needs at most five rectangular tiles. Kernel
                    # count must scale with tiles, not with expert count.
                    self.assertLessEqual(calls["aten.index_select.out"], 5)
                    self.assertEqual(
                        calls["aten.index_select.out"],
                        calls["aten.index_copy_.default"],
                    )
                    self.assertEqual(weight.data_ptr(), pointer)
                    self.assertTrue(torch.equal(weight, expected))
                    if device == "cuda":
                        torch.cuda.synchronize()
                        self.assertEqual(torch.cuda.max_memory_allocated(), baseline)
                    else:
                        # Native kernels can allocate internally without a
                        # Python dispatch event. Only host index creation is
                        # allowed to have positive CPU memory attribution.
                        self.assertLessEqual(
                            sum(
                                event.cpu_memory_usage
                                for event in memory.events()
                                if event.cpu_memory_usage > 0
                            ),
                            index_count * 8,
                        )

    def test_source_priority_and_replica_fanout(self):
        # Expert 0 on ranks 0, 2, 3. Rank 1 uses same-node rank 0;
        # ranks 4..7 share ordered global sources with balanced chunks.
        old = [0, 1, 2, 3, 0, 4, 0, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        new = [0, 0] * 8
        plan = build_expert_transfer_plan(old, new, 2, 2)
        self.assertEqual(plan.ranks[0].local_copies[0].src_slot, 0)
        self.assertEqual(plan.ranks[1].remote_recvs[0].src_rank, 0)
        self.assertEqual(
            [plan.ranks[r].remote_recvs[0].src_rank for r in range(4, 8)],
            [0, 0, 2, 3],
        )
        self.assertEqual(plan.ranks[1].remote_recvs[0].dst_slots, [0, 1])
        self.assertEqual(sum(s.dst_rank == 1 for s in plan.ranks[0].remote_sends), 1)

    def test_common_tiles_obey_budget_and_cover_every_coordinate(self):
        sizes = [(37, 2), (15, 1), (42, 4)]
        for budget in (80, 167, 1 << 20):
            rounds = list(plan_transfer_tiles(sizes, 5, budget))
            positions = [0] * len(sizes)
            for tiles in rounds:
                used = 0
                for i, start, end in tiles:
                    self.assertEqual(start, positions[i])
                    self.assertGreater(end, start)
                    positions[i] = end
                    used = (used + 7) // 8 * 8 + (end - start) * sizes[i][1] * 5
                self.assertLessEqual(used, budget)
            self.assertEqual(positions, [s[0] for s in sizes])
            self.assertEqual(len(rounds) == 1, budget == 1 << 20)
        with self.assertRaisesRegex(ValueError, "one coordinate"):
            list(plan_transfer_tiles(sizes, 5, 19))

    def test_no_change_allocates_nothing(self):
        weights = _weights(list(range(5)), 0, 5, "strided")
        with (
            patch.object(elu.torch, "empty", side_effect=AssertionError("workspace")),
            patch.object(dist, "batch_isend_irecv", side_effect=AssertionError("P2P")),
        ):
            _migrate(weights, list(range(5)), list(range(5)), 0, 5, 1, 80)

    def test_local_cycles_and_workspace_reuse(self):
        old = list(range(5))
        for new in ([1, 0, 2, 3, 4], [1, 2, 3, 4, 0]):
            for layout in ("contiguous", "transposed", "strided", "domain_strided"):
                for budget in (80, 1 << 20, 0, -1):
                    with self.subTest(new=new, layout=layout, budget=budget):
                        weights = _weights(old, 0, 5, layout)
                        pointers = [t.data_ptr() for t in weights]
                        workspace = _migrate(weights, old, new, 0, 5, 1, budget)
                        _assert_placement(weights, new, 0, 5, layout, pointers)
                        if workspace is not None:
                            pointer = workspace.buffer.data_ptr()
                            # Reuse the allocation across a second layer/update.
                            elu.update_expert_weights_single_layer(
                                weights, None, new, old, 5, 1, 0, workspace=workspace
                            )
                            self.assertEqual(workspace.buffer.data_ptr(), pointer)
                            _assert_placement(weights, old, 0, 5, layout, pointers)

    def test_missing_recv_and_all_its_replicas_stay_untouched(self):
        weights = _weights(list(range(10)), 0, 5, "domain_strided")
        before = [t.clone() for t in weights]
        missing = []
        with patch.object(
            ElasticEPStateManager,
            "instance",
            return_value=SimpleNamespace(active_ranks_cpu=[True, False]),
        ):
            elu.update_expert_weights_single_layer(
                weights,
                None,
                list(range(10)),
                [5, 1, 5, 3, 5, 0, 6, 7, 8, 9],
                5,
                2,
                0,
                world_size=2,
                missing_logical_experts_info=missing,
                workspace=elu._MigrationWorkspace(80),
            )
        self.assertEqual(missing, [5])
        for actual, wanted in zip(weights, before):
            self.assertTrue(
                torch.equal(
                    actual.contiguous().view(torch.uint8),
                    wanted.contiguous().view(torch.uint8),
                )
            )

    def test_tiled_writeback_preserves_gaps_and_unrouted_storage(self):
        storage = torch.arange(2 * 8 * 3 * 14).to(torch.uint8).reshape(2, 8, 3, 14)
        weight = storage[:, :5, :, ::2].transpose(0, 1)
        pointer = weight.data_ptr()
        new = [1, 2, 3, 4, 0]
        expected = storage.clone()
        expected[:, :5, :, ::2] = storage[:, new, :, ::2]
        with patch.object(
            elu, "_copy_expert_tile", wraps=elu._copy_expert_tile
        ) as fallback:
            _migrate([weight], list(range(5)), new, 0, 5, 1, 19)
        self.assertGreater(fallback.call_count, 0)
        self.assertEqual(weight.data_ptr(), pointer)
        self.assertTrue(torch.equal(storage, expected))

    def test_npu_callback_keeps_legacy_buffer_contract(self):
        old, new = list(range(5)), [1, 2, 3, 4, 0]
        weights = _weights(old, 0, 5, "contiguous")
        pointers = [t.data_ptr() for t in weights]
        buffers = elu.create_temp_buffers(weights)
        with (
            patch.object(elu, "_is_npu", True),
            patch.object(
                elu,
                "build_expert_transfer_plan",
                side_effect=AssertionError("NPU planner"),
            ),
        ):
            elu.update_expert_weights_single_layer(weights, buffers, old, new, 5, 1, 0)
        _assert_placement(weights, new, 0, 5, "contiguous", pointers)

    def test_update_releases_workspace_after_all_layers(self):
        old, new = list(range(5)), [1, 2, 3, 4, 0]
        weights = {i: _weights(old, 0, 5, "strided") for i in range(2)}
        pointers = {i: [t.data_ptr() for t in layer] for i, layer in weights.items()}
        old_meta = SimpleNamespace(
            num_local_physical_experts=5,
            physical_to_logical_map_cpu=torch.tensor([old] * 2),
        )
        new_meta = SimpleNamespace(physical_to_logical_map_cpu=torch.tensor([new] * 2))
        allocations = []
        empty = torch.empty

        def record_empty(*args, **kwargs):
            tensor = empty(*args, **kwargs)
            allocations.append(weakref.ref(tensor))
            return tensor

        with (
            patch.object(dist, "get_world_size", return_value=1),
            patch.object(elu.torch, "empty", record_empty),
            patch.object(
                elu, "create_temp_buffers", side_effect=AssertionError("legacy scratch")
            ),
        ):
            self.assertEqual(
                elu._update_expert_weights_raw(
                    weights, old_meta, new_meta, [0, 1], 1, 0
                ),
                {},
            )
        self.assertEqual(len(allocations), 1)
        self.assertIsNone(allocations[0]())
        for i, layer in weights.items():
            _assert_placement(layer, new, 0, 5, "strided", pointers[i])

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "requires Gloo"
    )
    def test_gloo_cycles_fanout_sparse_and_dense_churn(self):
        with tempfile.TemporaryDirectory() as directory:
            with envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE.override(3):
                mp.spawn(
                    _distributed_migrations,
                    args=(4, Path(directory, "rendezvous").as_uri()),
                    nprocs=4,
                    join=True,
                )


if __name__ == "__main__":
    unittest.main()
