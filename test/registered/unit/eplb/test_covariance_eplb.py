"""Covariance placements preserve slot identity and logical history across EP ranks."""

import math
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.eplb import eplb_algorithms, eplb_manager
from sglang.srt.eplb.eplb_algorithms import covariance
from sglang.srt.eplb.eplb_algorithms.covariance_swap import swap_experts
from sglang.srt.eplb.eplb_manager import EPLBManager
from sglang.srt.eplb.expert_distribution import (
    ExpertDistributionRecorder,
    _CircularBuffer,
    should_advance_eplb_counter,
    should_record_forward_pass,
)
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    ModelConfigForExpertLocation,
)
from sglang.srt.eplb.expert_location_updater import ExpertLocationUpdater
from sglang.srt.layers.moe import MoeA2ABackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_context,
    get_device,
    get_flags,
    get_parallel,
    get_resources,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _solve(window, old):
    experts = window.shape[-1]
    return eplb_algorithms.rebalance_experts(
        tokens_per_expert=window,
        num_physical_experts=experts,
        num_local_physical_experts=experts // 2,
        num_groups=None,
        num_nodes=1,
        algorithm=eplb_algorithms.EplbAlgorithm.covariance,
        prev_physical_to_logical_map=old,
    )[0]


def _config(**overrides):
    fields = dict(
        device="cpu",
        tp_size=2,
        ep_size=2,
        enable_eplb=True,
        eplb_algorithm="covariance",
        ep_dispatch_algorithm="static",
        expert_distribution_recorder_mode="stat",
        expert_distribution_recorder_buffer_size=8,
        eplb_rebalance_num_iterations=2,
        eplb_rebalance_layers_per_chunk=1,
        expert_balancedness_report_mode="server_log",
        eplb_min_rebalancing_utilization_threshold=0.0,
    )
    return get_context().override_server_args(**(fields | overrides))


_batch = partial(
    ForwardBatch,
    input_ids=None,
    req_pool_indices=None,
    seq_lens=None,
    out_cache_loc=None,
    seq_lens_sum=0,
)


def _run_rank(rank, url, window, old, expected):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2)
    try:
        with (
            _config(attn_dp_size=2),
            get_parallel().override(tp_rank=rank, attn_dp_rank=rank),
        ):
            for layers in (len(old), 1, 0):
                actual = _solve(window[:, :layers], old[:layers])
                assert torch.equal(actual, expected[:layers])
            _check_async_shards(rank, window, old, expected)
            _run_manager(rank)
    finally:
        dist.destroy_process_group()


@contextmanager
def _async_manager(window, old, rank=0):
    config = ModelConfigForExpertLocation(*old.shape)
    recorder = SimpleNamespace(recording=True, snapshot_logical_count=lambda: window)
    done = threading.Event()
    stream = SimpleNamespace(
        wait_stream=lambda _: done.clear(),
        record_event=lambda: SimpleNamespace(synchronize=done.set),
    )
    workers = []
    load_gram = covariance._load_gram

    def check_api(frame, event, arg):
        if event == "call":
            module = frame.f_globals.get("__name__", "")
            assert not module.startswith(("torch.cuda", "torch.distributed")), module

    def checked_gram(counts, *args):
        assert done.is_set()
        workers.append((threading.current_thread(), counts))
        return load_gram(counts, *args)

    planner = partial(
        ThreadPoolExecutor, initializer=sys.setprofile, initargs=(check_api,)
    )
    with (
        patch.object(
            ModelConfigForExpertLocation, "from_model_config", return_value=config
        ),
        patch.object(eplb_manager, "ThreadPoolExecutor", planner),
        patch.object(covariance, "_load_gram", checked_gram),
        patch.object(torch.cuda, "Stream", return_value=stream),
        patch.object(torch.cuda, "current_stream", torch.cpu.current_stream),
        patch.object(torch.cuda, "stream", nullcontext),
        get_resources().override(
            expert_location_metadata=ExpertLocationMetadata.init_by_mapping(
                config, old, rank
            ),
            expert_distribution_recorder=recorder,
        ),
    ):
        manager = EPLBManager(
            model_config=config,
            get_model=lambda: None,
            get_expert_location_updater=lambda: None,
            get_expert_backup_client=lambda: None,
            get_weight_updater=lambda: None,
        )
        try:
            yield manager, done, workers
        finally:
            manager.reset_generator()


def _finish_plan(manager, window):
    plan = manager._plan_covariance_async(window)
    next(plan)
    next(plan)
    try:
        next(plan)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("Planning must yield exactly twice")


def _check_async_shards(rank, window, old, expected):
    cpu_group = dist.new_group(backend="gloo")
    all_gather = dist.all_gather
    all_reduce = dist.all_reduce
    forward = threading.current_thread()
    groups = []
    votes = []

    def vote(ok, op, group):
        assert threading.current_thread() is forward
        assert ok.device.type == "cpu" and op == dist.ReduceOp.MIN
        votes.append((group, ok.item()))
        return all_reduce(ok, op=op, group=group)

    def gather(outputs, local, group):
        assert threading.current_thread() is forward
        assert local.device.type == "cpu" and local.dtype == torch.int64
        groups.append(group)
        return all_gather(outputs, local, group=group)

    with (
        get_parallel().override(tp_group=SimpleNamespace(cpu_group=cpu_group)),
        patch.object(dist, "all_gather", gather),
        patch.object(dist, "all_reduce", vote),
        _async_manager(window, old, rank) as (manager, _, workers),
    ):
        # A single failed shard must abort both ranks before either enters gather.
        failure = patch.object(
            covariance._Shard,
            "solve_local_layers",
            side_effect=RuntimeError("failed shard"),
        )
        with (
            failure if rank == 0 else nullcontext(),
            patch.object(
                dist, "all_gather", side_effect=AssertionError("unexpected gather")
            ),
        ):
            assert _finish_plan(manager, window) is None
        assert votes == [(cpu_group, rank)]

        result = _finish_plan(manager, window)
        worker, host = workers[-1]
        assert worker is not forward
        assert torch.equal(host, window[:, rank::2])
        assert torch.equal(result.physical_to_logical_map, expected)
        assert torch.equal(result.physical_to_logical_map_cpu, expected)
        inverse = expected.argsort(-1)
        assert torch.equal(result.logical_to_all_physical_map_cpu[..., 0], inverse)
        assert torch.equal(result.logical_to_rank_dispatch_physical_map, inverse)
        assert torch.all(result.logical_to_all_physical_map_num_valid == 1)
        with get_parallel().override(tp_group=None):
            assert _finish_plan(manager, torch.zeros_like(window[0])) is None
        assert groups == [cpu_group, None]
        assert votes[-1] == (None, 1)


def _run_manager(rank):
    config = ModelConfigForExpertLocation(3, 4)
    with (
        patch.object(
            ModelConfigForExpertLocation, "from_model_config", return_value=config
        ),
        patch("sglang.srt.eplb.expert_distribution.get_device", return_value="cpu"),
        patch.object(
            torch,
            "get_device_module",
            return_value=SimpleNamespace(empty_cache=lambda: None),
        ),
    ):
        meta = ExpertLocationMetadata.init_trivial(config, rank)
        recorder = ExpertDistributionRecorder.init_new(meta, rank)
        with get_resources().override(
            expert_location_metadata=meta, expert_distribution_recorder=recorder
        ):
            _run_cutovers(rank, config, meta, recorder)


def _run_cutovers(rank, config, meta, recorder):
    slots = slice(rank * 2, rank * 2 + 2)
    weights = {i: [torch.arange(4)[slots].clone()] for i in range(3)}
    model = SimpleNamespace(routed_experts_weights_of_layer=weights)
    updater = ExpertLocationUpdater()
    manager = EPLBManager(
        model_config=config,
        get_model=lambda: model,
        get_expert_location_updater=lambda: updater,
        get_expert_backup_client=lambda: None,
        get_weight_updater=lambda: SimpleNamespace(update_weights_from_disk=None),
    )
    cached, _ = meta.mega_gate_maps("static")
    normal = _batch(ForwardMode.DECODE, 8, original_global_num_tokens_cpu=[8, 8])
    history = torch.zeros(8, 3, 4, dtype=torch.int32)
    for step in range(6):
        history[step, [0, 2], 2 * (step % 2) : 2 * (step % 2) + 2] = step + 1
        physical = history[step].gather(1, meta.physical_to_logical_map)
        with recorder.with_forward_pass(step, normal):
            for layer in range(3):
                with recorder.with_current_layer(layer):
                    row = recorder.get_current_pass_local_count_buffer(
                        num_experts=4, ep_rank=rank, ep_size=2
                    )
                    row.add_(physical[layer, slots])
        if step == 3:
            # The new sample spans both layouts until the second chunk commits.
            assert torch.equal(recorder.snapshot_logical_count(), history)
        if should_advance_eplb_counter(normal):
            manager.on_forward_pass_end()
        if step == 1:
            # A replay can still write the captured row while a cutover is pending.
            mode = ForwardMode.DECODE if rank == 0 else ForwardMode.IDLE
            drain = _batch(mode, 1 - rank, original_global_num_tokens_cpu=[1, 0])
            with recorder.with_forward_pass(-1, drain):
                row.add_(1)
            if should_advance_eplb_counter(drain):
                manager.on_forward_pass_end()
            assert meta.physical_to_logical_map[0].tolist() == [0, 1, 2, 3]
        assert torch.equal(recorder.snapshot_logical_count(), history)
        if step == 2:
            assert meta.physical_to_logical_map.tolist() == [
                [2, 1, 0, 3],
                [0, 1, 2, 3],
                [0, 1, 2, 3],
            ]
        if step == 3:
            installed = meta.physical_to_logical_map._version

    target = torch.tensor([[2, 1, 0, 3], [0, 1, 2, 3], [2, 1, 0, 3]])
    assert torch.equal(meta.physical_to_logical_map, target)
    assert torch.equal(cached[..., 0], target.argsort(1))
    assert meta.physical_to_logical_map._version == installed
    for layer in weights:
        assert torch.equal(weights[layer][0], target[layer, slots])
    output = recorder.dump_record("object")
    assert output["average_utilization_rate_over_window"] > 0
    assert torch.equal(output["logical_count"], history)
    assert not recorder.snapshot_logical_count().any()


class TestCovarianceEPLB(CustomTestCase):
    def setUp(self):
        self.enterContext(_config(attn_dp_size=2))

    def _check_pass(self, batch, active):
        self.assertIs(should_record_forward_pass(batch), active)
        self.assertIs(should_advance_eplb_counter(batch), active)

    def test_dp_decode_drain(self):
        """Active and idle ranks must agree before and after MAX_LEN padding."""
        with _config(tp_size=8, ep_size=8, attn_dp_size=4):
            for counts, active in (
                ([25, 0, 0, 0], False),
                ([32, 31, 0, 0], False),
                ([32, 32, 0, 0], True),
                ([64, 64, 0, 0], True),
            ):
                for size in counts:
                    mode = ForwardMode.DECODE if size else ForwardMode.IDLE
                    batch = _batch(mode, size, original_global_num_tokens_cpu=counts)
                    batch.global_num_tokens_cpu = counts
                    self._check_pass(batch, active)
                    batch.global_num_tokens_cpu = [max(counts)] * 4
                    self._check_pass(batch, active)

    def test_dp_local_counts_and_prefill(self):
        with _config(attn_dp_size=2):
            for mode, size in ((ForwardMode.DECODE, 1), (ForwardMode.IDLE, 0)):
                batch = _batch(mode, size)
                self._check_pass(batch, True)
                batch.original_global_num_tokens_cpu = [size]
                self._check_pass(batch, True)
                batch.original_global_num_tokens_cpu = [1, 0]
                batch.is_extend_in_batch = True
                self._check_pass(batch, True)

    def test_tp_decode_drain(self):
        with _config():
            self._check_pass(None, True)
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                self._check_pass(_batch(mode, 1), False)
                self._check_pass(_batch(mode, 16), True)
                self._check_pass(_batch(mode, 16, _original_batch_size=1), False)
            for mode in (
                ForwardMode.EXTEND,
                ForwardMode.MIXED,
                ForwardMode.DLLM_EXTEND,
            ):
                self._check_pass(_batch(mode, 1), True)
            self._check_pass(_batch(ForwardMode.IDLE, 16), False)
            self._check_pass(_batch(ForwardMode.DECODE, None), True)
        with _config(eplb_algorithm="deepseek"):
            self._check_pass(_batch(ForwardMode.DECODE, 1), True)

    def test_tile_cost_and_partial_window(self):
        ring = _CircularBuffer((2, 3), 256, torch.int32, "cpu")
        for _ in range(32):
            ring.append(torch.tensor([[16, 17, 0], [0, 0, 0]]))
            ring.append(torch.tensor([[0, 0, 1], [0, 0, 0]]))
        self.assertFalse(ring.get_all()[64:].any())
        for backend, tp, replicas, cost in (
            (MoeA2ABackend.MEGAMOE, 8, 1, [2, 3, 0]),
            (MoeA2ABackend.NONE, 1, 1, [2, 2, 0]),
            (MoeA2ABackend.NONE, 8, 8, [2, 2, 0]),
        ):
            with (
                _config(tp_size=tp, ep_size=tp),
                get_flags().moe.override(a2a_backend=backend),
            ):
                window = ring.get_all() * replicas
                gram, threshold = covariance._load_gram(
                    window, 2, 2, slice(None), covariance._tile_size()
                )
            p = torch.tensor(cost)
            expected = torch.outer(p, p) / sum(cost)
            expected[2, 2] = 2
            torch.testing.assert_close(gram[0], expected * (4 / (sum(cost) + 2)))
            self.assertFalse(gram[1].any())
            self.assertEqual(threshold.tolist(), [-2 / (3 * math.sqrt(64)), -2 / 3])

    def test_tied_swaps_and_strict_cutoff(self):
        gram = np.zeros((4, 4), dtype=np.float32)
        gram[0, 1] = gram[1, 0] = gram[2, 3] = gram[3, 2] = 1
        cost = gram.reshape(4, 2, 2).sum(2)
        ranks = np.array([0, 0, 1, 1])
        solvers = [swap_experts]
        if not isinstance(swap_experts, FunctionType):
            solvers.append(swap_experts.py_func)
        for solve in solvers:
            for cutoff, expected in ((-2.0, ranks), (-1.9, [1, 0, 0, 1])):
                result = solve(gram, cost.copy(), ranks.copy(), cutoff)
                np.testing.assert_array_equal(result, expected)
            # The float32 delta is strictly below the float64 cutoff.
            result = solve(gram * 0.05, cost * 0.05, ranks.copy(), -0.1)
            np.testing.assert_array_equal(result, [1, 0, 0, 1])

    def test_coactivation_and_stationary_slots(self):
        old = torch.tensor([[1, 0, 3, 2]])
        window = torch.tensor([[[32, 32, 0, 0]], [[0, 0, 32, 32]]])
        target = _solve(window, old)
        self.assertEqual(target.tolist(), [[1, 2, 3, 0]])
        self.assertTrue(torch.equal(_solve(window, target), target))
        noisy = torch.full((64, 1, 4), 32)
        noisy[0, 0, :2] += 1
        self.assertTrue(torch.equal(_solve(noisy, old), old))

    def test_unsupported_config(self):
        for fields, message in (
            ({"ep_num_redundant_experts": 2}, "redundant"),
            ({"expert_distribution_recorder_mode": "stat_approx"}, "stat"),
            ({"expert_distribution_recorder_buffer_size": -1}, "positive"),
            ({"nnodes": 2}, "group"),
            ({"ep_size": 3}, "divisible"),
        ):
            with (
                self.subTest(fields=fields),
                _config(**fields),
                patch.object(
                    ModelConfigForExpertLocation,
                    "from_model_config",
                    return_value=ModelConfigForExpertLocation(1, 4),
                ),
                self.assertRaisesRegex(ValueError, message),
            ):
                ExpertLocationMetadata.init_trivial(None, 0)

    def test_async_noop_and_reset(self):
        """Reset must finish the copy or join the solver before the next window."""
        old = torch.tensor([[1, 0, 3, 2]])
        window = torch.tensor([[[32, 32, 0, 0]], [[0, 0, 32, 32]]])
        expected = _solve(window, old)
        with (
            _config(ep_dispatch_algorithm="dynamic"),
            _async_manager(window, old) as (manager, done, workers),
            get_device().override(device="cuda"),
        ):
            for steps, planned in ((2, 0), (3, 1)):
                for _ in range(steps):
                    manager.on_forward_pass_end()
                self.assertEqual(done.is_set(), steps == 3)
                previous = manager._main_generator
                manager.reset_generator()
                self.assertTrue(done.is_set())
                self.assertRaises(StopIteration, next, previous)
                self.assertEqual(len(workers), planned)
            ((worker, _),) = workers
            self.assertFalse(worker.is_alive())
            self.assertIsNone(_finish_plan(manager, torch.zeros_like(window)))
            result = _finish_plan(manager, window)
            self.assertTrue(torch.equal(result.physical_to_logical_map, expected))

    def test_sharded_solve_and_chunked_cutovers(self):
        gen = torch.Generator().manual_seed(7)
        old = torch.stack([torch.randperm(8, generator=gen) for _ in range(5)])
        window = torch.randint(0, 2, (32, 5, 8), generator=gen) * 10000003
        expected = _solve(window, old)
        self.assertTrue((expected != old).any())
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, GLOO_SOCKET_IFNAME="lo"),
        ):
            url = Path(directory, "rendezvous").as_uri()
            fork_ranks(_run_rank, args=(url, window, old, expected), nprocs=2)


if __name__ == "__main__":
    unittest.main()
