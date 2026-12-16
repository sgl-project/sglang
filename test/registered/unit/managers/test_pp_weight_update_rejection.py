"""A pipeline stage that holds no expert block must refuse with the others."""

import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed import parallel_state
from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqInput,
    PluginWeightUpdateReqInput,
    UpdateWeightFromDiskReqInput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import weight_updater as wu
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
    gather_pp_weight_update_rejection,
    stage_weight_update_rejection,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

REASON = "Online weight updates are not supported for this MXFP4 expert block"
OWN_REASON = "Online weight updates are not supported while the weight cache is active"

try:
    from sglang.srt.hardware_backend.mlx.model_runner_stub import (
        _DummyModel as MlxStubModel,
    )
except ModuleNotFoundError:
    # That module imports mlx.core, so a CPU host gets its class body verbatim
    # (hardware_backend/mlx/model_runner_stub.py:84-90).
    class MlxStubModel:
        """Minimal stand-in so that `inspect.signature(model.forward)` and
        `getattr(model, ...)` calls in ModelRunner.__init__ don't crash."""

        @staticmethod
        def forward():
            pass


def _request():
    return UpdateWeightFromDiskReqInput(model_path="unused", load_format="auto")


def _published_launch(**fields):
    """The gather reads the launch's join mode, which only a published config carries."""
    return get_context().override_server_args(**fields)


def _module(*, marked=False):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
    if marked:
        model[0]._derived_weight_cache_error = REASON
    return model


class _Runner:
    """A model runner with no model-owned derived-weight constraint of its own."""

    def __init__(self, own_reason=None):
        self.writes = []
        self.weight_updater = SimpleNamespace(
            load_rejection=lambda op: own_reason,
            update_weights_from_disk=self._update_weights_from_disk,
        )

    def _update_weights_from_disk(self, model_path, load_format, **kwargs):
        self.writes.append("w")
        return True, "Succeeded to update model weights."


class TestStageRejection(CustomTestCase):
    """What one stage's own model publishes, before any gather."""

    @staticmethod
    def _worker(model):
        return SimpleNamespace(
            model_runner=SimpleNamespace(model=model), weight_update_runners=lambda: []
        )

    def test_a_marked_model_yields_its_reason(self):
        self.assertEqual(
            stage_weight_update_rejection(self._worker(_module(marked=True))), REASON
        )

    def test_a_clean_model_yields_none(self):
        self.assertIsNone(stage_weight_update_rejection(self._worker(_module())))

    def test_the_mlx_stub_model_yields_none_instead_of_raising(self):
        # _DummyModel is a bare class: walking .modules() on it raises.
        self.assertIsNone(stage_weight_update_rejection(self._worker(MlxStubModel())))

    def test_a_worker_without_a_model_runner_yields_none(self):
        self.assertIsNone(stage_weight_update_rejection(SimpleNamespace()))
        self.assertIsNone(stage_weight_update_rejection(None))


class TestSchedulerWiring(CustomTestCase):
    """Scheduler.init_weight_updater must pass the gathered reason on."""

    @staticmethod
    def _init(tp_worker, pp_group):
        scheduler = SimpleNamespace(
            tp_worker=tp_worker,
            draft_worker=None,
            memory_saver_adapter=None,
            flush_cache=lambda **kwargs: True,
            is_fully_idle=lambda **kwargs: True,
            metrics_collector=None,
        )
        with (
            _published_launch(pp_size=pp_group.world_size),
            get_parallel().override(
                tp_group=SimpleNamespace(cpu_group=None, world_size=1),
                pp_group=pp_group,
            ),
        ):
            Scheduler.init_weight_updater(scheduler)
        return scheduler.weight_updater

    def test_a_dense_stage_refuses_with_the_gathered_reason(self):
        worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=_module(marked=True)),
            weight_update_runners=lambda: [],
        )
        calls = []
        group = SimpleNamespace(
            world_size=2,
            all_gather_object=lambda obj: (calls.append(obj), [obj, None])[1],
        )
        manager = self._init(worker, group)
        # The gather must carry this stage's own reason, not a made-up one.
        self.assertEqual(calls, [REASON])
        self.assertEqual(manager.pp_weight_update_rejection, REASON)
        output = manager.update_weights_from_disk(_request())
        self.assertFalse(output.success)
        self.assertEqual(output.message, REASON)

    def test_an_mlx_stage_starts_and_shares_nothing(self):
        worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=MlxStubModel()),
            weight_update_runners=lambda: [],
        )
        manager = self._init(worker, SimpleNamespace(world_size=1))
        self.assertIsNone(manager.pp_weight_update_rejection)


class TestSharedPpRejection(CustomTestCase):
    def _manager(self, *, pp_rejection, runner):
        with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
            return SchedulerWeightUpdaterManager(
                tp_worker=SimpleNamespace(
                    model_runner=runner,
                    weight_update_runners=lambda: [("target", runner)],
                ),
                draft_worker=None,
                memory_saver_adapter=None,
                flush_cache=lambda **kwargs: True,
                is_fully_idle=lambda **kwargs: True,
                scheduler=SimpleNamespace(
                    wait_for_launched_forward=lambda: None,
                    record_weight_version_change=lambda new_version: None,
                ),
                pp_weight_update_rejection=pp_rejection,
            )

    def test_a_dense_stage_refuses_with_the_reason_another_stage_reported(self):
        runner = _Runner()
        output = self._manager(
            pp_rejection=REASON, runner=runner
        ).update_weights_from_disk(_request())
        self.assertFalse(output.success)
        self.assertEqual(output.message, REASON)
        self.assertEqual(runner.writes, [])

    def test_the_stages_own_reason_wins_over_the_shared_one(self):
        manager = self._manager(pp_rejection=REASON, runner=_Runner(OWN_REASON))
        self.assertEqual(
            manager._weight_update_error("update_weights_from_disk"), OWN_REASON
        )

    def test_without_a_shared_reason_the_same_stage_writes(self):
        runner = _Runner()
        output = self._manager(
            pp_rejection=None, runner=runner
        ).update_weights_from_disk(_request())
        self.assertTrue(output.success)
        self.assertEqual(runner.writes, ["w"])

    def test_a_single_stage_needs_no_collective(self):
        with _published_launch():
            self.assertIsNone(gather_pp_weight_update_rejection(None, None))
            self.assertEqual(
                gather_pp_weight_update_rejection(
                    SimpleNamespace(world_size=1), REASON
                ),
                REASON,
            )


@contextmanager
def _one_rank_gloo(directory):
    dist.init_process_group(
        backend="gloo",
        init_method=(Path(directory) / "single").as_uri(),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=60),
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


class TestDraftOnlyIgnoresSharedTargetRejection(CustomTestCase):
    """The shared refusal is derived from the target model, so only a request
    that selects the target inherits it."""

    @staticmethod
    def _runner(role, writes):
        return SimpleNamespace(
            weight_updater=SimpleNamespace(
                load_rejection=lambda op: None,
                begin_weight_update=lambda: writes.append(f"{role}_restored"),
            )
        )

    @contextmanager
    def _manager(self, *, pp_rejection, draft_error=None):
        writes = []
        target = self._runner("target", writes)
        draft = self._runner("draft", writes)
        draft_worker = SimpleNamespace(
            _draft_weight_update_error=draft_error,
            weight_update_runners=lambda: [("draft", draft)],
        )
        with get_parallel().override(
            tp_group=SimpleNamespace(cpu_group=None, world_size=1),
            tp_size=1,
            tp_rank=0,
            attn_dp_enabled=False,
        ):
            manager = SchedulerWeightUpdaterManager(
                tp_worker=SimpleNamespace(
                    model_runner=target,
                    weight_update_runners=lambda: [("target", target)],
                ),
                draft_worker=draft_worker,
                memory_saver_adapter=None,
                flush_cache=lambda **kwargs: True,
                is_fully_idle=lambda **kwargs: True,
                scheduler=SimpleNamespace(
                    wait_for_launched_forward=lambda: None,
                    record_weight_version_change=lambda new_version: None,
                ),
                pp_weight_update_rejection=pp_rejection,
            )
            yield manager, writes

    def test_a_draft_only_begin_ignores_the_shared_target_refusal(self):
        with self._manager(pp_rejection=REASON) as (manager, writes):
            output = manager.begin_weight_update(
                BeginWeightUpdateReqInput(selector="draft")
            )
        self.assertTrue(output.success, output.message)
        self.assertEqual(writes, ["draft_restored"])

    def test_a_target_begin_still_refuses_with_the_shared_reason(self):
        for selector in ("all", "target"):
            with self.subTest(selector=selector):
                with self._manager(pp_rejection=REASON) as (manager, writes):
                    output = manager.begin_weight_update(
                        BeginWeightUpdateReqInput(selector=selector)
                    )
                self.assertFalse(output.success)
                self.assertEqual(output.message, REASON)
                self.assertEqual(writes, [])

    def test_a_draft_only_begin_keeps_the_drafts_own_refusal(self):
        with self._manager(pp_rejection=REASON, draft_error=OWN_REASON) as (
            manager,
            writes,
        ):
            output = manager.begin_weight_update(
                BeginWeightUpdateReqInput(selector="draft")
            )
        self.assertFalse(output.success)
        self.assertEqual(output.message, OWN_REASON)
        self.assertEqual(writes, [])

    def test_a_draft_only_plugin_update_ignores_the_shared_target_refusal(self):
        calls = []
        handler = lambda context, payload: (calls.append(context), [])[1]
        with self._manager(pp_rejection=REASON) as (manager, writes):
            manager._session = wu._WeightUpdateSession(selector="draft")
            with (
                tempfile.TemporaryDirectory() as tmp,
                _one_rank_gloo(tmp),
                patch.object(
                    wu,
                    "current_platform",
                    SimpleNamespace(
                        get_weight_update_handlers=lambda: {"test": handler}
                    ),
                ),
            ):
                output = manager.plugin_weight_update(
                    PluginWeightUpdateReqInput(handler="test", selector="draft")
                )
        self.assertTrue(output.success, output.message)
        self.assertEqual(len(calls), 1)
        self.assertEqual([role for role, _ in calls[0].runners], ["draft"])

    def test_a_target_plugin_update_still_refuses_with_the_shared_reason(self):
        calls = []
        handler = lambda context, payload: (calls.append(context), [])[1]
        for selector in ("all", "target"):
            with self.subTest(selector=selector):
                with self._manager(pp_rejection=REASON) as (manager, writes):
                    manager._session = wu._WeightUpdateSession(selector=selector)
                    with patch.object(
                        wu,
                        "current_platform",
                        SimpleNamespace(
                            get_weight_update_handlers=lambda: {"test": handler}
                        ),
                    ):
                        output = manager.plugin_weight_update(
                            PluginWeightUpdateReqInput(
                                handler="test", selector=selector
                            )
                        )
                self.assertFalse(output.success)
                self.assertEqual(output.message, REASON)
        self.assertEqual(calls, [])


def _run_gather(
    rank, world_size, group_ranks, init_method, reasons, expected, launch=None
):
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    group = None
    try:
        group = parallel_state.init_model_parallel_group(
            group_ranks=group_ranks,
            local_rank=rank,
            backend="gloo",
            use_pynccl=False,
            use_custom_allreduce=False,
            use_mscclpp=False,
            use_torch_symm_mem_allreduce=False,
        )
        with (
            _published_launch(**(launch or {})),
            patch.object(parallel_state, "_is_cpu", True),
            parallel_state.envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(False),
        ):
            shared = gather_pp_weight_update_rejection(group, reasons[rank])
        assert shared == expected[rank], (rank, shared)
    finally:
        if group is not None:
            group.destroy()
        dist.destroy_process_group()


def _spawn_bounded(seconds, *args, **kwargs):
    """Fail fast: a rank that never reaches the gather blocks its peers on the
    group's own 120-minute gloo timeout, which is longer than any CI job.

    The children start with no usable GPU: a gloo group still asks for a
    device, and on a GPU host rank >= 1 would ask for cuda:<rank>. 99 is not a
    device, and test_utils parses this variable's first character as an int.
    """
    hidden = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "99"
    try:
        context = mp.spawn(*args, join=False, **kwargs)
    finally:
        if hidden is None:
            del os.environ["CUDA_VISIBLE_DEVICES"]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = hidden
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and any(
        process.is_alive() for process in context.processes
    ):
        time.sleep(0.1)
    stuck = [process.pid for process in context.processes if process.is_alive()]
    for process in context.processes:
        if process.is_alive():
            process.terminate()
        process.join()
    assert not stuck, f"ranks {stuck} were still running at the {seconds}s deadline"
    assert all(process.exitcode == 0 for process in context.processes), [
        process.exitcode for process in context.processes
    ]


@pytest.mark.parametrize(
    "world_size,group_ranks,reasons,expected",
    [
        # pp=2, tp=1: one group of both stages.
        (2, [[0, 1]], (None, REASON), (REASON, REASON)),
        # tp=2, pp=2: one group per TP position, [[0,2],[1,3]].
        (4, [[0, 2], [1, 3]], (None, None, REASON, None), (REASON, None, REASON, None)),
    ],
)
def test_a_dense_stage_learns_another_stages_reason_on_gloo(
    tmp_path, world_size, group_ranks, reasons, expected
):
    """Real processes over real gloo pipeline groups of the scheduler's shapes.

    The group is built by `init_model_parallel_group`, as the scheduler builds
    it, but this stands in for a serving launch: no model is loaded.
    """
    _spawn_bounded(
        60,
        _run_gather,
        args=(
            world_size,
            group_ranks,
            (tmp_path / f"rendezvous{world_size}").as_uri(),
            reasons,
            expected,
        ),
        nprocs=world_size,
    )


@pytest.mark.parametrize(
    "launch",
    [
        {"ep_join_mode": "scale"},
        {"ep_join_mode": "recover", "ep_join_rank_offset": 1},
    ],
    ids=["scale", "recover-offset"],
)
def test_a_joiner_cohort_still_agrees_on_gloo(tmp_path, launch):
    """A scale or offset-recover cohort starts together in a group of its own, so
    every rank of that group runs the gather and the consensus holds there.

    Only the bare-fault rejoin attaches to a live group, so only it is exempt.
    """
    _spawn_bounded(
        60,
        _run_gather,
        args=(
            2,
            [[0, 1]],
            (tmp_path / "rendezvous").as_uri(),
            (None, REASON),
            (REASON, REASON),
            launch,
        ),
        nprocs=2,
    )


def _run_begin(rank, world_size, init_method, outdir, reasons):
    """One rank runs the real startup wiring and the real begin_weight_update.

    The barrier is a probe: it records that the rank got there and returns, so
    a rank that would wait for a peer fails the assertion instead of hanging.
    """
    from sglang.srt.managers.io_struct import BeginWeightUpdateReqInput
    from sglang.srt.managers.scheduler_components import weight_updater as wu

    path = outdir / f"rank{rank}.json"
    record = {"rank": rank, "writes": [], "entered_barrier": False}

    def dump():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(path)

    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    groups = {}
    try:
        groups["tp"] = parallel_state.init_model_parallel_group(
            group_ranks=[[0, 1], [2, 3]],
            local_rank=rank,
            backend="gloo",
            use_pynccl=False,
            use_custom_allreduce=False,
            use_mscclpp=False,
            use_torch_symm_mem_allreduce=False,
        )
        groups["pp"] = parallel_state.init_model_parallel_group(
            group_ranks=[[0, 2], [1, 3]],
            local_rank=rank,
            backend="gloo",
            use_pynccl=False,
            use_custom_allreduce=False,
            use_mscclpp=False,
            use_torch_symm_mem_allreduce=False,
        )
        model = _module(marked=reasons[rank] is not None)
        worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=model), weight_update_runners=lambda: []
        )
        runner = SimpleNamespace(
            weight_updater=SimpleNamespace(
                load_rejection=lambda op: stage_weight_update_rejection(worker),
                begin_weight_update=lambda: record["writes"].append("restored"),
            )
        )
        worker.weight_update_runners = lambda: [("target", runner)]

        real_barrier = wu.control_request_barrier

        def barrier():
            record["entered_barrier"] = True
            dump()

        wu.control_request_barrier = barrier
        try:
            with (
                _published_launch(tp_size=2, pp_size=2, ep_size=2),
                get_parallel().override(
                    tp_group=groups["tp"], pp_group=groups["pp"], tp_size=2
                ),
                patch.object(parallel_state, "_is_cpu", True),
                parallel_state.envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(
                    False
                ),
            ):
                scheduler = SimpleNamespace(
                    tp_worker=worker,
                    draft_worker=None,
                    memory_saver_adapter=None,
                    flush_cache=lambda **kwargs: True,
                    is_fully_idle=lambda **kwargs: True,
                    metrics_collector=None,
                    wait_for_launched_forward=lambda: None,
                )
                scheduler.scheduler = scheduler
                Scheduler.init_weight_updater(scheduler)
                manager = scheduler.weight_updater
                record["shared"] = manager.pp_weight_update_rejection
                output = manager.begin_weight_update(BeginWeightUpdateReqInput())
            record.update(success=output.success, message=output.message)
        finally:
            wu.control_request_barrier = real_barrier
    finally:
        dump()
        for group in groups.values():
            group.destroy()
        dist.destroy_process_group()


def test_tp_peers_of_one_stage_refuse_together_on_gloo(tmp_path):
    """One rank's reason must reach its TP peer before a write or the barrier.

    A pipeline group holds one TP position, so sharing the stage's own reason
    over it alone leaves the other TP peer free to open the update and wait
    there for a rank that refused.
    """
    reasons = (REASON, None, None, None)
    _spawn_bounded(
        60,
        _run_begin,
        args=(4, (tmp_path / "rendezvous").as_uri(), tmp_path, reasons),
        nprocs=4,
    )
    records = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("rank*.json"))]
    assert [r["shared"] for r in records] == [REASON] * 4, records
    assert [r["success"] for r in records] == [False] * 4, records
    assert [r["message"] for r in records] == [REASON] * 4, records
    assert [r["writes"] for r in records] == [[]] * 4, records
    assert [r["entered_barrier"] for r in records] == [False] * 4, records


def _run_rejoining_rank(rank, world_size, init_method, outdir, marked):
    """A rejoining rank runs the real startup wiring; its peer never gathers.

    The serving rank leaves once the joiner has written its record. On a build
    without the guard neither rank reaches its exit, so the deadline names both:
    the joiner is the one inside the gather.
    """
    joiner = rank == world_size - 1
    path = outdir / f"rejoin{rank}.json"
    record = {"rank": rank, "joiner": joiner}

    def dump():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(path)

    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    group = None
    try:
        group = parallel_state.init_model_parallel_group(
            group_ranks=[list(range(world_size))],
            local_rank=rank,
            backend="gloo",
            use_pynccl=False,
            use_custom_allreduce=False,
            use_mscclpp=False,
            use_torch_symm_mem_allreduce=False,
        )
        if not joiner:
            # Back in the serving loop: this rank never enters the gather again.
            rejoined = outdir / f"rejoin{world_size - 1}.json"
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and not rejoined.exists():
                time.sleep(0.05)
            dump()
            return
        worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=_module(marked=marked)),
            weight_update_runners=lambda: [],
        )
        with (
            _published_launch(
                tp_size=world_size, ep_size=world_size, ep_join_mode="recover"
            ),
            get_parallel().override(tp_group=group, pp_group=None, tp_size=world_size),
            patch.object(parallel_state, "_is_cpu", True),
            parallel_state.envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(False),
        ):
            scheduler = SimpleNamespace(
                tp_worker=worker,
                draft_worker=None,
                memory_saver_adapter=None,
                flush_cache=lambda **kwargs: True,
                is_fully_idle=lambda **kwargs: True,
                metrics_collector=None,
            )
            Scheduler.init_weight_updater(scheduler)
            record["shared"] = scheduler.weight_updater.pp_weight_update_rejection
        dump()
    finally:
        if group is not None:
            group.destroy()
        dist.destroy_process_group()


@pytest.mark.parametrize("marked,expected", [(True, REASON), (False, None)])
def test_a_rejoining_rank_stays_out_of_the_startup_gather(tmp_path, marked, expected):
    """The live TP group holds the joiner, but its peers gathered at their own
    startup and are serving, so the joiner must not enter that gather.

    It keeps its own stage reason: with no marker it holds none, which is the
    cost of staying out until the recovery rendezvous carries the agreed one.
    """
    _spawn_bounded(
        60,
        _run_rejoining_rank,
        args=(2, (tmp_path / "rendezvous").as_uri(), tmp_path, marked),
        nprocs=2,
    )
    records = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("rejoin*.json"))]
    joiner = [r for r in records if r["joiner"]]
    assert len(joiner) == 1, records
    assert joiner[0]["shared"] == expected, records


def _run_joiner_draft_update(rank, world_size, init_method, outdir):
    """A recovery joiner and its survivor both update only the draft.

    The survivor still holds the startup target refusal, which a draft-only
    request does not select; the joiner holds no shared reason of its own.
    """
    path = outdir / f"joinerdraft{rank}.json"
    record = {"rank": rank, "writes": [], "entered_barrier": False}

    def dump():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(path)

    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    group = None
    try:
        group = parallel_state.init_model_parallel_group(
            group_ranks=[[0, 1]],
            local_rank=rank,
            backend="gloo",
            use_pynccl=False,
            use_custom_allreduce=False,
            use_mscclpp=False,
            use_torch_symm_mem_allreduce=False,
        )
        target_model = _module(marked=rank == 0)
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=target_model),
            weight_update_runners=lambda: [],
        )
        target_runner = SimpleNamespace(
            weight_updater=SimpleNamespace(
                load_rejection=lambda op: stage_weight_update_rejection(target_worker),
                begin_weight_update=lambda: record["writes"].append("target_restored"),
            )
        )
        target_worker.weight_update_runners = lambda: [("target", target_runner)]
        draft_runner = SimpleNamespace(
            weight_updater=SimpleNamespace(
                load_rejection=lambda op: None,
                begin_weight_update=lambda: record["writes"].append("draft_restored"),
            )
        )
        draft_worker = SimpleNamespace(
            _draft_weight_update_error=None,
            weight_update_runners=lambda: [("draft", draft_runner)],
        )
        real_barrier = wu.control_request_barrier

        def barrier():
            record["entered_barrier"] = True
            dump()

        wu.control_request_barrier = barrier
        try:
            launch = {"tp_size": 2, "ep_size": 2, "pp_size": 1}
            if rank == world_size - 1:
                launch["ep_join_mode"] = "recover"
            with (
                _published_launch(**launch),
                get_parallel().override(tp_group=group, pp_group=None, tp_size=2),
                patch.object(parallel_state, "_is_cpu", True),
                parallel_state.envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(
                    False
                ),
            ):
                scheduler = SimpleNamespace(
                    tp_worker=target_worker,
                    draft_worker=draft_worker,
                    memory_saver_adapter=None,
                    flush_cache=lambda **kwargs: True,
                    is_fully_idle=lambda **kwargs: True,
                    metrics_collector=None,
                    wait_for_launched_forward=lambda: None,
                    record_weight_version_change=lambda **kwargs: None,
                )
                scheduler.scheduler = scheduler
                if rank == 0:
                    manager = SchedulerWeightUpdaterManager(
                        tp_worker=target_worker,
                        draft_worker=draft_worker,
                        memory_saver_adapter=None,
                        flush_cache=lambda **kwargs: True,
                        is_fully_idle=lambda **kwargs: True,
                        scheduler=scheduler,
                        metrics_collector=None,
                        pp_weight_update_rejection=REASON,
                    )
                else:
                    Scheduler.init_weight_updater(scheduler)
                    manager = scheduler.weight_updater
                record["shared"] = manager.pp_weight_update_rejection
                output = manager.begin_weight_update(
                    BeginWeightUpdateReqInput(selector="draft")
                )
            record.update(success=output.success, message=output.message)
        finally:
            wu.control_request_barrier = real_barrier
    finally:
        dump()
        if group is not None:
            group.destroy()
        dist.destroy_process_group()


def test_a_joiner_and_its_survivor_both_accept_a_draft_only_update_on_gloo(tmp_path):
    """The survivor's shared target refusal must not reach a draft-only update.

    On the unfixed head the survivor refuses before the barrier while the
    joiner, whose guard kept it out of the startup gather, enters it.
    """
    _spawn_bounded(
        60,
        _run_joiner_draft_update,
        args=(2, (tmp_path / "rendezvous").as_uri(), tmp_path),
        nprocs=2,
    )
    records = [
        json.loads(p.read_text()) for p in sorted(tmp_path.glob("joinerdraft*.json"))
    ]
    assert [r["shared"] for r in records] == [REASON, None], records
    assert [r["success"] for r in records] == [True, True], records
    assert [r["writes"] for r in records] == [["draft_restored"]] * 2, records
    assert [r["entered_barrier"] for r in records] == [True, True], records


def _run_joiner_pipeline_gather(rank, world_size, init_method, outdir, reason):
    """A bare-fault joiner must stay out of the pipeline gather too.

    No launch can produce this: elastic EP asserts pp_size == 1, so a joiner
    never has a pipeline peer. The case pins the guard at the function rather
    than inside the TP branch, where it would miss the second gather.
    """
    joiner = rank == world_size - 1
    path = outdir / f"pp{rank}.json"
    record = {"rank": rank, "joiner": joiner}

    def dump():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(path)

    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    group = None
    try:
        group = parallel_state.init_model_parallel_group(
            group_ranks=[list(range(world_size))],
            local_rank=rank,
            backend="gloo",
            use_pynccl=False,
            use_custom_allreduce=False,
            use_mscclpp=False,
            use_torch_symm_mem_allreduce=False,
        )
        if not joiner:
            # Back in the serving loop: this rank never enters the gather again.
            rejoined = outdir / f"pp{world_size - 1}.json"
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and not rejoined.exists():
                time.sleep(0.05)
            dump()
            return
        with _published_launch(ep_join_mode="recover"):
            record["shared"] = gather_pp_weight_update_rejection(
                group, reason, tp_group=None
            )
        dump()
    finally:
        if group is not None:
            group.destroy()
        dist.destroy_process_group()


def test_a_rejoining_rank_stays_out_of_the_pipeline_gather(tmp_path):
    """With no TP group the guard is the only thing that can keep the joiner out
    of the pipeline gather, so this case fails when the guard sits inside the TP
    branch (mutant M1) and blocks at the old head."""
    _spawn_bounded(
        60,
        _run_joiner_pipeline_gather,
        args=(2, (tmp_path / "rendezvous").as_uri(), tmp_path, REASON),
        nprocs=2,
    )
    records = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("pp*.json"))]
    joiner = [r for r in records if r["joiner"]]
    assert len(joiner) == 1, records
    assert joiner[0]["shared"] == REASON, records


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
