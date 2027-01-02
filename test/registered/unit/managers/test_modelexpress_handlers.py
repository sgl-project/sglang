# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import json
import sys
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, call

import pytest
import torch

from sglang.srt.arg_groups.overrides import (
    modelexpress_transport_of,
    modelexpress_url_of,
)
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.io_struct import (
    UpdateWeightsFromModelExpressReqInput,
    UpdateWeightsFromModelExpressReqOutput,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.model_executor.model_runner_components import (
    weight_updater as weight_updater_module,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def modelexpress_modules(monkeypatch):
    class WeightVersionRef:
        def __init__(self, version_id):
            self.version_id = version_id

    modelexpress_rl = ModuleType("modelexpress_rl")
    modelexpress_rl.__path__ = []
    modelexpress_rl.WeightVersionRef = WeightVersionRef
    monkeypatch.setitem(sys.modules, "modelexpress_rl", modelexpress_rl)
    integration = ModuleType("modelexpress_rl.inference.engines.sglang")
    integration.get_modelexpress_generator = MagicMock(
        side_effect=lambda runner: runner.modelexpress_generator
    )
    monkeypatch.setitem(sys.modules, integration.__name__, integration)
    monkeypatch.setattr(
        weight_updater_module,
        "_unsupported_derived_weight_cache_error",
        lambda model: None,
    )
    monkeypatch.setattr(
        weight_updater_module.DefaultModelLoader,
        "restore_weights_before_loading",
        MagicMock(),
    )
    with topology():
        yield integration


@contextlib.contextmanager
def topology(**server_args_fields):
    with (
        published_topology(**server_args_fields),
        get_parallel().override(tp_group=SimpleNamespace(cpu_group=object())),
    ):
        yield


def scheduler_stub(record):
    return SimpleNamespace(
        record_weight_version_change=record, wait_for_launched_forward=lambda: None
    )


class Staged:
    def __init__(self, version_id):
        self.version_id = version_id
        self.applied = False
        self.released = 0
        self.release_error = None
        self.metrics = {}

    def release(self):
        self.released += 1
        if self.release_error is not None:
            raise self.release_error


class Generator:
    def __init__(self):
        self.worker_id = "generator-a"
        self.staged = []
        self.applied = []
        self.closed = 0
        self.stage_error = None
        self.apply_error = None
        self.release_error = None
        self.serving_version = None

    def stage_weight(self, *, version):
        if self.stage_error is not None:
            raise self.stage_error
        if self.staged and not self.staged[-1].released:
            staged = self.staged[-1]
            if staged.version_id != version.version_id:
                raise RuntimeError("another generator update is still active")
            return staged
        staged = Staged(version.version_id)
        # MX returns an already-applied handle for the version it serves.
        staged.applied = version.version_id == self.serving_version
        staged.release_error = self.release_error
        self.staged.append(staged)
        return staged

    def apply_weight(self, staged):
        if self.apply_error is not None:
            raise self.apply_error
        self.applied.append(staged)

    def close(self):
        self.closed += 1


def model_updater(generator):
    runner = SimpleNamespace(
        model=SimpleNamespace(),
        loader=SimpleNamespace(
            _prepare_weights=lambda *_args: ("/models/launch", None, None)
        ),
        model_config=SimpleNamespace(model_path="model", revision=None),
        server_args=SimpleNamespace(
            modelexpress_config={
                "model_name": "model",
                "server_url": "mx:8001",
                "initial_base_version_id": "base-a",
                "refit_checkpoint_dir": "/tmp/mx-cache",
                "object_storage_endpoint_url": "http://minio:9000",
            },
        ),
    )
    if generator is not None:
        runner.modelexpress_generator = generator
    return WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=runner.model_config,
        custom_weight_loaders={},
        get_model=lambda: runner.model,
        update_model_fields=MagicMock(),
        recapture_cuda_graph=MagicMock(),
        get_model_runner=lambda: runner,
    )


def test_update_stages_applies_and_releases_without_a_prepare_request(
    modelexpress_modules,
):
    generator = Generator()
    updater = model_updater(generator)

    installed, _ = updater.update_weights_from_modelexpress("2")

    modelexpress_modules.get_modelexpress_generator.assert_called_once_with(
        updater.get_model_runner()
    )
    assert [item.version_id for item in generator.staged] == ["2"]
    assert generator.applied == generator.staged
    assert generator.staged[0].released == 1
    assert installed is True


@pytest.mark.parametrize("serving", [False, True])
def test_packed_weights_are_restored_only_right_before_a_reload(serving):
    generator = Generator()
    generator.serving_version = "2" if serving else None
    updater = model_updater(generator)
    restore = weight_updater_module.DefaultModelLoader.restore_weights_before_loading
    apply_weight = generator.apply_weight

    def apply_after_restore(staged):
        assert restore.call_count == int(not serving)
        apply_weight(staged)

    generator.apply_weight = apply_after_restore

    assert updater.update_weights_from_modelexpress("2") == (True, "")
    assert generator.applied == generator.staged
    if not serving:
        restore.assert_called_once_with(updater.get_model(), torch.device("cpu"))


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize(
    "flush_options", [{}, {"flush_cache": False}, {"torch_empty_cache": True}]
)
def test_scheduler_records_version_before_flushing(success, flush_options):
    events = MagicMock()
    events.update.return_value = (success, "updated" if success else "stage failed")
    events.flush.return_value = True
    scheduler = SchedulerWeightUpdaterManager(
        tp_worker=SimpleNamespace(
            weight_update_runners=lambda: [],
            update_weights_from_modelexpress=events.update,
        ),
        draft_worker=None,
        memory_saver_adapter=None,
        flush_cache=events.flush,
        is_fully_idle=MagicMock(),
        scheduler=scheduler_stub(events.record),
        metrics_collector=events.metrics,
    )
    request = UpdateWeightsFromModelExpressReqInput(weight_version="2", **flush_options)

    result = scheduler.update_weights_from_modelexpress(request)

    assert result.success is success
    assert result.message == ("updated" if success else "stage failed")
    expected = [call.update(request)]
    if success:
        expected.append(call.record(new_version="2"))
        if request.flush_cache:
            expected.append(call.flush(empty_cache=request.torch_empty_cache))
    expected.append(call.metrics.observe_weight_load(ANY, "modelexpress"))
    assert events.mock_calls == expected


def test_failed_post_update_flush_still_records_version():
    record = MagicMock()
    scheduler = SchedulerWeightUpdaterManager(
        tp_worker=SimpleNamespace(
            weight_update_runners=lambda: [],
            update_weights_from_modelexpress=lambda request: (True, ""),
        ),
        draft_worker=None,
        memory_saver_adapter=None,
        flush_cache=lambda **kwargs: False,
        is_fully_idle=MagicMock(),
        scheduler=scheduler_stub(record),
    )

    result = scheduler.update_weights_from_modelexpress(
        UpdateWeightsFromModelExpressReqInput(weight_version="2")
    )

    assert result.success is False
    assert "cache was not flushed" in result.message
    record.assert_called_once_with(new_version="2")


@pytest.mark.parametrize(
    "draft_runners",
    [[("draft", object())], []],
    ids=["draft_model", "ngram_or_uno"],
)
def test_scheduler_rejects_only_draft_workers_with_weights(draft_runners):
    # NGRAM and UNO run a speculative worker that owns no draft weights.
    update = MagicMock(return_value=(True, ""))
    scheduler = SchedulerWeightUpdaterManager(
        tp_worker=SimpleNamespace(
            weight_update_runners=lambda: [], update_weights_from_modelexpress=update
        ),
        draft_worker=SimpleNamespace(weight_update_runners=lambda: draft_runners),
        memory_saver_adapter=None,
        flush_cache=MagicMock(return_value=True),
        is_fully_idle=MagicMock(),
        scheduler=scheduler_stub(MagicMock()),
    )

    result = scheduler.update_weights_from_modelexpress(
        UpdateWeightsFromModelExpressReqInput(weight_version="2")
    )

    has_draft_weights = bool(draft_runners)
    assert result.success is not has_draft_weights
    assert ("draft models" in result.message) is has_draft_weights
    assert update.called is not has_draft_weights


@pytest.mark.parametrize(
    "parallel, rejection",
    [
        ({"pp_size": 2}, "pipeline parallelism"),
        ({"dp_size": 2}, "data-parallel replicas"),
        # --attn-dp-size N keeps dp_size at 1.
        ({"tp_size": 2, "attn_dp_size": 2}, None),
        (
            {
                "tp_size": 2,
                "attn_dp_size": 2,
                "enable_dp_attention_local_control_broadcast": True,
            },
            "local control broadcast",
        ),
    ],
    ids=[
        "pipeline",
        "data_parallel_replicas",
        "attention_data_parallelism",
        "attention_dp_local_control_broadcast",
    ],
)
def test_scheduler_rejects_unsupported_parallelism_before_updating(parallel, rejection):
    update = MagicMock(return_value=(True, ""))
    with topology(**parallel):
        scheduler = SchedulerWeightUpdaterManager(
            tp_worker=SimpleNamespace(
                weight_update_runners=lambda: [],
                update_weights_from_modelexpress=update,
            ),
            draft_worker=None,
            memory_saver_adapter=None,
            flush_cache=MagicMock(return_value=True),
            is_fully_idle=MagicMock(),
            scheduler=scheduler_stub(MagicMock()),
        )
        result = scheduler.update_weights_from_modelexpress(
            UpdateWeightsFromModelExpressReqInput(weight_version="2")
        )

    assert result.success is (rejection is None)
    assert rejection is None or rejection in result.message
    assert update.called is (rejection is None)


def test_scheduler_rejects_weight_cache_before_observing_a_load():
    events = MagicMock()
    runner = SimpleNamespace(weight_updater=model_updater(Generator()))
    scheduler = SchedulerWeightUpdaterManager(
        tp_worker=SimpleNamespace(
            weight_update_runners=lambda: [("target", runner)],
            update_weights_from_modelexpress=events.update,
        ),
        draft_worker=None,
        memory_saver_adapter=None,
        flush_cache=events.flush,
        is_fully_idle=MagicMock(),
        scheduler=scheduler_stub(events.record),
        metrics_collector=events.metrics,
    )

    with get_model().override(weight_cache_mode="client"):
        result = scheduler.update_weights_from_modelexpress(
            UpdateWeightsFromModelExpressReqInput(weight_version="2")
        )

    assert result.success is False
    assert "weight cache" in result.message
    assert events.mock_calls == []


def test_tokenizer_rejects_unsupported_topology_without_draining():
    tokenizer = SimpleNamespace(_weight_update_session_call=AsyncMock())

    with topology(dp_size=2):
        result = asyncio.run(
            TokenizerControlMixin.update_weights_from_modelexpress(
                tokenizer, UpdateWeightsFromModelExpressReqInput(weight_version="2")
            )
        )

    assert result.success is False
    assert "data-parallel replicas" in result.message
    tokenizer._weight_update_session_call.assert_not_awaited()


@pytest.mark.parametrize("cache", ["shared", "derived"])
def test_model_updater_honors_native_weight_cache_restrictions(monkeypatch, cache):
    generator = Generator()
    updater = model_updater(generator)
    scope = contextlib.nullcontext()
    if cache == "shared":
        scope = get_model().override(weight_cache_mode="client")
    else:
        monkeypatch.setattr(
            weight_updater_module,
            "_unsupported_derived_weight_cache_error",
            lambda model: (
                "derived weight cache is active"
                if model is updater.get_model()
                else None
            ),
        )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    reports = []

    def gather(results, local, group):
        reports.append(local)
        results[:] = [local, local]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    # Raising here would kill the server instead of failing the request.
    with scope:
        success, message = updater.update_weights_from_modelexpress("2")

    assert success is False
    assert "cache" in message
    # The rejecting rank still joins the gather; skipping it would hang its peers.
    assert [ok for ok, _ in reports] == [False]
    assert generator.staged == []
    assert generator.applied == []


@pytest.mark.parametrize("refitted", [False, True])
def test_shutdown_closes_only_a_client_that_a_refit_created(
    modelexpress_modules, refitted
):
    generator = Generator()
    updater = model_updater(generator)
    if refitted:
        assert updater.update_weights_from_modelexpress("2") == (True, "")
        assert updater.update_weights_from_modelexpress("3") == (True, "")

    updater.close_modelexpress()
    updater.close_modelexpress()

    assert modelexpress_modules.get_modelexpress_generator.call_count == int(refitted)
    assert generator.closed == int(refitted)


def test_scheduler_shutdown_closes_the_modelexpress_client(monkeypatch):
    scheduler = MagicMock()
    monkeypatch.setattr(
        scheduler_module, "destroy_global_experts_capturer", lambda: None
    )
    monkeypatch.setattr(
        scheduler_module, "destroy_global_indexer_capturer", lambda: None
    )
    monkeypatch.setattr(
        scheduler_module.rank_consensus_checker, "shutdown", lambda: None
    )

    scheduler_module.Scheduler.release_host_resources(scheduler)

    weight_updater = scheduler.tp_worker.model_runner.weight_updater
    weight_updater.close_modelexpress.assert_called_once_with()


@pytest.mark.parametrize("endpoint_key", ["url", "server_url"])
def test_shared_config_preserves_p2p_settings(endpoint_key):
    args = SimpleNamespace(
        modelexpress_config=json.dumps(
            {
                endpoint_key: "mx:8001",
                "transport": "transfer_engine",
                "model_name": "model",
            }
        )
    )

    assert modelexpress_url_of(args) == "mx:8001"
    assert modelexpress_transport_of(args) == "transfer_engine"


def test_staging_error_is_reported_without_installing():
    generator = Generator()
    generator.stage_error = RuntimeError("prepare failed")
    success, message = model_updater(generator).update_weights_from_modelexpress("2")

    assert success is False
    assert message == "prepare failed"
    assert generator.applied == []


@pytest.mark.parametrize("release_fails", [False, True])
def test_apply_error_is_reported_and_releases_staging(release_fails):
    generator = Generator()
    generator.apply_error = RuntimeError("apply failed")
    if release_fails:
        generator.release_error = RuntimeError("lease unavailable")
    updater = model_updater(generator)
    success, message = updater.update_weights_from_modelexpress("2")

    assert success is False
    # A cleanup error must not replace the install error.
    assert message == (
        "Failed to install ModelExpress version 2: apply failed. "
        "The weights may be partially updated."
    )
    assert generator.staged[0].released == 1
    # ModelRunner.forward raises on this marker until a later load repairs it.
    assert updater.get_model()._weights_invalid_error == message


@pytest.mark.parametrize("serving", [False, True])
def test_only_a_reload_clears_an_earlier_invalid_weights_marker(serving):
    generator = Generator()
    generator.serving_version = "2" if serving else None
    updater = model_updater(generator)
    updater.get_model()._weights_invalid_error = "disk rollback failed"

    success, message = updater.update_weights_from_modelexpress("2")

    if serving:
        # An already-installed version writes nothing, so it repairs nothing,
        # and reporting success would let the next forward end the server.
        assert success is False
        assert message == (
            "ModelExpress already serves version 2, so it reloaded nothing, and "
            "an earlier failed load left the weights invalid. Refit another "
            "version to reload them. Earlier error: disk rollback failed"
        )
        assert updater.get_model()._weights_invalid_error == "disk rollback failed"
    else:
        assert (success, message) == (True, "")
        assert updater.get_model()._weights_invalid_error is None


def test_failed_apply_of_an_installed_version_does_not_mark_weights_invalid():
    generator = Generator()
    generator.serving_version = "2"
    generator.apply_error = RuntimeError("apply failed")
    updater = model_updater(generator)

    success, message = updater.update_weights_from_modelexpress("2")

    assert success is False
    # Nothing was restored or written, so the weights are still intact.
    assert message == "Failed to install ModelExpress version 2: apply failed."
    assert not hasattr(updater.get_model(), "_weights_invalid_error")


def test_update_can_retry_after_staging_failure():
    generator = Generator()
    generator.stage_error = RuntimeError("stage failed")
    updater = model_updater(generator)

    failed, _ = updater.update_weights_from_modelexpress("2")
    generator.stage_error = None
    installed, _ = updater.update_weights_from_modelexpress("2")

    assert failed is False
    assert installed is True
    assert generator.applied == generator.staged
    assert generator.staged[0].released == 1


def test_release_error_after_install_still_flushes_and_records_version():
    generator = Generator()
    generator.release_error = RuntimeError("lease unavailable")
    updater = model_updater(generator)
    events = MagicMock()
    events.flush.return_value = True
    scheduler = SchedulerWeightUpdaterManager(
        tp_worker=SimpleNamespace(
            weight_update_runners=lambda: [],
            update_weights_from_modelexpress=lambda request: (
                updater.update_weights_from_modelexpress(request.weight_version)
            ),
        ),
        draft_worker=None,
        memory_saver_adapter=None,
        flush_cache=events.flush,
        is_fully_idle=MagicMock(),
        scheduler=scheduler_stub(events.record),
    )
    request = UpdateWeightsFromModelExpressReqInput(weight_version="2")

    result = scheduler.update_weights_from_modelexpress(request)

    assert (result.success, result.message) == (True, "")
    assert events.mock_calls == [
        call.record(new_version="2"),
        call.flush(empty_cache=request.torch_empty_cache),
    ]
    assert generator.staged[0].released == 1


def test_generator_initialization_failure_is_reported(modelexpress_modules):
    modelexpress_modules.get_modelexpress_generator.side_effect = RuntimeError(
        "initialization failed"
    )

    success, message = model_updater(None).update_weights_from_modelexpress("2")

    assert success is False
    assert message == "initialization failed"


def test_tp_results_include_remote_failure(monkeypatch):
    updater = model_updater(Generator())
    group = weight_updater_module.get_parallel().tp_group.cpu_group
    local = (True, "")
    remote = (False, "rank 1 load failed")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    world_size = MagicMock(return_value=2)
    monkeypatch.setattr(torch.distributed, "get_world_size", world_size)

    def gather(results, _local, *, group):
        assert group is weight_updater_module.get_parallel().tp_group.cpu_group
        results[:] = [local, remote]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    success, message = updater.update_weights_from_modelexpress("2")

    assert success is False
    assert "rank 1 load failed" in message
    world_size.assert_called_once_with(group=group)


def test_tp_reports_remote_failure_after_local_update_and_cleanup(monkeypatch):
    generator = Generator()
    updater = model_updater(generator)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)

    reports = []

    def gather(results, local, group):
        reports.append(local)
        if len(reports) == 1:
            # Nothing is installed until every rank has staged.
            assert generator.applied == []
            results[:] = [local, (True, "")]
            return
        assert generator.applied == generator.staged
        assert generator.staged[0].released == 1
        results[:] = [
            local,
            (False, "rank 1 apply failed"),
        ]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    updater.get_model()._weights_invalid_error = "disk rollback failed"
    success, message = updater.update_weights_from_modelexpress("2")

    assert success is False
    assert "rank 1 apply failed" in message
    assert reports == [(True, ""), (True, "")]
    # A reload that another rank did not finish repairs nothing.
    assert updater.get_model()._weights_invalid_error == "disk rollback failed"


def test_tp_reports_a_no_op_refit_of_invalid_weights_as_failed(monkeypatch):
    generator = Generator()
    generator.serving_version = "2"
    updater = model_updater(generator)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)

    reports = []

    def gather(results, local, group):
        reports.append(local)
        results[:] = [(True, ""), local]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    updater.get_model()._weights_invalid_error = "disk rollback failed"
    success, message = updater.update_weights_from_modelexpress("2")

    # The rejection is reported to the other ranks, so the entry rank cannot
    # record the version while this rank still carries the marker.
    assert reports[0] == (True, "")
    assert reports[1][0] is False
    assert "Earlier error: disk rollback failed" in reports[1][1]
    assert success is False
    assert updater.get_model()._weights_invalid_error == "disk rollback failed"


@pytest.mark.parametrize("failing_rank", [0, 1])
def test_staging_failure_on_any_rank_installs_nothing(monkeypatch, failing_rank):
    generator = Generator()
    # A failed release must not escape once the ranks disagreed.
    generator.release_error = RuntimeError("lease unavailable")
    if failing_rank == 0:
        generator.stage_error = RuntimeError("rank 0 stage failed")
    peer = (False, "rank 1 stage failed") if failing_rank == 1 else (True, "")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    reports = []

    def gather(results, local, group):
        reports.append(local)
        results[:] = [local, peer]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    success, message = model_updater(generator).update_weights_from_modelexpress("2")

    assert success is False
    assert f"rank {failing_rank} stage failed" in message
    restore = weight_updater_module.DefaultModelLoader.restore_weights_before_loading
    restore.assert_not_called()
    assert generator.applied == []
    assert [s.released for s in generator.staged] == ([1] if failing_rank else [])
    # The rank that failed to stage still joins the agreement.
    assert [ok for ok, _ in reports] == [failing_rank == 1]


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("remote_success", [False, True])
@pytest.mark.parametrize("paused", [False, True])
def test_tokenizer_reports_all_ranks_without_extra_fanout(
    remote_success, paused, multimodal
):
    results = [
        UpdateWeightsFromModelExpressReqOutput(success=True),
        UpdateWeightsFromModelExpressReqOutput(
            success=remote_success,
            message="" if remote_success else "rank 1 load failed",
        ),
    ]
    tokenizer = SimpleNamespace(
        model_update_lock=SimpleNamespace(writer_lock=asyncio.Lock()),
        is_pause_cond=asyncio.Condition(),
        is_pause=paused,
        auto_create_handle_loop=MagicMock(),
        modelexpress_communicator=AsyncMock(return_value=results),
        mm_processor=MagicMock() if multimodal else None,
        _update_weight_version_if_provided=MagicMock(),
    )
    tokenizer._weight_update_session_call = MethodType(
        TokenizerControlMixin._weight_update_session_call, tokenizer
    )
    tokenizer._weight_update_session_replies = MethodType(
        TokenizerControlMixin._weight_update_session_replies, tokenizer
    )
    request = UpdateWeightsFromModelExpressReqInput(weight_version="2")

    async def update():
        # Pausing already owns the writer lock; refitting must not acquire it twice.
        writer = tokenizer.model_update_lock.writer_lock
        if paused:
            await writer.acquire()
        try:
            return await asyncio.wait_for(
                TokenizerControlMixin.update_weights_from_modelexpress(
                    tokenizer, request
                ),
                timeout=1,
            )
        finally:
            if paused:
                writer.release()

    result = asyncio.run(update())

    assert result.success is remote_success
    tokenizer.modelexpress_communicator.assert_awaited_once_with(request)
    if multimodal:
        clear = tokenizer.mm_processor.clear_preprocess_cache
        assert clear.call_count == int(remote_success)
    if remote_success:
        tokenizer._update_weight_version_if_provided.assert_called_once_with("2")
    else:
        assert "rank 1 load failed" in result.message
        tokenizer._update_weight_version_if_provided.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
