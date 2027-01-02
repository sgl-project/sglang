import contextlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.runtime.cache.conditioning import ConditioningEncoderMixin
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    LAYERWISE_OFFLOAD,
)
from sglang.multimodal_gen.runtime.pipelines_core.executors import pipeline_executor
from sglang.multimodal_gen.runtime.pipelines_core.executors.pipeline_executor import (
    PipelineExecutor,
)
from sglang.multimodal_gen.runtime.platforms.npu import NPUPlatformBase
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class _RecordingExecutor(PipelineExecutor):
    def __init__(self):
        super().__init__(server_args=_server_args())
        self.single_inference_mode = None
        self.group_inference_mode = None
        self.single_grad_enabled = None
        self.group_grad_enabled = None

    def execute(self, stages, batch, server_args):
        self.single_inference_mode = torch.is_inference_mode_enabled()
        self.single_grad_enabled = torch.is_grad_enabled()
        return batch

    def execute_group(self, stages, batches, server_args):
        self.group_inference_mode = torch.is_inference_mode_enabled()
        self.group_grad_enabled = torch.is_grad_enabled()
        return batches


def _batch():
    return SimpleNamespace(profile=False, is_warmup=False)


class _TestServerArgs(SimpleNamespace):
    def should_cpu_offload_component(self, component_name):
        return self.component_modes.get(component_name) == COMPONENT_OFFLOAD


def _server_args(**overrides):
    values = {
        "use_fsdp_inference": False,
        "disable_conditioning_cache": ServerArgs.disable_conditioning_cache,
        "conditioning_cache_max_size_mb": ServerArgs.conditioning_cache_max_size_mb,
        "component_modes": {},
    }
    values.update(overrides)
    return _TestServerArgs(**values)


class _NoGradPlatform:
    @classmethod
    @contextlib.contextmanager
    def inference_mode(cls):
        with torch.no_grad():
            yield


class _InferenceTensorPlatform:
    @classmethod
    def inference_mode(cls):
        return torch.inference_mode(mode=True)


class _ComponentStage:
    def __init__(self, *component_names):
        self.component_names = component_names

    @staticmethod
    def _active_component_stage_name():
        return "FakeStage"

    def component_uses(self, server_args, stage_name=None):
        return [
            SimpleNamespace(component_name=component_name)
            for component_name in self.component_names
        ]


def test_execute_with_profiling_uses_inference_tensor_platform(monkeypatch):
    monkeypatch.setattr(pipeline_executor, "current_platform", _InferenceTensorPlatform)
    executor = _RecordingExecutor()

    with torch.inference_mode(False):
        executor.execute_with_profiling([], _batch(), _server_args())

    assert executor.single_inference_mode is True
    assert executor.single_grad_enabled is False


def test_execute_with_profiling_uses_platform_inference_mode(monkeypatch):
    monkeypatch.setattr(pipeline_executor, "current_platform", _NoGradPlatform)
    executor = _RecordingExecutor()

    with torch.inference_mode(False):
        executor.execute_with_profiling([], _batch(), _server_args())

    assert executor.single_inference_mode is False
    assert executor.single_grad_enabled is False


def test_execute_group_with_profiling_uses_platform_inference_mode(monkeypatch):
    monkeypatch.setattr(pipeline_executor, "current_platform", _NoGradPlatform)
    executor = _RecordingExecutor()

    with torch.inference_mode(False):
        executor.execute_group_with_profiling([], [_batch(), _batch()], _server_args())

    assert executor.group_inference_mode is False
    assert executor.group_grad_enabled is False


@pytest.mark.parametrize("fsdp", [False, True])
@torch.no_grad()
def test_warmup_conditioning_is_reused_by_first_serving_request(fsdp):
    class Encoder(ConditioningEncoderMixin, torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, tokens):
            self.calls += 1
            return tokens * 2

    executor = _RecordingExecutor()
    executor.component_residency_manager = Mock()
    encoder = Encoder().eval()
    tokens = torch.arange(8)
    args = _server_args(use_fsdp_inference=fsdp)
    for warmup in (True, True, False):
        batch = _batch()
        batch.is_warmup = warmup
        with executor._component_residency_request([], batch, args):
            torch.testing.assert_close(encoder(tokens), tokens * 2, rtol=0, atol=0)
    assert encoder.calls == (3 if fsdp else 2)


def test_group_payload_is_forwarded_to_component_residency_manager():
    executor = _RecordingExecutor()
    executor.component_residency_manager = Mock()
    batches = [_batch(), _batch()]
    server_args = _server_args()

    executor.begin_component_residency_request([], batches, server_args)

    executor.component_residency_manager.begin_request.assert_called_once_with(
        [], batches, server_args
    )


@pytest.mark.parametrize(
    ("server_args", "component_names"),
    [
        (_server_args(use_fsdp_inference=True), ("transformer",)),
        (
            _server_args(component_modes={"transformer": COMPONENT_OFFLOAD}),
            ("transformer",),
        ),
        (
            _server_args(component_modes={"text_encoder": COMPONENT_OFFLOAD}),
            ("text_encoder",),
        ),
        (
            _server_args(component_modes={"image_encoder": COMPONENT_OFFLOAD}),
            ("image_encoder",),
        ),
        (_server_args(component_modes={"vae": COMPONENT_OFFLOAD}), ("vae",)),
    ],
)
def test_stage_context_preserves_version_counters_when_needed(
    server_args, component_names
):
    stage = _ComponentStage(*component_names)

    with torch.inference_mode():
        with PipelineExecutor._stage_execution_context(stage, server_args):
            tensor = torch.ones(1)

            assert torch.is_inference_mode_enabled() is False
            assert torch.is_grad_enabled() is False
            assert tensor._version == 0


@pytest.mark.parametrize(
    ("server_args", "component_names"),
    [
        (
            _server_args(component_modes={"transformer": LAYERWISE_OFFLOAD}),
            ("transformer",),
        ),
        (
            _server_args(component_modes={"text_encoder": LAYERWISE_OFFLOAD}),
            ("text_encoder",),
        ),
    ],
)
def test_stage_context_allows_layerwise_inference_tensor_mode(
    server_args, component_names
):
    stage = _ComponentStage(*component_names)

    with torch.inference_mode():
        with PipelineExecutor._stage_execution_context(stage, server_args):
            assert torch.is_inference_mode_enabled() is True

    assert torch.is_inference_mode_enabled() is False


def test_npu_platform_inference_mode_preserves_version_counters():
    with torch.inference_mode(False), NPUPlatformBase.inference_mode():
        tensor = torch.ones(1)

    assert tensor._version == 0
    assert torch.is_inference_mode_enabled() is False


def test_parallel_executor_rank0_error_preserves_error_kinds():
    from sglang.multimodal_gen.runtime.disaggregation.deployment.payload import (
        decode_rank_data,
        encode_rank_data,
    )
    from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
        local_types,
    )
    from sglang.multimodal_gen.runtime.managers.request_cancel_error import (
        RequestCancelledError,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.executors.parallel_executor import (
        _pack_rank0_error,
        _raise_rank0_error,
    )
    from sglang.multimodal_gen.runtime.utils.device_errors import (
        DiffusionRuntimeError,
        is_out_of_memory_error,
        is_unrecoverable_device_error,
    )

    def rt(exc):
        ok, payload = decode_rank_data(
            encode_rank_data([False, _pack_rank0_error(exc)]), local_types()
        )
        assert ok is False
        return payload

    with pytest.raises(RequestCancelledError) as c:
        _raise_rank0_error(rt(RequestCancelledError(["r1", "r2"])))
    assert c.value.request_ids == ["r1", "r2"]
    with pytest.raises(torch.OutOfMemoryError) as oom:
        _raise_rank0_error(rt(torch.OutOfMemoryError("CUDA out of memory")))
    assert is_out_of_memory_error(oom.value) and not is_unrecoverable_device_error(
        oom.value
    )
    with pytest.raises(DiffusionRuntimeError, match="device fault"):
        _raise_rank0_error(rt(DiffusionRuntimeError("device fault")))
    with pytest.raises(RuntimeError, match=r"Error on rank 0 \(ValueError\): bad dim"):
        _raise_rank0_error(rt(ValueError("bad dim")))


def _make_two_rank_sync():
    import threading

    from sglang.multimodal_gen.runtime.disaggregation.deployment.payload import (
        _allowed_schedulers,
    )

    # The first lookup imports a stage and its loaders, which can take longer
    # than a rank waits for its peer.
    _allowed_schedulers()
    barrier = threading.Barrier(2)
    shared = {}

    def fake_broadcast(tensor, src=0, group=None):
        is_src = threading.current_thread().name == "rank0"
        if is_src:
            shared["val"] = tensor.clone()
        barrier.wait(timeout=5)
        if not is_src:
            tensor.copy_(shared["val"])
        barrier.wait(timeout=5)

    def run_two_ranks(fn):
        t0 = threading.Thread(target=fn, args=(0,), name="rank0")
        t1 = threading.Thread(target=fn, args=(1,), name="rank1")
        t0.start()
        t1.start()
        t0.join(timeout=5)
        t1.join(timeout=5)
        assert not t0.is_alive() and not t1.is_alive()

    return barrier, fake_broadcast, run_two_ranks


def test_broadcast_pyobj_encode_error_wakes_peers(monkeypatch):
    from sglang.multimodal_gen.runtime.disaggregation.deployment import payload
    from sglang.multimodal_gen.runtime.distributed import utils as dist_utils

    _, fake_broadcast, run_two_ranks = _make_two_rank_sync()
    monkeypatch.setattr(dist_utils.dist, "broadcast", fake_broadcast)
    # Only a scheduler may cost the import of every scheduler.
    monkeypatch.setattr(payload, "_allowed_schedulers", lambda: pytest.fail("imported"))

    errors = {}

    def run_rank(rank):
        try:
            dist_utils.broadcast_pyobj(
                [object()] if rank == 0 else [], rank=rank, dist_group=object(), src=0
            )
        except Exception as exc:
            errors[rank] = exc

    run_two_ranks(run_rank)
    assert isinstance(errors[0], TypeError)
    assert isinstance(errors[1], RuntimeError)
    assert "failed to serialize broadcast payload" in str(errors[1])


def test_parallel_executor_keeps_realtime_session_local_on_source_stage_broadcast(
    monkeypatch,
):
    import threading

    from sglang.multimodal_gen.runtime.distributed import utils as dist_utils
    from sglang.multimodal_gen.runtime.pipelines_core.executors import (
        parallel_executor as pe_mod,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
        PipelineStage,
        StageParallelismType,
    )
    from sglang.multimodal_gen.runtime.realtime.session import (
        BaseRealtimeState,
        RealtimeSession,
    )

    class _DummyRealtimeState(BaseRealtimeState):
        def __init__(self):
            self.tag = None

    class _TextSourceStage(PipelineStage):
        @property
        def parallelism_type(self):
            return StageParallelismType.MAIN_RANK_ONLY_AND_SEND_TO_OTHERS

        def forward(self, batch, server_args):
            state = batch.session.get_or_create_state(_DummyRealtimeState)
            state.tag = "rank0-updated"
            batch.prompt_embeds = [torch.tensor([[1.0, 2.0]])]
            batch.extra["vidu_prompt_changed"] = True
            batch.extra["caption_intervals"] = [(0.0, float("inf"))]
            return batch

    barrier, fake_broadcast, run_two_ranks = _make_two_rank_sync()
    monkeypatch.setattr(dist_utils.dist, "broadcast", fake_broadcast)
    monkeypatch.setattr(
        pe_mod.torch.distributed, "barrier", lambda: barrier.wait(timeout=5)
    )
    monkeypatch.setattr(pe_mod, "raise_if_cancelled", lambda _reqs: None)
    monkeypatch.setattr(pe_mod, "get_local_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        pe_mod, "get_cfg_group", lambda: SimpleNamespace(cpu_group=object(), ranks=[0])
    )
    monkeypatch.setattr(
        pe_mod, "get_world_group", lambda: SimpleNamespace(cpu_group=object())
    )
    monkeypatch.setattr(
        pe_mod,
        "get_world_rank",
        lambda: 0 if threading.current_thread().name == "rank0" else 1,
    )

    sessions = {0: RealtimeSession(), 1: RealtimeSession()}
    sessions[1].get_or_create_state(_DummyRealtimeState).tag = "rank1-local"
    results = {}
    errors = {}

    def run_rank(rank):
        try:
            executor = pe_mod.ParallelExecutor(server_args=_server_args())
            executor.component_residency_manager = Mock()
            executor._component_residency_request = lambda *a, **kw: (
                contextlib.nullcontext()
            )
            executor._check_peer_waits = lambda _stage: None
            executor.stage_runner = lambda _sa, fn: fn
            req = Req(prompt="hello", realtime_session_id="sess-1", block_idx=0)
            req.session = sessions[rank]
            args = _server_args(
                enable_cfg_parallel=False,
                profile=False,
                enable_layerwise_nvtx_marker=False,
            )
            results[rank] = executor.execute([_TextSourceStage()], req, args)
        except Exception as exc:
            errors[rank] = exc

    run_two_ranks(run_rank)
    assert not errors, f"Unexpected errors: {errors}"
    assert results[0].session is sessions[0]
    assert results[1].session is sessions[1]
    assert results[0].session.get_state(_DummyRealtimeState).tag == "rank0-updated"
    assert results[1].session.get_state(_DummyRealtimeState).tag == "rank1-local"
    torch.testing.assert_close(results[1].prompt_embeds[0], torch.tensor([[1.0, 2.0]]))
    assert results[1].extra["vidu_prompt_changed"] is True
    assert results[1].extra["caption_intervals"] == [(0.0, float("inf"))]
