"""CPU tests for the forward hot-reload example plugin against this SGLang tree.

CI does not install examples/plugins/forward_hot_reload, so the test loads it
from that directory through its declared entry point and sends its control RPCs
through Scheduler.handle_rpc_request on two gloo ranks. The scheduler and model
runner are specced stand-ins, and a recapture records the forward that a CUDA
graph would capture.
"""

import contextlib
import gc
import hashlib
import json
import os
import sys
import tomllib
import unittest
import weakref
from importlib.metadata import EntryPoint
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import torch
import torch.distributed as dist

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import RpcReqInput, RpcReqOutput  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.model_executor.model_runner import ModelRunner  # noqa: E402
from sglang.srt.plugins import GENERAL_PLUGINS_GROUP, load_plugins  # noqa: E402
from sglang.srt.plugins.hook_registry import HookRegistry  # noqa: E402
from sglang.srt.runtime_context import get_parallel  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PLUGIN_DIR = (
    Path(__file__).resolve().parents[4] / "examples" / "plugins" / "forward_hot_reload"
)
PLUGIN_PACKAGE = "sglang_forward_hot_reload"
CANDIDATE = "def make_forward(original):\n    return lambda x: original(x) + 1\n"
# The original forward maps X to 6 and the candidate to 7.
X = torch.tensor([[2.0]])


@contextlib.contextmanager
def _plugin_loaded():
    """Run load_plugins() with the entry point the plugin's pyproject.toml declares,
    as for an installed plugin; remove its hook on exit."""
    pyproject = tomllib.loads((PLUGIN_DIR / "pyproject.toml").read_text())
    declared = pyproject["project"]["entry-points"][GENERAL_PLUGINS_GROUP]
    entry_points = [
        EntryPoint(name=name, value=value, group=GENERAL_PLUGINS_GROUP)
        for name, value in declared.items()
    ]
    with (
        patch.object(sys, "path", [str(PLUGIN_DIR), *sys.path]),
        patch.dict(os.environ, {"SGLANG_FORWARD_HOT_RELOAD": "1"}),
        patch("sglang.srt.plugins.entry_points", return_value=entry_points),
        patch("sglang.srt.plugins._plugins_loaded", False),
        patch.object(Scheduler, "handle_rpc_request", Scheduler.handle_rpc_request),
    ):
        try:
            load_plugins()
            yield
        finally:
            HookRegistry.reset()
            for name in [m for m in sys.modules if m.split(".")[0] == PLUGIN_PACKAGE]:
                del sys.modules[name]


class _DecodeGraph:
    """Stands in for a decode CUDA graph: replays the forward bound at capture."""

    def __init__(self):
        self.model = torch.nn.Linear(1, 1, bias=False)
        self.model.weight.data.fill_(3.0)
        self.reject_next_capture = False
        self.capture()

    def capture(self):
        if self.reject_next_capture:
            self.reject_next_capture = False
            raise RuntimeError("capture rejected")
        self.captured = self.model.forward

    def replay(self) -> float:
        return self.captured(X).item()


def _scheduler(graph: _DecodeGraph, tp_group):
    """Stand-ins specced on Scheduler and ModelRunner: a method the plugin calls
    that the real class no longer has fails the test."""
    runner = create_autospec(ModelRunner, instance=True)
    runner.model = graph.model
    runner.eager_runner = None
    runner.prefill_cuda_graph_runner = None
    runner.recapture_decode_cuda_graph.side_effect = graph.capture
    scheduler = create_autospec(Scheduler, instance=True)
    scheduler.tp_group = tp_group
    scheduler.tp_worker = SimpleNamespace(model_runner=runner)
    scheduler.is_fully_idle.return_value = True
    scheduler.flush_cache.return_value = True
    return scheduler


@contextlib.contextmanager
def _tp_rank(rank: int, directory: str):
    """Join a two-rank gloo world as one TP rank; yield its scheduler and graph."""
    dist.init_process_group(
        backend="gloo",
        init_method=(Path(directory) / "gloo-init").as_uri(),
        rank=rank,
        world_size=2,
    )
    tp_group = SimpleNamespace(world_size=2, cpu_group=dist.group.WORLD)
    graph = _DecodeGraph()
    try:
        with (
            get_parallel().override(
                attn_dp_enabled=False,
                attn_dp_size=1,
                num_dp_ranks=1,
                pp_size=1,
                tp_group=tp_group,
            ),
            # The plugin synchronizes the device around a recapture; CPU CI has none.
            patch("torch.cuda.synchronize"),
        ):
            yield _scheduler(graph=graph, tp_group=tp_group), graph
    finally:
        dist.destroy_process_group()


def _candidate(directory: str) -> dict:
    path = Path(directory) / "candidate.py"
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _rpc(scheduler, method: str, **parameters) -> RpcReqOutput:
    """Deliver an RPC to one scheduler, as Engine.collective_rpc does to each."""
    request = RpcReqInput(method=method, parameters=parameters)
    return Scheduler.handle_rpc_request(scheduler, request)


def _reload_and_restore(rank: int, directory: str) -> None:
    candidate = _candidate(directory)
    with _tp_rank(rank=rank, directory=directory) as (scheduler, graph):
        out = _rpc(
            scheduler, "plugin_forward_hot_reload", status_dir=directory, **candidate
        )
        assert out.success, out.message
        assert graph.replay() == 7
        report = json.loads((Path(directory) / f"rank-{rank}.json").read_text())
        assert report["active"] == candidate["sha256"], report

        out = _rpc(scheduler, "plugin_restore_forward")
        assert out.success, out.message
        assert graph.replay() == 6


def _refused_reloads(rank: int, directory: str) -> None:
    candidate = _candidate(directory)
    with _tp_rank(rank=rank, directory=directory) as (scheduler, graph):
        out = _rpc(
            scheduler,
            "plugin_forward_hot_reload",
            path=candidate["path"],
            sha256="0" * 64,
        )
        assert not out.success and "does not match sha256" in out.message, out.message
        assert graph.replay() == 6

        graph.reject_next_capture = rank == 1
        out = _rpc(scheduler, "plugin_forward_hot_reload", **candidate)
        assert not out.success and "capture rejected" in out.message, out.message
        assert graph.replay() == 6

        out = _rpc(scheduler, "plugin_forward_hot_reload", **candidate)
        assert out.success, out.message
        assert graph.replay() == 7


def _draft_capture_rollback(rank: int, directory: str) -> None:
    from sglang.srt.speculative.dspark_components import dspark_worker_v2 as dspark

    candidate = _candidate(directory)
    with (
        _tp_rank(rank=rank, directory=directory) as (scheduler, target),
        patch.object(dspark, "draft_pp_context", contextlib.nullcontext),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.current_stream", return_value=SimpleNamespace(cuda_stream=0)),
        patch("torch.cuda.is_current_stream_capturing", return_value=False),
        contextlib.ExitStack() as cleanup,
    ):
        cleanup.callback(gc.unfreeze)
        captured_forwards = []
        scheduler.tp_worker.model_runner.decode_cuda_graph_runner = target
        worker = scheduler.draft_worker = create_autospec(
            dspark.DSparkWorkerV2, instance=True
        )
        worker._hosts_draft = True
        worker._draft_context.side_effect = contextlib.nullcontext
        draft = worker.draft_model_runner = create_autospec(ModelRunner, instance=True)
        graph = _DecodeGraph()
        draft.model = graph.model
        draft.is_draft_worker = True
        draft.eager_runner = object()
        draft.prefill_cuda_graph_runner = None
        draft.decode_cuda_graph_runner = graph
        draft.recapture_decode_cuda_graph.side_effect = (
            ModelRunner.recapture_decode_cuda_graph.__get__(draft)
        )

        def capture():
            # Recapture can refreeze the heap while the old forward is still live.
            captured_forwards.append(weakref.ref(draft.model.forward))
            gc.freeze()
            # ModelRunner releases the old graph before attempting capture.
            draft.decode_cuda_graph_runner = None
            graph.capture()
            with patch("torch.cuda.is_current_stream_capturing", return_value=True):
                graph.replay()
            draft.decode_cuda_graph_runner = graph

        draft.init_decode_cuda_graph.side_effect = capture
        graph.reject_next_capture = rank == 1
        out = _rpc(scheduler, "plugin_forward_hot_reload", **candidate)
        assert not out.success and "capture rejected" in out.message, out.message
        assert target.replay() == draft.decode_cuda_graph_runner.replay() == 6
        gc.collect()
        assert captured_forwards[0]() is None

        out = _rpc(scheduler, "plugin_forward_hot_reload", **candidate)
        assert out.success, out.message
        active = captured_forwards[-1]
        assert target.replay() == 7
        assert draft.decode_cuda_graph_runner.replay() == 8

        # A rejected restore must keep the active candidate alive for retry.
        graph.reject_next_capture = rank == 1
        out = _rpc(scheduler, "plugin_restore_forward")
        assert not out.success and "capture rejected" in out.message, out.message
        assert active() is draft.model.forward
        assert target.replay() == 7
        assert draft.decode_cuda_graph_runner.replay() == 8

        out = _rpc(scheduler, "plugin_restore_forward")
        assert out.success, out.message
        assert target.replay() == draft.decode_cuda_graph_runner.replay() == 6
        gc.collect()
        assert active() is None


class TestForwardHotReloadPlugin(CustomTestCase):
    def _run_on_two_ranks(self, body, candidate=CANDIDATE) -> None:
        with TemporaryDirectory() as directory, _plugin_loaded():
            (Path(directory) / "candidate.py").write_text(candidate)
            fork_ranks(body, args=(directory,), nprocs=2)

    def test_reload_and_restore_switch_the_forward_on_every_rank(self):
        """A reload RPC sent through Scheduler.handle_rpc_request makes every TP rank
        serve the candidate, and a restore RPC brings the original forward back."""
        self._run_on_two_ranks(_reload_and_restore)

    def test_refused_reload_keeps_the_original_forward_on_every_rank(self):
        """A file that does not match its pinned hash, or a capture rejected on one
        rank, leaves every rank on the original forward and able to reload again."""
        self._run_on_two_ranks(_refused_reloads)

    def test_draft_capture_failure_rolls_back_both_graphs_on_every_rank(self):
        paired = CANDIDATE + (
            "def make_draft_forward(original):\n    return lambda x: original(x) + 2\n"
        )
        self._run_on_two_ranks(_draft_capture_rollback, paired)


if __name__ == "__main__":
    unittest.main()
