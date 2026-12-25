"""CPU tests for the forward hot-reload example plugin against this SGLang tree.

CI does not install examples/plugins/forward_hot_reload, so the test loads it
from that directory through its declared entry point and sends its control RPCs
through Scheduler.handle_rpc_request on two gloo ranks. The scheduler and model
runner are specced stand-ins, and a recapture records the forward that a CUDA
graph would capture.
"""

import contextlib
import hashlib
import json
import os
import sys
import tomllib
import unittest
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

from sglang.srt.managers.io_struct import (  # noqa: E402
    RpcReqInput,
    RpcReqOutput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.model_executor.model_runner import ModelRunner  # noqa: E402
from sglang.srt.plugins import GENERAL_PLUGINS_GROUP, load_plugins  # noqa: E402
from sglang.srt.plugins.hook_registry import HookRegistry  # noqa: E402
from sglang.srt.runtime_context import (  # noqa: E402
    SpawnRanks,
    create_context,
    get_parallel,
    use_context,
)
from sglang.srt.server_args import ServerArgs  # noqa: E402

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
    runner.decode_cuda_graph_capture_bs = []
    runner.recapture_decode_cuda_graph.side_effect = graph.capture
    scheduler = create_autospec(Scheduler, instance=True)
    scheduler.tp_group = tp_group
    scheduler.tp_worker = SimpleNamespace(model_runner=runner)
    scheduler.is_fully_idle.return_value = True
    scheduler.flush_cache.return_value = True
    return scheduler


@contextlib.contextmanager
def _tp_rank(rank: int, directory: str, *, attn_dp_size=1, ep_size=1):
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
        args = ServerArgs(
            model_path="dummy", tp_size=2, attn_dp_size=attn_dp_size, ep_size=ep_size
        )
        context = create_context(args, role="test", ranks=SpawnRanks(world_rank=rank))
        with (
            use_context(context),
            get_parallel().override(tp_group=tp_group),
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
    """Deliver an RPC to one scheduler, as Engine.collective_rpc does to each,
    through the MessagePack IPC that multimodal models use."""
    request = msgpack_decode(
        msgpack_encode(RpcReqInput(method=method, parameters=parameters))
    )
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


def _attention_dp_ep(rank: int, directory: str) -> None:
    from sglang_forward_hot_reload import BUSY_REFUSAL

    candidate = _candidate(directory)
    reload = "plugin_forward_hot_reload"
    with _tp_rank(rank, directory, attn_dp_size=2, ep_size=2) as (scheduler, graph):
        original = graph.model.forward
        scheduler.is_fully_idle.return_value = get_parallel().attn_dp_rank == 0
        out = _rpc(scheduler, reload, **candidate)
        assert not out.success and BUSY_REFUSAL in out.message, out.message
        assert graph.model.forward == original and graph.replay() == 6

        scheduler.is_fully_idle.return_value = True
        graph.reject_next_capture = get_parallel().moe_ep_rank == 1
        out = _rpc(scheduler, reload, **candidate)
        assert not out.success and "capture rejected" in out.message, out.message
        assert graph.model.forward == original and graph.replay() == 6

        out = _rpc(scheduler, reload, status_dir=directory, **candidate)
        assert out.success and graph.replay() == 7, out.message
        report = json.loads((Path(directory) / f"rank-{rank}.json").read_text())
        assert report["attn_dp_size"] == report["ep_size"] == 2, report
        assert len(report["calls"]) == 2, report
        out = _rpc(scheduler, "plugin_restore_forward")
        assert out.success and graph.replay() == 6, out.message

        # Reporting happens after TP consensus. Only the RPC gather can
        # propagate a rank-local write failure to the other shard.
        status = str(Path(directory) / "missing") if rank == 1 else directory
        out = _rpc(scheduler, "plugin_restore_forward", status_dir=status)
        assert not out.success and "FileNotFoundError" in out.message, out.message

        # Only one shard receives the local RPC this step. The other exits
        # without joining a TP collective.
        if rank == 0:
            shard = SimpleNamespace(world_size=1)
            with get_parallel().override(
                enable_dp_attention_local_control_broadcast=True,
                attn_tp_group=shard,
                attn_cp_group=shard,
            ):
                out = _rpc(scheduler, reload, **candidate)
                assert not out.success, out.message
                assert "global control broadcast" in out.message, out.message
                assert graph.model.forward == original and graph.replay() == 6


def _recapture_shapes(rank: int, directory: str) -> None:
    config = SimpleNamespace(decode=SimpleNamespace(bs=[1, 2]))
    with (
        _tp_rank(rank=rank, directory=directory) as (scheduler, graph),
        patch(
            f"{PLUGIN_PACKAGE}.forward_hot_reload._graph_config", return_value=config
        ),
    ):
        out = _rpc(scheduler, "plugin_set_recapture_shapes", decode_bs=json.dumps([2]))
        assert out.success, out.message
        assert graph.replay() == 6
        assert config.decode.bs == [1, 2]


class TestForwardHotReloadPlugin(CustomTestCase):
    def _run_on_two_ranks(self, body) -> None:
        with TemporaryDirectory() as directory, _plugin_loaded():
            (Path(directory) / "candidate.py").write_text(CANDIDATE)
            fork_ranks(body, args=(directory,), nprocs=2)

    def test_reload_and_restore_switch_the_forward_on_every_rank(self):
        """A reload RPC sent through Scheduler.handle_rpc_request makes every TP rank
        serve the candidate, and a restore RPC brings the original forward back."""
        self._run_on_two_ranks(_reload_and_restore)

    def test_refused_reload_keeps_the_original_forward_on_every_rank(self):
        """A file that does not match its pinned hash, or a capture rejected on one
        rank, leaves every rank on the original forward and able to reload again."""
        self._run_on_two_ranks(_refused_reloads)

    def test_recapture_shapes_rpc_recaptures_the_original_on_every_rank(self):
        """plugin_set_recapture_shapes reaches the plugin through
        Scheduler.handle_rpc_request, recaptures the original forward and leaves
        the configured batch sizes as they were."""
        self._run_on_two_ranks(_recapture_shapes)

    def test_attention_dp_ep_agrees_across_shards_only_with_global_control(self):
        self._run_on_two_ranks(_attention_dp_ep)

    def test_unsupported_topologies_return_from_rpc_without_collectives(self):
        def unexpected_gather(*args, **kwargs):
            raise AssertionError("an unsupported deployment cannot join a gather")

        local = dict(attn_dp_size=2, enable_dp_attention_local_control_broadcast=True)
        graph = _DecodeGraph()
        scheduler = _scheduler(graph, tp_group=SimpleNamespace(cpu_group=None))
        with (
            _plugin_loaded(),
            patch.object(dist, "get_world_size", return_value=2),
            patch.object(dist, "all_gather_object", unexpected_gather),
            patch(
                "sglang.srt.managers.scheduler.control_request_all_gather_object",
                unexpected_gather,
            ),
        ):
            for fields, reason in (
                (dict(pp_size=2), "pipeline parallelism"),
                (dict(dp_size=2), "replica DP"),
                (local, "global control broadcast"),
                (dict(elastic_ep_backend="nixl"), "elastic EP"),
                ({}, "needs a Gloo TP CPU group"),
            ):
                args = ServerArgs(model_path="dummy", tp_size=2, **fields)
                backend = "gloo" if fields else "non-gloo"
                with (
                    self.subTest(fields=fields),
                    use_context(create_context(args, role="test")),
                    patch.object(dist, "get_backend", return_value=backend),
                ):
                    out = _rpc(scheduler, "plugin_restore_forward")
                    self.assertFalse(out.success)
                    self.assertIn(reason, out.message)
                    self.assertEqual(graph.replay(), 6)

    def test_control_calls_cross_the_messagepack_ipc(self):
        """A multimodal model carries RPCs over MessagePack, which takes only
        scalar parameters: every control call the plugin sends decodes as sent."""
        sent = []

        class Engine:
            def collective_rpc(self, method, **parameters):
                sent.append(RpcReqInput(method=method, parameters=parameters))
                (Path(parameters["status_dir"]) / "rank-0.json").write_text("{}")

        with TemporaryDirectory() as directory, _plugin_loaded():
            import sglang_forward_hot_reload as plugin

            path = Path(directory) / "candidate.py"
            path.write_text(CANDIDATE)
            plugin.hot_reload_forward(Engine(), str(path), prefill_graphs=True)
            plugin.restore_forward(Engine())
            plugin.set_recapture_shapes(
                Engine(), decode_bs=[8, 1], prefill_tokens=[256]
            )
        self.assertEqual(len(sent), 3)
        for request in sent:
            self.assertEqual(msgpack_decode(msgpack_encode(request)), request)


if __name__ == "__main__":
    unittest.main()
