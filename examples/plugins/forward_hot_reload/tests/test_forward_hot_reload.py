"""The forward hot-reload RPCs across two TP ranks.

Two gloo processes on CPU; the model runner and the scheduler are stand-ins and
the "captured graph" is the forward the runner held at its last recapture. Needs
torch only.

Run:  python -m pytest examples/plugins/forward_hot_reload/tests -v
"""

import contextlib
import hashlib
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from sglang_forward_hot_reload import forward_hot_reload as fhr

CANDIDATES = {
    "plain": "def make_forward(orig):\n    return lambda x: orig(x) + 1\n",
    "tf32": (
        "import torch\n"
        "torch.backends.cuda.matmul.allow_tf32 = True\n"
        "def make_forward(orig):\n    return lambda x: orig(x) + 1\n"
    ),
    "weights": (
        "def make_forward(orig):\n"
        "    model = orig.__self__\n"
        "    model.weight.data = model.weight.data.clone()\n"
        "    return orig\n"
    ),
    "not_callable": "def make_forward(orig):\n    return 3\n",
    "tf32_not_callable": (
        "import torch\n"
        "torch.backends.cuda.matmul.allow_tf32 = True\n"
        "def make_forward(orig):\n    return 3\n"
    ),
    "eager_raises": (
        "import torch\n"
        "def make_forward(orig):\n"
        "    def forward(x):\n"
        "        if not torch.cuda.is_current_stream_capturing():\n"
        "            raise RuntimeError('fails eagerly')\n"
        "        return orig(x) + 1\n"
        "    return forward\n"
    ),
    "slow_everywhere": (
        "import time\n"
        "def make_forward(orig):\n"
        "    time.sleep(10)\n"
        "    return lambda x: orig(x) + 1\n"
    ),
    "slow_on_rank_1": (
        "import time\n"
        "import torch.distributed as dist\n"
        "def make_forward(orig):\n"
        "    if dist.get_rank() == 1:\n"
        "        time.sleep(10)\n"
        "    return lambda x: orig(x) + 1\n"
    ),
    "teardown": (
        "import torch\n"
        "torch._forward_hot_reload_test_patch = True\n"
        "def teardown():\n"
        "    torch._forward_hot_reload_test_patch = False\n"
        "def make_forward(orig):\n    return lambda x: orig(x) + 1\n"
    ),
    "teardown_not_callable": (
        "import torch\n"
        "torch._forward_hot_reload_test_patch = True\n"
        "def teardown():\n"
        "    torch._forward_hot_reload_test_patch = False\n"
        "def make_forward(orig):\n    return 3\n"
    ),
    "teardown_on_rank_0": (
        "import torch\n"
        "import torch.distributed as dist\n"
        "torch._forward_hot_reload_test_patch = dist.get_rank() == 0\n"
        "if dist.get_rank() == 0:\n"
        "    def teardown():\n"
        "        torch._forward_hot_reload_test_patch = False\n"
        "def make_forward(orig):\n    return lambda x: orig(x) + 1\n"
    ),
    "teardown_fails_on_rank_1": (
        "import torch.distributed as dist\n"
        "def teardown():\n"
        "    if dist.get_rank() == 1:\n"
        "        raise RuntimeError('teardown failed')\n"
        "def make_forward(orig):\n    return lambda x: orig(x) + 1\n"
    ),
    "layer": (
        "def make_forward(orig):\n    return lambda x: orig(x) + 1\n"
        "def make_layer_forward(orig):\n    return lambda x: orig(x) + 10\n"
    ),
    "layer_teardown": (
        "import torch\n"
        "torch._forward_hot_reload_test_patch = True\n"
        "def teardown():\n"
        "    torch._forward_hot_reload_test_patch = False\n"
        "def make_forward(orig):\n    return lambda x: orig(x) + 1\n"
        "def make_layer_forward(orig):\n    return lambda x: orig(x) + 10\n"
    ),
}


# What a decode runner reads its batch sizes from (get_exec().graph.cuda_graph_config).
GRAPH_CONFIG = types.SimpleNamespace(
    decode=types.SimpleNamespace(bs=[1, 2, 4, 8]),
    prefill=types.SimpleNamespace(bs=[64, 128, 256]),
)


class Runner:
    def __init__(self):
        self.model = torch.nn.Linear(1, 1, bias=False)
        self.model.weight.data.fill_(3)
        self.eager_runner = object()
        self.prefill_cuda_graph_runner = None
        self.fail_once = False
        self.stall_s = 0
        self.recapture_decode_cuda_graph()

    def recapture_decode_cuda_graph(self):
        if self.fail_once:
            self.fail_once = False
            raise ValueError("capture rejected")
        time.sleep(self.stall_s)
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            self.model.forward(torch.tensor([[1.0]]))
        self.replay = self.model.forward
        # As ModelRunner.init_decode_cuda_graph() records its runner's sizes.
        self.decode_cuda_graph_capture_bs = list(GRAPH_CONFIG.decode.bs)


class PrefillRunner(Runner):
    """A runner whose prefill graph captures its layer model's forward: the
    "captured prefill graph" is the layer forward bound at its last recapture."""

    def __init__(self):
        self.layer = torch.nn.Linear(1, 1, bias=False)
        self.layer.weight.data.fill_(5)
        super().__init__()
        self.is_draft_worker = False
        self.prefill_cuda_graph_runner = types.SimpleNamespace(
            prefill_backend_name="breakable",
            layer_model=self.layer,
            capture_num_tokens=list(GRAPH_CONFIG.prefill.bs),
        )
        self.prefill_replay = self.layer.forward

    def recapture_prefill_and_decode(self):
        if self.fail_once:
            self.fail_once = False
            raise ValueError("capture rejected")
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            self.layer.forward(torch.tensor([[1.0]]))
        self.prefill_replay = self.layer.forward
        self.recapture_decode_cuda_graph()


def _recapture_prefill(runner, *, expected_backend):
    runner.recapture_prefill_and_decode()


def engine(runner_cls=Runner):
    runner = runner_cls()
    scheduler = types.SimpleNamespace(
        tp_group=types.SimpleNamespace(cpu_group=dist.group.WORLD),
        tp_worker=types.SimpleNamespace(model_runner=runner),
        flush_cache=lambda: True,
        is_fully_idle=lambda: True,
    )
    return runner, scheduler


def _loader(root, rank):
    """load(scheduler, name, **kwargs) reloads root/<name>.py on this rank and
    checks the report it wrote to the status directory."""
    status = root / "status"

    def load(scheduler, name, **kwargs):
        path = root / f"{name}.py"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        out = fhr.hot_reload_forward(
            scheduler,
            path=str(path),
            sha256=digest,
            status_dir=str(status),
            **kwargs,
        )
        assert (status / f"rank-{rank}.json").read_text() == out
        return json.loads(out)

    return load


def join(rank, root):
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
    )


def enter_patches(stack, **environ):
    """The patches every rank runs under."""
    stack.enter_context(patch("torch.cuda.synchronize"))
    # The stand-in runner marks its recapture as a capture.
    stack.enter_context(patch("torch.cuda.is_available", return_value=True))
    stack.enter_context(
        patch("torch.cuda.is_current_stream_capturing", return_value=False)
    )
    stack.enter_context(
        patch.dict(os.environ, {"SGLANG_FORWARD_HOT_RELOAD": "1", **environ})
    )
    stack.enter_context(
        patch.object(
            fhr,
            "_parallel",
            return_value=types.SimpleNamespace(num_dp_ranks=1, pp_size=1),
        )
    )
    stack.enter_context(patch.object(fhr, "_graph_config", return_value=GRAPH_CONFIG))


def stuck_rank_main(rank, root):
    """Rank 0's capture fails while rank 1 is still capturing, as a rank blocked
    on a collective that rank 0 never joins would be: neither rank waits on."""
    root = Path(root)
    join(rank, root)
    case = unittest.TestCase()
    try:
        with contextlib.ExitStack() as stack:
            enter_patches(stack, **{fhr.CAPTURE_EXIT_TIMEOUT_ENV: "1"})
            runner, scheduler = engine()
            runner.fail_once = rank == 0
            runner.stall_s = 5 if rank == 1 else 0
            path = root / "plain.py"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            started = time.monotonic()
            with case.assertRaisesRegex(
                SystemExit, "did not finish capturing within 1 s"
            ):
                fhr.hot_reload_forward(scheduler, path=str(path), sha256=digest)
            assert time.monotonic() - started < 4 + runner.stall_s
            assert runner.forward_hot_reload_slot.broken
    finally:
        dist.destroy_process_group()


def rank_main(rank, root):
    root = Path(root)
    join(rank, root)
    case = unittest.TestCase()
    x = torch.tensor([[2.0]])
    try:
        with contextlib.ExitStack() as stack:
            enter_patches(stack)
            load = _loader(root, rank)

            # Out and back twice; nothing is left behind.
            runner, scheduler = engine()
            for _ in range(2):
                out = load(scheduler, "plain")
                assert out["active"] != fhr.ORIGINAL and out["capture_s"] >= 0, out
                assert runner.replay(x).item() == 7
                back = json.loads(fhr.restore_forward(scheduler))
                assert back["active"] == fhr.ORIGINAL and back["env_moved"] == []
                assert runner.replay(x).item() == 6
            assert runner.forward_hot_reload_slot.guard.moved()["flags"] == []

            # Each rank's calls: one under capture at the swap, eager ones after.
            out = load(scheduler, "plain")
            idle = {"capture": 1, "eager": 0, "eager_fallback": 0}
            assert out["calls"] == [idle, idle], out
            runner.replay(x)
            runner.replay(x)
            back = json.loads(fhr.restore_forward(scheduler))
            served = {"capture": 1, "eager": 2, "eager_fallback": 0}
            assert back["calls"] == [served, served], back

            # A candidate that fails eagerly fails the call, unless eager calls
            # fall back to the original forward.
            load(scheduler, "eager_raises")
            with case.assertRaisesRegex(RuntimeError, "fails eagerly"):
                runner.replay(x)
            fhr.restore_forward(scheduler)
            load(scheduler, "eager_raises", eager_fallback=True)
            assert runner.replay(x).item() == 6
            back = json.loads(fhr.restore_forward(scheduler))
            assert back["calls"][rank]["eager_fallback"] == 1, back

            # make_forward past the deadline, on every rank or on one: every
            # rank refuses it and keeps the original forward.
            for name in ("slow_everywhere", "slow_on_rank_1"):
                started = time.monotonic()
                with case.assertRaisesRegex(RuntimeError, "longer than 0.5 s"):
                    load(scheduler, name, build_timeout_s=0.5)
                assert time.monotonic() - started < 5
                assert runner.replay(x).item() == 6

            # teardown() runs at the restore, and another candidate waits for it.
            load(scheduler, "teardown")
            assert torch._forward_hot_reload_test_patch is True
            with case.assertRaisesRegex(RuntimeError, "restore the active candidate"):
                load(scheduler, "plain")
            assert runner.replay(x).item() == 7
            fhr.restore_forward(scheduler)
            assert torch._forward_hot_reload_test_patch is False
            assert runner.replay(x).item() == 6

            # So does it when the candidate is refused, or its capture rejected on
            # one rank, before the previous forward serves again.
            with case.assertRaisesRegex(RuntimeError, "must return a callable"):
                load(scheduler, "teardown_not_callable")
            assert torch._forward_hot_reload_test_patch is False
            runner.fail_once = rank == 1
            with case.assertRaisesRegex(RuntimeError, "kept the previous forward"):
                load(scheduler, "teardown")
            assert torch._forward_hot_reload_test_patch is False
            digest = hashlib.sha256((root / "teardown.py").read_bytes()).hexdigest()
            assert fhr._module_name(digest) not in sys.modules
            assert runner.replay(x).item() == 6

            # Refusals that leave the engine serving its forward.
            path = root / "plain.py"
            with case.assertRaisesRegex(RuntimeError, "does not match sha256"):
                fhr.hot_reload_forward(scheduler, path=str(path), sha256="0" * 64)
            with case.assertRaisesRegex(RuntimeError, "must return a callable"):
                load(scheduler, "not_callable")
            assert runner.replay(x).item() == 6
            assert not runner.forward_hot_reload_slot.broken

            # A capture rejected on one rank: every rank keeps the previous forward.
            runner.fail_once = rank == 1
            with case.assertRaisesRegex(RuntimeError, "kept the previous forward"):
                load(scheduler, "plain")
            assert runner.replay(x).item() == 6
            assert runner.forward_hot_reload_slot.active == fhr.ORIGINAL
            load(scheduler, "plain")
            assert runner.replay(x).item() == 7
            fhr.restore_forward(scheduler)

            # A candidate that turns TF32 on runs; the return to the original
            # forward stops the engine, and nothing more is accepted.
            try:
                runner, scheduler = engine()
                load(scheduler, "tf32")
                assert runner.replay(x).item() == 7
                with case.assertRaisesRegex(
                    SystemExit,
                    "original forward restored but .*tf32_matmul False -> True",
                ):
                    fhr.restore_forward(scheduler)
                assert runner.forward_hot_reload_slot.broken
                with case.assertRaisesRegex(RuntimeError, "earlier swap"):
                    load(scheduler, "plain")
            finally:
                torch.backends.cuda.matmul.allow_tf32 = False

            # The same candidate refused at build, or with its capture rejected
            # on one rank, has still run: the original forward keeps serving in
            # the state it left, so the engine stops.
            for name, rejecting_rank in (("tf32_not_callable", None), ("tf32", 1)):
                try:
                    runner, scheduler = engine()
                    runner.fail_once = rank == rejecting_rank
                    with case.assertRaisesRegex(
                        SystemExit,
                        "kept the original forward after a .* but "
                        ".*tf32_matmul False -> True",
                    ):
                        load(scheduler, name)
                    assert runner.forward_hot_reload_slot.broken
                    assert runner.forward_hot_reload_slot.active == fhr.ORIGINAL
                    assert runner.replay(x).item() == 6
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = False

            # A factory that replaced a weight's storage stops the engine.
            runner, scheduler = engine()
            with case.assertRaisesRegex(SystemExit, "make_forward changed the weights"):
                load(scheduler, "weights")

            # A candidate that defines teardown() on rank 0 only: both ranks
            # take the teardown path together, rank 1 running none.
            runner, scheduler = engine()
            load(scheduler, "teardown_on_rank_0")
            back = json.loads(fhr.restore_forward(scheduler))
            assert back["active"] == fhr.ORIGINAL and runner.replay(x).item() == 6
            assert torch._forward_hot_reload_test_patch is False

            # A TP CPU group other than Gloo cannot run the capture exit check.
            runner, scheduler = engine()
            with patch.object(fhr, "_cpu_backend", return_value="mooncake-cpu"):
                with case.assertRaisesRegex(RuntimeError, "needs a Gloo TP CPU group"):
                    load(scheduler, "plain")
            assert runner.replay(x).item() == 6

            # A teardown that fails on one rank leaves the ranks in different
            # states, so the engine stops.
            runner, scheduler = engine()
            load(scheduler, "teardown_fails_on_rank_1")
            with case.assertRaisesRegex(
                SystemExit, r"restoring the original forward, and its teardown\(\)"
            ):
                fhr.restore_forward(scheduler)
            assert runner.forward_hot_reload_slot.broken

            # Once the restore's teardown has run the candidate cannot serve
            # again, so a capture rejected on one rank stops the engine.
            runner, scheduler = engine()
            load(scheduler, "teardown")
            runner.fail_once = rank == 1
            with case.assertRaisesRegex(
                SystemExit, r"teardown\(\) ran, but capturing the original forward"
            ):
                fhr.restore_forward(scheduler)
            assert torch._forward_hot_reload_test_patch is False
            assert runner.forward_hot_reload_slot.broken

            # Ranks agree within their TP group only: more than one DP rank is
            # refused.
            runner, scheduler = engine()
            dp = types.SimpleNamespace(num_dp_ranks=2, pp_size=1)
            with patch.object(fhr, "_parallel", return_value=dp):
                with case.assertRaisesRegex(RuntimeError, "tensor parallelism only"):
                    load(scheduler, "plain")
            assert runner.replay(x).item() == 6

            # A prefill CUDA graph would skip the swapped forward.
            runner, scheduler = engine()
            runner.prefill_cuda_graph_runner = object()
            with case.assertRaisesRegex(RuntimeError, "needs eager prefill"):
                load(scheduler, "plain")
            assert runner.replay(x).item() == 6

            # Without the environment switch nothing is loaded.
            runner, scheduler = engine()
            os.environ["SGLANG_FORWARD_HOT_RELOAD"] = "0"
            with case.assertRaisesRegex(RuntimeError, "SGLANG_FORWARD_HOT_RELOAD=1"):
                load(scheduler, "plain")
            assert runner.replay(x).item() == 6
    finally:
        dist.destroy_process_group()


def shapes_rank_main(rank, root):
    """Recapture shapes: the original forward is recaptured at them at once, and
    every later swap and restore at them too, until None."""
    root = Path(root)
    join(rank, root)
    case = unittest.TestCase()
    x = torch.tensor([[2.0]])
    try:
        with contextlib.ExitStack() as stack:
            enter_patches(stack)
            load = _loader(root, rank)
            runner, scheduler = engine()
            out = json.loads(fhr.set_recapture_shapes(scheduler, decode_bs=[8, 1]))
            assert out["decode_bs"] == [1, 8], out
            assert GRAPH_CONFIG.decode.bs == [1, 2, 4, 8]
            assert load(scheduler, "plain")["decode_bs"] == [1, 8]
            assert runner.replay(x).item() == 7
            back = json.loads(fhr.restore_forward(scheduler))
            assert back["decode_bs"] == [1, 8] and runner.replay(x).item() == 6
            with case.assertRaisesRegex(RuntimeError, "some of the launch sizes"):
                fhr.set_recapture_shapes(scheduler, decode_bs=[16])
            with case.assertRaisesRegex(RuntimeError, "captures no prefill graphs"):
                fhr.set_recapture_shapes(scheduler, prefill_tokens=[64])
            with case.assertRaisesRegex(RuntimeError, "ranks disagree"):
                fhr.set_recapture_shapes(scheduler, decode_bs=[1] if rank else [8])
            load(scheduler, "plain")
            with case.assertRaisesRegex(RuntimeError, "restore the original forward"):
                fhr.set_recapture_shapes(scheduler, decode_bs=[1])
            fhr.restore_forward(scheduler)
            # A capture rejected on one rank keeps the previous shapes.
            runner.fail_once = rank == 1
            with case.assertRaisesRegex(RuntimeError, "kept the previous forward"):
                fhr.set_recapture_shapes(scheduler, decode_bs=[1])
            assert runner.decode_cuda_graph_capture_bs == [1, 8]
            out = json.loads(fhr.set_recapture_shapes(scheduler))
            assert out["decode_bs"] == [1, 2, 4, 8], out
            assert load(scheduler, "plain")["decode_bs"] == [1, 2, 4, 8]
            fhr.restore_forward(scheduler)
            assert GRAPH_CONFIG.decode.bs == [1, 2, 4, 8]
    finally:
        dist.destroy_process_group()


def candidate_buckets_rank_main(rank, root):
    """candidate_buckets recaptures only the candidate at a strict subset,
    restores the original at the full launch grid, and rolls back to the full
    grid if the post-swap binding check fails."""
    root = Path(root)
    join(rank, root)
    case = unittest.TestCase()
    x = torch.tensor([[2.0]])

    class _StubGrid:
        def __init__(self, scheduler, runner, requested):
            self.full_buckets = tuple(GRAPH_CONFIG.decode.bs)
            self.buckets = tuple(requested)
            self.fail_reduced = False

        def check(self, scheduler, runner, *, reduced: bool) -> None:
            expected = list(self.buckets if reduced else self.full_buckets)
            if reduced and self.fail_reduced:
                raise RuntimeError("reduced grid check failed")
            if runner.decode_cuda_graph_capture_bs != expected:
                raise RuntimeError(
                    f"expected {expected}, got {runner.decode_cuda_graph_capture_bs}"
                )

    try:
        with contextlib.ExitStack() as stack:
            enter_patches(stack)
            load = _loader(root, rank)
            runner, scheduler = engine()

            with patch.object(fhr, "CandidateGrid", _StubGrid):
                out = load(scheduler, "plain", candidate_buckets=[2, 8])
                assert out["decode_bs"] == [2, 8], out
                assert runner.replay(x).item() == 7
                back = json.loads(fhr.restore_forward(scheduler))
                assert back["decode_bs"] == [1, 2, 4, 8], back
                assert runner.replay(x).item() == 6

                # A failed post-swap check must restore original at the full grid.
                def _make_failing_grid(sched, run, requested):
                    grid = _StubGrid(sched, run, requested)
                    grid.fail_reduced = True
                    return grid

                with patch.object(fhr, "CandidateGrid", side_effect=_make_failing_grid):
                    with case.assertRaisesRegex(
                        RuntimeError, "reduced grid check failed"
                    ):
                        load(scheduler, "plain", candidate_buckets=[2, 8])
                assert runner.replay(x).item() == 6
                assert runner.decode_cuda_graph_capture_bs == [1, 2, 4, 8]
                assert runner.forward_hot_reload_slot.candidate_grid is None

                # A teardown candidate whose reduced check fails must also unwind.
                with patch.object(fhr, "CandidateGrid", side_effect=_make_failing_grid):
                    with case.assertRaisesRegex(
                        RuntimeError, "reduced grid check failed"
                    ):
                        load(scheduler, "teardown", candidate_buckets=[2, 8])
                assert torch._forward_hot_reload_test_patch is False
                assert runner.replay(x).item() == 6
                assert runner.decode_cuda_graph_capture_bs == [1, 2, 4, 8]
                assert runner.forward_hot_reload_slot.candidate_grid is None
    finally:
        dist.destroy_process_group()


def prefill_rank_main(rank, root):
    """Swaps, rollbacks and restores that bind the prefill layer forward too:
    the outer forward maps x to 3x (candidate 3x + 1), the layer to 5x (+ 10)."""
    root = Path(root)
    join(rank, root)
    case = unittest.TestCase()
    x = torch.tensor([[2.0]])
    try:
        with contextlib.ExitStack() as stack:
            enter_patches(stack)
            stack.enter_context(
                patch.object(fhr, "recapture_prefill_and_decode", _recapture_prefill)
            )
            load = _loader(root, rank)
            runner, scheduler = engine(PrefillRunner)
            original_layer = runner.layer.forward

            # A candidate without make_layer_forward binds neither forward, and a
            # restore before any prefill swap succeeded does nothing.
            with case.assertRaisesRegex(RuntimeError, "requires make_layer_forward"):
                load(scheduler, "plain", prefill_graphs=True)
            assert runner.layer.forward == original_layer
            back = json.loads(fhr.restore_forward(scheduler))
            assert back["active"] == fhr.ORIGINAL and back["capture_s"] is None, back

            # Out and back: both forwards swap, and both come back.
            out = load(scheduler, "layer", prefill_graphs=True)
            assert out["prefill_backend"] == "breakable", out
            assert out["calls"][rank]["layer_capture"] == 1, out
            assert (
                runner.replay(x).item() == 7 and runner.prefill_replay(x).item() == 20
            )
            back = json.loads(fhr.restore_forward(scheduler))
            assert back["active"] == fhr.ORIGINAL, back
            assert (
                runner.replay(x).item() == 6 and runner.prefill_replay(x).item() == 10
            )
            assert runner.layer.forward == original_layer

            # A capture rejected on one rank: every rank keeps both previous forwards.
            runner.fail_once = rank == 1
            with case.assertRaisesRegex(RuntimeError, "kept the previous forward"):
                load(scheduler, "layer", prefill_graphs=True)
            assert (
                runner.replay(x).item() == 6 and runner.prefill_replay(x).item() == 10
            )
            assert runner.layer.forward == original_layer

            # teardown() runs at the restore, which brings back both forwards.
            load(scheduler, "layer_teardown", prefill_graphs=True)
            assert torch._forward_hot_reload_test_patch is True
            fhr.restore_forward(scheduler)
            assert torch._forward_hot_reload_test_patch is False
            assert runner.prefill_replay(x).item() == 10
    finally:
        dist.destroy_process_group()


def prefill_refusals_rank_main(rank, root):
    """Prefill swaps that every rank refuses before binding either forward."""
    root = Path(root)
    join(rank, root)
    case = unittest.TestCase()
    x = torch.tensor([[2.0]])
    try:
        with contextlib.ExitStack() as stack:
            enter_patches(stack)
            stack.enter_context(
                patch.object(fhr, "recapture_prefill_and_decode", _recapture_prefill)
            )
            load = _loader(root, rank)
            runner, scheduler = engine(PrefillRunner)
            # Under custom all-reduce's registered capture a fresh pool would leak.
            with patch.object(
                fhr.custom_allreduce, "capture_mode", return_value="registered"
            ):
                with case.assertRaisesRegex(RuntimeError, "registered capture"):
                    load(scheduler, "layer", prefill_graphs=True)
            # The eager fallback would run the candidate layer forward again.
            with case.assertRaisesRegex(ValueError, "eager_fallback"):
                load(scheduler, "layer", prefill_graphs=True, eager_fallback=True)
            # The swap binds the model's own forward as the outer one.
            runner.prefill_cuda_graph_runner.layer_model = runner.model
            with case.assertRaisesRegex(RuntimeError, "layer model is the model"):
                load(scheduler, "layer", prefill_graphs=True)
            assert (
                runner.replay(x).item() == 6 and runner.prefill_replay(x).item() == 10
            )

            # Without prefill graphs make_layer_forward would be served nowhere.
            runner, scheduler = engine()
            with case.assertRaisesRegex(RuntimeError, "runs prefill eagerly"):
                load(scheduler, "layer", prefill_graphs=True)
            assert runner.replay(x).item() == 6
    finally:
        dist.destroy_process_group()


class TestForwardHotReload(unittest.TestCase):
    def _on_two_ranks(self, main):
        with tempfile.TemporaryDirectory() as d:
            for name, text in CANDIDATES.items():
                (Path(d) / f"{name}.py").write_text(text)
            (Path(d) / "status").mkdir()
            mp.spawn(main, args=(d,), nprocs=2)

    def test_every_rank_agrees_and_rolls_back_together(self):
        self._on_two_ranks(rank_main)

    def test_recapture_shapes_hold_for_every_later_swap(self):
        self._on_two_ranks(shapes_rank_main)

    def test_candidate_buckets_swaps_restores_and_rolls_back_on_check_failure(self):
        self._on_two_ranks(candidate_buckets_rank_main)

    def test_prefill_layer_forward_swaps_with_the_outer_one(self):
        self._on_two_ranks(prefill_rank_main)

    def test_prefill_swaps_refused_before_binding_either_forward(self):
        self._on_two_ranks(prefill_refusals_rank_main)

    def test_a_rank_left_capturing_stops_the_engine(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "plain.py").write_text(CANDIDATES["plain"])
            mp.spawn(stuck_rank_main, args=(d,), nprocs=2)

    def test_recapture_captures_custom_allreduce_by_copy_in(self):
        events = []

        @contextlib.contextmanager
        def copy_in():
            events.append("copy-in")
            yield
            events.append("registered again")

        runner = types.SimpleNamespace(
            prefill_cuda_graph_runner=None,
            eager_runner=None,
            recapture_decode_cuda_graph=lambda: events.append("recapture"),
        )
        with patch.object(fhr.custom_allreduce, "copy_in", copy_in):
            fhr._recapture(runner)
        self.assertEqual(events, ["copy-in", "recapture", "registered again"])

        events.clear()
        with (
            patch.object(fhr.custom_allreduce, "copy_in", copy_in),
            patch.object(
                fhr,
                "recapture_prefill_and_decode",
                lambda runner, expected_backend: events.append(expected_backend),
            ),
        ):
            fhr._recapture(runner, prefill_backend="breakable")
        self.assertEqual(events, ["copy-in", "breakable", "registered again"])

    def test_recapture_shapes_apply_only_during_the_capture(self):
        config = types.SimpleNamespace(
            decode=types.SimpleNamespace(bs=[1, 2, 4, 8]),
            prefill=types.SimpleNamespace(bs=[64, 128, 256]),
        )
        seen = []
        runner = types.SimpleNamespace(
            prefill_cuda_graph_runner=None, eager_runner=None
        )
        with (
            patch.object(fhr, "_graph_config", return_value=config),
            patch.object(
                fhr,
                "recapture_prefill_and_decode",
                lambda runner, expected_backend: seen.append(
                    (list(config.prefill.bs), list(config.decode.bs))
                ),
            ),
        ):
            fhr._recapture(
                runner,
                prefill_backend="breakable",
                decode_bs=[1, 8],
                prefill_tokens=[128],
            )
        self.assertEqual(seen, [([128], [1, 8])])
        self.assertEqual(config.prefill.bs, [64, 128, 256])
        self.assertEqual(config.decode.bs, [1, 2, 4, 8])


if __name__ == "__main__":
    unittest.main()
