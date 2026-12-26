"""Run two rank namespaces on one GPU, each using its own real graph."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.live_update.cuda_graph import observer, registry
from sglang.srt.live_update.worker import SchedulerAdapter


@pytest.mark.parametrize("region", [False, True])
def test_gpu_commit_and_undo(tmp_path, monkeypatch, region):
    monkeypatch.setenv("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "registered/unit/live_update")
    )
    from test_live_update_execution import (
        FLAGS,
        MODEL,
        SAMPLE,
        SAMPLER,
        Group,
        LiveUpdateManager,
        SourceTree,
        _module,
    )

    original = """class Model:
    def forward(self, x):
        y = x.neg()
        return y
"""
    if region:
        target = original.replace("x.neg()", "x.tanh()")
    else:
        original = original.replace("x.neg()", "x.clone()")
        target = original.replace("return y", "y.add_(3)\n        return y")
    tree = SourceTree(str(tmp_path))
    tree.write({MODEL: original, SAMPLER: SAMPLE})
    group = Group(tree)
    mgr = LiveUpdateManager(tree, group, **FLAGS)
    initial = tree.digest()
    x = torch.arange(32, device="cuda", dtype=torch.float32).reshape(2, 16)
    graphs = []
    for rank in group.ranks:
        module = _module(MODEL, original, observer._ROOT + MODEL)
        rank.modules[MODEL] = module
        rank.graph_step = None
        fn = module.Model().forward
        fn(x)
        graph = torch.cuda.CUDAGraph()
        with registry.get_registry().scope("decode"), torch.cuda.graph(graph):
            y = fn(x)
            out = y + y
        graphs.append((graph, out, fn))
        rank.runner = SimpleNamespace(
            eager_runner=None,
            decode_cuda_graph_runner=SimpleNamespace(
                backend=SimpleNamespace(_graphs={0: graph})
            ),
        )
        rank.scheduler = SimpleNamespace(tp_worker=SimpleNamespace())
        rank.graph_reuse_enabled = lambda rank=rank: (
            SchedulerAdapter.graph_reuse_enabled(rank)
        )
    try:
        for _ in range(2):
            result = mgr.commit(initial, files={MODEL: target})
            print(
                "COMMIT",
                result.success,
                result.graph_action,
                result.error_code,
                result.message,
                result.plan and result.plan.refused,
                result.seconds,
            )
            assert result.success and result.graph_action == (
                "reinstantiate" if region else "patch"
            )
            for graph, out, fn in graphs:
                graph.replay()
                expected = 2 * x.tanh() if region else 2 * (3 + x)
                assert torch.equal(out, expected) and torch.equal(out, 2 * fn(x))
            inverse = mgr.rollback()
            print("UNDO", inverse.success, inverse.graph_action, inverse.message)
            assert (
                inverse.success
                and inverse.graph_action == "undo"
                and inverse.tree_digest == initial
            )
            for graph, out, fn in graphs:
                graph.replay()
                assert torch.equal(out, -2 * x if region else 2 * x) and torch.equal(
                    out, 2 * fn(x)
                )
        assert not group.restarts and all(
            r.captures == 0 and r.flushes == 4 for r in group.ranks
        )
    finally:
        for g, _, _ in graphs:
            g.reset()
