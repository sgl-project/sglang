"""CPU unit tests for ``SkippableGraphNodes`` and its ``FullCudaGraphBackend`` wiring."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import (
    full_cuda_graph_backend as full_backend_module,
)
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend_utils import (
    skippable_graph_nodes as skippable_module,
)
from sglang.srt.model_executor.runner_backend_utils.skippable_graph_nodes import (
    SkippableGraphNodes,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeGraphCtx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeNode:
    def __init__(self, handle: int, kind: int):
        self._handle = handle
        self.kind = kind

    def __int__(self) -> int:
        return self._handle


class _FakeGraph:
    def __init__(self, raw: int, graph_exec: int):
        self._raw = raw
        self._exec = graph_exec
        self.instantiated = False
        self.replays = 0
        self.reset_called = False

    def raw_cuda_graph(self) -> int:
        return self._raw

    def raw_cuda_graph_exec(self) -> int:
        return self._exec

    def instantiate(self) -> None:
        self.instantiated = True

    def replay(self) -> None:
        self.replays += 1

    def reset(self) -> None:
        self.reset_called = True


class _FakeCudaRt:
    class cudaGraphNodeType:
        cudaGraphNodeTypeKernel = 1
        cudaGraphNodeTypeMemcpy = 2
        cudaGraphNodeTypeMemset = 3
        cudaGraphNodeTypeEventRecord = 4

    class cudaStreamCaptureStatus:
        cudaStreamCaptureStatusActive = 1

    def __init__(self, *, graph_handle: int, capture_id: int, nodes: list[_FakeNode]):
        self._graph_handle = graph_handle
        self._capture_id = capture_id
        self._nodes = nodes
        self.set_enabled_calls: list[tuple[int, int, int]] = []

    def cudaStreamGetCaptureInfo(self, _stream):
        return (
            0,
            self.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive,
            self._capture_id,
            self._graph_handle,
        )

    def cudaGraphGetNodes(self, _graph, count):
        if count == 0:
            return (0, None, len(self._nodes))
        return (0, list(self._nodes), len(self._nodes))

    def cudaGraphNodeGetType(self, node: _FakeNode):
        return (0, node.kind)

    def cudaGraphNodeSetEnabled(self, graph_exec: int, node: _FakeNode, enabled: int):
        self.set_enabled_calls.append((graph_exec, int(node), enabled))
        return (0,)


def _make_backend():
    device_module = SimpleNamespace(
        synchronize=mock.Mock(),
        graph=mock.Mock(side_effect=lambda **kw: _FakeGraphCtx()),
    )
    runner = SimpleNamespace(
        device_module=device_module,
        num_tokens_per_bs=1,
        capture_forward_mode=SimpleNamespace(name="DECODE"),
        enable_profile_cuda_graph=False,
    )
    tp_group = SimpleNamespace(barrier=mock.Mock())
    with mock.patch.object(
        full_backend_module,
        "get_parallel",
        return_value=SimpleNamespace(tp_group=tp_group),
    ):
        return FullCudaGraphBackend(runner)


class TestSkippableGraphNodes(CustomTestCase):
    def test_region_apply_dedup_and_forget(self):
        nodes = [_FakeNode(10, 1)]
        fake_rt = _FakeCudaRt(graph_handle=100, capture_id=1, nodes=nodes)
        kinds = (
            fake_rt.cudaGraphNodeType.cudaGraphNodeTypeKernel,
            fake_rt.cudaGraphNodeType.cudaGraphNodeTypeMemcpy,
            fake_rt.cudaGraphNodeType.cudaGraphNodeTypeMemset,
        )
        mgr = SkippableGraphNodes()
        graph = _FakeGraph(raw=100, graph_exec=200)

        with (
            mock.patch.object(skippable_module, "rt", fake_rt),
            mock.patch.object(skippable_module, "_NODE_KINDS", kinds),
            mock.patch.object(
                skippable_module,
                "checkCudaErrors",
                side_effect=lambda r: (
                    None if len(r) == 1 else (r[1] if len(r) == 2 else r[1:])
                ),
            ),
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
            mock.patch(
                "torch.cuda.current_stream",
                return_value=SimpleNamespace(cuda_stream=99),
            ),
        ):
            with mgr.region("sampled") as skippable:
                self.assertFalse(skippable)
                nodes.append(_FakeNode(15, 1))

            with mgr.capturing(), mgr.region("sampled") as skippable:
                self.assertTrue(skippable)
                nodes.append(_FakeNode(11, 1))
                nodes.append(_FakeNode(12, 4))  # event record: skipped
                nodes.append(_FakeNode(13, 2))

            # Default enabled=True matches initial state: no driver call.
            mgr.apply(graph)
            self.assertEqual(fake_rt.set_enabled_calls, [])

            # Disable once, repeat apply is deduplicated, re-enable fires once.
            mgr.enabled["sampled"] = False
            mgr.apply(graph)
            mgr.apply(graph)
            self.assertEqual(fake_rt.set_enabled_calls, [(200, 11, 0), (200, 13, 0)])

            mgr.enabled["sampled"] = True
            mgr.apply(graph)
            self.assertEqual(
                fake_rt.set_enabled_calls,
                [(200, 11, 0), (200, 13, 0), (200, 11, 1), (200, 13, 1)],
            )

            # Address reuse with a new capture_id drops stale node lists.
            fake_rt._capture_id = 2
            with mgr.capturing(), mgr.region("sampled"):
                nodes.append(_FakeNode(14, 3))
            self.assertEqual([int(n) for n in mgr._nodes[100]["sampled"]], [14])

            mgr.forget(graph)
            self.assertNotIn(100, mgr._nodes)
            self.assertNotIn(100, mgr._capture_id)
            self.assertEqual(mgr._state, {})

    def test_invalid_capture_preserves_region_body_exception(self):
        mgr = SkippableGraphNodes()
        fake_rt = _FakeCudaRt(graph_handle=0, capture_id=1, nodes=[])
        with (
            mock.patch.object(skippable_module, "rt", fake_rt),
            mock.patch.object(skippable_module, "_NODE_KINDS", (1,)),
            mock.patch.object(
                skippable_module, "checkCudaErrors", return_value=(2, 1, 0)
            ),
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
            mock.patch(
                "torch.cuda.current_stream",
                return_value=SimpleNamespace(cuda_stream=99),
            ),
            mgr.capturing(),
        ):
            with self.assertRaisesRegex(RuntimeError, "original capture error"):
                with mgr.region() as skippable:
                    self.assertFalse(skippable)
                    raise RuntimeError("original capture error")

    def test_full_cuda_graph_backend_wires_keep_graph_apply_and_forget(self):
        backend = _make_backend()
        fake_graph = _FakeGraph(raw=300, graph_exec=400)
        fake_skippable = mock.MagicMock(keep_graph=True, supported=True)
        shape = ShapeKey(size=4)

        with (
            mock.patch.object(full_backend_module, "SKIPPABLE", fake_skippable),
            mock.patch("torch.cuda.CUDAGraph", return_value=fake_graph) as graph_cls,
            mock.patch.object(full_backend_module, "_upload_cuda_graph"),
            mock.patch.object(
                full_backend_module, "has_replay_hooks", return_value=False
            ),
            mock.patch.object(full_backend_module, "sync_graph_pool_reader_events"),
        ):
            backend.capture_one(shape, lambda: "ok")
            graph_cls.assert_called_once_with(keep_graph=True)
            fake_skippable.capturing.assert_called_once_with()
            self.assertTrue(fake_graph.instantiated)

            out = backend.replay(shape, SimpleNamespace())
            self.assertEqual(out, "ok")
            fake_skippable.apply.assert_called_once_with(fake_graph)
            self.assertEqual(fake_graph.replays, 1)

            backend.cleanup()
            fake_skippable.forget.assert_called_once_with(fake_graph)
            self.assertTrue(fake_graph.reset_called)


if __name__ == "__main__":
    unittest.main()
