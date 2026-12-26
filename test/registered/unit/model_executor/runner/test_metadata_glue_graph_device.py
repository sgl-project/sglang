"""``MetadataGlueGraph`` capture dispatches to the device's graph API — CPU-only.

The glue graph captures ``init_forward_metadata_out_graph`` through
``torch.cuda``/``torch.npu`` selected from the device passed at construction.
On a host without torch_npu, ``torch.npu`` and the ``torch_npu`` module are
replaced by recording stand-ins so the NPU branch can be checked.
"""

import contextlib
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeNpu:
    """Recording stand-in for ``torch.npu``."""

    def __init__(self):
        self.streams = []
        self.graphs = []
        self.graph_calls = []
        self.events = []
        self.memory = SimpleNamespace(
            _set_allocator_settings=lambda s: self.events.append("settings:" + s)
        )

    def Stream(self, device=None, priority=0):
        stream = mock.Mock(device=device, priority=priority)
        self.streams.append(stream)
        return stream

    def NPUGraph(self):
        graph = mock.Mock()
        self.graphs.append(graph)
        return graph

    def graph(self, graph, stream=None, **kwargs):
        self.graph_calls.append((graph, stream, kwargs))
        self.events.append("graph")
        return contextlib.nullcontext()


class _RecordingBackend:
    attn_backend_list = None
    requires_eager_metadata = False

    def __init__(self):
        self.calls = 0
        self.forward_metadata = None

    def requires_eager_metadata_for(self, forward_mode):
        return False

    def init_forward_metadata_out_graph(self, fb_view):
        self.calls += 1
        self.forward_metadata = SimpleNamespace(calls=self.calls)


class TestMetadataGlueGraphDevice(CustomTestCase):
    def _fake_npu(self):
        fake = _FakeNpu()
        return (
            fake,
            mock.patch.object(torch, "npu", fake, create=True),
            mock.patch.dict(sys.modules, {"torch_npu": mock.Mock()}),
        )

    def test_npu_device_captures_through_torch_npu(self):
        fake, patch_npu, patch_module = self._fake_npu()
        backend = _RecordingBackend()
        fb_view = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        no_expandable = mock.patch.dict(
            os.environ, {"PYTORCH_NPU_ALLOC_CONF": "", "PYTORCH_ALLOC_CONF": ""}
        )
        with patch_npu, patch_module, no_expandable:
            glue = MetadataGlueGraph("npu", strict=True)
            for _ in range(MetadataGlueGraph.NUM_WARMUP + 1):
                glue.run(backend, fb_view, "k")
            self.assertTrue(glue.is_captured("k"))
            # The replay re-installs the captured metadata object and replays.
            backend.forward_metadata = None
            glue.replay("k")
        self.assertIs(backend.forward_metadata, glue._states["k"]["meta"][0][1])
        self.assertEqual(glue.replays, 1)
        self.assertEqual(len(fake.streams), 1)
        self.assertEqual(fake.streams[0].device, glue.device)
        self.assertEqual(len(fake.graphs), 1)
        ((graph, stream, kwargs),) = fake.graph_calls
        self.assertIs(graph, fake.graphs[0])
        self.assertIs(stream, fake.streams[0])
        self.assertEqual(kwargs, {"capture_error_mode": "thread_local"})
        # NUM_WARMUP eager runs, then one eager run of the replay the capture
        # records without executing; the second run is a graph replay.
        self.assertEqual(backend.calls, MetadataGlueGraph.NUM_WARMUP + 1)
        self.assertEqual(fake.events, ["graph"])

    def test_npu_pool_is_allocated_without_expandable_segments(self):
        fake, patch_npu, patch_module = self._fake_npu()
        backend = _RecordingBackend()
        fb_view = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        with (
            patch_npu,
            patch_module,
            mock.patch.dict(
                os.environ,
                {
                    "PYTORCH_NPU_ALLOC_CONF": (
                        "max_split_size_mb:512,expandable_segments:True"
                    )
                },
            ),
        ):
            glue = MetadataGlueGraph("npu", strict=True)
            for _ in range(MetadataGlueGraph.NUM_WARMUP + 1):
                glue.run(backend, fb_view, "k")
            # The setting is process-wide: off for the capture only, then back on.
            self.assertEqual(
                fake.events,
                [
                    "settings:expandable_segments:False",
                    "graph",
                    "settings:expandable_segments:True",
                ],
            )
            self.assertTrue(glue.is_captured("k"))

    def test_npu_setting_is_restored_when_the_capture_fails(self):
        fake, patch_npu, patch_module = self._fake_npu()
        backend = _RecordingBackend()

        def init_forward_metadata_out_graph(fb_view):
            if fake.events and fake.events[-1] == "graph":
                raise RuntimeError("capture")
            backend.calls += 1

        backend.init_forward_metadata_out_graph = init_forward_metadata_out_graph
        fb_view = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        with (
            patch_npu,
            patch_module,
            mock.patch.dict(
                os.environ, {"PYTORCH_ALLOC_CONF": "expandable_segments:True"}
            ),
        ):
            glue = MetadataGlueGraph("npu")
            for _ in range(MetadataGlueGraph.NUM_WARMUP + 1):
                glue.run(backend, fb_view, "k")
        self.assertTrue(glue.disabled)
        self.assertEqual(
            fake.events,
            [
                "settings:expandable_segments:False",
                "graph",
                "settings:expandable_segments:True",
            ],
        )

    def test_no_allocator_setting_without_expandable_segments(self):
        for device in ("npu", "cuda"):
            with self.subTest(device=device):
                fake, patch_npu, patch_module = self._fake_npu()
                with (
                    patch_npu,
                    patch_module,
                    mock.patch.dict(
                        os.environ,
                        {"PYTORCH_NPU_ALLOC_CONF": "", "PYTORCH_ALLOC_CONF": ""},
                    ),
                ):
                    glue = MetadataGlueGraph(device)
                self.assertIs(glue._capture_pool, contextlib.nullcontext)
                self.assertEqual(fake.events, [])

    def test_cuda_device_keeps_torch_cuda(self):
        fake, patch_npu, patch_module = self._fake_npu()
        with patch_npu, patch_module:
            glue = MetadataGlueGraph("cuda")
        self.assertEqual(glue._device_type, "cuda")
        self.assertIs(glue._device_module, torch.cuda)
        self.assertEqual(fake.streams, [])
        self.assertEqual(fake.graphs, [])


class TestNpuTargetGlueKey(CustomTestCase):
    """The pre-capture (raw_bs = bs) and load_batch build the key alike."""

    def test_precaptured_key_serves_the_unpadded_replay(self):
        runner = SimpleNamespace(_npu_target_metadata_glue=True)
        base = (32, "5", "5")
        precaptured = DecodeCudaGraphRunner._replay_glue_key(runner, base, raw_bs=32)
        self.assertEqual(
            DecodeCudaGraphRunner._replay_glue_key(runner, base, raw_bs=32),
            precaptured,
        )
        # A padded replay of the same graph does not share it.
        self.assertNotEqual(
            DecodeCudaGraphRunner._replay_glue_key(runner, base, raw_bs=16),
            precaptured,
        )

    def test_other_glues_keep_the_base_key(self):
        runner = SimpleNamespace(_npu_target_metadata_glue=False)
        self.assertEqual(
            DecodeCudaGraphRunner._replay_glue_key(runner, (32, "5", "5"), raw_bs=16),
            (32, "5", "5"),
        )


if __name__ == "__main__":
    unittest.main()
