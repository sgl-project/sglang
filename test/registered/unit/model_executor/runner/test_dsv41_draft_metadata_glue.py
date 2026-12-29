"""The DSpark draft runner's metadata prep through the glue graph. Only a backend that declares its prep host-free accepts it
(the DSV4 backend, then taking the draft block's extend lengths from device
constants), and the runner hands the graph the registry's out_cache_loc slot instead
of the step's own tensor."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention import deepseek_v4_backend as dsv4
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _backend(**overrides):
    backend = dsv4.DeepseekV4AttnBackend.__new__(dsv4.DeepseekV4AttnBackend)
    fields = dict(
        is_dspark_draft=True,
        trtllm_attn=False,
        online_c128_mtp=SimpleNamespace(enabled=lambda: False),
        token_to_kv_pool=SimpleNamespace(request_window=None),
        draft_metadata_glued=False,
        _draft_extend_lens={},
    )
    fields.update(overrides)
    for name, value in fields.items():
        setattr(backend, name, value)
    return backend


class TestDraftExtendLengths(CustomTestCase):
    def _moving(self, backend):
        moved = []

        def move(values):
            moved.append(list(values))
            return torch.tensor(values, dtype=torch.int32)

        backend._move_to_device = move
        return moved

    def test_glued_keeps_one_constant_per_batch_size(self):
        backend = _backend(draft_metadata_glued=True)
        moved = self._moving(backend)
        first = backend._draft_block_extend_lens([6, 6])
        self.assertIs(backend._draft_block_extend_lens([6, 6]), first)
        backend._draft_block_extend_lens([6])
        self.assertEqual(moved, [[6, 6], [6]])
        self.assertEqual(first.tolist(), [6, 6])

    def test_glued_refuses_a_new_constant_inside_a_capture(self):
        backend = _backend(draft_metadata_glued=True)
        self._moving(backend)
        backend._draft_block_extend_lens([6])
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            # a warm-up made this one: the capture reads it by address
            backend._draft_block_extend_lens([6])
            with self.assertRaisesRegex(RuntimeError, "first seen inside"):
                backend._draft_block_extend_lens([6, 6])


class TestGlueCaptureFailure(CustomTestCase):
    def _run_through_capture(self, glue):
        backend = mock.Mock(attn_backend_list=None, requires_eager_metadata=False)
        backend.requires_eager_metadata_for.return_value = False
        with (
            mock.patch("torch.cuda.Stream"),
            mock.patch("torch.cuda.CUDAGraph"),
            mock.patch("torch.cuda.graph", side_effect=RuntimeError("host read")),
        ):
            for _ in range(glue.NUM_WARMUP + 1):
                glue.run(backend, fb_view=SimpleNamespace(forward_mode=None), key=1)

    def test_strict_raises(self):
        glue = MetadataGlueGraph("cpu", strict=True)
        with self.assertRaisesRegex(RuntimeError, "host read"):
            self._run_through_capture(glue)
        self.assertFalse(glue.disabled)

    def _run_npu_capture(self, glue, fake_npu):
        backend = mock.Mock(attn_backend_list=None, requires_eager_metadata=False)
        backend.requires_eager_metadata_for.return_value = False
        with (
            mock.patch(
                "sglang.srt.model_executor.runner.metadata_glue_graph.torch.device",
                return_value=SimpleNamespace(type="npu"),
            ),
            mock.patch.object(torch, "npu", fake_npu, create=True),
        ):
            for _ in range(glue.NUM_WARMUP + 1):
                glue.run(backend, fb_view=SimpleNamespace(forward_mode=None), key=1)
        return backend

    def test_npu_init_failure_falls_back_when_non_strict(self):
        for failing_attr in ("Stream", "NPUGraph"):
            with self.subTest(failing_attr=failing_attr):
                fake_npu = mock.MagicMock()
                getattr(fake_npu, failing_attr).side_effect = RuntimeError(
                    f"{failing_attr} failed"
                )
                glue = MetadataGlueGraph("npu:0", strict=False)
                backend = self._run_npu_capture(glue, fake_npu)
                self.assertTrue(glue.disabled)
                self.assertEqual(glue.eager, 1)
                self.assertFalse(glue.is_captured(1))
                self.assertEqual(
                    backend.init_forward_metadata_out_graph.call_count,
                    glue.NUM_WARMUP + 1,
                )

    def test_npu_init_failure_raises_when_strict(self):
        fake_npu = mock.MagicMock()
        fake_npu.NPUGraph.side_effect = RuntimeError("NPUGraph failed")
        glue = MetadataGlueGraph("npu:0", strict=True)
        with self.assertRaisesRegex(RuntimeError, "NPUGraph failed"):
            self._run_npu_capture(glue, fake_npu)
        self.assertFalse(glue.disabled)

    def test_npu_replay_error_not_swallowed_when_non_strict(self):
        fake_npu = mock.MagicMock()
        fake_graph = mock.MagicMock()
        fake_graph.replay.side_effect = RuntimeError("replay failed")
        fake_npu.NPUGraph.return_value = fake_graph
        glue = MetadataGlueGraph("npu:0", strict=False)
        with self.assertRaisesRegex(RuntimeError, "replay failed"):
            self._run_npu_capture(glue, fake_npu)
        self.assertFalse(glue.disabled)
        self.assertTrue(glue.is_captured(1))


if __name__ == "__main__":
    unittest.main()
