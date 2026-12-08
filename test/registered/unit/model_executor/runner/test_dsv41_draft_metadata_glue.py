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
        with (
            mock.patch("torch.cuda.Stream"),
            mock.patch("torch.cuda.CUDAGraph"),
            mock.patch("torch.cuda.graph", side_effect=RuntimeError("host read")),
        ):
            for _ in range(glue.NUM_WARMUP + 1):
                glue.run(backend, fb_view=None, key=1)

    def test_strict_raises(self):
        glue = MetadataGlueGraph("cpu", strict=True)
        with self.assertRaisesRegex(RuntimeError, "host read"):
            self._run_through_capture(glue)
        self.assertFalse(glue.disabled)


class TestPrecaptureMetadataGlue(CustomTestCase):
    def _make_runner(self, glue, **overrides):
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )

        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        runner._metadata_glue = glue
        runner.enable_two_batch_overlap = False
        runner.model_runner = SimpleNamespace(lora_manager=None)
        runner.ragged_verify_mode = False
        runner.buffers = SimpleNamespace(
            out_cache_loc=torch.zeros(8, dtype=torch.int64)
        )
        runner.seq_len_fill_value = 0
        runner.capture_forward_mode = "DECODE"
        runner.is_encoder_decoder = False
        runner._verify_checkpoint_ids = None
        runner._draft_metadata_glue = False
        runner._target_metadata_glue = False
        runner._early_verify_metadata = None
        runner.device_module = SimpleNamespace(synchronize=mock.Mock())
        runner._global_num_tokens_for_graph = lambda n: [n]
        for k, v in overrides.items():
            setattr(runner, k, v)
        return runner

    def test_precapture_warms_up_and_captures_glue(self):
        glue = MetadataGlueGraph("cpu")
        glue.run = mock.Mock()
        runner = self._make_runner(glue)
        fb = SimpleNamespace(forward_mode="DECODE", mamba_track_indices=None)
        attn_backend = mock.Mock()

        with mock.patch(
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner.build_replay_fb_view",
            return_value=SimpleNamespace(mamba_track_indices=None, out_cache_loc=None),
        ):
            runner._precapture_metadata_glue(
                attn_backend=attn_backend,
                forward_batch=fb,
                bs=1,
                num_tokens=4,
                attention_variant="c1024",
            )

        self.assertEqual(glue.run.call_count, glue.NUM_WARMUP + 1)
        self.assertEqual(runner.device_module.synchronize.call_count, 2)

    def test_precapture_skips_when_already_captured_or_disabled(self):
        glue = MetadataGlueGraph("cpu")
        glue.disabled = True
        glue.run = mock.Mock()
        runner = self._make_runner(glue)
        fb = SimpleNamespace(forward_mode="DECODE", mamba_track_indices=None)

        runner._precapture_metadata_glue(
            attn_backend=mock.Mock(),
            forward_batch=fb,
            bs=1,
            num_tokens=4,
            attention_variant=None,
        )
        glue.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
