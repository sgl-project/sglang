"""Start-up kernel builds by role, the per-size capture metadata replay, and the
overflow-prefix top-k library loader."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.layers.attention.dsa import hcb_prefill_port as hcb
from sglang.srt.layers.attention.dsa import topk_overflow_prefix
from sglang.srt.model_executor import init_jit
from sglang.test.test_utils import CustomTestCase


def _role(mode):
    return mock.patch.object(
        init_jit, "get_disagg", return_value=SimpleNamespace(disaggregation_mode=mode)
    )


def _sched():
    backend = object()
    return SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(attn_backend=backend))
    )


class TestWarmScheduler(CustomTestCase):
    def test_prefill_warms_flashinfer_topk(self):
        fi = mock.Mock()
        with (
            _role("prefill"),
            mock.patch.object(hcb, "enabled", return_value=True),
            mock.patch.object(hcb, "_TOPK", "fi_gvr2"),
            mock.patch.object(hcb, "_fi", fi),
            mock.patch.object(init_jit, "load_eager_modules") as load,
        ):
            init_jit.warm_scheduler(_sched())
        fi.assert_called_once_with()
        load.assert_not_called()

    def test_prefill_without_fi_topk_builds_nothing(self):
        fi = mock.Mock()
        with (
            _role("prefill"),
            mock.patch.object(hcb, "enabled", return_value=True),
            mock.patch.object(hcb, "_TOPK", ""),
            mock.patch.object(hcb, "_fi", fi),
        ):
            init_jit.warm_scheduler(_sched())
        fi.assert_not_called()

    def test_decode_on_dsa_loads_eager_modules(self):
        sched = _sched()
        with (
            _role("decode"),
            mock.patch.object(init_jit, "_spec_decode_on_dsa", return_value=True) as on,
            mock.patch.object(init_jit, "load_eager_modules") as load,
        ):
            init_jit.warm_scheduler(sched)
        on.assert_called_once_with(sched.tp_worker.model_runner.attn_backend)
        load.assert_called_once_with(sched)

    def test_decode_build_failure_is_logged_not_raised(self):
        with (
            _role("decode"),
            mock.patch.object(init_jit, "_spec_decode_on_dsa", return_value=True),
            mock.patch.object(
                init_jit, "load_eager_modules", side_effect=RuntimeError("nvcc")
            ),
        ):
            init_jit.warm_scheduler(_sched())

    def test_other_roles_do_nothing(self):
        with (
            _role("null"),
            mock.patch.object(init_jit, "_warm_prefill_topk") as prefill,
            mock.patch.object(init_jit, "load_eager_modules") as load,
        ):
            init_jit.warm_scheduler(_sched())
        prefill.assert_not_called()
        load.assert_not_called()


class TestReplayCaptureMetadata(CustomTestCase):
    def test_replays_the_capture_batch_once(self):
        backend, fb = mock.Mock(), SimpleNamespace(batch_size=8)
        with mock.patch.object(init_jit, "_spec_decode_on_dsa", return_value=True):
            init_jit.replay_capture_metadata(object(), backend, fb)
        backend.init_forward_metadata_out_graph.assert_called_once_with(fb)

    def test_no_replay_outside_the_condition(self):
        backend = mock.Mock()
        with mock.patch.object(init_jit, "_spec_decode_on_dsa", return_value=False):
            init_jit.replay_capture_metadata(
                object(), backend, SimpleNamespace(batch_size=8)
            )
        backend.init_forward_metadata_out_graph.assert_not_called()

    def test_replay_error_does_not_break_capture(self):
        backend = mock.Mock()
        backend.init_forward_metadata_out_graph.side_effect = RuntimeError("triton")
        errors = len(init_jit._ERRORS)
        with mock.patch.object(init_jit, "_spec_decode_on_dsa", return_value=True):
            init_jit.replay_capture_metadata(
                object(), backend, SimpleNamespace(batch_size=4)
            )
        self.assertEqual(len(init_jit._ERRORS), errors + 1)


class TestOverflowPrefixLoader(CustomTestCase):
    def _load(self, ops, env):
        torch = mock.Mock()
        torch.ops.sgl_kernel = ops
        with (
            mock.patch.dict(sys.modules, {"sgl_kernel": mock.Mock()}),
            mock.patch.object(topk_overflow_prefix, "torch", torch),
            mock.patch.dict(os.environ, env),
        ):
            if "TOPK_OVERFLOW_NATIVE_SO" not in env:
                os.environ.pop("TOPK_OVERFLOW_NATIVE_SO", None)
            topk_overflow_prefix.load_overflow_prefix_op()
        return torch.ops.load_library

    def test_registered_op_loads_nothing(self):
        ops = SimpleNamespace(fast_topk_transform_fused_overflow_prefix=object())
        self._load(ops, {}).assert_not_called()

    def test_missing_op_loads_the_library(self):
        load = self._load(SimpleNamespace(), {"TOPK_OVERFLOW_NATIVE_SO": "/x/op.so"})
        load.assert_called_once_with("/x/op.so")

    def test_missing_op_without_library_stops_start(self):
        with self.assertRaisesRegex(RuntimeError, "TOPK_OVERFLOW_NATIVE_SO"):
            self._load(SimpleNamespace(), {})


if __name__ == "__main__":
    unittest.main()
