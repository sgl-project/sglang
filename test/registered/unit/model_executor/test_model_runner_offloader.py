"""Exercise weight-placement hooks through the real ModelRunner.load_model."""

import gc
import unittest
import weakref
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_execution import ModelExecutionConfig
from sglang.srt.layers import offloader as offloader_module
from sglang.srt.layers.offloader import BaseOffloader, NoopOffloader
from sglang.srt.model_executor import model_runner as runner_module
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    LoadedModel,
)
from sglang.srt.runtime_context import get_context, install_model_execution_configs

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Model(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name


class _RecordingOffloader(BaseOffloader):
    def __init__(self, events):
        self.events = events

    def post_init(self):
        self.events.append("post_init")

    def post_load_model(self, model):
        self.events.append("post_load:" + model.name)
        replacement = _Model("replacement")
        replacement.moe_skips_dp_pad_rows = False
        return replacement


class TestModelRunnerOffloader(CustomTestCase):
    def _load(self, *, draft=False, noop=False):
        events = []
        references = {}
        config = SimpleNamespace(
            dtype=torch.float32,
            hf_config=SimpleNamespace(),
            get_quantization_config_log_str=lambda: "",
        )
        runner = ModelRunner.__new__(ModelRunner)
        runner.server_args = self.enterContext(get_context().override_server_args())
        runner.device = "cpu"
        runner.gpu_id = 0
        runner.model_config = config
        runner.draft_load_format = None
        runner.draft_model_idx = None
        runner.load_group = None
        runner.memory_saver_adapter = None
        runner.is_draft_worker = draft
        runner.spec_algorithm = None
        runner.offloader = NoopOffloader() if noop else _RecordingOffloader(events)
        runner.capture_tail_hooks = []
        runner.remote_instance_weight_transporter = SimpleNamespace(
            engine=None, session_id=None
        )
        install_model_execution_configs({runner.model_role: ModelExecutionConfig()})
        self.events = events
        self.references = references

        def load(**_):
            events.append("load")
            model = _Model("original")
            references["original"] = weakref.ref(model)
            # Use the real result type, without a mock retaining the old model.
            return LoadedModel(
                loader=object(), model=model, remote_instance_weight_info=None
            )

        memory_calls = 0

        def memory(*_):
            nonlocal memory_calls
            memory_calls += 1
            if memory_calls == 3:
                gc.collect()
                references["old_alive_at_memory"] = references["original"]() is not None
                events.append("memory:" + runner.model.name)
                return 8.0
            return 10.0

        def record(name):
            def callback(model, *args, **kwargs):
                events.append(name + ":" + model.name)

            return callback

        def sliding(model, _):
            events.append("sliding:" + model.name)
            return 128

        def install_monokernel(*, model, hf_config, capture_tail_hooks):
            references["monokernel"] = weakref.ref(model)
            events.append("monokernel:" + model.name)

        def noop_call(*args, **kwargs):
            pass

        replacements = {
            "get_available_gpu_memory": memory,
            "set_cuda_arch": noop_call,
            "install_aiter_tuned_tables": noop_call,
            "build_load_config": lambda **_: object(),
            "maybe_enable_ipc_weight_cache": noop_call,
            "adjust_config_with_unaligned_cpu_tp": lambda config, *_: config,
            "maybe_trigger_remote_instance_nccl_send_group": noop_call,
            "load_model_with_memory_saver": load,
            "current_platform": SimpleNamespace(post_load_model=record("platform")),
            "get_parallel": lambda: SimpleNamespace(tp_rank=0, tp_size=1, pp_rank=0),
            "maybe_precompile_model_kernels_after_loading": record("precompile"),
            "install_monokernel_forward": install_monokernel,
            "load_kv_cache_scales": record("scales"),
            "resolve_sliding_window_size": sliding,
            "report_online_quantization": record("quantization"),
            "maybe_register_debug_tensor_dump_hook": record("debug"),
            "dumper": SimpleNamespace(may_enable=False),
            "reserve_rope_cache_for_long_sequences": record("rope"),
            "dist_barrier_after_load": lambda **_: events.append("barrier"),
        }
        with ExitStack() as stack:
            for name, value in replacements.items():
                stack.enter_context(patch.object(runner_module, name, value))
            # The runner owns its offloader even after another runner is created.
            stack.enter_context(
                patch.object(
                    offloader_module,
                    "_instance",
                    NoopOffloader(),
                )
            )
            runner.load_model()
        return runner

    def test_replacement_precedes_every_post_load_consumer(self):
        runner = self._load()
        hooks = ["platform:original", "post_init", "post_load:original"]
        self.assertEqual([event for event in self.events if event in hooks], hooks)
        downstream = self.events[self.events.index("post_load:original") + 1 :]
        for consumer in ("precompile", "monokernel", "memory"):
            self.assertIn(f"{consumer}:replacement", downstream)
        for event in downstream:
            if ":" in event:
                self.assertTrue(event.endswith(":replacement"), event)
        self.assertIs(self.references["monokernel"](), runner.model)
        self.assertFalse(runner.moe_skips_dp_pad_rows)

    def test_discarded_model_is_released_before_memory_measurement(self):
        self._load()
        self.assertFalse(self.references["old_alive_at_memory"])
        gc.collect()
        self.assertIsNone(self.references["original"]())

    def test_default_offloader_keeps_model_and_downstream_steps(self):
        runner = self._load(noop=True)
        self.assertIs(runner.model, self.references["original"]())
        self.assertIn("scales:original", self.events)
        self.assertEqual(self.events[-1], "barrier")

    def test_draft_skips_both_placement_hooks(self):
        runner = self._load(draft=True)
        self.assertIs(runner.model, self.references["original"]())
        self.assertTrue(runner.moe_skips_dp_pad_rows)
        self.assertNotIn("post_init", self.events)
        self.assertNotIn("post_load:original", self.events)
        self.assertIn("precompile:original", self.events)


if __name__ == "__main__":
    unittest.main()
