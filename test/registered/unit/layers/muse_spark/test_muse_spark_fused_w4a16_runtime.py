"""The fused W4A16 MoE workspace is sized for the largest SP chunk once loading ends,
with the weights in the memory saver."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from sglang.kernels.ops.moe import muse_spark_nvfp4_w4a16_moe as kernels
from sglang.srt import runtime_context
from sglang.srt.layers.muse_spark import muse_spark_nvfp4_moe
from sglang.srt.managers.io_struct import (
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
)
from sglang.srt.managers.scheduler_components import weight_updater
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    maybe_precompile_model_kernels_after_loading,
)
from sglang.srt.model_loader.post_load import stage_module_for_post_load
from sglang.srt.models.muse_spark import MuseSparkTextForCausalLM
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

CHUNK = 32768  # above the kernels' default large-M capacity of 16K tokens


def _experts() -> nn.Module:
    layer = nn.Module()
    for name, shape, dtype in (
        ("gate_up_proj", (2, 8, 4), torch.uint8),
        ("down_proj", (2, 4, 4), torch.uint8),
        ("gate_up_proj_weight_scale", (2, 8, 1), torch.float8_e4m3fn),
        ("down_proj_weight_scale", (2, 4, 1), torch.float8_e4m3fn),
        ("gate_up_proj_weight_scale_2", (2,), torch.float32),
        ("down_proj_weight_scale_2", (2,), torch.float32),
    ):
        layer.register_parameter(
            name, nn.Parameter(torch.ones(shape).to(dtype), requires_grad=False)
        )
    layer.dynamic_guest_setup = None
    return layer


class _Saver:
    def __init__(self, events):
        self.events = events

    @contextmanager
    def region(self, tag, enable_cpu_backup=False):
        self.events.append(("region", tag))
        yield
        self.events.append(("region end", tag))


class TestFusedW4A16Runtime(CustomTestCase):
    def setUp(self):
        self.events = []
        init_runtime = kernels.init_runtime

        def record(device, max_tokens):
            self.events.append(("init_runtime", max_tokens))
            init_runtime(device, max_tokens)

        i32 = dict(dtype=torch.int32)
        workspace = {"ctr": torch.zeros(4, **i32), "split": torch.tensor([0, 1024])}
        workspace["scratch"] = torch.empty(64, **i32)
        big = {"ctr": torch.zeros(4, **i32), "maps": torch.arange(256).to(torch.uint8)}
        big["xt"] = torch.empty(64, dtype=torch.bfloat16)
        features = SimpleNamespace(enable_memory_saver=True)

        group = SimpleNamespace(tp_group=SimpleNamespace(device_group=None))
        for target, kwargs in (
            # the real init_runtime sizes _BIG_MAXT; the buffers themselves are mocked
            (kernels, dict(attribute="_BIG_MAXT", new=16384)),
            (
                muse_spark_nvfp4_moe,
                dict(attribute="_PENDING_RUNTIME_DEVICES", new=set(), create=True),
            ),
            (kernels, dict(attribute="_module", new=MagicMock())),
            (
                kernels,
                dict(attribute="_workspace", new=MagicMock(return_value=workspace)),
            ),
            (
                kernels,
                dict(attribute="_big_workspace", new=MagicMock(return_value=big)),
            ),
            (kernels, dict(attribute="init_runtime", side_effect=record)),
            (kernels, dict(attribute="scales_supported", return_value=True)),
            (
                kernels,
                dict(attribute="repack_nvfp4_experts", side_effect=lambda w, s, **_: w),
            ),
            (torch.distributed, dict(attribute="all_reduce")),
            (
                runtime_context,
                dict(attribute="get_parallel", return_value=group),
            ),
            (
                runtime_context,
                dict(
                    attribute="get_exec",
                    return_value=SimpleNamespace(features=features),
                ),
            ),
            (
                TorchMemorySaverAdapter,
                dict(attribute="create", return_value=_Saver(self.events)),
            ),
            (
                runtime_context,
                dict(
                    attribute="get_schedule",
                    return_value=SimpleNamespace(chunked_prefill_size=CHUNK),
                ),
            ),
        ):
            patcher = patch.object(target, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.method = object.__new__(muse_spark_nvfp4_moe.MuseSparkNvFp4FusedMoEMethod)
        # the model the runner hands to its post-load kernel hook
        self.model = object.__new__(MuseSparkTextForCausalLM)
        nn.Module.__init__(self.model)

    def _load(self, num_layers: int) -> None:
        for i in range(num_layers):
            layer = _experts()
            with stage_module_for_post_load(layer, torch.device("cpu")):
                self.events.append(("hook", i))
                self.assertTrue(self.method._process_weights_for_fused_w4a16(layer))
                self.events.append(("hook end", i))
            self.events.append(("staging exit", i))
        maybe_precompile_model_kernels_after_loading(self.model, "cpu")

    def _check(self, num_layers: int) -> None:
        self._load(num_layers)
        # once, after every layer's staging context released its native weights, and
        # in the weights' memory-saver region, so releasing the weights frees it
        self.assertEqual(
            self.events[-4:],
            [
                ("staging exit", num_layers - 1),
                ("region", "weights"),
                ("init_runtime", CHUNK),
                ("region end", "weights"),
            ],
        )
        self.assertEqual(sum(e[0] == "init_runtime" for e in self.events), 1)
        # the SP forward's largest padded chunk fits: M <= _BIG_MAXT
        for tp in (1, 2, 4, 8):
            self.assertLessEqual(tp * -(-CHUNK // tp), kernels._BIG_MAXT)
        kernels._big_workspace.cache_clear.assert_called_once()
        self.assertTrue(kernels._big_workspace.called)
        self.assertFalse(muse_spark_nvfp4_moe._PENDING_RUNTIME_DEVICES)

    def test_one_fused_layer_sizes_the_workspace_for_a_32k_chunk(self):
        self._check(1)

    def test_many_fused_layers_size_the_workspace_once_after_loading(self):
        self._check(3)

    def test_resume_restores_the_workspace_contents_for_target_and_draft(self):
        """A resumed weights region keeps its addresses but not its contents: the
        counters, split table and TMA descriptors must come back with the buffers of
        whichever model registered them, a standalone draft included."""
        self._load(2)  # self.model: the only model with fused layers
        state = kernels.runtime_state(torch.device("cpu"))
        expected = {name: t.clone() for name, t in state.items()}
        target = SimpleNamespace(model=nn.Module())

        def pause(tag):
            for t in state.values():
                t.fill_(7)  # the resumed memory holds anything

        for target_runners, draft_runners in (
            ([("target", SimpleNamespace(model=self.model))], []),
            ([("target", target)], [("draft", SimpleNamespace(model=self.model))]),
        ):
            group = SimpleNamespace(tp_group=SimpleNamespace(cpu_group=None))
            with (
                self.subTest(draft_only=bool(draft_runners)),
                patch.object(weight_updater, "get_parallel", return_value=group),
                patch.object(
                    weight_updater,
                    "get_model",
                    return_value=SimpleNamespace(weight_cache_mode="off"),
                ),
                patch.object(weight_updater, "control_request_barrier"),
                patch.object(
                    weight_updater,
                    "control_request_all_gather_object",
                    side_effect=lambda obj: [obj],
                ),
                patch.object(
                    torch,
                    "get_device_module",
                    return_value=SimpleNamespace(synchronize=lambda: None),
                ),
            ):
                manager = weight_updater.SchedulerWeightUpdaterManager(
                    tp_worker=SimpleNamespace(
                        model_runner=target_runners[0][1],
                        weight_update_runners=lambda r=target_runners: r,
                    ),
                    draft_worker=SimpleNamespace(
                        weight_update_runners=lambda r=draft_runners: r
                    ),
                    memory_saver_adapter=SimpleNamespace(
                        pause=pause, resume=lambda tag: None
                    ),
                    flush_cache=lambda **_: True,
                    is_fully_idle=lambda **_: True,
                )
                tags = ["weights"]
                manager.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=tags)
                )
                manager.resume_memory_occupation(
                    ResumeMemoryOccupationReqInput(tags=tags)
                )
                for name, t in state.items():
                    self.assertTrue(torch.equal(t, expected[name]), name)
                    self.assertTrue(t._skip_weight_check)  # updated by the kernels


if __name__ == "__main__":
    unittest.main()
