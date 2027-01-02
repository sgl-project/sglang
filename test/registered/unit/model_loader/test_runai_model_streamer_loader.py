import concurrent.futures
import gc
import sys
import tempfile
import threading
import types
import unittest
import weakref
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np
import torch

import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.utils as model_loader_utils
import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
    _dequant_fp8_wo_a,
    _dequant_fp8_wo_a_streaming,
)
from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN
from sglang.srt.runtime_context import get_context, get_model
from sglang.srt.utils import runai_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeModel:
    def eval(self):
        return self


class TestRunaiModelStreamerLoader(CustomTestCase):
    def test_deepseek_v4_maps_mixed_checkpoint_targets(self):
        targets = [
            "layers.0.ffn.experts.0.w1",
            "layers.0.attn.wkv",
            "Linear",
            r"re:^model\.layers\.\d+\.mlp",
        ]
        expected = [
            "model.layers.0.mlp.experts.0.gate_proj",
            "model.layers.0.self_attn.wkv",
            "Linear",
            targets[-1],
        ]
        for quantization_config in (
            {
                "quant_method": "compressed-tensors",
                "format": "mixed-precision",
                "config_groups": {"experts": {"format": "mxfp4-pack-quantized"}},
            },
            {"quant_method": "auto-round", "data_type": "mx_fp"},
        ):
            with self.subTest(quantization_config=quantization_config):
                config = SimpleNamespace(quantization_config=quantization_config)
                mapper = DeepseekV4ForCausalLM.get_hf_to_sglang_mapper(config)
                self.assertEqual(mapper.apply_list(targets), expected)
                draft_mapper = DeepseekV4ForCausalLMNextN.get_hf_to_sglang_mapper(
                    config
                )
                self.assertEqual(
                    draft_mapper.apply_list(["mtp.0.ffn.experts.0.w1", "mtp.0.e_proj"]),
                    ["model.decoder.mlp.experts.0.gate_proj", "model.e_proj"],
                )

        config = SimpleNamespace(
            quantization_config={
                "quant_method": "compressed-tensors",
                "format": "float-quantized",
            }
        )
        self.assertIsNone(DeepseekV4ForCausalLM.get_hf_to_sglang_mapper(config))

    def test_deepseek_v4_streaming_mxfp8_wo_a_dequantizes_per_row(self):
        prefix = "layers.0.attn.wo_a"
        weight = torch.ones(2, 64).to(torch.float8_e4m3fn)
        scales = torch.tensor([[127, 128], [126, 129]], dtype=torch.uint8)
        expected = torch.tensor([[1, 2], [0.5, 4]], dtype=torch.bfloat16)
        expected = expected.repeat_interleave(32, dim=1)
        checkpoint = [(f"{prefix}.weight", weight), (f"{prefix}.weight_scale", scales)]
        for entries in (checkpoint, checkpoint[::-1]):
            [(name, converted)] = list(
                _dequant_fp8_wo_a_streaming(entries, mxfp_checkpoint=True)
            )
            self.assertEqual(name, f"{prefix}.weight")
            torch.testing.assert_close(converted, expected)
        for entry in checkpoint:
            with self.assertRaisesRegex(ValueError, "Missing DeepSeek V4 wo_a"):
                list(_dequant_fp8_wo_a_streaming([entry], mxfp_checkpoint=True))
        with self.assertRaisesRegex(ValueError, "Expected row-major E8M0 MXFP8 scales"):
            list(
                _dequant_fp8_wo_a_streaming(
                    [checkpoint[0], (checkpoint[1][0], scales[:1])],
                    mxfp_checkpoint=True,
                )
            )

    def test_deepseek_v4_streaming_leaves_legacy_wo_a_weight_scale_untouched(self):
        scale = torch.ones(1, 1, dtype=torch.float32)
        name = "layers.0.attn.wo_a.weight_scale"
        [(output_name, output_scale)] = list(
            _dequant_fp8_wo_a_streaming([(name, scale)])
        )
        self.assertEqual(output_name, name)
        self.assertIs(output_scale, scale)

    def test_local_directory_wildcard_rejected(self):
        """A directory wildcard must fail loudly on local paths too, not match nothing."""
        loader = loader_mod.RunaiModelStreamerLoader(
            LoadConfig(load_format=LoadFormat.RUNAI_STREAMER)
        )
        with (
            tempfile.TemporaryDirectory() as model_path,
            patch.object(loader_mod, "get_server_args", return_value=None),
            patch.object(runai_utils, "list_safetensors", return_value=[]),
            self.assertRaisesRegex(ValueError, "directory wildcards"),
        ):
            loader._prepare_weights(
                model_path, None, allow_patterns_overrides=["*/model.safetensors"]
            )

    def test_load_model_targets_accelerator_index(self):
        """Each supported device must stream to its own indexed device, and an XPU
        DeviceConfig must not be rejected before the target device is chosen."""
        for device_type, gpu_id, expected in (
            ("cuda", 1, "cuda:1"),
            ("xpu", 1, "xpu:1"),
            ("cpu", -1, "cpu"),
        ):
            with (
                self.subTest(device_type=device_type),
                patch.object(loader_mod, "_get_quantization_config"),
                patch.object(
                    loader_mod, "_initialize_model", return_value=_FakeModel()
                ),
                patch.object(
                    loader_mod.DefaultModelLoader, "load_weights_and_postprocess"
                ),
            ):
                runai_loader = loader_mod.RunaiModelStreamerLoader(
                    LoadConfig(load_format=LoadFormat.RUNAI_STREAMER)
                )
                runai_loader.load_model(
                    model_config=cast(
                        ModelConfig,
                        SimpleNamespace(dtype=torch.float16, modelopt_quant=False),
                    ),
                    device_config=DeviceConfig(device_type, gpu_id),
                )
                self.assertEqual(runai_loader.target_device_str, expected)

        runai_loader = loader_mod.RunaiModelStreamerLoader(
            LoadConfig(load_format=LoadFormat.RUNAI_STREAMER)
        )
        with self.assertRaisesRegex(AssertionError, "got hpu"):
            runai_loader.load_model(
                model_config=cast(ModelConfig, SimpleNamespace(modelopt_quant=False)),
                device_config=DeviceConfig("hpu"),
            )

    def test_iterator_streams_to_device_only_when_distributed(self):
        """Distributed streaming broadcasts into device memory on CUDA-alike and
        XPU; every other combination must stream into host memory."""
        stream_devices = []

        class FakeStreamer:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def stream_files(self, _files, device, is_distributed, owned=False):
                stream_devices.append((device, owned))
                self.files_to_tensors_metadata = {}

            def get_tensors(self):
                return iter(())

        for cuda_alike, xpu, is_distributed, device, expected in (
            (True, False, True, "cuda:0", "cuda:0"),
            (False, True, True, "xpu:0", "xpu:0"),
            (False, True, False, "xpu:0", "cpu"),
            (False, False, True, "npu:0", "cpu"),
        ):
            with (
                self.subTest(cuda_alike=cuda_alike, xpu=xpu, dist=is_distributed),
                patch.dict(
                    sys.modules,
                    {
                        "runai_model_streamer": SimpleNamespace(
                            SafetensorsStreamer=FakeStreamer
                        )
                    },
                ),
                patch.object(weight_utils, "is_cuda_alike", return_value=cuda_alike),
                patch.object(weight_utils, "is_xpu", return_value=xpu),
            ):
                list(
                    weight_utils.runai_safetensors_weights_iterator(
                        ["model.safetensors"], is_distributed, device
                    )
                )
                self.assertEqual(stream_devices.pop(), (expected, True))

    def test_streams_to_the_gpu_on_one_rank(self):
        class FakeStreamer:
            files_to_tensors_metadata = {0: ["weight"]}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def stream_files(self, paths, device, is_distributed, owned=False):
                self.device = device
                self.owned = owned

            def get_tensors(self):
                yield "weight", torch.zeros(1)

        # tp_size None is a call outside an engine, where no group exists.
        for tp_size, expected_device in ((1, "cuda:3"), (8, "cpu"), (None, "cpu")):
            streamer = FakeStreamer()
            fake_module = types.SimpleNamespace(SafetensorsStreamer=lambda: streamer)
            with (
                self.subTest(tp_size=tp_size),
                patch.dict(sys.modules, {"runai_model_streamer": fake_module}),
                patch.object(weight_utils, "is_cuda_alike", return_value=True),
                patch.object(weight_utils, "is_xpu", return_value=False),
                patch.object(
                    weight_utils,
                    "get_parallel",
                    return_value=types.SimpleNamespace(tp_size=tp_size),
                ),
                patch(
                    "sglang.srt.distributed.parallel_state"
                    ".model_parallel_is_initialized",
                    return_value=tp_size is not None,
                ),
            ):
                list(
                    weight_utils.runai_safetensors_weights_iterator(
                        ["unused"], False, "cuda:3"
                    )
                )

            self.assertEqual(streamer.device, expected_device)
            self.assertIs(streamer.owned, True)

    def test_maybe_executor_submit_bounds_outstanding_loads(self):
        """Async weight submission must cap queued tasks and CPU tensor bytes
        so a fast reader cannot outrun slow workers and exhaust host RAM, while
        still admitting a single tensor larger than the byte budget."""
        started = [threading.Event() for _ in range(3)]
        release = [threading.Event() for _ in range(3)]
        completed = []

        def load_weight(_param, _tensor, idx):
            started[idx].set()
            release[idx].wait(timeout=5)
            completed.append(idx)

        param = torch.nn.Parameter(
            torch.empty(1024, dtype=torch.uint8), requires_grad=False
        )
        futures: list[concurrent.futures.Future] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            # Byte cap (16 B) ignores destination nn.Parameter (1024 B), admits
            # two 8-byte CPU tensors, and blocks the third until oldest finishes.
            for idx in (0, 1):
                model_loader_utils.maybe_executor_submit(
                    executor=executor,
                    futures=futures,
                    use_async=True,
                    func=load_weight,
                    func_args=(param, torch.zeros(8, dtype=torch.uint8), idx),
                    max_outstanding=8,
                    max_outstanding_bytes=16,
                )
            self.assertTrue(started[0].wait(timeout=5))
            self.assertTrue(started[1].wait(timeout=5))
            self.assertEqual(len(futures), 2)

            third_submitted = threading.Event()

            def submit_third():
                model_loader_utils.maybe_executor_submit(
                    executor=executor,
                    futures=futures,
                    use_async=True,
                    func=load_weight,
                    func_args=(param, torch.zeros(8, dtype=torch.uint8), 2),
                    max_outstanding=8,
                    max_outstanding_bytes=16,
                )
                third_submitted.set()

            producer = threading.Thread(target=submit_third)
            producer.start()
            self.assertFalse(third_submitted.wait(timeout=0.05))

            release[0].set()
            producer.join(timeout=5)
            self.assertTrue(third_submitted.is_set())
            self.assertEqual(completed, [0])

            release[1].set()
            release[2].set()
            for future in concurrent.futures.as_completed(futures):
                future.result()

            # A single oversized tensor (> byte budget) is admitted once drained.
            oversized_seen = []
            model_loader_utils.maybe_executor_submit(
                executor=executor,
                futures=futures,
                use_async=True,
                func=lambda _p, t: oversized_seen.append(t.numel()),
                func_args=(param, torch.zeros(32, dtype=torch.uint8)),
                max_outstanding=1,
                max_outstanding_bytes=16,
            )
            for future in concurrent.futures.as_completed(futures):
                future.result()
            self.assertEqual(oversized_seen, [32])

            # Worker exceptions surface during reaping on subsequent submissions.
            def fail(_p, _t):
                raise RuntimeError("boom")

            model_loader_utils.maybe_executor_submit(
                executor=executor,
                futures=futures,
                use_async=True,
                func=fail,
                func_args=(param, torch.zeros(4, dtype=torch.uint8)),
                max_outstanding=1,
                max_outstanding_bytes=16,
            )
            with self.assertRaisesRegex(RuntimeError, "boom"):
                model_loader_utils.maybe_executor_submit(
                    executor=executor,
                    futures=futures,
                    use_async=True,
                    func=lambda _p, _t: None,
                    func_args=(param, torch.zeros(4, dtype=torch.uint8)),
                    max_outstanding=1,
                    max_outstanding_bytes=16,
                )

    def test_stage_retained_weight_preserves_mmap_and_clones_runai_slots(self):
        """Retaining a CPU tensor must follow the active loader's format: stay
        zero-copy for mmap (even during a reload after RunAI startup) while
        cloning away from RunAI host ring slots inside async worker threads."""

        class TrackableSlot(np.ndarray):
            pass

        # Unpublished runtime context and file-backed mmap loaders keep views.
        mapped = torch.arange(8, dtype=torch.float32)
        self.assertIs(model_loader_utils.stage_retained_weight(mapped), mapped)
        override = get_context().override_server_args(
            load_format=LoadFormat.SAFETENSORS.value
        )
        override.install()
        self.addCleanup(override.restore)
        self.assertIs(model_loader_utils.stage_retained_weight(mapped), mapped)

        # Active load format overrides published config (e.g. safetensors reload
        # after RunAI startup keeps mapped CPU weights as zero-copy views).
        with (
            get_model().override(load_format=LoadFormat.RUNAI_STREAMER),
            model_loader_utils.active_load_format_scope(LoadFormat.SAFETENSORS),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor,
        ):
            reloaded: list[torch.Tensor] = []
            futures: list[concurrent.futures.Future] = []
            model_loader_utils.maybe_executor_submit(
                executor=executor,
                futures=futures,
                use_async=True,
                func=lambda t: reloaded.append(
                    model_loader_utils.stage_retained_weight(t)
                ),
                func_args=(mapped,),
            )
            for future in concurrent.futures.as_completed(futures):
                future.result()
            self.assertEqual(len(reloaded), 1)
            self.assertIs(reloaded[0], mapped)

        # Active RunAI scope propagates via ContextVar into worker threads and
        # clones retained views so backing ring slots can be reclaimed.
        big_slot = np.zeros(2 * 1024 * 1024, dtype=np.uint8).view(TrackableSlot)
        slot_ref = weakref.ref(big_slot)
        view = torch.from_numpy(big_slot[:32]).view(torch.float32)
        view.copy_(mapped)
        del big_slot

        staged_box: list[torch.Tensor] = []
        futures = []
        with (
            model_loader_utils.active_load_format_scope(LoadFormat.RUNAI_STREAMER),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor,
        ):
            model_loader_utils.maybe_executor_submit(
                executor=executor,
                futures=futures,
                use_async=True,
                func=lambda t: staged_box.append(
                    model_loader_utils.stage_retained_weight(t)
                ),
                func_args=(view,),
            )
            for future in concurrent.futures.as_completed(futures):
                future.result()

        del view
        gc.collect()
        self.assertIsNone(slot_ref())
        self.assertEqual(len(staged_box), 1)
        torch.testing.assert_close(staged_box[0], mapped)

    def test_deepseek_v4_streaming_dequant_fp8_wo_a_pairs_weight_and_scale(self):
        weight = torch.eye(128, dtype=torch.float32).to(torch.float8_e4m3fn)
        scale = torch.ones((1, 1), dtype=torch.float32)

        for weights in (
            [
                ("layers.0.attn.wo_a.scale", scale),
                ("layers.0.attn.wo_a.weight", weight),
                ("layers.0.attn.wq.weight", torch.tensor([3])),
            ],
            [
                ("layers.0.attn.wo_a.weight", weight),
                ("layers.0.attn.wq.weight", torch.tensor([3])),
                ("layers.0.attn.wo_a.scale", scale),
            ],
        ):
            converted = list(_dequant_fp8_wo_a_streaming(weights))

            converted_names = [name for name, _ in converted]
            self.assertIn("layers.0.attn.wo_a.weight", converted_names)
            self.assertNotIn("layers.0.attn.wo_a.scale", converted_names)
            converted_weight = dict(converted)["layers.0.attn.wo_a.weight"]
            self.assertEqual(converted_weight.dtype, torch.bfloat16)

    def test_deepseek_v4_streaming_dequant_matches_legacy_by_name(self):
        weight = torch.eye(128, dtype=torch.float32).to(torch.float8_e4m3fn)
        scale = torch.ones((1, 1), dtype=torch.float32)
        ordinary = torch.tensor([3])
        weights = [
            ("layers.0.attn.wo_a.weight", weight),
            ("layers.0.attn.wq.weight", ordinary),
            ("layers.0.attn.wo_a.scale", scale),
        ]

        legacy = list(_dequant_fp8_wo_a(weights))
        streaming = list(_dequant_fp8_wo_a_streaming(weights))

        self.assertNotEqual(
            [name for name, _ in legacy], [name for name, _ in streaming]
        )
        self.assertEqual(set(dict(legacy)), set(dict(streaming)))
        for name, legacy_tensor in dict(legacy).items():
            torch.testing.assert_close(legacy_tensor, dict(streaming)[name])


if __name__ == "__main__":
    unittest.main()
