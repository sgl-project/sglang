import concurrent.futures
import sys
import tempfile
import threading
import types
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import torch

import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.utils as model_loader_utils
import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.models.bailing_moe_v3 import BailingMoeV3ForCausalLM
from sglang.srt.models.deepseek_common import deepseek_weight_loader
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
    _dequant_fp8_wo_a,
    _dequant_fp8_wo_a_streaming,
)
from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN
from sglang.srt.models.dots3_common import nextn as dots3_nextn
from sglang.srt.models.dots3_common.modeling import DotsNoteOmniForConditionalGeneration
from sglang.srt.models.dots3_common.nextn import Dots3NoteForCausalLMNextN
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.models.glm5_next_nextn import Glm5NextForConditionalGenerationNextN
from sglang.srt.models.hunyuan_v4_flash import HYV4FlashForConditionalGeneration
from sglang.srt.models.kimi_k25_eagle3 import Eagle3DeepseekV2ForCausalLM
from sglang.srt.models.ling_v3_dspark import LingV3ForCausalLMDSparkMLA
from sglang.srt.models.longcat_flash_nextn import LongcatFlashForCausalLMNextN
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

            def stream_files(self, _files, device, is_distributed):
                stream_devices.append(device)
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
                self.assertEqual(stream_devices.pop(), expected)

    def test_streams_to_the_gpu_on_one_rank(self):
        class FakeStreamer:
            files_to_tensors_metadata = {0: ["weight"]}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def stream_files(self, paths, device, is_distributed):
                self.device = device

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

    def test_deepseek_clone_only_clones_marked_tensors(self):
        unmarked = torch.tensor([1], dtype=torch.int32)

        self.assertIs(
            deepseek_weight_loader.clone_if_runai_streamed_tensor(unmarked),
            unmarked,
        )

        marked = torch.tensor([1], dtype=torch.int32)
        setattr(marked, weight_utils.RUNAI_STREAMER_TENSOR_ATTR, True)

        cloned = deepseek_weight_loader.clone_if_runai_streamed_tensor(marked)

        self.assertIsNot(cloned, marked)
        marked.fill_(2)
        self.assertEqual(cloned.item(), 1)

    def test_runai_streamed_tensor_is_consumed_before_buffer_reuse(self):
        def consume_view(mark_as_runai: bool):
            shared_buffer = torch.tensor([1], dtype=torch.int32)
            view = shared_buffer[:]
            if mark_as_runai:
                setattr(view, weight_utils.RUNAI_STREAMER_TENSOR_ATTR, True)

            release_worker = threading.Event()
            observed = []
            futures = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                # Keep the sole worker busy so an async consumer cannot read the
                # zero-copy view until after the simulated streamer buffer reuse.
                blocker = executor.submit(release_worker.wait)
                model_loader_utils.maybe_executor_submit(
                    executor=executor,
                    futures=futures,
                    use_async=model_loader_utils.should_async_load(view),
                    func=lambda tensor: observed.append(tensor.item()),
                    func_args=(view,),
                )
                shared_buffer.fill_(2)
                release_worker.set()
                blocker.result()
                for future in futures:
                    future.result()

            return observed, len(futures)

        # The control demonstrates the race: an async consumer observes the
        # overwritten buffer rather than the value present when it was queued.
        self.assertEqual(consume_view(mark_as_runai=False), ([2], 1))
        # A RunAI-tagged view is consumed inline before the buffer is reused.
        self.assertEqual(consume_view(mark_as_runai=True), ([1], 0))

    def test_fused_mla_loaders_preserve_reused_runai_storage(self):
        q_weight = torch.tensor([[1.0, 2.0]])
        kv_weight = torch.tensor([[3.0, 4.0]])

        def streamed_projections(checkpoint_prefix):
            staging = torch.empty_like(q_weight)
            for projection, weight in (
                ("q_a_proj", q_weight),
                ("kv_a_proj_with_mqa", kv_weight),
            ):
                staging.copy_(weight)
                view = staging.view_as(weight)
                setattr(view, weight_utils.RUNAI_STREAMER_TENSOR_ATTR, True)
                yield (
                    f"{checkpoint_prefix}.self_attn.{projection}.weight",
                    view,
                )

        for loader, checkpoint_prefix, prefix in (
            (
                Glm5NextForConditionalGeneration,
                "model.language_model.layers.0",
                "model.layers.0",
            ),
            (
                Glm5NextForConditionalGenerationNextN,
                "model.language_model.layers.2",
                "model.decoder",
            ),
            (Eagle3DeepseekV2ForCausalLM, "layers.0", "model.midlayer"),
            (LingV3ForCausalLMDSparkMLA, "layers.0", "layers.0"),
            (BailingMoeV3ForCausalLM, "model.layers.0", "model.layers.0"),
        ):
            with self.subTest(loader=loader.__name__):
                fused = torch.empty(2, 2)
                model = SimpleNamespace(
                    config=SimpleNamespace(
                        n_routed_experts=0,
                        num_nextn_predict_layers=1,
                        num_hidden_layers=2,
                        num_experts=0,
                        q_lora_rank=1,
                        tie_word_embeddings=False,
                    ),
                    fuse_qkv_a_proj=True,
                    model=SimpleNamespace(decoder=SimpleNamespace()),
                    num_fused_shared_experts=0,
                    quant_config=None,
                    is_bundled=False,
                    modules=lambda: [],
                    post_load_weights=lambda **kwargs: None,
                    _post_load_weights=lambda: None,
                    named_parameters=lambda: [
                        (f"{prefix}.self_attn.fused_qkv_a_proj_with_mqa.weight", fused)
                    ],
                )
                with patch.object(
                    deepseek_weight_loader.DeepseekV2WeightLoaderMixin,
                    "post_load_weights",
                ):
                    loader.load_weights(model, streamed_projections(checkpoint_prefix))
                torch.testing.assert_close(fused, torch.cat([q_weight, kv_weight]))

    def _load_reused_runai_storage(self, load_weights, expected):
        """Load `expected` from one staging buffer while every worker is busy."""
        drained = threading.Event()

        def streamed_weights():
            staging = torch.empty(2)
            for name, weight in expected.items():
                staging.copy_(weight)
                view = staging.view_as(weight)
                setattr(view, weight_utils.RUNAI_STREAMER_TENSOR_ATTR, True)
                yield name, view
            drained.set()

        thread_pool = concurrent.futures.ThreadPoolExecutor

        def busy_executor():
            executor = thread_pool(max_workers=1)
            # A loader that raises never drains the stream.
            executor.submit(drained.wait, 10)
            return executor

        with patch.object(concurrent.futures, "ThreadPoolExecutor", busy_executor):
            load_weights(streamed_weights())

    def test_dots3_nextn_preserves_reused_runai_storage(self):
        """The real loader copies each view before the streamer refills it."""

        def empty_module(*args, **kwargs):
            return torch.nn.Identity()

        with patch.multiple(
            dots3_nextn,
            Dot3NoteModelNextN=empty_module,
            ParallelLMHead=empty_module,
            LogitsProcessor=empty_module,
            get_parallel=Mock(
                return_value=SimpleNamespace(
                    pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
                    enable_dp_lm_head=False,
                )
            ),
            get_num_fused_shared_experts=Mock(return_value=0),
        ):
            model = Dots3NoteForCausalLMNextN(
                SimpleNamespace(
                    vocab_size=2,
                    hidden_size=2,
                    num_hidden_layers=2,
                    num_nextn_predict_layers=1,
                    n_routed_experts=1,
                    q_lora_rank=1,
                )
            )
        # Checkpoint name -> parameter, for plain, stacked and expert weights.
        targets = {
            "model.mtp.embed_tokens.weight": "model.embed_tokens.weight",
            "model.layers.2.mlp.gate_proj.weight": (
                "model.heads.0.decoder.mlp.gate_up_proj.weight"
            ),
            "model.layers.2.mlp.experts.0.down_proj.weight": (
                "model.heads.0.decoder.mlp.experts.w2_weight"
            ),
            "model.layers.2.enorm.weight": "model.heads.0.enorm.weight",
        }
        expected = {
            name: torch.tensor([2.0 * k, 2.0 * k + 1]) for k, name in enumerate(targets)
        }
        params = {}
        for name in targets.values():
            param = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
            param.weight_loader = lambda p, weight, *args, **kwargs: p.copy_(weight)
            params[name] = param

        with (
            patch.object(model, "named_parameters", params.items),
            patch.object(model, "post_load_weights"),
        ):
            self._load_reused_runai_storage(model.load_weights, expected)

        self.assertTrue(model._mtp_loaded_embed)
        for name, weight in expected.items():
            torch.testing.assert_close(params[targets[name]].data, weight, msg=name)

    def test_dots3_towers_preserve_reused_runai_storage(self):
        """The towers load after the language model has drained the stream."""
        expected = {
            "vision_encoder.a.weight": torch.tensor([1.0, 2.0]),
            "audio_encoder.a.weight": torch.tensor([3.0, 4.0]),
            "model.layers.0.a.weight": torch.tensor([5.0, 6.0]),
        }
        received = {}

        def tower(prefix):
            return SimpleNamespace(
                load_converted_state=lambda state: received.update(
                    (prefix + name, weight) for name, weight in state.items()
                )
            )

        model = SimpleNamespace(
            thinker=SimpleNamespace(
                visual=tower("vision_encoder."),
                audio_tower=tower("audio_encoder."),
                language_model=SimpleNamespace(load_weights=list),
            )
        )
        self._load_reused_runai_storage(
            lambda weights: DotsNoteOmniForConditionalGeneration.load_weights(
                model, weights
            ),
            expected,
        )
        del expected["model.layers.0.a.weight"]
        self.assertEqual(received.keys(), expected.keys())
        for name, weight in expected.items():
            torch.testing.assert_close(received[name], weight, msg=name)

    def test_longcat_nextn_preserves_reused_runai_storage(self):
        expected = {
            "model.mtp.layers.0.transformer_layer.mlp.gate_proj.weight": torch.tensor(
                [1.0, 2.0]
            ),
            "model.mtp.layers.0.enorm.m.weight": torch.tensor([3.0, 4.0]),
        }
        params = {}
        for name in ("model.decoder.mlp.gate_up_proj.weight", "model.enorm.weight"):
            params[name] = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
            params[name].weight_loader = lambda p, weight, *args: p.copy_(weight)
        model = SimpleNamespace(
            config=SimpleNamespace(q_lora_rank=1),
            quant_config=None,
            named_parameters=params.items,
            post_load_weights=lambda: None,
        )
        self._load_reused_runai_storage(
            lambda weights: LongcatFlashForCausalLMNextN.load_weights(model, weights),
            expected,
        )
        for param, weight in zip(params.values(), expected.values()):
            torch.testing.assert_close(param.data, weight)

    def test_hunyuan_v4_flash_preserves_deferred_runai_weights(self):
        """Reusing the staging buffer must preserve the deferred DFly and vision weights."""
        expected = {
            "model.dfly_layers.0.self_attn.q_a_proj.weight": torch.tensor([[1.0, 2.0]]),
            "model.dfly_layers.0.self_attn.kv_a_proj_with_mqa.weight": torch.tensor(
                [[3.0, 4.0]]
            ),
            "vit.a.weight": torch.tensor([[5.0, 6.0]]),
            "vit.b.weight": torch.tensor([[7.0, 8.0]]),
        }

        def streamed_weights():
            staging = torch.empty(1, 2)
            for name, weight in expected.items():
                staging.copy_(weight)
                view = staging.view_as(weight)
                setattr(view, weight_utils.RUNAI_STREAMER_TENSOR_ATTR, True)
                yield name, view

        received = {}

        def receiver(prefix):
            return SimpleNamespace(
                load_weights=lambda weights: received.update(
                    (prefix + name, weight) for name, weight in weights
                )
            )

        model = SimpleNamespace(
            model=SimpleNamespace(modules=tuple, engram_hasher=None),
            do_load_weights=list,
            named_parameters=lambda: (),
            quant_config=None,
            visual=receiver("vit."),
            dfly=receiver("model.dfly_layers."),
        )
        HYV4FlashForConditionalGeneration.load_weights(model, streamed_weights())

        self.assertEqual(received.keys(), expected.keys())
        for name, weight in expected.items():
            torch.testing.assert_close(received[name], weight)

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
