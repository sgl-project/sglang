import concurrent.futures
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.utils as model_loader_utils
import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed import (
    destroy_distributed_environment,
    init_distributed_environment,
)
from sglang.srt.models.deepseek_common import deepseek_weight_loader
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
    _dequant_fp8_wo_a,
    _dequant_fp8_wo_a_streaming,
)
from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN
from sglang.srt.utils import runai_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeModel:
    def eval(self):
        return self


def _read_local_shards(paths, *_args, **_kwargs):
    for path in paths:
        yield from load_file(path).items()


def _remote_reader(shards):
    def read(paths, *_args, **_kwargs):
        for path in paths:
            yield from shards[path].items()

    return read


def _distributed_selection_worker(rank, rendezvous, directory, scenario):
    # Two WORLD ranks without a TP group: RunAI's distribution is not TP-scoped.
    init_distributed_environment(
        world_size=2,
        rank=rank,
        local_rank=rank,
        distributed_init_method="file://" + rendezvous,
        backend="gloo",
        timeout=30,
    )
    try:
        root = "s3://bucket/checkpoint"
        if scenario == "different_roots":
            root += f"/rank-{rank}"
        files = [root + "/" + name + ".safetensors" for name in ("main", "draft")]
        cache = os.path.join(directory, str(rank))
        os.makedirs(cache)
        if scenario != "missing_index" or rank == 0:
            names = ("main", "draft")
            if scenario == "different_maps" and rank == 1:
                names = ("draft", "main")
            with open(os.path.join(cache, "model.safetensors.index.json"), "w") as f:
                json.dump(
                    {
                        "weight_map": {
                            name + ".weight": path.rsplit("/", 1)[1]
                            for name, path in zip(names, files)
                        }
                    },
                    f,
                )
        source = loader_mod.RunaiModelStreamerLoader.Source(
            model_or_path=root,
            revision=None,
            is_unused_weight=(
                None
                if scenario == "no_hook" and rank == 1
                else lambda name: not name.startswith("draft.")
            ),
        )
        loader = loader_mod.RunaiModelStreamerLoader(
            LoadConfig(
                load_format=LoadFormat.RUNAI_STREAMER,
                model_loader_extra_config={"distributed": True},
            )
        )
        loader.target_device_str = "cpu"

        def reader(paths, *_args, **_kwargs):
            yield from ((path, torch.ones(1)) for path in paths)

        with (
            patch.object(loader_mod, "get_server_args", return_value=None),
            patch.object(runai_utils, "list_safetensors", return_value=files),
            patch.object(
                runai_utils.ObjectStorageModel, "get_path", return_value=cache
            ),
            patch.object(weight_utils, "runai_safetensors_weights_iterator", reader),
        ):
            _, prepared = loader._prepare_weights(root, revision=None)
            received = [name for name, _ in loader._get_weights_iterator(source)]
        expected = (
            [path for path in prepared if path.endswith("/draft.safetensors")]
            if scenario == "healthy"
            else prepared
        )
        assert received == expected, (rank, scenario, received, expected)
    finally:
        destroy_distributed_environment()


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

    def test_stage_local_selection_does_not_enter_world_collective(self):
        for group in (None, SimpleNamespace(world_size=1)):
            with self.subTest(group=group), tempfile.TemporaryDirectory() as directory:
                files = [
                    os.path.join(directory, name + ".safetensors")
                    for name in ("main", "draft")
                ]
                save_file({"main.weight": torch.tensor([1.0])}, files[0])
                save_file({"draft.weight": torch.tensor([2.0])}, files[1])
                loader = loader_mod.RunaiModelStreamerLoader(
                    LoadConfig(
                        load_format=LoadFormat.RUNAI_STREAMER,
                        model_loader_extra_config={"distributed": True},
                        load_group=group,
                    )
                )
                loader.target_device_str = "cpu"
                source = loader.Source(
                    directory,
                    None,
                    is_unused_weight=lambda name: not name.startswith("draft."),
                )
                with (
                    patch.object(loader_mod, "get_server_args", return_value=None),
                    patch.object(runai_utils, "list_safetensors", return_value=files),
                    patch.object(
                        torch.distributed, "is_initialized", return_value=True
                    ),
                    patch.object(torch.distributed, "get_world_size", return_value=2),
                    patch.object(
                        loader_mod,
                        "get_parallel",
                        side_effect=AssertionError(
                            "stage-local loading must not use WORLD"
                        ),
                    ),
                    patch.object(
                        weight_utils,
                        "runai_safetensors_weights_iterator",
                        side_effect=_read_local_shards,
                    ) as streamer,
                ):
                    loaded = dict(loader._get_weights_iterator(source))
                torch.testing.assert_close(
                    loaded, {"draft.weight": torch.tensor([2.0])}
                )
                streamer.assert_called_once_with(
                    files[1:], True, "cpu", load_group=group
                )

    def test_remote_selection_honors_source_index(self):
        with tempfile.TemporaryDirectory() as cache:
            root = "s3://bucket/model"
            files = [root + "/main.safetensors", root + "/draft.safetensors"]
            shards = {
                files[0]: {"main.weight": torch.tensor([1.0])},
                files[1]: {"draft.weight": torch.tensor([2.0])},
            }
            with open(os.path.join(cache, "custom.index.json"), "w") as index:
                json.dump(
                    {
                        "weight_map": {
                            "main.weight": "main.safetensors",
                            "draft.weight": "draft.safetensors",
                        }
                    },
                    index,
                )
            loader = loader_mod.RunaiModelStreamerLoader(
                LoadConfig(load_format=LoadFormat.RUNAI_STREAMER)
            )
            loader.target_device_str = "cpu"
            for index_name, expected in (
                ("custom.index.json", files[1:]),
                (None, files),
            ):
                with (
                    self.subTest(index=index_name),
                    patch.object(
                        runai_utils.ObjectStorageModel, "get_path", return_value=cache
                    ),
                    patch.object(runai_utils, "list_safetensors", return_value=files),
                    patch.object(loader_mod, "get_server_args", return_value=None),
                    patch.object(
                        weight_utils,
                        "runai_safetensors_weights_iterator",
                        side_effect=_remote_reader(shards),
                    ) as streamer,
                ):
                    source = loader.Source(
                        root,
                        None,
                        safetensors_index_file=index_name,
                        is_unused_weight=lambda name: not name.startswith("draft."),
                    )
                    loaded = dict(loader._get_weights_iterator(source))
                    self.assertEqual(
                        set(loaded),
                        {"draft.weight"}
                        if index_name
                        else {"main.weight", "draft.weight"},
                    )
                    self.assertEqual(streamer.call_args.args[0], expected)

    def test_distributed_selection_agrees_before_streaming(self):
        for scenario in (
            "healthy",
            "missing_index",
            "different_maps",
            "no_hook",
            "different_roots",
        ):
            with (
                self.subTest(scenario=scenario),
                tempfile.TemporaryDirectory() as directory,
            ):
                fork_ranks(
                    _distributed_selection_worker,
                    args=(os.path.join(directory, "rendezvous"), directory, scenario),
                    nprocs=2,
                )

    def test_local_selection_precedes_streaming(self):
        with tempfile.TemporaryDirectory() as directory:
            files = [
                os.path.join(directory, name + ".safetensors")
                for name in ("main", "draft", "mixed")
            ]
            for path, tensors in zip(
                files,
                (
                    {"main.weight": torch.ones(1)},
                    {"draft.weight": torch.ones(1)},
                    {"main.bias": torch.ones(1), "draft.bias": torch.ones(1)},
                ),
            ):
                save_file(tensors, path)
            config = SimpleNamespace(
                model_path=directory,
                revision=None,
                hf_config=SimpleNamespace(architectures=["Unknown"]),
            )
            for kind in ("draft", "unadapted", "prefix", "remapped"):
                with self.subTest(kind=kind):
                    loader = loader_mod.RunaiModelStreamerLoader(
                        LoadConfig(
                            load_format=LoadFormat.RUNAI_STREAMER,
                            draft_model_idx=0 if kind == "remapped" else None,
                        )
                    )
                    loader.target_device_str = "cpu"
                    model = _FakeModel()
                    if kind != "unadapted":
                        model.is_unused_checkpoint_weight = lambda name: (
                            not name.startswith("draft.")
                        )
                    source = loader.Source.init_new(config, model)
                    if kind == "prefix":
                        source.prefix = "nested."
                    with (
                        patch.object(loader_mod, "get_server_args", return_value=None),
                        patch.object(
                            runai_utils, "list_safetensors", return_value=files
                        ),
                        patch.object(
                            weight_utils,
                            "runai_safetensors_weights_iterator",
                            side_effect=_read_local_shards,
                        ) as streamer,
                    ):
                        loaded = dict(loader._get_weights_iterator(source))
                    names = {"draft.weight", "main.bias", "draft.bias"}
                    if kind != "draft":
                        names.add("main.weight")
                    self.assertEqual(
                        set(loaded), {source.prefix + name for name in names}
                    )
                    self.assertEqual(
                        streamer.call_args.args[0],
                        files[1:] if kind == "draft" else files,
                    )

    def test_remote_selection_uses_weights_index_and_keeps_extra_mtp(self):
        for scheme in ("s3", "gs", "az"):
            with (
                self.subTest(scheme=scheme),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = f"{scheme}://bucket/checkpoint"
                files = [
                    root + "/" + name
                    for name in (
                        "main/part.safetensors",
                        "draft/part.safetensors",
                        "mixed.safetensors",
                        "mtp.safetensors",
                    )
                ]
                shards = {
                    files[0]: {"main.weight": torch.tensor([1.0])},
                    files[1]: {"draft.weight": torch.tensor([2.0])},
                    files[2]: {
                        "main.bias": torch.tensor([3.0]),
                        "draft.bias": torch.tensor([4.0]),
                    },
                    files[3]: {"draft.extra": torch.tensor([5.0])},
                }
                with open(
                    os.path.join(directory, "model.safetensors.index.json"), "w"
                ) as index:
                    json.dump(
                        {
                            "weight_map": {
                                "main.weight": "main/part.safetensors",
                                "draft.weight": "draft/part.safetensors",
                                "main.bias": "mixed.safetensors",
                                "draft.bias": "mixed.safetensors",
                            }
                        },
                        index,
                    )
                config = SimpleNamespace(
                    model_path="unrelated-config-directory",
                    model_weights=root,
                    revision=None,
                    hf_config=SimpleNamespace(
                        architectures=["Glm4MoeForCausalLMNextN"],
                        num_nextn_predict_layers=1,
                    ),
                )
                model = _FakeModel()
                model.is_unused_checkpoint_weight = lambda name: (
                    not name.startswith("draft.")
                )
                loader = loader_mod.RunaiModelStreamerLoader(
                    LoadConfig(load_format=LoadFormat.RUNAI_STREAMER)
                )
                loader.target_device_str = "cpu"
                with (
                    patch.object(loader_mod, "get_server_args", return_value=None),
                    patch.object(
                        runai_utils.ObjectStorageModel,
                        "get_path",
                        return_value=directory,
                    ) as cache,
                    patch.object(runai_utils, "list_safetensors", return_value=files),
                    patch.object(
                        weight_utils,
                        "runai_safetensors_weights_iterator",
                        side_effect=_remote_reader(shards),
                    ) as streamer,
                ):
                    loaded = dict(loader._get_all_weights(config, model))
                self.assertEqual(
                    set(loaded),
                    {"draft.weight", "main.bias", "draft.bias", "draft.extra"},
                )
                self.assertEqual(streamer.call_args.args[0], files[1:])
                self.assertTrue(
                    all(call.args[0] == root for call in cache.call_args_list)
                )

    def test_remote_checkpoint_index(self):
        for scheme in ("s3", "gs", "az"):
            for relative_cache in (False, True):
                with (
                    self.subTest(scheme=scheme, relative_cache=relative_cache),
                    tempfile.TemporaryDirectory() as cache_dir,
                ):
                    model_path = f"{scheme}://bucket/model"
                    shard = "model-00001-of-00001.safetensors"
                    files = [
                        f"{model_path}/{shard}",
                        f"{model_path}/mtp.safetensors",
                        f"{model_path}/unused.safetensors",
                    ]
                    cache_root = (
                        os.path.relpath(cache_dir) if relative_cache else cache_dir
                    )
                    with (
                        patch.object(
                            runai_utils.envs.SGLANG_CACHE_DIR,
                            "get",
                            return_value=cache_root,
                        ),
                        patch.object(loader_mod, "get_server_args", return_value=None),
                        patch.object(
                            runai_utils, "list_safetensors", return_value=files
                        ) as list_safetensors,
                        patch.object(
                            weight_utils,
                            "runai_safetensors_weights_iterator",
                            return_value=iter(()),
                        ) as streamer,
                    ):
                        metadata = runai_utils.ObjectStorageModel.get_path(model_path)
                        os.makedirs(metadata, exist_ok=True)
                        loader = loader_mod.RunaiModelStreamerLoader(
                            LoadConfig(load_format=LoadFormat.RUNAI_STREAMER)
                        )
                        self.assertEqual(
                            loader._prepare_weights(model_path, revision=None),
                            (model_path, files),
                        )
                        list_safetensors.assert_called_with(path=model_path)

                        with open(
                            os.path.join(metadata, "model.safetensors.index.json"), "w"
                        ) as f:
                            json.dump({"weight_map": {"weight": shard}}, f)
                        self.assertEqual(
                            loader._prepare_weights(model_path, revision=None),
                            (model_path, [files[0]]),
                        )

                        loader.target_device_str = "cpu"
                        source = loader_mod.RunaiModelStreamerLoader.Source(
                            model_or_path=model_path,
                            revision=None,
                            model_config=cast(
                                ModelConfig,
                                SimpleNamespace(
                                    hf_config=SimpleNamespace(
                                        architectures=["Glm4MoeForCausalLMNextN"],
                                        num_nextn_predict_layers=1,
                                    )
                                ),
                            ),
                        )
                        list(loader._get_weights_iterator(source))
                        streamer.assert_called_once_with(
                            files[:2],
                            True,
                            "cpu",
                            load_group=loader.load_config.load_group,
                        )

                        list_safetensors.return_value = [files[-1]]
                        with self.assertRaisesRegex(RuntimeError, shard):
                            loader._prepare_weights(model_path, revision=None)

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
            deepseek_weight_loader._clone_if_runai_streamed_tensor(unmarked),
            unmarked,
        )

        marked = torch.tensor([1], dtype=torch.int32)
        setattr(marked, weight_utils.RUNAI_STREAMER_TENSOR_ATTR, True)

        cloned = deepseek_weight_loader._clone_if_runai_streamed_tensor(marked)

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
