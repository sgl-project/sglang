import concurrent.futures
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from datetime import timedelta
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import safetensors.torch
import torch
import torch.distributed as dist

import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.utils as model_loader_utils
import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.configs.model_config import ModelConfig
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


def _distributed_shard_selection_worker(
    rank: int, store_path: str, folder: str, files: list[str]
) -> None:
    backbone_path, tidar_path, unused_path = files
    store = dist.FileStore(store_path, 2)
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        config = SimpleNamespace(
            model_path=folder, revision=None, hf_config=SimpleNamespace()
        )

        # Rank 0 skips diffusion heads (non-last PP stage); rank 1 keeps them.
        # Both ranks skip the unused shard.
        model = SimpleNamespace(
            is_unused_checkpoint_weight=lambda name: (
                name.startswith("unused.")
                or (rank == 0 and name.startswith("diffusion_"))
            )
        )
        dist_loader = loader_mod.RunaiModelStreamerLoader(
            LoadConfig(
                load_format=LoadFormat.RUNAI_STREAMER,
                model_loader_extra_config={"distributed": True},
            )
        )
        source = dist_loader.Source.init_new(config, model)
        assert dist_loader._select_safetensors_files(source, files, folder) == [
            backbone_path,
            tidar_path,
        ]

        # Even when one rank selects nothing, union runs before empty fallback.
        rank1_only_model = SimpleNamespace(
            is_unused_checkpoint_weight=lambda name: (
                rank == 0 or not name.startswith("diffusion_")
            )
        )
        rank1_only_source = dist_loader.Source.init_new(config, rank1_only_model)
        assert dist_loader._select_safetensors_files(
            rank1_only_source, files, folder
        ) == [tidar_path]

        # When every rank selects nothing, both keep the full file list.
        empty_model = SimpleNamespace(is_unused_checkpoint_weight=lambda _: True)
        empty_source = dist_loader.Source.init_new(config, empty_model)
        assert dist_loader._select_safetensors_files(empty_source, files, folder) == (
            files
        )

        # A stage-local load_group disables RunAI distributed streaming, so rank 1
        # must select independently without waiting for rank 0.
        if rank == 1:
            stage_loader = loader_mod.RunaiModelStreamerLoader(
                LoadConfig(
                    load_format=LoadFormat.RUNAI_STREAMER,
                    model_loader_extra_config={"distributed": True},
                    load_group=SimpleNamespace(world_size=1),
                )
            )
            assert stage_loader._select_safetensors_files(
                rank1_only_source, files, folder
            ) == [tidar_path]
        dist.barrier()

        # Non-distributed RunAI loads keep each rank's own selection.
        local_loader = loader_mod.RunaiModelStreamerLoader(
            LoadConfig(
                load_format=LoadFormat.RUNAI_STREAMER,
                model_loader_extra_config={"distributed": False},
            )
        )
        expected_local = [backbone_path] if rank == 0 else [backbone_path, tidar_path]
        assert (
            local_loader._select_safetensors_files(source, files, folder)
            == expected_local
        )
        assert unused_path not in expected_local
    finally:
        dist.destroy_process_group()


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

    def test_select_safetensors_files_filters_indexed_and_unindexed_remote_shards(self):
        """RunAI shard selection skips unused object-storage shards via the cached
        index (without remote header reads) and falls back to remote header probing
        for unindexed shards, ignoring safetensors ``__metadata__``."""
        uri = "s3://bucket/qwen35/"
        main_shard = "s3://bucket/qwen35/model-00001-of-00002.safetensors"
        draft_shard = "s3://bucket/qwen35/model-00002-of-00002.safetensors"
        loader = loader_mod.RunaiModelStreamerLoader(
            LoadConfig(load_format=LoadFormat.RUNAI_STREAMER)
        )
        draft_model = SimpleNamespace(
            is_unused_checkpoint_weight=lambda name: not name.startswith("mtp.")
        )

        with tempfile.TemporaryDirectory() as cache_dir:
            with open(
                os.path.join(cache_dir, "model.safetensors.index.json"), "w"
            ) as f:
                json.dump(
                    {
                        "weight_map": {
                            "model.layers.0.weight": "model-00001-of-00002.safetensors",
                            "mtp.layers.0.weight": "model-00002-of-00002.safetensors",
                        }
                    },
                    f,
                )
            model_config = SimpleNamespace(
                model_path=cache_dir,
                model_weights=uri,
                revision=None,
                hf_config=SimpleNamespace(),
            )
            streamed_files = []

            def _fake_stream(files, _is_dist, _device, load_group=None):
                streamed_files.append(list(files))
                yield "mtp.layers.0.weight", torch.tensor([2.0])

            with (
                patch.object(loader_mod, "get_server_args", return_value=None),
                patch.object(
                    runai_utils.ObjectStorageModel, "get_path", return_value=cache_dir
                ),
                patch.object(
                    runai_utils,
                    "list_safetensors",
                    return_value=[main_shard, draft_shard],
                ),
                patch.object(
                    runai_utils,
                    "read_safetensors_header",
                    side_effect=AssertionError("indexed shards must not probe headers"),
                ),
                patch.object(
                    weight_utils,
                    "runai_safetensors_weights_iterator",
                    side_effect=_fake_stream,
                ),
            ):
                loader.target_device_str = "cpu"
                loaded = dict(loader._get_all_weights(model_config, draft_model))

            self.assertEqual(streamed_files, [[draft_shard]])
            self.assertEqual(set(loaded), {"mtp.layers.0.weight"})

            # Without an index, fall back to remote header reads and ignore __metadata__.
            os.remove(os.path.join(cache_dir, "model.safetensors.index.json"))
            probed_uris = []
            headers = {
                main_shard: {
                    "__metadata__": {"format": "pt"},
                    "model.layers.0.weight": {"dtype": "BF16", "shape": [1]},
                },
                draft_shard: {
                    "__metadata__": {"format": "pt"},
                    "mtp.layers.0.weight": {"dtype": "BF16", "shape": [1]},
                },
            }

            def _fake_read_header(path: str) -> dict:
                probed_uris.append(path)
                return headers[path]

            # Main model keeps non-mtp weights and must still skip mtp-only shards
            # even when __metadata__ is present in the header.
            main_model = SimpleNamespace(
                is_unused_checkpoint_weight=lambda name: "mtp" in name
            )
            streamed_files.clear()
            with (
                patch.object(loader_mod, "get_server_args", return_value=None),
                patch.object(
                    runai_utils.ObjectStorageModel, "get_path", return_value=cache_dir
                ),
                patch.object(
                    runai_utils,
                    "list_safetensors",
                    return_value=[main_shard, draft_shard],
                ),
                patch.object(
                    runai_utils,
                    "read_safetensors_header",
                    side_effect=_fake_read_header,
                ),
                patch.object(
                    weight_utils,
                    "runai_safetensors_weights_iterator",
                    side_effect=_fake_stream,
                ),
            ):
                list(loader._get_all_weights(model_config, main_model))

            self.assertEqual(probed_uris, [main_shard, draft_shard])
            self.assertEqual(streamed_files, [[main_shard]])

    def test_select_safetensors_files_local_and_bypass_guards(self):
        """Local RunAI loads drop unused shards and keep full lists for prefixed
        sources, draft_model_idx remapping, and empty selections."""
        loader = loader_mod.RunaiModelStreamerLoader(
            LoadConfig(load_format=LoadFormat.RUNAI_STREAMER)
        )
        with tempfile.TemporaryDirectory() as folder:
            main_path = os.path.join(folder, "main.safetensors")
            draft_path = os.path.join(folder, "draft.safetensors")
            safetensors.torch.save_file(
                {"model.layers.0.weight": torch.tensor([1.0])}, main_path
            )
            safetensors.torch.save_file(
                {"mtp.layers.0.weight": torch.tensor([2.0])}, draft_path
            )
            files = [main_path, draft_path]
            config = SimpleNamespace(
                model_path=folder, revision=None, hf_config=SimpleNamespace()
            )
            draft_model = SimpleNamespace(
                is_unused_checkpoint_weight=lambda name: not name.startswith("mtp.")
            )

            source = loader.Source.init_new(config, draft_model)
            self.assertEqual(
                loader._select_safetensors_files(source, files, folder),
                [draft_path],
            )

            # Empty selection preserves the original list for missing-weight validation.
            unused_all = loader.Source.init_new(
                config, SimpleNamespace(is_unused_checkpoint_weight=lambda _: True)
            )
            self.assertEqual(
                loader._select_safetensors_files(unused_all, files, folder),
                files,
            )

            # Prefixed secondary sources and draft_model_idx keep the full list.
            prefixed = loader.Source.init_new(config, draft_model)
            prefixed.prefix = "nested."
            self.assertEqual(
                loader._select_safetensors_files(prefixed, files, folder),
                files,
            )

            loader.load_config.draft_model_idx = 1
            self.assertEqual(
                loader._select_safetensors_files(source, files, folder),
                files,
            )

    def test_select_safetensors_files_unions_across_distributed_ranks(self):
        """Distributed RunAI streaming broadcasts across the world group, so all
        participating ranks must receive the identical union of selected shards,
        while stage-local and non-distributed loads stay rank-local."""
        with tempfile.TemporaryDirectory() as folder:
            backbone_path = os.path.join(folder, "backbone.safetensors")
            tidar_path = os.path.join(folder, "tidar.safetensors")
            unused_path = os.path.join(folder, "unused.safetensors")
            safetensors.torch.save_file(
                {"model.layers.0.weight": torch.tensor([1.0])}, backbone_path
            )
            safetensors.torch.save_file(
                {"diffusion_output_layer.weight": torch.tensor([2.0])}, tidar_path
            )
            safetensors.torch.save_file(
                {"unused.weight": torch.tensor([3.0])}, unused_path
            )
            fork_ranks(
                _distributed_shard_selection_worker,
                args=(
                    os.path.join(folder, "store"),
                    folder,
                    [backbone_path, tidar_path, unused_path],
                ),
                nprocs=2,
            )


if __name__ == "__main__":
    unittest.main()
