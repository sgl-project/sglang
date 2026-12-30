import concurrent.futures
import json
import os
import struct
import sys
import tempfile
import threading
import types
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import torch

import sglang.srt.layers.engram as engram_mod
import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.runai_streamer as runai_streamer
import sglang.srt.model_loader.utils as model_loader_utils
import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.arg_groups.engram_config import (
    EngramConfig,
    EngramPlacement,
    EngramReplication,
)
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadConfig, LoadFormat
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

    @staticmethod
    def _write_safetensors(path: str, tensors: dict[str, torch.Tensor]) -> None:
        """Write a safetensors file supporting F8_E4M3 and F8_E8M0 dtypes."""
        dtype_names = {
            torch.float8_e4m3fn: "F8_E4M3",
            torch.float8_e8m0fnu: "F8_E8M0",
            torch.uint8: "U8",
            torch.float32: "F32",
        }
        header, blobs, offset = {}, [], 0
        for name, tensor in tensors.items():
            raw = tensor.contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
            header[name] = {
                "dtype": dtype_names[tensor.dtype],
                "shape": list(tensor.shape),
                "data_offsets": [offset, offset + len(raw)],
            }
            blobs.append(raw)
            offset += len(raw)
        encoded = json.dumps(header).encode("utf-8")
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))

    @staticmethod
    def _make_fake_file_streamer_module(
        *, reverse_chunks: bool = False, uri_map: dict[str, str] | None = None
    ):
        """Minimal in-memory RunAI FileChunks/FileStreamer backing local or mapped URI paths."""

        class _FakeFileChunks:
            def __init__(
                self, id: int, path: str, offsets: list[int], sizes: list[int]
            ):
                self.id = id
                self.path = path
                self.offsets = offsets
                self.sizes = sizes

        recorded_requests: list[tuple[list[_FakeFileChunks], dict[str, object]]] = []

        class _FakeFileStreamer:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def stream_files(
                self,
                file_stream_requests,
                credentials=None,
                device="cpu",
                memory_limit=None,
                owned=True,
            ):
                recorded_requests.append(
                    (
                        list(file_stream_requests),
                        {
                            "device": device,
                            "memory_limit": memory_limit,
                            "owned": owned,
                        },
                    )
                )
                self._requests = list(file_stream_requests)

            def get_chunks(self):
                chunks = []
                for req in self._requests:
                    local_path = uri_map[req.path] if uri_map else req.path
                    with open(local_path, "rb") as f:
                        for chunk_idx, (off, size) in enumerate(
                            zip(req.offsets, req.sizes)
                        ):
                            f.seek(off)
                            data = f.read(size)
                            buf = torch.frombuffer(
                                bytearray(data), dtype=torch.uint8
                            ).view(1, -1)
                            chunks.append((req.id, chunk_idx, buf))
                if reverse_chunks:
                    chunks.reverse()
                yield from chunks

        return (
            SimpleNamespace(
                FileChunks=_FakeFileChunks,
                FileStreamer=_FakeFileStreamer,
            ),
            recorded_requests,
        )

    @staticmethod
    def _make_host_engram_embedding(
        *,
        total_rows: int,
        dim: int,
        layer_id: int,
        row_start: int,
        rows: int,
        replication: str = EngramReplication.PER_NODE,
    ):
        """Build a real EngramEmbedding on CPU without memfd or cudaHostRegister."""

        class _UnpinnedHostTable:
            def __init__(self, repl, nbytes, _name, _group):
                self.replication = repl
                self.dirty = False
                self.bytes = torch.zeros(nbytes, dtype=torch.uint8)
                self.device_ptr = 0

        parallel = SimpleNamespace(tp_size=2, tp_rank=1, tp_group=None)
        config = EngramConfig(placement=EngramPlacement.CPU, replication=replication)
        with (
            patch.object(engram_mod, "get_parallel", return_value=parallel),
            patch.object(engram_mod, "resolve_engram_config", return_value=config),
            patch.object(engram_mod, "_get_model_ops", return_value=None),
            patch.object(
                engram_mod, "shard_range", return_value=(row_start, row_start + rows)
            ),
            patch.object(engram_mod, "_HostTable", _UnpinnedHostTable),
            patch.object(engram_mod, "_sorted_host_reads", return_value=False),
            patch.object(torch.cuda, "current_device", return_value=0),
        ):
            return engram_mod.EngramEmbedding(
                total_rows, dim, layer_id, (0, total_rows)
            )

    def test_cpu_slice_split_and_chunked_streaming_end_to_end(self):
        """Pure CPU shards drop from the GPU pass on every RunAI version, mixed
        shards exclude via exclude_tensor_names when available, unindexed sidecar
        shards stay intact, and out-of-order bounded FileStreamer chunks fill
        only this rank's Engram rows byte-identically."""
        total_rows, dim, row_start, rows = 8, 64, 3, 3
        raw_weight = torch.arange(total_rows * dim, dtype=torch.uint8).reshape(
            total_rows, dim
        )
        raw_scale = torch.arange(total_rows * (dim // 32), dtype=torch.uint8).reshape(
            total_rows, dim // 32
        )
        weight_t = raw_weight.view(torch.float8_e4m3fn)
        scale_t = raw_scale.view(torch.float8_e8m0fnu)

        with tempfile.TemporaryDirectory() as model_path:
            mixed_shard = os.path.join(model_path, "model-00001-of-00002.safetensors")
            engram_shard = os.path.join(model_path, "model-00002-of-00002.safetensors")
            sidecar_shard = os.path.join(model_path, "mtp.safetensors")
            self._write_safetensors(
                mixed_shard,
                {
                    "layers.0.attn.weight": torch.ones(2, 2, dtype=torch.float32),
                    "layers.1.engram.embed.scale": scale_t,
                },
            )
            self._write_safetensors(
                engram_shard,
                {"layers.1.engram.embed.weight": weight_t},
            )
            self._write_safetensors(
                sidecar_shard,
                {"mtp.0.norm.weight": torch.full((2,), 3.0, dtype=torch.float32)},
            )
            with open(
                os.path.join(model_path, "model.safetensors.index.json"), "w"
            ) as f:
                json.dump(
                    {
                        "weight_map": {
                            "layers.0.attn.weight": os.path.basename(mixed_shard),
                            "layers.1.engram.embed.scale": os.path.basename(
                                mixed_shard
                            ),
                            "layers.1.engram.embed.weight": os.path.basename(
                                engram_shard
                            ),
                        }
                    },
                    f,
                )

            for supports_exclude, use_s3_uri in (
                (True, False),
                (False, False),
                (True, True),
            ):
                with self.subTest(
                    supports_exclude=supports_exclude, use_s3_uri=use_s3_uri
                ):
                    embed = self._make_host_engram_embedding(
                        total_rows=total_rows,
                        dim=dim,
                        layer_id=1,
                        row_start=row_start,
                        rows=rows,
                    )
                    model = torch.nn.Module()
                    model.add_module("model", torch.nn.Module())
                    layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
                    engram_wrap = torch.nn.Module()
                    engram_wrap.add_module("embed", embed)
                    layers[1].add_module("engram", engram_wrap)
                    model.model.add_module("layers", layers)

                    if use_s3_uri:
                        hf_folder = "s3://bucket/dsv4"
                        uri_map = {
                            f"{hf_folder}/{os.path.basename(p)}": p
                            for p in (mixed_shard, engram_shard, sidecar_shard)
                        }
                        input_files = list(uri_map.keys())
                        expected_gpu_files = [input_files[0], input_files[2]]
                    else:
                        hf_folder = model_path
                        uri_map = None
                        input_files = [mixed_shard, engram_shard, sidecar_shard]
                        expected_gpu_files = [mixed_shard, sidecar_shard]

                    fake_mod, fs_requests = self._make_fake_file_streamer_module(
                        reverse_chunks=True, uri_map=uri_map
                    )
                    gpu_calls = []

                    def fake_gpu_iter(
                        files,
                        is_distributed,
                        device,
                        load_group=_DEFAULT_LOAD_GROUP,
                        *,
                        exclude_tensor_names=None,
                        after_stream_start=None,
                        before_close=None,
                    ):
                        gpu_calls.append((list(files), exclude_tensor_names))
                        try:
                            if after_stream_start is not None:
                                after_stream_start()
                            yield (
                                "layers.0.attn.weight",
                                torch.ones(2, 2, dtype=torch.float32),
                            )
                            yield (
                                "mtp.0.norm.weight",
                                torch.full((2,), 3.0, dtype=torch.float32),
                            )
                            if (
                                exclude_tensor_names is None
                                or "layers.1.engram.embed.scale"
                                not in exclude_tensor_names
                            ):
                                yield "layers.1.engram.embed.scale", scale_t
                        finally:
                            if before_close is not None:
                                before_close()

                    caps = runai_streamer.RunaiStreamerCapabilities(
                        exclude_tensor_names=supports_exclude,
                        bounded_file_chunks=True,
                    )
                    with (
                        patch.dict(sys.modules, {"runai_model_streamer": fake_mod}),
                        patch.object(
                            runai_streamer.ObjectStorageModel,
                            "get_path",
                            return_value=model_path,
                        ),
                        patch.object(
                            runai_streamer,
                            "_CPU_SLICE_CHUNK_BYTES",
                            64,
                        ),
                        patch.object(
                            runai_streamer,
                            "get_runai_streamer_capabilities",
                            return_value=caps,
                        ),
                        patch.object(
                            runai_streamer,
                            "runai_safetensors_weights_iterator",
                            side_effect=fake_gpu_iter,
                        ),
                    ):
                        yielded = list(
                            runai_streamer.stream_runai_weights_for_model(
                                hf_folder,
                                input_files,
                                index_file="model.safetensors.index.json",
                                prefix="",
                                model=model,
                                is_distributed=False,
                                target_device="cuda:0",
                            )
                        )

                    # Pure engram shard is dropped and unindexed sidecar stays intact.
                    self.assertEqual(len(gpu_calls), 1)
                    self.assertEqual(gpu_calls[0][0], expected_gpu_files)
                    expected_exclude = (
                        ("layers.1.engram.embed.scale",) if supports_exclude else None
                    )
                    self.assertEqual(gpu_calls[0][1], expected_exclude)

                    # Remote URIs issue 2 header sweeps before the slice data read;
                    # local files read headers directly and issue only the data read.
                    self.assertEqual(len(fs_requests), 3 if use_s3_uri else 1)
                    reqs, fs_kw = fs_requests[-1]
                    self.assertFalse(fs_kw["owned"])
                    self.assertEqual(
                        fs_kw["memory_limit"], runai_streamer._CPU_SLICE_MEMORY_LIMIT
                    )
                    total_bytes_read = sum(sum(r.sizes) for r in reqs)
                    expected_bytes = rows * dim + (
                        rows * (dim // 32) if supports_exclude else 0
                    )
                    self.assertEqual(total_bytes_read, expected_bytes)

                    # Feed yielded tensors into EngramEmbedding._load_rows and check
                    # byte-exact rows plus untouched unowned rows.
                    yielded_map = dict(yielded)
                    self.assertEqual(
                        set(yielded_map),
                        {
                            "layers.0.attn.weight",
                            "mtp.0.norm.weight",
                            "layers.1.engram.embed.weight",
                            "layers.1.engram.embed.scale",
                        },
                    )
                    self.assertFalse(
                        getattr(
                            yielded_map["layers.1.engram.embed.weight"],
                            weight_utils.RUNAI_STREAMER_TENSOR_ATTR,
                            False,
                        )
                    )
                    embed._load_rows(
                        embed.weight, yielded_map["layers.1.engram.embed.weight"]
                    )
                    embed._load_rows(
                        embed.scale, yielded_map["layers.1.engram.embed.scale"]
                    )
                    self.assertTrue(embed.host_table.dirty)
                    self.assertTrue(
                        torch.equal(
                            embed.weight.data[row_start : row_start + rows].view(
                                torch.uint8
                            ),
                            raw_weight[row_start : row_start + rows],
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            embed.scale.data[row_start : row_start + rows].view(
                                torch.uint8
                            ),
                            raw_scale[row_start : row_start + rows],
                        )
                    )
                    self.assertEqual(
                        embed.weight.data[:row_start].view(torch.uint8).sum().item(), 0
                    )
                    self.assertEqual(
                        embed.weight.data[row_start + rows :]
                        .view(torch.uint8)
                        .sum()
                        .item(),
                        0,
                    )

    @staticmethod
    def _make_slice_provider_model(
        param_entries: list[
            tuple[str, torch.nn.Parameter, tuple[int, int] | None, torch.Tensor | None]
        ],
    ) -> torch.nn.Module:
        """Build a real nn.Module hierarchy whose leaf modules implement CpuRowSliceProvider."""

        class _LeafSliceModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._targets: dict[int, tuple[tuple[int, int], torch.Tensor]] = {}

            def add_target(
                self,
                attr: str,
                param: torch.nn.Parameter,
                row_slice: tuple[int, int] | None,
                dst: torch.Tensor | None,
            ) -> None:
                self.register_parameter(attr, param)
                if row_slice is not None and dst is not None:
                    self._targets[id(param)] = (row_slice, dst)

            def cpu_row_slice_target(self, param: torch.nn.Parameter):
                return self._targets.get(id(param))

        root = torch.nn.Module()
        for full_name, param, row_slice, dst in param_entries:
            parts = full_name.split(".")
            cur = root
            for part in parts[:-2]:
                child = cur._modules.get(part)
                if child is None:
                    child = torch.nn.Module()
                    cur.add_module(part, child)
                cur = child
            leaf_name = parts[-2]
            leaf = cur._modules.get(leaf_name)
            if leaf is None:
                leaf = _LeafSliceModule()
                cur.add_module(leaf_name, leaf)
            leaf.add_target(parts[-1], param, row_slice, dst)
        return root

    def test_cpu_slice_plan_is_rank_consistent_under_pp(self):
        """PP stages with different Engram layers (including stages with none)
        must issue identical distributed GPU requests while each rank streams
        only its own CPU slices; non-opted-in CPU parameters stay single-pass."""
        weight_map = {
            "layers.0.attn.weight": "model-00001-of-00003.safetensors",
            "layers.1.engram.embed.scale": "model-00001-of-00003.safetensors",
            "layers.1.engram.embed.weight": "model-00002-of-00003.safetensors",
            "layers.14.attn.weight": "model-00003-of-00003.safetensors",
            "layers.14.engram.embed.weight": "model-00003-of-00003.safetensors",
        }
        rank_owned = {
            "stage0": ["layers.1.engram.embed.weight", "layers.1.engram.embed.scale"],
            "stage1": ["layers.14.engram.embed.weight"],
            "stage2_no_engram": [],
        }
        gathered = [sorted(names) for names in rank_owned.values()]

        with tempfile.TemporaryDirectory() as model_path:
            files = [
                os.path.join(model_path, f) for f in sorted(set(weight_map.values()))
            ]
            with open(
                os.path.join(model_path, "model.safetensors.index.json"), "w"
            ) as f:
                json.dump({"weight_map": weight_map}, f)

            for supports_exclude in (True, False):
                with self.subTest(supports_exclude=supports_exclude):
                    gpu_requests = []
                    cpu_routed = {}
                    caps = runai_streamer.RunaiStreamerCapabilities(
                        exclude_tensor_names=supports_exclude,
                        bounded_file_chunks=True,
                    )
                    for rank, names in rank_owned.items():
                        entries = []
                        for name in names:
                            p = torch.nn.Parameter(
                                torch.zeros(4, 4, dtype=torch.uint8),
                                requires_grad=False,
                            )
                            entries.append(("model." + name, p, (0, 2), p.data[0:2]))
                        # Include a plain CPU parameter (e.g. --cpu-offload-gb) that does not opt in.
                        plain = torch.nn.Parameter(
                            torch.zeros(2, 2), requires_grad=False
                        )
                        entries.append(
                            ("model.layers.0.attn.weight", plain, None, None)
                        )
                        model_view = self._make_slice_provider_model(entries)

                        rank_gpu = []
                        rank_cpu = []

                        def fake_gpu(
                            gpu_files,
                            is_distributed,
                            device,
                            load_group=None,
                            *,
                            exclude_tensor_names=None,
                            after_stream_start=None,
                            before_close=None,
                            rank_gpu=rank_gpu,
                        ):
                            rank_gpu.append((list(gpu_files), exclude_tensor_names))
                            if after_stream_start is not None:
                                after_stream_start()
                            if before_close is not None:
                                before_close()
                            yield from ()

                        def fake_cpu(
                            cpu_slices,
                            *,
                            before_close=None,
                            on_error=None,
                            rank_cpu=rank_cpu,
                        ):
                            rank_cpu.extend(sorted(cpu_slices))
                            if before_close is not None:
                                before_close()
                            return [(k, s.dst) for k, (_, s) in cpu_slices.items()]

                        with (
                            patch.object(
                                runai_streamer,
                                "_is_distributed_stream",
                                return_value=True,
                            ),
                            patch.object(
                                runai_streamer,
                                "_all_gather_names",
                                return_value=gathered,
                            ),
                            patch.object(
                                runai_streamer,
                                "get_runai_streamer_capabilities",
                                return_value=caps,
                            ),
                            patch.object(
                                runai_streamer,
                                "runai_safetensors_weights_iterator",
                                side_effect=fake_gpu,
                            ),
                            patch.object(
                                runai_streamer,
                                "_stream_cpu_slices",
                                side_effect=fake_cpu,
                            ),
                        ):
                            list(
                                runai_streamer.stream_runai_weights_for_model(
                                    model_path,
                                    files,
                                    index_file="model.safetensors.index.json",
                                    prefix="",
                                    model=model_view,
                                    is_distributed=True,
                                    target_device="cuda:0",
                                )
                            )
                        self.assertEqual(len(rank_gpu), 1)
                        gpu_requests.append(rank_gpu[0])
                        cpu_routed[rank] = rank_cpu

                    # Every rank sends the exact same GPU pass request.
                    self.assertEqual(len({repr(r) for r in gpu_requests}), 1)
                    gpu_files, gpu_excl = gpu_requests[0]
                    # Pure engram shard (files[1]) is always dropped.
                    self.assertEqual(gpu_files, [files[0], files[2]])
                    if supports_exclude:
                        self.assertEqual(
                            gpu_excl,
                            (
                                "layers.1.engram.embed.scale",
                                "layers.14.engram.embed.weight",
                            ),
                        )
                        self.assertEqual(
                            cpu_routed["stage0"],
                            [
                                "layers.1.engram.embed.scale",
                                "layers.1.engram.embed.weight",
                            ],
                        )
                        self.assertEqual(
                            cpu_routed["stage1"], ["layers.14.engram.embed.weight"]
                        )
                    else:
                        self.assertIsNone(gpu_excl)
                        # Without exclude_tensor_names, mixed-shard tensors stay in GPU pass.
                        self.assertEqual(
                            cpu_routed["stage0"], ["layers.1.engram.embed.weight"]
                        )
                        self.assertEqual(cpu_routed["stage1"], [])
                    self.assertEqual(cpu_routed["stage2_no_engram"], [])

    def test_cpu_slice_concurrent_overlap_teardown_and_error_propagation(self):
        """GPU and CPU FileStreamer passes overlap after stream_files() starts,
        neither closes while the other is reading, and failures on either side
        propagate without deadlock or leaked threads."""
        with tempfile.TemporaryDirectory() as model_path:
            gpu_shard = os.path.join(model_path, "model-00001-of-00002.safetensors")
            cpu_shard = os.path.join(model_path, "model-00002-of-00002.safetensors")
            self._write_safetensors(
                gpu_shard, {"layers.0.attn.weight": torch.ones(2, 2)}
            )
            self._write_safetensors(
                cpu_shard, {"layers.1.engram.embed.weight": torch.ones(4, 2)}
            )
            with open(
                os.path.join(model_path, "model.safetensors.index.json"), "w"
            ) as f:
                json.dump(
                    {
                        "weight_map": {
                            "layers.0.attn.weight": os.path.basename(gpu_shard),
                            "layers.1.engram.embed.weight": os.path.basename(cpu_shard),
                        }
                    },
                    f,
                )

            p_w = torch.nn.Parameter(torch.zeros(4, 2), requires_grad=False)
            dst_w = p_w.data[0:2]
            model = self._make_slice_provider_model(
                [("model.layers.1.engram.embed.weight", p_w, (0, 2), dst_w)]
            )
            caps = runai_streamer.RunaiStreamerCapabilities(True, True)

            barrier = threading.Barrier(2, timeout=5.0)
            thread_ids: dict[str, int] = {}
            events: list[str] = []

            def concurrent_gpu(
                files,
                is_distributed,
                device,
                load_group=None,
                *,
                exclude_tensor_names=None,
                after_stream_start=None,
                before_close=None,
            ):
                thread_ids["gpu"] = threading.get_ident()
                try:
                    events.append("gpu_started")
                    after_stream_start()
                    barrier.wait()
                    yield "layers.0.attn.weight", torch.ones(2, 2)
                finally:
                    events.append("gpu_drained")
                    before_close()
                    events.append("gpu_closed")

            def concurrent_cpu(cpu_slices, *, before_close=None, on_error=None):
                thread_ids["cpu"] = threading.get_ident()
                events.append("cpu_started")
                try:
                    barrier.wait()
                    dst_w.fill_(5.0)
                    return [("layers.1.engram.embed.weight", dst_w)]
                finally:
                    events.append("cpu_drained")
                    before_close()
                    events.append("cpu_closed")

            with (
                patch.object(
                    runai_streamer, "get_runai_streamer_capabilities", return_value=caps
                ),
                patch.object(
                    runai_streamer,
                    "runai_safetensors_weights_iterator",
                    side_effect=concurrent_gpu,
                ),
                patch.object(
                    runai_streamer, "_stream_cpu_slices", side_effect=concurrent_cpu
                ),
            ):
                yielded = list(
                    runai_streamer.stream_runai_weights_for_model(
                        model_path,
                        [gpu_shard, cpu_shard],
                        index_file="model.safetensors.index.json",
                        prefix="",
                        model=model,
                        is_distributed=False,
                        target_device="cuda:0",
                    )
                )

            self.assertNotEqual(thread_ids["gpu"], thread_ids["cpu"])
            self.assertEqual(
                [n for n, _ in yielded],
                ["layers.0.attn.weight", "layers.1.engram.embed.weight"],
            )
            self.assertTrue(torch.all(dst_w == 5.0))
            self.assertLess(events.index("gpu_started"), events.index("cpu_started"))
            self.assertLess(events.index("gpu_drained"), events.index("cpu_closed"))
            self.assertLess(events.index("cpu_drained"), events.index("gpu_closed"))
            self.assertEqual(events[-1], "gpu_closed")

            # GPU failure before after_stream_start must not fail trying to join.
            def failing_before_start(
                files,
                is_distributed,
                device,
                load_group=None,
                *,
                exclude_tensor_names=None,
                after_stream_start=None,
                before_close=None,
            ):
                try:
                    raise RuntimeError("boom-before-start")
                finally:
                    before_close()
                yield from ()

            with (
                patch.object(
                    runai_streamer, "get_runai_streamer_capabilities", return_value=caps
                ),
                patch.object(
                    runai_streamer,
                    "runai_safetensors_weights_iterator",
                    side_effect=failing_before_start,
                ),
                self.assertRaisesRegex(RuntimeError, "boom-before-start"),
            ):
                list(
                    runai_streamer.stream_runai_weights_for_model(
                        model_path,
                        [gpu_shard, cpu_shard],
                        index_file="model.safetensors.index.json",
                        prefix="",
                        model=model,
                        is_distributed=False,
                        target_device="cuda:0",
                    )
                )

            # CPU failure inside _stream_cpu_slices reports via on_error before
            # waiting on before_close so the GPU pass fails fast without deadlocking.
            cpu_failed_event = threading.Event()

            def gpu_waiting_for_cpu_fail(
                files,
                is_distributed,
                device,
                load_group=None,
                *,
                exclude_tensor_names=None,
                after_stream_start=None,
                before_close=None,
            ):
                try:
                    after_stream_start()
                    self.assertTrue(cpu_failed_event.wait(timeout=5.0))
                    yield "layers.0.attn.weight", torch.ones(2, 2)
                finally:
                    before_close()

            def failing_cpu(cpu_slices, *, before_close=None, on_error=None):
                try:
                    raise RuntimeError("boom-cpu-slice")
                except BaseException as exc:
                    on_error(exc)
                    cpu_failed_event.set()
                    raise
                finally:
                    before_close()

            with (
                patch.object(
                    runai_streamer, "get_runai_streamer_capabilities", return_value=caps
                ),
                patch.object(
                    runai_streamer,
                    "runai_safetensors_weights_iterator",
                    side_effect=gpu_waiting_for_cpu_fail,
                ),
                patch.object(
                    runai_streamer, "_stream_cpu_slices", side_effect=failing_cpu
                ),
                self.assertRaisesRegex(RuntimeError, "boom-cpu-slice"),
            ):
                list(
                    runai_streamer.stream_runai_weights_for_model(
                        model_path,
                        [gpu_shard, cpu_shard],
                        index_file="model.safetensors.index.json",
                        prefix="",
                        model=model,
                        is_distributed=False,
                        target_device="cuda:0",
                    )
                )
            self.assertFalse(
                any(t.name == "runai-cpu-slice-stream" for t in threading.enumerate())
            )

    def test_cpu_slice_validation_rejects_mismatches_and_handles_empty_slice(self):
        """Slice streaming must reject dtype/bounds mismatches and truncated
        reads loudly, skip non-contiguous destinations, and handle empty (0-row)
        slices with zero FileStreamer I/O."""
        non_contig_p = torch.nn.Parameter(torch.zeros((4, 4)), requires_grad=False)
        non_contig_model = self._make_slice_provider_model(
            [("engram.weight", non_contig_p, (0, 4), non_contig_p.data[:, ::2])]
        )
        self.assertEqual(runai_streamer._collect_cpu_slice_params(non_contig_model), {})

        bad_slice_p = torch.nn.Parameter(torch.zeros((4, 4)), requires_grad=False)
        bad_slice_model = self._make_slice_provider_model(
            [("engram.weight", bad_slice_p, (0, 2), bad_slice_p.data)]
        )
        with self.assertRaisesRegex(ValueError, "Invalid RunAI CPU row slice"):
            runai_streamer._collect_cpu_slice_params(bad_slice_model)

        with tempfile.TemporaryDirectory() as tmpdir:
            shard = os.path.join(tmpdir, "engram.safetensors")
            self._write_safetensors(
                shard,
                {"engram.weight": torch.zeros((4, 8), dtype=torch.float8_e4m3fn)},
            )
            fake_mod, fs_requests = self._make_fake_file_streamer_module()

            with patch.dict(sys.modules, {"runai_model_streamer": fake_mod}):
                # Empty (0-row) slice submits no FileStreamer requests.
                empty_dst = torch.empty((0, 8), dtype=torch.float8_e4m3fn)
                empty_spec = runai_streamer.RunaiCpuSliceLoadSpec((2, 2), empty_dst)
                res = runai_streamer._stream_cpu_slices(
                    {"engram.weight": (shard, empty_spec)}
                )
                self.assertEqual(len(res), 1)
                self.assertIs(res[0][1], empty_dst)
                self.assertEqual(fs_requests, [])

                # Dtype mismatch (FP8 checkpoint into MXFP4 uint8 destination) fails.
                wrong_dtype_dst = torch.zeros((2, 8), dtype=torch.uint8)
                with self.assertRaisesRegex(ValueError, "dtype"):
                    runai_streamer._stream_cpu_slices(
                        {
                            "engram.weight": (
                                shard,
                                runai_streamer.RunaiCpuSliceLoadSpec(
                                    (0, 2), wrong_dtype_dst
                                ),
                            )
                        }
                    )

                # Out-of-bounds row slice fails.
                oob_dst = torch.zeros((3, 8), dtype=torch.float8_e4m3fn)
                with self.assertRaisesRegex(ValueError, "out of bounds"):
                    runai_streamer._stream_cpu_slices(
                        {
                            "engram.weight": (
                                shard,
                                runai_streamer.RunaiCpuSliceLoadSpec((3, 6), oob_dst),
                            )
                        }
                    )

            # Truncated chunk from FileStreamer fails loudly.
            class _TruncatedFileStreamer:
                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    pass

                def stream_files(self, requests, **_kwargs):
                    self._req = requests[0]

                def get_chunks(self):
                    yield self._req.id, 0, torch.zeros((1, 1), dtype=torch.uint8)

            trunc_mod = SimpleNamespace(
                FileChunks=fake_mod.FileChunks,
                FileStreamer=_TruncatedFileStreamer,
            )
            valid_dst = torch.zeros((2, 8), dtype=torch.float8_e4m3fn)
            with (
                patch.dict(sys.modules, {"runai_model_streamer": trunc_mod}),
                self.assertRaisesRegex(ValueError, "Truncated RunAI slice chunk"),
            ):
                runai_streamer._stream_cpu_slices(
                    {
                        "engram.weight": (
                            shard,
                            runai_streamer.RunaiCpuSliceLoadSpec((0, 2), valid_dst),
                        )
                    }
                )

    def test_runai_streamer_capabilities_and_iterator_hooks(self):
        """Capability detection distinguishes legacy (<0.17), 0.17/0.18, and
        post-#555 streamers; runai_safetensors_weights_iterator forwards
        exclude_tensor_names and runs lifecycle hooks in order."""

        class _LegacyFC:
            def __init__(self, id, path, offset, chunks):
                pass

        class _ModernFC:
            def __init__(self, id, path, offsets, sizes):
                pass

        class _LegacyFS:
            def stream_files(self, requests, credentials=None, device="cpu"):
                pass

        class _ModernFS:
            def stream_files(
                self,
                requests,
                credentials=None,
                device="cpu",
                memory_limit=None,
                owned=True,
            ):
                pass

        class _St018:
            def stream_files(self, paths, device="cpu", is_distributed=False):
                pass

        class _St555:
            def stream_files(
                self,
                paths,
                device="cpu",
                is_distributed=False,
                exclude_tensor_names=None,
            ):
                pass

        for mod_ns, expected in (
            (
                SimpleNamespace(
                    SafetensorsStreamer=_St018,
                    FileStreamer=_LegacyFS,
                    FileChunks=_LegacyFC,
                ),
                runai_streamer.RunaiStreamerCapabilities(False, False),
            ),
            (
                SimpleNamespace(
                    SafetensorsStreamer=_St018,
                    FileStreamer=_ModernFS,
                    FileChunks=_ModernFC,
                ),
                runai_streamer.RunaiStreamerCapabilities(False, True),
            ),
            (
                SimpleNamespace(
                    SafetensorsStreamer=_St555,
                    FileStreamer=_ModernFS,
                    FileChunks=_ModernFC,
                ),
                runai_streamer.RunaiStreamerCapabilities(True, True),
            ),
        ):
            with patch.dict(sys.modules, {"runai_model_streamer": mod_ns}):
                self.assertEqual(
                    runai_streamer.get_runai_streamer_capabilities(), expected
                )

        events: list[str] = []
        seen_kwargs: dict[str, object] = {}

        class _HookStreamer:
            def __enter__(self):
                events.append("enter")
                return self

            def __exit__(self, *_args):
                events.append("exit")

            def stream_files(self, _files, **kwargs):
                seen_kwargs.update(kwargs)
                self.files_to_tensors_metadata = {0: [object()]}
                events.append("stream_files")

            def get_tensors(self):
                events.append("get_tensors")
                yield "a", torch.ones(2)

        with patch.dict(
            sys.modules,
            {
                "runai_model_streamer": SimpleNamespace(
                    SafetensorsStreamer=_HookStreamer
                )
            },
        ):
            items = list(
                weight_utils.runai_safetensors_weights_iterator(
                    ["model.safetensors"],
                    is_distributed=False,
                    device="cpu",
                    exclude_tensor_names=("engram.weight",),
                    after_stream_start=lambda: events.append("after_start"),
                    before_close=lambda: events.append("before_close"),
                )
            )
        self.assertEqual([n for n, _ in items], ["a"])
        self.assertEqual(seen_kwargs["exclude_tensor_names"], ("engram.weight",))
        self.assertEqual(
            events,
            [
                "enter",
                "stream_files",
                "after_start",
                "get_tensors",
                "before_close",
                "exit",
            ],
        )


if __name__ == "__main__":
    unittest.main()
