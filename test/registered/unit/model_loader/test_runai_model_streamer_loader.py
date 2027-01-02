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
    def _write_index(model_path: str, weight_map: dict[str, str]) -> None:
        with open(os.path.join(model_path, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": weight_map}, f)

    @staticmethod
    def _make_fake_slice_streamer_module(
        tensors_by_path: dict[str, dict[str, torch.Tensor]],
    ):
        recorded: list[tuple[list[str], dict[str, object]]] = []

        class _FakeSafetensorsStreamer:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def stream_files(
                self,
                paths,
                s3_credentials=None,
                device="cpu",
                is_distributed=False,
                tensor_names=None,
                owned=True,
                memory_limit=None,
                exclude_tensor_names=None,
                tensor_slices=None,
            ):
                recorded.append(
                    (
                        list(paths),
                        {
                            "is_distributed": is_distributed,
                            "owned": owned,
                            "memory_limit": memory_limit,
                            "tensor_slices": tensor_slices,
                        },
                    )
                )
                wanted = set(tensor_names) if tensor_names is not None else None
                self._items = [
                    (
                        name,
                        (
                            t[tensor_slices[name][0] : tensor_slices[name][1]]
                            if tensor_slices and name in tensor_slices
                            else t
                        ),
                    )
                    for path in paths
                    for name, t in tensors_by_path[path].items()
                    if wanted is None or name in wanted
                ]

            def get_tensors(self):
                yield from self._items

        return SimpleNamespace(SafetensorsStreamer=_FakeSafetensorsStreamer), recorded

    @staticmethod
    def _make_host_engram_embedding(
        *,
        total_rows: int,
        dim: int,
        layer_id: int,
        row_start: int,
        rows: int,
        tp_size: int = 2,
    ):
        class _UnpinnedHostTable:
            def __init__(self, repl, nbytes, _name, _group):
                self.replication = repl
                self.dirty = False
                self.bytes = torch.zeros(nbytes, dtype=torch.uint8)
                self.device_ptr = 0

        parallel = SimpleNamespace(
            tp_size=tp_size, tp_rank=0 if tp_size == 1 else 1, tp_group=None
        )
        config = EngramConfig(
            placement=EngramPlacement.CPU, replication=EngramReplication.PER_NODE
        )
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

    @staticmethod
    def _make_cpu_offload_model(
        param_entries: list[
            tuple[str, torch.nn.Parameter, tuple[int, int] | None, torch.Tensor | None]
        ],
    ) -> torch.nn.Module:
        class _LeafOffloadModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._targets: dict[
                    int, tuple[tuple[int, int] | None, torch.Tensor]
                ] = {}

            def add_target(self, attr, param, row_slice, dst) -> None:
                self.register_parameter(attr, param)
                if dst is not None:
                    self._targets[id(param)] = (row_slice, dst)

            def cpu_offload_target(self, param: torch.nn.Parameter):
                return self._targets.get(id(param))

        root = torch.nn.Module()
        for full_name, param, row_slice, dst in param_entries:
            parts = full_name.split(".")
            cur = root
            for part in parts[:-2]:
                if part not in cur._modules:
                    cur.add_module(part, torch.nn.Module())
                cur = cur._modules[part]
            if parts[-2] not in cur._modules:
                cur.add_module(parts[-2], _LeafOffloadModule())
            cur._modules[parts[-2]].add_target(parts[-1], param, row_slice, dst)
        return root

    def test_cpu_offload_split_and_streaming_end_to_end(self):
        """Pure CPU shards drop from the GPU pass, mixed shards exclude via
        exclude_tensor_names, unindexed sidecar shards stay intact, and both
        row-sliced and full-table per_node Engram tables populate byte-identically."""
        total_rows, dim = 8, 64
        raw_w = torch.arange(total_rows * dim, dtype=torch.uint8).reshape(
            total_rows, dim
        )
        raw_s = torch.arange(total_rows * (dim // 32), dtype=torch.uint8).reshape(
            total_rows, dim // 32
        )
        weight_t = raw_w.view(torch.float8_e4m3fn)
        scale_t = raw_s.view(torch.float8_e8m0fnu)

        cases = (
            ("sliced_tp2", 2, 3, 3),
            ("full_per_node_tp1", 1, 0, total_rows),
        )
        for label, tp_size, row_start, rows in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as model_path:
                mixed = os.path.join(model_path, "model-00001-of-00002.safetensors")
                engram = os.path.join(model_path, "model-00002-of-00002.safetensors")
                sidecar = os.path.join(model_path, "mtp.safetensors")
                self._write_index(
                    model_path,
                    {
                        "layers.0.attn.weight": os.path.basename(mixed),
                        "layers.1.engram.embed.scale": os.path.basename(mixed),
                        "layers.1.engram.embed.weight": os.path.basename(engram),
                    },
                )
                embed = self._make_host_engram_embedding(
                    total_rows=total_rows,
                    dim=dim,
                    layer_id=1,
                    row_start=row_start,
                    rows=rows,
                    tp_size=tp_size,
                )
                model = torch.nn.Module()
                model.add_module("model", torch.nn.Module())
                layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
                wrap = torch.nn.Module()
                wrap.add_module("embed", embed)
                layers[1].add_module("engram", wrap)
                model.model.add_module("layers", layers)

                fake_mod, cpu_calls = self._make_fake_slice_streamer_module(
                    {
                        mixed: {"layers.1.engram.embed.scale": scale_t},
                        engram: {"layers.1.engram.embed.weight": weight_t},
                    }
                )
                gpu_calls = []

                def fake_gpu_iter(
                    files,
                    _is_dist,
                    _dev,
                    load_group=_DEFAULT_LOAD_GROUP,
                    *,
                    exclude_tensor_names=None,
                    after_stream_start=None,
                ):
                    gpu_calls.append((list(files), exclude_tensor_names))
                    if after_stream_start is not None:
                        after_stream_start()
                    yield "layers.0.attn.weight", torch.ones(2, 2)
                    yield "mtp.0.norm.weight", torch.full((2,), 3.0)

                with (
                    patch.dict(sys.modules, {"runai_model_streamer": fake_mod}),
                    patch.object(
                        runai_streamer,
                        "runai_safetensors_weights_iterator",
                        side_effect=fake_gpu_iter,
                    ),
                ):
                    yielded = dict(
                        runai_streamer.stream_runai_weights_for_model(
                            model_path,
                            [mixed, engram, sidecar],
                            index_file="model.safetensors.index.json",
                            prefix="",
                            model=model,
                            is_distributed=False,
                            target_device="cuda:0",
                        )
                    )

                expected_slices = (
                    None
                    if tp_size == 1
                    else {
                        "layers.1.engram.embed.scale": (row_start, row_start + rows),
                        "layers.1.engram.embed.weight": (row_start, row_start + rows),
                    }
                )
                self.assertEqual(
                    gpu_calls,
                    [([mixed, sidecar], ("layers.1.engram.embed.scale",))],
                )
                self.assertEqual(
                    cpu_calls[0][1],
                    {
                        "is_distributed": False,
                        "owned": False,
                        "memory_limit": 0,
                        "tensor_slices": expected_slices,
                    },
                )
                self.assertFalse(
                    getattr(
                        yielded["layers.1.engram.embed.weight"],
                        weight_utils.RUNAI_STREAMER_TENSOR_ATTR,
                        False,
                    )
                )
                embed._load_rows(embed.weight, yielded["layers.1.engram.embed.weight"])
                embed._load_rows(embed.scale, yielded["layers.1.engram.embed.scale"])
                self.assertTrue(embed.host_table.dirty)
                self.assertTrue(
                    torch.equal(
                        embed.weight.data[row_start : row_start + rows].view(
                            torch.uint8
                        ),
                        raw_w[row_start : row_start + rows],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        embed.scale.data[row_start : row_start + rows].view(
                            torch.uint8
                        ),
                        raw_s[row_start : row_start + rows],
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

    def test_cpu_slice_plan_is_rank_consistent_under_pp(self):
        """PP stages with different Engram layers (including none) must submit
        identical distributed GPU requests while streaming only local CPU slices."""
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
            self._write_index(model_path, weight_map)
            gpu_requests, cpu_routed = [], {}

            for rank, names in rank_owned.items():
                entries = [
                    ("model." + n, p, (0, 2), p.data[0:2])
                    for n in names
                    for p in [
                        torch.nn.Parameter(
                            torch.zeros(4, 4, dtype=torch.uint8), requires_grad=False
                        )
                    ]
                ]
                entries.append(
                    (
                        "model.layers.0.attn.weight",
                        torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False),
                        None,
                        None,
                    )
                )
                rank_gpu, rank_cpu = [], []

                def fake_gpu(
                    gpu_files,
                    _d,
                    _dev,
                    load_group=None,
                    *,
                    exclude_tensor_names=None,
                    after_stream_start=None,
                    rank_gpu=rank_gpu,
                ):
                    rank_gpu.append((list(gpu_files), exclude_tensor_names))
                    if after_stream_start is not None:
                        after_stream_start()
                    yield from ()

                def fake_cpu(cpu_slices, rank_cpu=rank_cpu):
                    rank_cpu.extend(sorted(cpu_slices))
                    return [(k, s.dst) for k, (_, s) in cpu_slices.items()]

                with (
                    patch.object(
                        runai_streamer, "_is_distributed_stream", return_value=True
                    ),
                    patch.object(
                        runai_streamer, "_all_gather_names", return_value=gathered
                    ),
                    patch.object(
                        runai_streamer,
                        "runai_safetensors_weights_iterator",
                        side_effect=fake_gpu,
                    ),
                    patch.object(
                        runai_streamer, "_stream_cpu_targets", side_effect=fake_cpu
                    ),
                ):
                    list(
                        runai_streamer.stream_runai_weights_for_model(
                            model_path,
                            files,
                            index_file="model.safetensors.index.json",
                            prefix="",
                            model=self._make_cpu_offload_model(entries),
                            is_distributed=True,
                            target_device="cuda:0",
                        )
                    )
                gpu_requests.append(rank_gpu[0])
                cpu_routed[rank] = rank_cpu

            self.assertEqual(len({repr(r) for r in gpu_requests}), 1)
            self.assertEqual(gpu_requests[0][0], [files[0], files[2]])
            self.assertEqual(
                gpu_requests[0][1],
                ("layers.1.engram.embed.scale", "layers.14.engram.embed.weight"),
            )
            self.assertEqual(
                cpu_routed["stage0"],
                ["layers.1.engram.embed.scale", "layers.1.engram.embed.weight"],
            )
            self.assertEqual(cpu_routed["stage1"], ["layers.14.engram.embed.weight"])
            self.assertEqual(cpu_routed["stage2_no_engram"], [])

    def test_cpu_slice_concurrent_overlap_and_error_propagation(self):
        """GPU and CPU passes overlap after stream_files() starts and propagate
        errors from either side without deadlock or leaked threads."""
        with tempfile.TemporaryDirectory() as model_path:
            gpu_shard = os.path.join(model_path, "model-00001-of-00002.safetensors")
            cpu_shard = os.path.join(model_path, "model-00002-of-00002.safetensors")
            self._write_index(
                model_path,
                {
                    "layers.0.attn.weight": os.path.basename(gpu_shard),
                    "layers.1.engram.embed.weight": os.path.basename(cpu_shard),
                },
            )
            p_w = torch.nn.Parameter(torch.zeros(4, 2), requires_grad=False)
            dst_w = p_w.data[0:2]
            model = self._make_cpu_offload_model(
                [("model.layers.1.engram.embed.weight", p_w, (0, 2), dst_w)]
            )

            def run_stream(gpu_fn, cpu_fn=None):
                with (
                    patch.object(
                        runai_streamer,
                        "runai_safetensors_weights_iterator",
                        side_effect=gpu_fn,
                    ),
                    patch.object(
                        runai_streamer,
                        "_stream_cpu_targets",
                        side_effect=cpu_fn or runai_streamer._stream_cpu_targets,
                    ),
                ):
                    return list(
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

            barrier, thread_ids, events = threading.Barrier(2, timeout=5.0), {}, []

            def concurrent_gpu(
                _f,
                _d,
                _dev,
                load_group=None,
                *,
                exclude_tensor_names=None,
                after_stream_start=None,
            ):
                thread_ids["gpu"] = threading.get_ident()
                events.append("gpu_started")
                after_stream_start()
                barrier.wait()
                yield "layers.0.attn.weight", torch.ones(2, 2)

            def concurrent_cpu(_slices):
                thread_ids["cpu"] = threading.get_ident()
                events.append("cpu_started")
                barrier.wait()
                dst_w.fill_(5.0)
                return [("layers.1.engram.embed.weight", dst_w)]

            yielded = run_stream(concurrent_gpu, concurrent_cpu)
            self.assertNotEqual(thread_ids["gpu"], thread_ids["cpu"])
            self.assertEqual(
                [n for n, _ in yielded],
                ["layers.0.attn.weight", "layers.1.engram.embed.weight"],
            )
            self.assertTrue(torch.all(dst_w == 5.0))
            self.assertLess(events.index("gpu_started"), events.index("cpu_started"))

            def failing_before_start(
                _f,
                _d,
                _dev,
                load_group=None,
                *,
                exclude_tensor_names=None,
                after_stream_start=None,
            ):
                raise RuntimeError("boom-before-start")
                yield from ()

            with self.assertRaisesRegex(RuntimeError, "boom-before-start"):
                run_stream(failing_before_start)

            cpu_failed = threading.Event()

            def gpu_wait_fail(
                _f,
                _d,
                _dev,
                load_group=None,
                *,
                exclude_tensor_names=None,
                after_stream_start=None,
            ):
                after_stream_start()
                self.assertTrue(cpu_failed.wait(timeout=5.0))
                yield "layers.0.attn.weight", torch.ones(2, 2)

            def failing_cpu(_slices):
                try:
                    raise RuntimeError("boom-cpu-slice")
                finally:
                    cpu_failed.set()

            with self.assertRaisesRegex(RuntimeError, "boom-cpu-slice"):
                run_stream(gpu_wait_fail, failing_cpu)
            self.assertFalse(
                any(t.name == "runai-cpu-offload-stream" for t in threading.enumerate())
            )

    def test_cpu_offload_validation_and_iterator_hooks(self):
        """Reject dtype/shape mismatches and invalid slice specs loudly, skip
        non-contiguous targets, and run iterator lifecycle hooks in order."""
        non_contig = torch.nn.Parameter(torch.zeros((4, 4)), requires_grad=False)
        self.assertEqual(
            runai_streamer._collect_cpu_load_params(
                self._make_cpu_offload_model(
                    [("engram.weight", non_contig, (0, 4), non_contig.data[:, ::2])]
                )
            ),
            {},
        )
        bad_p = torch.nn.Parameter(torch.zeros((4, 4)), requires_grad=False)
        with self.assertRaisesRegex(ValueError, "Invalid RunAI CPU row slice"):
            runai_streamer._collect_cpu_load_params(
                self._make_cpu_offload_model(
                    [("engram.weight", bad_p, (0, 2), bad_p.data)]
                )
            )
        scalar_p = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.assertIn(
            "engram.bias",
            runai_streamer._collect_cpu_load_params(
                self._make_cpu_offload_model(
                    [("engram.bias", scalar_p, None, scalar_p.data)]
                )
            ),
        )

        shard = "/unused/engram.safetensors"
        fake_mod, _ = self._make_fake_slice_streamer_module(
            {shard: {"engram.weight": torch.zeros((4, 8), dtype=torch.float8_e4m3fn)}}
        )
        with patch.dict(sys.modules, {"runai_model_streamer": fake_mod}):
            empty_dst = torch.empty((0, 8), dtype=torch.float8_e4m3fn)
            res = runai_streamer._stream_cpu_targets(
                {
                    "engram.weight": (
                        shard,
                        runai_streamer.RunaiCpuLoadSpec((2, 2), empty_dst),
                    )
                }
            )
            self.assertIs(res[0][1], empty_dst)
            for dst, err_pat in (
                (torch.zeros((2, 8), dtype=torch.uint8), "dtype"),
                (torch.zeros((2, 4), dtype=torch.float8_e4m3fn), "shape"),
            ):
                with self.assertRaisesRegex(ValueError, err_pat):
                    runai_streamer._stream_cpu_targets(
                        {
                            "engram.weight": (
                                shard,
                                runai_streamer.RunaiCpuLoadSpec((0, 2), dst),
                            )
                        }
                    )

        events, seen_kwargs = [], {}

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
                )
            )
        self.assertEqual([n for n, _ in items], ["a"])
        self.assertEqual(seen_kwargs["exclude_tensor_names"], ("engram.weight",))
        self.assertEqual(
            events, ["enter", "stream_files", "after_start", "get_tensors", "exit"]
        )


if __name__ == "__main__":
    unittest.main()
