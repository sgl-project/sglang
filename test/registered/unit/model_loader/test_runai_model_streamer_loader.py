import concurrent.futures
import json
import os
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import sglang.srt.model_loader.loader as loader_mod
import sglang.srt.model_loader.runai_streamer as runai_streamer
import sglang.srt.model_loader.utils as model_loader_utils
import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadConfig, LoadFormat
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
    def _make_distributed_loader() -> loader_mod.RunaiModelStreamerLoader:
        loader = loader_mod.RunaiModelStreamerLoader(
            LoadConfig(
                load_format=LoadFormat.RUNAI_STREAMER,
                model_loader_extra_config={"distributed": True},
            )
        )
        loader.target_device_str = "cuda:0"
        return loader

    @staticmethod
    def _run_with_mocked_streamer(
        loader: loader_mod.RunaiModelStreamerLoader,
        config,
        model,
        *,
        files,
        caps,
        fake_iter,
    ):
        with (
            patch.object(loader_mod, "get_server_args", return_value=None),
            patch.object(runai_utils, "list_safetensors", return_value=files),
            patch.object(
                runai_streamer,
                "get_runai_streamer_capabilities",
                return_value=caps,
            ),
            patch.object(
                runai_streamer,
                "runai_safetensors_weights_iterator",
                side_effect=fake_iter,
            ),
        ):
            return list(loader._get_all_weights(config, model))

    def test_get_runai_streamer_capabilities(self):
        class _BasicStreamer:
            def stream_files(self, files, device="cpu", is_distributed=False):
                pass

        class _FullStreamer:
            def stream_files(
                self,
                files,
                tensor_names=None,
                exclude_tensor_names=None,
                tensor_dsts=None,
                tensor_slices=None,
                memory_limit=None,
            ):
                pass

        class _TensorNamesOnlyStreamer:
            def stream_files(self, files, tensor_names=None):
                pass

        cases = (
            (_BasicStreamer, runai_streamer.RunaiStreamerCapabilities()),
            (_TensorNamesOnlyStreamer, runai_streamer.RunaiStreamerCapabilities(True)),
            (_FullStreamer, runai_streamer.RunaiStreamerCapabilities(True, True)),
        )
        for streamer_cls, expected in cases:
            with patch.dict(
                sys.modules,
                {
                    "runai_model_streamer": SimpleNamespace(
                        SafetensorsStreamer=streamer_cls
                    )
                },
            ):
                self.assertEqual(
                    runai_streamer.get_runai_streamer_capabilities(), expected
                )

    def test_attach_runai_cpu_direct_load(self):
        param = torch.nn.Parameter(torch.zeros((4, 4)), requires_grad=False)
        runai_streamer.attach_runai_cpu_direct_load(param, (0, 4), param.data[:, ::2])
        self.assertIsNone(runai_streamer.get_runai_cpu_direct_load(param))

        contig_dst = param.data[1:3]
        runai_streamer.attach_runai_cpu_direct_load(param, (1, 3), contig_dst)
        spec = runai_streamer.get_runai_cpu_direct_load(param)
        self.assertIsNotNone(spec)
        self.assertEqual(spec.row_slice, (1, 3))
        self.assertIs(spec.dst, contig_dst)

    def test_set_runai_streamer_env_imds_and_timeout_defaults(self):
        load_config = LoadConfig(load_format=LoadFormat.RUNAI_STREAMER)

        with patch.dict(os.environ, {}, clear=True):
            weight_utils.set_runai_streamer_env(load_config)
            self.assertEqual(os.environ.get("RUNAI_STREAMER_S3_TIMEOUT"), "60")
            self.assertNotIn("AWS_EC2_METADATA_DISABLED", os.environ)

        with patch.dict(
            os.environ,
            {
                "AWS_ACCESS_KEY_ID": "test-key",
                "AWS_ENDPOINT_URL": "http://minio.local:9000",
            },
            clear=True,
        ):
            weight_utils.set_runai_streamer_env(load_config)
            self.assertEqual(
                os.environ.get("RUNAI_STREAMER_S3_ENDPOINT"),
                "http://minio.local:9000",
            )
            self.assertEqual(os.environ.get("AWS_EC2_METADATA_DISABLED"), "true")
            self.assertEqual(os.environ.get("RUNAI_STREAMER_S3_TIMEOUT"), "60")

        # Instance role (no static key) keeps IMDS enabled even with custom endpoint.
        with patch.dict(
            os.environ,
            {"AWS_ENDPOINT_URL": "http://minio.local:9000"},
            clear=True,
        ):
            weight_utils.set_runai_streamer_env(load_config)
            self.assertNotIn("AWS_EC2_METADATA_DISABLED", os.environ)

    def test_cpu_offload_split_indexed_direct_engram_and_gpu_pass(self):
        with tempfile.TemporaryDirectory() as model_path:
            gpu_shard = os.path.join(model_path, "model-00001-of-00002.safetensors")
            engram_shard = os.path.join(model_path, "model-00002-of-00002.safetensors")
            save_file(
                {
                    "layers.0.attn.weight": torch.ones(4, 4),
                    "layers.1.engram.embed.scale": torch.arange(
                        16, dtype=torch.uint8
                    ).reshape(4, 4),
                },
                gpu_shard,
            )
            save_file(
                {
                    "layers.1.engram.embed.weight": torch.arange(
                        64, dtype=torch.uint8
                    ).reshape(4, 16),
                },
                engram_shard,
            )
            with open(
                os.path.join(model_path, "model.safetensors.index.json"), "w"
            ) as f:
                json.dump(
                    {
                        "weight_map": {
                            "layers.0.attn.weight": "model-00001-of-00002.safetensors",
                            "layers.1.engram.embed.scale": "model-00001-of-00002.safetensors",
                            "layers.1.engram.embed.weight": "model-00002-of-00002.safetensors",
                        }
                    },
                    f,
                )

            shared_weight = torch.zeros((4, 16), dtype=torch.uint8)
            shared_scale = torch.zeros((4, 4), dtype=torch.uint8)
            dst_w, dst_s = shared_weight[1:3], shared_scale[1:3]
            p_engram_w = torch.nn.Parameter(shared_weight, requires_grad=False)
            p_engram_s = torch.nn.Parameter(shared_scale, requires_grad=False)
            runai_streamer.attach_runai_cpu_direct_load(p_engram_w, (1, 3), dst_w)
            runai_streamer.attach_runai_cpu_direct_load(p_engram_s, (1, 3), dst_s)

            model = SimpleNamespace(
                allow_patterns_overrides=None,
                safetensors_index_file="model.safetensors.index.json",
                named_parameters=lambda: [
                    ("model.layers.1.engram.embed.weight", p_engram_w),
                    ("model.layers.1.engram.embed.scale", p_engram_s),
                ],
                remap_weight_name_to_dpsk_hf_format=lambda name: (
                    "model." + name if name.startswith("layers.") else name
                ),
            )
            config = SimpleNamespace(
                model_path=model_path,
                revision=None,
                hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]),
            )
            calls = []

            def fake_iter(
                files, is_distributed, device, load_group=_DEFAULT_LOAD_GROUP, **kwargs
            ):
                calls.append((list(files), is_distributed, device, kwargs))
                if kwargs.get("tensor_dsts"):
                    yield from kwargs["tensor_dsts"].items()
                else:
                    yield "layers.0.attn.weight", torch.ones(4, 4)

            yielded = self._run_with_mocked_streamer(
                self._make_distributed_loader(),
                config,
                model,
                files=[gpu_shard, engram_shard],
                caps=runai_streamer.RunaiStreamerCapabilities(True, True),
                fake_iter=fake_iter,
            )

            self.assertEqual(len(calls), 2)
            gpu_files, gpu_dist, gpu_dev, gpu_kw = next(c for c in calls if c[1])
            cpu_files, cpu_dist, cpu_dev, cpu_kw = next(c for c in calls if not c[1])

            # GPU pass omits engram-only shard and excludes shared scale.
            self.assertEqual(gpu_files, [gpu_shard])
            self.assertTrue(gpu_dist)
            self.assertEqual(gpu_dev, "cuda:0")
            self.assertEqual(
                gpu_kw["exclude_tensor_names"], ["layers.1.engram.embed.scale"]
            )

            # CPU direct-dst pass reads only this rank's row slice straight into dst.
            self.assertEqual(cpu_files, [gpu_shard, engram_shard])
            self.assertFalse(cpu_dist)
            self.assertEqual(cpu_dev, "cpu")
            self.assertTrue(cpu_kw.get("disable_tqdm"))
            self.assertEqual(
                set(cpu_kw["tensor_names"]),
                {"layers.1.engram.embed.weight", "layers.1.engram.embed.scale"},
            )
            self.assertEqual(
                cpu_kw["tensor_slices"],
                {
                    "layers.1.engram.embed.weight": (1, 3),
                    "layers.1.engram.embed.scale": (1, 3),
                },
            )
            self.assertIs(cpu_kw["tensor_dsts"]["layers.1.engram.embed.weight"], dst_w)
            self.assertIs(cpu_kw["tensor_dsts"]["layers.1.engram.embed.scale"], dst_s)
            self.assertEqual(
                {name for name, _ in yielded},
                {
                    "layers.0.attn.weight",
                    "layers.1.engram.embed.weight",
                    "layers.1.engram.embed.scale",
                },
            )

    def test_cpu_offload_split_is_rank_consistent_under_pp(self):
        """Ranks owning different Engram layers (PP stages) must still send the
        same GPU distributed request; only their CPU passes differ."""
        weight_map = {
            "layers.0.attn.weight": "model-00001-of-00003.safetensors",
            "layers.1.engram.embed.scale": "model-00001-of-00003.safetensors",
            "layers.1.engram.embed.weight": "model-00002-of-00003.safetensors",
            "layers.14.attn.weight": "model-00003-of-00003.safetensors",
            "layers.14.engram.embed.weight": "model-00003-of-00003.safetensors",
        }
        rank_engram_names = {
            "stage0": ["layers.1.engram.embed.weight", "layers.1.engram.embed.scale"],
            "stage1": ["layers.14.engram.embed.weight"],
            "no_engram": [],
        }
        gathered = [sorted(names) for names in rank_engram_names.values()]

        with tempfile.TemporaryDirectory() as model_path:
            files = [
                os.path.join(model_path, f) for f in sorted(set(weight_map.values()))
            ]
            with open(
                os.path.join(model_path, "model.safetensors.index.json"), "w"
            ) as f:
                json.dump({"weight_map": weight_map}, f)

            requests = {}
            for rank, names in rank_engram_names.items():
                params = []
                for name in names:
                    param = torch.nn.Parameter(
                        torch.zeros(4, 4, dtype=torch.uint8), requires_grad=False
                    )
                    runai_streamer.attach_runai_cpu_direct_load(
                        param, (0, 2), param.data[0:2]
                    )
                    params.append(("model." + name, param))
                model = SimpleNamespace(named_parameters=lambda params=params: params)
                calls = []

                def fake_iter(
                    files, is_distributed, device, load_group=None, calls=calls, **kw
                ):
                    calls.append((list(files), is_distributed, kw))
                    yield from (kw.get("tensor_dsts") or {}).items()

                with (
                    patch.object(
                        runai_streamer, "_is_distributed_stream", return_value=True
                    ),
                    patch.object(
                        runai_streamer, "_all_gather_names", return_value=gathered
                    ),
                    patch.object(
                        runai_streamer, "_prime_runai_rank_discovery"
                    ) as prime,
                    patch.object(
                        runai_streamer,
                        "get_runai_streamer_capabilities",
                        return_value=runai_streamer.RunaiStreamerCapabilities(
                            True, True
                        ),
                    ),
                    patch.object(
                        runai_streamer,
                        "runai_safetensors_weights_iterator",
                        side_effect=fake_iter,
                    ),
                ):
                    list(
                        runai_streamer.stream_runai_weights_for_model(
                            model_path,
                            files,
                            index_file="model.safetensors.index.json",
                            prefix="",
                            model=model,
                            is_distributed=True,
                            target_device="cuda:0",
                        )
                    )
                # The discovery collective runs on every rank, Engram or not.
                prime.assert_called_once()
                gpu_calls = [c for c in calls if c[1]]
                cpu_calls = [c for c in calls if not c[1]]
                self.assertEqual(len(gpu_calls), 1)
                requests[rank] = (gpu_calls[0], cpu_calls)

            gpu_requests = [
                (files, sorted(kw.get("exclude_tensor_names", [])))
                for (files, _, kw), _ in requests.values()
            ]
            self.assertEqual(len({repr(r) for r in gpu_requests}), 1)
            gpu_files, gpu_excluded = gpu_requests[0]
            # The engram-only shard is dropped; shared shards exclude every
            # rank's CPU tensors, not just this rank's.
            self.assertEqual(gpu_files, [files[0], files[2]])
            self.assertEqual(
                gpu_excluded,
                ["layers.1.engram.embed.scale", "layers.14.engram.embed.weight"],
            )

            for rank, names in rank_engram_names.items():
                cpu_calls = requests[rank][1]
                if not names:
                    self.assertEqual(cpu_calls, [])
                    continue
                self.assertEqual(len(cpu_calls), 1)
                self.assertEqual(set(cpu_calls[0][2]["tensor_dsts"]), set(names))

    def test_cpu_offload_split_needs_opt_in_and_direct_dst_support(self):
        with tempfile.TemporaryDirectory() as model_path:
            files = [os.path.join(model_path, "model-00001-of-00001.safetensors")]
            with open(
                os.path.join(model_path, "model.safetensors.index.json"), "w"
            ) as f:
                json.dump({"weight_map": {"cpu.weight": os.path.basename(files[0])}}, f)

            plain_cpu = torch.nn.Parameter(torch.zeros(4, 4), requires_grad=False)
            opted_in = torch.nn.Parameter(torch.zeros(4, 4), requires_grad=False)
            runai_streamer.attach_runai_cpu_direct_load(opted_in, (0, 4), opted_in.data)
            cases = (
                # A CPU parameter that did not opt in (e.g. --cpu-offload-gb).
                (plain_cpu, runai_streamer.RunaiStreamerCapabilities(True, True)),
                # An opted-in parameter on a streamer without model-streamer#420.
                (opted_in, runai_streamer.RunaiStreamerCapabilities(True, False)),
            )
            for param, caps in cases:
                calls = []

                def fake_iter(files, *args, calls=calls, **kwargs):
                    calls.append((list(files), args, kwargs))
                    yield from ()

                model = SimpleNamespace(
                    named_parameters=lambda param=param: [("cpu.weight", param)]
                )
                with (
                    patch.object(
                        runai_streamer,
                        "get_runai_streamer_capabilities",
                        return_value=caps,
                    ),
                    patch.object(
                        runai_streamer,
                        "runai_safetensors_weights_iterator",
                        side_effect=fake_iter,
                    ),
                ):
                    list(
                        runai_streamer.stream_runai_weights_for_model(
                            model_path,
                            files,
                            index_file="model.safetensors.index.json",
                            prefix="",
                            model=model,
                            is_distributed=True,
                            target_device="cuda:0",
                        )
                    )
                # The unchanged single-pass load.
                self.assertEqual(
                    calls,
                    [(files, (True, "cuda:0"), {"load_group": _DEFAULT_LOAD_GROUP})],
                )

    def test_engram_load_rows_in_place_fast_path(self):
        from sglang.srt.layers.engram import EngramEmbedding

        embed = object.__new__(EngramEmbedding)
        torch.nn.Module.__init__(embed)
        embed.row_start = 2
        embed.rows = 3
        embed.host_table = SimpleNamespace(dirty=False, replication="per_node")
        shared = torch.zeros((6, 8), dtype=torch.uint8)
        embed.weight = torch.nn.Parameter(shared, requires_grad=False)
        embed.scale = torch.nn.Parameter(
            torch.zeros((6, 1), dtype=torch.uint8), requires_grad=False
        )

        dst = shared[2:5]
        dst.fill_(7)
        embed._load_rows(embed.weight, dst)

        self.assertTrue(embed.host_table.dirty)
        self.assertTrue(torch.all(shared[2:5] == 7))
        self.assertEqual(shared[:2].sum().item(), 0)
        self.assertEqual(shared[5:].sum().item(), 0)

    def test_direct_dst_tensors_are_not_marked_as_reused_runai_buffers(self):
        dst = torch.zeros((2, 4), dtype=torch.float32)

        class FakeStreamer:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def stream_files(self, files, **kwargs):
                self.files_to_tensors_metadata = {0: [object()]}
                self.kwargs = kwargs

            def get_tensors(self):
                dst.fill_(3.0)
                yield "engram.weight", dst

        with patch.dict(
            sys.modules,
            {"runai_model_streamer": SimpleNamespace(SafetensorsStreamer=FakeStreamer)},
        ):
            weights = list(
                weight_utils.runai_safetensors_weights_iterator(
                    ["model.safetensors"],
                    is_distributed=False,
                    device="cpu",
                    tensor_names=["engram.weight"],
                    tensor_slices={"engram.weight": (0, 2)},
                    tensor_dsts={"engram.weight": dst},
                )
            )

        self.assertEqual(len(weights), 1)
        self.assertIs(weights[0][1], dst)
        self.assertFalse(getattr(dst, weight_utils.RUNAI_STREAMER_TENSOR_ATTR, False))

    def test_nextn_filter_checkpoint_weight_names_and_indexed_shard_filtering(self):
        from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN

        draft_model = object.__new__(DeepseekV4ForCausalLMNextN)
        torch.nn.Module.__init__(draft_model)
        draft_model.config = SimpleNamespace(
            num_hidden_layers=60,
            num_nextn_predict_layers=1,
        )

        ckpt_names = [
            "embed.tok_emb.weight",
            "layers.0.engram.weight",
            "layers.0.engram.scale",
            "layers.59.ffn.experts.0.w1.weight",
            "norm.weight",
            "head.weight",
            "mtp.0.e_proj.weight",
            "mtp.0.e_proj.scale",
            "mtp.0.h_proj.weight",
            "mtp.0.enorm.weight",
            "mtp.0.hnorm.weight",
            "mtp.0.norm.weight",
            "mtp.0.hc_head_fn",
            "mtp.0.attn.wo_a.weight",
            "mtp.0.attn.wo_a.scale",
            "mtp.0.ffn.experts.0.w1.weight",
            "mtp.0.head.weight",
            "mtp.0.emb.tok_emb.weight",
            "model.layers.60.self_attn.rotary_emb.inv_freq",
        ]
        self.assertEqual(
            draft_model.filter_checkpoint_weight_names(ckpt_names),
            {
                "mtp.0.e_proj.weight",
                "mtp.0.e_proj.scale",
                "mtp.0.h_proj.weight",
                "mtp.0.enorm.weight",
                "mtp.0.hnorm.weight",
                "mtp.0.norm.weight",
                "mtp.0.hc_head_fn",
                "mtp.0.attn.wo_a.weight",
                "mtp.0.attn.wo_a.scale",
                "mtp.0.ffn.experts.0.w1.weight",
            },
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            shard_main = os.path.join(tmpdir, "model-00001-of-00003.safetensors")
            shard_engram = os.path.join(tmpdir, "model-00002-of-00003.safetensors")
            shard_mtp = os.path.join(tmpdir, "model-00003-of-00003.safetensors")
            for p in (shard_main, shard_engram, shard_mtp):
                open(p, "wb").close()
            with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w") as f:
                json.dump(
                    {
                        "weight_map": {
                            "layers.59.ffn.experts.0.w1.weight": os.path.basename(
                                shard_main
                            ),
                            "layers.0.engram.weight": os.path.basename(shard_engram),
                            # Mix an Engram tensor into the MTP shard to verify tensor_names excludes it.
                            "layers.1.engram.weight": os.path.basename(shard_mtp),
                            "mtp.0.e_proj.weight": os.path.basename(shard_mtp),
                            "mtp.0.norm.weight": os.path.basename(shard_mtp),
                        }
                    },
                    f,
                )

            config = SimpleNamespace(
                model_path=tmpdir,
                revision=None,
                hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLMNextN"]),
            )
            calls = []

            def fake_iter(
                files, is_distributed, device, load_group=_DEFAULT_LOAD_GROUP, **kwargs
            ):
                calls.append((list(files), is_distributed, device, kwargs))
                for name in kwargs.get("tensor_names", []):
                    yield name, torch.ones(2, 2)

            yielded = self._run_with_mocked_streamer(
                self._make_distributed_loader(),
                config,
                draft_model,
                files=[shard_main, shard_engram, shard_mtp],
                caps=runai_streamer.RunaiStreamerCapabilities(tensor_names=True),
                fake_iter=fake_iter,
            )

            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], [shard_mtp])
            self.assertTrue(calls[0][1])
            self.assertEqual(calls[0][2], "cuda:0")
            self.assertEqual(
                set(calls[0][3]["tensor_names"]),
                {"mtp.0.e_proj.weight", "mtp.0.norm.weight"},
            )
            self.assertEqual(
                {n for n, _ in yielded}, {"mtp.0.e_proj.weight", "mtp.0.norm.weight"}
            )

    def test_cpu_direct_dst_runs_concurrently_with_gpu_pass_and_propagates_errors(self):
        with tempfile.TemporaryDirectory() as model_path:
            gpu_shard = os.path.join(model_path, "model-00001-of-00002.safetensors")
            cpu_shard = os.path.join(model_path, "model-00002-of-00002.safetensors")
            save_file({"layers.0.attn.weight": torch.ones(2, 2)}, gpu_shard)
            save_file({"layers.1.engram.embed.weight": torch.ones(4, 2)}, cpu_shard)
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
            runai_streamer.attach_runai_cpu_direct_load(p_w, (0, 2), dst_w)

            model = SimpleNamespace(
                allow_patterns_overrides=None,
                safetensors_index_file="model.safetensors.index.json",
                named_parameters=lambda: [("model.layers.1.engram.embed.weight", p_w)],
                remap_weight_name_to_dpsk_hf_format=lambda name: (
                    "model." + name if name.startswith("layers.") else name
                ),
            )
            config = SimpleNamespace(
                model_path=model_path,
                revision=None,
                hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]),
            )
            full_caps = runai_streamer.RunaiStreamerCapabilities(True, True)
            loader = self._make_distributed_loader()

            # Barrier(2) proves both passes execute concurrently; serial execution times out.
            barrier = threading.Barrier(2, timeout=5.0)
            thread_ids = {}
            events = []

            def concurrent_iter(
                files, is_distributed, device, load_group=_DEFAULT_LOAD_GROUP, **kwargs
            ):
                kind = "gpu" if is_distributed else "cpu"
                thread_ids[kind] = threading.get_ident()
                try:
                    barrier.wait()
                    if kwargs.get("tensor_dsts"):
                        for k, dst in kwargs["tensor_dsts"].items():
                            dst.fill_(5.0)
                            yield k, dst
                    else:
                        yield "layers.0.attn.weight", torch.ones(2, 2)
                finally:
                    events.append(f"{kind}_drained")
                    kwargs["before_close"]()
                    events.append(f"{kind}_closed")

            yielded = self._run_with_mocked_streamer(
                loader,
                config,
                model,
                files=[gpu_shard, cpu_shard],
                caps=full_caps,
                fake_iter=concurrent_iter,
            )

            self.assertNotEqual(thread_ids["gpu"], thread_ids["cpu"])
            self.assertEqual(
                [n for n, _ in yielded],
                ["layers.0.attn.weight", "layers.1.engram.embed.weight"],
            )
            self.assertTrue(torch.all(dst_w == 5.0))
            # Neither streamer closes while the other still reads.
            self.assertLess(events.index("gpu_drained"), events.index("cpu_closed"))
            self.assertLess(events.index("cpu_drained"), events.index("gpu_closed"))
            self.assertEqual(events[-1], "gpu_closed")

            # A failing GPU pass must not deadlock against the waiting CPU thread.
            def failing_gpu_iter(
                files, is_distributed, device, load_group=_DEFAULT_LOAD_GROUP, **kwargs
            ):
                try:
                    if is_distributed:
                        raise RuntimeError("boom-gpu-stream")
                    yield from kwargs["tensor_dsts"].items()
                finally:
                    kwargs["before_close"]()

            with self.assertRaisesRegex(RuntimeError, "boom-gpu-stream"):
                self._run_with_mocked_streamer(
                    loader,
                    config,
                    model,
                    files=[gpu_shard, cpu_shard],
                    caps=full_caps,
                    fake_iter=failing_gpu_iter,
                )
            self.assertFalse(
                any(t.name == "runai-cpu-direct-stream" for t in threading.enumerate())
            )

            # Background CPU thread failure propagates cleanly after GPU pass finishes.
            def failing_cpu_iter(
                files, is_distributed, device, load_group=_DEFAULT_LOAD_GROUP, **kwargs
            ):
                if kwargs.get("tensor_dsts"):
                    raise RuntimeError("boom-cpu-stream")
                yield "layers.0.attn.weight", torch.ones(2, 2)

            with self.assertRaisesRegex(RuntimeError, "boom-cpu-stream"):
                self._run_with_mocked_streamer(
                    loader,
                    config,
                    model,
                    files=[gpu_shard, cpu_shard],
                    caps=full_caps,
                    fake_iter=failing_cpu_iter,
                )

    def test_dspark_draft_model_filters_only_mtp_shards_and_tensors(self):
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

        draft_model = object.__new__(DeepseekV4ForCausalLMDSpark)
        torch.nn.Module.__init__(draft_model)
        draft_model.confidence_head = None
        draft_model.uses_own_vocab_modules = False
        draft_model.num_stages = 1

        ckpt_names = [
            "embed.tok_emb.weight",
            "layers.1.engram.embed.weight",
            "layers.14.engram.embed.weight",
            "layers.59.ffn.experts.0.w1.weight",
            "norm.weight",
            "head.weight",
            "mtp.0.attn.wo_a.weight",
            "mtp.0.attn.wo_a.scale",
            "mtp.0.ffn.experts.0.w1.weight",
            "mtp.0.markov_head.embed.weight",
            "mtp.0.confidence_head.weight",
            "mtp.0.attn.gate.bias_vl",
            "mtp.0.attn.rotary_emb.inv_freq",
        ]
        self.assertEqual(
            draft_model.filter_checkpoint_weight_names(ckpt_names),
            {
                "mtp.0.attn.wo_a.weight",
                "mtp.0.attn.wo_a.scale",
                "mtp.0.ffn.experts.0.w1.weight",
                "mtp.0.markov_head.embed.weight",
            },
        )

        # When confidence_head is enabled, its weights are included.
        draft_model.confidence_head = object()
        self.assertIn(
            "mtp.0.confidence_head.weight",
            draft_model.filter_checkpoint_weight_names(ckpt_names),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            shard_main = os.path.join(tmpdir, "model-00001-of-00003.safetensors")
            shard_engram = os.path.join(tmpdir, "model-00002-of-00003.safetensors")
            shard_mtp = os.path.join(tmpdir, "model-00003-of-00003.safetensors")
            for p in (shard_main, shard_engram, shard_mtp):
                open(p, "wb").close()
            with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w") as f:
                json.dump(
                    {
                        "weight_map": {
                            "layers.59.ffn.experts.0.w1.weight": os.path.basename(
                                shard_main
                            ),
                            "layers.1.engram.embed.weight": os.path.basename(
                                shard_engram
                            ),
                            "layers.14.engram.embed.weight": os.path.basename(
                                shard_mtp
                            ),
                            "mtp.0.attn.wo_a.weight": os.path.basename(shard_mtp),
                            "mtp.0.ffn.experts.0.w1.weight": os.path.basename(
                                shard_mtp
                            ),
                        }
                    },
                    f,
                )

            config = SimpleNamespace(
                model_path=tmpdir,
                revision=None,
                hf_config=SimpleNamespace(
                    architectures=["DeepseekV4ForCausalLMDSpark"]
                ),
            )
            calls = []

            def fake_iter(
                files, is_distributed, device, load_group=_DEFAULT_LOAD_GROUP, **kwargs
            ):
                calls.append((list(files), is_distributed, device, kwargs))
                for n in kwargs.get("tensor_names", []):
                    yield n, torch.ones(2, 2)

            yielded = self._run_with_mocked_streamer(
                self._make_distributed_loader(),
                config,
                draft_model,
                files=[shard_main, shard_engram, shard_mtp],
                caps=runai_streamer.RunaiStreamerCapabilities(tensor_names=True),
                fake_iter=fake_iter,
            )

            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], [shard_mtp])
            self.assertTrue(calls[0][1])
            self.assertEqual(calls[0][2], "cuda:0")
            self.assertEqual(
                set(calls[0][3]["tensor_names"]),
                {"mtp.0.attn.wo_a.weight", "mtp.0.ffn.experts.0.w1.weight"},
            )
            self.assertEqual(
                {n for n, _ in yielded},
                {"mtp.0.attn.wo_a.weight", "mtp.0.ffn.experts.0.w1.weight"},
            )


if __name__ == "__main__":
    unittest.main()
