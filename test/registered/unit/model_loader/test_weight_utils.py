"""Unit tests for weight loading, shard indexes, and GGUF tensor decoding."""

import inspect
import io
import json
import os
import pickle
import tarfile
import tempfile
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import safetensors.torch
import torch
import torch.utils._pytree as pytree
from huggingface_hub.errors import GatedRepoError
from torch.utils._python_dispatch import TorchDispatchMode

import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.model_loader.weight_utils import (
    _load_pt_file,
    download_safetensors_index_file_from_hf,
    filter_duplicate_safetensors_files,
    gguf_quant_weights_iterator,
    initialize_dummy_weights,
    select_indexed_safetensors_shards,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

INDEX_NAME = "model.safetensors.index.json"


def _write_index(folder, weight_map):
    with open(os.path.join(folder, INDEX_NAME), "w") as f:
        json.dump({"weight_map": weight_map}, f)


def _touch(folder, name):
    path = os.path.join(folder, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()
    return path


class TestFilterSafetensorsFilesByWeightName(CustomTestCase):
    def test_keeps_mixed_shards_and_preserves_order_and_values(self):
        with tempfile.TemporaryDirectory() as folder:
            files = []
            contents = [
                {"main.weight": torch.tensor([1.0])},
                {"draft.weight": torch.tensor([2.0])},
                {
                    "main.bias": torch.tensor([3.0]),
                    "draft.bias": torch.tensor([4.0]),
                },
            ]
            for i, tensors in enumerate(contents):
                path = os.path.join(folder, f"part-{i}.safetensors")
                safetensors.torch.save_file(tensors, path)
                files.append(path)

            for role, expected_files in (
                ("main", [files[0], files[2]]),
                ("draft", [files[1], files[2]]),
            ):
                with self.subTest(role=role):
                    selected = weight_utils.filter_safetensors_files_by_weight_name(
                        files, lambda name: not name.startswith(role + ".")
                    )
                    self.assertEqual(selected, expected_files)
                    loaded = {
                        name: tensor
                        for path in selected
                        for name, tensor in safetensors.torch.load_file(path).items()
                        if name.startswith(role + ".")
                    }
                    expected = {
                        name: tensor
                        for tensors in contents
                        for name, tensor in tensors.items()
                        if name.startswith(role + ".")
                    }
                    self.assertEqual(loaded.keys(), expected.keys())
                    for name in loaded:
                        torch.testing.assert_close(loaded[name], expected[name])

    def test_empty_selection_keeps_files_for_model_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.safetensors")
            safetensors.torch.save_file({"weight": torch.ones(1)}, path)
            files = [path]
            self.assertEqual(
                weight_utils.filter_safetensors_files_by_weight_name(
                    files, lambda _: True
                ),
                files,
            )


class TestFilterDuplicateSafetensorsFiles(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_single_layer_nextn_checkpoint_prefix(self):
        from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
        from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLMNextN
        from sglang.srt.models.glm4_moe_lite_nextn import Glm4MoeLiteForCausalLMNextN
        from sglang.srt.models.glm4_moe_nextn import Glm4MoeForCausalLMNextN
        from sglang.srt.models.nextn_utils import get_nextn_weight_prefix

        for cls in (
            DeepseekV3ForCausalLMNextN,
            GlmMoeDsaForCausalLMNextN,
            Glm4MoeForCausalLMNextN,
            Glm4MoeLiteForCausalLMNextN,
        ):
            with self.subTest(model=cls.__name__):
                self.assertIs(
                    cls.__dict__["required_weight_prefix"].fget, get_nextn_weight_prefix
                )

        class Draft:
            required_weight_prefix = property(get_nextn_weight_prefix)

            def __init__(self, layers):
                self.config = SimpleNamespace(
                    num_hidden_layers=layers, num_nextn_predict_layers=1
                )

        class UnadaptedDraft(Draft):
            pass

        for layers, prefix in (
            (1, "model.layers.0."),
            (61, "model.layers.61."),
            (78, "model.layers.78."),
        ):
            with self.subTest(layers=layers):
                self.assertEqual(Draft(layers).required_weight_prefix, prefix)
                self.assertIsNone(UnadaptedDraft(layers).required_weight_prefix)

    def test_other_nextn_models_do_not_opt_in_to_one_prefix(self):
        from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN
        from sglang.srt.models.glm5_next_nextn import (
            Glm5NextForConditionalGenerationNextN,
        )
        from sglang.srt.models.glm_ocr_nextn import GlmOcrForConditionalGenerationNextN

        for cls in (
            DeepseekV4ForCausalLMNextN,
            Glm5NextForConditionalGenerationNextN,
            GlmOcrForConditionalGenerationNextN,
        ):
            with self.subTest(model=cls.__name__):
                self.assertIsNone(
                    inspect.getattr_static(cls, "required_weight_prefix", None)
                )
        self.assertIsNone(
            Glm5NextForConditionalGenerationNextN.__dict__["required_weight_prefix"]
        )

    def test_dspark_checkpoint_prefix_includes_all_stages(self):
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

        _write_index(
            self.folder,
            {
                "embed.weight": "target.safetensors",
                "head.weight": "target.safetensors",
                "mtp.0.embed.weight": "stage0.safetensors",
                "mtp.1.attn.wo_a.scale": "stage1.safetensors",
                "mtp.2.markov_head.head.weight": "stage2.safetensors",
            },
        )
        stage0, stage1, stage2, target = [
            _touch(self.folder, f"{name}.safetensors")
            for name in ("stage0", "stage1", "stage2", "target")
        ]
        self.assertEqual(
            select_indexed_safetensors_shards(
                [stage2, target, stage0, stage1],
                self.folder,
                DeepseekV4ForCausalLMDSpark.required_weight_prefix,
                index_file=INDEX_NAME,
            ),
            [stage2, stage0, stage1],
        )

    def test_indexed_shard_selection_preserves_order(self):
        _write_index(
            self.folder,
            {
                "model.layers.7.a": "a.safetensors",
                "model.layers.70.a": "b.safetensors",
                "model.layers.7.b": "c.safetensors",
            },
        )
        a, b, c = [
            _touch(self.folder, f"{name}.safetensors") for name in ("a", "b", "c")
        ]
        self.assertEqual(
            select_indexed_safetensors_shards(
                [c, b, a], self.folder, "model.layers.7.", index_file=INDEX_NAME
            ),
            [c, a],
        )
        self.assertEqual(
            select_indexed_safetensors_shards(
                [a, b], self.folder, "model.layers.7.", index_file=INDEX_NAME
            ),
            [a, b],
        )
        self.assertEqual(
            select_indexed_safetensors_shards(
                [a, b, c], self.folder, "model.layers.8.", index_file=INDEX_NAME
            ),
            [a, b, c],
        )

    def test_indexed_shard_selection_without_index(self):
        shards = [_touch(self.folder, "a.safetensors")]
        self.assertEqual(
            select_indexed_safetensors_shards(
                shards, self.folder, "model.layers.7.", index_file=INDEX_NAME
            ),
            shards,
        )

    def test_indexed_shard_selection_with_unindexed_shard(self):
        _write_index(self.folder, {"model.layers.7.a": "a.safetensors"})
        shards = [
            _touch(self.folder, name) for name in ("a.safetensors", "mtp.safetensors")
        ]
        self.assertEqual(
            select_indexed_safetensors_shards(
                shards, self.folder, "model.layers.7.", index_file=INDEX_NAME
            ),
            shards,
        )

    def _write_two_shard_index(self):
        _write_index(
            self.folder,
            {
                "w1": "model-00001-of-00002.safetensors",
                "w2": "model-00002-of-00002.safetensors",
            },
        )

    def _filter_transformer(self, files, folder):
        return filter_duplicate_safetensors_files(
            hf_weights_files=files,
            hf_folder=folder,
            index_file=os.path.join(self.folder, INDEX_NAME),
            allow_patterns=["transformer/*.safetensors"],
        )

    def test_missing_shard_raises(self):
        # Index lists two shards, only one on disk (interrupted download).
        self._write_two_shard_index()
        present = _touch(self.folder, "model-00001-of-00002.safetensors")

        with self.assertRaises(RuntimeError) as cm:
            filter_duplicate_safetensors_files(
                hf_weights_files=[present],
                hf_folder=self.folder,
                index_file=INDEX_NAME,
            )
        self.assertIn("model-00002-of-00002.safetensors", str(cm.exception))

    def test_complete_checkpoint_filters_non_indexed(self):
        # All indexed shards present; a non-indexed duplicate is still filtered out.
        self._write_two_shard_index()
        shard1 = _touch(self.folder, "model-00001-of-00002.safetensors")
        shard2 = _touch(self.folder, "model-00002-of-00002.safetensors")
        extra = _touch(self.folder, "consolidated.safetensors")

        result = filter_duplicate_safetensors_files(
            hf_weights_files=[shard1, shard2, extra],
            hf_folder=self.folder,
            index_file=INDEX_NAME,
        )
        self.assertEqual(sorted(result), sorted([shard1, shard2]))

    def test_missing_shard_outside_allow_patterns_is_ignored(self):
        # Cosmos3-style checkpoints use one root index for multiple subfolder
        # weight sources. Loading the transformer source should not require the
        # vision encoder shard to already be present; the secondary source
        # downloads and loads it separately.
        _write_index(
            self.folder,
            {
                "llm": "transformer/diffusion_pytorch_model.safetensors",
                "vit": "vision_encoder/model.safetensors",
            },
        )
        shard = "transformer/diffusion_pytorch_model.safetensors"
        _touch(self.folder, shard)

        for folder in (self.folder, "s3://bucket/model"):
            with self.subTest(folder=folder):
                transformer = os.path.join(folder, shard)
                result = self._filter_transformer([transformer], folder)
                self.assertEqual(result, [transformer])

    def test_missing_shard_inside_allow_patterns_raises(self):
        _write_index(
            self.folder,
            {
                "llm1": "transformer/model-00001-of-00002.safetensors",
                "llm2": "transformer/model-00002-of-00002.safetensors",
                "vit": "vision_encoder/model.safetensors",
            },
        )
        shard = "transformer/model-00001-of-00002.safetensors"
        _touch(self.folder, shard)

        for folder in (self.folder, "s3://bucket/model"):
            with (
                self.subTest(folder=folder),
                self.assertRaisesRegex(
                    RuntimeError, r"model-00002-of-00002\.safetensors"
                ),
            ):
                self._filter_transformer([os.path.join(folder, shard)], folder)

    def test_local_index_raises_when_existing_shard_missing_from_listing(self):
        """Fail fast when os.path.isfile() sees an indexed shard omitted by readdir."""
        _write_index(
            self.folder,
            {"w1": "first.safetensors", "w2": "second.safetensors"},
        )
        first = _touch(self.folder, "first.safetensors")
        _touch(self.folder, "second.safetensors")

        with self.assertRaisesRegex(
            RuntimeError, r"directory listing.*second\.safetensors"
        ):
            filter_duplicate_safetensors_files([first], self.folder, INDEX_NAME)

    def test_local_index_normalizes_paths_for_listing_check(self):
        """Relative index entries and trailing slashes must not trigger false positives."""
        _write_index(
            self.folder,
            {"w1": "./first.safetensors", "w2": "second.safetensors"},
        )
        first = _touch(self.folder, "first.safetensors")
        second = _touch(self.folder, "second.safetensors")

        result = filter_duplicate_safetensors_files(
            [first, second], self.folder + os.sep, INDEX_NAME
        )

        self.assertEqual(sorted(result), sorted([first, second]))

    def test_local_index_raises_on_dangling_symlink_in_listing(self):
        """A dangling shard symlink appears in glob.glob but fails os.path.isfile()."""
        import glob

        _write_index(
            self.folder,
            {"w1": "first.safetensors", "w2": "broken.safetensors"},
        )
        _touch(self.folder, "first.safetensors")
        broken = os.path.join(self.folder, "broken.safetensors")
        os.symlink(os.path.join(self.folder, "missing_blob.safetensors"), broken)

        listed = glob.glob(os.path.join(self.folder, "*.safetensors"))
        self.assertIn(broken, listed)

        with self.assertRaisesRegex(RuntimeError, r"missing from.*broken\.safetensors"):
            filter_duplicate_safetensors_files(listed, self.folder, INDEX_NAME)


class TestDownloadSafetensorsIndexFile(CustomTestCase):
    def test_gated_repo_without_token_is_skipped(self):
        response = httpx.Response(
            401, request=httpx.Request("GET", "https://huggingface.co/x")
        )
        err = GatedRepoError("401 Client Error", response=response)
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.object(weight_utils, "hf_hub_download", side_effect=err),
        ):
            download_safetensors_index_file_from_hf(
                "meta-llama/Llama-3.2-1B", INDEX_NAME, cache_dir
            )

    def test_other_hub_errors_still_raise(self):
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.object(
                weight_utils, "hf_hub_download", side_effect=RuntimeError("boom")
            ),
        ):
            with self.assertRaises(RuntimeError):
                download_safetensors_index_file_from_hf(
                    "meta-llama/Llama-3.2-1B", INDEX_NAME, cache_dir
                )


class _OpenOnUnpickle:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _write_legacy_tar_checkpoint(path, payload):
    members = {
        "storages": pickle.dumps(0) + pickle.dumps([]),
        "tensors": pickle.dumps(0),
        "pickle": pickle.dumps(payload),
    }
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


class TestLoadPtFile(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_legacy_tar_pickle_payload_is_not_executed(self):
        marker = os.path.join(self.folder, "pwned")
        path = os.path.join(self.folder, "pytorch_model.bin")
        _write_legacy_tar_checkpoint(path, _OpenOnUnpickle(marker))
        with self.assertRaises(RuntimeError):
            _load_pt_file(path)
        self.assertFalse(os.path.exists(marker))


class TestGGUFTensors(CustomTestCase):
    def test_unquantized_gguf_tensors_preserve_values_and_logical_shape(self):
        import gguf

        for dtype, quant_type in (
            (torch.bfloat16, gguf.GGMLQuantizationType.BF16),
            (torch.float16, gguf.GGMLQuantizationType.F16),
            (torch.float32, gguf.GGMLQuantizationType.F32),
        ):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as directory:
                expected = torch.tensor([[1.5, -2.0], [0.25, 4.0]], dtype=dtype)
                data = (
                    expected.view(torch.uint8).numpy()
                    if dtype == torch.bfloat16
                    else expected.numpy()
                )
                path = os.path.join(directory, "weights.gguf")
                writer = gguf.GGUFWriter(path, "llama")
                writer.add_tensor("blk.0.ffn_down.weight", data, raw_dtype=quant_type)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
                weights = dict(
                    gguf_quant_weights_iterator(
                        path, {"blk.0.ffn_down.weight": "model.proj.weight"}
                    )
                )
                name = (
                    "model.proj.weight"
                    if dtype == torch.float32
                    else "model.proj.qweight"
                )
                torch.testing.assert_close(weights[name], expected, rtol=0, atol=0)

                from sglang.srt.layers.quantization.gguf import (
                    apply_gguf_embedding,
                    fused_mul_mat_gguf,
                )

                inputs = torch.tensor([[2.0, -1.0]], dtype=dtype)
                output = fused_mul_mat_gguf(inputs, weights[name], quant_type)
                torch.testing.assert_close(
                    output, torch.tensor([[5.0, -3.5]], dtype=dtype), rtol=0, atol=0
                )
                token_ids = torch.tensor([1, 0, 1])
                embeddings = apply_gguf_embedding(
                    token_ids, weights[name], quant_type, hidden_size=2
                )
                torch.testing.assert_close(
                    embeddings, expected[token_ids], rtol=0, atol=0
                )


class _LiveBytes(TorchDispatchMode):
    """Peak bytes held by the tensors the dispatched ops allocate."""

    def __init__(self):
        super().__init__()
        self.live = self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        given = {
            t.untyped_storage().data_ptr()
            for t in pytree.tree_leaves((args, kwargs))
            if isinstance(t, torch.Tensor)
        }
        out = func(*args, **kwargs)
        for t in pytree.tree_leaves(out):
            if (
                isinstance(t, torch.Tensor)
                and t.untyped_storage().data_ptr() not in given
            ):
                nbytes = t.untyped_storage().nbytes()
                self.live += nbytes
                self.peak = max(self.peak, self.live)
                weakref.finalize(t, self._release, nbytes)
        return out

    def _release(self, nbytes):
        self.live -= nbytes


class TestInitializeDummyWeights(CustomTestCase):
    def test_fp8_fill_memory_does_not_scale_with_the_weight(self):
        """Bug regression: a dummy load held three times its largest FP8 weight in
        temporaries. Filling in chunks must give the values of a single fill."""
        shape, chunk_numel = (10, 33), 64
        expected = torch.empty(shape, dtype=torch.float16).uniform_(
            -1, 1, generator=torch.Generator().manual_seed(1234)
        )
        model = torch.nn.Module()
        model.register_buffer("weight", torch.zeros(shape, dtype=torch.float8_e4m3fn))

        with (
            patch.object(
                weight_utils, "_DUMMY_FP8_CHUNK_NUMEL", chunk_numel, create=True
            ),
            _LiveBytes() as memory,
        ):
            initialize_dummy_weights(model, low=-1, high=1, seed=1234)

        self.assertLessEqual(memory.peak, chunk_numel * torch.float16.itemsize)
        self.assertTrue(
            torch.equal(model.weight.float(), expected.to(model.weight.dtype).float())
        )


class TestProbeRoutedExpertWeightDtype(CustomTestCase):
    _EXPERT_KEY = "model.layers.0.mlp.experts.0.w1.weight"

    def test_runai_sharded_remote_header_probe(self):
        from sglang.srt.configs.deepseek_v4 import try_detect_fp4_experts

        with tempfile.TemporaryDirectory() as folder:
            _write_index(
                folder,
                {self._EXPERT_KEY: "model-00009-of-00048.safetensors"},
            )
            for dtype, expected in (("U8", True), ("F8_E4M3", False), ("BF16", False)):
                with self.subTest(dtype=dtype):
                    probed_uris = []

                    def _fake_read_header(uri: str, _dtype: str = dtype) -> dict:
                        probed_uris.append(uri)
                        return {
                            self._EXPERT_KEY: {"dtype": _dtype, "shape": [2048, 4096]}
                        }

                    with patch(
                        "sglang.srt.utils.runai_utils.read_safetensors_header",
                        side_effect=_fake_read_header,
                    ):
                        result = try_detect_fp4_experts(
                            folder,
                            weights_path="s3://my-bucket/deepseek-v4/",
                        )

                    self.assertIs(result, expected)
                    self.assertEqual(
                        probed_uris,
                        ["s3://my-bucket/deepseek-v4/model-00009-of-00048.safetensors"],
                    )

    def test_runai_unindexed_remote_header_probe(self):
        from sglang.srt.configs.deepseek_v4 import try_detect_fp4_experts

        shard1 = "gs://bucket/dsv4/model-00001-of-00002.safetensors"
        shard2 = "gs://bucket/dsv4/model-00002-of-00002.safetensors"
        headers = {
            shard1: {"model.embed_tokens.weight": {"dtype": "BF16", "shape": [8, 8]}},
            shard2: {self._EXPERT_KEY: {"dtype": "F8_E4M3", "shape": [2048, 4096]}},
        }
        probed_uris = []

        def _fake_read_header(uri: str) -> dict:
            probed_uris.append(uri)
            return headers[uri]

        with (
            tempfile.TemporaryDirectory() as folder,
            patch(
                "sglang.srt.utils.runai_utils.list_safetensors",
                return_value=[shard2, shard1],
            ),
            patch(
                "sglang.srt.utils.runai_utils.read_safetensors_header",
                side_effect=_fake_read_header,
            ),
        ):
            result = try_detect_fp4_experts(
                folder,
                weights_path="gs://bucket/dsv4",
            )

        self.assertIs(result, False)
        self.assertEqual(probed_uris, [shard1, shard2])

    def test_runai_read_safetensors_header_local_file(self):
        try:
            import runai_model_streamer  # noqa: F401
        except ImportError:
            self.skipTest("runai_model_streamer not installed")
        from sglang.srt.utils.runai_utils import read_safetensors_header

        with tempfile.TemporaryDirectory() as folder:
            shard = os.path.join(folder, "model.safetensors")
            safetensors.torch.save_file(
                {self._EXPERT_KEY: torch.empty((2, 4), dtype=torch.float8_e4m3fn)},
                shard,
            )
            header = read_safetensors_header(shard)
        self.assertEqual(header[self._EXPERT_KEY]["dtype"], "F8_E4M3")


if __name__ == "__main__":
    unittest.main()
