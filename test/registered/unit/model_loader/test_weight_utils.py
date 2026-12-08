"""Unit tests for srt/model_loader/weight_utils.py shard-index consistency."""

import io
import json
import os
import pickle
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from huggingface_hub.errors import GatedRepoError

import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.model_loader.weight_utils import (
    _load_pt_file,
    download_safetensors_index_file_from_hf,
    filter_duplicate_safetensors_files,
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

        for cls in (
            DeepseekV3ForCausalLMNextN,
            GlmMoeDsaForCausalLMNextN,
            Glm4MoeForCausalLMNextN,
            Glm4MoeLiteForCausalLMNextN,
        ):
            for layers, prefix in (
                (1, "model.layers.0."),
                (61, "model.layers.61."),
                (78, "model.layers.78."),
            ):
                with self.subTest(model=cls.__name__, layers=layers):
                    model = cls.__new__(cls)
                    model.config = SimpleNamespace(
                        num_hidden_layers=layers, num_nextn_predict_layers=1
                    )
                    self.assertEqual(model.required_weight_prefix, prefix)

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
                model = cls.__new__(cls)
                self.assertIsNone(getattr(model, "required_weight_prefix", None))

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

    def test_missing_shard_raises(self):
        # Index lists two shards, only one on disk (interrupted download).
        _write_index(
            self.folder,
            {
                "w1": "model-00001-of-00002.safetensors",
                "w2": "model-00002-of-00002.safetensors",
            },
        )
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
        _write_index(
            self.folder,
            {
                "w1": "model-00001-of-00002.safetensors",
                "w2": "model-00002-of-00002.safetensors",
            },
        )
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
                result = filter_duplicate_safetensors_files(
                    hf_weights_files=[transformer],
                    hf_folder=folder,
                    index_file=os.path.join(self.folder, INDEX_NAME),
                    allow_patterns=["transformer/*.safetensors"],
                )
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
                filter_duplicate_safetensors_files(
                    hf_weights_files=[os.path.join(folder, shard)],
                    hf_folder=folder,
                    index_file=os.path.join(self.folder, INDEX_NAME),
                    allow_patterns=["transformer/*.safetensors"],
                )

    def test_local_index_allows_subset_of_existing_shards(self):
        _write_index(
            self.folder,
            {"w1": "first.safetensors", "w2": "second.safetensors"},
        )
        first = _touch(self.folder, "first.safetensors")
        _touch(self.folder, "second.safetensors")

        result = filter_duplicate_safetensors_files([first], self.folder, INDEX_NAME)

        self.assertEqual(result, [first])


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


if __name__ == "__main__":
    unittest.main()
