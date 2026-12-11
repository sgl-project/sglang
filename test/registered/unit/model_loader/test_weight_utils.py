"""Unit tests for weight loading, shard indexes, and GGUF tensor decoding."""

import io
import json
import os
import pickle
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import httpx
import torch
from huggingface_hub.errors import GatedRepoError

import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.model_loader.weight_utils import (
    _load_pt_file,
    download_safetensors_index_file_from_hf,
    filter_duplicate_safetensors_files,
    gguf_quant_weights_iterator,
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


class TestMaybeRemapKvScaleName(CustomTestCase):
    def test_already_canonical_scale_name_is_preserved(self):
        from sglang.srt.model_loader.weight_utils import maybe_remap_kv_scale_name

        params_dict = {
            "model.layers.0.self_attn.attn.k_scale": torch.ones(1),
            "model.layers.0.self_attn.attn.v_scale": torch.ones(1),
        }
        self.assertEqual(
            maybe_remap_kv_scale_name(
                "model.layers.0.self_attn.attn.k_scale", params_dict
            ),
            "model.layers.0.self_attn.attn.k_scale",
        )
        self.assertEqual(
            maybe_remap_kv_scale_name(
                "model.layers.0.self_attn.attn.v_scale", params_dict
            ),
            "model.layers.0.self_attn.attn.v_scale",
        )

    def test_quark_prob_output_scale_and_missing_scale_handling(self):
        from sglang.srt.model_loader.weight_utils import maybe_remap_kv_scale_name

        params_dict = {
            "model.layers.0.self_attn.attn.k_scale": torch.ones(1),
            "model.layers.0.self_attn.attn.v_scale": torch.ones(1),
            "model.layers.0.self_attn.attn.prob_scale": torch.ones(1),
        }
        self.assertEqual(
            maybe_remap_kv_scale_name(
                "model.layers.0.self_attn.prob_output_scale", params_dict
            ),
            "model.layers.0.self_attn.attn.prob_scale",
        )
        self.assertIsNone(
            maybe_remap_kv_scale_name(
                "model.layers.0.self_attn.q_proj.output_scale", params_dict
            )
        )


class TestPadLoadedWeight(CustomTestCase):
    def test_pad_loaded_weight_preserves_device_and_exact_integer_split(self):
        from sglang.srt.model_loader.weight_utils import pad_loaded_weight

        # 1 / 49 * 49 in IEEE-754 float64 is 0.9999999999999999 (< 1).
        output_sizes = [2, 96]
        raw_weight = torch.arange(49 * 4, dtype=torch.bfloat16).reshape(49, 4)
        padded = pad_loaded_weight(raw_weight, output_dim=0, output_sizes=output_sizes)
        self.assertEqual(padded.shape, (98, 4))
        self.assertEqual(padded.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(padded[:1], raw_weight[:1]))
        self.assertTrue(
            torch.equal(padded[1:2], torch.zeros(1, 4, dtype=torch.bfloat16))
        )
        self.assertTrue(torch.equal(padded[2:50], raw_weight[1:]))
        self.assertTrue(
            torch.equal(padded[50:], torch.zeros(48, 4, dtype=torch.bfloat16))
        )

        meta_weight = torch.empty((6, 4), dtype=torch.float16, device="meta")
        meta_padded = pad_loaded_weight(
            meta_weight, output_dim=0, output_sizes=[4, 4, 4]
        )
        self.assertEqual(meta_padded.device.type, "meta")
        self.assertEqual(meta_padded.dtype, torch.float16)
        self.assertEqual(meta_padded.shape, (12, 4))


class TestFilterDuplicateSafetensorsFiles(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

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


if __name__ == "__main__":
    unittest.main()
