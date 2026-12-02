"""Unit tests for srt/model_loader/weight_utils.py shard-index consistency."""

import io
import json
import logging
import os
import pickle
import struct
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import httpx
from huggingface_hub.errors import GatedRepoError

import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.model_loader.weight_utils import (
    _load_pt_file,
    download_safetensors_index_file_from_hf,
    filter_duplicate_safetensors_files,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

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


class TestProbeRoutedExpertWeightDtype(CustomTestCase):
    _EXPERT_KEY = "model.layers.0.mlp.experts.0.w1.weight"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _write_safetensors_header(self, filename: str, dtype: str) -> str:
        header = json.dumps(
            {self._EXPERT_KEY: {"dtype": dtype, "shape": [2048, 4096]}}
        ).encode()
        shard = os.path.join(self.folder, filename)
        with open(shard, "wb") as f:
            f.write(struct.pack("<Q", len(header)))
            f.write(header)
        return shard

    def test_index_without_local_shard_returns_none_without_warning(self):
        from sglang.srt.configs.deepseek_v4 import try_detect_fp4_experts

        _write_index(
            self.folder,
            {self._EXPERT_KEY: "model-00009-of-00048.safetensors"},
        )
        with self.assertNoLogs("sglang.srt.configs.deepseek_v4", level=logging.WARNING):
            self.assertIsNone(try_detect_fp4_experts(self.folder))

    def test_runai_sharded_remote_header_probe(self):
        from sglang.srt.configs.deepseek_v4 import try_detect_fp4_experts

        _write_index(
            self.folder,
            {self._EXPERT_KEY: "model-00009-of-00048.safetensors"},
        )
        for dtype, expected in (("U8", True), ("F8_E4M3", False), ("BF16", False)):
            with self.subTest(dtype=dtype):
                probed_uris = []

                def _fake_read_header(uri: str, _dtype: str = dtype) -> dict:
                    probed_uris.append(uri)
                    return {self._EXPERT_KEY: {"dtype": _dtype, "shape": [2048, 4096]}}

                with patch(
                    "sglang.srt.utils.runai_utils.read_safetensors_header",
                    side_effect=_fake_read_header,
                ):
                    result = try_detect_fp4_experts(
                        self.folder,
                        weights_path="s3://my-bucket/deepseek-v4/",
                    )

                self.assertIs(result, expected)
                self.assertEqual(
                    probed_uris,
                    ["s3://my-bucket/deepseek-v4/model-00009-of-00048.safetensors"],
                )

    def test_runai_unindexed_remote_header_probe(self):
        from sglang.srt.configs.deepseek_v4 import try_detect_fp4_experts

        probed_uris = []

        def _fake_read_header(uri: str) -> dict:
            probed_uris.append(uri)
            return {self._EXPERT_KEY: {"dtype": "F8_E4M3", "shape": [2048, 4096]}}

        with (
            patch(
                "sglang.srt.utils.runai_utils.list_safetensors",
                return_value=[
                    "gs://bucket/dsv4/model-00002-of-00002.safetensors",
                    "gs://bucket/dsv4/model-00001-of-00002.safetensors",
                ],
            ),
            patch(
                "sglang.srt.utils.runai_utils.read_safetensors_header",
                side_effect=_fake_read_header,
            ),
        ):
            result = try_detect_fp4_experts(
                self.folder,
                weights_path="gs://bucket/dsv4",
            )

        self.assertIs(result, False)
        self.assertEqual(
            probed_uris,
            ["gs://bucket/dsv4/model-00001-of-00002.safetensors"],
        )

    def test_runai_read_safetensors_header_local_file(self):
        try:
            import runai_model_streamer  # noqa: F401
        except ImportError:
            self.skipTest("runai_model_streamer not installed")
        from sglang.srt.utils.runai_utils import read_safetensors_header

        shard = self._write_safetensors_header("model.safetensors", "F8_E4M3")
        header = read_safetensors_header(shard)
        self.assertEqual(header[self._EXPERT_KEY]["dtype"], "F8_E4M3")


if __name__ == "__main__":
    unittest.main()
