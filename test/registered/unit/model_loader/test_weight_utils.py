"""Unit tests for srt/model_loader/weight_utils.py shard-index consistency."""

import fnmatch
import io
import json
import os
import pickle
import re
import sys
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import safetensors.torch
import torch
from huggingface_hub.errors import GatedRepoError

import sglang.srt.model_loader.weight_utils as weight_utils
from sglang.srt.layers.engram import ENGRAM_TABLE_TENSOR_PATTERN
from sglang.srt.model_loader.weight_utils import (
    _load_pt_file,
    download_safetensors_index_file_from_hf,
    filter_duplicate_safetensors_files,
    instanttensor_weights_iterator,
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


class _FakeInstantTensor:
    """instanttensor's module surface: safe_open yields the tensors its filter
    selects, whole names only, and records how it was opened."""

    Backend = SimpleNamespace(__members__={})
    BackendPolicy = SimpleNamespace(__members__={})

    def __init__(self):
        self.opens = []
        self.staged = []

    def safe_open(self, files, **kwargs):
        self.opens.append(kwargs)
        return _FakeInstantTensorFile(self, files, kwargs)


class _FakeInstantTensorFile:
    def __init__(self, module, files, kwargs):
        patterns = kwargs.get("tensor_filter")
        mode = kwargs.get("tensor_name_match_mode", "glob")
        tensors = {}
        for path in files:
            tensors.update(safetensors.torch.load_file(path))
        self._module = module
        self._tensors = {
            name: tensor
            for name, tensor in tensors.items()
            if patterns is None
            or any(
                re.fullmatch(
                    pattern if mode == "regex" else fnmatch.translate(pattern), name
                )
                for pattern in patterns
            )
        }

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def keys(self):
        return list(self._tensors)

    def tensors(self):
        for name, tensor in self._tensors.items():
            self._module.staged.append(name)
            yield name, tensor


class TestInstantTensorHostTensors(CustomTestCase):
    # Names as a DeepSeek-V4.1 checkpoint has them: two Engram tables with their
    # scales, and neighbours the table pattern must not take.
    SHARDS = {
        "model-00001-of-00002.safetensors": (
            "embed.weight",
            "layers.1.attn.wq_a.weight",
            "layers.1.engram.wkv.weight",
            "layers.1.engram.embed.scale",
            "layers.1.engram.embed.weight",
        ),
        "model-00002-of-00002.safetensors": (
            "layers.14.engram.k_weight",
            "layers.14.engram.embed.scale",
            "layers.14.engram.embed.weight",
        ),
    }
    TABLES = {
        "layers.1.engram.embed.scale",
        "layers.1.engram.embed.weight",
        "layers.14.engram.embed.scale",
        "layers.14.engram.embed.weight",
    }

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.files, self.values = [], {}
        for index, (shard, names) in enumerate(self.SHARDS.items()):
            tensors = {
                name: torch.full((2, 3), float(10 * index + position))
                for position, name in enumerate(names)
            }
            path = os.path.join(self._tmp.name, shard)
            safetensors.torch.save_file(tensors, path)
            self.files.append(path)
            self.values.update(tensors)
        self.instanttensor = _FakeInstantTensor()

    def _load(self, *, installed="0.2.3", **kwargs):
        platform = SimpleNamespace(
            device_type="cuda", get_device=lambda index: torch.device("cpu")
        )
        with (
            patch.dict(sys.modules, {"instanttensor": self.instanttensor}),
            patch.object(weight_utils, "current_platform", platform),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(
                weight_utils.importlib.metadata, "version", return_value=installed
            ),
        ):
            return list(instanttensor_weights_iterator(self.files, **kwargs))

    def test_host_tensors_are_read_from_the_mapped_files(self):
        """A host tensor is never staged on the device, and every tensor of the
        checkpoint still arrives exactly once."""
        loaded = self._load(host_tensor_pattern=ENGRAM_TABLE_TENSOR_PATTERN)

        self.assertEqual(
            sorted(self.instanttensor.staged), sorted(self.values.keys() - self.TABLES)
        )
        self.assertEqual(sorted(name for name, _ in loaded), sorted(self.values))
        for name, tensor in loaded:
            self.assertTrue(torch.equal(tensor, self.values[name]), name)

    def test_host_tensors_come_before_the_staged_ones(self):
        """A model copies host tensors in background threads and goes on; after
        the staged tensors, the two reads would not overlap."""
        names = [
            name
            for name, _ in self._load(host_tensor_pattern=ENGRAM_TABLE_TENSOR_PATTERN)
        ]
        self.assertEqual(set(names[: len(self.TABLES)]), self.TABLES)

    def test_explicit_tensor_filter_is_left_alone(self):
        """A caller's own tensor_filter stays the whole selection: nothing is
        added to it and nothing is read beside it."""
        loaded = self._load(
            extra_config={"tensor_filter": ["layers.1.*"]},
            host_tensor_pattern=ENGRAM_TABLE_TENSOR_PATTERN,
        )

        self.assertEqual(self.instanttensor.opens[0]["tensor_filter"], ["layers.1.*"])
        self.assertNotIn("tensor_name_match_mode", self.instanttensor.opens[0])
        self.assertEqual(
            sorted(name for name, _ in loaded),
            sorted(name for name in self.values if name.startswith("layers.1.")),
        )

    def test_host_tensors_need_collective_filtering(self):
        """InstantTensor before 0.2.3 cannot filter with a process group: refuse
        before anything is staged."""
        with self.assertRaisesRegex(ImportError, "instanttensor>=0.2.3"):
            self._load(installed="0.2.2", host_tensor_pattern="unused")
        self.assertEqual(self.instanttensor.opens, [])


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
