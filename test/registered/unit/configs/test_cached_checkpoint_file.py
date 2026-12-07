import json
import os
import unittest
from tempfile import TemporaryDirectory
from unittest import mock

from sglang.srt.configs import model_config
from sglang.srt.configs.model_config import (
    cached_checkpoint_file,
    load_joint_head_config,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestCachedCheckpointFile(CustomTestCase):
    """An object-storage checkpoint's metadata directory is `self.tmp`; the
    single-file pull is a mock that records what it was asked for."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bucket = {}
        self.pulled = []

        def pull(model_path, filename):
            self.pulled.append(filename)
            if filename not in self.bucket:
                return None
            path = os.path.join(self.tmp.name, filename)
            with open(path, "w") as f:
                f.write(self.bucket[filename])
            return path

        for patcher in (
            mock.patch.object(model_config, "pull_object_storage_file", pull),
            mock.patch.object(
                model_config.ObjectStorageModel,
                "get_path",
                lambda model_path: self.tmp.name,
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        load_joint_head_config.cache_clear()
        self.addCleanup(load_joint_head_config.cache_clear)

    def _metadata(self, name: str, content: str) -> None:
        with open(os.path.join(self.tmp.name, name), "w") as f:
            f.write(content)

    def test_local_directory_goes_to_cached_file(self):
        self._metadata("config.json", "{}")
        path = cached_checkpoint_file(self.tmp.name, "config.json")
        self.assertEqual(path, os.path.join(self.tmp.name, "config.json"))

    def test_object_storage_reads_metadata_from_the_local_directory(self):
        self._metadata("joint_head_config.json", "{}")
        path = cached_checkpoint_file("s3://bucket/model/", "joint_head_config.json")
        self.assertEqual(path, os.path.join(self.tmp.name, "joint_head_config.json"))
        self.assertEqual(self.pulled, [])

    def test_object_storage_missing_metadata_is_not_pulled(self):
        # The metadata download already fetched every non-weight file.
        path = cached_checkpoint_file(
            "s3://bucket/model/",
            "joint_head_config.json",
            _raise_exceptions_for_missing_entries=False,
        )
        self.assertIsNone(path)
        self.assertEqual(self.pulled, [])

    def test_object_storage_pulls_a_weight_file_on_first_use(self):
        self.bucket = {"joint_head.safetensors": "weights"}
        path = cached_checkpoint_file("gs://bucket/model/", "joint_head.safetensors")
        self.assertEqual(path, os.path.join(self.tmp.name, "joint_head.safetensors"))
        self.assertEqual(self.pulled, ["joint_head.safetensors"])

    def test_object_storage_missing_weight_file_raises_by_default(self):
        with self.assertRaises(OSError):
            cached_checkpoint_file("az://container/model/", "readout.safetensors")

    def test_object_storage_missing_weight_file_returns_none_when_asked(self):
        path = cached_checkpoint_file(
            "s3://bucket/model/",
            "head.pt",
            _raise_exceptions_for_missing_entries=False,
        )
        self.assertIsNone(path)
        self.assertEqual(self.pulled, ["head.pt"])

    def test_joint_head_config_of_an_object_storage_checkpoint_without_one(self):
        # cached_file rejected the s3:// path as a repo id, so every
        # Qwen3_5ForConditionalGeneration checkpoint in object storage failed.
        self.assertIsNone(load_joint_head_config("s3://bucket/plain/", None))

    def test_joint_head_config_of_an_object_storage_checkpoint_with_one(self):
        self._metadata("joint_head_config.json", json.dumps({"hidden_size": 8}))
        self.assertEqual(
            load_joint_head_config("s3://bucket/clef/", None), {"hidden_size": 8}
        )


if __name__ == "__main__":
    unittest.main()
