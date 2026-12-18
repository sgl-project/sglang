import fnmatch
import os
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from sglang.srt.utils.runai_utils import (
    ObjectStorageModel,
    is_runai_obj_uri,
    is_weight_file,
    pull_object_storage_file,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=6, suite="extra-test-cpu-intel")


class TestRunaiUtils(CustomTestCase):
    def test_is_runai_obj_uri_s3(self):
        self.assertTrue(is_runai_obj_uri("s3://bucket/model/"))
        self.assertTrue(is_runai_obj_uri("S3://Bucket/Model/"))

    def test_is_runai_obj_uri_gs(self):
        self.assertTrue(is_runai_obj_uri("gs://bucket/model/"))
        self.assertTrue(is_runai_obj_uri("GS://Bucket/Model/"))

    def test_is_runai_obj_uri_az(self):
        self.assertTrue(is_runai_obj_uri("az://container/model/"))
        self.assertTrue(is_runai_obj_uri("AZ://Container/Model/"))

    def test_is_runai_obj_uri_local_paths(self):
        self.assertFalse(is_runai_obj_uri("/path/to/model"))
        self.assertFalse(is_runai_obj_uri("./relative/path"))
        self.assertFalse(is_runai_obj_uri("meta-llama/Llama-3.2-1B"))

    def test_is_runai_obj_uri_other_schemes(self):
        self.assertFalse(is_runai_obj_uri("http://example.com/model"))
        self.assertFalse(is_runai_obj_uri("https://example.com/model"))
        self.assertFalse(is_runai_obj_uri("ftp://example.com/model"))

    def test_is_runai_obj_uri_pathlib(self):
        self.assertFalse(is_runai_obj_uri(Path("/local/model")))

    def test_get_path_deterministic(self):
        path1 = ObjectStorageModel.get_path("s3://bucket/model/")
        path2 = ObjectStorageModel.get_path("s3://bucket/model/")
        self.assertEqual(path1, path2)

    def test_get_path_different_uris(self):
        path1 = ObjectStorageModel.get_path("s3://bucket/model-a/")
        path2 = ObjectStorageModel.get_path("s3://bucket/model-b/")
        self.assertNotEqual(path1, path2)


class TestPullObjectStorageFile(CustomTestCase):
    """runai_model_streamer.pull_files is replaced by a fake that, like the real
    one, matches allow patterns against full object keys."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.keys = {}
        self.calls = []

        def pull_files(model_path, dst, allow_pattern=None, ignore_pattern=None):
            self.calls.append(allow_pattern)
            # As the real one does, a model path is a directory
            model_path = model_path.rstrip("/") + "/"
            prefix = model_path.split("://", 1)[1].partition("/")[2]
            for key, content in self.keys.items():
                if any(fnmatch.fnmatch(key, p) for p in allow_pattern):
                    with open(os.path.join(dst, key[len(prefix) :]), "w") as f:
                        f.write(content)

        streamer = types.ModuleType("runai_model_streamer")
        streamer.pull_files = pull_files
        for patcher in (
            mock.patch.dict(sys.modules, {"runai_model_streamer": streamer}),
            mock.patch.object(
                ObjectStorageModel, "get_path", lambda model_path: self.tmp.name
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_pulls_the_file_by_its_full_key(self):
        self.keys = {"models/qwen/head.pt": "weights", "models/qwen/sub/head.pt": "x"}
        path = pull_object_storage_file("s3://bucket/models/qwen/", "head.pt")
        self.assertEqual(path, os.path.join(self.tmp.name, "head.pt"))
        self.assertEqual(self.calls, [["models/qwen/head.pt"]])

    def test_model_path_without_a_trailing_slash(self):
        self.keys = {"models/qwen/head.pt": "weights"}
        path = pull_object_storage_file("gs://bucket/models/qwen", "head.pt")
        self.assertEqual(path, os.path.join(self.tmp.name, "head.pt"))

    def test_checkpoint_at_the_bucket_root(self):
        self.keys = {"readout.safetensors": "weights"}
        path = pull_object_storage_file("az://container/", "readout.safetensors")
        self.assertEqual(path, os.path.join(self.tmp.name, "readout.safetensors"))

    def test_glob_characters_in_the_prefix_match_literally(self):
        self.keys = {"run[1]/head.pt": "weights", "run1/head.pt": "other"}
        pull_object_storage_file("s3://bucket/run[1]/", "head.pt")
        with open(os.path.join(self.tmp.name, "head.pt")) as f:
            self.assertEqual(f.read(), "weights")

    def test_missing_file_returns_none(self):
        self.assertIsNone(pull_object_storage_file("s3://bucket/m/", "head.pt"))

    def test_present_file_is_not_pulled_again(self):
        with open(os.path.join(self.tmp.name, "head.pt"), "w") as f:
            f.write("weights")
        pull_object_storage_file("s3://bucket/m/", "head.pt")
        self.assertEqual(self.calls, [])

    def test_is_weight_file(self):
        self.assertTrue(is_weight_file("joint_head.safetensors"))
        self.assertTrue(is_weight_file("head.pt"))
        self.assertFalse(is_weight_file("joint_head_config.json"))


if __name__ == "__main__":
    unittest.main()
