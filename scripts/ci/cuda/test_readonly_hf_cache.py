"""CPU-only read-only loader regressions; no SGLang import or model/GPU load.

Extract exact function ASTs to avoid importing CUDA/optional loader dependencies.
Mutation, Hub and locking calls are spies; filesystem paths are synthetic.
"""

import ast
import contextlib
import hashlib
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, mock_open

SOURCE = Path(__file__).resolve().parents[3] / "python/sglang/srt/model_loader"


def extract(filename, name, namespace):
    tree = ast.parse((SOURCE / filename).read_text())
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    isolated = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            function,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(isolated)
    exec(compile(isolated, str(SOURCE / filename), "exec"), namespace)
    return namespace[name]


class TestReadOnlyHFCache(unittest.TestCase):
    def namespace(self, enabled=True):
        ns = {
            "envs": SimpleNamespace(
                SGLANG_HF_CACHE_READ_ONLY=SimpleNamespace(get=lambda: enabled),
                SGLANG_IS_IN_CI=SimpleNamespace(get=lambda: True),
            ),
            "os": SimpleNamespace(
                path=SimpleNamespace(
                    abspath=os.path.abspath,
                    join=os.path.join,
                    dirname=os.path.dirname,
                    basename=os.path.basename,
                    isdir=lambda _: True,
                    islink=lambda _: False,
                    exists=lambda _: True,
                    realpath=lambda p: p,
                ),
                makedirs=Mock(),
                remove=Mock(),
            ),
            "glob_module": SimpleNamespace(glob=Mock(return_value=[])),
            "shutil": SimpleNamespace(rmtree=Mock()),
            "logger": Mock(),
            "log_info_on_rank0": Mock(),
            "json": json,
        }
        extract("ci_weight_validation.py", "_raise_if_read_only_cache", ns)
        return ns

    def assert_no_mutation(self, ns):
        ns["os"].makedirs.assert_not_called()
        ns["os"].remove.assert_not_called()
        ns["shutil"].rmtree.assert_not_called()

    def validator(self, ns, result=(True, None, [])):
        ns["_validate_sharded_model"] = Mock(return_value=result)
        extract("ci_weight_validation.py", "_cleanup_corrupted_model_cache", ns)
        extract("ci_weight_validation.py", "_cleanup_corrupted_files_selective", ns)
        return extract(
            "ci_weight_validation.py", "ci_validate_and_cleanup_local_snapshot", ns
        )

    def test_healthy_snapshot_still_performs_ci_validation(self):
        ns = self.namespace()
        fn = self.validator(ns)
        self.assertTrue(
            fn(
                "Qwen/Qwen3-8B",
                "/shared/repo/snapshots/hash",
                ["model-00001-of-00005.safetensors"],
            )
        )
        ns["_validate_sharded_model"].assert_called_once()
        self.assert_no_mutation(ns)

    def test_incomplete_blob_fails_before_whole_cache_removal(self):
        ns = self.namespace()
        ns["glob_module"].glob.return_value = ["/shared/repo/blobs/x.incomplete"]
        with self.assertRaisesRegex(RuntimeError, "Read-only HF cache"):
            self.validator(ns)(
                "Qwen/Qwen3-8B", "/shared/repo/snapshots/hash", ["shard"]
            )
        self.assert_no_mutation(ns)

    def test_corrupt_shard_fails_before_any_unlink(self):
        ns = self.namespace()
        with self.assertRaisesRegex(RuntimeError, "Read-only HF cache"):
            self.validator(ns, (False, "bad header", ["/shared/bad-shard"]))(
                "Qwen/Qwen3-8B", "/shared/repo/snapshots/hash", ["shard"]
            )
        self.assert_no_mutation(ns)

    def test_missing_shard_validation_remains_failure(self):
        ns = self.namespace()
        self.assertFalse(
            self.validator(ns, (False, "missing shard", []))(
                "Qwen/Qwen3-8B", "/shared/repo/snapshots/hash", ["shard"]
            )
        )
        self.assert_no_mutation(ns)

    def test_normal_writable_cache_still_repairs_incomplete_cache(self):
        ns = self.namespace(enabled=False)
        ns["glob_module"].glob.return_value = ["incomplete"]
        self.assertFalse(
            self.validator(ns)(
                "Qwen/Qwen3-8B", "/shared/repo/snapshots/hash", ["shard"]
            )
        )
        ns["shutil"].rmtree.assert_called_once_with("/shared/repo")

    def index_namespace(self, enabled=True, broken=False, contents="invalid JSON"):
        ns = self.namespace(enabled)
        ns["os"].listdir = lambda _: ["model.safetensors.index.json"]
        ns["os"].path.islink = lambda _: broken
        ns["os"].path.exists = lambda _: not broken
        ns["open"] = mock_open(read_data=contents)
        return ns

    def test_broken_index_fails_before_unlink(self):
        ns = self.index_namespace(broken=True)
        with self.assertRaisesRegex(RuntimeError, "broken index"):
            extract("ci_weight_validation.py", "_check_index_files_exist", ns)(
                "/shared/snapshot"
            )
        self.assert_no_mutation(ns)

    def test_malformed_and_empty_indexes_fail_closed(self):
        for contents in ("invalid JSON", "{}", '{"weight_map":{}}'):
            ns = self.index_namespace(contents=contents)
            with (
                self.subTest(contents=contents),
                self.assertRaisesRegex(RuntimeError, "index"),
            ):
                extract("ci_weight_validation.py", "_check_index_files_exist", ns)(
                    "/shared/snapshot"
                )
            self.assert_no_mutation(ns)

    def test_normal_cache_retains_broken_index_cleanup(self):
        ns = self.index_namespace(enabled=False, broken=True)
        valid, _ = extract("ci_weight_validation.py", "_check_index_files_exist", ns)(
            "/shared/snapshot"
        )
        self.assertFalse(valid)
        ns["os"].remove.assert_called_once()

    def test_cleanup_lock_and_retry_entry_points_refuse_before_side_effects(self):
        for name, args in (
            ("_get_lock_file_path", ("Qwen/Qwen3-8B", None)),
            ("_cleanup_incomplete_blobs", ("Qwen/Qwen3-8B", None)),
            (
                "ci_download_with_validation_and_retry",
                ("Qwen/Qwen3-8B", ["*.safetensors"], None, None, None),
            ),
        ):
            ns = self.namespace()
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(RuntimeError, "Read-only HF cache"),
            ):
                extract("ci_weight_validation.py", name, ns)(*args)
            self.assert_no_mutation(ns)

    def download_namespace(self, enabled=True, cached=None):
        ns = self.namespace(enabled)
        ns["os"].path.isdir = lambda _: False
        ns.update(
            {
                "get_lock": lambda *_: contextlib.nullcontext(),
                "_find_local_hf_snapshot_dir_unlocked": Mock(return_value=cached),
                "huggingface_hub": SimpleNamespace(
                    constants=SimpleNamespace(HF_HUB_OFFLINE=True)
                ),
                "ci_download_with_validation_and_retry": Mock(
                    return_value="retry-path"
                ),
                "snapshot_download": Mock(),
                "HfFileSystem": Mock(),
            }
        )
        return ns

    def test_offline_miss_fails_before_hub_or_retry_calls(self):
        ns = self.download_namespace()
        with self.assertRaisesRegex(RuntimeError, "no complete validated snapshot"):
            extract("weight_utils.py", "download_weights_from_hf", ns)(
                "Qwen/Qwen3-8B", None, ["*.safetensors"]
            )
        for name in (
            "ci_download_with_validation_and_retry",
            "snapshot_download",
            "HfFileSystem",
        ):
            ns[name].assert_not_called()
        self.assert_no_mutation(ns)

    def test_healthy_snapshot_return_preserves_model_and_revision_defaults(self):
        ns = self.download_namespace(cached="/shared/snapshot")
        self.assertEqual(
            extract("weight_utils.py", "download_weights_from_hf", ns)(
                "Qwen/Qwen3-8B", None, ["*.safetensors"]
            ),
            "/shared/snapshot",
        )
        ns["_find_local_hf_snapshot_dir_unlocked"].assert_called_once_with(
            "Qwen/Qwen3-8B", None, ["*.safetensors"], None
        )
        ns["ci_download_with_validation_and_retry"].assert_not_called()

    def test_normal_offline_cache_miss_keeps_existing_retry_flow(self):
        ns = self.download_namespace(enabled=False)
        self.assertEqual(
            extract("weight_utils.py", "download_weights_from_hf", ns)(
                "Qwen/Qwen3-8B", None, ["*.safetensors"]
            ),
            "retry-path",
        )

    def test_index_lookup_forces_local_only_under_readonly_flag(self):
        ns = self.namespace()
        ns.update(
            {
                "get_lock": lambda *_: contextlib.nullcontext(),
                "hf_hub_download": Mock(),
                "huggingface_hub": SimpleNamespace(
                    constants=SimpleNamespace(HF_HUB_OFFLINE=False)
                ),
            }
        )
        extract("weight_utils.py", "download_safetensors_index_file_from_hf", ns)(
            "Qwen/Qwen3-8B", "model.safetensors.index.json", None
        )
        self.assertTrue(ns["hf_hub_download"].call_args.kwargs["local_files_only"])

    def test_explicit_download_dir_fails_before_primary_lock_creation(self):
        ns = self.namespace()
        ns.update(
            temp_dir="/private/tmp",
            hashlib=hashlib,
            filelock=SimpleNamespace(FileLock=Mock()),
        )
        with self.assertRaisesRegex(RuntimeError, "explicit download directory"):
            extract("weight_utils.py", "get_lock", ns)("Qwen/Qwen3-8B", "/shared/hub")
        ns["filelock"].FileLock.assert_not_called()
        self.assert_no_mutation(ns)

    def test_default_primary_lock_remains_private(self):
        ns = self.namespace()
        ns.update(
            temp_dir="/private/tmp",
            hashlib=hashlib,
            filelock=SimpleNamespace(FileLock=Mock()),
        )
        extract("weight_utils.py", "get_lock", ns)("Qwen/Qwen3-8B", None)
        self.assertTrue(
            ns["filelock"].FileLock.call_args.args[0].startswith("/private/tmp/")
        )

    def test_safetensors_header_parser_is_still_called(self):
        ns = self.namespace()
        handle = Mock()
        handle.keys.return_value = ["tensor"]
        ns["safetensors"] = SimpleNamespace(
            safe_open=Mock(return_value=contextlib.nullcontext(handle))
        )
        self.assertTrue(
            extract("ci_weight_validation.py", "_validate_safetensors_file", ns)(
                "/shared/shard"
            )
        )
        handle.keys.assert_called_once()
        ns["safetensors"].safe_open.assert_called_once_with(
            "/shared/shard", framework="pt", device="cpu"
        )


if __name__ == "__main__":
    unittest.main()
