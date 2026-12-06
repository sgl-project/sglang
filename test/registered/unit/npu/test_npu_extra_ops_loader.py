"""Unit tests for sglang.srt.hardware_backend.npu.extra_ops_loader."""

import builtins
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.extra_ops_loader import OpLibSpec, TorchOpLoader
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


def _spec(**overrides):
    values: dict[str, Any] = dict(
        name="test ops",
        so_env="SGL_TEST_OPS_SO",
        namespace="_sgl_test_ops",
        required_ops=("op_a", "op_b"),
        pre_load_imports=(),
    )
    values.update(overrides)
    return OpLibSpec(**values)


class TestOpLibSpec(CustomTestCase):
    def test_preload_defaults_to_empty_tuple(self):
        self.assertEqual(_spec().pre_load_imports, ())


class TestMissingOps(CustomTestCase):
    def test_absent_namespace_returns_all_ops(self):
        loader = TorchOpLoader(_spec(namespace="_sgl_absent_ns"))
        self.assertEqual(loader._missing_ops(), ["op_a", "op_b"])
        self.assertFalse(loader.registered())

    def test_partial_namespace_returns_only_missing(self):
        with patch.object(
            torch.ops, "_sgl_partial_ns", SimpleNamespace(op_a=object()), create=True
        ):
            loader = TorchOpLoader(_spec(namespace="_sgl_partial_ns"))
            self.assertEqual(loader._missing_ops(), ["op_b"])
            self.assertFalse(loader.registered())

    def test_registered_when_all_ops_exist(self):
        namespace = SimpleNamespace(op_a=object(), op_b=object())
        with patch.object(torch.ops, "_sgl_full_ns", namespace, create=True):
            self.assertTrue(TorchOpLoader(_spec(namespace="_sgl_full_ns")).registered())


class TestResolveSoPath(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def test_missing_env_raises_with_variable_name(self):
        loader = TorchOpLoader(_spec(so_env="SGL_TEST_OPS_SO_MISSING"))
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGL_TEST_OPS_SO_MISSING", None)
            with self.assertRaisesRegex(RuntimeError, "SGL_TEST_OPS_SO_MISSING"):
                loader._resolve_so_path()

    def test_missing_file_raises(self):
        loader = TorchOpLoader(_spec())
        missing = Path(self._tmp.name) / "missing.so"
        with patch.dict(os.environ, {"SGL_TEST_OPS_SO": str(missing)}):
            with self.assertRaisesRegex(RuntimeError, "missing file"):
                loader._resolve_so_path()

    def test_existing_file_is_resolved(self):
        library = Path(self._tmp.name) / "libops.so"
        library.write_bytes(b"")
        loader = TorchOpLoader(_spec())
        with patch.dict(os.environ, {"SGL_TEST_OPS_SO": str(library)}):
            self.assertEqual(loader._resolve_so_path(), library.resolve())


class TestValidatePythonAbi(CustomTestCase):
    def _loader(self):
        return TorchOpLoader(_spec())

    def test_matching_abi_passes(self):
        current = f"{sys.version_info.major}{sys.version_info.minor}"
        path = Path(f"libops.cpython-{current}-x86_64-linux-gnu.so")
        self._loader()._validate_python_abi(path)

    def test_mismatched_abi_raises(self):
        path = Path("libops.cpython-99-x86_64-linux-gnu.so")
        with self.assertRaisesRegex(RuntimeError, "built for CPython 99"):
            self._loader()._validate_python_abi(path)

    def test_untagged_name_passes(self):
        self._loader()._validate_python_abi(Path("libops.so"))


class TestInitialize(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.library = Path(self._tmp.name) / "libops.so"
        self.library.write_bytes(b"")

    def _loader(self, **spec_overrides):
        return TorchOpLoader(_spec(**spec_overrides))

    def test_already_registered_is_noop(self):
        loader = self._loader(namespace="_sgl_init_already_reg")
        ns = SimpleNamespace(op_a=object(), op_b=object())
        with (
            patch.object(torch.ops, "_sgl_init_already_reg", ns, create=True),
            patch.object(torch.ops, "load_library") as load_library,
        ):
            self.assertIsNone(loader.initialize())
        load_library.assert_not_called()

    def test_loaded_library_with_missing_ops_raises(self):
        loader = self._loader(namespace="_sgl_init_missing_ops")
        loader._loaded_library = self.library
        with self.assertRaisesRegex(RuntimeError, "operators are missing"):
            loader.initialize()

    def test_success_loads_and_returns_path(self):
        ns = SimpleNamespace()
        loader = self._loader(namespace="_sgl_init_success")

        def register_ops(_path):
            ns.op_a = object()
            ns.op_b = object()

        with (
            patch.dict(os.environ, {"SGL_TEST_OPS_SO": str(self.library)}),
            patch.object(torch.ops, "_sgl_init_success", ns, create=True),
            patch.object(
                torch.ops, "load_library", side_effect=register_ops
            ) as load_library,
        ):
            loaded = loader.initialize()
        self.assertEqual(loaded, self.library.resolve())
        self.assertEqual(loader._loaded_library, self.library.resolve())
        load_library.assert_called_once_with(str(self.library.resolve()))

    def test_preload_imports_run_before_loading(self):
        ns = SimpleNamespace()
        loader = self._loader(
            namespace="_sgl_init_preload",
            pre_load_imports=("sgl_test_preload_module",),
        )
        real_import = builtins.__import__
        calls = []

        def fake_import(name, *args, **kwargs):
            calls.append(name)
            if name == "sgl_test_preload_module":
                return MagicMock()
            return real_import(name, *args, **kwargs)

        def register_ops(_path):
            ns.op_a = object()
            ns.op_b = object()

        with (
            patch.dict(os.environ, {"SGL_TEST_OPS_SO": str(self.library)}),
            patch.object(torch.ops, "_sgl_init_preload", ns, create=True),
            patch.object(torch.ops, "load_library", side_effect=register_ops),
            patch("builtins.__import__", side_effect=fake_import),
        ):
            loader.initialize()
        self.assertIn("sgl_test_preload_module", calls)

    def test_preload_import_failure_propagates(self):
        loader = self._loader(
            namespace="_sgl_init_preload_fail",
            pre_load_imports=("sgl_missing_preload_module",),
        )
        with self.assertRaises(ModuleNotFoundError):
            loader.initialize()

    def test_load_library_failure_is_wrapped(self):
        loader = self._loader(namespace="_sgl_init_load_fail")
        with (
            patch.dict(os.environ, {"SGL_TEST_OPS_SO": str(self.library)}),
            patch.object(torch.ops, "load_library", side_effect=RuntimeError("boom")),
        ):
            with self.assertRaisesRegex(RuntimeError, "Failed to load"):
                loader.initialize()

    def test_missing_ops_after_load_raises(self):
        loader = self._loader(namespace="_sgl_init_still_missing")
        with (
            patch.dict(os.environ, {"SGL_TEST_OPS_SO": str(self.library)}),
            patch.object(torch.ops, "load_library"),
        ):
            with self.assertRaisesRegex(RuntimeError, "operators are missing"):
                loader.initialize()
        self.assertIsNone(loader._loaded_library)


if __name__ == "__main__":
    unittest.main()
