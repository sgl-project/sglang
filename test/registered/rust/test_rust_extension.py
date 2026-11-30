import importlib.abc
import importlib.machinery
import multiprocessing
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest import mock

from sglang.srt.rust_extensions import loader as rust_extension
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _hold_filesystem_lock(path: str, ready, release) -> None:
    with rust_extension._filesystem_lock(Path(path)):
        ready.set()
        release.wait(timeout=10)


# A rustup proxy that installs on first use and fails while another install runs.


class _FailingExtensionLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise RuntimeError("broken extension")


class TestRustExtension(CustomTestCase):
    def _workspace(self, root: Path) -> Path:
        workspace = root / "rust"
        crate = workspace / "demo"
        crate.mkdir(parents=True)
        (workspace / "Cargo.toml").write_text(
            '[workspace]\nmembers = ["demo"]\n', encoding="utf-8"
        )
        (workspace / "Cargo.lock").write_text(
            "# generated lockfile\n", encoding="utf-8"
        )
        (crate / "Cargo.toml").write_text(
            """
[package]
name = "demo-extension"
version = "0.1.0"

[package.metadata.sglang]
python-module = "demo._core"
features = ["python"]

[lib]
name = "demo_extension"
crate-type = ["cdylib"]
""".strip()
            + "\n",
            encoding="utf-8",
        )
        (crate / "lib.rs").write_text("fn input() {}\n", encoding="utf-8")
        return workspace

    def test_discovery_reads_crate_manifest_metadata(self):
        with TemporaryDirectory() as directory:
            workspace = self._workspace(Path(directory))
            crate = rust_extension._discover_crate(workspace, "demo._core")
            self.assertEqual(crate.package, "demo-extension")
            self.assertEqual(crate.library, "demo_extension")
            self.assertEqual(crate.python_module, "demo._core")
            self.assertEqual(crate.features, ("python",))
            self.assertEqual(crate.source_inputs, ())

            with self.assertRaisesRegex(
                ModuleNotFoundError, r"declared modules: \['demo\._core'\]"
            ):
                rust_extension._discover_crate(workspace, "demo._missing")

    def test_fingerprint_is_content_based_and_covers_build_inputs(self):
        with TemporaryDirectory() as directory:
            workspace = self._workspace(Path(directory))
            crate = rust_extension._discover_crate(workspace, "demo._core")
            with mock.patch.object(
                rust_extension,
                "_command_version",
                side_effect=lambda command, *args, **kwargs: f"{command} 1.0",
            ):
                first = rust_extension._build_context(crate)
                source = workspace / "demo" / "lib.rs"
                os.utime(source, (1, 1))
                self.assertEqual(first, rust_extension._build_context(crate))

                source.write_text("fn changed() {}\n", encoding="utf-8")
                changed_source = rust_extension._build_context(crate)
                self.assertNotEqual(first.fingerprint, changed_source.fingerprint)

                with mock.patch.dict(os.environ, {"RUSTFLAGS": "-Ctarget-cpu=native"}):
                    changed_flags = rust_extension._build_context(crate)
                self.assertNotEqual(
                    changed_source.fingerprint, changed_flags.fingerprint
                )
                self.assertNotEqual(
                    changed_source.target_fingerprint,
                    changed_flags.target_fingerprint,
                )

                inspection = rust_extension._build_context(
                    crate,
                    features=(*crate.features, "inspection"),
                    extension_module="demo._inspection",
                    build_fingerprint={"torch": "2.14"},
                )
                self.assertNotEqual(changed_source.fingerprint, inspection.fingerprint)
                self.assertNotEqual(
                    changed_source.target_fingerprint,
                    inspection.target_fingerprint,
                )

    def test_fingerprint_covers_declared_external_source_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self._workspace(root)
            proto = root / "proto/demo.proto"
            proto.parent.mkdir()
            proto.write_text("message Demo {}\n", encoding="utf-8")
            manifest = workspace / "demo/Cargo.toml"
            manifest.write_text(
                manifest.read_text(encoding="utf-8").replace(
                    'features = ["python"]',
                    'features = ["python"]\nsource-inputs = ["../../proto"]',
                ),
                encoding="utf-8",
            )

            crate = rust_extension._discover_crate(workspace, "demo._core")
            self.assertEqual(crate.source_inputs, (proto.parent.resolve(),))
            with mock.patch.object(
                rust_extension,
                "_command_version",
                side_effect=lambda command, *args, **kwargs: f"{command} 1.0",
            ):
                first = rust_extension._build_context(crate)
                proto.write_text("message Changed {}\n", encoding="utf-8")
                changed = rust_extension._build_context(crate)

            self.assertNotEqual(first.fingerprint, changed.fingerprint)
            self.assertEqual(first.target_fingerprint, changed.target_fingerprint)

    def test_auto_builds_once_then_uses_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = self._workspace(root)
            artifact = root / "libdemo_extension.so"
            artifact.write_bytes(b"extension")
            context = rust_extension._BuildContext("source", "fingerprint", "target")
            loaded = ModuleType("demo._core")
            with (
                mock.patch.object(
                    rust_extension, "_import_bundled_extension", return_value=None
                ),
                mock.patch.object(
                    rust_extension, "_build_context", return_value=context
                ),
                mock.patch.object(
                    rust_extension, "_source_digest", return_value="source"
                ),
                mock.patch.object(
                    rust_extension, "_cargo_build", return_value=artifact
                ) as cargo_build,
                mock.patch.object(
                    rust_extension,
                    "_load_extension_from_path",
                    return_value=loaded,
                ),
            ):
                self.assertIs(
                    rust_extension.load_rust_extension(
                        "demo._core",
                        mode="auto",
                        workspace=workspace,
                        cache_dir=root / "cache",
                    ),
                    loaded,
                )
                self.assertIs(
                    rust_extension.load_rust_extension(
                        "demo._core",
                        mode="auto",
                        workspace=workspace,
                        cache_dir=root / "cache",
                    ),
                    loaded,
                )
            cargo_build.assert_called_once()

    def test_filesystem_lock_serializes_processes(self):
        with TemporaryDirectory() as directory:
            lock_path = Path(directory) / "build.lock"
            context = multiprocessing.get_context("fork")
            ready = context.Event()
            release = context.Event()
            process = context.Process(
                target=_hold_filesystem_lock,
                args=(os.fspath(lock_path), ready, release),
            )
            process.start()
            self.assertTrue(ready.wait(timeout=5))

            acquired = threading.Event()

            def acquire_in_parent():
                with rust_extension._filesystem_lock(lock_path):
                    acquired.set()

            thread = threading.Thread(target=acquire_in_parent)
            thread.start()
            try:
                time.sleep(0.1)
                self.assertFalse(acquired.is_set())
            finally:
                release.set()
                process.join(timeout=5)
                thread.join(timeout=5)
            self.assertEqual(process.exitcode, 0)
            self.assertTrue(acquired.is_set())

    def test_toolchain_query_fails_when_rustup_hangs(self):
        """A cargo proxy that never returns fails the query at its timeout."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            for command in ("cargo", "rustc"):
                proxy = bin_dir / command
                proxy.write_text("#!/bin/sh\nexec sleep 60\n", encoding="utf-8")
                proxy.chmod(0o755)
            path = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
            started = time.monotonic()
            with (
                mock.patch.dict(os.environ, {"PATH": path}),
                self.assertRaisesRegex(RuntimeError, "timed out"),
            ):
                rust_extension.query_rust_toolchain(
                    self._workspace(root), root / "cache", timeout=0.5
                )
            self.assertLess(time.monotonic() - started, 10)

    def test_toolchain_query_fails_when_the_lock_is_held_past_its_timeout(self):
        """A query waiting behind a stuck holder of the toolchain lock gives up at its timeout."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lock_path = root / "cache" / "locks" / "rust-toolchain.lock"
            context = multiprocessing.get_context("fork")
            ready = context.Event()
            release = context.Event()
            process = context.Process(
                target=_hold_filesystem_lock,
                args=(os.fspath(lock_path), ready, release),
            )
            process.start()
            try:
                self.assertTrue(ready.wait(timeout=5))
                with self.assertRaisesRegex(RuntimeError, "timed out waiting"):
                    rust_extension.query_rust_toolchain(
                        self._workspace(root), root / "cache", timeout=0.3
                    )
            finally:
                release.set()
                process.join(timeout=5)

    def test_failed_import_does_not_poison_sys_modules(self):
        module_name = "demo._broken_core"
        module_spec = importlib.machinery.ModuleSpec(
            module_name, _FailingExtensionLoader()
        )
        with mock.patch.object(
            rust_extension.importlib.util,
            "spec_from_file_location",
            return_value=module_spec,
        ):
            with self.assertRaisesRegex(RuntimeError, "broken extension"):
                rust_extension._load_extension_from_path(
                    module_name, Path("/cache/_broken_core.so")
                )
        self.assertNotIn(module_name, sys.modules)

    def test_checked_in_crates_are_discovered_from_wheel_metadata(self):
        # No crate reads `proto/` at build time: the generated bindings are
        # checked in under rust/sglang-api-types (`cargo gen-api`), so the
        # workspace is every extension's only source input.
        for python_module, package, library, features, source_inputs in (
            (
                "sglang.srt.rust_extensions._server",
                "sglang-server",
                "sglang_server",
                (),
                (),
            ),
            (
                "sglang.srt.rust_extensions._multimodal",
                "sglang-mm",
                "sglang_mm_core",
                ("python", "parallel"),
                (),
            ),
            (
                "sglang.srt.mem_cache.rust_tree_core.mem_cache",
                "sglang-radix-tree",
                "mem_cache",
                ("python-extension",),
                (),
            ),
        ):
            crate = rust_extension._discover_crate(
                rust_extension._RUST_WORKSPACE, python_module
            )
            self.assertEqual(crate.package, package)
            self.assertEqual(crate.library, library)
            self.assertEqual(crate.features, features)
            self.assertEqual(crate.source_inputs, source_inputs)


if __name__ == "__main__":
    unittest.main()
