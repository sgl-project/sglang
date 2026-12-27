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

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _hold_filesystem_lock(path: str, ready, release) -> None:
    with rust_extension._filesystem_lock(Path(path)):
        ready.set()
        release.wait(timeout=10)


_PROXY_SCRIPT = """#!/bin/sh
# A rustup proxy: with RUSTUP_AUTO_INSTALL=0 it fails until the toolchain is
# installed; otherwise it installs on first use and fails if another install runs.
state="$STAND_IN_DIR"
if [ "$(basename "$0")" = cargo ] && [ "$1" = build ]; then
    if [ "$RUSTUP_AUTO_INSTALL" != 0 ]; then
        echo "error: the pinned toolchain is incomplete" >&2
        exit 1
    fi
    mkdir -p "$CARGO_TARGET_DIR/release"
    echo built > "$CARGO_TARGET_DIR/release/$STAND_IN_ARTIFACT"
    exit 0
fi
if [ -f "$state/installed" ]; then
    echo "$(basename "$0") 1.92.0"
    exit 0
fi
if [ "$RUSTUP_AUTO_INSTALL" = 0 ]; then
    echo "error: toolchain '1.92' is not installed" >&2
    exit 1
fi
if [ -n "$STAND_IN_OFFLINE" ]; then
    echo "error: could not download the toolchain" >&2
    exit 1
fi
if ! mkdir "$state/installing" 2>/dev/null; then
    echo overlap >> "$state/overlaps"
    exit 1
fi
sleep 0.3
touch "$state/installed"
rmdir "$state/installing"
echo "$(basename "$0") 1.92.0"
"""


def _write_rustup_stand_ins(root: Path) -> dict[str, str]:
    bin_dir = root / "bin"
    bin_dir.mkdir()
    for command in ("cargo", "rustc"):
        proxy = bin_dir / command
        proxy.write_text(_PROXY_SCRIPT, encoding="utf-8")
        proxy.chmod(0o755)
    state = root / "state"
    state.mkdir()
    return {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "STAND_IN_DIR": os.fspath(state),
    }


def _query_in_process(workspace: str, cache_dir: str) -> None:
    rust_extension.query_rust_toolchain(
        workspace=Path(workspace), cache_dir=Path(cache_dir), timeout=30
    )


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
                    workspace=self._workspace(root),
                    cache_dir=root / "cache",
                    timeout=0.5,
                )
            self.assertLess(time.monotonic() - started, 10)

    def test_installed_toolchain_does_not_wait_for_the_lock(self):
        """A host whose pinned toolchain is installed must not queue behind a lock holder."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            environment = _write_rustup_stand_ins(root)
            (root / "state" / "installed").touch()
            lock_path = root / "cache" / "locks" / "rust-toolchain.lock"
            context = multiprocessing.get_context("fork")
            ready = context.Event()
            release = context.Event()
            holder = context.Process(
                target=_hold_filesystem_lock,
                args=(os.fspath(lock_path), ready, release),
            )
            holder.start()
            self.assertTrue(ready.wait(timeout=5))
            try:
                started = time.monotonic()
                with mock.patch.dict(os.environ, environment):
                    versions = rust_extension.query_rust_toolchain(
                        workspace=self._workspace(root),
                        cache_dir=root / "cache",
                        timeout=5,
                    )
                self.assertEqual(versions["cargo"], "cargo 1.92.0")
                self.assertEqual(versions["rustc"], "rustc 1.92.0")
                self.assertLess(time.monotonic() - started, 2)
            finally:
                release.set()
                holder.join(timeout=5)

    def test_missing_toolchain_is_installed_by_one_process_at_a_time(self):
        """Processes that start without the toolchain must not install it concurrently."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            environment = _write_rustup_stand_ins(root)
            workspace = self._workspace(root)
            context = multiprocessing.get_context("fork")
            with mock.patch.dict(os.environ, environment):
                processes = [
                    context.Process(
                        target=_query_in_process,
                        args=(os.fspath(workspace), os.fspath(root / "cache")),
                    )
                    for _ in range(4)
                ]
                for process in processes:
                    process.start()
                for process in processes:
                    process.join(timeout=30)
            self.assertEqual([process.exitcode for process in processes], [0] * 4)
            self.assertFalse((root / "state" / "overlaps").exists())

    def test_build_proceeds_when_the_toolchain_cannot_be_completed(self):
        """An offline host with an installed but incomplete toolchain still builds."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            environment = _write_rustup_stand_ins(root)
            workspace = self._workspace(root)
            crate = rust_extension._discover_crate(workspace, "demo._core")
            artifact_name = rust_extension._cargo_library_filename(crate.library)
            environment["STAND_IN_OFFLINE"] = "1"
            environment["STAND_IN_ARTIFACT"] = artifact_name
            with mock.patch.dict(os.environ, environment):
                artifact = rust_extension._cargo_build(
                    crate, root / "target", cache_dir=root / "cache"
                )
            self.assertEqual(artifact.name, artifact_name)
            self.assertTrue(artifact.is_file())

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
