"""Regression tests for atomic dynamic-module cache publication (#52758)."""

import builtins
import errno
import importlib.util
import inspect
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from sglang.test.ci.ci_register import register_cpu_ci
except ImportError:

    def register_cpu_ci(*args, **kwargs):  # pragma: no cover - lightweight fallback
        pass


try:
    from sglang.test.test_utils import CustomTestCase
except ImportError:
    CustomTestCase = unittest.TestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_PATCHES_PATH = (
    Path(__file__).resolve().parents[4]
    / "python"
    / "sglang"
    / "srt"
    / "utils"
    / "hf_transformers_patches.py"
)


def _load_patches_module(module_name: str = "_hf_patches_atomic_test"):
    spec = importlib.util.spec_from_file_location(module_name, _PATCHES_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _concurrent_atomic_worker(
    patches_path: str,
    modules_dir: str,
    private_tmp: str,
    source_dir: str,
    module_name: str,
    iterations: int,
    worker_id: int,
    err_queue,
) -> None:
    try:
        os.environ["TMPDIR"] = private_tmp
        spec = importlib.util.spec_from_file_location("_worker_patches", patches_path)
        patches_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(patches_mod)
        dst = Path(modules_dir) / f"{module_name}.py"
        alt_src = Path(source_dir) / f"src_{worker_id % 2}.py"
        sys.path.insert(0, modules_dir)
        for i in range(iterations):
            patches_mod._atomic_copyfile(str(alt_src), str(dst))
            sys.modules.pop(module_name, None)
            mod = __import__(module_name)
            if getattr(mod, "SENTINEL", None) != "COMPLETE":
                raise AssertionError(f"truncated module observed at iter {i}")
    except BaseException as exc:  # pragma: no cover - reported via queue
        err_queue.put(f"worker {worker_id}: {type(exc).__name__}: {exc}")


class TestHFDynamicModuleAtomicCopy(CustomTestCase):
    def test_real_transformers_loader_publishes_atomically(self):
        import transformers.dynamic_module_utils as dmu

        patches_mod = _load_patches_module("_hf_patches_real_loader")
        orig_shutil = dmu.shutil
        self.addCleanup(setattr, dmu, "shutil", orig_shutil)

        dmu.shutil = patches_mod._AtomicCopyfileShutil(orig_shutil)
        patches_mod._patch_dynamic_module_atomic_copy()
        self.assertIsInstance(dmu.shutil, patches_mod._AtomicCopyfileShutil)

        if "shutil.copyfile" not in inspect.getsource(dmu.get_cached_module_file):
            self.skipTest(
                "transformers dynamic_module_utils.get_cached_module_file does not call shutil.copyfile"
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "modules"
            model_dir = root / "checkpoint"
            model_dir.mkdir()
            source_name = "modeling_atomic_probe.py"
            old_bytes = b'VERSION = "old"\n'
            new_bytes = b'VERSION = "new and complete"\n'
            (model_dir / source_name).write_bytes(new_bytes)

            with patch.object(dmu, "HF_MODULES_CACHE", str(cache_dir)):
                relpath = dmu.get_cached_module_file(str(model_dir), source_name)
                cached = cache_dir / relpath
                self.assertEqual(cached.read_bytes(), new_bytes)

                cached.write_bytes(old_bytes)
                observed = []
                real_replace = os.replace

                def spy_replace(src, dst):
                    self.assertEqual(Path(dst), cached)
                    self.assertEqual(Path(src).parent, cached.parent)
                    self.assertTrue(Path(src).name.endswith(".tmp"))
                    observed.append((Path(dst).read_bytes(), Path(src).read_bytes()))
                    return real_replace(src, dst)

                with patch.object(os, "replace", spy_replace):
                    dmu.get_cached_module_file(str(model_dir), source_name)

                self.assertEqual(observed, [(old_bytes, new_bytes)])
                self.assertEqual(cached.read_bytes(), new_bytes)
                leftover_tmps = [
                    p.name for p in cached.parent.iterdir() if p.name.endswith(".tmp")
                ]
                self.assertEqual(leftover_tmps, [])

    def test_concurrent_processes_with_isolated_tmpdirs_never_observe_truncation(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            modules_dir = root / "shared_modules"
            modules_dir.mkdir()
            source_dir = root / "sources"
            source_dir.mkdir()

            padding = "\n".join(f"VAR_{idx} = {idx}" for idx in range(600))
            for idx in (0, 1):
                (source_dir / f"src_{idx}.py").write_text(
                    f"TAG = {idx}\n{padding}\nSENTINEL = 'COMPLETE'\n",
                    encoding="utf-8",
                )

            ctx = multiprocessing.get_context("spawn")
            err_queue = ctx.Queue()
            procs = []
            try:
                for worker_id in range(4):
                    private_tmp = root / f"private_tmp_{worker_id}"
                    private_tmp.mkdir()
                    proc = ctx.Process(
                        target=_concurrent_atomic_worker,
                        args=(
                            str(_PATCHES_PATH),
                            str(modules_dir),
                            str(private_tmp),
                            str(source_dir),
                            "concurrent_atomic_mod",
                            40,
                            worker_id,
                            err_queue,
                        ),
                    )
                    proc.start()
                    procs.append(proc)

                for proc in procs:
                    proc.join(timeout=30)
                    self.assertFalse(proc.is_alive(), "worker process timed out")
                    self.assertEqual(proc.exitcode, 0)
            finally:
                for proc in procs:
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=5)

            errors = []
            while not err_queue.empty():
                errors.append(err_queue.get_nowait())
            self.assertEqual(errors, [])

    @unittest.skipUnless(hasattr(os, "fork"), "requires POSIX fork")
    def test_fork_mid_copy_leaves_no_blocking_descriptor(self):
        patches_mod = _load_patches_module("_hf_patches_fork")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.py"
            child_src = root / "child_src.py"
            dst = root / "cache" / "mod.py"
            src.write_text("VALUE = 'from_parent'\n", encoding="utf-8")
            child_src.write_text("VALUE = 'from_child'\n", encoding="utf-8")

            child_pids = []
            real_copyfileobj = shutil.copyfileobj

            def fork_once_during_copy(fsrc, fdst, *args, **kwargs):
                real_copyfileobj(fsrc, fdst, *args, **kwargs)
                if not child_pids:
                    pid = os.fork()
                    if pid == 0:
                        try:
                            with patch.object(shutil, "copyfileobj", real_copyfileobj):
                                patches_mod._atomic_copyfile(str(child_src), str(dst))
                        except BaseException:
                            os._exit(1)
                        os._exit(0)
                    # Wait for child while parent's open temp fd is still alive.
                    for _ in range(500):
                        waited_pid, status = os.waitpid(pid, os.WNOHANG)
                        if waited_pid == pid:
                            child_pids.append((pid, status))
                            break
                        import time

                        time.sleep(0.01)
                    else:
                        child_pids.append((pid, None))

            with patch.object(shutil, "copyfileobj", fork_once_during_copy):
                patches_mod._atomic_copyfile(str(src), str(dst))

            self.assertEqual(len(child_pids), 1)
            pid, status = child_pids[0]
            if status is None:
                os.kill(pid, 9)
                os.waitpid(pid, 0)
                self.fail("forked child blocked behind parent copy")
            self.assertEqual(os.waitstatus_to_exitcode(status), 0)
            self.assertEqual(dst.read_text(encoding="utf-8"), "VALUE = 'from_parent'\n")

    def test_retry_after_late_init_failure_preserves_layer_types_validation(self):
        script = """
import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import patch

from transformers import PretrainedConfig

if not any(
    getattr(v, "__name__", "") == "validate_layer_type"
    for v in getattr(PretrainedConfig, "__class_validators__", ())
):
    print("SKIP_NO_VALIDATOR")
    sys.exit(0)

spec = importlib.util.spec_from_file_location("_patches_retry_sub", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
apply_all = getattr(module, "apply_all_hf_patches", None) or module.apply_all

def check_counts():
    validator = next(
        v
        for v in PretrainedConfig.__class_validators__
        if getattr(v, "__name__", "") == "validate_layer_type"
    )
    out = {}
    for count in (4, 5, 6, 7):
        cfg = SimpleNamespace(
            num_hidden_layers=4,
            num_nextn_predict_layers=1,
            layer_types=["full_attention"] * count,
        )
        try:
            validator(cfg)
        except ValueError:
            out[count] = "reject"
        else:
            out[count] = "accept"
    return out

with patch.object(
    module,
    "patch_is_base_mistral_in_ci",
    side_effect=[RuntimeError("late init failure"), None],
):
    try:
        apply_all()
    except RuntimeError as exc:
        assert str(exc) == "late init failure"
    assert check_counts() == {4: "accept", 5: "accept", 6: "reject", 7: "reject"}
    apply_all()
    assert check_counts() == {4: "accept", 5: "accept", 6: "reject", 7: "reject"}
print("RETRY_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", script, str(_PATCHES_PATH)],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        if "SKIP_NO_VALIDATOR" in proc.stdout:
            self.skipTest(
                "transformers PretrainedConfig.__class_validators__ lacks validate_layer_type"
            )
        self.assertIn("RETRY_OK", proc.stdout)

    def test_writeback_errors_fsync_fallback_symlinks_and_future_guard(self):
        patches_mod = _load_patches_module("_hf_patches_errors")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.py"
            dst = root / "cache" / "dst.py"
            src.write_text("NEW = 1\n", encoding="utf-8")
            dst.parent.mkdir()
            dst.write_text("OLD = 1\n", encoding="utf-8")

            with patch.object(
                os,
                "fsync",
                side_effect=OSError(errno.ENOSPC, "No space left on device"),
            ):
                with self.assertRaises(OSError):
                    patches_mod._atomic_copyfile(str(src), str(dst))

            self.assertEqual(dst.read_text(encoding="utf-8"), "OLD = 1\n")
            self.assertEqual(list(dst.parent.glob("*.tmp")), [])

            with patch.object(
                os,
                "fsync",
                side_effect=OSError(errno.EINVAL, "Invalid argument"),
            ):
                patches_mod._atomic_copyfile(str(src), str(dst))
            self.assertEqual(dst.read_text(encoding="utf-8"), "NEW = 1\n")

            with self.assertRaises(shutil.SameFileError):
                patches_mod._atomic_copyfile(str(dst), str(dst))

            target = root / "target.py"
            target.write_text("TARGET = 1\n", encoding="utf-8")
            link_src = root / "link_src.py"
            link_dst = root / "link_dst.py"
            link_src.symlink_to(target)
            patches_mod._atomic_copyfile(
                str(link_src), str(link_dst), follow_symlinks=False
            )
            self.assertTrue(link_dst.is_symlink())
            self.assertEqual(os.readlink(link_dst), os.readlink(link_src))

        import transformers.dynamic_module_utils as dmu

        orig_shutil = dmu.shutil
        self.addCleanup(setattr, dmu, "shutil", orig_shutil)
        sentinel = object()
        dmu.shutil = sentinel
        with patch.object(
            dmu, "_copy_file_to_cache", lambda *a, **kw: None, create=True
        ):
            patches_mod._patch_dynamic_module_atomic_copy()
        self.assertIs(dmu.shutil, sentinel)

        if hasattr(patches_mod, "apply_all") and not hasattr(
            patches_mod, "apply_all_hf_patches"
        ):
            patches_mod._applied = False
            real_import = builtins.__import__

            def fail_transformers(name, *args, **kwargs):
                if name == "transformers":
                    raise ImportError("no transformers")
                return real_import(name, *args, **kwargs)

            with patch.object(builtins, "__import__", fail_transformers):
                patches_mod.apply_all()
            self.assertTrue(patches_mod._applied)


if __name__ == "__main__":
    unittest.main()
