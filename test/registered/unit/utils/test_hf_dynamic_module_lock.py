"""Unit tests for host-local HF dynamic module serialization lock."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from sglang.srt.utils import hf_transformers_patches
from sglang.srt.utils.hf_transformers_patches import hf_dynamic_module_lock
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PATCHES_PATH = str(Path(hf_transformers_patches.__file__).resolve())

_RACE_WORKER_CODE = """
import contextlib
import importlib
import importlib.util
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
patches_path, cache_dir, ready_dir, rank_str, num_workers_str, use_lock_str = sys.argv[1:7]
rank = int(rank_str)
num_workers = int(num_workers_str)
use_lock = use_lock_str == "1"

spec = importlib.util.spec_from_file_location("_hf_patches_under_test", patches_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["_hf_patches_under_test"] = mod
spec.loader.exec_module(mod)

pkg_dir = Path(cache_dir) / "transformers_modules" / "test_pkg"
pkg_dir.mkdir(parents=True, exist_ok=True)
(Path(cache_dir) / "transformers_modules" / "__init__.py").touch(exist_ok=True)
(pkg_dir / "__init__.py").touch(exist_ok=True)

helper_path = pkg_dir / "tool_declaration_ts.py"
tok_path = pkg_dir / "tokenization_custom.py"
if rank == 0:
    tok_path.write_text(
        "from .tool_declaration_ts import encode_tools_to_typescript_style\\n"
        "VALUE = encode_tools_to_typescript_style()\\n",
        encoding="utf-8",
    )

Path(ready_dir, f"rank-{rank}.ready").write_text("1", encoding="utf-8")
deadline = time.monotonic() + 15.0
while len(list(Path(ready_dir).glob("rank-*.ready"))) < num_workers:
    if time.monotonic() > deadline:
        raise TimeoutError("barrier timed out")
    time.sleep(0.005)

if cache_dir not in sys.path:
    sys.path.insert(0, cache_dir)

lock_ctx = mod.hf_dynamic_module_lock(True) if use_lock else contextlib.nullcontext()
truncated_flag = Path(ready_dir, "truncated.flag")

if rank == 0:
    with lock_ctx:
        # Mirror non-atomic truncation overwrite of a helper module in HF_MODULES_CACHE.
        with open(helper_path, "wb") as f:
            truncated_flag.write_text("1", encoding="utf-8")
            time.sleep(0.08)
            f.write(b"def encode_tools_to_typescript_style():\\n    return 'ok'\\n")
            f.flush()
        importlib.invalidate_caches()
        loaded = importlib.import_module("transformers_modules.test_pkg.tokenization_custom")
        assert loaded.VALUE == "ok"
else:
    flag_deadline = time.monotonic() + 5.0
    while not truncated_flag.exists():
        if time.monotonic() > flag_deadline:
            raise TimeoutError("truncated flag timed out")
        time.sleep(0.002)
    with lock_ctx:
        importlib.invalidate_caches()
        loaded = importlib.import_module("transformers_modules.test_pkg.tokenization_custom")
        assert loaded.VALUE == "ok"
"""

_FORK_TEST_CODE = """
import importlib.util
import os
import sys
import threading
import time

patches_path, cache_dir = sys.argv[1:3]
os.environ["HF_MODULES_CACHE"] = cache_dir

spec = importlib.util.spec_from_file_location("_hf_patches_fork_test", patches_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["_hf_patches_fork_test"] = mod
spec.loader.exec_module(mod)

# Case 1: fork inside the lock-holding thread; child must block until parent releases.
r_fd, w_fd = os.pipe()
with mod.hf_dynamic_module_lock(True):
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        with mod.hf_dynamic_module_lock(True):
            os.write(w_fd, f"{time.monotonic():.6f}\\n".encode())
        os.close(w_fd)
        os._exit(0)
    os.close(w_fd)
    time.sleep(0.15)
    parent_released = time.monotonic()

_, status = os.waitpid(pid, 0)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status={status}"
child_acquired = float(os.read(r_fd, 64).decode().strip())
os.close(r_fd)
assert child_acquired >= parent_released - 0.01, (
    f"child acquired lock before parent released: {child_acquired} < {parent_released}"
)

# Case 2: fork while another thread holds the lock; child must not inherit locked RLock.
holder_entered = threading.Event()
release_holder = threading.Event()

def holder():
    with mod.hf_dynamic_module_lock(True):
        holder_entered.set()
        release_holder.wait(timeout=5.0)

t = threading.Thread(target=holder)
t.start()
assert holder_entered.wait(timeout=5.0)
pid2 = os.fork()
if pid2 == 0:
    with mod.hf_dynamic_module_lock(True):
        pass
    os._exit(0)
release_holder.set()
t.join(timeout=5.0)
_, status2 = os.waitpid(pid2, 0)
assert os.WIFEXITED(status2) and os.WEXITSTATUS(status2) == 0, f"child2 status={status2}"
"""


def _run_concurrent_workers(
    cache_dir: Path, tmpdir: Path, *, use_lock: bool, num_workers: int = 8
) -> list[tuple[int, str]]:
    ready_dir = tmpdir / f"ready-{'locked' if use_lock else 'unlocked'}"
    ready_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "TMPDIR": str(tmpdir),
        "HF_MODULES_CACHE": str(cache_dir),
    }
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                _RACE_WORKER_CODE,
                _PATCHES_PATH,
                str(cache_dir),
                str(ready_dir),
                str(rank),
                str(num_workers),
                "1" if use_lock else "0",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(num_workers)
    ]
    results = []
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=30)
        results.append((proc.returncode, stdout + stderr))
    return results


class TestHFDynamicModuleLock(unittest.TestCase):
    def test_concurrent_processes_race_without_lock_and_pass_with_lock(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            tmpdir = root / "tmp"
            tmpdir.mkdir()

            unlocked_cache = root / "unlocked_modules"
            unlocked_results = _run_concurrent_workers(
                unlocked_cache, tmpdir, use_lock=False
            )
            self.assertTrue(
                any(rc != 0 for rc, _ in unlocked_results),
                f"Expected at least one worker failure without lock, got: {unlocked_results}",
            )

            locked_cache = root / "locked_modules"
            locked_results = _run_concurrent_workers(
                locked_cache, tmpdir, use_lock=True
            )
            failures = [(rc, out) for rc, out in locked_results if rc != 0]
            self.assertEqual(
                failures,
                [],
                f"Expected all workers to pass under hf_dynamic_module_lock, got: {failures}",
            )

    def test_reentrant_and_multithreaded_locking_in_same_process(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            tmpdir = root / "tmp"
            tmpdir.mkdir()
            cache_dir = root / "hf_modules"
            with (
                patch.dict(
                    os.environ,
                    {"HF_MODULES_CACHE": str(cache_dir)},
                ),
                patch.object(
                    hf_transformers_patches,
                    "_resolve_hf_lock_dir",
                    return_value=str(tmpdir),
                ),
            ):
                with hf_dynamic_module_lock(True):
                    with hf_dynamic_module_lock(True):
                        pass

                active = 0
                max_active = 0
                guard = threading.Lock()
                errors = []

                def worker():
                    nonlocal active, max_active
                    try:
                        with hf_dynamic_module_lock(True):
                            with hf_dynamic_module_lock(True):
                                with guard:
                                    active += 1
                                    max_active = max(max_active, active)
                                time.sleep(0.01)
                                with guard:
                                    active -= 1
                    except BaseException as exc:  # pragma: no cover - assertion check
                        errors.append(exc)

                threads = [threading.Thread(target=worker) for _ in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10)
                self.assertEqual(errors, [])
                self.assertEqual(max_active, 1)
                self.assertEqual(len(list(tmpdir.glob("sglang-hf-dynmod-*.lock"))), 1)

    def test_symlink_aliases_and_tmpdir_changes_share_same_lock_path(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            real_cache = root / "real_cache"
            real_cache.mkdir()
            alias_cache = root / "alias_cache"
            alias_cache.symlink_to(real_cache)
            tmpdir_a = root / "tmp_a"
            tmpdir_b = root / "tmp_b"
            tmpdir_a.mkdir()
            tmpdir_b.mkdir()

            opened_paths = []
            real_open = os.open

            def capture_open(path, flags, mode=0o777):
                opened_paths.append(path)
                return real_open(root / f"sink-{len(opened_paths)}.lock", flags, mode)

            fake_fcntl = SimpleNamespace(
                LOCK_EX=1, LOCK_UN=2, flock=lambda fd, op: None
            )
            with (
                patch.object(hf_transformers_patches.os, "open", capture_open),
                patch.object(hf_transformers_patches, "_fcntl", fake_fcntl),
            ):
                with patch.dict(
                    os.environ,
                    {"HF_MODULES_CACHE": str(real_cache), "TMPDIR": str(tmpdir_a)},
                ):
                    with hf_dynamic_module_lock(True):
                        pass

                with patch.dict(
                    os.environ,
                    {"HF_MODULES_CACHE": str(alias_cache), "TMPDIR": str(tmpdir_b)},
                ):
                    with hf_dynamic_module_lock(True):
                        pass

            self.assertEqual(len(opened_paths), 2)
            self.assertEqual(opened_paths[0], opened_paths[1])

            # Once transformers.utils.hub is imported, its bound HF_MODULES_CACHE wins.
            fake_hub = ModuleType("transformers.utils.hub")
            fake_hub.HF_MODULES_CACHE = str(real_cache)
            with (
                patch.dict(sys.modules, {"transformers.utils.hub": fake_hub}),
                patch.dict(os.environ, {"HF_MODULES_CACHE": str(root / "other")}),
            ):
                self.assertEqual(
                    hf_transformers_patches._resolve_hf_modules_cache_dir(),
                    os.path.realpath(str(real_cache)),
                )

    @unittest.skipUnless(hasattr(os, "fork"), "requires os.fork")
    def test_fork_while_holding_lock_preserves_parent_lock_and_blocks_child(self):
        with tempfile.TemporaryDirectory() as raw_root:
            cache_dir = Path(raw_root) / "fork_modules"
            proc = subprocess.run(
                [sys.executable, "-c", _FORK_TEST_CODE, _PATCHES_PATH, str(cache_dir)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_trust_remote_code_false_is_noop(self):
        with patch.object(
            hf_transformers_patches.os,
            "open",
            side_effect=AssertionError("os.open called"),
        ):
            with hf_dynamic_module_lock(False):
                pass

    def test_patch_dynamic_module_loading_skips_lazy_getattr_and_is_retryable(self):
        class _LazyModule(ModuleType):
            def __getattr__(self, name):
                raise ModuleNotFoundError("No module named 'torchvision'")

        fake_transformers = ModuleType("transformers")
        fake_dmu = ModuleType("transformers.dynamic_module_utils")
        fake_auto = ModuleType("transformers.models.auto.tokenization_auto")
        fake_lazy = _LazyModule("transformers.models.auto.image_processing_auto")

        def orig_get_class(class_ref, pretrained_model_name_or_path, **kwargs):
            return (
                class_ref,
                pretrained_model_name_or_path,
                json.dumps(kwargs, sort_keys=True),
            )

        fake_dmu.get_class_from_dynamic_module = orig_get_class
        fake_auto.get_class_from_dynamic_module = orig_get_class

        with patch.dict(
            sys.modules,
            {
                "transformers": fake_transformers,
                "transformers.dynamic_module_utils": fake_dmu,
                "transformers.models.auto.tokenization_auto": fake_auto,
                "transformers.models.auto.image_processing_auto": fake_lazy,
            },
        ):
            hf_transformers_patches._patch_dynamic_module_loading()
            patched = fake_dmu.get_class_from_dynamic_module
            self.assertIsNot(patched, orig_get_class)
            self.assertTrue(getattr(patched, "_sglang_locked", False))
            self.assertIs(fake_auto.get_class_from_dynamic_module, patched)

            # Idempotent on repeat calls
            hf_transformers_patches._patch_dynamic_module_loading()
            self.assertIs(fake_dmu.get_class_from_dynamic_module, patched)
            self.assertEqual(
                patched("pkg.Cls", "/tmp/model", revision="main"),
                ("pkg.Cls", "/tmp/model", '{"revision": "main"}'),
            )

        # Failed apply_all_hf_patches() must not set _applied=True.
        orig_applied = hf_transformers_patches._applied
        try:
            hf_transformers_patches._applied = False
            with (
                patch.object(hf_transformers_patches, "_mute_diffusers_torchao_probe"),
                patch.object(
                    hf_transformers_patches, "_patch_rope_parameters_validation"
                ),
                patch.object(hf_transformers_patches, "_patch_layer_types_validation"),
                patch.object(hf_transformers_patches, "_patch_removed_symbols"),
                patch.object(hf_transformers_patches, "_patch_image_processor_kwargs"),
                patch.object(
                    hf_transformers_patches, "_patch_image_process_cuda_tensor"
                ),
                patch.object(
                    hf_transformers_patches, "_ensure_is_torch_fx_available_compat"
                ),
                patch.object(
                    hf_transformers_patches,
                    "_patch_dynamic_module_loading",
                    side_effect=[RuntimeError("boom"), None],
                ) as mock_patch,
                patch.object(hf_transformers_patches, "patch_is_base_mistral_in_ci"),
            ):
                with self.assertRaises(RuntimeError):
                    hf_transformers_patches.apply_all_hf_patches()
                self.assertFalse(hf_transformers_patches._applied)
                hf_transformers_patches.apply_all_hf_patches()
                self.assertTrue(hf_transformers_patches._applied)
                self.assertEqual(mock_patch.call_count, 2)
        finally:
            hf_transformers_patches._applied = orig_applied


if __name__ == "__main__":
    unittest.main()
