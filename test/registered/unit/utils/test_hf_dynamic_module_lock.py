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
from types import ModuleType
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
            lock_files = list(tmpdir.glob("sglang-hf-dynmod-*.lock"))
            self.assertEqual(len(lock_files), 1)

    def test_reentrant_and_multithreaded_locking_in_same_process(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            tmpdir = root / "tmp"
            tmpdir.mkdir()
            cache_dir = root / "hf_modules"
            with patch.dict(
                os.environ,
                {"TMPDIR": str(tmpdir), "HF_MODULES_CACHE": str(cache_dir)},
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

    def test_trust_remote_code_false_is_noop(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            tmpdir = root / "tmp"
            tmpdir.mkdir()
            with patch.dict(
                os.environ,
                {"TMPDIR": str(tmpdir), "HF_MODULES_CACHE": str(root / "modules")},
            ):
                with hf_dynamic_module_lock(False):
                    pass
                self.assertEqual(list(tmpdir.glob("sglang-hf-dynmod-*.lock")), [])

    def test_patch_dynamic_module_loading_wraps_and_updates_prebound_refs(self):
        fake_transformers = ModuleType("transformers")
        fake_dmu = ModuleType("transformers.dynamic_module_utils")
        fake_auto = ModuleType("transformers.models.auto.tokenization_auto")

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


if __name__ == "__main__":
    unittest.main()
