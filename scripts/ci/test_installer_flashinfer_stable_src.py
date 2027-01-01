import fcntl
import os
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "scripts/ci/cuda/ci_install_dependency.sh").read_text()
# Run the installer's real function; fake only the venv's Python package lookups.
SCRIPT = (
    re.search(r"^stabilize_flashinfer_jit_paths\(\) \{\n.*?^\}", SOURCE, re.M | re.S)[0]
    + """
mark_step_done() { :; }
python3() {
    case "$2" in
        *apache-tvm-ffi*) echo 0.1.9 ;;
        *flashinfer*) echo "$VENV/flashinfer/data" ;;
        *tvm_ffi*) echo "$VENV/tvm_ffi/include" ;;
    esac
}
stabilize_flashinfer_jit_paths
"""
)
PACKAGE_FILES = (
    "flashinfer/data/csrc/a.cu",
    "flashinfer/data/include/b.h",
    "tvm_ffi/include/tvm/ffi.h",
)


@unittest.skipUnless(shutil.which("flock"), "needs flock(1) from util-linux")
class TestFlashInferStableSource(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.cache = self.tmp / "cache"
        self.stable = self.cache / "flashinfer/_stable_src-0.7.8-tvm-ffi-0.1.9"
        self.jobs = 0

    def start_job(self):
        self.jobs += 1
        venv = self.tmp / f"venv{self.jobs}"
        for rel in PACKAGE_FILES:
            (venv / rel).parent.mkdir(parents=True, exist_ok=True)
            (venv / rel).write_text(rel)
        env = dict(
            os.environ,
            USE_VENV="1",
            FLASHINFER_PYTHON_REQUIRED="0.7.8",
            CI_CACHE_DIR=str(self.cache),
            VENV=str(venv),
        )
        proc = subprocess.Popen(
            ["bash", "-euo", "pipefail", "-c", SCRIPT],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return venv, proc

    def finish_job(self, venv, proc):
        out, _ = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 0, out)
        # The venv's packaged sources now point into the shared stable copy.
        self.assertEqual(
            os.readlink(venv / "flashinfer/data"), f"{self.stable}/flashinfer-data"
        )
        self.assertEqual(
            os.readlink(venv / "tvm_ffi/include"), f"{self.stable}/tvm-ffi-include"
        )
        for rel in PACKAGE_FILES:
            self.assertEqual((venv / rel).read_text(), rel)
        self.assertEqual(list(self.cache.rglob("*.tmp.*")), [])
        return out

    def run_job(self):
        return self.finish_job(*self.start_job())

    def test_publish_then_reuse(self):
        self.assertIn("Published flashinfer source files", self.run_job())
        inode = (self.stable / "flashinfer-data/csrc/a.cu").stat().st_ino
        self.assertIn("Stable flashinfer source path up to date", self.run_job())
        self.assertEqual(
            (self.stable / "flashinfer-data/csrc/a.cu").stat().st_ino, inode
        )

    def check_repair_in_place(self, missing):
        self.run_job()
        kept = (self.stable, self.stable / "flashinfer-data/include/b.h")
        inodes = [path.stat().st_ino for path in kept]
        if (self.stable / missing).is_dir():
            shutil.rmtree(self.stable / missing)
        else:
            (self.stable / missing).unlink()
        self.assertIn("Restored missing flashinfer source files", self.run_job())
        self.assertTrue((self.stable / missing).exists())
        # Other jobs may be compiling through their symlinks: the directory and
        # the files it already had must stay the same, not be replaced.
        self.assertEqual([path.stat().st_ino for path in kept], inodes)

    def test_repair_missing_file_in_place(self):
        self.check_repair_in_place("flashinfer-data/csrc/a.cu")

    def test_repair_missing_tvm_ffi_include_in_place(self):
        self.check_repair_in_place("tvm-ffi-include")

    def test_repair_missing_tvm_ffi_header_in_place(self):
        self.check_repair_in_place("tvm-ffi-include/tvm/ffi.h")

    def test_waits_for_host_lock(self):
        lock = self.cache / "sglang-ci/flashinfer-stable-src.lock"
        lock.parent.mkdir(parents=True)
        with open(lock, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            venv, proc = self.start_job()
            time.sleep(1)
            self.assertIsNone(proc.poll(), "job did not wait for the held lock")
            self.assertFalse(self.stable.exists())
        self.assertIn("Published flashinfer source files", self.finish_job(venv, proc))


if __name__ == "__main__":
    unittest.main()
