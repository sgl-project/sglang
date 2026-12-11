"""Tests for detect_xpu_sensitive_changes.py; needs no XPU.

Run: python3 -m unittest scripts/ci/xpu/test_detect_xpu_sensitive_changes.py
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from detect_xpu_sensitive_changes import xpu_sensitive_files  # noqa: E402


class XpuSensitiveFilesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, rel, text):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return rel

    def check(self, paths):
        return xpu_sensitive_files(paths, self.root)

    def test_shared_file_with_xpu_branch(self):
        rel = self.write(
            "python/sglang/srt/layers/quantization/fp8.py",
            "from sglang.srt.utils import is_xpu\n_is_xpu = is_xpu()\n",
        )
        self.assertEqual(self.check([rel]), [rel])

    def test_torch_xpu_and_backend_name_count(self):
        a = self.write("python/sglang/srt/a.py", "torch.xpu.synchronize()\n")
        b = self.write("python/sglang/srt/b.py", "if backend == 'intel_xpu':\n")
        self.assertEqual(self.check([a, b]), [a, b])

    def test_shared_file_without_xpu_branch(self):
        rel = self.write("python/sglang/srt/models/llama.py", "import torch\n")
        self.assertEqual(self.check([rel]), [])

    def test_similar_names_do_not_match(self):
        rel = self.write("python/sglang/srt/c.py", "this_is_xpux = 1\nnot_is_xpu_x()\n")
        self.assertEqual(self.check([rel]), [])

    def test_xpu_only_paths_count_without_reading(self):
        paths = [
            "python/sglang/srt/hardware_backend/xpu/graph_runner/new.py",
            "python/sglang/srt/layers/attention/xpu_backend.py",
            "python/pyproject_xpu.toml",
        ]
        self.assertEqual(self.check(paths), paths)

    def test_new_deleted_test_and_out_of_package_files_ignored(self):
        test = self.write("python/sglang/test/t.py", "is_xpu()\n")
        doc = self.write("docs/xpu.md", "is_xpu()\n")
        new = "python/sglang/srt/brand_new.py"
        self.assertEqual(self.check([test, doc, new]), [])

    def test_cli_prints_true_or_false(self):
        script = HERE / "detect_xpu_sensitive_changes.py"
        run = lambda files: subprocess.run(
            [sys.executable, str(script), json.dumps(files)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        self.assertEqual(run(["python/pyproject_xpu.toml"]), "true")
        self.assertEqual(run(["README.md"]), "false")
        self.assertEqual(run([]), "false")


if __name__ == "__main__":
    unittest.main()
