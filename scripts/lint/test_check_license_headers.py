# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECKER = Path(__file__).resolve().with_name("check_license_headers.py")
HEADER = "// SPDX-License-Identifier: Apache-2.0\n"
NOTICE = "// Original license: TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT\n"


class LicenseHeadersTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def check(self, *args, status=0):
        result = subprocess.run(
            [sys.executable, str(CHECKER), *args],
            cwd=self.root,
            capture_output=True,
            check=False,
            text=True,
        )
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result.stdout

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, check=True)

    def test_licenses_and_attribution(self):
        for license_id in ("Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"):
            (self.root / "x.py").write_text(
                f"# SPDX-License-Identifier: {license_id}\n# Copyright 2026 Example Author\n"
            )
            self.check("x.py")
        for license_id in ("MPL-2.0", "GPL-3.0-only", "LicenseRef-NvidiaProprietary"):
            (self.root / "x.cpp").write_text(
                HEADER + "\n" * 30 + f"// SPDX-License-Identifier: {license_id}\n"
            )
            self.assertIn("unapproved", self.check("x.cpp", status=1))

    def test_header_window(self):
        (self.root / "x.rs").write_text("\n" * 30 + HEADER)
        self.assertIn("missing", self.check("x.rs", status=1))
        (self.root / "x.rs").write_text("")
        self.check("x.rs")

    def test_same_path_only(self):
        self.git("init", "-q")
        old = self.root / "old.cpp"
        old.write_text(HEADER + NOTICE)
        self.git("add", ".")
        self.git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "baseline",
        )
        old.write_text(HEADER + NOTICE + "int x;\n")
        self.check("old.cpp")
        old.write_text(HEADER + NOTICE * 2)
        self.assertIn("restrictive", self.check("old.cpp", status=1))
        old.write_text(HEADER + NOTICE + "int x;\n")
        new = self.root / "python/sglang/multimodal_gen/csrc/copy.cpp"
        new.parent.mkdir(parents=True)
        new.write_text(HEADER + "\n" * 40 + NOTICE)
        (self.root / "kernel.mu").write_text(HEADER + "/* PROPRIETARY to Vendor */\n")
        self.git("add", ".")
        self.git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "copy",
        )
        report = self.check("--diff", "HEAD~1", status=1)
        self.assertIn("copy.cpp", report)
        self.assertIn("kernel.mu", report)
        self.assertNotIn("old.cpp", report)
        self.assertIn("old.cpp", self.check("--all", status=1))


if __name__ == "__main__":
    unittest.main()
