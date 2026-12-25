import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestAntiPatternsLint(unittest.TestCase):
    def test_pending_merge_counts_only_changes_outside_main(self):
        """Fetching the incoming main tip must clear only the upstream increase."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        script = Path("scripts/lint/check_test_anti_patterns.py")
        (root / script.parent).mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[2] / script, root / script)

        def git(*args):
            subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)

        def check(expected):
            result = subprocess.run(
                [sys.executable, script],
                cwd=root,
                env={**os.environ, "GITHUB_ACTIONS": ""},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            if expected:
                self.assertIn("raises `__new__` constructor bypasses", result.stdout)

        git("init", "-b", "main")
        git("config", "--local", "user.name", "Test")
        git("config", "--local", "user.email", "test@example.com")
        git("config", "--local", "commit.gpgsign", "false")
        git("commit", "--allow-empty", "-m", "base")
        git("update-ref", "refs/remotes/origin/main", "HEAD")
        test = root / "test/registered/test_example.py"
        test.parent.mkdir(parents=True)
        call = "item = object.__new__(Item)\n"
        test.write_text(call)
        git("add", "test")
        git("commit", "-m", "incoming change")
        git("switch", "-c", "topic", "HEAD^")
        git("commit", "--allow-empty", "-m", "topic work")
        git("merge", "--no-commit", "main")

        check(1)
        git("update-ref", "refs/remotes/upstream/main", "main")
        check(0)
        test.write_text(call * 2)
        check(1)


if __name__ == "__main__":
    unittest.main()
