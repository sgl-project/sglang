import tempfile
import unittest
from pathlib import Path

from hf_repo_scan import RepoIdScanner


class TestRepoIdScanner(unittest.TestCase):
    def scan_imported_helper(self, source):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kit = root / "python/sglang/test/kit.py"
            kit.parent.mkdir(parents=True)
            kit.write_text(source, encoding="utf-8")
            test = root / "test/registered/test_example.py"
            test.parent.mkdir(parents=True)
            test.write_text(
                "from sglang.test.kit import choose\nMODEL = choose()\n",
                encoding="utf-8",
            )
            scanner = RepoIdScanner(directory)
            ids = scanner.file_repo_ids(str(test.relative_to(root)))
            self.assertEqual(scanner.errors, {})
            return ids

    def test_helper_order_does_not_change_prefetch(self):
        # A test imports only the entry point. Moving its helpers below it
        # must not drop the model or pull in unrelated models from the kit.
        chain = [
            "def choose(): return default_model()\n",
            "def default_model(): return checkpoint()\n",
            "def checkpoint(): return 'org/checkpoint'\n",
        ]
        for order in (chain, chain[::-1]):
            with self.subTest(first=order[0]):
                source = "".join(order) + "def unused(): return 'org/unused'\n"
                self.assertEqual(self.scan_imported_helper(source), {"org/checkpoint"})

    def test_mutually_recursive_helpers(self):
        source = """
def choose(n=1):
    return other(n - 1) if n else "org/first"

def other(n):
    return choose(n - 1) if n else "org/second"
"""
        self.assertEqual(self.scan_imported_helper(source), {"org/first", "org/second"})


if __name__ == "__main__":
    unittest.main()
