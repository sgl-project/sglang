"""Round-trip a catalog through the SID trie exporter and model loader."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import PretrainedConfig

from sglang.srt.beam_search.trie_config import (
    TRIE_OUTPUT_HEAD_FILENAME,
    discover_trie_output_head_config,
)
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

EXPORTER = Path(__file__).resolve().parents[4] / "examples/runtime/export_sid_trie.py"


class TestSIDTrieExport(CustomTestCase):
    @staticmethod
    def export(catalog, directory):
        return subprocess.run(
            [
                sys.executable,
                str(EXPORTER),
                str(catalog),
                str(directory),
                "--token-start",
                "20",
                "--codebook-size",
                "3",
            ],
            capture_output=True,
            text=True,
        )

    def test_exported_catalog_loads_with_the_original_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            catalog = directory / "catalog.csv"
            catalog.write_text(
                "2,1,0\n0,2,2\n\n0,2,0\n2,1,0\n0,0,2\n",
                encoding="utf-8-sig",
            )
            result = self.export(catalog, directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            config = discover_trie_output_head_config(
                PretrainedConfig(beam_trie_output_head=True),
                str(directory),
                vocab_size=29,
                is_draft_model=False,
            )
            self.assertEqual(config.token_end, 29)
            trie = BeamTrieConstraint.load(config, "cpu")

        self.assertEqual(trie.level_cardinalities, (2, 3, 4))
        self.assertEqual(
            trie.valid_child_mask(torch.tensor([[0], [2]]), depth=1).tolist(),
            [[True, False, True], [False, True, False]],
        )
        self.assertEqual(
            trie.valid_child_mask(
                torch.tensor([[0, 0], [0, 2], [2, 1]]), depth=2
            ).tolist(),
            [[False, False, True], [True, False, True], [True, False, False]],
        )

    def test_rejects_an_out_of_range_code(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            catalog = directory / "catalog.csv"
            catalog.write_text("0,3,1\n")
            result = self.export(catalog, directory)

            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("Line 1 has a code outside [0, 3)", result.stderr)
            self.assertFalse((directory / TRIE_OUTPUT_HEAD_FILENAME).exists())

    def test_rejects_an_existing_catalog_before_reading_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            output = directory / TRIE_OUTPUT_HEAD_FILENAME
            output.write_bytes(b"existing catalog")
            result = self.export(directory / "missing.csv", directory)

            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("Catalog already exists", result.stderr)
            self.assertEqual(output.read_bytes(), b"existing catalog")


if __name__ == "__main__":
    unittest.main()
