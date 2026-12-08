"""Round-trip a catalog through the SID trie exporter and model loader."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import PretrainedConfig

from sglang.srt.beam_search.trie_config import discover_trie_output_head_config
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

EXPORTER = Path(__file__).resolve().parents[4] / "examples/runtime/export_sid_trie.py"


class TestSIDTrieExport(CustomTestCase):
    def test_exported_catalog_loads_with_the_original_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            catalog = directory / "catalog.csv"
            catalog.write_text("2,1,0\n0,2,2\n0,2,0\n2,1,0\n0,0,2\n")
            subprocess.run(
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
                check=True,
            )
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
            trie.valid_child_mask(torch.tensor([[0, 0], [0, 2], [2, 1]]), 2).tolist(),
            [[False, False, True], [True, False, True], [True, False, False]],
        )


if __name__ == "__main__":
    unittest.main()
