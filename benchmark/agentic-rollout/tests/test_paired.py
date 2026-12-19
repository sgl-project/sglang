"""Paired analysis uses CPU-only synthetic recordings."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / "comparison.png"
        self.args = dict(seed=1, tokenizer="local", conversations=2, turns=2)
        self.manifest = dict(
            status="completed",
            script_sha256="same",
            server_info={"model_path": "local"},
            arguments=self.args,
        )
        self.rows = [
            dict(conversation=i, turn=j, rank=0, ttft_s=i + j)
            for i in range(2)
            for j in range(2)
        ]

    def test_group_by_conversation(self):
        _, values = paired.sample(self.manifest, self.rows[::-1])
        self.assertEqual(values, [0.5, 1.5])

    def test_incomplete_recordings(self):
        for rows in [
            self.rows[:3],
            self.rows[:2] * 2,
            [dict(r, ttft_s=float("nan")) for r in self.rows],
            [dict(r, error="bad") for r in self.rows],
        ]:
            self.assertIsNone(paired.sample(self.manifest, rows))
        self.manifest["status"] = "failed"
        self.assertIsNone(paired.sample(self.manifest, self.rows))

    @patch("paired.shutil.which", return_value=None)
    def test_diagnostics_and_single_run_need_no_binary(self, which):
        first = paired.sample(self.manifest, self.rows)
        paired.compare([first], self.out)
        self.assertFalse(self.out.with_suffix(".ttft.zip").exists())
        self.args["seed"] = 2
        paired.compare([first, paired.sample(self.manifest, self.rows)], self.out)
        with ZipFile(self.out.with_suffix(".ttft.zip")) as archive:
            self.assertIn(b"Skipping", archive.read("report.txt"))
        paired.compare([first] * 9, self.out)
        which.assert_not_called()

    @patch("paired.shutil.which", return_value=None)
    def test_missing_dependency(self, _):
        first = paired.sample(self.manifest, self.rows)
        with self.assertRaisesRegex(RuntimeError, "Throng 0.5.20"):
            paired.compare([first, first], self.out)

    @unittest.skipUnless(shutil.which("throng"), "requires Throng 0.5.20")
    def test_replay_after_extraction(self):
        first = paired.sample(self.manifest, self.rows)
        self.args["mode"] = "streaming"
        second = paired.sample(self.manifest, [dict(r, ttft_s=0.1) for r in self.rows])
        text = paired.compare([first, second], self.out)
        self.assertIn("run0 (baseline)", text)
        self.assertIn("run1: -900.00 ms (n=2", text)
        with ZipFile(self.out.with_suffix(".ttft.zip")) as archive:
            archive.extractall(self.temp.name)
        record = next(self.out.parent.glob(".throng/decide/ttft/decisions/*.json"))
        self.assertEqual(json.loads(record.read_text())["inputs"]["evidence_count"], 4)
        subprocess.run(
            ["throng", "decide", "replay", "ttft", record.stem],
            cwd=self.temp.name,
            check=True,
        )
