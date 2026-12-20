"""One GPU. Use SGLANG_SNAPSHOT_TEST_MODEL for a local MHA/GQA checkpoint."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import requests

from sglang.srt.debug_utils.engine_snapshot.storage import read_json, steps
from sglang.srt.utils import kill_process_tree
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)


class TestEngineSnapshotGPU(CustomTestCase):
    def test_eager(self):
        self.run_case(
            [
                "--disable-overlap-schedule",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--chunked-prefill-size",
                "128",
            ],
            "eager",
        )

    def test_overlap_and_graph(self):
        self.run_case(["--cuda-graph-bs-decode", "1", "2", "4"], "decode_graph")

    def run_case(self, flags, expected):
        with tempfile.TemporaryDirectory() as tmp:
            server = popen_launch_server(
                os.getenv("SGLANG_SNAPSHOT_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
                DEFAULT_URL_FOR_TEST,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=[
                    "--enable-engine-snapshot",
                    "--engine-snapshot-dir",
                    tmp,
                    "--engine-snapshot-steps",
                    "16",
                    "--max-total-tokens",
                    "4096",
                    "--max-running-requests",
                    "8",
                    "--context-length",
                    "2048",
                    *flags,
                ],
            )
            try:
                # Prime radix reuse and then submit distinct tails to a shared prefix.
                prefix = list(range(1000, 1192))
                for input_ids, sampling in [
                    (prefix, {"temperature": 0}),
                    (
                        [prefix + [token] for token in (1200, 1201, 1202)],
                        {"temperature": 0.8, "sampling_seed": 1234},
                    ),
                    (list(range(2000, 2032)), {"temperature": 0.8}),
                ]:
                    response = requests.post(
                        DEFAULT_URL_FOR_TEST + "/generate",
                        json={
                            "input_ids": input_ids,
                            "sampling_params": {
                                "max_new_tokens": 3,
                                "ignore_eos": True,
                                **sampling,
                            },
                        },
                        timeout=120,
                    )
                    response.raise_for_status()
            finally:
                kill_process_tree(server.pid)
                server.wait(timeout=60)

            (run,) = Path(tmp).glob("run-*")
            report = Path(tmp) / "report.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sglang.srt.debug_utils.engine_snapshot.replay",
                    "--snapshot-dir",
                    str(run),
                    "--repeat",
                    "2",
                    "--report",
                    str(report),
                ],
                check=True,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            )
            rows = read_json(report)
            self.assertEqual(len(rows), len(steps(run)))
            self.assertTrue(all(row["status"] == "PASS" for row in rows))
            self.assertTrue(
                any(
                    row["mode"] == "DECODE" and row["route"]["kind"] == expected
                    for row in rows
                )
            )
            self.assertTrue(any(row["token_rows"] == 0 for row in rows))
            batches = [read_json(step / "batch.json") for step in steps(run)]
            self.assertTrue(any(b["facts"]["all_greedy"] for b in batches))
            self.assertTrue(
                any("sampling.sampling_seeds" in b["devices"] for b in batches)
            )
            self.assertTrue(any((s / "base.safetensors").exists() for s in steps(run)))
            prefixes = [
                n
                for b in batches
                if b["batch"]["forward_mode"] == "EXTEND"
                for n in b["batch"]["extend_prefix_lens_cpu"]
            ]
            self.assertIn(0, prefixes)
            self.assertIn(len(prefix), prefixes)
            if expected == "eager":
                self.assertIn(128, prefixes)
            if expected == "decode_graph":
                self.assertTrue(
                    any(row["route"]["kind"] == "prefill_graph" for row in rows)
                )
                self.assertTrue(
                    any(
                        row["mode"] == "DECODE"
                        and row["batch_size"] == 3
                        and row["route"]["key"]["size"] == 4
                        for row in rows
                    )
                )


if __name__ == "__main__":
    unittest.main()
