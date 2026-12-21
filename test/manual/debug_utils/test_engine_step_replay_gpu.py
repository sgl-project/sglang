"""Record real Qwen3 batches and replay them on the same CUDA device."""

import os
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import requests

from sglang.srt.debug_utils.replay_engine_step import load_steps, records, replay
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

MODEL = os.getenv("SGLANG_SNAPSHOT_TEST_MODEL", "Qwen/Qwen3-8B")


@contextmanager
def server(path, chunk_size=-1):
    proc = popen_launch_server(
        MODEL,
        DEFAULT_URL_FOR_TEST,
        DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=[
            "--engine-step-trace",
            str(path),
            "--chunked-prefill-size",
            str(chunk_size),
            "--max-prefill-tokens",
            "32768",
            "--cuda-graph-bs-decode",
            "1",
            "2",
            "4",
        ],
    )
    try:
        yield
    finally:
        terminate_and_kill_process_tree(proc)


def generate(name, prompts, output_lens=None, temperature=0):
    rids = [f"{name}-{i}" for i in range(len(prompts))]
    response = requests.post(
        DEFAULT_URL_FOR_TEST + "/generate",
        json={
            "rid": rids,
            "input_ids": prompts,
            "sampling_params": [
                {"temperature": temperature, "max_new_tokens": n, "ignore_eos": True}
                for n in (output_lens or [32] * len(prompts))
            ],
        },
        timeout=180,
    )
    response.raise_for_status()
    return rids, response.json()


class TestEngineStepReplay(CustomTestCase):
    def test_replay(self):
        rng = random.Random(42)

        def prompts(*lengths):
            return [rng.choices(range(1000, 20000), k=n) for n in lengths]

        with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
            path = Path(tmp) / "steps.jsonl"
            chunks = Path(tmp) / "chunks.jsonl"
            with server(path):
                cold = generate("cold", prompts(128, 512, 2048))
                ids = prompts(4096, 2048, 512)
                generate("warm", [ids[0][:4000], ids[1][:1024]], [1, 1])
                cached = generate("cached", ids)
                long = generate("long", prompts(4096, 4096, 4096, 4096))
                sampled = generate("sampled", prompts(128, 512, 2048), temperature=0.8)
                shrinking = generate(
                    "shrink", prompts(256, 256, 256, 256), [8, 16, 24, 32]
                )

            with server(chunks, chunk_size=1024):
                chunked = generate("chunk", prompts(2304))

            targets = []

            def select(case, lengths, *, prefixes=None, generated=0, start=0):
                rids, outputs = case
                rids, outputs = rids[start:], outputs[start:]
                mode = "EXTEND" if prefixes is not None else "DECODE"
                seq_lens = [n + generated for n in lengths]
                row = next(
                    (
                        r
                        for r in records(path)
                        if r.get("mode") == mode
                        and r["rids"] == rids
                        and r["seq_lens"] == seq_lens
                    ),
                    None,
                )
                self.assertIsNotNone(row, (rids, seq_lens))
                if prefixes is not None:
                    self.assertEqual(
                        [o["meta_info"]["cached_tokens"] for o in outputs], prefixes
                    )
                    self.assertEqual(row["prefix_lens"], prefixes)
                else:
                    self.assertEqual(
                        row["graph_size"], {1: 1, 2: 2, 3: 4, 4: 4}[len(rids)]
                    )
                self.assertEqual(
                    row["tokens"], [o["output_ids"][generated] for o in outputs]
                )
                targets.append(row["step"])
                return row["step"]

            select(cold, [128, 512, 2048], prefixes=[0, 0, 0])
            select(cached, [4096, 2048, 512], prefixes=[4000, 1024, 0])
            for n in range(9, 19):
                select(long, [4096] * 4, generated=n)
            padded = select(cold, [128, 512, 2048], generated=16)
            random_step = select(sampled, [128, 512, 2048], generated=16)
            for i, n in enumerate([4, 12, 20, 28]):
                select(shrinking, [256] * (4 - i), generated=n, start=i)

            steps = load_steps(path, targets)
            sample = steps[targets.index(random_step)]
            self.assertEqual(
                [ids[-1] for ids in sample.histories],
                [o["output_ids"][15] for o in sampled[1]],
            )
            expected = ["TOKEN_MATCH"] * len(steps)
            expected[targets.index(random_step)] = "FORWARD_ONLY"

            chunk_ids = [
                r["step"]
                for r in records(chunks)
                if r.get("mode") == "EXTEND" and r["rids"] == chunked[0]
            ]
            parts = load_steps(chunks, chunk_ids)
            self.assertEqual(
                [(s.prefix_lens, s.seq_lens) for s in parts],
                [([0], [1024]), ([1024], [2048]), ([2048], [2304])],
            )
            self.assertEqual(parts[-1].tokens, [chunked[1][0]["output_ids"][0]])
            steps.extend(parts)
            expected.extend(["FORWARD_ONLY", "FORWARD_ONLY", "TOKEN_MATCH"])

            # Run eager in a fresh process so it never captures graphs.
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sglang.srt.debug_utils.replay_engine_step",
                    "--trace",
                    str(path),
                    "--step",
                    str(padded),
                    "--model-path",
                    MODEL,
                    "--force-eager",
                ],
                check=True,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            )
            self.assertEqual(replay(steps, MODEL, repeat=3), expected * 3)


if __name__ == "__main__":
    unittest.main()
