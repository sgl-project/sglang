"""Opt-in real-GPU FULL or BREAKABLE prefill hot-reload test.

This executes only when SGLANG_FORWARD_HOT_RELOAD_TEST_PREFILL=1, with the
backend named by --cuda-graph-backend-prefill in the server args. It should
run on an isolated engine with a supported model/backend and only after the
correctness and allocator implications are understood.

The candidate's layer forward adds valid matmuls on prefill (EXTEND) only and
logs, with its rank, only when it runs eagerly or is being captured: every rank
must log a captured EXTEND call, and a replayed candidate graph makes a prefill
slower by about that work without logging. One candidate instead raises a
Python exception while one prefill shape is captured, so every rank rolls back.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import tempfile
import time
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_PREFILL") != "1",
    reason="experimental GPU BREAKABLE test requires explicit opt-in",
)

SAMPLING = {"temperature": 0, "max_new_tokens": 8}
ONE_TOKEN = {"temperature": 0, "max_new_tokens": 1}
MODEL = os.environ.get(
    "SGLANG_FORWARD_HOT_RELOAD_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"
)
ARGS = os.environ.get(
    "SGLANG_FORWARD_HOT_RELOAD_TEST_SERVER_ARGS",
    '["--cuda-graph-backend-prefill","breakable"]',
)
CYCLES = int(os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_CYCLES", "3"))
MEMORY_SLACK_BYTES = int(
    os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_MEM_SLACK_BYTES", str(2 << 30))
)
PROMPTS = [
    "The capital of France is",
    "Count from one to ten",
]
WORK_N, WORK_K = 4096, 128

CANDIDATE = """
import functools
import torch
import torch.distributed as dist

LOG = {log!r}
N, K = {n}, {k}
# Capturing this many prefill tokens raises; 0 never does.
RAISE_AT = {raise_at}

def _mode(args, kwargs):
    for value in list(args) + list(kwargs.values()):
        mode = getattr(value, "forward_mode", None)
        if mode is not None:
            return getattr(mode, "name", str(mode))
    return "NONE"

def make_forward(original):
    @functools.wraps(original)
    def forward(*args, **kwargs):
        return original(*args, **kwargs)
    return forward

def make_layer_forward(original):
    a = torch.full((N, N), 1e-3, device="cuda", dtype=torch.bfloat16)

    @functools.wraps(original)
    def forward(input_ids, *args, **kwargs):
        mode = _mode(args, kwargs)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and mode == "EXTEND" and input_ids.shape[0] == RAISE_AT:
            raise RuntimeError("the candidate refuses this capture")
        kind = "capture" if capturing else "eager"
        rank = dist.get_rank() if dist.is_initialized() else 0
        with open(LOG, "a") as f:
            f.write(f"{{kind}} {{mode}} {{rank}}\\n")
        if mode in ("EXTEND", "MIXED"):
            for _ in range(K):
                torch.matmul(a, a)
        return original(input_ids, *args, **kwargs)
    return forward
"""


def _free_gpu_bytes(engine):
    import torch

    args = engine.server_args
    return [
        torch.cuda.mem_get_info(args.base_gpu_id + rank * args.gpu_id_step)[0]
        for rank in range(args.tp_size)
    ]


def _generate(engine):
    answers = []
    for prompt in PROMPTS:
        engine.flush_cache()
        answers.append(engine.generate(prompt, SAMPLING)["text"])
    return answers


def _prefill_ms(engine, reps=5):
    samples = []
    for _ in range(reps):
        for prompt in PROMPTS:
            engine.flush_cache()
            started = time.perf_counter()
            engine.generate(prompt, ONE_TOKEN)
            samples.append((time.perf_counter() - started) * 1000)
    return statistics.median(samples)


def _work_ms():
    """The candidate's added prefill work, timed on this process's GPU."""
    import torch

    a = torch.full((WORK_N, WORK_N), 1e-3, device="cuda", dtype=torch.bfloat16)
    for _ in range(4):
        torch.matmul(a, a)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(WORK_K):
        torch.matmul(a, a)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def _lines(log):
    return (
        [line.split() for line in log.read_text().split("\n") if line]
        if log.exists()
        else []
    )


@unittest.skipUnless(
    os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_PREFILL") == "1",
    "experimental GPU test not enabled",
)
class TestPrefillEndToEnd(unittest.TestCase):
    """One engine for every case; each case leaves the original forward serving."""

    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires a CUDA/HIP GPU")
        os.environ["SGLANG_FORWARD_HOT_RELOAD"] = "1"
        import sglang as sgl
        from sglang.srt.server_args import prepare_server_args

        cls.tmp = tempfile.TemporaryDirectory()
        cls.log = Path(cls.tmp.name) / "calls.log"
        args = ["--model-path", MODEL, *json.loads(ARGS)]
        cls.backend = args[args.index("--cuda-graph-backend-prefill") + 1]
        cls.engine = sgl.Engine(server_args=prepare_server_args(args))
        # Some models do not repeat their greedy tokens between runs of the
        # unmodified engine; then only the other checks apply.
        cls.baseline = _generate(cls.engine)
        cls.reproducible = all(_generate(cls.engine) == cls.baseline for _ in range(3))
        print("bcg_baseline", json.dumps({"reproducible": cls.reproducible}))
        _prefill_ms(cls.engine, reps=2)
        cls.base_ms = _prefill_ms(cls.engine)
        cls.work_ms = _work_ms()

    @classmethod
    def tearDownClass(cls):
        cls.engine.shutdown()
        cls.tmp.cleanup()

    def _candidate(self, *, raise_at=0):
        path = Path(self.tmp.name) / f"candidate-{raise_at}.py"
        source = CANDIDATE.format(
            log=str(self.log), n=WORK_N, k=WORK_K, raise_at=raise_at
        )
        path.write_text(source)
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def _launch_prefill_tokens(self):
        from sglang_forward_hot_reload import restore_forward

        # With the original forward active, a restore only reports.
        return restore_forward(self.engine)["prefill_tokens"]

    def _check_tokens(self, when):
        answers = _generate(self.engine)
        if self.reproducible:
            self.assertEqual(answers, self.baseline, when)
        else:
            self.assertTrue(all(answers), when)

    def _check_every_rank_captured(self, since, result):
        ranks = {
            int(rank)
            for kind, mode, rank in _lines(self.log)[since:]
            if kind == "capture" and mode == "EXTEND"
        }
        self.assertEqual(
            ranks,
            set(range(len(result["calls"]))),
            "a rank's prefill graph did not capture the layer candidate",
        )
        self.assertTrue(
            all(rank["layer_capture"] > 0 for rank in result["calls"]),
            result["calls"],
        )

    def _check_candidate_replays(self, when):
        since = len(_lines(self.log))
        swapped_ms = _prefill_ms(self.engine)
        eager = [
            line
            for line in _lines(self.log)[since:]
            if line[0] == "eager" and line[1] in ("EXTEND", "MIXED")
        ]
        self.assertEqual(eager, [], f"{when}: prefill ran the candidate eagerly")
        self.assertGreater(
            swapped_ms - self.base_ms,
            0.5 * self.work_ms,
            f"{when}: prefill did not replay the recaptured candidate graph",
        )
        self._check_tokens(when)
        return swapped_ms

    def _check_original(self, when):
        since = len(_lines(self.log))
        restored_ms = _prefill_ms(self.engine)
        self.assertEqual(
            _lines(self.log)[since:], [], f"{when}: the candidate still runs"
        )
        self.assertLess(
            restored_ms - self.base_ms,
            0.5 * self.work_ms,
            f"{when}: prefill still replays the candidate",
        )
        self._check_tokens(when)
        return restored_ms

    def test_swap_and_restore_cycles(self):
        from sglang_forward_hot_reload import hot_reload_forward, restore_forward

        path, digest = self._candidate()
        self.addCleanup(restore_forward, self.engine)
        free_after_restore = []
        for cycle in range(CYCLES):
            since = len(_lines(self.log))
            result = hot_reload_forward(self.engine, str(path), prefill_graphs=True)
            self.assertEqual(result["active"], digest)
            self.assertEqual(result["prefill_backend"], self.backend)
            self.assertIn(result["custom_ar_capture"], (None, "copy_in"))
            self._check_every_rank_captured(since, result)
            swapped_ms = self._check_candidate_replays(f"cycle {cycle}, candidate")

            self.assertEqual(restore_forward(self.engine)["active"], "original")
            restored_ms = self._check_original(f"cycle {cycle}, restored")
            free_now = _free_gpu_bytes(self.engine)
            free_after_restore.append(free_now)
            print(
                "bcg_cycle",
                json.dumps(
                    {
                        "cycle": cycle,
                        "capture_s": result["capture_s"],
                        "custom_ar_capture": result["custom_ar_capture"],
                        "prefill_ms": [
                            round(self.base_ms, 2),
                            round(swapped_ms, 2),
                            round(restored_ms, 2),
                        ],
                        "work_ms": round(self.work_ms, 2),
                        "free_gib": [round(x / 2**30, 3) for x in free_now],
                    }
                ),
            )

        # Guard against progressive VRAM loss after the first warm cycle.
        for i, first in enumerate(free_after_restore[0]):
            self.assertGreaterEqual(
                min(row[i] for row in free_after_restore),
                first - MEMORY_SLACK_BYTES,
                "GPU memory declined across prefill recapture cycles",
            )

    def test_recapture_shapes_hold_for_the_swap_and_the_restore(self):
        from sglang_forward_hot_reload import (
            hot_reload_forward,
            restore_forward,
            set_recapture_shapes,
        )

        launch = self._launch_prefill_tokens()
        # SGLang replays a prefill graph padded to at most twice its token
        # count, so the prompts' launch counts stay in the subset.
        subset = launch[:3]
        changed = [True]

        def put_back():
            if changed[0]:
                restore_forward(self.engine)
                set_recapture_shapes(self.engine)

        self.addCleanup(put_back)
        shaped = set_recapture_shapes(self.engine, prefill_tokens=subset)
        self.assertEqual(shaped["prefill_tokens"], subset)
        self._check_original("original at the subset")

        path, _ = self._candidate()
        since = len(_lines(self.log))
        result = hot_reload_forward(self.engine, str(path), prefill_graphs=True)
        self.assertEqual(result["prefill_tokens"], subset)
        self._check_every_rank_captured(since, result)
        self._check_candidate_replays("candidate at the subset")
        self.assertEqual(restore_forward(self.engine)["prefill_tokens"], subset)
        self._check_original("restored at the subset")

        back = set_recapture_shapes(self.engine)
        changed[0] = False
        self.assertEqual(back["prefill_tokens"], launch)
        self._check_original("back at the launch shapes")
        print(
            "bcg_shapes",
            json.dumps(
                {
                    "launch": len(launch),
                    "subset": subset,
                    "capture_s": [
                        shaped["capture_s"],
                        result["capture_s"],
                        back["capture_s"],
                    ],
                }
            ),
        )

    def test_a_capture_raising_on_one_shape_rolls_back_every_rank(self):
        """A layer candidate raising while a prefill shape after the first is
        captured leaves every rank on the original forward and its graphs."""
        from sglang_forward_hot_reload import hot_reload_forward

        launch = self._launch_prefill_tokens()
        path, _ = self._candidate(raise_at=launch[len(launch) // 2])
        free_before = _free_gpu_bytes(self.engine)
        with self.assertRaisesRegex(RuntimeError, "kept the previous forward"):
            hot_reload_forward(self.engine, str(path), prefill_graphs=True)
        self._check_original("after a rejected capture")
        free_after = _free_gpu_bytes(self.engine)
        for before, after in zip(free_before, free_after):
            self.assertGreaterEqual(
                after,
                before - MEMORY_SLACK_BYTES,
                "a rejected capture kept GPU memory",
            )
        print(
            "bcg_rollback",
            json.dumps(
                {
                    "free_gib": [
                        [round(x / 2**30, 3) for x in free_before],
                        [round(x / 2**30, 3) for x in free_after],
                    ]
                }
            ),
        )

    def test_a_file_that_does_not_match_its_digest_is_refused(self):
        from sglang_forward_hot_reload import hot_reload_forward

        path, _ = self._candidate()
        with self.assertRaisesRegex(RuntimeError, "sha256"):
            hot_reload_forward(
                self.engine, str(path), sha256="0" * 64, prefill_graphs=True
            )
        self._check_tokens("after a refused candidate")
