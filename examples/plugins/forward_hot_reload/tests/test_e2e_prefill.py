"""Opt-in real-GPU FULL or BREAKABLE prefill hot-reload smoke test.

This executes only when SGLANG_FORWARD_HOT_RELOAD_TEST_PREFILL=1, with the
backend named by --cuda-graph-backend-prefill in the server args. It should
run on an isolated engine with a supported model/backend and only after the
correctness and allocator implications are understood.

Whether prefill replays the recaptured graph is read from latency: the
candidate's layer forward adds valid matmuls on prefill (EXTEND) only and logs
only when it runs eagerly or is being captured, so a replayed candidate graph
makes a prefill slower by about that work without logging.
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

LOG = {log!r}
N, K = {n}, {k}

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
    def forward(*args, **kwargs):
        mode = _mode(args, kwargs)
        kind = "capture" if torch.cuda.is_current_stream_capturing() else "eager"
        with open(LOG, "a") as f:
            f.write(f"{{kind}} {{mode}}\\n")
        if mode in ("EXTEND", "MIXED"):
            for _ in range(K):
                torch.matmul(a, a)
        return original(*args, **kwargs)
    return forward
"""


def _free_gpu_bytes(engine):
    import torch

    args = engine.server_args
    start, step = getattr(args, "base_gpu_id", 0), getattr(args, "gpu_id_step", 1)
    return [
        torch.cuda.mem_get_info(start + rank * step)[0]
        for rank in range(getattr(args, "tp_size", 1))
    ]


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
        [line for line in log.read_text().split("\n") if line] if log.exists() else []
    )


@unittest.skipUnless(
    os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_PREFILL") == "1",
    "experimental GPU test not enabled",
)
class TestBreakablePrefillEndToEnd(unittest.TestCase):
    def test_breakable_swap_and_restore(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("requires a CUDA/HIP GPU")

        os.environ["SGLANG_FORWARD_HOT_RELOAD"] = "1"
        os.environ["SGLANG_FORWARD_HOT_RELOAD_EXPERIMENTAL_BREAKABLE"] = "1"
        from sglang_forward_hot_reload import hot_reload_forward, restore_forward

        import sglang as sgl
        from sglang.srt.server_args import prepare_server_args

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "calls.log"
            candidate = Path(tmp) / "candidate.py"
            candidate.write_text(CANDIDATE.format(log=str(log), n=WORK_N, k=WORK_K))
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            args = ["--model-path", MODEL, *json.loads(ARGS)]
            backend = args[args.index("--cuda-graph-backend-prefill") + 1]
            engine = sgl.Engine(server_args=prepare_server_args(args))
            try:

                def generate():
                    answers = []
                    for prompt in PROMPTS:
                        engine.flush_cache()
                        answers.append(engine.generate(prompt, SAMPLING)["text"])
                    return answers

                def prefill_ms(reps=5):
                    samples = []
                    for _ in range(reps):
                        for prompt in PROMPTS:
                            engine.flush_cache()
                            started = time.perf_counter()
                            engine.generate(prompt, ONE_TOKEN)
                            samples.append((time.perf_counter() - started) * 1000)
                    return statistics.median(samples)

                def eager_prefills(since):
                    return sum(
                        1
                        for line in _lines(log)[since:]
                        if line.startswith("eager ")
                        and line.endswith(("EXTEND", "MIXED"))
                    )

                # Some models do not repeat their greedy tokens between runs of
                # the unmodified engine; then only the other checks apply.
                baseline = generate()
                reproducible = all(generate() == baseline for _ in range(3))
                print("bcg_baseline", json.dumps({"reproducible": reproducible}))

                def check_tokens(when):
                    answers = generate()
                    if reproducible:
                        self.assertEqual(answers, baseline, when)
                    else:
                        self.assertTrue(all(answers), when)

                prefill_ms(2)
                base_ms = prefill_ms()
                work_ms = _work_ms()
                free_after_restore = []
                for cycle in range(CYCLES):
                    before = len(_lines(log))
                    result = hot_reload_forward(
                        engine, str(candidate), prefill_graphs=True
                    )
                    self.assertEqual(result["active"], digest)
                    self.assertEqual(result["prefill_backend"], backend)
                    self.assertIn(
                        result["custom_ar_capture"], (None, "copy_in", "registered")
                    )
                    self.assertTrue(
                        all(rank["capture"] > 0 for rank in result["calls"]),
                        result["calls"],
                    )
                    self.assertTrue(
                        any(
                            line.startswith("capture ") for line in _lines(log)[before:]
                        ),
                        "the candidate's layer forward was not captured",
                    )

                    since = len(_lines(log))
                    swapped_ms = prefill_ms()
                    self.assertEqual(
                        eager_prefills(since), 0, "prefill ran the candidate eagerly"
                    )
                    self.assertGreater(
                        swapped_ms - base_ms,
                        0.5 * work_ms,
                        "prefill did not replay the recaptured candidate graph",
                    )
                    check_tokens(f"cycle {cycle}, candidate")

                    restore = restore_forward(engine)
                    self.assertEqual(restore["active"], "original")
                    since = len(_lines(log))
                    restored_ms = prefill_ms()
                    self.assertEqual(
                        _lines(log)[since:], [], "the candidate ran after restore"
                    )
                    self.assertLess(
                        restored_ms - base_ms,
                        0.5 * work_ms,
                        "prefill still replays the candidate after restore",
                    )
                    check_tokens(f"cycle {cycle}, restored")

                    free_now = _free_gpu_bytes(engine)
                    free_after_restore.append(free_now)
                    print(
                        "bcg_cycle",
                        json.dumps(
                            {
                                "cycle": cycle,
                                "capture_s": result["capture_s"],
                                "custom_ar_capture": result["custom_ar_capture"],
                                "prefill_ms": [
                                    round(base_ms, 2),
                                    round(swapped_ms, 2),
                                    round(restored_ms, 2),
                                ],
                                "work_ms": round(work_ms, 2),
                                "free_gib": [round(x / 2**30, 3) for x in free_now],
                            }
                        ),
                    )

                # Guard against progressive VRAM loss after the first warm cycle.
                for i, first in enumerate(free_after_restore[0]):
                    self.assertGreaterEqual(
                        min(row[i] for row in free_after_restore),
                        first - MEMORY_SLACK_BYTES,
                        "GPU memory declined across BCG recapture cycles",
                    )

                # A wrong hash must be refused without graph modifications.
                with self.assertRaisesRegex(RuntimeError, "sha256"):
                    hot_reload_forward(
                        engine,
                        str(candidate),
                        sha256="0" * 64,
                        prefill_graphs=True,
                    )
                check_tokens("after a refused candidate")
            finally:
                engine.shutdown()
