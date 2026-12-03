"""Opt-in real-GPU BREAKABLE prefill hot-reload smoke test.

This executes only when SGLANG_FORWARD_HOT_RELOAD_TEST_PREFILL=1. It should
run on an isolated engine with a supported model/backend and only after the
correctness and allocator implications are understood.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_PREFILL") != "1",
    reason="experimental GPU BREAKABLE test requires explicit opt-in",
)

SAMPLING = {"temperature": 0, "max_new_tokens": 8}
MODEL = os.environ.get(
    "SGLANG_FORWARD_HOT_RELOAD_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"
)
ARGS = os.environ.get(
    "SGLANG_FORWARD_HOT_RELOAD_TEST_SERVER_ARGS",
    '["--cuda-graph-backend-prefill","breakable"]',
)
CYCLES = int(os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_CYCLES", "3"))
MEMORY_SLACK_BYTES = int(os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_MEM_SLACK_BYTES", str(2 << 30)))
PROMPTS = [
    "The capital of France is",
    "Count from one to ten",
]

CANDIDATE = '''
import functools
import torch

LOG = {log!r}

def make_forward(original):
    @functools.wraps(original)
    def forward(*args, **kwargs):
        return original(*args, **kwargs)
    return forward

def make_layer_forward(original):
    @functools.wraps(original)
    def forward(*args, **kwargs):
        with open(LOG, "a") as f:
            f.write("capture\\n" if torch.cuda.is_current_stream_capturing() else "eager\\n")
        return original(*args, **kwargs)
    return forward
'''


def _free_gpu_bytes(engine):
    import torch

    args = engine.server_args
    start, step = getattr(args, "base_gpu_id", 0), getattr(args, "gpu_id_step", 1)
    return [
        torch.cuda.mem_get_info(start + rank * step)[0]
        for rank in range(getattr(args, "tp_size", 1))
    ]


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
        import sglang as sgl
        from sglang.srt.server_args import prepare_server_args
        from sglang_forward_hot_reload import hot_reload_forward, restore_forward

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "prefill_captured.txt"
            candidate = Path(tmp) / "candidate.py"
            candidate.write_text(CANDIDATE.format(log=str(log)))
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            args = ["--model-path", MODEL, *json.loads(ARGS)]
            engine = sgl.Engine(server_args=prepare_server_args(args))
            try:
                def generate():
                    answers = []
                    for prompt in PROMPTS:
                        engine.flush_cache()
                        answers.append(engine.generate(prompt, SAMPLING)["text"])
                    return answers

                baseline = generate()
                assert baseline == generate(), "baseline generation not reproducible"
                free_after_restore = []
                for cycle in range(CYCLES):
                    before = log.read_text() if log.exists() else ""
                    result = hot_reload_forward(
                        engine, str(candidate), prefill_graphs=True
                    )
                    self.assertEqual(result["active"], digest)
                    self.assertEqual(result["prefill_backend"], "breakable")
                    after = log.read_text()
                    self.assertGreater(len(after), len(before))
                    self.assertEqual(generate(), baseline)
                    restore = restore_forward(engine)
                    self.assertEqual(restore["active"], "original")
                    self.assertEqual(generate(), baseline)
                    free_now = _free_gpu_bytes(engine)
                    free_after_restore.append(free_now)
                    print("bcg_cycle", json.dumps({
                        "cycle": cycle,
                        "capture_s": result["capture_s"],
                        "free_gib": [round(x / 2**30, 3) for x in free_now],
                    }))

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
                        engine, str(candidate), sha256="0" * 64,
                        prefill_graphs=True,
                    )
                self.assertEqual(generate(), baseline)
            finally:
                engine.shutdown()
