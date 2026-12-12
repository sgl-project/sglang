"""End to end on GPUs: the plugin installed, a model (by default a small one on
one GPU), and candidates that log whether they run eagerly or are being captured
into a CUDA graph, or refuse to be captured.

Run:  pip install -e examples/plugins/forward_hot_reload
      python -m pytest examples/plugins/forward_hot_reload/tests/test_e2e.py -v -s

SGLANG_FORWARD_HOT_RELOAD_TEST_MODEL picks the model.
SGLANG_FORWARD_HOT_RELOAD_TEST_SERVER_ARGS, a JSON list of server arguments,
replaces the default engine settings; they must keep prefill eager.
SGLANG_FORWARD_HOT_RELOAD_TEST_CYCLES sets the number of repeated swaps.
"""

import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

SAMPLING = {"temperature": 0, "max_new_tokens": 8}
PROMPTS = [
    "The capital of France is",
    "Write the numbers from one to ten in words:",
    "A haiku about the ocean:",
]
MODEL = os.environ.get(
    "SGLANG_FORWARD_HOT_RELOAD_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"
)
SERVER_ARGS = os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_SERVER_ARGS")
CYCLES = int(os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_CYCLES", "3"))
# Free memory a device may lose over the repeated swaps, past the first one.
MEMORY_SLACK_BYTES = 1 << 30

TRACED = """
import functools

import torch

LOG = {log!r}


def make_forward(original):
    @functools.wraps(original)
    def forward(*args, **kwargs):
        with open(LOG, "a") as f:
            f.write("capture\\n" if torch.cuda.is_current_stream_capturing() else "eager\\n")
        return original(*args, **kwargs)

    return forward
"""

REFUSES_CAPTURE = """
import functools

import torch


def make_forward(original):
    @functools.wraps(original)
    def forward(*args, **kwargs):
        # Before any work, so the aborted capture holds no kernel or collective.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("this candidate cannot be captured")
        return original(*args, **kwargs)

    return forward
"""


def _have_sglang_and_a_gpu() -> bool:
    try:
        import torch

        import sglang  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _free_bytes(engine) -> list:
    """Free memory of the engine's devices, as the driver reports it."""
    import torch

    args = engine.server_args
    first, step = getattr(args, "base_gpu_id", 0), getattr(args, "gpu_id_step", 1)
    devices = [first + rank * step for rank in range(args.tp_size)]
    return [torch.cuda.mem_get_info(device)[0] for device in devices]


@unittest.skipUnless(_have_sglang_and_a_gpu(), "needs SGLang and a GPU")
class TestPluginEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Scheduler processes inherit the switch; the entry point reads it there.
        os.environ["SGLANG_FORWARD_HOT_RELOAD"] = "1"
        import sglang as sgl

        cls.dir = tempfile.TemporaryDirectory()
        cls.log = Path(cls.dir.name) / "calls.log"
        cls.candidate = Path(cls.dir.name) / "traced.py"
        cls.candidate.write_text(TRACED.format(log=str(cls.log)))
        # The same candidate under another digest, for a swap between candidates.
        cls.other = Path(cls.dir.name) / "traced_other.py"
        cls.other.write_text(TRACED.format(log=str(cls.log) + ".other"))
        cls.refuses = Path(cls.dir.name) / "refuses_capture.py"
        cls.refuses.write_text(REFUSES_CAPTURE)
        started = time.perf_counter()
        if SERVER_ARGS:
            from sglang.srt.server_args import prepare_server_args

            args = ["--model-path", MODEL, *json.loads(SERVER_ARGS)]
            cls.engine = sgl.Engine(server_args=prepare_server_args(args))
        else:
            cls.engine = sgl.Engine(
                model_path=MODEL,
                disable_prefill_cuda_graph=True,
                cuda_graph_max_bs_decode=4,
            )
        cls.startup_s = time.perf_counter() - started
        cls.baseline = cls.generate()
        # Some models do not repeat their greedy tokens on the same forward
        # (e.g. reductions whose order varies); there the tokens are not compared.
        again = cls.generate()
        cls.reproducible = again == cls.baseline
        if not cls.reproducible:
            print(
                f"greedy tokens differ on the original forward: {cls.baseline} {again}"
            )

    @classmethod
    def tearDownClass(cls):
        cls.engine.shutdown()
        cls.dir.cleanup()

    @classmethod
    def generate(cls):
        out = []
        for prompt in PROMPTS:
            # A swap flushes the KV cache; prefix-cache hits would change the
            # prefill path and, with it, greedy tokens. One request at a time
            # keeps the batch shapes the same from run to run.
            cls.engine.flush_cache()
            out.append(cls.engine.generate(prompt, SAMPLING)["text"])
        return out

    def setUp(self):
        from sglang_forward_hot_reload import restore_forward

        # A failed test must not leave its candidate serving the next one.
        self.addCleanup(restore_forward, self.engine)

    def assertServesBaseline(self):
        tokens = self.generate()
        if self.reproducible:
            self.assertEqual(tokens, self.baseline)

    def calls(self):
        if not self.log.exists():
            return {"capture": 0, "eager": 0}
        lines = self.log.read_text().split()
        return {kind: lines.count(kind) for kind in ("capture", "eager")}

    def test_a_swapped_forward_is_captured_and_serves_the_same_tokens(self):
        from sglang_forward_hot_reload import hot_reload_forward, restore_forward

        before = self.calls()

        started = time.perf_counter()
        out = hot_reload_forward(self.engine, str(self.candidate))
        switch_s = time.perf_counter() - started
        self.assertEqual(out["active"], _sha256(self.candidate))
        after_reload = self.calls()
        self.assertGreater(after_reload["capture"], before["capture"])

        self.assertServesBaseline()
        self.assertGreater(self.calls()["eager"], after_reload["eager"])

        back = restore_forward(self.engine)
        self.assertEqual(back["active"], "original")
        restored = self.calls()
        self.assertServesBaseline()
        self.assertEqual(self.calls(), restored)
        print(
            f"startup {self.startup_s:.1f} s, switch {switch_s:.2f} s "
            f"(recapture {out['capture_s']:.2f} s), reproducible {self.reproducible}"
        )

    def test_a_file_that_does_not_match_its_digest_is_refused(self):
        from sglang_forward_hot_reload import hot_reload_forward

        with self.assertRaisesRegex(RuntimeError, "does not match sha256"):
            hot_reload_forward(self.engine, str(self.candidate), sha256="0" * 64)
        self.assertServesBaseline()

    def test_a_candidate_that_cannot_be_captured_is_rolled_back(self):
        from sglang_forward_hot_reload import hot_reload_forward, restore_forward

        free_before = _free_bytes(self.engine)
        started = time.perf_counter()
        with self.assertRaisesRegex(RuntimeError, "kept the previous forward"):
            hot_reload_forward(self.engine, str(self.refuses))
        rollback_s = time.perf_counter() - started
        self.assertServesBaseline()
        # The engine still swaps and restores.
        out = hot_reload_forward(self.engine, str(self.candidate))
        self.assertEqual(out["active"], _sha256(self.candidate))
        self.assertServesBaseline()
        self.assertEqual(restore_forward(self.engine)["active"], "original")
        self.assertServesBaseline()
        free_after = _free_bytes(self.engine)
        print(
            "rollback",
            json.dumps(
                {
                    "rollback_s": round(rollback_s, 2),
                    "free_gib_before": [round(b / 2**30, 2) for b in free_before],
                    "free_gib_after": [round(b / 2**30, 2) for b in free_after],
                }
            ),
        )
        for before, after in zip(free_before, free_after):
            self.assertGreater(after, before - MEMORY_SLACK_BYTES)

    def test_repeated_swaps_keep_tokens_and_memory(self):
        from sglang_forward_hot_reload import hot_reload_forward, restore_forward

        free = []
        for cycle in range(CYCLES):
            row = {"cycle": cycle}
            started = time.perf_counter()
            self.assertEqual(
                hot_reload_forward(self.engine, str(self.candidate))["active"],
                _sha256(self.candidate),
            )
            row["to_candidate_s"] = round(time.perf_counter() - started, 2)
            self.assertServesBaseline()
            started = time.perf_counter()
            self.assertEqual(
                hot_reload_forward(self.engine, str(self.other))["active"],
                _sha256(self.other),
            )
            row["to_other_s"] = round(time.perf_counter() - started, 2)
            self.assertServesBaseline()
            started = time.perf_counter()
            self.assertEqual(restore_forward(self.engine)["active"], "original")
            row["restore_s"] = round(time.perf_counter() - started, 2)
            self.assertServesBaseline()
            free.append(_free_bytes(self.engine))
            row["free_gib"] = [round(b / 2**30, 2) for b in free[-1]]
            print("cycle", json.dumps(row))
        # The first cycle may grow allocator pools; later ones must not keep going.
        for device, first in enumerate(free[0]):
            lowest = min(f[device] for f in free)
            self.assertGreater(lowest, first - MEMORY_SLACK_BYTES)


if __name__ == "__main__":
    unittest.main()
