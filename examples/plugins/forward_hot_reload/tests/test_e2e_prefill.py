"""Opt-in real-GPU FULL or BREAKABLE prefill hot-reload test.

This executes only when SGLANG_FORWARD_HOT_RELOAD_TEST_PREFILL=1, with the
backend named by --cuda-graph-backend-prefill in the server args. It should
run on an isolated engine with a supported model/backend and only after the
correctness and allocator implications are understood.

Each rank captures an increment in the EXTEND graph. Only replay executes
the increment. One candidate raises while capturing a prefill shape, so
every rank rolls back.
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
CHECK_REPLAYS = "plugin_test_prefill_replays"

CANDIDATE = """
import functools

import torch
import torch.distributed as dist

from {module} import _install_replay_check

LOG = {log!r}
# Capturing this many prefill tokens raises; 0 never does.
RAISE_AT = {raise_at}

def make_forward(original):
    return original

def make_layer_forward(original):
    rank = dist.get_rank() if dist.is_initialized() else 0
    counter = torch.zeros(2, dtype=torch.int32, device="cuda")
    _install_replay_check(rank, counter)

    @functools.wraps(original)
    def forward(input_ids, positions, forward_batch, *args, **kwargs):
        mode = forward_batch.forward_mode.name
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and mode == "EXTEND":
            if input_ids.shape[0] == RAISE_AT:
                raise RuntimeError(f"injected EXTEND failure [tokens={{RAISE_AT}}, rank={{rank}}]")
            counter[0].add_(1)
            counter[1].fill_(input_ids.shape[0])
        kind = "capture" if capturing else "eager"
        with open(LOG, "a") as f:
            f.write(f"{{kind}} {{mode}} {{rank}}\\n")
        return original(input_ids, positions, forward_batch, *args, **kwargs)
    return forward
"""


def _server_args(args, *, cuda):
    if cuda and not any(arg.split("=")[0] == "--attention-backend" for arg in args):
        return [*args, "--attention-backend", "flashinfer"]
    return args


def _install_replay_check(rank, counter):
    """Keep the device counter readable on the test engine after restore."""
    import sglang_forward_hot_reload as plugin
    import torch
    from sglang_forward_hot_reload import forward_hot_reload

    previous = 0

    def check(scheduler, expected=None, bucket=None):
        nonlocal previous
        torch.cuda.synchronize()
        count, shape = counter.tolist()
        delta, previous = count - previous, count
        if expected is not None and delta != expected:
            raise AssertionError(f"rank {rank} replayed {delta}, expected {expected}")
        if bucket is not None and shape != bucket:
            raise AssertionError(
                f"rank {rank} replayed shape {shape}, expected {bucket}"
            )

    # Only the opt-in candidate installs this read-only RPC in its worker.
    forward_hot_reload.check_prefill_replays = check
    plugin.RPC_METHOD_TO_HANDLER[CHECK_REPLAYS] = "check_prefill_replays"


def _free_gpu_bytes(engine):
    import torch

    args = engine.server_args
    return [
        torch.cuda.mem_get_info(args.base_gpu_id + rank * args.gpu_id_step)[0]
        for rank in range(args.tp_size)
    ]


def _request(engine, expected, bucket=None, **kwargs):
    flushed = engine.flush_cache()
    assert flushed.success, f"flush_cache failed: {flushed.message}"
    if expected is not None:
        engine.collective_rpc(CHECK_REPLAYS)
    started = time.perf_counter()
    result = engine.generate(**kwargs)
    elapsed = (time.perf_counter() - started) * 1000
    if expected is not None:
        engine.collective_rpc(CHECK_REPLAYS, expected=expected, bucket=bucket)
    return result, elapsed


def _generate(engine, expected=None):
    return [
        _request(engine, expected, prompt=prompt, sampling_params=SAMPLING)[0]["text"]
        for prompt in PROMPTS
    ]


def _prefill_ms(engine, expected=None, reps=5):
    return statistics.median(
        _request(engine, expected, prompt=prompt, sampling_params=ONE_TOKEN)[1]
        for _ in range(reps)
        for prompt in PROMPTS
    )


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
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.log = Path(cls.tmp.name) / "calls.log"
        args = _server_args(
            ["--model-path", MODEL, *json.loads(ARGS)],
            cuda=torch.version.cuda is not None,
        )
        cls.backend = args[args.index("--cuda-graph-backend-prefill") + 1]
        cls.engine = sgl.Engine(server_args=prepare_server_args(args))
        cls.addClassCleanup(cls.engine.shutdown)
        # Some models do not repeat their greedy tokens between runs of the
        # unmodified engine; then only the other checks apply.
        cls.baseline = _generate(cls.engine)
        cls.reproducible = all(_generate(cls.engine) == cls.baseline for _ in range(3))
        print("bcg_baseline", json.dumps({"reproducible": cls.reproducible}))
        _prefill_ms(cls.engine, reps=2)
        cls.base_ms = _prefill_ms(cls.engine)

    def _candidate(self, *, raise_at=0):
        path = Path(self.tmp.name) / f"candidate-{raise_at}.py"
        source = CANDIDATE.format(module=__name__, log=str(self.log), raise_at=raise_at)
        path.write_text(source)
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def _launch_prefill_tokens(self):
        from sglang_forward_hot_reload import restore_forward

        # With the original forward active, a restore only reports.
        return restore_forward(self.engine)["prefill_tokens"]

    def _check_tokens(self, when, expected=None):
        answers = _generate(self.engine, expected)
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
        swapped_ms = _prefill_ms(self.engine, 1)
        self._check_tokens(when, 1)
        eager = [
            line
            for line in _lines(self.log)[since:]
            if line[0] == "eager" and line[1] in ("EXTEND", "MIXED")
        ]
        self.assertEqual(eager, [], f"{when}: prefill ran the candidate eagerly")
        return swapped_ms

    def _check_original(self, when):
        since = len(_lines(self.log))
        restored_ms = _prefill_ms(self.engine, 0)
        self._check_tokens(when, 0)
        self.assertEqual(
            _lines(self.log)[since:], [], f"{when}: the candidate still runs"
        )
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
        self.assertGreater(len(set(launch)), 3, "need a strict three-shape subset")
        subset = launch[:3]
        self.assertEqual(len(set(subset)), 3)

        def exercise_buckets(expected):
            for size in subset:
                _request(
                    self.engine,
                    expected,
                    bucket=size if expected == 1 else None,
                    input_ids=[42] * size,
                    sampling_params=ONE_TOKEN,
                )

        changed = [True]

        def put_back():
            if changed[0]:
                restore_forward(self.engine)
                set_recapture_shapes(self.engine)

        self.addCleanup(put_back)
        shaped = set_recapture_shapes(self.engine, prefill_tokens=subset)
        self.assertEqual(shaped["prefill_tokens"], subset)
        self._check_tokens("original at the subset")
        exercise_buckets(None)

        path, _ = self._candidate()
        since = len(_lines(self.log))
        result = hot_reload_forward(self.engine, str(path), prefill_graphs=True)
        self.assertEqual(result["prefill_tokens"], subset)
        self._check_every_rank_captured(since, result)
        self._check_candidate_replays("candidate at the subset")
        exercise_buckets(1)
        self.assertEqual(restore_forward(self.engine)["prefill_tokens"], subset)
        self._check_original("restored at the subset")
        exercise_buckets(0)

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
        self.assertGreater(len(launch), 1)
        raise_at = launch[(len(launch) - 1) // 2]
        path, _ = self._candidate(raise_at=raise_at)
        free_before = _free_gpu_bytes(self.engine)
        with self.assertRaisesRegex(RuntimeError, "kept the previous forward") as exc:
            hot_reload_forward(self.engine, str(path), prefill_graphs=True)
        for rank in range(self.engine.server_args.tp_size):
            self.assertIn(
                f"injected EXTEND failure [tokens={raise_at}, rank={rank}]",
                str(exc.exception),
            )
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
