"""Tensor-parallel consistency of live_update.cuda_graph commits through the development rpc.

SGLANG_LIVE_UPDATE_CUDA_GRAPH=1 python test/manual/live_update/test_cuda_graph_tp.py \\
    --model-path Qwen/Qwen3-0.6B --tp-size 4

A canary mismatch on one rank makes every rank recapture (no rank patches), a failure before deciding on one rank
changes nothing anywhere, an apply failure on one rank makes every other rank undo, and a clean swap patches every
rank and undoes on every rank.
"""

import argparse
import json
import os
import sys
import tempfile
import unittest
from functools import partial
from unittest.mock import patch

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import sglang as sgl  # noqa: E402

ACT = "sglang.kernels.ops.activation.activation"
SILU, GELU = f"{ACT}:silu_and_mul", f"{ACT}:gelu_tanh_and_mul"
SITE = "sglang.srt.layers.activation:silu_and_mul"
SECOND_SWAP = dict(
    op="swap", old=GELU, new=f"{ACT}:gelu_and_mul", call_site=SITE, pdl_safe=False
)
PROMPTS = [f"Question {i}: why is the sky blue? Answer briefly." for i in range(16)]
ARGS = argparse.Namespace()


def _counts(nodes: dict) -> dict:
    return dict(
        silu=sum(n for k, n in nodes.items() if "ActivationKindE0" in k),
        gelu=sum(n for k, n in nodes.items() if "ActivationKindE2" in k),
    )


def _swap_with_failure(failed_rank):
    from sglang.srt.live_update.cuda_graph import rpc

    # Count edits of serving graphs only, not the probes during preparation.
    updater = rpc._STEP.updater
    edit = updater._edit
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2 and rpc._rank() == failed_rank:
            raise RuntimeError("injected second graph failure")
        return edit(*args, **kwargs)

    with patch.object(updater, "_edit", fail_second):
        return rpc.handle(SECOND_SWAP)


_fail_rank_0 = partial(_swap_with_failure, 0)
_fail_rank_1 = partial(_swap_with_failure, 1)


def _rollback_state():
    from sglang.srt.layers import activation
    from sglang.srt.live_update.cuda_graph import rpc

    step = rpc._STEP
    installed = sum(bool(e.installed) for e in step.updater.registry.entries())
    return rpc._gather(
        (step.pending, len(rpc._SITES), installed, activation.silu_and_mul.__name__)
    )


class TestCudaGraphTensorParallel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.llm = sgl.Engine(
            model_path=ARGS.model_path,
            tp_size=ARGS.tp_size,
            disable_flashinfer_autotune=True,
            cuda_graph_backend_prefill="disabled",
            cuda_graph_backend_decode="full",
            enable_tokenizer_batch_encode=True,
        )
        cls.addClassCleanup(cls.llm.shutdown)
        h = ARGS.intermediate_size // ARGS.tp_size
        cls.shapes = [[8, 2 * h], [256, 2 * h]]
        cls.base = cls._gen()
        cls.silu_nodes = [c["silu"] for c in cls._per_rank()]

    @classmethod
    def _gen(cls):
        # Match the cold baseline even after a repeated call or a failed update.
        result = cls.llm.flush_cache()
        if not result.success:
            raise RuntimeError(result.message or "Cache flush failed before generation")
        params = {"temperature": 0, "max_new_tokens": 16}
        return [o["text"] for o in cls.llm.generate(PROMPTS, params)]

    @classmethod
    def _rpc(cls, **kw):
        path = os.path.join(cls.tmp, "out.json")
        cls.llm.collective_rpc(
            "live_update_cuda_graph", out=path, shapes=cls.shapes, **kw
        )
        with open(path) as f:
            return json.load(f)

    @classmethod
    def _per_rank(cls):
        r = cls._rpc(op="references", all_ranks=True)
        return [_counts(nodes) for nodes in r["per_rank"]]

    def _swap(self, **kw):
        return self._rpc(
            op="swap", old=SILU, new=GELU, call_site=SITE, pdl_safe=True, **kw
        )

    def _assert_like_base(self, texts):
        same = sum(a == b for a, b in zip(texts, self.base))
        self.assertGreaterEqual(
            same, len(texts) - 2
        )  # greedy TP runs vary by a prompt or two

    def _assert_untouched(self):
        self.assertEqual(
            self._per_rank(), [dict(silu=n, gelu=0) for n in self.silu_nodes]
        )
        self._assert_like_base(self._gen())

    def test_apply_failure_on_one_rank_undoes_every_rank(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._swap(fail_apply_on_rank=ARGS.tp_size - 1)
        self.assertIn("forced apply failure", str(ctx.exception))
        self._assert_untouched()

    def test_second_swap_failure_preserves_previous_swap(self):
        def check(pending, installed, activation):
            states = self._rpc(op="call", fn="test_cuda_graph_tp:_rollback_state")[
                "value"
            ]
            self.assertEqual(
                states, [[pending, pending, installed, activation]] * ARGS.tp_size
            )

        for rank in range(min(2, ARGS.tp_size)):
            swap = self._swap()
            self.assertTrue(swap["applied"], swap["plan"]["reasons"])
            graphs = swap["receipt"]["graphs"]
            self.assertGreaterEqual(graphs, 2)
            installed = swap["receipt"]["installed"]
            before = self._per_rank()
            with self.assertRaisesRegex(RuntimeError, "injected second graph failure"):
                self._rpc(op="call", fn=f"test_cuda_graph_tp:_fail_rank_{rank}")

            check(1, installed, "gelu_tanh_and_mul")
            self.assertEqual(self._per_rank(), before)
            retry = self._rpc(**SECOND_SWAP)
            self.assertTrue(retry["applied"], retry["plan"]["reasons"])
            self.assertEqual(retry["receipt"]["graphs"], graphs)
            check(2, max(installed, retry["receipt"]["installed"]), "gelu_and_mul")
            self._rpc(op="undo")
            check(1, installed, "gelu_tanh_and_mul")
            self.assertEqual(self._per_rank(), before)
            self._rpc(op="undo")
            check(0, 0, "silu_and_mul")
            self._assert_untouched()

    def test_failure_before_deciding_on_one_rank_changes_nothing(self):
        with self.assertRaises(
            RuntimeError
        ) as ctx:  # and no rank hangs in the plan gather
            self._swap(fail_decide_on_rank=ARGS.tp_size - 1)
        self.assertIn("forced probe failure", str(ctx.exception))
        self._assert_untouched()

    def test_canary_mismatch_on_one_rank_recaptures_on_every_rank(self):
        r = self._swap(mismatch_on_rank=ARGS.tp_size - 1)
        self.assertEqual(r["plan"]["action"], "recapture")
        self.assertFalse(r["applied"])
        if ARGS.tp_size > 1:  # rank 0's own canary passed; it follows the other rank
            self.assertIn("another rank recaptures", r["plan"]["reasons"])
        self._assert_untouched()

    def test_decode_recapture_and_undo(self):
        reference = None
        for warmup in (2, 1, 0):
            with self.subTest(warmup=warmup):
                # Exercise the default fallback on one rank, then force both
                # reduced policies on exactly the same model and graph shapes.
                options = (
                    dict(recapture="if_needed", mismatch_on_rank=ARGS.tp_size - 1)
                    if warmup == 2
                    else dict(recapture="always", recapture_warmup=warmup)
                )
                result = self._swap(**options)
                self.assertTrue(result["applied"])
                self.assertTrue(result["recaptured"])
                try:
                    self.assertEqual(result["receipt"]["action"], "recapture")
                    shapes = result["capture_shapes"]
                    self.assertGreater(shapes, 1)
                    self.assertEqual(
                        result["warmup_forwards"], 2 + (shapes - 1) * warmup
                    )
                    print(
                        "CAPTURE_STATS",
                        warmup,
                        shapes,
                        result["warmup_forwards"],
                        result["receipt"],
                    )
                    self.assertEqual(
                        self._per_rank(),
                        [dict(silu=0, gelu=n) for n in self.silu_nodes],
                    )
                    changed = self._gen()
                    if reference is None:
                        self.assertGreaterEqual(
                            sum(a != b for a, b in zip(changed, self.base)), 12
                        )
                        reference = changed
                    else:
                        self.assertGreaterEqual(
                            sum(a == b for a, b in zip(changed, reference)),
                            len(reference) - 2,
                        )
                finally:
                    self.assertTrue(self._rpc(op="undo")["recaptured"])
                self._assert_untouched()

    def test_recapture_preflight_failure_leaves_all_graphs_live(self):
        with self.assertRaisesRegex(
            RuntimeError, "forced apply failure before recapture"
        ):
            self._swap(recapture="always", fail_apply_on_rank=ARGS.tp_size - 1)
        self._assert_untouched()

    def test_clean_swap_patches_and_undoes_every_rank(self):
        r = self._swap(recapture="if_needed")
        self.assertTrue(r["applied"], r["plan"]["reasons"])
        try:
            self.assertFalse(r.get("recaptured"))
            self.assertEqual(r["plan"]["action"], "patch", r["plan"]["reasons"])
            swap = r["plan"]["swaps"][0]
            self.assertEqual(swap["pdl_safe"], swap["verified_pdl"] is not None)
            verified = swap["verified_activations"]
            self.assertTrue(
                any([rows, cols] not in self.shapes for rows, cols, _ in verified)
            )
            # GELU nodes can only be live ones; SiLU stays referenced by the pending undo record.
            self.assertEqual(
                self._per_rank(), [dict(silu=n, gelu=n) for n in self.silu_nodes]
            )
            patched = self._gen()
            self.assertGreaterEqual(sum(a != b for a, b in zip(patched, self.base)), 12)
            self.assertEqual(self._rpc(op="retire", keep=1), dict(retired=0, pending=1))
        finally:
            self._rpc(op="undo")
        self._assert_untouched()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="Qwen/Qwen3-0.6B")
    p.add_argument("--tp-size", type=int, default=2)
    p.add_argument("--intermediate-size", type=int, default=3072)
    ARGS, rest = p.parse_known_args(namespace=ARGS)
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
