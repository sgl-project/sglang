"""The CPU builder of UNO proposal trees returns the Triton kernels' trees."""

import importlib
import unittest
from unittest.mock import patch

import torch
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction
from triton.runtime.jit import JITFunction

from sglang.kernels.ops.speculative import uno_tree
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestUnoCPUTreeBuilder(CustomTestCase):
    def setUp(self):
        # Gluon imports the original standard-library JIT functions on first use.
        importlib.import_module("triton.experimental.gluon")
        for module in (tl, tl.standard, uno_tree):
            for name, fn in vars(module).copy().items():
                if isinstance(fn, JITFunction):
                    interpreted = patch.object(module, name, InterpretedFunction(fn.fn))
                    interpreted.start()
                    self.addCleanup(interpreted.stop)

    def _propose(self, logits, *, on_kernels, **kwargs):
        with patch.object(torch.Tensor, "is_cpu", not on_kernels, create=True):
            return uno_tree.build_uno_tree_proposal(
                torch.arange(len(logits)), logits, **kwargs
            )

    def test_trees_match_the_triton_kernels(self):
        for batch_size, depths, top_k, nodes, vocab_size in (
            (3, 7, 16, 16, 300),
            # The parent list is full.
            (2, 2, 3, 5, 64),
            # The tree takes every candidate.
            (2, 7, 1, 8, 64),
        ):
            generator = torch.Generator().manual_seed(0)
            shape = (batch_size, depths, vocab_size)
            random = 4 * torch.randn(shape, generator=generator)
            # Integer logits tie; NaN and infinities reach the clamps.
            tied = random.round()
            tied[0, 0, 3] = float("nan")
            tied[-1, -1, 5] = float("inf")
            tied[-1, 0] = float("-inf")

            for name, logits in (("random", random), ("tied", tied)):
                with self.subTest(shape=shape, top_k=top_k, logits=name):
                    want, got = (
                        self._propose(
                            logits,
                            on_kernels=on_kernels,
                            max_nodes=nodes,
                            candidate_top_k=top_k,
                            temperature=torch.linspace(0.0, 1.3, batch_size)[:, None],
                        )
                        for on_kernels in (True, False)
                    )
                    for field in ("draft_tokens", "parent_list", "top_scores_index"):
                        self.assertEqual(
                            getattr(got, field).tolist(),
                            getattr(want, field).tolist(),
                            field,
                        )


if __name__ == "__main__":
    unittest.main()
