"""RadixAttention.diverts_to_eager names the branch forward takes."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.radix_attention import RadixAttention
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_MODULE = "sglang.srt.layers.radix_attention"


class _Eager(Exception):
    pass


class _Graph(Exception):
    pass


class TestDivertsToEager(CustomTestCase):
    def test_matches_the_branch_forward_takes(self):
        q = torch.zeros(2, 4, device="cpu")
        for wrapper, scope, extend, breakable, full in itertools.product(
            (False, True), repeat=5
        ):
            with self.subTest(
                wrapper=wrapper,
                scope=scope,
                extend=extend,
                breakable=breakable,
                full=full,
            ):
                layer = RadixAttention(
                    2, 2, 1.0, 1, 0, use_prefill_attention_wrapper=wrapper
                )
                batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(is_extend=lambda e=extend: e),
                    mha_return_lse=False,
                )
                with (
                    patch(f"{_MODULE}.is_in_prefill_graph_scope", return_value=scope),
                    patch(
                        f"{_MODULE}.is_in_breakable_cuda_graph",
                        return_value=breakable,
                    ),
                    patch(f"{_MODULE}.is_in_full_prefill_graph", return_value=full),
                    patch(
                        f"{_MODULE}.allocate_attention_outputs",
                        side_effect=_Eager,
                    ),
                    patch(
                        f"{_MODULE}.padded_extend_real_tokens",
                        side_effect=_Graph,
                    ),
                ):
                    diverts = layer.diverts_to_eager(batch)
                    with self.assertRaises((_Eager, _Graph)) as taken:
                        layer.forward(q, None, None, batch)
                self.assertIsInstance(diverts, bool)
                self.assertEqual(diverts, isinstance(taken.exception, _Eager))
                self.assertEqual(
                    diverts, wrapper and scope and extend and (breakable or full)
                )


if __name__ == "__main__":
    unittest.main()
