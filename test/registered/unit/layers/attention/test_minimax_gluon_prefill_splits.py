import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _exec(deterministic):
    return SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic)
    )


def _runtime(deterministic):
    """Publish the deterministic flag the way the server does, with the cached value reset."""
    from sglang.kernels.ops.attention.minimax_sparse.common import utils

    return (
        mock.patch.object(utils, "_deterministic_inference", None),
        mock.patch(
            "sglang.srt.runtime_context.get_exec", return_value=_exec(deterministic)
        ),
    )


class TestMinimaxGluonPrefillSplits(CustomTestCase):
    """The Gluon sparse prefill's split count and its gfx950 pair kernel both follow the
    forward's token count, so deterministic inference must fix both.
    """

    def _part_nums(self, deterministic):
        from sglang.kernels.ops.attention.minimax_sparse.prefill import gluon_prefill

        def recommended(num_seqs, _):
            return min(-(-1024 // num_seqs), 8)

        published, get_exec = _runtime(deterministic)
        with (
            published,
            get_exec,
            mock.patch.object(gluon_prefill, "get_recommended_splits", recommended),
        ):
            return [gluon_prefill._max_part_num(n) for n in (1, 200, 772, 4096)]

    def test_normal_mode_uses_the_recommended_splits(self):
        """Normal mode keeps the token-count-based split count."""
        self.assertEqual(self._part_nums(deterministic=False), [8, 6, 2, 1])

    def test_deterministic_mode_uses_one_partition(self):
        """Deterministic inference uses one partition at every token count (main: 8, 6, 2, 1)."""
        self.assertEqual(self._part_nums(deterministic=True), [1, 1, 1, 1])

    def _pair_module(self, deterministic):
        from sglang.kernels.ops.attention.minimax_sparse.prefill import gluon_prefill

        pair = SimpleNamespace(can_use_pair_prefill=lambda q, fp8_pool: True)
        published, get_exec = _runtime(deterministic)
        with (
            published,
            get_exec,
            mock.patch.object(gluon_prefill, "gluon_prefill_pair_gfx950", pair),
        ):
            k_cache = SimpleNamespace(dtype=gluon_prefill._FP8_KV_DTYPE)
            return pair, gluon_prefill._pair_prefill_module(object(), k_cache)

    def test_normal_mode_uses_the_pair_kernel(self):
        """Normal mode keeps the gfx950 pair kernel when it serves the forward."""
        pair, module = self._pair_module(deterministic=False)
        self.assertIs(module, pair)

    def test_deterministic_mode_skips_the_pair_kernel(self):
        """Deterministic inference never uses the pair kernel (main returns it)."""
        _, module = self._pair_module(deterministic=True)
        self.assertIsNone(module)


if __name__ == "__main__":
    unittest.main()
