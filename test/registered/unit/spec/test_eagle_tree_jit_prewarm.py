import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.speculative import eagle_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestEagleTreeJitPrewarmProvider(unittest.TestCase):
    def _builders(self, algo, cuda=True):
        with (
            mock.patch.object(
                eagle_utils,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm=algo),
            ),
            mock.patch("sglang.srt.utils.is_cuda", return_value=cuda),
        ):
            return eagle_utils.eagle_tree_jit_prewarm_builders(SimpleNamespace())

    def test_builds_tree_module_for_eagle_on_cuda(self):
        from sglang.kernels.ops.speculative.tree import _jit_tree_module

        for algo in ("EAGLE", "EAGLE3", "NEXTN"):
            with self.subTest(algo=algo):
                self.assertEqual(self._builders(algo), [_jit_tree_module])

    def test_skips_other_algorithms_and_platforms(self):
        self.assertEqual(self._builders(None), [])
        self.assertEqual(self._builders("NGRAM"), [])
        self.assertEqual(self._builders("EAGLE", cuda=False), [])


if __name__ == "__main__":
    unittest.main()
