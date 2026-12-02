"""--speculative-algorithm NONE means no speculative decoding (#54727)."""

import unittest
from unittest import mock

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.pipeline import run_resolution_pipeline
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSpeculativeAlgorithmNone(unittest.TestCase):
    def _resolve(self, speculative_algorithm):
        args = ServerArgs(
            model_path="dummy", speculative_algorithm=speculative_algorithm
        )
        run_resolution_pipeline(args)
        return args

    def test_none_resolves_to_no_speculative_algorithm(self):
        for value in ("NONE", "none", "None"):
            with self.subTest(value=value):
                args = self._resolve(value)
                self.assertIsNone(resolution_result(args, "speculative_algorithm"))

    def test_none_is_cleared_before_the_first_reader(self):
        # handle_mega_moe is the first pipeline step that reads
        # speculative_algorithm, and it tests the value for truthiness.
        seen = []

        def handle_mega_moe(server_args):
            seen.append(resolving_view(server_args).speculative_algorithm)

        with mock.patch(
            "sglang.srt.arg_groups.mega_moe_hook.handle_mega_moe", handle_mega_moe
        ):
            self._resolve("NONE")
        self.assertEqual(seen, [None])

    def test_real_algorithm_names_are_kept(self):
        for value in ("EAGLE", "eagle", "NGRAM"):
            with self.subTest(value=value):
                args = self._resolve(value)
                self.assertEqual(
                    resolution_result(args, "speculative_algorithm"), value
                )


if __name__ == "__main__":
    unittest.main()
