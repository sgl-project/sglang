import unittest

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestNgramConfig(unittest.TestCase):
    def _args(self, **overrides):
        return ServerArgs(
            model_path="dummy",
            device="cpu",
            page_size=1,
            speculative_algorithm="NGRAM",
            **overrides,
        )

    def test_nonpositive_max_bfs_breadth_is_rejected(self):
        for breadth in (0, -1):
            for num_steps in (None, 2):
                with self.subTest(breadth=breadth, num_steps=num_steps):
                    args = self._args(
                        speculative_ngram_max_bfs_breadth=breadth,
                        speculative_num_steps=num_steps,
                    )
                    with self.assertRaisesRegex(
                        ValueError,
                        "--speculative-ngram-max-bfs-breadth must be positive",
                    ):
                        handle_speculative_decoding(args)

    def test_positive_max_bfs_breadth_retains_step_resolution(self):
        for breadth, expected_steps in ((1, 12), (10, 1)):
            with self.subTest(breadth=breadth):
                args = self._args(speculative_ngram_max_bfs_breadth=breadth)
                handle_speculative_decoding(args)
                self.assertEqual(
                    resolution_result(args, "speculative_eagle_topk"), breadth
                )
                self.assertEqual(
                    resolution_result(args, "speculative_num_steps"), expected_steps
                )


if __name__ == "__main__":
    unittest.main()
