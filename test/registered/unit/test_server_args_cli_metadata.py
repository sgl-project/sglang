"""Unit tests for migrated ServerArgs CLI metadata."""

import argparse
import unittest

from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestServerArgsMigratedCliMetadata(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(cls.parser)

    def test_data_parallel_aliases_keep_old_usage(self):
        for option in ("--data-parallel-size", "--dp-size"):
            with self.subTest(option=option):
                args = self.parser.parse_args(["--model", "dummy", option, "3"])
                self.assertEqual(args.dp_size, 3)
                self.assertEqual(ServerArgs.from_cli_args(args).dp_size, 3)

    def test_request_chat_template_requires_explicit_opt_in(self):
        for flags, expected in (([], False), (["--trust-request-chat-template"], True)):
            with self.subTest(flags=flags):
                args = self.parser.parse_args(["--model", "dummy", *flags])
                self.assertIs(
                    ServerArgs.from_cli_args(args).trust_request_chat_template, expected
                )

    def test_encoder_peer_hosts_are_opt_in(self):
        for flags, expected in (
            ([], []),
            (["--encoder-peer-hosts", "worker", "::1"], ["worker", "::1"]),
        ):
            with self.subTest(flags=flags):
                args = self.parser.parse_args(["--model", "dummy", *flags])
                self.assertEqual(
                    ServerArgs.from_cli_args(args).encoder_peer_hosts, expected
                )

    def test_http_worker_reuseport_requires_explicit_opt_in(self):
        for flags, expected in (
            ([], False),
            (["--enable-http-worker-reuseport"], True),
        ):
            with self.subTest(flags=flags):
                args = self.parser.parse_args(["--model", "dummy", *flags])
                self.assertIs(
                    ServerArgs.from_cli_args(args).enable_http_worker_reuseport,
                    expected,
                )

    def test_prefill_max_context_accepts_human_readable_values(self):
        for option in (
            "--cuda-graph-prefill-max-context",
            "--context-bucket",
        ):
            with self.subTest(option=option):
                args = self.parser.parse_args(["--model", "dummy", option, "200k"])

                self.assertEqual(
                    ServerArgs.from_cli_args(args).cuda_graph_prefill_max_context,
                    200_000,
                )


if __name__ == "__main__":
    unittest.main()
