"""Check MI355X AgentX recipe launch arguments and reported metrics."""

import argparse
import unittest

from sglang.srt.server_args import ServerArgs
from sglang.test.agentx_common import SUMMARY_HEADER, _server_launch, _summary_row
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestAgentXRecipe(CustomTestCase):
    def test_deepseek_tp2_c32_cli(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        # Both published c32 variants use two GPUs and a single replica.
        variants = (
            ({"monokernel-backend": "amd"}, 1, True),
            ({"data-parallel-size": 2, "enable-dp-attention": True}, 2, False),
        )
        for settings, attn_dp_size, monokernel in variants:
            with self.subTest(settings=settings):
                recipe = {
                    "model": {"path": "hf:deepseek-ai/DeepSeek-V4.1-Flash"},
                    "roles": {"agg": {"args": {"tensor-parallel-size": 2, **settings}}},
                }
                model, _, argv, _ = _server_launch(recipe)
                args = parser.parse_args(["--model-path", model, *argv])
                self.assertEqual((args.tp_size, args.dp_size), (2, 1))
                self.assertEqual(args.attn_dp_size, attn_dp_size)
                self.assertEqual(args.enable_amd_monokernel, monokernel)

    def test_summary_uses_dashboard_p90_interactivity(self):
        # The dashboard inverts the exported full-response ITL after rounding.
        col = (
            SUMMARY_HEADER.splitlines()[0]
            .split("|")
            .index(" p90 interactivity (tok/s/user) ")
        )
        for latency, expected in (
            (
                {"full_response_itl": {"p90": 0.00390}, "intvty": {"p90": 256.538}},
                "256.4",
            ),
            ({"full_response_itl": {"p90": 0}}, "n/a"),
            ({}, "n/a"),
        ):
            with self.subTest(latency=latency):
                row = _summary_row("tp8-c1", {"request_metrics": {"latency": latency}})
                self.assertEqual(row.split("|")[col].strip(), expected)


if __name__ == "__main__":
    unittest.main()
