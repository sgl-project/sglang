"""DP attention defaults schedule_conservativeness to 0.3 without scaling explicit inputs."""

import json
import os
import shutil
import tempfile
import unittest

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.runtime_context import get_schedule, publish, reset_context
from sglang.srt.server_args import ServerArgs, prepare_server_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_MINI_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "num_hidden_layers": 2,
    "vocab_size": 128,
    "max_position_embeddings": 2048,
}


class TestScheduleConservativenessResolution(CustomTestCase):
    def setUp(self):
        super().setUp()
        environment = dict(os.environ)

        def restore():
            os.environ.clear()
            os.environ.update(environment)

        self.addCleanup(restore)
        self.path = tempfile.mkdtemp(prefix="sched_conservativeness_")
        self.addCleanup(shutil.rmtree, self.path, ignore_errors=True)
        with open(os.path.join(self.path, "config.json"), "w") as handle:
            json.dump(_MINI_CONFIG, handle)

    def _resolve(self, **fields) -> ServerArgs:
        server_args = ServerArgs(
            model_path=self.path, device="cuda", random_seed=42, **fields
        )
        server_args.resolve_once()
        return server_args

    def test_default_without_dp_attention_uses_fallback(self):
        server_args = self._resolve(tp_size=4)
        self.assertIsNone(server_args.schedule_conservativeness)
        self.assertEqual(
            resolution_result(server_args, "schedule_conservativeness"), 1.0
        )

        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="test")
        self.assertEqual(get_schedule().schedule_conservativeness, 1.0)

    def test_default_with_dp_attention_resolves_to_0_3(self):
        server_args = self._resolve(tp_size=4, attn_dp_size=2)
        self.assertIsNone(server_args.schedule_conservativeness)
        self.assertEqual(
            resolution_result(server_args, "schedule_conservativeness"), 0.3
        )

    def test_explicit_value_preserved_under_dp_attention(self):
        for value in (0.0, 0.3, 0.5, 1.0, 2.5):
            with self.subTest(value=value):
                server_args = self._resolve(
                    tp_size=4,
                    attn_dp_size=2,
                    schedule_conservativeness=value,
                )
                self.assertEqual(
                    resolution_result(server_args, "schedule_conservativeness"), value
                )

    def test_cli_explicit_and_omitted_under_dp_attention(self):
        omitted = prepare_server_args(
            [
                "--model-path",
                self.path,
                "--device",
                "cuda",
                "--tp-size",
                "4",
                "--attn-dp-size",
                "2",
            ]
        )
        omitted.resolve_once()
        self.assertEqual(resolution_result(omitted, "schedule_conservativeness"), 0.3)

        explicit = prepare_server_args(
            [
                "--model-path",
                self.path,
                "--device",
                "cuda",
                "--tp-size",
                "4",
                "--attn-dp-size",
                "2",
                "--schedule-conservativeness",
                "1.0",
            ]
        )
        explicit.resolve_once()
        self.assertEqual(resolution_result(explicit, "schedule_conservativeness"), 1.0)

    def test_resolved_dict_round_trip_is_idempotent_under_dp_attention(self):
        server_args = self._resolve(tp_size=4, attn_dp_size=2)
        readback = server_args.resolved_dict()
        self.assertEqual(readback["schedule_conservativeness"], 0.3)

        again = self._resolve(
            tp_size=readback["tp_size"],
            attn_dp_size=readback["attn_dp_size"],
            schedule_conservativeness=readback["schedule_conservativeness"],
        )
        self.assertEqual(resolution_result(again, "schedule_conservativeness"), 0.3)

    def test_attn_dp_size_one_uses_non_dp_fallback(self):
        server_args = self._resolve(tp_size=2, attn_dp_size=1)
        self.assertEqual(
            resolution_result(server_args, "schedule_conservativeness"), 1.0
        )

    def test_check_server_args_validates_default_and_negative_explicit(self):
        default_args = self._resolve(tp_size=1)
        default_args.check_server_args()

        neg_args = self._resolve(tp_size=1, schedule_conservativeness=-0.1)
        with self.assertRaises(AssertionError):
            neg_args.check_server_args()


if __name__ == "__main__":
    unittest.main()
