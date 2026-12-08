"""DWDP combined with pipeline parallelism (--pp-size > 1) server-args validation."""

import json
import os
import shutil
import tempfile
import unittest

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

# Real config.json so resolution runs past the dummy-model early return.
_MINI_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "num_hidden_layers": 4,
    "vocab_size": 128,
    "max_position_embeddings": 2048,
}


class TestDwdpPipelineParallelArgs(CustomTestCase):
    def setUp(self):
        super().setUp()
        environment = dict(os.environ)

        def restore():
            os.environ.clear()
            os.environ.update(environment)

        self.addCleanup(restore)
        self.path = tempfile.mkdtemp(prefix="dwdp_pp_args_")
        self.addCleanup(shutil.rmtree, self.path, ignore_errors=True)
        with open(os.path.join(self.path, "config.json"), "w") as handle:
            json.dump(_MINI_CONFIG, handle)

    def _resolve(self, **fields) -> ServerArgs:
        server_args = ServerArgs(
            model_path=self.path, device="cuda", random_seed=42, **fields
        )
        server_args.resolve_once()
        server_args.check_server_args()
        return server_args

    def test_dwdp_with_pp_resolves_for_null_and_prefill(self):
        for disaggregation_mode in ("null", "prefill"):
            for extra_fields in ({"disable_overlap_schedule": True}, {}):
                with self.subTest(
                    disaggregation_mode=disaggregation_mode, **extra_fields
                ):
                    server_args = self._resolve(
                        tp_size=2,
                        dwdp_size=2,
                        pp_size=2,
                        disaggregation_mode=disaggregation_mode,
                        **extra_fields,
                    )
                    self.assertEqual(resolution_result(server_args, "pp_size"), 2)
                    self.assertEqual(resolution_result(server_args, "dwdp_size"), 2)
                    self.assertEqual(resolution_result(server_args, "attn_dp_size"), 2)
                    self.assertEqual(resolution_result(server_args, "dp_size"), 1)
                    self.assertEqual(resolution_result(server_args, "ep_size"), 2)
                    self.assertEqual(
                        resolution_result(server_args, "moe_dense_tp_size"), 1
                    )
                    self.assertEqual(
                        resolution_result(server_args, "moe_a2a_backend"), "none"
                    )
                    self.assertTrue(resolution_result(server_args, "enable_dp_lm_head"))
                    self.assertTrue(
                        resolution_result(server_args, "disable_cuda_graph")
                    )
                    self.assertTrue(
                        resolution_result(server_args, "disable_overlap_schedule")
                    )

    def test_dwdp_with_pp_and_speculative_still_fails(self):
        with self.assertRaisesRegex(
            AssertionError, "DWDP does not support speculative decoding"
        ):
            self._resolve(
                tp_size=2,
                dwdp_size=2,
                pp_size=2,
                disable_overlap_schedule=True,
                disaggregation_mode="prefill",
                speculative_algorithm="EAGLE",
                speculative_num_steps=3,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=4,
            )

    def test_kda_dwdp_with_pp_still_fails(self):
        with self.assertRaisesRegex(
            ValueError, "--kda-dwdp-size does not support pipeline parallelism"
        ):
            self._resolve(
                tp_size=2,
                attn_dp_size=2,
                kda_dwdp_size=2,
                pp_size=2,
                disable_overlap_schedule=True,
                disaggregation_mode="prefill",
            )


if __name__ == "__main__":
    unittest.main()
