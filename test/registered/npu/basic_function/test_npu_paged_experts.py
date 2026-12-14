"""Compare real greedy routes and output IDs across both Ascend paging modes."""

import json
import os
import unittest
from pathlib import Path

import numpy as np

from sglang.srt.state_capturer.routed_experts import (
    extract_routed_experts_from_meta_info,
)
from sglang.test.ascend.test_ascend_utils import QWEN3_30B_A3B_WEIGHTS_PATH
from sglang.test.ascend.test_npu_rl_utils import get, npu_server, post
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=600, suite="extra-b-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=600, suite="nightly-test-1-npu-a3", nightly=True)


class TestNPUPagedExperts(CustomTestCase):
    def test_prediction_preserves_real_routes_and_tokens(self):
        model = os.environ.get(
            "SGLANG_TEST_PAGED_EXPERTS_MODEL", QWEN3_30B_A3B_WEIGHTS_PATH
        )
        with (Path(model) / "config.json").open() as f:
            config = json.load(f)
        self._check_checkpoint(config, official=model == QWEN3_30B_A3B_WEIGHTS_PATH)
        # A cold working set in both modes, including on the 8-expert fixture.
        staging = min(2, max(1, self.top_k // 4))
        slots = min(32, self.num_experts // 2)
        self.assertGreaterEqual(slots - staging, self.top_k)
        common = {
            "dtype": "bfloat16",
            "tp_size": 1,
            "moe_runner_backend": "auto",
            "moe_a2a_backend": "none",
            "attention_backend": "ascend",
            "disable_decode_cuda_graph": True,
            "disable_prefill_cuda_graph": True,
            "enable_paged_experts": True,
            "paged_experts_num_resident": slots,
            "paged_experts_staging_slots": staging,
            "enable_return_routed_experts": True,
            "disable_radix_cache": True,
            "context_length": min(512, config["max_position_embeddings"]),
            "random_seed": 7,
            "mem_fraction_static": 0.7,
        }
        prompts = ["What is 17 times 24?", "The capital of Japan is"]
        if config["vocab_size"] == 128:
            # Bound the tiny model's KV and capture buffers to this workload.
            common.update(max_total_tokens=1024, max_running_requests=2)
            # Two distinct in-vocabulary inputs for the tiny WordLevel tokenizer.
            prompts = ["t4 t8 t12 t16", "t20 t24 t28"]
        results = {}
        for mode in ("on-demand", "next-layer"):
            settings = dict(common, paged_experts_prefetch_mode=mode)
            cli = []
            for key, value in settings.items():
                cli.append("--" + key.replace("_", "-"))
                if value is not True:
                    cli.append(str(value))
            expected = dict(
                settings,
                model_path=model,
                device="npu",
                ep_size=1,
                pp_size=1,
                dp_size=1,
                quantization=None,
                paged_experts_enable_disk=False,
                decode_attention_backend="ascend",
                prefill_attention_backend="ascend",
            )
            with npu_server(
                model, extra_args=cli, env={"SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "1"}
            ) as url:
                inputs = post(url, "/tokenize", {"prompt": prompts}).json()["tokens"]
                self.assertEqual(len(inputs), len(prompts))
                self.assertTrue(all(inputs))
                self.assertNotEqual(inputs[0], inputs[1])
                payload = {
                    "input_ids": inputs,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 8},
                    "return_routed_experts": True,
                }
                before = self._checked_layers(get(url, "/server_info").json(), expected)
                outputs = post(url, "/generate", payload).json()
                after = self._checked_layers(get(url, "/server_info").json(), expected)
                self._check_activity(before, after, mode)
                self.assertEqual(len(outputs), len(inputs))
                results[mode] = [
                    self._checked_output(ids, response)
                    for ids, response in zip(inputs, outputs)
                ]

        for baseline, prediction in zip(results["on-demand"], results["next-layer"]):
            self.assertEqual(baseline[:3], prediction[:3])
            np.testing.assert_array_equal(baseline[3], prediction[3])

    def _check_checkpoint(self, config, *, official):
        self.assertEqual(config["model_type"], "qwen3_moe")
        self.assertEqual(config["architectures"], ["Qwen3MoeForCausalLM"])
        self.assertEqual(config.get("dtype", config.get("torch_dtype")), "bfloat16")
        self.assertIsNone(config.get("quantization_config"))
        self.assertEqual(config.get("mlp_only_layers", []), [])
        self.assertEqual(config.get("decoder_sparse_step", 1), 1)
        self.num_layers = config["num_hidden_layers"]
        self.num_experts = config["num_experts"]
        self.top_k = config["num_experts_per_tok"]
        self.assertGreaterEqual(self.num_layers, 2)
        self.assertGreater(self.top_k, 0)
        # One unquantized TP1 expert has BF16 gate, up and down projections.
        self.page_bytes = (
            3 * 2 * config["hidden_size"] * config["moe_intermediate_size"]
        )
        self.assertGreater(self.page_bytes, 0)
        if official:
            self.assertEqual(
                (self.num_layers, self.num_experts, self.top_k), (48, 128, 8)
            )
            self.assertEqual(
                (config["hidden_size"], config["moe_intermediate_size"]), (2048, 768)
            )

    def _checked_layers(self, info, expected):
        ranks = info["internal_states"]
        self.assertEqual(len(ranks), 1)
        for scope, actual in (("server", info), ("rank 0", ranks[0])):
            for key, value in expected.items():
                self.assertEqual(actual[key], value, f"{scope}.{key}")
            for phase in ("decode", "prefill"):
                self.assertEqual(
                    actual["cuda_graph_config"][phase]["backend"], "disabled", phase
                )
        layers = ranks[0]["paged_experts"]["layers"]
        self.assertEqual(set(layers), {str(i) for i in range(self.num_layers)})
        slots = expected["paged_experts_num_resident"]
        staging = expected["paged_experts_staging_slots"]
        for layer, counts in layers.items():
            for key, size in {
                "page_bytes": self.page_bytes,
                "budget_bytes": slots * self.page_bytes,
                "resident_bytes": (slots - staging) * self.page_bytes,
                "staging_bytes": staging * self.page_bytes,
            }.items():
                self.assertEqual(counts[key], size, f"layer {layer} {key}")
            self.assertEqual(
                counts["requested_pages"],
                counts["ready_hits"] + counts["demand_misses"],
            )
            self.assertLessEqual(counts["inflight_bytes"], counts["budget_bytes"])
            self.assertEqual(
                counts["prefetch_submitted"],
                counts["prefetch_used"]
                + counts["prefetch_unused"]
                + counts["prefetch_pending"],
            )
            self.assertEqual(
                counts["prefetch_h2d_bytes"],
                counts["prefetch_submitted"] * self.page_bytes,
            )
            self.assertEqual(
                counts["d2d_bytes"], counts["prefetch_used"] * self.page_bytes
            )
            if expected["paged_experts_prefetch_mode"] == "on-demand" or layer == "0":
                self.assertEqual(counts["prefetch_submitted"], 0, layer)
        return layers

    def _check_activity(self, before, after, mode):
        for layer in after:
            self.assertGreater(
                after[layer]["requested_pages"], before[layer]["requested_pages"], layer
            )
        metrics = ["demand_h2d_bytes", "demand_misses"]
        if mode == "next-layer":
            metrics.append("prefetch_submitted")
        for metric in metrics:
            self.assertGreater(
                sum(s[metric] - before[i][metric] for i, s in after.items()), 0, metric
            )

    def _checked_output(self, ids, response):
        output_ids = response["output_ids"]
        self.assertGreater(len(output_ids), 0)
        experts = extract_routed_experts_from_meta_info(response).reshape(
            len(ids) + len(output_ids) - 1, self.num_layers, self.top_k
        )
        self.assertTrue(((experts >= 0) & (experts < self.num_experts)).all())
        self.assertTrue((np.diff(np.sort(experts, axis=-1)) > 0).all())
        return ids, output_ids, response["meta_info"]["finish_reason"], experts


if __name__ == "__main__":
    unittest.main()
