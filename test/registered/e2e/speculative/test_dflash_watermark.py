"""End-to-end tests for Aaronson-Gumbel watermarking with DFLASH speculative decoding."""

import json
import math
import os
import tempfile
import unittest

import jsonschema
import requests

from sglang.srt.sampling.watermarking import WatermarkDetector
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_DRAFT_MODEL_DFLASH,
    DEFAULT_TARGET_MODEL_DFLASH,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=180, stage="extra-a", runner_config="1-gpu-small")

_KEY_A = "0123456789abcdef"
_KEY_B = "fedcba9876543210"
_PROMPTS = [
    "Write a long, varied field guide to urban trees with many species and examples.",
    "Tell a detailed story about a lighthouse keeper riding out an autumn storm.",
    "Describe a walking tour through an old coastal harbor city and its markets.",
    "Narrate a day in the life of a beekeeper working across mountain meadows.",
]


def _detect_tokens(completion_ids, prompt_ids, key):
    return (
        WatermarkDetector(key, context_window=4)
        .detect_tokens(completion_ids, prompt_token_ids=prompt_ids)
        .combined
    )


class TestDFlashWatermark(CustomTestCase):
    process = None
    config_file = None

    @classmethod
    def setUpClass(cls):
        cls.config_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        json.dump({"key": _KEY_A, "context_window": 4}, cls.config_file)
        cls.config_file.close()
        os.chmod(cls.config_file.name, 0o600)

        cls.process = popen_launch_server(
            DEFAULT_TARGET_MODEL_DFLASH,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--speculative-algorithm",
                "DFLASH",
                "--speculative-draft-model-path",
                DEFAULT_DRAFT_MODEL_DFLASH,
                "--max-running-requests",
                "16",
                "--mem-fraction-static",
                "0.7",
                "--cuda-graph-bs-decode",
                "1",
                "2",
                "4",
                "8",
                "16",
                "--enable-watermark",
                "--watermark-config",
                cls.config_file.name,
            ],
            env={
                # The DFlash draft derives a shorter context than the target.
                "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
            },
        )

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            terminate_and_kill_process_tree(cls.process)
        if cls.config_file is not None and os.path.exists(cls.config_file.name):
            os.unlink(cls.config_file.name)

    def test_mixed_batch_keys_and_controls_are_isolated(self):
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            json={
                "text": _PROMPTS,
                "sampling_params": [
                    {
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "max_new_tokens": 256,
                        "ignore_eos": True,
                        "watermark": {"enabled": True},
                    },
                    {
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "max_new_tokens": 256,
                        "ignore_eos": True,
                        "watermark": {"key": _KEY_B},
                    },
                    {
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "max_new_tokens": 256,
                        "ignore_eos": True,
                        "watermark": {"enabled": False},
                    },
                    {
                        "temperature": 0.0,
                        "max_new_tokens": 256,
                        "ignore_eos": True,
                        "watermark": {"enabled": True},
                    },
                ],
                "return_logprob": True,
                "top_logprobs_num": 3,
                "logprob_start_len": 0,
            },
            timeout=240,
        )
        self.assertEqual(response.status_code, 200, response.text)
        outputs = response.json()
        self.assertEqual(len(outputs), 4)

        for output in outputs:
            meta = output["meta_info"]
            self.assertGreater(meta.get("spec_verify_ct", 0), 0)
            token_logprobs = meta.get("output_token_logprobs", [])
            self.assertEqual(len(token_logprobs), len(output["output_ids"]))
            for (lp, tok_id, _), expected_id in zip(
                token_logprobs, output["output_ids"]
            ):
                self.assertEqual(tok_id, expected_id)
                self.assertIsNotNone(lp)
                self.assertTrue(math.isfinite(lp))
                self.assertLessEqual(lp, 1e-4)
            top_logprobs = meta.get("output_top_logprobs", [])
            self.assertEqual(len(top_logprobs), len(output["output_ids"]))
            self.assertTrue(all(len(step_top) == 3 for step_top in top_logprobs))

        wm_a_out, wm_b_out, wm_off_out, greedy_out = outputs
        prompt_ids_list = [
            [tok_id for _, tok_id, _ in out["meta_info"]["input_token_logprobs"]]
            for out in outputs
        ]

        # Reported logprobs for the watermarked output reflect the pre-watermark
        # target distribution, not the 0.0 logprob of a forced one-hot row.
        wm_a_lps = [lp for lp, _, _ in wm_a_out["meta_info"]["output_token_logprobs"]]
        self.assertLess(min(wm_a_lps), -0.5)
        num_prompt_tokens = wm_a_out["meta_info"]["prompt_tokens"]
        rescore = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            json={
                "input_ids": prompt_ids_list[0] + wm_a_out["output_ids"],
                "sampling_params": {
                    "temperature": 1.0,
                    "max_new_tokens": 0,
                    "watermark": {"enabled": False},
                },
                "return_logprob": True,
                "logprob_start_len": 0,
            },
            timeout=120,
        )
        self.assertEqual(rescore.status_code, 200, rescore.text)
        rescore_entries = rescore.json()["meta_info"]["input_token_logprobs"][
            num_prompt_tokens:
        ]
        self.assertEqual(len(rescore_entries), len(wm_a_out["output_ids"]))
        rescore_lps = [lp for lp, _, _ in rescore_entries]
        max_abs_diff = max(abs(a - b) for a, b in zip(wm_a_lps, rescore_lps))
        self.assertLess(max_abs_diff, 0.5)

        # Server key A request is detected under key A and null under key B.
        stats_a_on_a = _detect_tokens(
            wm_a_out["output_ids"], prompt_ids_list[0], _KEY_A
        )
        stats_a_on_b = _detect_tokens(
            wm_a_out["output_ids"], prompt_ids_list[0], _KEY_B
        )
        self.assertGreaterEqual(stats_a_on_a.num_contexts, 80)
        self.assertGreaterEqual(stats_a_on_a.z_score, 4.0)
        self.assertGreaterEqual(stats_a_on_a.z_score - stats_a_on_b.z_score, 3.0)

        # Custom key B request is detected under key B and null under key A.
        stats_b_on_b = _detect_tokens(
            wm_b_out["output_ids"], prompt_ids_list[1], _KEY_B
        )
        stats_b_on_a = _detect_tokens(
            wm_b_out["output_ids"], prompt_ids_list[1], _KEY_A
        )
        self.assertGreaterEqual(stats_b_on_b.num_contexts, 80)
        self.assertGreaterEqual(stats_b_on_b.z_score, 4.0)
        self.assertGreaterEqual(stats_b_on_b.z_score - stats_b_on_a.z_score, 3.0)

        # Unwatermarked and greedy controls carry no signal under either key.
        for ctrl_out, ctrl_prompt in (
            (wm_off_out, prompt_ids_list[2]),
            (greedy_out, prompt_ids_list[3]),
        ):
            for key in (_KEY_A, _KEY_B):
                stats = _detect_tokens(ctrl_out["output_ids"], ctrl_prompt, key)
                self.assertLess(stats.z_score, 4.0)

        # Speculative decoding accepts drafts on watermarked rows as well as controls.
        for out in outputs:
            self.assertGreater(out["meta_info"].get("spec_num_correct_drafts", 0), 0)

    def test_structured_output_stays_valid_and_detectable(self):
        schema = {
            "type": "object",
            "properties": {
                "entries": {
                    "type": "array",
                    "minItems": 6,
                    "maxItems": 6,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "minLength": 4, "maxLength": 24},
                            "habitat": {
                                "type": "string",
                                "minLength": 12,
                                "maxLength": 64,
                            },
                            "description": {
                                "type": "string",
                                "minLength": 90,
                                "maxLength": 240,
                            },
                            "evergreen": {"type": "boolean"},
                        },
                        "required": ["name", "habitat", "description", "evergreen"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["entries"],
            "additionalProperties": False,
        }
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/v1/chat/completions",
            json={
                "model": DEFAULT_TARGET_MODEL_DFLASH,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Return a field guide to six distinct trees with vivid "
                            "multi-sentence descriptions as the requested JSON."
                        ),
                    }
                ],
                "temperature": 1.0,
                "top_p": 0.95,
                "max_tokens": 1024,
                "return_token_ids": True,
                "watermark": {"enabled": True},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "tree_guide",
                        "strict": True,
                        "schema": schema,
                    },
                },
            },
            timeout=240,
        )
        self.assertEqual(response.status_code, 200, response.text)
        choice = response.json()["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop")
        parsed = json.loads(choice["message"]["content"])
        jsonschema.validate(parsed, schema)
        stats = _detect_tokens(
            choice["response_token_ids"], choice["prompt_token_ids"], _KEY_A
        )
        self.assertGreaterEqual(stats.num_contexts, 80)
        self.assertGreaterEqual(stats.z_score, 3.0)


if __name__ == "__main__":
    unittest.main()
