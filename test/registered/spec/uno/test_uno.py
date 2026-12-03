"""End-to-end graph coverage for linear UNO on CUDA and Ascend and tree UNO on CUDA.

The test runs both modes on the same prompts. Linear UNO alternates
LoRA-draft and clean-target variants in one graph runner. Tree UNO uses a
private LoRA-draft runner before native EAGLE tree verification. Besides the
generation contract, short greedy comparisons guard lossless output parity
with autoregressive decoding, and stochastic requests guard nontrivial TPF for
both CUDA modes on a small, fixed GSM8K sample. On Ascend, each greedy and
stochastic linear decode step must replay both graph variants.
"""

import io
import os
import re
import time
import unittest
from typing import NamedTuple
from unittest.mock import patch

import requests
from huggingface_hub import snapshot_download

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_cuda_ci, register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(
    est_time=480,
    stage="extra-a",
    runner_config="1-gpu-large",
)
register_npu_ci(est_time=360, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=360, suite="nightly-test-1-npu-a3", nightly=True)

MODEL = "Qwen/Qwen3-8B"
DEFAULT_UNO_LORA_REPO = "s-sahoo/uno-qwen3-8B"
UNO_ADAPTER_FILES = (
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
)
LORA_PATH_ENV = "SGLANG_TEST_UNO_LORA_PATH"
MAX_NEW_TOKENS = 128
# AR decode and UNO verification use different kernel shapes, so compare a
# bounded greedy prefix instead of requiring full-sequence bitwise identity.
PARITY_TOKENS = 32
# One LoRA draft forward plus one clean verification forward.
FORWARDS_PER_UNO_CYCLE = 2
GRAPH_REPLAY = re.compile(
    r"Decode graph replay: .* mode=TARGET_VERIFY raw_bs=(\d+) .* variant=(lora|nolora)\b"
)
PROMPTS = (
    (
        "Question: Janet's ducks lay 16 eggs per day. She eats three for "
        "breakfast every morning and bakes muffins for her friends every day "
        "with four. She sells the remainder at the farmers' market daily for "
        "$2 per fresh duck egg. How much in dollars does she make every day "
        "at the farmers' market?\nAnswer:"
    ),
    (
        "Question: A robe takes 2 bolts of blue fiber and half that much "
        "white fiber. How many bolts in total does it take?\nAnswer:"
    ),
    (
        "Question: Josh decides to try flipping a house. He buys a house for "
        "$80,000 and then puts in $50,000 in repairs. This increased the value "
        "of the house by 150%. How much profit did he make?\nAnswer:"
    ),
)


class _UnoConfig(NamedTuple):
    name: str
    speculative_num_steps: int
    speculative_eagle_topk: int
    speculative_num_draft_tokens: int


LINEAR_CONFIG = _UnoConfig(
    name="linear",
    speculative_num_steps=1,
    speculative_eagle_topk=1,
    speculative_num_draft_tokens=8,  # F = 8
)
TREE_CONFIG = _UnoConfig(
    name="tree",
    speculative_num_steps=7,  # F = 8
    speculative_eagle_topk=16,
    speculative_num_draft_tokens=8,  # Q = 8
)


def _resolve_uno_lora_path() -> str:
    if configured_path := os.environ.get(LORA_PATH_ENV):
        return configured_path

    snapshot_path = snapshot_download(
        repo_id=DEFAULT_UNO_LORA_REPO,
        allow_patterns=list(UNO_ADAPTER_FILES),
    )
    return os.path.join(snapshot_path, "adapter")


class TestUnoLoraPathResolution(unittest.TestCase):
    def test_uses_explicit_override_without_downloading(self):
        with (
            patch.dict(os.environ, {LORA_PATH_ENV: "/tmp/uno-adapter"}),
            patch(f"{__name__}.snapshot_download") as download,
        ):
            self.assertEqual(_resolve_uno_lora_path(), "/tmp/uno-adapter")
        download.assert_not_called()

    def test_resolves_default_adapter_subdirectory(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch(
                f"{__name__}.snapshot_download", return_value="/tmp/uno-snapshot"
            ) as download,
        ):
            self.assertEqual(_resolve_uno_lora_path(), "/tmp/uno-snapshot/adapter")
        download.assert_called_once_with(
            repo_id=DEFAULT_UNO_LORA_REPO,
            allow_patterns=list(UNO_ADAPTER_FILES),
        )


class TestUnoCudaGraph(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.adapter_path = _resolve_uno_lora_path()
        cls.on_npu = is_npu()

    def _server_args(self, config: _UnoConfig | None) -> list[str]:
        args = [
            "--dtype",
            "bfloat16",
            "--attention-backend",
            "ascend" if self.on_npu else "fa3",
            "--max-running-requests",
            str(len(PROMPTS)),
            "--cuda-graph-max-bs-decode",
            str(len(PROMPTS)),
            "--mem-fraction-static",
            "0.7",
            "--disable-radix-cache",
            "--random-seed",
            "17",
        ]
        if self.on_npu:
            args.extend(["--cuda-graph-backend-decode", "full"])
        else:
            args.extend(["--page-size", "1"])
        if config is not None:
            args.extend(
                [
                    "--speculative-algorithm",
                    "UNO",
                    "--uno-lora-path",
                    self.adapter_path,
                    "--speculative-num-steps",
                    str(config.speculative_num_steps),
                    "--speculative-eagle-topk",
                    str(config.speculative_eagle_topk),
                    "--speculative-num-draft-tokens",
                    str(config.speculative_num_draft_tokens),
                ]
            )
        return args

    def _run_ar_reference(self) -> list[list[int]]:
        process = None
        try:
            process = popen_launch_server(
                MODEL,
                self.base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=self._server_args(None),
            )
            output_ids, _ = self._run_greedy_output_ids()
            return output_ids
        finally:
            if process is not None:
                terminate_and_kill_process_tree(process)

    def _run_config(self, config: _UnoConfig) -> tuple[float, list[list[int]]]:
        process = None
        graph_log = io.StringIO() if self.on_npu else None
        args = self._server_args(config)
        if graph_log is not None:
            # Count only the test requests' verify steps. The health check
            # generates a single token in prefill.
            args.append("--skip-server-warmup")
        try:
            process = popen_launch_server(
                MODEL,
                self.base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=args,
                env=(
                    {"SGLANG_LOG_DECODE_GRAPH_KEY": "1"}
                    if graph_log is not None
                    else None
                ),
                return_stdout_stderr=(
                    (graph_log, graph_log) if graph_log is not None else None
                ),
            )
            greedy_output_ids, greedy_verify_ct = self._run_greedy_output_ids()
            if graph_log is not None:
                self._assert_graph_replays(graph_log, greedy_verify_ct, "greedy")
            tpf, sampling_verify_ct = self._run_generation_contract(config)
            if graph_log is not None:
                self._assert_graph_replays(
                    graph_log,
                    greedy_verify_ct + sampling_verify_ct,
                    "greedy and sampling",
                )
            return tpf, greedy_output_ids
        finally:
            if process is not None:
                terminate_and_kill_process_tree(process)

    def _assert_graph_replays(
        self, log: io.StringIO, verify_ct: int, phase: str
    ) -> None:
        self.assertGreater(verify_ct, 0, f"{phase}: no verify steps")
        expected = {"lora": verify_ct, "nolora": verify_ct}
        # A replay can serve multiple requests. Count real batch rows to match
        # the sum of per-request verify counts. Allow the log reader to catch up.
        deadline = time.monotonic() + 10
        while True:
            replayed = {"lora": 0, "nolora": 0}
            for raw_bs, variant in GRAPH_REPLAY.findall(log.getvalue()):
                replayed[variant] += int(raw_bs)
            if replayed == expected or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        self.assertEqual(replayed, expected, f"{phase}: replayed UNO rows by variant")

    def _run_greedy_output_ids(self) -> tuple[list[list[int]], int]:
        # A list-valued request can be admitted with different prefill batch
        # shapes across server launches. Run each parity prompt at BS1 so the
        # AR and UNO comparisons use the same execution shape.
        output_ids = []
        verify_ct = 0
        for prompt in PROMPTS:
            response = requests.post(
                self.base_url + "/generate",
                json={
                    "text": prompt,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": PARITY_TOKENS,
                        "ignore_eos": True,
                    },
                },
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            )
            self.assertEqual(response.status_code, 200, response.text)

            result = response.json()
            self.assertIn("output_ids", result, result)
            self.assertEqual(
                len(result["output_ids"]),
                PARITY_TOKENS,
                f"Wrong greedy output length for prompt {prompt!r}",
            )
            output_ids.append(result["output_ids"])
            verify_ct += result["meta_info"].get("spec_verify_ct", 0)
        return output_ids, verify_ct

    def _assert_ar_parity(
        self,
        mode: str,
        actual: list[list[int]],
        expected: list[list[int]],
    ) -> None:
        for prompt, actual_ids, expected_ids in zip(PROMPTS, actual, expected):
            self.assertEqual(
                actual_ids,
                expected_ids,
                f"{mode} UNO diverged from AR within the first "
                f"{PARITY_TOKENS} tokens for prompt {prompt!r}",
            )

    def _run_generation_contract(self, config: _UnoConfig) -> tuple[float, int]:
        server_info = requests.get(self.base_url + "/server_info", timeout=30).json()
        self.assertEqual(
            server_info["speculative_eagle_topk"], config.speculative_eagle_topk
        )
        self.assertEqual(
            server_info["speculative_num_steps"], config.speculative_num_steps
        )
        self.assertEqual(
            server_info["speculative_num_draft_tokens"],
            config.speculative_num_draft_tokens,
        )

        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": PROMPTS,
                "sampling_params": {
                    "temperature": 0.7,
                    "top_k": 50,
                    "top_p": 0.95,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "ignore_eos": True,
                },
            },
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        )
        self.assertEqual(response.status_code, 200, response.text)

        results = response.json()
        self.assertEqual(len(results), len(PROMPTS))
        total_completion_tokens = 0
        total_verify_ct = 0
        total_correct_drafts = 0
        for result in results:
            self.assertTrue(result["text"].strip())
            meta_info = result["meta_info"]
            self.assertEqual(meta_info["completion_tokens"], MAX_NEW_TOKENS)
            total_completion_tokens += meta_info["completion_tokens"]
            total_verify_ct += meta_info.get("spec_verify_ct", 0)
            total_correct_drafts += meta_info.get("spec_num_correct_drafts", 0)

        self.assertGreater(
            total_verify_ct, 0, f"{config.name} performed no verify steps"
        )
        total_forwards = FORWARDS_PER_UNO_CYCLE * total_verify_ct
        tpf = total_completion_tokens / total_forwards
        if self.on_npu:
            self.assertGreater(total_correct_drafts, 0, "no UNO draft tokens accepted")
        else:
            self.assertGreater(
                tpf,
                1.5,
                f"{config.name} did not advance beyond autoregressive decoding: {tpf=}",
            )
        return tpf, total_verify_ct

    def test_ar_parity_and_nontrivial_tpf(self):
        ar_output_ids = self._run_ar_reference()

        linear_tpf, linear_output_ids = self._run_config(LINEAR_CONFIG)
        self._assert_ar_parity("Linear", linear_output_ids, ar_output_ids)
        print(f"UNO GSM8K sample: {linear_tpf=:.3f}")

        if not self.on_npu:
            tree_tpf, tree_output_ids = self._run_config(TREE_CONFIG)
            self._assert_ar_parity("Tree", tree_output_ids, ar_output_ids)
            print(f"UNO GSM8K sample: {tree_tpf=:.3f}")


if __name__ == "__main__":
    unittest.main()
