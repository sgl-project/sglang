"""BMG DeepSeek-V2-Lite-Chat-FP8 GSM8K Completion Evaluation Test (1-GPU)

Tests DeepSeek-V2-Lite-Chat-FP8 with basic configuration using few-shot completion
benchmark on XPU.
"""

import ast
import os
import re
import time
import unittest
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST_FP8_WITH_MOE,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    is_in_ci,
    popen_launch_server,
    write_github_step_summary,
)
from sglang.utils import download_and_cache_file, read_jsonl

register_xpu_ci(est_time=2400, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)

INVALID = -9999999


@dataclass
class ModelConfig:
    """Configuration for a model to test."""

    model_path: str
    accuracy_threshold: float
    tp_size: int = 1
    pp_size: int = 1
    other_args: Optional[List[str]] = None
    env_vars: Optional[dict] = None
    timeout: Optional[int] = None
    variant: Optional[str] = None

    def __post_init__(self):
        if self.other_args is None:
            self.other_args = []
        if self.env_vars is None:
            self.env_vars = {}

    def get_display_name(self) -> str:
        if self.variant:
            return f"{self.model_path} ({self.variant})"
        return self.model_path


# DeepSeek-V2-Lite-Chat-FP8 models for XPU - only basic variant for faster CI
# DP, and TC variants removed to reduce test time from ~1h to ~10min
XPU_DEEPSEEK_V2_LITE_CHAT_FP8_MODELS = [
    # DeepSeek-V2-Lite-Chat-FP8 basic
    ModelConfig(
        model_path=DEFAULT_MODEL_NAME_FOR_TEST_FP8_WITH_MOE,
        tp_size=1,
        pp_size=1,
        accuracy_threshold=0.62,
        timeout=300,
        variant="basic",
        other_args=[
            "--attention-backend",
            "triton",
            "--moe-runner-backend",
            "triton",
            "--mem-fraction-static",
            "0.7",
            "--trust-remote-code",
            "--watchdog-timeout",
            "120",  # 2 minutes for weight loading
        ],
        env_vars={
            "SGLANG_WARMUP_TIMEOUT": "600",
        },
    ),
    # MLA through the intel_xpu backend with captured decode graphs: the graph
    # replays flash_mla_decode against the workspace sized at capture time.
    ModelConfig(
        model_path=DEFAULT_MODEL_NAME_FOR_TEST_FP8_WITH_MOE,
        tp_size=1,
        pp_size=1,
        accuracy_threshold=0.62,
        timeout=600,
        variant="intel_xpu-decode-graph",
        other_args=[
            "--attention-backend",
            "intel_xpu",
            "--cuda-graph-backend-decode",
            "full",
            "--moe-runner-backend",
            "triton",
            "--mem-fraction-static",
            "0.7",
            "--trust-remote-code",
            "--watchdog-timeout",
            "120",
        ],
        env_vars={
            "SGLANG_WARMUP_TIMEOUT": "600",
        },
    ),
]


def get_one_example(lines, i, include_answer):
    """Format a single GSM8K example."""
    ret = "Question: " + lines[i]["question"] + "\nAnswer:"
    if include_answer:
        ret += " " + lines[i]["answer"]
    return ret


def get_few_shot_examples(lines, k):
    """Get k few-shot examples for prompting."""
    ret = ""
    for i in range(k):
        ret += get_one_example(lines, i, True) + "\n\n"
    return ret


def get_answer_value(answer_str):
    """Extract numerical answer from response."""
    answer_str = answer_str.replace(",", "")
    numbers = re.findall(r"\d+", answer_str)
    if len(numbers) < 1:
        return INVALID
    try:
        return ast.literal_eval(numbers[-1])
    except SyntaxError:
        return INVALID


def run_gsm8k_benchmark(
    base_url: str,
    num_questions: int = 200,
    num_shots: int = 5,
    parallel: int = 64,
) -> Tuple[float, float, float]:
    """Run GSM8K few-shot completion benchmark."""
    import sglang as sgl
    from sglang.lang.backend.runtime_endpoint import RuntimeEndpoint

    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    data_path = download_and_cache_file(url)
    lines = list(read_jsonl(data_path))

    few_shot_examples = get_few_shot_examples(lines, num_shots)

    questions = []
    labels = []
    for i in range(len(lines[:num_questions])):
        questions.append(get_one_example(lines, i, False))
        labels.append(get_answer_value(lines[i]["answer"]))
    assert all(l != INVALID for l in labels)
    arguments = [{"question": q} for q in questions]

    @sgl.function
    def few_shot_gsm8k(s, question):
        s += few_shot_examples + question
        s += sgl.gen(
            "answer", max_tokens=512, stop=["Question", "Assistant:", "<|separator|>"]
        )

    backend = RuntimeEndpoint(base_url)
    sgl.set_default_backend(backend)

    tic = time.perf_counter()
    states = few_shot_gsm8k.run_batch(
        arguments, temperature=0, num_threads=parallel, progress_bar=True
    )
    latency = time.perf_counter() - tic

    preds = [get_answer_value(states[i]["answer"]) for i in range(len(states))]
    acc = np.mean(np.array(preds) == np.array(labels))
    invalid = np.mean(np.array(preds) == INVALID)

    return float(acc), float(invalid), float(latency)


class TestDeepSeekV2LiteChatFP8EvalXPU(unittest.TestCase):
    """DeepSeek-V2-Lite-Chat-FP8 GSM8K Completion Evaluation Test for XPU BMG."""

    @classmethod
    def setUpClass(cls):
        cls.models = XPU_DEEPSEEK_V2_LITE_CHAT_FP8_MODELS
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))

    def test_deepseek_v2_lite_chat_fp8_accuracy(self):
        """Test DeepSeek-V2-Lite-Chat-FP8 models with GSM8K completion benchmark."""
        all_results = []
        summary = "### DeepSeek-V2-Lite-Chat-FP8 Models (BMG)\n\n"
        summary += "| Model | Variant | TP | Accuracy | Threshold | Status |\n"
        summary += "| ----- | ------- | -- | -------- | --------- | ------ |\n"

        for config in self.models:
            display_name = config.get_display_name()
            with self.subTest(model=display_name):
                print(f"\n{'=' * 60}")
                print(f"Testing: {display_name}")
                print(f"{'=' * 60}")

                env = os.environ.copy()
                for key, value in config.env_vars.items():
                    env[key] = value

                other_args = list(config.other_args)
                other_args.extend(["--tp", str(config.tp_size)])
                other_args.extend(["--pp-size", str(config.pp_size)])
                timeout = config.timeout or DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH

                try:
                    process = popen_launch_server(
                        model=config.model_path,
                        base_url=self.base_url,
                        timeout=timeout,
                        other_args=other_args,
                        env=env,
                    )

                    try:
                        acc, invalid, latency = run_gsm8k_benchmark(
                            self.base_url, num_questions=self.num_questions
                        )
                        passed = acc >= config.accuracy_threshold
                        status = "✅ PASS" if passed else "❌ FAIL"
                        print(
                            f"  accuracy={acc:.3f} threshold={config.accuracy_threshold} {status}"
                        )

                        all_results.append(
                            {
                                "model": display_name,
                                "accuracy": acc,
                                "passed": passed,
                            }
                        )
                        summary += f"| {config.model_path} | {config.variant or 'N/A'} | {config.tp_size} | {config.pp_size} | {acc:.3f} | {config.accuracy_threshold} | {status} |\n"
                    except Exception as e:
                        print(e)

                    finally:
                        kill_process_tree(process.pid)

                except Exception as e:
                    print(e)
                    summary += f"| {config.model_path} | {config.variant or 'N/A'} | {config.tp_size} | {config.pp_size} | N/A | {config.accuracy_threshold} | ❌ ERROR |\n"
                    all_results.append(
                        {
                            "model": display_name,
                            "accuracy": None,
                            "passed": False,
                            "error": str(e),
                        }
                    )

        if is_in_ci():
            write_github_step_summary(summary)

        failed = [r for r in all_results if not r["passed"]]
        if failed:
            raise AssertionError(f"Failed models: {[r['model'] for r in failed]}")


if __name__ == "__main__":
    unittest.main()
