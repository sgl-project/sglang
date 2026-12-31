"""Qwen3-30B-A3B GSM8K on two MLUs. Auto and low_latency require RDMA."""

import unittest

from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.mlu.test_utils import QWEN3_30B_A3B_WEIGHTS_PATH
from sglang.test.server_fixtures.default_fixture import DefaultServerBase

register_mlu_ci(est_time=690, suite="nightly-test-2-mlu", nightly=True)


class Qwen3MoEMLUMixin(GSM8KMixin):
    model = QWEN3_30B_A3B_WEIGHTS_PATH
    gsm8k_backend = "sgl_eval"
    gsm8k_score_threshold = 0.90
    gsm8k_num_examples = 200
    gsm8k_num_threads = 32
    gsm8k_max_tokens = 1024
    gsm8k_temperature = 0


def _server_args(deepep_mode: str | None = None) -> list[str]:
    args = [
        "--tp-size",
        "2",
        "--ep-size",
        "2",
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "mlu",
        "--moe-runner-backend",
        "mlu",
        "--moe-a2a-backend",
        "mlu" if deepep_mode else "none",
        "--chunked-prefill-size",
        "4096",
        "--max-running-requests",
        "32",
        "--cuda-graph-backend-prefill",
        "breakable",
        "--cuda-graph-bs-prefill",
        "128",
        "512",
        "1024",
        "2048",
        "4096",
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
    ]
    if deepep_mode:
        args += ["--deepep-mode", deepep_mode]
    if deepep_mode == "normal":
        # All2AllV cannot run inside a full decode graph.
        args += ["--cuda-graph-backend-decode", "disabled"]
    else:
        args += [
            "--cuda-graph-backend-decode",
            "full",
            "--cuda-graph-max-bs-decode",
            "32",
        ]
    return args


class TestQwen3MoEStandardMLU(Qwen3MoEMLUMixin, DefaultServerBase):
    other_args = _server_args()


class TestQwen3MoEMLUAuto(Qwen3MoEMLUMixin, DefaultServerBase):
    other_args = _server_args("auto")


class TestQwen3MoEMLUNormal(Qwen3MoEMLUMixin, DefaultServerBase):
    other_args = _server_args("normal")


class TestQwen3MoEMLULowLatency(Qwen3MoEMLUMixin, DefaultServerBase):
    other_args = _server_args("low_latency")


if __name__ == "__main__":
    unittest.main()
