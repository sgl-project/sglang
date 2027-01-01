from __future__ import annotations

import io
import json
import subprocess
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from sglang.benchmark.server_traffic import run_benchmark
from sglang.srt.utils import kill_process_tree
from sglang.test.kv_canary.violation_log_utils import (
    assert_no_violation_in_log,
    protected_tokens_by_runner,
)
from sglang.test.test_utils import (
    DEFAULT_MLA_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    get_benchmark_args,
    popen_launch_server,
)

# An MLA model's config with two layers (one dense, one MoE): dummy weights fit any runner.
MOCK_MLA_MODEL_PATH = DEFAULT_MLA_MODEL_NAME_FOR_TEST
MOCK_MLA_MODEL_ARGS: tuple[str, ...] = (
    "--trust-remote-code",
    "--json-model-override-args",
    json.dumps({"num_hidden_layers": 2}),
)

# DeepSeek-V3.2's config with two (dense) layers: DSA latent rows and index keys.
MOCK_DSA_MODEL_PATH = "deepseek-ai/DeepSeek-V3.2"
MOCK_DSA_MODEL_ARGS: tuple[str, ...] = (
    "--json-model-override-args",
    json.dumps({"num_hidden_layers": 2}),
)

MOCK_MODEL_PATH = "Qwen/Qwen3-0.6B"

# DeepSeek-V3 cut to its first two layers (both dense); its NextN layer, an MoE
# layer over an MLA pool, is the EAGLE draft. Both mocks drop the checkpoint's
# FP8 quantization: their FP8 GEMMs would JIT-compile for every shape at startup.
MOCK_NEXTN_MODEL_PATH = "deepseek-ai/DeepSeek-V3"
MOCK_NEXTN_MODEL_ARGS: tuple[str, ...] = (
    "--trust-remote-code",
    "--json-model-override-args",
    json.dumps({"num_hidden_layers": 2, "quantization_config": None}),
)

# MiMo-V2-Flash cut to one full-attention and one sliding-window layer, both
# dense; its three MTP layers draft one step each (multi-layer EAGLE).
MOCK_MTP_MODEL_PATH = "XiaomiMiMo/MiMo-V2-Flash"
MOCK_MTP_MODEL_ARGS: tuple[str, ...] = (
    "--trust-remote-code",
    "--json-model-override-args",
    json.dumps(
        {
            "num_hidden_layers": 2,
            "hybrid_layer_pattern": [0, 1],
            "moe_layer_freq": [0, 0],
            "quantization_config": None,
        }
    ),
)

# Hybrid linear-attention models: one full-attention layer, MHA in the first,
# MLA in the second; the rest are linear-attention layers with recurrent state.
MOCK_HYBRID_LINEAR_MODEL_PATH = "yujiepan/qwen3.5-tiny-random"
MOCK_HYBRID_LINEAR_MLA_MODEL_PATH = "yujiepan/kimi-linear-tiny-random"

_MOCK_MODEL_SERVER_ARGS_NO_CANARY: list[str] = [
    "--load-format",
    "dummy",
    "--sampling-backend",
    "token_oracle",
    "--cuda-graph-backend-prefill=disabled",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class MockModelBenchResult:
    result: dict[str, Any]
    stdout: str
    stderr: str
    server_return_code: int | None
    workload_start: tuple[int, int]

    @property
    def log_text(self) -> str:
        return self.stdout + self.stderr

    def log_tail(self, length: int = 2000) -> str:
        return self.log_text[-length:]

    def assert_canary_checked(self, runners: Sequence[str] = ("target",)) -> None:
        """Require counter growth during traffic, excluding startup and warmup."""
        out, err = self.workload_start
        counts = protected_tokens_by_runner(self.stdout[out:] + self.stderr[err:])
        for runner in runners:
            samples = counts.get(runner, [])
            if len(samples) < 2 or samples[-1] <= samples[0]:
                raise AssertionError(
                    f"{runner} protected tokens did not increase: {samples}.\n{self.log_tail()}"
                )


def mock_model_server_args(*extra_args: str, canary_mode: str = "raise") -> list[str]:
    return [
        *_MOCK_MODEL_SERVER_ARGS_NO_CANARY,
        "--kv-canary",
        canary_mode,
        *extra_args,
    ]


def mock_model_server_env(
    *, input_check_enabled: bool = True, token_check_enabled: bool = False
) -> dict[str, str]:
    """Return env overrides for popen_launch_server in mock-model + canary mode.
    ``token_check_enabled`` compares each verified row's token with the request's
    tokens. Both eager and replayed forwards see the current packed history."""
    env = {
        "SGLANG_KV_CANARY_ENABLE_WRITE_INPUT_ASSERT": (
            "1" if input_check_enabled else "0"
        ),
        "SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE": "1",
    }
    if token_check_enabled:
        env["SGLANG_KV_CANARY_ENABLE_VERIFY_TOKEN_ASSERT"] = "1"
    return env


def run_mock_model_bench_server_traffic(
    *,
    extra_server_args: Sequence[str],
    input_check_enabled: bool = True,
    token_check_enabled: bool = False,
    num_prompts: int = 32,
    random_input_len: int = 6144,
    random_output_len: int = 1024,
    model_path: str = MOCK_MODEL_PATH,
    extra_env: Mapping[str, str] | None = None,
) -> MockModelBenchResult:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    process: subprocess.Popen[Any] | None = None
    try:
        process = popen_launch_server(
            model_path,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=mock_model_server_args(*extra_server_args),
            env={
                **mock_model_server_env(
                    input_check_enabled=input_check_enabled,
                    token_check_enabled=token_check_enabled,
                ),
                # Speculative decoding can finish in fewer than 200 steps.
                "SGLANG_KV_CANARY_STATS_PRINT_EVERY_N_STEPS": "16",
                **(extra_env or {}),
            },
            return_stdout_stderr=(stdout_buf, stderr_buf),
        )

        args = get_benchmark_args(
            base_url=DEFAULT_URL_FOR_TEST,
            dataset_name="random",
            tokenizer=model_path,
            num_prompts=num_prompts,
            random_input_len=random_input_len,
            random_output_len=random_output_len,
            request_rate=float("inf"),
            max_concurrency=num_prompts,
        )
        args.random_range_ratio = 1.0
        args.warmup_requests = 0
        args.disable_tqdm = True

        workload_start = stdout_buf.tell(), stderr_buf.tell()
        result = run_benchmark(args)
        server_return_code = process.poll()
        bench_result = MockModelBenchResult(
            result=result,
            stdout=stdout_buf.getvalue(),
            stderr=stderr_buf.getvalue(),
            server_return_code=server_return_code,
            workload_start=workload_start,
        )
        _assert_mock_model_bench_succeeded(
            bench_result=bench_result,
            expected_completed=num_prompts,
        )

        return bench_result
    finally:
        if process is not None:
            kill_process_tree(process.pid)


def _assert_mock_model_bench_succeeded(
    *,
    bench_result: MockModelBenchResult,
    expected_completed: int,
) -> None:
    completed = bench_result.result.get("completed")
    if completed != expected_completed:
        raise AssertionError(
            f"Expected {expected_completed} completed requests, got {completed}"
        )

    if bench_result.server_return_code is not None:
        raise AssertionError(
            f"Mock-model server exited with code {bench_result.server_return_code}.\n{bench_result.log_tail()}"
        )

    assert_no_violation_in_log(bench_result.log_text)
