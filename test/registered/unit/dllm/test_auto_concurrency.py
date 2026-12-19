from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.dllm.config import DllmConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "tokens,workspace_mib,prefill,expected",
    [
        (15 * 4096, 8192, 16384, 15),  # KV capacity
        (32 * 4096, 256, 16384, 4),  # 32 MiB per block, half reserved
        (32 * 4096, 8192, 96, 3),  # prefill budget
        (2048, 0, 32, 1),  # retain single-request fallback
    ],
)
def test_dllm_memory_budget(tokens, workspace_mib, prefill, expected):
    cfg = DllmConfig("LowConfidence", {}, 32, 1, 1)
    assert (
        cfg.default_running_requests(
            token_capacity=tokens,
            context_len=4096,
            vocab_size=131072,
            workspace_bytes=workspace_mib << 20,
            max_prefill_tokens=prefill,
        )
        == expected
    )


@pytest.mark.parametrize("requested,expected", [(None, 15), (1, 1), (20, 20)])
def test_scheduler_limit(requested, expected):
    args = SimpleNamespace(
        model_path="sdar",
        revision=None,
        dllm_algorithm="LowConfidence",
        dllm_algorithm_config=None,
        max_running_requests=requested,
        dllm_fdfo=True,
    )
    model = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["SDARForCausalLM"])
    )
    with patch(
        "sglang.srt.dllm.config.ModelConfig.from_server_args", return_value=model
    ):
        cfg = DllmConfig.from_server_args(args, default_max_running_requests=15)
    assert cfg.max_running_requests == expected


@pytest.mark.parametrize(
    "algorithm,expected",
    [(None, [1, 2, 4, 8]), ("LowConfidence", [1, 2, 3]), ("Gemma4Renoise", [1, 2, 3])],
)
def test_decode_capture_limit(algorithm, expected):
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        get_batch_sizes_to_capture,
    )
    from sglang.srt.runtime_context import get_context

    runner = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(size=8), max_running_requests=3
    )
    with get_context().override_server_args(
        device="cuda",
        tp_size=1,
        dllm_algorithm=algorithm,
        enable_torch_compile=False,
        enable_two_batch_overlap=False,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(backend="default", bs=[1, 2, 4, 8])
        ),
    ):
        capture, _ = get_batch_sizes_to_capture(runner, gathered_buffer_required=False)
        assert capture == expected
