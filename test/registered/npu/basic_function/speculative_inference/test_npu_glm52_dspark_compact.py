"""Exercise full-graph GLM-5.2 compact verify with busy and idle attention-DP groups."""

import os
from pathlib import Path
from uuid import uuid4

import pytest
import requests
from prometheus_client.parser import text_string_to_metric_families

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
)

register_npu_ci(est_time=900, suite="extra-b-test-16-npu-a3", nightly=True)


def decode_graph_passes():
    response = requests.get(f"{DEFAULT_URL_FOR_TEST}/metrics", timeout=15)
    response.raise_for_status()
    return sum(
        sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name == "sglang:cuda_graph_passes_total"
        and sample.labels.get("mode") == "decode_cuda_graph"
    )


def test_glm52_dspark_compact_attention_dp():
    from sglang.test.ascend.e2e.test_npu_performance_utils import (
        GLM_5_2_W8A8_MODEL_PATH,
    )

    target = Path(os.getenv("SGLANG_TEST_GLM52_TARGET", GLM_5_2_W8A8_MODEL_PATH))
    draft = Path(
        os.getenv("SGLANG_TEST_GLM52_DRAFT", target.parent / "GLM-5.2-DSpark-NPU-0805")
    )
    if not (draft / "config.json").is_file() and not os.getenv(
        "SGLANG_TEST_GLM52_DRAFT"
    ):
        pytest.skip(
            "Mount the Ascend GLM-5.2 DSpark draft or set SGLANG_TEST_GLM52_DRAFT"
        )
    for model in (target, draft):
        assert (model / "config.json").is_file(), model

    admin_key = uuid4().hex
    server = popen_launch_server(
        str(target),
        DEFAULT_URL_FOR_TEST,
        timeout=max(DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH, 1200),
        device="npu",
        other_args=[
            "--device",
            "npu",
            "--attention-backend",
            "ascend",
            "--quantization",
            "modelslim",
            "--trust-remote-code",
            "--tp-size",
            "16",
            "--attn-dp-size",
            "4",
            "--enable-dp-lm-head",
            "--moe-a2a-backend",
            "deepep",
            "--deepep-mode",
            "auto",
            "--context-length",
            "2048",
            "--max-total-tokens",
            "4096",
            "--chunked-prefill-size",
            "1024",
            "--max-running-requests",
            "16",
            "--mem-fraction-static",
            "0.915",
            "--speculative-algorithm",
            "DSPARK",
            "--speculative-draft-model-path",
            str(draft),
            "--speculative-draft-attention-backend",
            "ascend",
            "--speculative-draft-model-quantization",
            "unquant",
            "--speculative-dspark-block-size",
            "8",
            "--speculative-num-draft-tokens",
            "9",
            "--cuda-graph-backend-decode",
            "full",
            "--cuda-graph-bs-decode",
            "4",
            "--admin-api-key",
            admin_key,
            "--enable-metrics",
        ],
        env={
            "SGLANG_RAGGED_VERIFY_MODE": "compact",
            "SGLANG_SCHEDULER_SKIP_ALL_GATHER": "0",
            "SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION": "0",
            "SGLANG_SIMULATE_ACC_LEN": "0",
            "SGLANG_NPU_GLM_DSPARK_APPLY_QUAROT_TO_DRAFT": "True",
            "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
            "HCCL_BUFFSIZE": "512",
            "DEEPEP_HCCL_BUFFSIZE": "512",
            "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "64",
        },
    )
    try:
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/set_internal_state",
            headers={"Authorization": f"Bearer {admin_key}"},
            json={"server_args": {"dspark_force_budget_frac": 0.25}},
            timeout=30,
        )
        response.raise_for_status()
        updated = response.json()
        assert updated and all(value is True for value in updated), updated
        for rank in (0, 1):
            before = decode_graph_passes()
            response = requests.post(
                f"{DEFAULT_URL_FOR_TEST}/generate",
                json={
                    "text": "What is the capital of France?",
                    "routed_dp_rank": rank,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 64,
                        "ignore_eos": True,
                    },
                },
                timeout=180,
            )
            response.raise_for_status()
            meta = response.json()["meta_info"]
            assert meta["dp_rank"] == rank
            assert meta["completion_tokens"] == 64
            assert meta["spec_verify_ct"] > 1
            assert any(meta["spec_cap_lens_histogram"][1:9]), meta
            assert decode_graph_passes() > before
    finally:
        kill_process_tree(server.pid)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-rs"]))
