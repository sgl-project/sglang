"""KV-canary end-to-end on Intel XPU.

Exercises ``--kv-canary`` on ``--device xpu``, where the write / verify /
plan-entries / info kernels come from sgl-kernel-xpu and decode runs as a
captured graph.

Both directions are needed: a dispatch shim that silently no-oped would pass the
baseline too, so only an injected corruption going *undetected* separates a
working kernel from a dead one.
"""

from __future__ import annotations

import unittest

from sglang.srt.kv_canary.config import CanaryMode
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.kv_canary.e2e_base import CanaryE2EBase

register_xpu_ci(est_time=600, suite="extra-scheduled-test-1-gpu-xpu")

# XPU decode graphs are opt-in, and the canary must be checked under graph replay.
_XPU_SERVER_ARGS = (
    "--device",
    "xpu",
    "--disable-prefill-cuda-graph",
    "--cuda-graph-backend-decode",
    "full",
)


class _XPUCanaryE2EBase(CanaryE2EBase):
    """Shared XPU server config for the cases below.

    The workload is smaller than the CUDA-tuned defaults on the shared base so the
    case fits the XPU CI time budget.
    """

    model_mode = "mha"
    kv_canary_mode = CanaryMode.LOG
    extra_server_args = _XPU_SERVER_ARGS
    # Enough decode steps for the chain to span several forwards.
    default_parallel_n = 2
    default_max_new_tokens = 32
    default_request_timeout = 120.0


class TestXPUCanaryBaseline(_XPUCanaryE2EBase):
    """Clean XPU canary run: no violations, all requests succeed."""

    def test_no_violation(self) -> None:
        self.send_parallel_requests()
        self.assert_no_violation(wait_seconds=2.0)


class TestXPUCanaryRealKvBaseline(_XPUCanaryE2EBase):
    """Clean run with real-KV fingerprinting on, the kernels' other fold path.

    ``--kv-canary-real-data partial`` is what makes verify/write read the KV pool
    itself; without a case that sets it, the real-KV gather stays
    unexecuted on XPU no matter how many chain-only cases pass.
    """

    extra_server_args = (*_XPU_SERVER_ARGS, "--kv-canary-real-data", "partial")

    def test_no_violation(self) -> None:
        self.send_parallel_requests()
        self.assert_no_violation(wait_seconds=2.0)


class TestXPUCanaryPerturbDetected(_XPUCanaryE2EBase):
    """Injected req_to_token corruption must be detected on XPU."""

    extra_env = {
        # Every forward, so the short workload cannot end before it fires.
        "SGLANG_KV_CANARY_PERTURB_REQ_TO_TOKEN_PROB": "1.0",
        "SGLANG_KV_CANARY_PERTURB_WARMUP_STEPS": "0",
        # Corrupting the slot mapping looks like a pool leak to the on-idle checker.
        # Expected here, so strict mode stays off or the scheduler crashes before we
        # can assert.
        "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "0",
    }

    def test_req_to_token_perturbation_reports_chain_hash_violation(self) -> None:
        self.send_parallel_requests()
        self.assert_per_forward_violation_reported(fail_reason="verify_chain_hash")


if __name__ == "__main__":
    unittest.main()
