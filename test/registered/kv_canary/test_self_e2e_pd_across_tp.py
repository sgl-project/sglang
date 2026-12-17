"""PD with the KV canary when the decode runs another attention TP size than its
prefill: each decode rank takes one prefill rank's labels, so only labels every
rank writes alike pair. MHA labels carry identity only; MLA latent rows, which
every rank holds whole, keep their fingerprint. The staging buffer, which only
gathers K/V across TP sizes, runs here too."""

from __future__ import annotations

import unittest

from sglang.srt.kv_canary.perturb.config import TargetGroupKind
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary.pd_fixture import CanaryPDFixture

register_cuda_ci(est_time=780, stage="extra-b", runner_config="4-gpu-h100")

_IDENTITY_ONLY = ("--kv-canary-real-data", "none")
_ALL_BYTES = ("--kv-canary-real-data", "all")
_STAGING = {
    "SGLANG_DISAGG_STAGING_BUFFER": "1",
    "SGLANG_DISAGG_STAGING_POOL_SIZE_MB": "1024",
}
# The decode's request table points a prefix position at another row.
_DECODE_REQ_TO_TOKEN = {
    "SGLANG_KV_CANARY_PERTURB_REQ_TO_TOKEN_PROB": "0.1",
    "SGLANG_KV_CANARY_PERTURB_WARMUP_STEPS": "0",
    # The swapped slot is the corruption under test, not a leak.
    "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "0",
    "SGLANG_INVARIANT_CHECK": "0",
}
# A byte flips in rows the prefill sealed; only the decode reads them again.
_PREFILL_BYTE_FLIP = {
    "SGLANG_KV_CANARY_PERTURB_REAL_KV_POST_FORWARD_PROB": "1.0",
    "SGLANG_KV_CANARY_PERTURB_TARGET_GROUP": str(TargetGroupKind.FULL),
    "SGLANG_KV_CANARY_PERTURB_WARMUP_STEPS": "0",
}


class _PrefillTp1DecodeTp2(CanaryPDFixture):
    prefill_tp_size = 1
    decode_tp_size = 2
    decode_base_gpu_id = 1

    def assert_both_sides_clean(self) -> None:
        self.send_parallel_short_requests(n=4, distinct_prompts=True)
        self.assert_no_violation(side="prefill")
        self.assert_no_violation(side="decode")

    def assert_decode_reports(self, fail_reason: str) -> None:
        self.send_parallel_short_requests(n=4, distinct_prompts=True)
        self.assert_per_forward_violation_reported(
            fail_reason=fail_reason, side="decode", flush_wait_seconds=4.0
        )


class TestPDAcrossTpIdentity(_PrefillTp1DecodeTp2):
    """Every decode rank receives and checks the label rows."""

    model_mode = "mha"
    extra_server_args = _IDENTITY_ONLY

    def test_both_sides_run_clean(self) -> None:
        self.assert_both_sides_clean()


class TestPDAcrossTpIdentityPerturb(_PrefillTp1DecodeTp2):
    model_mode = "mha"
    extra_server_args = _IDENTITY_ONLY
    extra_decode_env = _DECODE_REQ_TO_TOKEN

    def test_a_damaged_request_row_is_reported(self) -> None:
        self.assert_decode_reports("verify_chain_hash")


class TestPDAcrossTpMla(_PrefillTp1DecodeTp2):
    model_mode = "mla_mock"
    extra_server_args = _ALL_BYTES

    def test_both_sides_run_clean(self) -> None:
        self.assert_both_sides_clean()


class TestPDAcrossTpMlaPerturb(_PrefillTp1DecodeTp2):
    model_mode = "mla_mock"
    extra_server_args = _ALL_BYTES
    extra_prefill_env = _PREFILL_BYTE_FLIP

    def test_a_flipped_latent_byte_is_reported(self) -> None:
        self.assert_decode_reports("verify_real_kv_hash")


class TestPDStaging(_PrefillTp1DecodeTp2):
    """K/V travel through the staging buffers; the labels beside them."""

    model_mode = "mha"
    extra_server_args = _IDENTITY_ONLY
    extra_prefill_env = _STAGING
    extra_decode_env = _STAGING

    def test_both_sides_run_clean(self) -> None:
        self.assert_both_sides_clean()


class TestPDStagingPerturb(_PrefillTp1DecodeTp2):
    model_mode = "mha"
    extra_server_args = _IDENTITY_ONLY
    extra_prefill_env = _STAGING
    extra_decode_env = {**_STAGING, **_DECODE_REQ_TO_TOKEN}

    def test_a_damaged_request_row_is_reported(self) -> None:
        self.assert_decode_reports("verify_chain_hash")


if __name__ == "__main__":
    unittest.main()
