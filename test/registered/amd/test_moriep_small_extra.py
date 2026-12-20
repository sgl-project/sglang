import unittest

from test_moriep_small import MoriEPMixin, eplb_args, mtp_args

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# MoRI EP configs split out of test_moriep_small.py to keep the PR stage
# short; this file runs nightly.
register_amd_ci(est_time=3000, suite="nightly-test-8-gpu-amd", nightly=True)


class TestMTP(MoriEPMixin, CustomTestCase):
    extra_args = mtp_args
    min_accept_length = 2.8


class TestLowLatency(MoriEPMixin, CustomTestCase):
    extra_args = ["--deepep-mode", "low_latency"]


class TestTBOwithLowLatency(MoriEPMixin, CustomTestCase):
    extra_args = ["--deepep-mode", "low_latency", "--enable-two-batch-overlap"]


class TestMTPwithTBOLowLatency(MoriEPMixin, CustomTestCase):
    extra_args = mtp_args + [
        "--deepep-mode",
        "low_latency",
        "--enable-two-batch-overlap",
        "--disable-overlap-schedule",
    ]
    min_accept_length = 2.8
    enable_sdma = True


class TestEPLBMoriStat(MoriEPMixin, CustomTestCase):
    """EPLB with mori backend, stat mode (on_select_experts path)."""

    extra_args = eplb_args + [
        "--deepep-mode",
        "normal",
        "--expert-distribution-recorder-mode",
        "stat",
        "--disable-overlap-schedule",
    ]
    eplb_chunk_size = "32"


if __name__ == "__main__":
    unittest.main()
