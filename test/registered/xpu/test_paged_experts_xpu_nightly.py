"""Paged experts on XPU match the unpaged model (``test_paged_experts_xpu``), with decode captured,
on the models the per-commit runners do not cache: bf16 experts on XPU's default MoE kernel and on
triton, and MXFP4 experts loaded from one tensor per layer and repacked."""

import unittest

import test_paged_experts_xpu as base

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST_MXFP4_WITH_MOE,
    CustomTestCase,
)

register_xpu_ci(est_time=420, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)
register_xpu_ci(est_time=420, suite="nightly-kernel-wheel-test-1-gpu-xpu", nightly=True)


@unittest.skipUnless(is_xpu(), "paged experts on XPU")
class TestPagedExpertsXpuBf16(base._PagedMatchesUnpaged, CustomTestCase):
    """Unquantized experts on XPU's default kernel (sgl-kernel-xpu)."""

    model = "Qwen/Qwen3-30B-A3B"
    server_args = [*base._FOUR_LAYERS, *base.DECODE_GRAPH]


@unittest.skipUnless(is_xpu(), "paged experts on XPU")
class TestPagedExpertsXpuBf16Triton(base._PagedMatchesUnpaged, CustomTestCase):
    model = "Qwen/Qwen3-30B-A3B"
    server_args = [
        *base._FOUR_LAYERS,
        *base.DECODE_GRAPH,
        "--moe-runner-backend",
        "triton",
    ]


@unittest.skipUnless(is_xpu(), "paged experts on XPU")
class TestPagedExpertsXpuMxfp4(base._PagedMatchesUnpaged, CustomTestCase):
    """MXFP4 experts (16 of 32 resident), loaded from one tensor per layer and repacked."""

    model = DEFAULT_MODEL_NAME_FOR_TEST_MXFP4_WITH_MOE
    server_args = base.DECODE_GRAPH


if __name__ == "__main__":
    unittest.main(verbosity=3)
