"""DSPARK speculative decoding on Intel XPU."""

import importlib.metadata
import os
import sys
import unittest

from packaging.version import Version

from sglang.srt.utils import is_xpu

# Put the `test/` root on sys.path so `registered.<...>` resolves regardless of
# cwd: CI runs each file as `python3 <full_path>` (only the file's own dir is on
# the path), and pytest inserts only the file's dir too. `test/` is three levels
# up from this file's dir (test/registered/e2e/xpu/<this>).
_TEST_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _TEST_ROOT not in sys.path:
    sys.path.insert(0, _TEST_ROOT)

# Reference the shared mixin as a module attribute rather than importing the
# Test* names: pytest collects by class __name__, so importing the base module's
# CUDA TestBasicSanityDSpark here would re-collect it under the XPU file. Only the
# XPU subclasses below should run.
from registered.core import test_basic_sanity_dspark as _dspark_base

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.kits.spec_server_kits import SpecLogprobKit
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(
    est_time=3000,
    suite="nightly-kernel-main-test-2-gpu-xpu",
    nightly=True,
)


def _oneccl_at_least(version: str) -> bool:
    try:
        return Version(importlib.metadata.version("oneccl")) >= Version(version)
    except importlib.metadata.PackageNotFoundError:
        return False


def _skip_decode_match_prefill_on_production_numerics(self):
    # Decode (verify rows) and prefill-rescore run the GEMMs and attention at different
    # shapes, so the deep logit tail drifts while sampled and top-k tokens match; the
    # *LogprobDeterministic classes assert the exact match instead.
    self.skipTest("decode-vs-prefill deep-tail drift is batch variance")


_LOGPROB_KIT_TESTS = frozenset(n for n in dir(SpecLogprobKit) if n.startswith("test_"))


def _only_logprob_kit_tests(cls):
    """Drop every inherited test outside SpecLogprobKit, so a deterministic class
    reuses its production class's launch config without rerunning the full suite."""
    for name in dir(cls):
        if name.startswith("test_") and name not in _LOGPROB_KIT_TESTS:
            setattr(cls, name, None)
    return cls


@unittest.skipUnless(is_xpu(), "Intel XPU required")
class TestBasicSanityDSparkXpuTriton(_dspark_base._DSparkSanityMixin, CustomTestCase):
    attention_backend = "triton"
    draft_attention_backend = "triton"
    max_running_requests = "2"
    mem_fraction_static = "0.75"
    chunked_prefill_size = "1024"
    extra_launch_args = ["--tp", "2", "--dtype", "bfloat16"]

    test_logprob_decode_match_prefill = (
        _skip_decode_match_prefill_on_production_numerics
    )


@unittest.skipUnless(is_xpu(), "Intel XPU required")
class TestBasicSanityDSparkXpuIntelXpu(_dspark_base._DSparkSanityMixin, CustomTestCase):
    attention_backend = "intel_xpu"
    draft_attention_backend = "intel_xpu"
    page_size = "128"
    mem_fraction_static = "0.85"
    max_running_requests = "2"
    chunked_prefill_size = "512"
    extra_launch_args = ["--tp", "2", "--dtype", "bfloat16"]

    test_logprob_decode_match_prefill = (
        _skip_decode_match_prefill_on_production_numerics
    )


@unittest.skipUnless(
    is_xpu() and _oneccl_at_least("2022.1.2"),
    "XPU decode graph with --tp 2 needs oneccl>=2022.1.2",
)
class TestBasicSanityDSparkXpuIntelXpuDecodeGraph(TestBasicSanityDSparkXpuIntelXpu):
    extra_launch_args = TestBasicSanityDSparkXpuIntelXpu.extra_launch_args + [
        "--cuda-graph-backend-decode",
        "full",
    ]


class _DeterministicLogprobChecks:
    """With --enable-deterministic-inference the GEMMs are batch-invariant and verify
    runs the same unified attention as prefill, so decode and prefill agree exactly."""

    # Bit-identical paths; the floor only absorbs a stray ulp.
    logprob_match_delta = 1e-4
    test_logprob_decode_match_prefill = SpecLogprobKit.test_logprob_decode_match_prefill


@unittest.skipUnless(is_xpu(), "Intel XPU required")
@_only_logprob_kit_tests
class TestDSparkXpuTritonLogprobDeterministic(
    _DeterministicLogprobChecks, TestBasicSanityDSparkXpuTriton
):
    extra_launch_args = TestBasicSanityDSparkXpuTriton.extra_launch_args + [
        "--enable-deterministic-inference"
    ]


@unittest.skipUnless(is_xpu(), "Intel XPU required")
@_only_logprob_kit_tests
class TestDSparkXpuIntelXpuLogprobDeterministic(
    _DeterministicLogprobChecks, TestBasicSanityDSparkXpuIntelXpu
):
    extra_launch_args = TestBasicSanityDSparkXpuIntelXpu.extra_launch_args + [
        "--enable-deterministic-inference"
    ]


if __name__ == "__main__":
    unittest.main()
