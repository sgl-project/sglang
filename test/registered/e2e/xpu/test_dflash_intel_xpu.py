"""DFLASH speculative decoding on Intel XPU with the intel_xpu attention backend."""

import os
import sys
import unittest

from sglang.srt.utils.device import is_xpu

# Put the `test/` root on sys.path so `registered.<...>` resolves regardless of
# cwd: CI runs each file as `python3 <full_path>` (only the file's own dir is on
# the path), and pytest inserts only the file's dir too. `test/` is three levels
# up from this file's dir (test/registered/xpu/e2e/<this>).
_TEST_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _TEST_ROOT not in sys.path:
    sys.path.insert(0, _TEST_ROOT)

# Reference the `Test*` bases as module attributes rather than importing them
# directly: pytest collects by class __name__, so a bare
# `from ... import TestDFlashServerBase` (even aliased) would make it re-collect
# the base's CUDA/flashinfer config here. Only the XPU subclass should run.
# Importing the non-`Test*` mixins is safe because unittest does not collect them.
from registered.spec.dflash import test_dflash as _dflash_base
from registered.spec.dflash.test_dflash import (
    DFlashPage256RadixMixin,
    DFlashServerContractsMixin,
    DFlashServerLaunchMixin,
)

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=1400, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)

# Appended after the base launch_args by setUpClass: the trailing
# --mem-fraction-static overrides the base 0.7, and --device selects the Intel
# GPU. Variants that need extra flags must prepend these (the base does not
# merge other_launch_args — the subclass value replaces it wholesale).
_XPU_LAUNCH_ARGS = ["--device", "xpu", "--mem-fraction-static", "0.75"]


# intel_xpu is not the XPU default (triton is, see test_dflash_triton_xpu.py), so
# it must be selected explicitly; these guard the DFLASH draft/verify path through
# XPUAttentionBackend.


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPUBackend(_dflash_base.TestDFlashServerBase):
    """Full DFLASH suite on device=xpu with the intel_xpu attention backend."""

    max_running_requests = 8
    attention_backend = "intel_xpu"
    other_launch_args = _XPU_LAUNCH_ARGS


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPUBackendPage256(
    DFlashServerLaunchMixin,
    CustomTestCase,
    DFlashServerContractsMixin,
    DFlashPage256RadixMixin,
):
    """page_size=256 + radix-attention smoke test on XPU (intel_xpu backend)."""

    page_size = 256
    max_running_requests = 8
    attention_backend = "intel_xpu"
    other_launch_args = _XPU_LAUNCH_ARGS


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPUBackendChunkedPrefill(_dflash_base.TestDFlashServerBase):
    """Chunked prefill (size 128) on XPU (intel_xpu backend)."""

    max_running_requests = 8
    attention_backend = "intel_xpu"
    other_launch_args = _XPU_LAUNCH_ARGS + ["--chunked-prefill-size", "128"]


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPUBackendNoCudaGraph(_dflash_base.TestDFlashServerBase):
    """CUDA-graph disabled on XPU (intel_xpu backend)."""

    max_running_requests = 8
    attention_backend = "intel_xpu"
    other_launch_args = _XPU_LAUNCH_ARGS + [
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
    ]


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPUBackendOverlap(
    _dflash_base.TestDFlashServerOverlap, DFlashServerContractsMixin
):
    """Overlap schedule enabled on XPU (intel_xpu backend)."""

    max_running_requests = 8
    attention_backend = "intel_xpu"
    other_launch_args = _XPU_LAUNCH_ARGS


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPUBackendOverlapPlanStream(
    _dflash_base.TestDFlashServerOverlap, DFlashServerContractsMixin
):
    """Overlap schedule with the plan stream on XPU (intel_xpu backend)."""

    overlap_plan_stream = True

    max_running_requests = 8
    attention_backend = "intel_xpu"
    other_launch_args = _XPU_LAUNCH_ARGS


if __name__ == "__main__":
    unittest.main()
