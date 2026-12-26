"""DSPINE speculative decoding on two Intel XPUs (TP=2)."""

import os
import sys
import unittest

from sglang.srt.utils.device import is_xpu

_TEST_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _TEST_ROOT not in sys.path:
    sys.path.insert(0, _TEST_ROOT)

# Module-attribute reference keeps pytest from re-collecting the TP=1 classes.
from registered.e2e.xpu import test_dspine_intel_xpu as _dspine_xpu

from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=240, suite="nightly-kernel-main-test-2-gpu-xpu", nightly=True)


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDSpineIntelXPUTritonTP2(_dspine_xpu.TestDSpineIntelXPUTriton):
    tp_size = 2


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDSpineIntelXPUBackendTP2(_dspine_xpu.TestDSpineIntelXPUBackend):
    tp_size = 2


if __name__ == "__main__":
    unittest.main()
