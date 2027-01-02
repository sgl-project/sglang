"""DSPINE speculative decoding on Intel XPU."""

import os
import sys
import unittest

from sglang.srt.utils.device import is_xpu

# Put the `test/` root on sys.path so `registered.<...>` resolves when CI runs
# this file directly; `test/` is three levels up from this file's dir.
_TEST_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _TEST_ROOT not in sys.path:
    sys.path.insert(0, _TEST_ROOT)

# Reference the base as a module attribute: a bare `from ... import TestDSpine`
# would make pytest also collect the CUDA flashinfer configuration here.
from registered.spec.dspine import test_dspine as _dspine_base

from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=240, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)

_XPU_LAUNCH_KWARGS = dict(device="xpu", page_size=1, mem_fraction_static=0.85)
# Decode graphs are opt-in on XPU.
_XPU_GRAPH_LAUNCH_KWARGS = dict(cuda_graph_backend_decode="full")


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDSpineIntelXPUTriton(_dspine_base.TestDSpine):
    launch_kwargs = _XPU_LAUNCH_KWARGS | dict(attention_backend="triton")
    graph_launch_kwargs = _XPU_GRAPH_LAUNCH_KWARGS


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDSpineIntelXPUBackend(_dspine_base.TestDSpine):
    # The intel_xpu page_size=1 path cannot be captured in a decode graph.
    launch_kwargs = _XPU_LAUNCH_KWARGS | dict(
        attention_backend="intel_xpu", page_size=64
    )
    graph_launch_kwargs = _XPU_GRAPH_LAUNCH_KWARGS


if __name__ == "__main__":
    unittest.main()
