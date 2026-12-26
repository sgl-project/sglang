"""DFLASH speculative decoding on Intel XPU with the triton attention backend."""

import os
import sys
import unittest

import openai

from sglang.srt.utils.device import is_xpu

# Put the `test/` root on sys.path so `registered.<...>` resolves regardless of
# cwd: CI runs each file as `python3 <full_path>` (only the file's own dir is on
# the path), and pytest inserts only the file's dir too. `test/` is three levels
# up from this file's dir (test/registered/e2e/xpu/<this>).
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

register_xpu_ci(est_time=3200, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)

# Appended after the base launch_args by setUpClass: the trailing
# --mem-fraction-static overrides the base 0.7, and --device selects the Intel
# GPU. Variants that need extra flags must prepend these (the base does not
# merge other_launch_args — the subclass value replaces it wholesale).
_XPU_LAUNCH_ARGS = ["--device", "xpu", "--mem-fraction-static", "0.75"]


def _greedy_determinism_from_a_warm_cache(self):
    # A cold and a warm request prefill the prompt at different shapes, which can
    # flip a near-tied greedy token; warm the cache so both compared runs match it.
    client = openai.Client(base_url=self.base_url + "/v1", api_key="EMPTY")

    def generate():
        return (
            client.completions.create(
                model=self.model,
                prompt="The capital of France is",
                max_tokens=32,
                temperature=0,
            )
            .choices[0]
            .text
        )

    generate()
    outputs = [generate(), generate()]
    print(f"determinism: {outputs=}")
    self.assertEqual(outputs[0], outputs[1])
    assert self.process.poll() is None


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPU(_dflash_base.TestDFlashServerBase):
    """Full DFLASH suite on device=xpu with the triton attention backend."""

    max_running_requests = 8
    attention_backend = "triton"
    other_launch_args = _XPU_LAUNCH_ARGS


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPUPage256(
    DFlashServerLaunchMixin,
    CustomTestCase,
    DFlashServerContractsMixin,
    DFlashPage256RadixMixin,
):
    """page_size=256 + radix-attention smoke test on XPU."""

    page_size = 256
    max_running_requests = 8
    attention_backend = "triton"
    other_launch_args = _XPU_LAUNCH_ARGS


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPUChunkedPrefill(_dflash_base.TestDFlashServerBase):
    """Chunked prefill (size 4) on XPU."""

    max_running_requests = 8
    attention_backend = "triton"
    # XPU args first, then the variant's own --chunked-prefill-size.
    other_launch_args = _XPU_LAUNCH_ARGS + ["--chunked-prefill-size", "4"]


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPUDecodeGraph(_dflash_base.TestDFlashServerBase):
    """Decode CUDA-graph enabled on XPU (opt-in via --cuda-graph-backend-decode)."""

    max_running_requests = 8
    attention_backend = "triton"
    other_launch_args = _XPU_LAUNCH_ARGS + ["--cuda-graph-backend-decode", "full"]


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPUOverlap(
    _dflash_base.TestDFlashServerOverlap, DFlashServerContractsMixin
):
    """Overlap schedule enabled on XPU."""

    max_running_requests = 8
    attention_backend = "triton"
    other_launch_args = _XPU_LAUNCH_ARGS

    test_greedy_determinism = _greedy_determinism_from_a_warm_cache


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashIntelXPUOverlapPlanStream(
    _dflash_base.TestDFlashServerOverlap, DFlashServerContractsMixin
):
    """Overlap schedule with the plan stream on XPU."""

    overlap_plan_stream = True

    max_running_requests = 8
    attention_backend = "triton"
    other_launch_args = _XPU_LAUNCH_ARGS

    test_greedy_determinism = _greedy_determinism_from_a_warm_cache


if __name__ == "__main__":
    unittest.main()
