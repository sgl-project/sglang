"""Lossless output parity: spec-decode greedy output == a non-spec reference.

The reference is a separate non-spec server, launched and torn down BEFORE the
spec server (sequential -- one model resident at a time; see SpecParityKit).
"""

import unittest

from sglang.srt.environ import envs
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_cuda_ci, register_xpu_ci
from sglang.test.kits.spec_server_kits import SpecParityKit
from sglang.test.server_fixtures.spec_eagle_fixture import Eagle3Base

register_cuda_ci(est_time=144, stage="extra-a", runner_config="1-gpu-small")
register_xpu_ci(est_time=360, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)
register_xpu_ci(est_time=360, suite="nightly-kernel-wheel-test-1-gpu-xpu", nightly=True)

_is_xpu = is_xpu()


class _Eagle3ParityBase(Eagle3Base):
    """Shared knobs for EAGLE3 parity variants; no test methods."""

    enable_deterministic_inference = True
    env_overrides = ((envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY, 1),)


@unittest.skipIf(_is_xpu, "CUDA runner only")
class TestEagle3ParityCUDA(SpecParityKit, _Eagle3ParityBase):
    """EAGLE3 (flashinfer, overlap) greedy output == non-spec reference.

    SpecParityKit is first so its setUpClass runs the reference server (and tears
    it down) before the fixture launches the spec server -- sequential, one model
    at a time.
    """

    disable_overlap = False
    # Deterministic FlashInfer prefill requires chunks of at least one split tile.
    chunked_prefill_size = 4096


@unittest.skipUnless(_is_xpu, "XPU runner only")
class TestEagle3ParityXPU(SpecParityKit, _Eagle3ParityBase):
    """EAGLE3 parity on XPU (triton, no overlap, deterministic)."""

    disable_overlap = False
    attention_backend = "triton"
    # Decode full-graph was active by default when this test was added
    # (via XPUCudaGraphBackend). Opt in explicitly now that it is disabled
    # by default so the coverage is preserved.
    # Parity prompts run one at a time; bs=64 verify + draft captures took ~10 GB
    # and left nothing for draft-extend, so cap all three graphs at 16.
    extra_args = (
        "--cuda-graph-config",
        '{"decode":{"backend":"full","max_bs":16}}',
    )
    # EAGLE3 + full CUDA-graph decode capture on XPU takes >600s from cold on
    # Arc-class GPUs; the 600s default trips a spurious launch timeout here.
    server_launch_timeout = 1800
    # XPU captures target-verify, draft-decode and draft-extend full graphs;
    # at 0.80 the 2.25 GiB draft-extend attn_logits buffer OOMs at capture,
    # and 0.75 leaves too little for the first prefill.
    mem_fraction_static = 0.70


if __name__ == "__main__":
    unittest.main()
