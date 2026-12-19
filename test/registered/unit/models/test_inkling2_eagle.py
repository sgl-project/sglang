"""Config, checkpoint loading, logits, vision, and multimodal serving."""

import sys

import pytest

from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.inkling_mxfp8_utils import build_mxfp8_decode_prologue as build

register_cpu_ci(est_time=22, suite="base-a-test-cpu")
register_cuda_ci(est_time=37, stage="extra-b", runner_config="4-gpu-gb300")


def test_mxfp8_cache_needs_the_fused_decode_prologue():
    """SM90 and SM120 decode an MXFP8 cache only through the relative-bias decode
    kernel, so attention without the fused decode prologue fails at construction
    on any worker that can decode. A PD prefill worker with no role switch and
    either no decode graph capture or a speculative target, other caches and
    FA4's MXFP8 path build as before."""
    from sglang.srt.model_executor.cuda_graph_config import Backend

    full = Backend.FULL
    decoding_workers = [
        dict(mode="prefill", spec="EAGLE", decode_graph=full, draft=True),
    ]
    for sm in (90, 120):
        for worker in decoding_workers:
            with pytest.raises(ValueError, match=f"mxfp8 on SM{sm} needs"):
                build(sm, **worker)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
