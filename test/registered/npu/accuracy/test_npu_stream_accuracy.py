"""Accuracy guard for unified Ascend NPU stream management (issue #1104).

Runs on an Ascend NPU host (Atlas 800T A2 / A3). Verifies that ops executed
inside a stream obtained from the unified stream registry produce
bit-identical results to the default stream, and reports per-iteration latency.
"""

import time

import pytest
import torch
import torch_npu  # noqa: F401  (import registers torch.npu on Ascend)

from sglang.srt.hardware_backend.npu import stream_management as sm


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


@pytest.mark.skipif(not _npu_available(), reason="requires Ascend NPU")
def test_npu_stream_management_accuracy():
    torch.manual_seed(0)
    x = torch.randn(2048, 2048, device="npu")
    w = torch.randn(2048, 2048, device="npu")
    torch.npu.synchronize()

    ref = torch.matmul(x, w)
    ref_act = torch.nn.functional.silu(ref)
    torch.npu.synchronize()

    sm.reset_npu_streams()
    stream = sm.get_or_create_npu_stream(sm.CMO_STREAM)
    with torch.npu.stream(stream):
        out = torch.matmul(x, w)
        out_act = torch.nn.functional.silu(out)
    torch.npu.synchronize()

    assert torch.equal(out, ref), f"matmul max diff {(out - ref).abs().max().item()}"
    assert torch.equal(out_act, ref_act), (
        f"silu max diff {(out_act - ref_act).abs().max().item()}"
    )


@pytest.mark.skipif(not _npu_available(), reason="requires Ascend NPU")
def test_npu_stream_management_reuse_and_latency():
    torch.manual_seed(0)
    x = torch.randn(2048, 2048, device="npu")
    w = torch.randn(2048, 2048, device="npu")
    torch.npu.synchronize()

    sm.reset_npu_streams()
    s1 = sm.get_or_create_npu_stream(sm.CMO_STREAM)
    s2 = sm.get_or_create_npu_stream(sm.CMO_STREAM)
    assert s1 is s2
    assert sm.get_npu_stream(sm.CMO_STREAM) is s1

    n = 50
    t0 = time.time()
    for _ in range(n):
        with torch.npu.stream(s1):
            _ = torch.matmul(x, w)
    torch.npu.synchronize()
    ms = (time.time() - t0) / n * 1000
    print(f"PERF_ms_per_iter {ms:.3f}")
    # sanity bound only; measured ~0.25 ms/iter on Atlas 800T A2 (910B3)
    assert ms < 50
