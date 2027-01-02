"""Tests for cross-stream tensor lifetime safety in ``maybe_execute_in_parallel``."""

import math
import sys
from typing import NamedTuple

import pytest
import torch

from sglang.srt.utils.multi_stream_utils import (
    maybe_execute_in_parallel,
    with_multi_stream,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class _TensorPair(NamedTuple):
    primary: torch.Tensor
    extra: None = None


def _run_reuse_stress(wrap, unwrap, trials: int = 12):
    torch.manual_seed(0)
    aux_stream = torch.cuda.Stream()
    events = [torch.cuda.Event(), torch.cuda.Event()]

    n = 4096
    x = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    w0 = torch.randn(n, n, device="cuda", dtype=torch.bfloat16) * 0.02
    w1 = torch.randn(n, n, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(n, n, device="cuda", dtype=torch.bfloat16) * 0.02
    w3 = torch.randn(n, n, device="cuda", dtype=torch.bfloat16) * 0.02
    w4 = torch.randn(n, n, device="cuda", dtype=torch.bfloat16) * 0.02
    ref = ((x @ w1) @ w2) @ w3
    torch.cuda.synchronize()

    for _ in range(trials):
        with with_multi_stream(True):
            _, r1 = maybe_execute_in_parallel(
                lambda: (x @ w0) @ w0,
                lambda: wrap(x @ w1),
                events,
                aux_stream,
            )
            box = [r1]
            del r1

            def fn0():
                tmp = x @ w0
                return (unwrap(box.pop()) @ w2) @ w3 + tmp * 0.0

            out, _ = maybe_execute_in_parallel(
                fn0,
                lambda: wrap(x @ w4),
                events,
                aux_stream,
            )
        torch.cuda.synchronize()
        err = (out - ref).abs().max().item()
        assert math.isfinite(err) and err == 0.0, (
            f"cross-stream corruption: max_err={err}"
        )


@torch.no_grad()
def test_auxiliary_tensor_survives_release_during_subsequent_call():
    _run_reuse_stress(lambda t: t, lambda o: o, trials=15)


@pytest.mark.parametrize("container", ["tuple", "list", "dict", "namedtuple"])
@torch.no_grad()
def test_nested_auxiliary_results_survive_release(container: str):
    if container == "tuple":
        wrap = lambda t: (t, None)
        unwrap = lambda o: o[0]
    elif container == "list":
        wrap = lambda t: [t, torch.zeros(1)]
        unwrap = lambda o: o[0]
    elif container == "dict":
        wrap = lambda t: {"tensor": (t,), "meta": "ok"}
        unwrap = lambda o: o["tensor"][0]
    else:
        wrap = lambda t: _TensorPair(primary=t, extra=None)
        unwrap = lambda o: o.primary

    _run_reuse_stress(wrap, unwrap, trials=8)


@torch.no_grad()
def test_non_cuda_none_disabled_and_same_stream_paths():
    aux_stream = torch.cuda.Stream()
    events = [torch.cuda.Event(), torch.cuda.Event()]
    cpu_t = torch.arange(4)
    cuda_t = torch.arange(4, device="cuda")

    with with_multi_stream(True):
        # None result from fn1
        r0, r1 = maybe_execute_in_parallel(
            lambda: cuda_t, lambda: None, events, aux_stream
        )
        assert torch.equal(r0, cuda_t) and r1 is None

        # CPU tensor from fn1
        r0, r1 = maybe_execute_in_parallel(
            lambda: cuda_t, lambda: cpu_t, events, aux_stream
        )
        assert torch.equal(r0, cuda_t) and torch.equal(r1, cpu_t)

        # aux_stream == caller_stream
        cur = torch.cuda.current_stream()
        r0, r1 = maybe_execute_in_parallel(
            lambda: cuda_t + 1, lambda: cuda_t + 2, events, cur
        )
        assert torch.equal(r0, cuda_t + 1) and torch.equal(r1, cuda_t + 2)

        # aux_stream=None fallback
        r0, r1 = maybe_execute_in_parallel(
            lambda: cuda_t + 3, lambda: cuda_t + 4, events, None
        )
        assert torch.equal(r0, cuda_t + 3) and torch.equal(r1, cuda_t + 4)

    with with_multi_stream(False):
        r0, r1 = maybe_execute_in_parallel(
            lambda: cuda_t + 5, lambda: cuda_t + 6, events, aux_stream
        )
        assert torch.equal(r0, cuda_t + 5) and torch.equal(r1, cuda_t + 6)


@torch.no_grad()
def test_cuda_graph_capture_and_replay():
    aux_stream = torch.cuda.Stream()
    capture_stream = torch.cuda.Stream()
    events = [torch.cuda.Event(), torch.cuda.Event()]
    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    ref0 = a @ a
    ref1 = b @ b

    with torch.cuda.stream(capture_stream):
        for _ in range(3):
            with with_multi_stream(True):
                maybe_execute_in_parallel(
                    lambda: a @ a, lambda: b @ b, events, aux_stream
                )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        with with_multi_stream(True):
            o0, o1 = maybe_execute_in_parallel(
                lambda: a @ a, lambda: b @ b, events, aux_stream
            )
    o0.zero_()
    o1.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(o0, ref0)
    assert torch.equal(o1, ref1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
