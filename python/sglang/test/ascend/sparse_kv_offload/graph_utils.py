"""NPUGraph replay and exact comparison helpers for sparse KV device tests."""

from __future__ import annotations

import torch


def exact_close(actual, expected, *, rtol: float = 0, atol: float = 0) -> None:
    """Compare tensors (or tuples of tensors) on CPU bit-for-bit by default."""
    if not isinstance(actual, (tuple, list)):
        actual = (actual,)
        expected = (expected,)
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(
            a.cpu() if torch.is_tensor(a) else a,
            b.cpu() if torch.is_tensor(b) else b,
            rtol=rtol,
            atol=atol,
        )


def _normalize_outputs(outputs):
    if outputs is None:
        return ()
    if hasattr(outputs, "source"):
        return (outputs.source, outputs.destination, outputs.valid)
    if not isinstance(outputs, (tuple, list)):
        return (outputs,)
    return tuple(outputs)


def replay(fn, reference, *, unroll: int = 1):
    """Warm up, capture ``fn`` into an NPUGraph, replay and compare with reference."""
    warmup = torch.npu.Stream()
    warmup.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(warmup):
        for _ in range(3):
            fn()
    torch.npu.current_stream().wait_stream(warmup)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(unroll):
            outputs = fn()
    graph.replay()
    torch.npu.synchronize()
    exact_close(_normalize_outputs(outputs), _normalize_outputs(reference()))
    return graph, outputs
