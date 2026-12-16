"""Validate dynamic counts and padded rows for AFD's optional A3 activation."""

import argparse
import statistics

import torch
import torch_npu
import triton

from sglang.srt.hardware_backend.npu.afd.activation import clipped_swiglu_quant
from sglang.srt.hardware_backend.npu.moe.activation import _clipped_swiglu_quant


def check(reference, actual, active):
    expected, scales = (t.cpu() for t in reference)
    q, s = (t.cpu() for t in actual)
    torch.testing.assert_close(s, scales, rtol=0, atol=0)
    assert not q[active:].count_nonzero()
    torch.testing.assert_close(q, expected, rtol=0, atol=0)
    return (s - scales).abs().max().item() if s.numel() else 0.0


def eager():
    cases = [
        (1024, 127),
        (1024, 769),
        (1024, 768),
        (1024, 0),
        (1024, 6),
        (1024, 32),
        (1024, 1024),
        (1027, 333),
        (4096, 3072),
        (1, 1),
        (0, 0),
    ]
    for rows, active in cases:
        amplitude = {127: 0.3, 769: 1.5}.get(active, 12)
        x = (torch.randn(rows, 4096, device="npu") * amplitude).bfloat16()
        if rows > active:
            x[active:].fill_(float("nan"))
        if active > 1:
            x[1].zero_()
        c = torch.zeros(32, dtype=torch.int64, device="npu")
        c[1] = active // 4
        c[7] = active - active // 4
        diff = check(
            _clipped_swiglu_quant(x, 10.0, c), clipped_swiglu_quant(x, 10.0, c), active
        )
        print(f"eager {rows=} {active=} max_scale_diff={diff:.3g}")

    c = torch.tensor([3, 1, 0], device="npu", dtype=torch.int32)
    x = torch.randn(7, 8192, device="npu").bfloat16()
    for view in (x[:, :4096].contiguous(), x[:, ::2], x):
        check(
            _clipped_swiglu_quant(view, 10.0, c), clipped_swiglu_quant(view, 10.0, c), 4
        )


def capture(fn, x, counts):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(4):
            fn(x, 10.0, counts)
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            result = fn(x, 10.0, counts)
    return graph, result


def check_rounding():
    # At high amplitudes most rows saturate at the same value. Include
    # unsaturated data to distinguish vector division from scalar scaling.
    torch.manual_seed(9931)
    x = torch.zeros((1024, 4096), device="npu", dtype=torch.bfloat16)
    counts = torch.full((32,), 32, device="npu", dtype=torch.int64)
    baseline, expected = capture(_clipped_swiglu_quant, x, counts)
    fused, actual = capture(clipped_swiglu_quant, x, counts)
    for amplitude in (0.12, 0.5, 1.0, 2.0, 5.0, 12.0):
        for _ in range(12):
            x.copy_(torch.randn(x.shape, device="npu") * amplitude)
            baseline.replay()
            fused.replay()
            for reference, result in zip(expected, actual):
                torch.testing.assert_close(result, reference, rtol=0, atol=0)
        print(f"PASS exact rounding {amplitude=}")


def time_us(graph):
    for _ in range(10):
        graph.replay()
    torch.npu.synchronize()
    timings = []
    for _ in range(5):
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(100):
            graph.replay()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) * 1000 / 100)
    return statistics.median(timings)


def replay(rows, benchmark):
    x = torch.randn(rows, 4096, device="npu").bfloat16()
    counts = torch.zeros(32, dtype=torch.int64, device="npu")
    baseline, expected = capture(_clipped_swiglu_quant, x, counts)
    fused, actual = capture(clipped_swiglu_quant, x, counts)
    for active in (0, 6, 32, 128, 768, rows, 3):
        counts[4] = active
        baseline.replay()
        fused.replay()
        torch.npu.synchronize()
        diff = check(expected, actual, active)
        line = f"replay {rows=} {active=} max_scale_diff={diff:.3g}"
        if benchmark:
            line += f" native_us={time_us(baseline):.3f} fused_us={time_us(fused):.3f}"
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(1327)
    print(
        torch.__version__,
        torch_npu.__version__,
        triton.__version__,
        torch.npu.get_device_name(0),
    )
    eager()
    for rows in (1024, 4096, 8192):
        replay(rows, args.benchmark)
    check_rounding()
    print("PASS eager and graph replay")
