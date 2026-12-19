"""Native RMSNorm layout, CUDA graph, and external-dispatch guard coverage."""

import json
import re
import sys
from types import SimpleNamespace

import pytest
from norm_test_utils import run_isolated_norm

APIS = ("rmsnorm", "fused_add_rmsnorm", "gemma_rmsnorm", "gemma_fused_add_rmsnorm")
CASES = [
    ("layout", api, route, case)
    for api in APIS
    for route in ("public", "native", "compile")
    for case in ("singleton_stride", "vector8", "aligned_other_stride")
    if not (api == "fused_add_rmsnorm" and case == "aligned_other_stride")
]
CASES += [
    ("graph", api, route, case)
    for api in APIS
    for route in ("native", "compile")
    for case in ("aligned", "empty", "input_offset", "other_stride")
]
CASES += [
    ("external_spy", api, "public", case)
    for api in APIS
    for case in (
        "empty",
        "aligned",
        "input_offset",
        "weight_offset",
        "other_offset",
        "input_stride",
        "other_stride",
        "singleton_stride",
        "vector8",
    )
]
CASES += [
    ("external_spy", api, "public", case)
    for api in ("rmsnorm", "gemma_rmsnorm")
    for case in ("empty_default_out", "aligned_default_out")
]


UNSAFE = {
    "input_offset",
    "weight_offset",
    "other_offset",
    "input_stride",
    "other_stride",
}
GROUPS = [
    [
        case
        for case in CASES
        if case[0] == kind
        and case[1] == api
        and (kind == "external_spy" or case[3] not in UNSAFE)
    ]
    for api in APIS
    for kind in ("layout", "graph", "external_spy")
]
GROUPS += [[case] for case in CASES if case[0] != "external_spy" and case[3] in UNSAFE]


@pytest.mark.parametrize(
    "cases", GROUPS, ids=lambda cases: "/".join(cases[0]) + f"[{len(cases)} cases]"
)
def test_native_norm_contract(cases):
    result = run_isolated_norm(
        __file__,
        "--batch",
        json.dumps(cases),
        timeout=120,
        check_fresh_cuda=any(case[3] in UNSAFE for case in cases),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("UNRELATED_CUDA_PASS") == len(cases), (
        result.stdout + result.stderr
    )


def _child(kind, api, route, case):
    import sgl_kernel
    import sgl_kernel.elementwise as elementwise
    import torch

    assert torch.cuda.device_count() == 1
    torch.manual_seed(54250)
    dtype = torch.bfloat16
    batch = 0 if case.startswith("empty") else 1 if case == "singleton_stride" else 4
    hidden = 500 if case == "vector8" else 128
    fused = "fused_add" in api
    x = torch.randn(batch, hidden, device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    output = torch.zeros_like(x)
    weight = torch.randn(hidden, device="cuda", dtype=dtype)

    def offset(shape, start=1):
        count = 1
        for dim in shape:
            count *= dim
        return torch.randn(count + start, device="cuda", dtype=dtype)[start:].view(
            shape
        )

    def padded(pad):
        return torch.randn(batch, hidden + pad, device="cuda", dtype=dtype)[:, :hidden]

    if case == "vector8":
        x, residual, output = (offset((batch, hidden), 4) for _ in range(3))
        weight = offset((hidden,), 4)
        assert all(t.data_ptr() % 16 == 8 for t in (x, residual, output, weight))
    elif case == "singleton_stride":
        x, residual, output = (padded(1) for _ in range(3))
    elif case == "input_offset":
        x = offset((batch, hidden))
    elif case == "weight_offset":
        weight = offset((hidden,))
    elif case == "input_stride":
        x = padded(1)
    elif case in ("other_offset", "other_stride", "aligned_other_stride"):
        other = (
            offset((batch, hidden))
            if case == "other_offset"
            else padded(8 if case == "aligned_other_stride" else 1)
        )
        if fused:
            residual = other
        else:
            output = other

    out_arg = None if case.endswith("default_out") else output
    original = [t.clone() for t in (x, residual, output, weight)]
    value = x.float() + residual.float() if fused else x.float()
    reference = (
        value
        * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        * (weight.float() + int("gemma" in api))
    ).to(dtype)
    reject = case in (
        "input_offset",
        "weight_offset",
        "other_offset",
        "input_stride",
        "other_stride",
    )
    # AOT supports gcd-width weight alignment. Real FlashInfer's CuTe backend
    # can require a 16-byte weight pointer even when the vector width is 8.
    # Preserve mandatory AOT/spy success; accept only safe host rejection from
    # the optional real backend, whose contract is version dependent.
    may_reject = reject or (
        kind == "layout"
        and route == "public"
        and case == "vector8"
        and elementwise._has_flashinfer
    )
    rejected = False
    calls = []
    if kind == "external_spy":
        # This verifies SGLang's boundary and exact delegation, not FlashInfer numerics.
        def backend(*args):
            # A missing Python guard must fail before this spy can launch an
            # unsafe kernel, so all spy cases can share one isolated child.
            assert not reject, "Unsafe input reached the external backend"
            calls.append(args)
            return getattr(elementwise, "_" + api + "_internal")(*args)

        elementwise._has_flashinfer = True
        elementwise._flashinfer_norm = SimpleNamespace(**{api: backend})

    def call(a, r, w, out):
        if route == "native":
            op = getattr(torch.ops.sgl_kernel, api)
            if fused:
                return op(a, r, w, 1e-6, False)
            op(out, a, w, 1e-6, False)
            return out
        fn = getattr(sgl_kernel, api)
        if fused:
            return fn(a, r, w, 1e-6, False)
        return fn(a, w, 1e-6, out, False)

    invoke = (
        torch.compile(call, backend="eager", fullgraph=True)
        if route == "compile"
        else call
    )

    def attempt():
        nonlocal rejected
        try:
            result = invoke(x, residual, weight, out_arg)
        except (RuntimeError, ValueError) as error:
            assert may_reject, str(error)
            assert "CUDA error" not in str(error), str(error)
            assert re.search(
                r"align|row stride|contiguous|divisible by", str(error), re.I
            ), str(error)
            if kind == "external_spy":
                assert isinstance(error, ValueError)
            rejected = True
            print("HOST_ALIGNMENT_REJECTION", str(error), flush=True)
            return None
        assert not reject, "Unsafe layout reached the backend without host rejection"
        return result

    if kind == "graph":
        # Warm the actual Dynamo specialization outside capture, including rejected layouts.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            attempt()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        for tensor, before in zip((x, residual, output, weight), original):
            tensor.copy_(before)
        marker = torch.zeros(1, device="cuda", dtype=torch.int64)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = attempt()
            marker.add_(1)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(marker, torch.ones_like(marker))
        print("CUDA_GRAPH_CAPTURE_REPLAY_PASS", flush=True)
    else:
        result = attempt()
        torch.cuda.synchronize()

    if rejected:
        for tensor, before in zip((x, residual, output, weight), original):
            torch.testing.assert_close(tensor, before, rtol=0, atol=0)
    else:
        if fused:
            assert result is None
            actual = x
            torch.testing.assert_close(residual, value.to(dtype), rtol=0, atol=0)
        else:
            assert out_arg is None or result is out_arg
            actual = result
            torch.testing.assert_close(x, original[0], rtol=0, atol=0)
        torch.testing.assert_close(actual, reference, rtol=1e-2, atol=2e-2)
        assert actual.shape == (batch, hidden) and actual.dtype == dtype
        torch.testing.assert_close(weight, original[3], rtol=0, atol=0)

    if kind == "external_spy":
        assert len(calls) == (0 if reject or case.startswith("empty") else 1)
        if calls:
            args = calls[0]
            assert args[0] is x and args[-1] is False
            assert args[1] is (residual if fused else weight)
            assert args[2] is weight if fused else args[3] is out_arg
        print("EXTERNAL_DISPATCH_SPY_PASS", flush=True)
    torch.testing.assert_close(
        torch.arange(16, device="cuda") + 1, torch.arange(1, 17, device="cuda")
    )
    torch.cuda.synchronize()
    print("UNRELATED_CUDA_PASS", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--batch":
        import sgl_kernel.elementwise as elementwise
        import torch

        has_flashinfer = elementwise._has_flashinfer
        flashinfer_norm = getattr(elementwise, "_flashinfer_norm", None)
        for args in json.loads(sys.argv[2]):
            torch.compiler.reset()
            elementwise._has_flashinfer = has_flashinfer
            elementwise._flashinfer_norm = flashinfer_norm
            print("CASE", *args, flush=True)
            _child(*args)
    else:
        _child(*sys.argv[1:])
