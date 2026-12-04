"""RMSNorm input-contract regressions, isolated to avoid poisoning pytest's CUDA context."""

import json
import re
import sys

import pytest
from norm_test_utils import run_isolated_norm

APIS = ("rmsnorm", "fused_add_rmsnorm", "gemma_rmsnorm", "gemma_fused_add_rmsnorm")
DTYPES = ("float16", "bfloat16")


# Preserve distinct contract cases while amortizing imports/CUDA initialization for
# safe cases. Any address/stride case that could poison CUDA stays in its own child.
CASES = [
    (api, dtype, "empty", route)
    for api in APIS
    # BF16 empty cases are owned by test_norm_contract; retain FP16 here.
    for dtype in ("float16",)
    for route in ("public", "native", "compile")
]
CASES += [
    ("fused_add_rmsnorm", "float32", "empty", route)
    for route in ("public", "native", "compile")
]
CASES += [
    (api, dtype, case, "public")
    for api in APIS
    for dtype in DTYPES
    for case in (
        "aligned",
        "input_offset",
        "weight_offset",
        "other_offset",
        "input_stride",
        "other_stride",
        "narrow_vector",
        "aligned_stride",
    )
    # BF16 padded input is covered by the contract suite on all three routes.
    if not (dtype == "bfloat16" and case == "aligned_stride")
]
CASES += [
    (api, "bfloat16", case, route)
    for api in APIS
    for route in ("native", "compile")
    for case in (
        "input_offset",
        "weight_offset",
        "other_offset",
        "input_stride",
        "other_stride",
    )
]
SAFE = {"empty", "aligned", "narrow_vector", "aligned_stride"}
GROUPS = [
    [case for case in CASES if case[0] == api and case[2] in safe_cases]
    for api in APIS
    for safe_cases in ({"empty"}, SAFE - {"empty"})
]
GROUPS += [[case] for case in CASES if case[2] not in SAFE]


@pytest.mark.parametrize(
    "cases", GROUPS, ids=lambda cases: "/".join(cases[0]) + f"[{len(cases)} cases]"
)
def test_norm_validation(cases):
    result = run_isolated_norm(
        __file__,
        "--batch",
        json.dumps(cases),
        timeout=120,
        check_fresh_cuda=any(case[2] not in SAFE for case in cases),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("UNRELATED_CUDA_PASS") == len(cases), (
        result.stdout + result.stderr
    )


def _child(api, dtype_name, case, route):
    import sgl_kernel
    import torch

    assert torch.cuda.device_count() == 1
    torch.manual_seed(54246)
    dtype = getattr(torch, dtype_name)
    batch, hidden = (
        (0 if case == "empty" else 4),
        (111 if case == "narrow_vector" else 128),
    )
    fused = "fused_add" in api
    x = torch.randn(batch, hidden, device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden, device="cuda", dtype=dtype)
    output = torch.zeros_like(x)

    def offset(shape):
        count = 1
        for dim in shape:
            count *= dim
        return torch.randn(count + 1, device="cuda", dtype=dtype)[1:].view(shape)

    if case in ("input_offset", "narrow_vector"):
        x = offset((batch, hidden))
    elif case == "weight_offset":
        weight = offset((hidden,))
    elif case == "other_offset":
        if fused:
            residual = offset((batch, hidden))
        else:
            output = offset((batch, hidden))
    elif case in ("input_stride", "aligned_stride"):
        pad = 8 if case == "aligned_stride" else 1
        x = torch.randn(batch, hidden + pad, device="cuda", dtype=dtype)[:, :hidden]
    elif case == "other_stride":
        padded = torch.randn(batch, hidden + 1, device="cuda", dtype=dtype)[:, :hidden]
        if fused:
            residual = padded
        else:
            output = padded

    original = [t.clone() for t in (x, residual, weight, output)]
    value = x.float() + residual.float() if fused else x.float()
    reference = (
        value
        * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        * (weight.float() + int("gemma" in api))
    ).to(dtype)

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
    invalid = case in (
        "input_offset",
        "weight_offset",
        "other_offset",
        "input_stride",
        "other_stride",
    )
    # Ordinary fused-add has always required full contiguity, including aligned padded rows.
    may_reject = invalid or (case == "aligned_stride" and api == "fused_add_rmsnorm")
    try:
        result = invoke(x, residual, weight, output)
        torch.cuda.synchronize()
    except (RuntimeError, ValueError) as error:
        assert may_reject, str(error)
        # Never mistake a device-side misaligned-address error for host validation.
        assert "CUDA error" not in str(error), str(error)
        assert re.search(
            r"must .*align|alignment|row stride|contiguous|multiple of|divisible by",
            str(error),
            re.I,
        ), str(error)
        for actual, before in zip((x, residual, weight, output), original):
            torch.testing.assert_close(actual, before, rtol=0, atol=0)
    else:
        assert not invalid, f"Unsafe {case} layout was not rejected by {route} {api}"
        if fused:
            assert result is None
            actual = x
            torch.testing.assert_close(residual, value.to(dtype), rtol=0, atol=0)
        else:
            assert result is output
            actual = output
        torch.testing.assert_close(
            actual,
            reference,
            rtol=1e-2 if dtype == torch.bfloat16 else 1e-3,
            atol=2e-2 if dtype == torch.bfloat16 else 1e-3,
        )
        assert actual.shape == (batch, hidden)
        assert actual.dtype == dtype and actual.device.type == "cuda"
        torch.testing.assert_close(weight, original[2], rtol=0, atol=0)

    torch.testing.assert_close(
        torch.arange(16, device="cuda") + 1, torch.arange(1, 17, device="cuda")
    )
    torch.cuda.synchronize()
    print("UNRELATED_CUDA_PASS", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--batch":
        import torch

        for args in json.loads(sys.argv[2]):
            torch.compiler.reset()
            print("CASE", *args, flush=True)
            _child(*args)
    else:
        _child(*sys.argv[1:])
