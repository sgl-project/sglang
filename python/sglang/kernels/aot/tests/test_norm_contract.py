"""Empty metadata, dtype and supported-layout contracts at both boundaries."""

import json
import re
import sys

import pytest
from norm_test_utils import run_isolated_norm

APIS = ("rmsnorm", "fused_add_rmsnorm", "gemma_rmsnorm", "gemma_fused_add_rmsnorm")
ROUTES = ("public", "native", "compile")
LAYOUTS = (
    "input_zero_stride",
    "input_short_stride",
    "padded",
    "singleton_zero_stride",
    "singleton_short_stride",
)
METADATA = (
    "valid",
    "other_shape",
    "weight_shape",
    "weight_rank",
    "input_rank",
    "input_device",
    "other_device",
    "weight_device",
    "other_dtype",
    "weight_dtype",
    "unsupported_dtype",
)
CASES = [
    (api, route, "layout", case)
    for api in APIS
    for route in ROUTES
    for case in LAYOUTS
    if not ("fused_add" in api and case.startswith("input"))
]
CASES += [
    (api, route, empty, case)
    for api in APIS
    for route in ROUTES
    for empty in ("zero_batch", "zero_hidden")
    for case in METADATA
]
CASES += [(api, route, "dtype", "float32") for api in APIS for route in ROUTES]
CASES += [
    (api, route, empty, "other_none")
    for api in APIS
    if "fused_add" in api
    for route in ROUTES
    for empty in ("zero_batch", "zero_hidden")
]
# Group empty metadata cases separately from nonempty compatibility cases.
# Read-only broadcast/overlap does not introduce competing writers. Unsupported
# FP32 dispatch fails on the host; ordinary fused-add supports it.
GROUPS = [
    [case for case in CASES if case[0] == api and case[2] == empty]
    for api in APIS
    for empty in ("zero_batch", "zero_hidden")
]
GROUPS += [
    [case for case in CASES if case[0] == api and case[2] in ("layout", "dtype")]
    for api in APIS
]


@pytest.mark.parametrize(
    "cases", GROUPS, ids=lambda cases: "/".join(cases[0]) + f"[{len(cases)} cases]"
)
def test_norm_contract(cases):
    result = run_isolated_norm(__file__, json.dumps(cases), timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("CONTRACT_PASS") == len(cases), (
        result.stdout + result.stderr
    )


def _child(api, route, kind, case):
    import sgl_kernel
    import sgl_kernel.elementwise as elementwise
    import torch

    assert torch.cuda.device_count() == 1
    torch.manual_seed(54251)
    fused = "fused_add" in api
    batch = 0 if kind == "zero_batch" else 1 if case.startswith("singleton") else 4
    hidden = 0 if kind == "zero_hidden" else 128
    dtype = torch.float32 if kind == "dtype" else torch.bfloat16
    x = torch.randn(batch, hidden, device="cuda", dtype=dtype)
    other = torch.randn_like(x)
    weight = torch.randn(hidden, device="cuda", dtype=dtype)
    reject = False
    if kind == "layout":
        stride = 0 if "zero_stride" in case else 64 if "short_stride" in case else 136
        count = hidden + max(0, batch - 1) * stride
        view = torch.randn(count, device="cuda", dtype=dtype).as_strided(
            (batch, hidden), (stride, 1)
        )
        x = view
        reject = (
            api == "fused_add_rmsnorm"
            and case == "padded"
            and not (route == "public" and elementwise._has_flashinfer)
        )
    elif kind == "dtype":
        reject = api != "fused_add_rmsnorm"
    else:
        reject = case != "valid"
        if case == "other_none":
            other = None
        elif case == "other_shape":
            other = torch.empty(batch, hidden + 1, device="cuda", dtype=dtype)
        elif case == "weight_shape":
            weight = torch.empty(hidden + 1, device="cuda", dtype=dtype)
        elif case == "weight_rank":
            weight = weight.reshape(1, hidden)
        elif case == "input_rank":
            x = x.unsqueeze(0)
        elif case == "input_device":
            x = x.cpu()
        elif case == "other_device":
            other = other.cpu()
        elif case == "weight_device":
            weight = weight.cpu()
        elif case == "other_dtype":
            other = other.to(torch.float16)
        elif case == "weight_dtype":
            weight = weight.to(torch.float16)
        elif case == "unsupported_dtype":
            x, other, weight = (t.to(torch.float64) for t in (x, other, weight))

    originals = [None if t is None else t.clone() for t in (x, other, weight)]
    if not reject:
        value = x.float() + other.float() if fused else x.float()
        reference = (
            value
            * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
            * (weight.float() + int("gemma" in api))
        ).to(dtype)

    def call(a, b, w):
        if route == "native":
            op = getattr(torch.ops.sgl_kernel, api)
            return op(a, b, w, 1e-6, False) if fused else op(b, a, w, 1e-6, False)
        fn = getattr(sgl_kernel, api)
        return fn(a, b, w, 1e-6, False) if fused else fn(a, w, 1e-6, b, False)

    invoke = (
        torch.compile(call, backend="eager", fullgraph=True)
        if route == "compile"
        else call
    )
    try:
        result = invoke(x, other, weight)
    except (ValueError, RuntimeError) as error:
        assert reject, str(error)
        assert "CUDA error" not in str(error), str(error)
        assert re.search(
            r"contiguous|dtype|same shape|hidden size|must be (?:a )?[12]D|CHECK_|scalar_type|size\(|device|CUDA tensor|NoneType|undefined",
            str(error),
            re.I,
        ), str(error)
        for tensor, before in zip((x, other, weight), originals):
            if tensor is not None:
                torch.testing.assert_close(tensor, before, rtol=0, atol=0)
        print("HOST_REJECTION", str(error).splitlines()[0], flush=True)
    else:
        assert not reject, "Invalid metadata reached a kernel"
        if not fused and route != "native":
            assert result is other
        torch.testing.assert_close(
            x if fused else other,
            reference,
            rtol=1e-5 if dtype == torch.float32 else 1e-2,
            atol=1e-5 if dtype == torch.float32 else 2e-2,
        )
        if fused:
            torch.testing.assert_close(other, value.to(dtype), rtol=0, atol=0)
        else:
            torch.testing.assert_close(x, originals[0], rtol=0, atol=0)
        torch.testing.assert_close(weight, originals[2], rtol=0, atol=0)
    torch.testing.assert_close(
        torch.arange(16, device="cuda") + 1, torch.arange(1, 17, device="cuda")
    )
    torch.cuda.synchronize()
    print("CONTRACT_PASS", api, route, kind, case, flush=True)


if __name__ == "__main__":
    import torch

    for args in json.loads(sys.argv[1]):
        torch.compiler.reset()
        print("CASE", *args, flush=True)
        _child(*args)
