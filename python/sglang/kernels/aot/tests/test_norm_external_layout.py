"""Preserve real external FlashInfer 3D layout and empty-input compatibility."""

import json
import sys

import pytest
import torch
from norm_test_utils import run_isolated_norm
from sgl_kernel.elementwise import _has_flashinfer

SAFE_3D = (
    "aligned",
    "default_out",
    "padded",
    "permuted",
    "interleaved",
    "singleton",
    "input_broadcast",
    "zero_batch",
    "zero_heads",
    "zero_hidden",
    "empty_other_shape",
    "empty_weight_dtype",
    "empty_weight_shape",
)
UNSAFE_3D = ("input_batch_stride",)
GROUPS = [(api, SAFE_3D) for api in ("rmsnorm", "gemma_rmsnorm")]
GROUPS += [(api, (case,)) for api in ("rmsnorm", "gemma_rmsnorm") for case in UNSAFE_3D]


@pytest.mark.skipif(
    not _has_flashinfer, reason="requires the real optional FlashInfer backend"
)
@pytest.mark.parametrize("api,cases", GROUPS)
def test_external_3d_contract(api, cases):
    result = run_isolated_norm(__file__, api, json.dumps(cases), timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("REAL_3D_PASS") == len(cases), (
        result.stdout + result.stderr
    )


def _child(api, case):
    import flashinfer.norm as backend
    import sgl_kernel
    import sgl_kernel.elementwise as elementwise

    assert torch.cuda.device_count() == 1
    assert elementwise._has_flashinfer and elementwise._flashinfer_norm is backend
    torch.manual_seed(54255)
    batch = (
        0
        if case == "zero_batch" or case.startswith("empty")
        else 1
        if case == "singleton"
        else 2
    )
    heads = 0 if case == "zero_heads" else 1 if case == "singleton" else 3
    hidden = 0 if case == "zero_hidden" else 8 if case == "interleaved" else 128
    shape = (batch, heads, hidden)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros_like(x)
    weight = torch.randn(hidden, device="cuda", dtype=x.dtype)

    def view(strides):
        count = sum((size - 1) * stride for size, stride in zip(shape, strides)) + 1
        return torch.randn(count, device="cuda", dtype=x.dtype).as_strided(
            shape, strides
        )

    if case in ("padded", "permuted", "interleaved", "singleton"):
        strides = {
            "padded": (3 * (hidden + 8) + 8, hidden + 8, 1),
            "permuted": (hidden, batch * hidden, 1),
            "interleaved": (24, 16, 1),
            "singleton": (1, 3, 1),
        }[case]
        x, out = view(strides), view(strides)
    elif case == "input_broadcast":
        x = view((0, 0, 1))
    elif case == "input_batch_stride":
        x = view((heads * hidden + 1, hidden, 1))
    elif case == "empty_other_shape":
        out = torch.empty(batch, heads, hidden + 1, device="cuda", dtype=x.dtype)
    elif case == "empty_weight_dtype":
        weight = weight.to(torch.float16)
    elif case == "empty_weight_shape":
        weight = torch.empty(hidden + 1, device="cuda", dtype=x.dtype)
    reject = case in UNSAFE_3D or case.startswith("empty")
    originals = [t.clone() for t in (x, out, weight)]
    if not reject:
        value = x.float()
        reference = (
            value
            * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
            * (weight.float() + int("gemma" in api))
        ).to(x.dtype)
    real_fn = getattr(backend, api)
    calls = []

    def observed(*args, **kwargs):
        calls.append(1)
        return real_fn(*args, **kwargs)

    setattr(backend, api, observed)
    try:
        try:
            result = getattr(sgl_kernel, api)(
                x, weight, out=None if case == "default_out" else out, enable_pdl=False
            )
        except ValueError as error:
            assert reject and not calls, str(error)
            for tensor, before in zip((x, out, weight), originals):
                torch.testing.assert_close(tensor, before, rtol=0, atol=0)
        else:
            assert not reject
            assert len(calls) == int(x.numel() != 0)
            torch.testing.assert_close(result, reference, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(x, originals[0], rtol=0, atol=0)
            torch.testing.assert_close(weight, originals[2], rtol=0, atol=0)
    finally:
        setattr(backend, api, real_fn)
    torch.testing.assert_close(
        torch.arange(4, device="cuda") + 1, torch.arange(1, 5, device="cuda")
    )
    torch.cuda.synchronize()
    print("REAL_3D_PASS", api, case, flush=True)


if __name__ == "__main__":
    for case in json.loads(sys.argv[2]):
        print("CASE", sys.argv[1], case, flush=True)
        _child(sys.argv[1], case)
