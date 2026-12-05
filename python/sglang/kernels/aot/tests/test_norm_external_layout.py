"""Preserve real external FlashInfer 3D layout and empty-input compatibility."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
UNSAFE_3D = (
    "input_batch_stride",
    "input_head_stride",
    "output_batch_stride",
    "output_head_stride",
    "input_offset",
    "output_offset",
    "weight_offset",
)
GROUPS = [(api, SAFE_3D) for api in ("rmsnorm", "gemma_rmsnorm")]
GROUPS += [(api, (case,)) for api in ("rmsnorm", "gemma_rmsnorm") for case in UNSAFE_3D]


@pytest.mark.parametrize("cuda_backend", [False, True, None])
def test_external_alignment_dispatch(monkeypatch, cuda_backend):
    import sgl_kernel.elementwise as elementwise

    # CPU-only dispatch test: a cluster-split CuTe kernel may use 4- or 2-byte
    # vectors here; CUDA JIT uses 8. The exact CuTe contract stays backend-owned.
    tensor = SimpleNamespace(
        device="cuda:0",
        shape=(2, 65540),
        element_size=lambda: 2,
        data_ptr=lambda: 0,
        stride=lambda: (65542, 1),
    )
    backend = SimpleNamespace()
    calls = []
    if cuda_backend is not None:

        def select(device):
            assert device == tensor.device
            calls.append(device)
            return cuda_backend

        backend._use_cuda_norm = select
    monkeypatch.setattr(elementwise, "_flashinfer_norm", backend, raising=False)
    if cuda_backend is False:
        elementwise._check_norm_alignment(tensor)
    else:
        with pytest.raises(ValueError, match="row stride"):
            elementwise._check_norm_alignment(tensor)
    assert len(calls) == int(cuda_backend is not None)


def _alignment_metadata(shape, strides, pointer=256):
    return SimpleNamespace(
        device="cuda:0",
        shape=shape,
        element_size=lambda: 2,
        data_ptr=lambda: pointer,
        stride=lambda: strides,
    )


@pytest.mark.parametrize(
    "shape,strides",
    [
        ((2, 128), (128, 1)),
        ((2, 500), (504, 1)),
        ((2, 111), (113, 1)),
        ((2, 3, 128), (384, 128, 1)),
        ((1, 1, 128), (1, 3, 1)),
    ],
)
def test_alignment_fastpath_skips_selector(monkeypatch, shape, strides):
    import sgl_kernel.elementwise as elementwise

    def unexpected(device):
        pytest.fail("conservatively aligned tensors queried the selector")

    monkeypatch.setattr(
        elementwise,
        "_flashinfer_norm",
        SimpleNamespace(_use_cuda_norm=unexpected),
        raising=False,
    )
    x = _alignment_metadata(shape, strides)
    weight = _alignment_metadata((shape[-1],), (1,))
    elementwise._check_norm_alignment(x, weight, x, None)


@pytest.mark.parametrize("cuda_backend", [False, True, None])
@pytest.mark.parametrize(
    "role,axis", [(0, None), (1, None), (2, None), (0, 0), (0, 1), (2, 0), (2, 1)]
)
def test_alignment_fastpath_checks_every_role(monkeypatch, cuda_backend, role, axis):
    import sgl_kernel.elementwise as elementwise

    tensors = [
        _alignment_metadata((2, 3, 128), (384, 128, 1)),
        _alignment_metadata((128,), (1,)),
        _alignment_metadata((2, 3, 128), (384, 128, 1)),
    ]
    bad = tensors[role]
    strides = list(bad.stride())
    if axis is not None:
        strides[axis] += 1
    tensors[role] = _alignment_metadata(
        bad.shape, tuple(strides), pointer=258 if axis is None else 256
    )
    calls = []

    def select(device):
        calls.append(device)
        return cuda_backend

    backend = SimpleNamespace()
    if cuda_backend is not None:
        backend._use_cuda_norm = select
    monkeypatch.setattr(elementwise, "_flashinfer_norm", backend, raising=False)
    if cuda_backend is False:
        elementwise._check_norm_alignment(*tensors)
    else:
        with pytest.raises(
            ValueError, match="data pointer" if axis is None else "row stride"
        ):
            elementwise._check_norm_alignment(*tensors)
    assert len(calls) == int(cuda_backend is not None)


@pytest.mark.skipif(not _has_flashinfer, reason="requires real FlashInfer")
@pytest.mark.parametrize(
    "api", ("rmsnorm", "fused_add_rmsnorm", "gemma_rmsnorm", "gemma_fused_add_rmsnorm")
)
def test_alignment_fastpath_real_aligned(monkeypatch, api):
    import sgl_kernel.elementwise as elementwise

    def unexpected(device):
        pytest.fail("SGLang queried the selector for aligned input")

    # The public function keeps its real module globals and selects normally.
    proxy = SimpleNamespace(_use_cuda_norm=unexpected)
    setattr(proxy, api, getattr(elementwise._flashinfer_norm, api))
    monkeypatch.setattr(elementwise, "_flashinfer_norm", proxy)
    x = torch.randn(4, 500, device="cuda", dtype=torch.bfloat16)
    other = torch.randn_like(x)
    weight = torch.ones(500, device="cuda", dtype=x.dtype)
    fused = "fused_add" in api
    value = x.float() + other.float() if fused else x.float()
    reference = (
        value
        * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        * (weight.float() + int("gemma" in api))
    ).to(x.dtype)
    if fused:
        assert getattr(elementwise, api)(x, other, weight, enable_pdl=False) is None
        torch.testing.assert_close(x, reference, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(other, value.to(x.dtype), rtol=0, atol=0)
    else:
        assert (
            getattr(elementwise, api)(x, weight, out=other, enable_pdl=False) is other
        )
        torch.testing.assert_close(other, reference, rtol=1e-2, atol=2e-2)


@pytest.mark.skipif(not _has_flashinfer, reason="requires real FlashInfer")
@pytest.mark.parametrize(
    "api", ("rmsnorm", "fused_add_rmsnorm", "gemma_rmsnorm", "gemma_fused_add_rmsnorm")
)
@pytest.mark.parametrize("case", ["fastpath_offset", "fastpath_stride"])
def test_alignment_fastpath_real_rejection(api, case):
    result = run_isolated_norm(
        __file__, api, json.dumps([case]), timeout=180, check_fresh_cuda=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "GUARD_ROUTE_PASS" in result.stdout


def _guard_route_child(api, case):
    import flashinfer.norm as backend
    import sgl_kernel.elementwise as elementwise

    assert torch.cuda.device_count() == 1
    x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    if case == "fastpath_offset":
        x = torch.randn(x.numel() + 1, device="cuda", dtype=x.dtype)[1:].view(x.shape)
    else:
        x = torch.randn(4 * 129, device="cuda", dtype=x.dtype).as_strided(
            (4, 128), (129, 1)
        )
    other = torch.randn_like(x)
    weight = torch.ones(128, device="cuda", dtype=x.dtype)
    originals = [t.clone() for t in (x, other, weight)]
    cuda_backend = backend._use_cuda_norm(x.device)
    calls = []

    def select(device):
        calls.append("selector")
        return backend._use_cuda_norm(device)

    def operation(*args, **kwargs):
        calls.append("api")
        return getattr(backend, api)(*args, **kwargs)

    elementwise._flashinfer_norm = SimpleNamespace(
        _use_cuda_norm=select, **{api: operation}
    )
    with pytest.raises((ValueError, RuntimeError)) as error:
        if "fused_add" in api:
            getattr(elementwise, api)(x, other, weight, enable_pdl=False)
        else:
            getattr(elementwise, api)(x, weight, out=other, enable_pdl=False)
    assert "CUDA error" not in str(error.value)
    assert calls == (["selector"] if cuda_backend else ["selector", "api"])
    for actual, original in zip((x, other, weight), originals):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.arange(4, device="cuda") + 1, torch.arange(1, 5, device="cuda")
    )
    print("GUARD_ROUTE_PASS", api, case, "cuda" if cuda_backend else "cute", flush=True)


@pytest.mark.parametrize(
    "api", ("rmsnorm", "fused_add_rmsnorm", "gemma_rmsnorm", "gemma_fused_add_rmsnorm")
)
@pytest.mark.parametrize("shape", [(0, 128), (2, 0)])
def test_empty_external_skips_selector(monkeypatch, api, shape):
    import sgl_kernel.elementwise as elementwise

    def unexpected(*args, **kwargs):
        pytest.fail("empty input reached backend selection or execution")

    backend = SimpleNamespace(_use_cuda_norm=unexpected, **{api: unexpected})
    monkeypatch.setattr(elementwise, "_has_flashinfer", True)
    monkeypatch.setattr(elementwise, "_flashinfer_norm", backend, raising=False)
    x = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    other = torch.empty_like(x)
    weight = torch.empty(shape[-1], device="cuda", dtype=x.dtype)
    if "fused_add" in api:
        assert getattr(elementwise, api)(x, other, weight, enable_pdl=False) is None
    else:
        assert (
            getattr(elementwise, api)(x, weight, out=other, enable_pdl=False) is other
        )


@pytest.mark.skipif(not _has_flashinfer, reason="requires real FlashInfer")
@pytest.mark.parametrize(
    "api", ("rmsnorm", "fused_add_rmsnorm", "gemma_rmsnorm", "gemma_fused_add_rmsnorm")
)
@pytest.mark.parametrize(
    "case", ("compact_offset16", "strided_offset8", "weight_offset8")
)
def test_external_backend_alignment(api, case):
    result = run_isolated_norm(
        __file__, api, json.dumps([case]), timeout=180, check_fresh_cuda=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REAL_BACKEND_PASS" in result.stdout, result.stdout + result.stderr


@pytest.mark.skipif(not _has_flashinfer, reason="requires real FlashInfer")
@pytest.mark.parametrize(
    "api", ("rmsnorm", "fused_add_rmsnorm", "gemma_rmsnorm", "gemma_fused_add_rmsnorm")
)
@pytest.mark.parametrize(
    "cases", [("aligned", "empty"), ("input_offset",), ("other_stride",)]
)
def test_external_graph_contract(api, cases):
    # Reuse the existing capture/replay oracle. Potentially unsafe cases stay
    # isolated, including a host rejection followed by a valid captured op.
    script = Path(__file__).with_name("test_norm_native_validation.py")
    batch = [("graph", api, "public", case) for case in cases]
    result = run_isolated_norm(
        script,
        "--batch",
        json.dumps(batch),
        timeout=180,
        check_fresh_cuda=any(case not in ("aligned", "empty") for case in cases),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("CUDA_GRAPH_CAPTURE_REPLAY_PASS") == len(cases)


def _backend_alignment_child(api, case):
    import flashinfer.norm as backend
    import sgl_kernel

    assert torch.cuda.device_count() == 1
    fused = "fused_add" in api
    hidden = 128 if case == "compact_offset16" else 500
    x = torch.randn(4, hidden, device="cuda", dtype=torch.bfloat16)
    other = torch.randn_like(x)
    weight = torch.randn(hidden, device="cuda", dtype=x.dtype)
    if case == "weight_offset8":
        weight = torch.randn(hidden + 4, device="cuda", dtype=x.dtype)[4:]
    else:
        offset = 8 if case == "compact_offset16" else 4
        stride = hidden if case == "compact_offset16" else hidden + 4
        x = torch.randn(4 * stride + offset, device="cuda", dtype=x.dtype)[offset:]
        x = x.as_strided((4, hidden), (stride, 1))
    originals = [t.clone() for t in (x, other, weight)]
    value = x.float() + other.float() if fused else x.float()
    reference = (
        value
        * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        * (weight.float() + int("gemma" in api))
    ).to(x.dtype)
    cuda_backend = backend._use_cuda_norm(x.device)
    try:
        if fused:
            result = getattr(sgl_kernel, api)(x, other, weight, enable_pdl=False)
        else:
            result = getattr(sgl_kernel, api)(x, weight, out=other, enable_pdl=False)
        torch.cuda.synchronize()
    except ValueError as error:
        assert not cuda_backend and "alignment" in str(error), str(error)
        for actual, before in zip((x, other, weight), originals):
            torch.testing.assert_close(actual, before, rtol=0, atol=0)
    else:
        assert cuda_backend, "CuTe's stronger compiled pointer contract was bypassed"
        torch.testing.assert_close(
            x if fused else result, reference, rtol=1e-2, atol=2e-2
        )
        if fused:
            assert result is None
            torch.testing.assert_close(other, value.to(x.dtype), rtol=0, atol=0)
        else:
            assert result is other
            torch.testing.assert_close(x, originals[0], rtol=0, atol=0)
        torch.testing.assert_close(weight, originals[2], rtol=0, atol=0)
    torch.testing.assert_close(
        torch.arange(4, device="cuda") + 1, torch.arange(1, 5, device="cuda")
    )
    torch.cuda.synchronize()
    print(
        "REAL_BACKEND_PASS", api, case, "cuda" if cuda_backend else "cute", flush=True
    )


@pytest.mark.skipif(
    not _has_flashinfer, reason="requires the real optional FlashInfer backend"
)
@pytest.mark.parametrize("api,cases", GROUPS)
def test_external_3d_contract(api, cases):
    result = run_isolated_norm(
        __file__,
        api,
        json.dumps(cases),
        timeout=180,
        check_fresh_cuda=any(case in UNSAFE_3D for case in cases),
    )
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
    elif case.endswith("batch_stride") or case.endswith("head_stride"):
        strides = (
            (heads * hidden + 1, hidden, 1)
            if case.endswith("batch_stride")
            else (heads * (hidden + 1), hidden + 1, 1)
        )
        if case.startswith("input"):
            x = view(strides)
        else:
            out = view(strides)
    elif case in ("input_offset", "output_offset", "weight_offset"):
        target_shape = (hidden,) if case == "weight_offset" else shape
        count = hidden if case == "weight_offset" else batch * heads * hidden
        shifted = torch.randn(count + 1, device="cuda", dtype=x.dtype)[1:].view(
            target_shape
        )
        if case == "input_offset":
            x = shifted
        elif case == "output_offset":
            out = shifted
        else:
            weight = shifted
    elif case == "empty_other_shape":
        out = torch.empty(batch, heads, hidden + 1, device="cuda", dtype=x.dtype)
    elif case == "empty_weight_dtype":
        weight = weight.to(torch.float16)
    elif case == "empty_weight_shape":
        weight = torch.empty(hidden + 1, device="cuda", dtype=x.dtype)
    reject = case in UNSAFE_3D or case.startswith("empty")
    cuda_backend = backend._use_cuda_norm(x.device)
    # FlashInfer 0.7.5.post1's CUDA Gemma binding supports 2D only. Its CuTe
    # Gemma path supports QK 3D; do not claim fallback numerical coverage here.
    unsupported_3d = api == "gemma_rmsnorm" and cuda_backend and x.numel() != 0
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
        except (ValueError, RuntimeError) as error:
            assert "CUDA error" not in str(error), str(error)
            if reject:
                # CuTe validates its compiled stride contract inside FlashInfer;
                # metadata and CUDA JIT alignment are rejected by SGLang first.
                delegated = case in UNSAFE_3D and not cuda_backend
            else:
                assert unsupported_3d and "input must be a 2D tensor" in str(error)
                delegated = True
            assert len(calls) == int(delegated), str(error)
            for tensor, before in zip((x, out, weight), originals):
                torch.testing.assert_close(tensor, before, rtol=0, atol=0)
        else:
            assert not reject and not unsupported_3d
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
        if case in ("compact_offset16", "strided_offset8", "weight_offset8"):
            _backend_alignment_child(sys.argv[1], case)
        elif case in ("fastpath_offset", "fastpath_stride"):
            _guard_route_child(sys.argv[1], case)
        else:
            _child(sys.argv[1], case)
