"""Tests for BF16 and block-FP8 JIT fused-A GEMMs."""

import sys

import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import get_ci_test_range, is_hip_runtime
from sglang.kernels.ops.gemm.bf16_bmm_small_m import (
    bf16_bmm_small_m,
    bf16_bmm_small_m_mxfp8,
    can_use_bf16_bmm_small_m,
)
from sglang.kernels.ops.gemm.dsv3_fused_a_gemm import (
    dsv3_fused_a_gemm,
    dsv3_fused_a_gemm_fp8,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=75, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_cuda_ci(est_time=75, stage="base-c", runner_config="4-gpu-gb300")

# hd_in must be a multiple of 256; 2048/6144/7168 cover the real fused-A shapes
# (2048 is q_b_proj TP4/TP8, 6144/7168 are qkv_a).
HD_INS = [2048, 6144, 7168]
# hd_out must be a multiple of 16; 2048/2112/2624/4096 cover real fused-A variants
# (2048/4096 are q_b_proj TP8/TP4, 2112/2624 are qkv_a).
HD_OUTS = [2048, 2112, 2624, 4096]
NUM_TOKENS = get_ci_test_range(list(range(1, 17)), [1, 8, 16])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("hd_out", HD_OUTS)
@pytest.mark.parametrize("hd_in", HD_INS)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_dsv3_fused_a_gemm(num_tokens, hd_in, hd_out):
    if not current_arch().is_sm_at_least(9):
        pytest.skip("SM90+ required")

    mat_a = torch.randn(num_tokens, hd_in, dtype=torch.bfloat16, device="cuda")
    mat_b = torch.randn(hd_out, hd_in, dtype=torch.bfloat16, device="cuda").transpose(
        0, 1
    )

    ref = F.linear(mat_a, mat_b.T)
    out = dsv3_fused_a_gemm(mat_a, mat_b)

    assert out.shape == (num_tokens, hd_out)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-3)
    if num_tokens == 1 and hd_in == HD_INS[0] and hd_out == HD_OUTS[0]:
        prealloc = torch.empty_like(ref)
        assert dsv3_fused_a_gemm(mat_a, mat_b, output=prealloc) is prealloc
        torch.testing.assert_close(prealloc, ref, rtol=1e-2, atol=1e-3)


@pytest.fixture
def cuda_device():
    if not torch.cuda.is_available() or is_hip_runtime():
        pytest.skip("CUDA required")


@pytest.fixture
def cuda_sm10x(cuda_device):
    if not current_arch().is_sm(10):
        pytest.skip("SM10x required")


def _fp8_case(m, n, k, scale_format):
    torch.manual_seed(0)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w = (16 * torch.randn((n, k), device="cuda")).to(torch.float8_e4m3fn)
    shape = ((n + 127) // 128, k // 128)
    if scale_format == "fp32":
        scales = torch.rand(shape, device="cuda") / 64 + 1 / 128
        stored = scales
    else:
        exponents = torch.randint(119, 125, shape, device="cuda", dtype=torch.int32)
        # Exponent bits instead of torch.exp2, which compiles through NVRTC: CUDA 13.0's NVRTC rejects SM107.
        scales = (exponents << 23).view(torch.float32)
        # Build the packed layout independently of the production scale transform.
        # Poison unused K bytes to expose reading beyond the last block.
        padded = torch.full(
            (n, (k // 128 + 3) // 4 * 4),
            255,
            device="cuda",
            dtype=torch.uint8,
        )
        padded[:, : k // 128] = exponents.repeat_interleave(128, dim=0)[:n]
        packed = padded.view(torch.int32)
        # Maintain the production column stride even for K <= 512 (one column).
        stored = torch.empty_strided(
            packed.shape, (1, n), device=packed.device, dtype=packed.dtype
        ).copy_(packed)
    effective_w = w.double() * scales.double().repeat_interleave(128, dim=0)[
        :n
    ].repeat_interleave(128, dim=1)
    return x, w, stored, effective_w


@pytest.mark.usefixtures("cuda_sm10x")
@pytest.mark.parametrize("scale_format", ["fp32", "ue8m0"])
@pytest.mark.parametrize("m", [1, 3, 8, 9, 16])
@pytest.mark.parametrize(
    "n,k",
    [
        (16, 128),
        (144, 640),
        (2624, 6144),
        (4096, 2048),
        (2112, 7168),
        (6144, 4096),
        (2048, 2048),
        (6144, 2048),
        (1024, 6144),
        (6144, 512),
    ],
)
def test_fp8_fused_a_gemm(m, n, k, scale_format):
    x, w, scales, effective_w = _fp8_case(m, n, k, scale_format)
    ref = (x.double() @ effective_w.T).bfloat16()
    out = torch.empty_like(ref)
    result = dsv3_fused_a_gemm_fp8(x, w, scales, output=out)
    assert result is out
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-3)


@pytest.mark.usefixtures("cuda_sm10x")
@pytest.mark.parametrize("m", [6, 12])
def test_fp8_fused_a_gemm_large_activations(m):
    # The tuned shapes run FP16 operands: activations in the thousands are exact, and the sums (far beyond
    # the FP16 range) stay correct only if the accumulation is FP32.
    x, w, scales, effective_w = _fp8_case(m, 2624, 6144, "fp32")
    x = x * 2000
    ref = (x.double() @ effective_w.T).bfloat16()
    out = dsv3_fused_a_gemm_fp8(x, w, scales)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-3)


@pytest.mark.usefixtures("cuda_sm10x")
@pytest.mark.parametrize("scale_format", ["fp32", "ue8m0"])
def test_fp8_fused_a_gemm_strided_scales(scale_format):
    x, w, scales, effective_w = _fp8_case(9, 144, 640, scale_format)
    storage = torch.empty(
        (scales.shape[0] * 2, scales.shape[1] * 3),
        device="cuda",
        dtype=scales.dtype,
    )
    strided = storage[::2, ::3]
    strided.copy_(scales)
    out = dsv3_fused_a_gemm_fp8(x, w, strided)
    ref = (x.double() @ effective_w.T).bfloat16()
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-3)


@pytest.mark.usefixtures("cuda_sm10x")
def test_fp8_fused_a_gemm_torch_compile():
    x, w, scales, effective_w = _fp8_case(9, 144, 640, "fp32")
    ref = (x.double() @ effective_w.T).bfloat16()
    compiled = torch.compile(dsv3_fused_a_gemm_fp8, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x, w, scales), ref, rtol=1e-2, atol=1e-3)


@triton.jit
def _late_writer(src, dst, n_elements, one, zero, spin, BLOCK: tl.constexpr):
    # Releases its dependent grid first, then stores long after, like a producer whose tail is still running.
    tl.extra.cuda.gdc_launch_dependents()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src + offs, mask=mask, other=0.0).to(tl.float32)
    for _ in range(spin):
        x = x * one + zero
    tl.store(dst + offs, x.to(tl.bfloat16), mask=mask)


@pytest.mark.usefixtures("cuda_sm10x")
def test_fp8_fused_a_gemm_waits_for_its_pdl_producer():
    """In a graph, behind a producer that releases its dependent early and stores late, the GEMM reads the new output.

    Regression: activation loads were scheduled above the PDL wait, so each replay used the previous replay's input.
    """
    m, n, k = 6, 2624, 6144
    _, w, scales, effective_w = _fp8_case(m, n, k, "ue8m0")
    src = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    act = torch.zeros_like(src)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    def step():
        _late_writer[(triton.cdiv(m * k, 1024),)](
            src, act, m * k, 1.0, 0.0, 16384, BLOCK=1024, launch_pdl=True
        )
        dsv3_fused_a_gemm_fp8(act, w, scales, output=out)

    step()  # compile before capture, as server graph warmup does
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(4):
        src.normal_()
        graph.replay()
        ref = (act.double() @ effective_w.T).bfloat16()
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-3)


def _fake_cuda_arch(major: int, minor: int):
    from types import SimpleNamespace

    from sglang.kernels.arch._cuda import CudaArch

    arch = CudaArch()
    arch.props = SimpleNamespace(major=major, minor=minor)
    return arch


@pytest.fixture
def fp8_projection(cuda_device, monkeypatch):
    from types import SimpleNamespace

    from sglang.kernels.ops.gemm import fused_a_gemm as dispatch
    from sglang.srt import runtime_context
    from sglang.srt.layers.quantization import fp8, fp8_utils

    # Backend selection is unrelated to the stored-layout dispatch contract.
    monkeypatch.setattr(fp8, "dispatch_w8a8_block_fp8_linear", lambda **kw: None)
    # Simulate a worker with a published execution config.
    monkeypatch.setattr(
        runtime_context.RuntimeContext,
        "is_config_namespace_published",
        lambda self, name: name == "exec",
    )
    monkeypatch.setattr(
        runtime_context,
        "get_exec",
        lambda: SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        ),
    )
    monkeypatch.setattr(
        fp8_utils,
        "get_fp8_gemm_runner_backend",
        lambda: fp8_utils.Fp8GemmRunnerBackend.AUTO,
    )
    sm103 = _fake_cuda_arch(10, 3)
    monkeypatch.setattr(dispatch, "current_arch", lambda: sm103)
    monkeypatch.setattr(
        dispatch, "_FP8_SMALL_M_SHAPES", dispatch._FP8_SMALL_M_SHAPES | {(144, 640)}
    )
    method = fp8.Fp8LinearMethod(
        fp8.Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    )

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            _, weight, scales, _ = _fp8_case(1, 144, 640, "fp32")
            self.weight = torch.nn.Parameter(weight, requires_grad=False)
            self.weight_scale_inv = torch.nn.Parameter(scales, requires_grad=False)
            self.quant_method = method

    return Projection()


def _fp8_projection_reference(layer, x):
    scales = layer.weight_scale_inv.double()
    weight = layer.weight.double() * scales.repeat_interleave(128, dim=0)[
        : layer.weight.shape[0]
    ].repeat_interleave(128, dim=1)
    return (x.double() @ weight.T).bfloat16()


@pytest.mark.parametrize(
    "case",
    [
        "eligible",
        "unlisted_shape",
        "unpublished",
        "sm90",
        "sm100",
        "sm107",
        "sm120",
        "deterministic",
        "block32",
        "bad_scales",
        "broadcast_scales",
        "unaligned_weight",
        "batch_invariant",
        "explicit_backend",
        "non_cuda",
    ],
)
def test_fp8_small_m_eligible(fp8_projection, monkeypatch, case):
    from types import SimpleNamespace

    from sglang.kernels.arch.base import DeviceArch
    from sglang.kernels.ops.gemm import fused_a_gemm as dispatch
    from sglang.srt import runtime_context
    from sglang.srt.layers.quantization import fp8, fp8_utils

    block_size = [128, 128]
    if case == "non_cuda":
        monkeypatch.setattr(dispatch, "current_arch", DeviceArch)
    elif case == "unlisted_shape":
        monkeypatch.setattr(dispatch, "_FP8_SMALL_M_SHAPES", frozenset())
    elif case == "unpublished":
        monkeypatch.setattr(
            runtime_context.RuntimeContext,
            "is_config_namespace_published",
            lambda self, name: False,
        )
    elif case in ("sm90", "sm100", "sm107", "sm120"):
        sm = int(case[2:])
        arch = _fake_cuda_arch(sm // 10, sm % 10)
        monkeypatch.setattr(dispatch, "current_arch", lambda: arch)
    elif case == "deterministic":
        monkeypatch.setattr(
            runtime_context,
            "get_exec",
            lambda: SimpleNamespace(
                deterministic=SimpleNamespace(enable_deterministic_inference=True)
            ),
        )
    elif case == "block32":
        block_size = [1, 32]
    elif case == "bad_scales":
        fp8_projection.weight_scale_inv = torch.nn.Parameter(
            torch.ones((2, 4), device="cuda"), requires_grad=False
        )
    elif case == "broadcast_scales":
        scale = fp8_projection.weight_scale_inv
        fp8_projection.weight_scale_inv = torch.nn.Parameter(
            scale[:1].expand_as(scale), requires_grad=False
        )
    elif case == "unaligned_weight":
        w = fp8_projection.weight
        fp8_projection.weight = torch.nn.Parameter(
            w.new_empty(w.numel() + 1)[1:].view_as(w), requires_grad=False
        )
    elif case == "batch_invariant":
        from sglang.srt import batch_invariant_ops

        monkeypatch.setattr(
            batch_invariant_ops, "is_batch_invariant_mode_enabled", lambda: True
        )
    elif case == "explicit_backend":
        monkeypatch.setattr(
            fp8_utils,
            "get_fp8_gemm_runner_backend",
            lambda: fp8_utils.Fp8GemmRunnerBackend.DEEP_GEMM,
        )
    eligible = fp8._fp8_small_m_eligible(
        layer=fp8_projection, weight_block_size=block_size
    )
    assert eligible == (case in ("eligible", "sm100", "sm107"))


@pytest.mark.usefixtures("cuda_sm10x")
@pytest.mark.parametrize("scale_format", ["fp32", "ue8m0"])
@pytest.mark.parametrize(
    "n,k",
    [(2048, 4096), (1024, 2048), (2048, 512), (4608, 2048), (512, 2048), (2048, 256)],
)
def test_fp8_small_m_qwen(fp8_projection, monkeypatch, n, k, scale_format):
    from sglang.kernels.ops.gemm import fused_a_gemm as dispatch
    from sglang.srt.layers.quantization import fp8

    layer = fp8_projection
    x, w, scales, effective_w = _fp8_case(16, n, k, scale_format)
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(scales, requires_grad=False)
    for sm in (100, 107, 103):
        arch = _fake_cuda_arch(sm // 10, sm % 10)
        monkeypatch.setattr(dispatch, "current_arch", lambda arch=arch: arch)
        assert fp8._fp8_small_m_eligible(layer, [128, 128]) == (sm == 103)

    method = layer.quant_method
    method.process_weights_after_loading_block_quant(layer)
    assert layer.small_m_w8a16
    ref = (x.double() @ effective_w.T).bfloat16()
    for m in (1, 2, 4, 8, 9, 16):
        torch.testing.assert_close(
            method.apply(layer, x[:m]), ref[:m], rtol=1e-2, atol=1e-3
        )


@pytest.mark.parametrize("case", ["too_many_rows", "strided", "unaligned", "fp16"])
def test_fp8_small_m_linear_declines(fp8_projection, case):
    from sglang.kernels.ops.gemm.fused_a_gemm import (
        fp8_small_m_linear,
        fp8_small_m_max_tokens,
    )

    x = torch.randn(
        (17 if case == "too_many_rows" else 3, 640),
        device="cuda",
        dtype=torch.float16 if case == "fp16" else torch.bfloat16,
    )
    if case == "strided":
        x = x.T.contiguous().T
    elif case == "unaligned":
        x = x.new_empty(x.numel() + 1)[1:].view_as(x)
    assert (
        fp8_small_m_linear(
            x,
            fp8_projection.weight,
            fp8_projection.weight_scale_inv,
            max_tokens=fp8_small_m_max_tokens(fp8_projection),
        )
        is None
    )


@pytest.mark.usefixtures("cuda_sm10x")
def test_fp8_small_m_apply_after_weight_loading(fp8_projection):
    method = fp8_projection.quant_method
    method.process_weights_after_loading_block_quant(fp8_projection)
    assert fp8_projection.small_m_w8a16
    x = torch.randn((3, 640), device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(
        method.apply(fp8_projection, x),
        _fp8_projection_reference(fp8_projection, x),
        rtol=1e-2,
        atol=1e-3,
    )
    # Bias, pre-quantized activations and larger batches keep the W8A8 path.
    w8a8_out = object()
    method.w8a8_block_fp8_linear = lambda **kw: w8a8_out
    bias = torch.ones(144, device="cuda")
    assert method.apply(fp8_projection, x, bias=bias) is w8a8_out
    assert method.apply(fp8_projection, x.new_zeros(17, 640)) is w8a8_out
    quantized = (x.to(torch.float8_e4m3fn), torch.ones((3, 5), device="cuda"))
    assert method.apply(fp8_projection, quantized) is w8a8_out


@pytest.mark.usefixtures("cuda_sm10x")
def test_fp8_small_m_flag_is_per_layer(fp8_projection):
    """Loading a bias-less module that shares the quant method (the DCP q_b_proj
    replica) must not raise or change the original layer's flag."""
    method = fp8_projection.quant_method
    method.process_weights_after_loading_block_quant(fp8_projection)
    _, weight, scales, _ = _fp8_case(1, 288, 640, "fp32")
    replica = torch.nn.Module()
    replica.weight = torch.nn.Parameter(weight, requires_grad=False)
    replica.weight_scale_inv = torch.nn.Parameter(scales, requires_grad=False)
    method.process_weights_after_loading_block_quant(replica)
    assert fp8_projection.small_m_w8a16 and not replica.small_m_w8a16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bf16_bmm_small_m():
    if not current_arch().is_sm_at_least(9):
        pytest.skip("SM90+ required")
    from flashinfer import mxfp8_quantize

    g = torch.Generator(device="cuda").manual_seed(42)
    m, h, k, n = 9, 8, 192, 512
    x = (torch.randn(m, h, k, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    w = (
        (torch.randn(h, n, k, device="cuda", generator=g) * 0.1)
        .to(torch.bfloat16)
        .transpose(1, 2)
    )
    assert can_use_bf16_bmm_small_m(x, w)
    unaligned_buf = torch.empty(h * (n * k + 1), dtype=torch.bfloat16, device="cuda")
    assert not can_use_bf16_bmm_small_m(
        x, torch.as_strided(unaligned_buf, (h, k, n), (n * k + 1, 1, k))
    )

    padded = torch.zeros(m, h, 576, dtype=torch.bfloat16, device="cuda")
    x_buf = x.clone()
    bf16_bmm_small_m(x_buf, w, out=padded[:, :h, :n])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bf16_bmm_small_m(x_buf, w, out=padded[:, :h, :n])
    x_buf.mul_(0.75)
    graph.replay()
    ref = torch.bmm(x_buf.transpose(0, 1), w).transpose(0, 1)
    torch.testing.assert_close(
        padded[:, :h, :n].float(), ref.float(), rtol=1e-2, atol=1e-2
    )
    assert not padded[:, :h, n:].any()

    if current_arch().is_sm(10):
        x2 = (torch.randn(4, 16, 512, device="cuda", generator=g) * 0.5).to(
            torch.bfloat16
        )
        w2 = (
            (torch.randn(16, 256, 512, device="cuda", generator=g) * 0.1)
            .to(torch.bfloat16)
            .transpose(1, 2)
        )
        bf16_ref = bf16_bmm_small_m(x2, w2, config=(8, 2, 2)).reshape(4, 4096)
        q_r, sf_r = mxfp8_quantize(bf16_ref, is_sf_swizzled_layout=True, alignment=32)
        q_g, sf_g = bf16_bmm_small_m_mxfp8(x2, w2)
        assert torch.equal(q_g.view(torch.uint8), q_r.view(torch.uint8))
        assert torch.equal(
            sf_g.view(torch.uint8).reshape(-1), sf_r.view(torch.uint8).reshape(-1)
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
