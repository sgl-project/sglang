"""Correctness tests for the trait-driven per_token_group_quant JIT kernel.

The reference is computed in pure PyTorch (the quantization math itself), NOT by
calling the v2 / minimax kernels -- those are being deprecated, so the tests
must outlive them.

Two guard strengths, chosen by what the kernel's numerics can actually pin:
  - UE8M0 paths: the quant multiplier is an exact power of two (a bit shift, no
    division), so codes and packed exponent bytes are compared BIT-EXACT
    against the torch reference. These are the production paths (DeepGEMM dense,
    EP-MoE), so this is where bit-exactness matters.
  - fp32 / int8 scale paths: the kernel divides under ``--use_fast_math`` (fast
    reciprocal), so codes are not bit-reproducible from an exact torch divide.
    Those tests pin the exactly-reproducible parts -- the stored scale (a single
    multiply) -- and the dequant round-trip error, which is what downstream
    actually consumes.
"""

import itertools
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range, should_run_full_tests
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.quantization.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
    fp8_dtype,
    fp8_max,
    sglang_per_token_group_quant_fp8,
)
from sglang.kernels.ops.quantization.per_token_group_quant import (
    per_token_group_quant,
)
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.moe_runner import deep_gemm as moe_deep_gemm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=200, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_cuda_ci(est_time=180, stage="nightly", runner_config="1-gpu-large")

G = 128
FMAX = float(fp8_max)  # 448 for e4m3
I8_MAX, I8_MIN = 127.0, -128.0
EPS = 1e-10


# --------------------------------------------------------------------------- #
# Pure-torch references (match the kernel's expression order).
# --------------------------------------------------------------------------- #
def _group_amax(x: torch.Tensor, gs: int) -> torch.Tensor:
    """Per-group absmax over the last dim, floored at EPS. Returns [..., ng]."""
    xf = x.float().unflatten(-1, (-1, gs))
    return xf.abs().amax(-1).clamp_min(EPS)


def _quantize(x: torch.Tensor, gs: int, quant_scale: torch.Tensor, out_dtype, lo, hi):
    xf = x.float().unflatten(-1, (-1, gs))
    q = (xf * quant_scale.unsqueeze(-1)).clamp(lo, hi).to(out_dtype)
    return q.flatten(-2)


def ref_fp8_fp32_scale(x, gs):
    """fp8 codes + fp32 stored scale (scale = amax / FMAX, a single multiply)."""
    amax = _group_amax(x, gs)
    scale_inv = amax * (1.0 / FMAX)
    q = _quantize(x, gs, FMAX / amax, fp8_dtype, -FMAX, FMAX)
    return q, scale_inv


def ref_int8(x, gs):
    amax = _group_amax(x, gs)
    scale_inv = amax * (1.0 / I8_MAX)
    q = _quantize(x, gs, I8_MAX / amax, torch.int8, I8_MIN, I8_MAX)
    return q, scale_inv


def ref_fp8_ue8m0(x, gs):
    """fp8 codes + UE8M0 exponent bytes [..., ng]. The multiplier 2^-e is exact
    in fp32, so codes are bit-reproducible (unlike the fp32-scale path)."""
    amax = _group_amax(x, gs)
    raw = (amax / FMAX).contiguous()
    bits = raw.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(
        torch.int32
    )  # ceil to ue8m0
    quant_scale = ((127 + 127 - exp) << 23).view(torch.float32)  # 2^(127 - (exp-127))
    q = _quantize(x, gs, quant_scale, fp8_dtype, -FMAX, FMAX)
    return q, exp.to(torch.uint8)


def ref_fp8_fp32_pow2(x, gs=32):
    """Finite-input reference with FP32 power-of-two scales."""
    xf = x.float().unflatten(-1, (-1, gs))
    amax = xf.abs().amax(-1)
    raw = (amax.clamp_min(EPS) * (1.0 / FMAX)).contiguous()
    bits = raw.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
    scale = (exp << 23).view(torch.float32)
    multiplier = ((254 - exp) << 23).view(torch.float32)
    scaled = xf * multiplier.unsqueeze(-1)
    q = scaled.clamp(-FMAX, FMAX).to(fp8_dtype).flatten(-2)
    return q, scale


def _check_fp32_pow2(x, public=False):
    q_ref, s_ref = ref_fp8_fp32_pow2(x)
    q = torch.empty_like(x, dtype=fp8_dtype)
    s = torch.full((x.shape[0], x.shape[1] // 32), torch.nan, device=x.device)
    if public:
        sglang_per_token_group_quant_fp8(
            x, 32, scale_ue8m0=True, output_q=q, output_s=s
        )
    else:
        per_token_group_quant(x, q, s, 32, scale_ue8m0=True)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s.view(torch.int32), s_ref.view(torch.int32))


@pytest.mark.parametrize("public", [False, True])
@pytest.mark.parametrize(
    "shape", [(0, 5120), (1, 32), (7, 96), (33, 160), (128, 1536), (4096, 5120)]
)
def test_fp32_pow2_group32(shape, public):
    torch.manual_seed(42)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    _check_fp32_pow2(x, public)


def test_fp32_pow2_public_batched():
    """Unmasked batched inputs retain their shape and row-major FP32 scales."""
    torch.manual_seed(42)
    x = torch.randn(2, 3, 64, device="cuda", dtype=torch.bfloat16)
    q, s = sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)
    q_ref, s_ref = ref_fp8_fp32_pow2(x)
    assert q.shape == x.shape
    assert s.shape == (2, 3, 2)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s.view(torch.int32), s_ref.view(torch.int32))


@pytest.mark.parametrize("offset", [8, 16])
def test_fp32_pow2_public_offset_view(offset):
    # v2 admits a 16B-aligned view; the trait kernel requires 32B alignment.
    x = torch.randn(3 * 160 + offset, device="cuda", dtype=torch.bfloat16)
    _check_fp32_pow2(x[offset:].view(3, 160), public=True)


@pytest.mark.parametrize("offset", [0, 8])
def test_fp32_pow2_public_singleton_scale(offset):
    """A contiguous transposed [8, 1] FP32 buffer must receive FP32 scales."""
    torch.manual_seed(42)
    # Exercise the Hopper trait path and its 16B-aligned v2 fallback.
    storage = torch.randn(8 * 32 + offset, device="cuda", dtype=torch.bfloat16)
    x = storage[offset:].view(8, 32)
    q = torch.empty_like(x, dtype=fp8_dtype)
    s = torch.full((1, 8), torch.nan, device="cuda", dtype=torch.float32).T
    assert s.is_contiguous() and s.stride() == (1, 8)

    q_out, s_out = sglang_per_token_group_quant_fp8(
        x, 32, scale_ue8m0=True, output_q=q, output_s=s
    )
    q_ref, s_ref = ref_fp8_fp32_pow2(x)
    assert q_out is q and s_out is s
    assert s.stride() == (1, 8)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s.view(torch.int32), s_ref.view(torch.int32))


@pytest.mark.parametrize("mixed_groups", [False, True])
def test_fp32_pow2_finite_bf16_encodings(mixed_groups):
    # Includes signed zero, subnormals and exponent boundaries. Uniform groups
    # exercise the full scale range; shuffled groups mix small and large values.
    values = torch.arange(65536, device="cuda").to(torch.int16).view(torch.bfloat16)
    values = values[torch.isfinite(values)]
    if mixed_groups:
        torch.manual_seed(42)
        x = values[torch.randperm(values.numel(), device="cuda")].view(-1, 32)
    else:
        x = values[:, None].expand(-1, 32).contiguous()
    _check_fp32_pow2(x)


def test_fp32_pow2_graph_replay():
    x = torch.zeros(33, 160, device="cuda", dtype=torch.bfloat16)
    q = torch.empty_like(x, dtype=fp8_dtype)
    s = torch.empty(33, 5, device="cuda")

    def run():
        sglang_per_token_group_quant_fp8(
            x, 32, scale_ue8m0=True, output_q=q, output_s=s
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for value in (0.0, 1.0, -1.0):
        x.normal_()
        x[0, :32] = value
        graph.replay()
        q_ref, s_ref = ref_fp8_fp32_pow2(x)
        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s.view(torch.int32), s_ref.view(torch.int32))


@pytest.mark.parametrize("offset", [0, 8])
@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_fp32_pow2_compile(offset, backend):
    # Dispatch must remain traceable, including the 16B-aligned v2 fallback.
    def quantize(x):
        return sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)

    storage = torch.randn(33 * 160 + offset, device="cuda", dtype=torch.bfloat16)
    x = storage[offset:].view(33, 160)
    compiled = torch.compile(quantize, backend=backend, fullgraph=True)
    for value in (0.0, 1.0):
        x.normal_()
        x[0, :32] = value
        q, s = compiled(x)
        q_ref, s_ref = ref_fp8_fp32_pow2(x)
        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s.view(torch.int32), s_ref.view(torch.int32))


@pytest.mark.parametrize(
    "dtype,group_size", [(torch.float16, 32), (torch.bfloat16, 128)]
)
def test_fp32_pow2_public_fallback(dtype, group_size):
    x = torch.zeros(3, 128, device="cuda", dtype=dtype)
    x[1] = torch.finfo(dtype).tiny
    x[2] = torch.finfo(dtype).max
    q, s = sglang_per_token_group_quant_fp8(x, group_size, scale_ue8m0=True)
    q_ref, s_ref = ref_fp8_fp32_pow2(x, group_size)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s.view(torch.int32), s_ref.view(torch.int32))


def _check_fp32_pow2_col_major_tma(x: torch.Tensor, group_size: int):
    q_ref, s_ref = ref_fp8_fp32_pow2(x, group_size)
    q, s = sglang_per_token_group_quant_fp8(
        x,
        group_size,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
        scale_packed=False,
    )
    aligned_m = (x.shape[0] + 3) // 4 * 4
    assert q.shape == x.shape and q.dtype == fp8_dtype
    assert s.shape == (x.shape[0], x.shape[1] // group_size)
    assert s.dtype == torch.float32
    if x.shape[0] > 0:
        assert s.stride() == (1, aligned_m)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s.contiguous().view(torch.int32), s_ref.view(torch.int32))


@pytest.mark.parametrize("group_size", [32, 128])
@pytest.mark.parametrize("shape", [(0, 256), (1, 128), (5, 256), (33, 1536)])
def test_fp32_pow2_col_major_tma(shape, group_size):
    torch.manual_seed(42 + group_size + shape[0])
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    _check_fp32_pow2_col_major_tma(x, group_size)


@pytest.mark.parametrize(
    "dtype,shape,group_size,offset",
    [
        (torch.bfloat16, (5, 256), 128, 8),  # 16B-aligned BF16 view -> v2 fallback
        (torch.float16, (5, 256), 32, 0),  # FP16 multi-group -> v2 fallback
        (torch.float16, (5, 128), 128, 0),  # FP16 G==1 (contiguous col-major view)
    ],
)
def test_fp32_pow2_col_major_tma_v2_fallbacks(dtype, shape, group_size, offset):
    torch.manual_seed(17 + group_size + offset)
    storage = torch.randn(shape[0] * shape[1] + offset, device="cuda", dtype=dtype)
    x = storage[offset:].view(shape)
    if dtype == torch.float16:
        x[0] = 0.0
        x[1] = torch.finfo(torch.float16).tiny
        x[2] = torch.finfo(torch.float16).max
    _check_fp32_pow2_col_major_tma(x, group_size)


@pytest.mark.parametrize(
    "dtype,offset",
    [(torch.bfloat16, 0), (torch.bfloat16, 8), (torch.float16, 0)],
)
def test_fp32_pow2_col_major_tma_strided_output_q(dtype, offset):
    torch.manual_seed(23 + offset)
    storage = torch.randn(5 * 256 + offset, device="cuda", dtype=dtype)
    x = storage[offset:].view(5, 256)
    q_buf = torch.full((5, 320), 0x5A, device="cuda", dtype=torch.uint8)
    q = q_buf[:, :256].view(fp8_dtype)
    s = create_per_token_group_quant_fp8_output_scale(
        x_shape=x.shape,
        device=x.device,
        group_size=128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
        scale_packed=False,
    )
    q_out, s_out = sglang_per_token_group_quant_fp8(
        x,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
        scale_packed=False,
        output_q=q,
        output_s=s,
    )
    q_ref, s_ref = ref_fp8_fp32_pow2(x, 128)
    assert q_out is q and s_out is s and s.stride() == (1, 8)
    assert torch.equal(q.contiguous().view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(
        q_buf[:, 256:], torch.full((5, 64), 0x5A, device="cuda", dtype=torch.uint8)
    )
    assert torch.equal(s.contiguous().view(torch.int32), s_ref.view(torch.int32))


def test_fp32_pow2_col_major_tma_rejects_unsupported():
    x_silu = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError):
        sglang_per_token_group_quant_fp8(
            x_silu,
            128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
            scale_packed=False,
            fuse_silu_and_mul=True,
        )

    x_masked = torch.randn(2, 4, 256, device="cuda", dtype=torch.bfloat16)
    masked_m = torch.tensor([2, 3], device="cuda", dtype=torch.int32)
    with pytest.raises(NotImplementedError):
        sglang_per_token_group_quant_fp8(
            x_masked,
            128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
            scale_packed=False,
            masked_m=masked_m,
        )

    for offset in (0, 8):
        storage = torch.randn(4 * 256 + offset, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="Unsupported group_size 256"):
            sglang_per_token_group_quant_fp8(
                storage[offset:].view(4, 256),
                256,
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
                scale_packed=False,
            )


def test_fp32_pow2_col_major_tma_graph_replay():
    x = torch.zeros(33, 256, device="cuda", dtype=torch.bfloat16)
    q = torch.empty_like(x, dtype=fp8_dtype)
    s = create_per_token_group_quant_fp8_output_scale(
        x_shape=x.shape,
        device=x.device,
        group_size=128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
        scale_packed=False,
    )

    def run():
        sglang_per_token_group_quant_fp8(
            x,
            128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
            scale_packed=False,
            output_q=q,
            output_s=s,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for value in (0.0, 1.0, -1.0):
        x.normal_()
        x[0, :128] = value
        graph.replay()
        q_ref, s_ref = ref_fp8_fp32_pow2(x, 128)
        assert s.stride() == (1, 36)
        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s.contiguous().view(torch.int32), s_ref.view(torch.int32))


@pytest.mark.parametrize("offset", [0, 8])
def test_fp32_pow2_col_major_tma_compile(offset):
    def quantize(x):
        return sglang_per_token_group_quant_fp8(
            x,
            128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
            scale_packed=False,
        )

    storage = torch.randn(33 * 256 + offset, device="cuda", dtype=torch.bfloat16)
    x = storage[offset:].view(33, 256)
    compiled = torch.compile(quantize, backend="inductor", fullgraph=True, dynamic=True)
    for value in (0.0, 1.0):
        x.normal_()
        x[0, :128] = value
        q, s = compiled(x)
        q_ref, s_ref = ref_fp8_fp32_pow2(x, 128)
        assert s.dtype == torch.float32 and s.stride() == (1, 36)
        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s.contiguous().view(torch.int32), s_ref.view(torch.int32))


def _decode_packed_exp(s_int32: torch.Tensor, ng: int) -> torch.Tensor:
    """Decode an int32 packed-UE8M0 scale (logical [..., ceil(ng/4)]) to the
    [..., ng] exponent grid, independent of the physical (row/col-major) layout:
    exponent[..., g] = byte (g % 4) of int32[..., g // 4]."""
    g = torch.arange(ng, device=s_int32.device)
    col = s_int32.index_select(-1, g // 4)
    return ((col >> (8 * (g % 4))) & 0xFF).to(torch.uint8)


def _dequant_rel_err(q, scale_inv, x, gs) -> float:
    deq = (q.float().unflatten(-1, (-1, gs)) * scale_inv.unsqueeze(-1)).flatten(-2)
    return ((x.float() - deq).abs() / (x.float().abs() + 1e-6)).mean().item()


def _packed_exp_to_dequant_scale(x_s, ng) -> torch.Tensor:
    """Decode a packed-UE8M0 scale buffer to the fp32 dequant scale 2^(e-127)."""
    exp = _decode_packed_exp(x_s, ng).to(torch.int32)
    return torch.exp2(exp.float() - 127.0)


def _alloc_scale(x_shape, *, column_major, scale_ue8m0):
    s = create_per_token_group_quant_fp8_output_scale(
        x_shape=x_shape,
        device="cuda",
        group_size=G,
        column_major_scales=column_major,
        scale_tma_aligned=column_major,
        scale_ue8m0=scale_ue8m0,
    )
    s.zero_()
    return s


# --------------------------------------------------------------------------- #
# UE8M0 paths: bit-exact vs the torch reference.
# --------------------------------------------------------------------------- #
# hidden 768 (Qwen3-30B-A3B moe_intermediate: 6 groups) exercises the non-4
# aligned col-packed tail; 128 is a single group.
UE8M0_CASES = get_ci_test_range(
    list(
        itertools.product(
            [torch.bfloat16, torch.float16],
            [1, 7, 38, 333],
            [128, 768, 2048, 7168],
        )
    ),
    [
        (torch.bfloat16, 1, 128),
        (torch.bfloat16, 38, 768),
        (torch.bfloat16, 333, 7168),
        (torch.float16, 7, 2048),
    ],
)


@pytest.mark.parametrize("dtype,num_tokens,hidden", UE8M0_CASES)
def test_ue8m0_bitexact(dtype, num_tokens, hidden):
    """Col-major packed UE8M0: fp8 codes and decoded exponent bytes are
    bit-exact with the torch reference (exact pow-2 multiplier). Covers the
    aligned and non-4-aligned (hidden=768) pack-tail layouts."""
    torch.manual_seed(hidden * 10 + num_tokens)
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=dtype)
    q_ref, exp_ref = ref_fp8_ue8m0(x, G)

    x_q = torch.zeros_like(x, dtype=fp8_dtype)
    x_s = _alloc_scale((num_tokens, hidden), column_major=True, scale_ue8m0=True)
    per_token_group_quant(x, x_q, x_s, G, scale_ue8m0=True)
    torch.cuda.synchronize()

    assert torch.equal(x_q.view(torch.int8), q_ref.view(torch.int8)), "codes differ"
    exp = _decode_packed_exp(x_s, hidden // G)
    assert torch.equal(exp, exp_ref), "exponent bytes differ"


@pytest.mark.parametrize(
    "group_size", get_ci_test_range([16, 32, 64, 128], [16, 32, 64])
)
def test_ue8m0_group_sizes(group_size):
    """Group size is a template axis (v2 dispatched a runtime switch). Each size
    maps a group onto a different subwarp lane count; codes/exponents must stay
    bit-exact -- a wrong lane span would fold the wrong elements into absmax."""
    torch.manual_seed(group_size)
    num_tokens, hidden = 9, 4096
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    q_ref, exp_ref = ref_fp8_ue8m0(x, group_size)

    x_q = torch.zeros_like(x, dtype=fp8_dtype)
    x_s = create_per_token_group_quant_fp8_output_scale(
        x_shape=(num_tokens, hidden),
        device="cuda",
        group_size=group_size,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    x_s.zero_()
    per_token_group_quant(x, x_q, x_s, group_size, scale_ue8m0=True)
    torch.cuda.synchronize()

    assert torch.equal(x_q.view(torch.int8), q_ref.view(torch.int8)), "codes differ"
    exp = _decode_packed_exp(x_s, hidden // group_size)
    assert torch.equal(exp, exp_ref), "exponent bytes differ"


# hidden 4096 -> 32 groups (aligned); 768 -> 6 groups (6 % 4 = 2, unaligned:
# the last int32 holds 2 real exponent bytes + 2 zero-padded tail bytes).
@pytest.mark.parametrize("hidden", [4096, 768])
def test_ue8m0_row_packed_bitexact(hidden):
    """Row-major packed UE8M0 (int32 [T, ceil(G/4)] contiguous, the minimax
    layout): bit-exact vs the torch reference. The unaligned hidden exercises
    the row-major pack-tail zeroing (fill_unaligned)."""
    torch.manual_seed(hidden)
    num_tokens = 17
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    q_ref, exp_ref = ref_fp8_ue8m0(x, G)

    x_q = torch.zeros_like(x, dtype=fp8_dtype)
    x_s = torch.zeros(
        num_tokens, (hidden // G + 3) // 4, device="cuda", dtype=torch.int32
    )
    per_token_group_quant(x, x_q, x_s, G, scale_ue8m0=True)
    torch.cuda.synchronize()

    assert torch.equal(x_q.view(torch.int8), q_ref.view(torch.int8)), "codes differ"
    exp = _decode_packed_exp(x_s, hidden // G)
    assert torch.equal(exp, exp_ref), "exponent bytes differ"
    # unaligned tail bytes of the last int32 must be zero-padded, not garbage.
    ng = hidden // G
    if ng % 4:
        last_bytes = x_s[:, -1].contiguous().view(torch.uint8).view(num_tokens, 4)
        assert torch.all(last_bytes[:, ng % 4 :] == 0), "pack-tail bytes not zeroed"


# --------------------------------------------------------------------------- #
# fp32 / int8 scale paths: exact stored scale + dequant round-trip (the codes
# are not bit-reproducible under fast-math division).
# --------------------------------------------------------------------------- #
FP32_SCALE_CASES = get_ci_test_range(
    list(
        itertools.product([torch.bfloat16, torch.float16], [False, True], [4096, 768])
    ),
    [
        (torch.bfloat16, False, 4096),
        (torch.bfloat16, True, 768),
        (torch.float16, False, 768),
        (torch.float16, True, 4096),
    ],
)


@pytest.mark.parametrize("dtype,column_major,hidden", FP32_SCALE_CASES)
def test_fp32_scale(dtype, column_major, hidden):
    """fp32 scale (row-major contiguous / col-major TMA view): the stored scale
    is amax/FMAX (a single multiply, bit-exact) and dequant round-trips within
    fp8 error.

    hidden=768 (6 groups, ng % 4 != 0) is a bug regression: the host check
    used to apply the ue8m0 pack-tail alignment requirement to fp32 scales,
    which have no packing, and rejected this shape outright."""
    torch.manual_seed(int(column_major) + 2 * (dtype == torch.float16))
    num_tokens = 128
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=dtype)
    _, scale_ref = ref_fp8_fp32_scale(x, G)

    x_q = torch.zeros_like(x, dtype=fp8_dtype)
    x_s = _alloc_scale(
        (num_tokens, hidden), column_major=column_major, scale_ue8m0=False
    )
    per_token_group_quant(x, x_q, x_s, G)
    torch.cuda.synchronize()

    torch.testing.assert_close(x_s, scale_ref, rtol=0, atol=0)
    assert _dequant_rel_err(x_q, x_s, x, G) < 0.05


@pytest.mark.parametrize("column_major", [False, True])
def test_int8_scale(column_major):
    """int8 output (row-major / col-major fp32 scale): exact stored scale
    (amax/127) + dequant round-trip. Pins the multiply-by-inverse family (v1
    divided by the scale and differed by a ULP) without depending on v2."""
    torch.manual_seed(2 + int(column_major))
    num_tokens, hidden = 33, 4096
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    _, scale_ref = ref_int8(x, G)

    x_q = torch.zeros(num_tokens, hidden, device="cuda", dtype=torch.int8)
    x_s = _alloc_scale(
        (num_tokens, hidden), column_major=column_major, scale_ue8m0=False
    )
    per_token_group_quant(x, x_q, x_s, G)
    torch.cuda.synchronize()

    torch.testing.assert_close(x_s, scale_ref, rtol=0, atol=0)
    # int8 group-quant is coarser than fp8 (127 vs 448 levels), so its mean
    # relative round-trip error on randn data sits a little above the fp8 0.05.
    assert _dequant_rel_err(x_q, x_s, x, G) < 0.08


def test_group_size_256_roundtrip():
    """Group 256 (32 lanes on H100, 16 on Blackwell) is above v2's old cap of
    128. Pin the derived property: the fp32 scale equals absmax/FMAX and dequant
    round-trips. A mis-mapped wide subwarp would fold the wrong elements into
    the group absmax and move the scale."""
    torch.manual_seed(256)
    num_tokens, hidden, gs = 9, 4096, 256
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    _, scale_ref = ref_fp8_fp32_scale(x, gs)

    x_q = torch.zeros_like(x, dtype=fp8_dtype)
    x_s = torch.zeros(num_tokens, hidden // gs, device="cuda", dtype=torch.float32)
    per_token_group_quant(x, x_q, x_s, gs)
    torch.cuda.synchronize()

    torch.testing.assert_close(x_s, scale_ref, rtol=0, atol=0)
    assert _dequant_rel_err(x_q, x_s, x, gs) < 0.05


# --------------------------------------------------------------------------- #
# Fused silu+mul.
# --------------------------------------------------------------------------- #
def _ref_silu_mul(x, hidden):
    """silu in fp32, round to the input dtype, multiply in the input dtype --
    matching the kernel's fused path exactly."""
    gate, up = x[..., :hidden], x[..., hidden:]
    return torch.nn.functional.silu(gate.float()).to(x.dtype) * up


@pytest.mark.parametrize("group_size,hidden", [(32, 1792), (32, 6144), (128, 1024)])
@pytest.mark.parametrize("swiglu_limit", [None, 10.0])
def test_fp32_silu_post_quant(group_size, hidden, swiglu_limit):
    """The post-quant kernels keep SiLU and the multiply in FP32 until FP8.

    Unlike the generic fused quantizer below, there is no intermediate BF16
    round. Reuse the independent UE8M0 oracle, and compare both layouts only
    on active rows; an empty expert and a partial slab exercise masked counts.
    """
    from sglang.kernels.ops.activation.silu_and_mul_clamp import (
        silu_and_mul_contig_post_quant,
    )
    from sglang.kernels.ops.moe.dsv4 import silu_and_mul_masked_post_quant

    torch.manual_seed(123 + hidden)
    experts, capacity = 3, 32
    x = (
        torch.randn(experts, capacity, hidden * 2, device="cuda", dtype=torch.bfloat16)
        * 5
    )
    x[2, 0].zero_()
    counts = torch.tensor([0, 17, 9], device="cuda", dtype=torch.int32)
    gate, up = x.float().chunk(2, dim=-1)
    if swiglu_limit is not None:
        gate = gate.clamp_max(swiglu_limit)
        up = up.clamp(-swiglu_limit, swiglu_limit)
    activation = gate * torch.sigmoid(gate) * up
    q_ref, exp_ref = ref_fp8_ue8m0(activation, group_size)

    flat = x.flatten(0, 1)
    q = torch.empty(experts * capacity, hidden, device="cuda", dtype=fp8_dtype)
    scale = create_per_token_group_quant_fp8_output_scale(
        x_shape=q.shape,
        device="cuda",
        group_size=group_size,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    silu_and_mul_contig_post_quant(
        flat,
        q,
        scale,
        group_size,
        scale_ue8m0=True,
        transposed=True,
        swiglu_limit=swiglu_limit,
    )
    masked_q = torch.empty_like(q).view(experts, capacity, hidden)
    masked_scale = torch.empty(
        experts,
        hidden // group_size // 4,
        capacity,
        device="cuda",
        dtype=torch.int32,
    )
    silu_and_mul_masked_post_quant(
        x,
        masked_q,
        masked_scale,
        group_size,
        counts,
        scale_ue8m0=True,
        transposed=True,
        swiglu_limit=swiglu_limit,
    )
    exp = _decode_packed_exp(scale, hidden // group_size).view_as(exp_ref)
    masked_exp = _decode_packed_exp(masked_scale.transpose(1, 2), hidden // group_size)
    q = q.view_as(q_ref)
    for expert, count in enumerate(counts.tolist()):
        assert torch.equal(exp[expert, :count], exp_ref[expert, :count])
        assert torch.equal(masked_exp[expert, :count], exp[expert, :count])
        assert torch.equal(
            masked_q[expert, :count].view(torch.uint8),
            q[expert, :count].view(torch.uint8),
        )
        # Fast sigmoid may differ from torch by an FP32 ULP at an FP8
        # rounding boundary; bound the resulting error, not arbitrary bytes.
        torch.testing.assert_close(
            q[expert, :count].float(),
            q_ref[expert, :count].float(),
            rtol=0.125,
            atol=2**-9,
        )
        if count:
            mismatch = (
                (
                    q[expert, :count].view(torch.uint8)
                    != q_ref[expert, :count].view(torch.uint8)
                )
                .float()
                .mean()
            )
            # A rare fast-math boundary flip is allowed, but systematic BF16
            # intermediate rounding (the other fused path) must fail this gate.
            assert mismatch.item() < 1e-4


@pytest.mark.parametrize("counts_kind", ["all_zero", "one_hot", "uneven", "full"])
@pytest.mark.parametrize("transposed", [False, True])
def test_masked_post_quant_writes_exactly_the_real_rows(transposed, counts_kind):
    """The masked kernel's grid is capped at the resident CTAs, so one CTA may walk
    several real rows of masked_m. Every real row must match the contig kernel
    byte for byte, and no padded row may be written."""
    from sglang.kernels.ops.activation.silu_and_mul_clamp import (
        silu_and_mul_contig_post_quant,
    )
    from sglang.kernels.ops.moe.dsv4 import silu_and_mul_masked_post_quant

    group_size, hidden, experts, topk = 128, 2048, 8, 8
    scale_ue8m0 = transposed
    # 4x the resident CTAs at hidden 2048 (256 threads, at most 8 CTAs per SM).
    capacity = 4 * torch.cuda.get_device_properties(0).multi_processor_count
    counts = {
        "all_zero": [0] * experts,
        "one_hot": [0, 0, 0, 0, 0, capacity, 0, 0],
        "uneven": [0, capacity, 1, 0, 0, capacity - 1, 37, 2],
        "full": [capacity] * experts,
    }[counts_kind]
    masked_m = torch.tensor(counts, device="cuda", dtype=torch.int32)
    groups = hidden // group_size
    rows = experts * capacity

    torch.manual_seed(7)
    x = torch.randn(experts, capacity, 2 * hidden, device="cuda").bfloat16() * 5

    sentinel = 0x5A5A5A5A
    q = torch.full((experts, capacity, hidden // 4), sentinel, dtype=torch.int32)
    q = q.cuda().view(fp8_dtype)
    scale_shape = (
        (experts, groups // 4, capacity) if transposed else (experts, capacity, groups)
    )
    scale = torch.full(scale_shape, sentinel, device="cuda", dtype=torch.int32)
    silu_and_mul_masked_post_quant(
        x,
        q,
        scale if transposed else scale.view(torch.float32),
        group_size,
        masked_m,
        scale_ue8m0=scale_ue8m0,
        topk=topk,
        transposed=transposed,
    )

    q_ref = torch.empty(rows, hidden, device="cuda", dtype=fp8_dtype)
    if transposed:
        scale_ref = torch.empty(groups // 4, rows, device="cuda", dtype=torch.int32)
        scale_ref_arg = scale_ref.T
    else:
        scale_ref = torch.empty(rows, groups, device="cuda", dtype=torch.float32)
        scale_ref_arg = scale_ref
    silu_and_mul_contig_post_quant(
        x.flatten(0, 1),
        q_ref,
        scale_ref_arg,
        group_size,
        scale_ue8m0=scale_ue8m0,
        transposed=transposed,
    )
    torch.cuda.synchronize()

    q_bytes = q.view(torch.uint8)
    q_ref_bytes = q_ref.view(torch.uint8).view(experts, capacity, hidden)
    if transposed:
        scale_ref = scale_ref.view(groups // 4, experts, capacity).permute(1, 0, 2)
    else:
        scale_ref = scale_ref.view(torch.int32).view(experts, capacity, groups)
    for expert, count in enumerate(counts):
        assert torch.equal(q_bytes[expert, :count], q_ref_bytes[expert, :count])
        assert (q_bytes[expert, count:] == 0x5A).all()
        if transposed:
            assert torch.equal(scale[expert, :, :count], scale_ref[expert, :, :count])
            assert (scale[expert, :, count:] == sentinel).all()
        else:
            assert torch.equal(scale[expert, :count], scale_ref[expert, :count])
            assert (scale[expert, count:] == sentinel).all()


@pytest.mark.parametrize("hidden", [1536, 4096])
@pytest.mark.parametrize("scale_ue8m0", [False, True])
def test_silu_post_quant_matches_unfused_down_input(scale_ue8m0, hidden):
    """DeepseekV2MLP's fused silu+FP8 down path hands the down GEMM the activation
    that SiluAndMul plus per-token-group quant would, within FP8 rounding; both scale
    layouts the MLP picks (FP32 row-major, UE8M0 column-major) are covered."""
    from sglang.kernels.ops.activation.silu_and_mul_clamp import (
        silu_and_mul_contig_post_quant,
    )

    torch.manual_seed(hidden + int(scale_ue8m0))
    num_tokens, ng = 33, hidden // G
    x = torch.randn(num_tokens, hidden * 2, device="cuda", dtype=torch.bfloat16) * 3
    q = torch.empty(num_tokens, hidden, device="cuda", dtype=fp8_dtype)
    s = create_per_token_group_quant_fp8_output_scale(
        x_shape=q.shape,
        device="cuda",
        group_size=G,
        column_major_scales=scale_ue8m0,
        scale_tma_aligned=scale_ue8m0,
        scale_ue8m0=scale_ue8m0,
    )
    silu_and_mul_contig_post_quant(
        x, q, s, G, scale_ue8m0=scale_ue8m0, transposed=scale_ue8m0
    )
    q_ref, s_ref = per_token_group_quant(
        silu_and_mul(x), scale_ue8m0=scale_ue8m0, column_major_scales=scale_ue8m0
    )

    def dequant(codes, scale):
        if scale_ue8m0:
            scale = _packed_exp_to_dequant_scale(scale, ng)
        return (codes.float().unflatten(-1, (-1, G)) * scale.unsqueeze(-1)).flatten(-2)

    fused, unfused = dequant(q, s), dequant(q_ref, s_ref)
    rel = ((fused - unfused).abs() / (unfused.abs() + 1e-6)).mean().item()
    assert rel < 0.02, rel


@pytest.mark.parametrize("column_major", [True, False])
@pytest.mark.parametrize("scale_ue8m0", [True, False])
def test_fused_silu(scale_ue8m0, column_major):
    """fuse_silu_and_mul quantizes ``silu(x[..., :h]) * x[..., h:]`` (SGLang's
    SiluAndMul: first half is the gated half). Covered across all four scale
    layouts so the fused [gate | up] input layout is pinned everywhere.

    The kernel's silu uses the fast ``__tanhf`` intrinsic on Blackwell, which
    is not bit-reproducible from torch's sigmoid-based silu, so this is a
    property test: dequant the kernel output through its own scale and check it
    round-trips to the torch activation within fp8 error. (The quant math is
    pinned bit-exact by the non-fused ue8m0 tests; a wrong gate/up split or
    offset would move the round-trip well past tolerance.)"""
    torch.manual_seed(int(scale_ue8m0) * 2 + int(column_major))
    num_tokens, hidden = 37, 4096
    x = torch.randn(num_tokens, hidden * 2, device="cuda", dtype=torch.bfloat16)
    act = _ref_silu_mul(x, hidden)

    x_q = torch.zeros(num_tokens, hidden, device="cuda", dtype=fp8_dtype)
    if scale_ue8m0 and not column_major:
        x_s = torch.zeros(
            num_tokens, hidden // G // 4, device="cuda", dtype=torch.int32
        )
    else:
        x_s = _alloc_scale(
            (num_tokens, hidden), column_major=column_major, scale_ue8m0=scale_ue8m0
        )
    per_token_group_quant(
        x, x_q, x_s, G, scale_ue8m0=scale_ue8m0, fuse_silu_and_mul=True
    )
    torch.cuda.synchronize()

    deq_scale = _packed_exp_to_dequant_scale(x_s, hidden // G) if scale_ue8m0 else x_s
    assert _dequant_rel_err(x_q, deq_scale, act, G) < 0.05


def _check_dense_silu(x, scale_ue8m0, column_major):
    original = x.view(torch.int16).clone()
    kwargs = dict(scale_ue8m0=scale_ue8m0, column_major_scales=column_major)
    expected_q, expected_s = per_token_group_quant(silu_and_mul(x), **kwargs)
    q, s = per_token_group_quant(
        x, fuse_silu_and_mul=True, silu_and_mul_mode="dense", **kwargs
    )
    assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(s.view(torch.int32), expected_s.view(torch.int32))
    assert torch.equal(x.view(torch.int16), original)


@pytest.mark.parametrize(
    "dtype,scale_ue8m0,column_major",
    get_ci_test_range(
        list(
            itertools.product(
                [torch.bfloat16, torch.float16], [False, True], [False, True]
            )
        ),
        [
            (torch.bfloat16, True, True),
            (torch.float16, True, True),
            (torch.bfloat16, False, False),
        ],
    ),
)
@pytest.mark.parametrize(
    "shape",
    get_ci_test_range(
        [(1, 768), (3, 4096), (32, 12288), (32, 14336), (128, 28672)],
        [(1, 768), (32, 14336)],
    ),
)
def test_dense_silu_bitexact(dtype, shape, scale_ue8m0, column_major):
    """Dense fusion preserves the separately stored activation's rounding.

    The legacy fused mode rounds SiLU before multiplication and fails this
    comparison. Use the real CUDA activation as the compiler-math reference.
    """
    torch.manual_seed(42)
    m, h = shape
    x = torch.randn(m, 2 * h, device="cuda", dtype=dtype) * 3
    x[0, :8] = torch.tensor(
        [0.0, -0.0, 1e-6, -1e-6, 100, -100, float("inf"), float("nan")],
        device="cuda",
        dtype=dtype,
    )
    _check_dense_silu(x, scale_ue8m0, column_major)


@pytest.mark.skipif(
    not should_run_full_tests(),
    reason="Set SGLANG_JIT_KERNEL_RUN_FULL_TESTS=1 for the sweep",
)
def test_dense_silu_extended():
    """Opt-in amplitude/layout sweep and all 65,536 BF16/FP16 gate encodings."""
    torch.manual_seed(20261017)
    layouts = list(itertools.product((False, True), repeat=2))
    for dtype in (torch.bfloat16, torch.float16):
        for (m, k), amplitude in itertools.product(
            ((1, 768), (3, 4096), (32, 12288), (32, 14336), (128, 28672)),
            (0, 0.001, 1, 10, 100),
        ):
            x = (torch.randn(m, 2 * k, device="cuda") * amplitude).to(dtype)
            for ue8m0, column in layouts:
                _check_dense_silu(x, ue8m0, column)
        # Signed zeros, subnormals, finite extremes, infinities and NaNs.
        gate = (
            torch.arange(65536, device="cuda", dtype=torch.int32)
            .to(torch.int16)
            .view(dtype)
            .reshape(64, 1024)
        )
        for up_value in (0, 0.25, 1, 1.125, -2.25):
            x = torch.cat((gate, torch.full_like(gate, up_value)), dim=1)
            for ue8m0, column in layouts:
                _check_dense_silu(x, ue8m0, column)


def test_dense_silu_graph_replay():
    """Replays must use new input values and retain the allocated output buffers."""
    x = torch.randn(3, 1536, device="cuda", dtype=torch.bfloat16)
    kwargs = dict(scale_ue8m0=True, column_major_scales=True)
    q, s = per_token_group_quant(
        x, fuse_silu_and_mul=True, silu_and_mul_mode="dense", **kwargs
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        per_token_group_quant(
            x, q, s, fuse_silu_and_mul=True, silu_and_mul_mode="dense", **kwargs
        )
    for amplitude in (0, 0.001, 10):
        x.normal_().mul_(amplitude)
        graph.replay()
        expected_q, expected_s = per_token_group_quant(silu_and_mul(x), **kwargs)
        assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
        assert torch.equal(s, expected_s)


@pytest.mark.parametrize("scale_ue8m0,hidden", [(False, 1408), (True, 1536)])
def test_dense_silu_masked_bitexact(scale_ue8m0, hidden):
    """Masked dense fusion quantizes each expert's first masked_m[e] rows exactly
    as the flat dense mode does; an empty, a one-row, a partial and a full expert
    exercise the masked counts."""
    torch.manual_seed(7)
    tokens_pad = 384
    counts = [0, 1, 200, tokens_pad]
    x = torch.randn(len(counts), tokens_pad, 2 * hidden, device="cuda") * 3
    x = x.to(torch.bfloat16)
    kwargs = dict(
        fuse_silu_and_mul=True,
        silu_and_mul_mode="dense",
        column_major_scales=True,
        scale_ue8m0=scale_ue8m0,
    )
    masked_m = torch.tensor(counts, device="cuda", dtype=torch.int32)
    q, s = per_token_group_quant(x, masked_m=masked_m, expected_m=64, **kwargs)
    for expert, count in enumerate(counts):
        if count == 0:
            continue
        expected_q, expected_s = per_token_group_quant(
            x[expert, :count].contiguous(), **kwargs
        )
        assert torch.equal(
            q[expert, :count].view(torch.uint8), expected_q.view(torch.uint8)
        )
        assert torch.equal(s[expert, :count], expected_s)


# --------------------------------------------------------------------------- #
# Masked EP-MoE schedule.
# --------------------------------------------------------------------------- #
MASKED_CASES = get_ci_test_range(
    list(itertools.product([2, 5], [2048, 4096], [128, 384])),
    [(2, 2048, 128), (5, 4096, 384)],
)
MASKED_TEST_CASES = get_ci_test_range(
    list(itertools.product(MASKED_CASES, [None, 4], [torch.int32, torch.int64])),
    [
        ((2, 2048, 128), None, torch.int32),
        ((2, 2048, 128), 4, torch.int64),
        ((5, 4096, 384), None, torch.int32),
        ((5, 4096, 384), 4, torch.int64),
    ],
)


@pytest.mark.parametrize("shape,expected_m,masked_m_dtype", MASKED_TEST_CASES)
def test_masked(shape, expected_m, masked_m_dtype):
    """Masked EP-MoE schedule (col-packed ue8m0, plain quant -- no silu, so the
    quant is bit-reproducible): rows < masked_m[e] are bit-exact vs the torch
    reference; rows >= masked_m[e] stay zero (untouched). Fusion numerics are
    covered by test_fused_silu; here the schedule is what's under test.

    masked_m is accepted as int32 or int64 (the latter read as its low word),
    so both dtypes are exercised.

    expected_m=4 shrinks the grid's token axis far below masked_m, so the
    grid-stride token loop must still cover every valid token -- guards the
    host-hint-only contract (a wrong hint can never drop tokens)."""
    num_experts, hidden, tokens_pad = shape
    torch.manual_seed(num_experts * 1000 + hidden + tokens_pad)
    x = torch.randn(
        num_experts, tokens_pad, hidden, device="cuda", dtype=torch.bfloat16
    )
    masked_m = torch.randint(
        0, tokens_pad + 1, (num_experts,), device="cuda", dtype=masked_m_dtype
    )
    out_shape = (num_experts, tokens_pad, hidden)

    x_q = torch.zeros(out_shape, device="cuda", dtype=fp8_dtype)
    x_s = _alloc_scale(out_shape, column_major=True, scale_ue8m0=True)
    per_token_group_quant(
        x, x_q, x_s, G, scale_ue8m0=True, masked_m=masked_m, expected_m=expected_m
    )
    torch.cuda.synchronize()

    q_ref, exp_ref = ref_fp8_ue8m0(x, G)
    exp = _decode_packed_exp(x_s, hidden // G)
    for e in range(num_experts):
        m = int(masked_m[e])
        assert torch.equal(
            x_q[e, :m].view(torch.int8), q_ref[e, :m].view(torch.int8)
        ), "written codes differ"
        assert torch.equal(exp[e, :m], exp_ref[e, :m]), "written exponents differ"
        assert torch.all(x_q[e, m:].view(torch.int8) == 0), "padding codes touched"


def _as_int32(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int32) if t.dtype == torch.int32 else t


# (out_dtype, column_major_scales, scale_ue8m0); ue8m0 implies fp8 output.
AUTO_ALLOC_CASES = [
    (torch.float8_e4m3fn, True, True),
    (torch.float8_e4m3fn, False, True),
    (torch.float8_e4m3fn, True, False),
    (torch.float8_e4m3fn, False, False),
    (torch.int8, True, False),
    (torch.int8, False, False),
]


def test_masked_fused():
    """The production EP-MoE path: masked schedule + fuse_silu_and_mul +
    col-packed ue8m0. silu is not bit-reproducible, so check the written rows
    round-trip to the torch activation and padding rows stay zero."""
    torch.manual_seed(7)
    num_experts, tokens_pad, hidden = 3, 256, 2048
    x = torch.randn(
        num_experts, tokens_pad, hidden * 2, device="cuda", dtype=torch.bfloat16
    )
    masked_m = torch.randint(
        0, tokens_pad + 1, (num_experts,), device="cuda", dtype=torch.int32
    )
    out_shape = (num_experts, tokens_pad, hidden)

    x_q = torch.zeros(out_shape, device="cuda", dtype=fp8_dtype)
    x_s = _alloc_scale(out_shape, column_major=True, scale_ue8m0=True)
    per_token_group_quant(
        x, x_q, x_s, G, scale_ue8m0=True, fuse_silu_and_mul=True, masked_m=masked_m
    )
    torch.cuda.synchronize()

    act = _ref_silu_mul(x, hidden)
    deq_scale = _packed_exp_to_dequant_scale(x_s, hidden // G)
    for e in range(num_experts):
        m = int(masked_m[e])
        if m > 0:
            assert _dequant_rel_err(x_q[e, :m], deq_scale[e, :m], act[e, :m], G) < 0.05
        assert torch.all(x_q[e, m:].view(torch.int8) == 0), "padding touched"


@pytest.mark.parametrize("column_major", [False, True])
def test_sorted_rows(column_major):
    """Sorted MoE layout (TMA down input): rows the MoE GEMM never reads are
    skipped, every other row is bit-identical to the flat kernel. hidden=512 is
    one warp per row (4 groups), so each padding row is skipped as a whole."""
    torch.manual_seed(11)
    num_valid, block_m, num_blocks, hidden = 300, 16, 40, 512
    rows = num_blocks * block_m + 7
    num_post = (num_blocks - 3) * block_m
    sorted_ids = torch.randint(0, num_valid, (rows,), dtype=torch.int32, device="cuda")
    sorted_ids[torch.rand(rows, device="cuda") < 0.3] = num_valid
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)

    ref_q = torch.zeros(rows, hidden, device="cuda", dtype=fp8_dtype)
    ref_s = _alloc_scale((rows, hidden), column_major=column_major, scale_ue8m0=False)
    per_token_group_quant(x, ref_q, ref_s, G)
    x_q = torch.full_like(ref_q.view(torch.uint8), 0x7F).view(fp8_dtype)
    x_s = _alloc_scale((rows, hidden), column_major=column_major, scale_ue8m0=False)
    x_s.fill_(float("nan"))
    per_token_group_quant(
        x,
        x_q,
        x_s,
        G,
        sorted_token_ids=sorted_ids,
        num_tokens_post_padded=torch.tensor(
            [num_post], dtype=torch.int32, device="cuda"
        ),
        num_valid_tokens=num_valid,
    )

    row = torch.arange(rows, device="cuda")
    kept = (row < num_post) & (sorted_ids < num_valid)
    assert torch.equal(x_q.view(torch.uint8)[kept], ref_q.view(torch.uint8)[kept])
    assert torch.equal(x_s[kept], ref_s[kept])
    assert (x_q.view(torch.uint8)[~kept] == 0x7F).all(), "padding row written"
    assert torch.isnan(x_s[~kept]).all(), "padding scale written"


NON_FINITE_CASES = get_ci_test_range(
    list(
        itertools.product(
            [float("nan"), float("inf"), -float("inf")],
            [False, True],
            [False, True],
        )
    ),
    [
        (float("nan"), False, False),
        (float("nan"), True, True),
        (float("inf"), False, True),
        (float("inf"), True, False),
        (-float("inf"), False, False),
        (-float("inf"), True, True),
    ],
)


@pytest.mark.parametrize("column_major", [False, True])
def test_fp16_packed_ue8m0_small_groups(column_major):
    """Zero / tiny FP16 groups need a multiplier beyond the FP16 range (up to
    2^42); scaling in FP16 turned them into +-448 codes."""
    x = torch.zeros(4, 512, device="cuda", dtype=torch.float16)
    x[1] = torch.finfo(torch.float16).tiny
    x[2] = torch.finfo(torch.float16).smallest_normal / 4  # subnormal
    x[3].normal_()
    x[3, :G] = 0.0
    q, s = per_token_group_quant(
        x, group_size=G, scale_ue8m0=True, column_major_scales=column_major
    )
    q_ref, exp_ref = ref_fp8_ue8m0(x, G)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(_decode_packed_exp(s, 512 // G), exp_ref)


@pytest.mark.parametrize("poison,scale_ue8m0,masked", NON_FINITE_CASES)
def test_fp16_non_finite_inputs_are_sanitized(poison, scale_ue8m0, masked):
    """FP16 scaling can overflow for finite inputs; retain its sanitization."""
    torch.manual_seed(0)
    if masked:
        x = torch.randn(4, 32, 512, device="cuda", dtype=torch.float16)
        x[1, 3, 100] = poison
        x[2, 0, 300] = poison
        masked_m = torch.tensor([32, 16, 4, 0], device="cuda", dtype=torch.int32)
    else:
        x = torch.randn(16, 512, device="cuda", dtype=torch.float16)
        x[3, 100] = poison
        x[7, 500] = poison
        masked_m = None

    x_q, x_s = per_token_group_quant(
        x,
        group_size=G,
        scale_ue8m0=scale_ue8m0,
        masked_m=masked_m,
        column_major_scales=scale_ue8m0,
    )
    torch.cuda.synchronize()
    if masked:
        rows = [x_q[e, :m] for e, m in enumerate(masked_m.tolist()) if m > 0]
        written = torch.cat([r.reshape(-1, x_q.shape[-1]) for r in rows])
    else:
        written = x_q
    assert not torch.isnan(written.float()).any(), "quant emitted fp8 NaN codes"


@pytest.mark.parametrize("fused", [False, True], ids=["plain", "fused"])
@pytest.mark.parametrize("scale_ue8m0", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_bf16_nan_inputs_are_preserved(fused, scale_ue8m0, masked):
    torch.manual_seed(0)
    hidden = 384
    shape = (4, 32, hidden) if masked else (17, hidden)
    input_shape = (*shape[:-1], hidden * (2 if fused else 1))
    x = torch.randn(input_shape, device="cuda", dtype=torch.bfloat16)
    if masked:
        x[0, 0, :G] = float("nan")
        x[1, 3, 100:102] = float("nan")
        x[1, 3, 103] = 0.0
        x[2, 2, -1] = float("nan")
        if fused:
            x[1, 2, hidden + G + 17] = float("nan")
        masked_m = torch.tensor([31, 17, 3, 0], device="cuda", dtype=torch.int32)
        for e, m in enumerate(masked_m.tolist()):
            x[e, m:] = float("nan")
    else:
        x[0, :G] = float("nan")
        x[3, 100:102] = float("nan")
        x[3, 103] = 0.0
        x[7, -1] = float("nan")
        if fused:
            x[5, hidden + G + 17] = float("nan")
        masked_m = None

    x_q = torch.zeros(shape, device="cuda", dtype=fp8_dtype)
    x_s = _alloc_scale(shape, column_major=True, scale_ue8m0=scale_ue8m0)
    per_token_group_quant(
        x,
        x_q,
        x_s,
        G,
        scale_ue8m0=scale_ue8m0,
        masked_m=masked_m,
        fuse_silu_and_mul=fused,
    )
    quant_input = _ref_silu_mul(x, hidden) if fused else x
    expected_nan = torch.isnan(quant_input)
    if masked:
        for e, m in enumerate(masked_m.tolist()):
            expected_nan[e, m:] = False
            assert torch.all(x_q[e, m:].view(torch.int8) == 0), "padding codes touched"
            assert torch.all(x_s[e, m:] == 0), "padding scales touched"
    assert torch.equal(torch.isnan(x_q.float()), expected_nan), "NaN positions changed"


@pytest.mark.parametrize(
    "capture_nan", [False, True], ids=["finite-capture", "dirty-capture"]
)
@pytest.mark.parametrize("scale_ue8m0", [False, True])
def test_bf16_nan_inputs_are_preserved_on_graph_replay(scale_ue8m0, capture_nan):
    x = torch.ones((17, 384), device="cuda", dtype=torch.bfloat16)
    x_q = torch.empty_like(x, dtype=fp8_dtype)
    x_s = _alloc_scale(x.shape, column_major=True, scale_ue8m0=scale_ue8m0)

    def quantize():
        per_token_group_quant(x, x_q, x_s, G, scale_ue8m0=scale_ue8m0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        quantize()
    torch.cuda.current_stream().wait_stream(stream)
    finite_codes = x_q.view(torch.int8).clone()
    finite_scales = x_s.clone()
    if capture_nan:
        x[3, 100] = float("nan")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        quantize()
    graph.replay()
    assert torch.equal(torch.isnan(x_q.float()), torch.isnan(x))

    x[3, 100] = float("nan")
    graph.replay()
    assert torch.equal(torch.isnan(x_q.float()), torch.isnan(x))

    x.fill_(1.0)
    graph.replay()
    assert torch.equal(x_q.view(torch.int8), finite_codes), (
        "finite codes changed after replay"
    )
    assert torch.equal(x_s, finite_scales), "finite scales changed after replay"


def test_mn_major_tma_aligned_transform_keeps_ownership():
    """The masked fused quant emits scales already MN-major/TMA-aligned, which
    makes deep_gemm's get_mn_major_tma_aligned_tensor hit its no-op fast path.
    In sgl-deep-gemm <= 0.1.4.post1 that path returns a non-owning
    ``torch::from_blob`` alias across TVM-FFI; the production caller rebinds
    the result over its only reference, so an alias frees the scale storage
    before the down GEMM reads it (NaN logits / host-pointer crash under CUDA
    graph capture). The wrapper must hand back the input tensor itself."""
    from sglang.srt.layers import deep_gemm_wrapper

    if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        pytest.skip("deep_gemm unavailable")

    E, N, num_groups = 18, 128, 20  # N 4-aligned -> already-TMA-aligned layout
    s = torch.empty((E, num_groups, N), device="cuda", dtype=torch.float32)
    s = s.transpose(-1, -2)
    s.copy_(torch.rand(E, N, num_groups, device="cuda") + 1.0)
    expected = s.clone()

    out = deep_gemm_wrapper.get_mn_major_tma_aligned_tensor(s)
    assert out is s, "already-aligned input must be returned as-is (owning)"

    # The production pattern: rebind + allocator churn between quant and GEMM.
    del s
    reuse = torch.full((E, num_groups, N), float("nan"), device="cuda")
    torch.cuda.synchronize()
    assert not torch.isnan(out).any(), "scale storage was freed and reused"
    torch.testing.assert_close(out, expected)
    del reuse

    # Row-major input still takes the real transform into an owning buffer.
    row_major = expected.contiguous()
    out2 = deep_gemm_wrapper.get_mn_major_tma_aligned_tensor(row_major)
    assert out2.data_ptr() != row_major.data_ptr()
    assert out2.stride(-2) == 1
    torch.testing.assert_close(out2, row_major)


@pytest.mark.parametrize("out_dtype,column_major_scales,scale_ue8m0", AUTO_ALLOC_CASES)
def test_auto_allocation(out_dtype, column_major_scales, scale_ue8m0):
    """Omitting output_q/output_s allocates them per out_dtype / major mode /
    scale format and returns (q, s). The auto-allocated run must be bit-
    identical to quantizing into caller-supplied buffers of the same layout --
    guards that _allocate_outputs picks the layout the kernel decodes."""
    torch.manual_seed(int(column_major_scales) * 2 + int(scale_ue8m0))
    num_tokens, hidden = 38, 2048  # 16 groups, %4 == 0 for row-packed ue8m0
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)

    q_buf = torch.zeros(num_tokens, hidden, device="cuda", dtype=out_dtype)
    if scale_ue8m0 and not column_major_scales:
        s_buf = torch.zeros(
            num_tokens, hidden // G // 4, device="cuda", dtype=torch.int32
        )
    else:
        s_buf = _alloc_scale(
            (num_tokens, hidden),
            column_major=column_major_scales,
            scale_ue8m0=scale_ue8m0,
        )
    per_token_group_quant(x, q_buf, s_buf, G, scale_ue8m0=scale_ue8m0)

    q_auto, s_auto = per_token_group_quant(
        x,
        group_size=G,
        scale_ue8m0=scale_ue8m0,
        column_major_scales=column_major_scales,
        out_dtype=out_dtype,
    )
    torch.cuda.synchronize()

    assert q_auto.dtype == out_dtype and q_auto.shape == x.shape
    assert s_auto.dtype == s_buf.dtype and s_auto.shape == s_buf.shape
    assert torch.equal(q_auto.view(torch.int8), q_buf.view(torch.int8)), "codes differ"
    assert torch.equal(_as_int32(s_auto), _as_int32(s_buf)), "scales differ"


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] >= 10,
    reason="SM100+ uses the tanh-form SiLU (as the AOT op), which flushes this group to 0",
)
def test_fused_silu_tiny_group():
    """A group whose SiLU values are all tiny (gate=-20) keeps nonzero codes."""
    x = torch.empty(1, 2 * G, device="cuda", dtype=torch.bfloat16)
    x[:, :G] = -20.0
    x[:, G:] = 32.0
    x_q, x_s = per_token_group_quant(x, group_size=G, fuse_silu_and_mul=True)
    torch.cuda.synchronize()
    ref = (torch.nn.functional.silu(x[:, :G].float()) * x[:, G:].float()).flatten()
    assert bool((x_q.view(torch.uint8) != 0).all()), "tiny SiLU group flushed to zero"
    deq = x_q.float().flatten() * x_s.float().flatten()[0]
    torch.testing.assert_close(deq, ref, rtol=0.13, atol=0.0)


@pytest.mark.parametrize("scale_ue8m0", [False, True])
@pytest.mark.parametrize("num_tokens,half_n_mult", [(1, 2), (17, 5)])
def test_deepgemm_contig_fused_silu_quant_parity(scale_ue8m0, num_tokens, half_n_mult):
    group_size = 128
    torch.manual_seed(group_size + num_tokens)
    half_n = group_size * half_n_mult
    n = 2 * half_n
    x = torch.randn(num_tokens, n, device="cuda", dtype=torch.bfloat16)
    q_fused, s_fused = per_token_group_quant(
        x,
        group_size=group_size,
        scale_ue8m0=scale_ue8m0,
        fuse_silu_and_mul=True,
        column_major_scales=scale_ue8m0,
        silu_and_mul_mode="dense",
    )
    act = torch.empty(num_tokens, half_n, device="cuda", dtype=torch.bfloat16)
    moe_deep_gemm._legacy_silu_and_mul(x, act)
    q_ref, s_ref = sglang_per_token_group_quant_fp8(
        act,
        group_size,
        column_major_scales=scale_ue8m0,
        scale_tma_aligned=scale_ue8m0,
        scale_ue8m0=scale_ue8m0,
    )
    torch.cuda.synchronize()
    assert q_fused.shape == q_ref.shape and q_fused.dtype == q_ref.dtype
    assert q_fused.stride() == q_ref.stride()
    assert s_fused.shape == s_ref.shape and s_fused.dtype == s_ref.dtype
    assert s_fused.stride() == s_ref.stride()
    assert torch.equal(q_fused.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_fused.view(torch.int32), s_ref.view(torch.int32))


def test_deepgemm_runner_core_contiguous_fused_dispatch(monkeypatch):
    dtype = torch.bfloat16
    captured = {}
    current = {"n": 1024, "scale": 1.0}

    def fake_gemm(a, b, out, m_indices, recipe_a=None, recipe_b=None):
        if out.shape == (1, current["n"]):
            torch.manual_seed(0)
            out.copy_(torch.randn_like(out) * current["scale"])
        else:
            captured["q"], captured["s"] = a[0], a[1]

    monkeypatch.setattr(deep_gemm_wrapper, "grouped_gemm_nt_f8f8bf16_contig", fake_gemm)
    monkeypatch.setattr(deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False)
    monkeypatch.setattr(deep_gemm_wrapper, "DEEPGEMM_NEED_TMA_ALIGNED_SCALES", False)
    monkeypatch.setattr(
        moe_deep_gemm, "use_symmetric_memory", lambda *a, **kw: nullcontext()
    )
    monkeypatch.setattr(moe_deep_gemm, "is_allocation_symmetric", lambda: False)
    monkeypatch.setattr(
        moe_deep_gemm, "get_parallel", lambda: SimpleNamespace(tp_group=None)
    )
    calls = {"legacy": 0, "clamp": 0}
    legacy = moe_deep_gemm._legacy_silu_and_mul
    clamp = moe_deep_gemm.silu_and_mul_clamp

    def spy_legacy(a, b):
        calls["legacy"] += 1
        legacy(a, b)

    def spy_clamp(a, b, limit):
        calls["clamp"] += 1
        clamp(a, b, limit)

    monkeypatch.setattr(moe_deep_gemm, "_legacy_silu_and_mul", spy_legacy)
    monkeypatch.setattr(moe_deep_gemm, "silu_and_mul_clamp", spy_clamp)

    def run(limit, w2_block_shape, n=1024, ue8m0=False, input_scale=1.0):
        current["n"] = n
        current["scale"] = input_scale
        half_n = n // 2
        monkeypatch.setattr(deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", ue8m0)
        quant = SimpleNamespace(
            w13_weight=torch.empty(1, n, device="cuda", dtype=torch.float8_e4m3fn),
            w13_scale=None,
            w2_weight=None,
            w2_scale=None,
            block_shape=[1, 128],
            use_mxfp8=False,
            w2_block_shape=w2_block_shape,
            scale_recipes=lambda **kw: ((1, 128), (1, 128)),
        )
        runner = moe_deep_gemm.DeepGemmRunnerCore.__new__(
            moe_deep_gemm.DeepGemmRunnerCore
        )
        runner.config = SimpleNamespace(
            is_gated=True,
            no_combine=True,
            activation="silu",
            silu_mul_keep_fp32=False,
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
        )
        runner.use_swizzle = False
        runner.swiglu_limit = limit
        runner_input = SimpleNamespace(
            hidden_states=torch.zeros(
                1, half_n, device="cuda", dtype=torch.float8_e4m3fn
            ),
            hidden_states_scale=torch.zeros(1, half_n // 128, device="cuda"),
            activation_scale_block_size=128,
            m_indices=None,
        )
        state = {
            "all_tokens": 1,
            "hidden_states_device": torch.device("cuda"),
            "hidden_states_shape": (1, half_n),
            "deepep_v2_expanded": False,
        }
        return runner._run_contiguous_gemm(runner_input, quant, state)

    calls.update(legacy=0, clamp=0)
    run(None, None)
    assert calls == {"legacy": 0, "clamp": 0}
    gate = torch.empty(1, 1024, device="cuda", dtype=dtype)
    torch.manual_seed(0)
    gate.copy_(torch.randn_like(gate))
    act = torch.empty(1, 512, device="cuda", dtype=dtype)
    legacy(gate, act)
    q_ref, s_ref = sglang_per_token_group_quant_fp8(act, 128)
    torch.cuda.synchronize()
    assert torch.equal(captured["q"].view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(captured["s"].view(torch.int32), s_ref.view(torch.int32))

    # SwiGLU clamp, group_size=32, and Hopper 128-wide whole-row shards stay unfused.
    run(7.0, None)
    assert calls == {"legacy": 0, "clamp": 1}
    run(None, [1, 32])
    assert calls == {"legacy": 1, "clamp": 1}
    run(None, None, n=256, ue8m0=False, input_scale=1e-6)
    assert calls == {"legacy": 2, "clamp": 1}
    # Tiny Hopper 128-wide row preserves whole-row amax / 448 (no 1e-10 floor).
    assert float(captured["s"].item()) < 1e-10 / 448.0
    # Blackwell (UE8M0) 128-wide shard still uses the fused group kernel.
    run(None, None, n=256, ue8m0=True)
    assert calls == {"legacy": 2, "clamp": 1}
    # UE8M0 with group_size=32 must still fall back to _legacy_silu_and_mul.
    run(None, [1, 32], ue8m0=True)
    assert calls == {"legacy": 3, "clamp": 1}


@pytest.mark.parametrize(
    ("rows", "hidden"),
    [
        (1, 256),
        (8, 256),
        (257, 256),
        (2049, 256),
        (2049, 128),
        (1025, 240),
        (17, 8200),
    ],
)
def test_silu_and_mul_clamp_multi_row_parity(rows, hidden):
    """Single-row, SM-ramped/packed multi-row, and wide-row launches match FP32 ref."""
    from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp

    torch.manual_seed(rows + hidden)
    x = (
        torch.randn(rows, 2 * hidden, device="cuda", dtype=torch.bfloat16) * 8.0
    ).contiguous()
    out = torch.empty((rows, hidden), device="cuda", dtype=torch.bfloat16)
    silu_and_mul_clamp(x, out, 10.0)
    gate, up = x.chunk(2, dim=-1)
    ref = (
        torch.nn.functional.silu(gate.clamp(max=10.0).float())
        * up.clamp(-10.0, 10.0).float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=0.125)


@pytest.mark.parametrize("rows", [8, 2048])
def test_silu_and_mul_clamp_cuda_graph(rows):
    """CUDA graph capture and replay match FP32 ref on single-row and packed paths."""
    from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp

    hidden = 256
    x = torch.randn(rows, 2 * hidden, device="cuda", dtype=torch.bfloat16).contiguous()
    out = torch.empty((rows, hidden), device="cuda", dtype=torch.bfloat16)
    silu_and_mul_clamp(x, out, 10.0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        silu_and_mul_clamp(x, out, 10.0)
    torch.manual_seed(rows)
    x.copy_(torch.randn_like(x) * 8.0)
    g.replay()
    torch.cuda.synchronize()
    gate, up = x.chunk(2, dim=-1)
    ref = (
        torch.nn.functional.silu(gate.clamp(max=10.0).float())
        * up.clamp(-10.0, 10.0).float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=0.125)


def test_silu_and_mul_clamp_zero_rows():
    """Zero-row inputs still validate out_dim and succeed for valid widths."""
    from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp

    x = torch.empty((0, 512), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
    silu_and_mul_clamp(x, out, 10.0)
    torch.cuda.synchronize()
    assert out.shape == (0, 256)

    with pytest.raises(RuntimeError, match="divisible by vector size"):
        silu_and_mul_clamp(
            torch.empty((0, 30), device="cuda", dtype=torch.bfloat16),
            torch.empty((0, 15), device="cuda", dtype=torch.bfloat16),
            10.0,
        )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
