import math
import sys

import pytest
import torch
import torch.nn.functional as F
from flashinfer.rope import apply_rope_with_cos_sin_cache_inplace

from sglang.kernels.jit.utils.arch import resolve_compile_arch
from sglang.kernels.kda_kernels.layernorm_modulate_triton import (
    fused_layernorm_modulate_raw,
)
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.diffusion import residual_gate_add
from sglang.kernels.ops.diffusion.norm.native_bf16_rmsnorm_triton import rmsnorm_scale
from sglang.kernels.ops.diffusion.norm.zimage_qk_rmsnorm_triton import (
    zimage_qk_rmsnorm_native,
)
from sglang.kernels.ops.gemm.convrot_fp8 import (
    LAYERNORM_SCALE_ROW_WIDTH,
    PROLOGUE_SILU_MUL,
    PROLOGUE_SILU_MUL_FAST,
    RMSNORM_SCALE_ROW_WIDTH,
    SUPPORTED_CAPABILITIES,
    convrot_fp8_fused_linear,
    convrot_fp8_fused_linear_gated,
    convrot_fp8_fused_linear_gated_residual,
    convrot_fp8_fused_linear_residual,
    convrot_fp8_gated_prologue_supported,
    convrot_fp8_gemm_cutlass,
    convrot_fp8_gemm_cutlass_residual,
    convrot_fp8_gemm_folds_residual,
    convrot_fp8_layernorm_scale_prologue_supported,
    convrot_fp8_linear_prequant,
    convrot_fp8_rmsnorm_scale_prologue_supported,
    convrot_fp8_rotate_quantize_activation,
    convrot_fp8_rotate_quantize_gated,
    convrot_fp8_rotate_quantize_layernorm_scale,
    convrot_fp8_rotate_quantize_rmsnorm_scale,
    convrot_fp8_zimage_qk_folds,
    convrot_fp8_zimage_qk_norm_rope_prequant,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.convrot_fp8 import (
    convrot_fp8_gated_rotate_kernel_id,
    convrot_fp8_layernorm_scale_probe,
    convrot_fp8_layernorm_scale_rotate_kernel_id,
    convrot_fp8_rmsnorm_scale_probe,
    convrot_fp8_rmsnorm_scale_rotate_kernel_id,
)

# est_time is the cold wall time, the one-time JIT builds included. b300 is the
# one per-PR lane whose compile target carries the CC 10.3-only kernels (rotate
# prologues, residual epilogue, Z-Image q / k fold); their cases skip elsewhere.
register_cuda_ci(est_time=205, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_cuda_ci(
    est_time=345, stage="base-b-diffusion-unit", runner_config="1-gpu-b300"
)
register_cuda_ci(est_time=345, stage="nightly", runner_config="4-gpu-gb300")


def _device_supported() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() in SUPPORTED_CAPABILITIES
    )


def _compiled_for_cc103() -> bool:
    """The CC 10.3 kernels exist only in a module built for sm_103a; a family
    build (SGLANG_JIT_CUDA_ARCH_POLICY=family) on a CC 10.3 GPU has none."""
    arch = resolve_compile_arch(None, "convrot_fp8")
    return (arch.major, arch.minor) == (10, 3)


pytestmark = pytest.mark.skipif(
    not _device_supported(),
    reason="convrot_fp8 kernels carry no code for this GPU (SUPPORTED_CAPABILITIES)",
)

GROUP_SIZE = 256
E4M3 = torch.float8_e4m3fn
PRODUCTION_KN = [(3072, 3072), (3072, 12288), (12288, 3072)]


def _channel_shift(z, gen):
    K = z.shape[-1]
    scale = (1 + 0.3 * torch.randn(K, device="cuda", generator=gen)).abs()
    shift = 0.5 + 0.3 * torch.randn(K, device="cuda", generator=gen)
    return (z * scale + shift).to(z.dtype)


def _spikes(z, gen):
    # One channel per row at 100x the Gaussian scale: the row absmax is that spike
    # and every other element sits far down the e4m3 range.
    z = z.clone()
    cols = torch.randint(0, z.shape[-1], (z.shape[0],), device="cuda", generator=gen)
    z[torch.arange(z.shape[0], device="cuda"), cols] = 100.0
    return z


# Activation statistics a data-free rotation must be indifferent to: GELU outputs
# and shifted rows are what the DiT feeds the down-projections.
INPUT_FAMILIES = {
    "gauss": lambda z, gen: z,
    "gelu": lambda z, gen: F.gelu(2 * z, approximate="tanh"),
    "dc": lambda z, gen: z + 1.0,
    "chan_shift": _channel_shift,
    "zeros": lambda z, gen: torch.zeros_like(z),
    "spikes": _spikes,
}


def _make_inputs(M, K, N, with_bias, seed=0, family="gauss"):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=gen)
    x = INPUT_FAMILIES[family](x, gen)
    weight = (
        torch.randn(N, K, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.02
    )
    bias = (
        torch.randn(N, device="cuda", dtype=torch.bfloat16, generator=gen)
        if with_bias
        else None
    )
    weight_q, weight_scale = convrot_fp8_rotate_quantize_activation(
        weight, group_size=GROUP_SIZE
    )
    return x, weight, weight_q, weight_scale, bias


def _make_operands(M, K, N, with_bias, seed=0, family="gauss"):
    x, _, weight_q, weight_scale, bias = _make_inputs(M, K, N, with_bias, seed, family)
    x_q, x_scale = convrot_fp8_rotate_quantize_activation(x, group_size=GROUP_SIZE)
    return x_q, x_scale, weight_q, weight_scale, bias


def _dequant_reference(x_q, x_scale, weight_q, weight_scale, bias, dtype=torch.float32):
    ref = (x_q.to(dtype) * x_scale.to(dtype).view(-1, 1)) @ (
        weight_q.to(dtype) * weight_scale.to(dtype).view(-1, 1)
    ).t()
    if bias is not None:
        ref = ref + bias.to(dtype)
    return ref


def _rel_l2(out, ref):
    err = torch.linalg.vector_norm(out.double() - ref.double())
    return (err / torch.linalg.vector_norm(ref.double())).item()


def _regular_hadamard(n, device):
    """kron([H2,] H4, H4, ...) / sqrt(n): 4-point stages from the lowest index digit
    up, one 2-point stage on the top bit when log2(n) is odd."""
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        device=device,
        dtype=torch.float64,
    )
    h2 = torch.tensor([[1, 1], [1, -1]], device=device, dtype=torch.float64)
    bits = int(math.log2(n))
    h = torch.ones(1, 1, device=device, dtype=torch.float64)
    for _ in range(bits // 2):
        h = torch.kron(h4, h)  # the lowest digit is the rightmost Kronecker factor
    if bits % 2:
        h = torch.kron(h2, h)
    return (h / math.sqrt(n)).float()


def _reference_rotate_quantize(x, group_size):
    M, K = x.shape
    h = _regular_hadamard(group_size, x.device)
    rotated = (x.float().view(M, K // group_size, group_size) @ h).view(M, K)
    amax = rotated.abs().amax(dim=1)
    scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    # torch's e4m3fn cast is round-to-nearest-even and saturating, the same
    # semantics as the kernel's cvt.rn.satfinite.e4m3x2.f32.
    x_q = (rotated / scale[:, None]).to(E4M3)
    return x_q, scale


def _e4m3_ordinal(q):
    """Signed magnitude order of e4m3fn codes: adjacent representable magnitudes
    differ by exactly 1, so |ordinal difference| <= 1 is "within one e4m3 step"."""
    bits = q.view(torch.uint8).int()
    mag = bits & 0x7F
    return torch.where(bits >= 0x80, -mag, mag)


def _assert_codes_match(x_q, ref_q):
    assert x_q.dtype == E4M3 and ref_q.dtype == E4M3
    diff = (_e4m3_ordinal(x_q) - _e4m3_ordinal(ref_q)).abs()
    assert diff.max().item() <= 1, diff.max().item()
    # The summation order differs from the reference's, which flips a rounding
    # on a ~1e-5 fraction of codes; a wrong rounding mode fails this bound.
    bitwise = (x_q.view(torch.uint8) == ref_q.view(torch.uint8)).float().mean().item()
    assert bitwise >= 0.999, bitwise


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@pytest.mark.parametrize("group_size", [64, 128, 256, 512])
@pytest.mark.parametrize("M", [3, 2048])
def test_rotate_quantize_matches_hadamard_reference(M, group_size):
    """The in-kernel stages must be the orthonormal regular Hadamard (Kronecker
    power of the 4x4) the weight side was quantized with, not merely some
    consistent orthogonal map."""
    x, *_ = _make_inputs(M, 3072, 16, with_bias=False)
    x_q, x_scale = convrot_fp8_rotate_quantize_activation(x, group_size=group_size)
    ref_q, ref_scale = _reference_rotate_quantize(x, group_size=group_size)
    # The butterfly sums the same terms in a different fp32 order than the
    # dense reference matmul; measured drift on the row absmax is ~1e-4.
    torch.testing.assert_close(x_scale, ref_scale, rtol=1e-3, atol=0)
    _assert_codes_match(x_q, ref_q)


def _rebased(x, offset_bytes):
    """A contiguous copy of x whose base sits offset_bytes past a 32-byte boundary."""
    M, K = x.shape
    buf = torch.empty(M * K + 64 // x.element_size(), dtype=x.dtype, device=x.device)
    start = ((-buf.data_ptr()) % 32 + offset_bytes) // x.element_size()
    view = buf[start : start + M * K].view(M, K)
    view.copy_(x)
    assert view.is_contiguous() and view.data_ptr() % 32 == offset_bytes
    return view


SUBNORMAL_ROW, MIXED_SUBNORMAL_ROW = 11, 12


def _rows_of_every_kind(M, K):
    """Rows of every input family and, M permitting, the rows a per-row scale
    treats specially: NaN, +Inf, -Inf, all-subnormal, one whose rotated values
    underflow fp32, and a NaN, both infinities and the maximum in the last group."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    z = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=gen)
    x = z.clone()
    step = len(INPUT_FAMILIES)
    for i, family in enumerate(INPUT_FAMILIES.values()):
        x[i::step] = family(z[i::step], gen)
    if M >= 20:
        x[8, 5] = float("nan")
        x[9, 7] = float("inf")
        x[10, 9] = float("-inf")
        # 0x0001 / 0x8001: the smallest BF16 subnormal, 2**-133, and its negative.
        bits = x.view(torch.int16)
        bits[SUBNORMAL_ROW] = 1
        bits[MIXED_SUBNORMAL_ROW] = torch.where(z[MIXED_SUBNORMAL_ROW] > 0, 1, -32767)
        x[13] = (1e-37 * z[13].float().clamp(-1, 1)).to(torch.bfloat16)
        x[14, K - 3] = float("nan")
        x[15, K - 5] = float("inf")
        x[16, K - 7] = float("-inf")
        x[17, K - 1] = 3.0e4
    return x


def _rotate_then_prequant(x, weight_q, weight_scale, bias, gelu_input):
    x_q, x_scale = convrot_fp8_rotate_quantize_activation(
        x, group_size=GROUP_SIZE, gelu_input=gelu_input
    )
    return convrot_fp8_linear_prequant(
        x_q, x_scale, weight_q, weight_scale, bias=bias, group_size=GROUP_SIZE
    )


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@pytest.mark.parametrize("M", [1, 6, 40, 128, 2048, 4096])
@pytest.mark.parametrize("K,N", [*PRODUCTION_KN, (3072, 18432)])
@pytest.mark.parametrize("gelu_input", [False, True])
@pytest.mark.parametrize("with_bias", [True, False])
def test_fused_entry_bitwise_equals_rotate_then_prequant(
    M, K, N, gelu_input, with_bias
):
    """The fused entry must feed the GEMM the codes and scales of the rotate op
    and apply the same dequant and bias as the prequant op in every M region of
    the tile table, also when writing a row slice of a joint buffer."""
    x, _, weight_q, weight_scale, bias = _make_inputs(M, K, N, with_bias=with_bias)
    ref = _rotate_then_prequant(x, weight_q, weight_scale, bias, gelu_input)
    fused = convrot_fp8_fused_linear(
        x,
        weight_q,
        weight_scale,
        bias=bias,
        group_size=GROUP_SIZE,
        gelu_input=gelu_input,
    )
    assert torch.equal(fused, ref)

    joint = torch.zeros(M + 7, N, device="cuda", dtype=torch.bfloat16)
    ret = convrot_fp8_fused_linear(
        x,
        weight_q,
        weight_scale,
        bias=bias,
        group_size=GROUP_SIZE,
        gelu_input=gelu_input,
        out=joint[7:],
    )
    assert ret.data_ptr() == joint[7:].data_ptr()
    assert torch.equal(joint[7:], ref) and (joint[:7] == 0).all()


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@pytest.mark.parametrize("M", [3, 20, 2048, 4096])
def test_gelu_input_bitwise_equals_eager_gelu(M):
    K, N = 12288, 3072
    x, _, weight_q, weight_scale, bias = _make_inputs(M, K, N, with_bias=True)
    fused = convrot_fp8_fused_linear(
        x, weight_q, weight_scale, bias=bias, group_size=GROUP_SIZE, gelu_input=True
    )
    x_gelu = F.gelu(x, approximate="tanh")
    ref = convrot_fp8_fused_linear(
        x_gelu, weight_q, weight_scale, bias=bias, group_size=GROUP_SIZE
    )
    assert torch.equal(fused, ref)


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@pytest.mark.parametrize("family", sorted(INPUT_FAMILIES))
@pytest.mark.parametrize("K,N", [(3072, 3072), (12288, 3072)])
def test_matches_fp64_reference_on_input_families(family, K, N):
    """Zero rows (scale 1, all-zero codes), DC and spike rows exercise the scale
    broadcasts at their extremes; the GEMM's own error stays at the BF16
    output rounding on every family."""
    x_q, x_scale, weight_q, weight_scale, bias = _make_operands(
        20, K, N, with_bias=True, family=family
    )
    out = convrot_fp8_gemm_cutlass(x_q, x_scale, weight_q, weight_scale, bias)
    ref = _dequant_reference(x_q, x_scale, weight_q, weight_scale, bias, torch.float64)
    assert not torch.isnan(out.float()).any()
    assert _rel_l2(out, ref) < 5e-3


# ----------------------------- Gated prologues -----------------------------
# The eager SwiGLU chains the gated prologues reproduce, as functions of BF16
# (gate, up) of one shape: (prologue, chain, whether the model keeps gate and
# up as the halves of one packed tensor).
def _packed(gate, up):
    return torch.cat([gate, up], dim=-1)


GATED_CHAINS = {
    # Qwen-Image-2.1: F.silu(gate) * up on two tensors.
    "aten": (PROLOGUE_SILU_MUL, lambda gate, up: F.silu(gate) * up, False),
    # Z-Image: SiluAndMul on CUDA.
    "fast_kernel": (
        PROLOGUE_SILU_MUL_FAST,
        lambda gate, up: silu_and_mul(_packed(gate, up)),
        True,
    ),
}

needs_gated_prologue = pytest.mark.skipif(
    not convrot_fp8_gated_prologue_supported(),
    reason="the gated prologues are built for a CC 10.3 target only",
)


def _gated_layout(gate, up, packed, offset_bytes=0):
    """(gate, up) as the model hands them over: two contiguous tensors, or the
    halves of one packed [M, 2K] tensor as views; bases offset_bytes past a
    32-byte boundary."""
    if packed:
        return _rebased(_packed(gate, up), offset_bytes).chunk(2, dim=-1)
    return _rebased(gate, offset_bytes), _rebased(up, offset_bytes)


def _gate_and_up_of_every_kind(M, K):
    """_rows_of_every_kind as the gate, with an up that makes the product stage
    matter on the special rows: subnormal SiLU times 1e30, Inf times 0, a
    product that overflows, NaN, infinite and subnormal up values."""
    gate = _rows_of_every_kind(M, K)
    gen = torch.Generator(device="cuda").manual_seed(5)
    up = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=gen)
    if M >= 20:
        up[SUBNORMAL_ROW] = 1e30
        up[MIXED_SUBNORMAL_ROW, ::2] = -3e30
        up[9, 7] = 0.0
        up[17, K - 1] = 3e38
        up[18, 3] = float("nan")
        up[19, 5] = float("inf")
        up[7, 1] = float("-inf")
        up.view(torch.int16)[6] = 1
    return gate, up


def _assert_gated_equals_chain(gate, up, chain, weight=None, kernel_id=None):
    """The gated rotate and, with a weight, the gated linear against the eager
    chain followed by the plain op, in every bit."""
    prologue, eager, packed = GATED_CHAINS[chain]
    ref = eager(gate, up)
    for offset_bytes in (0, 16):
        g, u = _gated_layout(gate, up, packed, offset_bytes)
        got_id = convrot_fp8_gated_rotate_kernel_id(g, u, GROUP_SIZE, prologue=prologue)
        if offset_bytes:
            assert got_id == 0
        elif kernel_id is not None:
            assert got_id == kernel_id
        q, scale = convrot_fp8_rotate_quantize_gated(
            g, u, GROUP_SIZE, prologue=prologue
        )
        ref_q, ref_scale = convrot_fp8_rotate_quantize_activation(ref, GROUP_SIZE)
        assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(scale.view(torch.int32), ref_scale.view(torch.int32))
        if weight is not None:
            out = convrot_fp8_fused_linear_gated(
                g, u, *weight, GROUP_SIZE, prologue=prologue
            )
            ref_out = convrot_fp8_fused_linear(ref, *weight, GROUP_SIZE)
            assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16))


# Rows whose one non-zero gate element walks the row with the bit pattern, so
# every lane of a kernel sees part of the value space.
def _one_hot_gate(K):
    rows = torch.arange(1 << 16, device="cuda")
    gate = torch.zeros((1 << 16, K), dtype=torch.bfloat16, device="cuda")
    gate.view(torch.int16)[rows, rows * 2654435761 % K] = rows.to(torch.int16)
    return gate


# (chain, K, rows per call, kernel id on CC 10.3): each chain at the width of
# its model on every kernel its route launches there.
@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@needs_gated_prologue
@pytest.mark.parametrize(
    "chain,K,rows_per_call,kernel_id",
    [
        ("aten", 12288, 1 << 16, 4),
        ("aten", 12288, 2047, 1),
        ("fast_kernel", 10240, 1 << 16, 1),
    ],
)
@pytest.mark.parametrize("up_value", [1.0, 2.0**100, 1.9921875, -1.3359375])
def test_gated_prologue_equals_the_eager_chain_on_every_bf16_gate(
    chain, K, rows_per_call, kernel_id, up_value
):
    """All 65536 BF16 gate values, one per row in an otherwise zero row: the
    rotation spreads the element over its group, so the row scale carries its
    magnitude and the code signs its sign, which Gaussian rows cannot show
    (e4m3 keeps 3 significand bits). up = 1 exposes every normal SiLU, 2**100
    the subnormal ones; the other two round the product. The rounded SiLU of
    the kernel is a MUFU form that equals ATen's by measurement only."""
    gate = _one_hot_gate(K)
    up = torch.full_like(gate, up_value)
    for start in range(0, 1 << 16, rows_per_call):
        rows = slice(start, start + rows_per_call)
        _assert_gated_equals_chain(gate[rows], up[rows], chain, kernel_id=kernel_id)


# (chain, K, N, M, convrot_fp8_gated_rotate_kernel_id on CC 10.3): the FFN
# down-projections of Qwen-Image-2.1 (four lanes per group from 2048 rows,
# packed-pair below) and Z-Image (packed-pair), on both sides of the route
# boundary; then a width no CC 10.3 kernel is routed at (the register-resident
# kernel).
@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@needs_gated_prologue
@pytest.mark.parametrize(
    "chain,K,N,M,kernel_id",
    [
        ("aten", 12288, 3072, 1, 1),
        ("aten", 12288, 3072, 2047, 1),
        ("aten", 12288, 3072, 2048, 4),
        ("fast_kernel", 10240, 3840, 20, 1),
        ("fast_kernel", 10240, 3840, 4128, 1),
        ("aten", 3072, 3072, 20, 0),
    ],
)
def test_gated_rotate_and_linear_equal_the_eager_chain(chain, K, N, M, kernel_id):
    """Rows of every kind through the gated rotate and the gated linear, in the
    model's layout, on the routed kernel (32-byte aligned inputs) and on the
    register-resident one (16-byte)."""
    _, _, weight_q, weight_scale, bias = _make_inputs(M, K, N, with_bias=True)
    gate, up = _gate_and_up_of_every_kind(M, K)
    _assert_gated_equals_chain(
        gate, up, chain, weight=(weight_q, weight_scale, bias), kernel_id=kernel_id
    )


# ------------------------- LayerNorm-scale prologue -------------------------
# The chain the prologue reproduces is Qwen-Image-2.1's: the fused modulation
# kernel (ATen's BF16 LayerNorm, then * (1 + scale), every step rounded to
# BF16), whose stored tensor the shared q/k/v or gate/up rotate reads.
needs_layernorm_scale_prologue = pytest.mark.skipif(
    not convrot_fp8_layernorm_scale_prologue_supported(),
    reason="the LayerNorm-scale prologue is built for a CC 10.3 target only",
)
LN_K = LAYERNORM_SCALE_ROW_WIDTH
LN_EPS = 1e-6
LN_KERNEL_ID = 17


def _modulation_rows(B, kind, seed=4):
    """BF16 [B, K] modulation rows as Qwen-Image-2.1 hands them over: chunk 2
    of a [B, 1, 4K] projection, so the rows sit 4K elements apart."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    mod = 0.5 * torch.randn(B, 4 * LN_K, device="cuda", generator=gen)
    if kind == "zero":
        mod.zero_()
    elif kind == "large":
        mod.mul_(1e4)
    elif kind == "special":
        mod[:, ::7] = float("nan")
        mod[:, 1::7] = float("inf")
        mod[:, 2::7] = float("-inf")
    elif kind == "near_minus_one":
        # 1 + scale is zero or a few BF16 ulps: zero, tiny and subnormal products.
        steps = torch.randint(0, 9, mod.shape, device="cuda", generator=gen)
        mod = -1.0 + steps.float() / 256.0
    mod = mod.to(torch.bfloat16)
    if kind == "all_bits":
        bits = torch.arange(B * LN_K, device="cuda", dtype=torch.int32) % 65536
        mod.view(torch.int16)[:, 2 * LN_K : 3 * LN_K] = bits.view(B, LN_K).to(
            torch.int16
        )
    return mod[:, None].chunk(4, dim=-1)[2].squeeze(1)


def _layernorm_scale_chain(x, scale):
    """The BF16 [M, K] tensor the fused modulation kernel stores."""
    M, K = x.shape
    B = scale.shape[0]
    return fused_layernorm_modulate_raw(x.view(B, M // B, K), scale, None, LN_EPS).view(
        M, K
    )


def _assert_layernorm_scale_equals_chain(x, scale):
    """The tensor the prologue rotates (probe op), the codes and the row scales
    of the op and of the probe against the unfused chain, in every bit."""
    ref = _layernorm_scale_chain(x, scale)
    ref_q, ref_scale = convrot_fp8_rotate_quantize_activation(ref, GROUP_SIZE)
    assert (
        convrot_fp8_layernorm_scale_rotate_kernel_id(x, scale, GROUP_SIZE)
        == LN_KERNEL_ID
    )
    normed, q, row_scale = convrot_fp8_layernorm_scale_probe(
        x, scale, LN_EPS, GROUP_SIZE
    )
    assert torch.equal(normed.view(torch.int16), ref.view(torch.int16))
    for got_q, got_scale in (
        (q, row_scale),
        convrot_fp8_rotate_quantize_layernorm_scale(x, scale, LN_EPS, GROUP_SIZE),
    ):
        assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(got_scale.view(torch.int32), ref_scale.view(torch.int32))
    return ref


def _layernorm_inputs(M):
    """Rows of every kind as the LayerNorm input, plus what its statistics
    treat specially: rows far from zero mean, a constant row, rows of BF16
    subnormals of both signs and rows whose variance overflows fp32."""
    x = 30.0 * _rows_of_every_kind(M, LN_K).float()
    gen = torch.Generator(device="cuda").manual_seed(6)
    x[::5] += 300.0 * torch.randn(1, LN_K, device="cuda", generator=gen)
    x = x.to(torch.bfloat16)
    if M >= 40:
        x[20] = 1.5
        bits = torch.randint(0, 128, (2, LN_K), device="cuda", generator=gen)
        bits[1] |= torch.randint(0, 2, (LN_K,), device="cuda", generator=gen) << 15
        x.view(torch.int16)[21:23] = bits.to(torch.int16)
        x[23] = (1e18 * x[3].float()).to(torch.bfloat16)
        x[24] = (3e-39 * x[3].float()).to(torch.bfloat16)
    return x


# (M, B): the token counts of Qwen-Image-2.1 (text prefix, 512x512 and
# 1024x1024 targets) and a batch whose rows take different modulation rows.
@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@needs_layernorm_scale_prologue
@pytest.mark.parametrize(
    "M,B", [(1, 1), (3, 1), (40, 1), (40, 2), (1024, 1), (4096, 1), (4096, 2)]
)
@pytest.mark.parametrize(
    "scale_kind", ["gauss", "zero", "large", "special", "near_minus_one"]
)
def test_layernorm_scale_rotate_equals_the_fused_modulation_chain(M, B, scale_kind):
    """A NaN or infinite element makes the fused modulation kernel store zeros
    for its row (its integer BF16 rounding sends a NaN product to zero); the
    prologue's BF16 operations keep the NaN, so such a row is redone with that
    rounding, which the special rows and the special scales exercise."""
    ref = _assert_layernorm_scale_equals_chain(
        _layernorm_inputs(M), _modulation_rows(B, scale_kind)
    )
    if M >= 40 and scale_kind == "gauss":
        # The special rows are live: finite rows are not zero, NaN and Inf rows are.
        assert ref[0].float().abs().max() > 0
        assert not ref[8:11].any() and ref.isfinite().all()


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@needs_layernorm_scale_prologue
def test_layernorm_scale_prologue_on_every_bf16_scale():
    """1 + scale is formed as a BF16 addition in the kernel and as an fp32
    addition rounded to BF16 in the chain; the two agree for every one of the
    65536 scale values (one per element of 16 modulation rows)."""
    x = _layernorm_inputs(64)
    _assert_layernorm_scale_equals_chain(x, _modulation_rows(16, "all_bits"))


# RMSNorm-scale prologue (Z-Image): the chain is the Triton BF16 RMSNorm kernel
# (squares, their sum, the mean and the three products all BF16 operations),
# whose stored tensor the qkv or the w13 rotate reads.
needs_rmsnorm_scale_prologue = pytest.mark.skipif(
    not convrot_fp8_rmsnorm_scale_prologue_supported(),
    reason="the RMSNorm-scale prologue is built for a CC 10.3 target only",
)
RMS_K = RMSNORM_SCALE_ROW_WIDTH
RMS_EPS = 1e-5
RMS_KERNEL_ID = 18


def _rmsnorm_factor(rows, kind, seed):
    """BF16 [rows, K] norm weight or scale rows of one kind."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    factor = 1.0 + 0.5 * torch.randn(rows, RMS_K, device="cuda", generator=gen)
    if kind == "zero":
        factor.zero_()
    elif kind == "large":
        factor.mul_(1e4)
    elif kind == "tiny":
        # Products underflow: BF16 subnormals and signed zeros.
        factor.mul_(1e-36)
    elif kind == "special":
        factor[:, ::7] = float("nan")
        factor[:, 1::7] = float("inf")
        factor[:, 2::7] = float("-inf")
        factor[:, 3::7] = -0.0
    return factor.to(torch.bfloat16)


def _rmsnorm_scale_chain(x, weight, scale, eps=RMS_EPS):
    """The BF16 [M, K] tensor the Triton RMSNorm-scale kernel stores."""
    M, K = x.shape
    B = scale.shape[0]
    out = rmsnorm_scale(x.view(B, M // B, K), weight, scale.view(B, 1, K), eps)
    assert out is not None
    return out.view(M, K)


def _assert_rmsnorm_scale_equals_chain(x, weight, scale, eps=RMS_EPS):
    """The tensor the prologue rotates (probe op), the codes and the row scales
    of the op and of the probe against the unfused chain, in every bit."""
    ref = _rmsnorm_scale_chain(x, weight, scale, eps)
    ref_q, ref_scale = convrot_fp8_rotate_quantize_activation(ref, GROUP_SIZE)
    assert (
        convrot_fp8_rmsnorm_scale_rotate_kernel_id(x, weight, scale, GROUP_SIZE)
        == RMS_KERNEL_ID
    )
    normed, q, row_scale = convrot_fp8_rmsnorm_scale_probe(
        x, weight, scale, eps, GROUP_SIZE
    )
    assert torch.equal(normed.view(torch.int16), ref.view(torch.int16))
    for got_q, got_scale in (
        (q, row_scale),
        convrot_fp8_rotate_quantize_rmsnorm_scale(x, weight, scale, eps, GROUP_SIZE),
    ):
        assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(got_scale.view(torch.int32), ref_scale.view(torch.int32))
    return ref


def _rmsnorm_inputs(M):
    """Rows of every kind as the RMSNorm input, plus what a BF16 sum of
    squares treats specially: row magnitudes across the exponent range, a
    constant row, rows of BF16 subnormals of both signs, rows whose squares
    overflow or underflow and a signed NaN with a payload."""
    x = _rows_of_every_kind(M, RMS_K).float()
    gen = torch.Generator(device="cuda").manual_seed(6)
    exponents = torch.empty(M, 1, device="cuda").uniform_(-60.0, 60.0, generator=gen)
    x[::3] *= torch.exp2(exponents[::3])
    x = x.to(torch.bfloat16)
    if M >= 40:
        x[20] = 1.5
        bits = torch.randint(0, 128, (2, RMS_K), device="cuda", generator=gen)
        bits[1] |= torch.randint(0, 2, (RMS_K,), device="cuda", generator=gen) << 15
        x.view(torch.int16)[21:23] = bits.to(torch.int16)
        # Row 2 is finite and nonzero (row 4 is the all-zero family).
        x[23] = (1e18 * x[2].float()).to(torch.bfloat16)
        x[24] = (3e-39 * x[2].float()).to(torch.bfloat16)
        x[25] = (1e-19 * x[2].float()).to(torch.bfloat16)
        assert x[23].isfinite().all() and x[23].any()
        # 0xFFA5: a negative NaN with a payload.
        x.view(torch.int16)[26, 77] = -91
    return x


# (M, B): the token counts of Z-Image-Turbo (context refiner, 512x512 and
# 1024x1024 main blocks) and a batch whose rows take different scale rows.
@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@needs_rmsnorm_scale_prologue
@pytest.mark.parametrize(
    "M,B", [(1, 1), (3, 1), (40, 1), (40, 2), (1056, 1), (4160, 1), (4160, 2)]
)
@pytest.mark.parametrize(
    "weight_kind,scale_kind",
    [
        ("gauss", "gauss"),
        ("gauss", "zero"),
        ("gauss", "large"),
        ("tiny", "gauss"),
        ("special", "gauss"),
        ("gauss", "special"),
    ],
)
def test_rmsnorm_scale_rotate_equals_the_triton_chain(M, B, weight_kind, scale_kind):
    """Every step of the reference kernel is a BF16 operation, so the row's
    sum of squares depends on the order Triton reduces it in; the prologue
    rebuilds that tree, the multiply by the rounded 1 / K and the three
    products, on rows of every kind including NaN, Inf and overflowing sums."""
    ref = _assert_rmsnorm_scale_equals_chain(
        _rmsnorm_inputs(M),
        _rmsnorm_factor(1, weight_kind, seed=4)[0].contiguous(),
        _rmsnorm_factor(B, scale_kind, seed=5),
    )
    if M >= 40 and (weight_kind, scale_kind) == ("gauss", "gauss"):
        # The special rows are live: a NaN or an overflowing row is not finite
        # or zero, a finite row is neither.
        assert ref[0].float().abs().max() > 0 and ref[0].isfinite().all()
        assert ref[8].isnan().all() and not ref[23].any()


# ----------------------------- Z-Image q / k fold -----------------------------
# ZImageRMSNorm over every 128-wide head and the interleaved RoPE, folded into
# the epilogue of the GEMM that projects q and k. The chain is the plain GEMM
# on the packed [2N, K] weight, zimage_qk_rmsnorm_native on its q and its k
# half and flashinfer's RoPE on both.

requires_zimage_qk_fold = pytest.mark.skipif(
    not _compiled_for_cc103(),
    reason="the Z-Image q / k fold is built for a CC 10.3 compile target only",
)
ZQK_HEAD_DIM = 128
ZQK_EPS = 1e-5


def _zimage_qk_operands(M, K, N, family="gauss", seed=0):
    """(xq, xs, weight_q, weight_scale, q_norm_weight, k_norm_weight, rope) of
    a q and a k projection of N columns each packed in one weight;
    "every_kind" is _rows_of_every_kind through the rotate."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if family == "every_kind":
        x = _rows_of_every_kind(M, K)
    else:
        z = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=gen)
        x = INPUT_FAMILIES[family](z, gen)
    weight = (
        torch.randn(2 * N, K, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.02
    )
    weight_q, weight_scale = convrot_fp8_rotate_quantize_activation(weight, GROUP_SIZE)
    xq, xs = convrot_fp8_rotate_quantize_activation(x, GROUP_SIZE)
    q_norm, k_norm = (
        (1 + 0.2 * torch.randn(ZQK_HEAD_DIM, device="cuda", generator=gen)).to(
            torch.bfloat16
        )
        for _ in range(2)
    )
    angles = 3 * torch.randn(M, ZQK_HEAD_DIM // 2, device="cuda", generator=gen)
    rope = torch.complex(torch.cos(angles), torch.sin(angles))
    return xq, xs, weight_q, weight_scale, q_norm, k_norm, rope


def _gemm_then_zimage_qknorm_rope(xq, xs, weight_q, weight_scale, q_norm, k_norm, rope):
    """The chain the fold replaces, with the RoPE table in the layout Z-Image
    hands flashinfer: one cos | sin row per token, positions 0..M-1."""
    y = convrot_fp8_gemm_cutlass(xq, xs, weight_q, weight_scale, None)
    M, N = y.shape[0], y.shape[1] // 2
    q, k = (t.view(1, M, N // ZQK_HEAD_DIM, ZQK_HEAD_DIM) for t in y.split(N, dim=-1))
    assert not q.is_contiguous()
    q = zimage_qk_rmsnorm_native(q, q_norm, ZQK_EPS).view(M, N)
    k = zimage_qk_rmsnorm_native(k, k_norm, ZQK_EPS).view(M, N)
    apply_rope_with_cos_sin_cache_inplace(
        positions=torch.arange(M, device="cuda"),
        query=q,
        key=k,
        head_size=ZQK_HEAD_DIM,
        cos_sin_cache=torch.cat([rope.real, rope.imag], dim=-1).contiguous(),
        is_neox=False,
    )
    return torch.stack([q, k])


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@requires_zimage_qk_fold
@pytest.mark.parametrize(
    "M,N,K",
    [
        (2048, 3840, 3840),  # the packed weight runs table tile 5 up to 2048 rows
        (64, 3840, 3840),  # the caption refiner: tile 4
        (4160, 3856, 3840),  # N off the head width
        (32760, 8192, 5376),  # tile 2 under the scheduler swizzle
    ],
)
def test_zimage_qk_fold_declines_the_shapes_it_has_no_kernel_for(M, N, K):
    """The fold is instantiated for table tile 2 on the plain raster; every
    other shape must keep the chain, and the op must refuse it rather than run
    another tile's geometry."""
    assert not convrot_fp8_zimage_qk_folds(M, N, K)
    if M * K > 1 << 24 or N % ZQK_HEAD_DIM:
        return
    operands = _zimage_qk_operands(M, K, N)
    with pytest.raises(RuntimeError, match="q/k fold"):
        convrot_fp8_zimage_qk_norm_rope_prequant(*operands, ZQK_EPS)


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@requires_zimage_qk_fold
@pytest.mark.parametrize("family", [*INPUT_FAMILIES, "every_kind"])
def test_zimage_qk_fold_equals_gemm_then_qknorm_rope_on_input_families(family):
    """At the Z-Image attention shape (4160 rows, 30 q and 30 k heads) the fold
    must return the bits of the plain GEMM followed by the norm kernel and
    flashinfer's RoPE on every input family, NaN, Inf and subnormal rows
    included, with q and k each dense and under its own norm weight."""
    M, K, N = 4160, 3840, 3840
    operands = _zimage_qk_operands(M, K, N, family)
    assert convrot_fp8_zimage_qk_folds(M, N, K)
    out = convrot_fp8_zimage_qk_norm_rope_prequant(*operands, ZQK_EPS)
    expected = _gemm_then_zimage_qknorm_rope(*operands)
    assert out.shape == (2, M, N) and out.is_contiguous()
    assert torch.equal(_bits(out), _bits(expected))


# (M, K, N): M ragged against the 128-row CTA with N of one head (the two-head
# tile's second head lies past N), an odd head count, the noise refiner's rows.
ZQK_FOLD_SHAPES = [(2049, 256, 128), (3000, 512, 1152), (4096, 256, 640)]


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@requires_zimage_qk_fold
@pytest.mark.parametrize("M,K,N", ZQK_FOLD_SHAPES)
def test_zimage_qk_fold_equals_the_chain_at_ragged_shapes(M, K, N):
    """Rows and heads past M and N are computed and never stored, and the last
    q tile must not spill into k's batch: every shape must return the chain's
    bits and leave the row behind the last batch alone."""
    operands = _zimage_qk_operands(M, K, N, "every_kind")
    assert convrot_fp8_zimage_qk_folds(M, N, K)
    expected = _gemm_then_zimage_qknorm_rope(*operands)
    out = convrot_fp8_zimage_qk_norm_rope_prequant(*operands, ZQK_EPS)
    assert torch.equal(_bits(out), _bits(expected))
    # Written in place, the last batch must end exactly at its last row.
    backing = torch.full((2 * M + 1, N), 7.0, device="cuda", dtype=torch.bfloat16)
    buffer = backing[: 2 * M].view(2, M, N)
    convrot_fp8_zimage_qk_norm_rope_prequant(*operands, ZQK_EPS, out=buffer)
    assert torch.equal(_bits(buffer), _bits(expected))
    assert (backing[2 * M] == 7.0).all()


# ----------------------------- Residual epilogue -----------------------------
# The gated residual add behind a linear, folded into its GEMM epilogue. The
# chain is the op followed by residual_gate_add with one gate row for every
# token, the kernel Qwen-Image-2.1 runs there.
needs_residual_epilogue = pytest.mark.skipif(
    not _compiled_for_cc103(),
    reason="the residual epilogue is built for a CC 10.3 target only",
)

# (M, K, N): Qwen-Image-2.1's attention out-projection and FFN down-projection
# at 4096 and 1024 tokens (tiles 2 and 5), and an M that leaves a partial tile.
RESIDUAL_SHAPES = [
    (4096, 4096, 4096),
    (4096, 12288, 4096),
    (1024, 4096, 4096),
    (1024, 12288, 4096),
    (2056, 3072, 3072),
]


def _residual_and_gate_of_every_kind(M, N):
    """A residual with rows of every input family and the special values, and a
    gate row holding zeros, a subnormal, NaN and both infinities."""
    residual = _rows_of_every_kind(M, N)
    gen = torch.Generator(device="cuda").manual_seed(7)
    gate = torch.tanh(torch.randn(N, device="cuda", generator=gen)).to(torch.bfloat16)
    gate[3::64] = 0.0
    gate.view(torch.int16)[5::64] = 1
    gate[7], gate[9], gate[11] = float("nan"), float("inf"), float("-inf")
    return residual, gate


def _gate_add(residual, update, gate):
    M, N = residual.shape
    out = residual_gate_add(
        residual.view(1, M, N), update.view(1, M, N), gate.view(1, 1, N)
    )
    return out.view(M, N)


def _bits(t):
    return t.view(torch.int16)


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@needs_residual_epilogue
@pytest.mark.parametrize("M,K,N", RESIDUAL_SHAPES)
@pytest.mark.parametrize("with_bias", [False, True])
def test_residual_forms_equal_the_op_then_residual_gate_add(M, K, N, with_bias):
    """Every residual form against its plain op followed by residual_gate_add,
    in every bit, on rows of every kind in the activation, the residual and
    the gate. The chain rounds the product and the sum to BF16 separately; a
    fold that rounds once differs from it on these rows."""
    assert convrot_fp8_gemm_folds_residual(M, N, K, with_bias=with_bias)
    _, _, weight_q, weight_scale, bias = _make_inputs(M, K, N, with_bias)
    gate_in, up = _gate_and_up_of_every_kind(M, K)
    residual, gate = _residual_and_gate_of_every_kind(M, N)
    weight = (weight_q, weight_scale, bias)

    x = gate_in
    y = convrot_fp8_fused_linear(x, *weight, GROUP_SIZE)
    chain = _gate_add(residual, y, gate)
    once = (residual.float() + y.float() * gate.float()).to(torch.bfloat16)
    finite = torch.isfinite(chain.float()) & torch.isfinite(once.float())
    assert (_bits(chain) != _bits(once))[finite].any()

    got = convrot_fp8_fused_linear_residual(x, *weight, GROUP_SIZE, residual, gate)
    assert torch.equal(_bits(got), _bits(chain))

    x_q, x_scale = convrot_fp8_rotate_quantize_activation(x, GROUP_SIZE)
    got = convrot_fp8_gemm_cutlass_residual(x_q, x_scale, *weight, residual, gate)
    assert torch.equal(_bits(got), _bits(chain))
    out = torch.full((M + 1, N), float("nan"), dtype=torch.bfloat16, device="cuda")
    convrot_fp8_gemm_cutlass_residual(
        x_q, x_scale, *weight, residual, gate, out=out[1:]
    )
    assert torch.equal(_bits(out[1:]), _bits(chain))
    assert torch.isnan(out[0]).all()

    y = convrot_fp8_fused_linear_gated(
        gate_in, up, *weight, GROUP_SIZE, prologue=PROLOGUE_SILU_MUL
    )
    got = convrot_fp8_fused_linear_gated_residual(
        gate_in, up, *weight, GROUP_SIZE, residual, gate, prologue=PROLOGUE_SILU_MUL
    )
    assert torch.equal(_bits(got), _bits(_gate_add(residual, y, gate)))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
