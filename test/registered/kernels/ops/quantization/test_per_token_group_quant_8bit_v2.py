import itertools

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.quantization.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
    fp8_dtype,
    fp8_max,
)
from sglang.kernels.ops.quantization.per_token_group_quant_8bit_v2 import (
    per_token_group_quant_8bit_v2,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-large")

G = 128


def _alloc(x_shape, scale_ue8m0):
    """Pre-allocated (zeroed) output_q + output_s for a given input/output shape.
    Zeroing makes the unwritten (padding / aligned) regions compare equal."""
    x_q = torch.zeros(x_shape, device="cuda", dtype=fp8_dtype)
    x_s = create_per_token_group_quant_fp8_output_scale(
        x_shape=x_shape,
        device="cuda",
        group_size=G,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=scale_ue8m0,
    )
    x_s.zero_()
    return x_q, x_s


def _check_quant(x, q, scales, packed, fused, mask=None, fp32_pow2=False):
    if fused:
        gate, up = x.chunk(2, dim=-1)
        x = torch.nn.functional.silu(gate.float()).to(x.dtype) * up
    groups = x.float().unflatten(-1, (-1, G))
    amax = groups.abs().amax(-1).clamp_min(1e-10)
    scale = amax * (1.0 / float(fp8_max))
    if packed or fp32_pow2:
        scale = torch.exp2(scale.log2().ceil())
    if packed:
        # Each int32 stores four adjacent groups' biased exponents, low byte first.
        exp = scale.log2().int() + 127
        exp = torch.nn.functional.pad(exp, (0, -exp.size(-1) % 4)).unflatten(
            -1, (-1, 4)
        )
        shifts = torch.arange(4, device=x.device) * 8
        expected_scales = (exp.long() << shifts).sum(-1).int()
    else:
        expected_scales = scale
    codes = (
        (groups / scale.unsqueeze(-1))
        .clamp(-float(fp8_max), float(fp8_max))
        .to(fp8_dtype)
        .flatten(-2)
    )
    expected_codes = codes.view(torch.uint8)
    if mask is not None:
        active = torch.arange(x.size(1), device=x.device) < mask[:, None]
        expected_codes = expected_codes.masked_fill(~active[..., None], 0)
        expected_scales = expected_scales.masked_fill(~active[..., None], 0)
    torch.testing.assert_close(scales, expected_scales, rtol=0, atol=0)
    if packed or fp32_pow2:
        assert torch.equal(q.view(torch.uint8), expected_codes)
    else:
        # Fast reciprocal can round a midpoint to the adjacent FP8 code.
        torch.testing.assert_close(
            q.view(torch.uint8).int(), expected_codes.int(), rtol=0, atol=1
        )


def _input(shape, dtype, fused):
    x = torch.randn(*shape, device="cuda", dtype=dtype)
    if fused:
        # Within this grid the fast tanh and eager SiLU round to the same input-dtype value.
        gate = x.chunk(2, dim=-1)[0]
        gate.copy_(gate.mul(4).round().clamp(-8, 8).mul(0.25))
    return x


V2_QUANT_CASES = get_ci_test_range(
    list(
        itertools.product(
            [torch.bfloat16, torch.float16],
            [1, 7, 38, 64, 333],
            [128, 2048, 4096, 7168],
            [False, True],
            [False, True],
        )
    ),
    [
        (torch.bfloat16, 1, 128, False, False),
        (torch.bfloat16, 17, 1536, False, False),
        (torch.bfloat16, 38, 7168, False, True),
        (torch.bfloat16, 38, 4096, False, True),
        (torch.bfloat16, 64, 4096, True, True),
        (torch.float16, 333, 2048, True, False),
    ],
)


@pytest.mark.parametrize(
    "dtype,num_tokens,hidden,fuse_silu_and_mul,scale_ue8m0", V2_QUANT_CASES
)
def test_v2_jit_matches_torch(
    dtype, num_tokens, hidden, fuse_silu_and_mul, scale_ue8m0
):
    torch.manual_seed(
        hidden + num_tokens + int(fuse_silu_and_mul) + 7 * int(scale_ue8m0)
    )
    in_hidden = hidden * (2 if fuse_silu_and_mul else 1)
    x = _input((num_tokens, in_hidden), dtype, fuse_silu_and_mul)
    out_shape = (num_tokens, hidden)

    x_q, x_s = _alloc(out_shape, scale_ue8m0)
    per_token_group_quant_8bit_v2(
        x,
        x_q,
        x_s,
        G,
        scale_ue8m0=scale_ue8m0,
        fuse_silu_and_mul=fuse_silu_and_mul,
    )
    torch.cuda.synchronize()

    _check_quant(x, x_q, x_s, scale_ue8m0, fuse_silu_and_mul)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_v2_jit_large_dense_ue8m0_and_nan_clamp_parity(dtype):
    """Exercise >= 16384 groups (Blackwell persistent 256-bit path) and verify NaN lower-bound parity."""
    torch.manual_seed(17)
    x = torch.randn((512, 4096), device="cuda", dtype=dtype)
    x_q, x_s = _alloc(x.shape, scale_ue8m0=True)
    per_token_group_quant_8bit_v2(
        x, x_q, x_s, G, scale_ue8m0=True, fuse_silu_and_mul=False
    )
    torch.cuda.synchronize()
    _check_quant(x, x_q, x_s, packed=True, fused=False)

    # NaN in a finite group must clamp through fminf(fmaxf(nan, MIN), MAX) -> -fp8_max.
    x_nan = x.clone()
    x_nan[0, 0] = float("nan")
    x_nan[0, 1:G] = 1.0
    x_q_nan, x_s_nan = _alloc(x_nan.shape, scale_ue8m0=True)
    per_token_group_quant_8bit_v2(
        x_nan, x_q_nan, x_s_nan, G, scale_ue8m0=True, fuse_silu_and_mul=False
    )
    torch.cuda.synchronize()
    assert x_q_nan[0, 0].float().item() == -float(fp8_max)


@pytest.mark.parametrize("pow2", [False, True])
def test_dense_fused_row_major(pow2):
    x = _input((7, 2048), torch.float16, True)
    q = torch.empty(7, 1024, device=x.device, dtype=fp8_dtype)
    scales = torch.empty(7, 1024 // G, device=x.device, dtype=torch.float32)
    per_token_group_quant_8bit_v2(
        x, q, scales, G, scale_ue8m0=pow2, fuse_silu_and_mul=True
    )
    _check_quant(x, q, scales, False, True, fp32_pow2=pow2)


# NOTE: "row-major + scale_ue8m0=True" names two different formats:
#   1. packed int32 [T, ceil(G/4)] (4 exponent bytes per int32) -- supported by
#      the JIT per_token_group_quant kernel and pinned bit-exact in test_per_token_group_quant
#      (test_v3_ue8m0_row_packed_bitexact);
#   2. fp32 [T, G] storing power-of-two VALUES (the deep_gemm.fp8_einsum
#      format) -- the trait kernel handles Hopper BF16 group32; other supported
#      configurations fall back to v2. This format is covered by the
#      test_fp32_pow2_* cases in test_per_token_group_quant.


# Masked (EP-MoE) path: the v2 op only has a masked scheduler for the
# column-major + ue8m0 + fused-silu+mul + masked combination. Input is 3D
# [num_experts, tokens_padded, hidden*2]; only tokens < masked_m[e] are processed
# (padding left untouched → zeros in both). Check active rows and untouched padding.
MASKED_V2_CASES = get_ci_test_range(
    # MaskedLayoutScheduler requires hidden / group_size to be divisible by 16.
    list(itertools.product([2, 5], [2048, 4096, 8192], [128, 384])),
    [(2, 2048, 128), (5, 4096, 384), (2, 8192, 128)],
)


@pytest.mark.parametrize("num_experts,hidden,tokens_pad", MASKED_V2_CASES)
def test_v2_jit_masked_matches_torch(num_experts, hidden, tokens_pad):
    torch.manual_seed(num_experts * 1000 + hidden + tokens_pad)
    x = _input((num_experts, tokens_pad, hidden * 2), torch.bfloat16, True)
    masked_m = torch.randint(
        0, tokens_pad + 1, (num_experts,), device="cuda", dtype=torch.int32
    )
    out_shape = (num_experts, tokens_pad, hidden)

    x_q, x_s = _alloc(out_shape, scale_ue8m0=True)
    per_token_group_quant_8bit_v2(
        x,
        x_q,
        x_s,
        G,
        scale_ue8m0=True,
        fuse_silu_and_mul=True,
        masked_m=masked_m,
    )
    torch.cuda.synchronize()

    _check_quant(x, x_q, x_s, True, True, masked_m)


@pytest.mark.parametrize("hidden", [7168])
def test_v2_flat_offsets_past_int32(hidden):
    """Row-major fp32 UE8M0 scales (the flat v2 path). For rows whose group start
    element is >= 2**31, the fp8 codes and scales must match the same rows
    quantized on their own."""
    # First row with a group starting at element >= 2**31, plus one more row.
    num_tokens = 2**31 // hidden + 2
    need = num_tokens * hidden * 3 + (1 << 30)  # bf16 input + fp8 output + headroom
    if torch.cuda.mem_get_info()[0] < need:
        pytest.skip(f"needs {need / 2**30:.1f} GiB free GPU memory")
    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)

    def quant(a):
        q = torch.empty(a.shape, device="cuda", dtype=fp8_dtype)
        s = torch.empty(a.shape[0], a.shape[1] // G, device="cuda", dtype=torch.float32)
        per_token_group_quant_8bit_v2(a, q, s, G, scale_ue8m0=True)
        return q, s

    x_q, x_s = quant(x)
    tail = 3
    q_ref, s_ref = quant(x[-tail:].clone())
    torch.cuda.synchronize()

    assert torch.equal(x_q[-tail:].view(torch.int8), q_ref.view(torch.int8)), (
        "fp8 codes differ past 2**31 elements"
    )
    assert torch.equal(x_s[-tail:], s_ref), "scales differ past 2**31 elements"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
