import itertools

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.quantization.per_token_group_quant_8bit_v2 import (
    per_token_group_quant_8bit_v2,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-large")

try:
    from sgl_kernel import sgl_per_token_group_quant_8bit  # AOT v2 reference op
except ImportError:
    sgl_per_token_group_quant_8bit = None

if sgl_per_token_group_quant_8bit is None and not torch.cuda.is_available():
    pytest.skip("sgl_kernel AOT reference op is unavailable", allow_module_level=True)
if sgl_per_token_group_quant_8bit is None:
    raise ImportError("sgl_kernel AOT reference op is unavailable")

from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    create_per_token_group_quant_fp8_output_scale,
    fp8_dtype,
    fp8_max,
    fp8_min,
)

G = 128
_AOT_V2_FIXED = None


def _aot_v2_has_fixes() -> bool:
    """Detect whether the installed AOT sgl_kernel wheel includes the v2
    fused-silu and validation fixes (PR builds rebuild AOT; scheduled runs
    may test against a previously released pinned wheel)."""
    global _AOT_V2_FIXED
    if _AOT_V2_FIXED is None:
        x = torch.full((1, 256), 2.0, device="cuda", dtype=torch.bfloat16)
        q = torch.empty((1, 128), device="cuda", dtype=fp8_dtype)
        s = torch.empty((1, 1), device="cuda", dtype=torch.float32)
        sgl_per_token_group_quant_8bit(
            x,
            q,
            s,
            128,
            1e-10,
            float(fp8_min),
            float(fp8_max),
            False,
            True,
            None,
            enable_v2=True,
        )
        # silu(2.0)*2.0/fp8_max ~= 3.52/fp8_max; old AOT skipped SiLU*up -> 2.0/fp8_max.
        _AOT_V2_FIXED = s.item() > 2.5 / float(fp8_max)
    return _AOT_V2_FIXED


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
def test_v2_jit_matches_aot(dtype, num_tokens, hidden, fuse_silu_and_mul, scale_ue8m0):
    """JIT v2 must be bit-exact with the AOT v2 across vanilla/silu and float/ue8m0
    scales (NaiveScheduler)."""
    torch.manual_seed(
        hidden + num_tokens + int(fuse_silu_and_mul) + 7 * int(scale_ue8m0)
    )
    in_hidden = hidden * (2 if fuse_silu_and_mul else 1)
    x = torch.randn(num_tokens, in_hidden, device="cuda", dtype=dtype)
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

    if fuse_silu_and_mul and not scale_ue8m0 and not _aot_v2_has_fixes():
        # Installed pinned sgl_kernel predates the AOT non-UE8M0 SiLU fix;
        # validate the JIT output against PyTorch instead of the buggy wheel.
        act = (
            torch.nn.functional.silu(x[:, :hidden].float()).to(dtype)
            * x[:, hidden:]
        ).float()
        ref_s = (
            act.view(num_tokens, hidden // G, G)
            .abs()
            .amax(dim=-1)
            .clamp(min=1e-10)
            / float(fp8_max)
        )
        torch.testing.assert_close(x_s, ref_s, rtol=1e-2, atol=1e-4)
        return

    q_ref, s_ref = _alloc(out_shape, scale_ue8m0)
    sgl_per_token_group_quant_8bit(
        x,
        q_ref,
        s_ref,
        G,
        1e-10,
        float(fp8_min),
        float(fp8_max),
        scale_ue8m0,
        fuse_silu_and_mul,
        None,
        enable_v2=True,
    )
    torch.cuda.synchronize()

    assert torch.equal(x_q.view(torch.int8), q_ref.view(torch.int8)), "fp8 codes differ"
    assert torch.equal(x_s, s_ref), "scales differ"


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
# (padding left untouched → zeros in both). Compare JIT vs AOT bit-exact.
MASKED_V2_CASES = get_ci_test_range(
    # MaskedLayoutScheduler requires hidden / group_size to be divisible by 16.
    list(itertools.product([2, 5], [2048, 4096, 8192], [128, 384])),
    [(2, 2048, 128), (5, 4096, 384), (2, 8192, 128)],
)


@pytest.mark.parametrize("num_experts,hidden,tokens_pad", MASKED_V2_CASES)
def test_v2_jit_masked_matches_aot(num_experts, hidden, tokens_pad):
    torch.manual_seed(num_experts * 1000 + hidden + tokens_pad)
    x = torch.randn(
        num_experts, tokens_pad, hidden * 2, device="cuda", dtype=torch.bfloat16
    )
    masked_m = torch.randint(
        0, tokens_pad + 1, (num_experts,), device="cuda", dtype=torch.int32
    )
    out_shape = (num_experts, tokens_pad, hidden)

    q_ref, s_ref = _alloc(out_shape, scale_ue8m0=True)
    sgl_per_token_group_quant_8bit(
        x,
        q_ref,
        s_ref,
        G,
        1e-10,
        float(fp8_min),
        float(fp8_max),
        True,
        True,
        masked_m,
        enable_v2=True,
    )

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

    assert torch.equal(x_q.view(torch.int8), q_ref.view(torch.int8)), (
        "masked fp8 differ"
    )
    assert torch.equal(x_s, s_ref), "masked scales differ"


def _ref_ue8m0_exp(amax: torch.Tensor) -> torch.Tensor:
    """Match fast_log2_ceil(amax * (1.0f / fp8_max)) + 127."""
    scaled = (amax * (1.0 / float(fp8_max))).to(torch.float32)
    bits = scaled.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man = bits & ((1 << 23) - 1)
    return exp + (man != 0).to(torch.int32)


@pytest.mark.parametrize("hidden", [512, 1024])
@pytest.mark.parametrize("fuse_silu_and_mul", [False, True])
def test_v2_packed_ue8m0_single_token_and_non_ue8m0_fusion(
    hidden: int, fuse_silu_and_mul: bool
):
    """Verify T=1 packed int32 UE8M0 does not misclassify as row-major FP32 (OOB)
    and that fuse_silu_and_mul is honored for non-UE8M0 FP32 scales."""
    torch.manual_seed(42)
    in_hidden = hidden * (2 if fuse_silu_and_mul else 1)

    # 1. T=1 packed UE8M0 with tight non-TMA strides (1, 1) and sentinel tail.
    x = torch.randn(1, in_hidden, device="cuda", dtype=torch.bfloat16)
    num_groups = hidden // G
    packed_groups = (num_groups + 3) // 4
    sentinel = 0x5A5A5A5A

    if fuse_silu_and_mul:
        act = (
            torch.nn.functional.silu(x[:, :hidden].float()).to(x.dtype)
            * x[:, hidden:]
        ).float()
    else:
        act = x.float()
    amax = act.view(1, num_groups, G).abs().amax(dim=-1).clamp(min=1e-10)
    exp_ref = _ref_ue8m0_exp(amax).reshape(-1)

    backends = ("jit", "aot") if _aot_v2_has_fixes() else ("jit",)
    results = {}
    for backend in backends:
        backing = torch.full(
            (packed_groups + 8,), sentinel, dtype=torch.int32, device="cuda"
        )
        s_packed = backing[:packed_groups].as_strided((1, packed_groups), (1, 1))
        q_packed = torch.empty((1, hidden), device="cuda", dtype=fp8_dtype)
        if backend == "jit":
            per_token_group_quant_8bit_v2(
                x,
                q_packed,
                s_packed,
                G,
                scale_ue8m0=True,
                fuse_silu_and_mul=fuse_silu_and_mul,
            )
        else:
            sgl_per_token_group_quant_8bit(
                x,
                q_packed,
                s_packed,
                G,
                1e-10,
                float(fp8_min),
                float(fp8_max),
                True,
                fuse_silu_and_mul,
                None,
                enable_v2=True,
            )
        torch.cuda.synchronize()
        assert (backing[packed_groups:] == sentinel).all(), (
            f"{backend}: OOB write past packed UE8M0 buffer!"
        )
        got_bytes = (
            s_packed.view(torch.uint8).reshape(-1)[:num_groups].to(torch.int32)
        )
        assert torch.equal(got_bytes, exp_ref)
        results[backend] = (q_packed.view(torch.int8).clone(), s_packed.clone())

    if "aot" in results:
        assert torch.equal(results["jit"][0], results["aot"][0])
        assert torch.equal(results["jit"][1], results["aot"][1])

    # 2. Non-UE8M0 FP32 scales (row-major & col-major) must execute SiLU*up.
    if fuse_silu_and_mul:
        x2 = torch.randn(4, in_hidden, device="cuda", dtype=torch.bfloat16)
        act2 = (
            torch.nn.functional.silu(x2[:, :hidden].float()).to(x2.dtype)
            * x2[:, hidden:]
        ).float()
        ref_s2 = (
            act2.view(4, num_groups, G).abs().amax(dim=-1).clamp(min=1e-10)
            / float(fp8_max)
        )
        for col_major in (False, True):
            q_jit = torch.empty((4, hidden), device="cuda", dtype=fp8_dtype)
            if col_major:
                s_jit = torch.empty(
                    (num_groups, 4), device="cuda", dtype=torch.float32
                ).t()
            else:
                s_jit = torch.empty(
                    (4, num_groups), device="cuda", dtype=torch.float32
                )
            per_token_group_quant_8bit_v2(
                x2, q_jit, s_jit, G, scale_ue8m0=False, fuse_silu_and_mul=True
            )
            torch.testing.assert_close(s_jit, ref_s2, rtol=1e-2, atol=1e-4)

            if _aot_v2_has_fixes():
                q_aot = torch.empty((4, hidden), device="cuda", dtype=fp8_dtype)
                if col_major:
                    s_aot = torch.empty(
                        (num_groups, 4), device="cuda", dtype=torch.float32
                    ).t()
                else:
                    s_aot = torch.empty(
                        (4, num_groups), device="cuda", dtype=torch.float32
                    )
                sgl_per_token_group_quant_8bit(
                    x2,
                    q_aot,
                    s_aot,
                    G,
                    1e-10,
                    float(fp8_min),
                    float(fp8_max),
                    False,
                    True,
                    None,
                    enable_v2=True,
                )
                torch.cuda.synchronize()
                assert torch.equal(q_jit.view(torch.int8), q_aot.view(torch.int8))
                assert torch.equal(s_jit, s_aot)


def test_v2_rejects_mismatched_scale_dtype_layout_and_shapes():
    x = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16)
    q = torch.empty((2, 1024), device="cuda", dtype=fp8_dtype)

    # 1. int32 scales with scale_ue8m0=False
    s_i32_col = torch.empty((2, 2), device="cuda", dtype=torch.int32).t()
    with pytest.raises(ValueError, match="scale_ue8m0=True"):
        per_token_group_quant_8bit_v2(x, q, s_i32_col, G, scale_ue8m0=False)

    # 2. Row-major packed int32 [2, 2] with strides (2, 1) must be rejected
    s_i32_row = torch.empty((2, 2), device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="column-major"):
        per_token_group_quant_8bit_v2(x, q, s_i32_row, G, scale_ue8m0=True)

    # 3. Non-contiguous row-major FP32 view [2, 8] with strides (9, 1) must fail
    s_fp32_padded = torch.empty((2, 9), device="cuda", dtype=torch.float32)[:, :8]
    with pytest.raises(ValueError, match="contiguous"):
        per_token_group_quant_8bit_v2(x, q, s_fp32_padded, G, scale_ue8m0=False)

    # 4. Mismatched leading dimensions (input=[2, 512], output_q=[1, 512])
    x_bad = torch.randn(2, 512, device="cuda", dtype=torch.bfloat16)
    q_bad = torch.empty((1, 512), device="cuda", dtype=fp8_dtype)
    s_bad = torch.empty((1, 1), device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="leading shape"):
        per_token_group_quant_8bit_v2(x_bad, q_bad, s_bad, G, scale_ue8m0=True)

    if _aot_v2_has_fixes():
        with pytest.raises(RuntimeError, match="scale_ue8m0=True"):
            sgl_per_token_group_quant_8bit(
                x,
                q,
                s_i32_col,
                G,
                1e-10,
                float(fp8_min),
                float(fp8_max),
                False,
                False,
                None,
                enable_v2=True,
            )
        with pytest.raises(RuntimeError, match="column-major"):
            sgl_per_token_group_quant_8bit(
                x,
                q,
                s_i32_row,
                G,
                1e-10,
                float(fp8_min),
                float(fp8_max),
                True,
                False,
                None,
                enable_v2=True,
            )
        with pytest.raises(RuntimeError, match="contiguous"):
            sgl_per_token_group_quant_8bit(
                x,
                q,
                s_fp32_padded,
                G,
                1e-10,
                float(fp8_min),
                float(fp8_max),
                False,
                False,
                None,
                enable_v2=True,
            )
        with pytest.raises(RuntimeError, match="leading dim"):
            sgl_per_token_group_quant_8bit(
                x_bad,
                q_bad,
                s_bad,
                G,
                1e-10,
                float(fp8_min),
                float(fp8_max),
                True,
                False,
                None,
                enable_v2=True,
            )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
