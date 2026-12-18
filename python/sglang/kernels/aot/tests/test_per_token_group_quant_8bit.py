import itertools
import sys

import pytest
import torch
from sgl_kernel.test_utils import (
    assert_all_close_or_tiny_diff,
    create_per_token_group_quant_test_data,
)

from sglang.srt.utils import is_hip
from sglang.test.kernels.per_token_group_quant import (
    sglang_per_token_group_quant_8bit,
    triton_per_token_group_quant_8bit,
)

_is_hip = is_hip()
fp8_type_ = torch.float8_e4m3fnuz if _is_hip else torch.float8_e4m3fn

_ROW_MAJOR = dict(
    column_major_scales=False,
    scale_tma_aligned=False,
    scale_ue8m0=False,
    fuse_silu_and_mul=False,
    masked_layout_mode=None,
)
_COLUMN_MAJOR_FLAGS = [
    dict(
        column_major_scales=True,
        scale_tma_aligned=False,
        scale_ue8m0=False,
        fuse_silu_and_mul=False,
        masked_layout_mode=None,
    ),
    dict(
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=False,
        fuse_silu_and_mul=False,
        masked_layout_mode=None,
    ),
    dict(
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
        fuse_silu_and_mul=False,
        masked_layout_mode=None,
    ),
]


def _supported(group_size, dst_dtype, flags):
    # int8 has no column-major scale layout; UE8M0 scales are only built for group 128.
    if dst_dtype == torch.int8 and flags["column_major_scales"]:
        return False
    return not flags["scale_ue8m0"] or group_size == 128


configs = [
    config
    for config in itertools.product(
        [1, 4, 127, 4096],  # num_tokens
        [128, 384, 1664, 7168],  # hidden_dim
        [16, 32, 64, 128],  # group_size
        [None],  # num_ranks
        [fp8_type_, torch.int8],  # dtype
        [_ROW_MAJOR, *_COLUMN_MAJOR_FLAGS],
    )
    if _supported(config[2], config[4], config[5])
] + list(
    itertools.product(
        [1, 4 * 8, 768 * 8],
        # TODO support more
        [2048],
        [128],
        [8, 16, 32, 48],
        [fp8_type_],
        [
            dict(
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
                fuse_silu_and_mul=True,
                masked_layout_mode=None,
            ),
            dict(
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
                fuse_silu_and_mul=True,
                masked_layout_mode="balanced",
            ),
            dict(
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
                fuse_silu_and_mul=True,
                masked_layout_mode="imbalanced",
            ),
            dict(
                column_major_scales=True,
                scale_tma_aligned=True,
                scale_ue8m0=True,
                fuse_silu_and_mul=True,
                masked_layout_mode="extreme",
            ),
        ],
    )
)


@pytest.mark.parametrize(
    "num_tokens, hidden_dim, group_size, num_ranks, dst_dtype, flags", configs
)
def test_per_token_group_quant_with_column_major(
    num_tokens,
    hidden_dim,
    group_size,
    num_ranks,
    dst_dtype,
    flags,
):
    print(
        f"{num_tokens=} {hidden_dim=} {group_size=} {num_ranks=} {dst_dtype=} {flags=}"
    )

    arch_major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
    if flags["scale_ue8m0"] and (arch_major <= 9):
        pytest.skip("Only Blackwell need ue8m0 fusion")

    x, masked_m = create_per_token_group_quant_test_data(
        num_tokens=num_tokens, hidden_dim=hidden_dim, num_ranks=num_ranks, flags=flags
    )

    execute_kwargs = dict(
        x=x,
        masked_m=masked_m,
        group_size=group_size,
        eps=1e-10,
        dst_dtype=dst_dtype,
        **{k: v for k, v in flags.items() if k not in ["masked_layout_mode"]},
    )

    def _postprocess(x_q, x_s):
        if masked_m is not None:
            print(f"Mask tokens after {masked_m} to be zero")
            for i in range(len(masked_m)):
                x_q[i, masked_m[i] :, :] = 0
                x_s[i, masked_m[i] :, :] = 0
        return x_q, x_s

    x_q_triton, x_s_triton = _postprocess(
        *triton_per_token_group_quant_8bit(**execute_kwargs)
    )
    x_q_sglang, x_s_sglang = _postprocess(
        *sglang_per_token_group_quant_8bit(**execute_kwargs)
    )

    try:
        assert_all_close_or_tiny_diff(x_q_triton, x_q_sglang)
        torch.testing.assert_close(
            x_s_triton.contiguous(),
            x_s_sglang.contiguous(),
            rtol=1e-3,
            atol=1e-5,
            msg=lambda message: message + f" {x_s_triton=} {x_s_sglang=}",
        )
    except AssertionError:
        print(
            f"{x.shape=} {x_q_triton.shape=} {x_s_triton.shape=} {x_q_sglang.shape=} {x_s_sglang.shape=}"
        )
        print(f"{x=}")
        print(f"{masked_m=}")
        print(f"{x_q_triton=}")
        print(f"{x_s_triton=}")
        print(f"{x_q_sglang=}")
        print(f"{x_s_sglang=}")

        raise


def test_int8_oracle_rejects_magnitude_error():
    """The int8 comparison must fail when the two quantized outputs differ by 2 or more."""
    a = torch.tensor([10, -20, 30, 127], dtype=torch.int8)
    absmax_step = torch.tensor([10, -20, 30, 126], dtype=torch.int8)
    assert_all_close_or_tiny_diff(a, absmax_step)
    magnitude_error = torch.tensor([10, -20, 35, 127], dtype=torch.int8)
    with pytest.raises(AssertionError):
        assert_all_close_or_tiny_diff(a, magnitude_error)


def test_ue8m0_exact_exponent_bytes():
    """UE8M0 scale bytes must match IEEE-754 ceil(log2(max(amax/448, 1e-10))) + 127
    across scales < 1, == 1, > 1, exact powers of two, and zero groups."""
    arch_major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
    if arch_major < 9:
        pytest.skip("Requires SM90+ for UE8M0 FP8 group quantization")

    # Values chosen so amax / 448 spans < 1 (e.g. 3/448 -> 2^-7 -> byte 120),
    # exact power-of-two (448 * 2^-4 = 28 -> byte 123, 448 -> byte 127, 896 -> byte 128),
    # and all-zero (clamped to 1e-10 -> 2^-33 -> byte 94).
    group_size = 128
    vals = [3.0, 28.0, 448.0, 896.0, 0.0, 1.0, 100.0, 1000.0]
    x = torch.zeros((len(vals), group_size), dtype=torch.bfloat16, device="cuda")
    for i, v in enumerate(vals):
        x[i, 0] = v

    x_q_ref, x_s_ref = triton_per_token_group_quant_8bit(
        x=x,
        masked_m=None,
        group_size=group_size,
        eps=1e-10,
        dst_dtype=torch.float8_e4m3fn,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    x_q_aot, x_s_aot = sglang_per_token_group_quant_8bit(
        x=x,
        masked_m=None,
        group_size=group_size,
        eps=1e-10,
        dst_dtype=torch.float8_e4m3fn,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    assert torch.equal(x_s_aot.view(torch.uint8), x_s_ref.view(torch.uint8))
    assert_all_close_or_tiny_diff(x_q_ref, x_q_aot)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
