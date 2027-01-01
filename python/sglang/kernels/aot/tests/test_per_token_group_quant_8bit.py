import itertools
import sys

import pytest
import sgl_kernel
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


def test_group_size_zero_raises_instead_of_sigfpe():
    """group_size == 0 is rejected before the host launcher divides by it.

    fp8 and int8 share sgl_per_token_group_quant_8bit. enable_v2 hits the v2
    launcher, whose divisibility check is itself a modulo by group_size.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    import sgl_kernel

    x = torch.randn(8, 256, dtype=torch.float16, device="cuda")
    scale = torch.empty(8, 2, dtype=torch.float32, device="cuda")
    cases = [
        (
            sgl_kernel.sgl_per_token_group_quant_fp8,
            torch.empty(8, 256, dtype=torch.float8_e4m3fn, device="cuda"),
            {},
        ),
        (
            sgl_kernel.sgl_per_token_group_quant_int8,
            torch.empty(8, 256, dtype=torch.int8, device="cuda"),
            {},
        ),
        (
            sgl_kernel.sgl_per_token_group_quant_8bit,
            torch.empty(8, 256, dtype=torch.float8_e4m3fn, device="cuda"),
            {"enable_v2": True},
        ),
    ]
    for quantize, output_q, extra in cases:
        with pytest.raises(RuntimeError, match="group_size must be positive"):
            quantize(x, output_q, scale, 0, 1e-10, -448.0, 448.0, **extra)


def test_positive_group_size_still_quantizes():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    import sgl_kernel

    x = torch.randn(8, 256, dtype=torch.float16, device="cuda")
    output_q = torch.empty(8, 256, dtype=torch.float8_e4m3fn, device="cuda")
    scale = torch.empty(8, 2, dtype=torch.float32, device="cuda")
    sgl_kernel.sgl_per_token_group_quant_fp8(
        x, output_q, scale, 128, 1e-10, -448.0, 448.0
    )
    assert torch.isfinite(scale).all()


def test_int8_oracle_rejects_magnitude_error():
    """The int8 comparison must fail when the two quantized outputs differ by 2 or more."""
    a = torch.tensor([10, -20, 30, 127], dtype=torch.int8)
    absmax_step = torch.tensor([10, -20, 30, 126], dtype=torch.int8)
    assert_all_close_or_tiny_diff(a, absmax_step)
    magnitude_error = torch.tensor([10, -20, 35, 127], dtype=torch.int8)
    with pytest.raises(AssertionError):
        assert_all_close_or_tiny_diff(a, magnitude_error)


@pytest.mark.skipif(
    not hasattr(sgl_kernel, "sgl_per_token_group_quant_8bit"),
    reason="This wheel does not build native sgl_per_token_group_quant_8bit",
)
def test_group_quant_empty_batch_and_unaligned_offset_view():
    """Verify empty batch and unaligned offset-view guards (#56568)."""
    dev = "cuda"
    bf16 = torch.bfloat16

    # sgl_per_token_group_quant_8bit (legacy v1 kernel): empty batch
    sgl_kernel.sgl_per_token_group_quant_8bit(
        torch.empty((0, 512), device=dev, dtype=bf16),
        torch.empty((0, 512), device=dev, dtype=torch.float8_e4m3fn),
        torch.empty((0, 4), device=dev, dtype=torch.float32),
        128,
        1e-10,
        -448.0,
        448.0,
        enable_v2=False,
    )

    # sgl_per_token_group_quant_8bit (legacy v1 kernel): unaligned offset view
    storage = torch.randn(4 * 512 + 1, device=dev, dtype=bf16)
    unaligned_x = storage[1:].view(4, 512)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        sgl_kernel.sgl_per_token_group_quant_8bit(
            unaligned_x,
            torch.empty((4, 512), device=dev, dtype=torch.float8_e4m3fn),
            torch.empty((4, 4), device=dev, dtype=torch.float32),
            128,
            1e-10,
            -448.0,
            448.0,
            enable_v2=False,
        )

    assert (torch.ones(16, device=dev) * 2).sum().item() == 32.0
    torch.cuda.synchronize()


def test_moe_sum_empty_batch():
    """An empty batch must return without a sticky CUDA error (#56568)."""
    dev = "cuda"
    bf16 = torch.bfloat16
    sgl_kernel.moe_sum(
        torch.empty((0, 2, 256), device=dev, dtype=bf16),
        torch.empty((0, 256), device=dev, dtype=bf16),
    )

    assert (torch.ones(16, device=dev) * 2).sum().item() == 32.0
    torch.cuda.synchronize()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
