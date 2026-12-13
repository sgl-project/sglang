import sys

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.attention.mla_kv_pack_quantize_fp8 import (
    _flat_indices,
    _use_wide_pairs,
    mla_kv_pack_quantize_fp8,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=60, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"

SHAPES = get_ci_test_range(
    [(128, 64, 128), (64, 32, 64)],
    [(128, 64, 128)],
)
NUM_HEADS = get_ci_test_range([8, 16, 32, 64], [16, 32])
BATCH_SIZES = get_ci_test_range(
    [1, 4, 17, 64, 257, 1024, 4096, 16384],
    [1, 64, 1024, 16384],
)


def _ref(k_nope, k_pe, v, k_scale_inv, v_scale_inv, fp8_dtype):
    s, h, qk_nope = k_nope.shape
    qk_rope = k_pe.shape[-1]
    if k_pe.dim() == 3:
        k_pe = k_pe.squeeze(1)

    k_bf16 = torch.empty(
        (s, h, qk_nope + qk_rope), dtype=k_nope.dtype, device=k_nope.device
    )
    k_bf16[..., :qk_nope] = k_nope
    k_bf16[..., qk_nope:] = k_pe.unsqueeze(1).expand(-1, h, -1)

    k_fp8 = (k_bf16.float() * k_scale_inv).to(fp8_dtype)
    v_fp8 = (v.float() * v_scale_inv).to(fp8_dtype)
    return k_fp8, v_fp8


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("batch_size", BATCH_SIZES)
def test_correctness(dtype, shape, num_heads, batch_size):
    qk_nope, qk_rope, v_head = shape

    torch.manual_seed(0)
    k_nope = torch.randn((batch_size, num_heads, qk_nope), dtype=dtype, device=DEVICE)
    k_pe = torch.randn((batch_size, 1, qk_rope), dtype=dtype, device=DEVICE)
    v = torch.randn((batch_size, num_heads, v_head), dtype=dtype, device=DEVICE)

    k_scale_inv = 0.7
    v_scale_inv = 1.3

    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(
        k_nope, k_pe, v, k_scale_inv=k_scale_inv, v_scale_inv=v_scale_inv
    )

    k_ref, v_ref = _ref(k_nope, k_pe, v, k_scale_inv, v_scale_inv, torch.float8_e4m3fn)

    torch.testing.assert_close(k_fp8.float(), k_ref.float(), rtol=1e-2, atol=0.5)
    torch.testing.assert_close(v_fp8.float(), v_ref.float(), rtol=1e-2, atol=0.5)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_strided_inputs(dtype):
    s, h = 16, 32
    qk_nope, qk_rope, v_head = 128, 64, 128

    full = torch.randn(
        (s, h, qk_nope * 2), dtype=dtype, device=DEVICE, requires_grad=False
    )
    k_nope = full[..., qk_nope:]
    assert k_nope.stride(-1) == 1

    k_pe = torch.randn((s, 1, qk_rope), dtype=dtype, device=DEVICE)
    v = torch.randn((s, h, v_head), dtype=dtype, device=DEVICE)

    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(k_nope, k_pe, v)
    k_ref, v_ref = _ref(k_nope, k_pe, v, 1.0, 1.0, torch.float8_e4m3fn)
    torch.testing.assert_close(k_fp8.float(), k_ref.float(), rtol=1e-2, atol=0.5)
    torch.testing.assert_close(v_fp8.float(), v_ref.float(), rtol=1e-2, atol=0.5)


def test_kpe_2d_accepted():
    s, h = 8, 16
    qk_nope, qk_rope, v_head = 128, 64, 128
    dtype = torch.bfloat16

    k_nope = torch.randn((s, h, qk_nope), dtype=dtype, device=DEVICE)
    k_pe = torch.randn((s, qk_rope), dtype=dtype, device=DEVICE)
    v = torch.randn((s, h, v_head), dtype=dtype, device=DEVICE)

    k_fp8, v_fp8 = mla_kv_pack_quantize_fp8(k_nope, k_pe, v)
    k_ref, v_ref = _ref(k_nope, k_pe.unsqueeze(1), v, 1.0, 1.0, torch.float8_e4m3fn)
    torch.testing.assert_close(k_fp8.float(), k_ref.float(), rtol=1e-2, atol=0.5)
    torch.testing.assert_close(v_fp8.float(), v_ref.float(), rtol=1e-2, atol=0.5)


def _guarded_storage(size, dtype):
    required = size * dtype.itemsize + (512 << 20)
    if torch.cuda.mem_get_info()[0] < required:
        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] < required:
            pytest.skip("Insufficient free memory for guarded large-stride storage")
    return torch.empty(size, device=DEVICE, dtype=dtype)


@pytest.mark.parametrize("s", [3, 17], ids=["v0", "v1_flat"])
@pytest.mark.parametrize("axis", ["token", "head"])
@pytest.mark.parametrize("large_input", [True, False], ids=["inputs", "outputs"])
def test_large_strides(s, axis, large_input):
    # Put the last token or head at element offset 2**31. Leave room *before*
    # the view so a signed wrap reads zeros or corrupts the guard, safely.
    h, width = 3, 128 + 64 + 128
    dtype = torch.bfloat16 if large_input else torch.float8_e4m3fn
    guard_size = max(s, h) * width
    storage = _guarded_storage((1 << 32) + guard_size, dtype)
    guard = storage[:guard_size].zero_()
    if axis == "token":
        strides = ((1 << 31) // (s - 1), width, 1)
    else:
        strides = (width, (1 << 31) // (h - 1), 1)
    view = storage.as_strided((s, h, width), strides, storage_offset=1 << 31)

    # Share one backing allocation across all three inputs or both outputs.
    data = torch.randint(1, 9, (s, h, width), device=DEVICE, dtype=torch.bfloat16)
    k_nope, k_pe, v_in = data[..., :128], data[:, :1, 128:192], data[..., 192:]
    k_ref, v_ref = _ref(k_nope, k_pe, v_in, 1.0, 1.0, torch.float8_e4m3fn)
    if large_input:
        view.copy_(data)
        k, v = mla_kv_pack_quantize_fp8(
            view[..., :128], view[:, :1, 128:192], view[..., 192:]
        )
    else:
        view.zero_()
        k, v = view[..., :192], view[..., 192:]
        mla_kv_pack_quantize_fp8(k_nope, k_pe, v_in, k_out=k, v_out=v)

    assert guard.view(torch.uint8).count_nonzero().item() == 0
    for actual, expected in ((k, k_ref), (v, v_ref)):
        torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8))


@triton.jit
def _probe_flat_indices(out, pid, s, h, BLOCK: tl.constexpr, WIDE_PAIRS: tl.constexpr):
    # Exercise one block of the production indexing code without allocating
    # billions of KV rows or launching the preceding blocks.
    t_idx, h_idx, mask = _flat_indices(pid, s, h, BLOCK, WIDE_PAIRS)
    lane = tl.arange(0, BLOCK)
    tl.store(out + lane, t_idx)
    tl.store(out + BLOCK + lane, h_idx)
    tl.store(out + 2 * BLOCK + lane, mask.to(tl.int64))


@pytest.mark.parametrize(
    "s,h,pid",
    [
        ((1 << 31) // 3, 3, (1 << 27) - 1),  # Narrow path with a partial block.
        (1 << 24, 128, 0),  # total == 2**31 must not mask the first block.
        ((1 << 31) // 3 + 1, 3, 1 << 27),  # First pair == 2**31, one valid lane.
    ],
)
def test_flat_indices(s, h, pid):
    block = 16
    out = torch.empty((3, block), dtype=torch.int64, device=DEVICE)
    _probe_flat_indices[(1,)](out, pid, s, h, block, _use_wide_pairs(s * h))
    pairs = torch.arange(block, dtype=torch.int64) + pid * block
    expected = torch.stack((pairs // h, pairs % h, pairs < s * h))
    torch.testing.assert_close(out.cpu(), expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
