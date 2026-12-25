import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.kvcache.mla_buffer import (
    dequantize_nvfp4_ds_mla,
    set_mla_kv_buffer_dcp_sharded_triton,
    set_mla_kv_buffer_naive,
    set_mla_kv_buffer_nvfp4_ds_mla_triton,
    set_mla_kv_buffer_triton,
    set_mla_kv_buffer_triton_fp8_quant,
    set_mla_kv_scale_buffer_triton,
)
from sglang.kernels.ops.kvcache.set_mla_kv_buffer import (
    can_use_set_mla_kv_buffer,
    set_mla_kv_buffer,
)
from sglang.kernels.ops.quantization.fp8_kernel import saturate_to_fp8_range
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.nvfp4_ds_mla_reference import quantize_nvfp4_ds_mla_reference

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"
CACHE_SIZE = 4096
TRITON_NOPE_DIM = 128
TRITON_ROPE_DIM = 64
CUDA_TMA_ONLY = pytest.mark.skipif(
    torch.version.hip is not None,
    reason="The TMA bulk-store kernel requires CUDA SM90+",
)

# (nope_dim, rope_dim) pairs: standard MLA, MLA scale buffer, FP8 nope-extended layout.
SHAPES = get_ci_test_range(
    [(512, 64), (512, 32), (256, 64), (128, 64), (528, 64)],
    [(512, 64), (528, 64)],
)
BATCH_SIZES = get_ci_test_range([1, 7, 64, 257, 1024], [1, 64, 1024])


def _ref(kv_buffer, loc, cache_k_nope, cache_k_rope):
    nope_dim = cache_k_nope.shape[-1]
    n_loc = loc.shape[0]
    src_nope = cache_k_nope.reshape(n_loc, -1)
    src_rope = cache_k_rope.reshape(n_loc, -1)
    kv_view = kv_buffer.view(kv_buffer.shape[0], -1)
    kv_view[loc.long(), :nope_dim] = src_nope
    kv_view[loc.long(), nope_dim : nope_dim + src_rope.shape[-1]] = src_rope


def _check_random_write(batch_size, shape, dtype, loc_dtype=None):
    nope_dim, rope_dim = shape

    def random_tensor(rows, width):
        size = (rows, 1, width)
        if dtype == torch.uint8:
            return torch.randint(0, 256, size, dtype=dtype, device=DEVICE)
        return torch.randn(size, dtype=dtype, device=DEVICE)

    cache_k_nope = random_tensor(batch_size, nope_dim)
    cache_k_rope = random_tensor(batch_size, rope_dim)
    kv_buffer = random_tensor(CACHE_SIZE, nope_dim + rope_dim)
    kv_ref = kv_buffer.clone()
    loc = torch.randperm(CACHE_SIZE - 1, device=DEVICE)[:batch_size] + 1
    if loc_dtype is not None:
        loc = loc.to(loc_dtype)

    set_mla_kv_buffer(kv_buffer, loc, cache_k_nope, cache_k_rope)
    _ref(kv_ref, loc, cache_k_nope, cache_k_rope)
    assert torch.equal(kv_buffer, kv_ref)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_correctness(dtype, shape, batch_size):
    _check_random_write(batch_size, shape, dtype)


@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_loc_dtypes(loc_dtype):
    _check_random_write(128, (512, 64), torch.bfloat16, loc_dtype)


@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_uint8_byte_layout():
    """FP8 DSA byte-layout: cache_k_nope is uint8 with [fp8(512) | scales(16)] = 528,
    cache_k_rope is uint8 [128]; total payload = 656 bytes."""
    _check_random_write(64, (528, 128), torch.uint8)


@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_empty_loc():
    nope_dim, rope_dim = 512, 64
    dtype = torch.bfloat16
    cache_k_nope = torch.empty((0, 1, nope_dim), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.empty((0, 1, rope_dim), dtype=dtype, device=DEVICE)
    kv_buffer = torch.randn(
        (CACHE_SIZE, 1, nope_dim + rope_dim), dtype=dtype, device=DEVICE
    )
    kv_before = kv_buffer.clone()

    loc = torch.empty((0,), dtype=torch.int64, device=DEVICE)
    set_mla_kv_buffer(kv_buffer, loc, cache_k_nope, cache_k_rope)

    assert torch.equal(kv_buffer, kv_before)


def _write_around_reserved_slot(
    kernel, nope_dim, rope_dim, loc_dtype, dtype=torch.bfloat16
):
    cache_k_nope = torch.randn((4, 1, nope_dim), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.randn((4, 1, rope_dim), dtype=dtype, device=DEVICE)
    cache_k_nope[[0, 2]] = torch.nan
    cache_k_rope[[0, 2]] = torch.nan
    kv_buffer = torch.randn(
        (CACHE_SIZE, 1, nope_dim + rope_dim), dtype=dtype, device=DEVICE
    )
    reserved_before = kv_buffer[0].clone()
    loc = torch.tensor([0, 7, 0, 9], dtype=loc_dtype, device=DEVICE)

    kernel(kv_buffer, loc, cache_k_nope, cache_k_rope)
    torch.testing.assert_close(kv_buffer[0], reserved_before, rtol=0.0, atol=0.0)
    return kv_buffer, cache_k_nope, cache_k_rope


def _write_zero_slot(kernel, nope_dim, rope_dim):
    dtype = torch.bfloat16
    cache_k_nope = torch.randn((1, 1, nope_dim), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.randn((1, 1, rope_dim), dtype=dtype, device=DEVICE)
    kv_buffer = torch.randn(
        (CACHE_SIZE, 1, nope_dim + rope_dim), dtype=dtype, device=DEVICE
    )
    loc = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    kernel(kv_buffer, loc, cache_k_nope, cache_k_rope, reserved_skip_index=-1)
    return kv_buffer, cache_k_nope, cache_k_rope


@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_reserved_skip_index(loc_dtype):
    nope_dim = 512
    kv_buffer, cache_k_nope, cache_k_rope = _write_around_reserved_slot(
        set_mla_kv_buffer, nope_dim, 64, loc_dtype
    )
    for slot, row in ((7, 1), (9, 3)):
        torch.testing.assert_close(
            kv_buffer[slot, 0, :nope_dim], cache_k_nope[row, 0], rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            kv_buffer[slot, 0, nope_dim:], cache_k_rope[row, 0], rtol=0.0, atol=0.0
        )


@CUDA_TMA_ONLY
def test_set_mla_kv_buffer_zero_index_can_be_written_when_skip_disabled():
    nope_dim = 512
    kv_buffer, cache_k_nope, cache_k_rope = _write_zero_slot(
        set_mla_kv_buffer, nope_dim, 64
    )
    torch.testing.assert_close(
        kv_buffer[0, 0, :nope_dim], cache_k_nope[0, 0], rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        kv_buffer[0, 0, nope_dim:], cache_k_rope[0, 0], rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize("rope_dim", [TRITON_ROPE_DIM, 0])
@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
def test_set_mla_kv_buffer_triton_reserved_skip_index(loc_dtype, rope_dim):
    kv_buffer, cache_k_nope, cache_k_rope = _write_around_reserved_slot(
        set_mla_kv_buffer_triton, TRITON_NOPE_DIM, rope_dim, loc_dtype
    )
    for slot, row in ((7, 1), (9, 3)):
        torch.testing.assert_close(
            kv_buffer[slot, 0],
            torch.cat((cache_k_nope[row, 0], cache_k_rope[row, 0])),
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.parametrize("rope_dim", [TRITON_ROPE_DIM, 0])
def test_set_mla_kv_buffer_triton_zero_index_can_be_written_when_skip_disabled(
    rope_dim,
):
    kv_buffer, cache_k_nope, cache_k_rope = _write_zero_slot(
        set_mla_kv_buffer_triton, TRITON_NOPE_DIM, rope_dim
    )
    torch.testing.assert_close(
        kv_buffer[0, 0],
        torch.cat((cache_k_nope[0, 0], cache_k_rope[0, 0])),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("dcp_world_size", [1, 2, 4, 8])
@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("reserved_skip_index", [0, 3, -1])
@pytest.mark.parametrize("empty_rope", [False, True])
def test_set_mla_kv_buffer_norope_dcp(
    dcp_world_size, loc_dtype, reserved_skip_index, empty_rope
):
    local_rows = 16
    virtual_rows = local_rows * dcp_world_size
    loc = torch.tensor(
        [*range(8), *range(virtual_rows - dcp_world_size, virtual_rows)],
        dtype=loc_dtype,
        device=DEVICE,
    )
    nope = torch.randn(
        (loc.numel(), 1, TRITON_NOPE_DIM), dtype=torch.bfloat16, device=DEVICE
    )
    rope = nope[..., :0] if empty_rope else None

    for rank in range(dcp_world_size):
        # Prefill the local view and guard tail so any skipped or raw virtual write fails parity.
        actual = torch.randn(
            (virtual_rows, 1, TRITON_NOPE_DIM), dtype=torch.bfloat16, device=DEVICE
        )
        expected = actual.clone()
        set_mla_kv_buffer_naive(
            expected[:local_rows],
            loc,
            nope,
            rope,
            reserved_skip_index=reserved_skip_index,
            dcp_world_size=dcp_world_size,
            dcp_rank=rank,
        )
        with patch("sglang.kernels.ops.kvcache.mla_buffer.get_parallel") as parallel:
            parallel.return_value.attn_dcp_size = dcp_world_size
            parallel.return_value.attn_dcp_rank = rank
            set_mla_kv_buffer_dcp_sharded_triton(
                actual[:local_rows],
                loc,
                nope,
                rope,
                reserved_skip_index=reserved_skip_index,
            )
        assert torch.equal(actual, expected), f"{rank=}"


@pytest.mark.parametrize("empty_rope", [False, True])
def test_set_mla_kv_buffer_norope_dcp_no_write(empty_rope):
    local_rows = 16
    dcp_world_size = 4
    actual = torch.randn(
        (local_rows * dcp_world_size, 1, TRITON_NOPE_DIM),
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    expected = actual.clone()

    # Foreign-only virtual slots (none owned by rank 1) and empty loc must leave buffer untouched.
    foreign_loc = torch.tensor([0, 4, 8, 60], dtype=torch.int32, device=DEVICE)
    foreign_nope = torch.randn(
        (foreign_loc.numel(), 1, TRITON_NOPE_DIM), dtype=torch.bfloat16, device=DEVICE
    )
    empty_loc = torch.empty((0,), dtype=torch.int32, device=DEVICE)
    empty_nope = torch.empty(
        (0, 1, TRITON_NOPE_DIM), dtype=torch.bfloat16, device=DEVICE
    )

    with patch("sglang.kernels.ops.kvcache.mla_buffer.get_parallel") as parallel:
        parallel.return_value.attn_dcp_size = dcp_world_size
        parallel.return_value.attn_dcp_rank = 1
        set_mla_kv_buffer_dcp_sharded_triton(
            actual[:local_rows],
            foreign_loc,
            foreign_nope,
            foreign_nope[..., :0] if empty_rope else None,
        )
        set_mla_kv_buffer_dcp_sharded_triton(
            actual[:local_rows],
            empty_loc,
            empty_nope,
            empty_nope[..., :0] if empty_rope else None,
        )
    assert torch.equal(actual, expected)


def test_set_mla_kv_buffer_triton_fp8_quant_reserved_skip_index():
    fp8_dtype = torch.float8_e4m3fnuz if torch.version.hip else torch.float8_e4m3fn
    cache_k_nope = torch.randn(
        (4, 1, TRITON_NOPE_DIM), dtype=torch.bfloat16, device=DEVICE
    )
    cache_k_rope = torch.randn(
        (4, 1, TRITON_ROPE_DIM), dtype=torch.bfloat16, device=DEVICE
    )
    cache_k_nope[[0, 2]] = torch.nan
    cache_k_rope[[0, 2]] = torch.nan
    kv_buffer = torch.randint(
        0,
        256,
        (CACHE_SIZE, 1, TRITON_NOPE_DIM + TRITON_ROPE_DIM),
        dtype=torch.uint8,
        device=DEVICE,
    )
    reserved_before = kv_buffer[0].clone()
    loc = torch.tensor([0, 7, 0, 9], dtype=torch.int64, device=DEVICE)

    set_mla_kv_buffer_triton_fp8_quant(
        kv_buffer,
        loc,
        cache_k_nope,
        cache_k_rope,
        fp8_dtype,
    )

    torch.testing.assert_close(kv_buffer[0], reserved_before, rtol=0.0, atol=0.0)
    expected = torch.cat((cache_k_nope[1, 0], cache_k_rope[1, 0])).to(fp8_dtype)
    torch.testing.assert_close(
        kv_buffer[7, 0], expected.view(torch.uint8), rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize("dcp_rank", range(4))
def test_set_mla_kv_buffer_triton_fp8_quant_dcp_owner_rows(dcp_rank):
    dcp_world_size = 4
    fp8_dtype = torch.float8_e4m3fnuz if torch.version.hip else torch.float8_e4m3fn
    # DCP-widened locs: every residue, the reserved slot 0 (owned by rank 0),
    # and the last widened slot.
    loc = torch.tensor(
        [0, 1, 2, 3, 4, 7, 9, 14, 4 * CACHE_SIZE - 1],
        dtype=torch.int64,
        device=DEVICE,
    )
    cache_k_nope = torch.randn(
        (loc.numel(), 1, TRITON_NOPE_DIM), dtype=torch.bfloat16, device=DEVICE
    )
    cache_k_rope = torch.randn(
        (loc.numel(), 1, TRITON_ROPE_DIM), dtype=torch.bfloat16, device=DEVICE
    )
    kv_buffer = torch.randint(
        0,
        256,
        (CACHE_SIZE, 1, TRITON_NOPE_DIM + TRITON_ROPE_DIM),
        dtype=torch.uint8,
        device=DEVICE,
    )
    expected = kv_buffer.clone()
    owned = (loc % dcp_world_size == dcp_rank) & (loc != 0)
    rows = torch.cat((cache_k_nope[:, 0], cache_k_rope[:, 0]), dim=-1)
    expected[loc[owned] // dcp_world_size, 0] = (
        rows[owned].to(fp8_dtype).view(torch.uint8)
    )

    set_mla_kv_buffer_triton_fp8_quant(
        kv_buffer,
        loc,
        cache_k_nope,
        cache_k_rope,
        fp8_dtype,
        dcp_world_size=dcp_world_size,
        dcp_rank=dcp_rank,
    )

    torch.testing.assert_close(kv_buffer, expected, rtol=0.0, atol=0.0)


@pytest.mark.skipif(
    torch.version.hip is None, reason="pins the ROCm fp8 cast-on-write bytes"
)
@pytest.mark.parametrize(
    "fp8_dtype", [torch.float8_e4m3fn, torch.float8_e4m3fnuz], ids=["fn", "fnuz"]
)
def test_fp8_combined_rows_saturate_and_write_slot_zero(fp8_dtype):
    """Combined draft rows include slot zero and saturate out-of-range BF16 values."""
    width = TRITON_NOPE_DIM + TRITON_ROPE_DIM
    rows = torch.linspace(-5, 5, 2 * width, device=DEVICE, dtype=torch.bfloat16).view(
        2, width
    )
    rows[0, :6] = torch.tensor(
        [float("inf"), -float("inf"), 240, -256, 448, -480], device=DEVICE
    )
    loc = torch.tensor([0, 2], device=DEVICE)
    actual = torch.zeros(3, 1, width, dtype=torch.uint8, device=DEVICE)
    set_mla_kv_buffer_triton_fp8_quant(
        actual.view(fp8_dtype),
        loc,
        rows[:, :TRITON_NOPE_DIM],
        rows[:, TRITON_NOPE_DIM:],
        fp8_dtype,
        reserved_skip_index=-1,
    )
    expected = torch.zeros_like(actual)
    values = saturate_to_fp8_range(rows, fp8_dtype)
    expected[loc, 0] = values.to(fp8_dtype).view(torch.uint8)
    if fp8_dtype == torch.float8_e4m3fnuz:
        # FNUZ maps both infinities to NaN.
        expected[0, 0, :2] = 0x80
    assert torch.equal(actual, expected)


def test_set_mla_kv_scale_buffer_triton_reserved_skip_index():
    kv_buffer, cache_k_nope, cache_k_rope = _write_around_reserved_slot(
        set_mla_kv_scale_buffer_triton, 16, 4, torch.int64, dtype=torch.float32
    )
    torch.testing.assert_close(
        kv_buffer[7, 0],
        torch.cat((cache_k_nope[1, 0], cache_k_rope[1, 0])),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("rope_dim", [TRITON_ROPE_DIM, 0])
def test_set_mla_kv_buffer_naive_matches_triton(rope_dim):
    """The torch-native scatter backs supports_triton=False platforms.

    It is never exercised on a Triton-capable device, so only an equivalence
    check keeps it from drifting: a loc layout change that updates the kernel
    and not the fallback would otherwise corrupt KV on those platforms alone.
    """
    dtype = torch.bfloat16
    n_loc = 6
    cache_k_nope = torch.randn((n_loc, 1, TRITON_NOPE_DIM), dtype=dtype, device=DEVICE)
    cache_k_rope = torch.randn((n_loc, 1, rope_dim), dtype=dtype, device=DEVICE)
    # Index 0 is the default reserved skip slot. Locs stay distinct: a repeated
    # loc races in both paths, so the winner is not defined to compare.
    loc = torch.tensor([0, 7, 3, 9, 5, 11], dtype=torch.int64, device=DEVICE)

    shape = (CACHE_SIZE, 1, TRITON_NOPE_DIM + rope_dim)
    reference = torch.randn(shape, dtype=dtype, device=DEVICE)
    from_naive = reference.clone()

    set_mla_kv_buffer_triton(reference, loc, cache_k_nope, cache_k_rope)
    set_mla_kv_buffer_naive(
        from_naive,
        loc,
        cache_k_nope,
        cache_k_rope,
        reserved_skip_index=0,
        dcp_world_size=1,
        dcp_rank=0,
    )

    torch.testing.assert_close(from_naive, reference, rtol=0.0, atol=0.0)


CUDA_FP8_ONLY = pytest.mark.skipif(
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() < (8, 9),
    reason="The nvfp4_ds_mla writer converts to E4M3 (CUDA SM89+)",
)
NVFP4_ROW_BYTES = 352
_SENTINEL = 0xAB


def _nvfp4_latents(n: int, dtype: torch.dtype):
    """Heavy-tailed latents (per-channel gains, outlier channels), plus an
    all-zero token and a token below the 2^-9 block-scale floor."""
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    gains = torch.exp(torch.randn(512, device=DEVICE, generator=gen) * 0.7)
    gains[torch.randperm(512, device=DEVICE, generator=gen)[:3]] *= 12
    # Inside the E4M3 range, so an E4M3 input holds no NaN.
    nope = (torch.randn(n, 512, device=DEVICE, generator=gen) * gains).clamp(-440, 440)
    nope[0] = 0
    nope[1] *= 1e-5
    rope = torch.randn(n, 64, device=DEVICE, generator=gen) * 3
    return nope.to(dtype).unsqueeze(1), rope.to(dtype).unsqueeze(1)


@pytest.mark.parametrize("input_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("dcp_world_size,dcp_rank", [(1, 0), (8, 3)])
@CUDA_FP8_ONLY
def test_nvfp4_ds_mla_writer_matches_reference(input_dtype, dcp_world_size, dcp_rank):
    """Bytes equal the torch reference quantizer, with the
    raw-FP8 writer's skip slot and DCP owner rule: only loc % W == rank writes,
    at row loc // W; slot 0 never writes."""
    n, rows_per_rank = 2048, 4096
    nope, rope = _nvfp4_latents(n, input_dtype)
    loc = torch.randperm(rows_per_rank * dcp_world_size, device=DEVICE)[:n]
    loc[5] = 0
    kv_buffer = torch.full(
        (rows_per_rank, 1, NVFP4_ROW_BYTES), _SENTINEL, dtype=torch.uint8, device=DEVICE
    )
    set_mla_kv_buffer_nvfp4_ds_mla_triton(
        kv_buffer,
        loc,
        nope,
        rope,
        dcp_world_size=dcp_world_size,
        dcp_rank=dcp_rank,
    )
    expected = torch.full_like(kv_buffer.view(rows_per_rank, -1), _SENTINEL)
    owned = (loc != 0) & (loc % dcp_world_size == dcp_rank)
    ref = quantize_nvfp4_ds_mla_reference(nope.squeeze(1), rope.squeeze(1))
    expected[loc[owned] // dcp_world_size] = ref[owned]
    assert torch.equal(kv_buffer.view(rows_per_rank, -1), expected)


@CUDA_FP8_ONLY
def test_nvfp4_ds_mla_round_trip_and_byte_layout():
    """Values on the E2M1 grid times a power-of-two block scale, with |6 * scale|
    present in each block, survive write + dequantize exactly. The byte
    positions follow the FlashInfer nvfp4.fp8rope spec:
    even element in the low nibble, block b's scale at 320 + 8*(b%4) + b//4."""
    n = 64
    gen = torch.Generator(device=DEVICE).manual_seed(1)
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=DEVICE)
    codes = torch.randint(0, 8, (n, 32, 16), device=DEVICE, generator=gen)
    codes[..., 3] = 7
    sign = torch.where(
        torch.rand(n, 32, 16, device=DEVICE, generator=gen) < 0.5, -1.0, 1.0
    )
    exps = torch.randint(-6, 4, (n, 32, 1), device=DEVICE, generator=gen)
    scale = torch.pow(2.0, exps.float())
    nope = (grid[codes] * sign * scale).reshape(n, 512)
    rope = (torch.randn(n, 64, device=DEVICE, generator=gen) * 4).to(
        torch.float8_e4m3fn
    )
    kv_buffer = torch.zeros((n, 1, NVFP4_ROW_BYTES), dtype=torch.uint8, device=DEVICE)
    loc = torch.arange(n, device=DEVICE)
    set_mla_kv_buffer_nvfp4_ds_mla_triton(
        kv_buffer,
        loc,
        nope.to(torch.bfloat16).unsqueeze(1),
        rope.unsqueeze(1),
        dcp_world_size=1,
        dcp_rank=0,
        reserved_skip_index=-1,
    )
    rows = kv_buffer.view(n, -1)
    out_nope, out_rope = dequantize_nvfp4_ds_mla(rows, torch.float32)
    assert torch.equal(out_nope, nope)
    assert torch.equal(out_rope, rope.float())

    scale_bits = scale.squeeze(-1).to(torch.float8_e4m3fn).view(torch.uint8)
    for b in range(32):
        assert torch.equal(rows[:, 320 + 8 * (b % 4) + b // 4], scale_bits[:, b])
    # -0.0 is stored as code 0, not as a negative zero.
    signed = torch.where((sign < 0) & (codes != 0), codes | 8, codes).reshape(n, 512)
    assert torch.equal((rows[:, :256] & 15).long(), signed[:, 0::2])
    assert torch.equal((rows[:, :256] >> 4).long(), signed[:, 1::2])


@CUDA_TMA_ONLY
def test_can_use_set_mla_kv_buffer():
    assert can_use_set_mla_kv_buffer(1024, 128)  # bf16 (512,64)
    assert can_use_set_mla_kv_buffer(528, 128)  # fp8 byte layout
    assert not can_use_set_mla_kv_buffer(13, 8)  # not multiple of 4


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
