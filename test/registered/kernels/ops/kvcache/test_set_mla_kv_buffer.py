import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.kvcache.mla_buffer import (
    _set_mla_kv_buffer_impl,
    set_mla_kv_buffer_dcp_sharded_triton,
    set_mla_kv_buffer_fp8_ds_mla_covered,
    set_mla_kv_buffer_fp8_ds_mla_triton,
    set_mla_kv_buffer_naive,
    set_mla_kv_buffer_triton,
    set_mla_kv_buffer_triton_fp8_quant,
    set_mla_kv_scale_buffer_triton,
)
from sglang.kernels.ops.kvcache.set_mla_kv_buffer import (
    can_use_set_mla_kv_buffer,
    set_mla_kv_buffer,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
    quantize_k_cache_separate,
)
from sglang.kernels.ops.quantization.fp8_kernel import saturate_to_fp8_range
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: the ROCm fp8_ds_mla writer and its sharded num_warps=1 path only run on AMD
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
    torch.version.hip is None, reason="only the ROCm DSA pool writes through it"
)
@pytest.mark.parametrize("scale_ue8m0", [True, False])
@pytest.mark.parametrize("dcp_world_size,dcp_rank", [(1, 0), (4, 0), (4, 3)])
def test_set_mla_kv_buffer_fp8_ds_mla_matches_quantize_then_scatter(
    scale_ue8m0, dcp_world_size, dcp_rank
):
    """The one-launch fp8_ds_mla write stores the bytes of quantize_k_cache_separate
    plus the row scatter, at the same rows: the reserved slot 0 and the rows of
    other DCP ranks stay untouched, a zero tile takes the scale floor, and the
    RoPE rows are a column slice of the kv_a output, as the model passes them."""
    nope_dim, rope_dim = 512, 64
    loc = torch.tensor(
        [0, 1, 2, 3, 4, 7, 9, 14, dcp_world_size * CACHE_SIZE - 1],
        dtype=torch.int64,
        device=DEVICE,
    )
    torch.manual_seed(dcp_rank)
    kv_a = torch.randn(loc.numel(), nope_dim + rope_dim, device=DEVICE) * 4
    kv_a[3, :128] = 0
    kv_a[4, 128:256] *= 1000
    kv_a = kv_a.bfloat16()
    k_nope, k_rope = kv_a[:, :nope_dim].contiguous(), kv_a[:, nope_dim:]
    pool = torch.randint(0, 256, (CACHE_SIZE, 1, 656), dtype=torch.uint8, device=DEVICE)
    assert set_mla_kv_buffer_fp8_ds_mla_covered(pool, k_nope, k_rope)
    expected = pool.clone()
    nope_part, rope_part = quantize_k_cache_separate(
        k_nope, k_rope, scale_ue8m0=scale_ue8m0
    )
    _set_mla_kv_buffer_impl(
        expected,
        loc,
        nope_part,
        rope_part,
        reserved_skip_index=0,
        dcp_world_size=dcp_world_size,
        dcp_rank=dcp_rank,
    )

    set_mla_kv_buffer_fp8_ds_mla_triton(
        pool,
        loc,
        k_nope,
        k_rope,
        scale_ue8m0=scale_ue8m0,
        dcp_world_size=dcp_world_size,
        dcp_rank=dcp_rank,
    )

    assert torch.equal(pool, expected)


def _fp8_ds_mla_reference_rows(k_nope, k_rope, scale_ue8m0, scale=None):
    """fp8_ds_mla rows from the format's definition: per 128-wide tile, scale =
    max|x| / 448 (UE8M0: 2**ceil(log2(max(scale, 1e-4)))), x * (1 / scale) clamped
    and rounded to e4m3fn; then the four fp32 scales and the bf16 RoPE bytes."""
    tiles = k_nope.float().view(-1, 4, 128)
    if scale is None:
        scale = tiles.abs().amax(dim=-1) / 448.0
    if scale_ue8m0:
        scale = torch.exp2(torch.ceil(torch.log2(scale.double().clamp_min(1e-4))))
        scale = scale.float()
    q = (tiles * (1.0 / scale).unsqueeze(-1)).clamp(-448.0, 448.0)
    q = q.to(torch.float8_e4m3fn).view(torch.uint8).view(-1, 512)
    return torch.cat(
        [q, scale.view(torch.uint8), k_rope.contiguous().view(torch.uint8)], dim=1
    )


@pytest.mark.skipif(
    torch.version.hip is None, reason="only the ROCm DSA pool writes through it"
)
@pytest.mark.parametrize("scale_ue8m0", [True, False])
def test_fp8_ds_mla_bytes_match_an_independent_reference(scale_ue8m0):
    """quantize_k_cache_separate and the one-launch writer, which share their tile
    math, against a reference built from the format alone: exact power-of-two
    scales and the bf16 neighbours either side, round-half-to-even fp8 midpoints,
    a zero tile (UE8M0 floor), and a tile past the fp8 range."""
    torch.manual_seed(0)
    rows = 8
    kv_a = torch.randn(rows, 576, device=DEVICE) * 4
    # tile max 56 = 448 / 8: a scale of exactly 2**-3, then 56.25 and 55.75 either side
    for row, peak in ((1, 56.0), (2, 56.25), (3, 55.75)):
        kv_a[row, :128] = torch.linspace(-50, 50, 128)
        kv_a[row, 7] = peak
    # at scale 2**-3: 1.0625 and 1.1875 are fp8 midpoints, which round to 1.0 and 1.25
    kv_a[1, 128:256] = 0.25
    kv_a[1, 128] = 56.0
    kv_a[1, 129:133] = torch.tensor([1.0625, 1.1875, -1.0625, -1.1875]) * 0.125
    kv_a[4, 256:384] = 0 if scale_ue8m0 else 1e-3
    kv_a[5, 384:] *= 1e4
    kv_a = kv_a.bfloat16()
    k_nope, k_rope = kv_a[:, :512].contiguous(), kv_a[:, 512:]
    nope_part, rope_part = quantize_k_cache_separate(
        k_nope, k_rope, scale_ue8m0=scale_ue8m0
    )
    got = torch.cat([nope_part.squeeze(1), rope_part.squeeze(1)], dim=1)
    scale = None
    if not scale_ue8m0:
        # Triton's fp32 division on ROCm is not correctly rounded: the raw scale
        # may be one ulp off max|x| / 448, and the bytes then follow that scale
        scale = got[:, 512:528].contiguous().view(torch.float32)
        exact = k_nope.float().view(-1, 4, 128).abs().amax(dim=-1) / 448.0
        ulps = (scale.view(torch.int32) - exact.view(torch.int32)).abs()
        assert ulps.max() <= 1
    expected = _fp8_ds_mla_reference_rows(k_nope, k_rope, scale_ue8m0, scale)
    assert torch.equal(got, expected)
    pool = torch.zeros(CACHE_SIZE, 1, 656, dtype=torch.uint8, device=DEVICE)
    loc = torch.arange(1, rows + 1, dtype=torch.int64, device=DEVICE)
    set_mla_kv_buffer_fp8_ds_mla_triton(
        pool,
        loc,
        k_nope,
        k_rope,
        scale_ue8m0=scale_ue8m0,
        dcp_world_size=1,
        dcp_rank=0,
    )
    assert torch.equal(pool[1 : rows + 1, 0], expected)
    if scale_ue8m0:
        scales = expected[:, 512:528].view(torch.float32)
        assert scales[1, 0] == 2.0**-3 and scales[2, 0] == 2.0**-2
        assert scales[3, 0] == 2.0**-3 and scales[4, 2] == 2.0**-13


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


@CUDA_TMA_ONLY
def test_can_use_set_mla_kv_buffer():
    assert can_use_set_mla_kv_buffer(1024, 128)  # bf16 (512,64)
    assert can_use_set_mla_kv_buffer(528, 128)  # fp8 byte layout
    assert not can_use_set_mla_kv_buffer(13, 8)  # not multiple of 4


def test_fp8_ds_mla_negative_strided_loc_and_coverage_guards():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")
    kv_raw = torch.full((16 * 656 + 4,), 0x5A, dtype=torch.uint8, device="cuda")
    kv = kv_raw[: 16 * 656].view(16, 1, 656)
    k_nope = torch.randn((4, 512), dtype=torch.bfloat16, device="cuda")
    k_rope = torch.randn((4, 64), dtype=torch.bfloat16, device="cuda")
    # Unaligned storage offset and zero nope width must be declined.
    unaligned = kv_raw[1 : 1 + 16 * 656].view(16, 1, 656)
    assert not set_mla_kv_buffer_fp8_ds_mla_covered(unaligned, k_nope, k_rope)
    zero_nope = torch.empty((4, 0), dtype=torch.bfloat16, device="cuda")
    zero_kv = torch.empty((16, 1, 128), dtype=torch.uint8, device="cuda")
    assert not set_mla_kv_buffer_fp8_ds_mla_covered(zero_kv, zero_nope, k_rope)

    # Only [T, D] and [T, 1, D] rows are token rows; a head axis wider than one would
    # be flattened into extra tokens.
    assert set_mla_kv_buffer_fp8_ds_mla_covered(
        kv, k_nope.unsqueeze(1), k_rope.unsqueeze(1)
    )
    # A [S, 2, W] pool would be indexed with a W-byte row stride: half its rows.
    wide_kv = torch.zeros((8, 2, 656), dtype=torch.uint8, device="cuda")
    assert not set_mla_kv_buffer_fp8_ds_mla_covered(wide_kv, k_nope, k_rope)
    assert set_mla_kv_buffer_fp8_ds_mla_covered(wide_kv.view(16, 656), k_nope, k_rope)
    with pytest.raises(ValueError, match="not covered"):
        set_mla_kv_buffer_fp8_ds_mla_triton(
            wide_kv,
            torch.arange(1, 5, dtype=torch.int64, device="cuda"),
            k_nope,
            k_rope,
            scale_ue8m0=False,
            dcp_world_size=1,
            dcp_rank=0,
        )
    wide_nope = torch.randn((4, 2, 512), dtype=torch.bfloat16, device="cuda")
    wide_rope = torch.randn((4, 2, 64), dtype=torch.bfloat16, device="cuda")
    assert not set_mla_kv_buffer_fp8_ds_mla_covered(kv, wide_nope, wide_rope)
    assert not set_mla_kv_buffer_fp8_ds_mla_covered(kv, wide_nope, k_rope)
    with pytest.raises(ValueError, match="not covered"):
        set_mla_kv_buffer_fp8_ds_mla_triton(
            kv,
            torch.arange(1, 5, dtype=torch.int64, device="cuda"),
            wide_nope,
            wide_rope,
            scale_ue8m0=False,
            dcp_world_size=1,
            dcp_rank=0,
        )

    # Negative locs are skipped safely and strided loc[::2] reads the strided entries.
    backing = torch.tensor(
        [-5, 99, 2, 99, 0, 99, 7, 99], dtype=torch.int64, device="cuda"
    )
    loc = backing[::2]
    set_mla_kv_buffer_fp8_ds_mla_triton(
        kv,
        loc,
        k_nope,
        k_rope,
        scale_ue8m0=False,
        dcp_world_size=1,
        dcp_rank=0,
        reserved_skip_index=0,
    )
    # Slots 0 and 1 untouched (0 skipped by reserved_skip_index, -5 skipped as negative).
    assert (kv[0] == 0x5A).all() and (kv[1] == 0x5A).all()
    assert not (kv[2] == 0x5A).all() and not (kv[7] == 0x5A).all()


def test_fp8_ds_mla_rejects_mismatched_nope_and_rope_rows():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP required")
    kv = torch.zeros((4, 1, 656), dtype=torch.uint8, device="cuda")
    loc = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
    with pytest.raises(ValueError, match="must match and cover"):
        set_mla_kv_buffer_fp8_ds_mla_triton(
            kv,
            loc,
            torch.zeros((2, 512), dtype=torch.bfloat16, device="cuda"),
            torch.zeros((1, 64), dtype=torch.bfloat16, device="cuda"),
            scale_ue8m0=False,
            dcp_world_size=1,
            dcp_rank=0,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
