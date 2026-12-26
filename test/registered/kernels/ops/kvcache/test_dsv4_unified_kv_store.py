"""Unit and memory-safety regressions for ``dsv4_unified_kv_store``."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.kvcache.dsv4_unified_kv_store import (
    scatter_bf16_into_unified,
    store_swa_into_unified,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DSV4_FP8_NOPE_ROW_BYTES
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = torch.device("cuda")


def _reference_swa_scatter(
    kv: torch.Tensor,
    state_slot: torch.Tensor,
    positions: torch.Tensor,
    pool: torch.Tensor,
    *,
    win: int,
    ring_stride: int,
    final_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    expected = pool.clone()
    n_pool_rows = expected.shape[0]
    for i in range(kv.shape[0]):
        pos = int(positions[i].item())
        if pos < 0:
            continue
        if final_pos is not None and pos <= int(final_pos[i].item()) - win:
            continue
        slot = int(state_slot[i].item())
        if slot < 0:
            continue
        loc = slot * ring_stride + (pos % ring_stride)
        if 0 <= loc < n_pool_rows:
            expected[loc] = kv[i]
    return expected


def test_swa_scatter_guards_negative_and_oob_indices() -> None:
    """Negative state_slot / positions and loc >= n_pool_rows must be skipped safely."""
    n_guard = 16
    n_pool = 16
    dim = 96
    ring_stride = 8
    backing = torch.full(
        (n_guard + n_pool + n_guard, dim), 7.0, dtype=torch.bfloat16, device=DEVICE
    )
    pool = backing[n_guard : n_guard + n_pool]
    kv = torch.arange(6 * dim, dtype=torch.bfloat16, device=DEVICE).view(6, dim)
    state_slot = torch.tensor([-1, -3, 0, 0, 1, 2], dtype=torch.int32, device=DEVICE)
    positions = torch.tensor([0, 3, -1, 1, 2, 0], dtype=torch.int32, device=DEVICE)

    expected = _reference_swa_scatter(
        kv, state_slot, positions, pool, win=8, ring_stride=ring_stride
    )
    store_swa_into_unified(
        kv=kv,
        state_slot=state_slot,
        positions=positions,
        unified_kv=pool,
        win=8,
        ring_stride=ring_stride,
    )
    torch.cuda.synchronize()

    assert torch.all(backing[:n_guard] == 7.0), "corrupted memory before unified_kv"
    assert torch.all(backing[n_guard + n_pool :] == 7.0), (
        "corrupted memory after unified_kv"
    )
    assert torch.equal(pool, expected)

    # Adversarial int64 state_slot that would wrap s * ring_stride if unguarded
    huge_slots = torch.tensor([1 << 62, -1, 0], dtype=torch.int64, device=DEVICE)
    huge_pos = torch.tensor([0, 1, 2], dtype=torch.int64, device=DEVICE)
    kv3 = torch.full((3, dim), 11.0, dtype=torch.bfloat16, device=DEVICE)
    exp3 = pool.clone()
    exp3[2] = kv3[2]
    store_swa_into_unified(
        kv=kv3,
        state_slot=huge_slots,
        positions=huge_pos,
        unified_kv=pool,
        win=8,
        ring_stride=ring_stride,
    )
    torch.cuda.synchronize()
    assert torch.all(backing[:n_guard] == 7.0)
    assert torch.all(backing[n_guard + n_pool :] == 7.0)
    assert torch.equal(pool, exp3)


def test_swa_scatter_two_pool_guards_negative_and_oob_indices() -> None:
    """Both nope and rope pools skip negative and out-of-bounds ring rows together."""
    n_guard = 8
    n_pool = 16
    ring_stride = 8
    rope_dim = 64

    backing_nope = torch.full(
        (n_guard + n_pool + n_guard, DSV4_FP8_NOPE_ROW_BYTES),
        0x5A,
        dtype=torch.uint8,
        device=DEVICE,
    )
    backing_rope = torch.full(
        (n_guard + n_pool + n_guard, rope_dim),
        -3.0,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    pool_nope = backing_nope[n_guard : n_guard + n_pool].view(torch.float8_e4m3fn)
    pool_rope = backing_rope[n_guard : n_guard + n_pool]

    kv_nope_u8 = torch.randint(
        1, 255, (5, DSV4_FP8_NOPE_ROW_BYTES), dtype=torch.uint8, device=DEVICE
    )
    kv_rope = torch.randn((5, rope_dim), dtype=torch.bfloat16, device=DEVICE)
    state_slot = torch.tensor([-1, 0, 0, 1, 3], dtype=torch.int32, device=DEVICE)
    positions = torch.tensor([1, -2, 3, 4, 0], dtype=torch.int32, device=DEVICE)
    final_pos = torch.tensor([1, 0, 3, 4, 0], dtype=torch.int32, device=DEVICE)

    exp_nope = _reference_swa_scatter(
        kv_nope_u8,
        state_slot,
        positions,
        backing_nope[n_guard : n_guard + n_pool],
        win=8,
        ring_stride=ring_stride,
        final_pos=final_pos,
    )
    exp_rope = _reference_swa_scatter(
        kv_rope,
        state_slot,
        positions,
        pool_rope,
        win=8,
        ring_stride=ring_stride,
        final_pos=final_pos,
    )

    store_swa_into_unified(
        kv=kv_nope_u8.view(torch.float8_e4m3fn),
        state_slot=state_slot,
        positions=positions,
        unified_kv=pool_nope,
        win=8,
        ring_stride=ring_stride,
        final_pos=final_pos,
        kv_rope=kv_rope,
        unified_kv_rope=pool_rope,
    )
    torch.cuda.synchronize()

    assert torch.all(backing_nope[:n_guard] == 0x5A)
    assert torch.all(backing_nope[n_guard + n_pool :] == 0x5A)
    assert torch.all(backing_rope[:n_guard] == -3.0)
    assert torch.all(backing_rope[n_guard + n_pool :] == -3.0)
    assert torch.equal(pool_nope.view(torch.uint8), exp_nope)
    assert torch.equal(pool_rope, exp_rope)


def test_scatter_bf16_guards_negative_and_oob_loc() -> None:
    """scatter_bf16_into_unified must skip both loc < 0 and loc >= n_pool_rows."""
    n_guard = 8
    n_pool = 8
    dim = 64
    backing = torch.full(
        (n_guard + n_pool + n_guard, dim), 5.0, dtype=torch.bfloat16, device=DEVICE
    )
    pool = backing[n_guard : n_guard + n_pool]
    kv = torch.arange(5 * dim, dtype=torch.bfloat16, device=DEVICE).view(5, dim)
    loc = torch.tensor([-5, -1, 0, 7, 8], dtype=torch.int32, device=DEVICE)

    expected = pool.clone()
    expected[0] = kv[2]
    expected[7] = kv[3]

    scatter_bf16_into_unified(kv=kv, loc=loc, unified_kv=pool)
    torch.cuda.synchronize()

    assert torch.all(backing[:n_guard] == 5.0)
    assert torch.all(backing[n_guard + n_pool :] == 5.0)
    assert torch.equal(pool, expected)


def test_strided_views_and_broadcast_kv() -> None:
    """Row-strided pools, strided inputs, broadcast kv, and strided 1D indices work cleanly."""
    dim = 64
    # Strided BF16 pool + strided BF16 kv + strided 1D indices
    pool_backing = torch.full((16, 128), -1.0, dtype=torch.bfloat16, device=DEVICE)
    pool = pool_backing[:, :dim]
    kv_backing = torch.randn((8, 128), dtype=torch.bfloat16, device=DEVICE)
    kv = kv_backing[::2, :dim]
    slot_backing = torch.tensor(
        [0, 99, 0, 99, 1, 99, -1, 99], dtype=torch.int32, device=DEVICE
    )
    pos_backing = torch.tensor(
        [0, 99, 3, 99, 1, 99, 2, 99], dtype=torch.int32, device=DEVICE
    )
    fp_backing = torch.tensor(
        [0, 99, 3, 99, 1, 99, 2, 99], dtype=torch.int32, device=DEVICE
    )
    state_slot = slot_backing[::2]
    positions = pos_backing[::2]
    final_pos = fp_backing[::2]

    expected = _reference_swa_scatter(
        kv, state_slot, positions, pool, win=8, ring_stride=8, final_pos=final_pos
    )
    store_swa_into_unified(
        kv=kv,
        state_slot=state_slot,
        positions=positions,
        unified_kv=pool,
        win=8,
        ring_stride=8,
        final_pos=final_pos,
    )
    torch.cuda.synchronize()

    assert torch.all(pool_backing[:, dim:] == -1.0), "corrupted pool padding columns"
    assert torch.equal(pool, expected)

    # Strided single-pool FP8/uint8 view
    fp8_backing = torch.full((16, 128), 0x33, dtype=torch.uint8, device=DEVICE)
    fp8_pool = fp8_backing[:, :dim].view(torch.float8_e4m3fn)
    fp8_kv_backing = torch.randint(1, 200, (4, 128), dtype=torch.uint8, device=DEVICE)
    fp8_kv = fp8_kv_backing[:, :dim].view(torch.float8_e4m3fn)
    exp_fp8 = _reference_swa_scatter(
        fp8_kv_backing[:, :dim],
        state_slot,
        positions,
        fp8_backing[:, :dim],
        win=8,
        ring_stride=8,
    )
    store_swa_into_unified(
        kv=fp8_kv,
        state_slot=state_slot,
        positions=positions,
        unified_kv=fp8_pool,
        win=8,
        ring_stride=8,
    )
    torch.cuda.synchronize()
    assert torch.all(fp8_backing[:, dim:] == 0x33)
    assert torch.equal(fp8_pool.view(torch.uint8), exp_fp8)

    # Strided scatter_bf16_into_unified with broadcast kv (stride(0) == 0) and strided loc
    pool2_backing = torch.full((16, 128), -2.0, dtype=torch.bfloat16, device=DEVICE)
    pool2 = pool2_backing[:, :dim]
    row_vec = torch.arange(dim, dtype=torch.bfloat16, device=DEVICE).view(1, dim)
    kv_broadcast = row_vec.expand(3, dim)
    loc_backing = torch.tensor([2, 99, -1, 99, 5, 99], dtype=torch.int64, device=DEVICE)
    loc = loc_backing[::2]
    exp2 = pool2.clone()
    exp2[2] = row_vec[0]
    exp2[5] = row_vec[0]

    scatter_bf16_into_unified(kv=kv_broadcast, loc=loc, unified_kv=pool2)
    torch.cuda.synchronize()
    assert torch.all(pool2_backing[:, dim:] == -2.0)
    assert torch.equal(pool2, exp2)


def test_int64_indexing_above_2gib_elements() -> None:
    """Pools and inputs with >= 2^31 elements must not overflow int32 offsets."""
    # (4_194_305, 512) uint8 = 2.15 GiB: row 4_194_304 * 512 == 2^31.
    big_rows = 4_194_305
    dim = 512
    buf = torch.zeros((big_rows, dim), dtype=torch.uint8, device=DEVICE)
    try:
        # 1) _swa_scatter_kernel writing past 2^31 elements in unified_kv
        kv = torch.full((1, dim), 42, dtype=torch.uint8, device=DEVICE)
        state_slot = torch.tensor([524_288], dtype=torch.int32, device=DEVICE)
        positions = torch.tensor([0], dtype=torch.int32, device=DEVICE)
        store_swa_into_unified(
            kv=kv,
            state_slot=state_slot,
            positions=positions,
            unified_kv=buf,
            win=8,
            ring_stride=8,
        )
        torch.cuda.synchronize()
        assert torch.all(buf[4_194_304] == 42)
        assert torch.all(buf[0] == 0)

        # 2) _scatter_loc_kernel writing past 2^31 elements in unified_kv
        kv2 = torch.full((1, dim), 77, dtype=torch.uint8, device=DEVICE)
        loc_hi = torch.tensor([4_194_304], dtype=torch.int32, device=DEVICE)
        scatter_bf16_into_unified(kv=kv2, loc=loc_hi, unified_kv=buf)
        torch.cuda.synchronize()
        assert torch.all(buf[4_194_304] == 77)

        # 3) _scatter_loc_kernel reading past 2^31 elements in kv (row * src_stride_0)
        small_pool = torch.zeros((4, dim), dtype=torch.uint8, device=DEVICE)
        loc_all = torch.full((big_rows,), -1, dtype=torch.int32, device=DEVICE)
        loc_all[4_194_304] = 2
        scatter_bf16_into_unified(kv=buf, loc=loc_all, unified_kv=small_pool)
        torch.cuda.synchronize()
        assert torch.all(small_pool[2] == 77)
        assert torch.all(small_pool[0] == 0)

        # 4) _swa_scatter_kernel reading past 2^31 elements in kv (row * src_stride_0)
        small_pool.zero_()
        slots_all = torch.full((big_rows,), -1, dtype=torch.int32, device=DEVICE)
        pos_all = torch.zeros((big_rows,), dtype=torch.int32, device=DEVICE)
        slots_all[4_194_304] = 0
        pos_all[4_194_304] = 3
        store_swa_into_unified(
            kv=buf,
            state_slot=slots_all,
            positions=pos_all,
            unified_kv=small_pool,
            win=8,
            ring_stride=4,
        )
        torch.cuda.synchronize()
        assert torch.all(small_pool[3] == 77)
    finally:
        del buf
        torch.cuda.empty_cache()


def test_validation_and_empty_shapes() -> None:
    """Wrappers reject invalid ring_stride, shapes, inner strides, and devices; D==0 / empty pool are safe no-ops."""
    kv = torch.ones((2, 64), dtype=torch.bfloat16, device=DEVICE)
    pool = torch.zeros((8, 64), dtype=torch.bfloat16, device=DEVICE)
    slot = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    pos = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)

    # ring_stride <= 0 (including on empty batch)
    for bad_stride in (0, -4):
        with pytest.raises(ValueError, match="ring_stride"):
            store_swa_into_unified(
                kv=kv,
                state_slot=slot,
                positions=pos,
                unified_kv=pool,
                win=8,
                ring_stride=bad_stride,
            )
        with pytest.raises(ValueError, match="ring_stride"):
            store_swa_into_unified(
                kv=kv[:0],
                state_slot=slot[:0],
                positions=pos[:0],
                unified_kv=pool,
                win=8,
                ring_stride=bad_stride,
            )

    # Non-2D kv or unified_kv
    with pytest.raises(ValueError, match="2D"):
        store_swa_into_unified(
            kv=kv.view(-1),
            state_slot=slot,
            positions=pos,
            unified_kv=pool,
            win=8,
            ring_stride=4,
        )
    with pytest.raises(ValueError, match="2D"):
        scatter_bf16_into_unified(kv=kv, loc=slot, unified_kv=pool.unsqueeze(0))

    # Non-unit inner stride
    with pytest.raises(ValueError, match="stride"):
        store_swa_into_unified(
            kv=torch.ones((2, 128), dtype=torch.bfloat16, device=DEVICE)[:, ::2],
            state_slot=slot,
            positions=pos,
            unified_kv=pool,
            win=8,
            ring_stride=4,
        )
    with pytest.raises(ValueError, match="stride"):
        store_swa_into_unified(
            kv=kv,
            state_slot=slot,
            positions=pos,
            unified_kv=torch.zeros((8, 128), dtype=torch.bfloat16, device=DEVICE)[
                :, ::2
            ],
            win=8,
            ring_stride=4,
        )
    with pytest.raises(ValueError, match="stride"):
        scatter_bf16_into_unified(
            kv=kv,
            loc=slot,
            unified_kv=torch.zeros((8, 128), dtype=torch.bfloat16, device=DEVICE)[
                :, ::2
            ],
        )

    # Width mismatch in both wrappers
    with pytest.raises(ValueError, match="row width"):
        store_swa_into_unified(
            kv=kv,
            state_slot=slot,
            positions=pos,
            unified_kv=torch.zeros((8, 32), dtype=torch.bfloat16, device=DEVICE),
            win=8,
            ring_stride=4,
        )
    with pytest.raises(ValueError, match="row width"):
        scatter_bf16_into_unified(
            kv=kv,
            loc=slot,
            unified_kv=torch.zeros((8, 32), dtype=torch.bfloat16, device=DEVICE),
        )

    # Index tensor shape mismatches
    with pytest.raises(ValueError, match="state_slot"):
        store_swa_into_unified(
            kv=kv,
            state_slot=slot[:1],
            positions=pos,
            unified_kv=pool,
            win=8,
            ring_stride=4,
        )
    with pytest.raises(ValueError, match="positions"):
        store_swa_into_unified(
            kv=kv,
            state_slot=slot,
            positions=pos.unsqueeze(1),
            unified_kv=pool,
            win=8,
            ring_stride=4,
        )
    with pytest.raises(ValueError, match="final_pos"):
        store_swa_into_unified(
            kv=kv,
            state_slot=slot,
            positions=pos,
            unified_kv=pool,
            win=8,
            ring_stride=4,
            final_pos=pos[:1],
        )
    with pytest.raises(ValueError, match="loc"):
        scatter_bf16_into_unified(kv=kv, loc=slot[:1], unified_kv=pool)

    # Non-integer index tensor
    with pytest.raises(ValueError, match="integer"):
        store_swa_into_unified(
            kv=kv,
            state_slot=slot.float(),
            positions=pos,
            unified_kv=pool,
            win=8,
            ring_stride=4,
        )
    with pytest.raises(ValueError, match="integer"):
        scatter_bf16_into_unified(kv=kv, loc=slot.bool(), unified_kv=pool)

    # Device mismatch
    with pytest.raises(ValueError, match="device"):
        scatter_bf16_into_unified(kv=kv, loc=slot.cpu(), unified_kv=pool)

    # Safe no-ops for D == 0 and empty pool
    store_swa_into_unified(
        kv=torch.empty((2, 0), dtype=torch.bfloat16, device=DEVICE),
        state_slot=slot,
        positions=pos,
        unified_kv=torch.empty((8, 0), dtype=torch.bfloat16, device=DEVICE),
        win=8,
        ring_stride=4,
    )
    scatter_bf16_into_unified(
        kv=torch.empty((2, 0), dtype=torch.bfloat16, device=DEVICE),
        loc=slot,
        unified_kv=torch.empty((8, 0), dtype=torch.bfloat16, device=DEVICE),
    )
    store_swa_into_unified(
        kv=kv,
        state_slot=slot,
        positions=pos,
        unified_kv=torch.empty((0, 64), dtype=torch.bfloat16, device=DEVICE),
        win=8,
        ring_stride=4,
    )
    scatter_bf16_into_unified(
        kv=kv,
        loc=slot,
        unified_kv=torch.empty((0, 64), dtype=torch.bfloat16, device=DEVICE),
    )
    torch.cuda.synchronize()


def test_cuda_graph_capture_with_sentinels_and_strided_pool() -> None:
    """Both kernels remain CUDA-graph-safe with negative sentinels and strided views."""
    backing = torch.zeros((16, 128), dtype=torch.bfloat16, device=DEVICE)
    pool = backing[:, :64]
    kv = torch.randn((4, 64), dtype=torch.bfloat16, device=DEVICE)
    slot = torch.tensor([-1, 0, 1, 5], dtype=torch.int32, device=DEVICE)
    pos = torch.tensor([0, 2, -1, 0], dtype=torch.int32, device=DEVICE)
    loc = torch.tensor([-1, 3, 20, 4], dtype=torch.int32, device=DEVICE)

    # Warmup outside graph capture
    store_swa_into_unified(
        kv=kv, state_slot=slot, positions=pos, unified_kv=pool, win=8, ring_stride=8
    )
    scatter_bf16_into_unified(kv=kv, loc=loc, unified_kv=pool)
    torch.cuda.synchronize()

    backing.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        store_swa_into_unified(
            kv=kv,
            state_slot=slot,
            positions=pos,
            unified_kv=pool,
            win=8,
            ring_stride=8,
        )
        scatter_bf16_into_unified(kv=kv, loc=loc, unified_kv=pool)
    g.replay()
    torch.cuda.synchronize()

    assert torch.all(backing[:, 64:] == 0)
    assert torch.equal(pool[2], kv[1])
    assert torch.equal(pool[3], kv[1])
    assert torch.equal(pool[4], kv[3])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
