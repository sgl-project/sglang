"""Verify gfx950 FP8 extend CU-sharing predicate and bit-exact outputs."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention import extend_attention as ea
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


def test_shares_cus_boundary():
    cu_count = 256
    threshold = 4 * cu_count
    assert ea._shares_cus(1, 1, cu_count)
    assert ea._shares_cus(1, threshold - 1, cu_count)
    assert not ea._shares_cus(2, threshold - 1, cu_count)
    assert ea._shares_cus(2, threshold, cu_count)
    assert ea._shares_cus(4, 2 * threshold, cu_count)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx95_supported()),
    reason="gfx950 (MI35x) only",
)
def test_gfx950_extend_waves_per_eu_guards():
    dev = torch.device("cuda:0")
    cu = ea._device_cu_count(dev)
    big_grid = (2, 16, (4 * cu + 31) // 32)
    small_grid = (2, 16, 1)
    base = dict(
        batch_size=2,
        grid=big_grid,
        num_warps=8,
        head_dim_qk=128,
        head_dim_v=128,
        k_dtype=torch.float8_e4m3fn,
        v_dtype=torch.float8_e4m3fn,
        sliding_window_size=-1,
        device=dev,
    )
    assert ea._gfx950_extend_waves_per_eu(**base) == 4
    # Negative cases must stay at waves_per_eu=1.
    assert ea._gfx950_extend_waves_per_eu(**{**base, "grid": small_grid}) == 1
    assert ea._gfx950_extend_waves_per_eu(**{**base, "sliding_window_size": 128}) == 1
    assert ea._gfx950_extend_waves_per_eu(**{**base, "k_dtype": torch.bfloat16}) == 1
    assert ea._gfx950_extend_waves_per_eu(**{**base, "v_dtype": torch.bfloat16}) == 1
    assert ea._gfx950_extend_waves_per_eu(**{**base, "head_dim_qk": 192}) == 1
    assert ea._gfx950_extend_waves_per_eu(**{**base, "head_dim_v": 192}) == 1
    assert (
        ea._gfx950_extend_waves_per_eu(
            **{**base, "head_dim_qk": 256, "head_dim_v": 256}
        )
        == 1
    )
    assert (
        ea._gfx950_extend_waves_per_eu(**{**base, "head_dim_qk": 64, "head_dim_v": 64})
        == 4
    )


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx95_supported()),
    reason="gfx950 (MI35x) only",
)
def test_fp8_extend_shares_cus_bit_exact():
    num_q_heads, num_kv_heads, head_dim = 16, 2, 128
    gen = torch.Generator(device="cuda").manual_seed(99)
    k_pool = torch.randn(
        128000,
        num_kv_heads,
        head_dim,
        device="cuda",
        generator=gen,
        dtype=torch.bfloat16,
    ).to(torch.float8_e4m3fn)
    v_pool = torch.randn(
        128000,
        num_kv_heads,
        head_dim,
        device="cuda",
        generator=gen,
        dtype=torch.bfloat16,
    ).to(torch.float8_e4m3fn)
    qo_indptr = torch.tensor([0, 4096, 8192], dtype=torch.int32, device="cuda")
    kv_indptr = torch.tensor([0, 48000, 120000], dtype=torch.int32, device="cuda")
    kv_indices = torch.arange(120000, dtype=torch.int32, device="cuda")
    q = torch.randn(
        8192, num_q_heads, head_dim, device="cuda", generator=gen, dtype=torch.bfloat16
    )
    k_ext = torch.randn(
        8192, num_kv_heads, head_dim, device="cuda", generator=gen, dtype=torch.bfloat16
    )
    v_ext = torch.randn(
        8192, num_kv_heads, head_dim, device="cuda", generator=gen, dtype=torch.bfloat16
    )

    o_shared = torch.empty_like(q)
    lse_shared = torch.empty((8192, num_q_heads), device="cuda", dtype=torch.float32)
    seen_wpe: list[int] = []
    orig_kernel = ea._fwd_kernel

    class _RecordingKernel:
        def __getitem__(self, grid):
            fn = orig_kernel[grid]

            def _call(*args, **kwargs):
                seen_wpe.append(kwargs["waves_per_eu"])
                return fn(*args, **kwargs)

            return _call

    orig_fn = ea._gfx950_extend_waves_per_eu
    try:
        ea._fwd_kernel = _RecordingKernel()
        ea.extend_attention_fwd(
            q,
            k_ext,
            v_ext,
            o_shared,
            k_pool,
            v_pool,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            4096,
            1.0,
            1.0,
            lse_extend=lse_shared,
        )
        ea._gfx950_extend_waves_per_eu = lambda **_kw: 1
        o_ref = torch.empty_like(q)
        lse_ref = torch.empty((8192, num_q_heads), device="cuda", dtype=torch.float32)
        ea.extend_attention_fwd(
            q,
            k_ext,
            v_ext,
            o_ref,
            k_pool,
            v_pool,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            4096,
            1.0,
            1.0,
            lse_extend=lse_ref,
        )
    finally:
        ea._fwd_kernel = orig_kernel
        ea._gfx950_extend_waves_per_eu = orig_fn

    assert seen_wpe == [4, 1], f"expected waves_per_eu [4, 1], got {seen_wpe}"
    assert torch.equal(o_shared, o_ref)
    assert torch.equal(lse_shared, lse_ref)

    # Unified extend must keep waves_per_eu=1 (wider registers spill at 4).
    seen_unified: list[int] = []
    orig_unified = ea._fwd_kernel_unified

    class _RecordingUnified:
        def __getitem__(self, grid):
            fn = orig_unified[grid]

            def _call(*args, **kwargs):
                seen_unified.append(kwargs["waves_per_eu"])
                return fn(*args, **kwargs)

            return _call

    o_uni = torch.empty_like(q)
    try:
        ea._fwd_kernel_unified = _RecordingUnified()
        prefix_lens = torch.tensor(
            [48000 - 4096, 72000 - 4096], dtype=torch.int32, device="cuda"
        )
        ea.extend_attention_fwd_unified(
            q,
            o_uni,
            k_pool,
            v_pool,
            1.0,
            1.0,
            qo_indptr,
            kv_indptr,
            kv_indices,
            prefix_lens,
            4096,
            sm_scale=1.0,
        )
    finally:
        ea._fwd_kernel_unified = orig_unified

    assert seen_unified == [1], f"unified extend expected [1], got {seen_unified}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
