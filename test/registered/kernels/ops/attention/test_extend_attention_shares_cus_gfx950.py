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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
