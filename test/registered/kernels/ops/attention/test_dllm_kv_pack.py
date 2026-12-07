# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Unit tests for ``pack_prefix_current``, including grids with >= 65536 tiles."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dllm_kv_pack import pack_prefix_current
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


def _reference_pack_prefix_current(k, v, kb, vb, qo, ki, ids):
    kd_chunks = []
    vd_chunks = []
    cu = [0]
    for row in range(qo.numel() - 1):
        qs = int(qo[row].item())
        qe = int(qo[row + 1].item())
        ps = int(ki[row].item())
        pe = int(ki[row + 1].item())
        if pe > ps:
            slots = ids[ps:pe].to(torch.int64)
            kd_chunks.append(kb[slots])
            vd_chunks.append(vb[slots])
        if qe > qs:
            kd_chunks.append(k[qs:qe])
            vd_chunks.append(v[qs:qe])
        cu.append(cu[-1] + (pe - ps) + (qe - qs))
    kd = torch.cat(kd_chunks, dim=0)
    vd = torch.cat(vd_chunks, dim=0)
    return kd, vd, torch.tensor(cu, dtype=torch.int32, device=k.device)


def _run_pack_case(prefix_lens, current_lens, num_heads, head_dim, dtype):
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(0)

    total_prefix = sum(prefix_lens)
    total_current = sum(current_lens)
    pool_size = max(total_prefix + 64, 128)

    kb = torch.randn(
        (pool_size, num_heads, head_dim), dtype=dtype, device=device, generator=gen
    )
    vb = torch.randn(
        (pool_size, num_heads, head_dim), dtype=dtype, device=device, generator=gen
    )
    k = torch.randn(
        (total_current, num_heads, head_dim), dtype=dtype, device=device, generator=gen
    )
    v = torch.randn(
        (total_current, num_heads, head_dim), dtype=dtype, device=device, generator=gen
    )

    qo_list = [0]
    ki_list = [0]
    for p, c in zip(prefix_lens, current_lens):
        ki_list.append(ki_list[-1] + p)
        qo_list.append(qo_list[-1] + c)

    qo = torch.tensor(qo_list, dtype=torch.int32, device=device)
    ki = torch.tensor(ki_list, dtype=torch.int32, device=device)
    ids = torch.randperm(
        pool_size, dtype=torch.int32, device=device, generator=gen
    )[:total_prefix].contiguous()

    total_out = total_prefix + total_current
    max_length = max(p + c for p, c in zip(prefix_lens, current_lens))
    kd = torch.empty((total_out, num_heads, head_dim), dtype=dtype, device=device)
    vd = torch.empty((total_out, num_heads, head_dim), dtype=dtype, device=device)
    cu = torch.empty((len(prefix_lens) + 1,), dtype=torch.int32, device=device)

    pack_prefix_current(k, v, kb, vb, qo, ki, ids, kd, vd, cu, max_length)
    torch.cuda.synchronize()

    ref_kd, ref_vd, ref_cu = _reference_pack_prefix_current(k, v, kb, vb, qo, ki, ids)
    assert torch.equal(kd, ref_kd)
    assert torch.equal(vd, ref_vd)
    assert torch.equal(cu, ref_cu)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_pack_prefix_current_mixed_lengths(dtype: torch.dtype) -> None:
    _run_pack_case(
        prefix_lens=[0, 17, 64, 129],
        current_lens=[32, 32, 16, 32],
        num_heads=4,
        head_dim=128,
        dtype=dtype,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_pack_prefix_current_long_context_grid_gt_65535(dtype: torch.dtype) -> None:
    # max_length * H * D / 1024 = 131072 * 4 * 128 / 1024 = 65536 (> gridDim.y max).
    _run_pack_case(
        prefix_lens=[131040],
        current_lens=[32],
        num_heads=4,
        head_dim=128,
        dtype=dtype,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
