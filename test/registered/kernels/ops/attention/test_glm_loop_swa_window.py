"""Bit-exact unit tests for single-launch GLM LoopLM SWA window builder."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.glm_loop_swa_window import (
    build_glm_loop_swa_window,
    can_use_glm_loop_swa_window,
)
from sglang.srt.layers.attention.dsa.dsa_loop import build_window_slots, window_offsets
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None
    or getattr(torch.version, "hip", None) is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 9,
    reason="glm_loop_swa_window requires CUDA SM90+",
)


def _reference_window(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    num_rows: int,
    window: int,
    tokens_per_req: int,
    dtype: torch.dtype,
    leading_in_range: bool,
    full_to_swa_map: torch.Tensor | None,
):
    valid = out_cache_loc.ne(0)
    if valid.numel() < num_rows:
        valid = torch.nn.functional.pad(valid, (0, num_rows - valid.numel()))
    else:
        valid = valid[:num_rows]

    pos = positions
    if pos.numel() < num_rows:
        pos = torch.nn.functional.pad(pos, (0, num_rows - pos.numel()))
    else:
        pos = pos[:num_rows]

    rows = (
        req_pool_indices.repeat_interleave(tokens_per_req)
        if tokens_per_req > 1 and req_pool_indices.numel() > 0
        else req_pool_indices
    )
    if rows.numel() < num_rows:
        rows = torch.nn.functional.pad(rows, (0, num_rows - rows.numel()))
    else:
        rows = rows[:num_rows]

    slots = build_window_slots(
        req_to_token=req_to_token,
        rows=rows,
        positions=pos,
        valid_rows=valid,
        offsets=window_offsets(
            window, req_to_token.device, leading_in_range=leading_in_range
        ),
    )
    if full_to_swa_map is not None:
        slots = full_to_swa_map[slots]
    slots = slots.to(dtype)
    lengths = torch.where(valid, (pos + 1).clamp(max=window), 1).to(torch.int32)
    return slots, valid, lengths


@pytest.mark.parametrize("leading_in_range", [False, True])
@pytest.mark.parametrize("out_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("has_swa_map", [False, True])
@pytest.mark.parametrize(
    "num_reqs,tokens_per_req,num_rows,window",
    [
        (1, 1, 1, 128),
        (1, 4, 4, 128),
        (4, 4, 16, 128),
        (8, 4, 32, 128),
        (2, 4, 16, 64),
        (0, 4, 4, 128),
    ],
)
def test_glm_loop_swa_window_bit_exact(
    leading_in_range, out_dtype, has_swa_map, num_reqs, tokens_per_req, num_rows, window
):
    gen = torch.Generator(device="cuda").manual_seed(
        num_rows * 17 + window + int(leading_in_range) * 3 + int(has_swa_map) * 5
    )
    max_pos = 512
    pool_size = 4096
    req_to_token = torch.randint(
        1, pool_size - 1, (16, max_pos), generator=gen, device="cuda", dtype=torch.int32
    )
    req_pool_indices = torch.randint(
        0, 16, (num_reqs,), generator=gen, device="cuda", dtype=torch.int32
    )
    real_rows = min(num_reqs * tokens_per_req, num_rows)
    positions = torch.randint(
        0, max_pos + 8, (real_rows,), generator=gen, device="cuda", dtype=torch.int64
    )
    if real_rows > 0:
        positions[0] = 0
    if real_rows > 1:
        positions[1] = 17
    out_cache_loc = torch.randint(
        1, pool_size - 1, (real_rows,), generator=gen, device="cuda", dtype=torch.int64
    )
    if real_rows > 2:
        out_cache_loc[real_rows - 1] = 0  # padding row sentinel

    full_to_swa_map = None
    if has_swa_map:
        full_to_swa_map = torch.randint(
            1, 2048, (pool_size + 1,), generator=gen, device="cuda", dtype=torch.int32
        )
        full_to_swa_map[0] = 0
        full_to_swa_map[-1] = -1

    assert can_use_glm_loop_swa_window(
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        positions=positions,
        out_cache_loc=out_cache_loc,
        dtype=out_dtype,
        full_to_swa_map=full_to_swa_map,
    )
    slots, valid, lengths = build_glm_loop_swa_window(
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        positions=positions,
        out_cache_loc=out_cache_loc,
        num_rows=num_rows,
        window=window,
        tokens_per_req=tokens_per_req,
        dtype=out_dtype,
        leading_in_range=leading_in_range,
        full_to_swa_map=full_to_swa_map,
    )
    ref_slots, ref_valid, ref_lengths = _reference_window(
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        positions=positions,
        out_cache_loc=out_cache_loc,
        num_rows=num_rows,
        window=window,
        tokens_per_req=tokens_per_req,
        dtype=out_dtype,
        leading_in_range=leading_in_range,
        full_to_swa_map=full_to_swa_map,
    )
    assert torch.equal(slots, ref_slots)
    assert torch.equal(valid, ref_valid)
    assert torch.equal(lengths, ref_lengths)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
