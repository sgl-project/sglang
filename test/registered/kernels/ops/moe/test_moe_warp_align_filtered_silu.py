"""Unit and parity tests for warp-aggregated MoE align and filtered SiLU."""

import random
import sys
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

try:
    import torch

    _HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None
    _HAS_CUDA = False

REPO_ROOT = Path(__file__).resolve().parents[5]
MOE_ALIGN_CU = REPO_ROOT / "python/sglang/kernels/jit/csrc/moe/moe_align_kernel.cu"
ACTIVATION_CUH = REPO_ROOT / "python/sglang/kernels/jit/csrc/elementwise/activation.cuh"


def _bucket_for_expert(eid: int, num_buckets: int, map_invalid: bool) -> int:
    """Mirror +1 offset and sentinel_expert_bucket(eid, num_buckets)."""
    if map_invalid:
        shifted = eid + 1
        return shifted if 0 <= shifted < num_buckets else 0
    return eid + 1


def _naive_expert_histogram(topk_ids, num_experts):
    counts = [0] * num_experts
    for eid in topk_ids:
        if 0 <= eid < num_experts:
            counts[eid] += 1
    return counts


def _warp_aggregated_expert_histogram(topk_ids, num_experts):
    """Exact CPU model of __match_any_sync leader-only atomic aggregation."""
    counts = [0] * num_experts
    for warp_start in range(0, len(topk_ids), 32):
        warp = topk_ids[warp_start : warp_start + 32]
        by_expert = {}
        for lane, eid in enumerate(warp):
            if 0 <= eid < num_experts:
                by_expert.setdefault(eid, []).append(lane)
        for eid, lanes in by_expert.items():
            leader = min(lanes)
            assert leader == lanes[0]
            counts[eid] += len(lanes)
    return counts


def _assert_moe_align_exact(
    topk_ids_cpu,
    num_experts: int,
    block_size: int,
    sorted_ids_cpu,
    expert_ids_cpu,
    post_pad: int,
    *,
    map_invalid: bool = False,
    inactive_blocks=None,
    pad_expert_ids: bool = False,
):
    """Validate every sorted_token_ids entry, expert_ids block, and pad count."""
    numel = len(topk_ids_cpu)
    num_buckets = num_experts + 1
    bucket_tokens = [[] for _ in range(num_buckets)]
    for idx, eid in enumerate(topk_ids_cpu):
        bkt = _bucket_for_expert(int(eid), num_buckets, map_invalid)
        bucket_tokens[bkt].append(idx)

    padded = [
        ((len(toks) + block_size - 1) // block_size) * block_size
        for toks in bucket_tokens
    ]
    expected_post_pad = sum(padded)
    assert post_pad == expected_post_pad
    if inactive_blocks is not None:
        assert inactive_blocks == padded[0] // block_size

    cursor = 0
    for bkt, toks in enumerate(bucket_tokens):
        cnt = len(toks)
        pad_len = padded[bkt]
        if pad_len == 0:
            continue
        start_blk = cursor // block_size
        end_blk = (cursor + pad_len) // block_size
        expected_eid = bkt - 1
        assert expert_ids_cpu[start_blk:end_blk] == [expected_eid] * (
            end_blk - start_blk
        )
        got_real = sorted_ids_cpu[cursor : cursor + cnt]
        got_pad = sorted_ids_cpu[cursor + cnt : cursor + pad_len]
        assert sorted(got_real) == toks
        assert got_pad == [numel] * (pad_len - cnt)
        cursor += pad_len

    assert cursor == expected_post_pad
    assert sorted_ids_cpu[expected_post_pad:] == [numel] * (
        len(sorted_ids_cpu) - expected_post_pad
    )
    if pad_expert_ids:
        used_blocks = expected_post_pad // block_size
        assert expert_ids_cpu[used_blocks:] == [-1] * (
            len(expert_ids_cpu) - used_blocks
        )


def _simulate_warp_align_and_sort(
    topk_ids, num_experts: int, block_size: int, checked_sentinel: bool
):
    """Exact CPU simulation of warp-aggregated align and count_and_sort kernels."""
    numel = len(topk_ids)
    num_buckets = num_experts + 1
    max_num_tokens_padded = ((numel + num_buckets * (block_size - 1) + 3) // 4) * 4
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size

    # Phase 1: moe_align_block_size_kernel histogram (stride=1024, warp-aligned)
    shared_counts = [0] * num_buckets
    h_stride = 1024
    h_loop_end = ((numel + h_stride - 1) // h_stride) * h_stride
    for base in range(0, h_loop_end, h_stride):
        for warp_off in range(0, h_stride, 32):
            groups = {}
            for lane in range(32):
                i = base + warp_off + lane
                if i < numel:
                    bkt = _bucket_for_expert(topk_ids[i], num_buckets, checked_sentinel)
                    groups.setdefault(bkt, []).append(lane)
            for bkt, lanes in groups.items():
                shared_counts[bkt] += len(lanes)

    prefix = [0] * (num_buckets + 1)
    for bkt in range(num_buckets):
        pad_c = ((shared_counts[bkt] + block_size - 1) // block_size) * block_size
        prefix[bkt + 1] = prefix[bkt] + pad_c
    post_pad = prefix[num_buckets]
    inactive_blocks = (shared_counts[0] + block_size - 1) // block_size

    expert_ids = [-1] * max_num_m_blocks
    num_blocks = post_pad // block_size
    for blk in range(num_blocks):
        block_start = blk * block_size
        left, right = 0, num_buckets
        while left < right:
            mid = (left + right) >> 1
            if prefix[mid] <= block_start:
                left = mid + 1
            else:
                right = mid
        expert_ids[blk] = left - 2

    # Phase 2: count_and_sort_*_kernel (block_threads=256, warp-aggregated)
    sorted_ids = [numel] * max_num_tokens_padded
    cumsum = list(prefix)
    block_threads = 256
    actual_blocks = min((numel + block_threads - 1) // block_threads, 65535)
    stride = actual_blocks * block_threads
    loop_end = ((numel + stride - 1) // stride) * stride
    for base in range(0, loop_end, stride):
        for warp_off in range(0, stride, 32):
            groups = {}
            for lane in range(32):
                i = base + warp_off + lane
                if i < numel:
                    bkt = _bucket_for_expert(topk_ids[i], num_buckets, checked_sentinel)
                    groups.setdefault(bkt, []).append((lane, i))
            for bkt, members in groups.items():
                offset = cumsum[bkt]
                cumsum[bkt] += len(members)
                for rank_in_grp, (_, tok_idx) in enumerate(members):
                    sorted_ids[offset + rank_in_grp] = tok_idx

    return sorted_ids, expert_ids, post_pad, inactive_blocks


@pytest.mark.parametrize("numel", [1023, 1024, 2047, 2048, 2053, 4111, 8192])
@pytest.mark.parametrize("num_experts", [8, 32, 64])
def test_warp_aggregated_alignment_matches_naive_histogram(numel, num_experts):
    rng = random.Random(42 + numel + num_experts)
    topk_ids = [
        -1
        if rng.random() < 0.35
        else (0 if rng.random() < 0.4 else rng.randrange(num_experts))
        for _ in range(numel)
    ]
    assert _warp_aggregated_expert_histogram(
        topk_ids, num_experts
    ) == _naive_expert_histogram(topk_ids, num_experts)


@pytest.mark.parametrize("numel", [2047, 2048, 2053, 4111])
@pytest.mark.parametrize("checked_sentinel", [False, True])
def test_warp_count_and_sort_tail_and_sentinel_bijection_cpu(numel, checked_sentinel):
    num_experts, block_size = 32, 16
    rng = random.Random(1000 + numel + int(checked_sentinel))
    topk_ids = [
        -1
        if rng.random() < 0.30
        else (0 if rng.random() < 0.35 else rng.randrange(num_experts))
        for _ in range(numel)
    ]
    if checked_sentinel:
        for pos, bad_id in (
            (0, -99),
            (31, num_experts),
            (numel - 3, -7),
            (numel - 1, num_experts + 5),
        ):
            topk_ids[pos] = bad_id

    sorted_ids, expert_ids, post_pad, inactive_blocks = _simulate_warp_align_and_sort(
        topk_ids, num_experts, block_size, checked_sentinel
    )
    _assert_moe_align_exact(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        post_pad,
        map_invalid=checked_sentinel,
        inactive_blocks=inactive_blocks,
        pad_expert_ids=True,
    )


def test_warp_align_and_filtered_silu_guards_and_fallback():
    align_src = MOE_ALIGN_CU.read_text(encoding="utf-8")
    assert "__CUDA_ARCH__ >= 700" in align_src
    assert "__match_any_sync" in align_src
    assert "numel >= 2048" in align_src
    assert "count_and_sort_checked_expert_tokens_kernel" in align_src

    act_src = ACTIVATION_CUH.read_text(encoding="utf-8")
    assert "act_and_mul_filtered_persistent_kernel" in act_src
    assert "num_tokens >= 1024" in act_src


def _make_skewed_expert_ids(numel: int, num_experts: int, seed: int):
    rng = random.Random(seed)
    return [
        -1
        if rng.random() < 0.30
        else (0 if rng.random() < 0.35 else rng.randrange(num_experts))
        for _ in range(numel)
    ]


@pytest.mark.skipif(
    not _HAS_CUDA, reason="CUDA device required for live JIT MoE align parity"
)
@pytest.mark.parametrize("numel", [2047, 2048, 2053, 4111])
@pytest.mark.parametrize("dtype_name", ["int32", "int64"])
def test_jit_moe_align_cuda_warp_tail_and_checked_sentinel(numel, dtype_name):
    from sglang.kernels.ops.moe.moe_align import (
        moe_align_block_size as jit_moe_align_block_size,
    )

    dtype = getattr(torch, dtype_name)
    num_experts, block_size = 32, 16
    num_buckets = num_experts + 1
    max_num_tokens_padded = ((numel + num_buckets * (block_size - 1) + 3) // 4) * 4
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size

    # 1) Unchecked +1-offset path (exercises count_and_sort_expert_tokens_kernel).
    raw_ids = _make_skewed_expert_ids(numel, num_experts, seed=200 + numel)
    topk_ids = torch.tensor(raw_ids, device="cuda", dtype=dtype)
    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device="cuda")
    expert_ids = torch.empty((max_num_m_blocks,), dtype=torch.int32, device="cuda")
    num_tokens_post_pad = torch.empty((2,), dtype=torch.int32, device="cuda")
    cumsum_buffer = torch.empty((num_buckets + 1,), dtype=torch.int32, device="cuda")

    jit_moe_align_block_size(
        topk_ids,
        num_buckets,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        cumsum_buffer,
        True,
        write_inactive_prefix_count=True,
        map_invalid_experts_to_sentinel=False,
        pad_expert_ids=True,
    )
    _assert_moe_align_exact(
        raw_ids,
        num_experts,
        block_size,
        sorted_ids.cpu().tolist(),
        expert_ids.cpu().tolist(),
        int(num_tokens_post_pad[0].item()),
        map_invalid=False,
        inactive_blocks=int(num_tokens_post_pad[1].item()),
        pad_expert_ids=True,
    )

    # 2) Checked sentinel path (exercises count_and_sort_checked_expert_tokens_kernel).
    checked_raw = list(raw_ids)
    for pos, bad_id in (
        (0, -99),
        (31, num_experts),
        (numel - 3, -7),
        (numel - 1, 999),
    ):
        checked_raw[pos] = bad_id
    checked_ids = torch.tensor(checked_raw, device="cuda", dtype=dtype)
    post_pad_one = torch.empty((1,), dtype=torch.int32, device="cuda")

    jit_moe_align_block_size(
        checked_ids,
        num_buckets,
        block_size,
        sorted_ids,
        expert_ids,
        post_pad_one,
        cumsum_buffer,
        True,
        write_inactive_prefix_count=False,
        map_invalid_experts_to_sentinel=True,
        pad_expert_ids=True,
    )
    _assert_moe_align_exact(
        checked_raw,
        num_experts,
        block_size,
        sorted_ids.cpu().tolist(),
        expert_ids.cpu().tolist(),
        int(post_pad_one[0].item()),
        map_invalid=True,
        pad_expert_ids=True,
    )


@pytest.mark.skipif(
    not _HAS_CUDA, reason="CUDA device required for live SRT MoE align JIT parity"
)
def test_srt_moe_align_jit_wrapper_cuda_parity():
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    numel, block_size, num_experts = 2053, 16, 32
    raw_ids = _make_skewed_expert_ids(numel, num_experts, seed=909)
    topk_ids = torch.tensor(raw_ids, device="cuda", dtype=torch.int32).view(-1, 1)
    sorted_ids, expert_ids, num_tokens_post_pad = moe_align_block_size(
        topk_ids,
        block_size,
        num_experts,
        return_inactive_prefix_count=True,
        pad_expert_ids=True,
    )
    _assert_moe_align_exact(
        raw_ids,
        num_experts,
        block_size,
        sorted_ids.cpu().tolist(),
        expert_ids.cpu().tolist(),
        int(num_tokens_post_pad[0].item()),
        map_invalid=False,
        inactive_blocks=int(num_tokens_post_pad[1].item()),
        pad_expert_ids=True,
    )


@pytest.mark.skipif(
    not _HAS_CUDA, reason="CUDA device required for live filtered SiLU parity"
)
@pytest.mark.parametrize(
    "num_tokens,expert_step", [(1023, 1), (2048, 1), (2053, 1), (2064, 16)]
)
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_filtered_persistent_silu_and_mul_cuda_parity(
    num_tokens, expert_step, dtype_name
):
    import torch.nn.functional as F

    from sglang.kernels.ops.activation.activation import silu_and_mul

    dtype = getattr(torch, dtype_name)
    torch.manual_seed(1234 + num_tokens + expert_step)
    x = torch.randn((num_tokens, 512), device="cuda", dtype=dtype)
    sentinel_val = -7.5
    out = torch.full((num_tokens, 256), sentinel_val, device="cuda", dtype=dtype)
    sentinel = out.clone()

    num_eids = (num_tokens + expert_step - 1) // expert_step
    raw_eids = _make_skewed_expert_ids(num_eids, 32, seed=500 + num_tokens)
    raw_eids[0] = -1
    raw_eids[-1] = 3
    if num_eids > 2:
        raw_eids[-2] = -1
    eids = torch.tensor(raw_eids, device="cuda", dtype=torch.int32)

    silu_and_mul(x, out, expert_ids=eids, expert_step=expert_step)
    row_eids = eids[torch.arange(num_tokens, device="cuda") // expert_step]
    active = row_eids != -1
    inactive = ~active
    assert bool(active.any().item()) and bool(inactive.any().item())

    ref = (F.silu(x[active, :256].float()) * x[active, 256:].float()).to(dtype)
    torch.testing.assert_close(out[active], ref, rtol=2e-2, atol=2e-2)
    assert torch.equal(out[inactive], sentinel[inactive])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
