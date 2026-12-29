from unittest.mock import patch

import pytest
import torch

from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-large")


@pytest.mark.parametrize("batch_size", [1, 8, 78, 1024])
def test_build_legacy_batch_invariant_sched_meta_invariants(batch_size):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from sglang.kernels.ops.attention.flash_mla_interface import (
        _build_legacy_batch_invariant_sched_meta,
    )

    device = "cuda"
    q = torch.empty((batch_size, 1, 64, 512), dtype=torch.bfloat16, device=device)
    indices = torch.empty((batch_size, 1, 128), dtype=torch.int32, device=device)
    topk_len = torch.randint(1, 129, (batch_size,), dtype=torch.int32, device=device)
    extra_indices = torch.empty((batch_size, 1, 256), dtype=torch.int32, device=device)
    extra_topk_len = torch.randint(
        0, 257, (batch_size,), dtype=torch.int32, device=device
    )

    meta, num_splits = _build_legacy_batch_invariant_sched_meta(
        q=q,
        indices=indices,
        topk_length=topk_len,
        extra_indices=extra_indices,
        extra_topk_length=extra_topk_len,
    )

    assert torch.equal(
        num_splits, torch.arange(batch_size + 1, dtype=torch.int32, device=device)
    )
    meta_cpu = meta.cpu()
    # Every partition must either be an empty sentinel [b, b - 1, ...] or cover a
    # disjoint contiguous range of whole requests with no split flags set.
    covered = []
    for row in meta_cpu.tolist():
        begin_req, last_req, begin_blk, end_blk, begin_split, split_b, split_e, pad = (
            row
        )
        assert begin_blk == 0
        assert begin_split == 0
        assert split_b == 0
        assert split_e == 0
        assert pad == 0
        if begin_req == batch_size and last_req == batch_size - 1:
            assert end_blk == 0
        else:
            assert 0 <= begin_req <= last_req < batch_size
            assert end_blk >= 1
            covered.extend(range(begin_req, last_req + 1))
    assert covered == list(range(batch_size))


def test_flash_mla_with_kvcache_forwards_enable_batch_invariant_non_legacy():
    from flash_mla.flash_mla_interface import FlashMLASchedMeta

    from sglang.kernels.ops.attention import flash_mla_interface

    q = torch.empty((2, 1, 64, 512), dtype=torch.bfloat16)
    k_cache = torch.empty((4, 256, 1, 528), dtype=torch.uint8)
    indices = torch.zeros((2, 1, 64), dtype=torch.int32)
    sched = FlashMLASchedMeta()

    with patch.object(
        flash_mla_interface.flash_mla,
        "flash_mla_with_kvcache",
        return_value=(torch.zeros_like(q), torch.zeros((2, 64, 1))),
    ) as mock_fn:
        flash_mla_interface.flash_mla_with_kvcache(
            q=q,
            k_cache=k_cache,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=sched,
            is_fp8_kvcache=True,
            indices=indices,
            enable_batch_invariant=True,
            use_legacy=False,
        )
    assert mock_fn.call_args.kwargs["enable_batch_invariant"] is True
    assert mock_fn.call_args.kwargs["use_legacy"] is False


def test_flash_mla_legacy_sm90_batch_invariant_with_extra_cache():
    if not is_sm90_supported():
        pytest.skip("SM90 legacy FlashMLA test")
    from sglang.kernels.ops.attention import flash_mla_interface

    torch.manual_seed(0)
    dev = "cuda"
    b_req, tail, h_q, d_qk, d_v = 8, 128, 64, 512, 512
    q_one = torch.randn(tail, 1, h_q, d_qk, device=dev, dtype=torch.bfloat16)
    q = q_one.repeat(b_req, 1, 1, 1)
    k_cache = torch.randint(0, 60, (64, 256, 1, 584), device=dev, dtype=torch.uint8)
    extra_k = torch.randint(0, 60, (64, 256, 1, 584), device=dev, dtype=torch.uint8)
    idx_one = torch.randint(0, 2048, (tail, 1, 128), device=dev, dtype=torch.int32)
    tl_one = torch.full((tail,), 128, device=dev, dtype=torch.int32)
    eidx_one = torch.randint(0, 2048, (tail, 1, 256), device=dev, dtype=torch.int32)
    etl_one = torch.arange(1, tail + 1, device=dev, dtype=torch.int32)

    s1, _ = flash_mla_interface.get_mla_metadata()
    o1, _ = flash_mla_interface.flash_mla_with_kvcache(
        q=q_one,
        k_cache=k_cache,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=d_v,
        tile_scheduler_metadata=s1,
        softmax_scale=d_qk**-0.5,
        is_fp8_kvcache=True,
        indices=idx_one,
        topk_length=tl_one,
        extra_k_cache=extra_k,
        extra_indices_in_kvcache=eidx_one,
        extra_topk_length=etl_one,
        enable_batch_invariant=True,
        use_legacy=True,
    )

    s8, _ = flash_mla_interface.get_mla_metadata()
    o8, _ = flash_mla_interface.flash_mla_with_kvcache(
        q=q,
        k_cache=k_cache,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=d_v,
        tile_scheduler_metadata=s8,
        softmax_scale=d_qk**-0.5,
        is_fp8_kvcache=True,
        indices=idx_one.repeat(b_req, 1, 1),
        topk_length=tl_one.repeat(b_req),
        extra_k_cache=extra_k,
        extra_indices_in_kvcache=eidx_one.repeat(b_req, 1, 1),
        extra_topk_length=etl_one.repeat(b_req),
        enable_batch_invariant=True,
        use_legacy=True,
    )
    o8_req = o8.view(b_req, tail, h_q, d_v)
    torch.testing.assert_close(o8_req, o8_req[:1].expand_as(o8_req), rtol=0, atol=0)
    torch.testing.assert_close(o8_req[0], o1.squeeze(1), rtol=0, atol=0)
