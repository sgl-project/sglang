"""MSA-v1 NVFP4 prefill at 8 Q heads per KV head (a TP8 rank): the Q8KV4 kernel built
for that ratio against the dequantize + Q8K8 path it replaces."""

import logging
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.minimax_sparse_ops import msa_plan
from sglang.srt.layers.attention.minimax_sparse_ops.msa_plan import (
    MSA_V1_PREFILL_ATTENTION_AVAILABLE,
    MSA_V1_PREFILL_ATTENTION_Q4_AVAILABLE,
    MSA_V1_PREFILL_ATTENTION_Q4_HALF_HEADS_AVAILABLE,
    MSAV1PrefillPlan,
)
from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import (
    MiniMaxM3Nvfp4IndexKPool,
    MiniMaxM3Nvfp4MainKVPool,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not (MSA_V1_PREFILL_ATTENTION_AVAILABLE and MSA_V1_PREFILL_ATTENTION_Q4_AVAILABLE),
    reason="needs the MiniMax MSA package (minimax-msa)",
)
needs_half_heads_kernel = pytest.mark.skipif(
    not MSA_V1_PREFILL_ATTENTION_Q4_HALF_HEADS_AVAILABLE,
    reason="needs MSA with docker/patches/minimax-msa/q8kv4-prefill-heads-per-kv.patch",
)

PAGE = 128
# Well over the 16 pages top-k keeps, so scattered history pages are attended.
MAX_PAGES = 40
# (KV length, new tokens) per request: a cold prefill, a chunk over cached
# history ending mid-page, and a short request inside one page.
REQUESTS = ((33 * PAGE + 5, 33 * PAGE + 5), (MAX_PAGES * PAGE - 77, 300), (90, 90))


def _pools(kv_heads):
    torch.manual_seed(0)
    size = (len(REQUESTS) * MAX_PAGES + 1) * PAGE
    main = MiniMaxM3Nvfp4MainKVPool(
        size, PAGE, torch.float8_e4m3fn, kv_heads, 128, 1, "cuda", False
    )
    index = MiniMaxM3Nvfp4IndexKPool(
        size, PAGE, torch.float8_e4m3fn, 1, 128, 1, "cuda", False
    )
    slots = torch.arange(PAGE, size, device="cuda")
    k = torch.randn(slots.numel(), kv_heads, 128, device="cuda").bfloat16() * 0.3
    main.set_kv_buffer(SimpleNamespace(layer_id=0), slots, k, torch.randn_like(k))
    index.set_k_buffer(0, slots, k[:, :1].contiguous())
    return main, index


def _plan(kv_heads, *, qmul4):
    q_lens = torch.tensor([new for _, new in REQUESTS], device="cuda")
    # Requests interleave their physical pages, as a shared pool hands them out.
    page_table = (
        torch.arange(1, len(REQUESTS) * MAX_PAGES + 1, device="cuda", dtype=torch.int32)
        .view(MAX_PAGES, len(REQUESTS))
        .t()
        .contiguous()
    )
    return MSAV1PrefillPlan(
        cu_seqlens_q=torch.cat((q_lens.new_zeros(1), q_lens.cumsum(0))),
        seq_lens=torch.tensor([length for length, _ in REQUESTS], device="cuda"),
        page_table=page_table,
        total_q=int(q_lens.sum()),
        max_seqlen_q=int(q_lens.max()),
        max_seqlen_k=MAX_PAGES * PAGE,
        prefer_qmul4=qmul4,
        num_index_heads=kv_heads,
    )


def _fp8(*shape, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=gen) * 0.3).to(
        torch.float8_e4m3fn
    )


def _topk(plan, index, kv_heads):
    return plan.run_indexer(
        _fp8(plan.total_q, kv_heads, 128, seed=1),
        index.get_key_buffer(0),
        index.get_scale_buffer(0),
        index.global_scale,
    ).clone()


def _attend(plan, main, q, topk):
    out = plan.run_attention(
        q,
        *main.get_kv_buffer(0),
        topk,
        sm_scale=128**-0.5,
        k_scale=main.get_k_scale_buffer(0),
        v_scale=main.get_v_scale_buffer(0),
        global_scale=main.global_scale,
    )
    torch.cuda.synchronize()
    return out.clone()


# One KV head is the TP8 rank; two check each KV head's group of Q heads.
@needs_half_heads_kernel
@pytest.mark.parametrize("kv_heads", [1, 2])
def test_half_heads_q4_prefill_is_bit_equal_to_q8k8_path(kv_heads):
    """Both paths dequantize NVFP4 to E4M3 and then do the same arithmetic, so
    any row the 8-head build maps to the wrong token shows up as a mismatch. A
    build that changes only the kernel's heads-per-KV constants does exactly
    that: its epilogue takes a warp's 32 output rows for two tokens (16 heads
    each), and with four tokens per warp most rows land on another token."""
    main, index = _pools(kv_heads)
    fallback_plan = _plan(kv_heads, qmul4=False)
    half_plan = _plan(kv_heads, qmul4=True)
    topk = _topk(fallback_plan, index, kv_heads)
    q = _fp8(half_plan.total_q, kv_heads * 8, 128, seed=2)

    fallback = _attend(fallback_plan, main, q, topk)
    assert isinstance(fallback_plan.attention, msa_plan._PrefillAttentionWrapper)
    assert fallback.float().norm() > 1  # not a zero-against-zero match
    # Twice: later layers plan and run again on the same plan object.
    for _ in range(2):
        half = _attend(half_plan, main, q, topk)
        assert isinstance(half_plan.attention, msa_plan._PrefillAttentionQ4Wrapper)
        assert half.shape == fallback.shape and half.dtype == fallback.dtype
        torch.testing.assert_close(half, fallback, rtol=0, atol=0)


def test_without_half_heads_kernel_warns_once_and_keeps_q8k8(monkeypatch, caplog):
    """An MSA without the heads-per-KV patch: 8 Q heads per KV head warn once
    and prefill on the dequantize + Q8K8 path."""
    monkeypatch.setattr(
        msa_plan, "MSA_V1_PREFILL_ATTENTION_Q4_HALF_HEADS_AVAILABLE", False
    )
    monkeypatch.setattr(msa_plan, "_prefill_q4_half_heads_ready", None)
    main, index = _pools(1)
    plan = _plan(1, qmul4=True)
    q, topk = _fp8(plan.total_q, 8, 128, seed=2), _topk(plan, index, 1)
    with caplog.at_level(logging.WARNING, logger=msa_plan.__name__):
        for _ in range(2):
            _attend(plan, main, q, topk)
            assert isinstance(plan.attention, msa_plan._PrefillAttentionWrapper)
    warnings = [r for r in caplog.records if "Q heads per KV head" in r.getMessage()]
    assert len(warnings) == 1
