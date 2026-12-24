"""Shared builders and cleanup helpers for NPU fused sparse KV device tests."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
    resolve_sparse_kv_budget,
)
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
from sglang.srt.runtime_context import get_parallel

from sglang.test.ascend.sparse_kv_offload.mf_utils import cleanup_host_pool


def make_model_config(*, index_topk: int = 2048, num_attention_heads: int = 128):
    """Minimal DSA-family MLA config accepted by ``resolve_sparse_kv_budget``."""
    return SimpleNamespace(
        num_attention_heads=num_attention_heads,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        hf_config=SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_head_dim=128,
            index_n_heads=32,
            index_topk=index_topk,
        ),
    )


def single_rank_group() -> SimpleNamespace:
    """Minimal local attention-TP group for one-rank NPU tests."""
    return SimpleNamespace(
        rank_in_group=0,
        world_size=1,
        ranks=[0],
        cpu_group=None,
        device_group=None,
        broadcast_object=lambda obj: obj,
        barrier=lambda: None,
        broadcast=lambda tensor, src=0: tensor,
    )


@contextmanager
def single_rank_parallel_context():
    """Override parallel state so HostKVPool/LIM see a single local rank."""
    group = single_rank_group()
    with get_parallel().override(attn_tp_group=group, attn_cp_size=1):
        yield group


class IndexPool(MLATokenToKVPool):
    """Index-K-only pool adapter retaining the real manager/pool interface."""

    def __init__(self, key: torch.Tensor, num_layers: int, page_size: int = 128):
        self.key = key
        self.kv_lora_rank, self.qk_rope_head_dim = 512, 64
        self.store_dtype = torch.bfloat16
        self.start_layer, self.layer_num = 0, num_layers
        self.page_size = page_size
        self.size = key.shape[0] * page_size - page_size

    def get_index_k_buffer(self, layer):
        return self.key


def make_index_key(
    pages: int, *, device="npu", dtype=torch.bfloat16
) -> torch.Tensor:
    return torch.zeros((pages, 128, 1, 128), dtype=dtype, device=device)


def make_budget(
    *,
    request_rows: int,
    context_len: int,
    cache_tokens: int = 8192,
    num_layers: int = 2,
    top_k: int = 2048,
    copy_sfa_query_heads: int = 4,
    max_query_width: int = 1,
    resident_rows: int | None = None,
    prefill_workspace_tokens: int = 0,
    kv_bytes_per_token: int = 1152,
    kv_dtype: torch.dtype = torch.bfloat16,
):
    """Resolve a validated budget plan for synthetic device tests."""
    return resolve_sparse_kv_budget(
        model_config=make_model_config(
            index_topk=top_k, num_attention_heads=128
        ),
        page_size=128,
        request_rows=request_rows,
        resident_rows=resident_rows,
        context_len=context_len,
        num_layers=num_layers,
        top_k=top_k,
        kv_bytes_per_token=kv_bytes_per_token,
        copy_sfa_query_heads=copy_sfa_query_heads,
        kv_dtype=kv_dtype,
        cache_tokens=cache_tokens,
        max_query_width=max_query_width,
        prefill_workspace_tokens=prefill_workspace_tokens,
    )


def bind_budget(budget, index_pool: IndexPool):
    """Bind the Indexer K pool layout to ``budget`` and expose it on the pool."""
    budget.bind_index_k_pool(index_pool)
    index_pool.sparse_kv_budget_plan = budget
    return budget


def cleanup_manager(manager) -> None:
    """Free a real ``FusedSparseKVCacheManager`` HostKVPool allocation."""
    if manager is None:
        return
    cleanup_host_pool(getattr(manager, "host_pool", None))
