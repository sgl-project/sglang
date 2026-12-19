"""Shared-KV prefill attention for PPLX isolated questions. Inference only."""

from __future__ import annotations

from itertools import pairwise

import msgspec
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

# One descriptor per query tile, independent of the number of context tokens.
QUERY_TILE = 64


class SharedKVPlan(msgspec.Struct, frozen=True):
    cu_contexts: torch.Tensor
    cu_requests: torch.Tensor
    tiles: torch.Tensor
    max_context: int
    max_request: int
    tokens: int
    context_tokens: int


if triton is not None:

    @triton.jit
    def _questions(
        Q,
        K,
        V,
        Out,
        Tiles,
        scale,
        SQ,
        HQ,
        SK,
        HK,
        SV,
        HV,
        SO,
        HO,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
    ):
        # Neighboring programs for a KV head reuse context blocks through L2.
        tile = Tiles + tl.program_id(0) * 5
        head = tl.program_id(1)
        kv_head = head // GROUP
        context = tl.load(tile)
        prefix = tl.load(tile + 1)
        question = tl.load(tile + 2)
        length = tl.load(tile + 3)
        rows = tl.load(tile + 4) + tl.arange(0, M)
        cols = tl.arange(0, D)
        tokens = (question + rows).to(tl.int64)
        q = tl.load(
            Q + tokens[:, None] * SQ + head * HQ + cols[None, :],
            rows[:, None] < length,
            other=0.0,
        )
        maximum = tl.full((M,), -float("inf"), tl.float32)
        denominator = tl.zeros((M,), tl.float32)
        acc = tl.zeros((M, D), tl.float32)
        # Single logical stream; a tile can straddle the context/question boundary.
        for start in range(0, prefix + length, N):
            pos = start + tl.arange(0, N)
            valid = pos < prefix + length
            idx = tl.where(pos < prefix, context + pos, question + (pos - prefix))
            idx = idx.to(tl.int64)
            k = tl.load(
                K + idx[:, None] * SK + kv_head * HK + cols[None, :],
                valid[:, None],
                other=0.0,
            )
            scores = tl.dot(q, tl.trans(k)) * (scale * 1.4426950408889634)
            scores = tl.where(valid[None, :], scores, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            p = tl.exp2(scores - new_max[:, None])
            correction = tl.exp2(maximum - new_max)
            denominator = denominator * correction + tl.sum(p, 1)
            v = tl.load(
                V + idx[:, None] * SV + kv_head * HV + cols[None, :],
                valid[:, None],
                other=0.0,
            )
            acc = tl.dot(p.to(v.dtype), v, acc * correction[:, None])
            maximum = new_max
        tl.store(
            Out + tokens[:, None] * SO + head * HO + cols[None, :],
            acc / denominator[:, None],
            rows[:, None] < length,
        )


def build_shared_kv_plan(
    *,
    context_lengths: list[int],
    question_lengths: list[int],
    owners: list[int],
    device: torch.device | str,
) -> SharedKVPlan:
    """Build tile metadata for packed (context, question...) prefill requests.

    Lengths include any delimiter or marker tokens. Every context must have
    positive length and at least one question, with owners packed in order.
    """
    if not context_lengths or len(question_lengths) != len(owners):
        raise ValueError("Expected contexts and matching question owners")
    contexts, requests, tiles = [0], [0], []
    question = 0
    for owner, length in enumerate(context_lengths):
        if length <= 0 or question == len(owners) or owners[question] != owner:
            raise ValueError("Each context must have a positive length and questions")
        start = requests[-1]
        contexts.append(contexts[-1] + length)
        begin = start + length
        while question < len(owners) and owners[question] == owner:
            size = question_lengths[question]
            if size <= 0:
                raise ValueError("Expected positive question lengths")
            for offset in range(0, size, QUERY_TILE):
                tiles.append((start, length, begin, size, offset))
            begin += size
            question += 1
        requests.append(begin)
    if question != len(owners) or requests[-1] >= 2**31:
        raise ValueError("Expected packed, ordered owners and int32 token offsets")

    def _tensor(values: list) -> torch.Tensor:
        return torch.tensor(values, device=device, dtype=torch.int32)

    return SharedKVPlan(
        cu_contexts=_tensor(contexts),
        cu_requests=_tensor(requests),
        tiles=_tensor(tiles),
        max_context=max(context_lengths),
        max_request=max(b - a for a, b in pairwise(requests)),
        tokens=requests[-1],
        context_tokens=contexts[-1],
    )


def pplx_shared_kv_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: SharedKVPlan,
    context_indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Attend context queries via varlen and questions via two-span Triton reads.

    The prefill layout supplies context_indices; only Q and output are
    gathered/scattered for multi-request batches.
    """
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape:
        raise ValueError("Expected packed [tokens, heads, head_dim] Q, K and V")
    tokens, heads, dim = q.shape
    if (
        tokens != plan.tokens
        or k.shape[0] != tokens
        or k.shape[2] != dim
        or dim not in (64, 128, 256)
        or not heads
        or not k.shape[1]
        or heads % k.shape[1]
        or context_indices.shape != (plan.context_tokens,)
        or context_indices.dtype != torch.int64
        or plan.tiles.ndim != 2
        or plan.tiles.shape[1] != 5
        or not plan.tiles.shape[0]
        or not plan.tiles.is_contiguous()
        or plan.tiles.dtype != torch.int32
    ):
        raise ValueError("Invalid Shared-KV layout, GQA ratio or head dimension")
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or not q.dtype == k.dtype == v.dtype
    ):
        raise ValueError("Shared-KV requires matching FP16 or BF16 inputs")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise ValueError("Shared-KV is inference-only")
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError("Shared-KV requires a contiguous head dimension")
    metadata = (plan.cu_contexts, plan.cu_requests, plan.tiles, context_indices)
    if not q.is_cuda or any(t.device != q.device for t in (k, v, *metadata)):
        raise ValueError("Shared-KV requires a single CUDA device")
    if triton is None:
        raise RuntimeError("triton is required for pplx_shared_kv_attention")

    from torch.nn.attention.varlen import varlen_attn

    single = plan.cu_contexts.numel() == 2
    context_q = (
        q[: plan.context_tokens] if single else q.index_select(0, context_indices)
    )
    contexts = varlen_attn(
        context_q,
        k,
        v,
        plan.cu_contexts,
        plan.cu_requests,
        plan.max_context,
        plan.max_request,
        scale=scale,
        window_size=(-1, -1),
        enable_gqa=heads != k.shape[1],
    )
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    if single:
        out[: plan.context_tokens].copy_(contexts)
    else:
        out.index_copy_(0, context_indices, contexts)

    tiles = plan.tiles
    n = 32 if dim == 256 else 64
    with torch.cuda.device(q.device):
        _questions[(tiles.shape[0], heads)](
            q,
            k,
            v,
            out,
            tiles,
            scale,
            *q.stride()[:2],
            *k.stride()[:2],
            *v.stride()[:2],
            *out.stride()[:2],
            GROUP=heads // k.shape[1],
            D=dim,
            M=QUERY_TILE,
            N=n,
            num_warps=4,
            num_stages=2,
        )
    return out


__all__ = [
    "QUERY_TILE",
    "SharedKVPlan",
    "build_shared_kv_plan",
    "pplx_shared_kv_attention",
]
