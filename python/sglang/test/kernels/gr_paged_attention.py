from dataclasses import replace
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.gr_paged_decode_attention import (
    gr_paged_decode_attention,
)
from sglang.srt.beam_search.paged_kv import (
    GRPagedBatchMetadata,
    GRPagedForwardMetadata,
)
from sglang.srt.layers.attention.gr_paged_backend import (
    GRPagedAttentionBackend,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.runtime_context import get_context


def make_backend(page_size, backend_cls=GRPagedAttentionBackend):
    with get_context().override_server_args(
        enable_gr=True,
        attention_backend="gr_paged",
        page_size=page_size,
        chunked_prefill_size=-1,
        cuda_graph_backend_decode="full",
        cuda_graph_backend_prefill="breakable",
    ):
        pool = MHATokenToKVPool(
            size=page_size,
            page_size=page_size,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=128,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        runner = SimpleNamespace(
            req_to_token_pool=None,
            token_to_kv_pool=pool,
            runner_ids=SimpleNamespace(is_translating=False),
            page_size=page_size,
            dtype=torch.bfloat16,
            kv_cache_dtype=torch.bfloat16,
            model_config=SimpleNamespace(get_num_kv_heads=lambda _: 1),
        )
        return backend_cls(runner)


def dense_attention(q, k, v, scale, offset=None):
    """Independent FP64 oracle, with explicit per-query/per-head legal keys."""
    result = torch.empty((*q.shape[:2], v.shape[-1]), dtype=q.dtype)
    groups = q.shape[1] // k.shape[1]
    for row in range(q.shape[0]):
        end = k.shape[0] if offset is None else offset + row + 1
        for head in range(q.shape[1]):
            key = k[:end, head // groups].double()
            value = v[:end, head // groups].double()
            scores = torch.mv(key, q[row, head].double()) * scale
            result[row, head] = torch.softmax(scores, 0) @ value
    return result


def prefill_references(q, k, v, scale, prefix):
    """Independent logical-KV FP64 reference and a precomputed BF16 error bound.

    Adapt FA2 v2.8.3.post2's forward-test criterion: at most twice the max
    error of a low-precision reference. Use FP64 instead of its FP32 high reference.
    This is distinct from the original atol=.002/rtol=.008 pointwise check.
    """
    groups = q.shape[1] // k.shape[1]
    key, value = (x.repeat_interleave(groups, dim=1) for x in (k, v))
    key_positions = torch.arange(k.shape[0], device=q.device)
    reference = torch.empty_like(q, dtype=torch.float64)
    key64 = key.double().permute(1, 2, 0)
    value64 = value.double().permute(1, 0, 2)
    for begin in range(0, q.shape[0], 64):
        end = min(begin + 64, q.shape[0])
        scores = q[begin:end].double().permute(1, 0, 2) @ key64 * scale
        positions = prefix + torch.arange(begin, end, device=q.device)
        scores.masked_fill_(key_positions[None, :] > positions[:, None], -torch.inf)
        reference[begin:end] = (scores.softmax(-1) @ value64).permute(1, 0, 2)

    # Scale K first and retain BF16 QK, softmax output and PV intermediates,
    # matching FA2's independent low-precision reference order.
    scores = torch.einsum("thd,shd->hts", q, key * scale)
    positions = prefix + torch.arange(q.shape[0], device=q.device)
    scores.masked_fill_(key_positions[None, :] > positions[:, None], -torch.inf)
    low = torch.einsum("hts,shd->thd", scores.softmax(-1).to(v.dtype), value)
    bound = 2 * (low.double() - reference.to(q.dtype).double()).abs().max().item()
    return reference, bound


def layout(context_k, context_v, beam_k, beam_v, page_size, ancestry):
    """Scatter known logical KV onto nonadjacent pages; poison padding."""
    context_len, kv_heads, dim = context_k.shape
    device = context_k.device
    steps, width = beam_k.shape[:2]
    context_page_count = (context_len + page_size - 1) // page_size
    step_page_count = (width + page_size - 1) // page_size
    page_ids = torch.arange(
        1, 2 * (context_page_count + steps * step_page_count), 2, device=device
    )
    context_pages = page_ids[:context_page_count]
    beam_pages = page_ids[context_page_count:].reshape(steps, step_page_count)
    pool_shape = (int(page_ids[-1] + 1) * page_size, kv_heads, dim)
    key_pool = torch.full(pool_shape, torch.nan, dtype=context_k.dtype, device=device)
    value_pool = torch.full_like(key_pool, torch.nan)
    positions = torch.arange(context_len, device=device)
    context_locs = (
        context_pages[positions // page_size] * page_size + positions % page_size
    )
    key_pool[context_locs] = context_k
    value_pool[context_locs] = context_v
    columns = torch.arange(width, device=device)
    for step in range(steps):
        slots = beam_pages[step, columns // page_size] * page_size + columns % page_size
        key_pool[slots] = beam_k[step]
        value_pool[slots] = beam_v[step]
    metadata = GRPagedForwardMetadata(
        page_size=page_size,
        context_len=context_len,
        beam_width=width,
        step=steps - 1,
        context_locs=context_locs,
        context_pages=context_pages,
        beam_pages=beam_pages,
        topk_indices=ancestry,
        out_cache_loc=slots,
    )
    return key_pool, value_pool, metadata


def cute_decode_attention(q, key_pool, value_pool, metadata, scale):
    """Adapt the existing single-group cases to the batched CUDA interface."""
    device = q.device
    return gr_paged_decode_attention(
        q=q.unsqueeze(0),
        key_pool=key_pool,
        value_pool=value_pool,
        context_pages=metadata.context_pages.to(device).unsqueeze(0),
        beam_pages=metadata.beam_pages.to(device).unsqueeze(0),
        ancestor_columns=metadata.topk_indices.to(device).unsqueeze(0),
        context_lens=torch.tensor(
            [metadata.context_len], dtype=torch.int32, device=device
        ),
        history_lens=torch.tensor(
            [metadata.step + 1], dtype=torch.int32, device=device
        ),
        page_size=metadata.page_size,
        scale=scale,
    ).squeeze(0)


def batched_decode_case(batch=8, *, dim=2, page_size=16, device="cpu"):
    width, heads, kv_heads = 5, 2, 1
    queries, expected, keys, values, groups = [], [], [], [], []
    page_offset = 0
    for b, context_len in enumerate((1, 17, 35, 129, 257, 513, 769, 913)[:batch]):
        steps = b % 3 + 1
        context_k = torch.randn(context_len, kv_heads, dim).bfloat16()
        context_v = torch.randn_like(context_k)
        beam_k = torch.randn(steps, width, kv_heads, dim).bfloat16()
        beam_v = torch.randn_like(beam_k)
        ancestry = torch.arange(width)[:, None].expand(width, steps).clone()
        ancestry[:, 0] = torch.arange(width) // 2 if steps > 1 else torch.arange(width)
        q = torch.randn(width, heads, dim).bfloat16()
        output = torch.empty_like(q)
        for beam in range(width):
            k = torch.cat((context_k, beam_k[torch.arange(steps), ancestry[beam]]))
            v = torch.cat((context_v, beam_v[torch.arange(steps), ancestry[beam]]))
            output[beam : beam + 1] = dense_attention(
                q[beam : beam + 1], k, v, dim**-0.5
            )
        key, value, meta = layout(
            context_k, context_v, beam_k, beam_v, page_size, ancestry
        )
        slot_offset = page_offset * page_size
        groups.append(
            replace(
                meta,
                context_locs=(meta.context_locs + slot_offset).to(device),
                context_pages=(meta.context_pages + page_offset).to(device),
                beam_pages=(meta.beam_pages + page_offset).to(device),
                topk_indices=meta.topk_indices.to(device),
                out_cache_loc=(meta.out_cache_loc + slot_offset).to(device),
                persist_current=steps < 3,
            )
        )
        page_offset += key.shape[0] // page_size
        queries.append(q)
        expected.append(output)
        keys.append(key)
        values.append(value)
    # Scheduler rows hold all leaders, then each group's remaining beams.
    q = torch.cat([x[:1] for x in queries] + [x[1:] for x in queries])
    output = torch.cat([x[:1] for x in expected] + [x[1:] for x in expected])
    return (
        q.to(device),
        output,
        torch.cat(keys).to(device),
        torch.cat(values).to(device),
        GRPagedBatchMetadata.from_groups(groups),
    )


def graph_backend(device="cpu", max_context_len=64, *, max_rows=8, page_size=16):
    backend = make_backend(page_size)
    backend.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.zeros(8, max_context_len, dtype=torch.int64, device=device),
        row_width=max_context_len,
    )
    backend.init_cuda_graph_state(max_rows, max_rows)
    return backend
