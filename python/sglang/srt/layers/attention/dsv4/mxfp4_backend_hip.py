"""Native MXFP4 KV path of the DeepSeek-V4.1 HIP radix backend.

Selected by ``--kv-cache-dtype mxfp4_dsv41 --dsv4-attn-backend mxfp4_sparse_mla``.
Attention reads the 368-byte rows directly; compression reuses the FP8 path's
fused C1/C2 kernels and stores their finished output as MXFP4 rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
    c1_decode_norm_rope_store,
    c2_decode_norm_rope_store,
    c2_prefill_norm_rope_store,
)
from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.attention import (
    dsv41_mxfp4_decode,
    dsv41_mxfp4_prefill,
)
from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4
from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import store_index_k_split

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsv4.metadata import DSV4AttnMetadata
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool


def _rows(indices: torch.Tensor, lengths: torch.Tensor):
    lengths = lengths.reshape(-1)
    return indices.reshape(lengths.shape[0], -1), lengths


def forward_mxfp4_attention(
    *,
    q: torch.Tensor,
    pool: DeepSeekV4TokenToKVPool,
    core_attn_metadata: DSV4AttnMetadata,
    layer_id: int,
    compress_ratio: int,
    is_prefill: bool,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    inv_rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    if not q.shape[0]:
        return torch.empty_like(q)
    assert attn_sink is not None, "DeepSeek-V4.1 attention always has a sink"
    swa_indices, swa_lengths = _rows(
        core_attn_metadata.swa_page_indices, core_attn_metadata.swa_topk_lengths
    )
    extra_cache = extra_indices = extra_lengths = None
    if compress_ratio:
        extra_cache = pool.get_extra_mxfp4_views(layer_id)
        assert extra_cache is not None, f"layer {layer_id} has no compressed rows"
        extra_indices, extra_lengths = _rows(
            core_attn_metadata.sparse_page_indices(compress_ratio),
            core_attn_metadata.sparse_topk_lengths(compress_ratio),
        )
    attention = dsv41_mxfp4_prefill if is_prefill else dsv41_mxfp4_decode
    # raw_out_loc <= 0 and rows past the metadata are graph padding; the kernels
    # mask both on device, so no per-layer slicing runs here.
    return attention(
        q,
        pool.get_swa_mxfp4_views(layer_id),
        swa_indices,
        swa_lengths,
        attn_sink,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        softmax_scale=softmax_scale,
        live_locations=core_attn_metadata.raw_out_loc.reshape(-1),
        inv_rope=inv_rope,
    )


def low_ratio_compress_fused(
    *,
    pool: DeepSeekV4TokenToKVPool,
    core_metadata,
    layer,
    x: torch.Tensor,
    req: torch.Tensor,
    pos: torch.Tensor,
    draft_len: int,
    extend_offsets,
    projected: Optional[torch.Tensor] = None,
) -> None:
    compressor = layer.compressor
    freqs = torch.view_as_real(layer.freqs_cis).flatten(-2)
    finished = torch.empty(
        (x.shape[0], compressor.norm.weight.numel()),
        device=x.device,
        dtype=torch.bfloat16,
    )
    # Same C1/C2 kernels as the FP8 path; only the final cache store differs.
    store_kwargs = dict(
        page_size=pool.get_extra_key_page_size(layer.layer_id),
        layout=KVLayout.V4,
        finished=finished,
    )
    if layer.compress_ratio == 1:
        latent = c1_decode_norm_rope_store(
            kv_input=compressor.wkv(x) if projected is None else projected,
            norm_weight=compressor.norm.weight.data,
            positions=pos,
            out_loc=core_metadata.raw_out_loc,
            eps=compressor.norm.eps,
            freqs_cis=freqs,
            k_cache=None,
            **store_kwargs,
        )
        out_loc = core_metadata.c1_out_loc
    elif layer.compress_ratio == 2:
        state = pool.get_attention_compress_states(layer.layer_id)
        c2_kwargs = dict(
            kv_input=compressor.project_fused(x) if projected is None else projected,
            kv_state=state.kv_score_buffer.kv_score,
            norm_weight=compressor.norm.weight.data,
            positions=pos,
            req=req,
            raw_out_loc=core_metadata.raw_out_loc,
            eps=compressor.norm.eps,
            freqs_cis=freqs,
            k_cache=None,
            ring_size=state.ring_size,
            **store_kwargs,
        )
        if extend_offsets is None:
            latent = c2_decode_norm_rope_store(draft_len=draft_len, **c2_kwargs)
        else:
            extend_start_loc, extend_seq_lens = extend_offsets
            latent = c2_prefill_norm_rope_store(
                extend_start_loc=extend_start_loc,
                extend_seq_lens=extend_seq_lens,
                **c2_kwargs,
            )
        out_loc = core_metadata.c2_out_loc
    else:
        raise NotImplementedError("Native V4.1 compression requires ratio 1 or 2")
    pool.set_extra_key_buffer_fused(
        layer_id=layer.layer_id, loc=out_loc, cache_k=finished
    )
    if layer.indexer is not None and layer.indexer.owns_k:
        if not pool.low_ratio_index_k_is_split(layer.layer_id):
            raise NotImplementedError("Native HIP compression requires split index K")
        store_index_k_split(
            pool=pool,
            layer=layer,
            indexer=layer.indexer,
            latent=latent,
            freqs_cis=freqs,
            pos=pos,
            out_loc=out_loc,
            layer_id=layer.layer_id,
        )


def low_ratio_write_group(
    *,
    pool: DeepSeekV4TokenToKVPool,
    layer,
    pooled: torch.Tensor,
    slots: torch.Tensor,
    group_pos: torch.Tensor,
) -> None:
    # Reached only where the FP8 path also takes its unfused source path
    # (e.g. compact verify), so the same rounding sequence is kept.
    latent = layer.compressor.finish(pooled)
    freqs = layer.freqs_cis[group_pos]
    if layer.indexer is not None and layer.indexer.owns_k:
        pool.set_index_k_fp4(
            layer_id=layer.layer_id,
            loc=slots,
            cache_k=layer.indexer.index_keys(latent, freqs),
        )
    finished = _rope_fq4(latent, freqs, layer.rope_head_dim, compressed_kv=True)
    pool.set_extra_key_buffer_fused(
        layer_id=layer.layer_id, loc=slots, cache_k=finished
    )
