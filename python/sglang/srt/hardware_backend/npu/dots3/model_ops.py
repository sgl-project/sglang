"""Model-side Ascend NPU implementations for Dots3 target, draft, and multimodal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.dots_hybrid_backend import (
    DotsSWAMLAAttnBackend,
    DotsSWAMLAPrefillMetadata,
    _normalize_page_table_rows,
)
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

__all__ = [
    "AscendDotsSWAMLAAttnBackend",
    "AscendDotsSWAMLAPrefillMetadata",
    "forward_dense_kvlora_swa_npu",
    "supports_fp8_vision_moe",
    "varlen_attention",
    "wrap_attention_backend",
    "wrap_draft_decode_backend",
    "wrap_swa_backend",
]


@dataclass
class AscendDotsSWAMLAPrefillMetadata(DotsSWAMLAPrefillMetadata):
    actual_seq_lengths_q: list[int] | None = None
    actual_seq_lengths_kv: list[int] | None = None


def supports_fp8_vision_moe() -> bool:
    """Whether Ascend NPU supports Dots3 FP8 vision MoE (DeepGEMM path)."""
    return False


def forward_dense_kvlora_swa_npu(
    reshape_q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    layer: RadixAttention,
    kv_cache_dim: int,
    head_dim_v: int,
    window_size: int,
    page_size: int,
) -> torch.Tensor:
    """Static-shape PyTorch dense KV-LoRA SWA decode for Ascend NPU.

    Supports arbitrary ``page_size`` (e.g., 64 or 128) and arbitrary ``s_q``
    without host syncs so it remains ACLGraph-capturable.
    """
    bs, s_q, num_heads, qk_dim = reshape_q.shape
    if qk_dim != kv_cache_dim:
        raise ValueError(
            f"SWA MLA NPU fallback got q dim {qk_dim}, "
            f"expected kv_cache_dim {kv_cache_dim}."
        )
    if bs == 0:
        return reshape_q.new_empty((0, s_q, num_heads, head_dim_v))

    device = reshape_q.device
    k_cache_flat = k_cache.reshape(-1, kv_cache_dim)
    k_cache_num_tokens = k_cache_flat.shape[0]
    block_table_num_pages = block_table.shape[1]

    gather_len = ((window_size + s_q - 1 + 7) // 8) * 8
    cache_seqlens_i64 = cache_seqlens.to(torch.int64)
    gather_start = torch.clamp(cache_seqlens_i64 - gather_len, min=0)
    offs_t = torch.arange(gather_len, device=device, dtype=torch.int64)
    logical_token = gather_start.unsqueeze(1) + offs_t.unsqueeze(0)
    logical_valid = (logical_token >= 0) & (
        logical_token < cache_seqlens_i64.unsqueeze(1)
    )

    logical_page = torch.div(logical_token, page_size, rounding_mode="floor")
    intra_page = logical_token - logical_page * page_size
    page_table_valid = logical_valid & (logical_page < block_table_num_pages)

    if block_table_num_pages > 0:
        safe_page = logical_page.clamp(0, block_table_num_pages - 1)
        physical_page = torch.gather(block_table.to(torch.int64), 1, safe_page)
    else:
        physical_page = torch.full_like(logical_page, -1)

    physical_token = physical_page * page_size + intra_page
    physical_valid = (
        page_table_valid
        & (physical_page >= 0)
        & (physical_token >= 0)
        & (physical_token < k_cache_num_tokens)
    )
    safe_phys = physical_token.clamp(0, max(k_cache_num_tokens - 1, 0))
    kv_latent = k_cache_flat.index_select(0, safe_phys.reshape(-1)).view(
        bs, gather_len, kv_cache_dim
    )
    kv_latent = kv_latent.masked_fill(~physical_valid.unsqueeze(-1), 0)

    q_for_scores = reshape_q.reshape(bs, s_q * num_heads, qk_dim)
    scores = torch.bmm(q_for_scores, kv_latent.transpose(1, 2)).view(
        bs, s_q, num_heads, gather_len
    )
    scores = scores.float() * layer.scaling

    q_offs = torch.arange(s_q, device=device, dtype=torch.int64)
    q_pos = (cache_seqlens_i64.unsqueeze(1) - s_q + q_offs.unsqueeze(0)).unsqueeze(2)
    kv_pos = logical_token.unsqueeze(1)
    valid = (
        physical_valid.unsqueeze(1)
        & (kv_pos <= q_pos)
        & (kv_pos >= q_pos - window_size + 1)
        & (q_pos >= 0)
    )
    scores = scores.masked_fill(~valid.unsqueeze(2), -3.4028234663852886e38)

    probs = torch.softmax(scores, dim=-1)
    has_valid = valid.any(dim=-1, keepdim=True).unsqueeze(2)
    probs = (probs * has_valid).to(reshape_q.dtype)
    return torch.bmm(
        probs.reshape(bs, s_q * num_heads, gather_len),
        kv_latent[..., :head_dim_v],
    ).view(bs, s_q, num_heads, head_dim_v)


def varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softmax_scale: float | None = None,
    causal: bool = False,
    return_softmax_lse: bool = False,
):
    """Ascend NPU varlen attention with the ``flash_attn_varlen_func`` interface."""
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    if return_softmax_lse:
        q_seqlens = cu_seqlens_q.tolist()
        k_seqlens = cu_seqlens_k.tolist()
        outs = []
        probs_list = []
        for i in range(len(q_seqlens) - 1):
            qs, qe = q_seqlens[i], q_seqlens[i + 1]
            ks, ke = k_seqlens[i], k_seqlens[i + 1]
            qb = q[qs:qe].unsqueeze(0).transpose(1, 2)
            kb = k[ks:ke].unsqueeze(0).transpose(1, 2)
            vb = v[ks:ke].unsqueeze(0).transpose(1, 2)
            scores = torch.matmul(qb, kb.transpose(-2, -1)) * scale
            if causal:
                seq_len = scores.shape[-1]
                causal_mask = torch.ones(
                    seq_len, seq_len, dtype=torch.bool, device=scores.device
                ).triu(1)
                scores.masked_fill_(causal_mask, torch.finfo(scores.dtype).min)
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(qb.dtype)
            out_b = torch.matmul(probs, vb).transpose(1, 2).squeeze(0)
            outs.append(out_b)
            probs_list.append(probs)
        return torch.cat(outs, dim=0), probs_list

    import torch_npu

    actual_q = cu_seqlens_q[1:].to(torch.int64).tolist()
    actual_kv = cu_seqlens_k[1:].to(torch.int64).tolist()
    atten_mask = None
    if causal:
        atten_mask = torch.triu(
            torch.ones((2048, 2048), dtype=torch.bool, device=q.device),
            diagonal=1,
        )
    attn_output, _ = torch_npu.npu_fused_infer_attention_score(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        num_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        input_layout="TND",
        scale=scale,
        sparse_mode=3 if causal else 0,
        atten_mask=atten_mask,
        actual_seq_lengths=actual_q,
        actual_seq_lengths_kv=actual_kv,
    )
    return attn_output


class AscendDotsSWAMLAAttnBackend(DotsSWAMLAAttnBackend):
    """Ascend NPU latent-cache SWA wrapper selected once when wrapping Ascend."""

    def __init__(self, backend: AttentionBackend):
        super().__init__(backend)
        self.full_attn_backend = backend
        self._npu_swa_mask: torch.Tensor | None = None

    def __getattr__(self, name: str):
        backend = self.__dict__.get("backend")
        if backend is not None:
            return getattr(backend, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def _is_metadata_stale(self, metadata, forward_batch: ForwardBatch) -> bool:
        if metadata is None:
            return False
        bs = forward_batch.batch_size
        bt_swa = getattr(metadata, "block_tables_swa", None)
        if bt_swa is not None and bt_swa.shape[0] != bs:
            return True
        bt = getattr(metadata, "block_tables", None)
        if bt is not None and bt.shape[0] != bs:
            return True
        swa_loc = getattr(metadata, "swa_out_cache_loc", None)
        out_loc = forward_batch.out_cache_loc
        return (
            swa_loc is not None
            and out_loc is not None
            and swa_loc.shape[0] != out_loc.shape[0]
        )

    def uses_flash_attention(self, forward_batch: ForwardBatch) -> bool:
        return False

    def uses_ascend_attention(self, forward_batch: ForwardBatch) -> bool:
        return True

    def _supports_draft_step_out_cache_loc(self, backend: AttentionBackend) -> bool:
        return True

    def _init_prefill_metadata(self, forward_batch: ForwardBatch):
        if not forward_batch.forward_mode.is_extend_without_speculative():
            self._prefill_metadata = None
            return

        metadata = self._active_backend.forward_metadata
        kv_indices, q_lens, kv_lens = self._collect_swa_prefill_indices(forward_batch)
        device = forward_batch.seq_lens.device
        lens_cpu = torch.tensor([0, *kv_lens], dtype=torch.int32)
        cu_seqlens_q = getattr(metadata, "cu_seqlens_q", None)
        if cu_seqlens_q is None:
            q_lens_cpu = torch.tensor([0, *q_lens], dtype=torch.int32)
            cu_seqlens_q = torch.cumsum(
                q_lens_cpu.to(device=device, non_blocking=True),
                dim=0,
                dtype=torch.int32,
            )
        max_seq_len_q = getattr(metadata, "max_seq_len_q", None)
        if max_seq_len_q is None:
            max_seq_len_q = max(q_lens, default=0)

        acc_q = 0
        actual_seq_lengths_q = []
        for ql in q_lens:
            acc_q += ql
            actual_seq_lengths_q.append(acc_q)
        acc_k = 0
        actual_seq_lengths_kv = []
        for kl in kv_lens:
            acc_k += kl
            actual_seq_lengths_kv.append(acc_k)

        self._prefill_metadata = AscendDotsSWAMLAPrefillMetadata(
            kv_indices=kv_indices,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=torch.cumsum(
                lens_cpu.to(device=device, non_blocking=True),
                dim=0,
                dtype=torch.int32,
            ),
            max_seq_len_q=max_seq_len_q,
            max_seq_len_k=max(kv_lens, default=0),
            actual_seq_lengths_q=actual_seq_lengths_q,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
        )

    def get_swa_mla_prefill_latent_cache(
        self, forward_batch: ForwardBatch, layer_id: int
    ):
        assert self._prefill_metadata is not None
        buf = self.token_to_kv_pool.get_combined_kv_buffer(layer_id)
        return buf.view(-1, 1, buf.shape[-1])[self._prefill_metadata.kv_indices]

    def _get_npu_swa_mask(self, device: torch.device) -> torch.Tensor:
        if self._npu_swa_mask is None or self._npu_swa_mask.device != device:
            self._npu_swa_mask = torch.triu(
                torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1
            )
        return self._npu_swa_mask

    def forward_swa_mla_expanded(self, q, k, v, layer, forward_batch=None):
        """Run dense SWA on Ascend NPU after Dots expands its compact MLA cache."""
        import torch_npu

        metadata = self._prefill_metadata
        assert metadata is not None
        if q.shape[0] == 0:
            return q.new_empty((0, layer.tp_q_head_num * layer.v_head_dim))
        q = q.view(-1, layer.tp_q_head_num, layer.head_dim)
        k = k.view(-1, layer.tp_k_head_num, layer.head_dim).to(q.dtype)
        v = v.view(-1, layer.tp_k_head_num, layer.v_head_dim).to(q.dtype)

        pad_v_to_qk = layer.v_head_dim != layer.head_dim
        if pad_v_to_qk:
            v = torch.nn.functional.pad(v, (0, layer.head_dim - layer.v_head_dim))
        atten_mask = self._get_npu_swa_mask(q.device)
        output, _ = torch_npu.npu_fused_infer_attention_score(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            num_heads=layer.tp_q_head_num,
            num_key_value_heads=layer.tp_k_head_num,
            input_layout="TND",
            scale=layer.scaling,
            sparse_mode=4,
            pre_tokens=layer.sliding_window_size,
            next_tokens=0,
            atten_mask=atten_mask,
            actual_seq_lengths=metadata.actual_seq_lengths_q,
            actual_seq_lengths_kv=metadata.actual_seq_lengths_kv,
        )
        if pad_v_to_qk:
            output = output[..., : layer.v_head_dim]
        return output.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_swa_mla_absorbed(self, q, layer, forward_batch):
        """Run decode directly against the latent SWA cache on Ascend NPU."""
        if q.shape[0] == 0:
            return q.new_empty((0, layer.tp_q_head_num * layer.v_head_dim))
        backend = self.selected_backend(forward_batch)
        self.maybe_rebuild_metadata_after_dp_padding(forward_batch)
        metadata = backend.forward_metadata
        bs = forward_batch.batch_size
        reshape_q = q.view(bs, -1, layer.tp_q_head_num, layer.head_dim)
        s_q = reshape_q.shape[1]

        base_seq_lens = forward_batch.seq_lens[:bs].to(torch.int32)
        if forward_batch.forward_mode.is_target_verify():
            cache_seqlens = base_seq_lens + s_q
        elif (
            forward_batch.forward_mode.is_decode_or_idle()
            and forward_batch.spec_info is not None
        ):
            cache_seqlens = base_seq_lens + (
                getattr(backend, "speculative_step_id", 0) + 1
            )
        else:
            cache_seqlens = base_seq_lens

        block_table = getattr(metadata, "block_tables_swa", None)
        if block_table is None:
            max_len = (
                int(cache_seqlens.max().item()) if cache_seqlens.numel() > 0 else 0
            )
            if max_len > 0:
                full_locs = backend.req_to_token_pool.req_to_token[
                    forward_batch.req_pool_indices[:bs], :max_len
                ][:, :: backend.page_size]
                block_table = (
                    backend.full_to_swa_index_mapping[full_locs] // backend.page_size
                ).to(torch.int32)
            else:
                block_table = cache_seqlens.new_zeros((bs, 1), dtype=torch.int32)
        block_table = _normalize_page_table_rows(block_table, bs)

        k_cache = self.token_to_kv_pool.get_combined_kv_buffer(layer.layer_id)
        output = forward_dense_kvlora_swa_npu(
            reshape_q=reshape_q,
            k_cache=k_cache,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            layer=layer,
            kv_cache_dim=layer.head_dim,
            head_dim_v=layer.v_head_dim,
            window_size=layer.sliding_window_size + 1,
            page_size=backend.page_size,
        )
        return output.view(-1, layer.tp_q_head_num * layer.v_head_dim)


def wrap_swa_backend(backend: AttentionBackend) -> AttentionBackend:
    """Wrap Ascend attention backends with latent-cache SWA support."""
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
        AscendAttnBackend,
    )

    if isinstance(backend, AscendAttnBackend) or (
        isinstance(backend, HybridAttnBackend)
        and (
            isinstance(backend.prefill_backend, AscendAttnBackend)
            or isinstance(backend.decode_backend, AscendAttnBackend)
        )
    ):
        return AscendDotsSWAMLAAttnBackend(backend)
    return backend


def wrap_attention_backend(runner, full_attn_backend: AttentionBackend):
    """Construct the Ascend Dots target or draft attention backend."""
    return wrap_swa_backend(full_attn_backend)


def wrap_draft_decode_backend(backend: AttentionBackend) -> AttentionBackend:
    """Wrap each per-step Ascend backend in the Dots NextN draft container."""
    spec_steps = getattr(backend, "speculative_num_steps", None)
    topk = getattr(backend, "topk", None)
    wrapped = []
    for child in backend.attn_backends:
        wrapped_child = wrap_swa_backend(child)
        if isinstance(wrapped_child, AscendDotsSWAMLAAttnBackend):
            if spec_steps is not None and not hasattr(child, "speculative_num_steps"):
                child.speculative_num_steps = spec_steps
            if topk is not None and not hasattr(child, "topk"):
                child.topk = topk
        wrapped.append(wrapped_child)
    backend.attn_backends = wrapped
    return backend
