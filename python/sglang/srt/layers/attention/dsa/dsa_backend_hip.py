"""Kimi-K3.1 ROCm DSA partials over this rank's fp8_ds_mla shard."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.dsa.sparse_mla_decode_gfx950 import (
    sparse_mla_decode_gfx950,
    supports_sparse_mla_decode_gfx950,
)
from sglang.srt.utils import is_gfx95_supported

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa_backend import (
        DeepseekSparseAttnBackend,
        DSAMetadata,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode

_is_gfx95 = is_gfx95_supported()


def _use_bf16_sparse_mla_decode_hip() -> bool:
    return os.environ.get("SGLANG_ROCM_SPARSE_MLA_DECODE_BF16_HIP", "1") != "0"


def sharded_index_k_ctx_lens(
    backend: DeepseekSparseAttnBackend,
    forward_mode: ForwardMode,
    cache_seqlens_int32: torch.Tensor,
    seqlens_expanded: torch.Tensor,
    bs: int,
) -> Optional[torch.Tensor]:
    """The paged_mqa_ctx_lens_2d of a decode or target-verify batch on a sharded
    index-K: this rank's index-K lengths, without DeepGEMM's schedule; else None."""
    if not (
        backend.dsa_shards_index_k
        and (forward_mode.is_decode_or_idle() or forward_mode.is_target_verify())
    ):
        return None
    return backend._build_paged_mqa_schedule_2d_ctx_lens(
        forward_mode, cache_seqlens_int32, seqlens_expanded, bs
    )


def forward_triton_dcp_partial(
    backend: DeepseekSparseAttnBackend,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    layer: RadixAttention,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A decode or target-verify layer over this rank's KV shard: (o [T, H, D],
    natural-log lse [T, H]) for the merge, as _forward_flashmla_kv's
    dcp_partial returns."""
    # the indexer's local slots (dcp_local_topk) and their counts
    topk_length = backend.forward_metadata.dcp_topk_length
    pad = page_table_1.shape[0] - topk_length.shape[0]
    if pad > 0:  # padded rows (DP / attention-TP padding) select nothing
        topk_length = torch.nn.functional.pad(topk_length, (0, pad))
    # Each rank holds about 1/N of the global top-k; bound rows by their share.
    expected_topk = -(-page_table_1.shape[-1] // backend.attn_dcp_size)
    # gfx950: native HIP sparse MLA decode for fp8_ds_mla (656 B) and BF16 (1152 B) KV
    prequant_q = layer.__dict__.pop("_prequant_dcp_q", None)
    if (
        _is_gfx95
        and q_rope.dtype == torch.bfloat16
        and supports_sparse_mla_decode_gfx950(
            q_nope,
            kv_cache,
            layer.v_head_dim,
            allow_bf16=_use_bf16_sparse_mla_decode_hip(),
        )
    ):
        if prequant_q is not None and (
            prequant_q[0].shape[0] != q_nope.shape[0]
            or prequant_q[0].shape[1] != q_nope.shape[1]
        ):
            prequant_q = None
        o, lse = sparse_mla_decode_gfx950(
            q_nope=q_nope,
            q_rope=q_rope,
            kv=kv_cache,
            indices=page_table_1.unsqueeze(1),
            sm_scale=layer.scaling,
            topk_length=topk_length,
            expected_topk=expected_topk,
            prequant_q=prequant_q,
        )
        return o.squeeze(0), lse

    from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
        triton_sparse_mla_decode_splitk,
    )

    stream_id = int(torch.cuda.current_stream(q_nope.device).cuda_stream)
    workspace = backend._triton_sparse_mla_workspaces.setdefault(stream_id, [])
    o, lse = triton_sparse_mla_decode_splitk(
        q_nope=q_nope,
        q_rope=q_rope,
        kv=kv_cache,
        indices=page_table_1.unsqueeze(1),
        sm_scale=layer.scaling,
        d_v=layer.v_head_dim,
        workspace=workspace,
        return_lse=True,
        lengths=topk_length,
        expected_topk=expected_topk,
        natural_lse=True,
    )
    return o.squeeze(0), lse


def dcp_gather_kv_cache(
    backend: DeepseekSparseAttnBackend,
    kv_cache: torch.Tensor,
    forward_batch: ForwardBatch,
    metadata: DSAMetadata,
) -> torch.Tensor:
    """``DeepseekSparseAttnBackend.dcp_gather_kv_cache``: the send buffer is read
    straight from this rank's cache rows and the output is page-padded in place."""
    from sglang.srt.layers.attention.dsa.dsa_dcp_sharded_hip import (
        dcp_gather_request_rows,
    )

    assert metadata.dcp_local_kv_rows is not None
    rows = kv_cache.view(torch.uint8).view(-1, backend.kv_cache_dim)
    gathered = dcp_gather_request_rows(
        rows,
        forward_batch.seq_lens_cpu,
        row_ids=metadata.dcp_local_kv_rows,
        page_size=backend.physical_page_size,
    )
    return gathered.view(kv_cache.dtype)


def _get_dcp_kv_gather_buf(
    device: torch.device, num_rows: int, row_bytes: int
) -> torch.Tensor:
    from sglang.kernels.ops.prefill_scratch_hip import get_prefill_scratch_bytes

    return get_prefill_scratch_bytes(device, num_rows * row_bytes).view(
        num_rows, row_bytes
    )


def dcp_gather_kv_cache_raw(
    backend: DeepseekSparseAttnBackend,
    kv_cache: torch.Tensor,
    forward_batch: ForwardBatch,
    metadata: DSAMetadata,
    num_q_tokens: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int, int, int]]:
    """Zero-deinterleave DCP prefill KV gather for sparse_mla_prefill_gfx950:
    gathers this rank's 656-B rows via a vectorized uint4 HIP kernel, runs one
    float32-viewed all-gather (unlocking AITER custom AG <= 16 MiB), and returns
    the raw rank-major gathered buffer plus the per-token remap tuple so
    sparse_mla_prefill_gfx950 remaps indices in SALU with zero HBM de-interleave
    copy and zero second KV buffer allocation."""
    from sglang.kernels.ops.attention.dsa.dcp_prefill_gather_hip import (
        dcp_kv_gather_send_hip,
        dcp_sparse_mla_remap_plan,
    )
    from sglang.srt.runtime_context import get_parallel

    assert metadata.dcp_local_kv_rows is not None
    assert forward_batch.seq_lens_cpu is not None
    assert metadata.dsa_extend_seq_lens_list is not None
    parallel = get_parallel()
    dcp_size = parallel.dcp_size
    dcp_rank = parallel.dcp_rank
    rows = kv_cache.view(torch.uint8).view(-1, backend.kv_cache_dim)
    send, num_slots = dcp_kv_gather_send_hip(
        rows,
        metadata.dcp_local_kv_rows,
        forward_batch.seq_lens_cpu,
        dcp_size,
        dcp_rank,
    )
    gathered = _get_dcp_kv_gather_buf(
        rows.device, dcp_size * num_slots, backend.kv_cache_dim
    )
    if num_slots > 0:
        parallel.dcp_group.all_gather_into_tensor(
            gathered.view(torch.float32), send.view(torch.float32)
        )
    del send
    dcp_remap = dcp_sparse_mla_remap_plan(
        forward_batch.seq_lens_cpu,
        metadata.dsa_extend_seq_lens_list,
        num_q_tokens,
        dcp_size,
        kv_cache.device,
    )
    return gathered.view(kv_cache.dtype), dcp_remap
