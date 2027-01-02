from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache
from typing import List, NamedTuple, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_token_shard import (
    dsa_token_shard_gather_tokens,
    dsa_token_shard_slice,
    get_dsa_token_shard_plan,
)
from sglang.srt.layers.attention.dsa.dsa_token_shard_layout import (
    cumulative,
    plan_dsa_token_shard,
)
from sglang.srt.layers.cp.utils import cp_gather_full_sequence_states
from sglang.srt.layers.dp_attention import attn_tp_all_gather_into_tensor
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.mem_cache.kv_cache_dtype import (
    QUANT_MODE_MXFP4,
    QUANT_MODE_MXFP8,
    QUANT_MODE_TOKEN_FP8,
    QUANT_MODE_TOKEN_INT8,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_npu, print_info_once

# Tile-wave thresholds for 16x128 Cube+Vector (CV) hybrid Triton kernels:
# - MAX_FUSED_K_ROWS = 8192 (512 16-row tiles): covers full 8K chunked-prefill batches.
# - MAX_FUSED_Q_ROWS = 32768 (2048 16-row tiles): covers flattened `bs_q * n_heads`
#   across decode, MTP verify, and TP8/TP16 early-sharded 8K prefill (e.g. 512 * 64 = 32K);
#   larger unsharded prefill batches fall back to large-tile CANN operators.
MAX_FUSED_Q_ROWS = 32768
MAX_FUSED_K_ROWS = 8192

_HAS_TRITON_FUSED_INDEXER_PREP = False
if is_npu():
    from sgl_kernel_npu.operators.indexer import (
        lightning_indexer,
        mlp_lightning_indexer,
    )
    from sgl_kernel_npu.operators.quant import dynamic_quant
    from sgl_kernel_npu.operators.rope import rotary_mul

    try:
        from sgl_kernel_npu.operators.rope import fused_rope_qk_mqa
    except ImportError:
        fused_rope_qk_mqa = None

    from sglang.srt.hardware_backend.npu.attention.dsa_index_k import (
        score_sharded_index_k,
    )
    from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
        _get_float4_e2m1fn_x2_dtype,
    )
    from sglang.srt.hardware_backend.npu.utils import get_indexer_weight_stream

    try:
        from sgl_kernel_npu.operators.indexer import (
            fused_indexer_k_norm_rope_hadamard_quant,
            fused_indexer_q_rope_hadamard_quant,
        )

        _HAS_TRITON_FUSED_INDEXER_PREP = True
    except ImportError:
        pass

_use_ag_after_qlora = envs.SGLANG_USE_AG_AFTER_QLORA.get()


@lru_cache(maxsize=1)
def _create_hadamard_128_cpu() -> torch.Tensor:
    matrix = [[1.0]]
    while len(matrix) < 128:
        matrix = [row + row for row in matrix] + [
            row + [-value for value in row] for row in matrix
        ]
    return torch.tensor(matrix, dtype=torch.bfloat16)


def create_npu_hadamard_128(head_dim: int, device) -> torch.Tensor:
    assert head_dim == 128
    # Match vllm-ascend SFA: BF16 matrix, normalized once on the pool's device.
    return (_create_hadamard_128_cpu().to(device=device) / (128**0.5)).contiguous()


def prepare_interleaved_hadamard_128(hadamard: torch.Tensor) -> torch.Tensor:
    """Permute [128, 128] Hadamard rows to `[even_rope(32), odd_rope(32), nope(64)]`."""
    assert hadamard.shape == (128, 128), (
        f"Expected (128, 128) Hadamard matrix, got {tuple(hadamard.shape)}"
    )
    h_bf16 = hadamard.to(torch.bfloat16)
    return torch.cat(
        (h_bf16[0:64:2], h_bf16[1:64:2], h_bf16[64:128]), dim=0
    ).contiguous()


def _quantize_npu_indexer_activation(
    x, hadamard, dst_type, scale_type, *, kpool_query=False, quant_mode=QUANT_MODE_MXFP8
):
    # Hadamard-rotate x and quantize its 128-dim vectors for the quantized
    # lightning indexer. Returns (quantized, scale):
    #  - quant_mode 0: INT8 recipe (v1 npu_quant_lightning_indexer, quant is
    #    implied by the INT8 key dtype); quantized has x's shape in
    #    dst_type (int8) and scale is one value per token-head in
    #    scale_type (FP16), shaped x.shape[:-1].
    #  - quant_mode 1: quant_lightning_indexer (v2); quantized has x's shape
    #    in dst_type (fp8) and scale is one FP32 per token-head, shaped
    #    x.shape[:-1] + (1,).
    #  - quant_mode 3: block-32 MXFP8; quantized has x's shape in fp8 and
    #    scale holds one E8M0 byte per 32-element block, shaped
    #    x.shape[:-1] + (d/64, 2) == x.shape[:-1] + (2, 2).
    #  - quant_mode 5: block-32 MXFP4; quantized packs 2 e2m1 values per
    #    byte in float4_e2m1fn_x2, shaped x.shape[:-1] + (d//2,), with the
    #    same (2, 2) E8M0 scale tail as quant_mode 3.
    assert x.dtype == torch.bfloat16 and x.shape[-1] == 128
    if x.numel() == 0:
        if quant_mode == QUANT_MODE_TOKEN_INT8:
            return (
                torch.empty_like(x, dtype=dst_type),
                torch.empty(x.shape[:-1], dtype=scale_type, device=x.device),
            )
        if quant_mode == QUANT_MODE_TOKEN_FP8:
            return (
                torch.empty_like(x, dtype=dst_type),
                torch.zeros(x.shape[:-1] + (1,), dtype=torch.float32, device=x.device),
            )
        if quant_mode == QUANT_MODE_MXFP4:
            return (
                torch.empty(
                    x.shape[:-1] + (x.shape[-1] // 2,),
                    dtype=torch.float4_e2m1fn_x2,
                    device=x.device,
                ),
                torch.zeros(
                    x.shape[:-1] + (2, 2), dtype=torch.uint8, device=x.device
                ).view(torch.float8_e8m0fnu),
            )
        return (
            torch.empty_like(x, dtype=dst_type),
            torch.zeros(x.shape[:-1] + (2, 2), dtype=torch.uint8, device=x.device).view(
                torch.float8_e8m0fnu
            ),
        )

    if not (kpool_query and dst_type == torch.int8):
        x = x @ hadamard
    if quant_mode == QUANT_MODE_TOKEN_INT8:
        # Per-token dynamic INT8 with an FP16 scale (v1 op contract).
        quantized, scale = dynamic_quant(x.reshape(-1, 128), dst_type=dst_type)
        return quantized.reshape(x.shape), scale.to(scale_type).reshape(x.shape[:-1])
    if quant_mode == QUANT_MODE_TOKEN_FP8:
        quantized, scale = torch.ops.npu.npu_dynamic_quant(
            x.reshape(-1, 128), dst_type=dst_type
        )
        # One FP32 scale per 128-dim token-head vector.
        scale = scale.to(torch.float32).reshape(x.shape[:-1] + (1,))
        return quantized.reshape(x.shape), scale
    if quant_mode == QUANT_MODE_MXFP4:
        # The packed-FP4 dst dtype must come from torch_npu (see
        # _get_float4_e2m1fn_x2_dtype); the torch dtype object is rejected
        # by op-plugin on NPU.
        dst_type = _get_float4_e2m1fn_x2_dtype()
    quantized, scale = torch.ops.npu.npu_dynamic_mx_quant(
        x.reshape(-1, 128), dst_type=dst_type, axis=-1
    )

    # npu_dynamic_mx_quant may return the block scales as [N, 4] or [N, 2, 2];
    # normalize to the kernel's (d/64, 2) == (2, 2) layout.
    scale = scale.reshape(x.shape[:-1] + (4,)).view(x.shape[:-1] + (2, 2))
    if scale.dtype != torch.float8_e8m0fnu:
        scale = scale.view(torch.float8_e8m0fnu)

    if quant_mode == QUANT_MODE_MXFP4:
        # Packed storage: 2 e2m1 values per byte.  The op returns the
        # packed bytes tagged uint8 on this CANN build; view them as the
        # logical dtype so callers (pool scatter, kernel, empty branch)
        # can rely on float4_e2m1fn_x2.
        quantized = quantized.view(torch.float4_e2m1fn_x2)
        return quantized.reshape(x.shape[:-1] + (x.shape[-1] // 2,)), scale
    return quantized.reshape(x.shape), scale


def plan_indexer_query_shard(
    prefix_lens: List[int], extend_lens: List[int], tp_size: int, tp_rank: int
):
    """One attention-TP rank's share of an extend batch's indexer queries.

    The token shard's partition, derived rather than recomputed: the token
    shard skips this top-k's all-gather on the strength of both picking the
    same rows, so they must not be two implementations.

    Returns ``(start, rows, num_real, cum_query_lens, key_lens)``.
    """
    plan = plan_dsa_token_shard(
        extend_lens,
        [p + e for p, e in zip(prefix_lens, extend_lens)],
        tp_size,
        tp_rank,
    )
    return (
        plan.local_start,
        plan.rows,
        max(0, plan.local_end - plan.local_start),
        cumulative(plan.query_lens),
        plan.key_lens,
    )


class _IndexerQueryShard(NamedTuple):
    """This rank's query rows and how to reassemble the top-k."""

    start: int
    rows: int
    num_real: int
    total: int
    tp_size: int
    actual_seq_lengths_q: torch.Tensor
    actual_seq_lengths_kv: torch.Tensor
    request_rows: Optional[slice] = None

    def take(self, x: torch.Tensor) -> torch.Tensor:
        if self.request_rows is not None or self.num_real == self.rows:
            return x[self.start : self.start + self.num_real]
        # Padding rows lie past actual_seq_lengths_q[-1]; gather() drops them.
        out = x.new_zeros((self.rows, *x.shape[1:]))
        out[: self.num_real] = x[self.start : self.start + self.num_real]
        return out

    def gather(self, topk_indices: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """All-gather the per-rank top-k back to ``num_tokens`` rows."""
        topk_width = topk_indices.shape[-1]
        if self.request_rows is not None and self.num_real < self.rows:
            # The collective needs equal-size tiles.
            padded_topk = topk_indices.new_empty((self.rows, topk_width))
            if self.num_real:
                padded_topk[: self.num_real].copy_(topk_indices)
            topk_indices = padded_topk
        gather_rows = self.rows * self.tp_size
        out = topk_indices.new_empty((gather_rows, topk_width))
        attn_tp_all_gather_into_tensor(out, topk_indices.contiguous())
        return out[:num_tokens]

    def resolve(
        self, topk_indices: torch.Tensor, num_tokens: int, forward_batch
    ) -> torch.Tensor:
        """Full-width top-k, or local rows when only token-sharded attention
        consumes them. MTP seed export still needs batch-global row offsets.

        Sets ``npu_indexer_topk_is_local`` so attention knows which it got.
        """
        plan = get_dsa_token_shard_plan(forward_batch)
        local = plan is not None
        if local and (plan.rows != self.rows or plan.local_start != self.start):
            # Same arithmetic, but the two sites read their inputs separately;
            # if those ever drift, the gather stays correct where this would not.
            print_info_once(
                "DSA token-shard and indexer sharding disagree on the row range "
                f"(plan {plan.local_start}+{plan.rows} against shard "
                f"{self.start}+{self.rows}); keeping the top-k all-gather"
            )
            local = False
        spec_info = getattr(forward_batch, "spec_info", None)
        if getattr(spec_info, "dsa_seed_topk_capture", None) is not None:
            # write_mtp_seed selects each request's last prefill token using
            # global row indices. Keep the gather for that extra consumer;
            # attention will slice the full-width top-k back to its own rows.
            local = False
        forward_batch.npu_indexer_topk_is_local = local
        if not local:
            return self.gather(topk_indices, num_tokens)
        # Every rank logs, so a grep counts ranks: the output is identical either
        # way, which makes this line the only evidence it ran.
        print_info_once(
            "DSA token-shard: skipping the indexer top-k all-gather; each rank "
            "keeps the rows it scored"
        )
        return topk_indices


def _build_indexer_query_shard(
    forward_batch: ForwardBatch,
) -> Optional[_IndexerQueryShard]:
    parallel = get_parallel()
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    extend_lens = forward_batch.extend_seq_lens_cpu
    if (
        parallel.attn_tp_size == 1
        or forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED)
        or prefix_lens is None
        or extend_lens is None
        or sum(extend_lens) == 0
    ):
        return None
    start, rows, num_real, cum_query_lens, key_lens = plan_indexer_query_shard(
        prefix_lens, extend_lens, parallel.attn_tp_size, parallel.attn_tp_rank
    )
    # Every rank logs, so a grep counts ranks; /server_info cannot show it.
    print_info_once(
        "DSA indexer query sharding is active: prefill indexer queries split "
        f"across attn_tp_size={parallel.attn_tp_size}"
    )
    device = forward_batch.seq_lens.device
    return _IndexerQueryShard(
        start=start,
        rows=rows,
        num_real=num_real,
        total=sum(extend_lens),
        tp_size=parallel.attn_tp_size,
        actual_seq_lengths_q=torch.tensor(
            cum_query_lens, dtype=torch.int32, device=device
        ),
        actual_seq_lengths_kv=torch.tensor(key_lens, dtype=torch.int32, device=device),
    )


def _get_indexer_query_shard(
    forward_batch: ForwardBatch, num_tokens: int
) -> Optional[_IndexerQueryShard]:
    """The query shard for a prefill indexer call, or None to score every row.

    Every rank already holds the full index-K, so each scores 1/attn_tp_size of
    the queries and all-gathers the top-k: 15.97x less indexer work at 1M and
    tp16. Planned once per forward from inputs identical across the group, so
    all ranks take the collective or none do.
    """
    # Match the eager attention break's full-width layout without capturing
    # shard lengths derived from the dummy request.
    if is_in_prefill_graph_scope():
        print_info_once(
            "DSA indexer query sharding is off: prefill graph uses full queries"
        )
        return None
    if get_attn_tp_context().input_scattered:
        # A scattered input is already sliced.
        print_info_once(
            "DSA indexer query sharding is off: the attention input "
            "is scattered across the TP group"
        )
        return None
    if not hasattr(forward_batch, "npu_indexer_query_shard"):
        forward_batch.npu_indexer_query_shard = _build_indexer_query_shard(
            forward_batch
        )
    shard = forward_batch.npu_indexer_query_shard
    if shard is None:
        return None
    # SGLang pads the width to a multiple of attn_tp_size; comparing against
    # total alone would disable sharding for 15 token counts in 16.
    padded = shard.rows * shard.tp_size
    if not shard.total <= num_tokens <= padded:
        print_info_once(
            "DSA indexer query sharding is off for this forward: "
            f"num_tokens={num_tokens} is outside [{shard.total}, {padded}]"
        )
        return None
    return shard


def _build_decode_indexer_shard(
    request_width: int,
    query_ends: torch.Tensor,
    kv_lens: torch.Tensor,
    tp_size: int,
    tp_rank: int,
) -> _IndexerQueryShard:
    """Assign whole requests from the same batch layout on every TP rank."""
    batch_size = query_ends.numel()
    # Contiguous equal-capacity tiles put all collective padding after real rows.
    requests_per_rank = (batch_size + tp_size - 1) // tp_size
    request_start = min(tp_rank * requests_per_rank, batch_size)
    request_end = min(request_start + requests_per_rank, batch_size)
    request_rows = slice(request_start, request_end)
    rows = requests_per_rank * request_width
    start = request_start * request_width
    local_query_ends = query_ends[request_rows]
    if request_start < request_end:
        local_query_ends = local_query_ends - start
    return _IndexerQueryShard(
        start=start,
        rows=rows,
        num_real=(request_end - request_start) * request_width,
        total=batch_size * request_width,
        tp_size=tp_size,
        actual_seq_lengths_q=local_query_ends,
        actual_seq_lengths_kv=kv_lens[request_rows],
        request_rows=request_rows,
    )


def _get_decode_indexer_shard(
    attn_backend,
    forward_batch: ForwardBatch,
    bs: int,
    device: torch.device,
    *,
    input_on_attn_tp_slices: bool,
    actual_seq_lengths_q: Optional[torch.Tensor] = None,
    actual_seq_lengths_kv: Optional[torch.Tensor] = None,
) -> Optional[_IndexerQueryShard]:
    if not (
        getattr(attn_backend, "use_decode_indexer_request_shard", False)
        and not input_on_attn_tp_slices
    ):
        return None
    mode = forward_batch.forward_mode
    if mode.is_decode():
        request_width = 1
    elif mode.is_target_verify() and forward_batch.ragged_verify_layout is None:
        request_width = int(forward_batch.spec_info.draft_token_num)
    else:
        return None
    fmeta = attn_backend.forward_metadata
    if actual_seq_lengths_kv is None:
        actual_seq_lengths_kv = (
            fmeta.seq_lens if fmeta.seq_lens_cpu_int is None else fmeta.seq_lens_cpu_int
        )
    if actual_seq_lengths_q is None:
        actual_seq_lengths_q = fmeta.actual_seq_lengths_q
    if actual_seq_lengths_q is None:
        actual_seq_lengths_q = torch.arange(
            request_width,
            request_width + bs,
            request_width,
            dtype=torch.int32,
            device=device,
        )
    parallel = get_parallel()
    return _build_decode_indexer_shard(
        request_width,
        actual_seq_lengths_q,
        actual_seq_lengths_kv,
        parallel.attn_tp_size,
        parallel.attn_tp_rank,
    )


class _FusedPrepOutput(NamedTuple):
    """Typed Q/W/K outputs, stream events, and active query shard."""

    q: Optional[torch.Tensor]
    q_quant: Optional[torch.Tensor]
    q_scale: Optional[torch.Tensor]
    k: torch.Tensor
    k_scale: Optional[torch.Tensor]
    weights: torch.Tensor
    q_rope_event: Optional[object]
    weights_event: Optional[object]
    shard: Optional[_IndexerQueryShard]


def _get_fused_prep_static_meta(
    indexer,
) -> tuple[bool, bool, Optional[torch.Tensor], float]:
    """Cache invariant layer attributes once per Indexer instance."""
    meta = getattr(indexer, "_npu_fused_prep_meta", None)
    if meta is None:
        geom_ok = (indexer.head_dim == 128) and (
            indexer.rotary_emb is None or indexer.rope_head_dim == 64
        )
        is_lsa = bool(indexer.num_init_tokens or indexer.num_local_tokens)
        norm_bias = getattr(indexer.k_norm, "bias", None)
        is_rms = norm_bias is None
        norm_eps = float(
            getattr(
                indexer.k_norm,
                "variance_epsilon",
                getattr(indexer.k_norm, "eps", 1e-6),
            )
        )
        meta = (geom_ok and not is_lsa, is_rms, norm_bias, norm_eps)
        indexer._npu_fused_prep_meta = meta
    return meta


def _resolve_pool_hadamard(
    inner_pool, *, is_neox_style: bool, apply_rope: bool
) -> tuple[Optional[torch.Tensor], bool]:
    """Return `(hadamard_matrix, is_pre_permuted)` bound to `inner_pool` on the main stream."""
    raw_h = inner_pool.indexer_hadamard_128
    if raw_h is None or not apply_rope or is_neox_style:
        return raw_h, False
    cached = getattr(inner_pool, "_indexer_hadamard_128_interleaved", None)
    if cached is not None:
        return cached, True
    prepared = prepare_interleaved_hadamard_128(raw_h)
    if not (
        raw_h.device.type == "npu"
        and hasattr(torch, "npu")
        and torch.npu.is_current_stream_capturing()
    ):
        inner_pool._indexer_hadamard_128_interleaved = prepared
    return prepared, True


def _fuse_q_prep(
    indexer,
    q_bf16: torch.Tensor,
    q_positions: Optional[torch.Tensor],
    *,
    is_neox_style: bool,
    do_quant: bool,
    inner_pool,
    hadamard: Optional[torch.Tensor] = None,
    hadamard_is_prepared: bool = False,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Return `(q_bf16_or_none, q_quant_or_none, q_scale_or_none)` with strict dtype separation."""
    cos_sin = (
        indexer.rotary_emb.cos_sin_cache
        if (indexer.rotary_emb is not None and q_positions is not None)
        else None
    )
    out, scale = fused_indexer_q_rope_hadamard_quant(
        q_bf16,
        q_positions,
        cos_sin,
        hadamard if do_quant else None,
        is_neox_style=is_neox_style,
        do_quant=do_quant,
        dst_dtype=inner_pool.index_k_store_dtype if do_quant else torch.bfloat16,
        scale_dtype=inner_pool.index_k_scale_dtype if do_quant else torch.float32,
        hadamard_is_prepared=hadamard_is_prepared,
    )
    if do_quant:
        return None, out, scale
    return out, None, None


def _fuse_k_prep(
    indexer,
    k_proj: torch.Tensor,
    positions: Optional[torch.Tensor],
    *,
    is_neox_style: bool,
    do_quant: bool,
    inner_pool,
    hadamard: Optional[torch.Tensor] = None,
    hadamard_is_prepared: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    _, is_rms, norm_bias, norm_eps = _get_fused_prep_static_meta(indexer)
    cos_sin = (
        indexer.rotary_emb.cos_sin_cache
        if (indexer.rotary_emb is not None and positions is not None)
        else None
    )
    return fused_indexer_k_norm_rope_hadamard_quant(
        k_proj,
        indexer.k_norm.weight,
        norm_bias,
        norm_eps,
        positions,
        cos_sin,
        hadamard if do_quant else None,
        is_rms_norm=is_rms,
        is_neox_style=is_neox_style,
        do_quant=do_quant,
        dst_dtype=inner_pool.index_k_store_dtype if do_quant else torch.bfloat16,
        scale_dtype=inner_pool.index_k_scale_dtype,
        hadamard_is_prepared=hadamard_is_prepared,
    )


def _project_indexer_weights(
    indexer, x_2d: torch.Tensor
) -> tuple[torch.Tensor, Optional[object]]:
    if envs.SGLANG_NPU_USE_MULTI_STREAM.get():
        w_stream = get_indexer_weight_stream()
        w_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(w_stream):
            weights = indexer.weights_proj(x_2d.to(indexer.weights_proj.weight.dtype))[
                0
            ]
            return weights, w_stream.record_event()
    return indexer.weights_proj(x_2d.to(indexer.weights_proj.weight.dtype))[0], None


def _try_fused_prep_qwk(
    indexer,
    x: torch.Tensor,
    q_lora: torch.Tensor,
    positions: torch.Tensor,
    dynamic_scale: Optional[torch.Tensor],
    forward_batch: ForwardBatch,
    shard: Optional[_IndexerQueryShard],
    *,
    attn_backend,
    is_prefill: bool,
    input_on_attn_tp_slices: bool,
    use_fused_lim: bool,
) -> Optional[_FusedPrepOutput]:
    """Fast-path fused Q/W/K prep; returns None to fall back to native paths."""
    if not (
        _HAS_TRITON_FUSED_INDEXER_PREP and envs.SGLANG_NPU_FUSED_INDEXER_PREP.get()
    ):
        return None
    static_ok, _, _, _ = _get_fused_prep_static_meta(indexer)
    if not static_ok:
        return None

    raw_pool = get_token_to_kv_pool()
    inner_pool = (
        raw_pool.full_kv_pool if hasattr(raw_pool, "full_kv_pool") else raw_pool
    )
    use_quant = inner_pool.index_k_scale_buffer is not None
    if use_quant and inner_pool.index_k_store_dtype != torch.int8:
        return None

    bs = positions.shape[0]
    if bs > MAX_FUSED_K_ROWS:
        return None

    active_shard = shard
    if active_shard is None and not is_prefill and not use_fused_lim:
        active_shard = _get_decode_indexer_shard(
            attn_backend,
            forward_batch,
            bs,
            q_lora.device,
            input_on_attn_tp_slices=input_on_attn_tp_slices,
        )
    bs_q = (
        bs
        if active_shard is None
        else (
            active_shard.num_real
            if active_shard.request_rows is not None
            else active_shard.rows
        )
    )
    q_fuse_now = (bs_q * indexer.n_heads) <= MAX_FUSED_Q_ROWS
    q_do_quant = use_quant and not use_fused_lim
    has_rope = indexer.rotary_emb is not None
    is_neox = indexer.rotary_emb.is_neox_style if has_rope else True
    if (not has_rope and not use_quant) or (
        has_rope and not q_fuse_now and not is_neox
    ):
        return None

    # Prepare any pool-bound interleaved Hadamard matrix on the main stream
    # before fanning out side streams to avoid first-call cross-stream hazards.
    hadamard, hadamard_prepared = (
        _resolve_pool_hadamard(inner_pool, is_neox_style=is_neox, apply_rope=has_rope)
        if use_quant
        else (None, False)
    )

    # Unified Q || W || K pipeline across NeoX, Interleave, Skip-RoPE, and empty ranks.
    q: Optional[torch.Tensor] = None
    q_quant: Optional[torch.Tensor] = None
    q_scale: Optional[torch.Tensor] = None
    q_rope_event = None
    weights_event = None
    x_2d = x.view(-1, indexer.hidden_size)

    if bs_q == 0:
        q = torch.empty(
            (0, indexer.n_heads, indexer.head_dim),
            dtype=torch.bfloat16,
            device=x.device,
        )
        weights = torch.empty((0, indexer.n_heads), dtype=x.dtype, device=x.device)
    else:
        if has_rope and not q_fuse_now:
            if not hasattr(forward_batch, "npu_indexer_sin_cos_cache"):
                cos_sin = indexer.rotary_emb.cos_sin_cache[positions]
                cos, sin = cos_sin.chunk(2, dim=-1)
                cos = cos.repeat(1, 2).view(-1, 1, 1, indexer.rope_head_dim)
                sin = sin.repeat(1, 2).view(-1, 1, 1, indexer.rope_head_dim)
                forward_batch.npu_indexer_sin_cos_cache = (sin, cos)
            else:
                sin, cos = forward_batch.npu_indexer_sin_cos_cache

        weights, weights_event = _project_indexer_weights(indexer, x_2d)

        use_q_stream = has_rope and (indexer.alt_stream is not None)
        if use_q_stream:
            indexer.alt_stream.wait_stream(torch.npu.current_stream())
            q_ctx = torch.npu.stream(indexer.alt_stream)
        else:
            q_ctx = nullcontext()

        with q_ctx:
            if active_shard is not None:
                if dynamic_scale is not None:
                    dynamic_scale = active_shard.take(dynamic_scale)
                q_lora = active_shard.take(q_lora)
            q_in = (q_lora, dynamic_scale) if dynamic_scale is not None else q_lora
            q_raw = indexer.wq_b(q_in)[0].view(bs_q, indexer.n_heads, indexer.head_dim)
            if q_fuse_now and (has_rope or q_do_quant):
                q_pos = (
                    (
                        active_shard.take(positions)
                        if active_shard is not None
                        else positions
                    )
                    if has_rope
                    else None
                )
                q, q_quant, q_scale = _fuse_q_prep(
                    indexer,
                    q_raw,
                    q_pos,
                    is_neox_style=is_neox,
                    do_quant=q_do_quant,
                    inner_pool=inner_pool,
                    hadamard=hadamard,
                    hadamard_is_prepared=hadamard_prepared,
                )
            elif has_rope:
                sin_q, cos_q = (
                    (active_shard.take(sin), active_shard.take(cos))
                    if active_shard is not None
                    else (sin, cos)
                )
                q_pe, q_nope = torch.split(
                    q_raw,
                    [indexer.rope_head_dim, indexer.head_dim - indexer.rope_head_dim],
                    dim=-1,
                )
                q_pe = rotary_mul(
                    q_pe.view(bs_q, indexer.n_heads, 1, indexer.rope_head_dim),
                    cos_q,
                    sin_q,
                ).view(bs_q, indexer.n_heads, indexer.rope_head_dim)
                q = torch.cat([q_pe, q_nope], dim=-1)
            else:
                q = q_raw
            if use_q_stream:
                q_rope_event = indexer.alt_stream.record_event()

    k, k_scale = _fuse_k_prep(
        indexer,
        indexer.wk(x_2d)[0],
        positions if has_rope else None,
        is_neox_style=is_neox,
        do_quant=use_quant,
        inner_pool=inner_pool,
        hadamard=hadamard,
        hadamard_is_prepared=hadamard_prepared,
    )
    return _FusedPrepOutput(
        q=q,
        q_quant=q_quant,
        q_scale=q_scale,
        k=k,
        k_scale=k_scale,
        weights=weights,
        q_rope_event=q_rope_event,
        weights_event=weights_event,
        shard=active_shard,
    )


def _apply_local_qk_rope(rotary_emb, cos_sin, q_pe, k_pe):
    """Rotate q_pe/k_pe with one explicit preselected cos_sin table.

    Mirror of ``_apply_local_qk_rope`` in
    ``hardware_backend/npu/modules/deepseek_v2_attention_mla_npu.py`` (this
    module cannot import it without a cycle). The fused MQA kernel rotates
    both tensors with the same table, so callers that need q and k on
    different tables (token-sharded q on local rows, gathered k on full rows)
    call twice — once with ``(q_pe, q_pe)`` and once with ``(k_pe, k_pe)`` —
    keeping only the relevant output. Never touches the shared
    ``rotary_emb.sin_cos_cache``.
    """
    if fused_rope_qk_mqa is not None and q_pe.shape[0] < 65535:
        return fused_rope_qk_mqa(
            q_pe, k_pe, cos_sin, rotary_emb.rotary_dim, rotary_emb.is_neox_style
        )
    cos, sin = cos_sin.chunk(2, dim=-1)
    q_rot = rotary_emb._apply_rotary_emb_wrapped(
        q_pe[..., : rotary_emb.rotary_dim], cos, sin, rotary_emb.is_neox_style
    )
    k_rot = rotary_emb._apply_rotary_emb_wrapped(
        k_pe[..., : rotary_emb.rotary_dim], cos, sin, rotary_emb.is_neox_style
    )
    q_pe = torch.cat([q_rot, q_pe[..., rotary_emb.rotary_dim :]], dim=-1)
    k_pe = torch.cat([k_rot, k_pe[..., rotary_emb.rotary_dim :]], dim=-1)
    return q_pe, k_pe


class DSANPUIndexerMixin:
    supports_token_sharded_input = True

    def _forward_npu_lsa_indexer(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        weights: torch.Tensor,
        actual_seq_lengths_q: torch.Tensor,
        actual_seq_lengths_kv: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        """Run the LongCat Sparse Attention (LSA) indexer."""
        if actual_seq_lengths_q.numel() == 0 or query.shape[0] == 0:
            return torch.full(
                (query.shape[0], self.index_topk),
                -1,
                dtype=torch.int32,
                device=query.device,
            )

        # Unlike torch_npu's indexer, the LSA operator takes leading-zero
        # INT64 cumulative lengths for BOTH Q and KV. KV includes cached tokens.
        q_ends = actual_seq_lengths_q.to(device=query.device, dtype=torch.int64)
        kv_lengths = actual_seq_lengths_kv.to(device=query.device, dtype=torch.int64)
        zero = q_ends.new_zeros(1)
        indices, _ = mlp_lightning_indexer(
            query,
            key,
            weights.float(),
            cur_seq_lengths_query=torch.cat((zero, q_ends)),
            cur_seq_lengths_key=torch.cat((zero, kv_lengths.cumsum(0))),
            block_table=block_table,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=self.index_topk,
            kv_block_len=1,
            q_block_len=1,
            init_num=self.num_init_tokens,
            local_num=self.num_local_tokens,
            sparse_mode=3,
            return_value=False,
        )

        # Share logical token indices with the next attention, like ordinary DSA.
        return indices.squeeze(1)

    def forward_npu(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        input_on_attn_tp_slices: bool = False,
        dynamic_scale: torch.Tensor = None,
    ) -> torch.Tensor:
        # DSA prefill CP metadata is Ascend-local and is first consumed by this
        # indexer (before the attention backend's forward_extend), so prepare it
        # here rather than in the shared eager runner.
        backend = get_attn_backend()
        attn_backend = backend
        # Hybrid models (Kimi K2/K3) wrap a full-attn and a linear backend;
        # unwrap before preparing CP metadata as well as reading it.
        if hasattr(attn_backend, "full_attn_backend"):
            attn_backend = attn_backend.full_attn_backend
        if hasattr(attn_backend, "prepare_dsa_cp_metadata"):
            attn_backend.prepare_dsa_cp_metadata(forward_batch)
        if attn_backend.forward_metadata.seq_lens_cpu_int is None:
            actual_seq_lengths_kv = attn_backend.forward_metadata.seq_lens
        else:
            actual_seq_lengths_kv = attn_backend.forward_metadata.seq_lens_cpu_int
        is_prefill = (
            forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and not forward_batch.forward_mode.is_target_verify()
        )
        use_fused_lim = not is_prefill and getattr(
            backend, "use_fused_sparse_kv", False
        )
        use_fp8_lim = use_fused_lim and backend.sparse_kv_manager.budget.uses_fp8_kv

        bs = q_lora.shape[0]
        plan = get_dsa_token_shard_plan(forward_batch) if is_prefill else None
        # The attention layer may hand us an already token-sharded input (the
        # boundary skipped its ATTN_TP hidden-states gather, see
        # --npu-dsa-stream-weights stream-qb-wkc). The boundary recorded that
        # decision on the batch at layer entry; trust it over widths, because
        # positions may arrive unpadded while x/q_lora carry this rank's rows
        # only. The shape terms stay as defensive checks: a mismatch here
        # would corrupt the KV cache silently. Only the narrow index-K is
        # all-gathered below, not the full-width hidden states.
        input_already_sharded_by_tokens = (
            plan is not None
            and getattr(forward_batch, "npu_dsa_token_sharded_input", False)
            and bs == plan.rows
            and x.shape[0] == plan.rows
            and not (_use_ag_after_qlora and input_on_attn_tp_slices)
        )
        # A rank that scores only its own rows projects only those: wq_b is
        # 25.2 MFLOP per token. k stays full width -- every rank writes the whole
        # index-K, which is what lets any of them score a subset. Neox only: the
        # other branch rotates q and k in one call. Prefill CP is excluded: its
        # indexer below knows nothing of this shard.
        uses_prefill_cp = (
            self.dsa_enable_prefill_cp and forward_batch.attn_cp_metadata is not None
        )
        shard = (
            _get_indexer_query_shard(
                forward_batch,
                # The range check wants the batch width: the plan's padded
                # width for token-sharded input, never the local bs nor raw
                # positions (which may be unpadded).
                plan.num_tokens_pad if input_already_sharded_by_tokens else bs,
            )
            if is_prefill and not uses_prefill_cp
            else None
        )
        if input_already_sharded_by_tokens and (shard is None or shard.rows != bs):
            raise RuntimeError(
                f"indexer received token-sharded input ({bs} rows) without a "
                f"matching query shard ({getattr(shard, 'rows', None)})"
            )
        q_quant: Optional[torch.Tensor] = None
        q_scale: Optional[torch.Tensor] = None
        k_scale: Optional[torch.Tensor] = None
        k_fused = False
        q_rope_event = None
        weights_event = None
        can_try_fuse = not (
            (_use_ag_after_qlora and input_on_attn_tp_slices)
            or (is_prefill and uses_prefill_cp)
            # The fused helper shards q_lora/x with the query shard, which
            # expects full-width rows; a token-sharded input is already local.
            # Exclude it here until the helper understands this layout.
            or input_already_sharded_by_tokens
        )
        fused = (
            _try_fused_prep_qwk(
                self,
                x,
                q_lora,
                positions,
                dynamic_scale,
                forward_batch,
                shard,
                attn_backend=attn_backend,
                is_prefill=is_prefill,
                input_on_attn_tp_slices=input_on_attn_tp_slices,
                use_fused_lim=use_fused_lim,
            )
            if can_try_fuse
            else None
        )
        q_sliced_early = (
            fused.shard is not None
            if fused is not None
            else (
                shard is not None
                and self.rotary_emb is not None
                and self.rotary_emb.is_neox_style
            )
        )
        if q_sliced_early and fused is None:
            if not input_already_sharded_by_tokens:
                if dynamic_scale is not None:
                    dynamic_scale = shard.take(dynamic_scale)
                q_lora = shard.take(q_lora)
            bs_q = shard.rows
        else:
            bs_q = bs

        if fused is not None:
            q, q_quant, q_scale = fused.q, fused.q_quant, fused.q_scale
            k, k_scale, weights = fused.k, fused.k_scale, fused.weights
            q_rope_event, weights_event = fused.q_rope_event, fused.weights_event
            shard = fused.shard
            indexer_weight_stream = (
                get_indexer_weight_stream() if weights_event is not None else None
            )
            k_fused = True
        elif self.rotary_emb is None:
            # skip_rope (index_rope_dim == 0, e.g. Kimi K3.1): the indexer
            # q/k carry no rope part at all, so skip the rope split/apply
            # entirely; q is all-nope and k needs no rotation.
            if envs.SGLANG_NPU_USE_MULTI_STREAM.get():
                indexer_weight_stream = get_indexer_weight_stream()
                indexer_weight_stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(indexer_weight_stream):
                    x = x.view(-1, self.hidden_size)
                    weights = self.weights_proj(x.to(self.weights_proj.weight.dtype))[0]
                    weights_event = indexer_weight_stream.record_event()
            else:
                x = x.view(-1, self.hidden_size)
                weights = self.weights_proj(x.to(self.weights_proj.weight.dtype))[0]

            q_lora = (q_lora, dynamic_scale) if dynamic_scale is not None else q_lora
            q = self.wq_b(q_lora)[0]  # [bs, 1536] @ [1536, 64 * 128] = [bs, 64 * 128]
            q = q.view(bs, self.n_heads, self.head_dim)  # [bs, 64, 128]

            k_proj = self.wk(x)[0]  # [bs, 7168] @ [7168, 128] = [bs, 128]
            k = self.k_norm(k_proj).unsqueeze(1)  # [bs, 1, 128]
            if input_already_sharded_by_tokens:
                k = dsa_token_shard_gather_tokens(k, plan)

        elif self.rotary_emb.is_neox_style:
            if not hasattr(forward_batch, "npu_indexer_sin_cos_cache"):
                # Full-width positions for the token-sharded path: the
                # gathered index-K rotates at num_tokens_pad, while positions
                # themselves may cover the real tokens only.
                if (
                    input_already_sharded_by_tokens
                    and positions.shape[0] < plan.num_tokens_pad
                ):
                    positions_full = torch.nn.functional.pad(
                        positions, (0, plan.num_tokens_pad - positions.shape[0])
                    )
                else:
                    positions_full = positions
                cos_sin = self.rotary_emb.cos_sin_cache[positions_full]
                cos, sin = cos_sin.chunk(2, dim=-1)
                cos = cos.repeat(1, 2).view(-1, 1, 1, self.rope_head_dim)
                sin = sin.repeat(1, 2).view(-1, 1, 1, self.rope_head_dim)
                forward_batch.npu_indexer_sin_cos_cache = (sin, cos)
            else:
                sin, cos = forward_batch.npu_indexer_sin_cos_cache

            # q rotates on this rank's rows; k still needs every one of them.
            sin_q, cos_q = (
                (shard.take(sin), shard.take(cos)) if q_sliced_early else (sin, cos)
            )

            if self.alt_stream is not None:
                self.alt_stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(self.alt_stream):
                    q_lora = (
                        (q_lora, dynamic_scale) if dynamic_scale is not None else q_lora
                    )
                    q = self.wq_b(q_lora)[
                        0
                    ]  # [rows, 1536] @ [1536, 64 * 128] = [rows, 64 * 128]
                    q = q.view(bs_q, self.n_heads, self.head_dim)  # [rows, 64, 128]
                    q_pe, q_nope = torch.split(
                        q,
                        [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                        dim=-1,
                    )  # [rows, 64, 64 + 64]
                    q_pe = q_pe.view(bs_q, self.n_heads, 1, self.rope_head_dim)
                    q_pe = rotary_mul(q_pe, cos_q, sin_q).view(
                        bs_q, self.n_heads, self.rope_head_dim
                    )  # [rows, n, d]
                    q = torch.cat([q_pe, q_nope], dim=-1)
                    q_rope_event = self.alt_stream.record_event()
            else:
                q_lora = (
                    (q_lora, dynamic_scale) if dynamic_scale is not None else q_lora
                )
                q = self.wq_b(q_lora)[
                    0
                ]  # [rows, 1536] @ [1536, 64 * 128] = [rows, 64 * 128]
                q = q.view(bs_q, self.n_heads, self.head_dim)  # [rows, 64, 128]
                q_pe, q_nope = torch.split(
                    q,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )  # [rows, 64, 64 + 64]
                q_pe = q_pe.view(bs_q, self.n_heads, 1, self.rope_head_dim)
                q_pe = rotary_mul(q_pe, cos_q, sin_q).view(
                    bs_q, self.n_heads, self.rope_head_dim
                )  # [rows, n, d]
                q = torch.cat([q_pe, q_nope], dim=-1)

            if envs.SGLANG_NPU_USE_MULTI_STREAM.get():
                indexer_weight_stream = get_indexer_weight_stream()
                indexer_weight_stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(indexer_weight_stream):
                    x = x.view(-1, self.hidden_size)
                    weights = self.weights_proj(x.to(self.weights_proj.weight.dtype))[0]
                    weights_event = indexer_weight_stream.record_event()
            else:
                x = x.view(-1, self.hidden_size)
                weights = self.weights_proj(x.to(self.weights_proj.weight.dtype))[0]

            k_proj = self.wk(x)[0]  # [b, s, 7168] @ [7168, 128] = [b, s, 128]
            k = self.k_norm(k_proj)
            if _use_ag_after_qlora and input_on_attn_tp_slices:
                k = scattered_to_tp_attn_full(k, forward_batch)
            if input_already_sharded_by_tokens:
                k = dsa_token_shard_gather_tokens(k, plan)
            k_pe, k_nope = torch.split(
                k,
                [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                dim=-1,
            )  # [bs, 64 + 64]

            k_pe = k_pe.view(-1, 1, 1, self.rope_head_dim)
            k_pe = rotary_mul(k_pe, cos, sin).view(
                k.shape[0], 1, self.rope_head_dim
            )  # [bs, 1, d]
            k = torch.cat([k_pe, k_nope.unsqueeze(1)], dim=-1)  # [bs, 1, 128]

        else:
            if envs.SGLANG_NPU_USE_MULTI_STREAM.get():
                indexer_weight_stream = get_indexer_weight_stream()
                indexer_weight_stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(indexer_weight_stream):
                    x = x.view(-1, self.hidden_size)
                    weights = self.weights_proj(x.to(self.weights_proj.weight.dtype))[0]
                    weights_event = indexer_weight_stream.record_event()
            else:
                x = x.view(-1, self.hidden_size)
                weights = self.weights_proj(x.to(self.weights_proj.weight.dtype))[0]

            q_lora = (q_lora, dynamic_scale) if dynamic_scale is not None else q_lora
            q = self.wq_b(q_lora)[0]  # [bs, 1536] @ [1536, 64 * 128] = [bs, 64 * 128]
            q = q.view(bs, self.n_heads, self.head_dim)  # [bs, 64, 128]
            q_pe, q_nope = torch.split(
                q,
                [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                dim=-1,
            )  # [bs, 64, 64 + 64]

            k_proj = self.wk(x)[0]  # [b, s, 7168] @ [7168, 128] = [b, s, 128]
            k = self.k_norm(k_proj)
            if input_already_sharded_by_tokens:
                k = dsa_token_shard_gather_tokens(k, plan)
            k_pe, k_nope = torch.split(
                k,
                [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                dim=-1,
            )  # [bs, 64 + 64]

            k_pe = k_pe.unsqueeze(1)

            # positions arrive unpadded on this stack while q/k are padded;
            # build a rope-width copy so the preselected sin_cos_cache and the
            # rope calls match the padded activations. Token-sharded input
            # gathers k to num_tokens_pad; full-width input is at bs.
            rope_width = plan.num_tokens_pad if input_already_sharded_by_tokens else bs
            if positions.shape[0] < rope_width:
                positions_rope = torch.nn.functional.pad(
                    positions, (0, rope_width - positions.shape[0])
                )
            else:
                positions_rope = positions

            if (
                layer_id == get_token_to_kv_pool().start_layer
                or positions_rope is not positions
            ):
                self.rotary_emb.sin_cos_cache = (
                    self.rotary_emb.cos_sin_cache.index_select(0, positions_rope)
                )

            if input_already_sharded_by_tokens:
                # q is already this rank's rows; k was just gathered to full
                # width. Rotate each with an explicit table instead of swapping
                # the process-wide RotaryEmbedding.sin_cos_cache: a local-table
                # write that raised mid-way would leave the shared cache on
                # rank-local rows for every later layer (contradicting the PR's
                # "no mutation" claim). The fused MQA kernel takes one table, so
                # rotate q with the local rows and k with the full rows in two
                # calls, mirroring the attention path.
                q_positions = dsa_token_shard_slice(positions_rope, plan)
                cos_sin_local = self.rotary_emb.cos_sin_cache.index_select(
                    0, q_positions
                )
                cos_sin_full = self.rotary_emb.cos_sin_cache.index_select(
                    0, positions_rope
                )
                q_pe = _apply_local_qk_rope(self.rotary_emb, cos_sin_local, q_pe, q_pe)[
                    0
                ]
                _, k_pe = _apply_local_qk_rope(
                    self.rotary_emb, cos_sin_full, k_pe, k_pe
                )
            else:
                q_pe, k_pe = self.rotary_emb(positions_rope, q_pe, k_pe)
            k_pe = k_pe.squeeze(1)
            q = torch.cat([q_pe, q_nope], dim=-1)
            k = torch.cat([k_pe, k_nope], dim=-1)

        if (
            is_prefill
            and self.dsa_enable_prefill_cp
            and forward_batch.attn_cp_metadata is not None
        ):
            k = cp_gather_full_sequence_states(
                k.contiguous().view(-1, self.head_dim),
                forward_batch,
                torch.npu.current_stream(),
            )

        pool = get_token_to_kv_pool()
        # The NPU hybrid full-attention pool uses compact layer IDs.
        if hasattr(pool, "full_kv_pool"):
            pool._wait_for_layer(layer_id)
            layer_id = pool._transfer_full_attention_id(layer_id)
            pool = pool.full_kv_pool
        shard_index_k = getattr(pool, "shard_index_k", False)
        indexer_cache_loc = forward_batch.out_cache_loc
        parallel = get_parallel()
        if (
            parallel.dcp_enabled
            and parallel.attn_dcp_size > 1
            and not attn_backend.is_draft_worker
            and not shard_index_k
        ):
            indexer_cache_loc = attn_backend.forward_metadata.dcp_origin_out_cache_loc
            assert indexer_cache_loc is not None, (
                "NPU DSA+DCP requires allocator-global origin_out_cache_loc metadata"
            )
            assert indexer_cache_loc.shape[0] == positions.shape[0], (
                "NPU DSA+DCP origin_out_cache_loc metadata has an incompatible "
                f"length: {indexer_cache_loc.shape[0]} != {positions.shape[0]}"
            )
        if k.shape[0] != indexer_cache_loc.shape[0]:
            # x/k arrive padded to num_tokens_pad on this stack while the
            # cache locs cover real tokens only; scatter the real rows.
            k = k[: indexer_cache_loc.shape[0]]
            if k_scale is not None:
                k_scale = k_scale[: indexer_cache_loc.shape[0]]
        use_quant_indexer = pool.index_k_scale_buffer is not None
        quant_mode = (
            getattr(pool, "indexer_quant_mode", QUANT_MODE_MXFP8)
            if use_quant_indexer
            else None
        )
        if use_quant_indexer and (self.num_init_tokens or self.num_local_tokens):
            raise NotImplementedError(
                "NPU LSA does not support quantized indexer KV. "
                "Use --kv-cache-dtype bfloat16; INT8 model weights remain supported."
            )
        if k_fused and use_quant_indexer:
            pool.set_index_k_scale_buffer(layer_id, indexer_cache_loc, k_scale)
        elif use_quant_indexer:
            k, k_scale = _quantize_npu_indexer_activation(
                k,
                pool.indexer_hadamard_128,
                pool.index_k_store_dtype,
                pool.index_k_scale_dtype,
                quant_mode=quant_mode,
            )
            pool.set_index_k_scale_buffer(layer_id, indexer_cache_loc, k_scale)
        if getattr(pool, "layer_shard_enabled", False):
            # The split pool caches the CP-gathered full-sequence index rows
            # on non-owner ranks, skipping the get-time owner broadcast.
            # Only safe when this write covers the whole read range (no
            # cached prefix), same guard as the main-KV store path.
            # cp_gathered_chunk covers the prefix-chunk patch-write: the
            # gather above ran (full-chunk rows) but a prefix remains, so
            # the write only completes a one-layer-ahead prefix broadcast.
            prefix_lens = forward_batch.extend_prefix_lens_cpu
            no_prefix = prefix_lens is not None and all(n == 0 for n in prefix_lens)
            gather_ran = (
                is_prefill
                and self.dsa_enable_prefill_cp
                and forward_batch.attn_cp_metadata is not None
            )
            pool.set_index_k_buffer(
                layer_id,
                indexer_cache_loc,
                k,
                cp_gathered_full=(gather_ran and no_prefix),
                cp_gathered_chunk=(gather_ran and not no_prefix),
            )
        else:
            pool.set_index_k_buffer(layer_id, indexer_cache_loc, k)
        if is_prefill:
            if (
                self.dsa_enable_prefill_cp
                and forward_batch.attn_cp_metadata is not None
            ):
                # V2: local metadata already prepared by prepare_dsa_cp_metadata.
                actual_seq_lengths_q = (
                    attn_backend.forward_metadata.actual_seq_lengths_q
                )
                actual_seq_lengths_kv = (
                    attn_backend.forward_metadata.actual_seq_lengths_kv
                )
            else:
                actual_seq_lengths_kv = forward_batch.seq_lens
                actual_seq_lengths_q = forward_batch.extend_seq_lens.cumsum(dim=0)
        else:
            if attn_backend.forward_metadata.actual_seq_lengths_q is None:
                if (
                    forward_batch.forward_mode.is_draft_extend_v2()
                    or forward_batch.forward_mode.is_target_verify()
                ):
                    num_draft_tokens = attn_backend.speculative_num_draft_tokens
                    actual_seq_lengths_q = torch.arange(
                        num_draft_tokens,
                        num_draft_tokens + bs,
                        num_draft_tokens,
                        dtype=torch.int32,
                        device=k.device,
                    )
                else:
                    actual_seq_lengths_q = torch.tensor(
                        [1 + i * 1 for i in range(bs)],
                        dtype=torch.int32,
                        device=k.device,
                    )
            else:
                actual_seq_lengths_q = (
                    attn_backend.forward_metadata.actual_seq_lengths_q
                )

        past_key_states = pool.get_index_k_buffer(layer_id)

        if (
            self.rotary_emb is not None
            and q_rope_event is not None
            and self.alt_stream is not None
        ):
            forward_stream = torch.npu.current_stream()
            forward_stream.wait_event(q_rope_event)
            # LIM relies on the caller to keep auxiliary-stream inputs alive.
            q_rec_stream = forward_stream if use_fused_lim else self.alt_stream
            for _t in (q, q_quant, q_scale):
                if _t is not None:
                    _t.record_stream(q_rec_stream)
        if envs.SGLANG_NPU_USE_MULTI_STREAM.get() and weights_event is not None:
            forward_stream = torch.npu.current_stream()
            forward_stream.wait_event(weights_event)
            if use_fused_lim:
                weights.record_stream(forward_stream)
        if _use_ag_after_qlora and input_on_attn_tp_slices:
            weights = scattered_to_tp_attn_full(weights, forward_batch)
        # Take block tables from the (hybrid-unwrapped) full-attn backend:
        # Kimi K2/K3 wrap full-attn + linear backends and the metadata lives
        # on the full-attn side (see the unwrap at the top of forward_npu).
        metadata = attn_backend.forward_metadata
        block_table = metadata.block_tables
        if shard_index_k:
            if not is_prefill:
                if forward_batch.forward_mode.is_target_verify():
                    seq_lens = metadata.dcp_spec_seq_lens
                    local_block_table = metadata.dcp_spec_block_tables
                else:
                    seq_lens = metadata.dcp_seq_lens
                    local_block_table = metadata.dcp_block_tables
                return score_sharded_index_k(
                    q.view(-1, self.n_heads, self.head_dim),
                    past_key_states,
                    weights,
                    self.index_topk,
                    seq_lens,
                    local_block_table,
                    parallel.dcp_group,
                )
            pages, block_table = metadata.index_k_prefill_gather_plan
            local_keys = past_key_states.index_select(0, pages)
            # Insert rank after the token axis to restore token order in each request.
            past_key_states = parallel.dcp_group.all_gather(local_keys, dim=2).reshape(
                -1, *past_key_states.shape[1:]
            )
        if self.num_init_tokens or self.num_local_tokens:
            return self._forward_npu_lsa_indexer(
                q.view(-1, self.n_heads, self.head_dim),
                past_key_states,
                weights,
                actual_seq_lengths_q,
                actual_seq_lengths_kv,
                block_table[: actual_seq_lengths_q.numel()]
                if is_prefill
                else block_table,
            )
        # Each TP rank needs a LIM plan for every request in its resident KV pool.
        if not use_fused_lim and shard is None and not is_prefill:
            shard = _get_decode_indexer_shard(
                attn_backend,
                forward_batch,
                bs,
                k.device,
                input_on_attn_tp_slices=input_on_attn_tp_slices,
                actual_seq_lengths_q=actual_seq_lengths_q,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
            )
        if shard is not None and shard.request_rows is not None:
            if shard.num_real == 0:
                # Empty ranks skip scoring and still join the gather.
                empty_topk = torch.empty(
                    (0, self.index_topk), dtype=torch.int32, device=k.device
                )
                return shard.resolve(empty_topk, bs, forward_batch)
            block_table = block_table[shard.request_rows]
        if (
            is_prefill
            and self.dsa_enable_prefill_cp
            and forward_batch.attn_cp_metadata is not None
            and not use_quant_indexer
        ):
            if use_quant_indexer:
                raise RuntimeError(
                    "DSANPUIndexerMixin.do_npu_cp_balance_indexer is not implemented for quantized indexer cache"
                )
            topk_indices = self.do_npu_cp_balance_indexer(
                q.view(-1, self.n_heads, self.head_dim),
                past_key_states,
                weights,
                actual_seq_lengths_q,
                actual_seq_lengths_kv,
                block_table,
            )
            return topk_indices
        else:
            if is_prefill and uses_prefill_cp:
                weights = weights.contiguous().view(-1, weights.shape[-1])
                actual_seq_lengths_q = actual_seq_lengths_q.to(q.device)
            elif is_prefill:
                block_table = block_table[: actual_seq_lengths_q.size(0)]
            query_scale = None
            if q_quant is not None:
                query = q_quant.view(-1, self.n_heads, self.head_dim)
                query_scale = (
                    q_scale.view(-1, self.n_heads) if q_scale is not None else None
                )
            else:
                query = q.view(-1, self.n_heads, self.head_dim)
            if shard is not None:
                if not q_sliced_early and not input_already_sharded_by_tokens:
                    query = shard.take(query)
                    if query_scale is not None:
                        query_scale = shard.take(query_scale)
                # A late take: under _use_ag_after_qlora weights is gathered
                # to full width above, so an earlier slice would cut twice.
                if not input_already_sharded_by_tokens:
                    weights = shard.take(weights)
                actual_seq_lengths_q = shard.actual_seq_lengths_q
                actual_seq_lengths_kv = shard.actual_seq_lengths_kv

            if use_fused_lim:
                manager = backend.sparse_kv_manager
                metadata = backend.forward_metadata
                layer_index = layer_id - manager.start_layer
                scales = {}
                if use_fp8_lim:
                    query, query_scale = _quantize_npu_indexer_activation(
                        query,
                        pool.indexer_hadamard_128,
                        pool.index_k_store_dtype,
                        pool.index_k_scale_dtype,
                        quant_mode=quant_mode,
                    )
                    if quant_mode == QUANT_MODE_TOKEN_FP8:
                        # The fused-LIM kernel (like the v2 op, see below)
                        # takes the query descale per-(token, head) without
                        # the trailing k_n dim.
                        query_scale = query_scale.squeeze(-1)
                    scales = {
                        "query_scale": query_scale,
                        "key_scale": pool.get_index_k_scale_buffer(layer_id),
                    }
                plan = manager.lim_adapter.select(
                    query=query,
                    weights=weights,
                    key=past_key_states,
                    block_table=block_table,
                    forward_batch=forward_batch,
                    slot_pool=manager.resident_pool.device_slot_map[layer_index],
                    reuse_metadata=metadata.sparse_kv_lim_plan is not None,
                    **scales,
                )
                manager.prepare_copy_sfa_plan(plan)
                metadata.sparse_kv_lim_plan = plan
                return plan.source_ids

            if use_quant_indexer:
                if query_scale is None:
                    query, query_scale = _quantize_npu_indexer_activation(
                        query,
                        pool.indexer_hadamard_128,
                        pool.index_k_store_dtype,
                        pool.index_k_scale_dtype,
                        quant_mode=quant_mode,
                    )

                if pool.index_k_store_dtype == torch.int8:
                    # INT8 keys require FP16 weights
                    op_weights = weights.to(torch.float16)
                else:
                    op_weights = weights

                if quant_mode == QUANT_MODE_TOKEN_INT8:
                    # The INT8 recipe runs the v1 npu_quant_lightning_indexer
                    # op, where quantization is implied by the INT8 key dtype
                    # (its quant_mode args stay 0).
                    # torch_npu.npu_quant_lightning_indexer is not working
                    # for int8 cache in case of custom_ops imported;
                    # custom_ops can replace the torch_npu alias with a
                    # different schema.
                    topk_indices = torch.ops.npu.npu_quant_lightning_indexer(
                        query=query,
                        key=past_key_states,
                        weights=op_weights,
                        query_dequant_scale=query_scale,
                        key_dequant_scale=pool.get_index_k_scale_buffer(layer_id),
                        actual_seq_lengths_query=actual_seq_lengths_q.to(torch.int32),
                        actual_seq_lengths_key=actual_seq_lengths_kv.to(
                            device=k.device, dtype=torch.int32
                        ),
                        block_table=block_table,
                        layout_query="TND",
                        layout_key="PA_BSND",
                        sparse_count=self.index_topk,
                        sparse_mode=3,
                        query_quant_mode=0,
                        key_quant_mode=0,
                    ).squeeze(1)
                else:
                    if quant_mode == QUANT_MODE_TOKEN_FP8:
                        # q_descale has the same shape as w for quant_mode 1.
                        query_scale = query_scale.squeeze(-1)
                    # quant_lightning_indexer (v2) contract:
                    #  - layout_q TND: q (q_t, q_n, d) quantized, cu_seqlens_q
                    #    (b+1,) int32 required (first value 0, last value q_t)
                    #  - layout_k PA_BBND: k (block_num, block_size, k_n, d)
                    #    quantized with block_table (b, max_blocks) and
                    #    seqused_k (b,) both required
                    #  - descales: quant_mode 3/5 (MX) are E8M0, q
                    #    (q_t, q_n, d/64, 2), k (block_num, block_size, k_n,
                    #    d/64, 2); quant_mode 1 (token-wise) is FP32, q
                    #    (q_t, q_n), k (block_num, block_size, k_n)
                    #  - w is float32 (q_t, q_n)
                    # The metadata op (task list / load balancing) is
                    # pre-planned once per batch by
                    # AscendAttnBackend.init_forward_metadata (including
                    # during cuda-graph capture); fall back to computing it
                    # inline when the backend did not pre-plan it (other
                    # backends, CP, spec draft model).
                    _fm = get_attn_backend().forward_metadata
                    cu_seqlens_q = getattr(_fm, "quant_indexer_cu_seqlens_q", None)
                    seqused_k = getattr(_fm, "quant_indexer_seqused_k", None)
                    metadata = getattr(_fm, "quant_indexer_metadata", None)
                    if shard is not None:
                        # The backend pre-plan above is full-width, but the
                        # query is sharded per TP rank (prefill token shard or
                        # decode/verify request shard). cu_seqlens_q /
                        # seqused_k / metadata must be derived from the LOCAL
                        # (shard) seqlens -- force the inline fallback below.
                        cu_seqlens_q = seqused_k = metadata = None
                    if metadata is None:
                        cum_q = actual_seq_lengths_q.to(torch.int32)  # (b,) cumsum
                        cu_seqlens_q = torch.cat([cum_q.new_zeros(1), cum_q])
                        seqused_k = actual_seq_lengths_kv.to(
                            device=k.device, dtype=torch.int32
                        )
                        metadata = torch.ops.cann_ops_transformer.quant_lightning_indexer_metadata(
                            self.n_heads,
                            1,
                            self.head_dim,
                            self.index_topk,
                            quant_mode,
                            cu_seqlens_q=cu_seqlens_q,
                            seqused_k=seqused_k,
                            batch_size=int(cum_q.numel()),
                            max_seqlen_q=-1,
                            max_seqlen_k=-1,
                            layout_q="TND",
                            layout_k="PA_BBND",
                            mask_mode=3,
                            cmp_ratio=1,
                        )
                    block_table = block_table.to(torch.int32)
                    topk_indices, _ = (
                        torch.ops.cann_ops_transformer.quant_lightning_indexer(
                            query,
                            past_key_states,
                            op_weights.to(torch.float32),
                            query_scale,
                            pool.get_index_k_scale_buffer(layer_id),
                            self.index_topk,
                            quant_mode,
                            cu_seqlens_q=cu_seqlens_q,
                            seqused_k=seqused_k,
                            block_table=block_table,
                            metadata=metadata,
                            max_seqlen_q=-1,
                            layout_q="TND",
                            layout_k="PA_BBND",
                            mask_mode=3,
                            cmp_ratio=1,
                        )
                    )
                    topk_indices = topk_indices.squeeze(1)
            else:
                topk_indices = lightning_indexer(
                    query=query,
                    key=past_key_states,
                    weights=weights,
                    actual_seq_lengths_query=actual_seq_lengths_q.to(torch.int32),
                    actual_seq_lengths_key=actual_seq_lengths_kv.to(k.device).to(
                        torch.int32
                    ),
                    block_table=block_table,
                    layout_query="TND",
                    layout_key="PA_BSND",
                    sparse_count=self.index_topk,
                    sparse_mode=3,
                )[0].squeeze(1)
            if shard is not None:
                # The full width for the gather, NOT query.shape[0] (already
                # cut).
                num_query_tokens = (
                    plan.num_tokens_pad if input_already_sharded_by_tokens else bs
                )
                topk_indices = shard.resolve(
                    topk_indices, num_query_tokens, forward_batch
                )
            else:
                forward_batch.npu_indexer_topk_is_local = False
            # Keep DSA top-k as [T, K]; NPU attention expands it when needed.
            return topk_indices

    def do_npu_cp_balance_indexer(
        self,
        q,
        past_key_states,
        indexer_weights,
        actual_seq_lengths_q,
        actual_seq_lengths_kv,
        block_table,
    ):
        # V2: Q is local (sharded); single indexer call against full KV.
        if indexer_weights is not None:
            indexer_weights = indexer_weights.contiguous().view(
                -1, indexer_weights.shape[-1]
            )
        topk_indices = lightning_indexer(
            query=q,
            key=past_key_states,
            weights=indexer_weights,
            actual_seq_lengths_query=actual_seq_lengths_q.to(
                device=q.device, dtype=torch.int32
            ),
            actual_seq_lengths_key=actual_seq_lengths_kv.to(
                device=q.device, dtype=torch.int32
            ),
            block_table=block_table,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=self.index_topk,
            sparse_mode=3,
        )
        return topk_indices[0].squeeze(1)


def scattered_to_tp_attn_full(
    hidden_states: torch.Tensor,
    forward_batch,
) -> torch.Tensor:
    hidden_states, local_hidden_states = (
        torch.empty(
            (forward_batch.input_ids.shape[0], hidden_states.shape[1]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        ),
        hidden_states,
    )
    attn_tp_all_gather_into_tensor(hidden_states, local_hidden_states.contiguous())
    return hidden_states
