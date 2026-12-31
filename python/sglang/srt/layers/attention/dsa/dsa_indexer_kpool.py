from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import PretrainedConfig

from sglang.srt.layers.attention.dsa.dsa_indexer import (
    DUAL_STREAM_TOKEN_THRESHOLD,
    rotate_activation,
)
from sglang.srt.layers.attention.dsa import indexer_head_gate as _indexer_head_gate
from sglang.srt.layers.attention.dsa import h89_iq as _h89_iq
from sglang.srt.layers.attention.dsa import h130_front as _h130


def _h89_kg_linear(x, w):
    from sglang.srt.layers.quantization import unquant as _uq

    y = _uq._bf16_low_m_autotune(x, w, None)
    return y if y is not None else F.linear(x, w)
from sglang.srt.layers.attention.dsa import indexer_qpath_fused as _indexer_qpath
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import BaseIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers import h146_gate as _h146_gate  # noqa: E402
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.srt.layers.attention.dsa.utils import (
    aiter_can_use_preshuffle_paged_mqa,
    dsa_use_prefill_cp,
)
from sglang.srt.layers.attention.mqa_logits_utils import (
    MQA_LOGITS_MAX_BYTES_ROCM,
    mqa_logits_budget_bytes,
    mqa_logits_row_bytes,
    mqa_logits_rows_per_chunk,
    mqa_logits_should_chunk,
)
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.multi_platform import MultiPlatformOp
from sglang.srt.utils import ceil_align, is_cuda, is_gfx1250_supported, is_hip, is_npu

if is_cuda():
    try:
        import deep_gemm
    except ImportError as e:
        deep_gemm = e

if is_npu():
    try:
        import custom_ops  # noqa: F401
    except ImportError:
        pass

from sglang.srt.environ import envs
from sglang.srt.presets.glm53_flash import C1
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils import capture_mode
from sglang.srt.runtime_context import get_device, get_exec

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool


# SGLANG_OPT_INDEXER_HEAD_GATE_SIDE=1: in captured target-verify / draft-extend graphs the head gate
# (weights_proj(x) * H^-0.5, depends on x only) runs on compress_gate_stream instead of between wq_b and the
# Hadamard on the q chain. Same kernel, same numbers.
_HEAD_GATE_SIDE = os.environ.get("SGLANG_OPT_INDEXER_HEAD_GATE_SIDE", "0").strip() not in (
    "",
    "0",
)


# SGLANG_OPT_DSA_INDEXER_STREAM_SCHED=1 (H26): captured target-verify / draft-extend indexer with a dependency-minimal
# schedule. Same kernels on the same inputs (bit-exact), only the graph edges change:
#   - the head gate runs on its own stream (it no longer sits ahead of the compress-gate GEMM),
#   - the k chain (wk, k_norm) and the k-pool write run on alt_stream joined only to the compress gate
#     (not to wq_b on the main stream),
#   - the paged-MQA / top-k metadata (pooled page table, DeepGEMM schedule) is built on the head-gate
#     stream, off the q chain (draft extend builds it per call).
_TP4_GATE_NORM_WRITE = C1 and os.environ.get("SGLANG_OPT_DSA_TP4_KPOOL_NORM_WRITE", "0") == "1"
_TP4_BATCH_LN = not C1 and os.environ.get("SGLANG_OPT_DSA_TP4_BATCH_LN", "0") == "1"
_H26_LAYER_NORM_WRITE = os.environ.get("SGLANG_OPT_KPOOL_VERIFY_LN_SM103", "0") == "1"
_TP4_GATE_PRELAUNCH = os.environ.get("SGLANG_OPT_DSA_TP4_KPOOL_PRELAUNCH", "0") == "1"
_H26_DSA_SCHED = os.environ.get("SGLANG_OPT_DSA_INDEXER_STREAM_SCHED", "0").strip() not in ("", "0")
# SGLANG_OPT_DSA_INDEXER_PRELAUNCH=1 (with DSA_SCHED): the x-only indexer ops (head gate + compress gate and
# wk -> k_norm) are forked from the layer input, before fused_a, instead of after the q/kv norms, and the absorb
# chain is captured after wq_b (v1: H26_PRELAUNCH=2 + H26_ABSORB_AFTER_WQB=1; the head-gate-only level is gone).
_H26_ABSORB_AFTER_WQB = os.environ.get("SGLANG_OPT_DSA_INDEXER_PRELAUNCH", "0").strip() not in ("", "0")
_H26_PRELAUNCH = (2 if _H26_ABSORB_AFTER_WQB else 0) if _H26_DSA_SCHED else 0
# SGLANG_OPT_DSA_VERIFY_LOGITS_NEXT_N_LAYOUT=1 (v1 H87_NEXTN_LOGITS=1): score a request's verify / draft-extend rows as one next_n query of deep_gemm's
# paged-MQA logits (q [B, n, H, D], 2D context lens = each row's own pooled length, the request's block-table row)
# instead of n one-row requests: DeepGEMM then streams the pooled index K once per 4-row Q block (2x for n = 6)
# instead of once per row (6x). Same kernel, same per-logit MMA column and reduction: bit-identical logits
# (kb-h87 bench_nn, 0 mismatches 32k-576k, B1/B2). Faster from ~100k context (-2.0 us/call at 400k, -4.0 at 576k),
# +0.6 at 32k (fewer work items).
# SGLANG_OPT_DSA_VERIFY_LOGITS_ONE_PASS=1 (v1 H87_NEXTN_LOGITS=2): the same layout on sgl-nvidia-mega's
# paged_logits_q6_fp8 (DeepGEMM's kernel with all n rows in one Q block: the index K streams once per request), when
# it loads; else NEXT_N_LAYOUT's DeepGEMM call.
_H87_NEXTN = (
    2
    if os.environ.get("SGLANG_OPT_DSA_VERIFY_LOGITS_ONE_PASS", "0").strip() not in ("", "0")
    else (1 if os.environ.get("SGLANG_OPT_DSA_VERIFY_LOGITS_NEXT_N_LAYOUT", "0").strip() not in ("", "0") else 0)
)
_H87_Q6 = None


def _h87_q6_module():
    global _H87_Q6
    if _H87_Q6 is None:
        _H87_Q6 = False
        if _H87_NEXTN >= 2:
            try:
                from sgl_nvidia_mega.glm5_next.sm103.attention import paged_logits_q6_fp8

                rows = int(os.environ.get("SGLANG_OPT_DSA_VERIFY_LOGITS_ONE_PASS_ROWS", "6") or 6)
                paged_logits_q6_fp8.load_kernel(torch.cuda.current_device(), rows, 64)
                _H87_Q6 = paged_logits_q6_fp8
                logger.info("H87: paged_logits_q6_fp8 loaded (rows %d)", rows)
            except Exception as e:  # noqa: BLE001
                logger.warning("H87: paged_logits_q6_fp8 unavailable, using DeepGEMM next_n: %r", e)
    return _H87_Q6 or None


# SGLANG_OPT_DSA_VERIFY_LOGITS_B1_DYNAMIC_TILES=1 (v1 H109_LOGITS=2; with VERIFY_LOGITS_ONE_PASS, on the
# DSA_INDEXER_STREAM_SCHED path): a single request's verify /
# draft-extend rows on sgl-nvidia-mega's paged_logits_h109 (no schedule metadata, tiles grabbed from a device
# counter, double-buffered TMEM drain) instead of paged_logits_q6_fp8. Bit-identical logits (kb-h109 bench, 0
# mismatches 32k-557k). =2: the kernel reads the context length / block table and starts the index-K loads before
# griddepcontrol.wait (their writers are joined streams, full graph edges; q / weights are read after the wait).
_H109_LOGITS = 2 if os.environ.get("SGLANG_OPT_DSA_VERIFY_LOGITS_B1_DYNAMIC_TILES", "0").strip() not in ("", "0") else 0
_H109 = None


def _h109_module():
    global _H109
    if _H109 is None:
        _H109 = False
        if _H109_LOGITS:
            try:
                from sgl_nvidia_mega.glm5_next.sm103.attention import paged_logits_h109

                rows = int(os.environ.get("SGLANG_OPT_DSA_VERIFY_LOGITS_ONE_PASS_ROWS", "6") or 6)
                paged_logits_h109.load_kernel(torch.cuda.current_device(), rows, 64)
                _H109 = paged_logits_h109
                logger.info("H109: paged_logits_h109 loaded (rows %d, prewait %d)", rows, int(_H109_LOGITS >= 2))
            except Exception as e:  # noqa: BLE001
                logger.warning("H109: paged_logits_h109 unavailable, using q6: %r", e)
    return _H109 or None
# SGLANG_OPT_DSA_KPOOL_WRITE_PER_POOL=1 (kpool_fp8_index.py): k-pool tail write + compress, one program per closed pool.


def _should_fuse_kpool_topk(metadata: BaseIndexerMetadata) -> bool:
    return envs.SGLANG_DSA_FUSE_TOPK.get() and not getattr(
        metadata, "force_unfused_topk", False
    )


def _topk_v2_plan_for(
    *, owned_plan: Optional[torch.Tensor], pool_lens: torch.Tensor
) -> Optional[torch.Tensor]:
    if owned_plan is not None and owned_plan.shape[0] == pool_lens.shape[0] + 1:
        return owned_plan
    return None


def _slice_rows(
    *, tensor: Optional[torch.Tensor], rows: slice
) -> Optional[torch.Tensor]:
    return None if tensor is None else tensor[rows]


def _mqa_logits_row_chunks(
    *, num_rows: int, num_cols: int, device: torch.device
) -> Tuple[slice, ...]:
    # Real capture records a fixed launch count; breakable-graph replay also sets
    # get_is_capture_mode(), but its eager breaks run here and need the budget.
    if capture_mode.is_capture_mode or torch.cuda.is_current_stream_capturing():
        return (slice(0, num_rows),)
    device_index = device.index
    assert device_index is not None, "q_fp8 must be on an indexed CUDA device"
    # The logits kernel (DeepGEMM, or AITER on ROCm) allocates them outside every
    # pool sized by mem_fraction_static, so only the free-memory budget bounds them.
    need_chunk, budget_bytes = mqa_logits_should_chunk(
        num_rows=num_rows,
        num_cols=num_cols,
        get_budget_bytes=lambda: mqa_logits_budget_bytes(
            device_index=device_index, allow_sync=True
        ),
        rocm=is_hip(),
    )
    rows_per_chunk = (
        mqa_logits_rows_per_chunk(
            num_rows=num_rows,
            row_bytes=mqa_logits_row_bytes(num_cols),
            budget_bytes=budget_bytes,
        )
        if need_chunk
        else None
    )
    if rows_per_chunk is None:
        return (slice(0, num_rows),)
    logger.debug(
        "kpool indexer chunks %d query rows x %d pooled cols into %d-row "
        "chunks (logits budget %d bytes)",
        num_rows,
        num_cols,
        rows_per_chunk,
        budget_bytes,
    )
    return tuple(
        slice(start, min(start + rows_per_chunk, num_rows))
        for start in range(0, num_rows, rows_per_chunk)
    )


_GLM5_B1_SHARED_TABLE = os.environ.get("SGLANG_OPT_GLM5_B1_SHARED_TABLE") == "1"


def _glm5_verify_page_view(indexer, batch, metadata, table, offsets, seq, v2_plan):
    """Return a read-only view for the H26 PAGED top-k consumer only."""
    if not (
        batch.forward_mode.is_target_verify()
        and indexer.index_kpool == 4
        and indexer.index_topk == 2048
        and indexer.head_dim == 128
        and indexer.n_heads == 32
        and offsets is None
        and table is not None
        and table is metadata.attn_metadata.page_table_1
        and table.is_cuda
        and table.dtype == torch.int32
        and table.ndim == 2
        and table.shape[0] == 6
        and table.stride(1) == 1
        and table.data_ptr() % 16 == 0
        and seq.shape == (6,)
        and v2_plan is not None
    ):
        return table
    plan = metadata.attn_metadata.kpool_write_plan
    if not (
        plan is not None
        and plan.num_draft_tokens == 6
        and plan.req.numel() == 1
        and plan.pool_seqlens_per_q is not None
        and torch.cuda.get_device_capability(table.device) == (10, 3)
    ):
        return table

    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative import h53_glue

    parallel = get_parallel()
    if not (
        parallel.attn_tp_size == 4
        and parallel.attn_dcp_size == 1
        and h53_glue.ENABLED
        and "verify" in h53_glue.STAGES
        and not h53_glue.CHECK
    ):
        return table
    # Verify writes the request's entire seq_len + 6 prefix to *each* row,
    # including row zero, in H53 and its fallback. Zero leading stride keeps
    # all row bases aligned. Preserve distinct query lengths and writable
    # metadata storage for graph replay.
    return table[:1].expand_as(table)


class IndexerKPool(MultiPlatformOp):
    def __init__(
        self,
        hidden_size: int,
        index_n_heads: int,
        index_head_dim: int,
        rope_head_dim: int,
        index_topk: int,
        q_lora_rank: int,
        max_position_embeddings: int,
        rope_theta: float,
        layer_id: int,
        scale_fmt: Optional[str],
        block_size: int = 128,
        rope_scaling: Optional[Dict[str, Any]] = None,
        is_neox_style: bool = True,
        prefix: str = "",
        quant_config: Optional[QuantizationConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
        skip_rope: bool = False,
        config: Optional[PretrainedConfig] = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = index_n_heads
        self.head_dim = index_head_dim
        self.rope_head_dim = rope_head_dim
        self.index_topk = index_topk
        self.q_lora_rank = q_lora_rank
        self.layer_id = layer_id
        self.alt_stream = alt_stream
        self.compress_gate_stream = None
        self.skip_rope = skip_rope

        self.index_kpool = config.index_kpool
        self.index_kpool_always_select_tail = config.index_kpool_always_select_tail
        self.index_kpool_compress = config.index_kpool_compress

        assert (
            self.index_kpool > 1
            and self.index_kpool_compress
            and self.index_kpool_always_select_tail
        )

        assert self.index_topk % self.index_kpool == 0, (
            f"index_topk ({self.index_topk}) must be divisible by "
            f"index_kpool ({self.index_kpool})"
        )
        assert 64 % self.index_kpool == 0, (
            f"index_kpool ({self.index_kpool}) must divide page_size (64)"
        )

        # resolve() pins ROCm to AITER and lets --dsa-paged-mqa-logits-backend reach this path
        self.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.resolve(
            get_exec().kernel.dsa_paged_mqa_logits_backend
        )

        self.index_kpool_compress_ape = nn.Parameter(
            torch.zeros(self.index_kpool, self.head_dim, dtype=torch.float32)
        )
        self.index_kpool_compress_gate = nn.Parameter(
            torch.empty(self.head_dim, self.hidden_size, dtype=torch.bfloat16)
        )

        if is_cuda() and self.alt_stream is not None:
            self.compress_gate_stream = torch.cuda.Stream()
        self.h26_side_stream = None
        self.h26_meta_stream = None
        self.h26_k_stream = None
        self._h26_pre = None
        self._h89_qraw = None  # H89 IQ_NORM stash set by forward_mla: (q_raw, w, eps, event)
        self._h89_live = None
        self._h89_wkg = None
        if is_cuda() and self.alt_stream is not None and _H26_DSA_SCHED:
            self.h26_side_stream = torch.cuda.Stream()
            self.h26_meta_stream = torch.cuda.Stream()
            if _H26_PRELAUNCH >= 2:
                self.h26_k_stream = torch.cuda.Stream()

        # Load during initialization. The one-request path needs neither a q6
        # JIT nor a second per-layer DeepGEMM scheduler or length-clamp kernel.
        self._glm_batch = None
        self._glm_batch_logged = set()
        use_batch = not C1 and os.environ.get("SGLANG_OPT_GLM_VERIFY_BATCH_SM103", "0") == "1"
        self._glm_b1 = None
        self._glm_b1_seen = False
        b1_mode = os.environ.get("SGLANG_OPT_GLM_VERIFY_B1_SM103", "")
        if (
            (b1_mode in ("dynamic", "striped") or use_batch)
            and not _H87_NEXTN
            and self.h26_meta_stream is not None
            and self.n_heads == 32
            and self.head_dim == 128
            and self.index_kpool == 4
            and self.index_topk == 2048
            and torch.cuda.get_device_capability() == (10, 3)
        ):
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            if parallel.attn_tp_size == 4 and parallel.attn_dcp_size == 1:
                try:
                    from sgl_nvidia_mega.glm5_next.sm103.attention import paged_logits_h109

                    if b1_mode in ("dynamic", "striped"):
                        opts = ("-DSGL_GLM_VERIFY_STRIPED=1",) if b1_mode == "striped" else ()
                        paged_logits_h109.load_kernel(torch.cuda.current_device(), 6, 64, opts)
                        self._glm_b1 = (paged_logits_h109, opts)
                    if use_batch:
                        opts = ("-DSGL_GLM_VERIFY_STRIPED=1", "-DSGL_GLM_VERIFY_BATCH=2")
                        paged_logits_h109.load_kernel(torch.cuda.current_device(), 6, 64, opts)
                        self._glm_batch = (paged_logits_h109, opts)
                except Exception as e:  # JIT unavailable before graph capture
                    logger.warning("GLM TP4 paged MQA unavailable, using DeepGEMM: %r", e)

        if is_cuda():
            self.sm_count = deep_gemm.get_num_sms()
            if _H87_NEXTN >= 2:
                _h87_q6_module()  # compile / load outside any graph capture
                _h109_module()
            self.half_device_sm_count = ceil_align(self.sm_count // 2, 8)

        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )

        self.wk = ReplicatedLinear(
            self.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wk", prefix),
        )
        # Keep weights_proj in FP32 because its accumulation/scale path requires FP32;
        # checkpoint BF16 weights are cast on load.
        self.weights_proj = ReplicatedLinear(
            self.hidden_size,
            self.n_heads,
            bias=False,
            params_dtype=torch.float32,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.k_norm = LayerNorm(self.head_dim, dtype=torch.float32)
        if not self.skip_rope:
            self.rotary_emb = get_rope_wrapper(
                rope_head_dim,
                rotary_dim=rope_head_dim,
                max_position=max_position_embeddings,
                base=rope_theta,  # type: ignore
                rope_scaling=rope_scaling,
                is_neox_style=is_neox_style,
                device=get_device().device,
            )
        self.block_size = block_size
        self.scale_fmt = scale_fmt
        self.softmax_scale = self.head_dim**-0.5

    @torch.compile(dynamic=True)
    def _get_logits_head_gate(self, x: torch.Tensor, q_scale: torch.Tensor):
        weights, _ = self.weights_proj(x.float())
        weights = weights * self.n_heads**-0.5
        weights = weights.unsqueeze(-1) * q_scale * self.softmax_scale
        return weights

    def _project_and_scale_head_gates(self, x: torch.Tensor) -> torch.Tensor:
        # SGLANG_OPT_INDEXER_HEAD_GATE_FUSED=1: one Triton launch instead of the compiled
        # cast + FP32 split-K sgemm + reduce + scale (4 kernels) at decode/verify sizes.
        if (
            x.dim() == 2
            and x.shape[0] <= _indexer_head_gate.MAX_M
            and _indexer_head_gate.enabled()
            and x.is_cuda
            and self.weights_proj.weight.dtype == torch.float32
        ):
            return _indexer_head_gate.fused_head_gate(
                x, self.weights_proj.weight, self.n_heads**-0.5
            )
        return self._project_and_scale_head_gates_compiled(x)

    @torch.compile(dynamic=True)
    def _project_and_scale_head_gates_compiled(self, x: torch.Tensor) -> torch.Tensor:
        weights, _ = self.weights_proj(x.float())
        return weights * self.n_heads**-0.5

    @torch.compile(dynamic=True)
    def _apply_q_scale_and_softmax_scale(
        self, weights: torch.Tensor, q_scale: torch.Tensor
    ) -> torch.Tensor:
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    def _resolve_head_gate_weights(self, x, q_scale, head_weights):
        if (
            head_weights is None
            and x.dim() == 2
            and x.shape[0] <= _indexer_head_gate.MAX_M
            and _indexer_head_gate.enabled()
        ):
            head_weights = self._project_and_scale_head_gates(x)
        if head_weights is not None:
            return self._apply_q_scale_and_softmax_scale(head_weights, q_scale)
        return self._get_logits_head_gate(x, q_scale)

    def _can_overlap_prefill(
        self,
        forward_batch: ForwardBatch,
        return_indices: bool,
    ) -> bool:
        return (
            self.alt_stream is not None
            and return_indices
            and forward_batch.forward_mode.is_extend_without_speculative()
            and not get_is_capture_mode()
            and not is_in_breakable_cuda_graph()
            and not dsa_use_prefill_cp(forward_batch)
        )

    @staticmethod
    def _get_index_k_read_buffer(pool, layer_id: int) -> torch.Tensor:
        if hasattr(pool, "get_broadcastable_index_k_with_scale_buffer"):
            return pool.get_broadcastable_index_k_with_scale_buffer(layer_id)
        if hasattr(pool, "_get_broadcastable_index_buffer"):
            return pool._get_broadcastable_index_buffer(layer_id)
        return pool.get_index_k_with_scale_buffer(layer_id=layer_id)

    def _write_compressed_pooled_index_cache(
        self,
        slot_k,
        slot_score,
        write_locs,
        layer_id,
        write_mask=None,
        return_compressed: bool = False,
        write_cache: bool = True,
    ):
        if slot_k.shape[0] == 0:
            if return_compressed:
                return (
                    torch.empty(
                        (0, self.head_dim),
                        dtype=torch.float8_e4m3fn,
                        device=slot_k.device,
                    ),
                    torch.empty((0,), dtype=torch.float32, device=slot_k.device),
                )
            return None
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            kpool_softmax_rotate_write_cache,
        )

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)

        buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
        return kpool_softmax_rotate_write_cache(
            pool=pool,
            buf=buf,
            slot_k=slot_k,
            slot_score=slot_score,
            ape=self.index_kpool_compress_ape,
            loc=write_locs.contiguous(),
            write_mask=write_mask.contiguous() if write_mask is not None else None,
            round_scale=self.scale_fmt is not None,
            return_compressed=return_compressed,
            write_cache=write_cache,
        )

    @staticmethod
    def _write_returned_compressed_pooled_index_cache(
        layer_id, write_locs, k_fp8, k_scale
    ):
        if k_fp8.shape[0] == 0:
            return
        get_token_to_kv_pool().set_index_k_scale_buffer(
            layer_id=layer_id,
            loc=write_locs.contiguous(),
            index_k=k_fp8.contiguous(),
            index_k_scale=k_scale.contiguous(),
        )

    def _compress_write_decode(
        self,
        key,
        gate_score,
        positions,
        forward_batch,
        layer_id,
        metadata,
    ):
        batch = key.shape[0]
        if batch == 0:
            return

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)

        pool.kpool_decode_update_index_cache(
            layer_id=layer_id,
            key=key,
            slot_score=gate_score,
            ape=self.index_kpool_compress_ape,
            block_tables=metadata.get_page_table_64(),
            req_pool_indices=forward_batch.req_pool_indices[:batch],
            positions=positions[:batch],
            seq_lens=metadata.get_seqlens_int32()[:batch],
            out_cache_loc=forward_batch.out_cache_loc[:batch],
            round_scale=self.scale_fmt is not None,
        )

    def _compress_write_extend(
        self,
        key,
        gate_score,
        positions,
        forward_batch,
        layer_id,
        metadata,
        return_compressed: bool = False,
        write_cache: bool = True,
    ):
        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )
        attn_metadata = metadata.attn_metadata
        plan = attn_metadata.kpool_extend_plan
        if plan is not None:
            import os

            from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
                kpool_assemble_softmax_rotate_write_cache,
                scatter_kpool_tail_updates,
            )

            pool = get_token_to_kv_pool()
            if hasattr(pool, "invalidate_index_buffer_for_layer"):
                pool.invalidate_index_buffer_for_layer(layer_id)

            writes, tails = plan.writes, plan.tails
            if writes.is_empty and tails.is_empty:
                return None

            tail_k_buf, tail_score_buf = pool.get_compress_tail_buffers(layer_id)
            if os.environ.get("SGLANG_DSA_KPOOL_DEBUG_BOUNDS") == "1":
                if not writes.is_empty:
                    active = torch.ones_like(writes.req, dtype=torch.bool)
                    if bool(active.any().item()):
                        active_req = writes.req[active]
                        active_write_loc = writes.write_loc[active]
                        active_chunk_max = writes.chunk_src[active].to(
                            torch.long
                        ) + torch.clamp(
                            self.index_kpool
                            - writes.n_from_tail[active].to(torch.long)
                            - 1,
                            min=0,
                        )
                        max_chunk = int(active_chunk_max.max().item())
                        min_chunk = int(writes.chunk_src[active].min().item())
                        min_req = int(active_req.min().item())
                        max_req = int(active_req.max().item())
                        min_loc = int(active_write_loc.min().item())
                        max_loc = int(active_write_loc.max().item())
                        max_page = max_loc // int(pool.index_page_size)
                        if (
                            min_chunk < 0
                            or max_chunk >= key.shape[0]
                            or max_chunk >= gate_score.shape[0]
                            or min_req < 0
                            or max_req >= tail_k_buf.shape[0]
                            or min_loc < 0
                            or max_page
                            >= pool.get_index_k_with_scale_buffer(
                                layer_id=layer_id
                            ).shape[0]
                        ):
                            raise RuntimeError(
                                "DSA kpool write plan out of bounds: "
                                f"{key.shape=}, {gate_score.shape=}, {tail_k_buf.shape=}, "
                                f"{pool.get_index_k_with_scale_buffer(layer_id=layer_id).shape=}, "
                                f"{min_chunk=}, {max_chunk=}, {min_req=}, {max_req=}, "
                                f"{min_loc=}, {max_loc=}, {pool.index_page_size=}"
                            )
                if not tails.is_empty:
                    tail_chunk_max = tails.chunk_src.to(torch.long) + torch.clamp(
                        tails.n_write.to(torch.long) - 1, min=0
                    )
                    max_tail_chunk = int(tail_chunk_max.max().item())
                    min_tail_chunk = int(tails.chunk_src.min().item())
                    min_tail_req = int(tails.req.min().item())
                    max_tail_req = int(tails.req.max().item())
                    if (
                        min_tail_chunk < 0
                        or max_tail_chunk >= key.shape[0]
                        or min_tail_req < 0
                        or max_tail_req >= tail_k_buf.shape[0]
                    ):
                        raise RuntimeError(
                            "DSA kpool tail plan out of bounds: "
                            f"{key.shape=}, {tail_k_buf.shape=}, "
                            f"{min_tail_chunk=}, {max_tail_chunk=}, "
                            f"{min_tail_req=}, {max_tail_req=}"
                        )
            if not writes.is_empty:
                buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
                kpool_assemble_softmax_rotate_write_cache(
                    pool=pool,
                    buf=buf,
                    chunk_k=key,
                    chunk_score=gate_score,
                    tail_k=tail_k_buf,
                    tail_score=tail_score_buf,
                    req_pool_idx=writes.req,
                    n_from_tail=writes.n_from_tail,
                    chunk_src_start=writes.chunk_src,
                    tail_logical_base=writes.tail_logical_base,
                    ape=self.index_kpool_compress_ape,
                    loc=writes.write_loc,
                    round_scale=self.scale_fmt is not None,
                )

            if not tails.is_empty:
                scatter_kpool_tail_updates(
                    pool=pool,
                    chunk_k=key,
                    chunk_score=gate_score,
                    tail_k=tail_k_buf,
                    tail_score=tail_score_buf,
                    req_pool_idx=tails.req,
                    dst_logical_start=tails.dst_logical_start,
                    chunk_src_start=tails.chunk_src,
                    n_write=tails.n_write,
                )
            return None

        kpool = self.index_kpool
        block_tables = metadata.get_page_table_64()
        q_offset = 0
        compressed_by_batch = (
            [None for _ in range(forward_batch.batch_size)]
            if return_compressed
            else None
        )

        for i in range(forward_batch.batch_size):
            q_len = int(forward_batch.extend_seq_lens_cpu[i])
            if q_len == 0:
                continue

            req_pool_idx = forward_batch.req_pool_indices[i].to(torch.long)
            key_chunk = key[q_offset : q_offset + q_len]
            score_chunk = gate_score[q_offset : q_offset + q_len]
            seq_len = int(forward_batch.seq_lens_cpu[i].item())
            first_pos = seq_len - q_len
            first_slot = first_pos % kpool

            if first_slot != 0:
                raise NotImplementedError(
                    "index_kpool_compress extend requires kpool-aligned chunk "
                    "starts. Set chunked_prefill_size % index_kpool == 0 and "
                    "avoid non-aligned prefix reuse."
                )

            pool_start_id = first_pos // kpool
            page_size = attn_metadata.page_size
            use_returned_compressed = return_compressed and (
                not write_cache or pool_start_id == 0
            )
            n_pools = q_len // kpool
            n_drain = n_pools * kpool
            if n_pools > 0:
                slot_k = key_chunk[:n_drain].view(n_pools, kpool, self.head_dim)
                slot_score = score_chunk[:n_drain].view(n_pools, kpool, self.head_dim)
                from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
                    compute_pooled_write_locs,
                )

                num_token_pages = (seq_len + page_size - 1) // page_size
                token_page_table = block_tables[i, :num_token_pages].contiguous()
                pool_ids = pool_start_id + torch.arange(
                    n_pools, dtype=torch.int64, device=key.device
                )
                write_locs = compute_pooled_write_locs(
                    token_page_table, pool_ids, kpool
                )
                compressed = self._write_compressed_pooled_index_cache(
                    slot_k,
                    slot_score,
                    write_locs,
                    layer_id,
                    return_compressed=use_returned_compressed,
                    write_cache=write_cache,
                )
                if compressed_by_batch is not None and compressed is not None:
                    compressed_by_batch[i] = (
                        pool_start_id,
                        compressed[0],
                        compressed[1],
                        write_locs.contiguous(),
                    )

            n_remain = q_len - n_drain
            get_token_to_kv_pool().set_compress_tail_for_request(
                layer_id=layer_id,
                req_pool_idx=req_pool_idx,
                key_tail=key_chunk[n_drain:] if n_remain > 0 else key_chunk[:0],
                score_tail=score_chunk[n_drain:] if n_remain > 0 else score_chunk[:0],
                n_remain=n_remain,
                dst_logical_start=first_pos + n_drain,
            )
            q_offset += q_len

        return compressed_by_batch

    def _compress_write(
        self,
        x,
        key,
        positions,
        forward_batch,
        layer_id,
        metadata,
        gate_score: Optional[torch.Tensor] = None,
        return_compressed: bool = False,
        write_cache: bool = True,
    ):
        if gate_score is None:
            gate_score = F.linear(x, self.index_kpool_compress_gate)

        from sglang.srt.layers.cp.interleave_kpool import materialize_compression_inputs

        key, gate_score, positions = materialize_compression_inputs(
            key, gate_score, positions, forward_batch
        )
        if key.shape[0] == 0:
            return None

        if forward_batch.forward_mode.is_decode_or_idle():
            self._compress_write_decode(
                key=key,
                gate_score=gate_score,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=layer_id,
                metadata=metadata,
            )
        elif forward_batch.forward_mode.is_extend():
            return self._compress_write_extend(
                key=key,
                gate_score=gate_score,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=layer_id,
                metadata=metadata,
                return_compressed=return_compressed,
                write_cache=write_cache,
            )
        else:
            raise NotImplementedError(
                "index_kpool_compress currently supports decode and extend only."
            )
        return None

    def _compute_gate_score_if_missing(
        self, x: torch.Tensor, gate_score: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if gate_score is not None:
            return gate_score
        return F.linear(x, self.index_kpool_compress_gate)

    def _get_q_k_bf16(
        self,
        q_lora: torch.Tensor,
        x: torch.Tensor,
        positions: torch.Tensor,
        enable_dual_stream: bool,
        forward_batch: ForwardBatch,
        precompute_compress_gate: bool = False,
        precompute_head_gate: bool = False,
        defer_rotate: bool = False,
        head_gate_side: bool = False,
    ):
        # defer_rotate: the caller fuses the Hadamard into the quantization (SGLANG_OPT_INDEXER_QPATH_FUSED).
        # head_gate_side: the head gate runs on compress_gate_stream, off the q chain; the caller joins
        # that stream before using head_weights (SGLANG_OPT_INDEXER_HEAD_GATE_SIDE).
        gate_score = None
        head_weights = None
        apply_rope = not self.skip_rope and self.rope_head_dim > 0
        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if precompute_compress_gate or head_gate_side:
                assert self.compress_gate_stream is not None
                self.compress_gate_stream.wait_stream(current_stream)
            if precompute_head_gate and head_gate_side:
                with torch.cuda.stream(self.compress_gate_stream):
                    head_weights = self._project_and_scale_head_gates(x)
                    # joined by event: the compress-gate GEMM queued after it stays off the q chain
                    self._head_gate_event = torch.cuda.Event()
                    self._head_gate_event.record(self.compress_gate_stream)

            with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                self.half_device_sm_count
            ):
                query, _ = self.wq_b(q_lora)
                query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
                q_rope, _ = torch.split(
                    query,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )
            if precompute_head_gate and not head_gate_side:
                head_weights = self._project_and_scale_head_gates(x)
            if not apply_rope and not defer_rotate:
                query = rotate_activation(query)
            with torch.cuda.stream(self.alt_stream):
                key, _ = self.wk(x)
                key = self.k_norm(key)

                k_rope, _ = torch.split(
                    key,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )

            if precompute_compress_gate:
                with torch.cuda.stream(self.compress_gate_stream):
                    gate_score = F.linear(x, self.index_kpool_compress_gate)

            current_stream.wait_stream(self.alt_stream)
        else:
            query, _ = self.wq_b(q_lora)
            query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
            q_rope, _ = torch.split(
                query, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )
            key, _ = self.wk(x)
            key = self.k_norm(key)
            k_rope, _ = torch.split(
                key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )

        if apply_rope:
            q_rope, k_rope = self.rotary_emb(positions, q_rope, k_rope)

            query[..., : self.rope_head_dim] = q_rope
            key[..., : self.rope_head_dim] = k_rope

        if (apply_rope or not enable_dual_stream) and not defer_rotate:
            query = rotate_activation(query)

        return query, key, gate_score, head_weights

    def _get_k_bf16(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
    ):
        key, _ = self.wk(x)
        key = self.k_norm(key)
        k_rope, _ = torch.split(
            key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
        )

        if not self.skip_rope:
            _, k_rope = self.rotary_emb(positions, k_rope, k_rope)
            key[..., : self.rope_head_dim] = k_rope
        return key

    def _full_topk_for_short_sequence(
        self, metadata: BaseIndexerMetadata, device: torch.device
    ) -> torch.Tensor:
        seq_lens_expanded = metadata.get_seqlens_expanded()
        dummy_logits = torch.zeros(
            seq_lens_expanded.shape[0],
            self.index_topk,
            dtype=torch.float32,
            device=device,
        )
        topk_full = metadata.topk_transform(dummy_logits, self.index_topk)
        if self.index_kpool == 1:
            return topk_full
        padding = torch.full(
            (topk_full.shape[0], self.index_kpool - 1),
            -1,
            dtype=topk_full.dtype,
            device=topk_full.device,
        )
        return torch.cat([topk_full, padding], dim=1)

    def _topk_from_kpool_logits(
        self,
        logits: torch.Tensor,
        pool_lens: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        topk_offsets: Optional[torch.Tensor] = None,
        row_starts: Optional[torch.Tensor] = None,
        out_rows: Optional[int] = None,
        page_table_row_index: Optional[torch.Tensor] = None,
        topk_v2_plan: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            topk_from_pooled_history_logits,
        )

        n_rows = logits.shape[0]
        if (
            page_table is not None
            and page_table_row_index is None
            and page_table.shape[0] != n_rows
        ):
            page_table = page_table[:n_rows]
        if topk_offsets is not None and topk_offsets.shape[0] != n_rows:
            topk_offsets = topk_offsets[:n_rows]
        if page_table_row_index is not None and page_table_row_index.shape[0] != n_rows:
            page_table_row_index = page_table_row_index[:n_rows]

        return topk_from_pooled_history_logits(
            logits=logits,
            group_lengths=pool_lens,
            kpool=self.index_kpool,
            topk=self.index_topk,
            page_table=page_table,
            topk_offsets=topk_offsets,
            seq_lens=seq_lens,
            row_starts=row_starts,
            out_rows=out_rows,
            page_table_row_index=page_table_row_index,
            topk_v2_plan=topk_v2_plan,
        )

    @staticmethod
    def _kpool_verify_next_n_layout(
        forward_batch: ForwardBatch,
        metadata: BaseIndexerMetadata,
        pool_seqlens: torch.Tensor,
        pool_block_tables: torch.Tensor,
        n_real: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """AITER paged-MQA inputs that score each request's draft rows as one
        ``next_n`` query instead of one query per row.

        A request's draft rows share one page table, so row ``b * next_n`` read
        ``next_n`` rows wide is that request's table; blocks past its width
        fall in the request's own duplicate rows and only feed columns the
        kernel's ``max_model_len`` store mask drops.
        """
        plan = metadata.attn_metadata.kpool_write_plan
        if (
            not forward_batch.forward_mode.is_target_verify()
            or plan is None
            or plan.pool_context_lens_per_req is None
        ):
            return pool_seqlens, pool_block_tables, 1
        next_n = plan.num_draft_tokens
        if (
            next_n <= 1
            or n_real % next_n != 0
            or pool_block_tables.shape[0] < n_real
            or not pool_block_tables.is_contiguous()
        ):
            return pool_seqlens, pool_block_tables, 1
        bs = n_real // next_n
        return (
            plan.pool_context_lens_per_req[:bs],
            pool_block_tables[:n_real].view(bs, -1),
            next_n,
        )

    def _get_kpool_decode_metadata(
        self,
        metadata: BaseIndexerMetadata,
        block_tables: torch.Tensor,
        seqlens_32: torch.Tensor,
        blocksize: int,
        build_schedule_metadata: bool = True,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            build_pooled_page_table_64,
        )

        attn_metadata = metadata.attn_metadata
        plan = attn_metadata.kpool_write_plan
        if plan is not None and plan.pool_seqlens_per_q is not None:
            pool_seqlens = plan.pool_seqlens_per_q[: seqlens_32.shape[0]]
            pool_context_lens = pool_seqlens.contiguous().view(-1, 1)
            pool_block_tables = attn_metadata.pooled_real_page_table
            if (
                pool_block_tables is None
                or attn_metadata.pooled_index_kpool != self.index_kpool
            ):
                pool_block_tables = build_pooled_page_table_64(
                    block_tables, self.index_kpool
                ).contiguous()
            pool_schedule_metadata = plan.pool_schedule_metadata
            if pool_schedule_metadata is None and build_schedule_metadata:
                pool_schedule_metadata = deep_gemm.get_paged_mqa_logits_metadata(
                    pool_context_lens.clamp(min=1), blocksize, self.sm_count
                )
            return (
                pool_seqlens,
                pool_context_lens,
                pool_block_tables,
                pool_schedule_metadata,
                _topk_v2_plan_for(
                    owned_plan=plan.pool_topk_v2_plan, pool_lens=pool_seqlens
                ),
            )

        pool_seqlens = attn_metadata.pooled_cache_seqlens_int32
        topk_v2_plan = attn_metadata.pooled_topk_v2_plan
        pool_block_tables = attn_metadata.pooled_real_page_table
        pool_schedule_metadata = attn_metadata.pooled_paged_mqa_schedule_metadata

        if (
            pool_seqlens is None
            or pool_block_tables is None
            or attn_metadata.pooled_index_kpool != self.index_kpool
        ):
            pool_seqlens = torch.div(
                seqlens_32, self.index_kpool, rounding_mode="floor"
            ).to(torch.int32)
            pool_block_tables = build_pooled_page_table_64(
                block_tables, self.index_kpool
            ).contiguous()
            pool_schedule_metadata = None
            topk_v2_plan = None
        else:
            pool_seqlens = pool_seqlens[: seqlens_32.shape[0]]
            pool_block_tables = pool_block_tables[
                : block_tables.shape[0],
                : (block_tables.shape[1] + self.index_kpool - 1) // self.index_kpool,
            ]

        pool_context_lens = pool_seqlens.contiguous().view(-1, 1)
        if pool_schedule_metadata is None and build_schedule_metadata:
            pool_schedule_metadata = deep_gemm.get_paged_mqa_logits_metadata(
                pool_context_lens.clamp(min=1), blocksize, self.sm_count
            )

        return (
            pool_seqlens,
            pool_context_lens,
            pool_block_tables,
            pool_schedule_metadata,
            _topk_v2_plan_for(owned_plan=topk_v2_plan, pool_lens=pool_seqlens),
        )

    @staticmethod
    def _kpool_fused_topk_mapping(
        metadata: BaseIndexerMetadata,
        paged_page_table: Optional[torch.Tensor] = None,
        paged_page_table_row_index: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not _should_fuse_kpool_topk(metadata):
            return None, None, None

        topk_method = metadata.topk_transform_method
        attn_metadata = metadata.attn_metadata
        if topk_method == TopkTransformMethod.PAGED:
            page_table_1 = (
                paged_page_table
                if paged_page_table is not None
                else attn_metadata.page_table_1
            )
            assert page_table_1 is not None
            row_index = paged_page_table_row_index
            return page_table_1, None, row_index
        if topk_method == TopkTransformMethod.RAGGED:
            return None, attn_metadata.topk_indices_offset, None
        return None, None, None

    @staticmethod
    def _fp8_mqa_logits(
        q_fp8: torch.Tensor,
        k_fp8: torch.Tensor,
        k_scale: torch.Tensor,
        weights: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        *,
        clean_logits: bool,
    ) -> torch.Tensor:
        """Ragged MQA logits: DeepGEMM on CUDA, AITER's Triton kernel on ROCm."""
        if is_hip():
            from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

            # above 2 GiB of fp32 logits the kernel miscompiles and abort()s the
            # process (ROCm/aiter#5114); rows are independent, so block the queries
            num_q, num_k = q_fp8.shape[0], k_fp8.shape[0]
            rows_per_call = mqa_logits_rows_per_chunk(
                num_rows=num_q,
                # aiter pads each output row to 256 columns
                row_bytes=mqa_logits_row_bytes(num_k),
                budget_bytes=MQA_LOGITS_MAX_BYTES_ROCM,
            )
            if rows_per_call is None:
                return fp8_mqa_logits(
                    q_fp8,
                    k_fp8,
                    k_scale,
                    weights,
                    starts,
                    ends,
                    clean_logits=clean_logits,
                )
            logits = torch.empty(
                (num_q, num_k), dtype=torch.float32, device=q_fp8.device
            )
            for i in range(0, num_q, rows_per_call):
                rows = slice(i, i + rows_per_call)
                logits[rows] = fp8_mqa_logits(
                    q_fp8[rows],
                    k_fp8,
                    k_scale,
                    weights[rows],
                    starts[rows],
                    ends[rows],
                    clean_logits=clean_logits,
                )
            return logits

        return deep_gemm.fp8_mqa_logits(
            q_fp8, (k_fp8, k_scale), weights, starts, ends, clean_logits=clean_logits
        )

    @staticmethod
    def _should_use_tilelang_paged_mqa_logits(q_fp8: torch.Tensor) -> bool:
        # q_fp8 is [tokens, heads, dim], without the next_n dim
        if not is_cuda():
            return False
        arch_major, _ = torch.cuda.get_device_capability(q_fp8.device)
        num_heads = q_fp8.shape[1]
        return arch_major == 9 and num_heads not in (32, 64)

    def _h26_topk_meta(
        self,
        forward_batch: ForwardBatch,
        metadata: BaseIndexerMetadata,
    ) -> Dict[str, Any]:
        """The q-independent part of _get_topk_paged (deep_gemm path only), so it can be issued on a side
        stream ahead of the q chain. Same calls in the same order as _get_topk_paged."""
        pool = get_token_to_kv_pool()
        assert pool.index_page_size == 64, "only support page size 64"
        block_tables = metadata.get_page_table_64()
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            seqlens_32 = metadata.get_seqlens_expanded()
        else:
            seqlens_32 = metadata.get_seqlens_int32()
        dec = self._get_kpool_decode_metadata(
            metadata=metadata,
            block_tables=block_tables,
            seqlens_32=seqlens_32,
            blocksize=64,
            build_schedule_metadata=True,
        )
        page_table_1, topk_offsets, _ = self._kpool_fused_topk_mapping(metadata)
        if _GLM5_B1_SHARED_TABLE:
            page_table_1 = _glm5_verify_page_view(
                self, forward_batch, metadata, page_table_1, topk_offsets, seqlens_32, dec[4]
            )
        return dict(
            seqlens_32=seqlens_32,
            dec=dec,
            page_table_1=page_table_1,
            topk_offsets=topk_offsets,
            # Both forward modes repeat one physical page table over
            # six consecutive queries. Keep per-query lengths for top-k.
            batch_verify=(
                self._glm_batch is not None
                and (
                    forward_batch.forward_mode.is_target_verify()
                    or forward_batch.forward_mode.is_draft_extend_v2()
                )
                and seqlens_32.shape[0] in (12, 18, 24, 30)
                and metadata.attn_metadata.kpool_write_plan is not None
                and metadata.attn_metadata.kpool_write_plan.num_draft_tokens == 6
                and metadata.attn_metadata.kpool_write_plan.req.numel() * 6 == seqlens_32.shape[0]
                and metadata.attn_metadata.kpool_write_plan.pool_seqlens_per_q is not None
            ),
            b1_verify=(
                self._glm_b1 is not None
                and (
                    forward_batch.forward_mode.is_target_verify()
                    or forward_batch.forward_mode.is_draft_extend_v2()
                )
                and seqlens_32.shape[0] == 6
                and metadata.attn_metadata.kpool_write_plan is not None
                and metadata.attn_metadata.kpool_write_plan.num_draft_tokens == 6
                and metadata.attn_metadata.kpool_write_plan.req.numel() == 1
                and metadata.attn_metadata.kpool_write_plan.pool_seqlens_per_q is not None
            ),
            nn=self._h87_nextn_layout(forward_batch, metadata, dec) if _H87_NEXTN else None,
        )

    def _h87_nextn_layout(self, forward_batch: ForwardBatch, metadata: BaseIndexerMetadata, dec) -> Optional[tuple]:
        """(next_n, 2D pooled context lens [B, n], block table [B, n * W] whose row b starts with request b's
        table, schedule metadata) for SGLANG_OPT_DSA_VERIFY_LOGITS_NEXT_N_LAYOUT / _ONE_PASS, or None when the rows are not B x n."""
        if not (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            return None
        plan = metadata.attn_metadata.kpool_write_plan
        if plan is None or plan.pool_seqlens_per_q is None:
            return None
        next_n = int(plan.num_draft_tokens)
        pool_seqlens, _, pool_block_tables, _, _ = dec
        n_real = pool_seqlens.shape[0]
        if (
            next_n <= 1
            or n_real % next_n != 0
            or pool_block_tables.shape[0] < n_real
            or not pool_block_tables.is_contiguous()
            or not pool_seqlens.is_contiguous()
        ):
            return None
        bs = n_real // next_n
        cl2 = pool_seqlens.view(bs, next_n)
        bt2 = pool_block_tables[:n_real].view(bs, -1)
        md2 = deep_gemm.get_paged_mqa_logits_metadata(cl2.clamp(min=1), 64, self.sm_count)
        return (next_n, cl2, bt2, md2)

    def h143_xmeta_pre(self, forward_batch: ForwardBatch, layer_id: int) -> bool:
        """SGLANG_OPT_DSA_DRAFT_EXTEND_EARLY_TOPK_METADATA: post _h26_topk_meta for a draft-extend forward from the start of the draft model's
        forward (meta stream, forked from the current stream). The indexer's H26 branch takes it (xmeta_take);
        h143_xmeta_join joins it if the branch was not taken. Returns whether it was posted."""
        if not (
            _h130.XMETA
            and forward_batch.forward_mode.is_draft_extend_v2()
            and self.h26_meta_stream is not None
            and self.h26_side_stream is not None
            and self.compress_gate_stream is not None
            and self.head_dim == 128
            and self.block_size == 128
            and _indexer_qpath.enabled()
            and not _indexer_qpath.BROKEN
            and self._h26_meta_ok(torch.device("cuda", torch.cuda.current_device()))
        ):
            return False
        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        if metadata is None or getattr(metadata.attn_metadata, "kpool_write_plan", None) is None:
            return False
        cur = torch.cuda.current_stream()
        ms = self.h26_meta_stream
        if _h130.XMETA_MODE == 2:
            # XMETA=2: a stream of its own (not the indexer's meta stream), created outside capture
            ms = getattr(self, "_h143x_stream", None)
            if ms is None:
                if torch.cuda.is_current_stream_capturing():
                    return False
                ms = self._h143x_stream = torch.cuda.Stream()
        ms.wait_stream(cur)
        with torch.cuda.stream(ms):
            pre = self._h26_topk_meta(forward_batch, metadata)
            ev = torch.cuda.Event()
            ev.record(ms)
        _h130.xmeta_put(metadata, forward_batch, pre, ev)
        self._h143x_md = metadata
        if not getattr(self, "_h143x_logged", False):
            self._h143x_logged = True
            logger.info("H143 XMETA: draft-extend indexer metadata forked at the draft forward start (layer %s)", layer_id)
        return True

    def h143_xmeta_join(self, forward_batch: ForwardBatch) -> None:
        md, self._h143x_md = getattr(self, "_h143x_md", None), None
        if md is None:
            return
        left = _h130.xmeta_take(md, forward_batch)
        if left is not None:  # not consumed by the indexer: join the meta stream (graph capture needs it)
            torch.cuda.current_stream().wait_event(left[1])

    def _h26_meta_ok(self, device: torch.device) -> bool:
        # same predicate as _get_topk_paged's deep_gemm branch (tilelang only on arch 9 off 32/64 heads)
        if self.paged_mqa_logits_backend.is_aiter() or not is_cuda():
            return False
        arch_major, _ = torch.cuda.get_device_capability(device)
        return not (arch_major == 9 and self.n_heads not in (32, 64))

    def _get_topk_paged(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        pre: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)
        if pre is not None:
            return self._get_topk_paged_pre(layer_id, q_fp8, weights, pre)

        pool = get_token_to_kv_pool()
        page_size = pool.index_page_size
        # DeepGEMM paged-MQA requires 64-token pages.
        assert page_size == 64, "only support page size 64"

        block_tables = metadata.get_page_table_64()

        kv_cache_fp8 = self._get_index_k_read_buffer(pool, layer_id)

        blocksize = page_size
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            seqlens_32 = metadata.get_seqlens_expanded()
        else:
            seqlens_32 = metadata.get_seqlens_int32()
        assert len(q_fp8.shape) == 3
        num_q_padded = q_fp8.shape[0]
        n_real = seqlens_32.shape[0]
        if n_real < num_q_padded:
            q_fp8 = q_fp8[:n_real]
            weights = weights[:n_real]
        # aiter_paged_mqa_logits adds the next_n dim itself; the other two want it already there
        assert len(kv_cache_fp8.shape) == 2
        block_kv = 64
        num_heads_kv = 1
        head_dim_with_sf = 132
        kv_cache_fp8 = kv_cache_fp8.view(
            kv_cache_fp8.shape[0], block_kv, num_heads_kv, head_dim_with_sf
        )
        assert len(weights.shape) == 3
        weights = weights.squeeze(2)
        use_aiter_paged_mqa = self.paged_mqa_logits_backend.is_aiter()
        use_tilelang_paged_mqa = (
            not use_aiter_paged_mqa
            and self._should_use_tilelang_paged_mqa_logits(q_fp8)
        )

        (
            pool_seqlens,
            pool_context_lens,
            pool_block_tables,
            pool_schedule_metadata,
            topk_v2_plan,
        ) = self._get_kpool_decode_metadata(
            metadata=metadata,
            block_tables=block_tables,
            seqlens_32=seqlens_32,
            blocksize=blocksize,
            build_schedule_metadata=not (use_aiter_paged_mqa or use_tilelang_paged_mqa),
        )
        pool_max_seq_len = pool_block_tables.shape[1] * blocksize
        if use_aiter_paged_mqa:
            # kpool_fp8_index writes in AITER's tile order, so a row-major reader would misread the cache
            if not aiter_can_use_preshuffle_paged_mqa():
                raise RuntimeError(
                    "The ROCm k-pool indexer needs AITER's preshuffle paged-MQA "
                    "kernel. It requires Triton >= 3.5.0, or "
                    "AITER_ENABLE_AOT_GLUON_PA_MQA_LOGITS=1 with the AOT gluon "
                    "artifacts present in the image."
                )
            from sglang.kernels.ops.attention.dsa import aiter_paged_mqa_logits

            mqa_seqlens, mqa_block_tables, mqa_next_n = (
                self._kpool_verify_next_n_layout(
                    forward_batch, metadata, pool_seqlens, pool_block_tables, n_real
                )
            )
            logits = aiter_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                mqa_seqlens,
                mqa_block_tables,
                pool_max_seq_len,
                preshuffle=True,
                kv_block_size=block_kv,
                next_n=mqa_next_n,
            )
        elif use_tilelang_paged_mqa:
            from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
                tilelang_fp8_paged_mqa_logits,
            )

            logits = tilelang_fp8_paged_mqa_logits(
                q_fp8.unsqueeze(1),
                kv_cache_fp8,
                weights,
                pool_seqlens,
                pool_block_tables,
                pool_schedule_metadata,
                pool_max_seq_len,
                clean_logits=False,
            )
        else:
            logits = deep_gemm.fp8_paged_mqa_logits(
                q_fp8.unsqueeze(1),
                kv_cache_fp8,
                weights,
                pool_context_lens,
                pool_block_tables,
                pool_schedule_metadata,
                pool_max_seq_len,
                clean_logits=False,
            )

        page_table_1, topk_offsets, _ = self._kpool_fused_topk_mapping(metadata)
        topk_result = self._topk_from_kpool_logits(
            logits=logits,
            pool_lens=pool_seqlens,
            topk_v2_plan=topk_v2_plan,
            seq_lens=seqlens_32,
            page_table=page_table_1,
            topk_offsets=topk_offsets,
            out_rows=num_q_padded if num_q_padded != n_real else None,
        )
        return topk_result

    def _glm_b1_logits(self, q, kv, w, lens, tables, max_len):
        # TARGET_VERIFY and DRAFT_EXTEND_V2 repeat the same request page map.
        # The six per-query pool lengths remain distinct. No speculative reads
        # of newly stored K are allowed before the predecessor dependency.
        if not (
            q.shape == (6, 32, 128)
            and q.dtype == torch.float8_e4m3fn
            and q.is_contiguous()
            and kv.dtype in (torch.uint8, torch.float8_e4m3fn)
            and kv.is_contiguous()
            and w.shape == (6, 32)
            and w.dtype == torch.float32
            and w.is_contiguous()
            and lens.shape == (6,)
            and lens.dtype == torch.int32
            and lens.is_contiguous()
            and tables.shape[0] >= 6
            and tables.dtype == torch.int32
            and tables.stride(1) == 1
            # The graph table includes spare slots for speculative overshoot.
            and 0 < max_len <= 262144 + 512
        ):
            return None
        module, opts = self._glm_b1
        logits = module.paged_logits_b1(
            q[None], kv, w, lens[None], tables[:1], max_len, prewait=False, extra=opts
        )
        if not self._glm_b1_seen and torch.cuda.is_current_stream_capturing():
            logger.info("GLM TP4 B1 paged MQA captured, striped=%s", bool(opts))
            self._glm_b1_seen = True
        return logits

    def _get_topk_paged_pre(
        self,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        pre: Dict[str, Any],
    ) -> torch.Tensor:
        """_get_topk_paged's deep_gemm branch with the metadata from _h26_topk_meta."""
        pool = get_token_to_kv_pool()
        kv_cache_fp8 = self._get_index_k_read_buffer(pool, layer_id)
        seqlens_32 = pre["seqlens_32"]
        assert len(q_fp8.shape) == 3
        num_q_padded = q_fp8.shape[0]
        n_real = seqlens_32.shape[0]
        if n_real < num_q_padded:
            q_fp8 = q_fp8[:n_real]
            weights = weights[:n_real]
        assert len(kv_cache_fp8.shape) == 2
        kv_cache_fp8 = kv_cache_fp8.view(kv_cache_fp8.shape[0], 64, 1, 132)
        assert len(weights.shape) == 3
        weights = weights.squeeze(2)
        (
            pool_seqlens,
            pool_context_lens,
            pool_block_tables,
            pool_schedule_metadata,
            topk_v2_plan,
        ) = pre["dec"]
        pool_max_seq_len = pool_block_tables.shape[1] * 64
        nn = pre.get("nn")
        q6 = _h87_q6_module() if nn is not None and _H87_NEXTN >= 2 else None
        logits = None
        if pre.get("batch_verify") and n_real == num_q_padded and q_fp8.is_contiguous():
            module, opts = self._glm_batch
            batch = n_real // 6
            try:
                logits = module.paged_logits_batch(
                    q_fp8.view(batch, 6, *q_fp8.shape[1:]),
                    kv_cache_fp8,
                    weights,
                    pool_seqlens,
                    pool_block_tables,
                    pool_max_seq_len,
                    opts,
                )
            except ValueError:
                # Unsupported layouts retain the standard DeepGEMM path.
                logits = None
            if logits is not None and batch not in self._glm_batch_logged and torch.cuda.is_current_stream_capturing():
                logger.info("GLM TP4 paged MQA captured with %d requests, six rows each", batch)
                self._glm_batch_logged.add(batch)
        if pre.get("b1_verify") and num_q_padded == 6:
            logits = self._glm_b1_logits(
                q_fp8, kv_cache_fp8, weights, pool_seqlens, pool_block_tables, pool_max_seq_len
            )
        if logits is not None:
            pass
        elif (
            q6 is not None
            and q_fp8.shape[0] == nn[1].numel()
            and q_fp8.is_contiguous()
            and q6.serves(nn[0], 64)
        ):
            next_n, cl2, bt2, md2 = nn
            logits = None
            h109 = _h109_module() if cl2.shape[0] == 1 else None
            if h109 is not None:
                try:
                    logits = h109.paged_logits_b1(
                        q_fp8.view(1, next_n, q_fp8.shape[1], q_fp8.shape[2]),
                        kv_cache_fp8,
                        weights,
                        cl2,
                        bt2,
                        pool_max_seq_len,
                        prewait=_H109_LOGITS >= 2,
                    )
                except ValueError:  # inputs outside its build (checked before any launch)
                    logits = None
            if logits is None:
                logits = q6.paged_logits(
                    q_fp8.view(cl2.shape[0], next_n, q_fp8.shape[1], q_fp8.shape[2]),
                    kv_cache_fp8,
                    weights,
                    cl2,
                    bt2,
                    md2,
                    pool_max_seq_len,
                )
        elif nn is not None and q_fp8.shape[0] == nn[1].numel() and q_fp8.is_contiguous():
            next_n, cl2, bt2, md2 = nn
            logits = deep_gemm.fp8_paged_mqa_logits(
                q_fp8.view(cl2.shape[0], next_n, q_fp8.shape[1], q_fp8.shape[2]),
                kv_cache_fp8,
                weights,
                cl2,
                bt2,
                md2,
                pool_max_seq_len,
                clean_logits=False,
            )
        else:
            logits = deep_gemm.fp8_paged_mqa_logits(
                q_fp8.unsqueeze(1),
                kv_cache_fp8,
                weights,
                pool_context_lens,
                pool_block_tables,
                pool_schedule_metadata,
                pool_max_seq_len,
                clean_logits=False,
            )
        if _h146_gate.MODE == 2:
            _h146_gate.mark_logits()
        return self._topk_from_kpool_logits(
            logits=logits,
            pool_lens=pool_seqlens,
            topk_v2_plan=topk_v2_plan,
            seq_lens=seqlens_32,
            page_table=pre["page_table_1"],
            topk_offsets=pre["topk_offsets"],
            out_rows=num_q_padded if num_q_padded != n_real else None,
        )

    def _kpool_topk_by_row_chunks(
        self,
        *,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        kv_fp8: Optional[Tuple[torch.Tensor, torch.Tensor]],
        logits_starts: Optional[torch.Tensor],
        logits_ends: torch.Tensor,
        pool_lens: torch.Tensor,
        seq_lens: Optional[torch.Tensor],
        page_table: Optional[torch.Tensor],
        page_table_row_index: Optional[torch.Tensor],
        topk_offsets: Optional[torch.Tensor],
        topk_row_starts: Optional[torch.Tensor],
        row_chunks: Tuple[slice, ...],
        out_rows: Optional[int],
    ) -> torch.Tensor:
        # Each row's top-k reads only its own logits row, pooled length and
        # page-table row, so row chunks select the same pages as one pass.
        single_chunk = len(row_chunks) == 1
        topk_result = None
        for rows in row_chunks:
            if kv_fp8 is None:
                # No pooled keys yet: every row scores an empty key set.
                logits = torch.empty(
                    (rows.stop - rows.start, 0),
                    dtype=torch.float32,
                    device=q_fp8.device,
                )
            else:
                assert logits_starts is not None
                k_fp8, k_scale = kv_fp8
                logits = self._fp8_mqa_logits(
                    q_fp8=q_fp8[rows].contiguous(),
                    k_fp8=k_fp8,
                    k_scale=k_scale,
                    weights=weights[rows].contiguous(),
                    starts=logits_starts[rows],
                    ends=logits_ends[rows],
                    clean_logits=True,
                )
            topk_chunk = self._topk_from_kpool_logits(
                logits=logits,
                pool_lens=pool_lens[rows],
                seq_lens=_slice_rows(tensor=seq_lens, rows=rows),
                # Addressed by request-pool ID through page_table_row_index,
                # so never sliced; without a row index it is per-query.
                page_table=(
                    page_table
                    if page_table_row_index is not None
                    else _slice_rows(tensor=page_table, rows=rows)
                ),
                topk_offsets=_slice_rows(tensor=topk_offsets, rows=rows),
                row_starts=_slice_rows(tensor=topk_row_starts, rows=rows),
                out_rows=out_rows if single_chunk else None,
                page_table_row_index=_slice_rows(
                    tensor=page_table_row_index, rows=rows
                ),
            )
            if single_chunk:
                return topk_chunk
            # Free this chunk's logits before the next one allocates.
            del logits
            if topk_result is None:
                # Rows past the last chunk are padding, matching out_rows.
                num_out_rows = row_chunks[-1].stop if out_rows is None else out_rows
                topk_result = torch.full(
                    (num_out_rows, topk_chunk.shape[1]),
                    -1,
                    dtype=topk_chunk.dtype,
                    device=topk_chunk.device,
                )
            topk_result[rows] = topk_chunk
        assert topk_result is not None
        return topk_result

    def _get_topk_ragged_kpool_plan(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            gather_index_k_scale_prefix_into,
        )

        plan = metadata.attn_metadata.kpool_extend_plan
        assert plan is not None, "kpool extend plan is required"
        assert len(weights.shape) == 3
        weights = weights.squeeze(-1)

        device = q_fp8.device
        total_q = q_fp8.shape[0]
        seq_lens_expanded = plan.seq_lens_expanded
        pool_lens = plan.pooled_seq_lens_expanded
        ks_per_q = plan.ragged_q_ks
        ke_per_q = plan.ragged_q_ke
        total_k_rows = plan.ragged_total_k_rows

        n_real = seq_lens_expanded.shape[0]
        assert n_real <= total_q, (
            f"plan has more real rows ({n_real}) than q_fp8 ({total_q})"
        )

        kv_fp8 = None
        if total_k_rows > 0:
            k_u8 = plan.ragged_k_u8
            k_scale = plan.ragged_k_scale
            assert k_u8 is not None and k_scale is not None
            pool = get_token_to_kv_pool()
            gather_index_k_scale_prefix_into(
                pool=pool,
                buf=self._get_index_k_read_buffer(pool, layer_id),
                page_indices=plan.ragged_concat_page_table,
                seq_len=total_k_rows,
                k_out=k_u8,
                scale_out=k_scale,
            )
            k_fp8 = k_u8.view(torch.float8_e4m3fn)
            kv_fp8 = (k_fp8.contiguous(), k_scale.contiguous())

        topk_method = metadata.topk_transform_method
        attn_metadata = metadata.attn_metadata
        page_table_all = None
        page_table_row_index_all = None
        topk_offsets_all = None
        if _should_fuse_kpool_topk(metadata):
            if topk_method == TopkTransformMethod.PAGED:
                page_table_all = plan.ragged_paged_page_table
                page_table_row_index_all = plan.ragged_paged_page_table_row_index
            elif topk_method == TopkTransformMethod.RAGGED:
                topk_offsets_all = attn_metadata.topk_indices_offset
        # The plan's table is req_to_token, indexed by request-pool ID.
        assert page_table_all is None or page_table_row_index_all is not None

        return self._kpool_topk_by_row_chunks(
            q_fp8=q_fp8,
            weights=weights,
            kv_fp8=kv_fp8,
            logits_starts=ks_per_q,
            logits_ends=ke_per_q,
            pool_lens=pool_lens,
            seq_lens=seq_lens_expanded,
            page_table=page_table_all,
            page_table_row_index=page_table_row_index_all,
            topk_offsets=topk_offsets_all,
            topk_row_starts=ks_per_q,
            row_chunks=_mqa_logits_row_chunks(
                num_rows=n_real, num_cols=total_k_rows, device=device
            ),
            out_rows=total_q,
        )

    def _get_topk_ragged_kpool(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        extend_pooled_cache: Optional[
            List[Optional[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]]
        ] = None,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            build_pooled_page_table_64,
            gather_index_k_scale_prefix_into,
        )

        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )

        kpool = self.index_kpool
        page_size = metadata.attn_metadata.page_size
        index_page_size = get_token_to_kv_pool().index_page_size
        token_nums = q_fp8.shape[0]
        tail_pool = kpool - 1
        topk_result = torch.empty(
            (token_nums, self.index_topk + tail_pool),
            device=q_fp8.device,
            dtype=torch.int32,
        )
        block_tables = metadata.get_page_table_64()
        seq_lens_expanded = metadata.get_seqlens_expanded()
        topk_method = metadata.topk_transform_method
        attn_metadata = metadata.attn_metadata
        topk_offsets = attn_metadata.topk_indices_offset

        q_offset = 0
        cache_write_stream = None
        pending_cache_req_pool_indices = set()
        pending_cache_tensors = []
        for i in range(forward_batch.batch_size):
            q_len = int(forward_batch.extend_seq_lens_cpu[i])
            if q_len == 0:
                continue

            seq_len = int(forward_batch.seq_lens_cpu[i].item())
            pool_seq_len = seq_len // kpool
            req_pool_idx = int(forward_batch.req_pool_indices[i].item())
            if (
                cache_write_stream is not None
                and req_pool_idx in pending_cache_req_pool_indices
            ):
                torch.cuda.current_stream().wait_stream(cache_write_stream)
                cache_write_stream = None
                pending_cache_req_pool_indices.clear()
                pending_cache_tensors.clear()

            q_slice = slice(q_offset, q_offset + q_len)
            local_seqlens = seq_lens_expanded[q_slice]
            local_pool_lens = torch.div(local_seqlens, kpool, rounding_mode="floor").to(
                torch.int32
            )

            if pool_seq_len > 0:
                cached_current = (
                    extend_pooled_cache[i] if extend_pooled_cache is not None else None
                )
                deferred_cache_write = None
                if cached_current is not None:
                    curr_pool_start, curr_k_fp8, curr_k_scale = cached_current[:3]
                    curr_pool_len = curr_k_fp8.shape[0]
                    if len(cached_current) == 4:
                        deferred_cache_write = (
                            cached_current[3],
                            curr_k_fp8,
                            curr_k_scale,
                        )
                else:
                    curr_pool_start, curr_pool_len = pool_seq_len, 0
                if (
                    pool_seq_len > 0
                    and deferred_cache_write is not None
                    and self.alt_stream is not None
                    and not get_is_capture_mode()
                ):
                    write_locs, write_k_fp8, write_k_scale = deferred_cache_write
                    current_stream = torch.cuda.current_stream()
                    self.alt_stream.wait_stream(current_stream)
                    pending_cache_tensors.append(
                        (write_locs, write_k_fp8, write_k_scale)
                    )
                    with torch.cuda.stream(self.alt_stream):
                        self._write_returned_compressed_pooled_index_cache(
                            layer_id,
                            write_locs,
                            write_k_fp8,
                            write_k_scale,
                        )
                    cache_write_stream = self.alt_stream
                    pending_cache_req_pool_indices.add(req_pool_idx)
                    deferred_cache_write = None

                if (
                    cached_current is not None
                    and curr_pool_start == 0
                    and curr_pool_len == pool_seq_len
                ):
                    k_fp8 = curr_k_fp8
                    k_scale = curr_k_scale
                elif (
                    cached_current is not None
                    and curr_pool_start >= 0
                    and curr_pool_start + curr_pool_len == pool_seq_len
                ):
                    if curr_pool_start > 0:
                        num_token_pages = (seq_len + page_size - 1) // page_size
                        token_page_table = block_tables[
                            i, :num_token_pages
                        ].contiguous()
                        pool_pages = (
                            curr_pool_start + index_page_size - 1
                        ) // index_page_size
                        pooled_page_table = build_pooled_page_table_64(
                            token_page_table, kpool
                        )[:pool_pages].contiguous()
                        k_u8 = torch.empty(
                            (pool_seq_len, self.head_dim),
                            dtype=torch.uint8,
                            device=q_fp8.device,
                        )
                        k_scale = torch.empty(
                            (pool_seq_len,), dtype=torch.float32, device=q_fp8.device
                        )
                        pool = get_token_to_kv_pool()
                        gather_index_k_scale_prefix_into(
                            pool=pool,
                            buf=self._get_index_k_read_buffer(pool, layer_id),
                            page_indices=pooled_page_table,
                            seq_len=curr_pool_start,
                            k_out=k_u8,
                            scale_out=k_scale,
                        )
                        k_u8[curr_pool_start:pool_seq_len].copy_(
                            curr_k_fp8.view(torch.uint8)
                        )
                        k_scale[curr_pool_start:pool_seq_len].copy_(curr_k_scale)
                        k_fp8 = k_u8.view(torch.float8_e4m3fn)
                    else:
                        k_fp8 = curr_k_fp8
                        k_scale = curr_k_scale
                else:
                    num_token_pages = (seq_len + page_size - 1) // page_size
                    token_page_table = block_tables[i, :num_token_pages].contiguous()
                    pool_pages = (pool_seq_len + index_page_size - 1) // index_page_size
                    pooled_page_table = build_pooled_page_table_64(
                        token_page_table, kpool
                    )[:pool_pages].contiguous()
                    seq_len_t = torch.tensor(
                        [pool_seq_len], dtype=torch.int32, device=q_fp8.device
                    )
                    k_fp8, k_scale = get_token_to_kv_pool().get_index_k_scale_buffer(
                        layer_id,
                        seq_len_t,
                        pooled_page_table.unsqueeze(0),
                        pool_seq_len,
                        pool_seq_len,
                    )
                    k_fp8 = k_fp8.view(torch.float8_e4m3fn)
                    k_scale = k_scale.view(torch.float32).squeeze(-1)
                row_starts = torch.zeros(
                    (q_len,), dtype=torch.int32, device=q_fp8.device
                )
                local_kv_fp8 = (k_fp8.contiguous(), k_scale.contiguous())
            else:
                row_starts = None
                local_kv_fp8 = None

            page_table_local = None
            topk_offsets_local = None
            if (
                _should_fuse_kpool_topk(metadata)
                and topk_method == TopkTransformMethod.PAGED
            ):
                page_table_local = (
                    get_req_to_token_pool()
                    .req_to_token[req_pool_idx, :seq_len]
                    .to(torch.int32)
                )
                page_table_local = page_table_local.unsqueeze(0).expand(q_len, -1)
            elif (
                _should_fuse_kpool_topk(metadata)
                and topk_method == TopkTransformMethod.RAGGED
                and topk_offsets is not None
            ):
                topk_offsets_local = topk_offsets[q_slice]

            # One request's logits still scale with its own context.
            local_topk = self._kpool_topk_by_row_chunks(
                q_fp8=q_fp8[q_slice],
                weights=weights[q_slice],
                kv_fp8=local_kv_fp8,
                logits_starts=row_starts,
                logits_ends=local_pool_lens,
                pool_lens=local_pool_lens,
                seq_lens=local_seqlens,
                page_table=page_table_local,
                page_table_row_index=None,
                topk_offsets=topk_offsets_local,
                topk_row_starts=None,
                row_chunks=_mqa_logits_row_chunks(
                    num_rows=q_len, num_cols=pool_seq_len, device=q_fp8.device
                ),
                out_rows=None,
            )

            topk_result[q_slice] = local_topk
            if pool_seq_len > 0 and deferred_cache_write is not None:
                write_locs, curr_k_fp8, curr_k_scale = deferred_cache_write
                self._write_returned_compressed_pooled_index_cache(
                    layer_id,
                    write_locs,
                    curr_k_fp8,
                    curr_k_scale,
                )
            q_offset += q_len

        if cache_write_stream is not None:
            torch.cuda.current_stream().wait_stream(cache_write_stream)
            pending_cache_tensors.clear()

        return topk_result

    def _get_topk_ragged(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        kpool_extend_cache: Optional[
            List[Optional[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]]
        ] = None,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        assert forward_batch.forward_mode.is_extend_without_speculative()

        page_size = get_token_to_kv_pool().index_page_size
        assert page_size == 64, "only support page size 64"
        assert len(weights.shape) == 3
        weights = weights.squeeze(-1)
        return self._get_topk_ragged_kpool(
            forward_batch,
            layer_id,
            q_fp8,
            weights,
            metadata,
            extend_pooled_cache=kpool_extend_cache,
        )

    def _forward_cuda_skip_logits(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        metadata: BaseIndexerMetadata,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        assert forward_batch.forward_mode.is_extend_without_speculative()

        key = self._get_k_bf16(x, positions)
        self._compress_write(
            x=x,
            key=key,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=layer_id,
            metadata=metadata,
        )

        if not return_indices:
            return None

        return self._full_topk_for_short_sequence(metadata, x.device)

    def forward_k_only(
        self,
        *,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
    ) -> None:
        """Write the pooled indexer K cache and tails for the batch's tokens."""
        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        if metadata is None:
            return
        self._forward_cuda_skip_logits(
            x,
            positions,
            forward_batch,
            layer_id,
            metadata=metadata,
            return_indices=False,
        )

    def _forward_cuda_target_verify(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        metadata: BaseIndexerMetadata,
        enable_dual_stream: bool,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        assert is_cuda() or is_hip(), "DSA kpool target_verify needs CUDA or ROCm"
        plan = metadata.attn_metadata.kpool_write_plan
        assert plan is not None, "DSA kpool target_verify requires kpool_write_plan"
        num_draft_tokens = plan.num_draft_tokens
        h89_st, self._h89_live = self._h89_live, None

        if (
            self.h26_side_stream is not None
            and enable_dual_stream
            and return_indices
            and self.compress_gate_stream is not None
            and _indexer_qpath.enabled()
            and not _indexer_qpath.BROKEN
            and self.head_dim == 128
            and self.block_size == 128
            and not (not self.skip_rope and self.rope_head_dim > 0)
            and q_lora.dim() == 2
            and q_lora.shape[0] * self.n_heads <= _indexer_qpath.MAX_ROWS
            and self._h26_meta_ok(x.device)
        ):
            return self._forward_cuda_target_verify_h26(
                x, q_lora, forward_batch, layer_id, metadata, plan, h89_st
            )
        if h89_st is not None:
            # q_lora was normed on alt_stream for the H89 IQ_NORM path, which is not taken
            torch.cuda.current_stream().wait_event(h89_st[3])

        fuse_qpath = (
            return_indices
            and _indexer_qpath.enabled()
            and is_cuda()
            and self.head_dim == 128
            and self.block_size == 128
            and not (not self.skip_rope and self.rope_head_dim > 0)
            and q_lora.dim() == 2
            and q_lora.shape[0] * self.n_heads <= _indexer_qpath.MAX_ROWS
        )
        head_gate_side = (
            enable_dual_stream
            and return_indices
            and self.compress_gate_stream is not None
            and _HEAD_GATE_SIDE
        )
        query, key, gate_score_maybe, head_weights = self._get_q_k_bf16(
            q_lora,
            x,
            positions,
            enable_dual_stream=enable_dual_stream,
            forward_batch=forward_batch,
            precompute_compress_gate=(
                enable_dual_stream and self.compress_gate_stream is not None
            ),
            precompute_head_gate=enable_dual_stream and return_indices,
            defer_rotate=fuse_qpath,
            head_gate_side=head_gate_side,
        )

        def _quant_and_gate():
            if head_gate_side:
                torch.cuda.current_stream().wait_event(self._head_gate_event)
            if fuse_qpath and not _indexer_qpath.BROKEN:
                hw = head_weights
                if hw is None:
                    hw = self._project_and_scale_head_gates(x)
                try:
                    q_fp8_, _, weights_ = _indexer_qpath.fused_indexer_qpath(
                        query.contiguous(),
                        hw,
                        self.softmax_scale,
                        self.scale_fmt is not None,
                    )
                    return q_fp8_, weights_
                except Exception as e:  # compile failure at the first (eager) call
                    if get_is_capture_mode():
                        raise
                    _indexer_qpath.BROKEN = True
                    logger.warning("SGLANG_OPT_INDEXER_QPATH_FUSED disabled: %r", e)
            # the Hadamard was deferred when fuse_qpath; a new name keeps `query` a closure read
            q = rotate_activation(query) if fuse_qpath else query
            q_fp8_, q_scale_ = act_quant(q, self.block_size, self.scale_fmt)
            return q_fp8_, self._resolve_head_gate_weights(x, q_scale_, head_weights)

        pool = get_token_to_kv_pool()
        tail_k_buf, tail_score_buf = pool.get_compress_tail_buffers(layer_id)

        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            kpool_write_tail_and_maybe_compress,
        )

        buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)

        def _compress_write() -> None:
            # Only rows covered by the write plan belong to verify sequences;
            # trailing MoE padding must not update per-request KPool state.
            num_write_tokens = plan.req.shape[0] * num_draft_tokens
            kpool_write_tail_and_maybe_compress(
                pool=pool,
                buf=buf,
                key=key[:num_write_tokens],
                score=self._compute_gate_score_if_missing(x, gate_score_maybe)[
                    :num_write_tokens
                ],
                tail_k=tail_k_buf,
                tail_score=tail_score_buf,
                ape=self.index_kpool_compress_ape,
                req_pool_indices=plan.req,
                write_start=plan.write_start,
                tail_logical_start=plan.tail_logical_start,
                write_loc=plan.write_loc,
                out_cache_loc=forward_batch.out_cache_loc[:num_write_tokens],
                num_draft_tokens=num_draft_tokens,
                round_scale=self.scale_fmt is not None,
                effective_n_per_batch=plan.effective_n_per_batch,
            )

        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if gate_score_maybe is not None:
                assert self.compress_gate_stream is not None
                self.alt_stream.wait_stream(self.compress_gate_stream)
            if return_indices:
                q_fp8, weights = _quant_and_gate()
            with torch.cuda.stream(self.alt_stream):
                _compress_write()
            current_stream.wait_stream(self.alt_stream)
        else:
            _compress_write()
            if return_indices:
                q_fp8, weights = _quant_and_gate()

        if not return_indices:
            return None
        return self._get_topk_paged(forward_batch, layer_id, q_fp8, weights, metadata)

    def h26_prelaunch(self, x: torch.Tensor) -> None:
        """SGLANG_OPT_DSA_INDEXER_PRELAUNCH: fork the x-only indexer ops from the layer input (before fused_a).
        Consumed by _forward_cuda_target_verify_h26; h26_join() joins them if another path ran."""
        if not _H26_PRELAUNCH or self.h26_side_stream is None or self.compress_gate_stream is None:
            return
        if x.dim() != 2 or x.shape[0] > _indexer_head_gate.MAX_M:
            return
        cur = torch.cuda.current_stream()
        side, gate = self.h26_side_stream, self.compress_gate_stream
        side.wait_stream(cur)
        gate.wait_stream(cur)
        if (
            _TP4_GATE_PRELAUNCH
            and self.h26_k_stream is not None
            and not _h89_iq.enabled()
            and not _h89_iq.kg_enabled()
            and self.n_heads == 32
            and self.head_dim == 128
            and self.index_kpool == 4
            and not getattr(self.wk, "set_lora", False)
            and not getattr(self.weights_proj, "set_lora", False)
            and getattr(self.wk, "bias", None) is None
            and getattr(self.weights_proj, "bias", None) is None
            and get_is_capture_mode()
        ):
            from .glm_kpool_gates import kpool_gates, supports_kpool_gates

            wk = getattr(self.wk, "weight", None)
            wg = self.index_kpool_compress_gate
            wh = getattr(self.weights_proj, "weight", None)
            if wk is not None and wh is not None and supports_kpool_gates(x, wk, wg, wh):
                ks = self.h26_k_stream
                # Only the KPool writer consumes key, on the same stream.
                defer = _TP4_GATE_NORM_WRITE and _H26_LAYER_NORM_WRITE and not _h130.KPOOL
                ks.wait_stream(cur)
                with torch.cuda.stream(ks):
                    key, gate_score, head_weights = kpool_gates(x, wk, wg, wh)
                    ev_hg = torch.cuda.Event()
                    ev_hg.record(ks)
                    if not defer:
                        key = self.k_norm(key)
                if not torch.cuda.is_current_stream_capturing():
                    head_weights.record_stream(cur)
                # The existing consumer waits on ev_hg before reading the
                # head weights and schedules KPool writes on this same stream.
                self._h26_pre = {
                    "x": x,
                    "head_weights": head_weights,
                    "ev_hg": ev_hg,
                    "gate_score": gate_score,
                    "key": key,
                    "deferred_k_norm": self.k_norm if defer else None,
                    "h130_kg_on_k": True,
                }
                return
        pre = {}
        if _h89_iq.enabled():
            # H89 IQ computes the head gate inside the q-path kernel
            pre["head_weights"], pre["ev_hg"] = None, None
        else:
            with torch.cuda.stream(side):
                pre["head_weights"] = self._project_and_scale_head_gates(x)
                ev = torch.cuda.Event()
                ev.record(side)
                pre["ev_hg"] = ev
        wkg = self._h89_kg_weight(x) if self.h26_k_stream is not None else None
        if wkg is None:
            with torch.cuda.stream(gate):
                pre["gate_score"] = F.linear(x, self.index_kpool_compress_gate)
        if wkg is not None:
            pre["h130_kg_on_k"] = True
        if wkg is not None and _h130.KAFTER:
            # H130 KAFTER: the k chain is forked after fused_a, in _forward_cuda_target_verify_h26
            pre["h130_wkg"] = wkg
        elif self.h26_k_stream is not None:
            ks = self.h26_k_stream
            ks.wait_stream(cur)
            with torch.cuda.stream(ks):
                if wkg is not None:
                    # H89 KG: one GEMM for [wk; compress gate]
                    y = _h89_kg_linear(x, wkg)
                    key = y[:, : self.head_dim]
                    pre["gate_score"] = y[:, self.head_dim :]
                else:
                    key, _ = self.wk(x)
                if not _h130.KPOOL and (
                    (_H26_LAYER_NORM_WRITE and key.shape == (6, 128))
                    or (_TP4_BATCH_LN and key.shape == (12, 128))
                ):
                    pre["deferred_k_norm"] = self.k_norm
                    pre["key"] = key
                else:
                    pre["key"] = self.k_norm(key)
        pre["x"] = x
        self._h26_pre = pre

    def _h89_kg_weight(self, x):
        if not _h89_iq.kg_enabled() or x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
            return None
        w = self._h89_wkg
        if w is None:
            wk = self.wk.weight
            g = self.index_kpool_compress_gate
            if not (wk.dtype == torch.bfloat16 and g.dtype == torch.bfloat16 and wk.shape == g.shape):
                return None
            if torch.cuda.is_current_stream_capturing():
                return None  # built on the first eager (warmup) call, never inside a capture
            w = torch.cat([wk.data, g.data], 0).contiguous()
            self._h89_wkg = w
        return w

    def h26_join(self) -> None:
        if self._h26_pre is None:
            return
        cur = torch.cuda.current_stream()
        cur.wait_stream(self.h26_side_stream)
        cur.wait_stream(self.compress_gate_stream)
        if self.h26_k_stream is not None:
            cur.wait_stream(self.h26_k_stream)
        self._h26_pre = None

    def _forward_cuda_target_verify_h26(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        metadata: BaseIndexerMetadata,
        plan,
        h89_st=None,
    ) -> torch.Tensor:
        """SGLANG_OPT_DSA_INDEXER_STREAM_SCHED: the captured verify / draft-extend indexer of
        _forward_cuda_target_verify (dual stream, fused q path, no rope) with only the true data edges:

          main:  wq_b -> [wait head gate] -> fused q path -> [wait k-pool write, meta] -> logits -> top-k
          side:  head gate
          meta:  paged-MQA / top-k metadata (pooled page table, DeepGEMM schedule)
          gate:  compress-gate GEMM
          alt:   wk -> k_norm -> [wait compress gate] -> k-pool tail write + compress

        The kernels and their inputs are the ones of the default path, so the result is bit-exact."""
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            kpool_write_tail_and_maybe_compress,
        )

        num_draft_tokens = plan.num_draft_tokens
        cur = torch.cuda.current_stream()
        side, gate, alt = self.h26_side_stream, self.compress_gate_stream, self.alt_stream
        meta_s = self.h26_meta_stream
        pre_x = self._h26_pre
        self._h26_pre = None
        if pre_x is not None and pre_x["x"] is not x:
            # not the tensor the prelaunch used: join it and run the normal schedule
            cur.wait_stream(side)
            cur.wait_stream(gate)
            if self.h26_k_stream is not None:
                cur.wait_stream(self.h26_k_stream)
            pre_x = None
        if pre_x is None:
            side.wait_stream(cur)
            gate.wait_stream(cur)
        kstream = alt
        if pre_x is not None and ("key" in pre_x or "h130_wkg" in pre_x):
            kstream = self.h26_k_stream
        else:
            alt.wait_stream(cur)
        meta_s.wait_stream(cur)

        h130_ev_fa = None
        if pre_x is not None and "h130_wkg" in pre_x:
            h130_ev_fa = torch.cuda.Event()
            h130_ev_fa.record(cur)
        # wq_b heads the critical q chain: captured first, it keeps the main lane in the graph
        use_iq = _h89_iq.usable(self, x, q_lora) and (pre_x is None or pre_x["head_weights"] is None)
        if use_iq and h89_st is not None and _h89_iq.usable(self, x, h89_st[0]):
            # H89 IQ_NORM: from the raw q_a (q_a_layernorm in-kernel); q_lora (normed on alt) is not read here
            q_fp8, _, weights = _h89_iq.iq(self, x, h89_st[0], qn_w=h89_st[1], qn_eps=h89_st[2])
        elif use_iq:
            # H89 IQ: wq_b + head gate + fused q path in one launch (no side-stream head gate, no join)
            if h89_st is not None:
                cur.wait_event(h89_st[3])
            q_fp8, _, weights = _h89_iq.iq(self, x, q_lora)
        else:
            if h89_st is not None:
                cur.wait_event(h89_st[3])
            with deep_gemm_wrapper.configure_deep_gemm_num_sms(self.half_device_sm_count):
                query, _ = self.wq_b(q_lora)
                query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
        if pre_x is not None and "h130_wkg" in pre_x:
            # H130 KAFTER: the KG GEMM -> k LayerNorm chain, ordered after fused_a (ev_fa) and captured after the IQ
            # launch, so the IQ kernel is placed first and the GEMM does not share the SMs with fused_a.
            ks = self.h26_k_stream
            ks.wait_event(h130_ev_fa)
            with torch.cuda.stream(ks):
                y = None
                if _h130.KAFTER_MODE == 2:
                    from sglang.srt.layers.quantization import unquant as _uq

                    y = _uq.h130_splitk(x, pre_x["h130_wkg"], _h130.KG_STAGES)
                if y is None:
                    y = _h89_kg_linear(x, pre_x["h130_wkg"])
                pre_x["key"] = self.k_norm(y[:, : self.head_dim])
                pre_x["gate_score"] = y[:, self.head_dim :]
            kstream = ks
        if _H26_ABSORB_AFTER_WQB and kstream is not alt:
            # alt (free of the k chain when it is prelaunched) carries the absorb chain captured after the
            # indexer: hold it until wq_b is done, so q_b does not share the SMs with wq_b
            ev_wqb = torch.cuda.Event()
            ev_wqb.record(cur)
            alt.wait_event(ev_wqb)

        if pre_x is not None:
            head_weights, ev_hg, gate_score = pre_x["head_weights"], pre_x["ev_hg"], pre_x["gate_score"]
            if head_weights is None and not use_iq:
                # prelaunch skipped the head gate for IQ but IQ cannot run on this input
                with torch.cuda.stream(side):
                    head_weights = self._project_and_scale_head_gates(x)
                    ev_hg = torch.cuda.Event()
                    ev_hg.record(side)
        elif use_iq:
            head_weights, ev_hg = None, None
            with torch.cuda.stream(gate):
                gate_score = F.linear(x, self.index_kpool_compress_gate)
        else:
            with torch.cuda.stream(side):
                head_weights = self._project_and_scale_head_gates(x)
                ev_hg = torch.cuda.Event()
                ev_hg.record(side)

            with torch.cuda.stream(gate):
                gate_score = F.linear(x, self.index_kpool_compress_gate)

        pool = get_token_to_kv_pool()
        tail_k_buf, tail_score_buf = pool.get_compress_tail_buffers(layer_id)
        buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
        with torch.cuda.stream(kstream):
            if kstream is alt:
                key, _ = self.wk(x)
                delayed = None
                if (
                    _TP4_BATCH_LN
                    and not _h130.KPOOL
                    and num_draft_tokens == 6
                    and 2 <= plan.req.shape[0] <= 5
                    and key.dtype == torch.bfloat16
                ):
                    delayed = self.k_norm
                else:
                    key = self.k_norm(key)
            else:
                key = pre_x["key"]
                delayed = pre_x.get("deferred_k_norm")
            if not (_h130.KPOOL and pre_x is not None and pre_x.get("h130_kg_on_k")):
                # (with KG the gate score comes from the k stream itself: the gate stream holds no work)
                kstream.wait_stream(gate)
            num_write_tokens = plan.req.shape[0] * num_draft_tokens
            kpool_write_tail_and_maybe_compress(
                pool=pool,
                buf=buf,
                key=key[:num_write_tokens],
                score=gate_score[:num_write_tokens],
                tail_k=tail_k_buf,
                tail_score=tail_score_buf,
                ape=self.index_kpool_compress_ape,
                req_pool_indices=plan.req,
                write_start=plan.write_start,
                tail_logical_start=plan.tail_logical_start,
                write_loc=plan.write_loc,
                out_cache_loc=forward_batch.out_cache_loc[:num_write_tokens],
                num_draft_tokens=num_draft_tokens,
                round_scale=self.scale_fmt is not None,
                deferred_k_norm=delayed,
                effective_n_per_batch=plan.effective_n_per_batch,
            )

        h130_meta = _h130.xmeta_take(metadata, forward_batch) if _h130.XMETA else None
        if h130_meta is not None and _h130.XMETA_MODE == 2 and not torch.cuda.is_current_stream_capturing():
            _h130.xmeta_record_stream(h130_meta[0], cur)
        if h130_meta is not None and _h130.XMETA_CHECK and not torch.cuda.is_current_stream_capturing():
            cur.wait_event(h130_meta[1])
            _h130.xmeta_check(h130_meta[0], self._h26_topk_meta(forward_batch, metadata))
        if h130_meta is None:
            h130_meta = _h130.meta_get(metadata, forward_batch, layer_id)
        if h130_meta is not None:
            # H130 META: built by an earlier DSA layer of this forward (layer-independent inputs)
            pre, h130_meta_ev = h130_meta
        else:
            h130_meta_ev = None
            with torch.cuda.stream(meta_s):
                pre = self._h26_topk_meta(forward_batch, metadata)
                if _h130.META:
                    ev = torch.cuda.Event()
                    ev.record(meta_s)
                    _h130.meta_put(metadata, forward_batch, layer_id, pre, ev)

        if not use_iq:
            cur.wait_event(ev_hg)
            q_fp8, _, weights = _indexer_qpath.fused_indexer_qpath(
                query.contiguous(),
                head_weights,
                self.softmax_scale,
                self.scale_fmt is not None,
            )
        cur.wait_stream(kstream)
        cur.wait_stream(side)
        cur.wait_stream(gate)
        if h130_meta_ev is not None:
            cur.wait_event(h130_meta_ev)
        else:
            cur.wait_stream(meta_s)
        return self._get_topk_paged(
            forward_batch, layer_id, q_fp8, weights, metadata, pre=pre
        )

    def forward_cuda(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
        use_cuda_graph: bool = True,
    ) -> Optional[torch.Tensor]:
        self._h89_live, self._h89_qraw = self._h89_qraw, None
        if (
            use_cuda_graph
            and is_in_breakable_cuda_graph()
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            from sglang.srt.layers.attention.dsa.kpool_prefill_cuda_graph import (
                bcg_kpool_indexer_prefill_with_output,
            )

            # K-pool prefill plans contain request-specific tensors and launch
            # counts. Like the ordinary DSA indexer, execute them eagerly and
            # bridge the result into a stable buffer for captured attention.
            output = torch.empty(
                (
                    x.shape[0] if return_indices else 0,
                    self.index_topk + self.index_kpool - 1,
                ),
                dtype=torch.int32,
                device=x.device,
            )
            bcg_kpool_indexer_prefill_with_output(
                self, x, q_lora, positions, output, layer_id
            )
            return output if return_indices else None
        return self._forward_cuda_impl(
            x,
            q_lora,
            positions,
            forward_batch,
            layer_id,
            return_indices,
        )

    @property
    def topk_output_width(self):
        return self.index_topk + self.index_kpool - 1

    def _forward_cuda_impl(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        if is_hip() and not is_gfx1250_supported():
            from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant
        elif not is_npu():
            from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)

        enable_dual_stream = (
            self.alt_stream is not None
            and get_is_capture_mode()
            and q_lora.shape[0] > 0
            and q_lora.shape[0] <= DUAL_STREAM_TOKEN_THRESHOLD
            # The BCG eager break must finish its indexer work before starting
            # the next capture segment; keep its projections on one stream.
            and not (
                is_in_breakable_cuda_graph()
                and forward_batch.forward_mode.is_extend_without_speculative()
            )
        )

        # Skip DSA if the attention backend chooses to skip this batch.
        if metadata is None:
            return None

        # Spec-v2 decode/verify batches may carry no CPU seq_lens mirror (the
        # backend opts out of the D2H); test emptiness on the device shape.
        mode = forward_batch.forward_mode
        if mode.is_idle() or forward_batch.seq_lens.shape[0] == 0:
            return torch.full(
                (x.shape[0], self.index_topk + self.index_kpool - 1),
                -1,
                dtype=torch.int,
                device=x.device,
            )

        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            return self._forward_cuda_target_verify(
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=layer_id,
                act_quant=act_quant,
                metadata=metadata,
                enable_dual_stream=enable_dual_stream,
                return_indices=return_indices,
            )

        if self._h89_live is not None:
            torch.cuda.current_stream().wait_event(self._h89_live[3])
            self._h89_live = None
        skip_logits_computation = False
        if forward_batch.forward_mode.is_extend_without_speculative():
            if forward_batch.seq_lens_cpu is not None:
                batch_max_kv_len = forward_batch.seq_lens_cpu.max().item()
                skip_logits_computation = batch_max_kv_len <= self.index_topk

        if skip_logits_computation:
            return self._forward_cuda_skip_logits(
                x,
                positions,
                forward_batch,
                layer_id,
                metadata,
                return_indices,
            )

        precompute_compress_gate = (
            self.index_kpool > 1
            and self.index_kpool_compress
            and enable_dual_stream
            and forward_batch.forward_mode.is_decode_or_idle()
            and self.compress_gate_stream is not None
        )
        query, key, gate_score, head_weights = self._get_q_k_bf16(
            q_lora,
            x,
            positions,
            enable_dual_stream,
            forward_batch=forward_batch,
            precompute_compress_gate=precompute_compress_gate,
            precompute_head_gate=enable_dual_stream and return_indices,
        )

        has_kpool_extend_plan = metadata.attn_metadata.kpool_extend_plan is not None
        is_prefill = forward_batch.forward_mode.is_extend_without_speculative()
        defer_kpool_cache_write = (
            is_prefill and return_indices and not has_kpool_extend_plan
        )

        def compress_write():
            return self._compress_write(
                x=x,
                key=key,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=layer_id,
                metadata=metadata,
                gate_score=gate_score,
                return_compressed=is_prefill and return_indices,
                write_cache=not defer_kpool_cache_write,
            )

        overlap_decode = (
            enable_dual_stream and forward_batch.forward_mode.is_decode_or_idle()
        )
        if overlap_decode or self._can_overlap_prefill(forward_batch, return_indices):
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if gate_score is not None:
                self.alt_stream.wait_stream(self.compress_gate_stream)
            with torch.cuda.stream(self.alt_stream):
                kpool_extend_cache = compress_write()
            if return_indices:
                q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
                weights = self._resolve_head_gate_weights(x, q_scale, head_weights)
            current_stream.wait_stream(self.alt_stream)
        else:
            if return_indices:
                q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
            kpool_extend_cache = compress_write()
            if return_indices:
                weights = self._resolve_head_gate_weights(x, q_scale, head_weights)

        if not return_indices:
            return None

        if is_cuda() or is_hip():
            if (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            ):
                topk_result = self._get_topk_paged(
                    forward_batch, layer_id, q_fp8, weights, metadata
                )
            else:
                if has_kpool_extend_plan:
                    topk_result = self._get_topk_ragged_kpool_plan(
                        forward_batch,
                        layer_id,
                        q_fp8,
                        weights,
                        metadata,
                    )
                else:
                    topk_result = self._get_topk_ragged(
                        forward_batch,
                        layer_id,
                        q_fp8,
                        weights,
                        metadata,
                        kpool_extend_cache=kpool_extend_cache,
                    )
        else:
            raise NotImplementedError(
                "kpool indexer is only supported on CUDA and ROCm"
            )
        return topk_result

    def forward_npu(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        layer_scatter_modes=None,
        dynamic_scale: torch.Tensor = None,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        """BF16/INT8/FP8 compression and request-level pooled-key selection on A3/A5."""

        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        if metadata is None:
            return None

        assert forward_batch.seq_lens_cpu is not None
        mode = forward_batch.forward_mode
        if mode.is_idle() or len(forward_batch.seq_lens_cpu) == 0 or x.shape[0] == 0:
            return torch.full(
                (x.shape[0], self.index_topk + self.index_kpool - 1),
                -1,
                dtype=torch.int,
                device=x.device,
            )

        key, _ = self.wk(x)
        key = self.k_norm(key)
        gate_score = F.linear(x, self.index_kpool_compress_gate)
        query, _ = self.wq_b(q_lora)  # [T,H*D]
        query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)  # [T,H,D]
        if self.rope_head_dim > 0 and not self.skip_rope:  # with RoPE
            q_rope = query[..., : self.rope_head_dim]
            k_rope = key[..., : self.rope_head_dim]
            q_rope, k_rope = self.rotary_emb(positions, q_rope, k_rope)
            query[..., : self.rope_head_dim] = q_rope
            key[..., : self.rope_head_dim] = k_rope

        from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (
            _compress_write_npu,
            _get_topk_npu,
        )

        # --- Write Phase ---
        _compress_write_npu(
            key=key,
            gate_score=gate_score,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=layer_id,
            metadata=metadata,
            compress_ape=self.index_kpool_compress_ape,
            index_kpool=self.index_kpool,
        )

        if not return_indices:
            return None

        # --- Read Phase ---
        # Get model weights. Here only apply 1/sqrt(H). PoolKeyIndexer will apply 1/sqrt(D)
        weights, _ = self.weights_proj(x.float())  # [T,H]
        weights = (weights * self.n_heads**-0.5).contiguous()  # Keep FP32 here
        return _get_topk_npu(
            layer_id=layer_id,
            query=query,
            weights=weights,
            positions=positions,
            metadata=metadata,
            index_topk=self.index_topk,
            index_kpool=self.index_kpool,
        )  # [T, index_topk + index_kpool - 1]
