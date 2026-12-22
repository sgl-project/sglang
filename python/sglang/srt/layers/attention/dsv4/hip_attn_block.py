"""gfx950 DeepSeek-V4 attention-block fast paths (``SGLANG_HIP_DSV4_ATTN_BLOCK``).

``attn_block_scope`` wraps one ``MQALayer`` call of ``NonCudaDecoderMixin.forward`` and picks,
from host-side values only (forward mode, rows on this rank, context parallel, DP attention,
C4 or C128 layer), which of these run inside it. Each produces the same bits as the stock
path it replaces; every call outside the cases below runs the stock path unchanged.

- q front (target verify, 1-80 / 113-256 rows): wqkv_a split-K partials, then one kernel for
  the split-K reduce + q_norm + fp8 quant (3 launches -> 2).
- bf16 kv_score (C128 target verify <= 160 rows; C4 + C128 under CP prefill >= 2048 rows/rank):
  the compressor keeps the wkv_gate GEMM output in bf16 and the compress kernel widens it on
  load, dropping a cast kernel (and halving the CP kv_score all-gather).
- wo_b prefill tiles (C128 or CP prefill, 1000-1180 / 1700-2240 rows): a faster ck_tile
  instance where aiter's tuned table picks CK.
- wq_b 16k (DP attention prefill, 15360-16384 rows, no CP): wq_b as two 8192-row ck_tile calls.

Rows are the region's rows on this rank, so all ranks of a tensor-parallel group agree.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, ContextManager, Optional, Tuple

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported, is_gfx1250_supported

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsv4.compressor import Compressor
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

_is_gfx950 = is_gfx95_supported() and not is_gfx1250_supported()

# Envelopes measured with the attention_block UT on MI355X (DeepSeek-V4-Pro, TP8 / DEP8).
# q front: the rows where aiter's tuned table runs wqkv_a on the Triton split-K GEMM.
Q_FRONT_ROWS = ((1, 80), (113, 256))
_Q_LORA_RANK = 1536
_WQKV_A_NK = (2048, 7168)
# TP8 C4 verify at padded batch 9 / 10 measured 0.978 with the q front: keep it stock.
TP_C4_VERIFY_STOCK_BATCH = (9, 10)
BF16_KV_SCORE_VERIFY_MAX_ROWS = 160
BF16_KV_SCORE_CP_MIN_ROWS = 2048


class _QFront(msgspec.Struct):
    weight_ptr: int
    norm_weight: torch.Tensor
    eps: float
    transpose_scale: bool
    # (qkv_a data_ptr, normed q_lora, q_lora fp8, scales), set by the GEMM, read by q_norm
    stash: Optional[tuple] = None


class _Plan(msgspec.Struct):
    rows: int
    q_front: Optional[_QFront] = None
    wo_b_tiles: bool = False
    wq_b_16k: bool = False
    bf16_kv_score: Tuple[Compressor, ...] = ()

    def uses_gemm(self) -> bool:
        return self.q_front is not None or self.wo_b_tiles or self.wq_b_16k


# Set only by _scope's try/finally around one MQALayer call on the forward thread; every
# reader takes None as "run stock".
_ACTIVE: Optional[_Plan] = None


def attn_block_scope(
    attn, x: torch.Tensor, forward_batch: ForwardBatch
) -> ContextManager:
    """Arm the attention-block fast paths for one call of ``attn`` (an MQALayer) on x;
    a no-op context when the flag is off or no fast path applies. Enter it inside
    ``attn.maybe_use_decode_attn_tp`` so the local head count is the one the call uses."""
    if not (_is_gfx950 and envs.SGLANG_HIP_DSV4_ATTN_BLOCK.get()):
        return contextlib.nullcontext()
    plan = _make_plan(attn, x, forward_batch)
    if plan is None:
        return contextlib.nullcontext()
    return _scope(plan)


@contextlib.contextmanager
def _scope(plan: _Plan):
    global _ACTIVE
    from sglang.srt.layers.quantization.fp8_utils import bpreshuffle_gemm_override

    prev, _ACTIVE = _ACTIVE, plan
    try:
        if plan.uses_gemm():
            with bpreshuffle_gemm_override(_gemm_override, claims=_claims_gemm):
                yield
        else:
            yield
    finally:
        _ACTIVE = prev


def _make_plan(attn, x: torch.Tensor, forward_batch: ForwardBatch) -> Optional[_Plan]:
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.layers.quantization.fp8_utils import _use_aiter_bpreshuffle_gfx95

    mode = forward_batch.forward_mode
    verify = mode.is_target_verify()
    extend = mode.is_extend() and not verify
    if (
        not (verify or extend)
        or attn.is_dsv41
        or not _use_aiter_bpreshuffle_gfx95
        or x.dim() != 2
        or x.dtype != torch.bfloat16
        or x.shape[0] == 0
    ):
        return None
    rows = x.shape[0]
    c4 = attn.indexer is not None
    dp_attn = attn.n_local_heads >= attn.n_heads
    cp = is_cp_active(forward_batch)
    if verify:
        if forward_batch.batch_size in TP_C4_VERIFY_STOCK_BATCH and c4 and not dp_attn:
            return None
        plan = _Plan(
            rows=rows,
            q_front=_q_front(attn, rows),
            bf16_kv_score=_bf16_kv_score_targets(
                attn,
                ok=not c4 and not cp and rows <= BF16_KV_SCORE_VERIFY_MAX_ROWS,
            ),
        )
    else:
        from sglang.kernels.ops.gemm.dsv4_attn_blockscale_hip import (
            WO_B_PREFILL_TILES,
            WQ_B_16K_TILES,
        )

        eager = not torch.cuda.is_current_stream_capturing()
        plan = _Plan(
            rows=rows,
            wo_b_tiles=eager and (cp or not c4) and _in_table(WO_B_PREFILL_TILES, rows),
            wq_b_16k=eager and dp_attn and not cp and _in_table(WQ_B_16K_TILES, rows),
            bf16_kv_score=_bf16_kv_score_targets(
                attn, ok=cp and rows >= BF16_KV_SCORE_CP_MIN_ROWS
            ),
        )
    if not (plan.uses_gemm() or plan.bf16_kv_score):
        return None
    return plan


def _in_table(table, rows: int) -> bool:
    return any(lo <= rows <= hi for ents in table.values() for lo, hi, _, _ in ents)


def _q_front(attn, rows: int) -> Optional[_QFront]:
    if not (
        any(lo <= rows <= hi for lo, hi in Q_FRONT_ROWS)
        and attn.fuse_wqa_wkv
        and attn.q_lora_rank == _Q_LORA_RANK
        and not attn._q_lora_quant_e8m0(with_indexer=True)
    ):
        return None
    from sglang.srt.layers.quantization.fp8_utils import _use_aiter_bpreshuffle_gfx95

    return _QFront(
        weight_ptr=attn.wqkv_a.weight.data_ptr(),
        norm_weight=attn.q_norm.weight,
        eps=attn.q_norm.variance_epsilon,
        transpose_scale=_use_aiter_bpreshuffle_gfx95,
    )


def _bf16_kv_score_targets(attn, *, ok: bool) -> Tuple[Compressor, ...]:
    from sglang.srt.layers.attention.dsv4.compressor import Compressor, _use_aiter

    if not ok or not _use_aiter or attn.compressor is None:
        return ()
    if attn.indexer is None:
        comps = (attn.compressor,) if attn.compressor.ratio == 128 else ()
    else:
        comps = tuple(
            c for c in (attn.compressor, attn.indexer.compressor) if c.ratio == 4
        )
    return tuple(
        c
        for c in comps
        if isinstance(c, Compressor) and c.wkv_gate.weight.dtype == torch.bfloat16
    )


def _claims_gemm(weight: torch.Tensor, rows: int) -> bool:
    """True for a GEMM ``_gemm_override`` takes under the armed plan (checked before
    the activation quant, so a per-weight bound GEMM can step aside for it)."""
    plan = _ACTIVE
    if plan is None or rows != plan.rows:
        return False
    qf = plan.q_front
    if qf is not None and weight.data_ptr() == qf.weight_ptr:
        return True
    from sglang.kernels.ops.gemm import dsv4_attn_blockscale_hip as gemms

    n, k = weight.shape
    return (
        plan.wo_b_tiles and gemms.has_tile(gemms.WO_B_PREFILL_TILES, rows, n, k)
    ) or (plan.wq_b_16k and gemms.has_tile(gemms.WQ_B_16K_TILES, rows, n, k))


def _gemm_override(
    xq: torch.Tensor,
    wq: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Called by aiter_w8a8_block_fp8_linear in place of the bpreshuffle GEMM while a
    plan is armed; None keeps the stock GEMM."""
    plan = _ACTIVE
    if (
        plan is None
        or out_dtype != torch.bfloat16
        or x_scale.dtype != torch.float32
        or w_scale.dtype != torch.float32
    ):
        return None
    from sglang.kernels.ops.gemm import dsv4_attn_blockscale_hip as gemms

    qf = plan.q_front
    if (
        qf is not None
        and wq.data_ptr() == qf.weight_ptr
        and xq.shape[0] == plan.rows
        and (wq.shape[0], xq.shape[1]) == _WQKV_A_NK
    ):
        return _q_front_gemm(qf, xq, wq, x_scale, w_scale)
    if plan.wo_b_tiles:
        out = gemms.prefill_tile_gemm(
            xq, wq, x_scale, w_scale, table=gemms.WO_B_PREFILL_TILES
        )
        if out is not None:
            return out
    if plan.wq_b_16k:
        return gemms.prefill_tile_gemm(
            xq, wq, x_scale, w_scale, table=gemms.WQ_B_16K_TILES
        )
    return None


def _q_front_gemm(qf: _QFront, xq, wq, x_scale, w_scale) -> Optional[torch.Tensor]:
    from sglang.kernels.ops.attention.dsv4.q_front_fused_hip import (
        fused_qkv_a_reduce_q_norm_quant,
    )
    from sglang.kernels.ops.gemm.dsv4_attn_blockscale_hip import (
        wqkv_a_split_k_partials,
    )

    partials = wqkv_a_split_k_partials(xq, wq, x_scale, w_scale)
    if partials is None or partials.dim() == 2:
        # not the Triton GEMM here, or it did not split K (that is the stock result)
        return partials
    ksplit = partials.shape[0]
    if ksplit & (ksplit - 1):
        return None
    qkv, q_normed, q_fp8, q_scale = fused_qkv_a_reduce_q_norm_quant(
        partials,
        qf.norm_weight,
        qf.eps,
        _Q_LORA_RANK,
        qf.transpose_scale,
    )
    qf.stash = (qkv.data_ptr(), q_normed, q_fp8, q_scale)
    return qkv


def take_q_norm_quant(
    hidden_states: torch.Tensor, weight: torch.Tensor, eps: float
) -> Optional[tuple]:
    """``((q_lora_fp8, scales), q_lora_normed)`` already made by the q front for this q_lora
    (the leading q_lora_rank columns of the qkv_a it returned), else None."""
    plan = _ACTIVE
    if plan is None or plan.q_front is None:
        return None
    qf = plan.q_front
    stash, qf.stash = qf.stash, None
    if (
        stash is None
        or hidden_states.data_ptr() != stash[0]
        or weight is not qf.norm_weight
        or eps != qf.eps
        or tuple(hidden_states.shape) != (plan.rows, _Q_LORA_RANK)
    ):
        return None
    _, q_normed, q_fp8, q_scale = stash
    if qf.transpose_scale:
        from sglang.srt.layers.quantization.fp8_utils import (
            view_aiter_fused_rms_transposed_fp8_scale,
        )

        q_scale = view_aiter_fused_rms_transposed_fp8_scale(q_scale)
    return (q_fp8, q_scale), q_normed


def keeps_bf16_kv_score(compressor: Compressor) -> bool:
    """Whether the armed plan lets this compressor's kv_score stay bf16."""
    plan = _ACTIVE
    return plan is not None and any(c is compressor for c in plan.bf16_kv_score)
