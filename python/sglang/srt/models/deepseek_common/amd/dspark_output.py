"""Use the native gfx1250 output-projection path on eligible DSpark drafts."""

import functools
from typing import NamedTuple

import torch

from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
    apply_wo_a_fp8_mxscale_fused_invrope,
    is_wo_a_fp8_block32_supported,
    is_wo_a_fp8_fused_invrope_supported,
)
from sglang.srt.models.deepseek_common.amd.dspark_projections import (
    BLOCK,
    HEAD_DIM,
    HIDDEN,
    LOCAL_HEADS,
    MAX_BATCH,
    PREPARE_ERRORS,
    RELOAD_ERROR,
    TP,
    eligible_rows,
    encode_scale,
    logger,
    quantize_bf16,
    read_weight,
)

_GROUPS, _N, _K, _ROPE = 2, 1024, 4096, 64


def _layout(attn):
    return (
        attn.is_dsv41
        and attn.attn_tp_size == TP
        and 0 <= attn.attn_tp_rank < TP
        and (attn.n_local_groups, attn.n_local_heads, attn.head_dim)
        == (_GROUPS, LOCAL_HEADS, HEAD_DIM)
        and (attn.rope_head_dim, attn.o_lora_rank, attn.compress_ratio)
        == (_ROPE, _N, 0)
    )


def retain_wo_a(stages, weights, pieces):
    """Keep only the local checkpoint shard before stock BF16 dequantization."""
    for key, tensor in weights:
        parts = key.split(".")
        if (
            len(parts) == 5
            and parts[0] == "mtp"
            and parts[1].isascii()
            and parts[1].isdigit()
            and parts[2:4] == ["attn", "wo_a"]
            and parts[4] in ("weight", "scale")
            and int(parts[1]) < len(stages)
        ):
            stage, kind = int(parts[1]), parts[4]
            attn = stages[stage].self_attn
            if _layout(attn):
                piece = _local_piece(tensor, kind, attn.attn_tp_rank)
                if piece is not None:
                    pieces[stage, kind] = piece
                else:
                    pieces.pop((stage, kind), None)
        yield key, tensor


def _local_piece(value, kind, rank):
    if kind == "weight":
        rows, cols = _GROUPS * _N, _K
        if value.dtype != torch.float8_e4m3fn:
            return None
    else:
        rows, cols = _GROUPS * _N // BLOCK, _K // BLOCK
        if value.dtype == torch.float8_e8m0fnu:
            value = value.contiguous().view(torch.uint8)
        if value.dtype not in (torch.float32, torch.uint8):
            return None
    if value.shape != (TP * rows, cols):
        return None
    return value.narrow(0, rank * rows, rows).clone(
        memory_format=torch.contiguous_format
    )


def can_retain_wo_a():
    return is_wo_a_fp8_block32_supported() and is_wo_a_fp8_fused_invrope_supported()


class _DraftWoBInput(NamedTuple):
    """BF16 wo_a output produced within this projection, not an mHC sidecar."""

    value: torch.Tensor


def _apply_wo_b(layer, x, bias=None, *, fallback, ops):
    if not isinstance(x, _DraftWoBInput):
        return fallback(layer, x, bias=bias)
    q, scale = quantize_bf16(x.value)
    return ops.run(q, scale, layer._draft_wo_b_weight, layer._draft_wo_b_scale)


def _pack_layer(attn, ops, weight, scale):
    from sglang.srt.models.deepseek_v4 import _freqs_cis_to_cos_sin

    if not _layout(attn) or weight is None or scale is None:
        raise ValueError("missing native draft wo_a shard")
    if scale.dtype == torch.float32:
        scale = encode_scale(scale)
    elif (scale == 255).any().item():
        scale = None
    if scale is None:
        raise ValueError("invalid wo_a microscaling codes")
    wo_b = attn.wo_b
    if not (
        wo_b.input_is_parallel
        and not wo_b.use_dp_attention_reduce
        and not wo_b.use_decode_attn_tp
        and wo_b.reduce_results
    ):
        raise ValueError("unexpected draft wo_b reduction layout")
    wb, sb = read_weight(wo_b, RowParallelLinear, HIDDEN, _GROUPS * _N)
    if wb.device != attn.wo_a.weight.device:
        raise ValueError("draft output projection spans devices")
    wb, sb = ops.pack(wb, sb)
    wa = ops.shuffle(weight.to(wb.device).view(_GROUPS, _N, _K), (16, 16))
    if wa.shape != (_GROUPS, _N, _K) or not wa.is_contiguous():
        raise ValueError("unexpected draft wo_a shuffle result")
    sa = scale.to(wb.device).view(_GROUPS, _N // BLOCK, _K // BLOCK)
    cos, sin = _freqs_cis_to_cos_sin(attn.freqs_cis, torch.bfloat16, wb.device)
    return wa, sa, cos, sin, wb, sb


@torch.no_grad()
def prepare_output(model, ops, pieces):
    if not pieces:
        return
    try:
        rows = ops.rows(HIDDEN, _GROUPS * _N, max_batch=MAX_BATCH)
        if not rows:
            return
        attns = [stage.self_attn for stage in model.stages]
        packed = [
            _pack_layer(attn, ops, pieces.get((i, "weight")), pieces.get((i, "scale")))
            for i, attn in enumerate(attns)
        ]
    except PREPARE_ERRORS as err:
        logger.debug("gfx1250 DSpark output preparation declined: %s", err)
        return
    for attn, (wa, sa, cos, sin, wb, sb) in zip(attns, packed):
        for name, value in zip(
            (
                "_draft_wo_a_weight",
                "_draft_wo_a_scale",
                "_draft_wo_a_cos",
                "_draft_wo_a_sin",
            ),
            (wa, sa, cos, sin),
        ):
            attn.register_buffer(name, value, persistent=False)
        wo_b = attn.wo_b
        wo_b.register_buffer("_draft_wo_b_weight", wb, persistent=False)
        wo_b.register_buffer("_draft_wo_b_scale", sb, persistent=False)
        method = wo_b.quant_method
        method.apply = functools.partial(_apply_wo_b, fallback=method.apply, ops=ops)
        attn._draft_output_rows = rows
        attn._draft_output_project = project_output
    model._derived_weight_cache_error = RELOAD_ERROR
    logger.info("gfx1250 DSpark output prepared for row counts %s", sorted(rows))


def project_output(attn, o, positions, batch, defer_all_reduce):
    rows = o.shape[0]
    if not (
        rows in attn._draft_output_rows
        and eligible_rows(batch, rows)
        and _layout(attn)
        and o.is_cuda
        and o.dtype == torch.bfloat16
        and o.shape == (rows, LOCAL_HEADS, HEAD_DIM)
        and positions.shape == (rows,)
        and positions.dtype == torch.int64
        and positions.device == o.device == attn._draft_wo_a_weight.device
    ):
        return None
    y = apply_wo_a_fp8_mxscale_fused_invrope(
        o.contiguous(),
        positions.contiguous(),
        attn._draft_wo_a_cos,
        attn._draft_wo_a_sin,
        _GROUPS,
        attn._draft_wo_a_weight,
        attn._draft_wo_a_scale,
    )
    # Keep RowParallelLinear's allocation and collective behavior.
    out, _ = attn.wo_b(
        _DraftWoBInput(y.reshape(rows, _GROUPS * _N)),
        skip_all_reduce=defer_all_reduce,
    )
    return out
