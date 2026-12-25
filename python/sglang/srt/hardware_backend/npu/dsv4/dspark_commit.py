"""Ascend 950 DSpark commit for DeepSeek-V4 FP8 draft rings."""

import logging

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
from sglang.srt.hardware_backend.npu.utils import is_npu_op_supported
from sglang.srt.mem_cache.deepseek_v4_memory_pool import uses_draft_swa_ring

logger = logging.getLogger(__name__)

# The released V4 FP8 writer stores 448 NoPE and 64 rotary channels per row.
_ROW_BYTES = 608


def _is_mxfp8(linear) -> bool:
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUMXFP8LinearMethod,
        npu_w8a8_mxfp8_linear,
    )

    method = linear.quant_method
    return linear.bias is None and (
        isinstance(method, NPUMXFP8LinearMethod)
        or isinstance(
            getattr(getattr(linear, "scheme", None), "kernel", None),
            NPUMXFP8LinearMethod,
        )
        or (
            getattr(method, "block_quant", False)
            and getattr(method, "w8a8_block_fp8_linear", None) is npu_w8a8_mxfp8_linear
        )
    )


def _pack_weights(attentions):
    weights, scales, gammas = [], [], []
    width = attentions[0].hidden_size
    device = attentions[0].kv_norm.weight.device
    for attn in attentions:
        linear = attn.wkv
        if not _is_mxfp8(linear):
            return None
        weight = linear.weight
        scale = getattr(linear, "weight_scale_inv", None)
        gamma = attn.kv_norm.weight
        if (
            weight.shape != (width, 512)
            or weight.dtype != torch.float8_e4m3fn
            or scale is None
            or scale.shape != (width // 64, 512, 2)
            or scale.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
            or gamma.shape != (512,)
            or gamma.dtype != torch.bfloat16
            or not weight.t().is_contiguous()
            or not scale.transpose(0, 1).is_contiguous()
            or weight.device != device
            or scale.device != device
            or gamma.device != device
        ):
            return None
        # Undo the K-major transpose views without converting FP8 or UE8M0.
        weights.append(weight.detach().t().view(torch.uint8))
        scales.append(scale.detach().transpose(0, 1).view(torch.uint8))
        gammas.append(gamma.detach())
    return (
        torch.cat(weights).view(torch.float8_e4m3fn),
        torch.cat(scales),
        torch.stack(gammas),
    )


def build_commit(model):
    """Bind only after the draft loader has prepared the MXFP8 linears."""
    if not uses_draft_swa_ring():
        logger.warning("Fused DSpark commit requires encoder SWA bounded replay")
        return None
    try:
        from sgl_kernel_npu.operators.speculative import dspark_commit_kv
    except ImportError:
        logger.warning("This sgl-kernel-npu build does not provide dspark_commit_kv")
        return None

    attns = [stage.self_attn for stage in model.stages]
    if (
        not is_npu_op_supported(dspark_commit_kv)
        or len(attns) != 3
        or NPUDSV4KVLayout.V4_FP8.kv_info(448, 64)[0] != _ROW_BYTES
        or any(
            a.head_dim != 512
            or a.rope_head_dim != 64
            or a.hidden_size % 128
            or a.eps <= 0
            or a.eps != attns[0].eps
            for a in attns
        )
    ):
        logger.warning("Fused DSpark commit needs three matching V4 FP8 draft stages")
        return None

    packed = _pack_weights(attns)
    if packed is None:
        logger.warning("Fused DSpark commit needs bias-free MXFP8 draft projections")
        return None

    ropes = [Dsv4NpuRoPE.for_freqs(a.freqs_cis) for a in attns]
    if all(r is ropes[0] for r in ropes):
        ropes = ropes[:1]
    for rope in ropes:
        rope.ensure_tables(torch.bfloat16)

    # Captured graphs keep references to the packed copies across forwards.
    model._derived_weight_cache_error = (
        "Restart with SGLANG_NPU_DSV4_FUSED_COMMIT_KV=0 before updating weights."
    )
    linears = [a.wkv for a in attns]

    def commit(draft, main_hidden, swa_loc, positions, pool):
        ring = pool.swa_kv_pool
        if (
            pool.swa_req_ring_size is None
            or pool.request_window is not None
            or getattr(pool, "layer_shard_enabled", False)
            or ring is None
            or ring.layout is not NPUDSV4KVLayout.V4_FP8
            or main_hidden.dtype != torch.bfloat16
            or main_hidden.device != packed[0].device
        ):
            return False
        if not main_hidden.shape[0]:
            return True

        # The first padding row is the same sink used by the ordinary ring writer.
        caches = []
        for attn in attns:
            buf = pool.get_swa_raw_buffer(attn.layer_id)
            if (
                buf.shape[-1] != _ROW_BYTES
                or buf.dtype != torch.float8_e4m3fn
                or not buf.is_contiguous()
            ):
                return False
            rows = buf.view(torch.uint8).view(-1, _ROW_BYTES)
            if rows.shape[0] <= ring.size:
                return False
            caches.append(rows[: ring.size + 1])
        if len(ropes) == 1:
            cos, sin = ropes[0].get_cos_sin(
                positions, torch.bfloat16, allow_build=False
            )
        else:
            tables = [
                r.get_cos_sin(positions, torch.bfloat16, allow_build=False)
                for r in ropes
            ]
            cos, sin = (torch.stack(items) for items in zip(*tables))
        projected = draft._project_main_hidden(main_hidden, use_low_latency=False)
        x = draft._commit_kv_input(projected, linears, use_low_latency=False)
        dspark_commit_kv(
            x.contiguous(),
            *packed,
            cos,
            sin,
            swa_loc.contiguous(),
            caches=caches,
            eps=attns[0].eps,
        )
        return True

    return commit
