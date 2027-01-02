"""Model-side Ascend implementations used by DeepSeek V4 target and draft."""

import torch

from sglang.srt.hardware_backend.npu.dsv4 import dsv4_mhc as mhc
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope as rope
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35, is_npu_op_supported

__all__ = [
    "prepare_dspark_commit_kv",
    "dspark_commit_kv",
    "mhc",
    "rope",
    "uses_stage_local_draft_weights",
    "stage_local_draft_weight_mapper",
    "needs_fp8_byte_gather",
    "engram_signed_root",
    "supports_engram_host_uva",
    "make_engram_offload_backend",
]


def uses_stage_local_draft_weights() -> bool:
    # The 910 export carries MTP-local QuaRot embedding/head weights;
    # the native 950 draft shares the target vocabulary.
    return not is_npu_arch35()


def stage_local_draft_weight_mapper():
    from sglang.srt.layers.quantization.modelslim.modelslim import (
        remap_dspark_weight_name_npu,
    )

    return remap_dspark_weight_name_npu


def needs_fp8_byte_gather() -> bool:
    # Ascend 950 implements neither FP8 indexing nor the E8M0 cast.
    return is_npu_arch35()


def supports_engram_host_uva() -> bool:
    # The per-rank host mapping is A2-only; A3 uses the shared mapped pool.
    return 220 <= torch.npu.get_soc_version() < 230


def make_engram_offload_backend(layout, dim: int, layer_id: int, weight_dtype):
    from sglang.srt.hardware_backend.npu.modules.engram_offload import (
        NpuEngramOffloadBackend,
    )
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

    if weight_dtype == torch.uint8:
        raise ValueError("NPU Engram offload supports INT8/FP8 tables, not MXFP4")
    if weight_dtype == torch.int8 and not is_npu_arch22():
        # Only the arch22 mapped lookup accepts offloaded INT8 codes.
        raise ValueError("INT8 Engram requires device-local table shards")
    assert layout is not None, "NPU Engram offload requires the layer's EngramLayout"
    return NpuEngramOffloadBackend(layout, dim, layer_id, weight_dtype)


def engram_signed_root(magnitude: torch.Tensor, dot: torch.Tensor) -> torch.Tensor:
    if dot.device.type != "npu":
        return torch.copysign(magnitude, dot)
    # Preserve 950's numeric comparison; 910 graph capture reads the FP32
    # sign bit, including negative zero, without executing copysign.
    negative = dot < 0 if is_npu_arch35() else dot.view(torch.int32) < 0
    return torch.where(negative, -magnitude, magnitude)


_DSPARK_ROW_BYTES = 608


def _supports_dspark_commit(attn, first):
    from sglang.srt.hardware_backend.npu.quantization import linear_method_npu as npu

    w = attn.wkv
    method = w.quant_method
    scheme = getattr(w, "scheme", None)
    kernel = getattr(scheme, "kernel", method)
    block_gemm = getattr(method, "w8a8_block_fp8_linear", None)
    if not isinstance(kernel, npu.NPUMXFP8LinearMethod) and not (
        getattr(method, "block_quant", False)
        and block_gemm is npu.npu_w8a8_mxfp8_linear
    ):
        return False

    scale = getattr(w, "weight_scale_inv", None)
    gamma = attn.kv_norm.weight
    width = first.hidden_size
    return (
        attn.freqs_cis is first.freqs_cis
        and w.weight.dtype == torch.float8_e4m3fn
        and w.weight.shape == (width, 512)
        and scale is not None
        and scale.shape == (width // 64, 512, 2)
        and scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and gamma.shape == (512,)
        and gamma.dtype == torch.bfloat16
        and w.weight.device == scale.device == gamma.device == first.wkv.weight.device
    )


@torch.inference_mode()
def prepare_dspark_commit_kv(draft):
    """Pack compatible MXFP8 stages only after loader postprocessing succeeds."""
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import uses_draft_swa_ring

    packed = getattr(draft, "_dspark_commit", None)
    attns = [stage.self_attn for stage in draft.stages]
    if packed is None:
        if len(attns) != 3 or not uses_draft_swa_ring():
            return
        try:
            from sgl_kernel_npu.operators.speculative import dspark_commit_kv as op
        except ImportError:
            return

        first = attns[0]
        if (
            not getattr(op, "supports_shared_rope", False)
            or not is_npu_op_supported(op)
            or not hasattr(torch, "float8_e8m0fnu")
            or first.hidden_size % 128
            or first.rope_head_dim != 64
            or NPUDSV4KVLayout.V4_FP8.kv_info(448, 64)[0] != _DSPARK_ROW_BYTES
            or not all(_supports_dspark_commit(a, first) for a in attns)
        ):
            return
        rope.Dsv4NpuRoPE.for_freqs(first.freqs_cis).ensure_tables(torch.bfloat16)
        weight = scale = gamma = None
    else:
        op, weight, scale, gamma = packed
        if len(attns) != 3 or not all(
            _supports_dspark_commit(a, attns[0]) for a in attns
        ):
            raise ValueError("Incompatible DSpark KV weights after reload")

    weights = [a.wkv.weight.t().view(torch.uint8) for a in attns]
    scales = [a.wkv.weight_scale_inv.transpose(0, 1).view(torch.uint8) for a in attns]
    gammas = [a.kv_norm.weight for a in attns]
    if packed is not None:
        # Resizing an out= tensor can invalidate its captured graph address.
        for name, dst, part in (
            ("WKV", weight, weights[0]),
            ("scale", scale, scales[0]),
            ("gamma", gamma, gammas[0].unsqueeze(0)),
        ):
            if (
                dst.shape != (3 * part.shape[0], *part.shape[1:])
                or dst.dtype != part.dtype
                or dst.device != part.device
            ):
                raise ValueError(
                    f"DSpark KV reload would change the captured {name} layout"
                )
    draft._dspark_commit = (
        op,
        torch.cat(weights, out=weight),
        torch.cat(scales, out=scale),
        torch.stack(gammas, out=gamma),
    )


def dspark_commit_kv(draft, main_hidden, swa_loc, positions, pool):
    packed = getattr(draft, "_dspark_commit", None)
    if packed is None:
        return False
    ring = pool.swa_kv_pool
    if (
        pool.swa_req_ring_size is None
        or ring.layout is not NPUDSV4KVLayout.V4_FP8
        or ring.kv_cache_total_dim != _DSPARK_ROW_BYTES
        or main_hidden.dtype != torch.bfloat16
    ):
        return False
    if not main_hidden.shape[0]:
        return True

    op, weight, scale, gamma = packed
    attns = [stage.self_attn for stage in draft.stages]
    projected = draft._project_main_hidden(main_hidden, use_low_latency=False)
    x = draft._commit_kv_input(projected, [a.wkv for a in attns], use_low_latency=False)
    attn = attns[0]
    cos, sin = rope.Dsv4NpuRoPE.for_freqs(attn.freqs_cis).get_cos_sin(
        positions, torch.bfloat16, allow_build=False
    )
    # The first padding row is the draft ring's sink for masked slots.
    caches = [
        pool.get_swa_raw_buffer(a.layer_id)
        .view(torch.uint8)
        .view(-1, _DSPARK_ROW_BYTES)[: ring.size + 1]
        for a in attns
    ]
    x = x.contiguous()
    weight = weight.view(torch.float8_e4m3fn)
    slots = swa_loc.contiguous()
    op(x, weight, scale, gamma, cos, sin, slots, caches=caches, eps=attn.eps)
    return True
