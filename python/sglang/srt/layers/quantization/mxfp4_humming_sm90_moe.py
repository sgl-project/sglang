"""SM90 Humming 0.1.18 MXFP4 W4A16 (BF16 x E2M1 + UE8M0) MoE helper for SGLang."""

from __future__ import annotations

import ctypes
import gc
import json
import logging
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.nn as nn

from sglang.kernels.ops.moe.ep_moe_kernels import relu2_row_masked
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.moe.moe_runner.marlin import _fused_unpack_packed_topk
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        StandardCombineInput,
        StandardDispatchOutput,
    )

logger = logging.getLogger(__name__)

_HUMMING_IMPORT_ERROR: Optional[Exception] = None
try:
    from humming.config import GemmType as _HummingGemmType
    from humming.dtypes import DataType as _HummingDataType
    from humming.dtypes import torch_dtype_map as _HUMMING_TORCH_DTYPE_MAP
    from humming.layer import HummingMethod as _HummingMethod
    from humming.schema import HummingInputSchema as _HummingInputSchema
    from humming.schema import HummingWeightSchema as _HummingWeightSchema

    _HUMMING_AVAILABLE = True
except Exception as exc:
    _HummingGemmType = None
    _HummingDataType = None
    _HUMMING_TORCH_DTYPE_MAP = {}
    _HummingMethod = None
    _HummingInputSchema = None
    _HummingWeightSchema = None
    _HUMMING_AVAILABLE = False
    _HUMMING_IMPORT_ERROR = exc


_WARMED_SHAPES: set[tuple[int, int, int, int]] = set()
_SHARED_LOCKS: dict[int, torch.Tensor] = {}
_CFG_CACHE: dict[tuple[int, int, int, int], dict[str, Any]] = {}
_LOGGED_UNAVAILABLE = False
_LOGGED_SELECTED = False


def trim_host_heap() -> None:
    """Collect Python garbage and return freed glibc heap arenas to the OS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _build_ergo_h200_tuning_table() -> list[tuple[int, int, dict[str, Any]]]:
    """2-bucket use_stream_k=False tuning table measured on 8x H200 (EP8 Ergo)."""
    small_m_cfg: dict[str, Any] = {
        "block_shape": [8, 128, 64],
        "warp_shape": [8, 64, 32],
        "mma_type": "mma",
        "use_stream_k": False,
        "num_stages": 5,
        "num_ctas_per_sm": 4,
        "use_warp_spec": False,
        "use_tma": False,
        "use_tma_a": False,
        "use_tma_c": False,
        "use_tma_as": False,
        "use_tma_as2": False,
    }
    large_m_cfg: dict[str, Any] = {
        "mma_type": "wgmma",
        "block_shape": [128, 256, 64],
        "warp_shape": [128, 32, 64],
        "num_stages": 3,
        "num_ctas_per_sm": 1,
        "use_warp_spec": True,
        "use_tma": True,
        "use_stream_k": False,
        "smem_reuse_mode": "none",
        "producer_stage_unroll": 1,
        "wgmma_split_issue_wait": True,
        "wgmma_use_late_as": False,
        "raster_group_m": 1,
        "use_tma_a": False,
        "use_tma_c": False,
        "use_tma_as": False,
        "use_tma_as2": False,
    }
    return [
        (0, 256, small_m_cfg),
        (256, 1 << 30, large_m_cfg),
    ]


def _is_tuned_ergo_h200_setup(
    dev_idx: int, e_local: int, hidden_size: int, intermediate_size: int
) -> bool:
    """Only apply the H200-tuned table on >=132-SM SM90 parts matching Ergo EP8."""
    return (
        e_local == 32
        and hidden_size == 8192
        and intermediate_size == 4096
        and torch.cuda.get_device_properties(dev_idx).multi_processor_count >= 132
    )


def _normalize_tuning_table(
    raw_table: Any,
) -> tuple[list[tuple[int, int, int]], str]:
    entries = []
    for mn, mx, cfg in raw_table:
        cfg_copy = dict(cfg)
        # Keep Stream-K disabled across fallback configs so split-K reductions do
        # not drift or touch stream-K locks on CUDA graphs / all-inactive EP ranks.
        cfg_copy["use_stream_k"] = False
        entries.append([int(mn), int(mx), cfg_copy])
    buckets = [(mn, mx, int(cfg["block_shape"][0])) for mn, mx, cfg in entries]
    return buckets, json.dumps(entries)


def _get_shared_cfg(
    holder: nn.Module,
    dev_idx: int,
    e_local: int,
    hidden_size: int,
    intermediate_size: int,
) -> dict[str, Any]:
    key = (dev_idx, e_local, hidden_size, intermediate_size)
    cached = _CFG_CACHE.get(key)
    if cached is not None:
        return cached

    tuned = _is_tuned_ergo_h200_setup(dev_idx, e_local, hidden_size, intermediate_size)
    if tuned:
        w13_raw = _build_ergo_h200_tuning_table()
        w2_raw = w13_raw
    else:
        w13_raw = _HummingMethod.get_default_tuning_configs(
            layer=holder,
            use_f16_accum=False,
            gemm_type=_HummingGemmType.INDEXED,
            sublayer_name="w13",
        )
        w2_raw = _HummingMethod.get_default_tuning_configs(
            layer=holder,
            use_f16_accum=False,
            gemm_type=_HummingGemmType.INDEXED,
            sublayer_name="w2",
        )

    w13_buckets, w13_tc_str = _normalize_tuning_table(w13_raw)
    w2_buckets, w2_tc_str = _normalize_tuning_table(w2_raw)
    cfg_bundle = {
        "tuned_ergo_h200": tuned,
        "w13_buckets": w13_buckets,
        "w2_buckets": w2_buckets,
        "w13_tc_str": w13_tc_str,
        "w2_tc_str": w2_tc_str,
        "compute_config_str": json.dumps(
            {
                "use_f16_accum": False,
                "gemm_type": _HummingGemmType.INDEXED.value,
            }
        ),
        "e_local": e_local,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
    }
    _CFG_CACHE[key] = cfg_bundle
    return cfg_bundle


def _has_supported_layer_contract(layer: Any, method: Any) -> bool:
    if not getattr(method, "use_marlin", False) or getattr(
        method, "use_deepgemm_mxfp4_w4a16_valu", False
    ):
        return False
    rc = getattr(method, "moe_runner_config", None) or getattr(
        layer, "moe_runner_config", None
    )
    if rc is None:
        return False
    if (
        getattr(rc, "is_gated", True)
        or getattr(rc, "activation", None) != "relu2"
        or not getattr(rc, "no_combine", False)
        or getattr(rc, "no_combine_keep_router_weight", False)
        or getattr(rc, "apply_router_weight_on_input", False)
    ):
        return False
    if (
        getattr(layer, "w13_weight_bias", None) is not None
        or getattr(layer, "w2_weight_bias", None) is not None
    ):
        return False
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    if (
        w13 is None
        or w2 is None
        or not w13.is_cuda
        or not w2.is_cuda
        or w13.ndim != 3
        or w2.ndim != 3
    ):
        return False
    hidden_size = getattr(method, "hidden_size", getattr(layer, "hidden_size", None))
    inter_size = getattr(
        method,
        "intermediate_size_per_partition",
        getattr(layer, "intermediate_size_per_partition", None),
    )
    if (
        hidden_size is None
        or inter_size is None
        or hidden_size < 256
        or hidden_size % 256 != 0
        or inter_size < 256
        or inter_size % 256 != 0
    ):
        return False
    return getattr(layer, "params_dtype", torch.bfloat16) == torch.bfloat16


def is_humming_mxfp4_sm90_supported(layer: Any, method: Any) -> bool:
    """Return True when SM90 Humming MXFP4 W4A16 INDEXED MoE can serve this layer."""
    global _LOGGED_UNAVAILABLE
    if not get_platform().is_sm90:
        return False
    if not _has_supported_layer_contract(layer, method):
        return False
    if not _HUMMING_AVAILABLE:
        if not _LOGGED_UNAVAILABLE:
            _LOGGED_UNAVAILABLE = True
            logger.warning(
                "SM90 Humming MXFP4 MoE unavailable (%s); falling back to Marlin.",
                _HUMMING_IMPORT_ERROR,
            )
        return False
    return True


def _warmup_humming_buckets(
    holder: nn.Module,
    cfg: dict[str, Any],
    device: torch.device,
) -> None:
    """Warm all w13/w2 tuning buckets once per shape so CUDA graph capture compiles nothing."""
    dev_idx = 0 if device.index is None else int(device.index)
    e_local = cfg["e_local"]
    n_inter = cfg["intermediate_size"]
    k_hidden = cfg["hidden_size"]
    shape_key = (dev_idx, e_local, n_inter, k_hidden)
    if shape_key in _WARMED_SHAPES:
        return

    topk = 8
    x_dummy = torch.zeros((1, k_hidden), dtype=torch.bfloat16, device=device)
    ids_dummy = torch.full((1, topk), -1, dtype=torch.int32, device=device)
    ic1_dummy = torch.empty((topk, n_inter), dtype=torch.bfloat16, device=device)
    ic3_dummy = torch.empty((topk, k_hidden), dtype=torch.bfloat16, device=device)

    all_bms = sorted(
        {bm for _, _, bm in cfg["w13_buckets"]} | {bm for _, _, bm in cfg["w2_buckets"]}
    )
    aligned = {
        bm: moe_align_block_size(ids_dummy, bm, e_local, ignore_invalid_expert=True)
        for bm in all_bms
    }

    for mn, mx, bm in cfg["w13_buckets"]:
        valid_m = max(1, min(mx, mn + 1 if mn > 0 else 1))
        sm, em, nm = aligned[bm]
        _HummingMethod.forward_layer(
            layer=holder,
            inputs=x_dummy,
            outputs=ic1_dummy,
            sublayer_name="w13",
            sorted_ids=sm,
            expert_ids=em,
            num_tokens_padded=nm,
            compute_config=cfg["compute_config_str"],
            valid_shape_m=valid_m,
            top_k=topk,
            tuning_config=cfg["w13_tc_str"],
        )

    relu2_row_masked(ic1_dummy, ic1_dummy, ids_dummy)

    for mn, mx, bm in cfg["w2_buckets"]:
        valid_m = max(1, min(mx, mn + 1 if mn > 0 else 1))
        sm, em, nm = aligned[bm]
        _HummingMethod.forward_layer(
            layer=holder,
            inputs=ic1_dummy,
            outputs=ic3_dummy,
            sublayer_name="w2",
            sorted_ids=sm,
            expert_ids=em,
            num_tokens_padded=nm,
            compute_config=cfg["compute_config_str"],
            valid_shape_m=valid_m,
            top_k=1,
            tuning_config=cfg["w2_tc_str"],
        )

    _WARMED_SHAPES.add(shape_key)
    trim_host_heap()


def prepare_mxfp4_layer_for_humming(
    layer: Any,
    hidden_size: int,
    intermediate_size: int,
) -> None:
    """Repack MXFP4 layer weights into Humming SM90 W4A16 layout without doubling VRAM."""
    global _LOGGED_SELECTED
    if not _HUMMING_AVAILABLE:
        raise RuntimeError("humming-kernels is required for Humming MXFP4 MoE.")

    device = layer.w13_weight.device
    dev_idx = 0 if device.index is None else int(device.index)
    e_local = int(layer.w13_weight.shape[0])

    w_schema = _HummingWeightSchema(
        b_dtype=_HummingDataType.from_str("float4e2m1"),
        bs_dtype=_HummingDataType.from_str("float8e8m0"),
        weight_scale_group_size=32,
    )
    i_schema = _HummingInputSchema(a_dtype=_HummingDataType.from_str("bfloat16"))
    bs_torch_dtype = _HUMMING_TORCH_DTYPE_MAP.get(
        _HummingDataType.from_str("float8e8m0"), torch.uint8
    )

    locks = _SHARED_LOCKS.get(dev_idx)
    if locks is None:
        locks = torch.zeros(1024, dtype=torch.int32, device=device)
        _SHARED_LOCKS[dev_idx] = locks

    holder = nn.Module()
    holder.num_experts = e_local
    holder.hidden_size = hidden_size
    holder.intermediate_size_per_partition = intermediate_size
    holder.params_dtype = torch.bfloat16
    holder.register_buffer("locks", locks, persistent=False)

    # Transform w13 then w2 sequentially and drop raw tensors immediately to avoid peak VRAM spikes.
    for sub_name, shape_n, shape_k in (
        ("w13", intermediate_size, hidden_size),
        ("w2", hidden_size, intermediate_size),
    ):
        w_q = getattr(layer, f"{sub_name}_weight").data.contiguous().view(torch.int32)
        w_s = (
            getattr(layer, f"{sub_name}_weight_scale")
            .data.contiguous()
            .view(bs_torch_dtype)
        )
        delattr(layer, f"{sub_name}_weight")
        delattr(layer, f"{sub_name}_weight_scale")

        tensors = {"weight": w_q, "weight_scale": w_s}
        _HummingMethod.prepare_layer_meta(
            layer=holder,
            shape_n=shape_n,
            shape_k=shape_k,
            weight_schema=w_schema,
            input_schema=i_schema,
            num_experts=e_local,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            has_bias=False,
            torch_dtype=torch.bfloat16,
            sublayer_name=sub_name,
            tensors=tensors,
        )
        for key, tensor in tensors.items():
            setattr(
                holder,
                f"{sub_name}_{key}",
                nn.Parameter(tensor, requires_grad=False),
            )
        _HummingMethod.transform_humming_layer(holder, sublayer_name=sub_name)
        del tensors, w_q, w_s
        torch.cuda.empty_cache()

    cfg_bundle = _get_shared_cfg(
        holder, dev_idx, e_local, hidden_size, intermediate_size
    )

    layer._humming_moe = holder
    layer._humming_mxfp4_cfg = cfg_bundle
    layer._use_humming_mxfp4 = True
    layer._mxfp4_backend = "humming_mxfp4"

    if not _LOGGED_SELECTED:
        _LOGGED_SELECTED = True
        cfg_kind = (
            "ergo_h200_tuned" if cfg_bundle["tuned_ergo_h200"] else "humming_default"
        )
        log_info_on_rank0(
            logger,
            f"Preparing SM90 Humming MXFP4 MoE backend (e_local={e_local}, "
            f"hidden={hidden_size}, inter={intermediate_size}, tuning={cfg_kind}).",
        )

    _warmup_humming_buckets(holder, cfg_bundle, device)


def _pick_block_m(buckets: list[tuple[int, int, int]], valid_shape_m: int) -> int:
    for mn, mx, bm in buckets:
        if mn < valid_shape_m <= mx:
            return bm
    return buckets[-1][2]


def apply_humming_mxfp4_moe(
    layer: Any,
    dispatch_output: StandardDispatchOutput,
    hidden_size: int,
    hidden_pad: int = 0,
) -> StandardCombineInput:
    """Execute SM90 Humming MXFP4 W4A16 INDEXED MoE on already-local EP topk_ids."""
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    x = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output
    if not hasattr(topk_output, "topk_weights"):
        topk_ids, _ = _fused_unpack_packed_topk(topk_output.packed_topk_ids)
    else:
        topk_ids = topk_output.topk_ids

    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)

    m_tokens, orig_k = x.shape[0], x.shape[-1]
    topk = int(topk_ids.shape[1])
    if m_tokens == 0:
        return StandardCombineInput(hidden_states=x.new_empty((0, topk, orig_k)))

    x_padded = (
        x
        if orig_k == hidden_size
        else torch.nn.functional.pad(
            x, (0, hidden_size - orig_k if hidden_pad == 0 else hidden_pad)
        )
    )

    cfg = layer._humming_mxfp4_cfg
    holder = layer._humming_moe
    e_local = cfg["e_local"]
    n_inter = cfg["intermediate_size"]
    k_hidden = cfg["hidden_size"]

    dispatcher = getattr(layer, "dispatcher", None)
    expert_map = (
        getattr(dispatcher, "local_expert_mapping", None)
        if dispatcher is not None
        else None
    )
    global_num_experts = (
        int(dispatcher.num_experts) if expert_map is not None else e_local
    )
    ep_size = max(1, global_num_experts // e_local)
    valid_shape_m = max(1, (m_tokens * topk + ep_size - 1) // ep_size)
    bm_w13 = _pick_block_m(cfg["w13_buckets"], valid_shape_m)
    bm_w2 = _pick_block_m(cfg["w2_buckets"], valid_shape_m)

    sorted_ids, expert_ids, num_tokens_padded = moe_align_block_size(
        topk_ids,
        bm_w13,
        e_local,
        ignore_invalid_expert=True,
    )

    ic1 = torch.empty((m_tokens * topk, n_inter), dtype=torch.bfloat16, device=x.device)
    ic3 = torch.empty(
        (m_tokens * topk, k_hidden), dtype=torch.bfloat16, device=x.device
    )

    _HummingMethod.forward_layer(
        layer=holder,
        inputs=x_padded,
        outputs=ic1,
        sublayer_name="w13",
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_padded=num_tokens_padded,
        compute_config=cfg["compute_config_str"],
        valid_shape_m=valid_shape_m,
        top_k=topk,
        tuning_config=cfg["w13_tc_str"],
    )
    relu2_row_masked(ic1, ic1, topk_ids if expert_map is not None else None)
    if bm_w2 != bm_w13:
        sorted_ids, expert_ids, num_tokens_padded = moe_align_block_size(
            topk_ids,
            bm_w2,
            e_local,
            ignore_invalid_expert=True,
        )
    _HummingMethod.forward_layer(
        layer=holder,
        inputs=ic1,
        outputs=ic3,
        sublayer_name="w2",
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_padded=num_tokens_padded,
        compute_config=cfg["compute_config_str"],
        valid_shape_m=valid_shape_m,
        top_k=1,
        tuning_config=cfg["w2_tc_str"],
    )

    out = ic3.view(m_tokens, topk, k_hidden)
    if orig_k != k_hidden:
        out = out[:, :, :orig_k].contiguous()
    return StandardCombineInput(hidden_states=out)
