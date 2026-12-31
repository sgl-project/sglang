import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

LOWM_MAX_TOKENS = 64
LOWM_FUSED_ROUTE_MAX_TOKENS = 16
_NUM_EXPERTS = 128
_TOP_K = 8
_MAX_WIDTH = 4096


@cache_once
def _combine_module():
    if not current_arch().is_sm(12):
        raise RuntimeError("inkling2_moe_lowm_sm120 requires NVIDIA SM12x")
    return load_jit(
        "inkling2_moe_combine_lowm_sm120",
        cuda_files=["inkling2/moe_lowm_sm120.cuh"],
        cuda_wrappers=[
            ("moe_combine_bf16", "inkling2_moe_lowm_sm120::moe_combine_bf16"),
        ],
    )


@cache_once
def _route_module():
    if not current_arch().is_sm(12):
        raise RuntimeError("inkling2_moe_lowm_sm120 requires NVIDIA SM12x")
    return load_jit(
        "inkling2_moe_route_lowm_sm120",
        cuda_files=["inkling2/moe_route_lowm_sm120.cuh"],
        cuda_wrappers=[
            (
                "route_topk_meta_lowm",
                "inkling2_moe_route_sm120::route_topk_meta_lowm",
            ),
            (
                "route_metadata_lowm",
                "inkling2_moe_route_sm120::route_metadata_lowm",
            ),
        ],
    )


@cache_once
def _quant_module(hidden_size: int):
    if not current_arch().is_sm(12):
        raise RuntimeError("inkling2_moe_lowm_sm120 requires NVIDIA SM12x")
    return load_jit(
        "inkling2_moe_quant_lowm_sm120",
        str(hidden_size),
        cuda_files=["inkling2/moe_nvfp4_quant_lowm_sm120.cuh"],
        cuda_wrappers=[
            (
                "nvfp4_quant_dedup_lowm",
                f"inkling2_moe_nvfp4_quant_sm120::nvfp4_quant_dedup_lowm<{hidden_size}>",
            ),
        ],
    )


def can_use_lowm_moe(
    experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    tokens: int | None = None,
    device: torch.device | None = None,
) -> bool:
    """SM12x low-M MoE eligibility; checks tokens and device when provided."""
    return (
        (tokens is None or 0 < tokens <= LOWM_MAX_TOKENS)
        and experts == _NUM_EXPERTS
        and top_k == _TOP_K
        and 0 < hidden_size <= _MAX_WIDTH
        and 0 < intermediate_size <= _MAX_WIDTH
        and hidden_size % 128 == 0
        and intermediate_size % 128 == 0
        and (device is None or device.type == "cuda")
        and current_arch().is_sm(12)
    )


def lowm_mxfp8_max_tokens() -> int:
    """Max token count for the low-M MXFP8 grouped GEMM on the current SM12x GPU."""
    if current_arch().is_sm(12, 0):
        return LOWM_MAX_TOKENS
    if current_arch().is_sm(12):
        return 1
    return 0


def route_topk_meta_lowm(partials, bias, route_scale, global_scale=None):
    _, tokens, _ = partials.shape
    n = tokens * _TOP_K
    dev = partials.device
    ids = torch.empty((tokens, _TOP_K), dtype=torch.int32, device=dev)
    weights = torch.empty((tokens, _TOP_K), dtype=torch.float32, device=dev)
    src2dst = torch.empty(n, dtype=torch.int32, device=dev)
    dst2src = torch.empty(n, dtype=torch.int32, device=dev)
    gammas = torch.empty(n, dtype=torch.float32, device=dev)
    offsets = (
        torch.zeros(_NUM_EXPERTS + 1, dtype=torch.int32, device=dev)
        if tokens == 0
        else torch.empty(_NUM_EXPERTS + 1, dtype=torch.int32, device=dev)
    )
    if tokens:
        _route_module().route_topk_meta_lowm(
            partials,
            bias,
            global_scale,
            ids,
            weights,
            src2dst,
            dst2src,
            gammas,
            offsets,
            route_scale,
        )
    return ids, weights, src2dst, dst2src, gammas, offsets


def route_metadata_lowm(ids, weights, num_experts=_NUM_EXPERTS):
    """Build expert-order routing maps; out-of-range expert IDs emit -1 in src2dst."""
    if num_experts != _NUM_EXPERTS:
        raise ValueError(
            f"route_metadata_lowm requires {_NUM_EXPERTS} experts, got {num_experts}"
        )
    flat_ids = ids.view(-1)
    flat_w = weights.view(-1)
    n = flat_ids.numel()
    dev = flat_ids.device
    src2dst = torch.empty(n, dtype=torch.int32, device=dev)
    dst2src = torch.empty(n, dtype=torch.int32, device=dev)
    gammas = torch.empty(n, dtype=torch.float32, device=dev)
    offsets = (
        torch.zeros(num_experts + 1, dtype=torch.int32, device=dev)
        if n == 0
        else torch.empty(num_experts + 1, dtype=torch.int32, device=dev)
    )
    if n:
        _route_module().route_metadata_lowm(
            flat_ids, flat_w, src2dst, dst2src, gammas, offsets
        )
    return src2dst, dst2src, gammas, offsets


def nvfp4_quant_dedup_lowm(x, ids, src2dst, offsets):
    """Quantize each token once and scatter to valid expert slots (skipping -1 sentinels)."""
    _, width = x.shape
    mod = _quant_module(width)
    flat_ids = ids.view(-1)
    rows = flat_ids.numel()
    scale_rows = ((rows + 127 * _NUM_EXPERTS + 127) // 128) * 128
    values = torch.empty((rows, width // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((scale_rows, width // 16), dtype=torch.uint8, device=x.device)
    amax = torch.empty(rows, dtype=torch.float32, device=x.device)
    mod.nvfp4_quant_dedup_lowm(x, flat_ids, src2dst, offsets, values, scales, amax)
    return values, scales, amax


def moe_combine_bf16(down_bf16, src2dst, top_k=_TOP_K):
    """Sum routed BF16 rows per token in FP32, skipping -1 or out-of-range src2dst slots."""
    mod = _combine_module()
    tokens = src2dst.numel() // _TOP_K
    _, hidden = down_bf16.shape
    out = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=down_bf16.device)
    mod.moe_combine_bf16(down_bf16, src2dst, out, top_k)
    return out
