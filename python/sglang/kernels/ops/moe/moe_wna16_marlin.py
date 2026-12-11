from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from sgl_kernel.scalar_type import ScalarType
    from tvm_ffi.module import Module

# Constants matching device::marlin_moe:: in marlin.cuh
_MAX_THREAD_N = 256


@cache_once
def _jit_moe_wna16_marlin_module(
    dtype: torch.dtype,
    b_q_type_id: int,
    is_ep: bool,
    has_bias: bool,
    expert_ids_are_sorted: bool = False,
    zero_inactive_output: bool = False,
    has_inactive_prefix_count: bool = False,
) -> Module:
    # Keyed by weight type: a module instantiates only that type's kernels.
    args = make_cpp_args(
        dtype,
        b_q_type_id,
        is_ep,
        has_bias,
        expert_ids_are_sorted,
        zero_inactive_output,
        has_inactive_prefix_count,
    )
    return load_jit(
        "moe_wna16_marlin",
        *args,
        cuda_files=["gemm/marlin_moe/moe_wna16_marlin.cuh"],
        cuda_wrappers=[
            (
                "moe_wna16_marlin_gemm",
                f"moe_wna16_marlin_gemm<{args}>",
            )
        ],
    )


_EMPTY_CACHE: dict[tuple[int, torch.dtype], torch.Tensor] = {}
_MAX_CACHE_C_TMP_SIZE = 8 * 1024 * 1024  # 32 MiB (float32)
_MAX_CACHED_STREAMS_PER_DEVICE = 4
_C_TMP_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _can_use_cache(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and compiler.is_compiling():
        return False
    return True


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _is_stream_capturing(dev_idx: int) -> bool:
    if torch.cuda.current_device() == dev_idx:
        return torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(dev_idx):
        return torch.cuda.is_current_stream_capturing()


def _get_empty(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if not _can_use_cache(device):
        return torch.empty(0, device=device, dtype=dtype)
    dev_idx = _device_index(device)
    if _is_stream_capturing(dev_idx):
        return torch.empty(0, device=device, dtype=dtype)
    key = (dev_idx, dtype)
    buf = _EMPTY_CACHE.get(key)
    if buf is None:
        buf = torch.empty(0, device=device, dtype=dtype)
        _EMPTY_CACHE[key] = buf
    return buf


def _or_empty(
    t: Optional[torch.Tensor], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    return t if t is not None else _get_empty(device, dtype)


def _get_c_tmp(device: torch.device, size: int) -> torch.Tensor:
    if size <= 0:
        return _get_empty(device, torch.float32)
    if size > _MAX_CACHE_C_TMP_SIZE or not _can_use_cache(device):
        return torch.empty(size, dtype=torch.float32, device=device)
    dev_idx = _device_index(device)
    # Bypass global cache during CUDA graph capture so graphs own their
    # pool-scoped scratch (prevents cross-graph aliasing and UAF on clear).
    if _is_stream_capturing(dev_idx):
        return torch.empty(size, dtype=torch.float32, device=device)
    stream_id = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    key = (dev_idx, stream_id)
    buf = _C_TMP_CACHE.get(key)
    if buf is None:
        dev_streams = sum(1 for d, _ in _C_TMP_CACHE if d == dev_idx)
        if dev_streams >= _MAX_CACHED_STREAMS_PER_DEVICE:
            return torch.empty(size, dtype=torch.float32, device=device)
        buf = torch.empty(size, dtype=torch.float32, device=device)
        _C_TMP_CACHE[key] = buf
    elif buf.numel() < size:
        buf = torch.empty(size, dtype=torch.float32, device=device)
        _C_TMP_CACHE[key] = buf
    return buf[:size]


def _clear_scratch_cache() -> None:
    _EMPTY_CACHE.clear()
    _C_TMP_CACHE.clear()


@debug_kernel_api
def moe_wna16_marlin_gemm(
    a: torch.Tensor,
    c_or_none: Optional[torch.Tensor],
    b_q_weight: torch.Tensor,
    b_bias_or_none: Optional[torch.Tensor],
    b_scales: torch.Tensor,
    global_scale_or_none: Optional[torch.Tensor],
    b_zeros_or_none: Optional[torch.Tensor],
    g_idx_or_none: Optional[torch.Tensor],
    perm_or_none: Optional[torch.Tensor],
    workspace: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor,
    moe_block_size: int,
    top_k: int,
    mul_topk_weights: bool,
    is_ep: bool,
    b_q_type: ScalarType,
    size_m: int,
    size_n: int,
    size_k: int,
    is_k_full: bool = True,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = False,
    is_zp_float: bool = False,
    expert_ids_are_sorted: bool = False,
    zero_inactive_output: bool = False,
    has_inactive_prefix_count: bool = False,
) -> torch.Tensor:
    """Project routes, preserving inactive rows in a caller-provided output.

    Inactive rows are zero when this function allocates the output. With
    ``zero_inactive_output=True``, the GEMM also zeros caller-owned rows present
    in inactive routing blocks; omitted routes remain untouched.
    ``expert_ids_are_sorted`` certifies ascending block expert IDs within the
    padded token count, with any -1 blocks first. Unused tail entries are ignored.
    Leave it false after remapping that can produce scattered inactive blocks.
    The sorted specialization is only used without expert parallelism.
    ``has_inactive_prefix_count`` additionally certifies that a supporting
    producer wrote an aligned int32 pair ``[padded_tokens, inactive_blocks]``
    for these tables and this block size. It is ignored outside sorted non-EP.
    """
    device = a.device

    # Allocate output if not provided
    if c_or_none is not None:
        c = c_or_none
    else:
        c = torch.zeros((size_m * top_k, size_n), dtype=a.dtype, device=device)

    # Early return for zero-size M
    if size_m == 0:
        return c

    if mul_topk_weights:
        # The kernel reads the top-k weights as a flat float32 array, while a
        # router may return them in the activation dtype.
        topk_weights = topk_weights.to(torch.float32).contiguous()

    # Determine activation ordering
    has_act_order = (
        g_idx_or_none is not None
        and perm_or_none is not None
        and g_idx_or_none.numel() > 0
        and perm_or_none.numel() > 0
        and g_idx_or_none.size(-1) > 0
        and perm_or_none.size(-1) > 0
    )

    # Determine has_zp
    has_zp = b_zeros_or_none is not None and b_zeros_or_none.numel() > 0

    # Determine has_bias
    has_bias = b_bias_or_none is not None

    # Derive num_groups and group_size from b_scales
    num_groups = b_scales.size(1)
    if has_act_order:
        if is_k_full:
            group_size = size_k // num_groups
        else:
            group_size = 0
    else:
        if num_groups > 1:
            group_size = size_k // num_groups
        else:
            group_size = -1

    if group_size == 32:
        from sgl_kernel.scalar_type import scalar_types

        # FP8 group-32 takes E8M0 scales (MXFP8) or activation-dtype scales with
        # the FP8 exponent bias folded in (fp8_fused_exponent_bias_into_scales).
        if b_q_type == scalar_types.float8_e4m3fn and b_scales.dtype not in (
            torch.float8_e8m0fnu,
            a.dtype,
        ):
            raise ValueError(
                "FP8 Marlin group-32 scales must have dtype float8_e8m0fnu or "
                f"the activation dtype {a.dtype}, got {b_scales.dtype}"
            )

    # Allocate a_tmp for act_order column permutation
    if has_act_order:
        a_tmp = torch.empty((size_m * top_k, size_k), dtype=a.dtype, device=device)
    else:
        a_tmp = _get_empty(device, a.dtype)

    # Allocate c_tmp for fp32 reduce
    if use_fp32_reduce and not use_atomic_add:
        sms = current_arch().num_sms
        # max num of threadblocks is sms * 4
        max_c_tmp_size = min(
            size_n * sorted_token_ids.size(0),
            sms * 4 * moe_block_size * _MAX_THREAD_N,
        )
        if moe_block_size == 8:
            max_c_tmp_size *= 2
        c_tmp = _get_c_tmp(device, max_c_tmp_size)
    else:
        c_tmp = _get_empty(device, torch.float32)

    # Convert Optional tensors to empty tensors
    g_idx_t = _or_empty(g_idx_or_none, device, torch.int32)
    perm_t = _or_empty(perm_or_none, device, torch.int32)
    b_zeros_t = _or_empty(b_zeros_or_none, device, a.dtype)
    b_bias_t = _or_empty(b_bias_or_none, device, a.dtype)
    global_scale_t = _or_empty(global_scale_or_none, device, a.dtype)

    module = _jit_moe_wna16_marlin_module(
        a.dtype,
        b_q_type.id,
        is_ep,
        has_bias,
        expert_ids_are_sorted and not is_ep,
        zero_inactive_output,
        has_inactive_prefix_count and expert_ids_are_sorted and not is_ep,
    )
    module.moe_wna16_marlin_gemm(
        a,
        c,
        b_q_weight,
        b_bias_t,
        b_scales,
        global_scale_t,
        b_zeros_t,
        g_idx_t,
        perm_t,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        a_tmp,
        c_tmp,
        moe_block_size,
        top_k,
        mul_topk_weights,
        is_ep,
        b_q_type.id,
        size_m,
        size_n,
        size_k,
        has_act_order,
        has_bias,
        is_k_full,
        has_zp,
        num_groups,
        group_size,
        use_atomic_add,
        use_fp32_reduce,
        is_zp_float,
    )

    return c
