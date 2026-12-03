# Copyright 2025 XunhaoLai. All rights reserved.

import functools
from collections import deque
from typing import Any, Callable, List, Optional, Tuple

import torch
import triton
import triton.language as tl

_tma_keep_alive_buf = deque(maxlen=200)

# The paged main K/V cache may be fp8 (unit-scaled) under --kv-cache-dtype
# fp8_*; with a bf16/fp16 Q the kernel widens K/V to the Q dtype on load
# (IS_FP8 branch — the bf16->fp8 cache write is unit-scaled, so the widening
# cast is the exact inverse dequant). Under fp8 attn-GEMM mode Q itself is
# fp8_e4m3: the IS_FP8 casts become no-ops and tl.dot runs fp8x8 on tensor
# cores (P is quantized to the V dtype for the PV MMA, same contract as the
# fmha_sm100 fp8 kernel). Accepted on both HIP and CUDA. MSA (fmha_sm100)
# accepts fp8 only in the uniform-e4m3 fp8 attn-GEMM mode (backend gate).
SPARSE_KV_FP8_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e4m3fnuz,
)


def check_sparse_kv_fp8(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: Optional[torch.Tensor],
    *,
    label: str,
) -> bool:
    """Validate the sparse-attention Q/KV dtype contract.

    Returns True iff the K cache is fp8 (drives the kernels' IS_FP8 constexpr).
    Two fp8 modes are allowed:
      * widening (Q bf16/fp16, K/V any fp8): K/V widened to Q dtype on load;
      * all-fp8 GEMM (fp8 attn-GEMM mode): Q/K/V all fp8_e4m3fn. e5m2 Q is
        rejected — fmha_sm100's variant lookup silently mis-dispatches e5m2
        to the e4m3 kernel, so uniform e4m3 is enforced on the sglang side.
    """
    is_fp8 = k_cache.dtype in SPARSE_KV_FP8_DTYPES
    if q.dtype == torch.float8_e4m3fn:
        assert k_cache.dtype == torch.float8_e4m3fn, (
            f"sparse {label} with fp8 Q requires an fp8_e4m3fn K cache, "
            f"got {k_cache.dtype}"
        )
    else:
        assert q.dtype in (
            torch.bfloat16,
            torch.float16,
        ), f"sparse {label} expects Q dtype bf16/fp16/fp8_e4m3fn, got {q.dtype}"
        assert k_cache.dtype == q.dtype or is_fp8, (
            f"sparse {label} expects K cache dtype == Q dtype ({q.dtype}) "
            f"or fp8, got {k_cache.dtype}"
        )
    if v_cache is not None:
        assert v_cache.dtype == k_cache.dtype
    return is_fp8


def sparse_out_dtype(q: torch.Tensor) -> torch.dtype:
    """Attention output dtype: bf16 for fp8 Q (fp8 accumulates to bf16 out,
    matching fmha_sm100's fp8 variant), else the Q dtype."""
    return torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype


def unit_scale(scale: Optional[float]) -> float:
    """Normalize an optional per-tensor dequant scale: None means unit scale.

    All sparse-op entry points take ``Optional[float] = None`` scales (matching
    ``k_scale_float`` / ``v_scale_float`` on RadixAttention, which are None
    unless a checkpoint provides them) and normalize here at the kernel-launch
    boundary, where a concrete float is needed.
    """
    return 1.0 if scale is None else scale


# The decode kernels size their split-K grids (and the gfx950 score tile) from the
# batch size, so a request's reduction order depends on how many requests share its
# batch. --enable-deterministic-inference sizes them for this batch size instead,
# whatever the real one.
DETERMINISTIC_GRID_BATCH_SIZE = 16

_deterministic_inference = None


def _is_deterministic_inference() -> bool:
    global _deterministic_inference
    if _deterministic_inference is None:
        from sglang.srt.runtime_context import get_exec

        try:
            exec_cfg = get_exec()
        except ValueError:
            return False  # not published yet, ask again on the next call
        _deterministic_inference = bool(
            exec_cfg.deterministic.enable_deterministic_inference
        )
    return _deterministic_inference


def topk_tie_by_id() -> bool:
    """Whether the Triton top-k breaks score ties by block id (deterministic inference)."""
    return _is_deterministic_inference()


def grid_batch_size(batch_size: int) -> int:
    """The batch size the decode kernels size their grids and tiles for."""
    if _is_deterministic_inference():
        return DETERMINISTIC_GRID_BATCH_SIZE
    return batch_size


def batch_invariant_prefill() -> bool:
    """Whether the sparse prefill must not depend on its batch (deterministic inference).

    Its split count and the gfx950 pair kernel both follow the forward's token count.
    """
    return _is_deterministic_inference()


try:
    make_tensor_descriptor = tl.make_tensor_descriptor
except Exception:
    make_tensor_descriptor = tl._experimental_make_tensor_descriptor


def robust_allocator(size: int, alignment: int, stream: int = None):
    """Allocator for Triton TMA descriptors.

    We keep reference in deque to prevent GC from collecting the buffer.
    """
    tensor = torch.empty(size, device="cuda", dtype=torch.uint8)
    _tma_keep_alive_buf.append(tensor)
    return tensor


def tensor_cache(maxsize: int = 8):
    """
    Cache function results using identity comparison.
    Zero-overhead cache hit: no hash, no DtoH, just pointer comparison.

    Args:
        maxsize: Maximum number of cached entries. Supports multi-GPU scenarios
                 where different devices have different tensor arguments.
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        # LRU-style cache: list of (args, kwargs, result) tuples
        # Most recently used at the end
        _cache: list = []

        def _args_match(args: tuple, cached_args: tuple) -> bool:
            if len(args) != len(cached_args):
                return False
            for i in range(len(args)):
                if args[i] is not cached_args[i]:
                    return False
            return True

        def _kwargs_match(kwargs: dict, cached_kwargs: dict) -> bool:
            if not kwargs and not cached_kwargs:
                return True
            if kwargs.keys() != cached_kwargs.keys():
                return False
            for k, v in kwargs.items():
                if v is not cached_kwargs[k]:
                    return False
            return True

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Search cache (most recent first for better hit rate)
            for i in range(len(_cache) - 1, -1, -1):
                cached_args, cached_kwargs, cached_result = _cache[i]
                if _args_match(args, cached_args) and _kwargs_match(
                    kwargs, cached_kwargs
                ):
                    # Move to end (most recently used)
                    if i != len(_cache) - 1:
                        _cache.append(_cache.pop(i))
                    return cached_result

            # Cache miss
            result = fn(*args, **kwargs)

            # Add to cache
            if len(_cache) >= maxsize:
                _cache.pop(0)  # Remove oldest
            _cache.append((args, kwargs, result))
            return result

        # Expose cache for manual clearing if needed
        wrapper.cache_clear = lambda: _cache.clear()
        wrapper.cache_info = lambda: {"size": len(_cache), "maxsize": maxsize}

        return wrapper

    return decorator


@tensor_cache(maxsize=8)
def get_cu_seqblocks(
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    block_size_q: int,
    block_size_k: int,
    seqlens_cpu: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, int, int, torch.Tensor, int, int]:
    """Compute cumulative sequence block indices for blocked sparse attention.

    Converts token-level cumulative sequence lengths to block-level indices,
    which are needed for block-sparse attention kernels.

    Note:
        Results are cached (maxsize=8) based on input arguments. Repeated calls
        with the same cu_seqlens, max_seqlen, and block sizes will return cached
        results without recomputation.

    Args:
        cu_seqlens: Cumulative sequence lengths. Shape: [batch_size + 1], dtype: int32.
        max_seqlen: Maximum sequence length in the batch.
        block_size_q: Query block size.
        block_size_k: Key-value block size.
        seqlens_cpu: Optional host copy of ``torch.diff(cu_seqlens)``; when given,
            ``all_seqblock_q/k`` are summed on the host to avoid a per-layer sync.

    Returns:
        A tuple of 6 values:
            - cu_seqblocks_q: Cumulative query block indices. Shape: [batch_size + 1]
            - max_seqblock_q: Maximum number of query blocks per sequence.
            - all_seqblock_q: Total number of query blocks across all sequences.
            - cu_seqblocks_k: Cumulative key block indices. Shape: [batch_size + 1]
            - max_seqblock_k: Maximum number of key blocks per sequence.
            - all_seqblock_k: Total number of key blocks across all sequences.
    """
    cu_seqblocks_q = torch.zeros_like(cu_seqlens)
    cu_seqblocks_k = torch.zeros_like(cu_seqlens)
    seq_lens = torch.diff(cu_seqlens)
    seqblocks_q = (seq_lens + block_size_q - 1) // block_size_q
    seqblocks_k = (seq_lens + block_size_k - 1) // block_size_k
    max_seqblock_q = (max_seqlen + block_size_q - 1) // block_size_q
    max_seqblock_k = (max_seqlen + block_size_k - 1) // block_size_k
    cu_seqblocks_q[1:] = seqblocks_q
    cu_seqblocks_k[1:] = seqblocks_k
    cu_seqblocks_q.cumsum_(0)
    cu_seqblocks_k.cumsum_(0)
    if seqlens_cpu is not None:
        # Bit-identical to seqblocks.sum().item() but no device->host sync.
        all_seqblock_q = sum(
            (s + block_size_q - 1) // block_size_q for s in seqlens_cpu
        )
        all_seqblock_k = sum(
            (s + block_size_k - 1) // block_size_k for s in seqlens_cpu
        )
    else:
        all_seqblock_q = seqblocks_q.sum().item()
        all_seqblock_k = seqblocks_k.sum().item()
    return (
        cu_seqblocks_q,
        max_seqblock_q,
        all_seqblock_q,
        cu_seqblocks_k,
        max_seqblock_k,
        all_seqblock_k,
    )


# Bitonic-sort compare-and-swap primitives shared by the decode and prefill
# topk-index kernels. Identical copies previously lived in both
# decode/flash_with_topk_idx.py and prefill/flash_with_topk_idx.py.
@triton.jit
def _compare_and_swap(
    x,
    ids,
    flip,
    i: tl.constexpr,
    n_dims: tl.constexpr,
    TIE_BY_ID: tl.constexpr = False,
):
    n_outer: tl.constexpr = x.numel >> n_dims
    shape: tl.constexpr = [n_outer * 2**i, 2, 2 ** (n_dims - i - 1)]
    y = tl.reshape(x, shape)
    # slice left/right with 'stride' 2**(n_dims - i - 1)
    mask = tl.arange(0, 2)[None, :, None]
    left = tl.broadcast_to(tl.sum(y * (1 - mask), 1)[:, None, :], shape).to(y.dtype)
    right = tl.broadcast_to(tl.sum(y * mask, 1)[:, None, :], shape).to(y.dtype)
    left = tl.reshape(left, x.shape)
    right = tl.reshape(right, x.shape)
    # idx
    y_idx = tl.reshape(ids, shape)
    left_idx = tl.broadcast_to(tl.sum(y_idx * (1 - mask), 1)[:, None, :], shape)
    right_idx = tl.broadcast_to(tl.sum(y_idx * mask, 1)[:, None, :], shape)
    left_idx = tl.reshape(left_idx, x.shape).to(y_idx.dtype)
    right_idx = tl.reshape(right_idx, x.shape).to(y_idx.dtype)
    # actual compare-and-swap
    idtype = tl.core.get_int_dtype(bitwidth=x.dtype.primitive_bitwidth, signed=True)
    ileft = left.to(idtype, bitcast=True)
    iright = right.to(idtype, bitcast=True)
    ix = x.to(idtype, bitcast=True)

    if TIE_BY_ID:
        # Score ties go to the lower id (the radix top-k's order), so the selected set
        # does not depend on how a row is chunked. Ids are 1-indexed; 0 loses every tie.
        left_key = tl.where(left_idx == 0, 0x7FFFFFFF, left_idx)
        right_key = tl.where(right_idx == 0, 0x7FFFFFFF, right_idx)
        greater = (left > right) | ((left == right) & (left_key < right_key))
    else:
        greater = left > right
    cond = greater != flip
    ret = ix ^ tl.where(cond, ileft ^ iright, tl.zeros_like(ix))
    new_ids = ids ^ tl.where(cond, left_idx ^ right_idx, tl.zeros_like(ids))
    return ret.to(x.dtype, bitcast=True), new_ids


@triton.jit
def _bitonic_merge(
    x,
    ids,
    stage: tl.constexpr,
    order: tl.constexpr,
    n_dims: tl.constexpr,
    TIE_BY_ID: tl.constexpr = False,
):
    n_outer: tl.constexpr = x.numel >> n_dims
    tl.static_assert(stage <= n_dims)
    # flip denotes whether to re-arrange sub-sequences of elements in ascending or
    # descending order.
    # if flip = 00000000... then all elements will be re-arranged ascendingly at this stage
    # if flip = 00110011... then all the elements will be re-arranged alternatingly (with
    # a stride of 2) at this stage
    if order == 2:
        shape: tl.constexpr = [
            n_outer * 2 ** (n_dims - 1 - stage),
            2,
            2**stage,
        ]
        flip = tl.reshape(
            tl.broadcast_to(tl.arange(0, 2)[None, :, None], shape), x.shape
        )
    else:
        flip = order
    # perform `stage` rounds of `compare-and-swap`
    for i in tl.static_range(stage):
        x, ids = _compare_and_swap(
            x, ids, flip, i + (n_dims - stage), n_dims, TIE_BY_ID
        )
    return x, ids


@triton.jit
def _sort_ids_ascending(ids, valid_n, BLOCK_SIZE_T: tl.constexpr):
    """Sort a top-k id row ascending, invalids packed as -1 at the tail.

    ``ids``: int32 [BLOCK_SIZE_T] block ids (0-indexed, -1 = invalid); entries at
    positions >= ``valid_n`` are also treated as invalid. Valid ids must be
    distinct and < 2**30 (block ids always are). The MSA fmha_sm100 consumer
    requires kv_block_indexes strictly ascending with -1 tail padding — its
    sorted-order early-exit otherwise mis-masks the partial last block.

    O(T^2) rank sort (T = BLOCK_SIZE_T <= 64): invalid entries get unique keys
    above every valid id so ranks form a permutation.
    """
    off = tl.arange(0, BLOCK_SIZE_T)
    invalid = (off >= valid_n) | (ids < 0)
    key = tl.where(invalid, 0x40000000 + off, ids)
    rank = tl.sum(tl.where(key[None, :] < key[:, None], 1, 0), axis=1)
    sorted_key = tl.sum(
        tl.where(rank[None, :] == off[:, None], key[None, :], 0), axis=1
    )
    return tl.where(sorted_key >= 0x40000000, -1, sorted_key)
