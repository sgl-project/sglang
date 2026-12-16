from __future__ import annotations

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

_SUPPORTED_GQA = (1, 2, 4, 8)
_DEFAULT_MAX_SPLITS = 32
_WORK_ITEM_BYTES = 32


def _align256(size: int) -> int:
    return (size + 255) & ~255


def _required_worklist_bytes(bs: int, num_kv_heads: int, max_splits: int) -> int:
    off = _align256(64)
    off = _align256(off + bs * num_kv_heads * max_splits * _WORK_ITEM_BYTES)
    off = _align256(off + bs * num_kv_heads * 4)
    return off


def _is_sm100_arch() -> bool:
    if torch.version.hip is not None:
        return False
    arch = current_arch()
    return arch.cuda is not None and (arch.cuda.is_sm(10, 0) or arch.cuda.is_sm(10, 3))


@cache_once
def _load_sm100_tma_gqa_q1_mod(gqa: int, use_pdl: bool):
    stages = 3 if gqa <= 4 else 2
    blocks_per_sm = 2
    args = make_cpp_args(gqa, stages, blocks_per_sm, use_pdl)
    cls = f"sglang::sm100_tma_gqa_q1::Sm100TmaGqaQ1<{args}>"
    return load_jit(
        "sm100_tma_gqa_q1",
        *args,
        cuda_files=["attention/sm100_tma_gqa_q1.cuh"],
        cuda_wrappers=[
            ("worklist_bytes", f"{cls}::worklist_bytes"),
            ("build_worklist", f"{cls}::build_worklist"),
            ("run", f"{cls}::run"),
        ],
    )


def can_use_sm100_tma_gqa_q1(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    page_size: int,
    dtype: torch.dtype,
    kv_dtype: torch.dtype,
    batch_size: int,
) -> bool:
    """Return whether SM100 TMA tensor-core q=1 paged GQA decode supports the shape."""
    if not _is_sm100_arch():
        return False
    if head_dim != 128 or v_head_dim != 128:
        return False
    if dtype != torch.bfloat16 or kv_dtype != torch.bfloat16:
        return False
    if page_size <= 0 or (page_size & (page_size - 1)) != 0 or page_size < 64:
        return False
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return False
    if (num_q_heads // num_kv_heads) not in _SUPPORTED_GQA:
        return False
    return 0 < batch_size <= 1024


def sm100_tma_gqa_q1_tensors_valid(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Return whether tensor layouts satisfy TMA and vectorized access alignment."""
    if (
        q.ndim != 3
        or out.ndim != 3
        or k_cache.ndim != 4
        or v_cache.ndim != 4
        or page_table.ndim != 2
        or page_table.dtype != torch.int32
        or page_table.stride(1) != 1
    ):
        return False
    page_size = int(k_cache.shape[1])
    if (
        q.stride(2) != 1
        or q.stride(0) % 8 != 0
        or q.stride(1) % 8 != 0
        or q.data_ptr() % 16 != 0
        or out.stride(2) != 1
        or out.stride(0) % 8 != 0
        or out.stride(1) % 8 != 0
        or out.data_ptr() % 16 != 0
    ):
        return False
    return (
        k_cache.stride(3) == 1
        and v_cache.stride(3) == 1
        and k_cache.stride(0) == page_size * k_cache.stride(1)
        and v_cache.stride(0) == page_size * v_cache.stride(1)
        and k_cache.stride(1) % 8 == 0
        and k_cache.stride(2) % 8 == 0
        and v_cache.stride(1) % 8 == 0
        and v_cache.stride(2) % 8 == 0
        and k_cache.data_ptr() % 16 == 0
        and v_cache.data_ptr() % 16 == 0
    )


def sm100_tma_gqa_q1_worklist_bytes(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    max_batch_size: int,
    max_splits: int = _DEFAULT_MAX_SPLITS,
) -> int:
    """Return the persistent worklist byte size required for q=1 TMA GQA decode."""
    if not 0 < max_batch_size <= 1024:
        raise ValueError(f"max_batch_size must be in [1, 1024], got {max_batch_size}")
    if max_splits < 1:
        raise ValueError(f"max_splits must be >= 1, got {max_splits}")
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"Invalid head counts: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
        )
    gqa = num_q_heads // num_kv_heads
    if gqa not in _SUPPORTED_GQA:
        raise ValueError(
            f"Unsupported GQA ratio {gqa}, expected one of {_SUPPORTED_GQA}"
        )
    mod = _load_sm100_tma_gqa_q1_mod(gqa, bool(current_arch().supports_pdl))
    return int(mod.worklist_bytes(max_batch_size, num_kv_heads, max_splits))


def prewarm_sm100_tma_gqa_q1(
    *,
    num_q_heads: int,
    num_kv_heads: int,
) -> None:
    """Compile the SM100 TMA GQA q=1 module ahead of CUDA graph capture."""
    if not _is_sm100_arch():
        return
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return
    gqa = num_q_heads // num_kv_heads
    if gqa not in _SUPPORTED_GQA:
        return
    _load_sm100_tma_gqa_q1_mod(gqa, bool(current_arch().supports_pdl))


def _validate_aligned_u8_buf(
    buf: torch.Tensor,
    name: str,
    device: torch.device,
    needed_bytes: int,
) -> None:
    if not buf.is_cuda or buf.device != device:
        raise ValueError(f"{name} must be on the same CUDA device")
    if buf.ndim != 1 or buf.dtype != torch.uint8 or not buf.is_contiguous():
        raise ValueError(
            f"{name} must be a contiguous 1D uint8 tensor, got shape={tuple(buf.shape)} dtype={buf.dtype} stride={buf.stride()}"
        )
    if buf.storage_offset() % 16 != 0 or (
        not isinstance(buf, torch._subclasses.fake_tensor.FakeTensor)
        and buf.data_ptr() % 16 != 0
    ):
        raise ValueError(f"{name} must be 16-byte aligned")
    if buf.numel() < needed_bytes:
        raise ValueError(
            f"{name} too small: need at least {needed_bytes} bytes, got {buf.numel()}"
        )


def _validate_worklist_buf(
    worklist_buf: torch.Tensor,
    device: torch.device,
    needed_bytes: int,
) -> None:
    _validate_aligned_u8_buf(worklist_buf, "worklist_buf", device, needed_bytes)


def build_sm100_tma_gqa_q1_worklist(
    *,
    seq_lens: torch.Tensor,
    worklist_buf: torch.Tensor,
    scratch_bytes: int,
    num_q_heads: int,
    num_kv_heads: int,
    max_splits: int = _DEFAULT_MAX_SPLITS,
) -> None:
    """Build the LPT-sorted split-KV worklist once per decode step."""
    if (
        seq_lens.ndim != 1
        or seq_lens.dtype != torch.int32
        or not seq_lens.is_contiguous()
    ):
        raise ValueError(
            f"seq_lens must be a contiguous 1D int32 tensor, got shape={tuple(seq_lens.shape)} dtype={seq_lens.dtype} stride={seq_lens.stride()}"
        )
    if not seq_lens.is_cuda:
        raise ValueError("seq_lens must be a CUDA tensor")
    bs = int(seq_lens.shape[0])
    if not 0 < bs <= 1024:
        raise ValueError(f"seq_lens batch size must be in [1, 1024], got {bs}")
    if max_splits < 1:
        raise ValueError(f"max_splits must be >= 1, got {max_splits}")
    if scratch_bytes < 0:
        raise ValueError(f"scratch_bytes must be >= 0, got {scratch_bytes}")
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"Invalid head counts: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
        )
    gqa = num_q_heads // num_kv_heads
    if gqa not in _SUPPORTED_GQA:
        raise ValueError(
            f"Unsupported GQA ratio {gqa}, expected one of {_SUPPORTED_GQA}"
        )
    needed_bytes = _required_worklist_bytes(bs, num_kv_heads, max_splits)
    _validate_worklist_buf(worklist_buf, seq_lens.device, needed_bytes)
    mod = _load_sm100_tma_gqa_q1_mod(gqa, bool(current_arch().supports_pdl))
    mod.build_worklist(
        seq_lens, worklist_buf, num_kv_heads, max_splits, int(scratch_bytes)
    )


def sm100_tma_gqa_q1_forward(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    worklist_buf: torch.Tensor,
    scratch_buf: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    max_splits: int = _DEFAULT_MAX_SPLITS,
) -> torch.Tensor:
    """Run SM100 TMA tensor-core q=1 paged GQA decode."""
    if max_splits < 1:
        raise ValueError(f"max_splits must be >= 1, got {max_splits}")
    bs = int(q.shape[0])
    num_q_heads = int(q.shape[1])
    num_kv_heads = int(k_cache.shape[2])
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"Invalid head counts: num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
        )
    gqa = num_q_heads // num_kv_heads
    if gqa not in _SUPPORTED_GQA:
        raise ValueError(
            f"Unsupported GQA ratio {gqa}, expected one of {_SUPPORTED_GQA}"
        )
    _validate_worklist_buf(
        worklist_buf, q.device, _required_worklist_bytes(bs, num_kv_heads, max_splits)
    )
    _validate_aligned_u8_buf(scratch_buf, "scratch_buf", q.device, 0)
    mod = _load_sm100_tma_gqa_q1_mod(gqa, bool(current_arch().supports_pdl))
    mod.run(
        q,
        k_cache,
        v_cache,
        page_table,
        worklist_buf,
        scratch_buf,
        out,
        max_splits,
        float(softmax_scale),
    )
    return out
