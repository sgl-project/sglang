# SPDX-License-Identifier: Apache-2.0
"""FlashTopK prefill indexer top-k for DSA (`Indexer`) and KPool DSA (`IndexerKPool`).

Wraps the external ``flashtopk`` package (https://github.com/Tencent-Hunyuan/FlashTopK,
Apache-2.0, pinned at commit ``a5c9a277262876f236a3c133dc1f738835c2fa62`` until a PyPI
wheel is published) for SM90 (Hopper) and SM100 (Blackwell) GPUs:

- ``configure_flashtopk_prefill``: validates structural compatibility and resolves static
  per-arch routing thresholds once at indexer ``__init__``.
- ``flashtopk_fp8_indexer_topk``: drop-in prefill top-k for ``Indexer`` (32 heads x 128),
  matching the output contract of ``litetopk_prefill.fp8_indexer_topk`` (``j - ks[r] +
  out_offsets[r]``, ``-1`` padded).
- ``flashtopk_kpool_indexer_topk``: prefill pooled-key top-k for ``IndexerKPool`` (32 heads x
  128), delegating pool-to-token expansion and tail appending to
  ``kpool_fp8_index.expand_pooled_groups_to_topk``.

Each call instantiates a transient ``flashtopk.Selector`` (compiled CuTe DSL and Triton
kernels are cached inside ``flashtopk``), so all workspace buffers come from PyTorch's
caching allocator and are freed on return without shrinking the static KV cache pool.
"""

from __future__ import annotations

import functools
import importlib.util
import math
import sys
from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    expand_pooled_groups_to_topk,
)

# Pinned upstream FlashTopK revision until PyPI wheels are published.
FLASHTOPK_GIT_COMMIT = "a5c9a277262876f236a3c133dc1f738835c2fa62"
FLASHTOPK_INSTALL_SPEC = (
    "flashtopk @ "
    f"git+https://github.com/Tencent-Hunyuan/FlashTopK.git@{FLASHTOPK_GIT_COMMIT}"
)

# FlashTopK operand contract: [rows, 32, 128] FP8 queries and [keys, 128] FP8 keys.
FLASHTOPK_HEADS = 32
FLASHTOPK_HEAD_DIM = 128
FLASHTOPK_MAX_TOPK = 4096

# Upper bound on rows processed per internal slice; per-GPU _chunk_size() picks
# 2 full waves of 16-row pruning tiles (4 waves of 8-row scan/refine tiles),
# keeping peak transient workspace below ~750 MiB even at 1M keys.
_MAX_SLICE_ROWS = 8192

# Tile width for the lightweight post-selection offset epilogue.
_EPILOGUE_BLOCK_C = 512


@dataclass(frozen=True)
class FlashTopKPrefillConfig:
    """Static FlashTopK prefill routing thresholds resolved once at indexer ``__init__``."""

    arch_major: int
    min_keys: int
    min_rows: int

    def should_use(self, *, max_seq_len: int, num_keys: int, num_rows: int) -> bool:
        return (
            num_keys >= self.min_keys
            and max_seq_len >= self.min_keys
            and num_rows >= self.min_rows
        )


@cache_once
def is_flashtopk_supported() -> bool:
    """True on NVIDIA Hopper (SM90) and Blackwell (SM100) CUDA GPUs."""
    if torch.version.cuda is None or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] in (9, 10)


def is_flashtopk_installed() -> bool:
    """True when the external ``flashtopk`` package is importable."""
    return importlib.util.find_spec("flashtopk") is not None


@functools.cache
def _import_flashtopk():
    """Import the external ``flashtopk`` package on first use; raises an actionable
    ImportError if ``flashtopk`` or its runtime dependencies are missing."""
    try:
        import flashtopk
        import flashtopk.plan
    except ImportError as exc:
        raise ImportError(
            "SGLANG_OPT_USE_PREFILL_FLASHTOPK=1 requires the external `flashtopk` "
            "package (along with nvidia-cutlass-dsl and apache-tvm-ffi). "
            "Install the pinned revision with:\n"
            f'  pip install --no-deps "{FLASHTOPK_INSTALL_SPEC}"'
        ) from exc
    return flashtopk


def _device_index(device: Optional[torch.device | str]) -> int:
    if device is None:
        return torch.cuda.current_device()
    dev = torch.device(device)
    if dev.index is None:
        return torch.cuda.current_device()
    return dev.index


@functools.cache
def _chunk_size(device_index: int) -> int:
    """Rows per slice on ``cuda:device_index``: two full waves of 16-row pruning tiles
    (four waves of 8-row scan/refine tiles), keeping 100% wave efficiency while bounding
    peak transient per-call workspace."""
    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    return min(_MAX_SLICE_ROWS, max(1024, 32 * sms))


def _make_selector(device_index: int, topk: int, dtype: torch.dtype):
    """Instantiate a transient ``flashtopk.Selector`` (no persistent GPU workspace)."""
    ftk = _import_flashtopk()
    return ftk.Selector(
        topk=topk,
        dtype=dtype,
        device=torch.device("cuda", device_index),
        chunk_size=_chunk_size(device_index),
        return_scores=False,
    )


def _resolve_thresholds(
    *, arch_major: int, dev_idx: int, topk: int
) -> FlashTopKPrefillConfig:
    """Resolve static key/row thresholds for ``arch_major`` once at init."""
    if arch_major >= 10:
        ftk_plan = _import_flashtopk().plan
        min_keys = ftk_plan.ADAPTIVE_MIN_KEYS
        min_rows = ftk_plan.ADAPTIVE_MIN_ROWS
        p, c, b = ftk_plan.prune_costs(dev_idx, False)
        if c >= 1.0 or b <= 0.0:
            min_keys = sys.maxsize
        elif p > 0.0:
            # adaptive_threshold(dev_idx, False, L) > 0 iff L > p * 128K / (1 - c).
            min_prune_keys = math.floor(p * 131072 / (1.0 - c)) + 1
            min_keys = max(min_keys, min_prune_keys)
        return FlashTopKPrefillConfig(
            arch_major=arch_major,
            min_keys=min_keys,
            min_rows=min_rows,
        )

    # SM90 (Hopper): neither SM100 DeepGEMM nor LiteTopK exists, so FlashTopK wins
    # from 32K keys (64K for topk > 1024) upward.
    _import_flashtopk()
    return FlashTopKPrefillConfig(
        arch_major=arch_major,
        min_keys=(1 << 16) if topk > 1024 else (1 << 15),
        min_rows=1,
    )


def configure_flashtopk_prefill(
    *,
    n_heads: int,
    head_dim: int,
    topk: int,
    require_topk_div4: bool = False,
    num_init_tokens: int = 0,
    num_local_tokens: int = 0,
    fuse_topk: bool = True,
    unsupported_reason: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> Optional[FlashTopKPrefillConfig]:
    """Validate and resolve static FlashTopK prefill settings once at indexer ``__init__``.

    Returns ``None`` when ``SGLANG_OPT_USE_PREFILL_FLASHTOPK`` is disabled.
    When explicitly enabled, raises :class:`ValueError` for configurations that
    structurally cannot run FlashTopK.
    """
    if not envs.SGLANG_OPT_USE_PREFILL_FLASHTOPK.get():
        return None

    if unsupported_reason is not None:
        raise ValueError(
            f"SGLANG_OPT_USE_PREFILL_FLASHTOPK=1 is not supported: {unsupported_reason}"
        )
    if not fuse_topk:
        raise ValueError(
            "SGLANG_OPT_USE_PREFILL_FLASHTOPK=1 requires SGLANG_DSA_FUSE_TOPK=1."
        )
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise ValueError(
            "SGLANG_OPT_USE_PREFILL_FLASHTOPK=1 requires a CUDA SM90 (Hopper) or "
            "SM100 (Blackwell) GPU."
        )
    dev_idx = _device_index(device)
    cap = torch.cuda.get_device_capability(dev_idx)
    arch_major = cap[0]
    if arch_major not in (9, 10):
        raise ValueError(
            "SGLANG_OPT_USE_PREFILL_FLASHTOPK=1 requires CUDA SM90 (Hopper) or "
            f"SM100 (Blackwell), got SM{cap[0]}{cap[1]}."
        )
    if n_heads != FLASHTOPK_HEADS or head_dim != FLASHTOPK_HEAD_DIM:
        raise ValueError(
            "SGLANG_OPT_USE_PREFILL_FLASHTOPK=1 requires "
            f"index_n_heads={FLASHTOPK_HEADS} and index_head_dim={FLASHTOPK_HEAD_DIM}, "
            f"got n_heads={n_heads}, head_dim={head_dim}."
        )
    if not (1 <= topk <= FLASHTOPK_MAX_TOPK):
        raise ValueError(
            "SGLANG_OPT_USE_PREFILL_FLASHTOPK=1 requires effective topk in "
            f"[1, {FLASHTOPK_MAX_TOPK}], got {topk}."
        )
    if require_topk_div4 and topk % 4 != 0:
        raise ValueError(
            "SGLANG_OPT_USE_PREFILL_FLASHTOPK=1 requires index_topk divisible by 4, "
            f"got {topk}."
        )
    if num_init_tokens != 0 or num_local_tokens != 0:
        raise ValueError(
            "SGLANG_OPT_USE_PREFILL_FLASHTOPK=1 does not support forced init/local "
            f"tokens (got num_init_tokens={num_init_tokens}, "
            f"num_local_tokens={num_local_tokens})."
        )

    return _resolve_thresholds(arch_major=arch_major, dev_idx=dev_idx, topk=topk)


# Converts absolute key indices from Selector.run into per-row offset indices;
# removable once upstream Selector.run accepts per-row out_offsets directly.
@triton.jit
def _apply_index_offset_kernel(
    indices_ptr,
    ks_ptr,
    offsets_ptr,
    indices_stride_0,
    n_cols,
    HAS_OFFSETS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < n_cols

    ptr = indices_ptr + row.to(tl.int64) * indices_stride_0 + cols
    val = tl.load(ptr, mask=mask, other=-1)
    ks = tl.load(ks_ptr + row).to(tl.int32)
    delta = -ks
    if HAS_OFFSETS:
        delta = tl.load(offsets_ptr + row).to(tl.int32) - ks
    out_val = tl.where(val >= 0, val + delta, -1)
    tl.store(ptr, out_val, mask=mask)


def _apply_index_offset_inplace(
    indices: torch.Tensor,
    ks: torch.Tensor,
    out_offsets: Optional[torch.Tensor],
) -> None:
    """Convert absolute FlashTopK key indices ``j`` in place to
    ``j - ks[r] + (out_offsets[r] if given else 0)``, preserving ``-1``."""
    rows, n_cols = indices.shape
    if rows == 0 or n_cols == 0:
        return
    ks_i32 = ks.to(torch.int32).contiguous()
    if out_offsets is not None:
        if out_offsets.ndim == 2:
            out_offsets = out_offsets.squeeze(1)
        offsets_i32 = out_offsets.to(torch.int32).contiguous()
        has_offsets = True
    else:
        offsets_i32 = ks_i32
        has_offsets = False

    grid = (rows, triton.cdiv(n_cols, _EPILOGUE_BLOCK_C))
    _apply_index_offset_kernel[grid](
        indices,
        ks_i32,
        offsets_i32,
        indices.stride(0),
        n_cols,
        HAS_OFFSETS=has_offsets,
        BLOCK_C=_EPILOGUE_BLOCK_C,
    )


def flashtopk_fp8_indexer_topk(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    *,
    out_offsets: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact FP8 prefill indexer top-k using FlashTopK (deterministic selected set).

    Matches :func:`sglang.kernels.ops.attention.dsa.litetopk_prefill.fp8_indexer_topk`:
    ``out[r]`` holds ``j - ks[r] + out_offsets[r]`` (or ``j - ks[r]`` when
    ``out_offsets is None``) for the ``topk`` highest-scoring keys ``j`` in
    ``[ks[r], ke[r])`` (unordered), ``-1`` padded past ``min(topk, ke[r] - ks[r])``.
    """
    rows = q_fp8.shape[0]
    if out is None:
        out = torch.empty((rows, topk), dtype=torch.int32, device=q_fp8.device)
    if rows == 0:
        return out
    if kv_fp8.shape[0] == 0:
        out.fill_(-1)
        return out

    # Upstream indexer producers decide weights/scale dtypes; Selector.run requires FP32.
    if weights.dtype != torch.float32:
        weights = weights.float()
    if kv_scale.dtype != torch.float32:
        kv_scale = kv_scale.float()

    dev_idx = _device_index(q_fp8.device)
    selector = _make_selector(dev_idx, topk, q_fp8.dtype)
    out_buf = out if out.is_contiguous() else torch.empty_like(out)
    selector.run(
        q_fp8,
        kv_fp8,
        weights,
        ks,
        ke,
        kv_scale,
        out=out_buf,
    )
    del selector
    _apply_index_offset_inplace(out_buf, ks, out_offsets)
    if out_buf is not out:
        out.copy_(out_buf)
    return out


def flashtopk_kpool_indexer_topk(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    pool_lens: torch.Tensor,
    *,
    kpool: int,
    topk: int,
    seq_lens: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    page_table_row_index: Optional[torch.Tensor] = None,
    topk_offsets: Optional[torch.Tensor] = None,
    out_rows: Optional[int] = None,
) -> torch.Tensor:
    """Exact FP8 KPool prefill top-k using FlashTopK (deterministic selected set).

    Matches :func:`sglang.srt.layers.attention.dsa.kpool_fp8_index.topk_from_pooled_history_logits`
    after scoring ``q_fp8`` against the pooled ``(kv_fp8, kv_scale)`` keys over ``[starts, ends)``.
    """
    assert topk % kpool == 0
    group_topk = topk // kpool
    rows = pool_lens.shape[0]
    if rows == 0 or kv_fp8.shape[0] == 0:
        group_ids = torch.full(
            (rows, group_topk), -1, dtype=torch.int32, device=q_fp8.device
        )
    else:
        # Upstream indexer producers decide weights/scale dtypes; Selector.run requires FP32.
        if weights.dtype != torch.float32:
            weights = weights.float()
        if kv_scale.dtype != torch.float32:
            kv_scale = kv_scale.float()
        dev_idx = _device_index(q_fp8.device)
        selector = _make_selector(dev_idx, group_topk, q_fp8.dtype)
        group_ids = torch.empty(
            (rows, group_topk), dtype=torch.int32, device=q_fp8.device
        )
        selector.run(
            q_fp8[:rows],
            kv_fp8,
            weights[:rows],
            starts[:rows],
            ends[:rows],
            kv_scale,
            out=group_ids,
        )
        del selector

    return expand_pooled_groups_to_topk(
        group_ids=group_ids,
        pool_lens=pool_lens,
        kpool=kpool,
        topk=topk,
        starts=starts[:rows],
        seq_lens=seq_lens,
        page_table=page_table,
        page_table_row_index=page_table_row_index,
        topk_offsets=topk_offsets,
        out_rows=out_rows,
    )
