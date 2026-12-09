"""FlashInfer gvr2_topk + Triton page_map wrapper for paged DSA decode top-k.

Env gates (all default OFF):
  - SGLANG_DSA_FI_GVR2_TOPK=1    : Use FlashInfer gvr2_topk_host.run_varlen + Triton
                                   page_map in _topk_transform_v2_paged when
                                   MIN_ROWS <= num_rows <= MAX_ROWS.
  - SGLANG_DSA_FI_GVR2_MIN_ROWS  : Minimum row count threshold (default 48).
  - SGLANG_DSA_FI_GVR2_MAX_ROWS  : Maximum row count threshold (default 152, single-wave
                                   on 152-SM SM103 GPUs).
"""

from __future__ import annotations

import logging
from sglang.srt.environ import envs

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
_LOGGED = False
_DEVICE_WORKSPACES: dict[int, object] = {}
_FI_GVR2_RUN = None
_RUN_DEFERRED = None


def fi_gvr2_topk_enabled() -> bool:
    return envs.SGLANG_DSA_FI_GVR2_TOPK.get()


def fi_gvr2_min_rows() -> int:
    return envs.SGLANG_DSA_FI_GVR2_MIN_ROWS.get()


def fi_gvr2_max_rows() -> int:
    # SM103 has 152 SMs and gvr2_topk launches 1 CTA/row; cap to 1 CTA wave by default.
    return envs.SGLANG_DSA_FI_GVR2_MAX_ROWS.get()


def warm_fi_gvr2_workspace(device: torch.device | None = None) -> object | None:
    """Allocate a persistent per-device gvr2 workspace BEFORE CUDA graph capture.

    Passing an explicit per-device workspace avoids FlashInfer's per-stream slab lookup,
    which otherwise raises RuntimeError when SGLang captures graphs on a non-default stream.
    """
    if not fi_gvr2_topk_enabled():
        return None
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _DEVICE_WORKSPACES.get(dev_idx)
    if ws is not None:
        return ws
    if torch.cuda.is_current_stream_capturing():
        return None
    from flashinfer.topk_varlen.kernels import gvr2_topk_host

    dummy = torch.empty((1, 4), dtype=torch.float32, device=device)
    ws = gvr2_topk_host.default_workspace(dummy)
    _DEVICE_WORKSPACES[dev_idx] = ws
    return ws


@triton.jit
def _fi_gvr2_page_map_kernel(
    raw,
    table,
    lengths,
    output,
    K: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(raw + row * K + col, mask=col < K, other=-1)
    n = tl.load(lengths + row)
    valid = (col < K) & (n > 0) & (value >= 0) & (value < n)
    page_idx = tl.where(valid, value // PAGE, 0)
    page = tl.load(table + row * TABLE_STRIDE + page_idx, mask=valid, other=0)
    slot = tl.where(valid, page * PAGE + (value % PAGE), -1)
    tl.store(output + row * K + col, slot, mask=col < K)


def _page_map(
    raw: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    page: int = 64,
    block: int = 256,
) -> torch.Tensor:
    _fi_gvr2_page_map_kernel[(raw.shape[0], triton.cdiv(raw.shape[1], block))](
        raw,
        table,
        lengths,
        output,
        raw.shape[1],
        table.stride(0),
        page,
        block,
        num_warps=4,
    )
    return output


def try_fi_gvr2_topk_paged(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    topk: int,
    page_size: int,
) -> torch.Tensor | None:
    """Run FlashInfer gvr2_topk_host + page_map when eligible; return [num_rows, topk] or None."""
    global _LOGGED
    if not fi_gvr2_topk_enabled():
        return None
    num_rows = int(logits.shape[0])
    if (
        logits.device.type != "cuda"
        or topk != 2048
        or page_size <= 0
        or num_rows < fi_gvr2_min_rows()
        or num_rows > fi_gvr2_max_rows()
        or logits.dtype != torch.float32
        or logits.stride(1) != 1
        or page_table.stride(1) != 1
        or not lengths.is_contiguous()
    ):
        return None

    ws = warm_fi_gvr2_workspace(logits.device)
    if ws is None:
        return None

    # FlashInfer gvr2_topk_host expects row-contiguous [num_rows, stride0] view.
    # DeepGEMM emits padded-stride views (stride(0) >= shape[1], stride(1) == 1);
    # re-wrapping as a contiguous view of width stride(0) is zero-copy and safe because
    # gvr2 only reads columns < lengths[row] <= shape[1] <= stride(0)!
    row_stride = int(logits.stride(0))
    if row_stride > int(logits.shape[1]):
        storage_view = torch.as_strided(logits, (num_rows, row_stride), (row_stride, 1))
        max_seq_len = row_stride
    else:
        storage_view = logits
        max_seq_len = int(logits.shape[1])

    global _FI_GVR2_RUN, _RUN_DEFERRED
    if _FI_GVR2_RUN is None:
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import run_varlen as _fn

        _FI_GVR2_RUN = _fn
    if _RUN_DEFERRED is None:
        try:
            from sglang.kernels.ops.attention.dsa.gvr_decode_topk import (
                run_deferred as _rd,
            )

            _RUN_DEFERRED = _rd
        except Exception:
            _RUN_DEFERRED = lambda: None

    # If SGLANG_DSA_VERIFY_QPREP_SIDE_STREAM deferred a side-stream fork, trigger it now
    # so Q-prep overlaps with gvr2_topk!
    _RUN_DEFERRED()

    raw = logits.new_empty((num_rows, topk), dtype=torch.int32)
    out = logits.new_empty((num_rows, topk), dtype=torch.int32)
    _FI_GVR2_RUN(
        storage_view,
        None,
        lengths,
        raw,
        next_n=1,
        compress_ratio=1,
        max_seq_len=max_seq_len,
        top_k=topk,
        workspace=ws,
    )
    _page_map(raw, page_table, lengths, out, page=page_size, block=256)
    if not _LOGGED:
        logger.info(
            "FI_GVR2_TOPK_ENGAGED rows=%d cols=%d stride0=%d topk=%d page=%d",
            num_rows,
            logits.shape[1],
            row_stride,
            topk,
            page_size,
        )
        _LOGGED = True
    return out
