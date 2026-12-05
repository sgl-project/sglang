from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import torch

from sglang.kernels.ops.kvcache.pd_dcp_gather import copy_mla_rows_into_pack
from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
from sglang.srt.utils import device_stream_context

logger = logging.getLogger(__name__)


def dcp_pack_buffer_bytes(
    kv_item_lens: Sequence[int], page_size: int, max_tokens: int, dcp_size: int = 1
) -> int:
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if dcp_size <= 0:
        raise ValueError(f"dcp_size must be positive, got {dcp_size}")
    if any(item_len < page_size for item_len in kv_item_lens):
        raise ValueError(
            "PD DCP pack requires each kv_item_len to span at least one page, "
            f"got {list(kv_item_lens)} with page_size={page_size}"
        )
    if any(item_len % page_size != 0 for item_len in kv_item_lens):
        raise ValueError(
            "PD DCP pack requires page-aligned kv_item_lens, "
            f"got {list(kv_item_lens)} with page_size={page_size}"
        )
    token_item_lens = [item_len // page_size for item_len in kv_item_lens]
    rank_tokens = (max_tokens + dcp_size - 1) // dcp_size
    return dcp_size * rank_tokens * sum(token_item_lens)


def try_pack_dcp_src(
    *,
    pack_buffer: StagingBuffer,
    kv_data_ptrs: Sequence[int],
    src_token_indices: npt.NDArray[np.integer],
    token_item_lens: Sequence[int],
    src_token_item_lens: Optional[Sequence[int]] = None,
    pack_offset_bytes: int = 0,
    pack_capacity_bytes: Optional[int] = None,
) -> Optional[Tuple[List[int], npt.NDArray[np.int64]]]:
    if pack_offset_bytes < 0:
        raise ValueError(
            f"pack_offset_bytes must be non-negative, got {pack_offset_bytes}"
        )
    n = int(src_token_indices.size)
    if n == 0:
        empty = np.empty((0,), dtype=np.int64)
        return [], empty
    required = n * sum(int(item_len) for item_len in token_item_lens)
    required_end = pack_offset_bytes + required
    if (
        pack_capacity_bytes is not None and required > pack_capacity_bytes
    ) or not pack_buffer.fits(required_end):
        logger.warning(
            "PD DCP pack buffer too small for byte range [%s, %s) "
            "(have %s, region capacity %s); "
            "falling back to per-token RDMA",
            pack_offset_bytes,
            required_end,
            pack_buffer.get_size(),
            pack_capacity_bytes,
        )
        return None

    pack = pack_buffer.buffer.narrow(0, pack_offset_bytes, required)
    row_indices = torch.as_tensor(
        src_token_indices, device=pack.device, dtype=torch.int64
    )
    gather_stream = pack_buffer.get_gather_stream()
    gather_stream.wait_stream(pack_buffer.producer_stream())
    with device_stream_context(gather_stream):
        copy_mla_rows_into_pack(
            kv_data_ptrs, row_indices, pack, token_item_lens, src_token_item_lens
        )
    gather_stream.synchronize()

    packed_ptrs: List[int] = []
    offset = 0
    base = pack_buffer.get_ptr() + pack_offset_bytes
    for item_len in token_item_lens:
        packed_ptrs.append(base + offset)
        offset += n * int(item_len)
    return packed_ptrs, np.arange(n, dtype=np.int64)


def dsa_index_k_item_lens(kv_args) -> List[int]:
    if kv_args.dsa_index_k_token_bytes is None:
        return []
    from sglang.srt.disaggregation.base.conn import StateType

    return [
        item_len
        for state_type, item_lens in zip(kv_args.state_types, kv_args.state_item_lens)
        if state_type == StateType.DSA
        for item_len in item_lens
    ]


def init_dcp_pack_buffers(
    register_fn,
    kv_args,
    count: int,
    dcp_size: int,
    max_tokens: int,
    *,
    device_type: str,
    include_draft: bool = False,
) -> List[StagingBuffer]:
    from sglang.srt.disaggregation.common.staging_handler import (
        _bare_device_type,
        _get_custom_mem_pool,
    )

    device_type = _bare_device_type(device_type)
    # copy_mla_rows_into_pack packs kv_data_ptrs as int64, which rejects XPU
    # pointers with bit 63 set; no buffers routes callers to per-token RDMA.
    if device_type != "cuda":
        logger.info("PD DCP pack disabled on %s; using per-token transfer", device_type)
        return []

    kv_item_lens = kv_args.kv_item_lens
    if not include_draft and kv_args.num_draft_entries:
        kv_item_lens = kv_item_lens[: -kv_args.num_draft_entries]
    # Note(kpham-sgl): size = dcp_size x ceil(max_tokens / dcp_size)
    # x sum(per-layer token bytes). At 32,768 tokens and 61 MLA layers
    # x 576 bf16 dims x 2 B: 2.14 GiB/buffer, 8.58 GiB for 4 queues.
    size_bytes = dcp_pack_buffer_bytes(
        kv_item_lens, kv_args.page_size, max_tokens, dcp_size
    )
    index_k_token_bytes = sum(
        item_len // kv_args.page_size for item_len in dsa_index_k_item_lens(kv_args)
    )
    size_bytes += dcp_size * -(-max_tokens // dcp_size) * index_k_token_bytes
    gpu_id = kv_args.gpu_id
    device = f"{device_type}:{gpu_id}"
    custom_mem_pool, _ = _get_custom_mem_pool(device)

    buffers = []
    for _ in range(count):
        buf = StagingBuffer(size_bytes, device, gpu_id, custom_mem_pool=custom_mem_pool)
        register_fn(buf.get_ptr(), buf.get_size())
        buffers.append(buf)
    logger.info(
        "PD DCP pack buffers allocated: %d x %.1f MB (max_tokens=%d)",
        count,
        size_bytes / (1024 * 1024),
        max_tokens,
    )
    return buffers


class _FanOutPackStaging:
    """Pinned host and device staging of one pack buffer's batched fan-out
    gather (row indices, then the entry metadata), plus the event its worker
    waits on. A worker refills the host side only after that event, so one
    set per pack buffer suffices."""

    def __init__(self, device: torch.device, capacity: int):
        self.capacity = capacity
        self.host = torch.empty(capacity, dtype=torch.int64, pin_memory=True)
        self.host_np = self.host.numpy()
        self.dev = torch.empty(capacity, dtype=torch.int64, device=device)
        self.event = torch.cuda.Event()


def _fan_out_pack_metadata(
    entries: Sequence[Tuple[int, int, int, int, int]],
    offsets: Sequence[int],
    unit: int,
) -> npt.NDArray[np.int64]:
    from sglang.kernels.ops.kvcache.pd_dcp_gather import PAGED_PACK_META_FIELDS

    meta = np.empty((len(entries), PAGED_PACK_META_FIELDS), dtype=np.int64)
    for i, ((ptr, row_bytes, row_stride, page_stride, page_rows), off) in enumerate(
        zip(entries, offsets)
    ):
        meta[i] = (
            ptr,
            row_bytes // unit,
            off // unit,
            row_stride // unit,
            page_stride // unit,
            page_rows,
        )
    return meta


def pack_fan_out_rows(
    pack_buffer: StagingBuffer,
    src_rows: npt.NDArray[np.int64],
    entries: Sequence[Tuple[int, int, int, int, int]],
) -> Optional[List[int]]:
    """Gather ``src_rows`` of every entry into ``pack_buffer`` with ONE kernel.

    ``entries`` holds ``(src_ptr, row_bytes, row_stride, page_stride,
    page_rows)`` in bytes; row ``r`` of an entry starts at ``src_ptr + (r //
    page_rows) * page_stride + (r % page_rows) * row_stride`` (token-linear KV
    rows and paged DSA index-K keys/scales alike). The pack is entry-major,
    rows in ``src_rows`` order. The indices and metadata go up from pinned
    memory on the pack's gather stream, and the gather completes with one
    event: no wait on the worker's or the forward's stream. Returns each
    entry's pack pointer, or None when the rows do not fit (the caller then
    packs per peer).
    """
    from sglang.kernels.ops.kvcache.pd_dcp_gather import (
        copy_paged_rows_into_pack,
        paged_pack_unit_bytes,
    )

    n = int(src_rows.size)
    offsets, offset = [], 0
    for _, row_bytes, _, _, _ in entries:
        offsets.append(offset)
        offset += n * int(row_bytes)
    if not pack_buffer.fits(offset):
        logger.warning(
            "PD DCP fan-out pack of %d rows x %d entries needs %d bytes (have %d); "
            "packing per peer",
            n,
            len(entries),
            offset,
            pack_buffer.get_size(),
        )
        return None
    base = pack_buffer.get_ptr()
    if n == 0 or not entries:
        return [base + off for off in offsets]
    unit = paged_pack_unit_bytes(
        [base, pack_buffer.get_size()]
        + offsets
        + [x for entry in entries for x in entry[:4]]
    )
    meta = _fan_out_pack_metadata(entries, offsets, unit)
    # Metadata starts 16-byte aligned so the kernel's pointer specialization
    # does not change with the row count.
    meta_off = -(-n // 2) * 2
    need = meta_off + meta.size
    staging = getattr(pack_buffer, "_fan_out_staging", None)
    if staging is None or staging.capacity < need:
        staging = _FanOutPackStaging(pack_buffer.device, max(need, 1 << 16))
        pack_buffer._fan_out_staging = staging
    staging.host_np[:n] = src_rows
    staging.host_np[meta_off:need] = meta.ravel()
    pack = pack_buffer.buffer
    if unit == 4:
        pack = pack.narrow(0, 0, pack_buffer.get_size() // 4 * 4).view(torch.int32)
    stream = pack_buffer.get_gather_stream()
    with device_stream_context(stream):
        staging.dev[:need].copy_(staging.host[:need], non_blocking=True)
        copy_paged_rows_into_pack(staging.dev[meta_off:need], staging.dev[:n], pack, n)
        staging.event.record(stream)
    staging.event.synchronize()
    return [base + off for off in offsets]


def prejit_fan_out_pack(device: torch.device) -> None:
    """Compile the fan-out pack kernel (both copy units) ahead of the first
    send, on private scratch tensors (never a live pack buffer)."""
    from sglang.kernels.ops.kvcache.pd_dcp_gather import copy_paged_rows_into_pack

    row_bytes, rows = 64, 2
    src = torch.zeros(rows * row_bytes, dtype=torch.uint8, device=device)
    out = torch.empty(4 * rows * row_bytes, dtype=torch.uint8, device=device)
    row_indices = torch.arange(rows, dtype=torch.int64, device=device)
    for unit in (4, 1):
        pack = out.view(torch.int32) if unit == 4 else out
        meta = _fan_out_pack_metadata(
            [(src.data_ptr(), row_bytes, row_bytes, row_bytes * rows, rows)],
            [0],
            unit,
        )
        copy_paged_rows_into_pack(
            torch.as_tensor(meta.ravel(), device=device), row_indices, pack, rows
        )
    torch.cuda.synchronize(device)
