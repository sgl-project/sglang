from __future__ import annotations

import logging
from functools import partial
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import torch

from sglang.kernels.ops.kvcache.pd_dcp_gather import (
    build_mla_pack_metadata,
    copy_mla_rows_into_pack,
)
from sglang.srt.disaggregation.common.staging_buffer import (
    StagingBuffer,
    cached_ptr_table,
)
from sglang.srt.utils import device_stream_context
from sglang.srt.utils.device import async_h2d_tensor

logger = logging.getLogger(__name__)


def dcp_pack_buffer_bytes(
    kv_item_lens: Sequence[int], page_size: int, max_tokens: int, dcp_size: int = 1
) -> int:
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if dcp_size <= 0:
        raise ValueError(f"dcp_size must be positive, got {dcp_size}")
    active_item_lens = [item_len for item_len in kv_item_lens if item_len != 0]
    if any(item_len < page_size for item_len in active_item_lens):
        raise ValueError(
            "PD DCP pack requires each non-elided kv_item_len to span at least one page, "
            f"got {list(kv_item_lens)} with page_size={page_size}"
        )
    if any(item_len % page_size != 0 for item_len in active_item_lens):
        raise ValueError(
            "PD DCP pack requires page-aligned kv_item_lens, "
            f"got {list(kv_item_lens)} with page_size={page_size}"
        )
    token_item_lens = [item_len // page_size for item_len in active_item_lens]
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
    active = [i for i, item_len in enumerate(token_item_lens) if int(item_len) > 0]
    if not active:
        base = pack_buffer.get_ptr() + pack_offset_bytes
        return [base] * len(token_item_lens), np.arange(n, dtype=np.int64)
    required = n * sum(int(token_item_lens[i]) for i in active)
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
    row_indices_cpu = torch.as_tensor(src_token_indices, dtype=torch.int64)
    active_ptrs = [kv_data_ptrs[i] for i in active]
    active_lens = [token_item_lens[i] for i in active]
    active_src_lens = (
        [src_token_item_lens[i] for i in active]
        if src_token_item_lens is not None
        else None
    )
    gather_stream = pack_buffer.get_gather_stream()
    gather_stream.wait_stream(pack_buffer.producer_stream())
    with device_stream_context(gather_stream):
        row_indices = async_h2d_tensor(row_indices_cpu, pack.device)
        if pack.device.type == "npu":
            pack_buffer.pack_rows(
                active_ptrs, row_indices, pack, active_lens, active_src_lens
            )
        else:
            src_metadata = cached_ptr_table(
                pack_buffer,
                lambda: build_mla_pack_metadata(
                    active_ptrs, active_lens, active_src_lens
                ),
                pack.device,
                cache_key=(
                    "dcp_pack",
                    tuple(active_ptrs),
                    tuple(active_lens),
                    None if active_src_lens is None else tuple(active_src_lens),
                ),
            )
            copy_mla_rows_into_pack(
                active_ptrs,
                row_indices,
                pack,
                active_lens,
                active_src_lens,
                src_metadata=src_metadata,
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


def dcp_pack_supported(device_type: str) -> bool:
    """Whether the device gathers DCP rows into a pack buffer, or sends per token.

    XPU joins cuda now that copy_mla_rows_into_pack builds its pointer table
    through uint64: the earlier int64 packing rejected XPU USM addresses, which
    set bit 63. Allocating and registering the buffer is the same StagingBuffer
    path disaggregation already uses on XPU.
    """
    from sglang.srt.disaggregation.common.staging_handler import _bare_device_type

    return _bare_device_type(device_type) in ("cuda", "xpu")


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
    if device_type == "npu":
        from sglang.srt.hardware_backend.npu.dcp_pack import init_npu_dcp_pack_buffers

        return init_npu_dcp_pack_buffers(
            register_fn,
            kv_args,
            count,
            dcp_size,
            max_tokens,
            device_type=device_type,
            include_draft=include_draft,
        )
    # No buffers is what routes the sender to per-token RDMA.
    if not dcp_pack_supported(device_type):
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
    make_buffer = partial(
        StagingBuffer, size_bytes, device, gpu_id, custom_mem_pool=custom_mem_pool
    )
    return allocate_registered_pack_buffers(
        register_fn, make_buffer, count, size_bytes, max_tokens
    )


def allocate_registered_pack_buffers(
    register_fn,
    make_buffer: Callable[[], StagingBuffer],
    count: int,
    size_bytes: int,
    max_tokens: int,
) -> List[StagingBuffer]:
    buffers = []
    for _ in range(count):
        buf = make_buffer()
        register_fn(buf.get_ptr(), buf.get_size())
        buffers.append(buf)
    logger.info(
        "PD DCP pack buffers allocated: %d x %.1f MB (max_tokens=%d)",
        count,
        size_bytes / (1024 * 1024),
        max_tokens,
    )
    return buffers
