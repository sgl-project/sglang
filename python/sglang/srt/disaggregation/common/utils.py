import ctypes
import dataclasses
import struct
import threading
from collections import deque
from typing import List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt

from sglang.srt.observability.trace import (
    TraceNullContext,
    TraceReqContext,
)


@dataclasses.dataclass
class TransferKVChunk:
    """Work unit for KV cache transfer from prefill to decode."""

    room: int
    prefill_kv_indices: npt.NDArray[np.int32]
    index_slice: slice
    is_last_chunk: bool
    prefill_aux_index: Optional[int]
    state_indices: Optional[List]
    num_kv_tokens: Optional[int] = None
    trace_ctx: Union[TraceReqContext, TraceNullContext] = dataclasses.field(
        default_factory=TraceNullContext
    )
    # Set when the staging worker first counts this chunk toward the per-room
    # outstanding count; stays set across re-enqueue on a watermark defer.
    staging_counted: bool = False
    # GPU event to synchronize before reading KV a forward may still write (optional).
    wait_event: Optional[object] = None
    # Must complete before reading asynchronously copied host indices.
    indices_event: Optional[object] = None
    # The room's send record this chunk was counted in when queued (a
    # `SendRecord`); the worker reports the chunk finished to it only.
    send_record: Optional[object] = None


def bind_thread_to_device(gpu_id: int) -> None:
    """Make ``gpu_id`` the calling thread's current device.

    New threads default to device 0; binding keeps a transfer worker's device
    calls on this rank's GPU instead of opening a context on device 0.
    """
    from sglang.srt.platforms import current_platform

    try:
        current_platform.set_device(current_platform.get_device(gpu_id))
    except NotImplementedError:
        pass


def run_on_device(gpu_id: int, fn, *args) -> None:
    """Thread target: bind the thread to ``gpu_id``, then run ``fn(*args)``."""
    bind_thread_to_device(gpu_id)
    fn(*args)


def pack_list_of_buffers(buffers: List[bytes]) -> bytes:
    if not buffers:
        return b""
    n = len(buffers)
    header = struct.pack(f"<{n + 1}I", n, *(len(b) for b in buffers))
    return header + b"".join(buffers)


def unpack_list_of_buffers(buf: bytes) -> List[bytes]:
    if buf == b"":
        return []
    (n,) = struct.unpack("<I", buf[:4])
    lens = struct.unpack(f"<{n}I", buf[4 : 4 + 4 * n])
    out = []
    offset = 4 + 4 * n
    for length in lens:
        out.append(buf[offset : offset + length])
        offset += length
    return out


def pack_int_lists(lists, fmt: str) -> bytes:
    return pack_list_of_buffers([struct.pack(f"<{len(a)}{fmt}", *a) for a in lists])


def unpack_int_lists(buf: bytes, fmt: str) -> List[List[int]]:
    width = struct.calcsize(fmt)
    return [
        list(struct.unpack(f"<{len(b) // width}{fmt}", b))
        for b in unpack_list_of_buffers(buf)
    ]


class FastQueue:
    def __init__(self):
        self._buf = deque()
        self._cond = threading.Condition()

    def put(self, item):
        with self._cond:
            self._buf.append(item)
            # wake up a thread of wait()
            self._cond.notify()

    def get(self):
        with self._cond:
            # if queue is empty  ,block until is notified()
            while not self._buf:
                self._cond.wait()
            return self._buf.popleft()


class AuxDataCodec:
    """Handles serialization and deserialization of auxiliary data buffers."""

    @staticmethod
    def serialize_data_from_buffer(src_addr, data_length):
        """Serialize data from memory buffer to bytes."""
        buffer = (ctypes.c_byte * data_length).from_address(src_addr)
        return bytes(buffer)

    @staticmethod
    def deserialize_data_to_buffer(kv_args, buffer_index, aux_index, data):
        """Deserialize bytes into target memory buffer."""
        if not (0 <= buffer_index < len(kv_args.aux_data_ptrs)):
            raise ValueError(
                f"Metadata buffer index {buffer_index} out of range for "
                f"{len(kv_args.aux_data_ptrs)} local buffers: the peer has "
                "a different metadata buffer layout."
            )
        dst_aux_ptr = kv_args.aux_data_ptrs[buffer_index]
        item_len = kv_args.aux_item_lens[buffer_index]
        if len(data) > item_len:
            raise ValueError(
                f"Metadata item of {len(data)} bytes does not fit buffer "
                f"{buffer_index}, whose items are {item_len} bytes: the peer has "
                "a different metadata buffer layout."
            )
        dst_addr = dst_aux_ptr + item_len * aux_index
        buffer = (ctypes.c_byte * len(data)).from_address(dst_addr)
        # One memcpy through the buffer protocol. Assigning a ctypes slice converts every
        # byte to a Python int while holding the GIL (~14 ms per MiB), which stalls the
        # scheduler thread of the receiving decode rank.
        memoryview(buffer).cast("B")[:] = data
        return


# Bytes per token per layer of the D576 DSA MLA KV row layouts, so a PD
# item-length mismatch can name the --kv-cache-dtype each side most likely uses.
_D576_MLA_TOKEN_LAYOUTS = {
    352: "nvfp4_ds_mla (prims_ts)",
    576: "fp8_e4m3 raw rows (trtllm / prims_ts)",
    656: "fp8_e4m3 fp8_ds_mla rows (flashmla_kv)",
    1152: "bfloat16",
}


def describe_mla_kv_token_bytes(token_bytes: int) -> str:
    layout = _D576_MLA_TOKEN_LAYOUTS.get(token_bytes, "no known D576 layout")
    return f"{token_bytes} B/token, {layout}"


def group_concurrent_contiguous(
    src_indices: npt.NDArray[np.int32], dst_indices: npt.NDArray[np.int32]
) -> Tuple[List[npt.NDArray[np.int32]], List[npt.NDArray[np.int32]]]:
    """Vectorised NumPy implementation."""
    # src/dst indices are transferred pairwise, so an empty side means there is
    # nothing to transfer. Guarding both sides (not just src) avoids a cryptic
    # NumPy broadcast error from np.diff() below when only one side is empty, e.g.
    # a non-empty prefill DSA/SWA state list paired with an empty decode registration.
    if src_indices.size == 0 or dst_indices.size == 0:
        return [], []

    if src_indices.size != dst_indices.size:
        raise ValueError(
            "group_concurrent_contiguous requires equal-length src/dst index arrays, "
            f"got {src_indices.size} and {dst_indices.size}"
        )

    brk = np.where((np.diff(src_indices) != 1) | (np.diff(dst_indices) != 1))[0] + 1
    src_groups = np.split(src_indices, brk)
    dst_groups = np.split(dst_indices, brk)

    src_groups = [g.tolist() for g in src_groups]
    dst_groups = [g.tolist() for g in dst_groups]

    return src_groups, dst_groups


def contiguous_runs(
    src_indices: npt.NDArray[np.integer], dst_indices: npt.NDArray[np.integer]
) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The runs of group_concurrent_contiguous as (src starts, dst starts,
    lengths) arrays, without one Python list per run."""
    src = np.asarray(src_indices, dtype=np.int64)
    dst = np.asarray(dst_indices, dtype=np.int64)
    if src.size == 0 or dst.size == 0:
        return (np.empty((0,), dtype=np.int64),) * 3
    if src.size != dst.size:
        raise ValueError(
            "contiguous_runs requires equal-length src/dst index arrays, "
            f"got {src.size} and {dst.size}"
        )
    brk = np.flatnonzero((np.diff(src) != 1) | (np.diff(dst) != 1)) + 1
    starts = np.concatenate(([0], brk))
    lengths = np.diff(np.concatenate((starts, [src.size])))
    return src[starts], dst[starts], lengths


def contiguous_units(
    src_indices: npt.NDArray[np.integer], dst_indices: npt.NDArray[np.integer]
) -> npt.NDArray[np.uint64]:
    """Rows of (src start, dst start, length), without one Python list per run."""
    src_starts, dst_starts, lengths = contiguous_runs(src_indices, dst_indices)
    units = np.empty((lengths.size, 3), dtype=np.uint64)
    units[:, 0] = src_starts
    units[:, 1] = dst_starts
    units[:, 2] = lengths
    return units


@dataclasses.dataclass(frozen=True)
class DCPTokenTransferPlan:
    target_src_token_indices: npt.NDArray[np.int64]
    target_dst_token_indices: npt.NDArray[np.int64]
    draft_src_token_indices: npt.NDArray[np.int64]
    draft_dst_token_indices: npt.NDArray[np.int64]

    def empty(self) -> bool:
        return (
            self.target_src_token_indices.size == 0
            and self.draft_src_token_indices.size == 0
        )


def build_dcp_token_transfer_plan(
    src_page_indices: npt.NDArray[np.int32],
    dst_page_indices: npt.NDArray[np.int32],
    *,
    physical_page_size: int,
    dcp_size: int,
    dcp_rank: int,
    src_page_offset: int = 0,
    decode_prefix_len: int = 0,
    num_kv_tokens: Optional[int] = None,
    draft_rows_collapsed: bool = False,
) -> DCPTokenTransferPlan:
    src_pages = np.asarray(src_page_indices, dtype=np.int64)
    dst_pages = np.asarray(dst_page_indices, dtype=np.int64)
    virtual_page_size = physical_page_size * dcp_size
    if decode_prefix_len % virtual_page_size != 0:
        raise ValueError(
            "PD DCP transfer requires decode_prefix_len to align to the virtual "
            f"DCP page size ({virtual_page_size}), got {decode_prefix_len}"
        )
    if num_kv_tokens is None:
        num_kv_tokens = src_pages.size * physical_page_size
    if num_kv_tokens == 0:
        empty = np.empty((0,), dtype=np.int64)
        return DCPTokenTransferPlan(empty, empty.copy(), empty.copy(), empty.copy())

    def rows(offsets, dst_page_size, dst_local):
        return (
            src_pages[offsets // physical_page_size] * physical_page_size
            + offsets % physical_page_size,
            dst_pages[dst_local // dst_page_size] * dst_page_size
            + dst_local % dst_page_size,
        )

    draft_offsets = np.arange(num_kv_tokens, dtype=np.int64)
    draft_local = src_page_offset * physical_page_size + draft_offsets
    chunk_start = decode_prefix_len + src_page_offset * physical_page_size
    target_offsets = np.arange(
        (dcp_rank - chunk_start) % dcp_size,
        num_kv_tokens,
        dcp_size,
        dtype=np.int64,
    )
    target_local = (src_page_offset * physical_page_size + target_offsets) // dcp_size
    target_src, target_dst = rows(target_offsets, physical_page_size, target_local)
    if draft_rows_collapsed:
        return DCPTokenTransferPlan(
            target_src, target_dst, target_src.copy(), target_dst.copy()
        )
    draft_src, draft_dst = rows(draft_offsets, virtual_page_size, draft_local)
    return DCPTokenTransferPlan(target_src, target_dst, draft_src, draft_dst)


def dcp_pack_windows(
    src_page_offset: int,
    num_kv_tokens: int,
    *,
    page_size: int,
    max_tokens: Optional[int],
) -> List[Tuple[slice, int, int]]:
    """Split a chunk's KV into windows of max_tokens (page aligned) from its
    first token; None means one window. Each window is its slice of the
    chunk's pages, its src_page_offset, and its num_kv_tokens."""
    if max_tokens is None or num_kv_tokens <= max_tokens:
        return [(slice(None), src_page_offset, num_kv_tokens)]
    windows = []
    for start in range(0, num_kv_tokens, max_tokens):
        first_page = start // page_size
        num_tokens = min(max_tokens, num_kv_tokens - start)
        end_page = first_page + -(-num_tokens // page_size)
        windows.append(
            (slice(first_page, end_page), src_page_offset + first_page, num_tokens)
        )
    return windows
