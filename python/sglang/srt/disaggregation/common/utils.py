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
        dst_aux_ptr = kv_args.aux_data_ptrs[buffer_index]
        item_len = kv_args.aux_item_lens[buffer_index]
        dst_addr = dst_aux_ptr + item_len * aux_index
        buffer = (ctypes.c_byte * len(data)).from_address(dst_addr)
        # One memcpy through the buffer protocol. Assigning a ctypes slice converts every
        # byte to a Python int while holding the GIL (~14 ms per MiB), which stalls the
        # scheduler thread of the receiving decode rank.
        memoryview(buffer).cast("B")[:] = data
        return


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


def dcp_dual_peer_mode(src_dcp_size: int, dst_dcp_size: int) -> bool:
    """Whether a DCP-sharded prefill feeds a wider DCP decode (s -> n, s | n).

    Under token-interleaved DCP, token t lives on rank t % dcp. A decode rank r
    of DCP n then finds its MLA latent KV and DSA index-K rows on prefill DCP
    rank r % s, while its head-sharded linear-attention (KDA/Mamba) state is a
    slice of prefill TP rank r // (n / s). The two coincide only for some ranks,
    so each decode rank pulls from two prefill peers ("dual peer").
    """
    return (
        src_dcp_size > 1
        and dst_dcp_size > src_dcp_size
        and dst_dcp_size % src_dcp_size == 0
    )


def dcp_dual_peer_ranks(
    *,
    src_attn_tp_size: int,
    src_dcp_size: int,
    dst_attn_tp_size: int,
    dst_dcp_size: int,
    dst_tp_rank: int,
    dst_dcp_rank: int,
) -> Tuple[int, int]:
    """(KV peer, state peer): the prefill attention-TP ranks one decode rank
    pulls its DCP-owned KV and its TP-sharded state from.

    Both sides must run DCP over their whole attention-TP group (dcp == attn
    TP), so a DCP rank is an attention-TP rank on each side.
    """
    if not dcp_dual_peer_mode(src_dcp_size, dst_dcp_size):
        raise ValueError(
            f"PD DCP dual-peer relayout needs s | n with 1 < s < n, got "
            f"{src_dcp_size} -> {dst_dcp_size}"
        )
    if src_dcp_size != src_attn_tp_size or dst_dcp_size != dst_attn_tp_size:
        raise ValueError(
            "PD DCP dual-peer relayout needs DCP over the whole attention-TP "
            f"group on both sides, got prefill tp={src_attn_tp_size} "
            f"dcp={src_dcp_size}, decode tp={dst_attn_tp_size} dcp={dst_dcp_size}"
        )
    local_tp_rank = dst_tp_rank % dst_attn_tp_size
    if dst_dcp_rank != local_tp_rank:
        raise ValueError(
            "PD DCP dual-peer relayout needs decode DCP rank == attention-TP "
            f"rank, got dcp_rank={dst_dcp_rank}, tp_rank={local_tp_rank}"
        )
    kv_peer = dst_dcp_rank % src_dcp_size
    state_peer = local_tp_rank // (dst_attn_tp_size // src_attn_tp_size)
    return kv_peer, state_peer


def dcp_dual_peer_registrants(
    *,
    src_attn_tp_size: int,
    src_dcp_size: int,
    dst_attn_tp_size: int,
    dst_dcp_size: int,
    src_tp_rank: int,
) -> List[int]:
    """Decode attention-TP ranks that register with prefill rank
    ``src_tp_rank`` for one request: its KV takers plus its state takers."""
    return [
        r
        for r in range(dst_attn_tp_size)
        if src_tp_rank
        in dcp_dual_peer_ranks(
            src_attn_tp_size=src_attn_tp_size,
            src_dcp_size=src_dcp_size,
            dst_attn_tp_size=dst_attn_tp_size,
            dst_dcp_size=dst_dcp_size,
            dst_tp_rank=r,
            dst_dcp_rank=r,
        )
    ]


def _dcp_local_token_count(
    num_tokens: int, src_dcp_size: int, src_dcp_rank: int
) -> int:
    """Tokens of a run of ``num_tokens`` starting at a multiple of
    ``src_dcp_size`` that DCP rank ``src_dcp_rank`` owns (t % s == rank)."""
    if num_tokens <= src_dcp_rank:
        return 0
    return (num_tokens - src_dcp_rank + src_dcp_size - 1) // src_dcp_size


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
    src_dcp_size: int = 1,
    src_dcp_rank: int = 0,
) -> DCPTokenTransferPlan:
    """Token rows one decode DCP rank takes from one prefill rank.

    ``src_page_indices`` are this prefill rank's pages of the chunk, each
    ``physical_page_size`` of its local tokens. With a DCP-s prefill
    (``src_dcp_size`` > 1) the local stream holds global tokens t with
    t % s == src_dcp_rank, starting at a multiple of s, and ``num_kv_tokens``
    counts global tokens. Decode rank r (r % s == src_dcp_rank) takes every
    (n / s)-th local token from local offset r // s, which is the DCP-1 plan
    over the local stream with DCP n / s and rank r // s.
    """
    if src_dcp_size > 1:
        if dcp_size % src_dcp_size != 0 or dcp_size <= src_dcp_size:
            raise ValueError(
                f"PD DCP relayout needs s | n with s < n, got {src_dcp_size} -> "
                f"{dcp_size}"
            )
        if dcp_rank % src_dcp_size != src_dcp_rank:
            raise ValueError(
                f"Decode DCP rank {dcp_rank} owns no tokens of prefill DCP rank "
                f"{src_dcp_rank} (DCP {src_dcp_size} -> {dcp_size})"
            )
        if decode_prefix_len % (physical_page_size * dcp_size) != 0:
            raise ValueError(
                "PD DCP transfer requires decode_prefix_len to align to the virtual "
                f"DCP page size ({physical_page_size * dcp_size}), got "
                f"{decode_prefix_len}"
            )
        if num_kv_tokens is not None:
            num_kv_tokens = _dcp_local_token_count(
                num_kv_tokens, src_dcp_size, src_dcp_rank
            )
        # Draft rows here are only correct when they follow the target's DCP
        # split (collapsed); the prefill rejects other draft layouts at
        # registration (CommonKVManager._check_dcp_dual_peer_registration).
        dcp_size, dcp_rank, decode_prefix_len = (
            dcp_size // src_dcp_size,
            dcp_rank // src_dcp_size,
            decode_prefix_len // src_dcp_size,
        )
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
