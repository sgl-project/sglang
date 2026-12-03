import ctypes
import dataclasses
import struct
import threading
from collections import deque
from typing import Dict, List, Optional, Tuple, Union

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
    # DCP fan-out: the batched send's per-session results for this segment,
    # kept so a re-enqueued chunk does not send the segment again.
    fan_out_rc: Optional[Dict[str, int]] = None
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


# ---------------------------------------------------------------------------
# DCP-N prefill -> DCP-kN decode fan-out (e.g. a prefill's (TP2, DCP2)
# attention groups feeding the DCP8 attention groups of a TP32 decoder with
# four attention-DP groups).
#
# Token p lives on DCP rank p % dcp at local row p // dcp of that rank's
# stream on both sides (row (p % (dcp * page)) // dcp of its virtual page). With
# S = N prefill ranks and D = kN decode ranks, prefill rank s holds the tokens
# p = s + S * j; decode rank d = s + S * t (t = 0 .. k - 1) holds exactly the
# tokens j = t + k * i of prefill rank s's stream, at its local row i = j // k.
# So each prefill rank's stream feeds its k KV peers as a DCP-1 -> DCP-k
# relayout of that stream (``build_dcp_token_transfer_plan`` in prefill-local
# coordinates): every decode rank has exactly one KV source and no decode-side
# permutation is needed. Rows of one decode rank are strided (every k-th row)
# in every prefill page, so they are gathered into the DCP pack buffer on the
# prefill GPU and sent as runs of physically consecutive decode rows (whole
# decode pages when its pages are consecutive) over NVLink.
#
# Head-sharded linear-attention state (KDA/Mamba conv + SSM) follows attention
# TP, not DCP: decode TP rank d takes its heads from prefill TP rank d // k (a
# stock TP N -> kN scatter slice). The DFLASH draft KV ring is DCP-owned per
# position, so it travels with the KV (from prefill rank d % N); the aux and
# the request floor row have exactly one writer per decode rank.
# ---------------------------------------------------------------------------


def dcp_fan_out(
    src_dcp_size: int, src_tp_size: int, dst_dcp_size: int, dst_tp_size: int
) -> int:
    """k when a DCP-N prefill feeds a DCP-kN decode (k >= 2), else 0.

    Both sides must run DCP across their whole attention-TP group (a DCP rank
    is an attention-TP rank on either side), and the prefill must be DCP > 1
    (a DCP-1 prefill uses the plain DCP relayout)."""
    if (
        src_dcp_size <= 1
        or dst_dcp_size <= src_dcp_size
        or dst_dcp_size % src_dcp_size != 0
        or src_dcp_size != src_tp_size
        or dst_dcp_size != dst_tp_size
    ):
        return 0
    return dst_dcp_size // src_dcp_size


def dcp_fan_out_sources(
    dst_rank: int, src_dcp_size: int, dst_dcp_size: int
) -> Tuple[int, int]:
    """``(kv_rank, state_rank)``: the prefill attention-TP (== DCP) ranks one
    fan-out decode rank pulls from: the owner of its tokens (``d % N``) and
    the holder of its head shard (``d // k``)."""
    k = dst_dcp_size // src_dcp_size
    return dst_rank % src_dcp_size, dst_rank // k


def dcp_fan_out_roles(
    src_rank: int, src_dcp_size: int, dst_rank: int, dst_dcp_size: int
) -> Tuple[bool, bool]:
    """``(kv_peer, state_peer)`` of prefill rank ``src_rank`` for decode rank
    ``dst_rank`` (both attention-TP == DCP ranks)."""
    kv_rank, state_rank = dcp_fan_out_sources(dst_rank, src_dcp_size, dst_dcp_size)
    return src_rank == kv_rank, src_rank == state_rank


def dcp_fan_out_dsts(
    src_rank: int, src_dcp_size: int, dst_dcp_size: int
) -> Tuple[List[int], List[int]]:
    """``(kv_dsts, state_dsts)``: the decode ranks (of one decode attention
    group) that take KV rows, resp. the head-sharded state, from ``src_rank``."""
    k = dst_dcp_size // src_dcp_size
    kv_dsts = [src_rank + src_dcp_size * t for t in range(k)]
    state_dsts = [src_rank * k + j for j in range(k)]
    return kv_dsts, state_dsts


def dcp_fan_out_num_dsts(src_rank: int, src_dcp_size: int, dst_dcp_size: int) -> int:
    """Decode ranks (of one decode attention group) pulling from ``src_rank``."""
    kv_dsts, state_dsts = dcp_fan_out_dsts(src_rank, src_dcp_size, dst_dcp_size)
    return len(set(kv_dsts) | set(state_dsts))


@dataclasses.dataclass(frozen=True)
class DCPFanOutChunk:
    """One chunk of a fan-out transfer in the prefill rank's local stream, as
    the DCP-1 -> DCP-k relayout (``build_dcp_token_transfer_plan``) takes it.

    ``sub_rank`` is the decode rank's index t among this prefill rank's k KV
    peers; ``decode_prefix_rows`` and ``num_rows`` are local-stream rows."""

    k: int
    sub_rank: int
    decode_prefix_rows: int
    num_rows: int


def dcp_fan_out_chunk(
    *,
    src_dcp_size: int,
    src_dcp_rank: int,
    dst_dcp_size: int,
    dst_dcp_rank: int,
    physical_page_size: int,
    src_page_offset: int,
    decode_prefix_len: int,
    num_kv_tokens: int,
) -> DCPFanOutChunk:
    """Convert one chunk of global tokens into prefill-local coordinates.

    The chunk covers global tokens ``[decode_prefix_len + src_page_offset *
    page * N, + num_kv_tokens)``; the transfer start must align to the decode
    virtual page (``page * kN``), as decode prefixes do, so local row j of the
    chunk goes to sub-rank ``j % k`` at its local row ``j // k``."""
    if not dcp_fan_out(src_dcp_size, src_dcp_size, dst_dcp_size, dst_dcp_size):
        raise ValueError(
            "PD DCP fan-out needs decode DCP a multiple (>= 2x) of prefill DCP "
            f"(> 1), got {src_dcp_size} -> {dst_dcp_size}"
        )
    kv_rank, _ = dcp_fan_out_sources(dst_dcp_rank, src_dcp_size, dst_dcp_size)
    if kv_rank != src_dcp_rank:
        raise ValueError(
            f"PD DCP fan-out: decode dcp rank {dst_dcp_rank} takes its KV from "
            f"prefill dcp rank {kv_rank}, not {src_dcp_rank}"
        )
    k = dst_dcp_size // src_dcp_size
    pps = int(physical_page_size)
    if pps % k:
        raise ValueError(f"PD DCP fan-out needs page_size ({pps}) divisible by k={k}")
    dst_vps = pps * dst_dcp_size
    if decode_prefix_len % dst_vps:
        raise ValueError(
            "PD DCP fan-out requires decode_prefix_len to align to the decode "
            f"virtual DCP page ({dst_vps}), got {decode_prefix_len}"
        )
    n = int(num_kv_tokens)
    # This rank's tokens of the chunk (the chunk starts on a prefill virtual
    # page, so on a multiple of N): p - start = s, s + N, ... < n.
    num_rows = max(0, (n - src_dcp_rank + src_dcp_size - 1) // src_dcp_size)
    return DCPFanOutChunk(
        k=k,
        sub_rank=dst_dcp_rank // src_dcp_size,
        decode_prefix_rows=decode_prefix_len // src_dcp_size,
        num_rows=num_rows,
    )


def build_dcp_fan_out_plan(
    src_page_indices: npt.NDArray[np.integer],
    dst_page_indices: npt.NDArray[np.integer],
    *,
    physical_page_size: int,
    src_dcp_size: int,
    src_dcp_rank: int,
    dst_dcp_size: int,
    dst_dcp_rank: int,
    src_page_offset: int,
    decode_prefix_len: int,
    num_kv_tokens: int,
    draft_rows_collapsed: bool = True,
) -> DCPTokenTransferPlan:
    """Row plan of one fan-out chunk from prefill rank ``src_dcp_rank`` to its
    KV peer ``dst_dcp_rank`` (physical row ids ``page * page_size + row`` on
    both sides; ``dst_page_indices`` are every decode page of the transfer)."""
    chunk = dcp_fan_out_chunk(
        src_dcp_size=src_dcp_size,
        src_dcp_rank=src_dcp_rank,
        dst_dcp_size=dst_dcp_size,
        dst_dcp_rank=dst_dcp_rank,
        physical_page_size=physical_page_size,
        src_page_offset=src_page_offset,
        decode_prefix_len=decode_prefix_len,
        num_kv_tokens=num_kv_tokens,
    )
    return build_dcp_token_transfer_plan(
        src_page_indices,
        dst_page_indices,
        physical_page_size=physical_page_size,
        dcp_size=chunk.k,
        dcp_rank=chunk.sub_rank,
        src_page_offset=src_page_offset,
        decode_prefix_len=chunk.decode_prefix_rows,
        num_kv_tokens=chunk.num_rows,
        draft_rows_collapsed=draft_rows_collapsed,
    )


@dataclasses.dataclass
class DCPFanOutBatchPlan:
    """One sender chunk of a DCP-N -> DCP-kN fan-out for every KV peer at once.

    ``src_rows`` lists this prefill rank's local rows of the chunk grouped by
    peer: peer ``i`` owns ``src_rows[seg_offsets[i]:seg_offsets[i] +
    seg_lens[i]]``, in the order its decode rows ``dst_rows[i]`` take them. A
    pack in ``src_rows`` order therefore holds each peer's rows as one
    contiguous segment per pack entry."""

    src_rows: npt.NDArray[np.int64]
    seg_offsets: List[int]
    seg_lens: List[int]
    dst_rows: List[npt.NDArray[np.int64]]

    @property
    def num_rows(self) -> int:
        return int(self.src_rows.size)


def build_dcp_fan_out_batch_plan(
    src_page_indices: npt.NDArray[np.integer],
    dst_page_indices_by_peer: List[npt.NDArray[np.integer]],
    dst_dcp_ranks: List[int],
    decode_prefix_lens: List[int],
    *,
    physical_page_size: int,
    src_dcp_size: int,
    src_dcp_rank: int,
    dst_dcp_size: int,
    src_page_offset: int,
    num_kv_tokens: int,
) -> DCPFanOutBatchPlan:
    """``build_dcp_fan_out_plan`` for every KV peer of one chunk, concatenated:
    row for row the per-peer plans' target rows (a DCP-collapsed draft takes
    the same rows). Raises the per-peer plan's errors."""
    segs, offsets, lens, dst_rows = [], [], [], []
    off = 0
    for dst_rank, dst_pages, prefix in zip(
        dst_dcp_ranks, dst_page_indices_by_peer, decode_prefix_lens
    ):
        plan = build_dcp_fan_out_plan(
            src_page_indices,
            dst_pages,
            physical_page_size=physical_page_size,
            src_dcp_size=src_dcp_size,
            src_dcp_rank=src_dcp_rank,
            dst_dcp_size=dst_dcp_size,
            dst_dcp_rank=dst_rank,
            src_page_offset=src_page_offset,
            decode_prefix_len=int(prefix or 0),
            num_kv_tokens=num_kv_tokens,
        )
        m = int(plan.target_src_token_indices.size)
        segs.append(plan.target_src_token_indices)
        offsets.append(off)
        lens.append(m)
        dst_rows.append(plan.target_dst_token_indices)
        off += m
    src_rows = (
        np.concatenate(segs).astype(np.int64, copy=False)
        if segs
        else np.empty((0,), dtype=np.int64)
    )
    return DCPFanOutBatchPlan(src_rows, offsets, lens, dst_rows)


def dcp_fan_out_peer_blocks(
    dst_rows: npt.NDArray[np.int64],
    seg_offset: int,
    *,
    page_size: int,
    kv_pack_ptrs: List[int],
    kv_dst_ptrs: List[int],
    kv_widths: List[int],
    idx_pack_ptrs: List[Tuple[int, int]] = (),
    idx_dst_ptrs: List[int] = (),
    idx_value_bytes: int = 0,
    idx_scale_bytes: int = 0,
    idx_page_bytes: int = 0,
) -> Tuple[List[int], List[int], List[int]]:
    """Transfer blocks ``(src, dst, length)`` (as three lists) for one peer's
    packed segment.

    KV entries are token-linear on both sides (``row * width``), so a block
    spans each run of consecutive decode rows. A DSA index-K page holds its
    tokens' keys and then their scales, so its blocks also end at decode page
    boundaries; ``idx_pack_ptrs`` gives each index-K entry's (keys, scales)
    pack regions. The same runs ``group_concurrent_contiguous`` forms on the
    per-peer path, entry by entry."""
    m = int(dst_rows.size)
    if m == 0:
        return [], [], []
    dst_rows = np.asarray(dst_rows, dtype=np.int64)
    step = np.diff(dst_rows) != 1
    kv_brk = np.flatnonzero(step) + 1
    starts = np.concatenate(([0], kv_brk)).astype(np.int64)
    lens = np.diff(np.concatenate((starts, [m])))
    src_out, dst_out, len_out = [], [], []
    if kv_pack_ptrs:
        p = np.asarray(kv_pack_ptrs, dtype=np.int64)[:, None]
        q = np.asarray(kv_dst_ptrs, dtype=np.int64)[:, None]
        w = np.asarray(kv_widths, dtype=np.int64)[:, None]
        src_out.append((p + (seg_offset + starts)[None, :] * w).ravel())
        dst_out.append((q + dst_rows[starts][None, :] * w).ravel())
        len_out.append((lens[None, :] * w).ravel())
    if len(idx_pack_ptrs):
        page_brk = np.flatnonzero(step | (dst_rows[1:] % page_size == 0)) + 1
        istarts = np.concatenate(([0], page_brk)).astype(np.int64)
        ilens = np.diff(np.concatenate((istarts, [m])))
        rows = dst_rows[istarts]
        page_base = rows // page_size * idx_page_bytes
        slot = rows % page_size
        q = np.asarray(idx_dst_ptrs, dtype=np.int64)[:, None]
        for which, width, offset in (
            (0, idx_value_bytes, 0),
            (1, idx_scale_bytes, page_size * idx_value_bytes),
        ):
            p = np.asarray([x[which] for x in idx_pack_ptrs], dtype=np.int64)[:, None]
            src_out.append((p + (seg_offset + istarts)[None, :] * width).ravel())
            dst_out.append((q + (page_base + offset + slot * width)[None, :]).ravel())
            len_out.append(
                np.broadcast_to(ilens * width, (q.shape[0], ilens.size)).ravel()
            )
    return (
        np.concatenate(src_out).tolist(),
        np.concatenate(dst_out).tolist(),
        np.concatenate(len_out).tolist(),
    )
