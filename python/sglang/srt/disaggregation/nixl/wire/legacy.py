"""NIXL's legacy (pre-negotiation) REGISTER, TRANSFER and KV_STATUS frames.

Frozen: build and parse them byte for byte as releases before the versioned
wire format did. Parsers return what the handlers use (KVArgsRegisterInfo,
TransferInfo); encoders take the sender's values.
"""

from __future__ import annotations

import json
import struct
from typing import Callable, List, Optional, Sequence, Union

import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common.legacy import (
    ABORT_ACK_TAG,
    ABORT_TAG,
    CHUNK_READY_TAG,
    STAGING_REQ_TAG,
    STAGING_RSP_TAG,
    WATERMARK_TAG,
)
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    ChunkReady,
    KvStatus,
    StagingReq,
    StagingRsp,
    Watermark,
    WireError,
)
from sglang.srt.disaggregation.common.utils import pack_int_lists, unpack_int_lists
from sglang.srt.disaggregation.nixl.buffers import (
    BufferKeys,
    NixlBufferDesc,
    buffer_devices,
)
from sglang.srt.disaggregation.nixl.peer import NixlPeerLayout
from sglang.srt.disaggregation.nixl.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
    normalize_kv_mem_kinds,
)

# Frame 0 of every REGISTER and TRANSFER.
GUARD = b"NixlMsgGuard"
KV_STATUS_TAG = b"KV_STATUS"
# Where a TRANSFER carries its room, after GUARD.
_REGISTER_ROOM = b"None"


def _pack_u64s(values: Sequence[int]) -> bytes:
    return struct.pack(f"{len(values)}Q", *values)


def _unpack_u64s(buf: bytes) -> List[int]:
    return list(struct.unpack(f"{len(buf) // 8}Q", buf))


def _ascii(value) -> bytes:
    return str(value).encode("ascii")


def _has(msg: List[bytes], index: int) -> bool:
    return len(msg) > index and msg[index] != b""


def _pack_kv_mem_kinds(kinds: List[str]) -> bytes:
    return ",".join(kinds).encode("ascii")


def _unpack_kv_mem_kinds(buf: bytes, expected_len: int) -> List[str]:
    if not buf:
        return ["VRAM"] * expected_len
    return normalize_kv_mem_kinds(buf.decode("ascii").split(","), expected_len)


# ======== REGISTER ========


def encode_register(
    registration: KVArgsRegisterInfo, *, has_staging: Optional[bool] = None
) -> List[bytes]:
    """The decode rank's own registration, as REGISTER frames. The staging
    frames go out whenever the decode has a staging allocator, even an empty one."""
    layout = registration.layout
    if layout.dcp_interleave != 1:
        raise ValueError("Page-interleaved DCP requires NIXL transport version 3")
    if layout.staging_total_size < 0:
        raise ValueError(
            f"REGISTER has a negative staging size: {layout.staging_total_size}"
        )
    staging = registration.has_staging
    bases = registration.desc.bases
    if len(registration.desc.devices) != len(bases):
        raise ValueError(
            f"REGISTER exports {len(bases)} bases and "
            f"{len(registration.desc.devices)} devices"
        )
    if staging:
        if not bases:
            raise ValueError("Staging registration has no exported buffers")
        kv, aux, state = registration.keys.unflatten(bases[:-1])
        staging_base_ptr = bases[-1]
    else:
        kv, aux, state = registration.keys.unflatten(bases)
        staging_base_ptr = 0
    if has_staging is None:
        has_staging = staging
    frames = [
        GUARD,
        _REGISTER_ROOM,
        registration.endpoint.encode("ascii"),
        _ascii(registration.dst_port),
        registration.agent_name.encode("ascii"),
        registration.desc.metadata,
        _pack_u64s(kv),
        _pack_u64s(aux),
        # Always sent, empty unless the decode exchanges aux item lengths.
        b"" if layout.aux_item_lens is None else _pack_u64s(layout.aux_item_lens),
        pack_int_lists(state, "Q"),
        _ascii(registration.gpu_id),
        _ascii(layout.attn_tp_size),
        _ascii(layout.tp_rank),
        _ascii(layout.kv_item_len),
        pack_int_lists(layout.state_item_lens, "I"),
        pack_int_lists(layout.state_dim_per_tensor, "I"),
        struct.pack("Q", staging_base_ptr) if has_staging else b"",
        _ascii(layout.staging_total_size) if has_staging else b"",
        _ascii(layout.num_slots),
        _pack_kv_mem_kinds(layout.kv_mem_kinds),
        _pack_u64s(layout.kv_item_lens),
        pack_int_lists(layout.state_layer_ids, "I"),
        struct.pack(f"{len(layout.kv_layer_ids)}I", *layout.kv_layer_ids),
        _ascii(layout.dcp_size),
        _ascii(layout.dcp_rank),
        pack_int_lists(layout.state_data_lens, "Q"),
        b"1" if layout.draft_rows_dcp_collapsed else b"0",
    ]
    # Sent only by a unified-memory decode; its absence marks the other kind.
    if layout.unified_layout is not None:
        frames.append(json.dumps(layout.unified_layout).encode("ascii"))
    if layout.dsa_kv_format is not None:
        if layout.unified_layout is None:
            frames.append(b"")  # Reserve the unified-layout frame.
        frames.append(b"")  # Frame 27 is reserved.
        frames.append(layout.dsa_kv_format.encode("ascii"))
    return frames


def parse_register(msg: List[bytes]) -> KVArgsRegisterInfo:
    """``msg`` is a REGISTER after GUARD. Frames appended after the first
    release parse as absent from an older peer."""
    dst_kv_ptrs = _unpack_u64s(msg[5])
    dst_kv_item_len = int(msg[12].decode("ascii"))
    dst_kv_item_lens = (
        _unpack_u64s(msg[19]) if _has(msg, 19) else [dst_kv_item_len] * len(dst_kv_ptrs)
    )
    if len(dst_kv_item_lens) != len(dst_kv_ptrs):
        raise ValueError(
            "dst_kv_item_lens length mismatch: "
            f"got {len(dst_kv_item_lens)}, expected {len(dst_kv_ptrs)}"
        )
    kv_mem_kinds = (
        _unpack_kv_mem_kinds(msg[18], len(dst_kv_ptrs))
        if len(msg) > 18
        else ["VRAM"] * len(dst_kv_ptrs)
    )
    dst_aux_ptrs = _unpack_u64s(msg[6])
    dst_state_data_ptrs = unpack_int_lists(msg[8], "Q") if _has(msg, 8) else []
    gpu_id = int(msg[9].decode("ascii"))
    staging_base_ptr = (
        struct.unpack("Q", msg[15])[0] if len(msg) > 15 and len(msg[15]) == 8 else 0
    )
    staging_total_size = int(msg[16].decode("ascii")) if _has(msg, 16) else 0
    has_staging = staging_total_size > 0
    keys = BufferKeys.for_buffers(dst_kv_ptrs, dst_aux_ptrs, dst_state_data_ptrs)
    bases = [*dst_kv_ptrs, *dst_aux_ptrs]
    for ptrs in dst_state_data_ptrs:
        bases.extend(ptrs)
    if has_staging:
        bases.append(staging_base_ptr)
    devices = buffer_devices(
        keys=keys,
        kv_mem_kinds=kv_mem_kinds,
        gpu_id=gpu_id,
        has_staging=has_staging,
    )
    return KVArgsRegisterInfo(
        endpoint=msg[1].decode("ascii"),
        dst_port=int(msg[2].decode("ascii")),
        gpu_id=gpu_id,
        keys=keys,
        desc=NixlBufferDesc(
            agent_name=msg[3].decode("ascii"),
            metadata=msg[4],
            bases=bases,
            devices=devices,
        ),
        layout=NixlPeerLayout(
            attn_tp_size=int(msg[10].decode("ascii")),
            tp_rank=int(msg[11].decode("ascii")),
            kv_item_len=dst_kv_item_len,
            kv_item_lens=dst_kv_item_lens,
            aux_item_lens=_unpack_u64s(msg[7]) if msg[7] else None,
            kv_layer_ids=(
                list(struct.unpack(f"{len(msg[21]) // 4}I", msg[21]))
                if _has(msg, 21)
                else []
            ),
            dcp_size=int(msg[22].decode("ascii")) if _has(msg, 22) else 1,
            dcp_rank=int(msg[23].decode("ascii")) if _has(msg, 23) else 0,
            draft_rows_dcp_collapsed=len(msg) > 25 and msg[25] == b"1",
            state_item_lens=unpack_int_lists(msg[13], "I") if _has(msg, 13) else [],
            state_dim_per_tensor=(
                unpack_int_lists(msg[14], "I") if _has(msg, 14) else []
            ),
            state_layer_ids=unpack_int_lists(msg[20], "I") if _has(msg, 20) else [],
            staging_total_size=staging_total_size,
            kv_mem_kinds=kv_mem_kinds,
            num_slots=int(msg[17].decode("ascii")) if _has(msg, 17) else None,
            # Absent on decodes that predate prepared state transfers.
            state_data_lens=unpack_int_lists(msg[24], "Q") if _has(msg, 24) else [],
            unified_layout=json.loads(msg[26]) if _has(msg, 26) else None,
            dsa_kv_format=msg[28].decode("ascii") if _has(msg, 28) else None,
        ),
    )


# ======== TRANSFER ========


def encode_transfer(
    *,
    room: int,
    host: str,
    port: int,
    agent_name: str,
    kv_indices: npt.NDArray[np.int32],
    aux_index: Optional[int],
    state_indices: Optional[List],
    required_dst_info_num: int,
    decode_prefix_len: Optional[int],
    is_dummy: bool,
) -> List[bytes]:
    packed_state_indices = (
        pack_int_lists([[] if idx is None else idx for idx in state_indices], "i")
        if not is_dummy and state_indices is not None
        else b""
    )
    return [
        GUARD,
        _ascii(room),
        host.encode("ascii"),
        _ascii(port),
        agent_name.encode("ascii"),
        b"" if is_dummy else kv_indices.tobytes(),
        _ascii(aux_index),
        _ascii(required_dst_info_num),
        packed_state_indices,
        _ascii(decode_prefix_len or 0),
        _ascii(int(is_dummy)),
    ]


def parse_transfer(msg: List[bytes]) -> TransferInfo:
    """``msg`` is a TRANSFER after GUARD."""
    dst_kv_indices = np.frombuffer(msg[4], dtype=np.int32)
    decode_prefix_len = int(msg[8].decode("ascii")) if _has(msg, 8) else None
    if _has(msg, 9):
        is_dummy = bool(int(msg[9].decode("ascii")))
    else:
        # A decode that predates the dummy flag: an empty transfer is dummy
        # unless a radix-cache full hit emptied it, which still needs aux/state.
        is_dummy = dst_kv_indices.size == 0 and not decode_prefix_len
    return TransferInfo(
        room=int(msg[0].decode("ascii")),
        endpoint=msg[1].decode("ascii"),
        dst_port=int(msg[2].decode("ascii")),
        agent_name=msg[3].decode("ascii"),
        dst_kv_indices=dst_kv_indices,
        dst_aux_index=int(msg[5].decode("ascii")),
        required_dst_info_num=int(msg[6].decode("ascii")),
        dst_state_indices=unpack_int_lists(msg[7], "i") if _has(msg, 7) else [],
        decode_prefix_len=decode_prefix_len,
        is_dummy=is_dummy,
    )


# ======== dispatch ========


PrefillInbound = Union[
    Watermark, StagingRsp, AbortNotification, KVArgsRegisterInfo, TransferInfo
]
DecodeInbound = Union[ChunkReady, StagingReq, AbortAck, KvStatus]


def register_agent_name(msg: List[bytes]) -> Optional[str]:
    """Identify the sender of a malformed REGISTER from its intact header."""
    if len(msg) > 4 and msg[0] == GUARD and msg[1] == _REGISTER_ROOM:
        name = msg[4]
        if name and name.isascii():
            return name.decode("ascii")
    return None


def parse_to_prefill(
    msg: List[bytes], *, accept_staging: bool
) -> Optional[PrefillInbound]:
    """A legacy message to a prefill rank, or None when it is to be dropped.
    Raises ValueError on a frame that does not parse: WireError for an unknown
    tag or a truncated or misaligned frame."""
    try:
        return _parse_to_prefill(msg, accept_staging=accept_staging)
    except (IndexError, struct.error) as e:
        raise WireError(f"truncated or misaligned frame: {e}") from e


def _parse_to_prefill(
    msg: List[bytes], *, accept_staging: bool
) -> Optional[PrefillInbound]:
    tag = msg[0]
    if tag in (WATERMARK_TAG, STAGING_RSP_TAG):
        if not accept_staging:
            return None
        if tag == WATERMARK_TAG:
            return legacy.parse_watermark(msg)
        return legacy.parse_staging_rsp(msg)
    if tag == ABORT_TAG:
        return legacy.parse_abort(msg)
    if tag != GUARD:
        raise WireError(f"unexpected message tag {tag[:20]!r}")
    payload = msg[1:]
    if payload[0] == _REGISTER_ROOM:
        return parse_register(payload)
    return parse_transfer(payload)


def parse_to_decode(
    msg: List[bytes],
    *,
    accept_staging: bool,
    accept_abort_ack: bool,
    parse_kv_status: Callable[[List[bytes]], Optional[KvStatus]],
) -> Optional[DecodeInbound]:
    """A legacy message to a decode rank, or None when it is to be dropped.
    Raises ValueError on a frame that does not parse: WireError for an unknown
    tag or a truncated or misaligned frame."""
    try:
        return _parse_to_decode(
            msg,
            accept_staging=accept_staging,
            accept_abort_ack=accept_abort_ack,
            parse_kv_status=parse_kv_status,
        )
    except (IndexError, struct.error) as e:
        raise WireError(f"truncated or misaligned frame: {e}") from e


def _parse_to_decode(
    msg: List[bytes],
    *,
    accept_staging: bool,
    accept_abort_ack: bool,
    parse_kv_status: Callable[[List[bytes]], Optional[KvStatus]],
) -> Optional[DecodeInbound]:
    tag = msg[0]
    if tag == CHUNK_READY_TAG:
        return legacy.parse_chunk_ready(msg)
    if tag == STAGING_REQ_TAG:
        if not accept_staging:
            return None
        return legacy.parse_staging_req(msg)
    if tag == ABORT_ACK_TAG:
        if not accept_abort_ack:
            return None
        return legacy.parse_abort_ack(msg)
    if tag == KV_STATUS_TAG:
        return parse_kv_status(msg)
    raise WireError(f"unexpected message tag {tag[:20]!r}")
