"""The part of a backend's first Transport Ver that every backend shares:
which body each shared message type carries, the REGISTER buffer counts, the
TRANSFER blobs, and the conversions from the versioned staging bodies to the
structs the staging handlers take. A backend binds these bodies to its own
Transport Ver and adds its REGISTER export and any message only it sends.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Tuple, Type

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.common.header import MsgType
from sglang.srt.disaggregation.common.messages import (
    AbortAck,
    AbortNotification,
    AuxData,
    Bootstrap,
    ChunkReady,
    Inbound,
    KvStatus,
    StagingReq,
    StagingRsp,
    Watermark,
    WireAuxData,
    WireChunkReady,
    WireError,
    WireRegister,
    WireStagingReq,
    WireStagingRsp,
    WireTransfer,
    WireWatermark,
    int32_blob,
)

# Changing any of these bodies changes the wire of every backend that binds them.
SHARED_BODY_TYPES: Dict[MsgType, Type[msgspec.Struct]] = {
    MsgType.REGISTER: WireRegister,
    MsgType.TRANSFER: WireTransfer,
    MsgType.KV_STATUS: KvStatus,
    MsgType.ABORT: AbortNotification,
    MsgType.ABORT_ACK: AbortAck,
    MsgType.CHUNK_READY: WireChunkReady,
    MsgType.STAGING_REQ: WireStagingReq,
    MsgType.STAGING_RSP: WireStagingRsp,
    MsgType.WATERMARK: WireWatermark,
    MsgType.BOOTSTRAP: Bootstrap,
}


def shared_bodies(
    transport_ver: int,
    *,
    transfer: Type[msgspec.Struct] = WireTransfer,
    abort: Type[msgspec.Struct] = AbortNotification,
) -> Dict[Tuple[MsgType, int], Type[msgspec.Struct]]:
    """The shared bodies, keyed as a backend's ``wire_bodies`` is. A Transport
    Ver that carries the room's prompt fingerprint passes its TRANSFER and
    ABORT bodies."""
    bodies = {
        **SHARED_BODY_TYPES,
        MsgType.TRANSFER: transfer,
        MsgType.ABORT: abort,
    }
    return {(t, transport_ver): body for t, body in bodies.items()}


# ======== REGISTER ========


class RegisterBases(NamedTuple):
    """A REGISTER export's buffer bases, split by the WireRegister's counts."""

    kv: List[int]
    aux: List[int]
    state: List[List[int]]
    # 0 when the decode rank registers no staging buffer.
    staging: int


def split_register_bases(register: WireRegister, bases: List[int]) -> RegisterBases:
    """Raises WireError when ``bases`` does not match the counts."""
    counts = [
        register.num_kv_buffers,
        register.num_aux_buffers,
        *register.num_state_buffers,
    ]
    if min(counts) < 0:
        raise WireError(f"REGISTER has a negative buffer count: {counts}")
    # A negative size would still read as staging where the handlers test != 0.
    if register.staging_total_size < 0:
        raise WireError(
            f"REGISTER has a negative staging size: {register.staging_total_size}"
        )
    has_staging = register.staging_total_size > 0
    expected = sum(counts) + has_staging
    if len(bases) != expected:
        raise WireError(
            f"REGISTER exports {len(bases)} buffers, its counts say {expected}"
        )
    num_kv, num_aux = register.num_kv_buffers, register.num_aux_buffers
    i = num_kv + num_aux
    state = []
    for n in register.num_state_buffers:
        state.append(list(bases[i : i + n]))
        i += n
    return RegisterBases(
        kv=list(bases[:num_kv]),
        aux=list(bases[num_kv : num_kv + num_aux]),
        state=state,
        staging=bases[i] if has_staging else 0,
    )


# ======== TRANSFER ========


def encode_transfer(
    *,
    room: int,
    host: str,
    port: int,
    kv_indices: npt.NDArray[np.int32],
    aux_index: Optional[int],
    state_indices: Optional[List],
    required_dst_info_num: int,
    decode_prefix_len: Optional[int],
    is_dummy: bool,
    device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
    prompt_fingerprint: Optional[str] = None,
    body_type: Type[WireTransfer] = WireTransfer,
) -> Tuple[WireTransfer, List[bytes]]:
    """The TRANSFER body and the blobs it references. ``body_type`` is the
    TRANSFER body of the negotiated Transport Ver; when it is not the base
    body, it also carries the room's prompt fingerprint."""
    prefix_len = decode_prefix_len or 0
    fingerprint = (
        {} if body_type is WireTransfer else {"prompt_fingerprint": prompt_fingerprint}
    )
    if is_dummy:
        return (
            body_type(
                room=room,
                host=host,
                port=port,
                required_dst_info_num=required_dst_info_num,
                is_dummy=True,
                decode_prefix_len=prefix_len,
                **fingerprint,
            ),
            [],
        )
    blobs = [int32_blob(kv_indices)]
    # A state component the decode has no indices for travels as an empty blob.
    blobs.extend(
        int32_blob([] if indices is None else indices)
        for indices in state_indices or []
    )
    state_refs = list(range(1, len(blobs)))
    device_ref = None
    if device_kv_indices is not None:
        device_ref = len(blobs)
        blobs.append(int32_blob(device_kv_indices))
    return (
        body_type(
            room=room,
            host=host,
            port=port,
            required_dst_info_num=required_dst_info_num,
            is_dummy=False,
            kv_indices=0,
            aux_index=aux_index,
            state_indices=state_refs,
            decode_prefix_len=prefix_len,
            device_kv_indices=device_ref,
            **fingerprint,
        ),
        blobs,
    )


class TransferIndices(NamedTuple):
    """Where a TRANSFER writes; empty, with no aux index, on a dummy rank."""

    kv: npt.NDArray[np.int32]
    aux: Optional[int]
    state: List[npt.NDArray[np.int32]]
    device_kv: Optional[npt.NDArray[np.int32]]


def parse_transfer_indices(inbound: Inbound) -> TransferIndices:
    """Raises WireError when a non-dummy TRANSFER lacks its KV or aux index."""
    transfer: WireTransfer = inbound.body
    if transfer.is_dummy:
        return TransferIndices(
            kv=np.array([], dtype=np.int32), aux=None, state=[], device_kv=None
        )
    if transfer.kv_indices is None or transfer.aux_index is None:
        raise WireError(
            f"TRANSFER for bootstrap_room {transfer.room} is not dummy "
            "but has no KV indices or aux index"
        )
    return TransferIndices(
        kv=inbound.int32s(transfer.kv_indices),
        aux=transfer.aux_index,
        state=[inbound.int32s(ref) for ref in transfer.state_indices],
        device_kv=(
            None
            if transfer.device_kv_indices is None
            else inbound.int32s(transfer.device_kv_indices)
        ),
    )


# ======== staging ========
# The staging handlers key a decode rank by the prefill's transport key for it,
# which versioned bodies replace by the decode rank's address.


def staging_to_prefill(body, *, peer_key: str):
    """A versioned STAGING_RSP or WATERMARK as its handler takes it."""
    if isinstance(body, WireWatermark):
        return Watermark(round=body.round, tail=body.tail, session_id=peer_key)
    return StagingRsp(
        room=body.room,
        chunk_idx=body.chunk_idx,
        offset=body.offset,
        round=body.round,
        end=body.end,
        session_id=peer_key,
    )


def staging_to_decode(body):
    """A versioned CHUNK_READY or STAGING_REQ as its handler takes it; any other
    body is returned unchanged."""
    if isinstance(body, WireChunkReady):
        # The fan-in only counts writers, so the legacy writer key is unused.
        return ChunkReady(
            room=body.room,
            chunk_idx=body.chunk_idx,
            page_start=body.page_start,
            num_pages=body.num_pages,
            writer_id="",
            prefill_rank=body.prefill_rank,
        )
    if isinstance(body, WireStagingReq):
        # Decode only echoes the legacy key; its versioned replies carry its
        # own address instead.
        return StagingReq(
            room=body.room,
            chunk_idx=body.chunk_idx,
            num_pages=body.num_pages,
            session_id="",
            pp_rank=body.pp_rank,
        )
    return body


# ======== AUX_DATA ========


def encode_aux_data(aux: AuxData) -> Tuple[WireAuxData, List[bytes]]:
    """Unlike legacy, no length frame: the blob frame carries the length."""
    return (
        WireAuxData(
            room=aux.room,
            buffer_index=aux.buffer_index,
            aux_index=aux.aux_index,
            data=0,
        ),
        [aux.data],
    )


def parse_aux_data(inbound: Inbound) -> AuxData:
    body: WireAuxData = inbound.body
    return AuxData(
        room=body.room,
        buffer_index=body.buffer_index,
        aux_index=body.aux_index,
        data=inbound.blob(body.data),
    )
