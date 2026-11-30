"""What a NIXL prefill holds about each decode registration."""

from __future__ import annotations

import json
import struct
from typing import List, Optional, Tuple

import msgspec

from sglang.srt.disaggregation.common.peer import Peer, PeerLayout
from sglang.srt.disaggregation.common.utils import pack_int_lists, unpack_int_lists
from sglang.srt.disaggregation.nixl.buffers import (
    PEER_STAGING_KEY,
    BufferKeys,
    NixlBufferKey,
    buffer_devices,
    normalize_kv_mem_kinds,
)
from sglang.srt.disaggregation.nixl.transport import (
    NixlBufferExport,
    NixlRemoteBuffers,
)


def _pack_kv_mem_kinds(kinds: List[str]) -> bytes:
    return ",".join(kinds).encode("ascii")


def _unpack_kv_mem_kinds(buf: bytes, expected_len: int) -> List[str]:
    if not buf:
        return ["VRAM"] * expected_len
    return normalize_kv_mem_kinds(buf.decode("ascii").split(","), expected_len)


def export_frames(
    export: NixlBufferExport, keys: BufferKeys
) -> Tuple[bytes, bytes, bytes, bytes, bytes, bytes, bytes]:
    """The registration frames that carry `export`, which covers `keys` in
    flat() order and then the staging ring if any: the agent name and metadata,
    the KV, aux and state base addresses, the staging ring's (empty without
    one), and the KV memory kinds."""
    num_keys = len(keys.flat())
    kv, aux, state = keys.unflatten(export.bases[:num_keys])
    staging = export.bases[num_keys:]
    return (
        export.agent_name.encode("ascii"),
        export.metadata,
        b"".join(struct.pack("Q", ptr) for ptr in kv),
        b"".join(struct.pack("Q", ptr) for ptr in aux),
        pack_int_lists(state, "Q"),
        struct.pack("Q", staging[0]) if staging else b"",
        _pack_kv_mem_kinds(export.mem_kinds[: len(kv)]),
    )


class NixlPeerLayout(PeerLayout, frozen=True):
    """PeerLayout plus the geometry only the NIXL send paths plan from."""

    # "VRAM" or "DRAM" per KV buffer; the export's KV devices derive from it.
    # A NIXL dlist holds one kind, so mixed kinds are planned as segments.
    dst_kv_mem_kinds: List[str] = []
    # KV slots per entry; None when the decode predates the field.
    dst_num_slots: Optional[int] = None
    # Bytes of each state tensor, parallel to the decode's state_types; empty
    # when the decode predates prepared state transfers.
    dst_state_data_lens: List[List[int]] = []
    # The decode's unified-memory layout marker; None without unified memory.
    dst_unified_layout: Optional[dict] = None


def _layout_from_zmq(msg: List[bytes], *, num_kv: int) -> NixlPeerLayout:
    kv_mem_kinds = (
        _unpack_kv_mem_kinds(msg[18], num_kv) if len(msg) > 18 else ["VRAM"] * num_kv
    )
    dst_kv_item_len = int(msg[12].decode("ascii"))
    dst_kv_item_lens = (
        list(struct.unpack(f"{len(msg[19]) // 8}Q", msg[19]))
        if len(msg) > 19 and msg[19] != b""
        else [dst_kv_item_len] * num_kv
    )
    if len(dst_kv_item_lens) != num_kv:
        raise ValueError(
            "dst_kv_item_lens length mismatch: "
            f"got {len(dst_kv_item_lens)}, expected {num_kv}"
        )
    return NixlPeerLayout(
        dst_tp_rank=int(msg[11].decode("ascii")),
        dst_attn_tp_size=int(msg[10].decode("ascii")),
        dst_kv_item_len=dst_kv_item_len,
        dst_state_item_lens=(
            unpack_int_lists(msg[13], "I") if len(msg) > 13 and len(msg[13]) > 0 else []
        ),
        dst_state_dim_per_tensor=(
            unpack_int_lists(msg[14], "I") if len(msg) > 14 and len(msg[14]) > 0 else []
        ),
        dst_kv_layer_ids=(
            list(struct.unpack(f"{len(msg[21]) // 4}I", msg[21]))
            if len(msg) > 21 and msg[21] != b""
            else []
        ),
        dst_state_layer_ids=(
            unpack_int_lists(msg[20], "I") if len(msg) > 20 and len(msg[20]) > 0 else []
        ),
        # msg[20:22] are the layer-id frames above; DCP trails them.
        dst_dcp_size=(
            int(msg[22].decode("ascii")) if len(msg) > 22 and msg[22] != b"" else 1
        ),
        dst_dcp_rank=(
            int(msg[23].decode("ascii")) if len(msg) > 23 and msg[23] != b"" else 0
        ),
        dst_draft_rows_dcp_collapsed=(len(msg) > 25 and msg[25] == b"1"),
        dst_kv_item_lens=dst_kv_item_lens,
        dst_aux_item_lens=(
            list(struct.unpack(f"{len(msg[7]) // 8}Q", msg[7])) if msg[7] else None
        ),
        staging_total_size=(
            int(msg[16].decode("ascii")) if len(msg) > 16 and msg[16] != b"" else 0
        ),
        dst_kv_mem_kinds=kv_mem_kinds,
        dst_num_slots=(
            int(msg[17].decode("ascii")) if len(msg) > 17 and msg[17] != b"" else None
        ),
        # Frame 24 is absent on decodes that predate prepared state transfers.
        dst_state_data_lens=(
            unpack_int_lists(msg[24], "Q") if len(msg) > 24 and len(msg[24]) > 0 else []
        ),
        dst_unified_layout=(json.loads(msg[26]) if len(msg) > 26 and msg[26] else None),
    )


class KVArgsRegisterInfo(msgspec.Struct, frozen=True):
    """A decode's registration message. Its frames interleave the transport's
    export with the layout; only this codec and export_frames split them."""

    # The name the decode's room messages carry: its NIXL agent name.
    name: str
    # The protocol's names for the decode's KV, aux and state buffers.
    keys: BufferKeys
    # Covers `keys` in flat() order, then the staging ring when has_staging.
    export: NixlBufferExport
    has_staging: bool
    # False for a state tensor the decode left unregistered (a zero pointer);
    # parallel to keys.state.
    state_registered: Tuple[Tuple[bool, ...], ...]
    layout: NixlPeerLayout

    @property
    def import_keys(self) -> List[NixlBufferKey]:
        """The names to import `export` under."""
        return self.keys.flat() + ([PEER_STAGING_KEY] if self.has_staging else [])

    @classmethod
    def from_zmq(cls, msg: List[bytes]) -> KVArgsRegisterInfo:
        kv_ptrs = list(struct.unpack(f"{len(msg[5]) // 8}Q", msg[5]))
        layout = _layout_from_zmq(msg, num_kv=len(kv_ptrs))
        ptrs = (
            kv_ptrs,
            list(struct.unpack(f"{len(msg[6]) // 8}Q", msg[6])),
            unpack_int_lists(msg[8], "Q") if len(msg) > 8 and msg[8] != b"" else [],
        )
        staging_base_ptr = (
            struct.unpack("Q", msg[15])[0] if len(msg) > 15 and len(msg[15]) == 8 else 0
        )
        gpu_id = int(msg[9].decode("ascii"))
        keys = BufferKeys.for_buffers(*ptrs)
        bases = dict(keys.pair(*ptrs))
        # The kinds and gpu_id frames together carry each buffer's device.
        devices = buffer_devices(
            keys=keys, kv_mem_kinds=layout.dst_kv_mem_kinds, gpu_id=gpu_id
        )
        if staging_base_ptr:
            bases[PEER_STAGING_KEY] = staging_base_ptr
            devices[PEER_STAGING_KEY] = gpu_id
        agent_name = msg[3].decode("ascii")
        return cls(
            name=agent_name,
            keys=keys,
            export=NixlBufferExport(
                agent_name=agent_name,
                metadata=msg[4],
                bases=list(bases.values()),
                devices=[devices[key] for key in bases],
            ),
            has_staging=bool(staging_base_ptr),
            state_registered=tuple(
                tuple(ptr != 0 for ptr in tensors) for tensors in ptrs[2]
            ),
            layout=layout,
        )


class KVXferPreparedSegment(msgspec.Struct, frozen=True):
    """A run of KV entries of one (source, destination) memory kind and the
    dlists prepared for it."""

    start: int
    end: int
    src_layout: str
    dst_layout: str
    dst_num_slots: int


class NixlPeer(Peer, frozen=True, eq=False):
    """A NIXL decode registration; `name` is its agent name."""

    # None for a registration rejected before import: NIXL loads no agent for it.
    remote: Optional[NixlRemoteBuffers]
    layout: NixlPeerLayout
    keys: BufferKeys
    # The registration exported a staging ring under PEER_STAGING_KEY.
    has_staging: bool
    # False for a state tensor the decode left unregistered; parallel to
    # keys.state.
    state_registered: Tuple[Tuple[bool, ...], ...]
    # Decided at registration. dcp_token_item_lens is planned later, with the
    # KV dlists, and stays None for a rejected peer or one with no KV entry.
    needs_dcp_relayout: bool
    # Planned with the KV dlists; None when that path does not apply.
    dcp_dst_region_indices: Optional[List[int]] = None
    dst_homogeneous_mem_kind: Optional[str] = None
    kv_xfer_segments: Optional[List[KVXferPreparedSegment]] = None

    @property
    def requires_dcp_relayout(self) -> bool:
        return self.needs_dcp_relayout
