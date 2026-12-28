"""What a Mooncake prefill rank learns about a decode peer: its buffers, from
REGISTER, and per request where to write, from TRANSFER. The wire codecs
produce and consume these; handlers never see frames."""

from __future__ import annotations

from typing import List, Optional, Tuple

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.base.conn import KVTransferDestination
from sglang.srt.disaggregation.common.peer import PeerLayout
from sglang.srt.disaggregation.common.staging_handler import (
    StagingTransferInfo,
)
from sglang.srt.disaggregation.mooncake.buffers import (
    PEER_STAGING_KEY,
    BufferKeys,
    MooncakeBufferDesc,
    MooncakeBufferKey,
)


class TransferInfo(msgspec.Struct):
    room: int
    endpoint: str
    dst_port: int
    mooncake_session_id: str
    dst_kv_indices: npt.NDArray[np.int32]
    dst_aux_index: int
    dst_state_indices: List[List[int]]  # parallel to receiver's state_types
    required_dst_info_num: int
    is_dummy: bool
    decode_prefix_len: Optional[int] = None
    dst_device_kv_indices: Optional[npt.NDArray[np.int32]] = None
    destination: KVTransferDestination = KVTransferDestination.DEVICE
    # Note: always put the optional staging field at the final (it will be set through 'STAGING_RSP' pkg when needed)
    staging: Optional[StagingTransferInfo] = None


class KVArgsRegisterInfo(msgspec.Struct, frozen=True):
    """A REGISTER decoded from either wire version, before local layout checks."""

    endpoint: str
    dst_port: int
    keys: BufferKeys
    desc: MooncakeBufferDesc
    layout: PeerLayout

    @property
    def addr(self) -> Tuple[str, int]:
        return (self.endpoint, self.dst_port)

    @property
    def session_id(self) -> str:
        return self.desc.session_id

    @property
    def has_staging(self) -> bool:
        return self.layout.staging_total_size > 0

    @property
    def export_keys(self) -> List[MooncakeBufferKey]:
        """One key per base in desc, in the same order: KV, aux, each state
        type's, staging ring (when present), then host KV (tv2)."""
        return (
            self.keys.flat()
            + ([PEER_STAGING_KEY] if self.has_staging else [])
            + list(self.keys.host_kv)
        )
