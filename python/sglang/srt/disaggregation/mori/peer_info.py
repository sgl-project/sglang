"""What a Mori prefill rank learns about a decode peer: its buffers, from
REGISTER, and per request where to write, from TRANSFER. The wire codecs
produce and consume these; handlers never see frames."""

from __future__ import annotations

import dataclasses
from typing import List, Optional, Tuple

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.common.peer import PeerLayout
from sglang.srt.disaggregation.mori.buffers import (
    BufferKeys,
    MoriBufferDesc,
    MoriBufferKey,
)


@dataclasses.dataclass
class TransferInfo:
    room: int
    endpoint: str
    dst_port: int
    engine_key: str
    dst_kv_indices: npt.NDArray[np.int32]
    dst_aux_index: int
    dst_state_indices: List[npt.NDArray[np.int32]]
    required_dst_info_num: int
    is_dummy: bool
    # Number of tokens decode already holds in its radix cache; prefill should
    # only send pages beyond this prefix. None means the receiver did not
    # populate this field (older receiver or radix-cache feature off) -> treat
    # as 0 (no prefix hit, full send) for backward compatibility.
    decode_prefix_len: Optional[int] = None


class KVArgsRegisterInfo(msgspec.Struct, frozen=True):
    """A REGISTER decoded from either wire version, before local layout checks."""

    endpoint: str
    dst_port: int
    keys: BufferKeys
    desc: MoriBufferDesc
    layout: PeerLayout
    # Legacy frame 7, which an older prefill parses as an int; unused by Mori
    # prefill and None under tv1, which does not carry it.
    gpu_id: Optional[int] = None

    @property
    def addr(self) -> Tuple[str, int]:
        return (self.endpoint, self.dst_port)

    @property
    def engine_key(self) -> str:
        return self.desc.engine_key

    @property
    def export_keys(self) -> List[MoriBufferKey]:
        """One key per MemoryDesc in desc, in the same order: KV, aux, then
        each state type's."""
        return self.keys.flat()
