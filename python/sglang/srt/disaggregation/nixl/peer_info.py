"""What a NIXL prefill rank learns about a decode peer: its buffers, from
REGISTER, and per request where to write, from TRANSFER. The wire codecs
produce and consume these; handlers never see frames."""

from __future__ import annotations

from typing import List, Optional, Tuple

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.common.staging_handler import StagingTransferInfo
from sglang.srt.disaggregation.nixl.buffers import (
    PEER_STAGING_KEY,
    BufferKeys,
    NixlBufferDesc,
    NixlBufferKey,
)
from sglang.srt.disaggregation.nixl.peer import NixlPeerLayout

KV_MEM_KINDS = {"VRAM", "DRAM"}


def normalize_kv_mem_kinds(kinds: Optional[List[str]], expected_len: int) -> List[str]:
    if kinds is None:
        return ["VRAM"] * expected_len
    kinds = [str(kind) for kind in kinds]
    if len(kinds) != expected_len:
        raise ValueError(
            f"kv_data_mem_kinds length mismatch: got {len(kinds)}, "
            f"expected {expected_len}"
        )
    invalid = sorted(set(kinds) - KV_MEM_KINDS)
    if invalid:
        raise ValueError(f"Unsupported NIXL KV memory kind(s): {invalid}")
    return kinds


class TransferInfo(msgspec.Struct):
    """Where a decode rank wants one request's KV written, from its TRANSFER."""

    room: int
    endpoint: str
    dst_port: int
    agent_name: str
    dst_kv_indices: npt.NDArray[np.int32]
    dst_aux_index: int
    required_dst_info_num: int
    dst_state_indices: List[List[int]]
    decode_prefix_len: Optional[int] = None  # for decode radix cache
    is_dummy: bool = False
    # Prompt fingerprint of the transfer's request (Transport Ver 3+ only).
    prompt_fingerprint: Optional[str] = None
    # Populated via STAGING_RSP.
    staging: Optional[StagingTransferInfo] = None


class KVArgsRegisterInfo(msgspec.Struct, frozen=True):
    """A REGISTER decoded from either wire version, before local layout checks."""

    endpoint: str
    dst_port: int
    gpu_id: int
    keys: BufferKeys
    desc: NixlBufferDesc
    layout: NixlPeerLayout

    @property
    def addr(self) -> Tuple[str, int]:
        return (self.endpoint, self.dst_port)

    @property
    def agent_name(self) -> str:
        return self.desc.agent_name

    @property
    def has_staging(self) -> bool:
        return self.layout.staging_total_size > 0

    @property
    def export_keys(self) -> List[NixlBufferKey]:
        """One key per base in desc, in the same order: KV, aux, each state
        type's, then the staging ring when the decode has one."""
        return self.keys.flat() + ([PEER_STAGING_KEY] if self.has_staging else [])

    @property
    def state_registered(self) -> Tuple[Tuple[bool, ...], ...]:
        bases = self.desc.bases[:-1] if self.has_staging else self.desc.bases
        _, _, state = self.keys.unflatten(bases)
        return tuple(tuple(ptr != 0 for ptr in ptrs) for ptrs in state)
