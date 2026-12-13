"""What a Mori prefill rank learns about a decode peer: its packed engine and
buffer descriptors, from REGISTER, and per request where to write, from
TRANSFER. The wire codecs produce and consume these; handlers never see
frames."""

from __future__ import annotations

import dataclasses
from typing import List, Optional

import numpy as np
import numpy.typing as npt

# A REGISTER frame decides how many descriptors and buffer keys this rank
# builds, so the counts it declares are bounded before they are materialized:
# one frame used to turn 26 MB on the wire into hundreds of MB of live objects.
MAX_REGISTRATION_DESCRIPTORS = 4096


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


@dataclasses.dataclass
class KVArgsRegisterInfo:
    endpoint: str
    dst_port: int
    engine_key: str
    engine_desc: bytes
    # mem_desc_blobs() returns Optional[bytes]; only state lists carry None
    # (for a zero-length buffer, which has no MemoryDesc).
    dst_kv_mem_descs: List[Optional[bytes]]
    dst_aux_mem_descs: List[Optional[bytes]]
    dst_state_mem_descs: List[List[Optional[bytes]]]
    gpu_id: int
    decode_tp_size: int
    decode_tp_rank: int
    dst_kv_item_len: int
    dst_state_item_lens: List[List[int]]
    dst_state_dim_per_tensor: List[List[int]]
    dst_dcp_size: int = 1
    dst_dcp_rank: int = 0
    dst_state_layer_ids: List[List[int]] = dataclasses.field(default_factory=list)
    dst_kv_layer_ids: List[int] = dataclasses.field(default_factory=list)
    requires_dcp_relayout: bool = False
    dcp_token_item_lens: Optional[List[int]] = None
