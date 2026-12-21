"""What a Mooncake prefill rank learns about a decode peer: its buffers, from
REGISTER, and per request where to write, from TRANSFER. The wire codecs
produce and consume these; handlers never see frames."""

from __future__ import annotations

import dataclasses
from typing import List, Optional

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.common.staging_handler import (
    StagingRegisterInfo,
    StagingTransferInfo,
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
    # Note: always put the optional staging field at the final (it will be set through 'STAGING_RSP' pkg when needed)
    staging: Optional[StagingTransferInfo] = None


@dataclasses.dataclass
class KVArgsRegisterInfo:
    endpoint: str
    dst_port: int
    mooncake_session_id: str
    dst_kv_ptrs: list[int]
    dst_aux_ptrs: list[int]
    dst_state_data_ptrs: List[List[int]]  # parallel to state_types (same below)
    dst_tp_rank: int
    dst_attn_tp_size: int
    dst_kv_item_len: int
    # for mamba state different tp slice transfer
    dst_state_item_lens: List[List[int]]
    dst_state_dim_per_tensor: List[List[int]]
    dst_kv_layer_ids: List[int]
    dst_state_layer_ids: List[List[int]]
    dst_dcp_size: int = 1
    dst_dcp_rank: int = 0
    requires_dcp_relayout: bool = False
    dcp_token_item_lens: Optional[List[int]] = None
    dst_draft_rows_dcp_collapsed: bool = False
    dst_kv_item_lens: List[int] = dataclasses.field(default_factory=list)
    staging_base_ptr: int = 0
    staging_total_size: int = 0
    dst_aux_item_lens: Optional[List[int]] = None
    staging: Optional[StagingRegisterInfo] = None
    # The receiver's registered draft-entry count. None when the peer predates
    # the field; a PP>1 sender stage without a draft runner cannot derive the
    # host-backed/device-only boundary from its own registration.
    num_draft_entries: Optional[int] = None
    # Decode with a radix cache reuses draft KV beyond the sliding window;
    # a decode that does not say otherwise gets every draft page.
    dst_needs_full_draft_kv: bool = True
    # A decode that does not say otherwise token-shards its DCP DSA index-K.
    dst_dsa_index_k_replicated: bool = False
    has_elided_dst_kv: bool = dataclasses.field(init=False, compare=False)

    def __post_init__(self) -> None:
        self.has_elided_dst_kv = bool(
            self.dst_kv_item_lens and 0 in self.dst_kv_item_lens
        )
