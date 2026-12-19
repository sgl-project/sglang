"""What a NIXL prefill rank learns about a decode peer: its buffers, from
REGISTER, and per request where to write, from TRANSFER. The wire codecs
produce and consume these; handlers never see frames."""

from __future__ import annotations

import dataclasses
from typing import Annotated, List, Literal, Optional, TypedDict

import msgspec
import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.common.messages import WireError
from sglang.srt.disaggregation.common.staging_handler import StagingTransferInfo

KV_MEM_KINDS = {"VRAM", "DRAM"}


class ShmDescriptor(TypedDict):
    version: Literal[1]
    host: Annotated[list[str], msgspec.Meta(min_length=2, max_length=2)]
    endpoint: Annotated[str, msgspec.Meta(min_length=1)]
    token: Annotated[str, msgspec.Meta(pattern="^[0-9a-f]{64}$")]
    size: Annotated[int, msgspec.Meta(gt=0)]
    offsets: list[int]
    lengths: list[int]
    items: Annotated[list[int], msgspec.Meta(min_length=1)]


def validate_shm_regions(
    descriptor: ShmDescriptor, item_lens: Optional[List[int]] = None
) -> None:
    offsets, lengths, items = (
        descriptor["offsets"],
        descriptor["lengths"],
        descriptor["items"],
    )
    if (
        not items
        or (item_lens is not None and items != item_lens)
        or not (len(offsets) == len(lengths) == len(items))
    ):
        raise WireError("Invalid SHM region geometry")
    # Check intervals in address order without changing the layer order.
    end = 0
    for offset, length, item in sorted(zip(offsets, lengths, items)):
        if (
            offset < end
            or not 0 < item <= length
            or offset + length > descriptor["size"]
        ):
            raise WireError("Invalid SHM region geometry")
        end = offset + length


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


class KVXferPreparedSegment(msgspec.Struct, frozen=True):
    start: int
    end: int
    src_layout: str
    dst_layout: str
    dst_num_slots: int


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
    # Populated via STAGING_RSP.
    staging: Optional[StagingTransferInfo] = None


@dataclasses.dataclass
class KVArgsRegisterInfo:
    """A decode rank's buffers and layout, from its REGISTER. Prefill itself
    fills requires_dcp_relayout, the dcp_* fields, dst_homogeneous_mem_kind,
    kv_xfer_segments and layout_error while preparing transfers."""

    room: str
    endpoint: str
    dst_port: int
    agent_name: str
    agent_metadata: bytes
    dst_kv_ptrs: list[int]
    dst_kv_mem_kinds: list[str]
    dst_aux_ptrs: list[int]
    dst_state_data_ptrs: List[List[int]]
    gpu_id: int
    decode_tp_size: int
    decode_tp_rank: int
    dst_kv_item_len: int
    dst_kv_item_lens: list[int]
    dst_kv_layer_ids: list[int] = dataclasses.field(default_factory=list)
    dst_dcp_size: int = 1
    dst_dcp_rank: int = 0
    requires_dcp_relayout: bool = False
    dcp_token_item_lens: Optional[List[int]] = None
    dcp_dst_region_indices: Optional[List[int]] = None
    dst_draft_rows_dcp_collapsed: bool = False
    dst_num_slots: Optional[int] = None
    dst_state_item_lens: List[List[int]] = dataclasses.field(default_factory=list)
    dst_state_dim_per_tensor: List[List[int]] = dataclasses.field(default_factory=list)
    dst_state_layer_ids: List[List[int]] = dataclasses.field(default_factory=list)
    dst_homogeneous_mem_kind: Optional[str] = None
    kv_xfer_segments: Optional[List[KVXferPreparedSegment]] = None
    staging_base_ptr: int = 0
    staging_total_size: int = 0
    dst_state_data_lens: List[List[int]] = dataclasses.field(default_factory=list)
    dst_aux_item_lens: Optional[List[int]] = None
    dst_unified_layout: Optional[dict] = None
    layout_error: Optional[str] = None
    shm_descriptor: Optional[ShmDescriptor] = None
    dst_dsa_kv_format: Optional[str] = None
