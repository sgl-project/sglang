from __future__ import annotations

import dataclasses
import enum
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from sglang.srt.server_args import ServerArgs

if TYPE_CHECKING:
    from sglang.srt.disaggregation.common.bootstrap import DecodeHandshake
    from sglang.srt.disaggregation.mode import DisaggregationMode


class StateType(str, enum.Enum):
    MAMBA = "mamba"
    QSA_PENDING = "qsa_pending"
    QSA_COMPRESSED = "qsa_compressed"
    # A window sub-pool's trailing pages; a unified pool registers one entry
    # per window, told apart by its sub-pool.
    SWA = "swa"
    DSA = "dsa"
    # DSA kpool-compress tail: one per-request ring row. The indices encode
    # only the live subrange of that row for the current open pool.
    DSA_TAIL = "dsa_tail"
    MINIMAX_INDEX_K = "minimax_index_k"
    MINIMAX_DENSE_KV = "minimax_dense_kv"
    # DeepSeek-V4 unified_kv SWA ring: addressed per-row by ring slot
    # (req_pool_idx * ring_stride + pos % ring_stride), needs its own component.
    SWA_RING = "swa_ring"
    # DFLASH draft KV ring: one item per ring row, the last window in position
    # order; row 0 marks a position a rank does not own under DCP.
    DRAFT_RING = "draft_ring"
    CORRECTOR_RING = "corrector_ring"
    # DeepSeek-V4 request-scoped compression state; preserve the legacy wire value.
    DSV4_REQUEST_STATE = "c128_state"
    # DeepSeek-V4 compressed KV pages on NPU.
    DSV4_C128 = "dsv4_c128"
    # One item per request row (req_pool_idx), sent row to row: the DeepSeek-V4
    # DSpark draft's SWA valid-from, and the DFLASH draft KV ring's and
    # corrector window's floors.
    REQUEST_ROW = "request_row"
    # A block-scaled KV dtype keeps its per-block scales in buffers parallel to
    # K/V, one component per sub-pool so each carries the index payload of the
    # KV it describes (whole sequence for full attention, window for SWA).
    BLOCK_SCALE = "block_scale"
    BLOCK_SCALE_SWA = "block_scale_swa"
    # The KV canary's label rows (`--kv-canary`), one component per band, each
    # carrying the index payload of the KV it labels as the block scales do.
    # Rows have no K/V halves: entries pair flat, by position.
    KV_CANARY = "kv_canary"
    KV_CANARY_SWA = "kv_canary_swa"


KV_CANARY_STATE_TYPES = frozenset((StateType.KV_CANARY, StateType.KV_CANARY_SWA))


@dataclasses.dataclass
class KVTransferMetric:
    # Backends that cannot isolate transfer latency can leave this as None.
    transfer_latency_s: Optional[float] = None
    # Backends that cannot isolate allocation wait latency can leave this as None.
    alloc_latency_s: Optional[float] = None
    transfer_total_bytes: Optional[int] = None


class KVTransferDestination(str, enum.Enum):
    DEVICE = "device"
    HOST = "host"


class KVArgs:
    engine_rank: int
    kv_data_ptrs: List[int]
    kv_data_lens: List[int]
    kv_item_lens: List[int]
    kv_layer_ids: List[int]
    kv_cache_dtype_str: str
    # KV byte layout both PD roles must share; None for pools with only one.
    kv_layout: Optional[str] = None
    # Target DSA latent row encoding, independent of padding between host pages.
    dsa_kv_format: Optional[str] = None
    watermark_policy: Optional[str] = None
    host_kv_data_ptrs: Optional[List[int]] = None
    host_kv_data_lens: Optional[List[int]] = None
    host_kv_item_lens: Optional[List[int]] = None
    host_state_data_ptrs: Optional[List[List[int]]] = None
    host_state_data_lens: Optional[List[List[int]]] = None
    host_state_item_lens: Optional[List[List[int]]] = None
    aux_data_ptrs: List[int]
    aux_data_lens: List[int]
    aux_item_lens: List[int]
    state_types: List[StateType]
    # The sub-pool each state entry carries, parallel to state_types: entries
    # of one state type (every window travels as SWA) are told apart by it.
    state_sub_pools: List[Optional[str]]
    # The key PD peers tell entries of one state type apart by, parallel to
    # state_types (a sub-pool's declared wire key; None for static pools).
    state_wire_keys: List[Optional[str]]
    # Local page-selection rule and optional window sub-pool for state entries
    # that declare them (label entries), parallel to state_types; never on wire.
    state_page_scopes: List[Optional[str]]
    state_page_sub_pools: List[Optional[str]]
    # The tail a window entry carries (its window widened by readers reaching
    # further back), parallel to state_types; None for other entries.
    state_window_tails: List[Optional[int]]
    state_data_ptrs: List[List[int]]
    state_data_lens: List[List[int]]
    state_item_lens: List[List[int]]
    state_layer_ids: List[List[int]]
    # Per-tensor TP slice dim, used when prefill/decode attn_tp_size differ.
    state_dim_per_tensor: List[List[int]]
    # Number of rows before the slice axis in each per-slot state tensor.
    state_slice_outer_counts: List[List[int]]
    is_hybrid_mla_backend: bool
    # Local to admission. A replicated target can have a head-sharded draft.
    canary_rows_replicated: bool = False
    # Per-tensor conv sub-block dims (GDN: [key_dim, key_dim, value_dim]) so the
    # scatter transfer can slice each independently head-sharded sub-block; None
    # per tensor when the single contiguous slice already matches the layout.
    state_conv_shard_groups: List[List[Optional[List[int]]]]
    # Physical layout of the SWA sub-pool ("nhd", "hnd" or "vectorized_5d");
    # None when the SWA state is not held in an MHA sub-pool.
    swa_kv_cache_layout: Optional[str]
    # NIXL KV packing: an SWA hybrid of NHD MHA pools (see setup_state_kv_args).
    kv_packable: bool = False
    # PD sends a full copy of this Index-K state to each Decode DCP rank.
    dsa_index_k_replicated_on_decode: bool = False
    dsa_index_k_token_bytes: Optional[Tuple[int, int]] = None
    ib_device: str
    gpu_id: int
    kv_head_num: int
    total_kv_head_num: int
    # Main KV is the MSA-v1 NVFP4 page-row layout: [K, K scale, V, V scale] per page,
    # each component head-major.
    main_kv_page_row: bool = False
    main_kv_head_dim: int = 0
    # Per-rank KV heads of the draft entries appended after the target entries.
    draft_kv_head_num: int = 0
    # Trailing pages of draft KV that decode reads when every draft layer is
    # sliding-window; 0 sends all pages.
    draft_window_pages: int = 0
    page_size: int
    draft_rows_dcp_collapsed: bool = False
    draft_kv_ring_paged: bool = False
    # Per-rank KV heads of a paged draft KV ring; 0 without one.
    draft_kv_ring_head_num: int = 0
    # Each local row holds all of the draft's KV heads.
    draft_kv_ring_whole_heads: bool = False
    # for system dp
    system_dp_rank: int
    # Local Rust /route registry port; None on scheduler ranks without a listener.
    rust_http_port: Optional[int]
    # for pp prefill
    pp_rank: int
    # This stage's first entry in a peer's KV list: its first layer, or where the
    # KV list holds full-attention layers only, the count of those before it.
    prefill_start_layer: int
    # This stage's first entry in a peer's sliding-window state list, which an
    # SWA hybrid keeps apart from its full-attention KV list.
    prefill_swa_start_layer: int
    # An SWA hybrid's full-attention and sliding-window layers across every PP
    # stage: the length of the K block in each of those two lists.
    hidden_full_kv_layers: Optional[int] = None
    hidden_swa_kv_layers: Optional[int] = None
    # Absolute end layer (exclusive) for this prefill PP stage, a model layer id
    # also where prefill_start_layer is an entry offset. Needed to
    # reconstruct PP sub-ranges when kv_data_ptrs does not use a flat
    # layer-indexed layout (e.g. DeepSeek V4's buffer-type-organized flat
    # list).
    prefill_end_layer: Optional[int]
    # For DeepSeek V4 (and other compressed-MLA) memory pools only.
    # Full-model compression ratio per layer (entries are 0/4/128). Used by
    # the connection layer to slice the buffer-type-organized flat list in a
    # PP-aware manner.
    mla_compression_ratios: Optional[List[int]]
    # Only used of npu, for kv buf groups
    kv_buf_groups: int
    # Target layers of the whole model, across every PP stage
    hidden_kv_layers: int
    # Only used of npu, for decode total kv layers
    draft_kv_layers: int
    num_draft_entries: int = 0


class KVPoll:
    Failed = 0
    Bootstrapping = 1
    WaitingForInput = 2
    Transferring = 3
    Success = 4


class BaseKVManager(ABC):
    """Base class for managing transfer states"""

    enable_deferred_decode_kv_release: bool = False
    supports_host_destination: bool = False

    def enable_shutdown_drain(self) -> None:
        """Enable backend tracking needed by native P/D shutdown."""
        raise NotImplementedError("This backend does not support P/D shutdown drain")

    def is_shutdown_quiescent(self) -> bool:
        """Whether backend work outside scheduler lists has provably settled.
        Native P/D Shutdown is opt-in; an unknown backend supplies no proof.
        """
        return False

    def mark_shutdown_unquiescent(self) -> None:
        """Remember a transfer whose retirement could not be established."""

    def should_verify_kv_checksum(self, bootstrap_addr: str) -> bool:
        """Whether the checksum sent by the prefill at bootstrap_addr is comparable
        with one over this rank's local KV. A backend returns False for a peer
        whose digest covers a different byte range, e.g. a TP width mismatch where
        each decode rank receives only a slice of what the sender digested."""
        return True

    def has_parallel_info(self, bootstrap_addr: str) -> bool:
        """Whether a lookup that try_ensure_parallel_info left running has landed,
        so the next call answers at once. A backend whose call waits has none."""
        return False

    @abstractmethod
    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ): ...

    @abstractmethod
    def register_to_bootstrap(self):
        """Register prefill server info to the bootstrap server."""
        ...

    # Opt-in per backend: set True and implement teardown() to support runtime PD
    # role switch (release transfer resources; the scheduler owns the KV pool).
    supports_role_switch: bool = False

    # Opt-in per backend: set True once the prefill acks a drained abort
    # (ABORT_ACK carrying the sender rank). Without it a hold only ends on timeout.
    supports_deferred_decode_kv_release: bool = False

    def teardown(self) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} does not support PD role switch teardown"
        )


class BaseKVSender(ABC):
    @abstractmethod
    def __init__(
        self,
        mgr: BaseKVManager,
        bootstrap_addr: str,
        bootstrap_room: int,
        req_has_disagg_prefill_dp_rank: bool = False,
    ): ...

    @abstractmethod
    def init(self, num_kv_indices: int, aux_index: Optional[int] = None):
        """
        Set req's index metadata locally or notify the decoder server about the kv indices length and aux index.
        """
        ...

    @abstractmethod
    def send(
        self,
        kv_indices: npt.NDArray[np.int32],
        state_indices: Optional[List] = None,
        num_kv_tokens: Optional[int] = None,
    ):
        """
        Send the kv cache at the given kv indices and the extra cache/state at the given indices to the decoder server.
        """
        ...

    def signal_decode_readiness(self) -> bool:
        """Signal decode to reserve destination KV for a deferred allocation policy."""
        raise NotImplementedError

    def mark_prefill_complete(self) -> None:
        """Compatibility alias for signal_decode_readiness."""
        self.signal_decode_readiness()

    def decode_handshake(self) -> Optional[DecodeHandshake]:
        """Timing of decode's reservation handshake for this request, once its
        destination indices arrived under a deferred allocation policy."""
        return None

    def pop_decode_prefix_len(self) -> int:
        return 0

    def set_speculative_zero_prefix(self, enabled: bool) -> None:
        pass

    def consume_dropped_for_decode_prefix(self) -> bool:
        return False

    def reset_for_resend(self) -> None:
        pass

    def prefetch_send_indices(self, seq_len: int) -> None:
        """The scheduler is queuing the host copies of the indices this
        request's last send takes, before the forward that computes its KV up
        to ``seq_len`` launches. A sender that copies indices of its own at
        send time may queue those copies here, on the same stream; the event
        recorded after this call covers them."""

    def drop_prefetched_send_indices(self) -> None:
        """The request's rows may have changed since prefetch_send_indices:
        the send copies its indices again."""

    @abstractmethod
    def get_transfer_metric(self) -> KVTransferMetric:
        """Return backend-specific transfer metrics for this sender."""
        ...

    @abstractmethod
    def poll(self) -> KVPoll:
        """
        Check the status of the kv cache transfer.
        """
        ...

    @abstractmethod
    def failure_exception(self):
        """
        Raise an exception if the kv cache transfer fails.
        """
        ...

    def failed_by_requested_abort(self) -> bool:
        """Whether this rank's failure is an abort the client or decode asked
        for; read-only, unlike failure_exception, which consumes the failure."""
        return False

    def clear(self):
        """
        Clear any internal states.
        """
        pass

    def abort(self):
        """
        Abort the current transfer.
        """
        pass


class BaseKVReceiver(ABC):
    @property
    def supports_host_destination(self) -> bool:
        """Whether this receiver's peer and layout support host KV destinations."""
        return False

    def is_abort_release_safe(self) -> bool:
        """Whether all writes to an aborted host destination have drained.

        Host-capable backends must retain this state until ``clear()``. A failed
        poll or elapsed timeout alone does not prove the buffers can be reused.
        """
        raise NotImplementedError

    @abstractmethod
    def __init__(
        self,
        mgr: BaseKVManager,
        bootstrap_addr: str,
        bootstrap_room: Optional[int] = None,
    ): ...

    @abstractmethod
    def init(
        self,
        prefill_dp_rank: int,
    ):
        """
        Resolve bootstrap metadata and mark the receiver ready for transfer metadata.
        """
        ...

    @abstractmethod
    def send_metadata(
        self,
        kv_indices: npt.NDArray[np.int32],
        aux_index: Optional[int] = None,
        state_indices: Optional[List] = None,
        decode_prefix_len: Optional[int] = None,
        destination: KVTransferDestination = KVTransferDestination.DEVICE,
    ):
        """
        Notify the prefill server about the kv indices, aux index, and state_indices.
        """
        ...

    @abstractmethod
    def poll(self) -> KVPoll:
        """
        Check the status of the kv cache transfer.
        """
        ...

    @abstractmethod
    def failure_exception(self):
        """
        Raise an exception if the kv cache transfer fails.
        """
        ...

    def clear(self):
        """
        Clear any internal states.
        """
        pass

    def abort(self):
        """
        Abort the current transfer.
        """
        pass


class BaseKVBootstrapServer(ABC):
    @abstractmethod
    def __init__(self, host: str, port: int): ...
