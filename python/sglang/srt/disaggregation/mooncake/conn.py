from __future__ import annotations

import concurrent.futures
import dataclasses
import logging
import os
import sys
import threading
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import msgspec
import numpy as np
import numpy.typing as npt
import torch
from prometheus_client import Counter

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.common import legacy
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
)
from sglang.srt.disaggregation.common.head_slice_layout import (
    draft_window_chunk_start,
)
from sglang.srt.disaggregation.common.legacy import (
    ABORT_ACK_TAG,
    ABORT_TAG,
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
from sglang.srt.disaggregation.common.staging_handler import (
    STAGING_COPY_BUFFERS_ALIGNED_16_KEY,
    STAGING_WATERMARK_WAIT_S,
    DecodeStagingContext,
    PrefillStagingContext,
    StagingManagerMixin,
    StagingRegisterInfo,
    handle_staging_rsp,
    handle_watermark_msg,
)
from sglang.srt.disaggregation.common.utils import (
    AuxDataCodec,
    FastQueue,
    TransferKVChunk,
    bind_thread_to_device,
    build_dcp_token_transfer_plan,
    dcp_pack_windows,
    group_concurrent_contiguous,
    run_on_device,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.common import xfer2_trace as X2
from sglang.srt.disaggregation.mooncake.buffers import (
    PEER_STAGING_KEY,
    BufferKeys,
    BufferKind,
    MooncakeBufferKey,
    copy_ranges,
    group_units,
)
from sglang.srt.disaggregation.mooncake.peer_info import (
    KVArgsRegisterInfo,
    TransferInfo,
)
from sglang.srt.disaggregation.mooncake.transport import (
    MooncakeRemoteBuffers,
    MooncakeTransport,
    Registration,
)
from sglang.srt.disaggregation.mooncake.utils import (
    _validate_efa_allocator_compatibility,
    check_mooncake_custom_mem_pool_enabled,
)
from sglang.srt.disaggregation.mooncake.wire import legacy as mooncake_legacy
from sglang.srt.disaggregation.mooncake.wire.legacy import (
    AuxData,
    DecodeInbound,
    PrefillInbound,
)
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.disaggregation.transport.base import Copy, Status
from sglang.srt.disaggregation.utils import (
    align_window_tails,
    build_dsa_tail_transfer_blocks,
    build_transfer_entry_pairs,
    compute_mamba_state_slice_byte_blocks,
    draft_kv_ring_row_pairs,
    is_elided_entry,
    resolve_dcp_dst_entry_indices,
    should_send_replicated_state,
    slice_dsa_tail_dst_ptrs_for_pp,
)
from sglang.srt.distributed.parallel_state import get_mooncake_transfer_engine
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (  # p1207 port
    TransferIntent,
)
from sglang.srt.environ import envs
from sglang.srt.observability.mooncake_trace import (
    MooncakeRequestStage,
    mooncake_trace_func,
    mooncake_trace_slice,
)
from sglang.srt.observability.trace import (
    TraceNullContext,
    TraceReqContext,
    trace_set_thread_info,
)
from sglang.srt.runtime_context import (
    get_device,
    get_memory,
    get_observability,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)

import triton  # noqa: E402  (MAXT-1 overlay: gather kernel launch)

# MAXT-1 overlay: GPU-gathered head-sliced SWA / DFLASH-ring sends when prefill attn TP < decode attn TP.
_MAXT_GATHER = os.environ.get("MAXT_HET_STATE_GATHER", "1") == "1"
_MAXT_SCRATCH_MB = int(os.environ.get("MAXT_HET_SCRATCH_MB", "64"))


def _maxt_gather_ok(src_tp: int, dst_tp: int) -> bool:
    return _MAXT_GATHER and src_tp < dst_tp


class _LocalStateFailure(int):
    """Nonzero state-send rc for a failure local to one request (layout / item-length checks,
    scratch allocation): nothing reached the decode session, so only the request fails and the
    session is not blacklisted. Compares equal to -1 like any other failed rc."""


_STATE_LOCAL_FAIL = _LocalStateFailure(-1)


_CUDA_STICKY_ERRORS = (
    "illegal memory access",
    "device-side assert",
    "unspecified launch failure",
    "misaligned address",
    "an illegal instruction",
    "hardware stack error",
    "uncorrectable ecc",
)
_CUDA_RECOVERABLE_ERRORS = (
    "out of memory",
    "invalid argument",
    "invalid configuration",
    "too many resources requested",
)


def _is_cuda_fatal(exc: BaseException) -> bool:
    """A sticky CUDA fault (the context is unusable) the worker must not swallow. Recoverable
    launch errors (invalid argument / configuration, too many resources, out of memory) are
    request-local."""
    msg = str(exc).lower()
    if any(s in msg for s in _CUDA_STICKY_ERRORS):
        return True
    accel = getattr(torch, "AcceleratorError", None)
    return (
        accel is not None
        and isinstance(exc, accel)
        and not any(s in msg for s in _CUDA_RECOVERABLE_ERRORS)
    )


# Gather scratches retired after a failed send (see _maxt_send_scratch). Module-level so they
# outlive a KV manager torn down by a PD role switch: the shared transfer engine may still be
# reading a timed-out batch out of them.
_MAXT_RETIRED_SCRATCH: List = []
_MAXT_RETIRED_SCRATCH_LOCK = threading.Lock()


# DWDP-2 overlay: TP-up (prefill attn TP < decode attn TP, e.g. a TP1 DWDP prefill worker -> DEP16 attn-TP2/4 decode)
# full-attention KV sent DIRECT: gather this rank's head slice for the target decode rank into a registered scratch
# laid out as decode pages, then one transfer per run of consecutive decode pages straight into the decode KV pool.
# No decode staging ring, no decode scatter, no per-token blocks. Q1 (byte movement only).
_DW2_TPUP = os.environ.get("DW2_TPUP_DIRECT", "0") == "1"
_DW2_BATCH_MB = int(os.environ.get("DW2_TPUP_BATCH_MB", "128"))


_DW2_CTL = os.environ.get("DW2_CTL_DIR", "")  # A/B only: file <dir>/dw2_off routes TP-up back to the stock path

# XRACK-1 overlay: per-thread RDMA gather scratches (_maxt_scratch / _xfer_scratch) grew by allocate-new + drop-old
# without deregistering the old Mooncake region. Under RDMA (no custom mem pool) the scratch comes from the torch
# caching allocator (expandable segments), so a later, larger scratch can start inside a freed-but-still-registered
# region: Mooncake refuses the overlapping registration (ERR_ADDRESS_OVERLAPPED -7, which the engine wrapper only
# logs), the new scratch keeps only the stale smaller MR, and every send that touches its tail fails with
# AddressNotRegistered and kills the D session (MIDPD-1 fold arm 12-03 19:20). Fix: deregister the old region
# before freeing it, verify the new registration's return code, and size the first DW2 scratch to the full DW2
# batch so the common case never grows. Byte movement unchanged (Q1). XRACK1_SCRATCH_FIX=0 restores stock.
_XR1_FIX = os.environ.get("XRACK1_SCRATCH_FIX", "1") == "1"
_XR1_FLOOR_MB = int(os.environ.get("XRACK1_SCRATCH_FLOOR_MB", str(_DW2_BATCH_MB if _DW2_TPUP else 0)))
_XR1_ERR_OVERLAP = -7


def _dw2_tpup_ok(src_tp: int, dst_tp: int) -> bool:
    if not (_DW2_TPUP and src_tp < dst_tp):
        return False
    return not (_DW2_CTL and os.path.exists(os.path.join(_DW2_CTL, "dw2_off")))


def _maxt_total_heads(*, st, src_item, dst_item, tokens_per_item, src_tp, dst_tp, target_total):
    """Global KV heads of a state: the target's for SWA; for the DFLASH ring (its own head count), the
    unique T with T/src_tp whole heads per prefill item and max(1, T/dst_tp) heads per decode item."""
    if st == StateType.SWA:
        return target_total
    env = int(os.environ.get("MAXT_DRAFT_KV_HEADS", "0"))
    if not env:
        # Item sizes alone can match a wrong head count; without the declared count the
        # registration is refused, as for any other draft ring across attention TP sizes.
        raise RuntimeError(
            "MAXT: a draft KV ring needs the same attention TP size unless MAXT_DRAFT_KV_HEADS sets its heads"
        )
    cands = [env]
    ok = []
    for t in cands:
        sh, dh = t // src_tp, max(1, t // dst_tp)
        if sh and src_item % (tokens_per_item * sh) == 0:
            hb = src_item // (tokens_per_item * sh)
            if dst_item == tokens_per_item * dh * hb:
                ok.append(t)
    if len(ok) != 1:
        raise RuntimeError(f"MAXT: cannot infer draft KV heads (cands {ok}); set MAXT_DRAFT_KV_HEADS")
    return ok[0]


# XFER-1 overlay: TP-down (prefill attn TP > decode attn TP) SWA window + DFLASH draft ring as ONE staged
# "state chunk" per (request, prefill rank): GPU gather of whole prefill items -> one bulk write per state type
# into the decode staging ring -> decode GPU scatter at the writer's head offset. Replaces ~188k per-token
# 256 B blocks (SWA) + ~22k per-row blocks (ring) per prefill rank per request. Q1 (byte movement only).
_XFER_STATE_STAGE_ENV = os.environ.get("XFER_TPDOWN_STATE_STAGE", "1") == "1"
_XFER_DIGEST_ENV = os.environ.get("XFER_DIGEST", "0") == "1"
# Runtime A/B switches (measurement only): files in XFER_CTL_DIR flip the path per request without a
# restart: "stage_off" -> upstream per-token TP-down state path, "digest" -> log P/D KV digests.
_XFER_CTL = os.environ.get("XFER_CTL_DIR", "")


def _xfer_stage_on() -> bool:
    return _XFER_STATE_STAGE_ENV and not (_XFER_CTL and os.path.exists(os.path.join(_XFER_CTL, "stage_off")))


_XFER_EQTP_ENV = os.environ.get("XFER_EQTP_STAGE", "0") == "1"


def _xfer_eqtp_on() -> bool:
    """Equal attention TP through the staging ring (gather -> one bulk write per chunk -> scatter)."""
    return _XFER_EQTP_ENV and not (_XFER_CTL and os.path.exists(os.path.join(_XFER_CTL, "eqtp_off")))


# XFER-2: intake fixes, each env-defaulted and runtime-switchable for A/B with files
# $XFER2_CTL_DIR/<name>_on | <name>_off (measurement only). Decided once per room where a flip mid-room matters.
_X2_CTL = os.environ.get("XFER2_CTL_DIR", "")
_X2_ENV = {
    "skipdone": os.environ.get("XFER2_SKIP_DONE", "1") == "1",
    "roomshard": os.environ.get("XFER2_ROOM_SHARD", "0") == "1",
    "jit": os.environ.get("XFER2_JIT_STAGING", "0") == "1",
    "gprio": os.environ.get("XFER2_GATHER_PRIO", "0") == "1",
    "nbstream": os.environ.get("XFER2_NB_STREAM", "0") == "1",
    "swint": os.environ.get("XFER2_SWITCH_INTERVAL", "0") == "1",
    "ggpu": os.environ.get("XFER2_GATHER_GPU_TIME", "0") == "1",
}
# XFER-2 swint: process-wide sys.setswitchinterval while on (the GIL handoff interval, default 5 ms). Transfer workers
# block in CUDA syncs / mooncake waits that drop the GIL; each re-acquire can wait a full interval while the scheduler
# thread runs Python (forward launch, batch formation), so each handoff costs up to 5 ms per op.
_X2_SWINT_S = float(os.environ.get("XFER2_SWITCH_INTERVAL_S", "0.0005"))
_X2_SWINT_DEFAULT = sys.getswitchinterval()
_X2_JIT_RSP_WAIT_S = float(os.environ.get("XFER2_JIT_RSP_WAIT_S", "0.02"))
_X2_JIT_AHEAD = int(os.environ.get("XFER2_JIT_AHEAD", "1"))


def _x2_flag(name: str) -> bool:
    if _X2_CTL:
        if os.path.exists(os.path.join(_X2_CTL, name + "_on")):
            return True
        if os.path.exists(os.path.join(_X2_CTL, name + "_off")):
            return False
    return _X2_ENV[name]


def _xfer_digest_on() -> bool:
    return _XFER_DIGEST_ENV or bool(_XFER_CTL and os.path.exists(os.path.join(_XFER_CTL, "digest")))
_XFER_SCRATCH_MB = int(os.environ.get("XFER_STATE_SCRATCH_MB", "64"))
_XFER_TAG = b"XSTATE"
_XFER_STATE_TYPES = (StateType.SWA, StateType.DRAFT_RING)


def _xfer_tpdown_item_check(src_ptrs, src_lens, dst_ptrs, dst_lens, ratio) -> Optional[str]:
    if len(src_ptrs) != len(dst_ptrs) or len(src_lens) != len(dst_lens):
        return f"entry count prefill={len(src_ptrs)} decode={len(dst_ptrs)}"
    if not src_lens:
        return None
    s, d = int(src_lens[0]), int(dst_lens[0])
    if any(int(x) != s for x in src_lens) or any(int(x) != d for x in dst_lens):
        return "non-uniform item lens"
    if d != ratio * s:
        return f"decode item {d} != {ratio} x prefill item {s}"
    return None


def _xfer_hash(buf: torch.Tensor) -> int:
    """Order-sensitive 64-bit digest of a byte tensor (debug only), in bounded-memory slices."""
    n = buf.numel() // 4 * 4
    x32 = buf[:n].view(torch.int32)
    acc, tot, step = 0, 0, 1 << 24
    for a in range(0, x32.numel(), step):
        x = x32[a: a + step].to(torch.int64)
        w = (torch.arange(a + 1, a + 1 + x.numel(), device=x.device, dtype=torch.int64) % 65521) + 1
        acc += int((x * w).sum().item())
        tot += int(x.sum().item())
    return (acc ^ (tot << 17)) & ((1 << 64) - 1)


def _xfer_gather(ptrs, page_idx, tpi, row_stride, row_off, row_len, out=None):
    """Gather rows [row_off, row_off + row_len) of every token of the given items of each entry into a
    contiguous int8 tensor laid out [entry][item][token][row_len] (same kernel as full-attn staging)."""
    from sglang.srt.disaggregation.common.staging_buffer import _fused_gather_to_staging_kernel

    dev = page_idx.device
    n_tok = page_idx.numel() * tpi
    per_entry = n_tok * row_len
    if out is None:
        out = torch.empty(per_entry * len(ptrs), dtype=torch.int8, device=dev)
    ptr_tab = torch.tensor(list(ptrs), dtype=torch.int64, device=dev)
    # XFER-2: grid y is capped at 65535; full-KV digests of >~100k-token requests overflowed it with BLOCK 1024
    # ("Triton Error [CUDA]: invalid argument", which killed the transfer worker). The out layout is BLOCK-independent.
    blk = 1024
    while triton.cdiv(per_entry, blk) > 65535:
        blk *= 2
    grid = (len(ptrs), triton.cdiv(per_entry, blk))
    _fused_gather_to_staging_kernel[grid](
        ptr_tab, page_idx, out, n_tok, row_stride, row_off, per_entry, row_len, tpi, blk,
        16, False,  # p1207 port: 1207 kernel adds ELEMS_PER_16B / ALIGNED_16; False = 1119 scalar path
    )
    return out

_REPLICATED_STATE_TYPES = frozenset(
    {
        StateType.QSA_PENDING,
        StateType.QSA_COMPRESSED,
        StateType.DRAFT_RING,
        StateType.CORRECTOR_RING,
        StateType.REQUEST_ROW,
    }
)

FAILED_SESSION_RECOVERIES = Counter(
    "sglang:failed_session_recoveries_total",
    "Number of mooncake_session_ids un-blacklisted via probe.",
)


@dataclasses.dataclass
class FailedSessionProbe:
    """Probe schedule of one blacklisted session, in time.monotonic()."""

    last_requested: float
    next_probe_at: float
    interval: float


class PeerBuffers(msgspec.Struct, frozen=True):
    """A decode peer as imported from its registration: the transport's handle
    and the keys of its buffers."""

    remote: MooncakeRemoteBuffers
    keys: BufferKeys


class _DcpEntryCopy(msgspec.Struct, frozen=True):
    """One KV entry copied token by token over shared token groups."""

    src: MooncakeBufferKey
    src_offset: int
    dst: MooncakeBufferKey
    dst_offset: int
    token_bytes: int
    # group_units() rows of (first src token, first dst token, token count).
    units: np.ndarray

    def to_copy(self) -> Copy:
        offsets = np.array([self.src_offset, self.dst_offset, 0], dtype=np.uint64)
        return Copy(
            src=self.src, dst=self.dst, ranges=self.units * self.token_bytes + offsets
        )


class _DcpDraftSlice(msgspec.Struct, frozen=True):
    """A draft entry whose per-token width differs between peers: each token
    copies `copy_bytes` of heads from `src_offset` to `dst_offset`."""

    entry: int
    src_offset: int
    dst_offset: int
    src_token_bytes: int
    dst_token_bytes: int
    copy_bytes: int


class _DcpIndexK(msgspec.Struct, frozen=True):
    """DSA index-K buffers paired with the peer's, for DCP token relayout."""

    src_keys: Tuple[MooncakeBufferKey, ...]
    dst_keys: Tuple[MooncakeBufferKey, ...]
    # Local base addresses, for packing into the pack buffer.
    src_ptrs: Tuple[int, ...]
    page_bytes: int


def _dcp_draft_slice_copies(
    slices: Sequence[_DcpDraftSlice],
    *,
    src_indices: npt.NDArray[np.int64],
    dst_indices: npt.NDArray[np.int64],
    src_keys: Sequence[MooncakeBufferKey],
    dst_keys: Sequence[MooncakeBufferKey],
) -> List[Copy]:
    """One Copy per sliced draft entry over a batch of token pairs."""
    copies = []
    for s in slices:
        ranges = np.empty((src_indices.size, 3), dtype=np.uint64)
        ranges[:, 0] = s.src_offset + src_indices * s.src_token_bytes
        ranges[:, 1] = s.dst_offset + dst_indices * s.dst_token_bytes
        ranges[:, 2] = s.copy_bytes
        copies.append(Copy(src=src_keys[s.entry], dst=dst_keys[s.entry], ranges=ranges))
    return copies


def _uses_flat_entry_layout(
    *,
    mla_backend: bool,
    force_flat: bool,
    has_layer_ids: bool,
    state_type: Optional[StateType],
    num_src_entries: int,
    num_dst_entries: int,
) -> bool:
    """One region per transfer entry, as opposed to plain MHA's K-then-V split.

    Shared by the transfer and the registration-time stride check so both
    judge the same entries. Unified SWA publishes one page-envelope region
    even on an MHA backend.
    """
    is_single_region_swa = (
        state_type == StateType.SWA and num_src_entries == 1 and num_dst_entries == 1
    )
    return mla_backend or force_flat or has_layer_ids or is_single_region_swa


class MooncakeKVManager(StagingManagerMixin, CommonKVManager):
    sender_trace_module = "mooncake"

    # Implements teardown() below, so runtime PD role switching is supported.
    supports_role_switch = True
    # Bootstrap thread defers the ABORT ack until the transfer worker drains.
    supports_deferred_decode_kv_release = True

    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ):
        enable_custom_mem_pool, custom_mem_pool_type = (
            check_mooncake_custom_mem_pool_enabled()
        )
        _validate_efa_allocator_compatibility(
            enable_custom_mem_pool, custom_mem_pool_type
        )
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        self.init_engine()
        self.transport = MooncakeTransport(engine=self.engine)
        # Staging rings and DCP pack buffers by base address: they reach
        # register_fn as bare (ptr, size), and their senders hold that base.
        self._staging_keys: Dict[int, MooncakeBufferKey] = {}
        self._local_keys = BufferKeys.for_buffers(
            self.kv_args.kv_data_ptrs or [],
            self.kv_args.aux_data_ptrs or [],
            self.kv_args.state_data_ptrs or [],
        )
        # Prefill only: decode peers by mooncake session id.
        self._peers: Dict[str, PeerBuffers] = {}
        self.register_buffer_to_engine()
        self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        self.draft_kv_tensors = None
        self._draft_head_packer = None
        self._draft_head_packer_lock = threading.Lock()
        self.max_transfer_batch_indices = (
            envs.SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES.get()
        )
        self.enable_trace = get_observability().enable_trace
        # Set by teardown() to make worker threads exit (P<->D role switch).
        self._stopped = False
        self._worker_threads: List[threading.Thread] = []
        # Checked in every role, so a bad value fails startup rather than a
        # later decode -> prefill role switch.
        self.enable_failed_session_probe = envs.SGLANG_ENABLE_FAILED_SESSION_PROBE.get()
        if self.enable_failed_session_probe:
            self.failed_session_probe_interval = (
                envs.SGLANG_FAILED_SESSION_PROBE_INTERVAL_S.get()
            )
            self.failed_session_probe_max_interval = (
                envs.SGLANG_FAILED_SESSION_PROBE_MAX_INTERVAL_S.get()
            )
            self.failed_session_idle_timeout = (
                envs.SGLANG_FAILED_SESSION_IDLE_TIMEOUT_S.get()
            )
            if not (
                0
                < self.failed_session_probe_interval
                <= self.failed_session_probe_max_interval
            ):
                raise ValueError(
                    "Need 0 < SGLANG_FAILED_SESSION_PROBE_INTERVAL_S <= "
                    "SGLANG_FAILED_SESSION_PROBE_MAX_INTERVAL_S"
                )
            if self.failed_session_idle_timeout <= 0:
                raise ValueError(
                    "SGLANG_FAILED_SESSION_IDLE_TIMEOUT_S must be positive"
                )
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.session_failures = defaultdict(int)
            self.failed_sessions = set()
            # Only the probe loop fills this; empty when the probe is off.
            self.failed_session_probes: Dict[str, FailedSessionProbe] = {}
            # Separate from failed_sessions, which _run_one_probe_pass clears
            # on a successful probe: an incompatible decode is still reachable,
            # so only a re-registration may lift this. Also holds KV-shard
            # pairing rejections (see _reject_decode_without_fan_in).
            self.state_layout_rejections: Dict[str, str] = {}
            # Peers already cleared at registration; skip the per-transfer check.
            self.state_strides_validated: Set[str] = set()
            self.session_lock = threading.Lock()
            self.start_prefill_thread()
            # Determine the number of threads to use for kv sender
            cpu_count = os.cpu_count()
            transfer_thread_pool_size = (
                envs.SGLANG_DISAGGREGATION_THREAD_POOL_SIZE.get()
            )
            if transfer_thread_pool_size is None:
                transfer_thread_pool_size = min(max(4, int(0.5 * cpu_count) // 8), 12)
            transfer_queue_size = envs.SGLANG_DISAGGREGATION_QUEUE_SIZE.get()
            self.transfer_queues: List[FastQueue] = [
                FastQueue() for _ in range(transfer_queue_size)
            ]
            assert transfer_thread_pool_size >= transfer_queue_size, (
                f"The environment variable SGLANG_DISAGGREGATION_THREAD_POOL_SIZE={transfer_thread_pool_size} must be "
                f"greater than or equal to SGLANG_DISAGGREGATION_QUEUE_SIZE={transfer_queue_size}."
            )
            self.executors = [
                concurrent.futures.ThreadPoolExecutor(
                    transfer_thread_pool_size // transfer_queue_size,
                    initializer=bind_thread_to_device,
                    initargs=(self.kv_args.gpu_id,),
                )
                for _ in range(transfer_queue_size)
            ]
            self.enable_custom_mem_pool, self.custom_mem_pool_type = (
                check_mooncake_custom_mem_pool_enabled()
            )
            self._staging_ctx = PrefillStagingContext() if self.enable_staging else None
            if self.enable_staging:
                self._init_staging_buffers(len(self.transfer_queues))
            for i, (queue, executor) in enumerate(
                zip(self.transfer_queues, self.executors)
            ):
                # Track the thread so teardown() can join it: otherwise every
                # P->D->P flip that re-enters PREFILL leaks threads
                # (each parked forever in FastQueue.get()).
                # transfer_worker makes device calls (wait_event.synchronize());
                # a thread without a current device would run them on device 0
                # and open a second context on another rank's GPU.
                t = threading.Thread(
                    target=run_on_device,
                    args=(
                        self.kv_args.gpu_id,
                        self.transfer_worker,
                        queue,
                        executor,
                        (
                            self._staging_ctx.buffers[i]
                            if self.enable_staging and self._staging_ctx.buffers
                            else None
                        ),
                        i,
                    ),
                    daemon=True,
                )
                t.start()
                self._worker_threads.append(t)
            if self.enable_failed_session_probe:
                self._failed_session_probe_shutdown = threading.Event()
                t = threading.Thread(
                    target=self._failed_session_probe_loop,
                    name="MooncakeFailedSessionProbe",
                    daemon=True,
                )
                t.start()
                self._worker_threads.append(t)
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self._staging_ctx = DecodeStagingContext() if self.enable_staging else None
            if self.enable_staging:
                self._init_staging_allocator()
            self.start_decode_thread()
        X2.start(
            "P" if self.disaggregation_mode == DisaggregationMode.PREFILL else "D",
            self.kv_args.engine_rank,
        )

    def init_engine(self):
        self.engine = get_mooncake_transfer_engine()

    def _kv_args_registrations(self) -> List[Registration]:
        """KV, aux and state buffers; the transport dedups regions the unified
        pool reports as both KV and mamba state."""
        keyed_ptrs = self._local_keys.pair(
            self.kv_args.kv_data_ptrs or [],
            self.kv_args.aux_data_ptrs or [],
            self.kv_args.state_data_ptrs or [],
        )
        lens = dict(
            self._local_keys.pair(
                self.kv_args.kv_data_lens or [],
                self.kv_args.aux_data_lens or [],
                self.kv_args.state_data_lens or [],
            )
        )
        return [
            Registration(
                key=key,
                ptr=ptr,
                length=lens[key],
                device=-1 if key.kind == BufferKind.AUX else self.kv_args.gpu_id,
            )
            for key, ptr in keyed_ptrs
        ]

    def register_buffer_to_engine(self):
        self.transport.register_all(self._kv_args_registrations())

    def deregister_buffer_to_engine(self):
        self.transport.deregister([r.key for r in self._kv_args_registrations()])

        if hasattr(self, "connection_pool"):
            with self.connection_lock:
                self.connection_pool.clear()

    def teardown(self) -> None:
        """Stop worker threads and release transport resources so this
        KVManager can be discarded during a P<->D role switch.

        The KV cache pool memory is owned by the scheduler and is NOT freed
        here; only mooncake-side registrations / sockets are released.
        """
        self._stopped = True

        # Stop the failed-session probe loop (PREFILL role) if running.
        probe_shutdown = getattr(self, "_failed_session_probe_shutdown", None)
        if probe_shutdown is not None:
            probe_shutdown.set()

        # Stop the heartbeat checker thread (DECODE role) if running.
        heartbeat_shutdown = getattr(self, "_heartbeat_shutdown", None)
        if heartbeat_shutdown is not None:
            heartbeat_shutdown.set()

        # Transfer workers (PREFILL role) park in FastQueue.get(), which has no
        # timeout; push a None sentinel per shard to wake and stop them so the
        # join below returns instead of leaking the thread.
        for queue in getattr(self, "transfer_queues", []):
            try:
                queue.put(None)
            except Exception:
                logger.exception(
                    "Failed to signal mooncake transfer worker on teardown"
                )

        # Shutdown thread pool executors (PREFILL role).
        for executor in getattr(self, "executors", []):
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                # Python < 3.9 does not support cancel_futures
                executor.shutdown(wait=False)
            except Exception:
                logger.exception("Failed to shutdown executor on teardown")
        self.executors = []

        # Join workers before touching their sockets: ZMQ sockets aren't
        # thread-safe, so don't close server_socket while a worker may poll it.
        for t in self._worker_threads:
            t.join(timeout=3.0)
        self._worker_threads = []

        # Drop the queues so their buffered tasks/senders are released too.
        self.transfer_queues = []

        # Close cached PUSH sockets (used by _connect for status sync).
        with self._socket_lock:
            for sock in self._socket_cache.values():
                try:
                    sock.close(linger=0)
                except Exception:
                    pass
            for monitor in self._monitor_cache.values():
                try:
                    monitor.close()
                except Exception:
                    pass
            self._socket_cache.clear()
            self._monitor_cache.clear()

        try:
            self.server_socket.close(linger=0)
        except Exception:
            logger.exception("Failed to close mooncake server_socket during teardown")

        # destroy() force-closes every socket in the context; plain term()
        # would block waiting on them.
        try:
            self._zmq_ctx.destroy(linger=0)
        except Exception:
            logger.exception("Failed to destroy mooncake zmq context during teardown")

        # Deregister memory from the transfer engine, staging buffers included.
        try:
            self.transport.close()
        except Exception:
            logger.exception("Failed to deregister buffers during teardown")
        if hasattr(self, "connection_pool"):
            with self.connection_lock:
                self.connection_pool.clear()

        if isinstance(self.request_status, PPConsensusStore):
            self.request_status.close()

        logger.info(
            "MooncakeKVManager torn down (was role=%s)",
            self.disaggregation_mode.value,
        )

    # ------------------------------------------------------------------
    # Staging buffer methods (all delegate to staging_handler.py)
    # ------------------------------------------------------------------

    def register_staging_room_bootstrap(self, room, bootstrap_infos, receiver):
        self._staging_ctx.room_bootstrap[room] = bootstrap_infos
        self._staging_ctx.room_receivers[room] = receiver

    def _register_staging_memory(self, ptr: int, size: int) -> None:
        key = MooncakeBufferKey(BufferKind.STAGING, len(self._staging_keys))
        self.transport.register(key, ptr, size, self.kv_args.gpu_id)
        self._staging_keys[ptr] = key

    def _init_staging_buffers(self, count: int):
        from sglang.srt.disaggregation.common.staging_handler import (
            init_staging_buffers,
        )

        self._staging_ctx.buffers = init_staging_buffers(
            self._register_staging_memory,
            self.kv_args,
            count,
            get_schedule().chunked_prefill_size,
            device_type=get_device().device,
        )
        self.kv_buffer_tensors = None

    def _init_staging_allocator(self):
        from sglang.srt.disaggregation.common.staging_handler import (
            init_staging_allocator,
        )

        self._staging_ctx.allocator = init_staging_allocator(
            self._register_staging_memory,
            self.kv_args,
            device_type=get_device().device,
        )
        self.kv_buffer_tensors = None

    def _try_create_staging_strategy(self, staging_buffer):
        if not self.enable_staging or self.kv_buffer_tensors is None:
            return None
        from sglang.srt.disaggregation.common.staging_handler import (
            PrefillStagingStrategy,
        )

        return PrefillStagingStrategy(self, staging_buffer)

    def _do_staging_transfer(
        self,
        staging_strategy,
        kv_chunk,
        req,
        target_info,
        chunked_dst_kv_indice,
        executor,
        queue,
    ):
        """Execute staging transfer for one chunk. Returns (ret, deferred).

        Handles readiness check, transfer, and CHUNK_READY notification; a chunk
        that cannot fit returns -1 (the caller fails only this room) instead of
        falling back to the slice path, which would leak the decode-side
        allocation. deferred=True means caller should re-enqueue and break.
        """
        ready, chunk_idx, c_offset, _, _ = staging_strategy.check_ready(
            req,
            kv_chunk.index_slice.start,
            len(kv_chunk.prefill_kv_indices),
        )
        if not ready and c_offset == -1 and self.__dict__.get("_x2_jit", {}).get(kv_chunk.room):
            # XFER-2 JIT: reserve this chunk (+ _X2_JIT_AHEAD) now and wait briefly for STAGING_RSP.
            _x2t = X2.now()
            fcp = staging_strategy.full_chunk_pages
            ps = self.kv_buffer_tensors["page_size"]
            # Reserve ahead only within the KV already enqueued (index_slice.stop, pages): a fresh prefill's next
            # chunk is still being computed, and reserving it would pin the FIFO ring for a whole forward.
            _x2_up = max((chunk_idx + 1) * fcp, min((chunk_idx + 1 + _X2_JIT_AHEAD) * fcp, kv_chunk.index_slice.stop))
            self._prefetch_staging_reqs(kv_chunk.room, upto_tokens=_x2_up * ps, _x2_from_worker=True)
            deadline = _x2t + _X2_JIT_RSP_WAIT_S
            while True:
                ready, chunk_idx, c_offset, _, _ = staging_strategy.check_ready(
                    req, kv_chunk.index_slice.start, len(kv_chunk.prefill_kv_indices)
                )
                if ready or c_offset != -1 or X2.now() > deadline:
                    break
                with self._staging_ctx.watermark_cv:
                    self._staging_ctx.watermark_cv.wait(0.0005)
            X2.add("p.jit_rsp_wait", X2.now() - _x2t)
        if not ready:
            from sglang.srt.disaggregation.common.staging_buffer import StagingAllocator

            if c_offset == StagingAllocator.ALLOC_OVERSIZED:
                # Fail this room, not the worker thread: the same prefill still
                # serves other (same-TP, non-staging) decode instances.
                logger.warning_once(
                    "[Staging] a chunk exceeds the staging ring; failing affected "
                    "requests. Increase SGLANG_DISAGG_STAGING_POOL_SIZE_MB or "
                    "reduce chunked_prefill_size."
                )
                return (-1, False)
            # Not ready yet: wait (bounded) for a watermark advance, then
            # re-enqueue to retry. A plain block-until-ready would head-of-line
            # block other rooms on this single worker thread.
            _x2t = X2.now()
            with self._staging_ctx.watermark_cv:
                self._staging_ctx.watermark_cv.wait(STAGING_WATERMARK_WAIT_S)
            X2.add("p.defer_alloc" if c_offset == -1 else "p.defer_wm", X2.now() - _x2t)
            X2.mark(kv_chunk.room, "p_defer1")
            queue.put(kv_chunk)
            return (-1, True)

        _x2sent = kv_chunk.__dict__.setdefault("_x2_sent", set())
        if req.mooncake_session_id in _x2sent:
            X2.add("p.resend")
        _x2sent.add(req.mooncake_session_id)
        _x2t = X2.now()
        ret = staging_strategy.transfer(
            req.mooncake_session_id,
            kv_chunk.prefill_kv_indices,
            target_info.staging_base_ptr + c_offset,
            target_info.staging_total_size - c_offset,
            target_info,
        )
        if ret == -1:
            # Doesn't fit the ring: fail this room (caller's ret != 0 path), do
            # not fall back to the slice path (leaks the decode-side allocation).
            logger.warning_once(
                "[Staging] a chunk does not fit the staging ring; failing affected "
                "requests. Increase SGLANG_DISAGG_STAGING_POOL_SIZE_MB or "
                "reduce chunked_prefill_size."
            )
            return (-1, False)
        X2.add("p.stg_transfer", X2.now() - _x2t)
        if ret == 0:
            _x2t = X2.now()
            self.send_chunk_ready(
                room=req.room,
                chunk_idx=chunk_idx,
                page_start=kv_chunk.index_slice.start,
                num_pages=len(kv_chunk.prefill_kv_indices),
                writer_id=req.mooncake_session_id,
                targets=[(req.endpoint, req.dst_port)],
            )
            X2.add("p.chunk_ready_send", X2.now() - _x2t)
        return (ret, False)

    def _prefetch_staging_reqs(
        self, room: int, upto_tokens: Optional[int] = None, _x2_from_worker: bool = False
    ):
        if not self.enable_staging or self.kv_buffer_tensors is None:
            return

        room_infos = self.transfer_infos.get(room, {})
        needs_staging = any(
            not tinfo.is_dummy
            and self.decode_kv_args_table.get(tinfo.mooncake_session_id) is not None
            and self.decode_kv_args_table[tinfo.mooncake_session_id].dst_attn_tp_size
            != self.attn_tp_size
            # DWDP-2: TP-up targets go direct (no decode staging region).
            and not (
                not self.is_mla_backend
                and _dw2_tpup_ok(
                    self.attn_tp_size,
                    self.decode_kv_args_table[tinfo.mooncake_session_id].dst_attn_tp_size,
                )
            )
            for tinfo in room_infos.values()
        )
        if not needs_staging and room_infos:
            # XFER-1: equal attention TP through staging as well (the direct path sends one block per page run
            # per layer, block-rate bound like TP-down SWA). Decided once per room, at its first prefetch.
            decided = self.__dict__.setdefault("_xfer_eqtp_decided", {})
            if room not in decided:
                live = [t for t in room_infos.values() if not t.is_dummy]
                decided[room] = bool(
                    live
                    and _xfer_eqtp_on()
                    and all(
                        t.dst_device_kv_indices is None
                        and self._xfer_eqtp_ok(self.decode_kv_args_table.get(t.mooncake_session_id))
                        for t in live
                    )
                )
                if decided[room]:
                    self.__dict__.setdefault("_xfer_eqtp_rooms", set()).add(room)
            needs_staging = decided[room]
        if not needs_staging:
            return
        # XFER-2 JIT: no up-front reservation at batch formation; the transfer worker reserves each chunk
        # when it starts on it (_do_staging_transfer), so the D ring holds only chunks being written.
        jit = self.__dict__.setdefault("_x2_jit", {})
        if room not in jit:
            jit[room] = _x2_flag("jit")
        if jit[room] and not _x2_from_worker:
            return

        from sglang.srt.disaggregation.common.staging_handler import (
            prefetch_staging_reqs,
        )

        # XFER-2: JIT sends STAGING_REQ from the transfer worker threads; the PUSH sockets in prefetch_sockets
        # are shared and zmq sockets are not thread-safe (interleaved multipart frames crash the D decode
        # thread: "invalid literal for int(): 'STAGING_REQ'"). Serialize every sender, scheduler included.
        lk = self.__dict__.get("_x2_pf_lock")
        if lk is None:
            lk = self.__dict__.setdefault("_x2_pf_lock", threading.Lock())
        with lk:
            prefetch_staging_reqs(
                room,
                self.transfer_infos,
                self.kv_buffer_tensors,
                get_schedule().chunked_prefill_size,
                self._staging_ctx.prefetch_requested,
                self._staging_ctx.prefetch_sockets,
                requester_pp_rank=self.pp_rank,
                upto_tokens=upto_tokens,
            )

    def send_kvcache_staged(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_staging_ptr: int,
        dst_staging_size: int,
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        dst_kv_item_len: int,
        dst_layer_ids: List[int],
        staging_buffer=None,
        dst_slot_layer_ids: Optional[List[int]] = None,
    ) -> int:
        """Transfer KV cache via staging buffers (gather -> bulk RDMA -> scatter on decode)."""
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
            compute_staging_layout,
            resolve_total_kv_heads,
        )

        if self.kv_buffer_tensors is None or staging_buffer is None:
            return -1

        k_buffers = self.kv_buffer_tensors["k_buffers"]
        v_buffers = self.kv_buffer_tensors["v_buffers"]
        page_size = self.kv_buffer_tensors["page_size"]
        num_layers = len(k_buffers)
        head_dim = k_buffers[0].shape[-1]
        dtype_size = k_buffers[0].element_size()

        total_kv_heads = resolve_total_kv_heads(self.kv_args, self.attn_tp_size)

        local_tp_rank = self.kv_args.engine_rank % self.attn_tp_size
        src_head_start, num_heads_to_send, _, _ = compute_head_slice_params(
            self.attn_tp_size,
            dst_attn_tp_size,
            local_tp_rank,
            dst_tp_rank,
            total_kv_heads,
        )

        num_tokens = len(prefill_kv_indices) * page_size
        per_layer_bytes = num_tokens * num_heads_to_send * head_dim * dtype_size
        local_bytes = per_layer_bytes * num_layers * 2

        if self.pp_size > 1:
            # Pair staging slots in [all K, all V] order; draft buffers make
            # kv_data_ptrs diverge from this layout.
            src_slot_ids = (
                self.kv_buffer_tensors.get("slot_layer_ids")
                or self.kv_args.kv_layer_ids
            )
            dst_slot_ids = dst_slot_layer_ids or dst_layer_ids
            pairs = build_transfer_entry_pairs(
                src_slot_ids,
                dst_slot_ids,
                num_layers * 2,
                len(dst_slot_ids),
            )
            dst_num_layers = len(dst_slot_ids) // 2
        else:
            pairs = None
            dst_num_layers = num_layers

        num_writers, writer_rank_bytes, total_staging_needed = compute_staging_layout(
            self.attn_tp_size,
            dst_attn_tp_size,
            dst_tp_rank,
            total_kv_heads,
            num_tokens,
            head_dim * dtype_size,
            dst_num_layers,
        )
        writer_idx = local_tp_rank % num_writers if num_writers > 1 else 0
        rank_offset = sum(writer_rank_bytes[:writer_idx])

        if not staging_buffer.fits(local_bytes):
            logger.warning(
                f"Prefill staging too small for {local_bytes} bytes, falling back"
            )
            return -1
        if dst_staging_size < total_staging_needed:
            logger.warning(
                f"Decode staging too small: need {total_staging_needed} bytes "
                f"for {dst_num_layers} layers, have {dst_staging_size}, falling back"
            )
            return -1

        from sglang.srt.disaggregation.common.staging_buffer import (
            gather_all_layers_to_staging,
        )

        # XFER-2 gprio: gather on a high-priority stream so its blocks dispatch ahead of queued forward blocks
        # (A/B knob; each worker owns its staging buffer, so swapping the stream is thread-local).
        _x2_gp = _x2_flag("gprio")
        if _x2_gp or getattr(staging_buffer, "_x2_lo", None) is not None:
            if getattr(staging_buffer, "_x2_lo", None) is None:
                staging_buffer._x2_lo = staging_buffer.get_gather_stream()
                staging_buffer._x2_hi = torch.cuda.Stream(device=staging_buffer.device, priority=-1)
            staging_buffer._gather_stream = staging_buffer._x2_hi if _x2_gp else staging_buffer._x2_lo
        _x2_gg = _x2_flag("ggpu")
        if _x2_gg:
            # GPU-side span on the gather stream (producer wait + kernel); host span minus this = host/GIL time.
            _x2_e0 = torch.cuda.Event(enable_timing=True)
            _x2_e1 = torch.cuda.Event(enable_timing=True)
            _x2_e0.record(staging_buffer.get_gather_stream())
        _x2t = X2.now()
        gather_all_layers_to_staging(
            k_buffers,
            v_buffers,
            prefill_kv_indices,
            staging_buffer,
            src_head_start,
            num_heads_to_send,
            page_size,
            buffers_aligned_16=self.kv_buffer_tensors.get(
                STAGING_COPY_BUFFERS_ALIGNED_16_KEY, False
            ),
        )
        X2.add("p.gather", X2.now() - _x2t, local_bytes)
        if _x2_gg:
            _x2_e1.record(staging_buffer.get_gather_stream())
            _x2_e1.synchronize()
            X2.add("p.gather_gpu", _x2_e0.elapsed_time(_x2_e1) * 1e-3, local_bytes)

        # dst_staging_ptr points inside the peer's single staging ring.
        dst_staging_base = self.decode_kv_args_table[
            mooncake_session_id
        ].staging_base_ptr
        dst_start = dst_staging_ptr - dst_staging_base + rank_offset
        if pairs is None:
            blocks = [(0, dst_start, local_bytes)]
        else:
            blocks = [
                (
                    src_idx * per_layer_bytes,
                    dst_start + dst_idx * per_layer_bytes,
                    per_layer_bytes,
                )
                for src_idx, dst_idx in pairs
            ]
        _x2t = X2.now()
        ret = self._transfer_copies(
            mooncake_session_id,
            [
                Copy(
                    src=self._staging_keys[staging_buffer.get_ptr()],
                    dst=PEER_STAGING_KEY,
                    ranges=copy_ranges(blocks),
                )
            ],
        )
        X2.add("p.bts_kv", X2.now() - _x2t, local_bytes)
        if ret != 0:
            raise RuntimeError(
                f"[Staging] Bulk RDMA transfer failed with ret={ret}. "
                f"src_ptr=0x{staging_buffer.get_ptr():x}, "
                f"dst_ptr=0x{dst_staging_ptr + rank_offset:x}, size={local_bytes}. "
                f"The decode staging buffer may not be properly registered."
            )
        return ret

    def _transfer_copies(self, mooncake_session_id: str, copies: List[Copy]) -> int:
        """Write `copies` to a decode peer through the transport; 0 on success."""
        if not any(len(c.ranges) for c in copies):
            return 0
        result = self.transport.status_all(
            self.transport.write_all(self._peers[mooncake_session_id].remote, copies)
        )
        if result.status is not Status.DONE:
            logger.error(
                "Transfer to session %s did not complete (%s): %s",
                mooncake_session_id,
                result.status.name,
                result.reason,
            )
            return -1
        return 0

    def _transfer_data(self, mooncake_session_id, transfer_blocks):
        """[p1207 port] Raw (src_addr, dst_addr, length) write, as 1119's _transfer_data.

        1207 routes its own sends through self.transport (registered buffer keys); the MAXT-1 /
        DWDP-2 / XFER-1 overlay paths gather into their own registered scratch and write to absolute
        decode addresses, so they keep the raw engine call (same call the transport makes).
        """
        if not transfer_blocks:
            return 0

        src_addrs, dst_addrs, lengths = zip(*transfer_blocks)
        # The decode side is blocked on this KV, so it rides the foreground lane.
        _x2t = X2.now()
        ret = self.engine.batch_transfer_sync(
            mooncake_session_id,
            list(src_addrs),
            list(dst_addrs),
            list(lengths),
            TransferIntent.FOREGROUND,
        )
        X2.add("p.bts_all", X2.now() - _x2t, sum(lengths))
        X2.add("p.bts_blocks", 0.0, n=len(lengths))
        return ret

    def _state_stride_mismatch(
        self,
        *,
        num_src_entries: int,
        num_dst_entries: int,
        item_lens: list[int],
        dst_item_lens: list[int],
        state_type: Optional[StateType] = None,
        force_flat: bool = False,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
    ) -> Optional[str]:
        """First entry whose decode stride differs from prefill's, else None.

        The destination is addressed as ``dst_ptr + dst_index * src_item_len``,
        so mapped entries must agree on the stride or the write lands in the
        wrong slot.
        """
        label = "KV" if state_type is None else state_type
        has_layer_ids = bool(src_layer_ids or dst_layer_ids)
        if not _uses_flat_entry_layout(
            mla_backend=self.is_mla_backend or self.is_hybrid_mla_backend,
            force_flat=force_flat,
            has_layer_ids=has_layer_ids,
            state_type=state_type,
            num_src_entries=num_src_entries,
            num_dst_entries=num_dst_entries,
        ):
            # The MHA branch splits the entries into K/V and is not covered.
            return None
        if has_layer_ids:
            pairs = build_transfer_entry_pairs(
                src_layer_ids or [],
                dst_layer_ids or [],
                num_src_entries,
                num_dst_entries,
                allow_positional_fallback=self.pp_size == 1,
            )
            for i, j in pairs:
                if j >= len(dst_item_lens):
                    return (
                        f"{label} decode published {len(dst_item_lens)} item "
                        f"lengths but paired entry dst[{j}] needs one"
                    )
                if is_elided_entry(
                    item_lens[i],
                    dst_item_lens,
                    j,
                    allow_dst_elision=state_type == StateType.DSA,
                ):
                    # One peer elided this shared-topk layer's index-K (e.g. a
                    # dense HiSparse decode); no bytes move, so no stride to match.
                    continue
                if item_lens[i] != dst_item_lens[j]:
                    return (
                        f"{label} item length mismatch for paired "
                        f"entries src[{i}]={item_lens[i]} "
                        f"dst[{j}]={dst_item_lens[j]}"
                    )
            return None
        # The PP helper only selects by position: slice entry indices.
        _, _, layers_current_pp_stage = self.get_mla_kv_ptrs_with_pp(
            list(range(num_src_entries)), list(range(num_dst_entries)), state_type
        )
        # Lens are parallel to pointers, so the same slice gives each entry's
        # decode stride.
        _, mapped_dst_lens, _ = self.get_mla_kv_ptrs_with_pp(
            item_lens, dst_item_lens, state_type
        )
        if len(mapped_dst_lens) < layers_current_pp_stage:
            return (
                f"{label} decode published {len(mapped_dst_lens)} item "
                f"lengths for this stage's {layers_current_pp_stage} entries"
            )
        for layer_id in range(layers_current_pp_stage):
            if is_elided_entry(
                item_lens[layer_id],
                mapped_dst_lens,
                layer_id,
                allow_dst_elision=state_type == StateType.DSA,
            ):
                continue  # Elided by one peer; see the paired loop above.
            if item_lens[layer_id] != mapped_dst_lens[layer_id]:
                return (
                    f"{label} item length mismatch for positional "
                    f"entry {layer_id}: prefill={item_lens[layer_id]} "
                    f"decode={mapped_dst_lens[layer_id]}"
                )
        return None

    def _publish_peer_registration(
        self, mooncake_session_id: str, decode_kv_args: KVArgsRegisterInfo
    ) -> Optional[str]:
        """Record this peer's state-layout verdict, then publish its metadata.

        Publishing last stops a transfer from reading the new layout while the
        previous registration's verdict still stands. Returns the rejection
        reason, if any.
        """
        kv_layout_mismatch = self._kv_layout_mismatch(decode_kv_args)
        fully_checked, state_mismatch = self._validate_peer_state_layout(decode_kv_args)
        mismatch = kv_layout_mismatch or state_mismatch
        self.check_peer_aux_buffer_count(
            mooncake_session_id, len(decode_kv_args.dst_aux_ptrs)
        )
        with self.session_lock:
            self._unblacklist_session(mooncake_session_id)
            self.state_layout_rejections.pop(mooncake_session_id, None)
            self.state_strides_validated.discard(mooncake_session_id)
            if mismatch is not None:
                self.state_layout_rejections[mooncake_session_id] = mismatch
            elif fully_checked:
                self.state_strides_validated.add(mooncake_session_id)
            self.decode_kv_args_table[mooncake_session_id] = decode_kv_args
            self._peers[mooncake_session_id] = self._import_peer(
                mooncake_session_id, decode_kv_args
            )
        return mismatch

    def _reject_decode_without_fan_in(
        self, mooncake_session_id: str, required_dst_info_num: int
    ) -> None:
        """Reject a decode that does not pull from every KV-sharded prefill
        rank, as for a layout mismatch: every request from it fails instead of
        finishing with only some of its KV pages."""
        mismatch = self._kv_shard_fan_in_mismatch(required_dst_info_num)
        if mismatch is None:
            return
        with self.session_lock:
            if mooncake_session_id in self.state_layout_rejections:
                return
            self.state_layout_rejections[mooncake_session_id] = mismatch
        logger.error(
            "Rejecting transfers to decode session %s: %s",
            mooncake_session_id,
            mismatch,
        )

    def _import_peer(
        self, mooncake_session_id: str, decode_kv_args: KVArgsRegisterInfo
    ) -> PeerBuffers:
        # Keys follow the registration message's field order, as on decode.
        ptrs = (
            decode_kv_args.dst_kv_ptrs,
            decode_kv_args.dst_aux_ptrs,
            decode_kv_args.dst_state_data_ptrs,
        )
        keys = BufferKeys.for_buffers(*ptrs)
        bases = dict(keys.pair(*ptrs))
        if decode_kv_args.staging_base_ptr:
            bases[PEER_STAGING_KEY] = decode_kv_args.staging_base_ptr
        remote = self.transport.import_registration(
            session_id=mooncake_session_id, bases=bases
        )
        return PeerBuffers(remote=remote, keys=keys)

    def _kv_layout_mismatch(self, info: KVArgsRegisterInfo) -> Optional[str]:
        """Reject a decode peer whose KV page stride differs from ours.

        ``send_kvcache`` addresses the decode pool as ``dst_ptr + page *
        item_len`` with OUR ``item_len``. If the roles allocated different KV
        layouts (e.g. a DSA model whose prefill and decode pick different
        attention backends, or a different ``--kv-cache-dtype``), every page
        lands at the wrong offset and the last pages run past the peer's buffer.

        Checked for MLA pools, pools that publish KV layer ids, and plain MHA
        pools at the same attn TP size; not for TP-sliced MHA.
        """
        if (
            not self.kv_args.kv_item_lens
            or not info.dst_kv_item_lens
            or info.requires_dcp_relayout
            # `_validate_envelope_kv_layout` checks the unified-memory envelope.
            or get_memory().enable_unified_memory
            or get_parallel().enable_dsa_cache_layer_split
            # TP-sliced MHA (`send_kvcache_slice`) has a different stride by design.
            or not (
                self.is_mla_backend
                or self.is_hybrid_mla_backend
                or self.attn_tp_size == info.dst_attn_tp_size
            )
        ):
            return None
        try:
            if _uses_flat_entry_layout(
                mla_backend=self.is_mla_backend or self.is_hybrid_mla_backend,
                force_flat=False,
                has_layer_ids=bool(self.kv_args.kv_layer_ids or info.dst_kv_layer_ids),
                state_type=None,
                num_src_entries=len(self.kv_args.kv_data_ptrs),
                num_dst_entries=len(info.dst_kv_ptrs),
            ):
                mismatch = self._state_stride_mismatch(
                    num_src_entries=len(self.kv_args.kv_data_ptrs),
                    num_dst_entries=len(info.dst_kv_ptrs),
                    item_lens=self.kv_args.kv_item_lens,
                    dst_item_lens=info.dst_kv_item_lens,
                    src_layer_ids=self.kv_args.kv_layer_ids,
                    dst_layer_ids=info.dst_kv_layer_ids,
                )
            else:
                mismatch = self._mha_kv_stride_mismatch(info)
        except Exception as e:
            # Same policy as the state check: never kill the bootstrap thread.
            logger.warning(
                "Could not pre-check the KV layout for session %s: %s",
                info.mooncake_session_id,
                e,
            )
            return None
        if mismatch is None:
            return None
        return (
            f"PD KV layout mismatch ({mismatch}, page_size="
            f"{self.kv_args.page_size}). Prefill and decode allocated different "
            "KV cache layouts, e.g. different DSA attention backends "
            "(--dsa-prefill-backend / --dsa-decode-backend) or --kv-cache-dtype; "
            "use the same settings on both roles."
        )

    def _mha_kv_stride_mismatch(self, info: KVArgsRegisterInfo) -> Optional[str]:
        """Plain MHA K/V entries, paired as ``_send_kvcache_generic`` pairs them.

        Item lengths are parallel to pointers, so slicing them with
        ``get_mha_kv_ptrs_with_pp`` gives each sent entry's decode stride.
        """
        src_lens, dst_lens = self.kv_args.kv_item_lens, info.dst_kv_item_lens
        if len(src_lens) != len(self.kv_args.kv_data_ptrs) or len(dst_lens) != len(
            info.dst_kv_ptrs
        ):
            return None  # Lengths not parallel to the pointers: cannot pair them.
        if self.pp_size == 1 and len(src_lens) != len(dst_lens):
            # E.g. a decode-only draft KV: Ascend's PP1 sender pairs entries
            # positionally here, unlike the generic K/V split. Leave it unchecked.
            return None
        src_k, src_v, dst_k, dst_v, num_layers = self.get_mha_kv_ptrs_with_pp(
            src_lens, dst_lens
        )
        if num_layers > min(len(dst_k), len(dst_v)):
            return None  # The transfer rejects this layer count itself.
        start_layer = self.kv_args.prefill_start_layer
        for kind, src, dst in (("K", src_k, dst_k), ("V", src_v, dst_v)):
            for i in range(num_layers):
                if src[i] != dst[i]:
                    return (
                        f"KV {kind} item length mismatch for layer "
                        f"{start_layer + i}: prefill={src[i]} decode={dst[i]}"
                    )
        return None

    def _validate_peer_state_layout(
        self, registration_info: KVArgsRegisterInfo
    ) -> Tuple[bool, Optional[str]]:
        """Check every generic state component against one decode peer.

        Neither side changes its entry sizes after registering, so one verdict
        covers the whole session. Returns ``(fully_checked, mismatch_reason)``:
        a reason rejects the peer, ``fully_checked`` retires the per-transfer
        check.
        """
        if self.kv_shard_state_peer_only:
            mismatch = self._kv_shard_peer_mismatch(registration_info.dst_attn_tp_size)
            if mismatch is not None:
                return False, mismatch
        if (
            get_spec().speculative_algorithm == "DFLASH"
            # Bootstrap runs concurrently with temporary draft TP scopes.
            # Use the manager's captured target layout, not scoped CP flags.
            and self.state_tp_size != self.attn_tp_size
            and registration_info.dst_attn_tp_size != self.state_tp_size
            and not registration_info.dst_draft_rows_dcp_collapsed
            # A DFLASH draft KV ring has no draft KV entries to reslice: it
            # sends its replicated window rows as a DRAFT_RING state instead.
            and StateType.DRAFT_RING not in self.kv_args.state_types
        ):
            # Appended draft MHA KV uses physical TP shards, while target MLA
            # KV is replicated. The draft transfer cannot reslice those shards.
            # MLA drafts instead register one complete KV row per layer. Allow
            # those only when both peers publish the same single-entry layout
            # and token widths; equal widths alone can also occur for MHA.
            num_draft = self.kv_args.num_draft_entries
            draft_ids = self.kv_args.kv_layer_ids[-num_draft:]
            src_lens = self.kv_args.kv_item_lens[-num_draft:]
            dst_ids = registration_info.dst_kv_layer_ids
            dst_lens = registration_info.dst_kv_item_lens[-num_draft:]
            dst_page_scale = (
                registration_info.dst_dcp_size
                if registration_info.requires_dcp_relayout
                else 1
            )
            replicated_draft = (
                num_draft > 0
                and len(draft_ids) == len(set(draft_ids)) == num_draft
                and dst_ids[-num_draft:] == draft_ids
                and not set(draft_ids).intersection(dst_ids[:-num_draft])
                and len(src_lens) == len(dst_lens) == num_draft
                and all(
                    src > 0 and dst == src * dst_page_scale
                    for src, dst in zip(src_lens, dst_lens)
                )
            )
            if not replicated_draft:
                return False, (
                    "CP/TP-sharing DFLASH PD requires the same physical TP size: "
                    f"prefill={self.state_tp_size}, "
                    f"decode={registration_info.dst_attn_tp_size}"
                )
        state_types = getattr(self.kv_args, "state_types", [])
        if (
            StateType.DRAFT_RING in state_types
            and self.kv_args.draft_kv_ring_paged
            and registration_info.dst_attn_tp_size != self.attn_tp_size
            # MAXT-1 overlay: TP-up rings are head-sliced by _maxt_send_state_gathered.
            and not _maxt_gather_ok(self.attn_tp_size, registration_info.dst_attn_tp_size)
            # XFER-1: TP-down rings go through the staged state chunk (every writer, own head offset).
            and not self._xfer_state_stage_ok(registration_info)
        ):
            # An MHA draft's ring rows hold this rank's head shard, sent unsliced.
            return False, (
                "A DFLASH MHA draft KV ring needs the same attention TP size: "
                f"prefill={self.attn_tp_size}, "
                f"decode={registration_info.dst_attn_tp_size}"
            )
        fully_checked = True
        for i, st in enumerate(state_types):
            if not self._is_generic_kvcache_state_type(st):
                # Mamba, DSA tail and MiniMax send paths check their own layout.
                continue
            dst_data_ptrs = (
                registration_info.dst_state_data_ptrs[i]
                if i < len(registration_info.dst_state_data_ptrs)
                else []
            )
            dst_item_lens = (
                registration_info.dst_state_item_lens[i]
                if i < len(registration_info.dst_state_item_lens)
                else []
            )
            if not dst_data_ptrs or not dst_item_lens:
                # Nothing published for this component; let the send path report it.
                fully_checked = False
                continue
            if (
                st in (StateType.SWA, StateType.DRAFT_RING)
                and not self.is_mla_backend
                and not self.is_hybrid_mla_backend
                and _maxt_gather_ok(self.attn_tp_size, registration_info.dst_attn_tp_size)
            ):
                # MAXT-1 overlay: TP-up SWA pages / ring rows are head-sliced by
                # _maxt_send_state_gathered, so decode items are a head slice of
                # prefill items (ring: prefill 2 heads x 128 B, decode 1 head).
                # Check that the head split is consistent instead of equal lens.
                if st == StateType.DRAFT_RING:
                    try:
                        _maxt_total_heads(
                            st=st,
                            src_item=self.kv_args.state_item_lens[i][0],
                            dst_item=dst_item_lens[0],
                            tokens_per_item=1,
                            src_tp=self.attn_tp_size,
                            dst_tp=registration_info.dst_attn_tp_size,
                            target_total=0,
                        )
                    except Exception as e:
                        return False, f"MAXT: {st} TP-up ring layout: {e}"
                continue
            if st in (StateType.SWA, StateType.DRAFT_RING) and self._xfer_state_stage_ok(
                registration_info
            ):
                # XFER-1: TP-down SWA pages / ring rows are staged whole on the prefill
                # side and scattered at the writer's head offset on decode: decode
                # items hold ratio x the prefill item, entry for entry.
                err = _xfer_tpdown_item_check(
                    self.kv_args.state_data_ptrs[i],
                    self.kv_args.state_item_lens[i],
                    dst_data_ptrs,
                    dst_item_lens,
                    self.attn_tp_size // registration_info.dst_attn_tp_size,
                )
                if err is not None:
                    return False, f"XFER-1: {st} TP-down staged layout: {err}"
                continue
            try:
                mismatch = self._state_stride_mismatch(
                    num_src_entries=len(self.kv_args.state_data_ptrs[i]),
                    num_dst_entries=len(dst_data_ptrs),
                    item_lens=self.kv_args.state_item_lens[i],
                    dst_item_lens=dst_item_lens,
                    state_type=st,
                    force_flat=(
                        st in _REPLICATED_STATE_TYPES
                        or get_memory().enable_unified_memory
                    ),
                    src_layer_ids=(
                        self.kv_args.state_layer_ids[i]
                        if i < len(self.kv_args.state_layer_ids)
                        else []
                    ),
                    dst_layer_ids=(
                        registration_info.dst_state_layer_ids[i]
                        if i < len(registration_info.dst_state_layer_ids)
                        else []
                    ),
                )
            except Exception as e:
                # Pairing can reject a layout on its own; never let that kill
                # the bootstrap thread. Fall back to the send path's check.
                logger.warning(
                    "Could not pre-check %s layout for session %s: %s",
                    st,
                    registration_info.mooncake_session_id,
                    e,
                )
                fully_checked = False
                continue
            if mismatch is not None:
                return False, mismatch
        return fully_checked, None

    def _send_kvcache_generic(
        self,
        mooncake_session_id: str,
        item_lens: list[int],
        prefill_data_indices: npt.NDArray[np.int32],
        dst_data_indices: npt.NDArray[np.int32],
        executor: concurrent.futures.ThreadPoolExecutor,
        state_type: Optional[StateType] = None,
        force_flat: bool = False,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
        dst_device_data_indices: Optional[npt.NDArray[np.int32]] = None,
        dst_device_entries: Optional[Set[int]] = None,
        dst_item_lens: list[int] | None = None,
        bootstrap_room: Optional[int] = None,
        *,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ) -> int:
        """
        Generic KV cache transfer supporting both MHA and MLA architectures.
        This method is used by both send_kvcache (full pool) and maybe_send_extra.

        ``force_flat`` uses the MLA-style flat (single-buffer-per-layer) layout
        even on a non-MLA backend, for K-only state buffers (e.g. MiniMax sparse
        index) whose per-layer list must not be half-split into K/V.
        ``src_keys`` / ``dst_keys`` name the source and destination entries;
        ``dst_device_entries`` lists the destination entries that use
        ``dst_device_data_indices``.
        """
        # Host and device buffers may use different destination page spaces.
        # Build both transfer plans once, then select per destination buffer.
        prefill_kv_blocks, dst_kv_blocks = group_concurrent_contiguous(
            prefill_data_indices, dst_data_indices
        )
        device_prefill_kv_blocks = device_dst_kv_blocks = None
        if dst_device_data_indices is not None:
            device_prefill_kv_blocks, device_dst_kv_blocks = (
                group_concurrent_contiguous(
                    prefill_data_indices, dst_device_data_indices
                )
            )

        # Skipped once registration has cleared this peer's layout.
        if (
            dst_item_lens is not None
            and mooncake_session_id not in self.state_strides_validated
        ):
            mismatch = self._state_stride_mismatch(
                num_src_entries=len(src_keys),
                num_dst_entries=len(dst_keys),
                item_lens=item_lens,
                dst_item_lens=dst_item_lens,
                state_type=state_type,
                force_flat=force_flat,
                src_layer_ids=src_layer_ids,
                dst_layer_ids=dst_layer_ids,
            )
            if mismatch is not None:
                assert bootstrap_room is not None
                logger.error(mismatch)
                self.conclude_failure(
                    bootstrap_room=bootstrap_room,
                    failure_reason=mismatch,
                )
                return -1

        layers_params = self._generic_entry_pairs(
            num_src_entries=len(src_keys),
            num_dst_entries=len(dst_keys),
            item_lens=item_lens,
            dst_item_lens=dst_item_lens,
            state_type=state_type,
            force_flat=force_flat,
            src_layer_ids=src_layer_ids,
            dst_layer_ids=dst_layer_ids,
        )
        if layers_params is None:
            return -1

        kv_units = group_units(prefill_kv_blocks, dst_kv_blocks)
        device_kv_units = (
            group_units(device_prefill_kv_blocks, device_dst_kv_blocks)
            if device_prefill_kv_blocks is not None
            else None
        )

        def layer_copy(src_entry: int, dst_entry: int, item_len: int, units) -> Copy:
            return Copy(
                src=src_keys[src_entry],
                dst=dst_keys[dst_entry],
                ranges=units * item_len,
            )

        def make_layer_copy(src_entry: int, dst_entry: int, item_len: int) -> Copy:
            if dst_device_entries and dst_entry in dst_device_entries:
                assert device_kv_units is not None
                units = device_kv_units
            else:
                units = kv_units
            return layer_copy(src_entry, dst_entry, item_len, units)

        # Worker function for processing a single layer
        def process_layer(src_entry: int, dst_entry: int, item_len: int) -> int:
            return self._transfer_copies(
                mooncake_session_id, [make_layer_copy(src_entry, dst_entry, item_len)]
            )

        # Worker function for processing all layers in a batch
        def process_layers(layers_params: List[Tuple[int, int, int]]) -> int:
            return self._transfer_copies(
                mooncake_session_id,
                [make_layer_copy(*params) for params in layers_params],
            )

        if (
            self.enable_custom_mem_pool
            and self.custom_mem_pool_type != "INTRA_NODE_NVLINK"
        ):
            futures = [
                executor.submit(process_layer, *params) for params in layers_params
            ]
            return self._await_transfer_futures(futures)
        else:
            # Combining all layers' params in one batch transfer is more efficient
            # compared to using multiple threads. Preserve this legacy path unless
            # users explicitly opt in to bounded index batches.
            max_batch_indices = self.max_transfer_batch_indices
            if max_batch_indices <= 0 or prefill_data_indices.size <= max_batch_indices:
                return process_layers(layers_params)

            def process_index_batch(
                prefill_blocks,
                dst_blocks,
                device_prefill_blocks=None,
                device_dst_blocks=None,
            ) -> int:
                units = group_units(prefill_blocks, dst_blocks)
                device_units = (
                    group_units(device_prefill_blocks, device_dst_blocks)
                    if device_prefill_blocks is not None
                    else None
                )
                copies = []
                for src_entry, dst_entry, item_len in layers_params:
                    if dst_device_entries and dst_entry in dst_device_entries:
                        assert device_units is not None
                        copies.append(
                            layer_copy(src_entry, dst_entry, item_len, device_units)
                        )
                    else:
                        copies.append(layer_copy(src_entry, dst_entry, item_len, units))
                return self._transfer_copies(mooncake_session_id, copies)

            for start in range(
                0,
                prefill_data_indices.size,
                max_batch_indices,
            ):
                batch_prefill_blocks, batch_dst_blocks = group_concurrent_contiguous(
                    prefill_data_indices[start : start + max_batch_indices],
                    dst_data_indices[start : start + max_batch_indices],
                )
                batch_device_prefill_blocks = batch_device_dst_blocks = None
                if dst_device_data_indices is not None:
                    batch_device_prefill_blocks, batch_device_dst_blocks = (
                        group_concurrent_contiguous(
                            prefill_data_indices[start : start + max_batch_indices],
                            dst_device_data_indices[start : start + max_batch_indices],
                        )
                    )
                ret = process_index_batch(
                    batch_prefill_blocks,
                    batch_dst_blocks,
                    batch_device_prefill_blocks,
                    batch_device_dst_blocks,
                )
                if ret != 0:
                    return ret
            return 0

    def _generic_entry_pairs(
        self,
        *,
        num_src_entries: int,
        num_dst_entries: int,
        item_lens: list[int],
        dst_item_lens: list[int] | None,
        state_type: Optional[StateType],
        force_flat: bool,
        src_layer_ids: Optional[List[int]],
        dst_layer_ids: Optional[List[int]],
    ) -> Optional[List[Tuple[int, int, int]]]:
        """(src entry, dst entry, item_len) to copy, or None on a layout error."""
        src_entries = list(range(num_src_entries))
        dst_entries = list(range(num_dst_entries))
        # Decode pp size should be equal to prefill pp size or 1
        has_layer_ids = bool(src_layer_ids or dst_layer_ids)
        if _uses_flat_entry_layout(
            mla_backend=self.is_mla_backend or self.is_hybrid_mla_backend,
            force_flat=force_flat,
            has_layer_ids=has_layer_ids,
            state_type=state_type,
            num_src_entries=num_src_entries,
            num_dst_entries=num_dst_entries,
        ):
            # Layer IDs map PP-local buffers to global decode entries.
            # Registrations without them retain the existing PP mapping.
            if has_layer_ids:
                pairs = build_transfer_entry_pairs(
                    src_layer_ids,
                    dst_layer_ids,
                    num_src_entries,
                    num_dst_entries,
                    allow_positional_fallback=self.pp_size == 1,
                )
                # An entry elided on either side moves no bytes and has no
                # registered buffer to write into.
                return [
                    (i, j, item_lens[i])
                    for i, j in pairs
                    if not is_elided_entry(
                        item_lens[i],
                        dst_item_lens,
                        j,
                        allow_dst_elision=state_type == StateType.DSA,
                    )
                ]
            src_layers, dst_layers, layers_current_pp_stage = (
                self.get_mla_kv_ptrs_with_pp(src_entries, dst_entries, state_type)
            )
            mapped_dst_lens = None
            if dst_item_lens is not None:
                _, mapped_dst_lens, _ = self.get_mla_kv_ptrs_with_pp(
                    item_lens, dst_item_lens, state_type
                )
            return [
                (src_layers[layer_id], dst_layers[layer_id], item_lens[layer_id])
                for layer_id in range(layers_current_pp_stage)
                if not is_elided_entry(
                    item_lens[layer_id],
                    mapped_dst_lens,
                    layer_id,
                    allow_dst_elision=state_type == StateType.DSA,
                )
            ]
        src_k, src_v, dst_k, dst_v, layers_current_pp_stage = (
            self.get_mha_kv_ptrs_with_pp(src_entries, dst_entries)
        )
        # item_lens stores all K layers followed by all V layers.
        if layers_current_pp_stage > len(dst_k):
            logger.error(
                "Prefill transfer kvcache error, layers_current_pp_stage is out of range: "
                f"layers_current_pp_stage={layers_current_pp_stage}, len(dst_k_ptrs)={len(dst_k)}"
            )
            return None
        return [
            (src_k[layer_id], dst_k[layer_id], item_lens[layer_id])
            for layer_id in range(layers_current_pp_stage)
        ] + [
            (
                src_v[layer_id],
                dst_v[layer_id],
                item_lens[layers_current_pp_stage + layer_id],
            )
            for layer_id in range(layers_current_pp_stage)
        ]

    def _validate_envelope_kv_layout(
        self,
        dst_kv_ptrs: list[int],
        dst_kv_item_len: Optional[int],
        dst_attn_tp_size: Optional[int] = None,
    ) -> None:
        """Reject a peer whose KV registration shape differs from ours.

        The unified memory pool registers ONE whole-envelope region and
        addresses the destination as ``dst_ptr + page_id * item_len`` using OUR
        ``item_len``, so a peer on a different page size / spec, or without
        unified memory, would take envelope-sized blocks at the wrong offsets.
        Must run before the first RDMA write.

        Scoped to unified memory by config, not by region count: a non-unified
        PP stage owning a single full-attention layer also registers one region,
        and `_send_kvcache_generic` pairs that with the peer by layer id.
        """
        if not get_memory().enable_unified_memory:
            return
        if dst_attn_tp_size is not None and self.attn_tp_size != dst_attn_tp_size:
            # The unified mamba state ships as one whole-slot envelope with no
            # per-tensor dims, so `_send_mamba_state_slice` cannot reslice it and
            # silently falls back to an unsliced copy. Reject here, before any KV
            # is written, rather than in `maybe_send_extra` afterwards.
            raise RuntimeError(
                "--enable-unified-memory does not support different prefill / "
                f"decode attention TP sizes (prefill={self.attn_tp_size}, "
                f"decode={dst_attn_tp_size}): the whole-envelope state cannot "
                "be TP-resliced."
            )
        src_item_lens = self.kv_args.kv_item_lens
        if (
            len(src_item_lens) != 1
            or len(dst_kv_ptrs) != 1
            or dst_kv_item_len is None
            or src_item_lens[0] != dst_kv_item_len
        ):
            raise RuntimeError(
                "PD KV layout mismatch on the whole-envelope path: prefill has "
                f"{len(src_item_lens)} KV region(s) with item_lens="
                f"{src_item_lens}, decode has {len(dst_kv_ptrs)} with item_len="
                f"{dst_kv_item_len}. With --enable-unified-memory both sides "
                "must enable it and use the same page size and model spec."
            )

    def _await_transfer_futures(self, futures) -> int:
        """Await a chunk's per-layer RDMA writes; return the first non-zero status.
        cancel() is a no-op for a running future, so with deferred release on we
        still drain the running ones before returning (no write may outlive this
        call, which the drain-ack relies on). Off: original early-return."""
        ret = 0
        for future in concurrent.futures.as_completed(futures):
            try:
                status = future.result()
            except concurrent.futures.CancelledError:
                continue
            if status != 0 and ret == 0:
                ret = status
                for f in futures:
                    f.cancel()
                if not self.enable_deferred_decode_kv_release:
                    return ret
        return ret

    def send_kvcache(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        executor: concurrent.futures.ThreadPoolExecutor,
        dst_layer_ids: Optional[List[int]] = None,
        dst_device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
        dst_kv_item_len: Optional[int] = None,
        dst_attn_tp_size: Optional[int] = None,
        dst_num_draft_entries: Optional[int] = None,
    ):
        self._validate_envelope_kv_layout(
            dst_kv_ptrs, dst_kv_item_len, dst_attn_tp_size
        )
        dst_device_entries = None
        if dst_device_kv_indices is not None:
            compression_ratios = self.kv_args.mla_compression_ratios
            if compression_ratios is not None:
                if len(dst_kv_ptrs) == len(self.kv_args.kv_data_ptrs):
                    start = self.kv_args.prefill_start_layer
                    end = self.kv_args.prefill_end_layer
                    assert end is not None
                    compression_ratios = compression_ratios[start:end]
                host_backed_kv_count = sum(ratio == 4 for ratio in compression_ratios)
            else:
                # The remote target prefix is host-backed, even across PP stages;
                # only the draft suffix uses logical device page IDs. Only the
                # last prefill PP stage owns a draft runner, so a non-last stage
                # registers no local draft entries and must take the boundary
                # from the destination's registration.
                num_draft_entries = (
                    dst_num_draft_entries
                    if dst_num_draft_entries is not None
                    else self.kv_args.num_draft_entries
                )
                if not 0 < num_draft_entries < len(dst_kv_ptrs):
                    raise ValueError(
                        "HiSparse spec PD transfer requires an appended device-only "
                        "draft KV buffer"
                    )
                host_backed_kv_count = len(dst_kv_ptrs) - num_draft_entries
            dst_device_entries = set(range(host_backed_kv_count, len(dst_kv_ptrs)))
        return self._send_kvcache_generic(
            mooncake_session_id=mooncake_session_id,
            item_lens=self.kv_args.kv_item_lens,
            prefill_data_indices=prefill_kv_indices,
            dst_data_indices=dst_kv_indices,
            executor=executor,
            force_flat=get_memory().enable_unified_memory,
            src_layer_ids=self.kv_args.kv_layer_ids,
            dst_layer_ids=dst_layer_ids,
            dst_device_data_indices=dst_device_kv_indices,
            dst_device_entries=dst_device_entries,
            src_keys=self._local_keys.kv,
            dst_keys=self._peers[mooncake_session_id].keys.kv,
        )

    def _dsa_index_k_dcp_copies(
        self,
        index_k: _DcpIndexK,
        src_rows: npt.NDArray[np.int64],
        dst_rows: npt.NDArray[np.int64],
        pack_buffer,
        pack_offset_bytes: int,
    ) -> List[_DcpEntryCopy]:
        page_bytes = index_k.page_bytes
        page_size = self.kv_args.page_size
        value_bytes, scale_bytes = self.kv_args.dsa_index_k_token_bytes
        if (
            page_bytes != page_size * (value_bytes + scale_bytes)
            or (page_size * value_bytes) % scale_bytes
        ):
            raise ValueError(
                f"DSA index-K page of {page_bytes} bytes does not split into "
                f"{value_bytes}-byte keys and {scale_bytes}-byte scales"
            )
        copies = []
        # NOTE(kpham-sgl): a page holds its tokens' keys, then their scales;
        # each part is addressed in units of its own width.
        for width, offset in ((value_bytes, 0), (scale_bytes, page_size * value_bytes)):
            units_per_page = page_bytes // width
            src_units = (
                src_rows // page_size * units_per_page
                + (offset // width)
                + src_rows % page_size
            )
            dst_units = (
                dst_rows // page_size * units_per_page
                + (offset // width)
                + dst_rows % page_size
            )
            sources = [(key, 0) for key in index_k.src_keys]
            if pack_buffer is not None:
                from sglang.srt.disaggregation.common.dcp_pack import try_pack_dcp_src

                packed = try_pack_dcp_src(
                    pack_buffer=pack_buffer,
                    kv_data_ptrs=list(index_k.src_ptrs),
                    src_token_indices=src_units,
                    token_item_lens=[width] * len(index_k.src_ptrs),
                    pack_offset_bytes=pack_offset_bytes,
                )
                if packed is not None:
                    packed_ptrs, src_units = packed
                    sources = self._dcp_pack_sources(pack_buffer, packed_ptrs)
                    pack_offset_bytes += src_rows.size * width * len(index_k.src_ptrs)
            units = group_units(*group_concurrent_contiguous(src_units, dst_units))
            copies += [
                _DcpEntryCopy(
                    src=src,
                    src_offset=src_offset,
                    dst=dst,
                    dst_offset=0,
                    token_bytes=width,
                    units=units,
                )
                for (src, src_offset), dst in zip(sources, index_k.dst_keys)
            ]
        return copies

    def dsa_index_k_dcp_entries(
        self, registration_info: KVArgsRegisterInfo
    ) -> Optional[_DcpIndexK]:
        state_types = self.kv_args.state_types
        if StateType.DSA not in state_types:
            return None
        if self.kv_args.dsa_index_k_token_bytes is None:
            raise RuntimeError("PD DCP needs a token-shardable DSA index-K (no kpool)")
        i = state_types.index(StateType.DSA)
        src_entries, dst_entries, _ = self.get_mla_kv_ptrs_with_pp(
            list(range(len(self.kv_args.state_data_ptrs[i]))),
            list(range(len(registration_info.dst_state_data_ptrs[i]))),
            StateType.DSA,
        )
        src_lens, dst_lens, _ = self.get_mla_kv_ptrs_with_pp(
            self.kv_args.state_item_lens[i],
            registration_info.dst_state_item_lens[i],
            StateType.DSA,
        )
        pairs = [
            (src, dst, src_len)
            for src, dst, src_len, dst_len in zip(
                src_entries, dst_entries, src_lens, dst_lens
            )
            if src_len and dst_len
        ]
        if not pairs:
            return None
        page_bytes = {src_len for _, _, src_len in pairs}
        dst_page_bytes = {
            dst_len
            for src_len, dst_len in zip(src_lens, dst_lens)
            if src_len and dst_len
        }
        if len(page_bytes) != 1 or page_bytes != dst_page_bytes:
            raise RuntimeError(
                "PD DCP needs one DSA index-K page geometry on both peers, got "
                f"src={sorted(page_bytes)}, dst={sorted(dst_page_bytes)}"
            )
        local_keys = self._local_keys.state[i]
        peer_keys = self._peers[registration_info.mooncake_session_id].keys.state[i]
        return _DcpIndexK(
            src_keys=tuple(local_keys[src] for src, _, _ in pairs),
            dst_keys=tuple(peer_keys[dst] for _, dst, _ in pairs),
            src_ptrs=tuple(self.kv_args.state_data_ptrs[i][src] for src, _, _ in pairs),
            page_bytes=page_bytes.pop(),
        )

    def send_kvcache_dcp(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        *,
        dcp_token_item_lens: List[int],
        dst_dcp_size: int,
        dst_dcp_rank: int,
        src_page_offset: int,
        decode_prefix_len: int,
        num_kv_tokens: int,
        executor: concurrent.futures.ThreadPoolExecutor,
        dst_layer_ids: List[int],
        pack_buffer=None,
        dst_kv_item_lens: Optional[List[int]] = None,
        dst_tp_rank: int = 0,
        dst_attn_tp_size: Optional[int] = None,
        draft_rows_collapsed: bool = False,
        dsa_index_k: Optional[_DcpIndexK] = None,
    ) -> int:
        physical_page_size = self.kv_args.page_size

        if dst_kv_item_lens and len(dst_kv_item_lens) != len(dst_kv_ptrs):
            raise ValueError("PD DCP destination KV lengths must match its buffers")
        src_layer_ids = self.kv_args.kv_layer_ids
        if src_layer_ids or dst_layer_ids:
            dst_indices = resolve_dcp_dst_entry_indices(
                src_layer_ids,
                dst_layer_ids,
                len(self.kv_args.kv_data_ptrs),
                len(dst_kv_ptrs),
            )
            src_entries = list(range(len(self.kv_args.kv_data_ptrs)))
            dst_entries = list(dst_indices)
            if dst_kv_item_lens:
                dst_kv_item_lens = [dst_kv_item_lens[j] for j in dst_indices]
        else:
            src_entries, dst_entries, _ = self.get_mla_kv_ptrs_with_pp(
                list(range(len(self.kv_args.kv_data_ptrs))),
                list(range(len(dst_kv_ptrs))),
            )
            if dst_kv_item_lens:
                _, dst_kv_item_lens, _ = self.get_mla_kv_ptrs_with_pp(
                    self.kv_args.kv_item_lens, dst_kv_item_lens
                )
        src_kv_ptrs = [self.kv_args.kv_data_ptrs[i] for i in src_entries]
        src_keys = [self._local_keys.kv[i] for i in src_entries]
        peer_kv_keys = self._peers[mooncake_session_id].keys.kv
        dst_keys = [peer_kv_keys[j] for j in dst_entries]
        num_draft = self.kv_args.num_draft_entries
        num_target = len(src_kv_ptrs) - num_draft

        plan = build_dcp_token_transfer_plan(
            prefill_kv_indices,
            dst_kv_indices,
            physical_page_size=physical_page_size,
            dcp_size=dst_dcp_size,
            dcp_rank=dst_dcp_rank,
            src_page_offset=src_page_offset,
            decode_prefix_len=decode_prefix_len,
            num_kv_tokens=num_kv_tokens,
            draft_rows_collapsed=draft_rows_collapsed,
        )
        if plan.empty():
            return 0

        entry_copies = self._dcp_target_copies(
            plan=plan,
            pack_buffer=pack_buffer,
            src_ptrs=src_kv_ptrs[:num_target],
            token_bytes=dcp_token_item_lens[:num_target],
            src_keys=src_keys[:num_target],
            dst_keys=dst_keys[:num_target],
        )
        if dsa_index_k is not None and plan.target_src_token_indices.size:
            entry_copies += self._dsa_index_k_dcp_copies(
                dsa_index_k,
                plan.target_src_token_indices,
                plan.target_dst_token_indices,
                pack_buffer,
                pack_offset_bytes=(
                    plan.target_src_token_indices.size
                    * sum(dcp_token_item_lens[:num_target])
                    + plan.draft_src_token_indices.size
                    * sum(dcp_token_item_lens[num_target:])
                ),
            )
        draft_slices: List[_DcpDraftSlice] = []
        if num_draft > 0 and plan.draft_src_token_indices.size:
            draft_copies, draft_slices = self._dcp_draft_plan(
                plan=plan,
                draft_entries=range(num_target, num_target + num_draft),
                token_bytes=dcp_token_item_lens,
                dst_kv_item_lens=dst_kv_item_lens,
                dst_dcp_size=dst_dcp_size,
                dst_tp_rank=dst_tp_rank,
                dst_attn_tp_size=dst_attn_tp_size,
                draft_rows_collapsed=draft_rows_collapsed,
                src_keys=src_keys,
                dst_keys=dst_keys,
                pack_collapsed=draft_rows_collapsed and pack_buffer is not None,
            )
            entry_copies += draft_copies
            # Equal-width slices only exist to be packed (collapsed draft).
            to_pack = [
                s for s in draft_slices if s.src_token_bytes >= s.dst_token_bytes
            ]
            if pack_buffer is not None and to_pack:
                packed = self._pack_dcp_draft(
                    plan=plan,
                    pack_buffer=pack_buffer,
                    slices=to_pack,
                    src_ptrs=src_kv_ptrs,
                    dst_keys=dst_keys,
                    pack_offset_bytes=plan.target_src_token_indices.size
                    * sum(dcp_token_item_lens[:num_target]),
                )
                if packed:
                    entry_copies += packed
                    draft_slices = [
                        s for s in draft_slices if s.src_token_bytes < s.dst_token_bytes
                    ]

        def send_draft_slices(slices: List[_DcpDraftSlice]) -> int:
            batch_size = self.max_transfer_batch_indices
            if batch_size <= 0:
                batch_size = 4096
            for start in range(0, plan.draft_src_token_indices.size, batch_size):
                copies = _dcp_draft_slice_copies(
                    slices,
                    src_indices=plan.draft_src_token_indices[
                        start : start + batch_size
                    ],
                    dst_indices=plan.draft_dst_token_indices[
                        start : start + batch_size
                    ],
                    src_keys=src_keys,
                    dst_keys=dst_keys,
                )
                ret = self._transfer_copies(mooncake_session_id, copies)
                if ret != 0:
                    return ret
            return 0

        if self.enable_custom_mem_pool:
            futures = [
                executor.submit(
                    self._transfer_copies, mooncake_session_id, [c.to_copy()]
                )
                for c in entry_copies
            ]
            futures.extend(
                executor.submit(send_draft_slices, [s]) for s in draft_slices
            )
            try:
                return self._await_transfer_futures(futures)
            finally:
                if pack_buffer is not None:
                    concurrent.futures.wait(futures)

        ret = self._transfer_copies(
            mooncake_session_id, [c.to_copy() for c in entry_copies]
        )
        if ret != 0 or not draft_slices:
            return ret
        return send_draft_slices(draft_slices)

    def _dcp_pack_sources(
        self, pack_buffer, packed_ptrs: Sequence[int]
    ) -> List[Tuple[MooncakeBufferKey, int]]:
        """(key, offset) of each packed entry inside the registered pack buffer."""
        pack_base = pack_buffer.get_ptr()
        pack_key = self._staging_keys[pack_base]
        return [(pack_key, ptr - pack_base) for ptr in packed_ptrs]

    def _dcp_target_copies(
        self,
        *,
        plan,
        pack_buffer,
        src_ptrs: Sequence[int],
        token_bytes: Sequence[int],
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ) -> List[_DcpEntryCopy]:
        """Copies of the target entries, read from the pack buffer when they fit."""
        src_token_indices = plan.target_src_token_indices
        if not src_token_indices.size:
            return []
        sources = [(key, 0) for key in src_keys]
        if pack_buffer is not None:
            from sglang.srt.disaggregation.common.dcp_pack import try_pack_dcp_src

            packed = try_pack_dcp_src(
                pack_buffer=pack_buffer,
                kv_data_ptrs=src_ptrs,
                src_token_indices=src_token_indices,
                token_item_lens=token_bytes,
            )
            if packed is not None:
                packed_ptrs, src_token_indices = packed
                sources = self._dcp_pack_sources(pack_buffer, packed_ptrs)
        units = group_units(
            *group_concurrent_contiguous(
                src_token_indices, plan.target_dst_token_indices
            )
        )
        return [
            _DcpEntryCopy(
                src=src,
                src_offset=src_offset,
                dst=dst,
                dst_offset=0,
                token_bytes=width,
                units=units,
            )
            for (src, src_offset), dst, width in zip(sources, dst_keys, token_bytes)
        ]

    def _dcp_draft_plan(
        self,
        *,
        plan,
        draft_entries: Sequence[int],
        token_bytes: Sequence[int],
        dst_kv_item_lens: Optional[List[int]],
        dst_dcp_size: int,
        dst_tp_rank: int,
        dst_attn_tp_size: Optional[int],
        draft_rows_collapsed: bool,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
        pack_collapsed: bool = False,
    ) -> Tuple[List[_DcpEntryCopy], List[_DcpDraftSlice]]:
        """Draft entries with equal token widths copy whole tokens; the rest copy
        the head slice the two attention TP layouts share. With pack_collapsed,
        equal-width entries become full-width slices so a collapsed draft, which
        takes the target's strided rows, packs with the target instead of
        copying one block per token."""
        if not dst_kv_item_lens and dst_attn_tp_size not in (None, self.attn_tp_size):
            raise ValueError(
                "PD DCP with different draft TP sizes requires destination KV lengths"
            )
        units = group_units(
            *group_concurrent_contiguous(
                plan.draft_src_token_indices, plan.draft_dst_token_indices
            )
        )
        copies, slices = [], []
        for entry in draft_entries:
            src_width = token_bytes[entry]
            dst_width = src_width
            if dst_kv_item_lens:
                draft_page_scale = self.kv_args.page_size * (
                    1 if draft_rows_collapsed else dst_dcp_size
                )
                dst_width, remainder = divmod(dst_kv_item_lens[entry], draft_page_scale)
                if remainder or dst_width <= 0:
                    raise ValueError("Invalid PD DCP draft destination token width")
            if src_width == dst_width:
                if pack_collapsed:
                    slices.append(
                        _DcpDraftSlice(
                            entry=entry,
                            src_offset=0,
                            dst_offset=0,
                            src_token_bytes=src_width,
                            dst_token_bytes=dst_width,
                            copy_bytes=src_width,
                        )
                    )
                else:
                    copies.append(
                        _DcpEntryCopy(
                            src=src_keys[entry],
                            src_offset=0,
                            dst=dst_keys[entry],
                            dst_offset=0,
                            token_bytes=src_width,
                            units=units,
                        )
                    )
                continue
            if self.is_mla_backend:
                raise ValueError(
                    "PD DCP draft head slicing is unsupported for pure MLA: "
                    "dummy prefill senders may omit draft head shards"
                )
            copy_width = min(src_width, dst_width)
            if max(src_width, dst_width) % copy_width:
                raise ValueError("PD DCP draft KV head shards must divide evenly")
            if dst_attn_tp_size is None:
                raise ValueError(
                    "PD DCP draft head slicing requires destination TP size"
                )
            src_span = src_width * self.attn_tp_size
            dst_span = dst_width * dst_attn_tp_size
            src_rank = (self.kv_args.engine_rank % self.attn_tp_size) // max(
                1, src_span // dst_span
            )
            dst_rank = dst_tp_rank // max(1, dst_span // src_span)
            slices.append(
                _DcpDraftSlice(
                    entry=entry,
                    src_offset=(dst_rank * dst_width) % src_width,
                    dst_offset=(src_rank * src_width) % dst_width,
                    src_token_bytes=src_width,
                    dst_token_bytes=dst_width,
                    copy_bytes=copy_width,
                )
            )
        return copies, slices

    def _pack_dcp_draft(
        self,
        *,
        plan,
        pack_buffer,
        slices: Sequence[_DcpDraftSlice],
        src_ptrs: Sequence[int],
        dst_keys: Sequence[MooncakeBufferKey],
        pack_offset_bytes: int,
    ) -> Optional[List[_DcpEntryCopy]]:
        """Gather the draft head slices behind the packed target tokens, or None
        when they do not fit."""
        from sglang.srt.disaggregation.common.dcp_pack import try_pack_dcp_src

        packed = try_pack_dcp_src(
            pack_buffer=pack_buffer,
            kv_data_ptrs=[src_ptrs[s.entry] + s.src_offset for s in slices],
            src_token_indices=plan.draft_src_token_indices,
            token_item_lens=[s.copy_bytes for s in slices],
            src_token_item_lens=[s.src_token_bytes for s in slices],
            pack_offset_bytes=pack_offset_bytes,
        )
        if packed is None:
            return None
        packed_ptrs, packed_indices = packed
        units = group_units(
            *group_concurrent_contiguous(packed_indices, plan.draft_dst_token_indices)
        )
        return [
            _DcpEntryCopy(
                src=src,
                src_offset=src_offset,
                dst=dst_keys[s.entry],
                dst_offset=s.dst_offset,
                token_bytes=s.copy_bytes,
                units=units,
            )
            for (src, src_offset), s in zip(
                self._dcp_pack_sources(pack_buffer, packed_ptrs), slices
            )
        ]

    def send_kvcache_slice(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        dst_kv_item_len: int,
        executor: concurrent.futures.ThreadPoolExecutor,
        dst_layer_ids: Optional[List[int]] = None,
    ):
        """
        Sends KV cache slices from this Prefill rank to a target Decode rank,
        supporting generic M-to-N TP size configurations.

        NOTE: This implementation calls the transfer engine for each token slot within
        each page to ensure correctness for any page_size and head-slicing configuration.
        This may introduce performance overhead (increased TTFT) for long sequences.
        """
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
        )

        # Extract configuration
        src_kv_item_len = self.kv_args.kv_item_lens[0]
        page_size = self.kv_args.page_size

        # Use total KV head count (not per-rank) for correct head distribution.
        # Per-rank kv_head_num is max(1, total//tp) which loses info when total < tp.
        total_kv_heads = getattr(self.kv_args, "total_kv_head_num", 0)
        if total_kv_heads <= 0:
            total_kv_heads = self.kv_args.kv_head_num * self.attn_tp_size

        dst_heads_per_rank = max(1, total_kv_heads // dst_attn_tp_size)
        bytes_per_head_slice_to_send = (
            dst_kv_item_len // page_size // dst_heads_per_rank
        )

        (
            src_head_start_offset,
            num_heads_to_send,
            dst_head_start_offset,
            _,
        ) = compute_head_slice_params(
            self.attn_tp_size,
            dst_attn_tp_size,
            self.kv_args.engine_rank,
            dst_tp_rank,
            total_kv_heads,
        )

        src_data_ptrs = self.kv_args.kv_data_ptrs
        src_layer_ids = self.kv_args.kv_layer_ids
        if src_layer_ids or dst_layer_ids:
            # Draft buffers break the flat [K block, V block] layout, so pair by
            # layer ID instead of the half-split used by get_mha_kv_ptrs_with_pp.
            if any(
                item_len != src_kv_item_len for item_len in self.kv_args.kv_item_lens
            ):
                logger.error(
                    f"[{mooncake_session_id}] head-sliced transfer assumes one item "
                    f"length for every KV entry, got {set(self.kv_args.kv_item_lens)}"
                )
                return -1
            entry_pairs = build_transfer_entry_pairs(
                src_layer_ids,
                dst_layer_ids or [],
                len(src_data_ptrs),
                len(dst_kv_ptrs),
                allow_positional_fallback=self.pp_size == 1,
            )
        else:
            src_k, src_v, dst_k, dst_v, layers_current_pp_stage = (
                self.get_mha_kv_ptrs_with_pp(
                    list(range(len(src_data_ptrs))), list(range(len(dst_kv_ptrs)))
                )
            )
            entry_pairs = [
                (src_k[i], dst_k[i]) for i in range(layers_current_pp_stage)
            ] + [(src_v[i], dst_v[i]) for i in range(layers_current_pp_stage)]

        # Calculate precise byte offset and length for the sub-slice within the token
        src_head_slice_offset = src_head_start_offset * bytes_per_head_slice_to_send
        dst_head_slice_offset = dst_head_start_offset * bytes_per_head_slice_to_send
        heads_bytes_per_token_to_send = num_heads_to_send * bytes_per_head_slice_to_send

        # Sanity check: The data sub-slice to be sent should fit into the dst buffer.
        # This means heads_bytes_per_token_to_send <= (dst_kv_item_len // page_size)
        if heads_bytes_per_token_to_send > (dst_kv_item_len // page_size):
            logger.error(
                f"[{mooncake_session_id}] slice size ({heads_bytes_per_token_to_send}) exceeds "
                f"target token slot size ({dst_kv_item_len // page_size})"
            )
            return -1

        prefill_page_indices = prefill_kv_indices.reshape(-1, 1).astype(np.int64)
        decode_page_indices = dst_kv_indices.reshape(-1, 1).astype(np.int64)
        tokens_per_page = np.arange(page_size, dtype=np.int64).reshape(1, -1)
        bytes_per_token_on_prefill = src_kv_item_len // page_size
        bytes_per_token_on_decode = dst_kv_item_len // page_size
        src_token_slot_offsets = (
            tokens_per_page * bytes_per_token_on_prefill + src_head_slice_offset
        )
        dst_token_slot_offsets = (
            tokens_per_page * bytes_per_token_on_decode + dst_head_slice_offset
        )

        src_slice_offsets = (
            prefill_page_indices * src_kv_item_len + src_token_slot_offsets
        ).reshape(-1)
        dst_slice_offsets = (
            decode_page_indices * dst_kv_item_len + dst_token_slot_offsets
        ).reshape(-1)
        slice_ranges = np.empty((src_slice_offsets.size, 3), dtype=np.uint64)
        slice_ranges[:, 0] = src_slice_offsets
        slice_ranges[:, 1] = dst_slice_offsets
        slice_ranges[:, 2] = heads_bytes_per_token_to_send

        peer_kv_keys = self._peers[mooncake_session_id].keys.kv

        def process_layer_tp_aware(src_entry: int, dst_entry: int) -> int:
            return self._transfer_copies(
                mooncake_session_id,
                [
                    Copy(
                        src=self._local_keys.kv[src_entry],
                        dst=peer_kv_keys[dst_entry],
                        ranges=slice_ranges,
                    )
                ],
            )

        futures = [
            executor.submit(process_layer_tp_aware, src_entry, dst_entry)
            for src_entry, dst_entry in entry_pairs
        ]

        return self._await_transfer_futures(futures)

    def set_draft_kv_tensors(self, tensors: List[torch.Tensor]) -> None:
        """Draft K/V tensors in kv_data_ptrs order, for packing head slices on GPU."""
        self.draft_kv_tensors = tensors

    def _get_draft_head_packer(self):
        # Built on the first heterogeneous-TP send, so same-TP serving holds no staging.
        from sglang.srt.disaggregation.mooncake.draft_head_packer import (
            DraftHeadPacker,
        )

        with self._draft_head_packer_lock:
            if self._draft_head_packer is None:
                self._draft_head_packer = DraftHeadPacker(
                    tensors=self.draft_kv_tensors,
                    page_size=self.kv_args.page_size,
                    window_pages=self.kv_args.draft_window_pages,
                    register=self.engine.batch_register,
                )
            return self._draft_head_packer

    def send_kvcache_page_row_slice(
        self,
        *,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        dst_kv_item_lens: list[int],
        dst_layer_ids: List[int],
        executor: concurrent.futures.ThreadPoolExecutor,
        draft_start: int = 0,
    ) -> int:
        """Head-sliced send for the MSA-v1 NVFP4 page-row main KV and its draft KV.

        Draft KV is sent only for this chunk's pages from `draft_start` on.
        """
        from sglang.srt.disaggregation.common.head_slice_layout import (
            paged_segment_addresses,
        )

        try:
            segment_jobs, draft_segment_jobs, draft_jobs = (
                self._plan_head_sliced_entries(
                    dst_kv_ptrs=dst_kv_ptrs,
                    dst_tp_rank=dst_tp_rank,
                    dst_attn_tp_size=dst_attn_tp_size,
                    dst_kv_item_lens=dst_kv_item_lens,
                    dst_layer_ids=dst_layer_ids,
                )
            )
            # Built lazily: its staging allocation and registration can fail,
            # and a raise from this thread would stop the transfer worker.
            draft_head_packer = self._get_draft_head_packer() if draft_jobs else None
        except (ValueError, RuntimeError) as e:
            logger.error(f"[{mooncake_session_id}] head-sliced KV send: {e}")
            return -1

        def transfer(src, dst, lengths) -> int:
            if not src:
                return 0
            return self.engine.batch_transfer_sync(
                mooncake_session_id, src, dst, lengths
            )

        def transfer_segments(job, src_pages, dst_pages) -> int:
            return transfer(
                *paged_segment_addresses(
                    src_page_indices=src_pages,
                    dst_page_indices=dst_pages,
                    **job,
                )
            )

        futures = [
            executor.submit(transfer_segments, job, prefill_kv_indices, dst_kv_indices)
            for job in segment_jobs
        ]
        draft_src_pages = prefill_kv_indices[draft_start:]
        draft_dst_pages = dst_kv_indices[draft_start:]
        if len(draft_src_pages) > 0:
            futures += [
                executor.submit(
                    transfer_segments, job, draft_src_pages, draft_dst_pages
                )
                for job in draft_segment_jobs
            ]
            if draft_head_packer is not None:
                futures.append(
                    executor.submit(
                        draft_head_packer.send,
                        src_page_indices=draft_src_pages,
                        dst_page_indices=draft_dst_pages,
                        jobs=draft_jobs,
                        transfer=transfer,
                    )
                )
        return self._await_transfer_futures(futures)

    def _plan_head_sliced_entries(
        self,
        *,
        dst_kv_ptrs: list[int],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        dst_kv_item_lens: list[int],
        dst_layer_ids: List[int],
    ):
        """Byte segments for target entries, and for draft entries either GPU pack
        jobs or token-major byte segments.

        Draft entries are token-major. They are packed on GPU into one run per page
        when each decode page is a run of local heads; otherwise one run per token.
        """
        from sglang.srt.disaggregation.common.head_slice_layout import (
            page_row_head_segments,
            token_major_head_segments,
        )
        from sglang.srt.disaggregation.common.staging_buffer import (
            compute_head_slice_params,
        )
        from sglang.srt.disaggregation.mooncake.draft_head_packer import DraftEntryJob

        src_ptrs = self.kv_args.kv_data_ptrs
        src_item_lens = self.kv_args.kv_item_lens
        num_target_entries = len(src_ptrs) - self.kv_args.num_draft_entries
        page_size = self.kv_args.page_size
        draft_total_heads = self.kv_args.draft_kv_head_num * self.attn_tp_size
        tp_args = dict(
            src_attn_tp_size=self.attn_tp_size,
            dst_attn_tp_size=dst_attn_tp_size,
            src_tp_rank=self.kv_args.engine_rank,
            dst_tp_rank=dst_tp_rank,
        )
        main_segments, src_row_bytes, dst_row_bytes = page_row_head_segments(
            total_kv_heads=self.kv_args.total_kv_head_num,
            head_dim=self.kv_args.main_kv_head_dim,
            page_size=page_size,
            **tp_args,
        )
        pack_draft = (
            self.draft_kv_tensors is not None and dst_attn_tp_size >= self.attn_tp_size
        )
        segment_jobs, draft_segment_jobs, draft_jobs = [], [], []
        for i, j in build_transfer_entry_pairs(
            self.kv_args.kv_layer_ids, dst_layer_ids, len(src_ptrs), len(dst_kv_ptrs)
        ):
            if i < num_target_entries:
                if (
                    src_item_lens[i] != src_row_bytes
                    or dst_kv_item_lens[j] != dst_row_bytes
                ):
                    raise ValueError(
                        f"page row width mismatch at entry {i}: local "
                        f"{src_item_lens[i]} vs {src_row_bytes}, peer "
                        f"{dst_kv_item_lens[j]} vs {dst_row_bytes}"
                    )
                jobs = segment_jobs
                segments = main_segments
            elif pack_draft:
                head_start, num_heads, _, _ = compute_head_slice_params(
                    self.attn_tp_size,
                    dst_attn_tp_size,
                    self.kv_args.engine_rank,
                    dst_tp_rank,
                    draft_total_heads,
                )
                head_bytes = (
                    src_item_lens[i] // page_size // self.kv_args.draft_kv_head_num
                )
                if dst_kv_item_lens[j] != page_size * num_heads * head_bytes:
                    raise ValueError(
                        f"draft entry {i}: peer page {dst_kv_item_lens[j]} is not "
                        f"{num_heads} heads of {head_bytes} bytes"
                    )
                draft_jobs.append(
                    DraftEntryJob(
                        entry=i - num_target_entries,
                        dst_base_ptr=dst_kv_ptrs[j],
                        head_start=head_start,
                        num_heads=num_heads,
                    )
                )
                continue
            else:
                jobs = draft_segment_jobs
                segments = token_major_head_segments(
                    total_kv_heads=draft_total_heads,
                    src_item_len=src_item_lens[i],
                    dst_item_len=dst_kv_item_lens[j],
                    page_size=page_size,
                    **tp_args,
                )
            jobs.append(
                dict(
                    src_base_ptr=src_ptrs[i],
                    dst_base_ptr=dst_kv_ptrs[j],
                    src_page_bytes=src_item_lens[i],
                    dst_page_bytes=dst_kv_item_lens[j],
                    segments=segments,
                )
            )
        return segment_jobs, draft_segment_jobs, draft_jobs

    def send_aux(
        self,
        req: TransferInfo,
        prefill_aux_index: int,
        dst_aux_ptrs: list[int],
        dst_aux_item_lens: Optional[List[int]],
    ):
        # TODO(shangming): Fix me when nvlink_transport of Mooncake is bug-free
        if (
            self.enable_custom_mem_pool and self.custom_mem_pool_type == "NVLINK"
        ) or envs.SGLANG_MOONCAKE_SEND_AUX_TCP.get():
            return self.send_aux_tcp(req, prefill_aux_index, dst_aux_ptrs)

        prefill_aux_item_lens = self.kv_args.aux_item_lens
        if dst_aux_item_lens is None:
            dst_aux_item_lens = prefill_aux_item_lens

        peer_aux_keys = self._peers[req.mooncake_session_id].keys.aux
        copies = []
        # Stop at the shorter list; see check_peer_aux_buffer_count.
        for i in range(min(len(self.kv_args.aux_data_ptrs), len(dst_aux_ptrs))):
            length = prefill_aux_item_lens[i]
            copies.append(
                Copy(
                    src=self._local_keys.aux[i],
                    dst=peer_aux_keys[i],
                    ranges=copy_ranges(
                        [
                            (
                                length * prefill_aux_index,
                                dst_aux_item_lens[i] * req.dst_aux_index,
                                length,
                            )
                        ]
                    ),
                )
            )
        return self._transfer_copies(req.mooncake_session_id, copies)

    def send_aux_tcp(
        self,
        req: TransferInfo,
        prefill_aux_index: int,
        dst_aux_ptrs: list[int],
    ):
        prefill_aux_ptrs = self.kv_args.aux_data_ptrs
        prefill_aux_item_lens = self.kv_args.aux_item_lens

        for i in range(min(len(prefill_aux_ptrs), len(dst_aux_ptrs))):
            length = prefill_aux_item_lens[i]
            src_addr = prefill_aux_ptrs[i] + length * prefill_aux_index
            data = AuxDataCodec.serialize_data_from_buffer(src_addr, length)

            self.send_aux_data_to_endpoint(
                remote=req.endpoint,
                dst_port=req.dst_port,
                room=req.room,
                buffer_index=i,
                aux_index=req.dst_aux_index,
                data=data,
            )

        return 0

    def send_aux_data_to_endpoint(
        self,
        remote: str,
        dst_port: int,
        room: int,
        buffer_index: int,
        aux_index: int,
        data: bytes,
    ):
        na = NetworkAddress(remote, dst_port)
        aux = AuxData(
            room=room, buffer_index=buffer_index, aux_index=aux_index, data=data
        )
        frames = mooncake_legacy.encode_aux_data(aux)
        self._send_multipart_locked(na.to_tcp(), frames, is_ipv6=na.is_ipv6)

    def _on_aux_data(self, aux: AuxData) -> None:
        AuxDataCodec.deserialize_data_to_buffer(
            self.kv_args, aux.buffer_index, aux.aux_index, aux.data
        )
        logger.debug(
            f"Received AUX_DATA for bootstrap_room {aux.room} "
            f"with length:{len(aux.data)}"
        )

    def _get_dsa_cache_transfer_skip_flags(
        self, info: Optional[KVArgsRegisterInfo]
    ) -> Tuple[bool, bool]:
        skip_kv = False
        skip_state = False

        # Must be checked before the non-hybrid early return below, or every CP
        # rank re-sends the same state and we transfer it cp_size times over.
        # Prefill CP all-gathers before writing the pool, so every CP rank holds
        # the full state regardless of whether the pool is hybrid. We assume no
        # structure about the state rows, so we don't split them across CP ranks
        # -- just let rank 0 send the whole thing. Layer-split and page-sharded
        # DSA pools are exceptions: every owner must send its distinct state.
        if self._should_skip_cp_replicated_state_transfer():
            skip_state = True

        if not self.is_hybrid_mla_backend:
            return skip_kv, skip_state

        if info is not None and self.attn_tp_size > info.dst_attn_tp_size:
            sub_rank = (self.kv_args.engine_rank % self.attn_tp_size) % (
                self.attn_tp_size // info.dst_attn_tp_size
            )
            if sub_rank != 0:
                skip_kv = True
                # Hybrid-MLA KV is replicated across these source ranks, but
                # TP-sharded state needs every rank for the aggregation path.

        return skip_kv, skip_state

    def _is_generic_kvcache_state_type(self, st: StateType) -> bool:
        """State types sent via the page-indexed ``_send_kvcache_generic`` path
        (not the mamba-state path); subclasses extend for hardware components."""
        return st in (
            StateType.SWA,
            StateType.DSA,
            StateType.QSA_PENDING,
            StateType.QSA_COMPRESSED,
            StateType.SWA_RING,
            StateType.DRAFT_RING,
            StateType.CORRECTOR_RING,
            StateType.DSV4_REQUEST_STATE,
            StateType.REQUEST_ROW,
            StateType.BLOCK_SCALE,
            StateType.BLOCK_SCALE_SWA,
            StateType.DSV4_C128,
        )

    def _requires_exact_state_index_match(self, st: StateType) -> bool:
        """State types whose page lists are positional and must not be truncated."""
        return st in (
            StateType.QSA_PENDING,
            StateType.QSA_COMPRESSED,
            StateType.SWA_RING,
            StateType.DRAFT_RING,
            StateType.CORRECTOR_RING,
            StateType.DSV4_REQUEST_STATE,
            StateType.REQUEST_ROW,
            StateType.DSV4_C128,
        )

    def maybe_send_extra(
        self,
        req: TransferInfo,
        prefill_state_indices: List,
        executor: concurrent.futures.ThreadPoolExecutor,
        target_rank_registration_info: Optional[KVArgsRegisterInfo] = None,
        xfer_skip=(),
    ):
        rc = 0
        state_types = getattr(self.kv_args, "state_types", [])
        prefill_state_indices = align_window_tails(
            self.kv_args, prefill_state_indices, req.dst_state_indices
        )
        for i, st in enumerate(state_types):
            indices = (
                prefill_state_indices[i] if i < len(prefill_state_indices) else None
            )
            if indices is None:
                continue
            if i in xfer_skip:
                # XFER-1: already delivered by the staged TP-down state chunk.
                continue
            if (
                st == StateType.DSA
                and target_rank_registration_info is not None
                and target_rank_registration_info.requires_dcp_relayout
            ):
                continue
            src_keys = self._local_keys.state[i]
            src_item_lens = self.kv_args.state_item_lens[i]
            src_dim_per_tensor = (
                self.kv_args.state_dim_per_tensor[i]
                if i < len(self.kv_args.state_dim_per_tensor)
                else []
            )
            src_conv_shard_groups = getattr(self.kv_args, "state_conv_shard_groups", [])
            src_conv_shard_groups = (
                src_conv_shard_groups[i] if i < len(src_conv_shard_groups) else []
            )
            src_slice_outer_counts = getattr(
                self.kv_args, "state_slice_outer_counts", []
            )
            src_slice_outer_counts = (
                src_slice_outer_counts[i] if i < len(src_slice_outer_counts) else []
            )
            src_state_layer_ids = self.kv_args.state_layer_ids
            src_state_layer_ids = (
                src_state_layer_ids[i] if i < len(src_state_layer_ids) else []
            )
            if target_rank_registration_info is not None:
                peer_state_keys = self._peers[req.mooncake_session_id].keys.state
                dst_keys = peer_state_keys[i] if i < len(peer_state_keys) else ()
                dst_item_lens = (
                    target_rank_registration_info.dst_state_item_lens[i]
                    if i < len(target_rank_registration_info.dst_state_item_lens)
                    else []
                )
                dst_dim_per_tensor = (
                    target_rank_registration_info.dst_state_dim_per_tensor[i]
                    if i < len(target_rank_registration_info.dst_state_dim_per_tensor)
                    else []
                )
                dst_state_layer_ids = (
                    target_rank_registration_info.dst_state_layer_ids[i]
                    if i < len(target_rank_registration_info.dst_state_layer_ids)
                    else []
                )
            else:
                dst_item_lens, dst_dim_per_tensor = [], []
                dst_state_layer_ids = []
                dst_keys = ()
            dst_indices = (
                req.dst_state_indices[i] if i < len(req.dst_state_indices) else []
            )

            if st == StateType.MAMBA:
                if (not src_dim_per_tensor or not dst_dim_per_tensor) and list(
                    src_item_lens
                ) != list(dst_item_lens):
                    raise RuntimeError(
                        "Mamba state layouts differ between prefill and decode "
                        f"(src item_lens={src_item_lens}, dst item_lens="
                        f"{dst_item_lens}) and no per-tensor dim metadata is "
                        "available to reslice. With --enable-unified-memory, "
                        "prefill and decode must both enable it and use equal "
                        "attention TP sizes."
                    )
                if (
                    target_rank_registration_info is not None
                    and self.state_tp_size
                    != target_rank_registration_info.dst_attn_tp_size
                ):
                    rc = (
                        self._send_mamba_state_slice(
                            req,
                            indices,
                            src_item_lens,
                            src_dim_per_tensor,
                            dst_indices,
                            dst_item_lens,
                            dst_dim_per_tensor,
                            target_rank_registration_info.dst_tp_rank,
                            target_rank_registration_info.dst_attn_tp_size,
                            src_conv_shard_groups,
                            src_slice_outer_counts,
                            src_state_layer_ids,
                            dst_state_layer_ids,
                            src_keys=src_keys,
                            dst_keys=dst_keys,
                        )
                        or rc
                    )
                else:
                    rc = (
                        self._send_mamba_state(
                            req,
                            indices,
                            src_item_lens,
                            dst_indices,
                            src_state_layer_ids,
                            dst_state_layer_ids,
                            dst_item_lens,
                            src_keys=src_keys,
                            dst_keys=dst_keys,
                        )
                        or rc
                    )
            elif st == StateType.DSA_TAIL:
                rc = (
                    self._send_slot_state(
                        req,
                        src_item_lens,
                        dst_item_lens,
                        list(indices),
                        list(dst_indices),
                        st.value,
                        src_keys=src_keys,
                        dst_keys=dst_keys,
                    )
                    or rc
                )
            elif self._is_generic_kvcache_state_type(st):
                if st in (
                    StateType.DRAFT_RING,
                    StateType.CORRECTOR_RING,
                    StateType.REQUEST_ROW,
                ) and not (src_keys and dst_keys):
                    # A side without the draft (a PP stage, or a peer whose
                    # draft KV ring resolved off) registered empty slots.
                    continue
                is_qwen4_qsa_state = st in (
                    StateType.QSA_PENDING,
                    StateType.QSA_COMPRESSED,
                )
                # Identical on every prefill rank that writes one decode rank: one
                # region per entry, no head slicing, one elected sender.
                is_replicated_state = st in _REPLICATED_STATE_TYPES
                has_heterogeneous_attn_tp = (
                    target_rank_registration_info is not None
                    and self.attn_tp_size
                    != target_rank_registration_info.dst_attn_tp_size
                )
                if (
                    has_heterogeneous_attn_tp
                    and st in (StateType.SWA, StateType.DRAFT_RING)
                    and not self.is_mla_backend
                    and not self.is_hybrid_mla_backend
                    and _maxt_gather_ok(
                        self.attn_tp_size,
                        target_rank_registration_info.dst_attn_tp_size,
                    )
                ):
                    # A local gather error (layout check, scratch allocation) fails
                    # this request only and stops its remaining state; it must not
                    # end the transfer worker or blacklist the session. The send
                    # itself never raises (_maxt_send_scratch turns a transport
                    # exception into a nonzero rc); a sticky CUDA fault and the
                    # retired-scratch limit propagate to the worker's handler.
                    try:
                        gather_rc = self._maxt_send_state_gathered(
                            req=req,
                            st=st,
                            src_indices=list(indices),
                            dst_indices=list(dst_indices),
                            # p1207 port: 1207 passes buffer keys here; MAXT needs raw pointers
                            src_data_ptrs=list(self.kv_args.state_data_ptrs[i]),
                            src_item_lens=src_item_lens,
                            dst_data_ptrs=list(
                                target_rank_registration_info.dst_state_data_ptrs[i]
                                if i < len(target_rank_registration_info.dst_state_data_ptrs)
                                else []
                            ),
                            dst_item_lens=dst_item_lens,
                            dst_tp_rank=target_rank_registration_info.dst_tp_rank,
                            dst_attn_tp_size=(
                                target_rank_registration_info.dst_attn_tp_size
                            ),
                        )
                    except Exception as exc:
                        if _is_cuda_fatal(exc):
                            raise
                        logger.exception(
                            "TP-up %s state gather failed for room %s", st, getattr(req, "room", None)
                        )
                        # An earlier transport failure keeps its own rc.
                        return rc or _STATE_LOCAL_FAIL
                    rc = gather_rc or rc
                    continue
                slice_kv_heads = (
                    has_heterogeneous_attn_tp
                    and not self.is_mla_backend
                    and not self.is_hybrid_mla_backend
                    and not is_replicated_state
                )
                if slice_kv_heads and st != StateType.SWA:
                    raise RuntimeError(
                        f"PD Disaggregation does NOT support PD different TP sizes for non-MLA {st.upper()} hybrid models yet."
                    )
                if is_qwen4_qsa_state and target_rank_registration_info is not None:
                    # Reject QSA state layout mismatches up front.
                    if len(dst_item_lens) != len(dst_keys):
                        raise RuntimeError(
                            f"Replicated {st.upper()} destination pointer/item-length "
                            "metadata is inconsistent: "
                            f"dst ptrs={len(dst_keys)} lens={len(dst_item_lens)}"
                        )
                    qsa_entry_pairs = build_transfer_entry_pairs(
                        src_state_layer_ids,
                        dst_state_layer_ids,
                        len(src_keys),
                        len(dst_keys),
                        allow_positional_fallback=self.pp_size == 1,
                    )
                    layout_mismatches = [
                        (i, j, src_item_lens[i], dst_item_lens[j])
                        for i, j in qsa_entry_pairs
                        if src_item_lens[i] != dst_item_lens[j]
                    ]
                    if layout_mismatches:
                        raise RuntimeError(
                            f"Replicated {st.upper()} layout differs between mapped "
                            "prefill and decode entries: "
                            f"{layout_mismatches}"
                        )
                if has_heterogeneous_attn_tp and is_replicated_state:
                    local_tp_rank_in_group = (
                        self.kv_args.engine_rank % self.attn_tp_size
                    )
                    if not should_send_replicated_state(
                        src_attn_tp_size=self.attn_tp_size,
                        dst_attn_tp_size=(
                            target_rank_registration_info.dst_attn_tp_size
                        ),
                        local_tp_rank_in_group=local_tp_rank_in_group,
                    ):
                        continue
                src_indices = list(indices)
                dst_indices_local = list(dst_indices)
                if st == StateType.DSA and get_parallel().enable_kv_cache_sharding:
                    src_indices, dst_indices_local = self._prepare_sharded_dsa_indices(
                        src_indices, dst_indices_local
                    )
                    if len(src_indices) == 0:
                        continue
                if (
                    st == StateType.DSV4_REQUEST_STATE
                    and len(src_indices) == 0
                    and len(dst_indices_local) == 0
                ):
                    continue
                if len(src_indices) != len(dst_indices_local):
                    # These components are position- or request-indexed:
                    # truncating silently misaligns rows and corrupts KV.
                    # Paged SWA/DSA tolerate a 1-page drift -> keep the
                    # lenient truncation below.
                    if self._requires_exact_state_index_match(st):
                        raise RuntimeError(
                            f"{st.upper()} state index length mismatch: "
                            f"prefill={len(src_indices)}, dst={len(dst_indices_local)}"
                        )
                    logger.warning(
                        f"len(prefill_state_indices) = {len(src_indices)}, len(dst_state_indices) = {len(dst_indices_local)}"
                    )
                    if len(src_indices) > len(dst_indices_local):
                        src_indices = src_indices[: len(dst_indices_local)]
                    else:
                        dst_indices_local = dst_indices_local[: len(src_indices)]
                if st == StateType.DRAFT_RING:
                    src_indices, dst_indices_local = draft_kv_ring_row_pairs(
                        src_indices, dst_indices_local
                    )
                    if not src_indices:
                        continue
                if slice_kv_heads:
                    rc = (
                        self._send_swa_state_slice(
                            req=req,
                            prefill_swa_page_indices=src_indices,
                            src_state_item_lens=src_item_lens,
                            dst_swa_page_indices=dst_indices_local,
                            dst_state_item_lens=dst_item_lens,
                            dst_tp_rank=target_rank_registration_info.dst_tp_rank,
                            dst_attn_tp_size=(
                                target_rank_registration_info.dst_attn_tp_size
                            ),
                            executor=executor,
                            src_keys=src_keys,
                            dst_keys=dst_keys,
                        )
                        or rc
                    )
                    continue
                rc = (
                    self._send_kvcache_generic(
                        mooncake_session_id=req.mooncake_session_id,
                        item_lens=src_item_lens,
                        prefill_data_indices=np.array(src_indices, dtype=np.int32),
                        dst_data_indices=np.array(dst_indices_local, dtype=np.int32),
                        executor=executor,
                        state_type=st,
                        # Two independent reasons to keep the flat layout.
                        # QSA's per-layer list must not be half-split into K/V;
                        # neither must a unified sub-pool's single region, which
                        # holds every layer's K and V per slot envelope -- the
                        # MHA branch would compute zero layers and ship nothing
                        # (same reason as in `send_kvcache`).
                        force_flat=(
                            is_replicated_state or get_memory().enable_unified_memory
                        ),
                        src_layer_ids=src_state_layer_ids,
                        dst_layer_ids=dst_state_layer_ids,
                        dst_item_lens=dst_item_lens,
                        bootstrap_room=req.room,
                        src_keys=src_keys,
                        dst_keys=dst_keys,
                    )
                    or rc
                )
                if self.request_status.get(req.room, KVPoll.Failed) == KVPoll.Failed:
                    return rc
            elif st in (StateType.MINIMAX_INDEX_K, StateType.MINIMAX_DENSE_KV):
                # Compacted per-stage layer lists pair by global layer id; under
                # PP, build_transfer_entry_pairs rejects a peer without ids.
                dst_attn_tp_size = (
                    self.attn_tp_size
                    if target_rank_registration_info is None
                    else target_rank_registration_info.dst_attn_tp_size
                )
                if dst_attn_tp_size != self.attn_tp_size:
                    if st == StateType.MINIMAX_DENSE_KV:
                        raise RuntimeError(
                            "PD disagg: heterogeneous TP not supported for MiniMax "
                            "dense KV state."
                        )
                    # The index state is replicated per rank: with fewer decode
                    # ranks, one of the prefill ranks feeding a decode rank sends it.
                    if (
                        self.attn_tp_size > dst_attn_tp_size
                        and self.kv_args.engine_rank
                        % (self.attn_tp_size // dst_attn_tp_size)
                    ):
                        continue
                src_indices = list(indices)
                dst_indices_local = list(dst_indices)
                if st == StateType.MINIMAX_DENSE_KV:
                    if len(src_indices) != len(dst_indices_local):
                        raise RuntimeError(
                            f"{st.value} state index length mismatch: "
                            f"prefill={len(src_indices)}, dst={len(dst_indices_local)}"
                        )
                elif len(src_indices) > len(dst_indices_local):
                    src_indices = src_indices[: len(dst_indices_local)]
                elif len(src_indices) < len(dst_indices_local):
                    dst_indices_local = dst_indices_local[: len(src_indices)]
                rc = (
                    self._send_kvcache_generic(
                        mooncake_session_id=req.mooncake_session_id,
                        item_lens=src_item_lens,
                        prefill_data_indices=np.array(src_indices, dtype=np.int32),
                        dst_data_indices=np.array(dst_indices_local, dtype=np.int32),
                        executor=executor,
                        state_type=st,
                        force_flat=True,
                        src_layer_ids=src_state_layer_ids,
                        dst_layer_ids=dst_state_layer_ids,
                        src_keys=src_keys,
                        dst_keys=dst_keys,
                    )
                    or rc
                )
        return rc

    def _send_slot_state(
        self,
        req: TransferInfo,
        src_item_lens: list[int],
        dst_item_lens: list[int],
        src_indices: list[int],
        dst_indices: list[int],
        label: str,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ) -> int:
        try:
            dst_entries = slice_dsa_tail_dst_ptrs_for_pp(
                list(range(len(src_keys))),
                list(range(len(dst_keys))),
                self.kv_args.prefill_start_layer,
                self.kv_args.prefill_end_layer,
            )
            dst_item_lens = slice_dsa_tail_dst_ptrs_for_pp(
                list(range(len(src_keys))),
                dst_item_lens,
                self.kv_args.prefill_start_layer,
                self.kv_args.prefill_end_layer,
            )
            if not (
                len(src_keys)
                == len(dst_entries)
                == len(src_item_lens)
                == len(dst_item_lens)
            ):
                raise ValueError(
                    "DSA tail pointer metadata mismatch: "
                    f"src_ptrs={len(src_keys)}, dst_ptrs={len(dst_entries)}, "
                    f"src_item_lens={len(src_item_lens)}, "
                    f"dst_item_lens={len(dst_item_lens)}"
                )
            copies = []
            for src_entry, (src_len, dst_entry, dst_len) in enumerate(
                zip(src_item_lens, dst_entries, dst_item_lens)
            ):
                # Zero pointers make the helper's addresses offsets into each entry.
                blocks = build_dsa_tail_transfer_blocks(
                    [0], [src_len], [0], src_indices, dst_indices, [dst_len]
                )
                # A zero-row indexShare entry yields no blocks and is not registered.
                if blocks:
                    copies.append(
                        Copy(
                            src=src_keys[src_entry],
                            dst=dst_keys[dst_entry],
                            ranges=copy_ranges(blocks),
                        )
                    )
        except ValueError as exc:
            logger.error("%s: %s", label, exc)
            return -1
        return self._transfer_copies(req.mooncake_session_id, copies)

    def _send_mamba_state(
        self,
        req: TransferInfo,
        prefill_mamba_index: list,
        src_state_item_lens: list[int],
        dst_mamba_index: list,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
        dst_state_item_lens: Optional[list[int]] = None,
        *,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ):
        assert len(prefill_mamba_index) == 1, "Mamba should have single state index"

        copies = []
        pairs = build_transfer_entry_pairs(
            src_layer_ids or [],
            dst_layer_ids or [],
            len(src_keys),
            len(dst_keys),
            allow_positional_fallback=self.pp_size == 1,
        )
        for i, j in pairs:
            length = src_state_item_lens[i]
            if dst_state_item_lens and length != dst_state_item_lens[j]:
                raise RuntimeError(
                    "Prefill/Decode Mamba slot size mismatch "
                    f"(src={length}, dst={dst_state_item_lens[j]}). "
                    "Configure matching persistent state layouts on both peers."
                )
            copies.append(
                Copy(
                    src=src_keys[i],
                    dst=dst_keys[j],
                    ranges=copy_ranges(
                        [
                            (
                                length * int(prefill_mamba_index[0]),
                                length * int(dst_mamba_index[0]),
                                length,
                            )
                        ]
                    ),
                )
            )

        return self._transfer_copies(req.mooncake_session_id, copies)

    def _send_mamba_state_slice(
        self,
        req: TransferInfo,
        prefill_mamba_index: list,
        src_state_item_lens: list[int],
        src_state_dim_per_tensor: list[int],
        dst_mamba_index: list,
        dst_state_item_lens: list[int],
        dst_state_dim_per_tensor: list[int],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        src_state_conv_shard_groups: list = None,
        src_state_slice_outer_counts: list[int] = None,
        src_layer_ids: Optional[List[int]] = None,
        dst_layer_ids: Optional[List[int]] = None,
        *,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ):
        """Transfer Mamba states with TP slice support.

        Mamba state layout:
        - conv_state: [num_layers, size+1, conv_dim/tp, conv_kernel-1]
        - temporal_state: [num_layers, size+1, num_heads/tp, head_dim, state_size]

        The 3rd dimension is sliced by TP. When prefill and decode have different
        attn_tp_size, we slice the state accordingly. GDN conv_state is the
        concatenation [query | key | value] with each sub-block head-sharded
        independently, so on the scatter path it is sliced per sub-block via
        ``src_state_conv_shard_groups`` (see
        compute_mamba_state_slice_byte_blocks).
        """
        logger.warning_once(
            "Using Mamba state slice transfer for different runtime attention TP "
            f"sizes: prefill={self.state_tp_size}, decode={dst_attn_tp_size}. "
            "Performance may be affected."
        )
        assert len(prefill_mamba_index) == 1, "Mamba should have single state index"

        # If no dimension info available, fall back to regular transfer
        if not src_state_dim_per_tensor or not dst_state_dim_per_tensor:
            return self._send_mamba_state(
                req,
                prefill_mamba_index,
                src_state_item_lens,
                dst_mamba_index,
                src_layer_ids,
                dst_layer_ids,
                dst_state_item_lens,
                src_keys=src_keys,
                dst_keys=dst_keys,
            )

        local_tp_rank_in_group = self.kv_args.engine_rank % self.state_tp_size
        dst_tp_rank_in_group = dst_tp_rank % dst_attn_tp_size

        copies = []
        pairs = build_transfer_entry_pairs(
            src_layer_ids or [],
            dst_layer_ids or [],
            len(src_keys),
            len(dst_keys),
            allow_positional_fallback=self.pp_size == 1,
        )
        for i, j in pairs:
            src_item_len = src_state_item_lens[i]
            dst_item_len = dst_state_item_lens[j]
            src_dim = src_state_dim_per_tensor[i]
            dst_dim = dst_state_dim_per_tensor[j]

            conv_shard_groups = (
                src_state_conv_shard_groups[i]
                if src_state_conv_shard_groups and i < len(src_state_conv_shard_groups)
                else None
            )
            outer_count = (
                src_state_slice_outer_counts[i]
                if src_state_slice_outer_counts
                and i < len(src_state_slice_outer_counts)
                else 1
            )
            src_slot = src_item_len * int(prefill_mamba_index[0])
            dst_slot = dst_item_len * int(dst_mamba_index[0])
            blocks = compute_mamba_state_slice_byte_blocks(
                src_item_len=src_item_len,
                dst_item_len=dst_item_len,
                src_dim=src_dim,
                dst_dim=dst_dim,
                outer_count=outer_count,
                src_attn_tp_size=self.state_tp_size,
                dst_attn_tp_size=dst_attn_tp_size,
                dst_tp_rank_in_group=dst_tp_rank_in_group,
                local_tp_rank_in_group=local_tp_rank_in_group,
                conv_shard_groups=conv_shard_groups,
            )
            copies.append(
                Copy(
                    src=src_keys[i],
                    dst=dst_keys[j],
                    ranges=copy_ranges(
                        (src_slot + src_offset, dst_slot + dst_offset, length)
                        for src_offset, dst_offset, length in blocks
                    ),
                )
            )

        return self._transfer_copies(req.mooncake_session_id, copies)

    def _dw2_send_kv_tpup(self, mooncake_session_id, prefill_kv_indices, info, dst_kv_indices) -> int:
        """DWDP-2: TP-up full-attention KV, direct into the decode KV pool (see _DW2_TPUP).

        Per batch of <= DW2_TPUP_BATCH_MB of scratch: one GPU gather of this rank's head slice for the target
        decode rank (8-byte lanes) into a registered scratch laid out [entry][page][token][heads][dim] = decode
        pages, then one transfer per run of consecutive decode pages per entry.
        """
        from sglang.srt.disaggregation.common.staging_buffer import (
            _fused_gather_to_staging_kernel,
            compute_head_slice_params,
            resolve_total_kv_heads,
        )

        src_all = list(self.kv_args.kv_data_ptrs)
        src_lens_all = list(self.kv_args.kv_item_lens)
        dst_all = list(info.dst_kv_ptrs)
        dst_lens_all = list(info.dst_kv_item_lens or [])
        src_ids = self.kv_args.kv_layer_ids
        dst_ids = info.dst_kv_layer_ids
        if src_ids or dst_ids:
            pairs = build_transfer_entry_pairs(
                src_ids, dst_ids, len(src_all), len(dst_all),
                allow_positional_fallback=self.pp_size == 1,
            )
        else:
            nsrc, ndst = len(src_all) // 2, len(dst_all) // 2
            if nsrc != ndst or self.pp_size > 1:
                raise RuntimeError(f"DWDP-2 TP-up: unpaired KV entries {len(src_all)} vs {len(dst_all)}")
            pairs = [(i, i) for i in range(nsrc)] + [(nsrc + i, ndst + i) for i in range(nsrc)]
        src_ptrs = [src_all[i] for i, _ in pairs]
        src_item = src_lens_all[pairs[0][0]]
        dst_ptrs = [dst_all[j] for _, j in pairs]
        dst_item = (
            dst_lens_all[pairs[0][1]] if dst_lens_all else int(info.dst_kv_item_len or 0)
        )
        if any(src_lens_all[i] != src_item for i, _ in pairs) or (
            dst_lens_all and any(dst_lens_all[j] != dst_item for _, j in pairs)
        ):
            raise RuntimeError("DWDP-2 TP-up: non-uniform KV item lens")
        page = self.kv_args.page_size
        total = resolve_total_kv_heads(self.kv_args, self.attn_tp_size)
        src_heads = total // self.attn_tp_size
        head_bytes = src_item // (page * src_heads)
        src_head_start, nh, dst_head_start, _ = compute_head_slice_params(
            src_attn_tp_size=self.attn_tp_size,
            dst_attn_tp_size=info.dst_attn_tp_size,
            src_tp_rank=self.kv_args.engine_rank,
            dst_tp_rank=info.dst_tp_rank,
            total_kv_heads=total,
        )
        tok_bytes = nh * head_bytes
        if dst_head_start != 0 or page * tok_bytes != dst_item or head_bytes % 8 or src_head_start * head_bytes % 8:
            raise RuntimeError(
                f"DWDP-2 TP-up: layout src_item {src_item} dst_item {dst_item} heads {src_heads}->{nh} "
                f"start {src_head_start}/{dst_head_start} head_bytes {head_bytes}"
            )
        src_idx = np.asarray(prefill_kv_indices, dtype=np.int64)
        dst_arr = np.asarray(dst_kv_indices, dtype=np.int64)
        n = min(len(src_idx), len(dst_arr))
        if n == 0:
            return 0
        n_e = len(src_ptrs)
        per_page_all = dst_item * n_e
        bp = max(1, (_DW2_BATCH_MB << 20) // per_page_all)
        scratch = self._maxt_scratch(min(n, bp) * per_page_all)
        gpu = self.kv_args.gpu_id
        dev = torch.device("cuda", gpu)
        base = scratch.get_ptr()
        L = 8  # gather in 8-byte lanes
        nblk = 0
        with torch.cuda.device(gpu):
            ptr_tab = torch.tensor(src_ptrs, dtype=torch.int64, device=dev)
            stream = scratch.get_gather_stream()
            for a0 in range(0, n, bp):
                b0 = min(n, a0 + bp)
                m = b0 - a0
                per_entry = m * dst_item
                t0 = X2.now()
                stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(stream):
                    idx = torch.from_numpy(src_idx[a0:b0]).to(dev, non_blocking=True)
                    out = scratch.buffer[: per_entry * n_e].view(torch.int64)
                    grid = (n_e, triton.cdiv(per_entry // L, 1024))
                    _fused_gather_to_staging_kernel[grid](
                        ptr_tab,
                        idx,
                        out,
                        m * page,
                        src_heads * head_bytes // L,
                        src_head_start * head_bytes // L,
                        per_entry // L,
                        tok_bytes // L,
                        page,
                        1024,
                        16 // L,  # p1207 port: ELEMS_PER_16B (int64 lanes)
                        False,  # p1207 port: ALIGNED_16 off = 1119 behaviour
                    )
                stream.synchronize()
                X2.add("p.dw2_gather", X2.now() - t0, per_entry * n_e)
                d = dst_arr[a0:b0]
                brk = np.flatnonzero(np.diff(d) != 1) + 1
                starts = np.concatenate(([0], brk)).tolist()
                ends = np.concatenate((brk, [m])).tolist()
                blocks = []
                for e in range(n_e):
                    for a, b in zip(starts, ends):
                        blocks.append(
                            (base + e * per_entry + a * dst_item, dst_ptrs[e] + int(d[a]) * dst_item, (b - a) * dst_item)
                        )
                nblk += len(blocks)
                t0 = X2.now()
                ret = self._maxt_send_scratch(mooncake_session_id, scratch, blocks)
                X2.add("p.dw2_bts", X2.now() - t0, per_entry * n_e)
                if ret != 0:
                    return ret
        X2.add("p.dw2_blocks", 0.0, nblk)
        logger.warning_once(
            "DWDP-2 TP-up direct KV send: prefill tp=%d -> decode tp=%d, heads %d -> %d, %d entries, "
            "batch %d pages, dst item %d B" % (self.attn_tp_size, info.dst_attn_tp_size, src_heads, nh, n_e, bp, dst_item)
        )
        return 0

    def _maxt_scratch(self, nbytes: int):
        """Per-thread registered scratch for state gathers (MAXT-1 overlay)."""
        tid = threading.get_ident()
        bufs = self.__dict__.setdefault("_maxt_scratch_bufs", {})
        buf = bufs.get(tid)
        if buf is None or buf.get_size() < nbytes:
            from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
            from sglang.srt.disaggregation.common.staging_handler import (
                _get_custom_mem_pool,
            )

            size = max(nbytes, _MAXT_SCRATCH_MB << 20)
            gpu = self.kv_args.gpu_id
            dev = f"cuda:{gpu}"
            pool, _ = _get_custom_mem_pool(dev)
            if _XR1_FIX and pool is None:
                # XRACK-1: RDMA path (cudaMalloc scratch): exact deregister/register (see _XR1_FIX).
                size = max(size, _XR1_FLOOR_MB << 20)
                with self.__dict__.setdefault("_maxt_scratch_lock", threading.Lock()):
                    buf = self._xr1_regrow(bufs, tid, size, dev, gpu, "MAXT")
                logger.info("MAXT gather scratch %.0f MB on %s (thread %s)", size / 2**20, dev, tid)
                return buf
            with self.__dict__.setdefault("_maxt_scratch_lock", threading.Lock()):
                buf = StagingBuffer(size, dev, gpu, custom_mem_pool=pool)
                self._register_staging_memory(buf.get_ptr(), buf.get_size())
            bufs[tid] = buf
            logger.info("MAXT gather scratch %.0f MB on %s (thread %s)", size / 2**20, dev, tid)
        return buf

    def _maxt_send_scratch(self, mooncake_session_id, scratch, blocks) -> int:
        """Send `blocks` out of `scratch`; on failure retire the scratch.

        batch_transfer_sync returns -1 on its timeout with the batch still reading
        the scratch (see _poison_unsettled_send), so a failed send's scratch leaves
        this thread's cache and stays allocated and registered for good: the next
        gather gets a fresh one instead of overwriting or deregistering it.

        Everything past this point is a transport failure: an exception from the
        send (other than a sticky CUDA fault) returns -1 like a failed write."""
        try:
            ret = self._transfer_data(mooncake_session_id, blocks)
        except Exception as exc:
            self._maxt_retire_scratch(scratch)
            if _is_cuda_fatal(exc):
                raise
            logger.exception("MAXT gather send to session %s raised", mooncake_session_id)
            return -1
        if ret != 0:
            self._maxt_retire_scratch(scratch)
        return ret

    def _maxt_retire_scratch(self, scratch) -> None:
        bufs = self.__dict__.get("_maxt_scratch_bufs", {})
        tid = threading.get_ident()
        if bufs.get(tid) is scratch:
            del bufs[tid]
        # A transport-tracked registration (_register_staging_memory) would be
        # deregistered by transport.close() on teardown: stop tracking it, keeping
        # the engine registration. The key stays in _staging_keys so later keys
        # never reuse its index.
        key = getattr(self, "_staging_keys", {}).get(scratch.get_ptr())
        regs = getattr(getattr(self, "transport", None), "_registrations", None)
        if key is not None and regs is not None:
            regs.pop(key, None)
        with _MAXT_RETIRED_SCRATCH_LOCK:
            _MAXT_RETIRED_SCRATCH.append(scratch)
            n = len(_MAXT_RETIRED_SCRATCH)
            total = sum(s.get_size() for s in _MAXT_RETIRED_SCRATCH)
        logger.warning(
            "MAXT gather scratch [%#x, +%d) retired after a failed send (%d retired, %.0f MB)",
            scratch.get_ptr(), scratch.get_size(), n, total / 2**20,
        )

    def _xr1_regrow(self, bufs, tid, size: int, dev: str, gpu: int, tag: str):
        """XRACK-1: replace this thread's scratch in bufs[tid] by a fresh `size`-byte cudaMalloc scratch.

        The old scratch's Mooncake region is deregistered BEFORE its memory is freed, so the caching allocator can
        never hand a later scratch an address range that still overlaps a stale registration. The new region's
        registration return code is checked: an overlap (-7) means some other stale region covers part of it, so
        that allocation is held (never reused) and another is tried; any other failure raises. Caller holds the
        scratch lock. The old scratch is idle: it belongs to this thread, whose gathers synchronize their stream and
        whose sends are synchronous (batch_transfer_sync) before the next scratch request.
        """
        from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer

        held = self.__dict__.setdefault("_xr1_held", [])
        st = self.__dict__.setdefault("_xr1_stats", {"grow": 0, "dereg_fail": 0, "overlap": 0})
        old = bufs.pop(tid, None)
        if old is not None:
            st["grow"] += 1
            ret = self._xr1_deregister(old.get_ptr())
            if ret != 0:
                # Keep the memory alive: freeing it would leave a stale region the allocator could hand out again.
                st["dereg_fail"] += 1
                held.append(old)
            logger.warning(
                "XRACK-1 %s scratch regrow %.0f -> %.0f MB on %s (thread %s): old region [%#x, +%d) deregistered "
                "ret=%d (grow %d, dereg_fail %d, overlap %d)",
                tag, old.get_size() / 2**20, size / 2**20, dev, tid, old.get_ptr(), old.get_size(), ret,
                st["grow"], st["dereg_fail"], st["overlap"],
            )
            old = None
        for attempt in range(4):
            buf = StagingBuffer(size, dev, gpu, custom_mem_pool=None)
            ret = self._xr1_register(buf.get_ptr(), buf.get_size())
            if ret == 0:
                bufs[tid] = buf
                logger.warning_once(
                    "XRACK-1 scratch registration guard on (RDMA scratch: exact deregister/register, floor %d MB)"
                    % _XR1_FLOOR_MB
                )
                return buf
            if ret != _XR1_ERR_OVERLAP:
                raise RuntimeError(
                    f"XRACK-1: {tag} scratch registration failed ret={ret} [{buf.get_ptr():#x}, +{buf.get_size()})"
                )
            st["overlap"] += 1
            logger.error(
                "XRACK-1 %s scratch [%#x, +%d) overlaps a stale Mooncake region (ret=-7, attempt %d): holding it "
                "and reallocating",
                tag, buf.get_ptr(), buf.get_size(), attempt,
            )
            held.append(buf)
        raise RuntimeError(f"XRACK-1: {tag} scratch overlaps stale Mooncake regions after 4 allocations")

    def _xr1_register(self, ptr: int, size: int) -> int:
        """Register one region and return Mooncake's code (the engine wrapper logs -7 and swallows it)."""
        raw = getattr(self.engine, "engine", None)
        fn = getattr(raw, "batch_register_memory", None)
        if fn is None:  # non-TE backends: stock call (raises on failure)
            self._register_staging_memory(ptr, size)
            return 0
        return int(fn([ptr], [size]))

    def _xr1_deregister(self, ptr: int) -> int:
        fn = getattr(self.engine, "batch_deregister", None)
        if fn is None:
            return -1
        try:
            return int(fn([ptr]))
        except Exception:
            logger.exception("XRACK-1: scratch deregistration raised")
            return -1

    def _maxt_send_state_gathered(
        self,
        *,
        req: TransferInfo,
        st: StateType,
        src_indices: List[int],
        dst_indices: List[int],
        src_data_ptrs: List[int],
        src_item_lens: List[int],
        dst_data_ptrs: List[int],
        dst_item_lens: List[int],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
    ) -> int:
        """TP-up head-sliced send of SWA pages / DFLASH ring rows (MAXT-1 overlay).

        One GPU gather of this rank's head slice for the target decode rank into a
        registered scratch laid out as the decode items, then one transfer per run
        of consecutive decode items, instead of one transfer per token per layer.
        """
        from sglang.srt.disaggregation.common.staging_buffer import (
            _fused_gather_to_staging_kernel,
            compute_head_slice_params,
            resolve_total_kv_heads,
        )
        from sglang.srt.disaggregation.utils import draft_kv_ring_row_pairs

        if len(src_indices) != len(dst_indices):
            if st == StateType.DRAFT_RING:
                raise RuntimeError(
                    f"draft ring row count mismatch: {len(src_indices)} vs {len(dst_indices)}"
                )
            n = min(len(src_indices), len(dst_indices))
            src_indices, dst_indices = src_indices[:n], dst_indices[:n]
        if st == StateType.DRAFT_RING:
            src_indices, dst_indices = draft_kv_ring_row_pairs(src_indices, dst_indices)
            tokens_per_item = 1
        else:
            if self.kv_args.swa_kv_cache_layout != "nhd":
                raise RuntimeError(
                    f"MAXT gather needs NHD SWA pages, got {self.kv_args.swa_kv_cache_layout}"
                )
            tokens_per_item = self.kv_args.page_size
        if not src_indices:
            return 0
        src_k, src_v, dst_k, dst_v, nl = self.get_mha_kv_ptrs_with_pp(src_data_ptrs, dst_data_ptrs)
        _, _, dst_kl, dst_vl, _ = self.get_mha_kv_ptrs_with_pp(src_item_lens, dst_item_lens)
        src_ptrs, dst_ptrs, dst_lens = src_k + src_v, dst_k + dst_v, dst_kl + dst_vl
        if len(src_ptrs) != len(src_data_ptrs) or 2 * nl != len(src_data_ptrs):
            raise RuntimeError(f"MAXT gather: unpaired {st} entries {len(src_data_ptrs)}")
        src_item, dst_item = src_item_lens[0], dst_lens[0]
        if any(x != src_item for x in src_item_lens) or any(x != dst_item for x in dst_lens):
            raise RuntimeError(f"MAXT gather: non-uniform {st} item lens")
        total = _maxt_total_heads(
            st=st,
            src_item=src_item,
            dst_item=dst_item,
            tokens_per_item=tokens_per_item,
            src_tp=self.attn_tp_size,
            dst_tp=dst_attn_tp_size,
            target_total=resolve_total_kv_heads(self.kv_args, self.attn_tp_size),
        )
        src_heads = total // self.attn_tp_size
        dst_heads = max(1, total // dst_attn_tp_size)
        head_bytes = src_item // (tokens_per_item * src_heads)
        src_head_start, nh, dst_head_start, _ = compute_head_slice_params(
            src_attn_tp_size=self.attn_tp_size,
            dst_attn_tp_size=dst_attn_tp_size,
            src_tp_rank=self.kv_args.engine_rank,
            dst_tp_rank=dst_tp_rank,
            total_kv_heads=total,
        )
        assert nh == dst_heads and dst_head_start == 0
        n_items = len(src_indices)
        elems_per_token = nh * head_bytes
        per_entry = n_items * tokens_per_item * elems_per_token
        assert per_entry == n_items * dst_item
        n_entries = len(src_ptrs)
        scratch = self._maxt_scratch(per_entry * n_entries)
        gpu = self.kv_args.gpu_id
        dev = torch.device("cuda", gpu)
        with torch.cuda.device(gpu):
            stream = scratch.get_gather_stream()
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                ptr_tab = torch.tensor(src_ptrs, dtype=torch.int64, device=dev)
                idx = torch.tensor(src_indices, dtype=torch.int64, device=dev)
                out = scratch.buffer[: per_entry * n_entries].view(torch.int8)
                grid = (n_entries, triton.cdiv(per_entry, 1024))
                _fused_gather_to_staging_kernel[grid](
                    ptr_tab,
                    idx,
                    out,
                    n_items * tokens_per_item,
                    src_heads * head_bytes,
                    src_head_start * head_bytes,
                    per_entry,
                    elems_per_token,
                    tokens_per_item,
                    1024,
                    16,  # p1207 port: ELEMS_PER_16B (int8)
                    False,  # p1207 port: ALIGNED_16 off = 1119 behaviour
                )
            stream.synchronize()
        base = scratch.get_ptr()
        dst_arr = np.asarray(dst_indices, dtype=np.int64)
        brk = np.flatnonzero(np.diff(dst_arr) != 1) + 1
        starts = np.concatenate(([0], brk))
        ends = np.concatenate((brk, [n_items]))
        blocks = []
        for e in range(n_entries):
            for a, b in zip(starts.tolist(), ends.tolist()):
                blocks.append(
                    (
                        base + e * per_entry + a * dst_item,
                        dst_ptrs[e] + int(dst_arr[a]) * dst_item,
                        (b - a) * dst_item,
                    )
                )
        logger.warning_once(
            "MAXT gathered %s TP-up send: prefill tp=%d -> decode tp=%d, total heads %d, "
            "%d entries x %d items, %d blocks"
            % (st, self.attn_tp_size, dst_attn_tp_size, total, n_entries, n_items, len(blocks))
        )
        return self._maxt_send_scratch(req.mooncake_session_id, scratch, blocks)

    # ------------------------------------------------------------------
    # XFER-1 overlay: staged TP-down state chunk (SWA window + DFLASH ring)
    # ------------------------------------------------------------------
    def _xfer_state_stage_ok(self, info) -> bool:
        """Prefill side: does this decode peer take SWA/ring via the staged state chunk?"""
        return bool(
            self.enable_staging
            and info is not None
            and not self.is_mla_backend
            and not getattr(self, "is_hybrid_mla_backend", False)
            and getattr(self, "pp_size", 1) == 1
            and self.attn_tp_size > info.dst_attn_tp_size
            and (info.staging_base_ptr != 0 or info.staging_total_size != 0)
        )

    def _xfer_eqtp_ok(self, info) -> bool:
        """Prefill side: can this equal-attention-TP decode peer take KV through its staging ring?"""
        return bool(
            self.enable_staging
            and info is not None
            and self.kv_buffer_tensors is not None
            and not self.is_mla_backend
            and not getattr(self, "is_hybrid_mla_backend", False)
            and getattr(self, "pp_size", 1) == 1
            and self.attn_tp_size == info.dst_attn_tp_size
            and not getattr(info, "requires_dcp_relayout", False)
            and (info.staging_base_ptr != 0 or info.staging_total_size != 0)
        )

    def _xfer_state_chunk_idx(self, req: TransferInfo) -> int:
        """Staging chunk index of the state chunk: one past the request's last KV chunk."""
        from sglang.srt.disaggregation.common.staging_buffer import staging_grid_tokens

        ps = (self.kv_buffer_tensors or {}).get("page_size") or self.kv_args.page_size
        fcp = max(1, staging_grid_tokens(get_schedule().chunked_prefill_size, ps) // ps)
        return (len(req.dst_kv_indices) + fcp - 1) // fcp

    def _xfer_state_segments(self, req: TransferInfo, prefill_state_indices, info):
        """One segment per staged state type: src items (this rank's whole rows) and decode items."""
        from sglang.srt.disaggregation.utils import draft_kv_ring_row_pairs

        state_types = getattr(self.kv_args, "state_types", [])
        aligned = align_window_tails(self.kv_args, prefill_state_indices, req.dst_state_indices)
        ratio = self.attn_tp_size // info.dst_attn_tp_size
        segs = []
        for i, st in enumerate(state_types):
            if st not in _XFER_STATE_TYPES:
                continue
            idx = aligned[i] if i < len(aligned) else None
            if idx is None:
                continue
            src_ptrs = self.kv_args.state_data_ptrs[i]
            dst_ptrs = info.dst_state_data_ptrs[i] if i < len(info.dst_state_data_ptrs) else []
            if not src_ptrs or not dst_ptrs:
                continue
            src_lens = self.kv_args.state_item_lens[i]
            err = _xfer_tpdown_item_check(src_ptrs, src_lens, dst_ptrs, info.dst_state_item_lens[i], ratio)
            if err is not None:
                raise RuntimeError(f"XFER-1 {st}: {err}")
            src_idx = [int(x) for x in idx]
            dst_idx = [int(x) for x in (req.dst_state_indices[i] if i < len(req.dst_state_indices) else [])]
            if len(src_idx) != len(dst_idx):
                if self._requires_exact_state_index_match(st):
                    raise RuntimeError(
                        f"{st.upper()} state index length mismatch: prefill={len(src_idx)}, dst={len(dst_idx)}"
                    )
                n = min(len(src_idx), len(dst_idx))
                src_idx, dst_idx = src_idx[:n], dst_idx[:n]
            if st == StateType.DRAFT_RING:
                src_idx, dst_idx = draft_kv_ring_row_pairs(src_idx, dst_idx)
                src_idx, dst_idx = [int(x) for x in src_idx], [int(x) for x in dst_idx]
                tpi = 1
            else:
                if self.kv_args.swa_kv_cache_layout != "nhd":
                    raise RuntimeError(f"XFER-1 needs NHD SWA pages, got {self.kv_args.swa_kv_cache_layout}")
                tpi = self.kv_args.page_size
            if not src_idx:
                continue
            item = int(src_lens[0])
            segs.append({"i": i, "st": st, "src_ptrs": list(src_ptrs), "src_idx": src_idx, "dst": dst_idx,
                         "tpi": tpi, "item": item, "ne": len(src_ptrs), "wb": len(src_idx) * item * len(src_ptrs)})
        return segs, ratio

    def _xfer_scratch(self, nbytes: int):
        """Per-thread registered gather scratch for the state chunk."""
        tid = threading.get_ident()
        bufs = self.__dict__.setdefault("_xfer_scratch_bufs", {})
        buf = bufs.get(tid)
        if buf is None or buf.get_size() < nbytes:
            from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
            from sglang.srt.disaggregation.common.staging_handler import _get_custom_mem_pool

            size = max(nbytes, _XFER_SCRATCH_MB << 20)
            gpu = self.kv_args.gpu_id
            dev = f"cuda:{gpu}"
            pool, _ = _get_custom_mem_pool(dev)
            if _XR1_FIX and pool is None:
                # XRACK-1: RDMA path (cudaMalloc scratch): exact deregister/register (see _XR1_FIX).
                with self.__dict__.setdefault("_xfer_scratch_lock", threading.Lock()):
                    buf = self._xr1_regrow(bufs, tid, size, dev, gpu, "XFER-1")
                logger.info("XFER-1 state scratch %.0f MB on %s (thread %s)", size / 2**20, dev, tid)
                return buf
            with self.__dict__.setdefault("_xfer_scratch_lock", threading.Lock()):
                buf = StagingBuffer(size, dev, gpu, custom_mem_pool=pool)
                self._register_staging_memory(buf.get_ptr(), buf.get_size())
            bufs[tid] = buf
            logger.info("XFER-1 state scratch %.0f MB on %s (thread %s)", size / 2**20, dev, tid)
        return buf

    def _xfer_defer(self, kv_chunk, sid: str, queue) -> None:
        # The KV of this (last) chunk is already written for `sid`: a retry must not rewrite it
        # (its staging slot may be scattered and freed by then).
        kv_chunk.__dict__.setdefault("_xfer_kv_done", set()).add(sid)
        with self._staging_ctx.watermark_cv:
            self._staging_ctx.watermark_cv.wait(STAGING_WATERMARK_WAIT_S)
        queue.put(kv_chunk)

    def _xfer_send_state(self, req: TransferInfo, kv_chunk, info, segs, ratio: int, queue) -> int:
        """Send the state chunk. 0 = written + CHUNK_READY sent; 1 = deferred (re-enqueued); -1 = failed."""
        import json

        from sglang.srt.disaggregation.common.staging_buffer import StagingAllocator

        room, sid = kv_chunk.room, req.mooncake_session_id
        k = self._xfer_state_chunk_idx(req)
        per_writer = sum(s["wb"] for s in segs)
        total = ratio * per_writer
        stg = req.staging
        off = stg.offsets[k] if (stg is not None and k < len(stg.offsets)) else -1
        if off == StagingAllocator.ALLOC_OVERSIZED:
            logger.error(
                "[XFER-1] state chunk (%d B) does not fit the decode staging ring; failing the request. "
                "Increase SGLANG_DISAGG_STAGING_POOL_SIZE_MB on decode.", total
            )
            return -1
        if off < 0:
            req_set = self.__dict__.setdefault("_xfer_state_requested", set())
            if (room, sid) not in req_set:
                req_set.add((room, sid))
                parts = [b"STAGING_REQ", str(room).encode("ascii"), str(k).encode("ascii"), b"0",
                         sid.encode("ascii"), str(self.pp_rank).encode("ascii"), _XFER_TAG,
                         str(total).encode("ascii")]
                na = NetworkAddress(req.endpoint, req.dst_port)
                self._send_multipart_locked(na.to_tcp(), parts, is_ipv6=na.is_ipv6)
            self._xfer_defer(kv_chunk, sid, queue)
            return 1
        rnd, end = stg.rounds[k], stg.ends[k]
        if end - off < total:
            logger.error("[XFER-1] state alloc too small room=%s: %d < %d", room, end - off, total)
            return -1
        if not self._is_watermark_ready(sid, rnd, end):
            self._xfer_defer(kv_chunk, sid, queue)
            return 1
        scratch = self._xfer_scratch(per_writer)
        w = (self.kv_args.engine_rank % self.attn_tp_size) % ratio
        gpu = self.kv_args.gpu_id
        dev = torch.device("cuda", gpu)
        base, dst0 = scratch.get_ptr(), info.staging_base_ptr + off
        blocks, soff, doff = [], 0, 0
        with torch.cuda.device(gpu):
            stream = scratch.get_gather_stream()
            stream.wait_stream(scratch.producer_stream())
            with torch.cuda.stream(stream):
                for s in segs:
                    row = s["item"] // s["tpi"]
                    idx = torch.tensor(s["src_idx"], dtype=torch.int64, device=dev)
                    _xfer_gather(s["src_ptrs"], idx, s["tpi"], row, 0, row,
                                 out=scratch.buffer[soff: soff + s["wb"]].view(torch.int8))
                    blocks.append((base + soff, dst0 + doff + w * s["wb"], s["wb"]))
                    soff += s["wb"]
                    doff += ratio * s["wb"]
            stream.synchronize()
        t0 = time.perf_counter()
        ret = self._transfer_data(sid, blocks)
        if ret != 0:
            logger.error("[XFER-1] state chunk transfer failed room=%s ret=%s", room, ret)
            return -1
        meta = {"r": ratio, "w": w, "segs": [{"i": s["i"], "n": len(s["src_idx"]), "tpi": s["tpi"],
                                              "item": s["item"], "ne": s["ne"], "wb": s["wb"], "dst": s["dst"]}
                                             for s in segs]}
        parts = [b"CHUNK_READY", str(room).encode("ascii"), str(k).encode("ascii"), b"-1", b"0",
                 sid.encode("ascii"), str(self._prefill_unique_rank()).encode("ascii"), _XFER_TAG,
                 json.dumps(meta).encode("ascii")]
        na = NetworkAddress(req.endpoint, req.dst_port)
        self._send_multipart_locked(na.to_tcp(), parts, is_ipv6=na.is_ipv6)
        self.__dict__.setdefault("_xfer_state_requested", set()).discard((room, sid))
        if not self.__dict__.get("_xfer_logged"):
            self._xfer_logged = True
            logger.warning(
                "XFER-1 staged TP-down state: prefill tp=%d -> decode tp=%d, %s, %d B/writer in %d blocks",
                self.attn_tp_size, info.dst_attn_tp_size,
                ",".join(f"{s['st']}:{len(s['src_idx'])}x{s['ne']}x{s['item']}" for s in segs), per_writer,
                len(blocks),
            )
        if _xfer_digest_on():
            self._xfer_digest_prefill(room, segs, w, time.perf_counter() - t0)
        return 0

    def _xfer_digest_prefill(self, room, segs, w, xfer_s):
        dev = torch.device("cuda", self.kv_args.gpu_id)
        with torch.cuda.device(dev):
            for s in segs:
                row = s["item"] // s["tpi"]
                idx = torch.tensor(s["src_idx"], dtype=torch.int64, device=dev)
                h = _xfer_hash(_xfer_gather(s["src_ptrs"], idx, s["tpi"], row, 0, row))
                logger.warning("XFER-DIGEST room=%s side=P w=%d kind=%s n=%d h=%016x", room, w, s["st"],
                               len(s["src_idx"]), h)
            pages = self.__dict__.setdefault("_xfer_dig_pages", {}).pop(room, [])
            if pages and self.kv_args.kv_data_ptrs:
                p = np.concatenate([np.asarray(x, dtype=np.int64) for x in pages])
                idx = torch.from_numpy(p).to(dev)
                ps = self.kv_args.page_size
                hs = []
                lens = sorted(set(int(x) for x in self.kv_args.kv_item_lens))
                for L in lens:
                    ptrs = [pt for pt, it in zip(self.kv_args.kv_data_ptrs, self.kv_args.kv_item_lens) if int(it) == L]
                    hs.append(_xfer_hash(_xfer_gather(ptrs, idx, ps, L // ps, 0, L // ps)))
                logger.warning("XFER-DIGEST room=%s side=P w=%d kind=full n=%d h=%s xfer_ms=%.2f", room, w,
                               len(p), ",".join(f"{h:016x}" for h in hs), xfer_s * 1e3)

    def _xfer_digest_note_pages(self, room, pages) -> None:
        if _xfer_digest_on():
            self.__dict__.setdefault("_xfer_dig_pages", {}).setdefault(room, []).append(np.asarray(pages).copy())

    def handle_chunk_ready(self, msg: List[bytes]) -> bool:
        # Decode side: stash the XFER-1 state-chunk metadata (per writer) before the generic fan-in,
        # which may scatter synchronously once the last writer's notice arrives.
        if msg and msg[0] == b"CHUNK_READY" and len(msg) > 8 and msg[7] == _XFER_TAG:
            import json

            try:
                room = int(msg[1].decode("ascii"))
                self.__dict__.setdefault("_xfer_state_meta", {}).setdefault(room, {})[
                    msg[6].decode("ascii")
                ] = json.loads(msg[8].decode("ascii"))
            except Exception as e:
                logger.warning("XFER-1: bad state CHUNK_READY: %s", e)
        return super().handle_chunk_ready(msg)

    def _xfer_scatter_state(self, staging_view, decode_req, handler, num_writers: int) -> bool:
        """Decode side (on the scatter stream): place every writer's staged SWA pages / ring rows at its
        head offset. Layout per state type: [writer][entry][item][token][prefill row]."""
        from sglang.srt.disaggregation.common.staging_buffer import _launch_scatter

        room = decode_req.req.bootstrap_room
        metas = self.__dict__.setdefault("_xfer_state_meta", {}).pop(room, {})
        if len(metas) < num_writers:
            logger.error("[XFER-1] state chunk room=%s: %d of %d writer notices", room, len(metas), num_writers)
            return False
        ms = list(metas.values())
        m0 = ms[0]
        ratio = int(m0["r"])
        key0 = [(s["i"], s["n"], s["wb"], s["dst"][: s["n"]]) for s in m0["segs"]]
        if sorted(int(m["w"]) for m in ms) != list(range(ratio)) or any(
            [(s["i"], s["n"], s["wb"], s["dst"][: s["n"]]) for s in m["segs"]] != key0 for m in ms[1:]
        ):
            logger.error("[XFER-1] state chunk room=%s: writers disagree on layout %s", room,
                         [(m["w"], [(s["i"], s["n"], s["wb"]) for s in m["segs"]]) for m in ms])
            return False
        dev = staging_view.device
        doff = 0
        for s in m0["segs"]:
            i, tpi, n, ne = int(s["i"]), int(s["tpi"]), int(s["n"]), int(s["ne"])
            dst_ptrs = self.kv_args.state_data_ptrs[i]
            dst_item = int(self.kv_args.state_item_lens[i][0])
            src_row, dst_row = int(s["item"]) // tpi, dst_item // tpi
            if dst_row != ratio * src_row or len(dst_ptrs) != ne:
                logger.error("[XFER-1] state room=%s entry %d: decode row %d entries %d vs prefill row %d x %d, %d",
                             room, i, dst_row, len(dst_ptrs), src_row, ratio, ne)
                return False
            # Pinned + non_blocking: this may run on the forward stream (SGLANG_PLB_SCATTER_DEFER), where a
            # pageable H2D copy would block the scheduler thread behind the queued forward.
            def _dev(v):
                return torch.tensor(v, dtype=torch.int64).pin_memory().to(dev, non_blocking=True)

            page_idx = _dev(s["dst"][:n])
            layer_ptrs = _dev(list(dst_ptrs))
            head_offsets = _dev([w * src_row for w in range(ratio)])
            region = staging_view[doff: doff + ratio * int(s["wb"])].view(torch.int8)
            _launch_scatter(layer_ptrs, page_idx, region, head_offsets, n * tpi, dst_row, n * tpi * src_row,
                            src_row, tpi, ne, ratio, 0,
                            16, False)  # p1207 port: 1207 adds elems_per_16b / aligned_16
            doff += ratio * int(s["wb"])
        if _xfer_digest_on():
            self._xfer_digest_decode(room, m0, ratio, decode_req, handler)
        return True

    def _xfer_digest_decode(self, room, m0, ratio, decode_req, handler):
        torch.cuda.current_stream().synchronize()
        dev = torch.device("cuda", self.kv_args.gpu_id)
        for s in m0["segs"]:
            i, tpi, n = int(s["i"]), int(s["tpi"]), int(s["n"])
            src_row = int(s["item"]) // tpi
            dst_row = int(self.kv_args.state_item_lens[i][0]) // tpi
            idx = torch.tensor(s["dst"][:n], dtype=torch.int64, device=dev)
            for w in range(ratio):
                h = _xfer_hash(_xfer_gather(self.kv_args.state_data_ptrs[i], idx, tpi, dst_row, w * src_row, src_row))
                st = self.kv_args.state_types[i]
                logger.warning("XFER-DIGEST room=%s side=D w=%d kind=%s n=%d h=%016x", room, w, st, n, h)
        try:
            ps = self.kv_args.page_size
            prefix = decode_req.req.kv.cache_protected_len
            row = handler.scheduler.req_to_token_pool.req_to_token[decode_req.req.kv.req_pool_idx]
            seq = len(decode_req.req.origin_input_ids)
            ntok = ((seq - prefix + ps - 1) // ps) * ps
            toks = row[prefix: prefix + ntok]
            idx = (toks[::ps] // ps).to(torch.int64).contiguous()
            lens = sorted(set(int(x) for x in self.kv_args.kv_item_lens))
            for w in range(ratio):
                hs = []
                for L in lens:
                    ptrs = [pt for pt, it in zip(self.kv_args.kv_data_ptrs, self.kv_args.kv_item_lens) if int(it) == L]
                    srow = L // ps // ratio
                    hs.append(_xfer_hash(_xfer_gather(ptrs, idx, ps, L // ps, w * srow, srow)))
                logger.warning("XFER-DIGEST room=%s side=D w=%d kind=full n=%d h=%s", room, w, idx.numel(),
                               ",".join(f"{h:016x}" for h in hs))
        except Exception as e:
            logger.warning("XFER-DIGEST room=%s full-KV digest failed: %s", room, e)

    def _send_swa_state_slice(
        self,
        req: TransferInfo,
        prefill_swa_page_indices: List[int],
        src_state_item_lens: List[int],
        dst_swa_page_indices: List[int],
        dst_state_item_lens: List[int],
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        executor: concurrent.futures.ThreadPoolExecutor,
        src_keys: Sequence[MooncakeBufferKey],
        dst_keys: Sequence[MooncakeBufferKey],
    ) -> int:
        # Zero pointers make the helper's addresses offsets into each entry.
        blocks = self._get_mha_head_slice_blocks(
            src_ptrs=[0] * len(src_keys),
            src_item_lens=src_state_item_lens,
            dst_ptrs=[0] * len(dst_keys),
            dst_item_lens=dst_state_item_lens,
            src_page_indices=np.asarray(prefill_swa_page_indices),
            dst_page_indices=np.asarray(dst_swa_page_indices),
            dst_attn_tp_size=dst_attn_tp_size,
            dst_tp_rank=dst_tp_rank,
        )
        logger.warning_once(
            "Using SWA state head-slice transfer for different attention TP sizes: "
            f"prefill={self.attn_tp_size}, decode={dst_attn_tp_size}."
        )
        # Head-slice blocks follow the K-then-V entry order.
        src_k, src_v, dst_k, dst_v, _ = self.get_mha_kv_ptrs_with_pp(
            list(range(len(src_keys))),
            list(range(len(dst_keys))),
        )
        futures = []
        for src_entry, dst_entry, (src_offsets, dst_offsets, length) in zip(
            src_k + src_v, dst_k + dst_v, blocks, strict=True
        ):
            ranges = np.empty((src_offsets.size, 3), dtype=np.uint64)
            ranges[:, 0] = src_offsets
            ranges[:, 1] = dst_offsets
            ranges[:, 2] = length
            futures.append(
                executor.submit(
                    self._transfer_copies,
                    req.mooncake_session_id,
                    [
                        Copy(
                            src=src_keys[src_entry],
                            dst=dst_keys[dst_entry],
                            ranges=ranges,
                        )
                    ],
                )
            )
        return self._await_transfer_futures(futures)

    def _poison_unsettled_send(self, room: int) -> None:
        """Keep the drain ack from firing after a submitted transfer failed.

        batch_transfer_sync returns -1 on its wall-clock timeout with the batch
        still running (freeBatchID refuses a busy batch and the handle is
        dropped), so a failed send may still be writing decode's pages; decode
        falls back to its release timeout instead."""
        if self.enable_deferred_decode_kv_release:
            self.poison_deferred_ack_room(room)

    def transfer_worker(
        self,
        queue: FastQueue,
        executor: concurrent.futures.ThreadPoolExecutor,
        staging_buffer=None,
        worker_index=0,
    ):
        staging_strategy = None
        if self.enable_trace:
            trace_set_thread_info(
                f"mooncake transfer worker {worker_index}",
                tp_rank=self.attn_tp_rank,
                dp_rank=self.attn_dp_rank,
            )

        # XFER-2 nbstream: the worker's current stream is the legacy default stream, so the gather's page-table
        # H2D copies and its producer edge (wait_stream on the current stream) implicitly synchronize with every
        # blocking stream on the device, incl. the other workers' mooncake copies on cudaStreamPerThread. That
        # serializes the transfer threads through one queue. A private non-blocking stream per worker removes it.
        _x2_dev = torch.device("cuda", self.kv_args.gpu_id)
        _x2_nb = None
        if worker_index == 0:
            # Engage line (PLATFORM-3 official-run check): one per P rank.
            logger.warning("XFER-2 intake: ENABLED skipdone=%d roomshard=%d jit=%d gprio=%d nbstream=%d swint=%d",
                           *(int(_x2_flag(k)) for k in ("skipdone", "roomshard", "jit", "gprio", "nbstream", "swint")))
        while True:
            _x2_si = _X2_SWINT_S if _x2_flag("swint") else _X2_SWINT_DEFAULT
            if sys.getswitchinterval() != _x2_si:
                sys.setswitchinterval(_x2_si)
            if _x2_flag("nbstream"):
                if _x2_nb is None:
                    _x2_nb = torch.cuda.Stream(device=_x2_dev)
                torch.cuda.set_stream(_x2_nb)
            elif _x2_nb is not None:
                torch.cuda.set_stream(torch.cuda.default_stream(_x2_dev))
            kv_chunk: Optional[TransferKVChunk] = None
            try:
                kv_chunk = queue.get()
                # teardown() pushes a None sentinel to unblock get() and stop
                # the worker: FastQueue.get() blocks indefinitely, so checking
                # _stopped alone can never wake a parked worker during a role switch.
                if kv_chunk is None:
                    break
                if self.enable_trace:
                    kv_chunk.trace_ctx.rebuild_thread_context()
                    kv_chunk.trace_ctx.trace_slice_start(
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.stage_name,
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.level,
                    )

                _x2c0 = X2.now()
                if X2.ON and not kv_chunk.__dict__.get("_x2_deq"):
                    kv_chunk._x2_deq = True
                    X2.add("p.qwait", _x2c0 - kv_chunk.__dict__.get("_x2_tq", _x2c0))
                    X2.mark(kv_chunk.room, "p_deq1")
                # Counted at dequeue, before the status check, so
                # `outstanding == 0` means nothing is dequeued or in flight --
                # the predicate the abort ack relies on. The flag survives
                # re-enqueue on defer.
                if not kv_chunk.staging_counted:
                    self._add_staging_outstanding(kv_chunk.room, 1)
                    kv_chunk.staging_counted = True

                # Under overlap scheduling or PP a send can precede completion
                # of the prefill forward that writes its source KV (an early
                # cached-prefix send under overlap, or an intermediate chunk
                # under PP). Wait on the worker, not the scheduler, before
                # reading source KV.
                # A room that already failed skips the wait; the status check
                # below then drops the chunk, including on an abort during it.
                if kv_chunk.wait_event is not None:
                    if (
                        kv_chunk.room in self.request_status
                        and self.check_status(kv_chunk.room) != KVPoll.Failed
                    ):
                        kv_chunk.wait_event.synchronize()
                    kv_chunk.wait_event = None
                if kv_chunk.indices_event is not None:
                    kv_chunk.indices_event.synchronize()
                    kv_chunk.indices_event = None
                if isinstance(kv_chunk.prefill_kv_indices, torch.Tensor):
                    kv_chunk.prefill_kv_indices = kv_chunk.prefill_kv_indices.numpy()

                if (
                    kv_chunk.room not in self.request_status
                    or self.check_status(kv_chunk.room) == KVPoll.Failed
                ):
                    logger.debug(
                        f"Skipping chunk for room {kv_chunk.room} because it has already failed or been aborted"
                    )
                    if self.enable_trace:
                        kv_chunk.trace_ctx.trace_slice_end(
                            MooncakeRequestStage.MOONCAKE_WORKER_SEND.stage_name,
                            MooncakeRequestStage.MOONCAKE_WORKER_SEND.level,
                            thread_finish_flag=True,
                        )
                    self._pop_staging_outstanding(kv_chunk.room)
                    if self.enable_deferred_decode_kv_release:
                        # Skipped => nothing written for this aborted room; ack.
                        self._maybe_ack_drained_abort(kv_chunk.room)
                    continue

                if (
                    self.enable_staging
                    and staging_strategy is None
                    and staging_buffer is not None
                ):
                    staging_strategy = self._try_create_staging_strategy(staging_buffer)
                reqs_to_be_processed = list(
                    self.transfer_infos.get(kv_chunk.room, {}).values()
                )
                polls = []
                dst_ranks_infos = []
                # When staging transfer is not yet ready (watermark/allocation pending),
                # the chunk is re-enqueued and we break out of the req loop to retry later.
                staging_deferred = False
                _x2_done = kv_chunk.__dict__.setdefault("_x2_done", set())
                _x2_skipdone = _x2_flag("skipdone")
                for req in reqs_to_be_processed:
                    start_ts = time.perf_counter()
                    # XFER-2: a target fully served on an earlier pass of this (deferred, re-enqueued) chunk is
                    # not re-sent: no duplicate KV write into a ring region D may already have freed, no
                    # duplicate CHUNK_READY, state or aux. Its poll still counts toward the conclusion.
                    _x2_skip = _x2_skipdone and req.mooncake_session_id in _x2_done
                    if _x2_skip:
                        X2.add("p.skip_done")
                    if not req.is_dummy:
                        # Early exit if the request has failed
                        with self.session_lock:
                            layout_rejection = self.state_layout_rejections.get(
                                req.mooncake_session_id
                            )
                            if (
                                layout_rejection is not None
                                or req.mooncake_session_id in self.failed_sessions
                            ):
                                probe = self.failed_session_probes.get(
                                    req.mooncake_session_id
                                )
                                if probe is not None:
                                    probe.last_requested = time.monotonic()
                                self.conclude_failure(
                                    bootstrap_room=kv_chunk.room,
                                    failure_reason=layout_rejection
                                    or (
                                        "Decode instance could be dead, remote "
                                        f"mooncake session {req.mooncake_session_id} "
                                        "is not alive"
                                    ),
                                )
                                break

                        target_rank_registration_info: KVArgsRegisterInfo = (
                            self.decode_kv_args_table[req.mooncake_session_id]
                        )
                        try:
                            self.validate_aux_buffers(
                                target_rank_registration_info.dst_aux_ptrs,
                                target_rank_registration_info.dst_aux_item_lens,
                            )
                        except ValueError as exc:
                            self.conclude_failure(
                                bootstrap_room=kv_chunk.room, failure_reason=str(exc)
                            )
                            break
                        is_dcp_transfer = (
                            target_rank_registration_info.requires_dcp_relayout
                        )
                        chunked_dst_device_kv_indice = None
                        if is_dcp_transfer:
                            if req.dst_device_kv_indices is not None:
                                raise RuntimeError(
                                    "HiSparse destination device indices are not "
                                    "supported by PD DCP relayout"
                                )
                            chunked_dst_kv_indice = req.dst_kv_indices
                        else:
                            chunked_dst_kv_indice = req.dst_kv_indices[
                                kv_chunk.index_slice
                            ]
                            if req.dst_device_kv_indices is not None:
                                chunked_dst_device_kv_indice = (
                                    req.dst_device_kv_indices[kv_chunk.index_slice]
                                )

                            # NOTE: This is temporarily a workaround to deal with the case where the prefill_kv_indices
                            # is mismatched with the dst_kv_indices when page size > 1, this should never happen.
                            if len(chunked_dst_kv_indice) < len(
                                kv_chunk.prefill_kv_indices
                            ):
                                logger.warning(
                                    f"len(chunked_dst_kv_indice) = {len(chunked_dst_kv_indice)}, len(kv_chunk.prefill_kv_indices) = {len(kv_chunk.prefill_kv_indices)}"
                                )
                                kv_chunk.prefill_kv_indices = (
                                    kv_chunk.prefill_kv_indices[
                                        : len(chunked_dst_kv_indice)
                                    ]
                                )
                            if chunked_dst_device_kv_indice is not None:
                                chunked_dst_device_kv_indice = (
                                    chunked_dst_device_kv_indice[
                                        : len(kv_chunk.prefill_kv_indices)
                                    ]
                                )

                        skip_kv, skip_state = self._get_dsa_cache_transfer_skip_flags(
                            target_rank_registration_info
                        )
                        if (
                            len(kv_chunk.prefill_kv_indices) == 0
                            or not self.kv_args.kv_data_ptrs
                            or skip_kv
                            # XFER-1: the KV of this last chunk was written before its state
                            # chunk deferred; do not rewrite it on the retry.
                            or req.mooncake_session_id
                            in kv_chunk.__dict__.get("_xfer_kv_done", ())
                            or _x2_skip
                        ):
                            ret = 0
                        elif is_dcp_transfer:
                            dcp_token_item_lens = (
                                target_rank_registration_info.dcp_token_item_lens
                            )
                            assert dcp_token_item_lens is not None
                            pack_buffer = (
                                self._dcp_pack_buffers[worker_index]
                                if self._dcp_pack_buffers
                                else None
                            )
                            if kv_chunk.num_kv_tokens is None:
                                raise ValueError(
                                    "PD DCP transfer requires num_kv_tokens"
                                )
                            decode_prefix_len = req.decode_prefix_len or 0
                            windows = dcp_pack_windows(
                                kv_chunk.index_slice.start or 0,
                                kv_chunk.num_kv_tokens,
                                page_size=self.kv_args.page_size,
                                max_tokens=self._dcp_pack_max_tokens,
                            )
                            # Synchronous: the pack buffer is free for the next window.
                            for pages, src_page_offset, num_kv_tokens in windows:
                                ret = self.send_kvcache_dcp(
                                    req.mooncake_session_id,
                                    kv_chunk.prefill_kv_indices[pages],
                                    target_rank_registration_info.dst_kv_ptrs,
                                    chunked_dst_kv_indice,
                                    dcp_token_item_lens=dcp_token_item_lens,
                                    dst_dcp_size=target_rank_registration_info.dst_dcp_size,
                                    dst_dcp_rank=target_rank_registration_info.dst_dcp_rank,
                                    src_page_offset=src_page_offset,
                                    decode_prefix_len=decode_prefix_len,
                                    num_kv_tokens=num_kv_tokens,
                                    executor=executor,
                                    dst_layer_ids=(
                                        target_rank_registration_info.dst_kv_layer_ids
                                    ),
                                    pack_buffer=pack_buffer,
                                    dst_kv_item_lens=target_rank_registration_info.dst_kv_item_lens,
                                    draft_rows_collapsed=target_rank_registration_info.dst_draft_rows_dcp_collapsed,
                                    dst_tp_rank=target_rank_registration_info.dst_tp_rank,
                                    dst_attn_tp_size=target_rank_registration_info.dst_attn_tp_size,
                                    dsa_index_k=self.dsa_index_k_dcp_entries(
                                        target_rank_registration_info
                                    ),
                                )
                                if ret != 0:
                                    break
                        elif (
                            self.is_mla_backend
                            or self.is_hybrid_mla_backend
                            or self.attn_tp_size
                            == target_rank_registration_info.dst_attn_tp_size
                        ) and kv_chunk.room not in self.__dict__.get("_xfer_eqtp_rooms", ()):
                            ret = self.send_kvcache(
                                req.mooncake_session_id,
                                kv_chunk.prefill_kv_indices,
                                target_rank_registration_info.dst_kv_ptrs,
                                chunked_dst_kv_indice,
                                executor,
                                dst_layer_ids=target_rank_registration_info.dst_kv_layer_ids,
                                dst_device_kv_indices=chunked_dst_device_kv_indice,
                                dst_kv_item_len=target_rank_registration_info.dst_kv_item_len,
                                dst_attn_tp_size=target_rank_registration_info.dst_attn_tp_size,
                                dst_num_draft_entries=target_rank_registration_info.num_draft_entries,
                            )
                        elif self.kv_args.main_kv_page_row:
                            ret = self.send_kvcache_page_row_slice(
                                mooncake_session_id=req.mooncake_session_id,
                                prefill_kv_indices=kv_chunk.prefill_kv_indices,
                                dst_kv_ptrs=target_rank_registration_info.dst_kv_ptrs,
                                dst_kv_indices=chunked_dst_kv_indice,
                                dst_tp_rank=target_rank_registration_info.dst_tp_rank,
                                dst_attn_tp_size=(
                                    target_rank_registration_info.dst_attn_tp_size
                                ),
                                dst_kv_item_lens=(
                                    target_rank_registration_info.dst_kv_item_lens
                                ),
                                dst_layer_ids=(
                                    target_rank_registration_info.dst_kv_layer_ids
                                ),
                                executor=executor,
                                draft_start=draft_window_chunk_start(
                                    window_pages=(
                                        0
                                        if target_rank_registration_info.dst_needs_full_draft_kv
                                        else self.kv_args.draft_window_pages
                                    ),
                                    chunk_page_start=kv_chunk.index_slice.start,
                                    total_pages=len(req.dst_kv_indices),
                                ),
                            )
                        elif (
                            not self.is_mla_backend
                            and not self.is_hybrid_mla_backend
                            and _dw2_tpup_ok(
                                self.attn_tp_size,
                                target_rank_registration_info.dst_attn_tp_size,
                            )
                        ):
                            ret = self._dw2_send_kv_tpup(
                                req.mooncake_session_id,
                                kv_chunk.prefill_kv_indices,
                                target_rank_registration_info,
                                chunked_dst_kv_indice,
                            )
                        elif (
                            self.enable_staging
                            and staging_strategy is not None
                            and (
                                target_rank_registration_info.staging_base_ptr != 0
                                or target_rank_registration_info.staging_total_size != 0
                            )
                        ):
                            ret, deferred = self._do_staging_transfer(
                                staging_strategy,
                                kv_chunk,
                                req,
                                target_rank_registration_info,
                                chunked_dst_kv_indice,
                                executor,
                                queue,
                            )
                            if deferred:
                                staging_deferred = True
                                # Chunk re-enqueued; stop processing remaining reqs for this chunk
                                break
                            if ret == 0 and _xfer_digest_on():
                                self._xfer_digest_note_pages(kv_chunk.room, kv_chunk.prefill_kv_indices)
                        else:
                            ret = self.send_kvcache_slice(
                                req.mooncake_session_id,
                                kv_chunk.prefill_kv_indices,
                                target_rank_registration_info.dst_kv_ptrs,
                                chunked_dst_kv_indice,
                                target_rank_registration_info.dst_tp_rank,
                                target_rank_registration_info.dst_attn_tp_size,
                                target_rank_registration_info.dst_kv_item_len,
                                executor,
                                target_rank_registration_info.dst_kv_layer_ids,
                            )
                        if ret != 0:
                            with self.session_lock:
                                self.session_failures[req.mooncake_session_id] += 1
                                # Failures should never happen if the session is not dead, if the session fails once, mark it as failed
                                if self.session_failures[req.mooncake_session_id] >= 1:
                                    self.failed_sessions.add(req.mooncake_session_id)
                                    logger.error(
                                        f"Session {req.mooncake_session_id} failed."
                                    )
                            self._poison_unsettled_send(kv_chunk.room)
                            self.conclude_failure(
                                bootstrap_room=kv_chunk.room,
                                failure_reason=(
                                    f"Failed to send kv chunk of {kv_chunk.room} to "
                                    f"{NetworkAddress(req.endpoint, req.dst_port).to_host_port_str()}"
                                ),
                            )
                            break

                        if kv_chunk.is_last_chunk:
                            is_request_peer = (
                                not self.kv_shard_state_peer_only
                                or self._is_request_peer(
                                    target_rank_registration_info.dst_tp_rank
                                )
                            )
                            if (
                                kv_chunk.state_indices
                                and not skip_state
                                and is_request_peer
                                and not _x2_skip
                            ):
                                # XFER-1: TP-down SWA window + DFLASH ring as one staged bulk chunk.
                                xfer_skip = ()
                                if self._xfer_state_stage_ok(target_rank_registration_info):
                                    xfer_segs, xfer_ratio = self._xfer_state_segments(
                                        req, kv_chunk.state_indices, target_rank_registration_info
                                    )
                                    if not _xfer_stage_on():
                                        # A/B switch: upstream per-token SWA; a TP-down ring has no upstream path.
                                        xfer_segs = [s for s in xfer_segs if s["st"] == StateType.DRAFT_RING]
                                    if xfer_segs:
                                        xrc = self._xfer_send_state(
                                            req, kv_chunk, target_rank_registration_info,
                                            xfer_segs, xfer_ratio, queue,
                                        )
                                        if xrc == 1:
                                            staging_deferred = True
                                            break
                                        if xrc != 0:
                                            self._poison_unsettled_send(kv_chunk.room)
                                            self.conclude_failure(
                                                bootstrap_room=kv_chunk.room,
                                                failure_reason=(
                                                    f"XFER-1: staged state chunk of {kv_chunk.room} failed"
                                                ),
                                            )
                                            break
                                        xfer_skip = {s["i"] for s in xfer_segs}
                                _x2t = X2.now()
                                state_rc = self.maybe_send_extra(
                                    req,
                                    kv_chunk.state_indices,
                                    executor,
                                    target_rank_registration_info,
                                    xfer_skip=xfer_skip,
                                )
                                X2.add("p.extra_state", X2.now() - _x2t)
                                # Before the Failed check: an ABORT during the
                                # send also marks the room Failed.
                                if state_rc != 0:
                                    self._poison_unsettled_send(kv_chunk.room)
                                if (
                                    self.request_status.get(
                                        kv_chunk.room, KVPoll.Failed
                                    )
                                    == KVPoll.Failed
                                ):
                                    break
                                if state_rc != 0:
                                    # A request-local failure never reached the session.
                                    if not isinstance(state_rc, _LocalStateFailure):
                                        with self.session_lock:
                                            self.session_failures[
                                                req.mooncake_session_id
                                            ] += 1
                                            self.failed_sessions.add(
                                                req.mooncake_session_id
                                            )
                                    self.conclude_failure(
                                        bootstrap_room=kv_chunk.room,
                                        failure_reason=(
                                            "Failed to send state components of "
                                            f"{kv_chunk.room} to "
                                            f"{NetworkAddress(req.endpoint, req.dst_port).to_host_port_str()}"
                                        ),
                                    )
                                    break

                            # Only the last chunk we need to send the aux data,
                            # and from one rank per decode slot: the others
                            # send KV pages (and their state) only.
                            ret = (
                                self.send_aux(
                                    req,
                                    kv_chunk.prefill_aux_index,
                                    target_rank_registration_info.dst_aux_ptrs,
                                    target_rank_registration_info.dst_aux_item_lens,
                                )
                                if self._is_aux_writer(
                                    dst_tp_rank=target_rank_registration_info.dst_tp_rank,
                                    dst_attn_tp_size=target_rank_registration_info.dst_attn_tp_size,
                                )
                                and not _x2_skip
                                else 0
                            )
                            if ret != 0:
                                with self.session_lock:
                                    self.session_failures[req.mooncake_session_id] += 1
                                    self.failed_sessions.add(req.mooncake_session_id)
                                    logger.error(
                                        f"Session {req.mooncake_session_id} failed."
                                    )
                                # The aux write targets decode's metadata
                                # slot, which the deferred release also frees.
                                self._poison_unsettled_send(req.room)
                            polls.append(True if ret == 0 else False)
                            dst_ranks_infos.append((req.endpoint, req.dst_port))

                            # Only sync status when all the dst ranks have received the kvcache
                            if len(polls) == req.required_dst_info_num:
                                if X2.ON:
                                    X2.mark(req.room, "p_concl")
                                    X2.finish(req.room, [
                                        ("p.lag.enq_last->concl", "p_enq_last", "p_concl"),
                                        ("p.lag.enq->concl", "p_enq", "p_concl"),
                                        ("p.lag.enq->deq1", "p_enq", "p_deq1"),
                                        ("p.lag.defer1->concl", "p_defer1", "p_concl"),
                                    ])
                                self.__dict__.get("_x2_jit", {}).pop(req.room, None)
                                status = KVPoll.Success if all(polls) else KVPoll.Failed
                                self.conclude_transfer(
                                    bootstrap_room=req.room,
                                    status=status,
                                    targets=dst_ranks_infos,
                                    failure_reason=(
                                        None
                                        if status == KVPoll.Success
                                        else f"Failed to send aux data of {req.room}"
                                    ),
                                )
                        if not _x2_skip:
                            _x2_done.add(req.mooncake_session_id)
                    else:
                        # Dummy request means the decode instance is not used, so its status can be marked as success directly
                        # Dummy request does not need to sync status to decode endpoint
                        if kv_chunk.is_last_chunk and req.room in self.request_status:
                            self.update_status(req.room, KVPoll.Success)

                    if self.enable_trace:
                        mooncake_trace_slice(
                            kv_chunk.trace_ctx,
                            MooncakeRequestStage.MOONCAKE_WORKER_SEND_SESSION,
                            start_ts,
                        )

                if self.enable_trace:
                    kv_chunk.trace_ctx.trace_slice_end(
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.stage_name,
                        MooncakeRequestStage.MOONCAKE_WORKER_SEND.level,
                        thread_finish_flag=True,
                    )

                if staging_deferred:
                    X2.add("p.chunk_proc_deferred", X2.now() - _x2c0)
                    continue
                X2.add("p.chunk_proc", X2.now() - _x2c0)

                # A room started anew since this chunk was counted no longer
                # counts it: the decrement and the report find nothing.
                self._add_staging_outstanding(kv_chunk.room, -1, if_counted=True)
                self.note_send_finished(kv_chunk.room, kv_chunk.send_record)
                if self.enable_deferred_decode_kv_release:
                    # In-flight write finished; if aborted and nothing outstanding,
                    # the pages are idle -> release the held ack.
                    self._maybe_ack_drained_abort(kv_chunk.room)
                # Tear down only when no chunk is still outstanding and the room
                # has concluded: already cleared, Success, or a Failed *last*
                # chunk. A non-last Failed chunk keeps the room (more chunks may
                # follow), not on the last chunk alone since an earlier deferred
                # chunk may still need to transfer.
                # Read the status once: the scheduler can clear a Failed room
                # between two reads.
                status = self.request_status.get(kv_chunk.room)
                if self._staging_outstanding.get(kv_chunk.room, 0) <= 0 and (
                    status is None
                    or status == KVPoll.Success
                    or (kv_chunk.is_last_chunk and status == KVPoll.Failed)
                ):
                    self.transfer_infos.pop(kv_chunk.room, None)
                    self.req_to_decode_prefix_len.pop(kv_chunk.room, None)
                    if self.enable_staging:
                        # Purge prefetch bookkeeping for the finished room.
                        # Snapshot first: the scheduler thread adds concurrently.
                        for key in list(self._staging_ctx.prefetch_requested):
                            if key[0] == kv_chunk.room:
                                self._staging_ctx.prefetch_requested.discard(key)
                        self._staging_ctx.prefetched_rooms.discard(kv_chunk.room)
                        self.__dict__.get("_xfer_eqtp_rooms", set()).discard(kv_chunk.room)
                        self.__dict__.get("_xfer_eqtp_decided", {}).pop(kv_chunk.room, None)
                    # Publish worker cleanup last: deferred allocation must not
                    # acknowledge Success while this worker can still erase
                    # bookkeeping for a subsequent transfer using the same room.
                    self._pop_staging_outstanding(kv_chunk.room)

            except Exception as e:
                # NOTE(shangming): Remove this when we make sure the transfer thread is bug-free
                if kv_chunk is not None:
                    self.poison_deferred_ack_room(kv_chunk.room)
                    # The worker stops: fail its room so that no page move
                    # waits for a send it will never finish.
                    self.record_failure(kv_chunk.room, f"Transfer worker failed: {e}")
                    self.update_status(kv_chunk.room, KVPoll.Failed)
                raise RuntimeError(
                    f"Transfer thread failed because of {e}. Prefill instance with bootstrap_port={self.bootstrap_port} is dead."
                )

    def _handle_abort_notification(self, msg: List[bytes]) -> bool:
        if not msg or msg[0] != ABORT_TAG:
            return False
        notification = legacy.parse_abort(msg)
        if notification is not None:
            self._on_abort_notification(notification)
        return True

    def _on_abort_notification(self, notification: AbortNotification) -> None:
        room = notification.room
        status = self.request_status.get(room)
        room_active = status is not None and status != KVPoll.Success

        if self.enable_deferred_decode_kv_release:
            self._handle_deferred_abort_notification(notification, room_active)
        else:
            self._handle_legacy_abort_notification(notification, room_active)

    def _handle_deferred_abort_notification(
        self, notification: AbortNotification, room_active: bool
    ) -> None:
        room = notification.room
        if room_active:
            self._mark_aborted_by_decode(room)

        ack_target = notification.deferred_ack_target()
        if ack_target is None:
            return
        self.register_deferred_ack_target(room, ack_target)
        self._maybe_ack_drained_abort(room)
        if room_active:
            logger.debug(
                "Received abort notification for room %s, marked as Failed; "
                "ACK deferred until transfer drains",
                room,
            )

    def _handle_legacy_abort_notification(
        self, notification: AbortNotification, room_active: bool
    ) -> None:
        room = notification.room
        if room_active:
            self._mark_aborted_by_decode(room)
            logger.debug(
                "Received abort notification for room %s, marked as Failed", room
            )
        else:
            logger.debug(
                "Received abort notification for room %s, ignoring "
                "(already completed or unknown)",
                room,
            )

        if notification.decode_ip is None or notification.decode_port is None:
            return
        try:
            na = NetworkAddress(notification.decode_ip, notification.decode_port)
            # Deferred ACKs carry a rank; the feature-off wire format does not.
            self._send_multipart_locked(
                na.to_tcp(),
                [ABORT_ACK_TAG, str(room).encode("ascii")],
                is_ipv6=na.is_ipv6,
            )
            logger.debug(
                "Sent ABORT_ACK for room %s to %s:%s",
                room,
                notification.decode_ip,
                notification.decode_port,
            )
        except Exception as exc:
            logger.debug("Failed to send ABORT_ACK for room %s: %s", room, exc)

    def _parse_prefill_inbound(self, msg: List[bytes]) -> Optional[PrefillInbound]:
        """A message to this prefill rank; None or WireError when it is to be
        dropped."""
        return mooncake_legacy.parse_to_prefill(msg)

    def _parse_decode_inbound(self, msg: List[bytes]) -> Optional[DecodeInbound]:
        """A message to this decode rank; None or WireError when it is to be
        dropped."""
        return mooncake_legacy.parse_to_decode(
            msg,
            accept_abort_ack=self.enable_deferred_decode_kv_release,
            parse_kv_status=self.parse_legacy_kv_status,
        )

    def _serve_control_messages(self, recv, parse, handle) -> None:
        """Parse and handle each control message until teardown."""
        while not self._stopped:
            msg = recv()
            if msg is None:
                continue
            try:
                parsed = parse(msg)
                if parsed is not None:
                    handle(parsed)
            except WireError as e:
                logger.error("Dropping a PD control message: %s", e)

    def _on_register(self, decode_kv_args: KVArgsRegisterInfo) -> None:
        mooncake_session_id = decode_kv_args.mooncake_session_id
        decode_kv_args.requires_dcp_relayout = self.requires_dcp_relayout(
            decode_kv_args.dst_dcp_size,
            decode_kv_args.dst_dcp_rank,
        )
        if decode_kv_args.requires_dcp_relayout:
            num_entries = len(self.kv_args.kv_item_lens)
            num_draft = self.kv_args.num_draft_entries
            dst_item_lens: List[Optional[int]] = [decode_kv_args.dst_kv_item_len] * (
                num_entries - num_draft
            ) + [None] * num_draft
            decode_kv_args.dcp_token_item_lens = self.prepare_dcp_token_item_lens(
                dst_item_lens,
                decode_kv_args.dst_dcp_size,
                draft_rows_collapsed=decode_kv_args.dst_draft_rows_dcp_collapsed,
            )
            self._init_dcp_pack_buffers_once(
                decode_kv_args.dst_dcp_size, include_draft=True
            )
        layout_mismatch = self._publish_peer_registration(
            mooncake_session_id, decode_kv_args
        )
        if layout_mismatch is not None:
            logger.error(
                "Rejecting transfers to decode session %s: %s",
                mooncake_session_id,
                layout_mismatch,
            )
        else:
            logger.debug(f"Register KVArgs from {mooncake_session_id} successfully")

    def _on_transfer(self, info: TransferInfo) -> None:
        room = info.room
        mooncake_session_id = info.mooncake_session_id
        required_dst_info_num = info.required_dst_info_num
        if self.kv_shard_state_peer_only:
            self._reject_decode_without_fan_in(
                mooncake_session_id, required_dst_info_num
            )
        if room not in self.transfer_infos:
            self.transfer_infos[room] = {}

        self.transfer_infos[room][mooncake_session_id] = info
        # NOTE: after bootstrapping we can mark the req as waiting for input
        if len(self.transfer_infos[room]) == required_dst_info_num:
            self._on_transfer_info_ready(room)

    def _on_prefill_inbound(self, body: PrefillInbound) -> None:
        if isinstance(body, Watermark):
            # Staging: decode reports consumption watermark back to prefill
            handle_watermark_msg(self._staging_ctx, body)
        elif isinstance(body, StagingRsp):
            # Staging: decode replies with allocated staging offset
            handle_staging_rsp(body, self.transfer_infos)
        elif isinstance(body, AbortNotification):
            self._on_abort_notification(body)
        elif isinstance(body, KVArgsRegisterInfo):
            self._on_register(body)
        elif isinstance(body, TransferInfo):
            self._on_transfer(body)
        else:
            logger.error(
                "Dropping unexpected %s on a prefill rank", type(body).__name__
            )

    def _on_decode_inbound(self, body: DecodeInbound) -> None:
        if isinstance(body, AuxData):
            self._on_aux_data(body)
        elif isinstance(body, ChunkReady):
            # Staging: prefill notifies a chunk written to staging buffer
            self.on_chunk_ready(body)
        elif isinstance(body, StagingReq):
            # Staging: prefill pre-requests staging allocation before forward
            self._handle_staging_req(body)
        elif isinstance(body, AbortAck):
            self.on_abort_ack(body)
        elif isinstance(body, KvStatus):
            self.apply_kv_status(body)
        else:
            logger.error("Dropping unexpected %s on a decode rank", type(body).__name__)

    def start_prefill_thread(self):
        """This thread recvs pre-alloc notification from the decode engine"""
        # KVPoll.Bootstrapping -> KVPoll.WaitingForInput
        t = threading.Thread(
            target=self._serve_control_messages,
            args=(
                self._make_worker_recv(self.server_socket),
                self._parse_prefill_inbound,
                self._on_prefill_inbound,
            ),
            daemon=True,
        )
        t.start()
        self._worker_threads.append(t)

    def start_decode_thread(self):
        t = threading.Thread(
            target=self._serve_control_messages,
            args=(
                self._make_worker_recv(self.server_socket),
                self._parse_decode_inbound,
                self._on_decode_inbound,
            ),
            daemon=True,
        )
        t.start()
        self._worker_threads.append(t)
        t = self._start_heartbeat_checker_thread()
        self._worker_threads.append(t)

    def add_transfer_request(
        self,
        bootstrap_room: int,
        kv_indices: npt.NDArray[np.int32],
        index_slice: slice,
        is_last_chunk: bool,
        aux_index: Optional[int] = None,
        state_indices: Optional[List] = None,
        num_kv_tokens: Optional[int] = None,
        *,
        wait_event: Optional[object] = None,
        indices_event: Optional[object] = None,
        trace_ctx: Optional[Union[TraceReqContext, TraceNullContext]] = None,
    ):
        assert self.disaggregation_mode == DisaggregationMode.PREFILL
        assert not is_last_chunk or (is_last_chunk and aux_index is not None)

        if (
            bootstrap_room not in self.request_status
            or self.check_status(bootstrap_room) == KVPoll.Failed
        ):
            logger.debug(
                "Request with bootstrap_room=%s already failed", bootstrap_room
            )
            return

        if trace_ctx is None:
            trace_ctx = TraceNullContext()

        kv_chunk = TransferKVChunk(
            room=bootstrap_room,
            prefill_kv_indices=kv_indices,
            index_slice=index_slice,
            is_last_chunk=is_last_chunk,
            prefill_aux_index=aux_index,
            state_indices=state_indices,
            num_kv_tokens=num_kv_tokens,
            trace_ctx=trace_ctx,
            wait_event=wait_event,
            indices_event=indices_event,
        )
        if self._hold_until_transfer_info(kv_chunk):
            return

        if bootstrap_room not in self.transfer_infos:
            # This means that the current rank is a dummy rank for this request,
            # and it has already been marked as success, so there is no need to
            # add further chunks into the transfer queue.
            return

        kv_chunk.send_record = self.send_record(bootstrap_room)
        self._queue_transfer_chunk(kv_chunk)
        self.note_send_enqueued(bootstrap_room)

    def _queue_transfer_chunk(self, kv_chunk: TransferKVChunk) -> None:
        # NOTE(shangming): sharding according to the dst_infos to make sure
        # requests with the same dst_sessions will be added into the same
        # queue, which enables early abort with failed sessions.
        dst_infos = self.transfer_infos[kv_chunk.room].keys()
        session_port_sum = sum(int(session.rsplit(":", 1)[1]) for session in dst_infos)
        shard_idx = session_port_sum % len(self.transfer_queues)
        # XFER-2: shard by room so one P rank's rooms use every worker thread (TP-up: every room has the
        # same D sessions, so the port sum put them all on one thread). Per-room chunk order is kept.
        bootstrap_room = kv_chunk.room
        x2s = self.__dict__.setdefault("_x2_room_shard", {})
        if bootstrap_room not in x2s:
            x2s[bootstrap_room] = (
                bootstrap_room % len(self.transfer_queues) if _x2_flag("roomshard") else shard_idx
            )
        shard_idx = x2s[bootstrap_room]
        if kv_chunk.is_last_chunk:
            x2s.pop(bootstrap_room, None)
        if X2.ON:
            kv_chunk._x2_tq = X2.now()
            X2.mark(bootstrap_room, "p_enq")
            if kv_chunk.is_last_chunk:
                X2.mark(bootstrap_room, "p_enq_last")
            X2.add("p.enq_shard%d" % shard_idx)
        self.transfer_queues[shard_idx].put(kv_chunk)

    def get_session_id(self):
        return self.transport.session_id

    def _unblacklist_session(self, session_id: str) -> None:
        """Caller holds session_lock."""
        self.failed_sessions.discard(session_id)
        self.session_failures.pop(session_id, None)
        self.failed_session_probes.pop(session_id, None)

    def _send_probe(self, session_id: str) -> int:
        try:
            return self.transport.send_probe(session_id)
        except Exception as e:
            logger.warning("send_probe(%s) raised: %s", session_id, e)
            return -1

    def _run_one_probe_pass(self) -> None:
        """Probe due sessions with per-session exponential backoff, and drop
        sessions no request has targeted within the idle timeout: a restarted
        decode comes back under a new session id, so its old one never
        re-registers."""
        now = time.monotonic()
        due = []
        with self.session_lock:
            for session_id in list(self.failed_session_probes):
                if session_id not in self.failed_sessions:
                    del self.failed_session_probes[session_id]
            for session_id in list(self.failed_sessions):
                probe = self.failed_session_probes.setdefault(
                    session_id,
                    FailedSessionProbe(
                        last_requested=now,
                        next_probe_at=now,
                        interval=self.failed_session_probe_interval,
                    ),
                )
                if now - probe.last_requested >= self.failed_session_idle_timeout:
                    self._unblacklist_session(session_id)
                    logger.info(
                        "Dropped blacklisted session %s: no request for %.0fs",
                        session_id,
                        now - probe.last_requested,
                    )
                elif now >= probe.next_probe_at:
                    due.append(session_id)
        for session_id in due:
            rc = self._send_probe(session_id)
            with self.session_lock:
                if rc == 0:
                    was_blacklisted = session_id in self.failed_sessions
                    self._unblacklist_session(session_id)
                else:
                    was_blacklisted = False
                    probe = self.failed_session_probes.get(session_id)
                    if probe is not None:
                        probe.interval = min(
                            2 * probe.interval, self.failed_session_probe_max_interval
                        )
                        probe.next_probe_at = time.monotonic() + probe.interval
            if was_blacklisted:
                logger.info(
                    "Session %s recovered via probe; un-blacklisted", session_id
                )
                FAILED_SESSION_RECOVERIES.inc()
            elif rc != 0:
                logger.debug("Probe still failing for %s (rc=%d)", session_id, rc)

    def _failed_session_probe_loop(self) -> None:
        logger.info(
            "Starting failed-session probe loop (interval=%.1fs)",
            self.failed_session_probe_interval,
        )
        while not self._failed_session_probe_shutdown.wait(
            self.failed_session_probe_interval
        ):
            self._run_one_probe_pass()

    def _registration(self) -> KVArgsRegisterInfo:
        """This decode rank as a prefill rank will see it."""
        if self.enable_staging and self._staging_ctx.allocator is not None:
            staging_base_ptr = self._staging_ctx.allocator.get_base_ptr()
            staging_total_size = self._staging_ctx.allocator.get_total_size()
        else:
            staging_base_ptr = staging_total_size = 0
        staging_slots = getattr(self, "kv_buffer_tensors", None) or {}
        return KVArgsRegisterInfo(
            endpoint=self.local_ip,
            dst_port=self.rank_port,
            mooncake_session_id=self.get_session_id(),
            dst_kv_ptrs=list(self.kv_args.kv_data_ptrs),
            dst_aux_ptrs=list(self.kv_args.aux_data_ptrs),
            dst_aux_item_lens=(
                list(self.kv_args.aux_item_lens)
                if self.exchange_aux_item_lens
                else None
            ),
            dst_state_data_ptrs=[list(ptrs) for ptrs in self.kv_args.state_data_ptrs],
            # Note(shangming): No need to add pp rank here since decode pp size should be equal to prefill pp size or 1
            dst_tp_rank=self.kv_args.engine_rank,
            dst_attn_tp_size=self.attn_tp_size,
            # Some pools have no full-token contiguous KV (kv_item_lens empty)
            # and ship per-pool instead, so report 0.
            dst_kv_item_len=(
                self.kv_args.kv_item_lens[0] if self.kv_args.kv_item_lens else 0
            ),
            dst_kv_item_lens=list(self.kv_args.kv_item_lens),
            dst_state_item_lens=[list(lens) for lens in self.kv_args.state_item_lens],
            dst_state_dim_per_tensor=[
                list(dims)
                for dims in getattr(self.kv_args, "state_dim_per_tensor", []) or []
            ],
            dst_kv_layer_ids=list(self.kv_args.kv_layer_ids),
            dst_state_layer_ids=[list(ids) for ids in self.kv_args.state_layer_ids],
            dst_dcp_size=self.dcp_size,
            dst_dcp_rank=self.dcp_rank,
            dst_draft_rows_dcp_collapsed=self.kv_args.draft_rows_dcp_collapsed,
            num_draft_entries=self.kv_args.num_draft_entries,
            dst_needs_full_draft_kv=self.decode_enable_radix_cache,
            staging_base_ptr=staging_base_ptr,
            staging_total_size=staging_total_size,
            staging=StagingRegisterInfo(
                base_ptr=staging_base_ptr,
                total_size=staging_total_size,
                slot_layer_ids=list(staging_slots.get("slot_layer_ids") or []),
            ),
        )

    def build_receiver_registration_message(self) -> List[bytes]:
        return mooncake_legacy.encode_register(self._registration())

    def build_receiver_metadata_message(
        self,
        *,
        bootstrap_room: int,
        required_dst_info_num: int,
        kv_indices: npt.NDArray[np.int32],
        aux_index: Optional[int],
        state_indices: Optional[List],
        decode_prefix_len: Optional[int],
        is_dummy: bool,
        device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
    ) -> List[bytes]:
        return mooncake_legacy.encode_transfer(
            room=bootstrap_room,
            host=self.local_ip,
            port=self.rank_port,
            session_id=self.get_session_id(),
            kv_indices=kv_indices,
            aux_index=aux_index,
            state_indices=state_indices,
            required_dst_info_num=required_dst_info_num,
            decode_prefix_len=decode_prefix_len,
            is_dummy=is_dummy,
            device_kv_indices=device_kv_indices,
        )


class MooncakeKVSender(CommonKVSender):
    supports_host_tensor_indices = True

    @mooncake_trace_func(MooncakeRequestStage.MOONCAKE_SEND)
    def send(
        self,
        kv_indices: npt.NDArray[np.int32],
        state_indices: Optional[List] = None,
        num_kv_tokens: Optional[int] = None,
        indices_event: Optional[object] = None,
    ):
        super().send(
            kv_indices=kv_indices,
            state_indices=state_indices,
            num_kv_tokens=num_kv_tokens,
            indices_event=indices_event,
        )


class MooncakeKVReceiver(CommonKVReceiver):
    def init(self, *args, **kwargs):
        ret = super().init(*args, **kwargs)
        # XFER-1: an equal-attention-TP prefill may send through this decode's staging ring
        # (XFER_EQTP_STAGE=1 on both). Staged rooms complete only after their scatters; a room the prefill
        # sends directly allocates nothing and completes on Success as before.
        if (
            _XFER_EQTP_ENV
            and self.kv_mgr.enable_staging
            and not self.require_staging
            and getattr(self, "prefill_info", None) is not None
            and self.prefill_info.attn_tp_size == self.kv_mgr.attn_tp_size
            and not self.kv_mgr.is_mla_backend
            and self.kv_mgr._staging_ctx is not None
            and self.kv_mgr._staging_ctx.allocator is not None
        ):
            self.require_staging = True
        return ret


class MooncakeKVBootstrapServer(CommonKVBootstrapServer):
    pass
