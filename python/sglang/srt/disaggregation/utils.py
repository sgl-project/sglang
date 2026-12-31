from __future__ import annotations

import hashlib
import logging
import os
import random
import time
from collections import deque
from contextlib import nullcontext
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
    overload,
)

import msgspec
import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.arg_groups.fields.disagg import DEFERRED_DECODE_ALLOCATION_POLICIES
from sglang.srt.configs.model_config import get_dsa_mtp_topk_width, is_deepseek_dsa
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_disagg,
    get_spec,
)
from sglang.srt.utils import is_npu
from sglang.srt.utils.msgpack_utils import enc_hook, ext_hook

if TYPE_CHECKING:
    from sglang.srt.disaggregation.base.conn import KVArgs, StateType
    from sglang.srt.disaggregation.common.conn import (
        CommonKVBootstrapServer,
        CommonKVManager,
        CommonKVReceiver,
        CommonKVSender,
    )
    from sglang.srt.managers.io_struct import (
        GenerateReqInput,
        TokenizedGenerateReqInput,
    )
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.kv.storage import KVStorage
    from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
    from sglang.srt.speculative.domino_corrector import CorrectorContext

logger = logging.getLogger(__name__)

#########################
# Constants & Enums
#########################


def defers_decode_allocation(policy: Optional[str] = None) -> bool:
    if policy is None:
        policy = get_disagg().disaggregation_decode_allocation_policy
    return policy in DEFERRED_DECODE_ALLOCATION_POLICIES


def pp_sync_polls(
    polls: Optional[list],
    pp_group: GroupCoordinator,
    pp_rank: int,
    pp_size: int,
    send_window: PPSyncSendWindow,
    p2p_tag: P2PTag,
) -> list:
    """Synchronize poll states from PP0 through the PP pipeline.

    PP0 provides the data. Each later PP rank receives it from the previous
    rank and asynchronously forwards it to the next rank. The forwards stay
    un-waited for the window's depth so this rank's rounds are not tied to the
    next rank's.
    """
    if pp_size <= 1:
        assert polls is not None
        return polls

    send_window.begin_round()
    data = polls
    if pp_rank > 0:
        data = pp_group.recv_object(
            src=pp_rank - 1,
            tag=p2p_tag,
        )
    if pp_rank + 1 < pp_size:
        send_window.add(
            pp_group.send_object(
                data,
                dst=pp_rank + 1,
                async_send=True,
                tag=p2p_tag,
            )
        )
    return data


def poll_and_all_reduce_pp(
    rids: Iterable[str],
    ready_poll: int,
    pp_good_rids: Optional[List[str]] = None,
    pp_bad_rids: Optional[List[str]] = None,
) -> List[Optional[int]]:
    """Map authoritative PP consensus to poll states without polling again."""
    if pp_good_rids is None or pp_bad_rids is None:
        raise ValueError("PP consensus is required")

    good_rids = set(pp_good_rids)
    bad_rids = set(pp_bad_rids)
    return [
        KVPoll.Failed if rid in bad_rids else ready_poll if rid in good_rids else None
        for rid in rids
    ]


# Failure reasons recorded for a transfer the client or decode asked to stop.
ABORT_REASON_REQUEST = "Aborted by AbortReq."
ABORT_REASON_DECODE = "Aborted by decode-side abort notification."
# Reported by a rank that succeeded locally when the agreed outcome is an abort.
ABORT_REASON_PEER = "Aborted by a requested abort on another rank."
_ABORT_FAILURE_REASONS = frozenset({ABORT_REASON_REQUEST, ABORT_REASON_DECODE})


def pp_local_result_key(bootstrap_room: int) -> str:
    return f"local_result:{bootstrap_room}"


def is_abort_failure_reason(failure_reason: Optional[str]) -> bool:
    return failure_reason in _ABORT_FAILURE_REASONS


def poll_and_all_reduce_prefill_pp(
    pollers: List[CommonKVSender],
    attn_cp_cpu_group: dist.ProcessGroup,
    attn_tp_cpu_group: dist.ProcessGroup,
    pp_group: GroupCoordinator,
    pp_rank: int,
    pp_size: int,
    pp_poll_send_window: PPSyncSendWindow,
    p2p_tag: P2PTag,
) -> List[int]:
    """PP0 polls every stage's status and forwards its polls to the other
    stages."""
    polls: List[int] = []
    if pp_rank == 0:
        polls = _poll_prefill_pp0(pollers, attn_cp_cpu_group, attn_tp_cpu_group)
    # Propagate PP0's data to other ranks
    polls = pp_sync_polls(
        polls, pp_group, pp_rank, pp_size, pp_poll_send_window, p2p_tag
    )
    return polls


def poll_and_all_reduce_prefill_pp_sections(
    sections: List[List[CommonKVSender]],
    attn_cp_cpu_group: dist.ProcessGroup,
    attn_tp_cpu_group: dist.ProcessGroup,
    pp_group: GroupCoordinator,
    pp_rank: int,
    pp_size: int,
    pp_poll_send_window: PPSyncSendWindow,
    p2p_tag: P2PTag,
    local_result: Optional[List[bool]] = None,
) -> List[List[int]]:
    """PP0's consensus polls, one list per section, in a single PP sync.

    Carrying each section's bootstrap rooms lets a stage whose sections differ
    from PP0's, in membership or order, fail instead of applying a poll to
    another request.
    """
    rooms = [[poller.bootstrap_room for poller in section] for section in sections]
    payload = None
    if pp_rank == 0:
        flat = iter(
            _poll_prefill_pp0(
                [poller for section in sections for poller in section],
                attn_cp_cpu_group,
                attn_tp_cpu_group,
                local_result,
            )
        )
        payload = [rooms, [[next(flat) for _ in section] for section in sections]]
    if pp_rank == 0 and local_result is not None:
        payload.append(local_result)
    synced = pp_sync_polls(
        payload, pp_group, pp_rank, pp_size, pp_poll_send_window, p2p_tag
    )
    pp0_rooms, polls = synced[:2]
    if local_result is not None:
        local_result[:] = synced[2]
    assert pp0_rooms == rooms, (
        f"PP stages disagree on polled requests: PP0 polled rooms {pp0_rooms}, "
        f"PP{pp_rank} holds {rooms}"
    )
    return polls


def _poll_prefill_pp0(
    pollers: List[CommonKVSender],
    attn_cp_cpu_group: dist.ProcessGroup,
    attn_tp_cpu_group: dist.ProcessGroup,
    local_result: Optional[List[bool]] = None,
) -> List[int]:
    polls = _poll_with_failure_injection_pp(pollers)
    # The eligibility bits share the bootstrap poll's existing CPU reduction.
    values = polls if local_result is None else polls + list(map(int, local_result))
    reduced = all_reduce_attn_tp_cp(values, attn_cp_cpu_group, attn_tp_cpu_group)
    if local_result is not None:
        local_result[:] = list(map(bool, reduced[len(polls) :]))
    return reduced[: len(polls)]


def poll_and_all_reduce_transfer_release_pp(
    pollers: List[CommonKVSender],
    attn_cp_cpu_group: dist.ProcessGroup,
    attn_tp_cpu_group: dist.ProcessGroup,
    pp_group: GroupCoordinator,
    pp_rank: int,
    pp_size: int,
    pp_poll_send_window: PPSyncSendWindow,
    p2p_tag: P2PTag,
) -> Tuple[List[int], FrozenSet[int]]:
    """PP0 decides which transfers conclude and which failures are requested
    aborts; every stage applies that one decision."""
    decision = None
    if pp_rank == 0:
        local_polls = _poll_with_failure_injection_pp(pollers, release=True)
        decision = _agree_transfer_release(
            local_polls, pollers, attn_cp_cpu_group, attn_tp_cpu_group
        )
    return pp_sync_polls(
        decision, pp_group, pp_rank, pp_size, pp_poll_send_window, p2p_tag
    )


def get_dsa_seed_metadata_dim(hf_config) -> int:
    """Return the model-defined PD seed width, independent of local spec mode."""
    if not getattr(hf_config, "index_share_for_mtp_iteration", False):
        return 0
    # QSA models reuse the same flag for their draft-side index sharing but
    # carry no DSA seed metadata over PD.
    if not is_deepseek_dsa(hf_config):
        return 0
    return get_dsa_mtp_topk_width(hf_config)


def get_qsa_pending_state_indices(req: Req) -> np.ndarray:
    """Return the request-pool row that owns a QSA pending-state ring."""
    req_pool_idx = req.kv.req_pool_idx
    if req_pool_idx is None:
        raise ValueError("QSA pending-state transfer requires an allocated request row")
    return np.array([int(req_pool_idx)], dtype=np.int32)


def end_network_transfer(storage, req) -> None:
    """The request's transfers ended: the rows they addressed may be reused."""
    storage.end_network_transfer(req)


def record_network_transfer(
    storage,
    req,
    *,
    peer,
    writes: bool,
    page_indices,
    page_size: int,
    state_types: Sequence = (),
    state_indices: Optional[Sequence] = None,
) -> None:
    """Record the device rows one send (or with ``writes`` one receive)
    addresses by physical id: KV pages of ``page_size`` tokens, and each state
    entry's rows (``state_indices``, aligned with ``state_types``)."""
    storage.record_network_transfer(
        req,
        pages=page_indices,
        page_size=page_size,
        states=_state_rows(storage, state_types, state_indices),
        writes=writes,
        peer=peer,
    )


def _state_rows(storage, state_types: Sequence, state_indices: Optional[Sequence]):
    """Each state entry's ``(sub_pool, slots)`` a transfer addresses. A
    generator: a storage whose rows never move records nothing and never asks."""
    from sglang.srt.mem_cache.kv.decl import KV_PART, STATE_PART

    if state_indices is None:
        return
    # State entries are registered in the storage's wire order, so the i-th
    # entry carries the i-th wire entry's sub-pool.
    for entry, state_type, ids in zip(
        storage.wire_entries(), state_types, state_indices
    ):
        if (
            ids is None
            or entry.part not in (KV_PART, STATE_PART)
            or _wire_state_type(entry.state_type) != _wire_state_type(state_type)
        ):
            continue
        for part in ids if isinstance(ids, list) else [ids]:
            # A one-slot entry (a recurrent state's) arrives 0-d.
            yield (
                entry.sub_pool,
                (part if isinstance(part, torch.Tensor) else np.asarray(part)).reshape(
                    -1
                ),
            )


def _describe_peer(peer) -> str:
    """A network transfer's peer as a stuck wait reports it: its room when the
    peer names a sender."""
    sender = peer[0] if isinstance(peer, tuple) and peer else peer
    room = getattr(sender, "bootstrap_room", None)
    if room is None:  # a DecodeRequest
        room = getattr(getattr(sender, "req", None), "bootstrap_room", None)
    return repr(peer) if room is None else f"room {room}"


class NetworkTransferWaiter:
    """Waits on the host until the engine is done with every network transfer
    a page move cannot avoid. Each round every rank contributes one done flag,
    MIN-reduced over ``groups``, so all ranks return in the same round whatever
    order they list the transfers in. ``done`` polls the transfer, so one that
    fails at its protocol's timeout ends the wait like one that succeeds; the
    wait itself only warns. Between rounds it sleeps, releasing the GIL the
    engine's threads report through."""

    def __init__(
        self,
        done: Callable[[Any], bool],
        groups: Sequence[Optional[dist.ProcessGroup]],
        *,
        heartbeat: Optional[Callable[[], None]] = None,
        interval: float = 0.0005,
        report_after: float = 10.0,
    ):
        self._done = done
        self._groups = [g for g in groups if g is not None]
        self._heartbeat = heartbeat
        self._interval = interval
        self._report_after = report_after

    def __call__(self, transfers) -> None:
        start = time.monotonic()
        reported = start
        while True:
            local = [bool(self._done(t.peer)) for t in transfers]
            flags = [int(all(local))]
            for group in self._groups:
                flags = all_reduce_flags(flags=flags, group=group, op=dist.ReduceOp.MIN)
            if flags[0]:
                return
            if self._heartbeat is not None:
                self._heartbeat()
            now = time.monotonic()
            if now - reported >= self._report_after:
                stuck = [t.peer for t, ended in zip(transfers, local) if not ended]
                logger.warning(
                    "A KV page move has waited %.1f s for network transfers to "
                    "finish; %d of %d are still running on this rank: %s",
                    now - start,
                    len(stuck),
                    len(local),
                    [_describe_peer(p) for p in stuck[:8]],
                )
                reported = now
            time.sleep(self._interval)


#########################
# Synchronization
#########################


def _poll_with_failure_injection(pollers) -> List[int]:
    if (failure_prob := envs.SGLANG_TEST_DISAGG_FAILURE_PROB.get()) > 0:
        return [
            int(KVPoll.Failed) if random.random() < failure_prob else int(poller.poll())
            for poller in pollers
        ]
    return [int(poller.poll()) for poller in pollers]


def _poll_with_failure_injection_pp(pollers, release: bool = False) -> List[int]:
    def poll(poller):
        return poller.poll_pp_release() if release else poller.poll_pp_consensus()

    if (failure_prob := envs.SGLANG_TEST_DISAGG_FAILURE_PROB.get()) > 0:
        return [
            int(KVPoll.Failed) if random.random() < failure_prob else int(poll(poller))
            for poller in pollers
        ]
    return [int(poll(poller)) for poller in pollers]


def decode_offloads_kvcache() -> bool:
    """Whether this PD decode server offloads a finished request's KV to host."""
    return (
        get_disagg().disaggregation_mode == "decode"
        and get_disagg().disaggregation_decode_enable_offload_kvcache
    )


def _is_fake_transfer(req: Req) -> bool:
    return req.bootstrap_host == FAKE_BOOTSTRAP_HOST or (
        req.bootstrap_host is None
        and get_disagg().disaggregation_transfer_backend == "fake"
    )


def lacks_decode_peer(
    req: Union[Req, GenerateReqInput, TokenizedGenerateReqInput],
    *,
    disaggregation_mode: DisaggregationMode,
    transfer_backend: TransferBackend,
) -> bool:
    """Whether a request to a prefill server names no bootstrap host, so that
    no decode can find its KV. The caller passes its own mode and backend."""
    return (
        req.bootstrap_host is None
        and disaggregation_mode == DisaggregationMode.PREFILL
        and transfer_backend != TransferBackend.FAKE
    )


def answered_by_prefill(
    req: Req,
    *,
    disaggregation_mode: DisaggregationMode,
    transfer_backend: TransferBackend,
) -> bool:
    """Whether the prefill server answers this admitted request by itself: it
    has no decode peer, and asks for no more than the token prefill samples.

    Distinct from ``Req.is_prefill_only`` (max_new_tokens == 0, no sampling):
    this is true for a one-token request as well."""
    if not lacks_decode_peer(
        req,
        disaggregation_mode=disaggregation_mode,
        transfer_backend=transfer_backend,
    ):
        return False
    assert req.sampling_params.max_new_tokens in (0, 1), (
        f"{req.rid=} has no decode peer but asks for "
        f"{req.sampling_params.max_new_tokens} tokens"
    )
    return True


def _apply_metadata_gate(polls, decode_reqs, metadata_buffers) -> None:
    """Downgrade Success → Transferring for requests whose metadata hasn't landed.

    Mutates `polls` in-place. Called before all-reduce so that MIN across TP
    ranks naturally prevents any rank from committing before all ranks are ready.
    """
    for i, poll_val in enumerate(polls):
        if poll_val == int(KVPoll.Success):
            decode_req = decode_reqs[i]
            if _is_fake_transfer(decode_req.req):
                continue
            actual_room = metadata_buffers.bootstrap_room[
                decode_req.metadata_buffer_index, 0
            ].item()
            if actual_room == 0:
                polls[i] = int(KVPoll.Transferring)


def kv_layout_signature(kv_args: KVArgs) -> int:
    """Identify the KV layout a checksum digests.

    Two sides can compare digests only if they cover the same bytes. A prefill
    with another TP width has other per-page item lengths; a PP or
    layer-sharded prefill owns fewer buffers; the same byte sizes under another
    dtype or page layout (fp16 vs bf16, two V4 layouts) hold other bytes; a
    prefill keeping a longer window tail than its decode digests more of that
    window's pages. Shipped beside the digest, so those become one logged skip
    instead of a mismatch on every request. Positive int64 and never 0, which
    marks "no digest" in the metadata row.
    """
    layout = (
        kv_args.page_size,
        kv_args.kv_cache_dtype_str,
        kv_args.kv_layout,
        kv_args.swa_kv_cache_layout,
        [state_type.value for state_type in kv_args.state_types],
        list(kv_args.kv_item_lens),
        [list(lens) for lens in kv_args.state_item_lens],
        list(getattr(kv_args, "state_window_tails", None) or ()),
    )
    raw = hashlib.blake2b(repr(layout).encode(), digest_size=8).digest()
    return int.from_bytes(raw, "big") >> 1 | 1


def state_wire(kv_args: KVArgs) -> Optional[List[List[Optional[str]]]]:
    """A PD peer's state entries in order, as [state type, wire key(, window
    tail)]; peers pair them by position. None before registration."""
    state_types = getattr(kv_args, "state_types", None)
    if state_types is None:
        return None
    keys = getattr(kv_args, "state_wire_keys", None) or [None] * len(state_types)
    tails = getattr(kv_args, "state_window_tails", None) or [None] * len(state_types)
    return [
        [_wire_state_type(state_type).value, key] + ([] if tail is None else [tail])
        for state_type, key, tail in zip(state_types, keys, tails)
    ]


def canary_label_entries(
    wire: Optional[List[List[Optional[str]]]],
) -> List[List[Optional[str]]]:
    """The KV canary label entries of a state wire, as [state type, wire key];
    none for a peer without a wire."""
    from sglang.srt.disaggregation.base.conn import KV_CANARY_STATE_TYPES

    return [entry[:2] for entry in wire or [] if entry[0] in KV_CANARY_STATE_TYPES]


class PeerIncompatibilityError(RuntimeError):
    """A permanent wire mismatch. Abort only requests sent to this peer."""


def check_state_wire(
    prefill_wire: Optional[List[List[Optional[str]]]],
    decode_wire: Optional[List[List[Optional[str]]]],
) -> None:
    """Refuse peers whose state entries cannot pair by position; a prefill
    window tail may be longer than the decode's, never shorter."""
    if prefill_wire is None or decode_wire is None or prefill_wire == decode_wire:
        return
    from sglang.srt.disaggregation.base.conn import KV_CANARY_STATE_TYPES, StateType

    # Compare ordered KV canary label entries before pool-kind classification:
    # static canary entries carry non-None wire keys, which must not masquerade
    # as unified memory against a peer without canary labels.
    prefill_labels = canary_label_entries(prefill_wire)
    decode_labels = canary_label_entries(decode_wire)
    if prefill_labels != decode_labels:
        raise PeerIncompatibilityError(
            "PD state entry mismatch: the prefill server registers KV canary "
            f"labels {prefill_labels}, the decode server {decode_labels} (state "
            "type, label format). Run both servers with --kv-canary, the same "
            "--kv-canary-real-data and, for MHA fingerprints, the same "
            "SGLANG_KV_CANARY_ENABLE_MHA_V."
        )
    if len(prefill_wire) == len(decode_wire):
        prefill_non_canary = [
            e for e in prefill_wire if e[0] not in KV_CANARY_STATE_TYPES
        ]
        decode_non_canary = [
            e for e in decode_wire if e[0] not in KV_CANARY_STATE_TYPES
        ]
        if prefill_non_canary and decode_non_canary:
            prefill_kinds = {entry[1] is None for entry in prefill_non_canary}
            decode_kinds = {entry[1] is None for entry in decode_non_canary}
            if prefill_kinds != decode_kinds:
                raise PeerIncompatibilityError(
                    f"PD state entry mismatch: prefill server registers {prefill_wire}, "
                    f"but decode server registers {decode_wire}. A server with unified "
                    "memory cannot pair with one without it: mixed pool kinds are not "
                    "supported."
                )
        shorter = [
            (p[1], p[2], d[2])
            for p, d in zip(prefill_wire, decode_wire)
            if p[:2] == d[:2] and len(p) > 2 and len(d) > 2 and p[2] < d[2]
        ]
        if all(
            p[:2] == d[:2] and (len(p) > 2) == (len(d) > 2)
            for p, d in zip(prefill_wire, decode_wire)
        ):
            if not shorter:
                return
            raise PeerIncompatibilityError(
                "PD state entry mismatch: the prefill server keeps a shorter "
                "window tail than the decode server needs, as (sub-pool, prefill "
                f"tail, decode tail): {shorter}. Both servers need the same "
                "draft model and front rows, or a prefill keeping more."
            )
    ring_entries = [StateType.DRAFT_RING.value, StateType.REQUEST_ROW.value]
    for role, wire, other in (
        ("prefill", prefill_wire, decode_wire),
        ("decode", decode_wire, prefill_wire),
    ):
        if wire[:-2] == other and [entry[0] for entry in wire[-2:]] == ring_entries:
            raise PeerIncompatibilityError(
                f"PD state entry mismatch: only the {role} server registers a "
                f"DFLASH draft KV ring ({wire[-2:]}). Each server resolves the "
                f"ring on its own: set SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=0 on the "
                f"{role} server, or align the flags that turn the ring on."
            )
    raise PeerIncompatibilityError(
        f"PD state entry mismatch: prefill server registers {prefill_wire}, but "
        f"decode server registers {decode_wire} (state type, sub-pool, window "
        "tail). Both servers must hold the same attention and state sub-pools "
        "(model, window lengths, draft model and its front rows, unified memory "
        "settings)."
    )


def check_stage_state_wires(
    stage_wires: List[Optional[List[List[Optional[str]]]]],
    decode_wire: Optional[List[List[Optional[str]]]],
) -> None:
    """For a decode receiving from every prefill stage: each stage's entries
    pair with the decode's leading ones, and all registered stages together
    reach its last entry. ``stage_wires`` is None for an unregistered stage."""
    if decode_wire is None:
        return
    for wire in stage_wires:
        if wire is None:
            continue
        if len(wire) > len(decode_wire):
            check_state_wire(wire, decode_wire)
        check_state_wire(wire, decode_wire[: len(wire)])
    if stage_wires and all(wire is not None for wire in stage_wires):
        covered = max(len(wire) for wire in stage_wires)
        if covered < len(decode_wire):
            raise PeerIncompatibilityError(
                f"PD state entry mismatch: the prefill's pipeline stages register "
                f"{stage_wires}, but no stage registers the decode server's "
                f"entries past the first {covered}: {decode_wire[covered:]}."
            )


def align_state_indices(kv_args: KVArgs, prefill_state_indices, dst_state_indices):
    """Pair state pages before transport-specific empty-list shortcuts.

    Full labels cover exactly the uncached KV suffix. A unified window keeps
    its newest pages. Static window labels follow their transport's SWA rule.
    """
    from sglang.srt.disaggregation.base.conn import StateType

    sub_pools = getattr(kv_args, "state_sub_pools", None) or []
    state_types = getattr(kv_args, "state_types", None) or []
    aligned = list(prefill_state_indices)
    for i, state_type in enumerate(state_types):
        if state_type == StateType.KV_CANARY:
            src = aligned[i] if i < len(aligned) else None
            dst = dst_state_indices[i] if i < len(dst_state_indices) else None
            n_src = len(src) if src is not None else 0
            n_dst = len(dst) if dst is not None else 0
            if n_src != n_dst:
                raise RuntimeError(
                    f"KV_CANARY state index length mismatch: prefill={n_src}, dst={n_dst}"
                )
            if n_src == 0 and i < len(aligned):
                aligned[i] = None
            continue
        if (
            state_type not in (StateType.SWA, StateType.KV_CANARY_SWA)
            or i >= len(sub_pools)
            or sub_pools[i] is None
        ):
            continue
        if i >= len(aligned) or i >= len(dst_state_indices):
            continue
        src, dst = aligned[i], dst_state_indices[i]
        if src is None or dst is None or len(src) <= len(dst):
            continue
        aligned[i] = src[len(src) - len(dst) :]
    return aligned


def state_indices_per_entry(
    kv_args: KVArgs,
    state_types: Sequence,
    payloads: Dict,
    window_payload: Callable[[Optional[str]], Any],
    *,
    suffix_payload: Optional[Callable[[], Any]] = None,
) -> List:
    """One payload per state entry: an entry carrying a local page-selection
    rule dispatches to the local suffix or window builder; a sub-pool window
    entry carries its own sub-pool's pages; any other entry uses its state
    type's payload (or None)."""
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.mem_cache.static_kv_storage import LabelPageScope

    page_scopes = getattr(kv_args, "state_page_scopes", None) or [None] * len(
        state_types
    )
    page_sub_pools = getattr(kv_args, "state_page_sub_pools", None) or [None] * len(
        state_types
    )
    result = []
    for st, sub_pool, page_scope, page_sub_pool in zip(
        state_types, kv_args.state_sub_pools, page_scopes, page_sub_pools
    ):
        if page_scope == LabelPageScope.SUFFIX:
            if suffix_payload is None:
                raise ValueError(
                    f"State entry {st} declares suffix page scope without suffix_payload"
                )
            result.append(suffix_payload())
        elif page_scope == LabelPageScope.WINDOW:
            result.append(
                window_payload(page_sub_pool if page_sub_pool is not None else sub_pool)
            )
        elif sub_pool is not None and st == StateType.SWA:
            result.append(window_payload(sub_pool))
        elif st in payloads:
            result.append(payloads[st]())
        else:
            result.append(None)
    return result


def all_reduce_flags(
    flags: List[int], group: dist.ProcessGroup, op: dist.ReduceOp
) -> List[int]:
    """Reduce one small int per entry across `group`; every rank must pass the
    same number of entries in the same order. Empty or single-rank: unchanged."""
    if not flags or dist.get_world_size(group) == 1:
        return flags

    tensor_to_reduce = torch.tensor(flags, dtype=torch.int32, device="cpu")
    dist.all_reduce(tensor_to_reduce, op=op, group=group)
    return tensor_to_reduce.tolist()


def _all_reduce_polls(polls: List[int], group: dist.ProcessGroup) -> List[int]:
    """MIN-reduce poll states so no rank commits ahead of its peers."""
    return all_reduce_flags(flags=polls, group=group, op=dist.ReduceOp.MIN)


def poll_and_all_reduce(
    pollers,
    gloo_group: dist.ProcessGroup,
    decode_reqs=None,
    metadata_buffers: Optional[MetadataBuffers] = None,
):
    # at a certain prob, the poll is failed to simulate failure
    polls = _poll_with_failure_injection(pollers)

    # Apply metadata gate on the decode requests to downgrade Success → Transferring for requests whose metadata hasn't landed.
    if decode_reqs is not None and metadata_buffers is not None:
        _apply_metadata_gate(polls, decode_reqs, metadata_buffers)
    return _all_reduce_polls(polls, gloo_group)


def poll_and_all_reduce_attn_cp_tp_group(
    pollers,
    attn_cp_cpu_group: dist.ProcessGroup,
    attn_tp_cpu_group: dist.ProcessGroup,
):
    # First sync across attn-tp ranks so all TP participants for a given (dp, cp)
    # shard observe the same status transitions.
    polls = poll_and_all_reduce(pollers, attn_tp_cpu_group)

    # Then sync across attn-cp ranks, so all TPxCP participants in one DP shard
    # converge to the same global status.
    return _all_reduce_polls(polls, attn_cp_cpu_group)


def poll_and_all_reduce_transfer_release(
    pollers,
    attn_cp_cpu_group: dist.ProcessGroup,
    attn_tp_cpu_group: dist.ProcessGroup,
) -> Tuple[List[int], FrozenSet[int]]:
    """Reduced polls, plus the indices of the failed transfers that every attn
    TP/CP rank saw as a requested abort."""
    local_polls = _poll_with_failure_injection(pollers)
    return _agree_transfer_release(
        local_polls, pollers, attn_cp_cpu_group, attn_tp_cpu_group
    )


def _agree_transfer_release(
    local_polls: List[int],
    pollers,
    attn_cp_cpu_group: dist.ProcessGroup,
    attn_tp_cpu_group: dist.ProcessGroup,
) -> Tuple[List[int], FrozenSet[int]]:
    polls = all_reduce_attn_tp_cp(local_polls, attn_cp_cpu_group, attn_tp_cpu_group)
    if KVPoll.Failed not in polls:
        return polls, frozenset()
    failed = [i for i, poll in enumerate(polls) if poll == KVPoll.Failed]
    # A rank whose own poll did not fail holds no reason and stays neutral;
    # the MIN reduce lets a transfer error on any rank outrank an abort.
    aborted = [
        int(local_polls[i] != KVPoll.Failed or pollers[i].failed_by_requested_abort())
        for i in failed
    ]
    aborted = all_reduce_attn_tp_cp(aborted, attn_cp_cpu_group, attn_tp_cpu_group)
    return polls, frozenset(i for i, flag in zip(failed, aborted) if flag)


def all_reduce_attn_tp_cp(
    flags: List[int],
    attn_cp_cpu_group: dist.ProcessGroup,
    attn_tp_cpu_group: dist.ProcessGroup,
) -> List[int]:
    """MIN over attn TP, then attn CP, so every rank of one DP shard agrees."""
    flags = _all_reduce_polls(flags, attn_tp_cpu_group)
    return _all_reduce_polls(flags, attn_cp_cpu_group)


def poll_and_all_reduce_with_staging(
    decode_reqs,
    staging_handler,
    gloo_group: dist.ProcessGroup,
    metadata_buffers: Optional[MetadataBuffers] = None,
    pollers=None,
):
    """Staging-aware polling: advance scatter, demote incomplete transfers, all_reduce."""
    for decode_req in decode_reqs:
        if decode_req.kv_receiver.require_staging and not staging_handler.is_done(
            decode_req
        ):
            staging_handler.advance_scatter(decode_req)

    # allow test injection of failure probability at runtime
    if pollers is None:
        pollers = [dr.kv_receiver for dr in decode_reqs]
    raw_polls = _poll_with_failure_injection(pollers)
    for i, decode_req in enumerate(decode_reqs):
        if decode_req.kv_receiver.require_staging and staging_handler.is_failed(
            decode_req
        ):
            # Staging completion timed out; KVPoll.Failed == 0 propagates
            # through the MIN all_reduce.
            raw_polls[i] = int(KVPoll.Failed)
            continue
        if raw_polls[i] == int(KVPoll.Success):
            if decode_req.kv_receiver.require_staging and not staging_handler.is_done(
                decode_req
            ):
                raw_polls[i] = int(KVPoll.Transferring)
    # Apply metadata gate on the decode requests to downgrade Success → Transferring for requests whose metadata hasn't landed.
    if metadata_buffers is not None:
        _apply_metadata_gate(raw_polls, decode_reqs, metadata_buffers)
    return _all_reduce_polls(raw_polls, gloo_group)


#########################
# Metadata Buffers
#########################


class ReqToMetadataIdxAllocator:
    """A memory pool that maps a request to its first output token location."""

    def __init__(
        self,
        size: int,
    ):
        self.size = size
        self.free_slots = deque(list(range(size)))

    def available_size(self):
        return len(self.free_slots)

    def alloc(self) -> Optional[int]:
        if len(self.free_slots) == 0:
            return None

        return self.free_slots.popleft()

    def free(self, free_index: int):
        self.free_slots.append(free_index)


class CustomizedInfoError(ValueError):
    pass


def encode_customized_info(customized_info: Optional[Dict[str, List[Any]]]) -> bytes:
    """The bytes a request's ``customized_info`` takes in the metadata row."""
    if customized_info is None:
        return b""
    try:
        return msgspec.msgpack.encode(
            customized_info,
            enc_hook=lambda obj: enc_hook(
                obj.detach().cpu() if isinstance(obj, torch.Tensor) else obj
            ),
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise CustomizedInfoError(f"Invalid customized_info: {exc}") from exc


def metadata_buffer_device(custom_mem_pool=None) -> str:
    if is_npu():
        # For ascend backend, output tokens are placed in the NPU and will be transferred by D2D channel.
        return "npu"
    if custom_mem_pool:
        # TODO(shangming): Fix me (use 'cuda') when nvlink_transport of Mooncake is bug-free
        return "cpu"
    if envs.SGLANG_CUSTOM_MEM_POOL.get() == "INTRA_NODE_NVLINK":
        return "cuda"
    return "cpu"


class MetadataBuffers:
    CUSTOMIZED_INFO_SLOTS = slice(6, 8)
    DEFAULT_TOP_LOGPROBS_NUM = 128

    @classmethod
    def hidden_states_buffer_index(
        cls, customized_info: bool, sampling_mask: bool
    ) -> int:
        """Position of ``output_hidden_states`` in ``get_buf_infos``: after the
        optional customized-info and sampling-mask buffers and the two
        speculative top-k ones."""
        return (
            cls.CUSTOMIZED_INFO_SLOTS.start
            + 2 * customized_info
            + 3 * sampling_mask
            + 2
        )

    def __init__(
        self,
        size: int,
        hidden_size: int,
        hidden_states_dtype: torch.dtype,
        max_sampling_mask_tokens: int,
        max_top_logprobs_num: int = DEFAULT_TOP_LOGPROBS_NUM,
        custom_mem_pool: torch.cuda.MemPool = None,
        output_dsa_topk_indices_dim: int = 0,
        *,
        kv_checksum_enabled: bool = False,
    ):
        self.custom_mem_pool = custom_mem_pool
        self.output_dsa_topk_indices_dim = output_dsa_topk_indices_dim
        self.enable_sampling_mask = envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.get()
        customized_info_capacity_env = envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES
        customized_info_capacity = (
            customized_info_capacity_env.parse(
                os.environ[customized_info_capacity_env.name]
            )
            if customized_info_capacity_env.is_set()
            else customized_info_capacity_env.get()
        )
        if customized_info_capacity < 0:
            raise ValueError(
                f"{customized_info_capacity_env.name} must be non-negative "
                f"(got {customized_info_capacity})"
            )
        device = metadata_buffer_device(self.custom_mem_pool)
        self.on_device: bool = device != "cpu"
        # TODO: Fix me when npu backend supports torch.uint64
        bootstrap_room_dtype = torch.int64 if device == "npu" else torch.uint64
        with (
            torch.cuda.use_mem_pool(self.custom_mem_pool)
            if self.custom_mem_pool
            else nullcontext()
        ):
            # We transfer the metadata of first output token to decode
            # The minimal size for RDMA is 64Bytes, so we pad it to > 64Bytes
            self.output_ids = torch.zeros((size, 16), dtype=torch.int32, device=device)
            self.cached_tokens = torch.zeros(
                (size, 16), dtype=torch.int32, device=device
            )
            self.output_token_logprobs_val = torch.zeros(
                (size, 16), dtype=torch.float32, device=device
            )
            self.output_token_logprobs_idx = torch.zeros(
                (size, 16), dtype=torch.int32, device=device
            )
            self.output_top_logprobs_val = torch.zeros(
                (size, max_top_logprobs_num), dtype=torch.float32, device=device
            )
            self.output_top_logprobs_idx = torch.zeros(
                (size, max_top_logprobs_num), dtype=torch.int32, device=device
            )
            self.output_customized_info = None
            self.output_customized_info_len = None
            if customized_info_capacity:
                self.output_customized_info = torch.zeros(
                    (size, customized_info_capacity), dtype=torch.uint8, device=device
                )
                self.output_customized_info_len = torch.zeros(
                    (size, 16), dtype=torch.int32, device=device
                )
            self.output_token_sampling_mask_len = None
            self.output_token_sampling_mask_idx = None
            self.output_token_sampling_logprobs = None
            if self.enable_sampling_mask:
                self.output_token_sampling_mask_len = torch.zeros(
                    (size, 16), dtype=torch.int32, device=device
                )
                self.output_token_sampling_mask_idx = torch.zeros(
                    (size, max_sampling_mask_tokens), dtype=torch.int32, device=device
                )
                self.output_token_sampling_logprobs = torch.zeros(
                    (size, max_sampling_mask_tokens),
                    dtype=torch.float32,
                    device=device,
                )
            # For PD + spec decode
            self.output_topk_p = torch.zeros(
                (size, 16), dtype=torch.float32, device=device
            )
            self.output_topk_index = torch.zeros(
                (size, 16), dtype=torch.int64, device=device
            )
            self.output_hidden_states = torch.zeros(
                (size, hidden_size), dtype=hidden_states_dtype, device=device
            )
            if self.output_dsa_topk_indices_dim > 0:
                self.output_dsa_topk_indices = torch.full(
                    (size, self.output_dsa_topk_indices_dim),
                    -1,
                    dtype=torch.int32,
                    device=device,
                )
            else:
                self.output_dsa_topk_indices = None
            # Request validation: store bootstrap_room to detect metadata corruption
            self.bootstrap_room = torch.zeros(
                (size, 8), dtype=bootstrap_room_dtype, device=device
            )

        self.kv_checksum: torch.Tensor | None = None
        if kv_checksum_enabled:
            with (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.custom_mem_pool
                else nullcontext()
            ):
                # Width 8 (uint64) keeps the per-row size at the 64 B RDMA minimum.
                self.kv_checksum = torch.zeros(
                    (self.output_ids.shape[0], 8),
                    dtype=self.bootstrap_room.dtype,
                    device=self.bootstrap_room.device,
                )

    def set_kv_checksum(self, req: Req, digest: int, signature: int) -> None:
        # Slot 0 the digest, slot 1 the layout signature it was taken under;
        # the row is 8 wide for the 64 B RDMA minimum anyway.
        row = self.kv_checksum[req.metadata_buffer_index]
        row[0] = digest
        row[1] = signature

    def get_kv_checksum(self, idx: int) -> Tuple[int, int]:
        """Return ``(digest, signature)``; ``(0, 0)`` means no digest was written."""
        digest, signature = self.kv_checksum[idx, :2].tolist()
        return int(digest), int(signature)

    def clear_slot(self, idx: int) -> None:
        """Reset the fields the next owner reads before its prefill writes
        them, so it sees "not yet written" instead of the previous owner's."""
        self.bootstrap_room[idx] = 0
        if self.kv_checksum is not None:
            self.kv_checksum[idx] = 0

    def get_buf_infos(self):
        bufs = [
            self.output_ids,
            self.cached_tokens,
            self.output_token_logprobs_val,
            self.output_token_logprobs_idx,
            self.output_top_logprobs_val,
            self.output_top_logprobs_idx,
            self.output_customized_info,
            self.output_customized_info_len,
            self.output_token_sampling_mask_len,
            self.output_token_sampling_mask_idx,
            self.output_token_sampling_logprobs,
            self.output_topk_p,
            self.output_topk_index,
            self.output_hidden_states,
        ]
        if self.output_dsa_topk_indices is not None:
            bufs.append(self.output_dsa_topk_indices)
        bufs.append(self.bootstrap_room)
        if self.kv_checksum is not None:
            bufs.append(self.kv_checksum)
        bufs = [buf for buf in bufs if buf is not None]
        if self.output_customized_info is not None:
            assert bufs[self.CUSTOMIZED_INFO_SLOTS] == [
                self.output_customized_info,
                self.output_customized_info_len,
            ]
        hidden_states_index = self.hidden_states_buffer_index(
            self.output_customized_info is not None, self.enable_sampling_mask
        )
        assert bufs[hidden_states_index] is self.output_hidden_states
        ptrs = [buf.data_ptr() for buf in bufs]
        data_lens = [buf.nbytes for buf in bufs]
        item_lens = [buf[0].nbytes for buf in bufs]
        return ptrs, data_lens, item_lens

    def get_buf(self, idx: int):
        return (
            self.output_ids[idx].clone(),
            self.cached_tokens[idx].clone(),
            self.output_token_logprobs_val[idx].clone(),
            self.output_token_logprobs_idx[idx].clone(),
            self.output_top_logprobs_val[idx].clone(),
            self.output_top_logprobs_idx[idx].clone(),
            (
                self.output_token_sampling_mask_len[idx].clone()
                if self.enable_sampling_mask
                else None
            ),
            (
                self.output_token_sampling_mask_idx[idx].clone()
                if self.enable_sampling_mask
                else None
            ),
            (
                self.output_token_sampling_logprobs[idx].clone()
                if self.enable_sampling_mask
                else None
            ),
            self.output_topk_p[idx].clone(),
            self.output_topk_index[idx].clone(),
            self.output_hidden_states[idx].clone(),
            (
                self.output_dsa_topk_indices[idx].clone()
                if self.output_dsa_topk_indices is not None
                else None
            ),
            self.bootstrap_room[idx].clone(),
        )

    def get_customized_info(self, idx: int) -> dict[str, list[object]] | None:
        if self.output_customized_info is None:
            return None
        length = int(self.output_customized_info_len[idx, 0].item())
        if not 0 <= length <= self.output_customized_info.shape[1]:
            raise ValueError(f"Invalid disaggregation customized_info length: {length}")
        if length == 0:
            return None
        payload = self.output_customized_info[idx, :length].cpu().numpy().tobytes()
        return msgspec.msgpack.decode(
            payload, type=dict[str, list[object]], ext_hook=ext_hook
        )

    def _set_customized_info(self, req: Req):
        if self.output_customized_info is None:
            if req.customized_info:
                raise CustomizedInfoError(
                    "customized_info transfer is disabled. Set "
                    "SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES to the same positive "
                    "capacity on both prefill and decode."
                )
            return
        payload = encode_customized_info(req.customized_info)
        if len(payload) > self.output_customized_info.shape[1]:
            raise CustomizedInfoError(
                f"customized_info payload ({len(payload)} bytes) exceeds "
                "disaggregation metadata capacity "
                f"({self.output_customized_info.shape[1]} bytes). Increase "
                "SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES on both prefill and decode."
            )
        idx = req.metadata_buffer_index
        if payload:
            try:
                msgspec.msgpack.decode(
                    payload, type=dict[str, list[object]], ext_hook=ext_hook
                )
            except (TypeError, ValueError, OverflowError) as exc:
                raise CustomizedInfoError(f"Invalid customized_info: {exc}") from exc
            self.output_customized_info[idx, : len(payload)].copy_(
                torch.from_numpy(np.frombuffer(payload, dtype=np.uint8).copy())
            )
        self.output_customized_info_len[idx, 0] = len(payload)

    def set_buf(self, req: Req, first_output_id: Optional[int] = None):
        # first_output_id: the sampled first token, for a send made before the
        # request's result appends it to output_ids.
        self._set_customized_info(req)
        self.output_ids[req.metadata_buffer_index][0] = (
            req.output_ids[0] if first_output_id is None else first_output_id
        )
        # The cached_tokens buffer is (size, 16); slots 0-3 hold cached token
        # counts and slots 4-6 are reused for multimodal prompt token counts
        # (slots 7-15 remain spare). This avoids adding new RDMA buffers.
        # Slot map: 0=cached 1=device 2=host 3=storage 4=image 5=audio 6=video.
        self.cached_tokens[req.metadata_buffer_index][0] = req.cached_tokens
        self.cached_tokens[req.metadata_buffer_index][1] = req.cached_tokens_device
        self.cached_tokens[req.metadata_buffer_index][2] = req.cached_tokens_host
        self.cached_tokens[req.metadata_buffer_index][3] = req.cached_tokens_storage

        # Compute multimodal prompt token counts on the prefill node so decode
        # can report them in usage.
        image_t, audio_t, video_t = req.get_mm_token_counts()
        self.cached_tokens[req.metadata_buffer_index][4] = image_t
        self.cached_tokens[req.metadata_buffer_index][5] = audio_t
        self.cached_tokens[req.metadata_buffer_index][6] = video_t
        if req.return_logprob:
            if req.logprob.output_token_logprobs_val:  # not none or empty list
                self.output_token_logprobs_val[req.metadata_buffer_index][0] = (
                    req.logprob.output_token_logprobs_val[0]
                )
            if req.logprob.output_token_logprobs_idx:  # not none or empty list
                self.output_token_logprobs_idx[req.metadata_buffer_index][0] = (
                    req.logprob.output_token_logprobs_idx[0]
                )

            if req.logprob.output_top_logprobs_val:  # not none or empty list
                top_logprobs_len = len(req.logprob.output_top_logprobs_val[0])
                max_top_logprobs_len = self.output_top_logprobs_val.shape[1]
                if top_logprobs_len > max_top_logprobs_len:
                    raise RuntimeError(
                        f"top_logprobs_num {top_logprobs_len} exceeds "
                        f"disaggregation metadata capacity {max_top_logprobs_len}. "
                        "Lower top_logprobs_num or increase the metadata buffer."
                    )
                self.output_top_logprobs_val[req.metadata_buffer_index][
                    : len(req.logprob.output_top_logprobs_val[0])
                ] = torch.tensor(
                    req.logprob.output_top_logprobs_val[0],
                    dtype=torch.float32,
                    device="cpu",
                )
            if req.logprob.output_top_logprobs_idx:  # not none or empty list
                self.output_top_logprobs_idx[req.metadata_buffer_index][
                    : len(req.logprob.output_top_logprobs_idx[0])
                ] = torch.tensor(
                    req.logprob.output_top_logprobs_idx[0],
                    dtype=torch.int32,
                    device="cpu",
                )
        if req.return_sampling_mask:
            # Prefill streams a request only once its KV transfer ends or it aborts,
            # so the first token's row is the only one queued here.
            chunk = req.sampling_mask_rows.view()
            mask_len = len(chunk.token_ids)
            self.output_token_sampling_mask_len[req.metadata_buffer_index][0] = mask_len
            self.output_token_sampling_mask_idx[
                req.metadata_buffer_index, :mask_len
            ].copy_(torch.from_numpy(chunk.token_ids))
            self.output_token_sampling_logprobs[
                req.metadata_buffer_index, : len(chunk.logprobs)
            ].copy_(torch.from_numpy(chunk.logprobs))
        # For PD + spec decode
        if req.hidden_states_tensor is not None:
            # speculative_eagle_topk should not be greater than 16 currently
            topk = req.output_topk_p.size(0)

            self.output_topk_p[req.metadata_buffer_index, :topk].copy_(
                req.output_topk_p
            )
            self.output_topk_index[req.metadata_buffer_index, :topk].copy_(
                req.output_topk_index
            )
            self.output_hidden_states[req.metadata_buffer_index].copy_(
                req.hidden_states_tensor
            )
            if self.output_dsa_topk_indices is not None:
                dsa_topk_indices = req.output_dsa_topk_indices
                if dsa_topk_indices is not None:
                    self.output_dsa_topk_indices[req.metadata_buffer_index].copy_(
                        dsa_topk_indices
                    )
                else:
                    self.output_dsa_topk_indices[req.metadata_buffer_index].fill_(-1)
        # Store bootstrap_room for validation on decode side
        self.bootstrap_room[req.metadata_buffer_index, 0] = (
            req.bootstrap_room if req.bootstrap_room is not None else 0
        )


#########################
# Transfer Backend
#########################


class TransferBackend(Enum):
    MOONCAKE = "mooncake"
    MORI = "mori"
    NIXL = "nixl"
    ASCEND = "ascend"
    FAKE = "fake"


class KVClassType(Enum):
    KVARGS = "kvargs"
    MANAGER = "manager"
    SENDER = "sender"
    RECEIVER = "receiver"
    BOOTSTRAP_SERVER = "bootstrap_server"


@overload
def get_kv_class(
    transfer_backend: TransferBackend, class_type: Literal[KVClassType.KVARGS]
) -> Type[KVArgs]: ...
@overload
def get_kv_class(
    transfer_backend: TransferBackend, class_type: Literal[KVClassType.MANAGER]
) -> Type[CommonKVManager]: ...
@overload
def get_kv_class(
    transfer_backend: TransferBackend, class_type: Literal[KVClassType.SENDER]
) -> Type[CommonKVSender]: ...
@overload
def get_kv_class(
    transfer_backend: TransferBackend, class_type: Literal[KVClassType.RECEIVER]
) -> Type[CommonKVReceiver]: ...
@overload
def get_kv_class(
    transfer_backend: TransferBackend, class_type: Literal[KVClassType.BOOTSTRAP_SERVER]
) -> Type[CommonKVBootstrapServer]: ...


def get_kv_class(
    transfer_backend: TransferBackend, class_type: KVClassType
) -> Optional[Type]:
    from sglang.srt.disaggregation.base import KVArgs

    # Every backend shares the same KVArgs container.
    if class_type == KVClassType.KVARGS:
        return KVArgs

    if transfer_backend == TransferBackend.MOONCAKE:
        from sglang.srt.disaggregation.mooncake import (
            MooncakeKVBootstrapServer,
            MooncakeKVManager,
            MooncakeKVReceiver,
            MooncakeKVSender,
        )

        class_mapping = {
            KVClassType.MANAGER: MooncakeKVManager,
            KVClassType.SENDER: MooncakeKVSender,
            KVClassType.RECEIVER: MooncakeKVReceiver,
            KVClassType.BOOTSTRAP_SERVER: MooncakeKVBootstrapServer,
        }
    elif transfer_backend == TransferBackend.MORI:
        from sglang.srt.disaggregation.mori import (
            MoriKVBootstrapServer,
            MoriKVManager,
            MoriKVReceiver,
            MoriKVSender,
        )

        class_mapping = {
            KVClassType.MANAGER: MoriKVManager,
            KVClassType.SENDER: MoriKVSender,
            KVClassType.RECEIVER: MoriKVReceiver,
            KVClassType.BOOTSTRAP_SERVER: MoriKVBootstrapServer,
        }
    elif transfer_backend == TransferBackend.ASCEND:
        from sglang.srt.disaggregation.ascend import (
            AscendKVBootstrapServer,
            AscendKVManager,
            AscendKVReceiver,
            AscendKVSender,
        )

        class_mapping = {
            KVClassType.MANAGER: AscendKVManager,
            KVClassType.SENDER: AscendKVSender,
            KVClassType.RECEIVER: AscendKVReceiver,
            KVClassType.BOOTSTRAP_SERVER: AscendKVBootstrapServer,
        }
    elif transfer_backend == TransferBackend.NIXL:
        from sglang.srt.disaggregation.nixl import (
            NixlKVBootstrapServer,
            NixlKVManager,
            NixlKVReceiver,
            NixlKVSender,
        )

        class_mapping = {
            KVClassType.MANAGER: NixlKVManager,
            KVClassType.SENDER: NixlKVSender,
            KVClassType.RECEIVER: NixlKVReceiver,
            KVClassType.BOOTSTRAP_SERVER: NixlKVBootstrapServer,
        }
    elif transfer_backend == TransferBackend.FAKE:
        from sglang.srt.disaggregation.fake import (
            FakeKVManager,
            FakeKVReceiver,
            FakeKVSender,
        )

        # No bootstrap server: the fake backend never registers one.
        class_mapping = {
            KVClassType.MANAGER: FakeKVManager,
            KVClassType.SENDER: FakeKVSender,
            KVClassType.RECEIVER: FakeKVReceiver,
        }
    else:
        raise ValueError(f"Unsupported transfer backend: {transfer_backend}")

    return class_mapping.get(class_type)


def _get_cp_rank_page_bounds(
    total_pages: int, cp_rank: int, cp_size: int
) -> Tuple[int, int]:
    base = total_pages // cp_size
    rem = total_pages % cp_size
    local_start = cp_rank * base + min(cp_rank, rem)
    n_pages = base + (1 if cp_rank < rem else 0)
    return local_start, local_start + n_pages


def filter_kv_indices_for_shard_rank(
    *,
    kv_indices: np.ndarray | torch.Tensor,
    index_slice: slice,
    shard_rank: int,
    shard_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Logical page l lives on rank l % N as local page l // N; returns the owned
    local ids and their send positions, which replace the contiguous index_slice.

    Host tensor inputs must be ready before this synchronous filter runs.
    """
    # A one-element torch bool tensor is interpreted as an integer index by
    # NumPy. Keep the page ids and their positional mask in the same array type.
    kv_indices = np.asarray(kv_indices)
    owned = kv_indices % shard_size == shard_rank
    positions = np.arange(index_slice.start, index_slice.stop, dtype=np.int64)
    return kv_indices[owned] // shard_size, positions[owned]


def filter_kv_indices_for_cp_rank(
    kv_mgr: CommonKVManager,
    kv_indices: np.ndarray,
    index_slice: slice,
    total_pages: Optional[int] = None,
) -> Tuple[np.ndarray, slice]:
    """Filters kv_indices and index_slice for the current CP rank."""
    if total_pages is None:
        total_pages = len(kv_indices)
    cp_rank = kv_mgr.attn_cp_rank
    cp_size = kv_mgr.attn_cp_size

    if cp_size <= 1:
        return kv_indices, index_slice

    rank_start, rank_end = _get_cp_rank_page_bounds(total_pages, cp_rank, cp_size)
    chunk_start = index_slice.start if index_slice.start is not None else 0
    chunk_end = index_slice.stop if index_slice.stop is not None else total_pages
    first_pos = max(rank_start, chunk_start) - chunk_start
    last_pos = min(rank_end, chunk_end) - chunk_start

    if last_pos <= first_pos:
        new_kv_indices = kv_indices[:0]
        new_index_slice = slice(chunk_start, chunk_start)
    else:
        new_kv_indices = kv_indices[first_pos:last_pos]
        new_index_slice = slice(
            chunk_start + first_pos,
            chunk_start + last_pos,
        )
    return new_kv_indices, new_index_slice


#########################
# Misc
#########################


def is_mla_backend(target_kv_pool) -> bool:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.mem_cache.kv.memory.views import MLAKVView

    return isinstance(target_kv_pool, (MLAKVView, DeepSeekV4TokenToKVPool))


def should_send_replicated_state(
    *,
    src_attn_tp_size: int,
    dst_attn_tp_size: int,
    local_tp_rank_in_group: int,
) -> bool:
    """Elect writers for state replicated within an attention-TP group.

    Scatter (one source rank to several destination ranks) is a broadcast, so
    the source sends to every destination registration. Aggregation has several
    equivalent source copies targeting one destination; only the first source
    in each aggregation group writes it.
    """
    if src_attn_tp_size <= 0 or dst_attn_tp_size <= 0:
        raise ValueError(
            "Attention TP sizes must be positive for replicated-state transfer"
        )
    larger_tp_size = max(src_attn_tp_size, dst_attn_tp_size)
    smaller_tp_size = min(src_attn_tp_size, dst_attn_tp_size)
    if larger_tp_size % smaller_tp_size != 0:
        raise ValueError(
            "One attention TP size must divide the other for replicated-state "
            f"transfer: src={src_attn_tp_size}, dst={dst_attn_tp_size}"
        )
    if not 0 <= local_tp_rank_in_group < src_attn_tp_size:
        raise ValueError(
            "Source attention TP rank is out of range for replicated-state "
            f"transfer: rank={local_tp_rank_in_group}, size={src_attn_tp_size}"
        )
    if src_attn_tp_size <= dst_attn_tp_size:
        return True
    writers_per_decode = src_attn_tp_size // dst_attn_tp_size
    return local_tp_rank_in_group % writers_per_decode == 0


def draft_kv_ring_row_pairs(
    src_rows: Sequence[int], dst_rows: Sequence[int]
) -> Tuple[List[int], List[int]]:
    """The (prefill, decode) ring rows a DRAFT_RING transfer copies, from two
    position-matched ``transfer_rows``: a position goes only where both ranks
    own it (row 0 marks one a rank does not own under DCP)."""
    if len(src_rows) != len(dst_rows):
        raise ValueError(
            "DRAFT_RING transfer_rows length mismatch: "
            f"prefill={len(src_rows)}, decode={len(dst_rows)}"
        )
    pairs = [(a, b) for a, b in zip(src_rows, dst_rows) if a and b]
    return [a for a, _ in pairs], [b for _, b in pairs]


def compute_mamba_state_slice_blocks(
    src_dim: int,
    dst_dim: int,
    src_attn_tp_size: int,
    dst_attn_tp_size: int,
    dst_tp_rank_in_group: int,
    local_tp_rank_in_group: int,
    conv_shard_groups: Optional[List[int]] = None,
) -> List[Tuple[int, int, int]]:
    """Blocks to copy one mamba state item across differing attn-TP sizes.

    Returns ``(src_dim_start, dst_dim_start, num_dims)`` triples in units of the
    sliceable (3rd) dimension. Single-axis states (temporal_state, or when
    ``conv_shard_groups`` is None) return one contiguous block -- byte-identical to
    the legacy behavior.

    GDN conv_state is ``cat([query | key | value])`` where each sub-block (full
    dims == ``conv_shard_groups``, e.g. ``[key_dim, key_dim, value_dim]``) is
    head-sharded INDEPENDENTLY across attn-TP. In the SCATTER direction
    (1 prefill rank -> several decode ranks) a single contiguous slice straddles
    the q/k/v boundaries and delivers wrong channels. The AGGREGATION direction
    (several prefill ranks -> 1 decode rank) has the symmetric problem: a single
    contiguous write interleaves the sub-blocks by writer. Both directions emit one
    block per sub-block for conv_state; temporal_state and non-GDN states (when
    ``conv_shard_groups`` is None) keep the single contiguous slice.
    """
    use_subdims = (
        conv_shard_groups is not None
        and sum(conv_shard_groups) == src_dim * src_attn_tp_size
    )

    if src_attn_tp_size > dst_attn_tp_size:
        # Aggregation: several prefill ranks each write their shard into one decode slot.
        writers_per_decode = src_attn_tp_size // dst_attn_tp_size
        local_writer_idx = local_tp_rank_in_group % writers_per_decode
        if not use_subdims:
            return [(0, local_writer_idx * src_dim, src_dim)]
        # conv_state: a plain contiguous write would interleave the sub-blocks by
        # writer ([q0,k0,v0,q1,k1,v1,...]); place this writer's shard of each
        # independently head-sharded sub-block at its grouped offset so the decode
        # buffer is [q0,q1,...,k0,k1,...,v0,v1,...].
        blocks: List[Tuple[int, int, int]] = []
        src_off = 0
        dst_off = 0
        for full_sd in conv_shard_groups:
            src_sub = full_sd // src_attn_tp_size
            dst_sub = full_sd // dst_attn_tp_size
            blocks.append((src_off, dst_off + local_writer_idx * src_sub, src_sub))
            src_off += src_sub
            dst_off += dst_sub
        return blocks

    # Scatter: 1 prefill rank feeds several decode ranks.
    if not use_subdims:
        src_dim_start = (dst_tp_rank_in_group * dst_dim) % src_dim
        return [(src_dim_start, 0, dst_dim)]

    # conv_state: gather the decode rank's [q | k | v] shard from the three
    # independently head-sharded sub-blocks of the src tensor. dst is contiguous.
    blocks: List[Tuple[int, int, int]] = []
    src_off = 0
    dst_off = 0
    for full_sd in conv_shard_groups:
        src_sub = full_sd // src_attn_tp_size  # this prefill rank's shard of sub-block
        dst_sub = full_sd // dst_attn_tp_size  # this decode rank's shard of sub-block
        src_start = src_off + (dst_tp_rank_in_group * dst_sub) % src_sub
        blocks.append((src_start, dst_off, dst_sub))
        src_off += src_sub
        dst_off += dst_sub
    return blocks


def compute_mamba_state_slice_byte_blocks(
    *,
    src_item_len: int,
    dst_item_len: int,
    src_dim: int,
    dst_dim: int,
    outer_count: int,
    src_attn_tp_size: int,
    dst_attn_tp_size: int,
    dst_tp_rank_in_group: int,
    local_tp_rank_in_group: int,
    conv_shard_groups: Optional[List[int]] = None,
) -> List[Tuple[int, int, int]]:
    """Convert logical TP slices into physical byte blocks for one state slot.

    ``outer_count`` is one for the usual ``[slice_dim, ...]`` layout. Kimi
    conv state is ``[K - 1, slice_dim]``, so each logical channel slice expands
    into one byte block per convolution row. A zero src/dst dim marks an item
    replicated across attention TP and copies the whole item from an elected
    source rank.
    """
    if (src_dim == 0) != (dst_dim == 0):
        raise ValueError(
            "Mamba state replication metadata differs between prefill and decode"
        )
    if src_dim == 0:
        if src_item_len != dst_item_len:
            raise ValueError(
                "Replicated Mamba state item lengths differ between prefill and "
                f"decode: {src_item_len} != {dst_item_len}"
            )
        if not should_send_replicated_state(
            src_attn_tp_size=src_attn_tp_size,
            dst_attn_tp_size=dst_attn_tp_size,
            local_tp_rank_in_group=local_tp_rank_in_group,
        ):
            return []
        return [(0, 0, src_item_len)]

    src_bytes_per_dim = src_item_len // (src_dim * outer_count)
    dst_bytes_per_dim = dst_item_len // (dst_dim * outer_count)
    logical_blocks = compute_mamba_state_slice_blocks(
        src_dim=src_dim,
        dst_dim=dst_dim,
        src_attn_tp_size=src_attn_tp_size,
        dst_attn_tp_size=dst_attn_tp_size,
        dst_tp_rank_in_group=dst_tp_rank_in_group,
        local_tp_rank_in_group=local_tp_rank_in_group,
        conv_shard_groups=conv_shard_groups,
    )

    blocks = []
    for outer_idx in range(outer_count):
        src_row_offset = outer_idx * src_dim * src_bytes_per_dim
        dst_row_offset = outer_idx * dst_dim * dst_bytes_per_dim
        for src_dim_start, dst_dim_start, num_dims in logical_blocks:
            blocks.append(
                (
                    src_row_offset + src_dim_start * src_bytes_per_dim,
                    dst_row_offset + dst_dim_start * dst_bytes_per_dim,
                    num_dims * src_bytes_per_dim,
                )
            )
    return blocks


def first_kv_item_len(kv_item_lens: Sequence[int]) -> int:
    """The first non-elided (non-zero) item length, or 0 when there is none."""
    return next((item_len for item_len in kv_item_lens if item_len > 0), 0)


def allows_dst_elision(
    state_type: Optional[StateType],
    *,
    is_mla_backend: bool,
    is_hybrid_mla_backend: bool,
) -> bool:
    """Whether a 0-length decode entry is elided; None (main KV list): MLA pools only."""
    if state_type is None:
        return is_mla_backend or is_hybrid_mla_backend
    from sglang.srt.disaggregation.base.conn import StateType

    return state_type == StateType.DSA


def is_elided_entry(
    src_len: int,
    dst_lens: Optional[Sequence[int]],
    dst_index: int,
    *,
    allow_dst_elision: bool = True,
) -> bool:
    """True when either peer elided this entry: a 0-row DSA index-K buffer or a
    shared-KV consumer's 0-row latent buffer.

    Nothing moves for it, and the elided side never registered the buffer.
    allow_dst_elision=False restricts the skip to a zero-length source.
    """
    if src_len == 0:
        return True
    return (
        allow_dst_elision
        and dst_lens is not None
        and dst_index < len(dst_lens)
        and dst_lens[dst_index] == 0
    )


def build_transfer_entry_pairs(
    src_layer_ids: List[int],
    dst_layer_ids: List[int],
    n_src: int,
    n_dst: int,
    allow_positional_fallback: bool = False,
) -> List[Tuple[int, int]]:
    """Pair prefill-local transfer entries with decode entries by layer id."""
    if n_src == 0:
        return []
    if bool(src_layer_ids) != bool(dst_layer_ids):
        if not allow_positional_fallback:
            raise RuntimeError(
                "Layer metadata must be provided by both PD peers or neither"
            )
        src_layer_ids = []
        dst_layer_ids = []
    if src_layer_ids:
        if len(src_layer_ids) != n_src or len(dst_layer_ids) != n_dst:
            raise RuntimeError(
                "Layer metadata length must match transfer entries: "
                f"src metadata={len(src_layer_ids)} entries={n_src}, "
                f"dst metadata={len(dst_layer_ids)} entries={n_dst}"
            )
        # Layer ids can repeat across tensor groups (for example K/V or multiple
        # state tensors), so pair occurrences in order rather than by plain lookup.
        dst_pos = {}
        for j, lid in enumerate(dst_layer_ids):
            dst_pos.setdefault(lid, deque()).append(j)
        pairs = []
        for i, lid in enumerate(src_layer_ids):
            if not dst_pos.get(lid):
                raise RuntimeError(
                    f"Decode peer is missing a transfer entry for model layer {lid}"
                )
            pairs.append((i, dst_pos[lid].popleft()))
        return pairs
    if n_dst < n_src or (n_src != n_dst and not allow_positional_fallback):
        # Without layer ids a positional pairing would silently transfer the
        # wrong layers (e.g. PP prefill peered with a stale decode server).
        raise RuntimeError(
            "PP-heterogeneous transfer requires layer ids on "
            f"both peers; got src={n_src} dst={n_dst} entries"
        )
    return [(i, i) for i in range(n_src)]


def build_kv_layer_ids(
    *,
    token_to_kv_pool,
    draft_token_to_kv_pool,
    num_draft_entries: int,
    num_hidden_layers: int,
    storage: KVStorage | StaticKVStorage,
) -> List[int]:
    """Global layer id for every entry in ``kv_args.kv_data_ptrs``.

    Draft KV buffers are appended after the target's, so they need ids of their
    own: build_transfer_entry_pairs requires the id list to cover every entry,
    and a target-only list would be rejected. The draft numbers its layers from
    zero, which would collide with the target's, so its entries are remapped
    into a reserved band above the target's layer range. Both PD peers run this
    against the same draft config and so agree on the band.

    Returns [] for pools that cannot report ids, leaving the peers on positional
    pairing: only a pool wrapping one token KV view (its other layers hold
    state), or one whose main page rows pair by layer id, reports them.
    """
    # The owner region reports the ids its entries pair by. A unified pool's
    # owner region is one whole-envelope entry with none, yet a pool wrapping
    # one token KV view still pairs its draft's entries by id.
    layer_ids = list(storage.regions(storage.owner).layer_ids)
    if not layer_ids and token_to_kv_pool.layer_router.wrapped_view() is None:
        return []
    if draft_token_to_kv_pool is None:
        return layer_ids

    draft_ids = _draft_entry_layer_ids(
        pool=draft_token_to_kv_pool, num_entries=num_draft_entries
    )
    return layer_ids + remap_draft_layer_ids(draft_ids, num_hidden_layers)


def remap_draft_layer_ids(layer_ids: List[int], num_hidden_layers: int) -> List[int]:
    """A draft's layer ids moved into the band above the target's layers, where
    both PD peers expect them."""
    band_index = {layer_id: i for i, layer_id in enumerate(dict.fromkeys(layer_ids))}
    return [num_hidden_layers + band_index[layer_id] for layer_id in layer_ids]


def _draft_entry_layer_ids(*, pool, num_entries: int) -> List[int]:
    if pool.layer_router.wrapped_view() is not None:
        ids = pool.get_kv_layer_ids()
    else:
        # Pools register k0..k(L-1) then v0..v(L-1), so ids repeat once per
        # group; derive the group count rather than assuming MHA vs MLA.
        if pool.layer_num <= 0 or num_entries % pool.layer_num != 0:
            raise RuntimeError(
                "Draft KV buffers must register a whole number of per-layer "
                f"groups: entries={num_entries}, layers={pool.layer_num}"
            )
        ids = list(range(pool.layer_num)) * (num_entries // pool.layer_num)
    if len(ids) != num_entries:
        raise RuntimeError(
            "Draft KV layer ids must cover every registered entry: "
            f"ids={len(ids)}, entries={num_entries}"
        )
    return ids


def resolve_dcp_dst_entry_indices(
    src_layer_ids: List[int],
    dst_layer_ids: List[int],
    n_src: int,
    n_dst: int,
) -> List[int]:
    """Destination entry index for each local KV entry, for a DCP relayout.

    DCP re-splits the KV by context while PP re-splits it by layer, so the two
    index spaces only line up when neither peer is pipelined. Both backends
    need the same resolution, hence the shared helper.
    """
    if not src_layer_ids and not dst_layer_ids:
        # Legacy/non-PP layout. n_dst may exceed n_src when the decode side
        # runs speculative decoding and the prefill side does not.
        return list(range(n_src))
    # A one-sided mapping is rejected by build_transfer_entry_pairs itself.
    return [
        j
        for _, j in build_transfer_entry_pairs(
            src_layer_ids, dst_layer_ids, n_src, n_dst
        )
    ]


def build_staging_slot_metadata(
    *,
    kv_layer_ids: List[int],
    num_draft_entries: int,
    kv_pool,
    draft_kv_pool,
):
    """Buffers and per-slot layer ids for the staging gather.

    The gather writes every k_buffer and then every v_buffer, while kv_layer_ids
    follows kv_data_ptrs ([K target, V target, K draft, V draft]), so the two
    orders diverge as soon as a draft pool is registered.

    Returns (k_buffers, v_buffers, slot_layer_ids), or None for a pool that has
    no contiguous K/V tensors to stage.
    """
    from sglang.srt.mem_cache.kv.memory.views import MHAKVView

    # A hybrid pool keeps its contiguous K/V tensors on the inner full-attention
    # pool, and the draft pool is wrapped the same way.
    inner = kv_pool.layer_router.wrapped_view()
    if inner is not None:
        kv_pool = inner
    if draft_kv_pool is not None:
        inner = draft_kv_pool.layer_router.wrapped_view()
        if inner is not None:
            draft_kv_pool = inner
    if not isinstance(kv_pool, MHAKVView):
        return None

    ids = list(kv_layer_ids or [])
    num_target = len(ids) - num_draft_entries
    half = num_target // 2
    k_buffers, k_ids = list(kv_pool.k_buffer), ids[:half]
    v_buffers, v_ids = list(kv_pool.v_buffer), ids[half:num_target]

    draft_half = num_draft_entries // 2
    if draft_half:
        if not isinstance(draft_kv_pool, MHAKVView):
            # An empty id list puts the sender back on kv_data_ptrs order, which
            # is what staging did before draft KV existed.
            return k_buffers, v_buffers, []
        k_buffers += list(draft_kv_pool.k_buffer)
        v_buffers += list(draft_kv_pool.v_buffer)
        k_ids += ids[num_target : num_target + draft_half]
        v_ids += ids[num_target + draft_half :]
    return k_buffers, v_buffers, k_ids + v_ids


def append_state_component(
    kv_args: KVArgs,
    state_type: StateType,
    data_ptrs: List[int],
    data_lens: List[int],
    item_lens: List[int],
    dim_per_tensor: Optional[List[int]] = None,
    conv_shard_groups: Optional[List[Optional[List[int]]]] = None,
    slice_outer_counts: Optional[List[int]] = None,
    layer_ids: Optional[List[int]] = None,
    sub_pool: Optional[str] = None,
    wire_key: Optional[str] = None,
    page_scope: Optional[str] = None,
    page_sub_pool: Optional[str] = None,
) -> None:
    """Append one state component. Caller orders state_types consistently
    on prefill and decode sides."""
    kv_args.state_types.append(state_type)
    kv_args.state_sub_pools.append(sub_pool)
    kv_args.state_wire_keys.append(wire_key)
    kv_args.state_page_scopes.append(page_scope)
    kv_args.state_page_sub_pools.append(page_sub_pool)
    kv_args.state_data_ptrs.append(data_ptrs)
    kv_args.state_data_lens.append(data_lens)
    kv_args.state_item_lens.append(item_lens)
    kv_args.state_dim_per_tensor.append(dim_per_tensor or [])
    kv_args.state_conv_shard_groups.append(conv_shard_groups or [])
    kv_args.state_slice_outer_counts.append(slice_outer_counts or [])
    kv_args.state_layer_ids.append(layer_ids or [])


def get_dsa_tail_state_indices(pool, req_pool_idx: int, seq_len: int) -> List[int]:
    if getattr(pool, "use_dsa", False):
        pool = pool.full_kv_pool
    if not pool.kpool_use_compress:
        return []

    pool_size = int(pool.index_kpool)
    tail_size = pool_size + int(getattr(pool, "tail_extra_slots", 0))
    if pool_size <= 1 or tail_size < pool_size:
        raise ValueError(
            "DSA kpool-compress requires pool_size > 1 and "
            f"tail_size >= pool_size, got pool_size={pool_size}, "
            f"tail_size={tail_size}"
        )

    n_valid = int(seq_len) % pool_size
    if n_valid == 0:
        return []
    start_phys = (int(seq_len) - n_valid) % tail_size
    first_n = min(n_valid, tail_size - start_phys)
    second_n = n_valid - first_n
    return [
        int(req_pool_idx),
        start_phys,
        first_n,
        0,
        second_n,
        tail_size,
    ]


def slice_dsa_tail_dst_ptrs_for_pp(
    src_ptrs: List[int],
    dst_ptrs: List[int],
    start_layer: int,
    end_layer: Optional[int],
) -> List[int]:
    if len(src_ptrs) == len(dst_ptrs):
        return list(dst_ptrs)
    if len(src_ptrs) % 2 != 0 or len(dst_ptrs) % 2 != 0:
        raise ValueError(
            "DSA tail pointer lists must contain equal key/score halves, got "
            f"src={len(src_ptrs)}, dst={len(dst_ptrs)}"
        )

    src_layers = len(src_ptrs) // 2
    dst_layers = len(dst_ptrs) // 2
    expected_end = start_layer + src_layers
    if end_layer is not None and end_layer - start_layer == src_layers:
        expected_end = end_layer
    if start_layer < 0 or expected_end > dst_layers:
        raise ValueError(
            "DSA tail pointer count mismatch: "
            f"src={len(src_ptrs)}, dst={len(dst_ptrs)}, "
            f"prefill_layers=[{start_layer}, {expected_end})"
        )

    return list(dst_ptrs[start_layer:expected_end]) + list(
        dst_ptrs[dst_layers + start_layer : dst_layers + expected_end]
    )


def dsa_tail_segments(
    indices: Sequence[int], tail_size: int, side: str
) -> List[Tuple[int, int]]:
    """The live ``(slot offset, slot count)`` segments of a DSA tail payload
    (`get_dsa_tail_state_indices`), in token order."""
    segments = []
    for seg in (1, 2):
        off = int(indices[seg * 2 - 1])
        n = int(indices[seg * 2])
        if min(off, n) < 0:
            raise ValueError(
                f"DSA tail {side} offsets and lengths must be non-negative"
            )
        if off + n > tail_size:
            raise ValueError(
                f"DSA tail {side} segment {seg} exceeds ring size "
                f"{tail_size}: ({off}, {n})"
            )
        if n:
            segments.append((off, n))
    return segments


def dsa_tail_slot_rows(indices: Sequence[int]) -> Tuple[np.ndarray, int]:
    """The ring slots a DSA tail payload's transfer copies, in token order, as
    rows of ``row bytes // tail_size`` bytes: ``(slot rows, tail_size)``. An
    empty payload copies nothing."""
    if len(indices) == 0:
        return np.empty((0,), dtype=np.int64), 1
    if len(indices) != 6:
        raise ValueError(f"DSA tail slot indices must be 6-tuples, got {indices}")
    tail_size = int(indices[5])
    if tail_size <= 0:
        raise ValueError(f"DSA tail ring size must be positive, got {tail_size}")
    base = int(indices[0]) * tail_size
    slots = [
        base + off + i
        for off, n in dsa_tail_segments(indices, tail_size, "local")
        for i in range(n)
    ]
    return np.asarray(slots, dtype=np.int64), tail_size


def build_dsa_tail_transfer_blocks(
    src_ptrs: List[int],
    src_item_lens: List[int],
    dst_ptrs: List[int],
    src_indices: List[int],
    dst_indices: List[int],
    dst_item_lens: Optional[List[int]] = None,
) -> List[Tuple[int, int, int]]:
    """Remap live DSA tail tokens between rings with different speculative-slot counts."""
    if not src_indices and not dst_indices:
        return []
    if not src_indices or not dst_indices:
        raise ValueError(
            f"DSA tail slot index missing: src={src_indices}, dst={dst_indices}"
        )
    if len(src_indices) != 6 or len(dst_indices) != 6:
        raise ValueError(
            "DSA tail slot indices must be 6-tuples, "
            f"got src={src_indices}, dst={dst_indices}"
        )
    if dst_item_lens is None:
        dst_item_lens = src_item_lens
    if not (len(src_ptrs) == len(dst_ptrs) == len(src_item_lens) == len(dst_item_lens)):
        raise ValueError(
            "DSA tail pointer metadata mismatch: "
            f"src_ptrs={len(src_ptrs)}, dst_ptrs={len(dst_ptrs)}, "
            f"src_item_lens={len(src_item_lens)}, "
            f"dst_item_lens={len(dst_item_lens)}"
        )

    src_tail_size = int(src_indices[5])
    dst_tail_size = int(dst_indices[5])
    if src_tail_size <= 0 or dst_tail_size <= 0:
        raise ValueError(
            "DSA tail ring sizes must be positive: "
            f"src={src_tail_size}, dst={dst_tail_size}"
        )

    src_segments = dsa_tail_segments(src_indices, src_tail_size, "source")
    dst_segments = dsa_tail_segments(dst_indices, dst_tail_size, "destination")
    src_count = sum(n for _, n in src_segments)
    dst_count = sum(n for _, n in dst_segments)
    if src_count != dst_count:
        raise ValueError(
            f"DSA tail live-token count mismatch: src={src_count}, dst={dst_count}"
        )

    src_idx = int(src_indices[0])
    dst_idx = int(dst_indices[0])
    if src_idx < 0 or dst_idx < 0:
        raise ValueError("DSA tail request row indices must be non-negative")

    transfer_blocks = []
    for src_ptr, src_row_bytes, dst_ptr, dst_row_bytes in zip(
        src_ptrs, src_item_lens, dst_ptrs, dst_item_lens
    ):
        src_row_bytes = int(src_row_bytes)
        dst_row_bytes = int(dst_row_bytes)
        if src_row_bytes == 0 and dst_row_bytes == 0:
            continue
        if src_row_bytes <= 0 or src_row_bytes % src_tail_size != 0:
            raise ValueError(
                f"DSA source tail row size {src_row_bytes} is not divisible by "
                f"{src_tail_size}"
            )
        if dst_row_bytes <= 0 or dst_row_bytes % dst_tail_size != 0:
            raise ValueError(
                f"DSA destination tail row size {dst_row_bytes} is not "
                f"divisible by {dst_tail_size}"
            )
        src_slot_bytes = src_row_bytes // src_tail_size
        dst_slot_bytes = dst_row_bytes // dst_tail_size
        if src_slot_bytes != dst_slot_bytes:
            raise ValueError(
                "DSA tail slot-size mismatch: "
                f"src={src_slot_bytes}, dst={dst_slot_bytes}"
            )

        slot_bytes = src_slot_bytes
        src_row_base = int(src_ptr) + src_row_bytes * src_idx
        dst_row_base = int(dst_ptr) + dst_row_bytes * dst_idx
        src_seg_idx = dst_seg_idx = 0
        src_consumed = dst_consumed = 0
        while src_seg_idx < len(src_segments):
            src_off, src_n = src_segments[src_seg_idx]
            dst_off, dst_n = dst_segments[dst_seg_idx]
            n = min(src_n - src_consumed, dst_n - dst_consumed)
            transfer_blocks.append(
                (
                    src_row_base + (src_off + src_consumed) * slot_bytes,
                    dst_row_base + (dst_off + dst_consumed) * slot_bytes,
                    n * slot_bytes,
                )
            )
            src_consumed += n
            dst_consumed += n
            if src_consumed == src_n:
                src_seg_idx += 1
                src_consumed = 0
            if dst_consumed == dst_n:
                dst_seg_idx += 1
                dst_consumed = 0
    return transfer_blocks


def get_kv_transfer_buf_infos(storage: KVStorage | StaticKVStorage):
    """The KV entries a PD peer registers: the storage's owner region."""
    region = storage.regions(storage.owner)
    return list(region.ptrs), list(region.lens), list(region.item_lens)


def _wire_state_type(state_type) -> Enum:
    # Plans use wire strings, while static pools supply enum members.
    from sglang.srt.disaggregation.base.conn import StateType

    return state_type if isinstance(state_type, Enum) else StateType(state_type)


def _nixl_kv_packable(owner_view, draft_token_to_kv_pool) -> bool:
    """NIXL KV packing gathers [tokens, heads, head_dim] pages; validated only on
    SWA hybrids whose full and SWA pools are plain NHD MHA pools. Each pool is
    gathered with one page size for K and V, and both are sliced with the
    full-attention head count, so K/V head dims and the head counts must match."""
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    if draft_token_to_kv_pool is not None or not isinstance(owner_view, SWAKVPool):
        return False
    pools = (owner_view.full_kv_pool, owner_view.swa_kv_pool)
    return (
        all(
            type(pool) is MHATokenToKVPool
            and pool.kv_cache_layout == "nhd"
            and pool.head_dim == pool.v_head_dim
            for pool in pools
        )
        and pools[0].head_num == pools[1].head_num
    )


def setup_state_kv_args(
    kv_args: KVArgs,
    storage: KVStorage | StaticKVStorage,
    draft_token_to_kv_pool=None,
    total_kv_layers: Optional[int] = None,
    window_tails: Optional[Dict[str, int]] = None,
    draft_kv_ring: Optional[DFlashDraftKVRing] = None,
    empty_draft_kv_ring: bool = False,
    corrector_context: Optional[CorrectorContext] = None,
    empty_corrector_context: bool = False,
) -> None:
    """Register the storage's state entries in its wire order, and the flags
    peers read from its token KV layout. ``window_tails`` gives the tail each
    window sub-pool carries (`KVStorage.retained_window_lengths`); peers agree on it.
    A DFLASH corrector window's rows and floor, then a DFLASH draft KV ring's,
    go after the storage's entries: readers that zip against the storage's wire
    entries skip them, and the wire check and the checksum filter find them
    there."""
    from sglang.srt.disaggregation.base.conn import KV_CANARY_STATE_TYPES, StateType
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.mem_cache.kv.decl import FP8_DS_MLA
    from sglang.srt.mem_cache.kv.memory.views import MLAKVView
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
    from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage

    kv_args.state_types = []
    kv_args.dsa_index_k_token_bytes = None
    kv_args.state_sub_pools = []
    kv_args.state_wire_keys = []
    kv_args.state_page_scopes = []
    kv_args.state_page_sub_pools = []
    kv_args.state_data_ptrs = []
    kv_args.state_data_lens = []
    kv_args.state_item_lens = []
    kv_args.state_dim_per_tensor = []
    kv_args.state_slice_outer_counts = []
    kv_args.state_layer_ids = []
    kv_args.state_conv_shard_groups = []
    kv_args.swa_kv_cache_layout = None
    kv_args.draft_kv_ring_paged = False
    kv_args.draft_kv_ring_head_num = 0
    kv_args.draft_kv_ring_rows_per_req = None
    kv_args.draft_kv_ring_window_left = None
    kv_args.corrector_ring_window = None
    kv_args.spec_ring_draftless_pp_stage = bool(
        (empty_draft_kv_ring or empty_corrector_context)
        and draft_kv_ring is None
        and corrector_context is None
    )
    owner_view = storage.view(storage.owner)
    # V4's KVCache is organized by compression-ratio buckets rather than by layer.
    kv_args.mla_compression_ratios = (
        list(owner_view.compression_ratios)
        if isinstance(owner_view, DeepSeekV4TokenToKVPool)
        else None
    )
    kv_args.kv_packable = _nixl_kv_packable(owner_view, draft_token_to_kv_pool)
    for entry in storage.wire_entries():
        region = storage.regions(entry.sub_pool, part=entry.part)
        state_type = _wire_state_type(entry.state_type)
        append_state_component(
            kv_args,
            state_type,
            list(region.ptrs),
            list(region.lens),
            list(region.item_lens),
            list(region.dim_per_tensor),
            list(region.conv_shard_groups),
            list(region.slice_outer_counts),
            list(region.layer_ids),
            sub_pool=storage.entry_sub_pool(entry),
            wire_key=storage.entry_wire_key(entry),
            page_scope=storage.entry_page_scope(entry),
            page_sub_pool=storage.entry_page_sub_pool(entry),
        )
        if state_type == StateType.SWA:
            kv_args.swa_kv_cache_layout = region.kv_layout
    if isinstance(storage, StaticKVStorage):
        storage.reject_untransferred_kv_scales(
            draft_token_to_kv_pool=draft_token_to_kv_pool
        )
    if (
        StateType.DSA in kv_args.state_types
        and isinstance(owner_view, MLAKVView)
        and owner_view.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    ):
        encoding = FP8_DS_MLA if owner_view.dsa_kv_cache_store_fp8 else "raw_fp8"
        kv_args.dsa_kv_format = (
            f"{encoding}:{owner_view.kv_lora_rank}:{owner_view.qk_rope_head_dim}"
        )
    if (
        StateType.DSA in kv_args.state_types
        and isinstance(owner_view, DSATokenToKVPool)
        and owner_view.index_kpool == 1
    ):
        key_bytes = owner_view.index_key_bytes_per_token
        kv_args.dsa_index_k_token_bytes = (
            key_bytes,
            owner_view.index_bytes_per_token - key_bytes,
        )
    if corrector_context is not None:
        kv_args.corrector_ring_window = int(corrector_context.ring.rows_per_req)
        append_state_component(
            kv_args, StateType.CORRECTOR_RING, *corrector_context.buf_infos()
        )
        append_state_component(
            kv_args, StateType.REQUEST_ROW, *corrector_context.floor_buf_infos()
        )
    elif empty_corrector_context:
        append_state_component(kv_args, StateType.CORRECTOR_RING, [], [], [])
        append_state_component(kv_args, StateType.REQUEST_ROW, [], [], [])
    if draft_kv_ring is not None:
        kv_args.draft_kv_ring_paged = bool(draft_kv_ring.paged)
        kv_args.draft_kv_ring_rows_per_req = int(draft_kv_ring.rows_per_req)
        kv_args.draft_kv_ring_window_left = int(draft_kv_ring.window_left)
        if kv_args.draft_kv_ring_paged:
            # A paged ring holds an MHA draft's KV; its rows are this rank's heads.
            kv_args.draft_kv_ring_head_num = draft_kv_ring.pool.head_num
            kv_args.draft_kv_ring_whole_heads = getattr(
                draft_kv_ring, "whole_heads", False
            )
        append_state_component(
            kv_args, StateType.DRAFT_RING, *draft_kv_ring.ring_buf_infos()
        )
        append_state_component(
            kv_args, StateType.REQUEST_ROW, *draft_kv_ring.floor_buf_infos()
        )
    elif empty_draft_kv_ring:
        # A PP stage without the draft keeps empty slots and sends nothing for them.
        append_state_component(kv_args, StateType.DRAFT_RING, [], [], [])
        append_state_component(kv_args, StateType.REQUEST_ROW, [], [], [])
    kv_args.state_window_tails = [
        (window_tails or {}).get(sub_pool) if sub_pool is not None else None
        for sub_pool in kv_args.state_sub_pools
    ]
    # MLA token KV beside recurrent state.
    kv_args.is_hybrid_mla_backend = (
        is_mla_backend(owner_view) and StateType.MAMBA in kv_args.state_types
    )
    if not KV_CANARY_STATE_TYPES.isdisjoint(kv_args.state_types):
        # A K-only draft and a latent draft have the same wire key. Check
        # both views before treating their combined labels as replicated.
        views = [owner_view]
        if draft_token_to_kv_pool is not None:
            views.append(_token_kv_view(draft_token_to_kv_pool))
        kv_args.canary_rows_replicated = all(
            isinstance(view, MLAKVView) and view.storage_rank_replicated
            for view in views
        )
    kv_args.hidden_kv_layers = total_kv_layers
    if isinstance(owner_view, NPUMLATokenToKVPool):
        owner_view.configure_pd_dcp(kv_args)
        kv_args.draft_kv_layers = (
            _token_kv_view(draft_token_to_kv_pool).layer_num
            if draft_token_to_kv_pool is not None
            else 0
        )


def setup_page_row_kv_args(
    kv_args: KVArgs,
    *,
    token_to_kv_pool,
    transfer_backend: TransferBackend,
    draft_token_to_kv_pool=None,
    draft_window_pages: int = 0,
) -> None:
    """Flags peers read to admit a prefill with another attention TP size:
    only the Mooncake sender slices NVFP4 page rows by head, so the other
    backends keep sending whole rows. ``draft_window_pages`` bounds the draft
    KV tail a sliding-window-only draft reads (0 sends every draft page)."""
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool

    kv_args.main_kv_page_row = (
        isinstance(token_to_kv_pool, MiniMaxM3Nvfp4KVPool)
        and transfer_backend == TransferBackend.MOONCAKE
    )
    if kv_args.main_kv_page_row:
        kv_args.main_kv_head_dim = token_to_kv_pool.head_dim
    if isinstance(draft_token_to_kv_pool, MHATokenToKVPool):
        kv_args.draft_kv_head_num = draft_token_to_kv_pool.head_num
        kv_args.draft_window_pages = draft_window_pages


def _token_kv_view(token_to_kv_pool):
    """The pool's token KV view, as the target's owner view is read: the view
    a pool wrapping one beside recurrent state (a hybrid draft) holds its
    layers in, else the pool itself."""
    return token_to_kv_pool.layer_router.wrapped_view() or token_to_kv_pool


def get_dsv41_spec_layout(kv_args: KVArgs) -> Optional[dict]:
    """Describe the positional transfer layout without pool capacities or pointers."""
    ratios = getattr(kv_args, "mla_compression_ratios", None) or []
    if 2 not in ratios or str(get_spec().speculative_algorithm).upper() != "DSPARK":
        return None

    from sglang.srt.disaggregation.base.conn import StateType

    if kv_args.state_types.count(StateType.SWA) != 2:
        raise RuntimeError(
            "DeepSeek-V4.1 DSpark PD requires target and draft SWA state"
        )

    return {
        "num_draft_tokens": get_spec().speculative_num_draft_tokens,
        "compression_ratios": list(ratios),
        "kv_layer_ids": list(kv_args.kv_layer_ids),
        "kv_item_lens": list(kv_args.kv_item_lens),
        "state_types": [state_type.value for state_type in kv_args.state_types],
        "state_item_lens": [list(items) for items in kv_args.state_item_lens],
    }


def get_spec_kv_layout(kv_args: KVArgs) -> Optional[dict]:
    """{} without injected draft KV; None when this rank has no draft KV entries."""
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    spec = get_spec()
    algorithm = SpeculativeAlgorithm.from_string(spec.speculative_algorithm)
    if not algorithm.is_dflash_family():
        return {}
    if not kv_args.num_draft_entries:
        return None
    # No block size: prefill writes draft KV per token, unlike DSV4.1's SWA ring.
    return {
        "algorithm": algorithm.name,
        "num_draft_entries": kv_args.num_draft_entries,
    }


def get_spec_ring_layout(kv_args: KVArgs) -> Optional[Dict[str, Any]]:
    """Active DFLASH draft / corrector ring layout for PD handshake.

    Returns a non-empty layout dict for ranks owning an active ring, ``{}`` for
    a draft-hosting DFLASH rank with no active rings (so dense targets with no
    other state entries still detect one-sided ring mismatches), and ``None``
    for non-DFLASH servers or draftless PP stages.

    A paged (MHA) ring transfers its whole per-request block in ring order, so
    both sides must share ``rows_per_req``. An unpaged (MLA) ring transfers
    ``window_left + 1`` positions in position order, so ``rows_per_req`` may
    differ across DCP sizes while ``window_left`` must match.
    """
    layout: Dict[str, Any] = {}
    if bool(kv_args.draft_kv_ring_paged):
        rows_per_req = kv_args.draft_kv_ring_rows_per_req
        if rows_per_req is not None:
            layout["draft_ring"] = {"paged": True, "rows_per_req": int(rows_per_req)}
    else:
        window_left = kv_args.draft_kv_ring_window_left
        if window_left is not None:
            layout["draft_ring"] = {"paged": False, "window_left": int(window_left)}
    corrector_window = kv_args.corrector_ring_window
    if corrector_window is not None:
        layout["corrector_ring"] = {"window": int(corrector_window)}
    if layout:
        return layout
    if not kv_args.spec_ring_draftless_pp_stage and kv_args.num_draft_entries > 0:
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        if SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        ).is_dflash_family():
            return {}
    return None


def ring_wire_names(
    wire: Optional[List[List[Optional[str]]]],
    wires: Optional[List[Optional[List[List[Optional[str]]]]]] = None,
) -> set[str]:
    """Return ring state names (``draft_ring`` / ``corrector_ring``) present in wire(s)."""
    from sglang.srt.disaggregation.base.conn import StateType

    ring_names = {StateType.DRAFT_RING.value, StateType.CORRECTOR_RING.value}
    found: set[str] = set()
    sources = []
    if wire:
        sources.append(wire)
    if wires:
        sources.extend(stage for stage in wires if stage)
    for stage_wire in sources:
        for entry in stage_wire:
            if isinstance(entry, (list, tuple)) and entry and entry[0] in ring_names:
                found.add(entry[0])
    return found


def check_spec_ring_layout(
    prefill_layout: Optional[Dict[str, Any]],
    decode_layout: Optional[Dict[str, Any]],
    *,
    prefill_spec_kv_layout: Optional[dict] = None,
    decode_spec_kv_layout: Optional[dict] = None,
    prefill_ring_entries: Optional[set[str]] = None,
    decode_ring_entries: Optional[set[str]] = None,
) -> None:
    """Refuse PD peers whose active draft/corrector ring layouts disagree.

    Raises ``ValueError`` so callers in ``try_ensure_parallel_info`` can reject
    only the incompatible prefill address without terminating the decode server.
    """
    if prefill_layout is not None and not isinstance(prefill_layout, dict):
        raise ValueError(
            "Malformed prefill spec_ring_layout: expected dict or None, "
            f"got {type(prefill_layout).__name__}"
        )
    if decode_layout is not None and not isinstance(decode_layout, dict):
        raise ValueError(
            "Malformed decode spec_ring_layout: expected dict or None, "
            f"got {type(decode_layout).__name__}"
        )
    if bool(prefill_spec_kv_layout) and "draft_ring" in (decode_layout or {}):
        raise ValueError(
            "Speculative ring layout mismatch between prefill and decode: "
            f"prefill uses injected draft KV ({prefill_spec_kv_layout}) while "
            f"decode uses draft_ring ({decode_layout})."
        )
    if bool(decode_spec_kv_layout) and "draft_ring" in (prefill_layout or {}):
        raise ValueError(
            "Speculative ring layout mismatch between prefill and decode: "
            f"prefill uses draft_ring ({prefill_layout}) while "
            f"decode uses injected draft KV ({decode_spec_kv_layout})."
        )
    if (
        prefill_ring_entries is not None
        and decode_ring_entries is not None
        and prefill_ring_entries != decode_ring_entries
    ):
        raise ValueError(
            "Speculative ring layout mismatch between prefill and decode: "
            f"prefill state wire has rings {sorted(prefill_ring_entries)} "
            f"while decode has rings {sorted(decode_ring_entries)}."
        )
    if prefill_layout is None or decode_layout is None:
        return
    if prefill_layout == decode_layout:
        return
    mismatches = [
        (key, prefill_layout.get(key), decode_layout.get(key))
        for key in sorted(prefill_layout.keys() | decode_layout.keys())
        if prefill_layout.get(key) != decode_layout.get(key)
    ]
    raise ValueError(
        "Speculative ring layout mismatch between prefill and decode, as "
        f"(ring, prefill, decode): {mismatches}. Both servers must use the "
        "same ring mode (paged vs unpaged), with equal rows_per_req for paged "
        "rings (align --speculative-num-draft-tokens, --page-size, and draft "
        "sliding window) and equal window for unpaged/corrector rings."
    )


def get_pd_kv_layout(token_to_kv_pool) -> Optional[str]:
    """The KV byte layout both PD roles must share, for pools that have more than one."""
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    if isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool):
        return token_to_kv_pool.pd_kv_layout()
    return None


def prepare_abort(req: Req, error_message: str, status_code=None):
    from sglang.srt.managers.req_types import FINISH_ABORT

    # populate finish metadata and stream output
    req.finish_outside_step(FINISH_ABORT(error_message, status_code))

    if req.return_logprob:
        req.logprob.input_token_logprobs_val = []
        req.logprob.input_token_logprobs_idx = []
        req.logprob.input_top_logprobs_val = []
        req.logprob.input_top_logprobs_idx = []
        req.logprob.input_token_ids_logprobs_val = []
        req.logprob.input_token_ids_logprobs_idx = []


def is_unadmitted_reject(req: Req) -> bool:
    """A request rejected at intake, before it acquired anything.

    A preempted or resumed request can also carry a pending abort -- "Abort
    method 3" marks a *running* request and `filter_batch` does not drop it,
    since `finished()` is still False -- and its queue owns the release of
    whatever it still holds.

    `req.is_retracted` catches the two re-entries that declare nothing:
    priority preemption and the pause/retract-all path both requeue through a
    bare `_add_request_to_queue`. `RequestRetirer.retract` always calls
    `reset_for_retract`, which sets it, and its clear sites all run downstream
    of these doors. The resource markers stay as a second line of defence --
    on their own they miss a `seqlen <= 1` preemption, whose KV is already
    freed and whose `retraction_backup` was never taken.

    `DecodePreallocQueue.add` still gates on its own `is_retracted` /
    `is_rebootstrap` parameters as well, since they state the caller's intent
    rather than inferring it.
    """
    # Transport utilities are also imported by processes without a KV cache.
    from sglang.srt.mem_cache.common import holds_kv_resources

    return is_aborted(req) and not (
        req.is_retracted
        or holds_kv_resources(req)
        or req.metadata_buffer_index >= 0
        or req.kv.retraction_backup is not None
    )


def is_aborted(req: Req) -> bool:
    from sglang.srt.managers.req_types import FINISH_ABORT

    return isinstance(req.to_finish, FINISH_ABORT) or isinstance(
        req.finished_reason, FINISH_ABORT
    )
