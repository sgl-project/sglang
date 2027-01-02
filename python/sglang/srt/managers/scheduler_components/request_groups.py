"""Epoch fences own no requests. The scheduler supplies a snapshot at each operation."""

from collections.abc import Sequence
from typing import Any

import msgspec

# Conservative limits for a per-scheduler control table and its abort fan-out.
DEFAULT_MAX_GROUPS = 4096
DEFAULT_IDLE_TTL_S = 60.0
MIN_MAX_INFLIGHT = 1
MAX_MAX_INFLIGHT = 16
MAX_GROUP_ID_LEN = 128
# Keep epoch within signed int64 for MsgPack IPC and cross-language wire parity.
MAX_EPOCH = (1 << 63) - 1


class RequestGroupParams(msgspec.Struct, kw_only=True, frozen=True, array_like=True):
    id: str
    epoch: int

    def __post_init__(self):
        if (
            not isinstance(self.id, str)
            or not self.id.strip()
            or len(self.id) > MAX_GROUP_ID_LEN
        ):
            raise ValueError(
                f"Request group id must be a nonblank string of at most {MAX_GROUP_ID_LEN} characters"
            )
        if type(self.epoch) is not int or not 0 <= self.epoch <= MAX_EPOCH:
            raise ValueError(
                f"Request group epoch must be an integer between 0 and {MAX_EPOCH}"
            )


def parse_request_group(raw: Any) -> RequestGroupParams:
    if isinstance(raw, RequestGroupParams):
        return raw
    if not isinstance(raw, dict) or raw.keys() != {"id", "epoch"}:
        raise ValueError("request_group must contain exactly id and epoch")
    return RequestGroupParams(**raw)


class GroupMember(msgspec.Struct, kw_only=True, frozen=True):
    rid: str
    epoch: int
    ordinal: int


class RequestGroupRecord(msgspec.Struct, kw_only=True):
    group_id: str
    floor_epoch: int
    max_inflight: int
    last_active_tick: float
    next_ordinal: int = 0


class AdvanceEpochDecision(msgspec.Struct, kw_only=True, frozen=True):
    group_id: str
    floor_epoch: int
    max_inflight: int
    created: bool = False
    advanced: bool = False
    closed: bool = False
    victim_rids: tuple[str, ...] = ()
    abort_timestamp_ns: int
    error: str | None = None
    status_code: int | None = None


class AdmitGroupDecision(msgspec.Struct, kw_only=True, frozen=True):
    group_id: str
    tick: float
    admitted: bool
    ordinal: int = -1
    floor_epoch: int
    victim_rids: tuple[str, ...] = ()
    abort_timestamp_ns: int
    reject_err_type: str | None = None
    reject_message: str | None = None
    reject_status_code: int | None = None


def build_superseded_reason(
    *, floor_epoch: int, timestamp_ns: int, closed: bool = False
) -> dict:
    return {
        "type": "abort",
        "message": "Request group closed" if closed else "Request superseded",
        "status_code": None,
        "err_type": "group_closed" if closed else "superseded",
        "superseded_by_epoch": floor_epoch,
        "abort_timestamp_ns": timestamp_ns,
    }


def request_group_runtime_error(
    *,
    disagg_enabled: bool,
    language_only: bool,
    dllm_enabled: bool,
    spec_enabled: bool,
    elastic_ep_enabled: bool,
    tokenizer_worker_num: int,
    num_dp_ranks: int,
    routed_dp_rank: int | None,
    is_single_token_read: bool = False,
) -> str | None:
    if disagg_enabled or language_only:
        return "Request groups do not support disaggregation"
    if dllm_enabled or spec_enabled:
        return "Request groups require autoregressive generation without speculation"
    if elastic_ep_enabled:
        return "Request groups do not support elastic EP"
    if tokenizer_worker_num != 1:
        return "Request groups require a single tokenizer worker"
    if is_single_token_read:
        return "Nemotron Decision does not support request_group"
    if num_dp_ranks > 1:
        if routed_dp_rank is None:
            return "Request groups require routed_dp_rank with data parallelism"
        if type(routed_dp_rank) is not int or not 0 <= routed_dp_rank < num_dp_ranks:
            return f"routed_dp_rank must be between 0 and {num_dp_ranks - 1}"
    elif routed_dp_rank is not None and (
        type(routed_dp_rank) is not int or routed_dp_rank != 0
    ):
        return "routed_dp_rank must be 0 when data parallelism is disabled"
    return None


def _ordered_members(members: Sequence[GroupMember]) -> list[GroupMember]:
    return sorted(members, key=lambda member: member.ordinal)


class RequestGroupTable:
    def __init__(
        self,
        *,
        max_groups: int = DEFAULT_MAX_GROUPS,
        idle_ttl_s: float = DEFAULT_IDLE_TTL_S,
    ):
        self.max_groups = max_groups
        self.idle_ttl_s = idle_ttl_s
        self._groups: dict[str, RequestGroupRecord] = {}

    def _is_expired(
        self, rec: RequestGroupRecord, now_tick: float, active_group_ids: set[str]
    ) -> bool:
        return (
            rec.group_id not in active_group_ids
            and now_tick - rec.last_active_tick >= self.idle_ttl_s
        )

    def prune_idle(self, now_tick: float, active_group_ids: set[str]) -> int:
        expired = [
            group_id
            for group_id, rec in self._groups.items()
            if self._is_expired(rec, now_tick, active_group_ids)
        ]
        for group_id in expired:
            del self._groups[group_id]
        return len(expired)

    def advance_epoch(
        self,
        *,
        group_id: str,
        epoch: int,
        max_inflight: int,
        create: bool,
        close: bool,
        now_tick: float,
        timestamp_ns: int,
        active_group_ids: set[str],
        live_members: Sequence[GroupMember],
    ) -> AdvanceEpochDecision:
        self.prune_idle(now_tick, active_group_ids)

        def reject(status: int, message: str) -> AdvanceEpochDecision:
            return AdvanceEpochDecision(
                group_id=group_id,
                floor_epoch=0,
                max_inflight=max_inflight,
                abort_timestamp_ns=timestamp_ns,
                error=message,
                status_code=status,
            )

        try:
            RequestGroupParams(id=group_id, epoch=epoch)
        except ValueError as exc:
            return reject(400, str(exc))
        if (
            type(max_inflight) is not int
            or not MIN_MAX_INFLIGHT <= max_inflight <= MAX_MAX_INFLIGHT
        ):
            return reject(
                400,
                f"max_inflight must be an integer between {MIN_MAX_INFLIGHT} and {MAX_MAX_INFLIGHT}",
            )

        rec = self._groups.get(group_id)
        victims = ()
        advanced = False
        if create:
            if close:
                return reject(400, "Cannot create and close a request group together")
            if rec is not None:
                return reject(409, "Request group already exists")
            if len(self._groups) >= self.max_groups:
                return reject(503, "Request group capacity exhausted")
            rec = RequestGroupRecord(
                group_id=group_id,
                floor_epoch=epoch,
                max_inflight=max_inflight,
                last_active_tick=now_tick,
            )
            self._groups[group_id] = rec
        elif rec is None:
            return reject(404, "Unknown or expired request group")
        elif close:
            del self._groups[group_id]
            victims = tuple(m.rid for m in _ordered_members(live_members))
        else:
            rec.last_active_tick = now_tick
            if epoch > rec.floor_epoch:
                rec.floor_epoch = epoch
                advanced = True
                victims = tuple(
                    m.rid for m in _ordered_members(live_members) if m.epoch < epoch
                )
        return AdvanceEpochDecision(
            group_id=group_id,
            floor_epoch=rec.floor_epoch,
            max_inflight=rec.max_inflight,
            created=create,
            advanced=advanced,
            closed=close,
            victim_rids=victims,
            abort_timestamp_ns=timestamp_ns,
        )

    def plan_admission(
        self,
        *,
        group: RequestGroupParams,
        rid: str,
        now_tick: float,
        timestamp_ns: int,
        active_group_ids: set[str],
        live_members: Sequence[GroupMember],
    ) -> AdmitGroupDecision:
        """Check one arrival without consuming a lane or refreshing the group."""
        rec = self._groups.get(group.id)
        if rec is not None and self._is_expired(rec, now_tick, active_group_ids):
            rec = None

        def reject(status: int, err_type: str, message: str) -> AdmitGroupDecision:
            return AdmitGroupDecision(
                group_id=group.id,
                tick=now_tick,
                admitted=False,
                floor_epoch=rec.floor_epoch if rec else 0,
                abort_timestamp_ns=timestamp_ns,
                reject_err_type=err_type,
                reject_message=message,
                reject_status_code=status,
            )

        if rec is None:
            return reject(
                404, "unknown_request_group", "Unknown or expired request group"
            )
        if group.epoch < rec.floor_epoch:
            return reject(409, "stale_epoch", "Request epoch is below the group floor")
        if any(m.rid == rid for m in live_members):
            return reject(409, "duplicate_rid", "Duplicate live request id")

        ordered = _ordered_members(live_members)
        if group.epoch > rec.floor_epoch:
            victims = tuple(m.rid for m in ordered if m.epoch < group.epoch)
        else:
            peers = [m.rid for m in ordered if m.epoch == group.epoch]
            victims = tuple(peers[: max(0, len(peers) + 1 - rec.max_inflight)])
        return AdmitGroupDecision(
            group_id=group.id,
            tick=now_tick,
            admitted=True,
            ordinal=rec.next_ordinal,
            floor_epoch=group.epoch,
            victim_rids=victims,
            abort_timestamp_ns=timestamp_ns,
        )

    def commit_admission(self, decision: AdmitGroupDecision) -> None:
        """Commit a successful plan in the same scheduler turn that produced it."""
        rec = self._groups[decision.group_id]
        assert decision.admitted and decision.ordinal == rec.next_ordinal
        assert decision.floor_epoch >= rec.floor_epoch
        rec.floor_epoch = decision.floor_epoch
        rec.next_ordinal += 1
        rec.last_active_tick = decision.tick
