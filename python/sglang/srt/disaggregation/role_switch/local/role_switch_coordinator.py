"""Single-instance policy over asynchronously published local snapshots.

Observation and lease RPCs are bounded and never perform rank rendezvous.
Destructive switching retains the existing one-shot collective preflight and
is never cancelled by an observation timeout.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import math
import time
import uuid
from dataclasses import dataclass, fields

from sglang.srt.disaggregation.role_switch.local.role_switch_capabilities import (
    ROLE_SWITCH_WIRE_VERSION,
)
from sglang.srt.disaggregation.role_switch.local.role_switch_policy import create_policy

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RoleSwitchControllerConfig:
    decode_cuda_graph_memory_gb: float
    # Retained for config compatibility, not used by capacity-driven prefill_first.
    target_carry_count: int = 4
    max_ready_wait_s: float = 1.0
    poll_interval_s: float = 0.05
    quiesce_timeout_s: float = 30.0
    observe_timeout_s: float = 10.0
    startup_timeout_s: float = 120.0
    control_timeout_s: float = 10.0
    snapshot_max_age_s: float = 10.0
    retry_initial_s: float = 0.5
    retry_max_s: float = 30.0
    min_role_dwell_s: float = 0.5
    decode_idle_grace_s: float = 1.0
    policy: str = "prefill_first"
    min_carry_batch: int = 1
    target_carry_tokens: int = 0  # Compatibility field; not an admission cap.
    switch_cooldown_s: float = 0.0
    pending_prefill_max_requests: int = 1024
    pending_prefill_timeout_s: float = 300.0

    def to_dict(self):
        from dataclasses import asdict

        return asdict(self)


def parse_controller_config(value):
    try:
        if isinstance(value, RoleSwitchControllerConfig):
            cfg = value
        else:
            raw = json.loads(value) if isinstance(value, str) else value
            if type(raw) is not dict:
                raise ValueError("controller config must be a JSON object")
            cfg = RoleSwitchControllerConfig(**raw)
        create_policy(cfg.policy)
        integers = {
            "target_carry_count",
            "min_carry_batch",
            "target_carry_tokens",
            "pending_prefill_max_requests",
        }
        for name in integers:
            number = getattr(cfg, name)
            minimum = 0 if name == "target_carry_tokens" else 1
            if type(number) is not int or number < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        nonnegative = {
            "decode_cuda_graph_memory_gb",
            "min_role_dwell_s",
            "decode_idle_grace_s",
            "switch_cooldown_s",
        }
        for field in fields(cfg):
            name = field.name
            if name in integers or name == "policy":
                continue
            number = getattr(cfg, name)
            if type(number) not in (int, float) or not math.isfinite(number):
                raise ValueError(f"{name} must be finite")
            if number < 0 or (name not in nonnegative and number == 0):
                raise ValueError(
                    f"{name} must be {'non-negative' if name in nonnegative else 'positive'}"
                )
        if cfg.retry_max_s < cfg.retry_initial_s:
            raise ValueError("retry_max_s must be >= retry_initial_s")
        return cfg
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def choose_target(status, cfg):
    """Compatibility wrapper; coordinator owns its selected policy instance."""
    return create_policy(cfg.policy).choose_target(status, cfg)


class PrepareRejected(RuntimeError):
    """Explicit safe prepare refusal; release still needs all-rank confirmation."""


class RoleSwitchCoordinator:
    def __init__(self, manager, config=None, *, initial_role="prefill", capabilities):
        self.manager, self.config = manager, config
        self.capabilities = capabilities
        self.expected_ranks = self.capabilities.snapshot_ranks
        self.policy = create_policy(config.policy if config else "manual")
        self.control_lock, self.dispatch_lock = asyncio.Lock(), asyncio.Lock()
        self.state = "manual" if self.policy.name == "manual" else "running"
        self.last_error = None
        self.switch_count = 0
        self.unhealthy = False
        self.role, self.epoch = initial_role, 0
        self.entered_at = time.monotonic()
        self.decode_idle_since = None
        self.snapshots = {}
        self.snapshot_event = asyncio.Event()
        self.control_waiters = {}
        self.failure_count, self.retry_at = 0, 0.0
        self.stall_logged = False  # Log dedup only.

    @property
    def settings(self):
        return self.config or RoleSwitchControllerConfig(0)

    def status(self):
        return {
            "enabled": self.config is not None,
            "state": self.state,
            "switch_count": self.switch_count,
            "last_error": self.last_error,
            "unhealthy": self.unhealthy,
            "epoch": self.epoch,
            "failure_count": self.failure_count,
            "retry_in_s": max(0, self.retry_at - time.monotonic()),
            "snapshot_ranks": sorted(self.snapshots),
            "policy": self.policy.describe(),
        }

    def handle_snapshot(self, reply):
        state = reply.state
        try:
            rank = state["rank"]
            if type(rank) is int and rank not in self.expected_ranks:
                return
            if state.get("wire_version") != ROLE_SWITCH_WIRE_VERSION:
                raise ValueError("role-switch wire version mismatch")
            for key in ("epoch", "sequence"):
                if type(state[key]) is not int or state[key] < 0:
                    raise ValueError(f"invalid snapshot {key}")
            if type(rank) is not int or state["role"] not in ("prefill", "decode"):
                raise ValueError("invalid snapshot rank or role")
            for key in ("published_at", "oldest_ready_age_s", "ready_carry_count"):
                if type(state[key]) not in (int, float) or not math.isfinite(
                    state[key]
                ):
                    raise ValueError(f"invalid snapshot {key}")
            for key in ("safe_to_switch", "prefill_capacity_blocked", "unhealthy"):
                if type(state[key]) is not bool:
                    raise ValueError(f"invalid snapshot {key}")
        except (KeyError, TypeError, ValueError) as exc:
            self.last_error = f"invalid local snapshot: {exc}"
            self.unhealthy = True
            self.snapshot_event.set()
            logger.error(self.last_error)
            return
        if rank not in self.expected_ranks:
            return
        old = self.snapshots.get(rank)
        if old is None or (state["epoch"], state["sequence"]) > (
            old["epoch"],
            old["sequence"],
        ):
            self.snapshots[rank] = state
            if not state["safe_to_switch"]:
                self.decode_idle_since = None
            self.snapshot_event.set()

    def handle_control_reply(self, reply):
        future = self.control_waiters.get(reply.control_id)
        if future is not None and not future.done():
            future.set_result(reply)
        # Correlation IDs discard late replies after timeout; they cannot
        # accidentally satisfy a subsequent release/prepare RPC.

    def cached_status(self):
        now = time.monotonic()
        ranks = [self.snapshots.get(rank) for rank in self.expected_ranks]
        if any(
            rank is None
            or rank["epoch"] != self.epoch
            or rank["role"] != self.role
            or now - rank["published_at"] > self.settings.snapshot_max_age_s
            for rank in ranks
        ):
            self.decode_idle_since = None
            return None
        safe = all(rank["safe_to_switch"] for rank in ranks)
        if self.role == "decode" and safe:
            if self.decode_idle_since is None:
                self.decode_idle_since = now
        else:
            self.decode_idle_since = None
        return {
            "role": self.role,
            **(
                {
                    "queues": {
                        name: max(rank["queues"].get(name, 0) for rank in ranks)
                        for name in (
                            "waiting",
                            "chunked",
                            "bootstrap",
                            "room_waiters",
                            "paused_decode",
                        )
                    }
                }
                if all("queues" in rank for rank in ranks)
                else {}
            ),
            "epoch": self.epoch,
            "ranks": ranks,
            "safe_to_switch": safe,
            "prefill_retry_ready": any(
                rank.get("prefill_retry_ready", True) for rank in ranks
            ),
            "ready_carry_count": min(rank["ready_carry_count"] for rank in ranks),
            "ready_carry_tokens": min(
                rank.get("ready_carry_tokens", 0) for rank in ranks
            ),
            "pending_prefill_count": min(
                rank.get("pending_prefill_count", 0) for rank in ranks
            ),
            "oldest_ready_age_s": min(rank["oldest_ready_age_s"] for rank in ranks),
            "prefill_capacity_blocked": any(
                rank["prefill_capacity_blocked"] for rank in ranks
            ),
            "unhealthy": any(rank["unhealthy"] for rank in ranks),
            "role_dwell_s": now - self.entered_at,
            "decode_idle_for_s": (
                now - self.decode_idle_since
                if self.decode_idle_since is not None
                else 0.0
            ),
        }

    async def observe(self, predicate=None, *, timeout=None):
        async def wait_for_snapshot():
            while True:
                self.snapshot_event.clear()
                if self.unhealthy:
                    raise RuntimeError(self.last_error or "local controller unhealthy")
                status = self.cached_status()
                if status is not None and (predicate is None or predicate(status)):
                    return status
                await self.snapshot_event.wait()

        return await asyncio.wait_for(
            wait_for_snapshot(),
            self.settings.observe_timeout_s if timeout is None else timeout,
        )

    async def control(self, operation, lease_id, expires_at):
        from sglang.srt.disaggregation.role_switch.local.io import LocalRoleControlReq

        control_id = uuid.uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self.control_waiters[control_id] = future

        async def send_and_wait():
            sent = self.manager._dispatch_to_scheduler(
                LocalRoleControlReq(
                    control_id=control_id,
                    operation=operation,
                    lease_id=lease_id,
                    expires_at=expires_at,
                )
            )
            if inspect.isawaitable(sent):
                await sent
            reply = await future
            if not reply.success:
                if operation == "prepare" and reply.safe_to_restore:
                    raise PrepareRejected(reply.message)
                raise RuntimeError(reply.message)

        try:
            await asyncio.wait_for(send_and_wait(), self.settings.control_timeout_s)
            return control_id
        finally:
            self.control_waiters.pop(control_id, None)

    def note_result(self, result):
        if result.success:
            self.failure_count, self.retry_at = 0, 0.0
            self.last_error = None
        else:
            self.last_error = result.message
            if result.safe_to_restore:
                self.failure_count += 1
                delay = min(
                    self.settings.retry_max_s,
                    self.settings.retry_initial_s
                    * 2 ** min(self.failure_count - 1, 20),
                )
                self.retry_at = time.monotonic() + delay
            else:
                self.unhealthy = True

    async def switch(self, invoke, obj, request):
        from sglang.srt.disaggregation.role_switch.local.io import LocalRoleSwitchOutput

        requested_at = time.perf_counter()
        async with self.control_lock:
            if self.unhealthy:
                return LocalRoleSwitchOutput(
                    message=self.last_error or "local controller unhealthy",
                    new_role=obj.new_role,
                )
            if obj.expected_old_role is not None and time.monotonic() < self.retry_at:
                return LocalRoleSwitchOutput(
                    message="automatic retry cooldown",
                    new_role=obj.new_role,
                    safe_to_restore=True,
                )
            async with self.dispatch_lock:
                cfg = self.settings
                lease = uuid.uuid4().hex
                prepared = False
                destructive_started = False
                started = time.perf_counter()
                prepared_at = drained_at = switched_at = None
                rejected = None
                try:
                    # Revalidate cached policy before changing admission.
                    status = await self.observe()
                    if status["unhealthy"]:
                        raise RuntimeError("scheduler reports unhealthy local state")
                    if obj.expected_old_role is not None and (
                        status["role"] != obj.expected_old_role
                        or self.policy.choose_target(status, cfg) != obj.new_role
                    ):
                        return LocalRoleSwitchOutput(
                            message="automatic decision is stale",
                            old_role=status["role"],
                            new_role=obj.new_role,
                            safe_to_restore=True,
                        )
                    self.state = "quiescing"
                    prepared = True  # A timeout may still have applied prepare.
                    expires = (
                        time.monotonic()
                        + cfg.quiesce_timeout_s
                        + 2 * cfg.control_timeout_s
                        + cfg.observe_timeout_s
                    )
                    await self.control("prepare", lease, expires)
                    prepared_at = time.perf_counter()
                    deadline = time.monotonic() + cfg.quiesce_timeout_s

                    def drained(state):
                        return state["unhealthy"] or (
                            state["safe_to_switch"]
                            and all(
                                rank["quiesce_lease"] == lease
                                for rank in state["ranks"]
                            )
                        )

                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            result = LocalRoleSwitchOutput(
                                message="local quiescence timed out",
                                old_role=status["role"],
                                new_role=obj.new_role,
                                safe_to_restore=True,
                            )
                            self.note_result(result)
                            return result
                        # The drain deadline also bounds an individual observation.
                        try:
                            status = await asyncio.wait_for(
                                self.observe(drained), remaining
                            )
                        except asyncio.TimeoutError:
                            # Fresh but unsafe snapshots are a busy drain, not
                            # lost workers. The outer deadline stays authoritative.
                            status = self.cached_status()
                            if status is None:
                                raise
                            continue
                        if status["unhealthy"]:
                            raise RuntimeError(
                                "scheduler reports unhealthy local state"
                            )
                        if drained(status):
                            break
                        if time.monotonic() >= deadline:
                            result = LocalRoleSwitchOutput(
                                message="local quiescence timed out",
                                old_role=status["role"],
                                new_role=obj.new_role,
                                safe_to_restore=True,
                            )
                            self.note_result(result)
                            return result
                        # observe(predicate) normally cannot return unsafe; this
                        # yield also keeps injected/test observers cooperative.
                        await asyncio.sleep(0)
                    self.state = "switching"
                    drained_at = time.perf_counter()
                    destructive_started = not obj.prepare_only
                    # Never cancel a destructive switch on an observation timer.
                    result = await invoke(self.manager, obj, request)
                    switched_at = time.perf_counter()
                    self.note_result(result)
                    if (
                        result.success
                        and not obj.prepare_only
                        and result.old_role != result.new_role
                    ):
                        self.switch_count += 1
                        self.role, self.epoch = obj.new_role, self.epoch + 1
                        self.entered_at, self.decode_idle_since = time.monotonic(), None
                        self.retry_at = self.entered_at + cfg.switch_cooldown_s
                    return result
                except PrepareRejected as exc:
                    if destructive_started:
                        self.unhealthy = True
                        self.last_error = str(exc)
                        raise
                    rejected = LocalRoleSwitchOutput(
                        message=str(exc),
                        old_role=status["role"],
                        new_role=obj.new_role,
                        safe_to_restore=True,
                    )
                    self.note_result(rejected)
                    return rejected
                except BaseException as exc:
                    self.last_error = str(exc) or type(exc).__name__
                    # Missing snapshots/lease acknowledgements are fail-closed.
                    self.unhealthy = True
                    raise
                finally:
                    if prepared and not (self.unhealthy and destructive_started):
                        try:
                            abort_id = await self.control("abort", lease, expires)
                            released = await self.observe(
                                lambda state: (
                                    state["unhealthy"]
                                    or all(
                                        rank["quiesce_lease"] != lease
                                        and rank["control_id"] == abort_id
                                        for rank in state["ranks"]
                                    )
                                )
                            )
                            if released["unhealthy"]:
                                raise RuntimeError(
                                    "scheduler reports unhealthy local state during release"
                                )
                        except BaseException as exc:
                            self.unhealthy = True
                            self.last_error = f"failed to release quiescence: {exc or type(exc).__name__}"
                            if rejected is not None:
                                rejected.safe_to_restore = False
                                rejected.message = self.last_error
                    self.state = (
                        "unhealthy"
                        if self.unhealthy
                        else (
                            "cooldown"
                            if time.monotonic() < self.retry_at
                            else "running"
                        )
                    )
                    if switched_at is not None:
                        logger.info(
                            "Local control timing: target=%s prepare_ms=%.3f drain_ms=%.3f switch_ms=%.3f release_ms=%.3f total_ms=%.3f lock_wait_ms=%.3f request_total_ms=%.3f",
                            obj.new_role,
                            (prepared_at - started) * 1000,
                            (drained_at - prepared_at) * 1000,
                            (switched_at - drained_at) * 1000,
                            (time.perf_counter() - switched_at) * 1000,
                            (time.perf_counter() - started) * 1000,
                            (started - requested_at) * 1000,
                            (time.perf_counter() - requested_at) * 1000,
                        )

    async def run(self):
        from sglang.srt.disaggregation.role_switch.local.io import LocalRoleSwitchReq

        if self.policy.name == "manual":
            return
        # Startup is bounded separately. No lease or ingress fence is acquired
        # while workers are constructing graphs/warming kernels. Once a fresh
        # all-rank frame arrives, runtime observation keeps its shorter bound.
        try:
            self.state = "starting"
            status = await self.observe(timeout=self.settings.startup_timeout_s)
            if status["unhealthy"]:
                raise RuntimeError("scheduler reports unhealthy local state")
            self.state = "running"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.unhealthy = True
            self.last_error = str(exc) or type(exc).__name__
            self.state = "unhealthy"
            logger.exception("Local controller startup stopped")
            return
        while not self.unhealthy:
            try:
                # Snapshot edges wake decisions immediately; the timer still
                # advances dwell/grace/ready-age and cooldown without new work.
                try:
                    await asyncio.wait_for(
                        self.snapshot_event.wait(), self.settings.poll_interval_s
                    )
                except asyncio.TimeoutError:
                    pass
                self.snapshot_event.clear()
                try:
                    async with self.control_lock:
                        status = await self.observe()
                        target = (
                            self.policy.choose_target(status, self.settings)
                            if time.monotonic() >= self.retry_at
                            else None
                        )
                except asyncio.TimeoutError:
                    # A stall (startup warmup, long collective, host hiccup) is
                    # not a failure: fail safe by keeping the current role and
                    # retrying on the next frame.
                    if not self.stall_logged:
                        logger.warning(
                            "Local role switch observation stalled (no snapshot "
                            "for %.1f s); keeping role=%s",
                            self.settings.observe_timeout_s,
                            self.role,
                        )
                        self.stall_logged = True
                    continue
                if self.stall_logged:
                    logger.info("Local role switch observation resumed")
                    self.stall_logged = False
                if status["unhealthy"]:
                    raise RuntimeError("scheduler reports unhealthy local state")
                if target:
                    logger.info(
                        "Local policy decision: target=%s snapshot_age_ms=%.3f "
                        "ready=%d ready_tokens=%d oldest_ready_age_s=%.3f "
                        "capacity_blocked=%s queues=%s",
                        target,
                        max(
                            time.monotonic() - rank["published_at"]
                            for rank in status["ranks"]
                        )
                        * 1000,
                        status["ready_carry_count"],
                        status.get("ready_carry_tokens", 0),
                        status["oldest_ready_age_s"],
                        status["prefill_capacity_blocked"],
                        status.get("queues"),
                    )
                    await self.manager.pd_role_switch(
                        LocalRoleSwitchReq(
                            new_role=target,
                            decode_cuda_graph_memory_gb=self.settings.decode_cuda_graph_memory_gb,
                            expected_old_role=status["role"],
                        )
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.unhealthy, self.last_error, self.state = (
                    True,
                    str(exc) or type(exc).__name__,
                    "unhealthy",
                )
                logger.exception("Local role switch controller stopped")
