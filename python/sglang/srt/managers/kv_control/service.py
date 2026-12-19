# SPDX-License-Identifier: Apache-2.0
"""Typed, scheduler-owned control service; no model request is needed for RPCs."""

from __future__ import annotations

import asyncio
import hashlib
import math
import threading
import time
import uuid
from typing import Annotated

import msgspec
import torch
import torch.distributed as dist
from sglang.srt.managers.io_struct import KVControlReqInput, KVControlReqOutput
from sglang.srt.managers.kv_control.contracts import (
    CacheControlConfig,
    CacheWatermark,
    ControlContext,
    ControlError,
    Identifier,
    Limits,
    OperationRef,
    Value,
    validated,
)
from sglang.srt.managers.kv_control.controller import KVControl
from sglang.srt.managers.kv_control.key_namespace import (
    SALT_ENCODING,
    encode_cache_salt,
)
from sglang.srt.managers.kv_control.protection import ProtectionLeases
from sglang.srt.managers.kv_control.public import public_capabilities
from sglang.srt.managers.kv_control.registry import NativeBatch, snapshot_envelope
from sglang.srt.managers.kv_hints import KvHintsEnvelope
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_spec,
)


class CacheLimits(Value):
    pin_handoff_timeout_s: Annotated[int, msgspec.Meta(ge=0, le=300)] = 0
    max_concurrent_storage_hints: Annotated[int, msgspec.Meta(ge=1, le=64)] = 4
    max_prefetch_backlog_ratio: (
        Annotated[float, msgspec.Meta(ge=0.0, le=64.0)] | None
    ) = 1.0
    max_prefetch_lookahead_ratio: (
        Annotated[float, msgspec.Meta(gt=0.0, le=1.0)] | None
    ) = None
    prefetch_lookahead_requests: Annotated[int, msgspec.Meta(ge=0, le=16)] = 1


class ProtectionLimits(Value):
    max_claims: Annotated[int, msgspec.Meta(ge=1, le=4096)] = 1024
    max_records: Annotated[int, msgspec.Meta(ge=1, le=1 << 20)] = 8192


class ServiceConfig(Value):
    namespace: Identifier
    engine_id: Identifier | None = None
    limits: Limits = Limits()
    cache_limits: CacheLimits = CacheLimits()
    max_pinned_gpu_ratio: Annotated[float, msgspec.Meta(ge=0, le=1)] = 0.25
    protection_limits: ProtectionLimits = ProtectionLimits()

    def cache_config(self):
        return CacheControlConfig(namespace=self.namespace)


def parse_config(value):
    if value is None:
        return None
    config = validated(value, ServiceConfig)
    if not math.isfinite(config.max_pinned_gpu_ratio):
        raise ValueError("max_pinned_gpu_ratio must be finite")
    ratio = config.cache_limits.max_prefetch_backlog_ratio
    if ratio is not None and not math.isfinite(ratio):
        raise ValueError("max_prefetch_backlog_ratio must be finite")
    ratio = config.cache_limits.max_prefetch_lookahead_ratio
    if ratio is not None and not math.isfinite(ratio):
        raise ValueError("max_prefetch_lookahead_ratio must be finite")
    return config


def runtime_config():
    config = parse_config(get_memory().kv_control_config)
    if config is None:
        return None
    if get_exec().features.enable_memory_saver:
        raise ValueError("KV control does not support --enable-memory-saver")
    parallel = get_parallel()
    if (
        any(
            size != 1
            for size in (
                parallel.pp_size,
                parallel.attn_cp_size,
                parallel.attn_dcp_size,
                parallel.num_dp_ranks,
                parallel.nnodes,
            )
        )
        or parallel.attn_dp_enabled
    ):
        raise ValueError(
            "KV control requires one TP group on one node, without PP, CP or DP"
        )
    if get_spec().speculative_algorithm or get_disagg().disaggregation_mode != "null":
        raise ValueError(
            "KV control does not support speculative decoding or PD disaggregation"
        )
    memory = get_memory()
    if (
        memory.disable_radix_cache
        or memory.radix_cache_backend
        or memory.enable_lmcache
        or memory.enable_flexkv
    ):
        raise ValueError("KV control requires the enabled built-in unified radix cache")
    return config


PageSize = Annotated[int, msgspec.Meta(ge=1, le=256)]


class Capabilities(Value, tag="capabilities", tag_field="kind"):
    pass


class Submit(Value, tag="submit", tag_field="kind"):
    context: ControlContext
    envelope: KvHintsEnvelope


class _PreparedSubmit(Value):
    context: ControlContext
    batch: NativeBatch
    unhandled: tuple


class Query(Value, tag="query", tag_field="kind"):
    context: ControlContext
    message_id: Identifier
    include_claim_id: Identifier | None = None


class Lookup(Value, tag="lookup", tag_field="kind"):
    context: ControlContext
    message_id: Identifier
    limit: PageSize = 256


class Ack(Value, tag="ack", tag_field="kind"):
    context: ControlContext
    message_id: Identifier


class Cancel(Value, tag="cancel", tag_field="kind"):
    ref: OperationRef


class Capacity(Value, tag="capacity", tag_field="kind"):
    context: ControlContext


class Claim(Value, tag="claim", tag_field="kind"):
    context: ControlContext
    claim_id: Identifier


Command = Capabilities | Submit | Query | Lookup | Ack | Cancel | Capacity | Claim


class _UnsupportedExecutor:
    reason = "No KV control cache adapter attached"
    protected_tokens = 0
    prefetch_lookahead_requests = 0

    def __init__(self, namespace, epoch):
        self.namespace, self.epoch = namespace, epoch

    def capabilities(self):
        return {
            "namespace": self.namespace,
            "pin_protections": (),
            "engine_epoch": self.epoch,
            "directions": {},
            "reason": self.reason,
        }

    def _unsupported(self, *args, **kwargs):
        raise ControlError("unsupported", self.reason)

    start = poll = cancel = pin = _unsupported


class KVControlService:
    def __init__(
        self,
        cache,
        config: ServiceConfig,
        *,
        clock=time.monotonic,
        namespace_keys=False,
        tp_group=None,
        waiting_queue=(),
    ):
        if type(namespace_keys) is not bool:
            raise ValueError("namespace_keys must be a bool")
        self.namespace_keys = namespace_keys
        config = parse_config(config)
        if config is None:
            raise ValueError("An enabled KV service requires configuration")
        self._owner_thread = threading.get_ident()
        self.cache, self.config = cache, config
        self.waiting_queue = waiting_queue
        self.tp_group = tp_group
        self.tp_size = 1
        self.tp_time: float | None = None
        engine_id, epoch = config.engine_id or uuid.uuid4().hex, None
        self.key_namespace = config.namespace
        if tp_group is not None:
            self.tp_size = dist.get_world_size(tp_group)
            rank = dist.get_rank(tp_group)
            identity = (
                [engine_id, uuid.uuid4().hex, clock()] if rank == 0 else [None] * 3
            )
            dist.broadcast_object_list(identity, group=tp_group, group_src=0)
            engine_id, epoch, self.tp_time = identity
            clock = self._tp_clock
            # Rank suffixes alone cannot distinguish TP2's first shard from
            # TP4's first shard when both use the same model and Store.
            pool = cache.token_to_kv_pool_allocator.get_kvcache()
            self.key_namespace = (
                f"{config.namespace}:tp{self.tp_size}"
                f":p{cache.tree_core.page_size}:{pool.dtype}"
            )
        self._base_key_namespace = self.key_namespace
        if self.namespace_keys:
            self.cache_salt(None)  # Reject an unencodable namespace at startup.
        self.control = KVControl(
            engine_id,
            config.namespace,
            enabled=True,
            limits=config.limits,
            engine_epoch=epoch,
            clock=clock,
        )
        self.control.executor = self._bind_executor()
        capabilities = self.control.executor.capabilities()
        if capabilities["reason"] and not isinstance(
            self.control.executor, _UnsupportedExecutor
        ):
            raise ValueError(
                "KV control cache is unsupported: " + capabilities["reason"]
            )
        self.control.registry.cache_watermark = self.cache_watermark

    def _tp_clock(self):
        return self.tp_time

    def prepare_shards(self, prepare):
        """Collect every rank's preparation verdict before committing ownership."""
        if self.tp_group is None:
            return prepare()
        result, error = None, None
        try:
            result = prepare()
        except Exception as exc:
            error = (getattr(exc, "code", "shard_admission_failed"), str(exc)[:512])
        # Keep the hot path on a single fixed-size vote. Gather error
        # details only after all ranks agree that at least one failed.
        if self.all_shards_ready(error is None):
            return result
        for failed in self.shard_values(error):
            if failed is not None:
                raise ControlError(*failed)
        return result

    def shard_values(self, value):
        if self.tp_group is None:
            return [value]
        results = [None] * self.tp_size
        dist.all_gather_object(results, value, group=self.tp_group)
        return results

    def all_shards_ready(self, ready: bool) -> bool:
        if self.tp_group is None:
            return ready
        vote = torch.tensor(int(ready), dtype=torch.int32, device="cpu")
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.tp_group)
        return bool(vote.item())

    def cache_watermark(self):
        if isinstance(self.control.executor, _UnsupportedExecutor):
            return None
        recorder = self.cache.tree_core.kv_events
        return CacheWatermark(
            source_id="cache:"
            + hashlib.sha256(self.control.registry.engine_id.encode()).hexdigest(),
            source_epoch=recorder.state_epoch,
            generation=recorder.state_generation,
            version=recorder.state_version,
        )

    def _bind_executor(self):
        factory = getattr(self.cache, "create_kv_control_executor", None)
        epoch = self.control.registry.engine_epoch
        if factory is None:
            executor = _UnsupportedExecutor(self.config.namespace, epoch)
            unpin = executor._unsupported
        else:
            executor = factory(
                engine_id=self.control.registry.engine_id, engine_epoch=epoch
            )
            unpin = self.cache.session_refs.unpin
        limits = self.config.cache_limits
        executor.protection = self._protection = ProtectionLeases(
            clock=self.control._clock,
            unpin=unpin,
            max_claims=self.config.protection_limits.max_claims,
            max_records=self.config.protection_limits.max_records,
            retention_seconds=self.config.limits.retention_seconds,
            waiting_queue=self.waiting_queue,
            handoff_timeout=limits.pin_handoff_timeout_s,
            handoff=getattr(executor, "handoff_pin", None)
            if limits.pin_handoff_timeout_s
            else None,
        )
        if factory is None:
            return executor
        if self.namespace_keys:
            executor.cache_salt_transform = self.cache_salt
        executor.max_pinned_gpu_ratio = self.config.max_pinned_gpu_ratio
        executor.max_hints = limits.max_concurrent_storage_hints
        executor.waiting_queue = self.waiting_queue
        executor.max_prefetch_backlog_ratio = limits.max_prefetch_backlog_ratio
        executor.max_prefetch_lookahead_ratio = limits.max_prefetch_lookahead_ratio
        executor.prefetch_lookahead_requests = limits.prefetch_lookahead_requests
        executor.prepare_shards = self.prepare_shards
        executor.shard_values = self.shard_values
        executor.all_shards_ready = self.all_shards_ready
        return executor

    def cache_salt(self, original):
        return encode_cache_salt(self.key_namespace, original)

    def namespace_cache_salt(self, req):
        if not self.namespace_keys:
            return
        try:
            req.cache_salt = self.cache_salt(req.cache_salt)
        except ControlError as error:
            req.set_finish_with_abort(str(error), status_code=400)

    def capabilities(self):
        registry = self.control.registry
        executor = self.control.executor.capabilities()
        public = public_capabilities(executor)
        return {
            "enabled": True,
            "public_protocol": public,
            "cache_watermark": self.cache_watermark(),
            "engine_id": registry.engine_id,
            "engine_epoch": registry.engine_epoch,
            "namespace": registry.namespace,
            "executor": {**executor, "actions": tuple(public["actions"])},
            "topology": "tensor_parallel"
            if self.tp_group is not None
            else "single_owner",
            "tp_size": self.tp_size,
            "weight_updates": "reset_on_version_change",
            "cache_salt_namespace": self.key_namespace if self.namespace_keys else None,
            "cache_salt_encoding": SALT_ENCODING
            if self.namespace_keys
            else "owner_assertion",
        }

    @property
    def has_pending(self):
        return self.control.has_pending

    @property
    def has_background_work(self):
        return self._protection.next_deadline is not None or self.control.has_pending

    @property
    def next_deadline(self):
        return self._protection.next_deadline

    def progress(self):
        protection = self._protection
        control = self.control
        if protection.next_deadline is not None:
            protection.progress()
        if control.has_pending:
            control.progress()
        executor = control.executor
        if executor.prefetch_lookahead_requests and executor.waiting_queue:
            executor.maybe_prefetch_queue_head()

    def sleep_on_idle(self, sleeper):
        if self.control.has_pending:
            sleeper.maybe_sleep(timeout_ms=1)
            return
        deadline = self._protection.next_deadline
        if deadline is None:
            sleeper.maybe_sleep()
        else:
            timeout_ms = max(
                0, min(1000, math.ceil((deadline - time.monotonic()) * 1000))
            )
            sleeper.maybe_sleep(timeout_ms=timeout_ms)

    def reset_after_cache_flush(self):
        epoch = None
        if self.tp_group is not None:
            previous = self.control.registry.engine_epoch
            epoch = hashlib.sha256(f"reset:{previous}".encode()).hexdigest()[:32]
        self.control.reset(self.config.namespace, engine_epoch=epoch)
        self.control.executor = self._bind_executor()
        self.control.registry.cache_watermark = self.cache_watermark

    def on_weight_version_change(self, new_version: str | None) -> None:
        if new_version:
            key_namespace = f"{self._base_key_namespace}:wv={new_version}"
            if self.namespace_keys:
                encode_cache_salt(key_namespace, None)

        self.control.executor.protection.invalidate()
        self.control.cancel_pending()
        # Drain control I/O before rotating the epoch.
        while self.control.registry.capacity()["active"]:
            self.progress()
            if self.control.registry.capacity()["active"]:
                time.sleep(0.001)

        if new_version:
            self.key_namespace = key_namespace
        if not isinstance(self.control.executor, _UnsupportedExecutor):
            self.cache.tree_core.control_state.reset()
        self.reset_after_cache_flush()

    def _claim_view(self, caller_id, claim_id):
        claim = self.control.executor.protection.get(
            caller_id=caller_id, claim_id=claim_id
        )
        return {
            **msgspec.to_builtins(claim),
            "cache_watermark": self.cache_watermark(),
            "active": claim.state == "active",
            "ttl_remaining_ms": int(1000 * claim.remaining_ttl)
            if claim.remaining_ttl is not None
            else None,
        }

    def execute(self, command):
        if threading.get_ident() != getattr(
            self.cache, "_kv_control_owner_thread", self._owner_thread
        ):
            raise ControlError(
                "wrong_owner", "Control commands must run on the cache owner"
            )
        control, registry = self.control, self.control.registry
        control.executor.protection.progress()
        if isinstance(command, Capabilities):
            return self.capabilities()
        context = (
            command.ref.context if isinstance(command, Cancel) else command.context
        )
        registry.validate_context(context)
        if isinstance(command, Submit):
            command = _prepare_command(command, self.config.limits)
        if isinstance(command, _PreparedSubmit):
            # Independent control has no external consumer. Opaque actions
            # remain in the reply for their owner to handle.
            submission = control.submit_prepared(
                command.batch, context, command.unhandled
            )
            return {
                **msgspec.to_builtins(submission),
                "cache_watermark": self.cache_watermark(),
            }
        if isinstance(command, Query):
            submission = registry.query(context, command.message_id)
            reply = msgspec.to_builtins(submission)
            protection = control.executor.protection
            if command.include_claim_id is not None and protection is not None:
                try:
                    reply["claim"] = self._claim_view(
                        context.caller_id, command.include_claim_id
                    )
                except ControlError as error:
                    if error.code != "missing":
                        raise
                    reply["claim"] = None
            return {**reply, "cache_watermark": self.cache_watermark()}
        if isinstance(command, Lookup):
            return registry.lookup(context, command.message_id, limit=command.limit)
        if isinstance(command, Ack):
            return registry.acknowledge(context, command.message_id)
        if isinstance(command, Cancel):
            return control.cancel(command.ref)
        if isinstance(command, Claim):
            protection = control.executor.protection
            if protection is None:
                raise ControlError("unsupported", "PIN protection is unavailable")
            if context.binding_id is not None:
                raise ControlError(
                    "invalid_payload",
                    "Claim queries require an independent caller context",
                )
            return self._claim_view(context.caller_id, command.claim_id)
        return {
            "operations": registry.capacity(),
            "protection": {
                "active_claims": len(control.executor.protection.active),
                "queued_handoffs": len(control.executor.protection.waiters),
                "handoffs_total": control.executor.protection.handoffs,
                "handoff_timeouts_total": control.executor.protection.handoff_timeouts,
                "protected_tokens": control.executor.protected_tokens,
            }
            if control.executor.protection is not None
            else None,
        }


def _prepare_command(data, limits):
    if len(msgspec.json.encode(data)) > 1 << 20:
        raise ControlError("capacity", "Control request exceeds byte limit")
    command = validated(data, Command)
    if isinstance(command, Submit):
        batch, unhandled = snapshot_envelope(command.envelope, limits)
        return _PreparedSubmit(
            context=command.context, batch=batch, unhandled=unhandled
        )
    return command


def _failure(error):
    return {
        "success": False,
        "error": {
            "code": getattr(error, "code", "invalid_payload"),
            "reason": str(error)[:512],
        },
    }


def dispatch(service, data):
    """IPC already carries a frozen command. In-process dicts use the same parser."""
    try:
        command = (
            data
            if isinstance(data, (Command, _PreparedSubmit))
            else _prepare_command(data, service.config.limits if service else Limits())
        )
        if service is None:
            if isinstance(command, Capabilities):
                return {"success": True, "data": {"enabled": False, "actions": []}}
            raise ControlError("unsupported", "Native KV control is disabled")
        return {"success": True, "data": msgspec.to_builtins(service.execute(command))}
    except (ControlError, ValueError, TypeError, RecursionError) as error:
        return _failure(error)


def create_scheduler_service(cache, *, waiting_queue=()):
    if get_memory().kv_control_config is None:
        return None
    parallel = get_parallel()
    return KVControlService(
        cache,
        runtime_config(),
        namespace_keys=True,
        waiting_queue=waiting_queue,
        tp_group=parallel.tp_group.cpu_group if parallel.tp_size > 1 else None,
    )


def scheduler_control_handler(service, request):
    return KVControlReqOutput(
        request_id=request.request_id, result=dispatch(service, request.command)
    )


async def send_tokenizer_control(manager, command):
    manager.auto_create_handle_loop()
    parallel = get_parallel()
    if parallel.num_dp_ranks != 1 or parallel.pp_size != 1:
        return {
            "success": False,
            "error": {
                "code": "unsupported",
                "reason": "KV control requires one TP group",
            },
        }
    # Freeze token material before crossing the scheduler and TP boundaries.
    try:
        config = parse_config(get_memory().kv_control_config)
        command = _prepare_command(command, config.limits if config else Limits())
    except (ControlError, ValueError, TypeError, RecursionError) as error:
        return _failure(error)
    # Keep the communicator slot until its reply arrives even if the caller
    # disconnects, so the next request cannot consume the cancelled call's reply.
    response = await asyncio.shield(
        manager.kv_control_communicator(
            KVControlReqInput(request_id=uuid.uuid4().hex, command=command)
        )
    )
    return response[0].result
