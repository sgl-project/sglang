"""Hooks for collecting requests and forward timings from a real SGLang server."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any

from sglang_simulator.hook import BaseHook, install_class_hooks
from sglang_simulator.hook.class_hook_entry import is_class_hook_matched

logger = logging.getLogger(__name__)

FAKE_PREFILL_CACHE_ENV = "SGLANG_SIMULATOR_COLLECTION_FAKE_PREFILL_CACHE"
COLLECTION_OUTPUT_DIR_ENV = "SGLANG_SIMULATOR_COLLECTION_DIR"
COLLECTION_TIMING_ENV = "SGLANG_SIMULATOR_COLLECTION_TIMING"
SKIP_TOKEN_IDS_ENV = "SGLANG_SIMULATOR_COLLECTION_SKIP_TOKEN_IDS"


@dataclass
class RequestRecord:
    rid: str = ""
    created_time: float | None = None
    client_created_time: float | None = None
    server_created_time: float | None = None
    queue_start: float = 0.0
    queue_end: float = 0.0
    completed: bool = False
    output_length: int = 0
    input_length: int = 0
    before_adder_device_hit_len: int = 0
    final_device_hit_len: int = 0
    final_host_hit_len: int = 0
    final_disk_hit_len: int = 0
    last_event_time: float = 0.0
    gen_token_latencies: list[float] = field(default_factory=list)
    input_ids: list[int] = field(default_factory=list)
    output_ids: list[int] = field(default_factory=list)


@dataclass
class PendingForward:
    row: dict[str, Any]
    start: Any
    end: Any
    seq_lens: Any = None


@dataclass
class CollectionState:
    active: bool = False
    requests: dict[str, RequestRecord] = field(default_factory=dict)
    schedule_batches: list[dict[str, Any]] = field(default_factory=list)
    pending: deque[PendingForward] = field(default_factory=deque)
    anchor_event: Any = None
    anchor_time: float = 0.0
    skip_token_ids: bool = False

    def drain_ready(self) -> None:
        # Result processing already waits for the native copy_done. A newer
        # launch can still be in flight, so never wait for the queue tail.
        while self.pending and self.pending[0].end.query():
            step = self.pending[0]
            latency = step.start.elapsed_time(step.end) / 1000.0
            start = (
                self.anchor_time + self.anchor_event.elapsed_time(step.start) / 1000.0
            )
            if step.seq_lens is not None:
                for info, length in zip(
                    step.row["request_infos"], step.seq_lens.tolist(), strict=True
                ):
                    info["prefix_indices_len"] = max(length - 1, 0)
            step.row.update(
                start_timestamp=start,
                end_timestamp=start + latency,
                iter_latency=latency,
            )
            self.schedule_batches.append(step.row)
            self.pending.popleft()

    def start(self) -> None:
        if self.active:
            raise RuntimeError("baseline collection is already active")
        self.requests.clear()
        self.schedule_batches.clear()
        self.skip_token_ids = os.getenv(SKIP_TOKEN_IDS_ENV) == "1"
        self.active = True

    def get_request(self, rid: str) -> RequestRecord:
        record = self.requests.get(rid)
        if record is None:
            record = RequestRecord(rid=rid)
            self.requests[rid] = record
        return record

    def stop_and_export(self) -> list[Path]:
        if not self.active:
            raise RuntimeError("baseline collection is not active")
        self.drain_ready()
        if self.pending:
            raise RuntimeError(
                "forward events still pending, retry after requests drain"
            )
        output_dir = os.getenv(COLLECTION_OUTPUT_DIR_ENV)
        if not output_dir:
            raise RuntimeError(
                f"{COLLECTION_OUTPUT_DIR_ENV} is required for baseline collection"
            )

        root = Path(output_dir).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        prefix = _rank_prefix()
        exports = {
            "request": (_normalized_request(r) for r in self.requests.values()),
            "raw_request": (asdict(r) for r in self.requests.values()),
            "schedule_batch": iter(self.schedule_batches),
        }
        paths = []
        try:
            for kind, rows in exports.items():
                path = root / f"{prefix}.{kind}.jsonl"
                with path.open("x", encoding="utf-8") as output:
                    paths.append(path)
                    for row in rows:
                        output.write(json.dumps(row) + "\n")
        except (OSError, TypeError, ValueError):
            # Keep in-memory records for retry; never remove an existing file.
            for path in paths:
                try:
                    path.unlink()
                except OSError:
                    logger.warning(
                        "Failed to remove partial baseline file %s", path, exc_info=True
                    )
            raise

        self.active = False
        self.anchor_event = None
        self.requests.clear()
        self.schedule_batches.clear()
        return paths


def _rank_prefix() -> str:
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    prefix = f"TP{parallel.tp_rank}"
    if parallel.attn_dp_enabled and parallel.attn_tp_rank == parallel.attn_cp_rank == 0:
        prefix += f"-ADP{parallel.attn_dp_rank}"
    for size_name, rank_name, label in (
        ("dp_size", "dp_rank", "DP"),
        ("pp_size", "pp_rank", "PP"),
        ("moe_ep_size", "moe_ep_rank", "EP"),
    ):
        if getattr(parallel, size_name) > 1:
            prefix += f"-{label}{getattr(parallel, rank_name)}"
    return prefix


def _normalized_request(record: RequestRecord) -> dict[str, Any]:
    timestamp = record.created_time
    if timestamp is None:
        timestamp = record.queue_start
    return {
        "rid": record.rid,
        "timestamp": timestamp * 1000,
        "input_length": record.input_length,
        "output_length": record.output_length,
        "device_cache_hit_length": record.before_adder_device_hit_len,
        "host_cache_hit_length": record.final_host_hit_len - record.final_disk_hit_len,
        "disk_cache_hit_length": record.final_disk_hit_len,
    }


COLLECTION_STATE = CollectionState()


def _custom_params(sampling_params: Any) -> dict[str, Any]:
    if isinstance(sampling_params, dict):
        return sampling_params.get("custom_params") or {}
    return getattr(sampling_params, "custom_params", None) or {}


def _stamp_created_time(tokenized_obj: Any) -> None:
    from sglang.srt.observability.req_time_stats import convert_time_to_realtime

    time_stats = getattr(tokenized_obj, "time_stats", None)
    created_time = getattr(time_stats, "created_time", None)
    if not created_time:
        return
    sampling_params = tokenized_obj.sampling_params
    params = dict(_custom_params(sampling_params))
    # Convert SGLang's perf_counter arrival to Unix time before IPC.
    params["server_created_time"] = convert_time_to_realtime(created_time)
    if isinstance(sampling_params, dict):
        sampling_params["custom_params"] = params
    else:
        sampling_params.custom_params = params


def _iter_received_requests(recv_reqs: Iterable[Any]) -> Iterable[Any]:
    for recv_req in recv_reqs:
        if recv_req.__class__.__name__.startswith("BatchTokenized"):
            yield from recv_req
        else:
            yield recv_req


def _record_received_requests(recv_reqs: Iterable[Any]) -> None:
    if not COLLECTION_STATE.active:
        return
    from sglang.srt.managers.utils import is_health_check_generate_req

    recv_time = time.time()
    for req in _iter_received_requests(recv_reqs):
        # Control messages (abort, profile, RPC, etc.) must not become requests.
        if not hasattr(req, "sampling_params") or not getattr(req, "rid", None):
            continue
        if is_health_check_generate_req(req):
            continue
        record = COLLECTION_STATE.get_request(str(req.rid))
        record.queue_start = recv_time
        params = _custom_params(req.sampling_params)
        record.server_created_time = params.get("server_created_time")
        record.client_created_time = params.get("client_created_time")
        record.created_time = next(
            value
            for value in (
                record.client_created_time,
                record.server_created_time,
                recv_time,
            )
            if value is not None
        )
        record.last_event_time = record.server_created_time or recv_time
        input_ids = getattr(req, "input_ids", None) or []
        record.input_length = len(input_ids)
        if not COLLECTION_STATE.skip_token_ids:
            record.input_ids = list(input_ids)


def _batch_request_lengths(batch: Any) -> list[tuple[int, int]]:
    """Read prepared batch vectors; Req lengths may lag in decode/mixed batches."""
    if not batch.reqs:
        return []
    if batch.forward_mode.is_decode():
        lengths = [(1, max(length - 1, 0)) for length in batch.seq_lens_cpu.tolist()]
    else:
        lengths = list(zip(batch.extend_lens, batch.prefix_lens, strict=True))
    if len(lengths) != len(batch.reqs):
        raise ValueError("ScheduleBatch length vectors and reqs must have equal size")
    return lengths


def _batch_prefill_count(batch: Any, num_reqs: int) -> int:
    """Count prefill rows in ``batch`` using the same rule as ``C_ForwardBatchHook``."""
    if num_reqs <= 0:
        return 0
    if hasattr(batch, "num_prefill_rows"):
        return int(batch.num_prefill_rows())
    mode = batch.forward_mode
    if hasattr(mode, "is_mixed") and mode.is_mixed():
        mix_running = getattr(batch, "mix_running_indices_cpu", None)
        if mix_running is not None:
            return max(0, num_reqs - len(mix_running))
    if (
        hasattr(mode, "is_extend_without_speculative")
        and mode.is_extend_without_speculative()
        and getattr(batch, "decoding_reqs", None) is None
    ):
        return num_reqs
    return 0


def _step_row(batch: Any, parallel: Any, *, pending_lengths: bool = False) -> dict:
    requests = batch.reqs or ()
    lengths = (
        [(1, None)] * len(requests)
        if pending_lengths
        else _batch_request_lengths(batch)
    )
    infos = []
    for req, (extend, past) in zip(requests, lengths, strict=True):
        info = {
            "rid": str(req.rid),
            "extend_input_len": extend,
            "prefix_indices_len": past,
            "output_ids_len": len(req.output_ids),
        }
        # In overlap mode output_ids can lag behind the current verification.
        # Snapshot native positions before the worker mutates request state.
        if hasattr(req, "decode_batch_idx"):
            info["decode_batch_idx"] = req.decode_batch_idx
        if getattr(req, "retraction_count", 0):
            info["retraction_count"] = req.retraction_count
        infos.append(info)
    row = {
        "forward_mode": int(batch.forward_mode),
        "prefill_count": _batch_prefill_count(batch, len(requests)),
        "request_infos": infos,
    }
    if parallel.attn_dp_enabled:
        row.update(
            attn_dp_rank=parallel.attn_dp_rank,
            attn_dp_size=parallel.attn_dp_size,
        )
    if parallel.pp_size > 1:
        row.update(pp_rank=parallel.pp_rank, pp_size=parallel.pp_size)
    return row


def _timed_generation(forward: Any) -> Any:
    """Time the outer worker, including speculative verify and draft work."""
    import torch
    from sglang.srt.managers.utils import is_health_check_generate_req
    from sglang.srt.runtime_context import get_parallel

    @wraps(forward)
    def timed(batch: Any, *args: Any, **kwargs: Any) -> Any:
        state = COLLECTION_STATE
        if not state.active or any(
            is_health_check_generate_req(req) for req in (batch.reqs or ())
        ):
            return forward(batch, *args, **kwargs)

        # Here the scheduler has selected the forward stream and resolved
        # FutureMap. Before run_batch, speculative lengths can be stale.
        seq_lens = None
        if batch.reqs and batch.forward_mode.is_decode() and batch.seq_lens_cpu is None:
            seq_lens = torch.empty_like(batch.seq_lens, device="cpu", pin_memory=True)
            seq_lens.copy_(batch.seq_lens, non_blocking=True)
        parallel = get_parallel()
        row = _step_row(batch, parallel, pending_lengths=seq_lens is not None)
        if parallel.attn_dp_enabled:
            row["step_id"] = batch.forward_iter
        row["timing_source"] = "cuda_event_worker_forward"
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        if state.anchor_event is None:
            state.anchor_time = time.perf_counter()
            state.anchor_event = start
        start.record()
        result = forward(batch, *args, **kwargs)
        end.record()
        state.pending.append(PendingForward(row, start, end, seq_lens))
        return result

    return timed


def _synchronize_device() -> None:
    # Defer SGLang imports until the class hooks are installed.
    from sglang.srt.platforms import current_platform

    current_platform.synchronize()


def _profile_output(message: str, success: bool = True) -> Any:
    from sglang.srt.managers.io_struct import ProfileReqOutput

    return ProfileReqOutput(success=success, message=message)


def _handle_profile_request(recv_req: Any) -> Any:
    try:
        if recv_req.req_type.name == "START_PROFILE":
            COLLECTION_STATE.start()
            return _profile_output("Baseline collection started")
        paths = COLLECTION_STATE.stop_and_export()
        return _profile_output(
            "Baseline collection exported: " + ", ".join(path.name for path in paths)
        )
    except (RuntimeError, OSError, TypeError, ValueError) as exc:
        # Report API errors without terminating the scheduler.
        return _profile_output(str(exc), success=False)


class TokenizerManagerCollectionHook(BaseHook):
    HOOK_CLASS_NAME = "TokenizerManager"
    HOOK_MODULE_NAME = "sglang.srt.managers.tokenizer_manager"

    @classmethod
    def hook(cls, target: Any) -> None:
        original_one = target._send_one_request
        original_batch = target._send_batch_request

        @wraps(original_one)
        async def send_one(
            self: Any, tokenized_obj: Any, *args: Any, **kwargs: Any
        ) -> Any:
            _stamp_created_time(tokenized_obj)
            return await original_one(self, tokenized_obj, *args, **kwargs)

        @wraps(original_batch)
        async def send_batch(
            self: Any, tokenized_objs: list[Any], *args: Any, **kwargs: Any
        ) -> Any:
            for obj in tokenized_objs:
                _stamp_created_time(obj)
            return await original_batch(self, tokenized_objs, *args, **kwargs)

        target._send_one_request = send_one
        target._send_batch_request = send_batch


def _allow_fake_prefill_cache(req: Any, fake_host: str) -> None:
    # Only the handoff is fake on a dedicated P. The prompt KV itself was
    # computed locally. Embedding overrides invalidate token-only cache keys.
    if (
        req.bootstrap_host == fake_host
        and req.input_embeds is None
        and req.positional_embed_overrides is None
        and getattr(req, "multimodal_inputs", None) is None
        and not getattr(req, "is_rebootstrap", False)
    ):
        req.skip_radix_cache_insert = False


class SchedulerCollectionHook(BaseHook):
    HOOK_CLASS_NAME = "Scheduler"
    HOOK_MODULE_NAME = "sglang.srt.managers.scheduler"

    @classmethod
    def hook(cls, target: Any) -> None:
        from sglang.srt.managers.utils import is_health_check_generate_req
        from sglang.srt.runtime_context import get_parallel

        if os.getenv(FAKE_PREFILL_CACHE_ENV) == "1":
            from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

            original_create = target._create_generation_req

            @wraps(original_create)
            def create_request(
                self: Any, recv_req: Any, *args: Any, **kwargs: Any
            ) -> Any:
                req = original_create(self, recv_req, *args, **kwargs)
                # Scheduler attaches image inputs only after creating the Req.
                if (
                    req is not None
                    and getattr(recv_req, "mm_inputs", None) is None
                    and self.server_args.disaggregation_mode == "prefill"
                ):
                    _allow_fake_prefill_cache(req, FAKE_BOOTSTRAP_HOST)
                return req

            target._create_generation_req = create_request

        original_input = target.process_input_requests
        original_run = target.run_batch
        original_result = target.process_batch_result
        original_profiler = target.init_profiler
        use_events = os.getenv(COLLECTION_TIMING_ENV, "cuda-event") == "cuda-event"

        @wraps(original_input)
        def process_input(
            self: Any, recv_reqs: list[Any], *args: Any, **kwargs: Any
        ) -> Any:
            _record_received_requests(recv_reqs)
            return original_input(self, recv_reqs, *args, **kwargs)

        @wraps(original_run)
        def run_batch(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
            if not COLLECTION_STATE.active:
                return original_run(self, batch, *args, **kwargs)

            # Workers may mutate the batch, so snapshot before forward.
            requests = tuple(batch.reqs or ())
            scheduled_time = time.time()
            for req in requests:
                record = COLLECTION_STATE.requests.get(str(req.rid))
                if record is not None and record.queue_end == 0:
                    record.queue_end = scheduled_time
                    record.input_length = len(req.origin_input_ids)
                    if not COLLECTION_STATE.skip_token_ids:
                        record.input_ids = list(req.origin_input_ids)
                    # Preserve SGLang's first-chunk counts across later chunks/retractions.
                    device = int(req.cached_tokens_device)
                    host = int(req.cached_tokens_host)
                    storage = int(req.cached_tokens_storage)
                    record.before_adder_device_hit_len = device
                    record.final_device_hit_len = device + host + storage
                    record.final_host_hit_len = host + storage
                    record.final_disk_hit_len = storage

            if use_events:
                # Wrap the outer worker once, after scheduler initialization.
                # PREBUILT itself launches no kernels. Any inner idle forward
                # is recorded by the same worker just once.
                if not getattr(self, "_collection_worker_wrapped", False):
                    worker = self.model_worker
                    worker.forward_batch_generation = _timed_generation(
                        worker.forward_batch_generation
                    )
                    self._collection_worker_wrapped = True
                return original_run(self, batch, *args, **kwargs)

            # A mixed step's latency includes the probe: exclude the entire step.
            if any(is_health_check_generate_req(req) for req in requests):
                return original_run(self, batch, *args, **kwargs)

            parallel = get_parallel()
            row = _step_row(batch, parallel)
            row["timing_source"] = "synchronized_run_batch"

            _synchronize_device()
            start = time.perf_counter()
            result = original_run(self, batch, *args, **kwargs)
            _synchronize_device()
            end = time.perf_counter()

            if parallel.attn_dp_enabled:
                row["step_id"] = batch.forward_iter

            row.update(
                start_timestamp=start, end_timestamp=end, iter_latency=end - start
            )
            COLLECTION_STATE.schedule_batches.append(row)
            return result

        @wraps(original_result)
        def process_result(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
            if not COLLECTION_STATE.active:
                return original_result(self, batch, *args, **kwargs)
            requests = [(req, len(req.output_ids)) for req in (batch.reqs or ())]
            result = original_result(self, batch, *args, **kwargs)
            event_time = time.time()
            COLLECTION_STATE.drain_ready()
            for req, previous_length in requests:
                record = COLLECTION_STATE.requests.get(str(req.rid))
                if record is None:
                    continue
                record.output_length = len(req.output_ids)
                if record.output_length > previous_length:
                    record.gen_token_latencies.append(
                        max(event_time - record.last_event_time, 0.0)
                    )
                    record.last_event_time = event_time
                if req.finished():
                    if not COLLECTION_STATE.skip_token_ids:
                        record.output_ids = list(req.output_ids)
                    record.completed = True
            return result

        @wraps(original_profiler)
        def init_profiler(self: Any, *args: Any, **kwargs: Any) -> Any:
            result = original_profiler(self, *args, **kwargs)
            self.profiler_manager._profile = _handle_profile_request
            return result

        target.process_input_requests = process_input
        target.run_batch = run_batch
        target.process_batch_result = process_result
        target.init_profiler = init_profiler


_FRONTEND_HOOKS_INSTALLED = False
_SCHEDULER_HOOKS_INSTALLED = False


def install_frontend_collection_hooks() -> None:
    global _FRONTEND_HOOKS_INSTALLED
    if not _FRONTEND_HOOKS_INSTALLED:
        install_class_hooks(TokenizerManagerCollectionHook)
        _FRONTEND_HOOKS_INSTALLED = True


def install_scheduler_collection_hooks() -> None:
    global _SCHEDULER_HOOKS_INSTALLED
    if not _SCHEDULER_HOOKS_INSTALLED:
        install_class_hooks(SchedulerCollectionHook)
        _SCHEDULER_HOOKS_INSTALLED = True


def validate_collection_hook(hook: type[BaseHook]) -> None:
    if is_class_hook_matched(hook):
        return
    raise RuntimeError(
        "Required SGLang Simulator hook did not match an imported SGLang class: "
        f"{hook.__name__} ({hook.HOOK_MODULE_NAME}.{hook.HOOK_CLASS_NAME}). "
        "The collector must be adapted to this SGLang revision."
    )


def run_collection_scheduler_process(*args: Any, **kwargs: Any) -> Any:
    """Install collection hooks before importing and running Scheduler."""
    install_scheduler_collection_hooks()
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process

    # The attention-DP launcher can import Scheduler while unpickling the
    # worker entry point, before this process installs the class-build hook.
    if not is_class_hook_matched(SchedulerCollectionHook):
        SchedulerCollectionHook.hook(Scheduler)
    return run_scheduler_process(*args, **kwargs)
