"""Offline DeepSeek-V4.1 prefill benchmark. Run with SGLang's Engine environment.

This implements the prefill workload in ``randgun/sglang#47``:

  * every attention-DP rank seeds one cached prefix of
    ``input_len - suffix_len`` tokens;
  * the benchmark then submits ``K`` requests of ``prefix + unique suffix`` per
    rank with ``max_new_tokens=1``, so each request finishes at the end of its
    own prefill and the run contains no decode steps;
  * chunked prefill splits the ``K * suffix`` non-cached tokens into steps of
    ``--chunked-prefill-size / attn-dp-size`` tokens per rank using SGLang's
    native ``Scheduler`` event loop (including Overlap Schedule when enabled);
  * by default (``--stage-requests``), SGLang's native ``in_place`` scheduler
    pause stages all ``dp * K`` requests into each rank's ``waiting_queue`` and
    freezes Python's cyclic GC before resuming, eliminating ZMQ unpickle skew
    and mid-run Gen-2 GC stalls without modifying scheduler logic;
  * the scheduler observer records, per extend step, the step launch time, the
    completion time and the number of extend tokens;
  * when profiling is enabled (``--profile`` / ``PROFILE=1`` /
    ``--bench-profile-steps N``), throughput is measured strictly over the
    unperturbed steady chunks before the profiler starts, and then ``N``
    full-chunk overlap cycles are captured cleanly without disturbing SGLang's
    scheduler.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable
import inspect
import json
import os
from pathlib import Path
import random
import time
from typing import Any

# PR #47 sizes its prefill batch for 31 chunks (5 warmup + 26 steady chunks).
PREFILL_TOTAL_CHUNKS = 31
DEFAULT_PREFILL_WARMUP_STEPS = 5
MAX_PREFILL_REQUESTS = 512
DEFAULT_GC_THRESHOLD = [100000, 1000, 1000]


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on", "y")


def _worker_cpu_sets(
    raw_layout: str, device_ids: list[int], allowed: set[int]
) -> dict[int, list[int]]:
    groups = raw_layout.split(";")
    if len(groups) != len(device_ids):
        raise ValueError(
            f"P8_CPU_LAYOUT requires {len(device_ids)} CPU ranges, one per local NPU"
        )
    layout = {}
    assigned: set[int] = set()
    for device_id, group in zip(device_ids, groups):
        start, dash, end = group.partition("-")
        if not (dash and start.strip().isdecimal() and end.strip().isdecimal()):
            raise ValueError(
                f"Invalid P8_CPU_LAYOUT range {group!r}; expected start-end"
            )
        first, last = int(start), int(end)
        if last - first != 11:
            raise ValueError(f"P8_CPU_LAYOUT range {group!r} must contain 12 CPUs")
        cpus = set(range(first, last + 1))
        if cpus & assigned:
            raise ValueError(
                f"P8_CPU_LAYOUT range {group!r} overlaps another NPU's CPUs"
            )
        if not cpus <= allowed:
            raise ValueError(
                f"P8_CPU_LAYOUT for NPU {device_id} requests CPUs outside the "
                f"launcher's allowed mask: {sorted(cpus - allowed)}"
            )
        layout[device_id] = sorted(cpus)
        assigned.update(cpus)
    return layout


def _resolve_env_bool(*names: str, default: bool = False) -> bool:
    for name in names:
        raw = os.environ.get(name)
        if raw is not None and raw.strip():
            return raw.strip().lower() in ("1", "true", "yes", "on", "y")
    return default


def _normalize_activity_tokens(raw_items: list[str] | tuple[str, ...] | str | None) -> list[str]:
    if raw_items is None:
        return ["cpu", "npu"]
    items = [raw_items] if isinstance(raw_items, str) else list(raw_items)
    acts: list[str] = []
    for item in items:
        for part in str(item).split(","):
            tok = part.strip().lower()
            if not tok:
                continue
            if tok in ("gpu", "cuda", "npu"):
                tok = "npu"
            elif tok != "cpu":
                raise ValueError(
                    f"Unsupported --profile-activities value {part!r}; choose from CPU, GPU, NPU"
                )
            if tok not in acts:
                acts.append(tok)
    return acts or ["npu"]


def _filter_sig_kwargs(callable_obj: Any, cand: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return cand
    if any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    ):
        return cand
    return {k: v for k, v in cand.items() if k in sig.parameters}


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def add_profile_cli_args(parser: argparse.ArgumentParser) -> None:
    """Add NPU profiling CLI options for the prefill benchmark."""
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable NPU profiling (equivalent to PROFILE=1)",
    )
    parser.add_argument(
        "--profile-lite",
        "--profile_lite",
        dest="profile_lite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pure NPU hardware kernel timeline preset: activities=npu + level0 + with_stack=False (also reads PROFILE_LITE=1)",
    )
    parser.add_argument(
        "--profile-npu-only",
        "--profile_npu_only",
        dest="profile_npu_only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Collect NPU device stream only, omitting CPU/Python call-stack tracks (also reads PROFILE_NPU_ONLY=1)",
    )
    parser.add_argument(
        "--profile-with-stack",
        "--profile_with_stack",
        "--profile-stack",
        dest="profile_with_stack",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Capture Python/Module call stacks in trace_view.json (default: False; also reads PROFILE_WITH_STACK=0|1)",
    )
    parser.add_argument(
        "--profile-record-shapes",
        "--profile_record_shapes",
        dest="profile_record_shapes",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Record operator input tensor shapes (default: False; also reads PROFILE_RECORD_SHAPES=0|1)",
    )
    parser.add_argument(
        "--profile-activities",
        "--profile_activities",
        dest="profile_activities",
        nargs="+",
        default=None,
        help="Profiler activities aligned with sglang.benchmark (e.g. '--profile-activities GPU' or 'NPU' to omit all Host/PyTorch call stacks; '--profile-activities CPU GPU' for Host+Device)",
    )
    parser.add_argument(
        "--profiler-level",
        "--profiler_level",
        dest="profiler_level",
        default=None,
        help="CANN ProfilerLevel: level0, level1, level2, or level_none (also reads PROFILER_LEVEL)",
    )


def sync_profile_cli_to_env(args: argparse.Namespace) -> None:
    """Propagate optional CLI profiling overrides into environment for spawned workers."""
    if getattr(args, "profile_lite", None) is not None:
        os.environ["PROFILE_LITE"] = "1" if args.profile_lite else "0"
    if getattr(args, "profile_npu_only", None) is not None:
        os.environ["PROFILE_NPU_ONLY"] = "1" if args.profile_npu_only else "0"
    if getattr(args, "profile_with_stack", None) is not None:
        val = "1" if args.profile_with_stack else "0"
        os.environ["PROFILE_WITH_STACK"] = val
        os.environ["SGLANG_PROFILE_WITH_STACK"] = val
    else:
        resolved_stack = _resolve_env_bool(
            "SGLANG_PROFILE_WITH_STACK", "PROFILE_WITH_STACK", default=False
        )
        val = "1" if resolved_stack else "0"
        os.environ["PROFILE_WITH_STACK"] = val
        os.environ["SGLANG_PROFILE_WITH_STACK"] = val
    if getattr(args, "profile_record_shapes", None) is not None:
        val = "1" if args.profile_record_shapes else "0"
        os.environ["PROFILE_RECORD_SHAPES"] = val
        os.environ["SGLANG_PROFILE_RECORD_SHAPES"] = val
    else:
        resolved_shapes = _resolve_env_bool(
            "SGLANG_PROFILE_RECORD_SHAPES", "PROFILE_RECORD_SHAPES", default=False
        )
        val = "1" if resolved_shapes else "0"
        os.environ["PROFILE_RECORD_SHAPES"] = val
        os.environ["SGLANG_PROFILE_RECORD_SHAPES"] = val
    if getattr(args, "profile_activities", None):
        norm_acts = _normalize_activity_tokens(args.profile_activities)
        os.environ["PROFILE_ACTIVITIES"] = ",".join(norm_acts)
    if getattr(args, "profiler_level", None):
        os.environ["PROFILER_LEVEL"] = args.profiler_level


def build_npu_profiler(output_dir: Path, *, dp_rank: int | None = None):
    """Create a daemon-safe torch_npu profiler aligned with SGLang SchedulerProfilerManager."""
    import torch_npu

    p = torch_npu.profiler
    lite = _env_bool("PROFILE_LITE", False)
    npu_only = lite or _env_bool("PROFILE_NPU_ONLY", False)
    raw_acts = "npu" if npu_only else os.environ.get("PROFILE_ACTIVITIES", "cpu,npu")
    act_names = _normalize_activity_tokens(raw_acts)
    acts = []
    if "cpu" in act_names:
        acts.append(p.ProfilerActivity.CPU)
    if "npu" in act_names or not acts:
        acts.append(p.ProfilerActivity.NPU)

    has_cpu = p.ProfilerActivity.CPU in acts
    with_stack = (not lite) and has_cpu and _resolve_env_bool(
        "SGLANG_PROFILE_WITH_STACK", "PROFILE_WITH_STACK", default=False
    )
    record_shapes = (not lite) and has_cpu and _resolve_env_bool(
        "SGLANG_PROFILE_RECORD_SHAPES", "PROFILE_RECORD_SHAPES", default=False
    )
    profile_memory = _env_bool("PROFILE_MEMORY", False)

    raw_level = "level0" if lite else os.environ.get("PROFILER_LEVEL", "level1").strip().lower()
    level_map = {
        "0": "Level0",
        "level0": "Level0",
        "l0": "Level0",
        "1": "Level1",
        "level1": "Level1",
        "l1": "Level1",
        "2": "Level2",
        "level2": "Level2",
        "l2": "Level2",
        "none": "Level_none",
        "level_none": "Level_none",
    }
    level_attr = level_map.get(raw_level, "Level1")
    level_enum = getattr(p.ProfilerLevel, level_attr, p.ProfilerLevel.Level1)

    cand_exp: dict[str, Any] = {
        "profiler_level": level_enum,
        "msprof_tx": False,
        "l2_cache": False,
        "op_attr": False,
        "data_simplification": bool(lite),
        "record_op_args": False,
        "gc_detect_threshold": None,
    }
    if hasattr(p, "ExportType"):
        cand_exp["export_type"] = [p.ExportType.Text]
    if hasattr(p, "AiCMetrics"):
        if level_attr in ("Level0", "Level_none") and hasattr(p.AiCMetrics, "AiCoreNone"):
            cand_exp["aic_metrics"] = p.AiCMetrics.AiCoreNone
        elif hasattr(p.AiCMetrics, "PipeUtilization"):
            cand_exp["aic_metrics"] = p.AiCMetrics.PipeUtilization
    exp_kwargs = _filter_sig_kwargs(p._ExperimentalConfig, cand_exp)

    # Scheduler workers in Engine are daemon=True and cannot spawn msprof child
    # processes during stop(); defer analyse() to the non-daemon parent process.
    handler_kwargs = _filter_sig_kwargs(
        p.tensorboard_trace_handler, {"analyse_flag": False}
    )

    cand_prof: dict[str, Any] = {
        "activities": acts,
        "record_shapes": record_shapes,
        "with_stack": with_stack,
        "with_modules": with_stack,
        "profile_memory": profile_memory,
        "experimental_config": p._ExperimentalConfig(**exp_kwargs),
        "on_trace_ready": p.tensorboard_trace_handler(str(output_dir), **handler_kwargs),
    }
    prof_kwargs = _filter_sig_kwargs(p.profile, cand_prof)
    tag = f"DP{dp_rank}" if dp_rank is not None else "NPU"
    print(
        f"[Profile {tag}] start capture: activities={act_names}, "
        f"level={level_attr}, with_stack={with_stack}, record_shapes={record_shapes}",
        flush=True,
    )
    return p.profile(**prof_kwargs)


def finalize_npu_profiles(profile_root: Path) -> list[str]:
    """Run offline msprof/torch_npu analysis in the non-daemon main process."""
    if not profile_root.is_dir():
        return []
    try:
        from torch_npu.profiler.profiler import analyse
    except Exception:
        analyse = None

    with_stack = (not _env_bool("PROFILE_LITE", False)) and _resolve_env_bool(
        "SGLANG_PROFILE_WITH_STACK", "PROFILE_WITH_STACK", default=False
    )
    rank_dirs = sorted(d for d in profile_root.iterdir() if d.is_dir() and d.name.startswith("dp"))
    if len(rank_dirs) > 1 and analyse is not None:
        try:
            analyse(str(profile_root), max_process_number=min(8, len(rank_dirs)))
        except Exception:
            pass
    for rank_dir in rank_dirs:
        if not list(rank_dir.rglob("trace_view.json")) and analyse is not None:
            try:
                analyse(str(rank_dir), max_process_number=1)
            except TypeError:
                analyse(str(rank_dir))
            except Exception as exc:
                print(f"[Profile] WARNING: analyse({rank_dir}) failed: {exc}", flush=True)
        if not with_stack:
            _strip_residual_stack_events(rank_dir)
    return [str(p.resolve()) for p in sorted(profile_root.rglob("trace_view.json"))]


def _strip_residual_stack_events(trace_dir: Path) -> None:
    for json_path in trace_dir.rglob("trace_view.json"):
        try:
            has_stack = False
            with json_path.open("rb") as f:
                prev = b""
                while chunk := f.read(4 * 1024 * 1024):
                    buf = prev + chunk
                    if b'"python_function"' in buf or b'"Call stack"' in buf or b'"Call Stack"' in buf:
                        has_stack = True
                        break
                    prev = chunk[-64:]
            if not has_stack:
                continue
            data = json.loads(json_path.read_text(encoding="utf-8"))
            events = data if isinstance(data, list) else data.get("traceEvents")
            if not isinstance(events, list):
                continue
            filtered = []
            for ev in events:
                if isinstance(ev, dict):
                    if ev.get("cat") == "python_function":
                        continue
                    ev_args = ev.get("args")
                    if isinstance(ev_args, dict):
                        ev_args.pop("Call stack", None)
                        ev_args.pop("Call Stack", None)
                filtered.append(ev)
            out_obj = filtered if isinstance(data, list) else {**data, "traceEvents": filtered}
            json_path.write_text(json.dumps(out_obj, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            print(f"[Profile] WARNING: failed to strip stack from {json_path}: {exc}", flush=True)


def _parse_profile_ranks(raw: str, dp: int) -> set[int]:
    val = raw.strip().lower()
    if val == "all":
        return set(range(dp))
    return {int(x) for x in val.split(",") if x.strip()}


def install_staging_hooks(scheduler_cls: Any, folder: Path, bench_target: int) -> None:
    """Install passive readiness observers on Scheduler's native pause/GC hooks.

    Does not alter any scheduling decision, batch formation, KV allocation, or
    overlap execution; only writes one-shot marker files while paused so the
    driver knows when every DP rank has queued its requests and frozen GC.
    """
    from sglang.srt.runtime_context import get_parallel

    orig_pause_gen = scheduler_cls.pause_generation
    orig_paused_state = scheduler_cls._record_scheduler_state_for_paused_engine
    orig_freeze_gc = scheduler_cls.handle_freeze_gc

    pause_epoch = 0
    gc_epoch = 0
    seed_ready_written = False
    bench_ready_written = False

    def _is_dp_leader() -> bool:
        par = get_parallel()
        return par.pp_rank == 0 and par.attn_tp_rank == 0 and par.attn_cp_rank == 0

    def observe_pause_generation(self, recv_req):
        nonlocal pause_epoch
        res = orig_pause_gen(self, recv_req)
        pause_epoch += 1
        if _is_dp_leader():
            dp_rank = get_parallel().attn_dp_rank
            (folder / f"paused-{pause_epoch}-dp{dp_rank}.ready").touch()
        return res

    def observe_paused_state(self) -> None:
        nonlocal seed_ready_written, bench_ready_written
        orig_paused_state(self)
        if _is_dp_leader():
            dp_rank = get_parallel().attn_dp_rank
            if not seed_ready_written and any(
                getattr(r, "rid", "").startswith("seed-") for r in self.waiting_queue
            ):
                (folder / f"seed-staged-dp{dp_rank}.ready").touch()
                seed_ready_written = True
            if not bench_ready_written and len(self.waiting_queue) >= bench_target:
                bench_queued = sum(
                    1
                    for r in self.waiting_queue
                    if getattr(r, "rid", "").startswith("bench-")
                )
                if bench_queued >= bench_target:
                    (folder / f"bench-staged-dp{dp_rank}.ready").touch()
                    bench_ready_written = True
        # Yield CPU briefly while paused so TokenizerManager & DataParallelController
        # can pickle/dispatch requests across ranks without 8x Gloo spin contention.
        time.sleep(0.0005)

    def observe_freeze_gc(self, recv_req):
        nonlocal gc_epoch
        res = orig_freeze_gc(self, recv_req)
        gc_epoch += 1
        if _is_dp_leader():
            dp_rank = get_parallel().attn_dp_rank
            (folder / f"gc-frozen-{gc_epoch}-dp{dp_rank}.ready").touch()
        return res

    scheduler_cls.pause_generation = observe_pause_generation
    scheduler_cls._record_scheduler_state_for_paused_engine = observe_paused_state
    scheduler_cls.handle_freeze_gc = observe_freeze_gc


async def wait_for_rank_markers(
    folder: Path,
    name_fn: Callable[[int], str],
    dp: int,
    *,
    timeout_s: float,
    desc: str,
    tasks: list[asyncio.Task[Any]] | None = None,
) -> None:
    paths = [folder / name_fn(rank) for rank in range(dp)]
    deadline = time.monotonic() + timeout_s
    while missing := [p.name for p in paths if not p.is_file()]:
        if tasks:
            for t in tasks:
                if t.done() and not t.cancelled() and (exc := t.exception()) is not None:
                    raise exc
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out after {timeout_s:.0f}s waiting for {desc}: missing {missing}"
            )
        await asyncio.sleep(0.005)


async def pause_schedulers_in_place(
    engine: Any, folder: Path, dp: int, pause_epoch: int, *, timeout_s: float = 60.0
) -> None:
    """Pause only Scheduler inference loops in-place while keeping TokenizerManager dispatch open."""
    from sglang.srt.managers.io_struct import PauseGenerationReqInput

    await engine.tokenizer_manager._async_dispatch_to_scheduler(
        PauseGenerationReqInput(mode="in_place")
    )
    await wait_for_rank_markers(
        folder,
        lambda r: f"paused-{pause_epoch}-dp{r}.ready",
        dp,
        timeout_s=timeout_s,
        desc=f"scheduler pause #{pause_epoch}",
    )


async def resume_schedulers(engine: Any) -> None:
    from sglang.srt.managers.io_struct import ContinueGenerationReqInput

    await engine.tokenizer_manager._async_dispatch_to_scheduler(
        ContinueGenerationReqInput(torch_empty_cache=False)
    )


async def freeze_engine_gc(
    engine: Any, folder: Path, dp: int, gc_epoch: int = 1, *, timeout_s: float = 60.0
) -> None:
    await engine.tokenizer_manager.freeze_gc()
    await wait_for_rank_markers(
        folder,
        lambda r: f"gc-frozen-{gc_epoch}-dp{r}.ready",
        dp,
        timeout_s=timeout_s,
        desc="scheduler freeze_gc",
    )
    await asyncio.sleep(0.01)


def measured_scheduler(server_args, port_args, gpu_id, *args, **kwargs):
    """Install the passive observer inside benchmark worker processes only."""
    if raw_bisheng := os.environ.get("BENCH_BISHENG_ENV_JSON"):
        for k, v in json.loads(raw_bisheng).items():
            if v:
                os.environ[k] = v
            else:
                os.environ.pop(k, None)

    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils.numa_utils import benchmark_worker_cpu_set

    if (expected := benchmark_worker_cpu_set(gpu_id)) is not None:
        actual = os.sched_getaffinity(0)
        if actual != expected:
            raise RuntimeError(
                f"NPU {gpu_id} worker expected CPUs {sorted(expected)}, "
                f"got {sorted(actual)}"
            )
        print(
            f"steady-prefill: NPU {gpu_id} PID {os.getpid()} CPUs {sorted(actual)}",
            flush=True,
        )

    folder = Path(os.environ["DSV41_PREFILL_RUN_DIR"])
    target = int(os.environ["DSV41_PREFILL_REQUESTS"])
    target_chunk = int(os.environ["DSV41_PREFILL_CHUNK"])
    profile_steps = int(os.environ.get("DSV41_BENCH_PROFILE_STEPS", "0"))
    profile_skip = int(os.environ.get("DSV41_BENCH_PROFILE_SKIP", str(PREFILL_TOTAL_CHUNKS)))
    raw_ranks = os.environ.get("DSV41_BENCH_PROFILE_RANKS", "0")

    install_staging_hooks(Scheduler, folder, target)

    original = Scheduler._on_step_processed
    run_batch = Scheduler.run_batch
    samples: list[list[Any]] = []
    ttft_pairs: list[list[float]] = []
    req_first_ts: dict[str, float] = {}
    seen: set[str] = set()
    finished: set[str] = set()
    histogram: dict[int, int] = {}
    written = False

    launches = 0
    captured = 0
    profiler = None
    profiler_active = False
    profiler_done = False
    profile_start_iter: int | None = None

    def _is_dp_leader() -> bool:
        par = get_parallel()
        return par.pp_rank == 0 and par.attn_tp_rank == 0 and par.attn_cp_rank == 0

    def _stop_profiler_cleanly(dp_rank: int) -> None:
        nonlocal profiler, profiler_active, profiler_done
        if not profiler_active or profiler is None:
            return
        import torch_npu

        torch_npu.npu.synchronize()
        profiler.stop()
        profiler_active = False
        profiler_done = True
        if _is_dp_leader():
            (folder / f"profile-dp{dp_rank}.done").write_text(str(captured), encoding="utf-8")

    def profile_batch(self, batch, *b_args, **b_kwargs):
        nonlocal launches, captured, profiler, profiler_active, profile_start_iter
        dp_size = get_parallel().attn_dp_size
        dp_rank = get_parallel().attn_dp_rank
        target_ranks = _parse_profile_ranks(raw_ranks, dp_size)

        if profiler_done or dp_rank not in target_ranks or not _is_dp_leader():
            return run_batch(self, batch, *b_args, **b_kwargs)

        # Once `profile_steps` benchmark extends have completed (including
        # pop_and_process & launch_batch_sample_if_needed between run_batch calls),
        # stop the profiler at the boundary before the next batch launches.
        if profiler_active and captured >= profile_steps:
            _stop_profiler_cleanly(dp_rank)
            return run_batch(self, batch, *b_args, **b_kwargs)

        is_bench_extend = (
            batch.forward_mode.is_extend()
            and bool(batch.reqs)
            and all(req.rid.startswith("bench-") for req in batch.reqs)
        )
        if not is_bench_extend:
            # A non-benchmark batch closes the window: stop cleanly so the done
            # marker still exists, then run it un-profiled.
            if profiler_active:
                _stop_profiler_cleanly(dp_rank)
            return run_batch(self, batch, *b_args, **b_kwargs)

        # Any benchmark extend qualifies. The engine may split one request's
        # suffix into several extends (KV budget / chunk scheduling), and the
        # old full-chunk requirement then never fired; the trace records the
        # real per-batch size instead.
        tokens = int(batch.extend_num_tokens or 0)
        # Encoder SWA bounded replay folds the hit's last SWA window (<= 128
        # rows) into the same chunk, so the extend alone is chunk - replay:
        # 4096 requested arrives as 128 replay + 3968 extend.
        try:
            from sglang.srt.model_executor.encoder_swa_replay import (
                folded_replay_rows,
            )

            replay_tokens = int(folded_replay_rows(batch))
        except Exception:
            replay_tokens = 0
        launches += 1
        if launches <= profile_skip:
            return run_batch(self, batch, *b_args, **b_kwargs)

        import torch_npu

        if not profiler_active:
            output = folder / "profile" / f"dp{dp_rank}"
            output.mkdir(parents=True, exist_ok=True)
            # Next forward_iter will be self.forward_ct + 1 inside run_batch
            profile_start_iter = int(getattr(self, "forward_ct", 0)) + 1
            torch_npu.npu.synchronize()
            profiler = build_npu_profiler(output, dp_rank=dp_rank)
            profiler.start()
            profiler_active = True
            if tokens + replay_tokens < target_chunk - 128:
                print(
                    f"steady-prefill: profiling a {tokens}-token extend "
                    f"(+{replay_tokens} replay rows, target chunk {target_chunk}); "
                    "the trace reflects the split",
                    flush=True,
                )

        res = run_batch(self, batch, *b_args, **b_kwargs)
        captured += 1
        return res

    def observe(self, batch, result):
        nonlocal written
        original(self, batch, result)
        if written or not batch.forward_mode.is_extend() or not batch.reqs:
            return
        if not all(req.rid.startswith("bench-") for req in batch.reqs):
            return
        tokens = int(batch.extend_num_tokens or 0)
        if tokens <= 0:
            return
        now = time.monotonic()
        launch_ts = getattr(batch, "launch_ts", None)
        f_iter = int(batch.forward_iter)
        seen.update(req.rid for req in batch.reqs)
        for req in batch.reqs:
            t0 = req_first_ts.setdefault(req.rid, launch_ts if launch_ts is not None else now)
            if req.finished():
                finished.add(req.rid)
                ttft_pairs.append([f_iter, (now - t0) * 1000.0])
                req_first_ts.pop(req.rid, None)

        samples.append([f_iter, launch_ts, now, tokens])
        histogram[tokens] = histogram.get(tokens, 0) + 1

        if len(seen) >= target and len(finished) >= target:
            rank = get_parallel().attn_dp_rank
            if profiler_active:
                # The workload ended before the next batch boundary: close the
                # window so the done marker exists (captured steps are recorded).
                _stop_profiler_cleanly(rank)
            if _is_dp_leader():
                path = folder / f"rank-{rank}.json"
                pending = path.with_suffix(".partial")
                pending.write_text(
                    json.dumps(
                        {
                            "samples": samples,
                            "histogram": histogram,
                            "ttft_pairs": ttft_pairs,
                            "profile_start_iter": profile_start_iter,
                        }
                    ),
                    encoding="utf-8",
                )
                pending.replace(path)
            written = True

    Scheduler._on_step_processed = observe
    if profile_steps > 0:
        Scheduler.run_batch = profile_batch
    run_scheduler_process(server_args, port_args, gpu_id, *args, **kwargs)


def summarize(
    traces: list[list[list[Any]]],
    ttft_pairs: list[list[float]],
    devices_per_rank: int,
    *,
    target_chunk: int = 0,
    warmup_steps: int = DEFAULT_PREFILL_WARMUP_STEPS,
    measure_steps: int | None = None,
    cutoff_iter: int | None = None,
) -> dict[str, Any]:
    filtered_traces: list[list[list[Any]]] = []
    for index, raw_trace in enumerate(traces):
        trace = (
            [row for row in raw_trace if int(row[0]) < cutoff_iter]
            if cutoff_iter is not None
            else list(raw_trace)
        )
        # Drop any trailing partial drain chunk when full steady chunks precede it.
        if target_chunk > 0 and any(
            int(row[3]) >= target_chunk - 128 for row in trace
        ):
            # An engine that splits a suffix into sub-chunk extends has no full
            # chunk at all; trimming those rows would leave nothing to measure.
            while len(trace) > 2 and int(trace[-1][3]) < target_chunk - 128:
                trace.pop()
        if not trace:
            raise ValueError(f"No prefill steps observed on DP rank {index}")
        filtered_traces.append(trace)

    min_len = min(len(t) for t in filtered_traces)
    if min_len < 2:
        raise ValueError(
            f"Need at least 2 prefill steps per DP rank for steady timing, got {[len(t) for t in filtered_traces]}"
        )
    eff_warmup = min(max(0, warmup_steps), min_len - 2)

    steps, tokens, spans = [], [], []
    step_ms_rank0: list[float] = []
    for index, trace in enumerate(filtered_traces):
        if eff_warmup > 0:
            # Under Overlap Schedule, chunk `w` launches while chunk `w-1` is still
            # executing on NPU. Measuring completion[w-1] -> completion[last] captures
            # the exact duration of `len(rows)` overlapped chunks without boundary bias.
            start = float(trace[eff_warmup - 1][2])
            rows = trace[eff_warmup:]
        else:
            first = trace[0]
            if first[1] is None:
                start, rows = float(first[2]), trace[1:]
            else:
                start, rows = float(first[1]), trace

        if measure_steps is not None and measure_steps > 0:
            rows = rows[:measure_steps]
        if not rows:
            raise ValueError(f"No measured prefill steps after warmup on DP rank {index}")

        span = float(rows[-1][2]) - start
        if span <= 0:
            raise ValueError(f"Non-increasing timestamps on DP rank {index}")
        steps.append(len(rows))
        tokens.append(sum(int(row[3]) for row in rows))
        spans.append(span)

        if index == 0:
            prev_end = start
            for r in rows:
                t_start = float(r[1]) if (r[1] is not None and float(r[1]) >= prev_end) else prev_end
                step_ms_rank0.append(max(0.0, (float(r[2]) - t_start) * 1000.0))
                prev_end = float(r[2])

    per_rank = [token / span for token, span in zip(tokens, spans)]
    avg_step_ms = max(span / step * 1000.0 for span, step in zip(spans, steps))
    per_device_tps = min(per_rank) / devices_per_rank

    warmup_end_iter = int(filtered_traces[0][eff_warmup - 1][0]) if eff_warmup > 0 else -1
    steady_ttfts_ms = [
        float(ms)
        for it, ms in ttft_pairs
        if int(it) > warmup_end_iter and (cutoff_iter is None or int(it) < cutoff_iter)
    ]
    if not steady_ttfts_ms:
        steady_ttfts_ms = [
            float(ms)
            for it, ms in ttft_pairs
            if (cutoff_iter is None or int(it) < cutoff_iter)
        ]

    out: dict[str, Any] = {
        "prefill_warmup_steps": eff_warmup,
        "prefill_steps_per_rank": steps,
        "prefill_tokens_per_rank": tokens,
        "prefill_seconds_per_rank": spans,
        "prefill_avg_step_ms": avg_step_ms,
        "prefill_step_min_ms": min(step_ms_rank0) if step_ms_rank0 else avg_step_ms,
        "prefill_step_p50_ms": _percentile(step_ms_rank0, 0.50) if step_ms_rank0 else avg_step_ms,
        "prefill_step_max_ms": max(step_ms_rank0) if step_ms_rank0 else avg_step_ms,
        "prefill_tokens_per_s_per_rank": per_rank,
        # Conservative (PR #47): slowest rank's rate, per device in its attention group.
        "prefill_tokens_per_s_per_device": per_device_tps,
        "prefill_tokens_per_s_per_gpu": per_device_tps,
    }
    if steady_ttfts_ms:
        out.update(
            prefill_ttft_count=len(steady_ttfts_ms),
            prefill_ttft_avg_ms=sum(steady_ttfts_ms) / len(steady_ttfts_ms),
            prefill_ttft_p50_ms=_percentile(steady_ttfts_ms, 0.50),
            prefill_ttft_p99_ms=_percentile(steady_ttfts_ms, 0.99),
            prefill_ttft_max_ms=max(steady_ttfts_ms),
        )
    return out


async def workload(
    engine,
    args,
    folder: Path,
    dp: int,
    requests_per_rank: int,
    vocabulary: list[int],
):
    prefix_len = args.input_len - args.suffix_len
    sampling = dict(temperature=0.3, top_p=0.95, top_k=1024, ignore_eos=True)

    # Pre-generate deterministic prefixes in RAM before touching the Engine so
    # Python RNG / list construction never interleaves with NPU execution.
    rngs = [random.Random(args.bench_seed + rank) for rank in range(dp)]
    prefixes = [
        rngs[rank].choices(vocabulary, k=prefix_len) if prefix_len else []
        for rank in range(dp)
    ]

    async def seed_rank(rank: int, prefix: list[int]):
        if not prefix:
            return
        output = await engine.async_generate(
            input_ids=prefix,
            routed_dp_rank=rank,
            rid=f"seed-{rank}",
            sampling_params={**sampling, "max_new_tokens": 1},
        )
        meta = output["meta_info"]
        if meta["finish_reason"]["type"] != "length":
            raise RuntimeError(
                f"Prefix seed failed on DP rank {rank}: {meta['finish_reason']}"
            )

    async def run_rank(rank: int, requests: list[list[int]]):
        outputs = await engine.async_generate(
            input_ids=requests,
            routed_dp_rank=rank,
            rid=[f"bench-{rank}-{i}" for i in range(len(requests))],
            sampling_params={**sampling, "max_new_tokens": 1},
        )
        for output in outputs if isinstance(outputs, list) else [outputs]:
            meta = output["meta_info"]
            if meta["finish_reason"]["type"] != "length" or meta.get(
                "num_retractions", 0
            ):
                raise RuntimeError(
                    f"Invalid benchmark completion on DP rank {rank}: "
                    f"{meta['finish_reason']}, "
                    f"retractions={meta.get('num_retractions')}"
                )
            prompt_tokens = meta.get("prompt_tokens")
            if prompt_tokens is not None and prompt_tokens != args.input_len:
                raise RuntimeError(
                    f"DP rank {rank}: prompt_tokens={prompt_tokens} "
                    f"!= input_len={args.input_len}"
                )

    pause_epoch = 0
    if prefix_len > 0:
        if args.stage_requests:
            pause_epoch += 1
            await pause_schedulers_in_place(engine, folder, dp, pause_epoch)
            seed_tasks = [
                asyncio.create_task(seed_rank(rank, prefixes[rank]))
                for rank in range(dp)
            ]
            await wait_for_rank_markers(
                folder,
                lambda r: f"seed-staged-dp{r}.ready",
                dp,
                timeout_s=120.0,
                desc="seed request staging",
                tasks=seed_tasks,
            )
            await resume_schedulers(engine)
            await asyncio.gather(*seed_tasks)
        else:
            await asyncio.gather(*(seed_rank(rank, prefixes[rank]) for rank in range(dp)))

    # Build all benchmark requests in RAM while all schedulers are completely idle.
    t_stage0 = time.monotonic()
    requests_by_rank = [
        [
            prefixes[rank] + rngs[rank].choices(vocabulary, k=args.suffix_len)
            for _ in range(requests_per_rank)
        ]
        for rank in range(dp)
    ]

    if args.stage_requests:
        pause_epoch += 1
        await pause_schedulers_in_place(engine, folder, dp, pause_epoch)
        bench_tasks = [
            asyncio.create_task(run_rank(rank, requests_by_rank[rank]))
            for rank in range(dp)
        ]
        await wait_for_rank_markers(
            folder,
            lambda r: f"bench-staged-dp{r}.ready",
            dp,
            timeout_s=180.0,
            desc=f"benchmark request staging ({requests_per_rank}/DP)",
            tasks=bench_tasks,
        )
        # All Req objects are now in waiting_queue; collect & freeze GC before resume
        # so zero cyclic GC pauses occur during timed NPU prefill steps.
        await freeze_engine_gc(engine, folder, dp, gc_epoch=1)
        print(
            f"steady-prefill: staged {dp}x{requests_per_rank} requests and froze GC "
            f"across {dp} DP ranks in {time.monotonic() - t_stage0:.2f}s; "
            "starting lockstep prefill.",
            flush=True,
        )
        await resume_schedulers(engine)
        await asyncio.gather(*bench_tasks)
    else:
        await freeze_engine_gc(engine, folder, dp, gc_epoch=1)
        await asyncio.gather(
            *(run_rank(rank, requests_by_rank[rank]) for rank in range(dp))
        )


def main(argv=None):
    from sglang.benchmark.utils import get_tokenizer
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.server_args import ServerArgs, resolving_view

    parser = argparse.ArgumentParser(description=__doc__)
    ServerArgs.add_cli_args(parser)
    parser.add_argument(
        "--prefill-batch-size",
        type=int,
        default=None,
        help="Non-cached tokens per DP rank per prefill step; sets "
        "--chunked-prefill-size to this times --attn-dp-size.",
    )
    parser.add_argument("--input-len", type=int, default=131072)
    parser.add_argument("--suffix-len", type=int, default=4096)
    parser.add_argument(
        "--prefill-num-requests",
        "--num-requests",
        dest="prefill_num_requests",
        type=int,
        default=None,
        help="Explicit number of benchmark requests per DP rank (overrides automatic "
        "max(ceil(total_chunks * chunk / suffix_len), min_num_requests) sizing).",
    )
    parser.add_argument(
        "--min-num-requests",
        "--decode-num-requests",
        dest="min_num_requests",
        type=int,
        default=64,
        help="Minimum requests per DP rank when --prefill-num-requests is not set "
        "(floor for max(auto_requests, min_num_requests), 0 defaults to 64); "
        "every request uses max_new_tokens=1 so no decode steps occur.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=DEFAULT_PREFILL_WARMUP_STEPS,
        help=f"Initial prefill chunks per DP rank to skip before steady timing "
        f"(default: {DEFAULT_PREFILL_WARMUP_STEPS}; set 0 to measure from step 0).",
    )
    parser.add_argument(
        "--measure-steps",
        type=int,
        default=None,
        help="Optional number of steady prefill chunks per DP rank to measure after "
        "--warmup-steps (default: all remaining full chunks before profiler/end).",
    )
    parser.add_argument(
        "--stage-requests",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stage all DP requests into waiting_queue under native in-place pause "
        "and freeze GC before starting timed steps (default: True).",
    )
    parser.add_argument(
        "--bench-profile-steps",
        "--profile-steps",
        dest="bench_profile_steps",
        type=int,
        default=None,
    )
    parser.add_argument("--bench-profile-dp-rank", type=int, default=0)
    parser.add_argument("--bench-profile-ranks", type=str, default=None)
    add_profile_cli_args(parser)
    parser.add_argument("--bench-seed", type=int, default=42)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Fresh shared directory per launch",
    )
    parser.add_argument(
        "--result-jsonl",
        type=Path,
        default=None,
        help="Append the summary as one JSON line, for sweeps",
    )
    args = parser.parse_args(argv)
    if not 0 < args.suffix_len <= args.input_len:
        parser.error("Invalid workload: require 0 < --suffix-len <= --input-len")
    if args.min_num_requests < 0:
        parser.error("--min-num-requests must be non-negative")
    if args.prefill_num_requests is not None and args.prefill_num_requests <= 0:
        parser.error("--prefill-num-requests / --num-requests must be positive")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative")
    if args.measure_steps is not None and args.measure_steps <= 0:
        parser.error("--measure-steps must be positive when specified")
    request_floor = args.min_num_requests if args.min_num_requests > 0 else 64

    sync_profile_cli_to_env(args)
    prof_requested = args.profile or _env_bool("PROFILE", False)
    bench_profile_steps = (
        args.bench_profile_steps
        if args.bench_profile_steps is not None
        else (2 if prof_requested else 0)
    )

    server = ServerArgs.from_cli_args(args)
    if server.gc_threshold is None:
        server.gc_threshold = list(DEFAULT_GC_THRESHOLD)
    if args.prefill_batch_size is not None:
        if args.prefill_batch_size <= 0:
            parser.error("--prefill-batch-size must be positive")
        attn_dp = max(1, int(server.attn_dp_size))
        global_budget = args.prefill_batch_size * attn_dp
        if server.chunked_prefill_size is None:
            server.chunked_prefill_size = global_budget
        elif server.chunked_prefill_size != global_budget:
            parser.error(
                "--chunked-prefill-size must equal --prefill-batch-size x "
                f"--attn-dp-size ({args.prefill_batch_size} x {attn_dp} = "
                f"{global_budget}), got {server.chunked_prefill_size}"
            )
        if (server.max_prefill_tokens or 0) < args.prefill_batch_size:
            server.max_prefill_tokens = args.prefill_batch_size
    if server.mem_fraction_static is None and (server.chunked_prefill_size or 0) > (
        65536
    ):
        print(
            "WARNING: the automatic memory heuristic reads --chunked-prefill-size "
            "before the attention-DP division; pass --mem-fraction-static "
            "explicitly for chunks this large.",
            flush=True,
        )
    server.resolve_once()
    cfg = resolving_view(server)

    chunk = cfg.chunked_prefill_size
    if not chunk or chunk <= 0:
        parser.error("Chunked prefill must be enabled (--chunked-prefill-size > 0)")
    if args.prefill_batch_size is not None and chunk != args.prefill_batch_size:
        parser.error(
            f"--prefill-batch-size={args.prefill_batch_size} but the resolved "
            f"per-DP-rank chunk is {chunk}; pass --attn-dp-size explicitly"
        )
    if cfg.pp_size != 1:
        parser.error("Use PP=1 for steady-prefill benchmark")
    if cfg.dp_size != 1:
        parser.error(
            "Use one data-parallel replica (--dp-size 1) and express the "
            "DP/EP width with --attn-dp-size"
        )
    if os.environ.get("BENCH_AFFINITY") == "local12":
        if (
            cfg.device != "npu"
            or cfg.nnodes != 1
            or not hasattr(os, "sched_getaffinity")
        ):
            parser.error("--affinity local12 requires a single-node Linux NPU run")
        if _env_bool("SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"):
            parser.error("--affinity local12 requires shared NPU visibility across workers")
        if _env_bool("SGLANG_SET_CPU_AFFINITY"):
            parser.error("--affinity local12 conflicts with SGLANG_SET_CPU_AFFINITY")
        device_ids = [cfg.base_gpu_id + i * cfg.gpu_id_step for i in range(cfg.tp_size)]
        try:
            layout = _worker_cpu_sets(
                os.environ.get("P8_CPU_LAYOUT", ""), device_ids, os.sched_getaffinity(0)
            )
        except ValueError as exc:
            parser.error(str(exc))
        os.environ["SGLANG_BENCH_WORKER_CPU_SETS"] = json.dumps(layout)
    else:
        os.environ.pop("SGLANG_BENCH_WORKER_CPU_SETS", None)
    dp = cfg.attn_dp_size
    devices_per_rank = cfg.tp_size // (cfg.attn_dp_size * cfg.attn_cp_size)
    if dp <= 0 or devices_per_rank <= 0:
        parser.error("Invalid DP or attention-TP width")
    if bench_profile_steps < 0 or not 0 <= args.bench_profile_dp_rank < dp:
        parser.error("Invalid benchmark profile step count or DP rank")

    steady_target_chunks = max(
        PREFILL_TOTAL_CHUNKS,
        args.warmup_steps + (args.measure_steps if args.measure_steps is not None else 26),
    )
    total_chunks = steady_target_chunks + (
        bench_profile_steps + 8 if bench_profile_steps > 0 else 0
    )
    auto_prefill_requests = min(
        max(
            1,
            (total_chunks * chunk + args.suffix_len - 1) // args.suffix_len,
        ),
        MAX_PREFILL_REQUESTS,
    )
    if args.prefill_num_requests is not None:
        requests_per_rank = args.prefill_num_requests
    else:
        requests_per_rank = max(auto_prefill_requests, request_floor)

    min_reqs_two_chunks = max(1, (2 * chunk + args.suffix_len - 1) // args.suffix_len)
    actual_full_chunks = (requests_per_rank * args.suffix_len) // chunk
    if actual_full_chunks < 2:
        parser.error(
            f"requests_per_dp={requests_per_rank} x suffix_len={args.suffix_len} "
            f"only fills {actual_full_chunks} full chunk(s) of {chunk}; pass at least "
            f"--prefill-num-requests {min_reqs_two_chunks} (or reduce chunk size)"
        )
    if bench_profile_steps > 0 and actual_full_chunks < bench_profile_steps + 5:
        min_prof_reqs = ((bench_profile_steps + 5) * chunk + args.suffix_len - 1) // args.suffix_len
        parser.error(
            f"Total non-cached tokens per DP rank ({requests_per_rank * args.suffix_len}) "
            f"only fill {actual_full_chunks} chunks of {chunk}, need at least "
            f"{bench_profile_steps + 5} for steady timing + profiling; pass at least "
            f"--prefill-num-requests {min_prof_reqs} or reduce chunk size"
        )
    profile_skip = min(steady_target_chunks, max(3, actual_full_chunks - bench_profile_steps - 3))
    profile_ranks_str = (
        args.bench_profile_ranks
        or os.environ.get("PROFILE_RANKS")
        or str(args.bench_profile_dp_rank)
    )
    expected_prof_ranks = sorted(_parse_profile_ranks(profile_ranks_str, dp))

    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"launch-node-{cfg.node_rank}").touch(exist_ok=False)
    os.environ["DSV41_PREFILL_RUN_DIR"] = str(folder)
    os.environ["DSV41_PREFILL_REQUESTS"] = str(requests_per_rank)
    os.environ["DSV41_PREFILL_CHUNK"] = str(chunk)
    os.environ["DSV41_BENCH_PROFILE_STEPS"] = str(bench_profile_steps)
    os.environ["DSV41_BENCH_PROFILE_SKIP"] = str(profile_skip)
    os.environ["DSV41_BENCH_PROFILE_RANKS"] = profile_ranks_str
    os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"
    Engine.run_scheduler_process_func = staticmethod(measured_scheduler)
    print(
        f"steady-prefill: input_len={args.input_len}, suffix_len={args.suffix_len}, "
        f"dp={dp}, devices_per_rank={devices_per_rank}, chunk={chunk}, "
        f"requests_per_dp={requests_per_rank} (total={dp * requests_per_rank}), "
        f"warmup_steps={args.warmup_steps}, measure_steps={args.measure_steps}, "
        f"stage_requests={args.stage_requests}, "
        f"overlap={not cfg.disable_overlap_schedule}, "
        f"profile_steps={bench_profile_steps}, "
        f"spec={cfg.speculative_algorithm}",
        flush=True,
    )
    engine = Engine(server_args=server)
    is_driver_node = cfg.node_rank == 0
    payloads: list[dict[str, Any]] = []
    try:
        if not is_driver_node:
            while not (folder / "finished").exists():
                time.sleep(1)
            return
        tokenizer = get_tokenizer(cfg.tokenizer_path or cfg.model_path)
        excluded = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)
        vocabulary = sorted(set(tokenizer.get_vocab().values()) - excluded)
        engine.loop.run_until_complete(
            workload(engine, args, folder, dp, requests_per_rank, vocabulary)
        )
        if bench_profile_steps > 0:
            missing_prof = [
                r for r in expected_prof_ranks if not (folder / f"profile-dp{r}.done").exists()
            ]
            if missing_prof:
                raise RuntimeError(
                    f"Requested full-chunk NPU profile did not complete on DP ranks {missing_prof}"
                )
        paths = [folder / f"rank-{rank}.json" for rank in range(dp)]
        deadline = time.monotonic() + 30
        while missing := [p.name for p in paths if not p.is_file()]:
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"No completed prefill trace for {missing}; check the shared "
                    "run directory and that each rank received its requests"
                )
            time.sleep(0.1)
        payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    finally:
        if is_driver_node:
            (folder / "finished").touch()
        engine.shutdown()

    if not is_driver_node:
        return

    # Engine workers have exited and closed raw profiler files; run offline
    # msprof / torch_npu analysis cleanly in the non-daemon main process.
    trace_files = (
        finalize_npu_profiles(folder / "profile")
        if bench_profile_steps > 0
        else []
    )

    traces = [p["samples"] for p in payloads]
    histogram: dict[int, int] = {}
    for p in payloads:
        for tok_str, count in p["histogram"].items():
            histogram[int(tok_str)] = histogram.get(int(tok_str), 0) + count

    start_iters = [
        int(p["profile_start_iter"])
        for p in payloads
        if p.get("profile_start_iter") is not None
    ]
    cutoff_iter = min(start_iters) if start_iters else None
    ttft_pairs = payloads[0].get("ttft_pairs", [])

    data = summarize(
        traces,
        ttft_pairs,
        devices_per_rank,
        target_chunk=chunk,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        cutoff_iter=cutoff_iter,
    )
    observed_total_tokens = sum(tok * cnt for tok, cnt in histogram.items())
    mean_tokens = observed_total_tokens / (dp * requests_per_rank)
    if not (args.suffix_len - 1 <= mean_tokens <= args.suffix_len + 1024):
        raise RuntimeError(
            f"Unexpected extend tokens per request ({mean_tokens:.0f} vs "
            f"suffix {args.suffix_len}): the cached prefix was evicted or "
            "partially recomputed; enlarge the KV pool "
            "(--max-total-tokens / --mem-fraction-static)"
        )
    data.update(
        input_len=args.input_len,
        suffix_len=args.suffix_len,
        prefix_len=args.input_len - args.suffix_len,
        context_length=args.input_len,
        non_cached_tokens=args.suffix_len,
        cached_tokens=args.input_len - args.suffix_len,
        dp=dp,
        dp_size=dp,
        devices_per_rank=devices_per_rank,
        requests_per_dp=requests_per_rank,
        total_requests=dp * requests_per_rank,
        prefill_num_requests=requests_per_rank,
        auto_prefill_num_requests=auto_prefill_requests,
        min_num_requests=args.min_num_requests,
        stage_requests=args.stage_requests,
        chunked_prefill_size=cfg.chunked_prefill_size,
        chunked_prefill_size_per_dp=chunk,
        prefill_batch_size=chunk,
        chunksize=chunk,
        max_prefill_tokens=cfg.max_prefill_tokens,
        speculative_algorithm=cfg.speculative_algorithm,
        speculative_num_draft_tokens=cfg.speculative_num_draft_tokens,
        nextn=(
            cfg.speculative_num_draft_tokens - 1
            if cfg.speculative_algorithm
            else 0
        ),
        tp_size=cfg.tp_size,
        attn_dp_size=cfg.attn_dp_size,
        ep_size=cfg.ep_size,
        zos=not cfg.disable_overlap_schedule,
        profile=bench_profile_steps > 0,
        bench_profile_steps=bench_profile_steps,
        mean_extend_tokens_per_request=mean_tokens,
        tokens_per_step_histogram={
            str(key): value for key, value in sorted(histogram.items())
        },
        trace_files=trace_files,
    )
    output = json.dumps(data, indent=2)
    (folder / "result.json").write_text(output, encoding="utf-8")
    if args.result_jsonl is not None:
        args.result_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.result_jsonl.open("a", encoding="utf-8") as file:
            file.write(json.dumps(data, default=str) + "\n")
    print(output, flush=True)


if __name__ == "__main__":
    main()
