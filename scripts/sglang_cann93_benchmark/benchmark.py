"""SGLang V4.1 benchmark & profile driver via `sglang.benchmark.offline_throughput`.

通过 `steady-prefill` 测量纯 Prefill 性能，使用 SGLang 原生 `Engine` 与
`Scheduler.run_event_loop()`（含原生 Overlap Schedule）。
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from _config import DEFAULT_MODEL_NAME, build_offline_throughput_argv, setup_common_env
from _launch import format_offline_cmd, run_offline_throughput

PAGE_SIZE = 128


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on", "y")


def _resolve_env_bool(*names: str, default: bool = False) -> bool:
    for name in names:
        raw = os.environ.get(name)
        if raw is not None and raw.strip():
            return raw.strip().lower() in ("1", "true", "yes", "on", "y")
    return default


def _normalize_profiler_level(raw: str) -> str:
    val = raw.strip().lower()
    mapping = {
        "0": "level0",
        "level0": "level0",
        "l0": "level0",
        "1": "level1",
        "level1": "level1",
        "l1": "level1",
        "2": "level2",
        "level2": "level2",
        "l2": "level2",
        "none": "level_none",
        "level_none": "level_none",
    }
    if val not in mapping:
        raise argparse.ArgumentTypeError(
            f"Unsupported --profiler-level {raw!r}; choose from level0, level1, level2, level_none"
        )
    return mapping[val]


def _parse_profile_activities(raw: list[str] | tuple[str, ...] | str) -> list[str]:
    items = [raw] if isinstance(raw, str) else list(raw)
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
                    f"Unsupported --profile-activities item {part!r}; choose from CPU, GPU, NPU"
                )
            if tok not in acts:
                acts.append(tok)
    if not acts:
        raise ValueError("--profile-activities requires at least one of CPU, GPU, NPU")
    return acts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SGLang V4.1 benchmark driver over `python -m sglang.benchmark.offline_throughput`",
        allow_abbrev=False,
        epilog="Additional SGLang options can be appended directly and are "
        "forwarded unchanged to offline_throughput.",
    )

    parser.add_argument(
        "--mode",
        default="prefill",
        choices=["prefill"],
        help="Run the steady-prefill benchmark (default: prefill)",
    )
    parser.add_argument("--model_name", "--model-path", dest="model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--sglang_path",
        "--sglang-path",
        dest="sglang_path",
        default=None,
        help="Path to SGLang repo root or python/ dir (also reads SGLANG_PATH)",
    )
    parser.add_argument("--ep", default=None, type=int, help="EP/TP total device count; defaults to all visible NPUs")
    parser.add_argument("--cp", default=1, type=int, help="Attention CP size (default: 1)")
    parser.add_argument(
        "--enable_dp_attention",
        "--enable-dp-attention",
        dest="enable_dp_attention",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Attention-DP (--attn-dp-size + --enable-dp-lm-head; default: True)",
    )
    parser.add_argument(
        "--attn_dp_size",
        "--attn-dp-size",
        dest="attn_dp_size",
        default=None,
        type=int,
        help="Attention DP size (defaults to ep // cp, e.g. 8 on 8 NPUs)",
    )

    parser.add_argument(
        "--num_requests",
        "--num-requests",
        "--prefill_num_requests",
        "--prefill-num-requests",
        dest="num_requests",
        default=None,
        type=int,
        help="Explicit prefill requests per DP rank (maps to --prefill-num-requests)",
    )
    parser.add_argument(
        "--min-num-requests",
        "--decode_num_requests",
        "--decode-num-requests",
        dest="min_num_requests",
        default=64,
        type=int,
        help="Minimum prefill requests per DP rank when --num_requests is unset (0 uses default floor=64)",
    )
    parser.add_argument(
        "--warmup_steps",
        "--warmup-steps",
        dest="warmup_steps",
        default=None,
        type=int,
        help="Warmup steps per DP rank to skip before steady measurement (default: 5)",
    )
    parser.add_argument(
        "--measure_steps",
        "--measure-steps",
        dest="measure_steps",
        default=None,
        type=int,
        help="Steady steps per DP rank to measure after warmup (default: all remaining full prefill chunks)",
    )
    parser.add_argument(
        "--stage_requests",
        "--stage-requests",
        dest="stage_requests",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stage all DP requests into waiting_queue under native in-place pause and freeze GC before timing (default: True)",
    )
    parser.add_argument("--context_length", "--input-len", dest="context_length", default=131072, type=int)
    parser.add_argument("--cached_tokens", default=None, type=int)
    parser.add_argument("--non_cached_tokens", "--suffix-len", dest="non_cached_tokens", default=4096, type=int)
    parser.add_argument(
        "--chunksize",
        "--chunk_size",
        "--chunk-size",
        "--prefill_batch_size",
        "--prefill-batch-size",
        dest="chunksize",
        default=4096,
        type=int,
        help="Per-DP-rank prefill chunk size in tokens/step (maps to steady-prefill --prefill-batch-size; default: 4096)",
    )
    parser.add_argument("--max_model_len", default=None, type=int)
    parser.add_argument(
        "--mem_fraction_static",
        "--mem-fraction-static",
        dest="mem_fraction_static",
        default=float(os.environ.get("MEM_FRACTION_STATIC", "0.85")),
        type=float,
        help="Static HBM fraction for weights + KV cache (default: 0.85, aligned with PR #47; also reads MEM_FRACTION_STATIC)",
    )
    parser.add_argument("--max_total_tokens", "--max-total-tokens", dest="max_total_tokens", default=None, type=int)

    parser.add_argument("--yoco_clip", nargs="?", const=140, default=140, type=int)
    parser.add_argument(
        "--enable-encoder-swa-bounded-replay",
        "--enable_encoder_swa_bounded_replay",
        dest="enable_encoder_swa_bounded_replay",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable encoder SWA bounded replay independently of --yoco_clip "
        "(default: False)",
    )

    parser.add_argument(
        "--moe_provider",
        "--moe-provider",
        dest="moe_provider",
        default="auto",
        choices=["auto", "allgather", "alltoallv", "deepmegamoe", "deepgemm", "cann_megamoe"],
    )
    parser.add_argument(
        "--enable_deepmegamoe",
        "--enable-deepmegamoe",
        "--deepmegamoe",
        dest="enable_deepmegamoe",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Ascend DeepMegaMoE for prefill (fused_op + deepgemm; default: False)",
    )
    parser.add_argument(
        "--num_redundant_experts",
        "--ep-num-redundant-experts",
        dest="num_redundant_experts",
        default=int(os.environ.get("DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS", "32")),
        type=int,
    )
    parser.add_argument(
        "--enable_eplb",
        "--enable-eplb",
        dest="enable_eplb",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--eplb_rebalance_iters", "--eplb-rebalance-iters", dest="eplb_rebalance_iters", default=None, type=int)
    parser.add_argument(
        "--engram_offload",
        "--engram-offload",
        dest="engram_offload",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--engram_config", "--engram-config", dest="engram_config", default=None)
    parser.add_argument("--force_load_balance", action="store_true", help="Set SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=1")
    parser.add_argument("--affinity", default="local12" if os.environ.get("P8_CPU_LAYOUT") else "default", choices=["default", "local12"])

    parser.add_argument("--profile", action="store_true", help="Enable NPU profiling (equivalent to PROFILE=1)")
    parser.add_argument(
        "--profile_steps",
        "--profile-steps",
        "--bench-profile-steps",
        dest="profile_steps",
        default=None,
        type=int,
    )
    parser.add_argument(
        "--profile_ranks",
        "--profile-ranks",
        dest="profile_ranks",
        default=os.environ.get("PROFILE_RANKS", "0"),
    )
    parser.add_argument(
        "--profile_with_stack",
        "--profile-with-stack",
        "--profile-stack",
        dest="profile_with_stack",
        action=argparse.BooleanOptionalAction,
        default=_resolve_env_bool("SGLANG_PROFILE_WITH_STACK", "PROFILE_WITH_STACK", default=False),
        help="Capture Python source call stacks when CPU activity is active (aligned with SGLANG_PROFILE_WITH_STACK=0|1; default: False)",
    )
    parser.add_argument(
        "--profile_record_shapes",
        "--profile-record-shapes",
        dest="profile_record_shapes",
        action=argparse.BooleanOptionalAction,
        default=_resolve_env_bool("SGLANG_PROFILE_RECORD_SHAPES", "PROFILE_RECORD_SHAPES", default=False),
        help="Capture operator input shapes when CPU activity is active (aligned with SGLANG_PROFILE_RECORD_SHAPES=0|1; default: False)",
    )
    parser.add_argument(
        "--profile_npu_only",
        "--profile-npu-only",
        dest="profile_npu_only",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("PROFILE_NPU_ONLY", False),
        help="Shortcut for '--profile-activities GPU' (NPU device stream only, completely omitting Host Python & PyTorch aten::* stacks)",
    )
    parser.add_argument(
        "--profile_lite",
        "--profile-lite",
        dest="profile_lite",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("PROFILE_LITE", False),
        help="Pure NPU hardware kernel timeline preset: activities=NPU + profiler_level=level0 + with_stack=False (also reads PROFILE_LITE=1)",
    )
    parser.add_argument(
        "--profile_activities",
        "--profile-activities",
        dest="profile_activities",
        nargs="+",
        default=os.environ.get("PROFILE_ACTIVITIES", "CPU,GPU").replace(",", " ").split(),
        help="Profiler activities aligned with sglang.benchmark: pass '--profile-activities GPU' (or 'NPU') to omit all Host/PyTorch call stacks; '--profile-activities CPU GPU' for Host+Device",
    )
    parser.add_argument(
        "--profiler_level",
        "--profiler-level",
        dest="profiler_level",
        default=os.environ.get("PROFILER_LEVEL", "level1"),
        type=_normalize_profiler_level,
    )
    parser.add_argument("--profile_memory", action="store_true")
    parser.add_argument("--run_dir", "--run-dir", dest="run_dir", default=None, type=Path, metavar="DIR")
    parser.add_argument("--tracing_path", default=Path("tracing"), type=Path, metavar="DIR")
    parser.add_argument("--result_jsonl", "--result-jsonl", dest="result_jsonl", default=None, type=Path, metavar="FILE")
    parser.add_argument("--bench_seed", "--bench-seed", dest="bench_seed", default=42, type=int)
    parser.add_argument("--check", action="store_true", help="Dry-run command & config resolution without starting NPU workers")
    return parser


def _print_summary(
    raw_result: dict[str, Any],
    *,
    meta: dict[str, Any],
    ep_size: int,
    dp_size: int,
    cp_size: int,
    cached_tokens: int,
    non_cached_tokens: int,
    chunksize: int,
    moe_provider: str,
    num_extra_experts: int,
    mem_fraction_static: float,
    yoco_clip: int,
    force_load_balance: bool,
    profiling_enabled: bool,
    profile_activities: list[str],
    profiler_level: str,
    profile_with_stack: bool,
    profile_record_shapes: bool,
    run_dir: Path,
) -> dict[str, Any]:
    mode = meta["mode"]
    total_len = cached_tokens + non_cached_tokens
    enriched = dict(raw_result)
    enriched.update(
        mode=mode,
        ep_size=ep_size,
        dp_size=dp_size,
        attn_dp_size=dp_size,
        cp=cp_size,
        context_length=total_len,
        cached_tokens=cached_tokens,
        non_cached_tokens=non_cached_tokens,
        chunksize=chunksize,
        prefill_batch_size=chunksize,
        mem_fraction_static=mem_fraction_static,
        yoco_clip=yoco_clip,
        enable_encoder_swa_bounded_replay=meta["enable_encoder_swa_bounded_replay"],
        moe_provider=moe_provider,
        moe_prefill_mode=meta["moe_prefill_mode"],
        enable_deepmegamoe=meta["effective_deepmegamoe"],
        enable_eplb=meta["effective_eplb"],
        num_extra_experts=num_extra_experts,
        engram_offload=meta["effective_engram_offload"],
        force_load_balance=force_load_balance,
        zos=meta["effective_overlap"],
    )

    lines = [
        "",
        "=" * 78,
        f" SGLang Native Offline Throughput Summary (subcommand: {mode})",
        "-" * 78,
        f" Topology & MoE : EP={ep_size}, Attn-DP={dp_size}, CP={cp_size} "
        f"| MoE={moe_provider}({meta['moe_prefill_mode']}), "
        f"deepmegamoe={meta['effective_deepmegamoe']} | Overlap={meta['effective_overlap']}",
        f" EPLB & Experts : enable_eplb={meta['effective_eplb']} "
        f"({'dynamic' if meta['effective_eplb'] else 'static'}), "
        f"redundant_experts={num_extra_experts}, force_lb={force_load_balance}",
        f" Memory & Chunk : mem_fraction_static={mem_fraction_static}, "
        f"engram_offload={meta['effective_engram_offload']} "
        f"| chunksize={chunksize} tokens/step/DP (yoco_clip={yoco_clip}, "
        f"encoder_replay={meta['enable_encoder_swa_bounded_replay']})",
        f" Sequence Shape : total={total_len} ({total_len // 1024}K) = "
        f"hit {cached_tokens} ({cached_tokens // 1024}K) + miss {non_cached_tokens} ({non_cached_tokens // 1024}K)",
    ]

    if "prefill_tokens_per_s_per_device" in raw_result:
        per_npu = float(raw_result["prefill_tokens_per_s_per_device"])
        total_tps = per_npu * ep_size
        ctx_scale = total_len / non_cached_tokens
        avg_step_ms = float(raw_result["prefill_avg_step_ms"])
        min_step_ms = float(raw_result.get("prefill_step_min_ms", avg_step_ms))
        p50_step_ms = float(raw_result.get("prefill_step_p50_ms", avg_step_ms))
        max_step_ms = float(raw_result.get("prefill_step_max_ms", avg_step_ms))
        enriched.update(
            prefill_tokens_per_s_per_gpu=per_npu,
            prefill_input_tps_per_npu=per_npu,
            prefill_input_tps_total=total_tps,
            prefill_total_ctx_tps_per_npu=per_npu * ctx_scale,
            prefill_total_ctx_tps_total=total_tps * ctx_scale,
            prefill_step_avg_ms=avg_step_ms,
        )
        steps_desc = raw_result.get("prefill_steps_per_rank", [])
        reqs_per_dp = raw_result.get("requests_per_dp", "auto")
        warmup_used = raw_result.get("prefill_warmup_steps", 0)
        lines += [
            "-" * 78,
            f" [SGLang Native Steady-Prefill 结果] (reqs/DP={reqs_per_dp}, warmup={warmup_used}, steps/rank={steps_desc})",
            f"   ★ 输入吞吐 (未命中 {non_cached_tokens // 1024}K 实算口径, PR #47 最慢卡保守口径):",
            f"     - 单卡输入吞吐 (Per NPU)   : {per_npu:10.1f} tokens/s/NPU",
            f"     - {ep_size}卡总输入吞吐 (Total)    : {total_tps:10.1f} tokens/s",
            f"   ☆ 等效全长吞吐 (含 {cached_tokens // 1024}K 缓存命中, 共 {total_len // 1024}K/req):",
            f"     - 单卡等效吞吐 (Per NPU)   : {per_npu * ctx_scale:10.1f} tokens/s/NPU",
            f"     - {ep_size}卡总等效吞吐 (Total)    : {total_tps * ctx_scale:10.1f} tokens/s",
        ]
        if "prefill_ttft_avg_ms" in raw_result:
            lines += [
                "   ★ 单请求纯执行耗时 (Extend Execution Span):",
                f"     - Avg / P50                : {raw_result['prefill_ttft_avg_ms']:10.2f} ms / {raw_result['prefill_ttft_p50_ms']:.2f} ms",
                f"     - P99 / Max                : {raw_result['prefill_ttft_p99_ms']:10.2f} ms / {raw_result['prefill_ttft_max_ms']:.2f} ms",
            ]
        lines += [
            "   Step 单步耗时:",
            f"     - Min / Avg / P50 / Max    : {min_step_ms:7.2f} / {avg_step_ms:.2f} / {p50_step_ms:.2f} / {max_step_ms:.2f} ms",
        ]

    if profiling_enabled:
        json_files = raw_result.get("trace_files") or [str(p) for p in sorted(run_dir.rglob("trace_view.json"))]
        lines += [
            "-" * 78,
            f" ★ Profiling Trace 目录 : {(run_dir / 'profile').resolve()}",
            f"   - 采集模式           : activities={'+'.join(profile_activities)}, "
            f"level={profiler_level}, with_stack={profile_with_stack}, record_shapes={profile_record_shapes}",
            *(
                [f"   - trace_view.json    : {p}" for p in json_files[:8]]
                if json_files
                else ["   - 原始采集目录已生成（可用 msprof / MindStudio Insight 打开）"]
            ),
        ]

    lines.append("=" * 78)
    print("\n".join(lines), flush=True)
    return enriched


def main() -> None:
    args, extra_argv = build_parser().parse_known_args()
    if "--" in extra_argv:
        extra_argv.remove("--")
    profiling_enabled = args.profile or _env_bool("PROFILE", False) or bool(args.profile_steps)

    raw_pr = args.profile_ranks.strip().lower()
    first_prof_rank = 0 if raw_pr == "all" else int([x for x in raw_pr.split(",") if x.strip()][0])

    if args.profile_lite:
        profile_activities = ["npu"]
        profiler_level = "level0"
        profile_with_stack = False
        profile_record_shapes = False
    else:
        profile_activities = ["npu"] if args.profile_npu_only else _parse_profile_activities(args.profile_activities)
        profiler_level = args.profiler_level
        profile_with_stack = args.profile_with_stack and ("cpu" in profile_activities)
        profile_record_shapes = args.profile_record_shapes and ("cpu" in profile_activities)
        if args.profile_with_stack and "cpu" not in profile_activities:
            print(
                "[Profile] NOTE: --profile-npu-only / activities=npu omits CPU activity; forcing with_stack=False.",
                flush=True,
            )
        if args.profile_record_shapes and "cpu" not in profile_activities:
            print(
                "[Profile] NOTE: --profile-record-shapes requires CPU activity (--profile-activities CPU GPU); forcing record_shapes=False.",
                flush=True,
            )

    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    visible_raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES") or "0,1,2,3,4,5,6,7"
    os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", visible_raw)
    num_nodes = int(os.environ["WORLD_SIZE"])
    available_npus = num_nodes * len([x for x in visible_raw.split(",") if x.strip()])

    cp_size = args.cp
    ep_size = args.ep if args.ep is not None else available_npus
    assert 0 < ep_size <= available_npus, f"--ep 必须在 [1, {available_npus}] 内，当前为 {ep_size}"
    assert cp_size > 0 and ep_size % (num_nodes * cp_size) == 0, "EP 必须能被 WORLD_SIZE × CP 整除"
    if not args.enable_dp_attention:
        assert args.attn_dp_size in (None, 1), "--no-enable-dp-attention 与 --attn-dp-size > 1 冲突"
        dp_size = 1
    else:
        dp_size = args.attn_dp_size if args.attn_dp_size is not None else (ep_size // cp_size)
    assert dp_size > 0 and ep_size % (dp_size * cp_size) == 0, (
        f"ep_size={ep_size} 必须能被 attn_dp_size({dp_size}) × cp({cp_size}) 整除"
    )

    if args.num_requests is not None:
        assert args.num_requests > 0, "--num_requests 必须 > 0"
    if args.warmup_steps is not None:
        assert args.warmup_steps >= 0, "--warmup_steps 必须 >= 0"
    if args.measure_steps is not None:
        assert args.measure_steps > 0, "--measure_steps 必须 > 0"

    mode = args.mode
    assert args.min_num_requests >= 0, "--min-num-requests 必须 >= 0"

    assert 2 <= args.non_cached_tokens <= args.context_length
    if args.cached_tokens is not None:
        assert args.cached_tokens + args.non_cached_tokens == args.context_length, (
            f"cached_tokens({args.cached_tokens}) + non_cached_tokens({args.non_cached_tokens}) "
            f"!= context_length({args.context_length})"
        )
        cached_tokens = args.cached_tokens
    else:
        cached_tokens = args.context_length - args.non_cached_tokens
    assert cached_tokens % PAGE_SIZE == 0, f"cached_tokens={cached_tokens} 必须按 page_size={PAGE_SIZE} 对齐"
    cp_alignment = 2 * cp_size if cp_size > 1 else 1
    chunksize = args.chunksize // cp_alignment * cp_alignment
    assert chunksize >= PAGE_SIZE
    assert args.yoco_clip >= 0

    disable_overlap = not _env_bool("SGLANG_ZERO_OVERHEAD_SCHEDULING", _env_bool("DEEPINFER_ZERO_OVERHEAD_SCHEDULING", True))
    effective_moe_provider = "deepmegamoe" if args.enable_deepmegamoe else args.moe_provider

    profile_steps = (
        args.profile_steps
        if args.profile_steps is not None
        else (2 if profiling_enabled else 0)
    )

    setup_common_env(
        force_load_balance=args.force_load_balance,
        affinity=args.affinity,
        sglang_path=args.sglang_path,
        profile_with_stack=profile_with_stack,
        profile_record_shapes=profile_record_shapes,
        profile_lite=args.profile_lite,
        profile_npu_only=args.profile_npu_only,
        profile_activities=profile_activities,
        profiler_level=profiler_level,
        profile_memory=args.profile_memory,
    )

    stamp = os.environ.get("RUN_TIMESTAMP") or datetime.now().strftime("%Y%m%d-%H%M%S")

    if args.run_dir is not None:
        run_dir_ctx = nullcontext(args.run_dir.resolve())
    elif profiling_enabled:
        cand_dir = (args.tracing_path / stamp).resolve()
        if cand_dir.exists() and int(os.environ.get("WORLD_SIZE", "1")) == 1:
            suffix_idx = 1
            while (args.tracing_path / f"{stamp}-{suffix_idx}").resolve().exists():
                suffix_idx += 1
            cand_dir = (args.tracing_path / f"{stamp}-{suffix_idx}").resolve()
        run_dir_ctx = nullcontext(cand_dir)
    else:
        run_dir_ctx = tempfile.TemporaryDirectory(prefix=f"sgl-{mode}-")

    with run_dir_ctx as raw_dir:
        run_dir = Path(raw_dir)
        if (run_dir / "launch-node-0").exists():
            run_dir = run_dir / stamp

        offline_argv, meta = build_offline_throughput_argv(
            args.model_name,
            run_dir=run_dir,
            ep_size=ep_size,
            cp_size=cp_size,
            dp_size=dp_size,
            chunksize=chunksize,
            context_length=args.context_length,
            non_cached_tokens=args.non_cached_tokens,
            min_num_requests=args.min_num_requests,
            num_requests=args.num_requests,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
            stage_requests=args.stage_requests,
            mem_fraction_static=args.mem_fraction_static,
            max_total_tokens=args.max_total_tokens,
            max_model_len=args.max_model_len,
            yoco_clip=args.yoco_clip,
            enable_encoder_swa_bounded_replay=args.enable_encoder_swa_bounded_replay,
            moe_provider=effective_moe_provider,
            enable_deepmegamoe=args.enable_deepmegamoe,
            num_extra_experts=args.num_redundant_experts,
            enable_eplb=args.enable_eplb,
            engram_offload=args.engram_offload,
            engram_config=args.engram_config,
            eplb_rebalance_iters=args.eplb_rebalance_iters,
            disable_overlap_schedule=disable_overlap,
            profile_steps=profile_steps,
            profile_dp_rank=first_prof_rank,
            profile_ranks_str=args.profile_ranks,
            profile_activities=profile_activities,
            bench_seed=args.bench_seed,
            extra_argv=extra_argv,
        )

        if args.check:
            print(
                json.dumps(
                    {
                        "sglang_file": meta["sglang_file"],
                        "mode": mode,
                        "enable_encoder_swa_bounded_replay": meta[
                            "enable_encoder_swa_bounded_replay"
                        ],
                        "env": {
                            "SGLANG_NPU_DSV41_MQSMLA": os.environ["SGLANG_NPU_DSV41_MQSMLA"]
                        },
                        "command": format_offline_cmd(offline_argv),
                        "offline_argv": offline_argv,
                    },
                    indent=2,
                )
            )
            return

        prof_desc = (
            f"True(steps={profile_steps}, acts={'+'.join(profile_activities)}, level={profiler_level}, stack={profile_with_stack}, ranks={args.profile_ranks})"
            if profiling_enabled
            else "False"
        )
        print(
            f"sglang offline_throughput ({mode}, sglang={meta['sglang_file']}): "
            f"ep={ep_size}, attn_dp={dp_size}, cp={cp_size}, "
            f"mqsmla_override={_env_bool('SGLANG_NPU_DSV41_MQSMLA')}, "
            f"moe={effective_moe_provider}({meta['moe_prefill_mode']}, deepmegamoe={meta['effective_deepmegamoe']}), "
            f"eplb={meta['effective_eplb']}(redundant={args.num_redundant_experts}), "
            f"engram_offload={meta['effective_engram_offload']}, mem_frac={args.mem_fraction_static}, "
            f"seq={args.context_length}(hit={cached_tokens}, miss={args.non_cached_tokens}), "
            f"overlap={meta['effective_overlap']}, yoco_clip={args.yoco_clip}, "
            f"encoder_replay={meta['enable_encoder_swa_bounded_replay']}, "
            f"force_lb={args.force_load_balance}, profile={prof_desc}",
            flush=True,
        )

        run_offline_throughput(offline_argv)

        res_path = run_dir / "result.json"
        raw_result = json.loads(res_path.read_text(encoding="utf-8"))

        enriched = _print_summary(
            raw_result,
            meta=meta,
            ep_size=ep_size,
            dp_size=dp_size,
            cp_size=cp_size,
            cached_tokens=cached_tokens,
            non_cached_tokens=args.non_cached_tokens,
            chunksize=chunksize,
            moe_provider=effective_moe_provider,
            num_extra_experts=args.num_redundant_experts,
            mem_fraction_static=args.mem_fraction_static,
            yoco_clip=args.yoco_clip,
            force_load_balance=args.force_load_balance,
            profiling_enabled=profiling_enabled,
            profile_activities=profile_activities,
            profiler_level=profiler_level,
            profile_with_stack=profile_with_stack,
            profile_record_shapes=profile_record_shapes,
            run_dir=run_dir,
        )

        if profiling_enabled or args.run_dir is not None:
            (run_dir / "result.json").write_text(
                json.dumps(enriched, indent=2, default=str), encoding="utf-8"
            )

        if args.result_jsonl is not None:
            args.result_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with args.result_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(enriched, default=str) + "\n")
            print(f"Benchmark result appended to {args.result_jsonl.resolve()}", flush=True)


if __name__ == "__main__":
    main()
