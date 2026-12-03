"""SGLang V4.1 benchmark and profile (1:1 aligned with DeepInfer `examples/benchmark.py`)."""

from __future__ import annotations

import argparse
from array import array
from collections import deque
import functools
import gc
from itertools import pairwise
import json
import os
from pathlib import Path
import random
import time
from typing import TYPE_CHECKING, Any

from _config import DEFAULT_MODEL_NAME, create_server_args, setup_common_env
from _launch import DirectEngine, launch_dp

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_params import SamplingParams

TOKEN_LOW, TOKEN_HIGH = 1000, 50000
PAGE_SIZE = 128


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SGLang V4.1 benchmark and profile (aligned with DeepInfer)")

    # model & parallel
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME, help="HF model id or local HF checkpoint directory")
    parser.add_argument(
        "--sglang_path",
        "--sglang-path",
        dest="sglang_path",
        default=None,
        help="Path to SGLang repo root or python/ dir (overrides container /sgl-workspace/sglang; also reads SGLANG_PATH)",
    )
    parser.add_argument("--ep", default=None, type=int, help="EP/TP total device count; defaults to all visible devices")
    parser.add_argument("--cp", default=1, type=int, help="Attention CP size")
    parser.add_argument(
        "--enable_dp_attention",
        "--enable-dp-attention",
        dest="enable_dp_attention",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Attention-DP (maps to SGLang --attn-dp-size + --enable-dp-lm-head; default: True)",
    )
    parser.add_argument(
        "--attn_dp_size",
        "--attn-dp-size",
        dest="attn_dp_size",
        default=None,
        type=int,
        help="Attention DP size (enables DP-Attention when >1; defaults to ep // cp, e.g. 8 on 8 NPUs)",
    )

    # input length & batch size (default: 128K total = 124K cached hit + 4K non-cached miss)
    parser.add_argument("--decode_num_requests", default=None, type=int)
    parser.add_argument("--context_length", default=131072, type=int, help="Total sequence length (default: 131072 = 128K)")
    parser.add_argument("--cached_tokens", default=None, type=int, help="Optional explicit cached prefix length (default: context_length - non_cached_tokens = 126976 = 124K)")
    parser.add_argument("--non_cached_tokens", default=4096, type=int, help="Non-cached suffix length per request (default: 4096 = 4K)")
    parser.add_argument(
        "--chunksize",
        "--chunk_size",
        "--chunk-size",
        "--prefill_batch_size",
        dest="chunksize",
        default=4096,
        type=int,
        help="Per-DP-rank prefill chunk size in tokens/step (default: 4096)",
    )
    parser.add_argument("--max_model_len", default=None, type=int)
    parser.add_argument(
        "--mem_fraction_static",
        "--mem-fraction-static",
        dest="mem_fraction_static",
        default=float(os.environ.get("MEM_FRACTION_STATIC", "0.90")),
        type=float,
        help="Static HBM fraction for weights + redundant experts + KV cache (default: 0.90; also reads MEM_FRACTION_STATIC)",
    )
    parser.add_argument(
        "--max_total_tokens",
        "--max-total-tokens",
        dest="max_total_tokens",
        default=None,
        type=int,
        help="Optional explicit KV pool token cap; unset lets SGLang size KV pool directly from --mem-fraction-static",
    )

    # YoCo / SWA bounded replay: 0 -> off, bare flag or >0 -> bounded replay
    parser.add_argument("--yoco_clip", nargs="?", const=140, default=140, type=int)

    # SGLang / CANN 9.3 knobs & output (default: 32 redundant experts + dynamic EPLB enabled)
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
        help="Enable sglang_kelon Ascend DeepMegaMoE (fused_op + deepgemm for both prefill/decode; default: False, toggle with --enable-deepmegamoe / --no-enable-deepmegamoe)",
    )
    parser.add_argument(
        "--num_redundant_experts",
        "--ep-num-redundant-experts",
        dest="num_redundant_experts",
        default=int(os.environ.get("DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS", "32")),
        type=int,
        help="Number of redundant routed experts across EP (default: 32)",
    )
    parser.add_argument(
        "--enable_eplb",
        "--enable-eplb",
        dest="enable_eplb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable dynamic EPLB (--enable-eplb --ep-dispatch-algorithm dynamic; default: True)",
    )
    parser.add_argument("--eplb_rebalance_iters", "--eplb-rebalance-iters", dest="eplb_rebalance_iters", default=None, type=int)
    parser.add_argument(
        "--engram_offload",
        "--engram-offload",
        dest="engram_offload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Offload DeepSeek-V4.1 Engram tables to host CPU memory (--engram-config '{\"placement\":\"cpu\"}'; default: True)",
    )
    parser.add_argument("--engram_config", "--engram-config", dest="engram_config", default=None, help="Optional raw JSON for --engram-config")
    parser.add_argument("--force_load_balance", action="store_true", help="Align with DeepInfer DEEPINFER_FORCE_LOAD_BALANCE=1")
    parser.add_argument("--enable_decode_graph", action="store_true")
    parser.add_argument("--affinity", default="local12" if os.environ.get("P8_CPU_LAYOUT") else "default", choices=["default", "local12"])
    parser.add_argument("--profile_memory", action="store_true")
    parser.add_argument("--tracing_path", default=Path("tracing"), type=Path, metavar="DIR")
    parser.add_argument("--result_jsonl", default=None, type=Path, metavar="FILE")
    parser.add_argument("--check", action="store_true", help="Dry-run config resolution without starting NPU workers")
    parser.add_argument("extra_argv", nargs=argparse.REMAINDER)
    return parser


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def _eplb_tick(engine: DirectEngine) -> int | None:
    runner = getattr(getattr(engine.scheduler, "tp_worker", None), "model_runner", None)
    mgr = getattr(runner, "eplb_manager", None)
    if mgr is None:
        return None
    for attr in ("rebalance_count", "num_rebalances", "_iter_count"):
        if isinstance(val := getattr(mgr, attr, None), int):
            return val
    return None


def main_worker(engine: DirectEngine, *, cfg: dict[str, Any]) -> None:
    import torch.distributed as dist
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.sampling.sampling_params import SamplingParams

    s = engine.scheduler
    tp_rank, dp_rank, cp_size = engine.tp_rank, engine.dp_rank, engine.cp_size
    cpu_group = get_parallel().tp_group.cpu_group

    cached_tokens: int = cfg["cached_tokens"]
    non_cached_tokens: int = cfg["non_cached_tokens"]
    full_prefill_tokens: int = cfg["full_prefill_tokens"]
    decode_num_requests: int = cfg["decode_num_requests"]
    batch_num_requests: int = cfg["batch_num_requests"]
    max_tokens: int = cfg["max_tokens"]
    nextn: int = cfg["nextn"]
    profiling_enabled: bool = cfg["profile"]

    prefill_warmup_steps: int = cfg["prefill_warmup_steps"]
    prefill_measure_steps: int = cfg["prefill_measure_steps"]
    prefill_profile_steps: int = cfg["prefill_profile_steps"]
    decode_warmup_steps: int = cfg["decode_warmup_steps"]
    decode_measure_steps: int = cfg["decode_measure_steps"]
    decode_profile_steps: int = cfg["decode_profile_steps"]

    assert s.chunked_prefill_size == full_prefill_tokens, (
        f"Resolved chunked_prefill_size={s.chunked_prefill_size} != {full_prefill_tokens}"
    )
    assert s.max_running_requests >= max(1, decode_num_requests), (
        f"Resolved per-rank max_running_requests={s.max_running_requests} < decode_num_requests={decode_num_requests}"
    )

    sampling_params = SamplingParams(
        max_new_tokens=max_tokens,
        temperature=0.0 if cfg["moe_provider"] in ("deepgemm", "deepmegamoe") else 0.3,
        top_p=0.95,
        ignore_eos=True,
    )
    sampling_params.normalize(s.tokenizer)
    prefill_only_sampling_params = SamplingParams(max_new_tokens=1, temperature=0.0, ignore_eos=True)
    prefill_only_sampling_params.normalize(s.tokenizer)

    num_prefill_only = batch_num_requests - decode_num_requests

    def params_for_request(index: int) -> SamplingParams:
        # prefill-only 请求前置：跑完首 token 立即退场释放 KV；最后 decode_num_requests 条齐步转入 Decode
        return sampling_params if index >= num_prefill_only else prefill_only_sampling_params

    rng = random.Random(f"82719:{dp_rank}")
    shared_prefix = array("q", rng.choices(range(TOKEN_LOW, TOKEN_HIGH), k=cached_tokens))

    def enqueue(rid: str, token_ids: array, params: SamplingParams) -> None:
        s.handle_generate_request(
            TokenizedGenerateReqInput(
                rid=rid,
                input_text=None,
                input_ids=token_ids,
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=params,
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
                routed_dp_rank=dp_rank,
            )
        )

    def prefill_cached_prefix() -> None:
        t0 = time.perf_counter()
        prime_chunk = min(full_prefill_tokens, 4096)
        if tp_rank == 0:
            print(
                f"[1/3] Priming shared prefix ({cached_tokens} tokens, prime_chunk={prime_chunk}; "
                "first run includes Triton/CANN JIT compile)...",
                flush=True,
            )
        s.chunked_prefill_size = prime_chunk
        try:
            enqueue(f"_prime_{dp_rank}", shared_prefix + array("q", [TOKEN_HIGH]), prefill_only_sampling_params)
            step_idx = 0
            while engine.has_pending_prefill():
                engine.step()
                step_idx += 1
                if tp_rank == 0 and (step_idx == 1 or step_idx % 8 == 0):
                    print(f"  priming step {step_idx} ({time.perf_counter() - t0:.1f}s)", flush=True)
            engine.flush_inflight()
        finally:
            s.chunked_prefill_size = full_prefill_tokens
        s.device_module.empty_cache()
        dist.barrier(group=cpu_group)
        if tp_rank == 0:
            print(f"[1/3] Shared prefix primed in {time.perf_counter() - t0:.1f}s ({step_idx} steps).", flush=True)

    def add_requests(request_count: int) -> None:
        """一次性无间隔注入全部压测请求，彻底消除客户端分批发送阻塞。"""
        for i in range(request_count):
            ids = shared_prefix + array("q", [TOKEN_HIGH + 1 + i])
            if non_cached_tokens > 1:
                ids.extend(rng.choices(range(TOKEN_LOW, TOKEN_HIGH), k=non_cached_tokens - 1))
            enqueue(f"_bench_{dp_rank}_{i}", ids, params_for_request(i))

    def add_benchmark_batch() -> None:
        if cached_tokens > 0:
            prefill_cached_prefix()
        add_requests(batch_num_requests)
        dist.barrier(group=cpu_group)

    remaining_tokens = batch_num_requests * non_cached_tokens
    req_start_ts: dict[str, float] = {}
    req_progressed: dict[str, int] = {}
    last_prefill_end_ts: float | None = None
    stable_prefill: deque[tuple[int, float, bool, list[float]]] = deque(maxlen=prefill_measure_steps + 1)
    stable_decode: deque[tuple[float, bool]] = deque(maxlen=decode_measure_steps + 1)

    def measure_prefill() -> dict[str, float]:
        clean = [(toks, ts - prev[1], ttfts) for prev, (toks, ts, flushed, ttfts) in pairwise(stable_prefill) if not flushed]
        if not clean:
            return {}
        window_tokens = sum(toks for toks, _, _ in clean)
        window_seconds = sum(dt for _, dt, _ in clean)
        step_ms_list = [dt * 1000.0 for _, dt, _ in clean]
        ttft_ms_list = [x for _, _, ttfts in clean for x in ttfts]
        if not ttft_ms_list:
            chunks_per_req = non_cached_tokens / min(full_prefill_tokens, non_cached_tokens)
            ttft_ms_list = [ms * chunks_per_req for ms in step_ms_list]

        input_tps_per_npu = window_tokens / window_seconds / cp_size
        input_tps_total = input_tps_per_npu * cfg["ep_size"]
        ctx_scale = (cached_tokens + non_cached_tokens) / non_cached_tokens
        return {
            "prefill_window_steps": len(clean),
            "prefill_window_tokens": window_tokens,
            "prefill_window_seconds": window_seconds,
            "prefill_tokens_per_s_per_gpu": input_tps_per_npu,
            "prefill_input_tps_per_npu": input_tps_per_npu,
            "prefill_input_tps_total": input_tps_total,
            "prefill_total_ctx_tps_per_npu": input_tps_per_npu * ctx_scale,
            "prefill_total_ctx_tps_total": input_tps_total * ctx_scale,
            "prefill_step_avg_ms": (window_seconds / len(clean)) * 1000.0,
            "prefill_step_p50_ms": _percentile(step_ms_list, 0.50),
            "prefill_step_max_ms": max(step_ms_list),
            "prefill_ttft_count": len(ttft_ms_list),
            "prefill_ttft_avg_ms": sum(ttft_ms_list) / len(ttft_ms_list),
            "prefill_ttft_p50_ms": _percentile(ttft_ms_list, 0.50),
            "prefill_ttft_p99_ms": _percentile(ttft_ms_list, 0.99),
            "prefill_ttft_max_ms": max(ttft_ms_list),
        }

    def measure_decode() -> dict[str, float]:
        clean = [ts - prev[0] for prev, (ts, flushed) in pairwise(stable_decode) if not flushed]
        if not clean:
            return {}
        avg_sps = len(clean) / sum(clean)
        tps_per_npu = avg_sps * decode_num_requests * (nextn + 1) / cp_size
        return {
            "decode_window_steps": len(clean),
            "decode_avg_sps": avg_sps,
            "decode_max_step_ms": max(clean) * 1000.0,
            "decode_tokens_per_s_per_gpu": tps_per_npu,
            "decode_output_tps_per_npu": tps_per_npu,
            "decode_output_tps_total": tps_per_npu * cfg["ep_size"],
        }

    def run_stable_prefill_step(*, measure: bool) -> int:
        nonlocal remaining_tokens, last_prefill_end_ts
        step_start_ts = last_prefill_end_ts if last_prefill_end_ts is not None else time.perf_counter()
        tick_before = _eplb_tick(engine) if measure else None
        batch, processed = engine.step()
        step_end_ts = time.perf_counter()
        last_prefill_end_ts = step_end_ts
        assert batch.forward_mode.is_extend() and not batch.forward_mode.is_mixed() and processed > 0
        remaining_tokens -= processed

        completed_ttfts_ms: list[float] = []
        for req, ext_len in zip(batch.reqs, batch.extend_lens):
            t_first = req_start_ts.setdefault(req.rid, step_start_ts)
            prog = req_progressed.get(req.rid, 0) + int(ext_len)
            req_progressed[req.rid] = prog
            if prog >= non_cached_tokens:
                completed_ttfts_ms.append((step_end_ts - t_first) * 1000.0)
                req_start_ts.pop(req.rid, None)
                req_progressed.pop(req.rid, None)

        if measure:
            tick_after = _eplb_tick(engine)
            flushed = tick_before is not None and tick_after is not None and tick_after != tick_before
            stable_prefill.append((processed, step_end_ts, flushed, completed_ttfts_ms))
        return processed

    def run_decode_step(*, measure: bool) -> None:
        tick_before = _eplb_tick(engine) if measure else None
        batch, _ = engine.step()
        assert batch.forward_mode.is_decode()
        if measure:
            tick_after = _eplb_tick(engine)
            flushed = tick_before is not None and tick_after is not None and tick_after != tick_before
            stable_decode.append((time.perf_counter(), flushed))

    engine.set_log_enabled(False)
    add_benchmark_batch()
    gc.collect()
    gc.freeze()

    try:
        if tp_rank == 0:
            print(
                f"[2/3] Running prefill benchmark ({batch_num_requests} reqs × {non_cached_tokens} new tokens, "
                f"chunk={full_prefill_tokens})...",
                flush=True,
            )
        for _ in range(prefill_warmup_steps):
            run_stable_prefill_step(measure=False)
        engine.set_log_enabled(True)

        if profiling_enabled:
            from torch_npu import profiler as nprof

            profile_supply_chunks = 2 * prefill_profile_steps + 1
            while remaining_tokens >= (profile_supply_chunks + prefill_measure_steps + 1) * full_prefill_tokens:
                run_stable_prefill_step(measure=False)
            engine.set_log_enabled(False)
            while remaining_tokens >= profile_supply_chunks * full_prefill_tokens:
                run_stable_prefill_step(measure=True)

            assert remaining_tokens >= prefill_profile_steps * full_prefill_tokens
            engine.flush_inflight()
            trace_dir = Path(cfg["tracing_path"]) / cfg["trace_stem"] / "prefill" / f"rank-{tp_rank}"
            with nprof.profile(
                activities=[nprof.ProfilerActivity.CPU, nprof.ProfilerActivity.NPU],
                record_shapes=False,
                with_stack=False,
                profile_memory=cfg["profile_memory"],
                experimental_config=nprof._ExperimentalConfig(profiler_level=nprof.ProfilerLevel.Level1),
                on_trace_ready=nprof.tensorboard_trace_handler(str(trace_dir)),
            ):
                for _ in range(prefill_profile_steps):
                    processed = run_stable_prefill_step(measure=False)
                    assert processed == full_prefill_tokens
                s.device_module.synchronize()
            while remaining_tokens > 0:
                run_stable_prefill_step(measure=False)
        else:
            while remaining_tokens >= (prefill_measure_steps + 2) * full_prefill_tokens:
                run_stable_prefill_step(measure=False)
            engine.set_log_enabled(False)
            while remaining_tokens >= full_prefill_tokens:
                run_stable_prefill_step(measure=True)
            while remaining_tokens > 0:
                run_stable_prefill_step(measure=False)

        assert remaining_tokens == 0, f"Unexpected remaining prefill tokens: {remaining_tokens}"

        if decode_num_requests > 0:
            engine.flush_inflight()
            s.device_module.empty_cache()
            if tp_rank == 0:
                print(
                    f"[3/3] Running decode benchmark (bs={decode_num_requests}, warmup={decode_warmup_steps}, "
                    f"measure={decode_measure_steps})...",
                    flush=True,
                )
            for _ in range(decode_warmup_steps):
                if not engine.has_unfinished_requests():
                    break
                run_decode_step(measure=False)
            engine.set_log_enabled(True)
            for _ in range(decode_measure_steps):
                if not engine.has_unfinished_requests():
                    break
                run_decode_step(measure=False)
            engine.set_log_enabled(False)
            while len(stable_decode) < stable_decode.maxlen and engine.has_unfinished_requests():
                run_decode_step(measure=True)

            if profiling_enabled:
                from torch_npu import profiler as nprof

                engine.flush_inflight()
                trace_dir = Path(cfg["tracing_path"]) / cfg["trace_stem"] / "decode" / f"rank-{tp_rank}"
                with nprof.profile(
                    activities=[nprof.ProfilerActivity.CPU, nprof.ProfilerActivity.NPU],
                    record_shapes=False,
                    with_stack=False,
                    profile_memory=cfg["profile_memory"],
                    experimental_config=nprof._ExperimentalConfig(profiler_level=nprof.ProfilerLevel.Level1),
                    on_trace_ready=nprof.tensorboard_trace_handler(str(trace_dir)),
                ):
                    for _ in range(decode_profile_steps + 2):
                        run_decode_step(measure=False)
                    s.device_module.synchronize()

        engine.flush_inflight()
        dist.barrier(group=cpu_group)
    finally:
        gc.unfreeze()

    if tp_rank == 0:
        hf_text_cfg = s.model_config.hf_text_config
        benchmark_config = {
            **cfg["cli_summary"],
            "ep_size": cfg["ep_size"],
            "dp_size": cfg["dp_size"],
            "attn_dp_size": cfg["dp_size"],
            "enable_dp_attention": cfg["enable_dp_attention"],
            "num_routed_experts": getattr(hf_text_cfg, "n_routed_experts", 0),
            "num_extra_experts": cfg["num_extra_experts"],
            "cached_tokens": cached_tokens,
            "prefill_num_requests": cfg["prefill_num_requests"],
            "batch_num_requests": batch_num_requests,
            "max_tokens": max_tokens,
            "nextn": nextn,
            "mtp_varlen": 0,
            "zos": cfg["zos_enabled"],
            "profile": profiling_enabled,
        }
        prefill_metrics, decode_metrics = measure_prefill(), measure_decode()
        prefill_tps = f"{prefill_metrics['prefill_tokens_per_s_per_gpu']:.1f} tokens/s/NPU" if prefill_metrics else "N/A"
        decode_tps = (
            f"avg_SPS={decode_metrics['decode_avg_sps']:.3f} steps/s, "
            f"throughput={decode_metrics['decode_tokens_per_s_per_gpu']:.1f} tokens/s/NPU, "
            f"max_step={decode_metrics['decode_max_step_ms']:.2f}ms"
            if decode_metrics
            else "avg_SPS=N/A"
        )
        total_len = cached_tokens + non_cached_tokens
        lines = [
            "",
            "=" * 76,
            " SGLang Direct Benchmark Summary",
            "-" * 76,
            f" Topology & MoE : EP={cfg['ep_size']}, Attn-DP={cfg['dp_size']}, CP={cfg['cli_summary']['cp']} "
            f"| MoE={cfg['moe_provider']}({cfg['cli_summary']['moe_prefill_mode']}), "
            f"deepmegamoe={cfg['cli_summary']['enable_deepmegamoe']} | ZOS={cfg['zos_enabled']}",
            f" EPLB & Experts : enable_eplb={cfg['cli_summary']['enable_eplb']} "
            f"({'dynamic' if cfg['cli_summary']['enable_eplb'] else 'static'}), "
            f"redundant_experts={cfg['num_extra_experts']}, force_lb={cfg['cli_summary']['force_load_balance']}",
            f" Memory & Chunk : mem_fraction_static={cfg['cli_summary']['mem_fraction_static']}, "
            f"engram_offload={cfg['cli_summary']['engram_offload']} "
            f"| chunksize={full_prefill_tokens} tokens/step/NPU (yoco_clip={cfg['cli_summary']['yoco_clip']})",
            f" Sequence Shape : total={total_len} ({total_len // 1024}K) = "
            f"hit {cached_tokens} ({cached_tokens // 1024}K) + miss {non_cached_tokens} ({non_cached_tokens // 1024}K)",
        ]
        if prefill_metrics:
            lines += [
                "-" * 76,
                f" [纯 Prefill 核心结果] (测量窗口={prefill_metrics['prefill_window_steps']} steps, "
                f"每卡实算={prefill_metrics['prefill_window_tokens']} tokens)",
                f"   ★ 输入吞吐 (Input Throughput, 未命中 {non_cached_tokens // 1024}K 实算口径, 对标 DeepInfer):",
                f"     - 单卡输入吞吐 (Per NPU)   : {prefill_metrics['prefill_input_tps_per_npu']:10.1f} tokens/s/NPU",
                f"     - {cfg['ep_size']}卡总输入吞吐 (Total)    : {prefill_metrics['prefill_input_tps_total']:10.1f} tokens/s",
                f"   ☆ 等效全长吞吐 (含 {cached_tokens // 1024}K 缓存命中, 共 {total_len // 1024}K/req):",
                f"     - 单卡等效吞吐 (Per NPU)   : {prefill_metrics['prefill_total_ctx_tps_per_npu']:10.1f} tokens/s/NPU",
                f"     - {cfg['ep_size']}卡总等效吞吐 (Total)    : {prefill_metrics['prefill_total_ctx_tps_total']:10.1f} tokens/s",
                "   ★ 首字延迟 TTFT (无排队纯执行耗时):",
                f"     - TTFT Avg / P50           : {prefill_metrics['prefill_ttft_avg_ms']:10.2f} ms / {prefill_metrics['prefill_ttft_p50_ms']:.2f} ms",
                f"     - TTFT P99 / Max           : {prefill_metrics['prefill_ttft_p99_ms']:10.2f} ms / {prefill_metrics['prefill_ttft_max_ms']:.2f} ms",
                "   Step 单步耗时:",
                f"     - Step Avg / P50 / Max     : {prefill_metrics['prefill_step_avg_ms']:10.2f} ms / "
                f"{prefill_metrics['prefill_step_p50_ms']:.2f} ms / {prefill_metrics['prefill_step_max_ms']:.2f} ms",
            ]
        if decode_metrics:
            lines += [
                "-" * 76,
                f" [Decode Results] (bs={decode_num_requests}, window={decode_metrics['decode_window_steps']} steps)",
                f"   Output Throughput Per NPU   : {decode_metrics['decode_output_tps_per_npu']:10.1f} tokens/s/NPU",
                f"   Output Throughput {cfg['ep_size']}-NPU Sum : {decode_metrics['decode_output_tps_total']:10.1f} tokens/s",
                f"   Step Speed / Max Step       : {decode_metrics['decode_avg_sps']:.3f} steps/s "
                f"(max_step={decode_metrics['decode_max_step_ms']:.2f} ms)",
            ]
        lines.append("=" * 76)
        print("\n".join(lines), flush=True)
        print("Benchmark config: " + ", ".join(f"{k}={v}" for k, v in benchmark_config.items()), flush=True)
        print(f"Benchmark throughput: prefill throughput={prefill_tps}, decode {decode_tps}", flush=True)
        if cfg["result_jsonl"] is not None:
            out_path = Path(cfg["result_jsonl"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(benchmark_config | prefill_metrics | decode_metrics, default=str) + "\n")
            print(f"Benchmark result appended to {out_path.resolve()}", flush=True)


def main() -> None:
    args = build_parser().parse_args()
    extra_argv = args.extra_argv[1:] if args.extra_argv[:1] == ["--"] else args.extra_argv
    profiling_enabled = bool(int(os.environ.get("PROFILE", "0")))

    # ================= 并行拓扑 =================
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
    cards_per_dp_group = ep_size // dp_size

    effective_moe_provider = "deepmegamoe" if args.enable_deepmegamoe else args.moe_provider
    decode_num_requests = (
        (0 if effective_moe_provider == "deepgemm" else 64)
        if args.decode_num_requests is None
        else args.decode_num_requests
    )

    # ================= prompt 形状 =================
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
    full_prefill_tokens = args.chunksize // cp_alignment * cp_alignment
    assert full_prefill_tokens >= PAGE_SIZE
    assert args.yoco_clip >= 0
    yoco_mode = "off" if args.yoco_clip == 0 else "compact"

    # ================= Benchmark configs（对齐 DeepInfer） =================
    prefill_warmup_steps = 5
    prefill_measure_steps = 10
    prefill_profile_steps = 2
    prefill_total_steps = prefill_warmup_steps + 2 * (prefill_measure_steps + 1) + (2 * prefill_profile_steps if profiling_enabled else 0)

    decode_warmup_steps = 50
    decode_measure_steps = 60
    decode_profile_steps = 3
    decode_total_steps = decode_warmup_steps + 2 * (decode_measure_steps + 1) + (2 * (decode_profile_steps + 2) if profiling_enabled else 0)

    prefill_num_requests = min(
        (prefill_total_steps * full_prefill_tokens + args.non_cached_tokens - 1) // args.non_cached_tokens,
        512,
    )
    batch_num_requests = max(prefill_num_requests, decode_num_requests)

    total_non_cached_tokens = batch_num_requests * args.non_cached_tokens
    min_prefill_steps = prefill_warmup_steps + (2 * prefill_profile_steps if profiling_enabled else 0)
    assert total_non_cached_tokens >= min_prefill_steps * full_prefill_tokens, (
        f"prefill 总量 {total_non_cached_tokens} tokens 不足 {min_prefill_steps} 个满 chunk；"
        "请增大 --non_cached_tokens / --decode_num_requests 或设置 PROFILE=0"
    )
    if total_non_cached_tokens < prefill_total_steps * full_prefill_tokens:
        print(
            f"WARNING: prefill 总量 {total_non_cached_tokens} tokens 小于稳态计划的 "
            f"{prefill_total_steps} 个满 chunk（{prefill_total_steps * full_prefill_tokens} tokens）"
        )

    nextn = int(os.environ.get("DEEPINFER_USE_NEXTN_DECODE", "0"))
    num_extra_experts = args.num_redundant_experts
    # 默认对齐 DeepInfer ZOS=1 开启 Overlap Scheduling，可通过 SGLANG_ZERO_OVERHEAD_SCHEDULING=0 关闭
    zos_req = bool(int(os.environ.get("SGLANG_ZERO_OVERHEAD_SCHEDULING", os.environ.get("DEEPINFER_ZERO_OVERHEAD_SCHEDULING", "1"))))
    max_tokens = (decode_total_steps + 16) * (nextn + 1) if decode_num_requests > 0 else 1

    setup_common_env(
        force_load_balance=args.force_load_balance,
        affinity=args.affinity,
        sglang_path=args.sglang_path,
    )
    server_args, resolved = create_server_args(
        args.model_name,
        ep_size=ep_size,
        cp_size=cp_size,
        dp_size=dp_size,
        max_num_seqs=decode_num_requests,
        max_num_batched_tokens=full_prefill_tokens,
        context_length=args.context_length,
        non_cached_tokens=args.non_cached_tokens,
        max_tokens=max_tokens,
        max_model_len=args.max_model_len,
        mem_fraction_static=args.mem_fraction_static,
        max_total_tokens=args.max_total_tokens,
        yoco_clip=args.yoco_clip,
        moe_provider=effective_moe_provider,
        enable_deepmegamoe=args.enable_deepmegamoe,
        num_extra_experts=num_extra_experts,
        enable_eplb=args.enable_eplb,
        engram_offload=args.engram_offload,
        engram_config=args.engram_config,
        eplb_rebalance_iters=args.eplb_rebalance_iters,
        nextn=nextn,
        zos_enabled=zos_req,
        enable_decode_graph=args.enable_decode_graph,
        extra_argv=extra_argv,
    )

    trace_stem = (
        f"{Path(server_args.model_path).name}-ep{ep_size}-dp{dp_size}-cp{cp_size}"
        f"-{resolved['moe_prefill_mode']}-chunk{full_prefill_tokens}-noncached{args.non_cached_tokens}"
        f"-input{args.context_length}-bs{decode_num_requests}"
        f"-nextn{nextn}-zos{int(resolved['zos_enabled'])}-yoco-{yoco_mode}{args.yoco_clip}"
    )

    cfg = {
        "ep_size": ep_size,
        "dp_size": dp_size,
        "enable_dp_attention": resolved["enable_dp_attention"],
        "cached_tokens": cached_tokens,
        "non_cached_tokens": args.non_cached_tokens,
        "full_prefill_tokens": full_prefill_tokens,
        "decode_num_requests": decode_num_requests,
        "prefill_num_requests": prefill_num_requests,
        "batch_num_requests": batch_num_requests,
        "max_tokens": max_tokens,
        "nextn": nextn,
        "moe_provider": effective_moe_provider,
        "num_extra_experts": num_extra_experts,
        "zos_enabled": resolved["zos_enabled"],
        "profile": profiling_enabled,
        "profile_memory": args.profile_memory,
        "tracing_path": str(args.tracing_path),
        "trace_stem": trace_stem,
        "result_jsonl": str(args.result_jsonl) if args.result_jsonl else None,
        "prefill_warmup_steps": prefill_warmup_steps,
        "prefill_measure_steps": prefill_measure_steps,
        "prefill_profile_steps": prefill_profile_steps,
        "decode_warmup_steps": decode_warmup_steps,
        "decode_measure_steps": decode_measure_steps,
        "decode_profile_steps": decode_profile_steps,
        "cli_summary": {
            "model_name": args.model_name,
            "cp": cp_size,
            "context_length": args.context_length,
            "chunksize": args.chunksize,
            "non_cached_tokens": args.non_cached_tokens,
            "decode_num_requests": decode_num_requests,
            "mem_fraction_static": args.mem_fraction_static,
            "yoco_clip": args.yoco_clip,
            "moe_provider": effective_moe_provider,
            "moe_prefill_mode": resolved["moe_prefill_mode"],
            "enable_deepmegamoe": resolved["effective_deepmegamoe"],
            "force_load_balance": args.force_load_balance,
            "enable_eplb": resolved["effective_eplb"],
            "engram_offload": resolved["effective_engram_offload"],
        },
    }

    if args.check:
        print(
            json.dumps(
                {
                    "sglang_file": resolved["sglang_file"],
                    "cfg": cfg,
                    "engine_argv": resolved["engine_argv"],
                },
                indent=2,
            )
        )
        return

    print(
        f"sglang benchmark (sglang={resolved['sglang_file']}): "
        f"ep={ep_size}, attn_dp={dp_size} (dp_attn={resolved['enable_dp_attention']}), cp={cp_size}, "
        f"moe={effective_moe_provider}({resolved['moe_prefill_mode']}, deepmegamoe={resolved['effective_deepmegamoe']}), "
        f"eplb={resolved['effective_eplb']}(redundant={num_extra_experts}), "
        f"engram_offload={resolved['effective_engram_offload']}, mem_frac={args.mem_fraction_static}, "
        f"seq={args.context_length}(hit={cached_tokens}, miss={args.non_cached_tokens}), "
        f"zos={resolved['zos_enabled']}, yoco={yoco_mode}({args.yoco_clip}), "
        f"force_lb={args.force_load_balance}, profile={profiling_enabled}",
        flush=True,
    )
    if profiling_enabled:
        args.tracing_path.mkdir(parents=True, exist_ok=True)

    launch_dp(
        server_args,
        functools.partial(main_worker, cfg=cfg),
        ep_size=ep_size,
        cp_size=cards_per_dp_group,
        affinity=args.affinity,
    )


if __name__ == "__main__":
    main()
