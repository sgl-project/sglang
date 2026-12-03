"""Offline DeepSeek-V4.1 decode benchmark. Run with SGLang's Engine environment."""

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path


def measured_scheduler(*args, **kwargs):
    """Install the observer inside benchmark worker processes only."""
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
    from sglang.srt.runtime_context import get_parallel

    folder = Path(os.environ["DSV41_DECODE_RUN_DIR"])
    target = int(os.environ["DSV41_DECODE_BATCH"])
    original = Scheduler._on_step_processed
    samples = []
    finished_ids = set()
    batch_histogram = {}
    profile_steps = int(os.environ["DSV41_BENCH_PROFILE_STEPS"])
    profile_rank = int(os.environ["DSV41_BENCH_PROFILE_RANK"])
    skip = int(os.environ["DSV41_BENCH_PROFILE_SKIP"])
    launches = 0
    captured = 0
    profiler = None
    run_batch = Scheduler.run_batch

    def profile_batch(self, batch, *args, **kwargs):
        nonlocal launches, captured, profiler
        if captured == profile_steps or get_parallel().attn_dp_rank != profile_rank:
            return run_batch(self, batch, *args, **kwargs)
        full = (batch.forward_mode.is_decode() and len(batch.reqs) == target
                and all(req.rid.startswith("bench-") for req in batch.reqs))
        if not full and profiler is None:
            launches = 0
            return run_batch(self, batch, *args, **kwargs)
        if not full:
            profiler.stop()
            raise RuntimeError(f"Decode profile lost full batch after {captured}/{profile_steps} steps")
        launches += 1
        if launches <= skip:
            return run_batch(self, batch, *args, **kwargs)
        import torch_npu
        if profiler is None:
            output = folder / "profile" / f"dp{profile_rank}"
            output.mkdir(parents=True, exist_ok=True)
            torch_npu.npu.synchronize()
            p = torch_npu.profiler
            profiler = p.profile(
                activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
                record_shapes=True, on_trace_ready=p.tensorboard_trace_handler(str(output)),
                experimental_config=p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1),
            )
            profiler.start()
        result = run_batch(self, batch, *args, **kwargs)
        captured += 1
        if captured == profile_steps:
            torch_npu.npu.synchronize()
            profiler.stop()
            (folder / f"profile-dp{profile_rank}.done").write_text(str(captured))
        return result

    def observe(self, batch, result):
        original(self, batch, result)
        if not batch.forward_mode.is_decode() or not batch.reqs:
            return
        rank = get_parallel().attn_dp_rank
        # All timed requests have this prefix; the one-token cache seeds do not.
        if not batch.reqs[0].rid.startswith("bench-"):
            return
        size = len(batch.reqs)
        batch_histogram[size] = batch_histogram.get(size, 0) + 1
        finishing = [req.rid for req in batch.reqs if req.finished()]
        if finishing:
            finished_ids.update(finishing)
        elif size == target:
            now = time.perf_counter()
            lengths = [len(req.origin_input_ids) + len(req.output_ids) for req in batch.reqs]
            samples.append((batch.forward_iter, now, min(lengths), max(lengths)))
        if finishing and len(finished_ids) >= target:
            path = folder / f"rank-{rank}.json"
            pending = path.with_suffix(".partial")
            pending.write_text(json.dumps(samples))
            pending.replace(path)
            print(f"steady-decode DP{rank}: target_bs={target}, decode_bs_counts={batch_histogram}, eligible={len(samples)}", flush=True)

    Scheduler._on_step_processed = observe
    if profile_steps:
        Scheduler.run_batch = profile_batch
    run_scheduler_process(*args, **kwargs)


def summarize(traces, warmup, steps, batch, nextn, acceptance):
    # Rank-local clocks need no cross-host synchronization. Intersect scheduler
    # iteration numbers so a partial DP batch on any node invalidates that step.
    ranks = [{row[0]: row[1:] for row in trace} for trace in traces]
    common = sorted(set.intersection(*(set(rank) for rank in ranks)))
    consecutive = 0
    for index, iteration in enumerate(common):
        consecutive = consecutive + 1 if index and iteration == common[index - 1] + 1 else 1
        if consecutive >= warmup + steps + 1:
            start = iteration - steps
            break
    else:
        raise ValueError(f"No common steady window: eligible steps per rank = {[len(r) for r in ranks]}")
    seconds = [r[iteration][0] - r[start][0] for r in ranks]
    if min(seconds) <= 0:
        raise ValueError("Non-increasing completion timestamps")
    sps = steps / seconds[0]  # DeepInfer reports DP rank 0 normalized by CP (here CP=1).
    tau = 1 + nextn * acceptance
    return dict(
        first_iter=start, last_iter=iteration, decode_window_steps=steps,
        window_seconds_per_rank=seconds, decode_avg_sps=sps,
        start_context_range=[min(r[start][1] for r in ranks), max(r[start][2] for r in ranks)],
        decode_tokens_per_s_per_device=sps * batch * (1 + nextn),
        plot_tokens_per_s_per_device=sps * batch * tau,
        plot_tokens_per_s_per_user=sps * tau,
    )


async def workload(engine, args, dp, nextn, vocabulary):
    prefix_len = args.input_len - args.suffix_len
    limit = (args.warmup_steps + args.measure_steps + args.bench_profile_steps + 8) * (1 + nextn)
    sampling = dict(temperature=0.3, top_p=0.95, top_k=1024, ignore_eos=True)

    async def seed_rank(rank):
        rng = random.Random(args.bench_seed + rank)
        prefix = rng.choices(vocabulary, k=prefix_len)
        if prefix:
            seed_output = await engine.async_generate(
                input_ids=prefix, routed_dp_rank=rank,
                sampling_params={**sampling, "max_new_tokens": 1},
            )
            if seed_output["meta_info"]["finish_reason"]["type"] != "length":
                raise RuntimeError(f"Prefix seed failed on DP rank {rank}")
        return rng, prefix

    async def run_rank(rank, rng, prefix):
        requests = [prefix + rng.choices(vocabulary, k=args.suffix_len)
                    for _ in range(args.decode_batch_size_per_dp)]
        outputs = await engine.async_generate(
            input_ids=requests, routed_dp_rank=rank,
            rid=[f"bench-{rank}-{i}" for i in range(len(requests))],
            sampling_params={**sampling, "max_new_tokens": limit},
            return_logprob=True, top_logprobs_num=5,
        )
        for out in outputs if isinstance(outputs, list) else [outputs]:
            meta = out["meta_info"]
            if meta["finish_reason"]["type"] != "length" or meta.get("num_retractions", 0):
                raise RuntimeError(f"Invalid benchmark completion: {meta['finish_reason']}, "
                                   f"retractions={meta.get('num_retractions')}")

    seeds = await asyncio.gather(*(seed_rank(rank) for rank in range(dp)))
    await asyncio.gather(*(run_rank(rank, *seed) for rank, seed in enumerate(seeds)))


def main(argv=None):
    from sglang.benchmark.utils import get_tokenizer
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser(description=__doc__)
    ServerArgs.add_cli_args(parser)
    parser.add_argument("--decode-batch-size-per-dp", type=int, required=True)
    parser.add_argument("--input-len", type=int, default=131072)
    parser.add_argument("--suffix-len", type=int, default=4096)
    parser.add_argument("--warmup-steps", type=int, default=110)
    parser.add_argument("--measure-steps", type=int, default=60)
    parser.add_argument("--bench-profile-steps", type=int, default=0)
    parser.add_argument("--bench-profile-dp-rank", type=int, default=0)
    parser.add_argument("--assumed-acceptance", type=float, default=0.75)
    parser.add_argument("--bench-seed", type=int, default=42)
    parser.add_argument("--run-dir", type=Path, required=True, help="Fresh shared directory per launch")
    args = parser.parse_args(argv)
    if not (0 < args.suffix_len <= args.input_len and args.measure_steps > 0
            and args.warmup_steps >= 0 and args.decode_batch_size_per_dp > 0
            and 0 <= args.assumed_acceptance <= 1):
        parser.error("Invalid workload or measurement window")
    server = ServerArgs.from_cli_args(args)
    server.resolve_once()
    from sglang.srt.server_args import resolving_view
    cfg = resolving_view(server)
    dp = cfg.attn_dp_size
    if args.bench_profile_steps < 0 or not 0 <= args.bench_profile_dp_rank < dp:
        parser.error("Invalid benchmark profile step count or DP rank")
    if cfg.tp_size != dp or cfg.pp_size != 1 or cfg.attn_cp_size != 1:
        parser.error("Use attention DP=TP, CP=1 and PP=1 for the DeepInfer decode comparison")
    if cfg.speculative_algorithm not in (None, "DSPARK"):
        parser.error("Use DSPARK or disable speculative decoding")
    if cfg.max_running_requests and cfg.max_running_requests < dp * args.decode_batch_size_per_dp:
        parser.error("--max-running-requests must cover the requested batch across all DP ranks")
    nextn = cfg.speculative_num_draft_tokens - 1 if cfg.speculative_algorithm else 0
    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"launch-node-{cfg.node_rank}").touch(exist_ok=False)
    os.environ["DSV41_DECODE_RUN_DIR"] = str(folder)
    os.environ["DSV41_DECODE_BATCH"] = str(args.decode_batch_size_per_dp)
    os.environ["DSV41_BENCH_PROFILE_STEPS"] = str(args.bench_profile_steps)
    os.environ["DSV41_BENCH_PROFILE_RANK"] = str(args.bench_profile_dp_rank)
    os.environ["DSV41_BENCH_PROFILE_SKIP"] = str(args.warmup_steps + args.measure_steps + 1)
    os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"
    Engine.run_scheduler_process_func = staticmethod(measured_scheduler)
    engine = Engine(server_args=server)
    try:
        if cfg.node_rank:
            while not (folder / "finished").exists():
                time.sleep(1)
            return
        tokenizer = get_tokenizer(cfg.tokenizer_path or cfg.model_path)
        excluded = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)
        vocabulary = sorted(set(tokenizer.get_vocab().values()) - excluded)
        engine.loop.run_until_complete(workload(engine, args, dp, nextn, vocabulary))
        if args.bench_profile_steps and not (folder / f"profile-dp{args.bench_profile_dp_rank}.done").exists():
            raise RuntimeError("Requested full-batch NPU profile did not complete")
        paths = [folder / f"rank-{r}.json" for r in range(dp)]
        deadline = time.monotonic() + 30
        while missing := [p.name for p in paths if not p.is_file()]:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"No completed decode trace for {missing}; check the shared run directory")
            time.sleep(0.1)
        traces = [json.loads(path.read_text()) for path in paths]
        data = summarize(traces, args.warmup_steps, args.measure_steps,
                         args.decode_batch_size_per_dp, nextn, args.assumed_acceptance)
        data.update(input_len=args.input_len, suffix_len=args.suffix_len, dp=dp,
                    batch_per_dp=args.decode_batch_size_per_dp, nextn=nextn,
                    assumed_acceptance=args.assumed_acceptance)
        output = json.dumps(data, indent=2)
        (folder / "result.json").write_text(output)
        print(output, flush=True)
    finally:
        if cfg.node_rank == 0:
            (folder / "finished").touch()
        engine.shutdown()


if __name__ == "__main__":
    main()
