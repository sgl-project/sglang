"""Rebuild KV from a local step trace and run selected prefill or decode batches."""

from __future__ import annotations

import argparse
import os
import sys
from array import array
from dataclasses import dataclass

import msgspec

from sglang.srt.debug_utils.engine_step_trace import (
    execution_env,
    is_library_env_var,
    library_versions,
    resolved_settings,
    runtime_settings,
)
from sglang.srt.environ import EnvField, envs

_SAMPLING_DEFAULTS = {
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "repetition_penalty": 1,
    "min_new_tokens": 0,
    "logit_bias": None,
    "json_schema": None,
    "regex": None,
    "ebnf": None,
    "structural_tag": None,
    "watermark": None,
}


def records(path):
    """Match overlapping launches and results, including unfinished steps at EOF."""
    pending = {}
    with open(path, "rb") as f:
        for line in f:
            # A killed scheduler can leave a partial last line.
            if not line.endswith(b"\n"):
                break
            row = msgspec.json.decode(line)
            if "rids" in row and "tokens" not in row:
                pending[row["step"]] = row
            elif "tokens" in row and "rids" not in row:
                yield pending.pop(row["step"]) | row
            else:
                yield row
    for row in pending.values():
        yield row | {"tokens": None, "graph_size": None}


def _inspect(rows):
    last_completed = None
    unfinished = []
    for row in rows:
        if "step" not in row:
            continue
        if row["tokens"] is None:
            unfinished.append(row["step"])
        else:
            last_completed = row["step"]
    print(f"last_completed={last_completed} unfinished={unfinished}")


def _reproducible(params):
    return params["top_k"] == 1 or params["sampling_seed"] is not None


@dataclass
class ReplayStep:
    step: int
    mode: str
    rids: list[str]
    seq_lens: list[int]
    prefix_lens: list[int]
    graph_size: int | None
    tokens: list[int | None] | None
    # Steps share each request's history. seq_lens bounds the input to this step.
    requests: list[dict]
    source: ReplayStep | None = None

    def can_continue(self, previous):
        return (
            previous is not None
            and self.mode == previous.mode == "DECODE"
            and self.step == previous.step + 1
            and self.prefix_lens == previous.seq_lens
            and all(a is b for a, b in zip(self.requests, previous.requests))
        )


def _load_batch(row, requests, pending=None):
    if row["mode"] == "DECODE":
        row["prefix_lens"] = [n - 1 for n in row["seq_lens"]]
    elif row["mode"] != "EXTEND" or "prefix_lens" not in row:
        raise ValueError("Expected DECODE or an EXTEND step recorded with prefix_lens")

    batch = []
    source = None
    tokens = row["tokens"]
    for rid, length, prefix, token in zip(
        row["rids"],
        row["seq_lens"],
        row["prefix_lens"],
        tokens if tokens is not None else [None] * len(row["rids"]),
        strict=True,
    ):
        req = requests.get(rid)
        if req and "unsupported" in req:
            raise ValueError(f"Cannot replay {rid}: unsupported {req['unsupported']}")
        if req is None or (row["mode"] == "DECODE" and length <= req["prompt_len"]):
            raise ValueError(f"Incomplete token history for {rid}")
        available = len(req["input_ids"])
        if length > available:
            # Overlap can launch one more decode before committing the previous token.
            if (
                tokens is not None
                or pending is None
                or row["mode"] != "DECODE"
                or pending["step"] + 1 != row["step"]
                or prefix != available
                or (rid, prefix) not in zip(pending["rids"], pending["seq_lens"])
            ):
                raise ValueError(f"Step {row['step']}: missing input token for {rid}")
            if not _reproducible(req["sampling_params"]):
                raise ValueError(
                    f"Step {row['step']}: missing unseeded sample for {rid}"
                )
            if source is None:
                source = _load_batch(pending, requests)
            req["recover_at"] = prefix
        if not 0 <= prefix < length:
            raise ValueError(f"Invalid prefix length for {rid}: {prefix} of {length}")
        # Only an intermediate prefill chunk leaves part of the prompt unconsumed.
        middle = row["mode"] == "EXTEND" and length < req["prompt_len"]
        if (tokens is not None and (token is None) != middle) or (
            not middle and length < available
        ):
            raise ValueError(
                f"Missing committed token or inconsistent history for {rid}"
            )
        params = req["sampling_params"]
        if req["return_logprob"] or (params["beam_width"] or 1) > 1:
            raise ValueError("Replay does not support logprobs or beam search")
        for name, default in _SAMPLING_DEFAULTS.items():
            if params[name] != default:
                raise ValueError(f"Cannot replay {rid}: unsupported {name}")
        batch.append(req)
    return ReplayStep(**row, requests=batch, source=source)


def read_config(rows):
    config = next(rows, {})
    required = {"original", "launch_env", "versions", "resolved", "runtime"}
    if not required.issubset(config):
        raise ValueError(
            "Missing server configuration. Record a new trace before replay."
        )
    return config


def load_steps(rows, steps):
    """Build one token history per request and return steps in selection order."""
    wanted = set(steps)
    requests, selected = {}, {}
    pending = None
    for row in rows:
        if "rid" in row:
            if "input_ids" in row:
                row["input_ids"] = array("q", row["input_ids"])
                row["prompt_len"] = len(row["input_ids"])
            requests[row["rid"]] = row
            continue
        if row["step"] in wanted:
            selected[row["step"]] = _load_batch(row, requests, pending)
            wanted.remove(row["step"])
            if not wanted:
                break
        if row["tokens"] is None:
            pending = row
            continue
        for rid, token in zip(row["rids"], row["tokens"], strict=True):
            if token is not None and "input_ids" in requests.get(rid, {}):
                requests[rid]["input_ids"].append(token)
    if wanted:
        raise ValueError(f"No recorded steps for {sorted(wanted)}")
    plan = []
    for n in steps:
        source = selected[n].source
        if source is not None and (not plan or plan[-1].step != source.step):
            plan.append(source)
        plan.append(selected[n])
    return plan


def _check_settings(expected, actual):
    if expected != actual:
        changed = expected.keys() ^ actual.keys()
        changed.update(
            k for k in expected.keys() & actual.keys() if expected[k] != actual[k]
        )
        raise ValueError(f"Replay settings differ: {', '.join(sorted(changed))}")


def _replay_kwargs(config):
    # Resolution is not idempotent. Only pin the seed picked at startup.
    original = config["original"].copy()
    if original.get("random_seed") is None:
        original["random_seed"] = config["resolved"]["random_seed"]
    return original


def _replay_env(config):
    """Restore the recorded execution settings in the replay process only."""
    launch = config["launch_env"]
    env = os.environ.copy()
    for name in execution_env().keys() - launch.keys():
        del env[name]
    for name, value in launch.items():
        field = getattr(envs, name, None)
        if not is_library_env_var(name) and (
            not isinstance(field, EnvField) or field.secret
        ):
            raise ValueError(f"Cannot restore environment variable {name}")
        env[name] = value
    return env


def _load_scheduler(config):
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.managers.scheduler import Scheduler, resolve_spawn_dp_rank
    from sglang.srt.parser.template_detection import resolve_auto_parsers
    from sglang.srt.plugins import load_plugins
    from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank
    from sglang.srt.server_args import PortArgs, ServerArgs
    from sglang.srt.utils.foundry_adapter import activate_foundry

    # Follow Engine._launch_subprocesses up to scheduler launch.
    load_plugins()
    args = ServerArgs(**_replay_kwargs(config))
    args.resolve_once()
    _set_envs_and_config(args)
    args.check_server_args()
    resolve_auto_parsers(args)
    _check_settings(config["resolved"], resolved_settings(args, args.base_gpu_id))

    # Set up the single worker in this process without entering the event loop.
    ports = PortArgs.init_new(args)
    activate_foundry(args)
    publish(
        args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(args, tp_rank=0, pp_rank=0),
            dp_rank=resolve_spawn_dp_rank(None),
            gpu_id=args.base_gpu_id,
        ),
    )
    return Scheduler(args, ports)


def _prefill_batch(scheduler, reqs, chunked_req=None):
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    # Resume Scheduler._get_new_batch_prefill_raw after request selection.
    batch = ScheduleBatch.init_new(
        reqs,
        scheduler.req_to_token_pool,
        scheduler.token_to_kv_pool_allocator,
        scheduler.tree_cache,
        scheduler.model_config,
        scheduler.spec_algorithm,
        chunked_req=chunked_req,
    )
    batch.contains_last_prefill_chunk = len(reqs) != int(chunked_req is not None)
    batch.hisparse_coordinator = scheduler.hisparse_coordinator
    if (
        scheduler.enable_hierarchical_cache
        or scheduler.enable_unified_cache_external_linker
    ):
        batch.hicache_consumer_index = scheduler.tree_cache.ready_to_load_host_cache()
    batch.prepare_for_extend()
    scheduler.sampling_params_pool.admit(batch.reqs)
    if scheduler.tp_worker.model_runner.prefill_aware_swa:
        for req in reqs:
            req.kv.shield_window_prefill(req.extend_end)
    return batch


def _forward_batch(scheduler, batch):
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    batch = scheduler.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)
    scheduler._set_sampling_launch_state(batch)
    scheduler.resolve_forward_inputs(batch, None)
    return ForwardBatch.init_new(
        batch, scheduler.tp_worker.model_runner, return_hidden_states_before_norm=False
    )


def _prepare_batch(scheduler, step, batch):
    import torch

    from sglang.srt.managers.req import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    if batch is None:
        scheduler.req_to_token_pool.clear()
        scheduler.token_to_kv_pool_allocator.clear()
        reqs = []
        for row, prefix, length in zip(step.requests, step.prefix_lens, step.seq_lens):
            # Keep the entire prompt for a non-final chunk. Only the slice up
            # to extend_end is materialized by prepare_for_extend.
            end = prefix if step.mode == "DECODE" else max(length, row["prompt_len"])
            req = Req(
                rid=row["rid"],
                origin_input_text="",
                origin_input_ids=row["input_ids"][:end],
                sampling_params=SamplingParams(**row["sampling_params"]),
                filler_seed=row["filler_seed"],
            )
            req.logprob_start_len = -1
            req.init_next_round_input()
            req.extend_end = prefix
            reqs.append(req)

        warm = [req for req in reqs if req.extend_end]
        if warm:
            batch = _prefill_batch(scheduler, warm)
            scheduler.tp_worker.model_runner.forward(_forward_batch(scheduler, batch))

        if step.mode == "EXTEND":
            # The warmed requests keep their KV rows. Cold rows join them now.
            for req, end in zip(reqs, step.seq_lens):
                req.prefix_len = req.extend_end
                req.extend_end = end
            chunked_req = next((r for r in reqs if not r.extend_is_final), None)
            return _prefill_batch(scheduler, reqs, chunked_req)

    # Use the recorded token unless an interrupted step had to regenerate it.
    batch.input_ids = torch.tensor(
        [r["input_ids"][p] for r, p in zip(step.requests, step.prefix_lens)],
        device=batch.device,
    )
    batch.prepare_for_decode()
    return batch


def _check_inputs(step, fb):
    expected_ids, positions = [], []
    for req, start, end in zip(step.requests, step.prefix_lens, step.seq_lens):
        expected_ids.extend(req["input_ids"][start:end])
        positions.extend(range(start, end))
    if (
        fb.forward_mode.name != step.mode
        or fb.rids != step.rids
        or fb.seq_lens_cpu.tolist() != step.seq_lens
        or fb.input_ids.tolist() != expected_ids
        or fb.positions.tolist() != positions
        or (step.mode == "EXTEND" and fb.extend_prefix_lens_cpu != step.prefix_lens)
    ):
        raise ValueError(
            f"Step {step.step}: replay batch differs from the recorded inputs"
        )


def _run_target(worker, step, fb):
    _check_inputs(step, fb)
    result = worker.forward_batch_generation(batch=None, forward_batch=fb)
    actual = result.graph_size
    tokens = result.next_token_ids.reshape(-1).tolist()
    checked = 0
    if step.tokens is None:
        # A missing result also means the server's graph bucket is unknown.
        status = "NO_REFERENCE"
        for i, (req, length) in enumerate(zip(step.requests, step.seq_lens)):
            if req.get("recover_at") == length:
                # Replace only the missing input slot on each repeat.
                req["input_ids"][length : length + 1] = array("q", [tokens[i]])
    else:
        expected = step.graph_size
        if actual != expected or result.can_run_cuda_graph != (expected is not None):
            raise ValueError(
                f"Step {step.step}: expected graph size {expected}, got {actual}"
            )
        mismatched = False
        for i, (req, token) in enumerate(zip(step.requests, step.tokens)):
            if (
                fb.is_prefill_only
                or token is None
                or not _reproducible(req["sampling_params"])
            ):
                continue
            checked += 1
            if tokens[i] != token:
                mismatched = True
                print(
                    f"WARNING token mismatch step={step.step} rid={req['rid']} "
                    f"expected={token} actual={tokens[i]}",
                    file=sys.stderr,
                    flush=True,
                )
        status = "TOKEN_MATCH" if checked else "FORWARD_ONLY"
        if mismatched:
            status = "TOKEN_MISMATCH"
    print(
        f"{status} step={step.step} mode={step.mode} batch={len(step.rids)} "
        f"graph_size={actual} checked={checked}",
        flush=True,
    )
    return status


def _run_steps(config, steps, repeat):
    import torch

    from sglang.srt.distributed.parallel_state import (
        abort_distributed_environment,
        close_custom_all_reduce,
    )

    scheduler = _load_scheduler(config)
    try:
        _check_settings(config["runtime"], runtime_settings(scheduler))
        with torch.cuda.stream(scheduler.forward_stream):
            for _ in range(repeat):
                previous = batch = None
                for step in steps:
                    detail = (
                        f" using recomputed tokens from step {step.source.step}"
                        if step.source
                        else ""
                    )
                    print(f"Replaying step {step.step}{detail}", flush=True)
                    if not step.can_continue(previous):
                        batch = None
                    batch = _prepare_batch(scheduler, step, batch)
                    fb = _forward_batch(scheduler, batch)
                    _run_target(scheduler.tp_worker, step, fb)
                    previous = step
        # Graph release synchronizes the GPU. Skip it if a forward failed.
        scheduler.release_all_cuda_graphs()
    finally:
        if scheduler.async_d2h_worker is not None:
            scheduler.async_d2h_worker.shutdown()
        scheduler.release_host_resources()
        close_custom_all_reduce()
        abort_distributed_environment()


def _step_range(value):
    first, sep, last = value.partition("-")
    start, end = int(first), int(last if sep else first)
    if start > end:
        raise argparse.ArgumentTypeError(f"Invalid step range: {value}")
    return range(start, end + 1)


def _main(*, bootstrap=True):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--model-path", help="Require this recorded model path.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--inspect",
        action="store_true",
        help="Show the last completed step and unfinished launches without loading the model.",
    )
    selection.add_argument(
        "--steps",
        "--step",
        type=_step_range,
        nargs="+",
        help="Step IDs or inclusive ranges in replay order, e.g. 10 25 30-40.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Repeat the selection without reloading the model.",
    )
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    rows = records(args.trace)
    config = read_config(rows)
    if args.inspect:
        return _inspect(rows)
    if args.model_path and args.model_path != config["original"]["model_path"]:
        parser.error("--model-path differs from the recorded model")
    if bootstrap:
        env = _replay_env(config)
        if env != os.environ:
            # Keep the same PID under cuda-gdb. Restart only once, before
            # loading any steps, so import-time options take effect.
            entry = "from sglang.srt.debug_utils.replay_engine_step import _main; _main(bootstrap=False)"
            os.execve(sys.executable, [sys.executable, "-c", entry, *sys.argv[1:]], env)
    _check_settings(
        config["launch_env"] | config["versions"], execution_env() | library_versions()
    )
    steps = load_steps(rows, [n for group in args.steps for n in group])
    rows.close()

    import torch

    with torch.no_grad():
        _run_steps(config, steps, args.repeat)


if __name__ == "__main__":
    _main()
