"""Replay recorded batches from the earliest request of each selected step."""

from __future__ import annotations

import argparse
import os
import sys
from array import array
from collections import deque
from copy import copy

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
    """Yield steps in launch order, including unfinished steps at EOF."""
    pending = {}
    ordered = deque()
    with open(path, "rb") as f:
        for line in f:
            # A killed scheduler can leave a partial last line.
            if not line.endswith(b"\n"):
                break
            row = msgspec.json.decode(line)
            if "tokens" in row and "rids" not in row:
                pending.pop(row["step"]).update(row)
            else:
                if "rids" in row and "tokens" not in row:
                    pending[row["step"]] = row
                # A reused rid must not replace a request with a launch still in flight.
                ordered.append(row)
            while ordered and ("rids" not in ordered[0] or "tokens" in ordered[0]):
                yield ordered.popleft()
    for row in ordered:
        if "rids" in row and "tokens" not in row:
            row.update(tokens=None, graph_size=None)
        yield row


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


def _unsupported_reason(req):
    if "unsupported" in req:
        return req["unsupported"]
    if req["return_logprob"]:
        return "logprobs"
    params = req["sampling_params"]
    if (params["beam_width"] or 1) > 1:
        return "beam search"
    for name, default in _SAMPLING_DEFAULTS.items():
        if params[name] != default:
            return name
    return None


class ReplayStep(msgspec.Struct):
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
    is_target: bool = False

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
            raise ValueError(
                f"Step {row['step']}: cannot replay {rid}: unsupported {req['unsupported']}"
            )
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
                raise ValueError(
                    f"Step {row['step']}: missing input token for {rid} "
                    f"(seq_len={length}, history={available})"
                )
            if not _reproducible(req["sampling_params"]):
                raise ValueError(
                    f"Step {row['step']}: missing unseeded sample for {rid}"
                )
            if source is None:
                source = _load_batch(pending, requests)
            req["recover_at"] = prefix
        if not 0 <= prefix < length:
            raise ValueError(f"Invalid prefix length for {rid}: {prefix} of {length}")
        # Overlap can run an extra decode for a finished request without
        # committing a token. Its input history must still be complete.
        middle = row["mode"] == "EXTEND" and length < req["prompt_len"]
        if (not middle and length < available) or (
            row["mode"] == "EXTEND" and tokens is not None and (token is None) != middle
        ):
            raise ValueError(
                f"Step {row['step']}: inconsistent token history for {rid} "
                f"(seq_len={length}, history={available}). Check for a missing "
                "token or chunked prefill after retraction."
            )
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
            if reason := _unsupported_reason(row):
                row["unsupported"] = reason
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


def _walk_ids(rows, targets):
    """Find the first launch of each target request without retaining all batches."""
    wanted = set(targets)
    first, bounds = {}, {}
    unsupported = {}
    resume = warned = 0
    ids = []
    for row in rows:
        if "rid" in row:
            # A new request can reuse the ID of a completed request.
            first.pop(row["rid"], None)
            unsupported[row["rid"]] = _unsupported_reason(row)
            continue
        n = row["step"]
        for rid in row["rids"]:
            first.setdefault(rid, len(ids))
            if reason := unsupported.get(rid):
                if n in wanted:
                    raise ValueError(
                        f"Step {n}: cannot replay {rid}: unsupported {reason}"
                    )
                resume = len(ids) + 1
        ids.append(n)
        if n in wanted:
            start = min(first[rid] for rid in row["rids"])
            if start < resume and resume != warned:
                warned = resume
                print(
                    f"Step {n}: starting at step {ids[resume]} after unsupported "
                    f"batch {ids[resume - 1]}",
                    file=sys.stderr,
                )
            bounds[n] = max(start, resume), len(ids)
            wanted.remove(n)
            if not wanted:
                break
    if wanted:
        raise ValueError(f"No recorded steps for {sorted(wanted)}")

    # Share work for adjacent or overlapping selections in trace order. A repeated or
    # earlier target starts a fresh walk, preserving the CLI selection order.
    walks = []
    group_start = 0
    for n in targets:
        start, end = bounds[n]
        if walks and end <= walks[-1][1]:
            group_start = len(walks)
        while len(walks) > group_start and start <= walks[-1][1]:
            start = min(start, walks.pop()[0])
        walks.append((start, end))
    return [ids[start:end] for start, end in walks]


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


def _forward_batch(scheduler, batch):
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    batch = scheduler.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)
    scheduler._set_sampling_launch_state(batch)
    scheduler.resolve_forward_inputs(batch, None)
    return ForwardBatch.init_new(
        batch, scheduler.tp_worker.model_runner, return_hidden_states_before_norm=False
    )


def _fill_prefix(scheduler, row, prefix, length, decode):
    """Build only the prefix that predates this request's first recorded batch."""
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.common import checkpoint_kv_cache, match_kv_cache
    from sglang.srt.mem_cache.prefill_match import PrefixMatchMode
    from sglang.srt.sampling.sampling_params import SamplingParams

    # Keep the whole prompt across recorded prefill chunks.
    end = prefix if decode else max(length, row["prompt_len"])
    req = Req(
        rid=row["rid"],
        origin_input_text="",
        origin_input_ids=row["input_ids"][:end],
        sampling_params=SamplingParams(**row["sampling_params"]),
        filler_seed=row["filler_seed"],
    )
    req.logprob_start_len = -1
    req.init_next_round_input()

    # A decode needs at least one prefill token to acquire a row and a batch.
    tree = scheduler.tree_cache
    hit = match_kv_cache(
        req,
        tree,
        match_mode=PrefixMatchMode.PREFILL,
        max_prefix_len=prefix - 1 if decode else prefix,
    )
    if hit.cache_protected_len is None:
        req.kv.protect_prefix(req.prefix_len)
    req.lock = tree.lock(req.last_node)

    limit = scheduler.max_prefill_tokens
    limit = min(scheduler.chunked_prefill_size or limit, limit)
    chunk = limit - limit % scheduler.page_size
    batch = None
    while req.prefix_len < prefix:
        if chunk <= 0:
            raise ValueError("Replay prefill limit is smaller than one KV page")
        req.extend_end = min(req.prefix_len + chunk, prefix)
        batch = scheduler._prepare_prefill_batch(
            [req], None if req.extend_is_final else req
        )
        scheduler.tp_worker.model_runner.forward(_forward_batch(scheduler, batch))
        checkpoint_kv_cache(req, tree)
    return req, batch


def _merge_decode_rows(rows):
    """Keep the running batch and append completed prefills in launch order."""
    batch = None
    i = 0
    while i < len(rows):
        source, index = rows[i]
        keep = [index]
        i += 1
        while i < len(rows) and rows[i][0] is source and rows[i][1] > keep[-1]:
            keep.append(rows[i][1])
            i += 1
        if len(keep) != len(source.reqs):
            # Other rows of this prefill may still need their original indices.
            source = copy(source)
            source.filter_batch(keep_indices=keep)
        if batch is None:
            batch = source
        else:
            batch.merge_batch(source)
    return batch


def _prepare_batch(scheduler, step, active):
    decode = step.mode == "DECODE"
    rows, reqs = [], []
    for row, prefix, length in zip(step.requests, step.prefix_lens, step.seq_lens):
        previous = active.get(id(row))
        if previous is None:
            req, source = _fill_prefix(scheduler, row, prefix, length, decode)
            index = 0
        else:
            source, index = previous
            req = source.reqs[index]
        if decode:
            rows.append((source, index))
        else:
            if req.prefix_len != prefix:
                raise ValueError(f"Step {step.step}: inconsistent prefix for {req.rid}")
            req.extend_end = length
            reqs.append(req)
    if decode:
        return _merge_decode_rows(rows)
    chunked_req = next((r for r in reqs if not r.extend_is_final), None)
    return scheduler._prepare_prefill_batch(reqs, chunked_req)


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
    uncommitted = 0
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
            if token is None:
                if step.mode == "DECODE":
                    uncommitted += 1
                continue
            if fb.is_prefill_only or not _reproducible(req["sampling_params"]):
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
        f"graph_size={actual} checked={checked} uncommitted={uncommitted}"
        + (" target=true" if step.is_target else ""),
        flush=True,
    )
    return status


def _release_points(steps):
    # A re-prefill starts a new KV lifetime. Only consecutive chunks of the
    # same prompt keep the old row until the next extend.
    next_prefix = {}
    for step in reversed(steps):
        for row, length, prefix in zip(step.requests, step.seq_lens, step.prefix_lens):
            key = id(row)
            if key not in next_prefix or (
                next_prefix[key] is not None
                and (length >= row["prompt_len"] or next_prefix[key] != length)
            ):
                yield step.step, key
            next_prefix[key] = prefix if step.mode == "EXTEND" else None


def _run_walk(scheduler, steps):
    import torch

    from sglang.srt.mem_cache.common import checkpoint_kv_cache

    scheduler.tree_cache.reset()
    scheduler.req_to_token_pool.clear()
    scheduler.token_to_kv_pool_allocator.clear()
    scheduler.req_to_token_pool.reset_aux_cache_allocator()

    release = set(_release_points(steps))
    active = {}
    previous = batch = None
    for step in steps:
        detail = (
            f" using recomputed tokens from step {step.source.step}"
            if step.source
            else ""
        )
        target = " (target)" if step.is_target else ""
        print(f"Replaying step {step.step}{target}{detail}", flush=True)
        if not step.can_continue(previous):
            batch = _prepare_batch(scheduler, step, active)
        if step.mode == "DECODE":
            # Use recorded inputs even if a previous sample differed.
            batch.input_ids = torch.tensor(
                [r["input_ids"][p] for r, p in zip(step.requests, step.prefix_lens)],
                device=batch.device,
            )
            batch.prepare_for_decode()
        _run_target(scheduler.tp_worker, step, _forward_batch(scheduler, batch))
        for i, (row, req) in enumerate(zip(step.requests, batch.reqs, strict=True)):
            if step.mode == "EXTEND":
                checkpoint_kv_cache(req, scheduler.tree_cache)
            if (step.step, id(row)) in release:
                active.pop(id(row), None)
                scheduler.request_retirer.release(req, checkpoint=False)
            else:
                active[id(row)] = batch, i
        previous = step


def _run_steps(config, walks, repeat):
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
                for steps in walks:
                    _run_walk(scheduler, steps)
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
        help="Target IDs or inclusive ranges, e.g. 10 25 30-40. Replay starts "
        "at the earliest launch of the target batch's requests or after the "
        "last unsupported batch, whichever is later.",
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
            for name in sorted(os.environ.keys() - env.keys()):
                print(f"Replay environment removed {name}", file=sys.stderr)
            for name in sorted(config["launch_env"]):
                if os.environ.get(name) != env[name]:
                    action = "changed" if name in os.environ else "added"
                    print(f"Replay environment {action} {name}", file=sys.stderr)
            sys.stderr.flush()
            # Keep the same PID under cuda-gdb. Restart only once, before
            # loading any steps, so import-time options take effect.
            entry = "from sglang.srt.debug_utils.replay_engine_step import _main; _main(bootstrap=False)"
            os.execve(sys.executable, [sys.executable, "-c", entry, *sys.argv[1:]], env)
    _check_settings(
        config["launch_env"] | config["versions"], execution_env() | library_versions()
    )
    # Resolve walk boundaries first so we only materialize the required batches.
    targets = [n for group in args.steps for n in group]
    selections = _walk_ids(rows, targets)
    rows.close()
    rows = records(args.trace)
    _check_settings(config, read_config(rows))
    steps = load_steps(rows, sorted({n for walk in selections for n in walk}))
    rows.close()
    by_id = {step.step: step for step in steps}
    for n in targets:
        by_id[n].is_target = True
    walks = [[by_id[n] for n in walk] for walk in selections]

    import torch

    with torch.no_grad():
        _run_steps(config, walks, args.repeat)


if __name__ == "__main__":
    _main()
