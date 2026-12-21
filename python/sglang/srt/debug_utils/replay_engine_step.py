"""Rebuild KV from a local step trace and run selected prefill or decode batches."""

import argparse
import json
from array import array
from dataclasses import dataclass

import torch

from sglang.srt.debug_utils.engine_step_trace import StepTrace


def records(path):
    with open(path, "rb") as f:
        for line in f:
            # A killed scheduler can leave a partial last line.
            if line.endswith(b"\n"):
                yield json.loads(line)


@dataclass
class ReplayStep:
    step: int
    mode: str
    rids: list[str]
    seq_lens: list[int]
    prefix_lens: list[int]
    graph_size: int | None
    tokens: list[int | None]
    histories: list[array]
    sampling_params: list[dict]

    def can_continue(self, previous):
        return (
            previous is not None
            and self.mode == previous.mode == "DECODE"
            and self.step == previous.step + 1
            and self.rids == previous.rids
            and self.prefix_lens == previous.seq_lens
            and all(
                ids[:-1] == old and ids[-1] == token
                for ids, old, token in zip(
                    self.histories, previous.histories, previous.tokens
                )
            )
        )


def _load_batch(row, requests):
    if row["mode"] == "DECODE":
        row["prefix_lens"] = [n - 1 for n in row["seq_lens"]]
    elif row["mode"] != "EXTEND" or "prefix_lens" not in row:
        raise ValueError("Expected DECODE or an EXTEND step recorded with prefix_lens")

    histories, sampling = [], []
    for rid, length, prefix, token in zip(
        row["rids"], row["seq_lens"], row["prefix_lens"], row["tokens"], strict=True
    ):
        req = requests.get(rid)
        if (
            req is None
            or length > len(req["input_ids"])
            or (row["mode"] == "DECODE" and length <= req["prompt_len"])
        ):
            raise ValueError(f"Incomplete token history for {rid}")
        if not 0 <= prefix < length:
            raise ValueError(f"Invalid prefix length for {rid}: {prefix} of {length}")
        # Only an intermediate prefill chunk leaves part of the prompt unconsumed.
        middle = row["mode"] == "EXTEND" and length < req["prompt_len"]
        if (token is None) != middle or (
            not middle and length != len(req["input_ids"])
        ):
            raise ValueError(
                f"Missing committed token or inconsistent history for {rid}"
            )
        params = req["sampling_params"]
        if (
            req["return_logprob"]
            or (params["beam_width"] or 1) > 1
            or params["watermark"]
            or params["frequency_penalty"]
            or params["presence_penalty"]
            or params["repetition_penalty"] != 1
            or params["min_new_tokens"]
            or params["logit_bias"]
            or params["json_schema"]
            or params["regex"]
            or params["ebnf"]
            or params["structural_tag"]
        ):
            raise ValueError(
                "Replay requires plain text generation without beam search, logprobs or logit processors"
            )
        histories.append(array("q", req["input_ids"]))
        sampling.append(params)
    return ReplayStep(**row, histories=histories, sampling_params=sampling)


def load_steps(path, steps):
    """Take histories before appending each target's output, even for adjacent steps."""
    wanted = set(steps)
    requests, selected = {}, {}
    for row in records(path):
        if "rid" in row:
            row["prompt_len"] = len(row["input_ids"])
            requests[row["rid"]] = row
            continue
        if row["step"] in wanted:
            selected[row["step"]] = _load_batch(row, requests)
            wanted.remove(row["step"])
            if not wanted:
                break
        for rid, token in zip(row["rids"], row["tokens"], strict=True):
            if token is not None and rid in requests:
                requests[rid]["input_ids"].append(token)
    if wanted:
        raise ValueError(f"No completed steps for {sorted(wanted)}")
    return [selected[n] for n in steps]


def _load_runner(model, steps, force_eager):
    from sglang.benchmark.model_batch import load_rank_model
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.server_args import PortArgs, ServerArgs

    def buckets(mode):
        return sorted(
            {
                s.graph_size
                for s in steps
                if s.mode == mode and s.graph_size and not force_eager
            }
        )

    prefill, decode = buckets("EXTEND"), buckets("DECODE")
    args = ServerArgs(
        model_path=model,
        cuda_graph_bs_prefill=prefill or None,
        cuda_graph_bs_decode=decode or None,
        disable_prefill_cuda_graph=not prefill,
        disable_decode_cuda_graph=not decode,
    )
    args.resolve_once()
    _set_envs_and_config(args)
    runner, _, _ = load_rank_model(
        args, PortArgs.init_new(args), gpu_id=0, tp_rank=0, set_cpu_affinity=False
    )
    return runner


def _prepare_batch(runner, step, batch):
    from sglang.benchmark.model_batch import prepare_decode_batch, prepare_extend_batch
    from sglang.srt.managers.req import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    if batch is None:
        runner.clear()
        reqs = []
        for rid, ids, prefix, params in zip(
            step.rids, step.histories, step.prefix_lens, step.sampling_params
        ):
            # Keep the entire prompt for a non-final chunk. Only the slice up
            # to extend_end is materialized by prepare_for_extend.
            prompt = ids[:-1] if step.mode == "DECODE" else ids
            req = Req(
                rid=rid,
                origin_input_text="",
                origin_input_ids=prompt,
                sampling_params=SamplingParams(**params),
            )
            req.full_untruncated_fill_ids = prompt
            req.logprob_start_len = -1
            req.extend_end = prefix
            reqs.append(req)

        warm = [req for req in reqs if req.extend_end]
        if warm:
            batch, fb = prepare_extend_batch(warm, runner.torch_runner)
            runner.torch_runner.forward(fb)

        if step.mode == "EXTEND":
            # The warmed requests keep their KV rows. Cold rows join them now.
            for req, end in zip(reqs, step.seq_lens):
                req.prefix_len = req.extend_end
                req.extend_end = end
            return prepare_extend_batch(reqs, runner.torch_runner)

    # Always inject the recorded input, regardless of what the previous
    # offline forward would have sampled.
    input_ids = torch.tensor(
        [ids[-1] for ids in step.histories], device=runner.torch_runner.device
    )
    return batch, prepare_decode_batch(input_ids, batch, runner.torch_runner)


def _check_inputs(step, fb):
    expected_ids, positions = [], []
    for ids, start, end in zip(step.histories, step.prefix_lens, step.seq_lens):
        expected_ids.extend(ids[start:end])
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


def _run_target(runner, step, fb, force_eager):
    _check_inputs(step, fb)
    expected = None if force_eager else step.graph_size
    # An eager step and a graph step can share one offline runner.
    attr = (
        "decode_cuda_graph_runner"
        if step.mode == "DECODE"
        else "prefill_cuda_graph_runner"
    )
    graph = getattr(runner, attr)
    if expected is None:
        setattr(runner, attr, None)
    try:
        output = runner.forward(fb)
    finally:
        setattr(runner, attr, graph)
    actual = StepTrace.graph_size(fb, runner) if output.can_run_graph else None
    if actual != expected:
        raise ValueError(
            f"Step {step.step}: expected graph size {expected}, got {actual}"
        )

    checked = [
        i
        for i, (params, token) in enumerate(zip(step.sampling_params, step.tokens))
        if params["top_k"] == 1 and token is not None
    ]
    status = "FORWARD_ONLY"
    if checked:
        tokens = runner.sample(output.logits_output, fb).reshape(-1).tolist()
        for i in checked:
            if tokens[i] != step.tokens[i]:
                raise ValueError(
                    f"Step {step.step}, {step.rids[i]}: expected token {step.tokens[i]}, got {tokens[i]}"
                )
        status = "TOKEN_MATCH"
    elif fb.input_ids.is_cuda:
        # Surface asynchronous errors before reporting a forward-only result.
        torch.cuda.current_stream(fb.input_ids.device).synchronize()
    print(
        f"{status} step={step.step} mode={step.mode} batch={len(step.rids)} "
        f"graph_size={actual} checked={len(checked)}"
    )
    return status


@torch.no_grad()
def replay(steps, model, *, repeat=1, force_eager=False):
    if repeat < 1:
        raise ValueError("repeat must be positive")
    runner = _load_runner(model, steps, force_eager)
    results = []
    for _ in range(repeat):
        previous = batch = None
        for step in steps:
            if not step.can_continue(previous):
                batch = None
            batch, fb = _prepare_batch(runner, step, batch)
            results.append(_run_target(runner.torch_runner, step, fb, force_eager))
            previous = step
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--model-path", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--step",
        "--steps",
        type=int,
        nargs="+",
        help="Replay step IDs in the given order.",
    )
    group.add_argument(
        "--start-step", type=int, help="First step in an inclusive range."
    )
    parser.add_argument("--end-step", type=int, help="Last step in the range.")
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Repeat the selection without reloading the model.",
    )
    parser.add_argument(
        "--force-eager",
        action="store_true",
        help="Skip graph capture and replay all steps eagerly.",
    )
    args = parser.parse_args()
    if (args.start_step is None) != (args.end_step is None):
        parser.error("--start-step and --end-step must be used together")
    if args.start_step is not None:
        if args.start_step > args.end_step:
            parser.error("--start-step must not exceed --end-step")
        args.step = range(args.start_step, args.end_step + 1)
    replay(
        load_steps(args.trace, args.step),
        args.model_path,
        repeat=args.repeat,
        force_eager=args.force_eager,
    )
