"""Replay independent engine steps from a trusted local snapshot directory."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file

from .config import initialize
from .state import cpu_copy, outputs, restore, route, validate_pool
from .storage import VERSION, atomic_write, read_json, steps


@contextmanager
def eager_override(runner, enabled):
    if not enabled:
        yield
        return
    decode, prefill = runner.decode_cuda_graph_runner, runner.prefill_cuda_graph_runner
    try:
        runner.decode_cuda_graph_runner = runner.prefill_cuda_graph_runner = None
        yield
    finally:
        runner.decode_cuda_graph_runner = decode
        runner.prefill_cuda_graph_runner = prefill


def compare(reference, actual, token_rows, *, atol, rtol):
    if "logits" not in reference or "logits" not in actual:
        raise ValueError("No next-token logits for comparison")
    a, b = reference["logits"], actual["logits"]
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("Incompatible logits shape or dtype")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Non-finite logits")
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    if token_rows.any():
        torch.testing.assert_close(
            reference["tokens"].reshape(-1)[token_rows],
            actual["tokens"].reshape(-1)[token_rows],
            atol=0,
            rtol=0,
        )
    return float((a.float() - b.float()).abs().max())


def checked_rows(metadata, tensors):
    n = metadata["batch"]["batch_size"]
    if metadata["batch"].get("is_prefill_only"):
        return torch.zeros(n, dtype=torch.bool)
    if metadata["facts"]["all_greedy"] or "sampling.sampling_seeds" in tensors:
        return torch.ones(n, dtype=torch.bool)
    return tensors["sampling.top_ks"].reshape(-1) == 1


def replay_step(runner, path, args):
    metadata = read_json(path / "batch.json")
    tensors = load_file(str(path / "state.safetensors"))
    expected = (
        read_json(path / "route.json") if (path / "route.json").exists() else None
    )
    ref_path = path / "reference.safetensors"
    reference = load_file(str(ref_path)) if ref_path.exists() else None
    if reference is not None and expected is None:
        raise ValueError("Completed snapshot is missing its dispatch record")
    if args.force_eager:
        expected = route("eager", None)
    observed = None

    def check_dispatch(kind, key):
        nonlocal observed
        observed = route(kind, key)
        if expected is not None and expected != observed:
            raise ValueError(f"Execution path changed: {expected} -> {observed}")

    token_rows = checked_rows(metadata, tensors)
    first = None
    maximum = 0.0
    for _ in range(args.repeat):
        observed = None
        batch = restore(runner, metadata, tensors)
        batch.snapshot_dispatch = check_dispatch
        result = runner.forward(batch)
        if observed is None:
            raise RuntimeError("Forward bypassed dispatch validation")
        actual = outputs(result.logits_output)
        if not batch.is_prefill_only:
            actual["tokens"] = cpu_copy(runner.sample(result.logits_output, batch))
        if reference is not None:
            maximum = max(
                maximum,
                compare(reference, actual, token_rows, atol=args.atol, rtol=args.rtol),
            )
        if first is None:
            first = actual
        else:
            compare(first, actual, token_rows, atol=args.atol, rtol=args.rtol)
    return {
        "step": path.name,
        "mode": metadata["batch"]["forward_mode"],
        "batch_size": metadata["batch"]["batch_size"],
        "route": observed,
        "repeat": args.repeat,
        "token_rows": int(token_rows.sum()),
        "status": "PASS" if reference is not None else "NO_REFERENCE",
        "max_abs_diff": maximum if reference is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot-dir", required=True, type=Path, help="A trusted run-* directory"
    )
    parser.add_argument(
        "--step", type=int, help="One step number (default: all retained steps)"
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--force-eager", action="store_true")
    parser.add_argument("--dump-layers", type=int, nargs="+")
    parser.add_argument("--dump-dir", type=Path, default=Path("engine-layer-dumps"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.repeat < 1 or args.atol < 0 or args.rtol < 0:
        parser.error("Need positive repeats and nonnegative tolerances")
    if args.dump_layers and not args.force_eager:
        parser.error("Layer hooks require --force-eager")
    paths = steps(args.snapshot_dir, args.step)
    config = read_json(args.snapshot_dir / "engine.json")
    if config["version"] != VERSION:
        parser.error("Unsupported snapshot version")
    scheduler = initialize(config)
    runner = scheduler.tp_worker.model_runner
    validate_pool(runner)
    if args.dump_layers:
        from sglang.srt.debug_utils.tensor_dump_forward_hook import (
            register_forward_hook_for_model,
        )

        register_forward_hook_for_model(
            runner.model,
            str(args.dump_dir),
            args.dump_layers,
            tp_size=1,
            tp_rank=0,
            pp_rank=0,
        )
    reports = []
    with (
        torch.no_grad(),
        torch.cuda.stream(scheduler.forward_stream),
        eager_override(runner, args.force_eager),
    ):
        for path in paths:
            print(f"Replaying {path.name}", flush=True)
            report = replay_step(runner, path, args)
            print(json.dumps(report), flush=True)
            reports.append(report)
            if args.report:
                atomic_write(args.report, reports)

    # Match the scheduler's graceful shutdown. Avoid synchronizing a wedged GPU
    # on an exception path.
    from sglang.srt.distributed.parallel_state import (
        abort_distributed_environment,
        close_custom_all_reduce,
    )

    if scheduler.async_d2h_worker is not None:
        scheduler.async_d2h_worker.shutdown()
    scheduler.release_all_cuda_graphs()
    scheduler.release_host_resources()
    close_custom_all_reduce()
    abort_distributed_environment()


if __name__ == "__main__":
    main()
