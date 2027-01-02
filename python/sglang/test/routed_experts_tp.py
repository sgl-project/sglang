"""Observe each TP worker's routed expert IDs in the forcing e2e test."""

import os
from importlib.metadata import distribution
from itertools import count
from pathlib import Path

import numpy as np


def capture_env(directory: Path) -> dict[str, str]:
    """Make an SRT plugin discoverable only by the test server and its workers."""
    info = directory / "tp_route_capture-0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: tp-route-capture\nVersion: 0\n")
    (info / "entry_points.txt").write_text(
        "[sglang.srt.plugins]\ntp_route_capture = sglang.test.routed_experts_tp:register\n"
    )
    path = os.environ.get("PYTHONPATH")
    return {"PYTHONPATH": str(directory) + (os.pathsep + path if path else "")}


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry
    from sglang.srt.runtime_context import get_parallel

    directory = distribution("tp-route-capture").locate_file("")
    steps = count()

    def capture(rows, capturer, forward_batch, can_run_graph, cuda_graph_batch):
        # These requests run one at a time. A graph replay can pad its output,
        # and the next forward can reuse the capture buffer.
        batch = forward_batch
        if not batch.forward_mode.is_extend() or not batch.rids or len(batch.rids) != 1:
            return
        n = batch.extend_num_tokens
        mask = (
            np.zeros(n, dtype=bool)
            if batch.forced_routes is None
            else batch.forced_routes.mask[:n].cpu().numpy()
        )
        path = directory / f"tp{get_parallel().tp_rank}-{next(steps):06d}.npz"
        staging = path.with_suffix(".tmp")
        with staging.open("xb") as f:
            np.savez(
                f,
                rid=batch.rids[0],
                positions=batch.positions[:n].cpu().numpy(),
                forced=mask,
                rows=rows[:n].cpu().numpy(),
                graph=can_run_graph,
            )
        staging.rename(path)

    # Read logical IDs before the host codec can sort or narrow them.
    HookRegistry.register(
        "sglang.srt.state_capturer.routed_experts.RoutedExpertsCapturer._get_local_slice",
        capture,
    )


def _prefills(directory, rank, rid):
    """A retracted request starts over at position zero with the same rid."""
    attempts = []
    for path in sorted(directory.glob(f"tp{rank}-*.npz")):
        with np.load(path) as data:
            if data["rid"].item() != rid:
                continue
            positions = data["positions"]
            if positions.ndim != 1 or not positions.size:
                raise AssertionError(
                    f"{rid} TP{rank}: invalid positions in {path.name}"
                )
            if not attempts or positions[0] == 0:
                attempts.append([])
            attempts[-1].append(dict(data))
    return attempts


def assert_tp_routes(directory, rid, expected, *, layers, topk, experts):
    """Compare the same forward across TP ranks, preserving top-k slot order."""
    by_rank = [_prefills(directory, rank, rid) for rank in range(2)]
    for rank, attempts in enumerate(by_rank):
        if len(attempts) != len(expected):
            raise AssertionError(
                f"{rid} TP{rank}: expected {len(expected)} prefills, got {len(attempts)}"
            )

    for (phase, length, forced), left, right in zip(expected, *by_rank, strict=True):
        if len(left) != len(right):
            raise AssertionError(f"{phase}: TP ranks saw different prefill chunks")
        start = 0
        for a, b in zip(left, right, strict=True):
            n = len(a["positions"])
            if a["graph"] != b["graph"]:
                raise AssertionError(f"{phase}: graph mode differs at token {start}")
            # Validate each chunk before comparing. Concatenation can silently
            # promote a single chunk with the wrong dtype.
            positions = np.arange(start, start + n)
            for rank, chunk in enumerate((a, b)):
                context = f"{phase} TP{rank} chunk starting at {start}"
                np.testing.assert_array_equal(
                    chunk["positions"], positions, err_msg=context
                )
                np.testing.assert_array_equal(
                    chunk["forced"], positions < forced, err_msg=context, strict=True
                )
                ids = chunk["rows"]
                if ids.shape != (n, layers, topk) or ids.dtype != np.int32:
                    raise AssertionError(f"{context}: {ids.shape}, {ids.dtype}")
                if ids.min() < 0 or ids.max() >= experts:
                    raise AssertionError(f"{context}: invalid expert ID")

            x, y = a["rows"], b["rows"]
            if not np.array_equal(x, y):
                token, layer, slot = np.argwhere(x != y)[0]
                raise AssertionError(
                    f"{phase} token={start + token} layer={layer} slot={slot}: "
                    f"TP0={x[token, layer]} TP1={y[token, layer]}"
                )
            start += n
        if start < forced or (length is not None and start != length):
            raise AssertionError(
                f"{phase}: got {start} tokens, expected {length} with {forced} forced"
            )
