"""Measure the FP16 QKVZ projection and branch-convolution boundary on Hopper."""

import argparse
import json
import math
import random
from itertools import chain
from typing import NamedTuple

import torch
import torch.nn.functional as F


class Tile(NamedTuple):
    source: int
    destination: int
    count: int
    query_start: int
    history_end: int
    is_item_start: int


class Workload(NamedTuple):
    query: int
    items: tuple[int, ...]


def _workload(batch: int) -> list[Workload]:
    rng = random.Random(42)
    return [
        Workload(
            max(1, round(rng.gauss(116, math.sqrt(757)))),
            tuple(max(1, round(rng.gauss(99, math.sqrt(178)))) + 1 for _ in range(50))
            + (1,),
        )
        for _ in range(batch)
    ]


def _plan(reqs: list[Workload], *, tile_rows: int) -> tuple[list[Tile], int, int]:
    query_tiles = []
    item_tiles = []
    source = 0
    query_dest = 0
    item_dest = sum(request.query for request in reqs)
    for request in reqs:
        prefix_end = source + request.query
        for offset in range(0, request.query, tile_rows):
            query_tiles.append(
                Tile(
                    source + offset,
                    query_dest + offset,
                    min(tile_rows, request.query - offset),
                    source,
                    source + offset,
                    0,
                )
            )
        query_dest += request.query
        item_start = prefix_end
        for length in request.items:
            for offset in range(0, length, tile_rows):
                item_tiles.append(
                    Tile(
                        item_start + offset,
                        item_dest + offset,
                        min(tile_rows, length - offset),
                        source,
                        item_start + offset if offset else prefix_end,
                        int(offset == 0),
                    )
                )
            item_start += length
            item_dest += length
        source = item_start
    return query_tiles + item_tiles, len(query_tiles), query_dest


def _reference(x, weight, conv, reqs):
    projected = x @ weight.T
    qkv, z = projected.split((conv.shape[0], weight.shape[0] - conv.shape[0]), dim=1)
    queries, items = [], []
    start = 0

    def apply(segment, prefix):
        padded = torch.cat((prefix, segment))
        return F.silu(
            sum((padded[i : i + len(segment)] * conv[:, i]).float() for i in range(4))
        ).to(x.dtype)

    for request in reqs:
        query = qkv[start : start + request.query]
        padding = x.new_zeros((3, qkv.shape[1]))
        queries.append(apply(query, padding))
        history = torch.cat((padding, query))[-3:].bfloat16().half()
        start += request.query
        for length in request.items:
            items.append(apply(qkv[start : start + length], history))
            start += length
    return torch.cat(queries + items), z


def _simulate(x, weight, conv, plan):
    rows = len(x)
    qkv = x.new_empty((rows, len(conv)))
    z = x.new_empty((rows, len(weight) - len(conv)))
    for tile in plan:
        previous = [
            x[i] if i >= tile.query_start else x.new_zeros(x.shape[1])
            for i in range(tile.history_end - 3, tile.history_end)
        ]
        inputs = torch.cat(
            (torch.stack(previous), x[tile.source : tile.source + tile.count])
        )
        projected = inputs @ weight.T
        values = projected[:, : len(conv)]
        if tile.is_item_start:
            values[:3] = values[:3].bfloat16().half()
        result = sum(
            (values[i : i + tile.count] * conv[:, i]).float() for i in range(4)
        )
        qkv[tile.destination : tile.destination + tile.count] = F.silu(result)
        z[tile.source : tile.source + tile.count] = projected[3:, len(conv) :]
    return qkv, z


def _cpu_check():
    torch.manual_seed(42)
    for reqs in (
        [Workload(0, (1, 31, 1)), Workload(2, (6, 65, 1)), Workload(13, (90, 2))],
        [Workload(0, (1, 1)), Workload(0, (30, 72, 1))],
    ):
        m = sum(r.query + sum(r.items) for r in reqs)
        x, w, conv = (
            torch.randn(shape, dtype=torch.float16)
            for shape in ((m, 16), (40, 16), (32, 4))
        )
        expected = _reference(x, w, conv, reqs)
        for tile_m in (32, 64, 128):
            plan, _, _ = _plan(reqs, tile_rows=tile_m - 3)
            for offset in ("destination", "source"):
                covered = chain.from_iterable(
                    range(getattr(tile, offset), getattr(tile, offset) + tile.count)
                    for tile in plan
                )
                assert sorted(covered) == list(range(m))
            actual = _simulate(x, w, conv, plan)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, rtol=2e-3, atol=1e-3)
    print("CPU reference parity passed: empty/short queries and ragged sibling tails.")


def _gpu_trial(reqs):
    from _mis_qkvz_conv import project_and_convolve
    from triton.testing import do_bench

    from sglang.kernels.ops.mamba.mis_branch_conv import (
        MIS_CONV_TILE_ROWS,
        mis_branch_causal_conv1d,
    )

    tokens = sum(r.query + sum(r.items) for r in reqs)
    opts = {"device": "cuda", "dtype": torch.float16}
    x = torch.randn((tokens, 1024), **opts)
    w = torch.randn((8192, 1024), **opts) * 1024**-0.5
    conv = torch.randn((6144, 4), **opts)
    base_plan, split, query_count = _plan(reqs, tile_rows=MIS_CONV_TILE_ROWS)
    host_base = torch.tensor(base_plan, dtype=torch.int32)
    base_table = host_base.cuda()
    query_table = base_table[:split]
    host_items = host_base[split:].clone()
    host_items[:, 1] -= query_count
    item_table = host_items.cuda()

    def project(x):
        return torch.mm(x, w.T)

    def baseline():
        qkv, z = project(x).split((6144, 2048), dim=1)
        args = dict(cache_dtype=torch.bfloat16, activation="silu")
        query = mis_branch_causal_conv1d(
            qkv, conv, None, block_table=query_table, output_rows=query_count, **args
        )
        item = mis_branch_causal_conv1d(
            qkv,
            conv,
            None,
            block_table=item_table,
            output_rows=tokens - query_count,
            **args,
        )
        return query, item, z

    q, i, z = baseline()
    expected = torch.cat((q, i)), z
    base_ms = do_bench(baseline, warmup=30, rep=80, return_mode="median")
    gemm_ms = do_bench(lambda: project(x), warmup=30, rep=80, return_mode="median")
    for tile_m, tile_n in ((32, 64), (64, 64), (64, 128), (128, 64)):
        plan, _, _ = _plan(reqs, tile_rows=tile_m - 3)
        table = torch.tensor(plan, dtype=torch.int32, device=x.device)

        def fused():
            return project_and_convolve(x, w, conv, table, tile_m=tile_m, tile_n=tile_n)

        actual = fused()
        errors = []
        for a, b in zip(actual, expected, strict=True):
            diff = (a.float() - b.float()).abs()
            torch.testing.assert_close(a, b, rtol=3e-3, atol=3e-3)
            errors.append(diff.max().item())
        fused_ms = do_bench(fused, warmup=30, rep=80, return_mode="median")
        print(
            json.dumps(
                dict(
                    requests=len(reqs),
                    tokens=tokens,
                    tile=[tile_m, tile_n],
                    projection_ms=gemm_ms,
                    boundary_baseline_ms=base_ms,
                    boundary_fused_ms=fused_ms,
                    speedup=base_ms / fused_ms,
                    qkv_max_abs_delta=errors[0],
                    z_max_abs_delta=errors[1],
                    projected_row_ratio=len(plan) * tile_m / tokens,
                )
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-cpu", action="store_true")
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 2, 3, 5])
    args = parser.parse_args()
    if args.check_cpu:
        _cpu_check()
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        parser.error("CUDA timing requires an NVIDIA Hopper GPU")
    if min(args.batch) <= 0:
        parser.error("--batch counts must be positive")
    torch.manual_seed(42)
    for batch in args.batch:
        _gpu_trial(_workload(batch))


if __name__ == "__main__":
    main()
