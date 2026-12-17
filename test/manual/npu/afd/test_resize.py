"""Live 1F -> 2F -> 1F replacement with one or two independent A sources."""

import argparse
import os
import time
from dataclasses import replace
from pathlib import Path

import torch

from sglang.srt.hardware_backend.npu.afd.config import AFDConfig
from sglang.srt.hardware_backend.npu.afd.elastic import (
    ElasticCAM,
    ready,
    request_resize,
    wait_for_pool,
)
from sglang.srt.hardware_backend.npu.afd.experts import ExpertBank, checkpoint_shape
from sglang.srt.hardware_backend.npu.afd.serve import serve_cam


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--control-dir", required=True)
    parser.add_argument("--port", type=int, default=29601)
    parser.add_argument("--sources", type=int, choices=(1, 2), default=1)
    parser.add_argument("--graph", action="store_true", help="Replay FFN graphs")
    parser.add_argument("--submit-batch-size", type=int, default=1)
    parser.add_argument("--idle-seconds", type=float, default=0)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != args.sources + 4:
        raise ValueError("Start one process per source and four FFN workers")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    pools = [
        AFDConfig(
            args.sources,
            n,
            f"127.0.0.1:{args.port + i}",
            max_tokens=128,
            elastic_dir=args.control_dir,
            executor="layered",
            graph=args.graph,
            submit_batch_size=args.submit_batch_size,
            model_id=Path(args.model_path).name,
        )
        for i, n in enumerate((1, 2, 1))
    ]
    shape = replace(checkpoint_shape(args.model_path, pools[0]), layers=1, experts=32)
    if rank >= args.sources:
        worker = rank - args.sources
        pool = pools[(0, 1, 1, 2)[worker]]
        shard = int(worker == 2)
        bank = ExpertBank(args.model_path, pool, shape, shard)
        serve_cam(pool, shape, shard, bank, 0)
        return
    link = ElasticCAM(replace(pools[0], offset=rank), shape, rank)
    x = torch.randn(7, shape.hidden, dtype=torch.bfloat16, device="npu")
    ids = (torch.arange(42, dtype=torch.int32, device="npu").view(7, 6) * 7) % 32
    weights = torch.randn(7, 6, device="npu").softmax(-1)
    ref = None
    for i, pool in enumerate(pools):
        if i and rank == 0:
            deadline = time.monotonic() + 100
            while not all(ready(pool, s).exists() for s in range(pool.ffn)):
                if time.monotonic() >= deadline:
                    raise TimeoutError("replacement FFN workers failed to register")
                time.sleep(0.1)
            request_resize(pool)
        if i:
            # Every source is idle while the group changes. A switch
            # driven by the next dispatch alone would deadlock here.
            wait_for_pool(pool, 100)
        # Exercise both partial and full submission groups at retirement.
        for _ in range(3 + i):
            y = link.combine(link.dispatch(0, x, ids, weights))
            assert y.isfinite().all() and y.norm() > 0
            if ref is None:
                ref = y.clone()
            torch.testing.assert_close(y, ref, atol=0.01, rtol=0.02)
        if args.idle_seconds and i == 1:
            link.link.source_fence("idle")
            time.sleep(args.idle_seconds)
            y = link.combine(link.dispatch(0, x, ids, weights))
            torch.testing.assert_close(y, ref, atol=0.01, rtol=0.02)
        link.link.source_fence("test_generation")
        assert link.link.cfg.ffn == pool.ffn
        print(
            "PASS live EP",
            pool.ffn,
            "source",
            rank,
            "max abs",
            (y - ref).abs().max().item(),
            flush=True,
        )
    link.close()


if __name__ == "__main__":
    main()
