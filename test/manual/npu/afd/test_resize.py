"""Five-rank live CAM 1F -> 2F -> 1F test with one real layer, 32 experts."""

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
)
from sglang.srt.hardware_backend.npu.afd.experts import ExpertBank, checkpoint_shape
from sglang.srt.hardware_backend.npu.afd.serve import serve_cam


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--control-dir", required=True)
    parser.add_argument("--port", type=int, default=29601)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != 5:
        raise ValueError("Start five local processes with torchrun")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    pools = [
        AFDConfig(
            1,
            n,
            f"127.0.0.1:{args.port + i}",
            max_tokens=128,
            elastic_dir=args.control_dir,
            executor="layered",
            model_id=Path(args.model_path).name,
        )
        for i, n in enumerate((1, 2, 1))
    ]
    shape = replace(checkpoint_shape(args.model_path, pools[0]), layers=1, experts=32)
    if rank:
        pool = pools[(0, 1, 1, 2)[rank - 1]]
        shard = int(rank == 3)
        bank = ExpertBank(args.model_path, pool, shape, shard)
        serve_cam(pool, shape, shard, bank, 0)
        return
    link = ElasticCAM(pools[0], shape, 0)
    x = torch.randn(7, shape.hidden, dtype=torch.bfloat16, device="npu")
    ids = (torch.arange(42, dtype=torch.int32, device="npu").view(7, 6) * 7) % 32
    weights = torch.randn(7, 6, device="npu").softmax(-1)
    ref = None
    for i, pool in enumerate(pools):
        if i:
            deadline = time.monotonic() + 100
            while not all(ready(pool, s).exists() for s in range(pool.ffn)):
                if time.monotonic() >= deadline:
                    raise TimeoutError("replacement FFN workers failed to register")
                time.sleep(0.1)
            request_resize(pool)
        for _ in range(3):
            y = link.combine(link.dispatch(0, x, ids, weights))
            assert y.isfinite().all() and y.norm() > 0
            if ref is None:
                ref = y.clone()
            torch.testing.assert_close(y, ref, atol=0.01, rtol=0.02)
        print(
            "PASS live EP",
            pool.ffn,
            "max abs",
            (y - ref).abs().max().item(),
            flush=True,
        )
    link.close()


if __name__ == "__main__":
    main()
