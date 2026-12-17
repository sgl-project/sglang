"""Finite A3 CAM round-trip with known results. Run with torchrun."""

import argparse
import os

import torch

from .cam import CAM
from .config import AFDConfig, Shape


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    cfg = AFDConfig.parse(args.config)
    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != cfg.attention + cfg.ffn:
        raise ValueError("torchrun must start all A and F test ranks")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    s = Shape(4096, 2048, 256, 6, 43, 10.0)
    link = CAM(cfg, s, rank)
    for step in range(args.steps):
        if rank < cfg.attention:
            b = 1 + step + 2 * rank
            x = torch.full(
                (b, s.hidden), 1.0 + rank + step, dtype=torch.bfloat16, device="npu"
            )
            ids = (
                torch.arange(b * s.topk, device="npu", dtype=torch.int32).view(b, -1)
                % s.experts
            )
            ids = (ids * 43 + step) % s.experts
            weights = torch.full((b, s.topk), 1.0 / s.topk, device="npu")
            y = link.combine(link.dispatch(step, x, ids, weights))
            torch.testing.assert_close(y, x, atol=0.05, rtol=0.02)
        else:

            def identity(x, scale, counts, info):
                return (x.float() * scale[:, None]).bfloat16()

            for _ in range(cfg.attention):
                info = link.transaction(identity)
                print("received", rank, info[:5].tolist(), flush=True)
    link.close()
    print("PASS CAM", rank, flush=True)


if __name__ == "__main__":
    main()
