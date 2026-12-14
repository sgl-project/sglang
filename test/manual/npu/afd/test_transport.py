"""Compare the synchronous or Pull path with Async Push on real experts."""

import argparse
import os
from dataclasses import replace

import torch

from sglang.srt.hardware_backend.npu.afd.cam import open_cam
from sglang.srt.hardware_backend.npu.afd.config import AFDConfig
from sglang.srt.hardware_backend.npu.afd.experts import ExpertBank, checkpoint_shape
from sglang.srt.hardware_backend.npu.afd.serve import serve_cam


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--port", type=int, default=29660)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--camp2p", action="store_true")
    parser.add_argument("--expert-quant", choices=("w8a8", "w4a8"), default="w4a8")
    args = parser.parse_args()
    if not args.camp2p and args.expert_quant != "w4a8":
        parser.error("Mega requires W4A8")
    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != 3:
        raise ValueError("Use one A and two F workers")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    cfg = AFDConfig(
        1,
        2,
        f"127.0.0.1:{args.port}",
        max_tokens=128,
        executor="layered",
        expert_quant=args.expert_quant,
        graph=args.graph,
    )
    count = 8 if args.expert_quant == "w4a8" else 32
    shape = replace(checkpoint_shape(args.model_path, cfg), layers=2, experts=count)
    inputs = []
    if rank == 0:
        torch.manual_seed(105)
        for i, n in enumerate((1, 8, 128, 7, 32, 2)):
            x = (torch.randn(n, shape.hidden) * (1 if i % 2 else 8)).bfloat16().npu()
            ids = torch.rand(n, shape.experts).topk(shape.topk).indices.int().npu()
            if not i and shape.experts // 2 >= shape.topk:
                # One shard gets no valid rows.
                ids = torch.arange(shape.topk, device="npu", dtype=torch.int32)[None, :]
            weights = torch.randn(n, shape.topk).softmax(-1).npu()
            inputs.append((i % 2, x, ids, weights))
    else:
        bank = ExpertBank(args.model_path, cfg, shape, rank - 1)
    outputs = []
    second = replace(cfg, address=f"127.0.0.1:{args.port + 1}")
    second = (
        replace(second, transport="camp2p", graph=False)
        if args.camp2p
        else replace(second, executor="mega")
    )
    for mode in (cfg, second):
        if rank:
            serve_cam(mode, shape, rank - 1, bank, 6)
            continue
        link = open_cam(mode, shape, rank)
        results = [link.combine(link.dispatch(*data)).float().cpu() for data in inputs]
        link.close()
        outputs.append(torch.cat(results))
    if rank == 0:
        ref, out = outputs
        assert ref.isfinite().all() and out.isfinite().all() and ref.norm() > 0
        error = ((out - ref).norm() / ref.norm()).item()
        cosine = torch.nn.functional.cosine_similarity(ref, out).min().item()
        print(
            f"rows={len(out)} relative_l2={error:.7f} min_cos={cosine:.7f}", flush=True
        )
        assert error < 0.02 and cosine > 0.999
        print("PASS", cfg.expert_quant, "CAMP2P" if args.camp2p else "Pull", "vs Push")


if __name__ == "__main__":
    main()
