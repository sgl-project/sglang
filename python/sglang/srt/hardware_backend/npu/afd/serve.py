"""Standalone FFN worker. torchrun world_size = number of expert shards."""

import argparse
import os

import torch

from .cam import CAM
from .config import AFDConfig
from .experts import ExpertBank, checkpoint_shape


def serve_cam(cfg, shape, shard, bank, steps):
    if cfg.elastic_dir:
        from .elastic import register

        register(cfg, shape, shard)
    cam = CAM(cfg, shape, cfg.attention + shard)
    stream = torch.npu.Stream()
    graph = None
    print(f"FFN ready shard={shard} layers={len(bank.up.weights)}", flush=True)
    with torch.npu.stream(stream):
        step = 0
        while not steps or step < steps:
            if cfg.elastic_dir and cam.store.queue_pop(f"control/{shard}") == b"drain":
                break
            if cfg.graph and step == 1:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    info = cam.transaction(bank)
            if graph is None:
                info = cam.transaction(bank)
            else:
                graph.replay()
            stream.synchronize()
            step += 1
            if shard == 0 and (
                step <= 3
                or (
                    cfg.draft_layers
                    and shape.layers <= step <= shape.layers + cfg.draft_layers + 1
                )
                or (cfg.attention > 1 and (step - 1) % shape.layers == 0)
                or step % 256 == 0
            ):
                print(
                    f"FFN step={step} rows,source,layer={info[:3].tolist()}", flush=True
                )
    cam.close()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--steps", type=int, default=0, help="Finite tests only")
    args = parser.parse_args()
    cfg = AFDConfig.parse(args.config)
    if int(os.environ["WORLD_SIZE"]) != cfg.ffn or cfg.offset or args.steps < 0:
        raise ValueError("Use one FFN process per shard, offset 0 and steps >= 0")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    shard = int(os.environ["RANK"])
    shape = checkpoint_shape(args.model_path, cfg)
    bank = ExpertBank(args.model_path, cfg, shape, shard)
    serve_cam(cfg, shape, shard, bank, args.steps)


if __name__ == "__main__":
    main()
