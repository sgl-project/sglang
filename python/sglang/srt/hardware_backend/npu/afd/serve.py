"""Standalone FFN worker. torchrun world_size = number of expert shards."""

import argparse
import os
import traceback

import torch

from .cam import open_cam
from .config import AFDConfig
from .experts import ExpertBank, checkpoint_shape
from .management import WorkerStatus


def serve_cam(cfg, shape, shard, bank, steps, status=None):
    if status is not None:
        status.model_loaded = True
        status.phase = "connecting"
    if cfg.elastic_dir:
        from .elastic import register

        register(cfg, shape, shard)
    cam = open_cam(cfg, shape, cfg.attention + shard)
    stream = torch.npu.Stream()
    graph = None
    sync_graph = cfg.transport == "camp2p" and cfg.graph
    if status is not None:
        status.cam_paired = True
        status.phase = "ready"
    if status is None or status.ready:
        print(
            f"FFN ready shard={shard} layers={len(bank)} submit_batch_size={cfg.submit_batch_size}",
            flush=True,
        )
    with torch.npu.stream(stream):
        step = 0
        while not steps or step < steps:
            if status is not None and not status.ready:
                break
            if cfg.graph and not sync_graph and step == 1:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    info = cam.transaction(bank)
            if sync_graph:
                info, count = cam.serve_packet(bank, stream)
            elif graph is None:
                info = cam.transaction(bank)
                count = 1
            else:
                # One stream owns the receive, both projections and combine.
                # The next replay can reuse its storage after the combine.
                # Only the last transaction's metadata survives the batch.
                count = cfg.submit_batch_size
                if steps:
                    count = min(count, steps - step)
                for _ in range(count):
                    graph.replay()
            stream.synchronize()
            if cfg.elastic_dir and info[2].item() == len(bank):
                if status is not None and count > 1:
                    # Only part of the last replay group may be real work.
                    # Exclude the alignment probes and the drain itself.
                    total = int(cam.store.get("submitted"))
                    status.completed = total
                    status.completed_batches += int(total > step)
                break
            if cfg.executor == "mega":
                # Pull::Select skips work after the first failure. Its sticky
                # status covers the whole group of same-stream replays.
                cam.check_status()
            step += count
            if status is not None:
                status.completed = step
                status.completed_batches += 1
            if shard == 0 and (
                step <= 3
                or (
                    cfg.draft_layers
                    and shape.layers <= step <= shape.layers + cfg.draft_layers + 1
                )
                or (cfg.attention > 1 and (step - 1) % shape.layers == 0)
                or step % 256 < count
            ):
                print(
                    f"FFN step={step} rows,source,layer={info[:3].tolist()}", flush=True
                )
    if status is not None:
        status.phase = "stopping"
    cam.close()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--steps", type=int, default=0, help="Finite tests only")
    parser.add_argument(
        "--status-port",
        type=int,
        help="Loopback port plus local rank, 0 for an ephemeral port",
    )
    parser.add_argument(
        "--status-file", help="Write a terminal <stem>-rank-<rank>.json per FFN process"
    )
    parser.add_argument("--receiver-shutdown-timeout", type=float, default=30)
    args = parser.parse_args()
    cfg = AFDConfig.parse(args.config)
    if int(os.environ["WORLD_SIZE"]) != cfg.ffn or cfg.offset or args.steps < 0:
        raise ValueError("Use one FFN process per shard, offset 0 and steps >= 0")
    local_rank = int(os.environ["LOCAL_RANK"])
    shard = int(os.environ["RANK"])
    status = None
    if args.status_port is not None or args.status_file is not None:
        status = WorkerStatus(
            shard,
            args.receiver_shutdown_timeout,
            args.status_file,
            model_path=args.model_path,
            backend="mega" if cfg.executor == "mega" else cfg.transport,
        )
    if args.status_port is not None:
        status.start(args.status_port, local_rank)
    try:
        torch.npu.set_device(local_rank)
        if status is not None:
            status.phase = "loading"
        shape = checkpoint_shape(args.model_path, cfg)
        if cfg.expert_quant == "bf16":
            from .bf16 import BF16ExpertBank

            bank_type = BF16ExpertBank
        else:
            bank_type = ExpertBank
        bank = bank_type(
            args.model_path,
            cfg,
            shape,
            shard,
            progress=status.loading_progress if status is not None else None,
        )
        if status is not None:
            status.record_parameters(bank.parameters())
        serve_cam(cfg, shape, shard, bank, args.steps, status)
        del bank
    except BaseException as exc:
        if status is not None:
            try:
                traceback.print_exc()
            finally:
                status.abort(f"{type(exc).__name__}: {exc}")
        raise
    if status is not None:
        status.resources_released = True
        status.phase = "stopped"
        try:
            status.report()
        finally:
            if args.status_port is not None:
                status.close()


if __name__ == "__main__":
    main()
