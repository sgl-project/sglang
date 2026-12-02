# SPDX-License-Identifier: Apache-2.0
"""Trusted local trainer using SGLang HTTP without importing SGLang.

The server is externally managed. Pass the API key through SGLANG_API_KEY.
IPC requires identical CUDA_VISIBLE_DEVICES mappings and TP=1. NCCL allows TP.
On failure, the server remains paused: discard/reload it before serving again.
"""

import argparse
import base64
import concurrent.futures
import datetime
import io
import json
import os
import socket
import sys
from multiprocessing.reduction import ForkingPickler
from pathlib import Path


class BlockSGLang:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "sglang":
            raise ImportError(f"Standalone trainer must not import {fullname}")


sys.meta_path.insert(0, BlockSGLang())

import requests
import torch
from safetensors.torch import load_file


def main(transport):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--report", default=f"standalone-{transport}.json")
    p.add_argument("--source-index", type=int, default=0)
    p.add_argument("--source-count", type=int, default=1)
    p.add_argument(
        "--fsdp",
        action="store_true",
        help="Run under torchrun; all ranks materialize FSDP2 weights",
    )
    args = p.parse_args()
    if not 0 <= args.source_index < args.source_count:
        p.error("source-index must be within source-count")
    if (
        args.tp < 1
        or args.timeout <= 0
        or (transport == "ipc" and not args.fsdp and args.tp != 1)
    ):
        p.error("Positive timeout/tp required; IPC requires TP=1")
    files = sorted(Path(args.checkpoint).glob("*.safetensors"))
    if not files:
        p.error("Checkpoint has no safetensors files")
    rank = int(os.environ.get("RANK", "0")) if args.fsdp else 0
    if args.fsdp and (args.source_count != 1 or "LOCAL_RANK" not in os.environ):
        p.error("FSDP requires torchrun and source-count=1")
    if args.fsdp:
        args.device += int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(args.device)
    if args.fsdp:
        torch.distributed.init_process_group(
            "nccl", timeout=datetime.timedelta(seconds=args.timeout)
        )

    if (
        args.fsdp
        and transport == "ipc"
        and args.tp != torch.distributed.get_world_size()
    ):
        p.error(
            "FSDP IPC requires inference TP equal to trainer world size and identical GPU mappings"
        )

    def tensor_batches():
        if args.fsdp:
            from checkpoint_source import checkpoint_tensors
            from torch.distributed.fsdp import fully_shard
            from transformers import AutoModelForCausalLM

            model = (
                AutoModelForCausalLM.from_pretrained(
                    args.checkpoint, dtype=torch.bfloat16, local_files_only=True
                )
                .to(f"cuda:{args.device}")
                .eval()
            )
            for layer in model.model.layers:
                fully_shard(layer)
            fully_shard(model)
            if not any(hasattr(param, "placements") for param in model.parameters()):
                raise AssertionError("FSDP did not shard model parameters")
            for name, tensor in checkpoint_tensors(model):
                yield [(name, tensor)] if rank == 0 or transport == "ipc" else []
        else:
            parameter_index = 0
            for file in files:
                tensors = []
                for name, tensor in sorted(load_file(file).items()):
                    if parameter_index % args.source_count == args.source_index:
                        tensors.append((name, tensor.to(device=f"cuda:{args.device}")))
                    parameter_index += 1
                yield tensors

    session = requests.Session()
    session.trust_env = False
    if os.environ.get("SGLANG_API_KEY"):
        session.headers["Authorization"] = "Bearer " + os.environ["SGLANG_API_KEY"]

    def post(path, body=None):
        if rank != 0:
            return {}
        r = session.post(args.url + path, json=body or {}, timeout=args.timeout)
        r.raise_for_status()
        if path == "/flush_cache":
            return {"message": r.text}
        if not r.content:
            return {}
        result = r.json()
        if isinstance(result, dict) and result.get("success") is False:
            raise RuntimeError(str(result))
        return result

    group = None
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    names = []
    try:
        if args.source_index == 0:
            post("/pause_generation", {"mode": "retract"})
            post("/begin_weight_update")
        if transport == "nccl" and rank == 0:
            from torch.distributed.distributed_c10d import (
                Backend,
                PrefixStore,
                _new_process_group_helper,
                _world,
            )

            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            pending = pool.submit(
                post,
                "/init_weights_update_group",
                {
                    "master_address": "127.0.0.1",
                    "master_port": port,
                    "rank_offset": 1,
                    "world_size": args.tp + 1,
                    "group_name": "standalone",
                    "backend": "nccl",
                },
            )
            timeout = datetime.timedelta(seconds=args.timeout)
            store, rank, world = next(
                torch.distributed.rendezvous(
                    f"tcp://127.0.0.1:{port}",
                    rank=0,
                    world_size=args.tp + 1,
                    timeout=timeout,
                )
            )
            store.set_timeout(timeout)
            # Same PyTorch rendezvous naming as SGLang's custom group helper.
            # Private PyTorch API: tested with the pinned runtime in README.md.
            group, _ = _new_process_group_helper(
                world,
                rank,
                [],
                Backend("nccl"),
                PrefixStore("standalone", store),
                group_name="standalone",
                timeout=timeout,
            )
            _world.pg_group_ranks[group] = {i: i for i in range(world)}
            pending.result(timeout=args.timeout)
        for tensors in tensor_batches():
            if not tensors:
                continue
            names.extend(n for n, _ in tensors)
            if transport == "ipc":
                buf = io.BytesIO()
                ForkingPickler(buf).dump(tensors)
                payload = base64.b64encode(buf.getvalue()).decode()
                payloads = [payload]
                if args.fsdp:
                    payloads = [None] * args.tp if rank == 0 else None
                    torch.distributed.gather_object(payload, payloads, dst=0)
                post(
                    "/update_weights_from_tensor",
                    {
                        "serialized_named_tensors": payloads,
                        "flush_cache": False,
                    },
                )
            else:
                pending = pool.submit(
                    post,
                    "/update_weights_from_distributed",
                    {
                        "names": [n for n, _ in tensors],
                        "dtypes": [
                            str(t.dtype).removeprefix("torch.") for _, t in tensors
                        ],
                        "shapes": [list(t.shape) for _, t in tensors],
                        "group_name": "standalone",
                        "flush_cache": False,
                    },
                )
                for _, tensor in tensors:
                    torch.distributed.broadcast(tensor, src=0, group=group)
                pending.result(timeout=args.timeout)
            torch.cuda.synchronize()
            if args.fsdp and transport == "ipc":
                torch.distributed.barrier()
        if args.source_index == args.source_count - 1:
            post("/end_weight_update")
            post("/flush_cache")
            post("/continue_generation")
        if group is not None:
            post("/destroy_weights_update_group", {"group_name": "standalone"})
        if args.fsdp:
            torch.distributed.barrier()
        if rank != 0:
            return
        Path(args.report).write_text(
            json.dumps(
                {
                    "transport": transport,
                    "parameter_count": len(names),
                    "parameter_names": names,
                    "source_index": args.source_index,
                    "source_count": args.source_count,
                    "fsdp_world_size": int(os.environ.get("WORLD_SIZE", "1"))
                    if args.fsdp
                    else None,
                    "sglang_imported": any(
                        n.split(".")[0] == "sglang" for n in sys.modules
                    ),
                    "transfer_completed": True,
                },
                indent=2,
            )
        )
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        if group is not None:
            torch.distributed.destroy_process_group(group)
        if args.fsdp:
            torch.distributed.destroy_process_group()
        session.close()
