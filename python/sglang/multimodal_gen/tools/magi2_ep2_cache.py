# SPDX-License-Identifier: Apache-2.0
"""Prepare MAGI-2 Base 482B BF16 EP2 expert packs or keep them in host memory."""

import argparse
import fcntl
import hashlib
import json
import mmap
import os
import shutil
import signal
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

from sglang.kernels.ops.diffusion.common.platform import is_cuda_sm
from sglang.multimodal_gen.configs.models.dits.magi2 import Magi2BaseArchConfig
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_packed_cache import (
    _CHUNK,
    CACHE_DIR,
    cache_root,
    pack_signature,
    read_metadata,
    read_payload,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    physical_host_memory_available_bytes,
)


def write_piece(fd, view, pos):
    data = view
    digest = hashlib.sha256(data).digest()
    while data:
        n = os.pwrite(fd, data, pos)
        if n <= 0:
            raise OSError("short cache write")
        data = data[n:]
        pos += n
    return list(digest)


def _expert_weights(base):
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import (
        _read_weight_map,
    )

    return {
        key: path
        for key, path in _read_weight_map(str(base)).items()
        if ".moe_mlp.W_" in key
    }


def _expert_plan(base, rank):
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import (
        Magi2ExpertShard,
        _base_read_plan,
    )
    from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
        Magi2MultiHeadExperts,
    )

    arch = Magi2BaseArchConfig()
    shard = Magi2ExpertShard(
        ep_size=2,
        ep_rank=rank,
        num_heads=arch.moe_num_heads,
        num_experts=arch.moe_num_experts,
    )
    # Match the runtime state_dict names without starting a distributed group.
    model = nn.Module()
    model.blocks = nn.ModuleDict()
    with torch.device("meta"):
        for layer in arch.moe_layers:
            block = model.blocks[str(layer)] = nn.Module()
            block.mlp = nn.Module()
            moe = block.mlp.moe_mlp = nn.Module()
            moe.experts = Magi2MultiHeadExperts(
                num_heads=shard.num_heads // shard.ep_size,
                num_experts_per_head=shard.num_experts,
                head_dim=arch.split_merge_intermediate_size // shard.num_heads,
                intermediate_size=arch.moe_expert_intermediate_size,
            ).bfloat16()
    plan = _base_read_plan(model, _expert_weights(base), shard)
    for path, specs in plan.items():
        prefix = specs[0].target.rsplit(".", 1)[0]
        if [s.target for s in specs] != [f"{prefix}.w2", f"{prefix}.w13_weight"]:
            raise ValueError(f"Expected one W_down and W_gate_up pair in {path}")
    return model, shard, plan


def convert(path, specs, root, dest, shard, model):
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import (
        _load_cpu_packed_plan,
    )

    experts = model.get_submodule(specs[0].target.rsplit(".", 1)[0])
    _load_cpu_packed_plan(
        model,
        {str(path): specs},
        model.state_dict(),
        target_device=torch.device("cpu"),
        shard=shard,
        ep_group=None,
        num_threads=8,
        direct_io="auto",
        verify_packing=True,
    )
    matrices = (experts.w2_packed, experts.w13_weight_packed)
    small = {
        "signature": pack_signature(
            dest,
            specs,
            ((mod.num_heads, mod.shape) for mod in matrices),
        )
    }
    checks = []
    cursor = 0
    with open(root / "data", "wb") as out, ThreadPoolExecutor(8) as pool:
        for i, mod in enumerate(matrices):
            for part in (mod.low, mod.high):
                data = memoryview(part.detach().numpy())
                futures = [
                    pool.submit(
                        write_piece, out.fileno(), data[p : p + _CHUNK], cursor + p
                    )
                    for p in range(0, len(data), _CHUNK)
                ]
                checks.extend(f.result() for f in futures)
                cursor += len(data)
            for attr in ("top", "index", "value"):
                small[f"{i}.{attr}"] = mod.get_parameter(attr).detach()
            small[f"{i}.escapes"] = torch.tensor(mod.escapes)
        os.fsync(out.fileno())
    small["checks"] = torch.tensor(checks, dtype=torch.uint8)
    save_file(small, str(root / "meta.safetensors"))
    del experts.w2_packed, experts.w13_weight_packed
    (root / "meta.sha256").write_text(
        hashlib.sha256((root / "meta.safetensors").read_bytes()).hexdigest()
    )


def build(base, rank):
    if not is_cuda_sm(9, rank):
        raise RuntimeError("MAGI-2 BF16 EP2 packing requires a Hopper GPU (SM90)")
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    model, shard, plan = _expert_plan(base, rank)
    start = time.monotonic()
    for filename, specs in plan.items():
        path = Path(filename)
        dest = cache_root(path, rank)
        if dest.exists():
            continue
        dest.parent.mkdir(mode=0o700, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=dest.parent))
        try:
            convert(path, specs, root, dest, shard, model)
            if cache_root(path, rank) != dest:
                raise RuntimeError(f"Checkpoint changed during packing: {path}")
            root.rename(dest)
        finally:
            if root.exists():
                shutil.rmtree(root)
        print(time.ctime(), dest.name, round(time.monotonic() - start, 2), flush=True)


def preload(root, pool):
    meta, digest = read_metadata(root)
    length = (root / "data").stat().st_size
    fd = os.memfd_create("magi2-" + digest, os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    try:
        os.ftruncate(fd, length)
        with mmap.mmap(fd, length) as buf:
            read_payload(root, buf, meta["checks"].numpy(), pool)
        # Linux F_ADD_SEALS with SEAL, SHRINK, GROW and WRITE.
        fcntl.fcntl(fd, 1033, 15)
        return fd
    except BaseException:
        os.close(fd)
        raise


def hold(base):
    paths = sorted(set(_expert_weights(base).values()))
    if len(paths) != len(Magi2BaseArchConfig().moe_layers):
        raise ValueError("Expected one checkpoint shard per MAGI-2 expert layer")
    # Workers read the manifest next to the first shard in filename order.
    folder = Path(paths[0]).parent / CACHE_DIR
    pid = int(os.readlink("/proc/self"))
    stopped = threading.Event()
    with ExitStack() as stack:
        lock = stack.enter_context((folder / "host.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        roots = [cache_root(Path(path), rank) for path in paths for rank in range(2)]
        required = sum((root / "data").stat().st_size for root in roots)
        if physical_host_memory_available_bytes() < required + (128 << 30):
            raise RuntimeError(
                "Need room for all EP2 payloads plus 128 GiB under the host and cgroup limits"
            )
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(sig, lambda *_: stopped.set())
            stack.callback(signal.signal, sig, previous)
        started = time.monotonic()
        entries = {}
        with ThreadPoolExecutor(16) as pool:
            for i, root in enumerate(roots, 1):
                fd = preload(root, pool)
                stack.callback(os.close, fd)
                if stopped.is_set():
                    return
                with open(f"/proc/{pid}/fd/{fd}", "rb") as remote:
                    if not os.path.samestat(os.fstat(remote.fileno()), os.fstat(fd)):
                        raise RuntimeError("Holder fd is not accessible through procfs")
                entries[root.name] = fd
                print(
                    time.ctime(),
                    i,
                    len(roots),
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
        manifest = folder / "host.json"
        tmp = folder / "host.tmp"
        stack.callback(tmp.unlink, missing_ok=True)
        tmp.write_text(json.dumps({"pid": pid, "fds": entries}))
        stack.callback(manifest.unlink, missing_ok=True)
        tmp.replace(manifest)
        print("READY", pid, required, flush=True)
        stopped.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Assembled model directory containing base/",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--build-rank",
        type=int,
        choices=(0, 1),
        help="Build on the GPU with this local rank",
    )
    mode.add_argument(
        "--hold",
        action="store_true",
        help="Keep both ranks in sealed memfds until stopped",
    )
    args = parser.parse_args()
    base = args.model_path / "base"
    if args.hold:
        hold(base)
    else:
        build(base, args.build_rank)


if __name__ == "__main__":
    main()
