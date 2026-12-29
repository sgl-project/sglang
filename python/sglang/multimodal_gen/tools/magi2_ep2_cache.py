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
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
import torch
from safetensors.numpy import load
from safetensors.torch import save_file
from torch import nn

from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_packed_cache import (
    _CHUNK,
    CACHE_DIR,
    _read,
    cache_root,
    pack_signature,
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


def convert(path, entries, root, dest, shard):
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import (
        _BaseTensorReadSpec,
        _load_cpu_packed_plan,
    )

    model = nn.Module()
    model.experts = nn.Module()
    model.experts.num_heads = 8
    specs = []
    for offset, key, shape in entries:
        name = "w2" if key.endswith("W_down") else "w13_weight"
        if shape[0] != 4096:
            raise ValueError(f"Unexpected expert shape for {key}: {shape}")
        t = torch.empty((2048, *shape[1:]), device="meta", dtype=torch.bfloat16)
        setattr(model.experts, name, nn.Parameter(t, requires_grad=False))
        specs.append(
            _BaseTensorReadSpec(
                key,
                "experts." + name,
                shard.row_range,
                offset + shard.ep_rank * t.nbytes,
                t.nbytes,
                True,
            )
        )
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
    small = {
        "signature": pack_signature(
            dest,
            specs,
            ((mod.num_heads, mod.shape) for mod in model.experts.children()),
        )
    }
    checks = []
    cursor = 0
    with open(root / "data", "wb") as out, ThreadPoolExecutor(8) as pool:
        for i, mod in enumerate(model.experts.children()):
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
    (root / "meta.sha256").write_text(
        hashlib.sha256((root / "meta.safetensors").read_bytes()).hexdigest()
    )


def build(base, rank):
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import (
        Magi2ExpertShard,
    )
    from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
        read_safetensors_header,
    )

    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    cache = base / CACHE_DIR
    cache.mkdir(mode=0o700, exist_ok=True)
    shard = Magi2ExpertShard(ep_size=2, ep_rank=rank, num_heads=16, num_experts=256)
    start = time.monotonic()
    for path in sorted(base.glob("model-*.safetensors")):
        dest = cache_root(path, rank)
        if dest.exists():
            continue
        begin, header = read_safetensors_header(str(path))
        entries = sorted(
            (begin + v["data_offsets"][0], k, v["shape"])
            for k, v in header.items()
            if ".moe_mlp.W_" in k
        )
        if not entries:
            continue
        if [k.split(".")[-1] for _, k, _ in entries] != ["W_down", "W_gate_up"] or any(
            header[k]["dtype"] != "BF16" for _, k, _ in entries
        ):
            raise ValueError(f"Expected BF16 W_down and W_gate_up in {path}")
        root = Path(tempfile.mkdtemp(dir=cache))
        try:
            convert(path, entries, root, dest, shard)
            if cache_root(path, rank) != dest:
                raise RuntimeError(f"Checkpoint changed during packing: {path}")
            root.rename(dest)
        finally:
            if root.exists():
                shutil.rmtree(root)
        print(time.ctime(), dest.name, round(time.monotonic() - start, 2), flush=True)


def preload(root, pool):
    meta = (root / "meta.safetensors").read_bytes()
    digest = hashlib.sha256(meta).hexdigest()
    if digest != (root / "meta.sha256").read_text():
        raise ValueError(f"Invalid EP2 metadata in {root}")
    checks = load(meta)["checks"]
    length = (root / "data").stat().st_size
    fd = os.memfd_create("magi2-" + digest, os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    os.ftruncate(fd, length)
    with (root / "data").open("rb") as src, mmap.mmap(fd, length) as buf:
        jobs = [
            pool.submit(
                _read, src.fileno(), memoryview(buf)[i : i + _CHUNK], i, bytes(check)
            )
            for i, check in zip(range(0, length, _CHUNK), checks, strict=True)
        ]
        for job in jobs:
            job.result()
    # Linux F_ADD_SEALS with SEAL, SHRINK, GROW and WRITE.
    fcntl.fcntl(fd, 1033, 15)
    return fd


def hold(base):
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
    folder = base / CACHE_DIR
    lock = (folder / "host.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    roots = []
    for path in sorted(base.glob("model-*.safetensors")):
        for rank in range(2):
            root = cache_root(path, rank)
            if root.is_dir():
                roots.append(root)
    required = sum((root / "data").stat().st_size for root in roots)
    if len(roots) != 72 or psutil.virtual_memory().available < required + (128 << 30):
        raise RuntimeError(
            "Need all 72 EP2 shards and room for the payloads plus 128 GiB"
        )
    started = time.monotonic()
    entries = {}
    with ThreadPoolExecutor(16) as pool:
        for i, root in enumerate(roots, 1):
            entries[root.name] = preload(root, pool)
            print(
                time.ctime(),
                i,
                len(roots),
                round(time.monotonic() - started, 1),
                flush=True,
            )
    manifest = folder / "host.json"
    tmp = folder / "host.tmp"
    tmp.write_text(json.dumps({"pid": os.getpid(), "fds": entries}))
    tmp.replace(manifest)
    print("READY", os.getpid(), required, flush=True)
    try:
        signal.sigwait({signal.SIGTERM, signal.SIGINT})
    finally:
        manifest.unlink(missing_ok=True)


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
