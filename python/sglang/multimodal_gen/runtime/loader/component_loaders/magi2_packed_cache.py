# SPDX-License-Identifier: Apache-2.0
"""Read offline, rank-local MAGI-2 BF16 expert packs into offload storage."""

import hashlib
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from itertools import groupby
from pathlib import Path

import msgspec
import torch
from safetensors.torch import load

from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import mapped

logger = logging.getLogger(__name__)
CACHE_DIR = ".packed-ep2-v2"
_CHUNK = 32 << 20


def cache_root(src: Path, rank: int) -> Path:
    # Local immutable checkpoints: inode catches replacement and ctime catches
    # in-place writes even if a copy tool restores the original mtime.
    st = src.stat()
    generation = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    key = "-".join(map(str, generation))
    return src.parent / CACHE_DIR / f"{src.stem}-{key}-{rank}"


def pack_signature(root: Path, specs, shapes) -> torch.Tensor:
    layout = [
        (spec.source, spec.byte_offset, spec.byte_length, heads, list(shape))
        for spec, (heads, shape) in zip(specs, shapes, strict=True)
    ]
    raw = json.dumps([CACHE_DIR, root.name, layout], separators=(",", ":")).encode()
    return torch.tensor(
        list(hashlib.sha256(raw).digest()), dtype=torch.uint8, device="cpu"
    )


def read_metadata(root):
    raw = (root / "meta.safetensors").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != (root / "meta.sha256").read_text():
        raise ValueError(f"Invalid metadata in {root}")
    return load(raw), digest


def read_payload(root, buffer, checks, pool):
    from .magi2_loader import _pread_exact

    with open(root / "data", "rb") as src, memoryview(buffer) as view:
        fd = src.fileno()

        def read_chunk(offset, check):
            # Release even when a failed Future retains the worker traceback.
            with view[offset : offset + _CHUNK] as chunk:
                _pread_exact(fd, chunk, offset, len(chunk), len(chunk))
                if hashlib.sha256(chunk).digest() != check:
                    raise ValueError(
                        f"MAGI-2 cache checksum mismatch in {root} at {offset}"
                    )

        jobs = []
        try:
            for pos, check in zip(range(0, len(view), _CHUNK), checks, strict=True):
                jobs.append(pool.submit(read_chunk, pos, bytes(check)))
        finally:
            wait(jobs)
        for job in jobs:
            job.result()


class _HostManifest(msgspec.Struct, frozen=True):
    pid: int
    fds: dict[str, int]


def _host_buffer(root, digest, nbytes, manifest):
    if manifest is None or root.name not in manifest.fds:
        return None
    import fcntl

    # Reopen locally before checking identity so PID or fd reuse cannot race mmap.
    remote = f"/proc/{manifest.pid}/fd/{manifest.fds[root.name]}"
    expected = f"/memfd:magi2-{digest} (deleted)"
    try:
        if os.readlink(remote) != expected:
            return None
        with open(remote, "rb") as file:
            fd = file.fileno()
            local = f"/proc/self/fd/{fd}"
            if (
                os.readlink(local) != expected
                or os.fstat(fd).st_size != nbytes
                or fcntl.fcntl(fd, 1034) != 15  # F_GET_SEALS, immutable payload
            ):
                return None
            buffer = torch.from_file(
                local, shared=False, size=nbytes, dtype=torch.uint8
            )
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None
    mapped.readonly_stores.add(buffer.untyped_storage())
    return buffer


def _disk_buffer(root, nbytes, checks, pool):
    storage = mapped._shared_storage(nbytes)
    if storage is None:
        storage = torch.UntypedStorage(nbytes, device="cpu")
    buffer = torch.empty(0, dtype=torch.uint8).set_(storage, 0, (nbytes,), (1,))
    read_payload(root, buffer.numpy(), checks, pool)
    return buffer


def _validate_metadata(root, items, meta, nbytes):
    def field(key, dtype, shape):
        tensor = meta.get(key)
        if tensor is None or tensor.dtype != dtype or tensor.shape != shape:
            raise ValueError(f"Invalid {key} in {root}, expected {dtype} {shape}")
        return tensor.numpy()

    expected = pack_signature(
        root,
        (item.spec for item in items),
        ((item.experts.num_heads, item.shape) for item in items),
    )
    if field("signature", torch.uint8, (32,)).tobytes() != expected.numpy().tobytes():
        raise ValueError(f"Checkpoint or packed layout mismatch in {root}")
    field("checks", torch.uint8, ((nbytes + _CHUNK - 1) // _CHUNK, 32))
    for i, item in enumerate(items):
        heads = item.experts.num_heads
        size = item.shape.numel()
        top = field(f"{i}.top", torch.int32, (heads * item.shape[0],))
        if top.min() < 0 or top.max() > 255:
            raise ValueError(f"Invalid BF16 exponents for {item.name} in {root}")
        counts = field(f"{i}.escapes", torch.int64, (heads,))
        if counts.min() < 0 or counts.max() > size:
            raise ValueError(f"Invalid escape counts for {item.name} in {root}")
        total = sum(counts.tolist())
        index = field(f"{i}.index", torch.int32, (total,))
        field(f"{i}.value", torch.int16, (total,))
        # The Triton restore kernel scatters into one head without bounds checks.
        start = 0
        for count in counts.tolist():
            offsets = index[start : start + count]
            if count and (
                offsets[0] < 0
                or offsets[-1] >= size
                or (offsets[1:] <= offsets[:-1]).any()
            ):
                raise ValueError(f"Invalid escape indices for {item.name} in {root}")
            start += count


def read_layer(root, items, pool, manifest):
    meta, digest = read_metadata(root)
    sizes = [item.shape.numel() * item.experts.num_heads for item in items]
    nbytes = sum(sizes) * 3 // 2
    _validate_metadata(root, items, meta, nbytes)
    if (root / "data").stat().st_size != nbytes:
        raise ValueError(f"Wrong cache length in {root}")
    buffer = _host_buffer(root, digest, nbytes, manifest)
    hit = buffer is not None
    if not hit:
        buffer = _disk_buffer(root, nbytes, meta["checks"].numpy(), pool)
    storage = buffer.untyped_storage()
    mapped.prepacked_stores.add(storage)
    result = []
    pos = 0
    for i, size in enumerate(sizes):
        low, high = buffer[pos : pos + size], buffer[pos + size : pos + size * 3 // 2]
        pos += size * 3 // 2
        escapes = meta[f"{i}.escapes"].tolist()
        tensors = (low, high, meta[f"{i}.top"], meta[f"{i}.index"], meta[f"{i}.value"])
        result.append((tensors, escapes))
    return result, hit


def restore(items, rank, threads, install):
    layers = []
    for path, group in groupby(items, key=lambda item: item.path):
        src = Path(path)
        folder = src.parent / CACHE_DIR
        if not folder.is_dir():
            return None
        root = cache_root(src, rank)
        pair = list(group)
        # Check every shard before install replaces the first BF16 parameter.
        if [x.name for x in pair] != ["w2", "w13_weight"] or not all(
            (root / name).is_file()
            for name in ("data", "meta.safetensors", "meta.sha256")
        ):
            logger.info("No matching EP2 cache for %s, using BF16 loader", path)
            return None
        layers.append((root, pair))
    manifest = None
    if sys.platform == "linux":
        path = layers[0][0].parent / "host.json"
        try:
            manifest = msgspec.json.decode(path.read_bytes(), type=_HostManifest)
        except FileNotFoundError:
            pass
        except (msgspec.DecodeError, PermissionError, IsADirectoryError) as exc:
            logger.warning("Cannot use %s, reading EP2 packs from disk: %s", path, exc)
    hits = 0
    total = 0
    with ThreadPoolExecutor(threads) as pool:
        for i, (root, pair) in enumerate(layers, 1):
            tensors, hit = read_layer(root, pair, pool, manifest)
            hits += hit
            for item, (parts, escapes) in zip(pair, tensors, strict=True):
                install(item, parts, escapes)
            if not hit:
                total += (root / "data").stat().st_size
            total += (root / "meta.safetensors").stat().st_size
            if i == 1 or i % 6 == 0:
                logger.info(
                    "MAGI-2 packed cache rank %d: %d/%d layers verified",
                    rank,
                    i,
                    len(layers),
                )
    if manifest is not None and hits < len(layers):
        logger.warning(
            "MAGI-2 EP%d read %d packs from disk. Check holder PID %d and procfs permissions.",
            rank,
            len(layers) - hits,
            manifest.pid,
        )
    logger.info(
        "MAGI-2 EP%d reused %d/%d expert layers from memfd", rank, hits, len(layers)
    )
    return total
