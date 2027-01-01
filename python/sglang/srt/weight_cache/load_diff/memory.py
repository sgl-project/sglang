# SPDX-License-Identifier: Apache-2.0
"""Separate process-local scratch from shared bytes and reject process-specific pointers."""

from __future__ import annotations

from typing import Dict, List

import msgspec
import torch

from .format import (
    EncodeContext,
    Local,
    Unencodable,
    Walk,
    dtype_name,
    encode_path,
    path_str,
)


def _localize(walk: Walk, device: torch.device) -> List[str]:
    """Every place of a process-local tensor becomes a process-local place,
    also one the walk took for an ordinary tensor (another reference to it).
    Returns the problems: such a tensor registered, on another device, or not
    the whole of its storage (a reader makes it as a new contiguous tensor),
    and a tensor that shares a storage with one (a view of it would still be
    sent)."""
    local_ids = {id(tensor) for tensor in walk.local.values()}
    problems = []
    for path, tensor in list(walk.tensors.items()):
        if id(tensor) not in local_ids:
            continue
        if len(path) == 2 and path[1][0] == "p":
            problems.append(f"{path_str(path)}: a process-local tensor registered here")
        else:
            walk.local[path] = walk.tensors.pop(path)
            walk.values[path] = ("l",)
            walk.homes.pop(id(tensor), None)
    kinds: Dict[tuple, tuple] = {}  # a process-local storage -> (path, dtype, shape)
    extents: List[tuple] = []  # (device, start, end, key, path) of each with bytes
    for path, tensor in walk.local.items():
        if tensor.device.type != "cpu" and tensor.device != device:
            problems.append(
                f"{path_str(path)}: a process-local tensor on {tensor.device}"
            )
            continue
        key = _local_key(tensor)
        whole = tensor.untyped_storage()
        if whole.nbytes():  # an empty view of scratch too
            if not (
                tensor.is_contiguous()
                and tensor.storage_offset() == 0
                and whole.nbytes() == tensor.numel() * tensor.element_size()
            ):
                problems.append(
                    f"{path_str(path)}: a process-local tensor that is not the "
                    "whole of its storage"
                )
            start, end = whole.data_ptr(), whole.data_ptr() + whole.nbytes()
            overlap = next(
                (
                    p
                    for d, a, b, k, p in extents
                    if d == tensor.device and k != key and a < end and start < b
                ),
                None,
            )
            if overlap is not None:
                problems.append(
                    f"{path_str(path)}: process-local storage overlaps with "
                    f"the one at {path_str(overlap)}"
                )
            extents.append((tensor.device, start, end, key, path))
        first = kinds.setdefault(key, (path, tensor.dtype, tuple(tensor.shape)))
        if first[1:] != (tensor.dtype, tuple(tensor.shape)):
            problems.append(
                f"{path_str(path)}: a process-local tensor on the storage of "
                f"the one at {path_str(first[0])} with another dtype or shape"
            )
    for path, tensor in walk.tensors.items():
        if tensor.device.type == "meta":
            continue
        # Its whole storage would be sent, even for an empty view or another
        # storage object over some of the scratch's bytes.
        whole = tensor.untyped_storage()
        shared = kinds.get(_local_key(tensor), (None,))[0]
        if shared is None and whole.nbytes():
            start, end = whole.data_ptr(), whole.data_ptr() + whole.nbytes()
            shared = next(
                (
                    p
                    for d, a, b, _, p in extents
                    if d == tensor.device and a < end and start < b
                ),
                None,
            )
        if shared is not None:
            problems.append(
                f"{path_str(path)}: shares its storage with the process-local "
                f"tensor at {path_str(shared)}"
            )
    return problems


def _local_key(tensor: torch.Tensor) -> tuple:
    """Which process-local allocation a tensor is: its storage object, so that
    two tensor objects over one (``x`` and ``x.detach()``, also of no bytes)
    share one on a reader."""
    return (str(tensor.device), tensor.untyped_storage()._cdata)


def _locals(after: Walk) -> List[Local]:
    """Each process-local tensor object once: its dtype, shape, device and
    places, and the first earlier entry on its storage (same_as)."""
    places: Dict[int, List[tuple]] = {}
    held: Dict[int, torch.Tensor] = {}
    for path, tensor in after.local.items():
        places.setdefault(id(tensor), []).append(path)
        held[id(tensor)] = tensor
    first: Dict[tuple, int] = {}
    entries = []
    for i, (tid, paths) in enumerate(places.items()):
        tensor = held[tid]
        owner = first.setdefault(_local_key(tensor), i)
        entries.append(
            Local(
                dtype_name(tensor.dtype),
                list(tensor.shape),
                "cpu" if tensor.device.type == "cpu" else "model",
                [encode_path(path) for path in paths],
                None if owner == i else owner,
            )
        )
    return entries


def _address_keys(after: Walk, ctx: EncodeContext) -> List[str]:
    """Every place of a tensor whose path has a dict key that is an address
    in an exported storage (``cache[w.data_ptr()] = w``): a reader's own
    addresses differ, so it would not find the tensor there."""
    problems = []
    for path in after.tensors:
        try:
            encode_path(path, ctx)
        except Unencodable as e:
            problems.append(
                f"{path_str(path)}: loading left {e}; a reader cannot get it"
            )
    return problems


def _local_address_keys(after: Walk, ctx: EncodeContext) -> List[str]:
    """Every place of a process-local tensor whose path has a dict key (bare or
    nested inside a tuple) that is an address in a storage of the model or of a
    process-local tensor: a reader's addresses differ, so it would not find the
    tensor there."""
    ranges = list(ctx.addresses)
    for tensor in after.local.values():
        whole = tensor.untyped_storage()
        if whole.nbytes() and tensor.device.type != "meta":
            ranges.append((whole.data_ptr(), whole.data_ptr() + whole.nbytes()))
    local_ctx = msgspec.structs.replace(ctx, addresses=tuple(sorted(set(ranges))))
    problems = []
    for path in after.local:
        try:
            encode_path(path, local_ctx)
        except Unencodable as e:
            problems.append(
                f"{path_str(path)}: loading left {e}; a reader cannot get it"
            )
    return problems


def _address_batches(after: Walk):
    # Bound concatenation to 512 KiB. Larger tables travel alone, as before.
    batch = []
    count = 0
    for path in after.homes.values():
        tensor = after.tensors.get(path)
        if (
            tensor is None
            or tensor.dtype not in (torch.int64, torch.uint64)
            or not tensor.numel()
            or tensor.device.type == "meta"
        ):
            continue
        if batch and (
            batch[-1][1].device != tensor.device or count + tensor.numel() > 65_536
        ):
            yield batch
            batch = []
            count = 0
        batch.append((path, tensor))
        count += tensor.numel()
    if batch:
        yield batch


def _address_tensors(after: Walk, ctx: EncodeContext) -> List[str]:
    """Every tensor of 64-bit integers the model holds that holds an address
    inside a storage of the model (a table of pointers that a kernel follows,
    such as the bases of shards mapped from other ranks): a reader's addresses
    differ, and following the owner's is an illegal access."""
    if not ctx.addresses:
        return []
    starts = torch.tensor(
        [start for start, _ in ctx.addresses], dtype=torch.int64, device="cpu"
    )
    ends = torch.tensor(
        [end for _, end in ctx.addresses], dtype=torch.int64, device="cpu"
    )
    problems = []
    for batch in _address_batches(after):
        parts = [
            t.detach().contiguous().view(torch.int64).reshape(-1) for _, t in batch
        ]
        values = (parts[0] if len(parts) == 1 else torch.cat(parts)).cpu()
        del parts
        slot = torch.bucketize(values, starts, right=True) - 1
        inside = (slot >= 0) & (values < ends[slot.clamp(min=0)])
        if not inside.any():
            continue

        # Only split a failed batch, preserving the first address per tensor.
        offset = 0
        for path, tensor in batch:
            end = offset + tensor.numel()
            mask = inside[offset:end]
            if mask.any():
                problems.append(
                    f"{path_str(path)}: loading left a tensor that holds "
                    f"{int(values[offset:end][mask][0]):#x}, an address inside a storage of "
                    "the model; a reader cannot get it"
                )
            offset = end
    return problems
