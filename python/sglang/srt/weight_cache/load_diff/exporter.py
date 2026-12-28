# SPDX-License-Identifier: Apache-2.0
"""Export post-processed storages and describe the tensors and paths that use them."""

from __future__ import annotations

import itertools
import logging
import time
from typing import Any, Dict, List, Tuple

import torch
from torch import nn

from sglang.srt.weight_cache.schema import LoadSpec

from .construction import Baseline, _module_changes
from .diff import _diff, _encode_context, _moved_problems
from .format import (
    FORMAT_VERSION,
    Manifest,
    Place,
    Registration,
    Registry,
    SnapshotError,
    StorageEntry,
    StorageTable,
    Structure,
    TensorEntry,
    Walk,
    build_storage_table,
    decode_manifest,
    encode_manifest,
    encode_path,
    storage_digests,
    walk_model,
)
from .memory import (
    _address_keys,
    _address_tensors,
    _local_address_keys,
    _localize,
    _locals,
)

logger = logging.getLogger(__package__)


def export(
    *, model: nn.Module, constructed: Any, spec: LoadSpec
) -> tuple[dict[str, torch.Tensor], bytes]:
    """Owner: every storage the loaded model holds, and the manifest's ``load_diff``.

    ``spec`` identifies the load for the SnapshotLoader interface; export uses
    the same logic for every role.

    ``model`` was loaded since ``constructed`` was recorded, post-processing
    included, and has not run. The storages are uint8 tensors, each covering
    one allocation (contiguous, offset 0) on the model's device or the CPU,
    named by first use; storages of no bytes are left out (the reader makes
    them). Raises SnapshotError listing everything a reader could not get: a
    value that is not data, an unsupported module or hook edit, a tensor on
    another device, or a module-level object that loading changed."""
    if not isinstance(constructed, Baseline) or constructed.model() is not model:
        raise SnapshotError(
            "cannot hand the loaded model to a reader",
            ["its construction was not recorded (record_construction)"],
        )
    tic = time.perf_counter()
    device = _model_device(model)
    after = walk_model(model, module_level=constructed.module_level, keep_objects=True)
    modules_now, removed, new_modules, problems = _module_changes(
        constructed, after, model
    )
    problems += _localize(after, device)

    table = build_storage_table(after.tensors, device)
    problems += table.problems
    tensor_ids, tensors = _tensor_entries(after, table)
    ctx = _encode_context(constructed, after, table, tensor_ids, device)
    ops = _diff(constructed, after, ctx, modules_now, problems)

    problems += _moved_problems(constructed, after, ctx)
    problems += _address_keys(after, ctx)
    problems += _local_address_keys(after, ctx)
    problems += _address_tensors(after, ctx)
    if problems:
        raise SnapshotError("cannot hand the loaded model to a reader", problems)

    t_digest = time.perf_counter()
    digests = storage_digests([whole for _, _, whole in table.storages])
    digest_s = time.perf_counter() - t_digest
    manifest = Manifest(
        version=FORMAT_VERSION,
        structure=Structure(*constructed.structure),
        storages=[
            StorageEntry(nbytes, where, digest)
            for (where, nbytes, _), digest in zip(table.storages, digests)
        ],
        tensors=tensors,
        registered=_registries(after, tensor_ids),
        places=_places(after, tensor_ids),
        ops=ops,
        boundaries=[encode_path(path) for path in after.boundaries],
        removed_modules=removed,
        local=_locals(after),
        new_modules=new_modules,
        built=[
            (encode_path(path), _class_name(after.objects[new_path]))
            for path, (_, new_path) in ctx.moved.items()
        ],
    )
    payload = encode_manifest(manifest)
    decode_manifest(payload)  # what a reader gets passes a reader's checks

    stats = {
        "storages": len(table.storages),
        "bytes": sum(nbytes for _, nbytes, _ in table.storages),
        "tensors": len(tensors),
        "places": len(manifest.places),
        "ops": len(ops),
        "local": len(manifest.local),
        "manifest_bytes": len(payload),
        "digest_s": digest_s,
        "export_s": time.perf_counter() - tic,
    }
    logger.info("load-diff: exported %s", stats)
    return {
        str(sid): whole
        for sid, (_, nbytes, whole) in enumerate(table.storages)
        if nbytes
    }, payload


def _model_device(model: nn.Module) -> torch.device:
    """The device of the model's tensors that are not on the CPU (the first
    one found), or the CPU."""
    for tensor in itertools.chain(model.parameters(), model.buffers()):
        if tensor.device.type not in ("cpu", "meta"):
            return tensor.device
    return torch.device("cpu")


def _class_name(value: Any) -> str:
    if type(value) is torch.Tensor:
        return "tensor"
    if type(value) is nn.Parameter:
        return "parameter"
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _tensor_entries(
    after: Walk, table: StorageTable
) -> Tuple[Dict[int, int], List[TensorEntry]]:
    """Every tensor once, at its first place: id(tensor) -> tensor id, and
    the entries by tensor id."""
    tensor_ids: Dict[int, int] = {}
    entries: List[TensorEntry] = []
    for path, tensor in after.tensors.items():
        if id(tensor) in tensor_ids or id(tensor) not in table.views:
            continue
        tensor_ids[id(tensor)] = len(entries)
        sid, offset, dtype, shape, stride = table.views[id(tensor)]
        entries.append(
            TensorEntry(
                sid,
                offset,
                dtype,
                shape,
                stride,
                _class_name(tensor),
                bool(tensor.requires_grad),
                encode_path(path),
            )
        )
    return tensor_ids, entries


def _registries(after: Walk, tensor_ids: Dict[int, int]) -> List[Registry]:
    return [
        Registry(
            module_name,
            [
                Registration(
                    key, kind, None if t is None else tensor_ids[id(t)], persistent
                )
                for key, kind, t, persistent in registry
            ],
        )
        for module_name, registry in after.registries
    ]


def _places(after: Walk, tensor_ids: Dict[int, int]) -> List[Place]:
    """Every place of a tensor but its registrations."""
    return [
        Place(encode_path(path), tensor_ids[id(tensor)])
        for path, tensor in after.tensors.items()
        if not (len(path) == 2 and path[1][0] == "p")
    ]
