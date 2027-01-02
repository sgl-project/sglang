"""RunAI Model Streamer orchestration for CPU-offloaded tensors.

Layers with CPU-offloaded parameters (e.g. ``EngramEmbedding`` in per-rank
sharded or ``per_node`` mode) expose
``cpu_offload_target(param) -> (row_slice, dst)`` without importing any model
loader, where ``row_slice`` is a dim-0 ``(row_start, row_end)`` range or
``None`` for the entire tensor. When ``RunaiModelStreamerLoader`` runs, it
discovers those parameters on demand and:

* drops CPU-only shards from the GPU (distributed) ``SafetensorsStreamer`` pass
  and passes ``exclude_tensor_names`` on mixed shards, so giant CPU tables never
  inflate the GPU ring sizing floor;
* streams each rank's CPU targets via ``SafetensorsStreamer`` (with
  ``tensor_slices`` when sliced, or whole-tensor ``tensor_names`` otherwise)
  into the caller's CPU buffer, concurrently with the GPU pass.
"""

import json
import os
import threading
import time
from typing import (
    Dict,
    Generator,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    runtime_checkable,
)

import msgspec
import torch
from torch import nn

from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadGroup
from sglang.srt.model_loader.weight_utils import (
    is_runai_distributed_enabled,
    runai_safetensors_weights_iterator,
)
from sglang.srt.utils.log_utils import rank0_log
from sglang.srt.utils.runai_utils import ObjectStorageModel, is_runai_obj_uri


@runtime_checkable
class CpuOffloadTargetProvider(Protocol):
    def cpu_offload_target(
        self, param: nn.Parameter
    ) -> Optional[Tuple[Optional[Tuple[int, int]], torch.Tensor]]: ...


class RunaiCpuLoadSpec(msgspec.Struct, frozen=True):
    # Dim-0 [start, end) row range to read, or None for the entire tensor.
    row_slice: Optional[Tuple[int, int]]
    # View of the parameter's CPU storage; must stay valid while loading.
    dst: torch.Tensor


class _CpuOffloadPlan(msgspec.Struct, frozen=True):
    # GPU pass inputs are identical across every rank of a distributed stream.
    gpu_files: Tuple[str, ...]
    exclude_tensor_names: Optional[Tuple[str, ...]]
    # CPU pass inputs are rank-local: ckpt_name -> (shard_path, spec).
    cpu_targets: Dict[str, Tuple[str, RunaiCpuLoadSpec]]


def _load_index_weight_map(
    hf_folder: str, index_file: Optional[str]
) -> Optional[Dict[str, str]]:
    if index_file is None:
        return None
    base_dir = (
        ObjectStorageModel.get_path(hf_folder)
        if is_runai_obj_uri(hf_folder)
        else hf_folder
    )
    index_path = os.path.abspath(os.path.join(base_dir, index_file))
    if not os.path.isfile(index_path):
        return None
    with open(index_path, "r") as f:
        return json.load(f).get("weight_map", {})


def _resolve_indexed_entries(
    hf_folder: str,
    hf_weights_files: Sequence[str],
    weight_map: Dict[str, str],
) -> Tuple[List[Tuple[str, str]], Set[str]]:
    by_path: Dict[str, str] = {}
    by_base: Dict[str, str] = {}
    prefix_root = hf_folder.rstrip("/") + "/"
    for path in hf_weights_files:
        by_path[path] = path
        if path.startswith(prefix_root):
            by_path[path[len(prefix_root) :]] = path
        by_base[os.path.basename(path)] = path

    entries: List[Tuple[str, str]] = []
    indexed_paths: Set[str] = set()
    for ckpt_name, shard_file in weight_map.items():
        full_path = by_path.get(shard_file) or by_base.get(os.path.basename(shard_file))
        if full_path is not None:
            entries.append((ckpt_name, full_path))
            indexed_paths.add(full_path)
    return entries, indexed_paths


def _collect_cpu_load_params(
    model: Optional[nn.Module],
) -> Dict[str, RunaiCpuLoadSpec]:
    if model is None:
        return {}
    specs: Dict[str, RunaiCpuLoadSpec] = {}
    for mod_name, module in model.named_modules():
        if not isinstance(module, CpuOffloadTargetProvider):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            target = module.cpu_offload_target(param)
            if target is None:
                continue
            row_slice, dst = target
            if (
                param.device.type != "cpu"
                or dst.device.type != "cpu"
                or not dst.is_contiguous()
            ):
                continue
            if row_slice is not None:
                row_start, row_end = row_slice
                if (
                    dst.ndim == 0
                    or row_start < 0
                    or row_end < row_start
                    or (row_end - row_start) != dst.shape[0]
                ):
                    raise ValueError(
                        f"Invalid RunAI CPU row slice {row_slice} for "
                        f"destination shape {tuple(dst.shape)}"
                    )
            full_name = f"{mod_name}.{param_name}" if mod_name else param_name
            specs[full_name] = RunaiCpuLoadSpec(row_slice=row_slice, dst=dst)
    return specs


def _match_cpu_load_spec(
    ckpt_name: str,
    prefix: str,
    specs: Dict[str, RunaiCpuLoadSpec],
) -> Optional[RunaiCpuLoadSpec]:
    prefixed = prefix + ckpt_name
    spec = specs.get(prefixed)
    if spec is not None:
        return spec
    if not ckpt_name.startswith("model."):
        spec = specs.get(f"{prefix}model.{ckpt_name}")
        if spec is not None:
            return spec
    if prefix and not prefixed.startswith("model."):
        return specs.get(f"model.{prefixed}")
    return None


def _is_distributed_stream(
    is_distributed: bool, load_group: Optional[LoadGroup]
) -> bool:
    return (
        is_runai_distributed_enabled(is_distributed, load_group)
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )


def _all_gather_names(names: Set[str]) -> List[List[str]]:
    from sglang.srt.distributed.parallel_state import get_world_group

    world = get_world_group()
    if world.world_size == torch.distributed.get_world_size():
        return world.all_gather_object(sorted(names))
    gathered: List[Optional[List[str]]] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, sorted(names))
    return gathered


def _plan_cpu_offload(
    *,
    hf_weights_files: Sequence[str],
    entries: Sequence[Tuple[str, str]],
    indexed_paths: Set[str],
    local_cpu: Dict[str, Tuple[str, RunaiCpuLoadSpec]],
    excluded_names: Set[str],
) -> _CpuOffloadPlan:
    # Keep unindexed sidecar shards (e.g. auto-added mtp.safetensors) intact.
    gpu_files_set: Set[str] = {p for p in hf_weights_files if p not in indexed_paths}
    excluded_paths: Dict[str, str] = {}
    for ckpt_name, full_path in entries:
        if ckpt_name in excluded_names:
            excluded_paths[ckpt_name] = full_path
        else:
            gpu_files_set.add(full_path)

    shared_excluded = sorted(
        name for name, full_path in excluded_paths.items() if full_path in gpu_files_set
    )
    return _CpuOffloadPlan(
        gpu_files=tuple(p for p in hf_weights_files if p in gpu_files_set),
        exclude_tensor_names=tuple(shared_excluded) if shared_excluded else None,
        cpu_targets=local_cpu,
    )


def _stream_cpu_targets(
    cpu_targets: Dict[str, Tuple[str, RunaiCpuLoadSpec]],
) -> List[Tuple[str, torch.Tensor]]:
    from runai_model_streamer import SafetensorsStreamer

    unique_paths = list(dict.fromkeys(path for path, _ in cpu_targets.values()))
    tensor_names = tuple(cpu_targets)
    tensor_slices = {
        name: spec.row_slice
        for name, (_, spec) in cpu_targets.items()
        if spec.row_slice is not None
    }
    if tensor_names:
        stream_kwargs: Dict[str, object] = {
            "device": "cpu",
            "is_distributed": False,
            "tensor_names": tensor_names,
            "owned": False,
            "memory_limit": 0,
        }
        if tensor_slices:
            stream_kwargs["tensor_slices"] = tensor_slices
        with SafetensorsStreamer() as streamer:
            streamer.stream_files(unique_paths, **stream_kwargs)
            for name, tensor in streamer.get_tensors():
                dst = cpu_targets[name][1].dst
                if tensor.dtype != dst.dtype:
                    raise ValueError(
                        f"Checkpoint tensor {name!r} has dtype {tensor.dtype}, "
                        f"expected {dst.dtype}"
                    )
                if tensor.shape != dst.shape:
                    raise ValueError(
                        f"Checkpoint tensor {name!r} has shape "
                        f"{tuple(tensor.shape)}, expected {tuple(dst.shape)}"
                    )
                dst.copy_(tensor)
    return [(name, spec.dst) for name, (_, spec) in cpu_targets.items()]


class _OverlapTimings(msgspec.Struct):
    gpu_start: float
    cpu_start: Optional[float] = None
    cpu_done: Optional[float] = None
    gpu_done: Optional[float] = None
    join_done: Optional[float] = None


def _log_overlap_summary(
    timings: _OverlapTimings,
    cpu_targets: Dict[str, Tuple[str, RunaiCpuLoadSpec]],
) -> None:
    if (
        timings.gpu_done is None
        or timings.cpu_start is None
        or timings.cpu_done is None
    ):
        return
    gpu_sec = timings.gpu_done - timings.gpu_start
    cpu_sec = timings.cpu_done - timings.cpu_start
    tail_side = "CPU" if timings.cpu_done >= timings.gpu_done else "GPU"
    tail_sec = abs(timings.cpu_done - timings.gpu_done)
    total_sec = (
        timings.join_done - timings.gpu_start
        if timings.join_done is not None
        else max(gpu_sec, cpu_sec)
    )
    cpu_gib = sum(spec.dst.nbytes for _, spec in cpu_targets.values()) / (1024**3)
    cpu_rate = cpu_gib / cpu_sec if cpu_sec > 0 else 0.0
    rank0_log(
        f"[RunAI Streamer] Overlapped load finished in {total_sec:.2f}s: "
        f"GPU pass={gpu_sec:.2f}s, "
        f"CPU pass={cpu_sec:.2f}s ({cpu_gib:.2f} GiB, {cpu_rate:.2f} GiB/s), "
        f"tail={tail_side} (+{tail_sec:.2f}s)"
    )


def _overlap_gpu_and_cpu_streams(
    plan: _CpuOffloadPlan,
    *,
    is_distributed: bool,
    target_device: str,
    load_group: Optional[LoadGroup],
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    cpu_shard_count = len({path for path, _ in plan.cpu_targets.values()})
    rank0_log(
        f"[RunAI Streamer] Streaming {len(plan.cpu_targets)} CPU tensor(s) "
        f"from {cpu_shard_count} shard(s) concurrently with the GPU pass "
        f"({len(plan.gpu_files)} shard(s))"
    )
    cpu_results: List[Tuple[str, torch.Tensor]] = []
    cpu_error: List[BaseException] = []
    timings = _OverlapTimings(gpu_start=time.perf_counter())

    def _run_cpu_stream() -> None:
        try:
            cpu_results.extend(_stream_cpu_targets(plan.cpu_targets))
        except BaseException as exc:
            cpu_error.append(exc)
        finally:
            timings.cpu_done = time.perf_counter()

    cpu_thread = threading.Thread(
        target=_run_cpu_stream, name="runai-cpu-offload-stream"
    )

    def _start_cpu_stream() -> None:
        timings.cpu_start = time.perf_counter()
        cpu_thread.start()

    # Start the CPU thread only after stream_files() finishes rank discovery on
    # the main thread, avoiding a setenv/getenv race on PROCESS_GROUP_SIZE.
    gpu_iter = runai_safetensors_weights_iterator(
        list(plan.gpu_files),
        is_distributed,
        target_device,
        load_group=load_group,
        exclude_tensor_names=plan.exclude_tensor_names,
        after_stream_start=_start_cpu_stream,
    )
    try:
        for item in gpu_iter:
            if cpu_error:
                raise cpu_error[0]
            yield item
        timings.gpu_done = time.perf_counter()
    finally:
        gpu_iter.close()
        if cpu_thread.ident is not None:
            cpu_thread.join()
        timings.join_done = time.perf_counter()

    if cpu_error:
        raise cpu_error[0]
    _log_overlap_summary(timings, plan.cpu_targets)
    yield from cpu_results


def _run_cpu_offload_plan_serially(
    plan: _CpuOffloadPlan,
    *,
    is_distributed: bool,
    target_device: str,
    load_group: Optional[LoadGroup],
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    if plan.gpu_files:
        yield from runai_safetensors_weights_iterator(
            list(plan.gpu_files),
            is_distributed,
            target_device,
            load_group=load_group,
            exclude_tensor_names=plan.exclude_tensor_names,
        )
    if plan.cpu_targets:
        yield from _stream_cpu_targets(plan.cpu_targets)


def stream_runai_weights_for_model(
    hf_folder: str,
    hf_weights_files: List[str],
    *,
    index_file: Optional[str],
    prefix: str,
    model: Optional[nn.Module],
    is_distributed: bool,
    target_device: str,
    load_group: Optional[LoadGroup] = _DEFAULT_LOAD_GROUP,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Stream model weights with RunAI, offloading opted-in CPU tensors out of
    the GPU pass into a concurrent ``SafetensorsStreamer`` CPU pass."""
    load_specs = _collect_cpu_load_params(model)
    distributed = _is_distributed_stream(is_distributed, load_group)
    # Every rank in a distributed load must enter _all_gather_names together,
    # even PP stages whose local layers hold no opted-in CPU tables.
    weight_map = (
        _load_index_weight_map(hf_folder, index_file)
        if (load_specs or distributed)
        else None
    )
    if weight_map is not None:
        entries, indexed_paths = _resolve_indexed_entries(
            hf_folder, hf_weights_files, weight_map
        )
        local_cpu: Dict[str, Tuple[str, RunaiCpuLoadSpec]] = {}
        if load_specs:
            for ckpt_name, full_path in entries:
                spec = _match_cpu_load_spec(ckpt_name, prefix, load_specs)
                if spec is not None:
                    local_cpu[ckpt_name] = (full_path, spec)

        excluded_names = set(local_cpu)
        if distributed:
            for names in _all_gather_names(excluded_names):
                excluded_names.update(names)

        if excluded_names:
            plan = _plan_cpu_offload(
                hf_weights_files=hf_weights_files,
                entries=entries,
                indexed_paths=indexed_paths,
                local_cpu=local_cpu,
                excluded_names=excluded_names,
            )
            if plan.cpu_targets and plan.gpu_files:
                return _overlap_gpu_and_cpu_streams(
                    plan,
                    is_distributed=is_distributed,
                    target_device=target_device,
                    load_group=load_group,
                )
            return _run_cpu_offload_plan_serially(
                plan,
                is_distributed=is_distributed,
                target_device=target_device,
                load_group=load_group,
            )

    return runai_safetensors_weights_iterator(
        hf_weights_files,
        is_distributed,
        target_device,
        load_group=load_group,
    )
