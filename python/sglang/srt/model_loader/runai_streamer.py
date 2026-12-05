"""RunAI Model Streamer orchestration for CPU-offloaded weights and draft filtering.

A layer opts a CPU parameter in with ``attach_runai_cpu_direct_load``, declaring
the dim-0 row slice this rank owns and the contiguous CPU buffer it lives in
(e.g. an Engram embedding table). The loader then:

* excludes those tensors from the GPU (distributed) pass, so a huge CPU table
  neither inflates the distributed device-ring size nor transits GPU memory;
* streams only this rank's row slice straight into its CPU buffer, on a
  background thread that overlaps the GPU pass.

The ``exclude_tensor_names`` / ``tensor_slices`` / ``tensor_dsts`` arguments come
from https://github.com/dsx-ai-factory/model-streamer/pull/420. Older releases
lack them; the loader then keeps the single-pass behavior.
"""

import inspect
import json
import logging
import os
import threading
from dataclasses import dataclass
from typing import Dict, Generator, List, NamedTuple, Optional, Set, Tuple

import torch
from torch import nn

from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadGroup
from sglang.srt.model_loader.weight_utils import (
    is_runai_distributed_enabled,
    runai_safetensors_weights_iterator,
)
from sglang.srt.utils.log_utils import rank0_log
from sglang.srt.utils.runai_utils import ObjectStorageModel, is_runai_obj_uri

logger = logging.getLogger(__name__)

# Optional parameter attribute holding a RunaiCpuDirectLoadSpec.
RUNAI_CPU_DIRECT_LOAD_ATTR = "_runai_cpu_direct_load"


class RunaiCpuDirectLoadSpec(NamedTuple):
    row_slice: Tuple[int, int]
    # A view of the parameter's storage; it must stay valid while the model loads.
    dst: torch.Tensor


class RunaiStreamerCapabilities(NamedTuple):
    tensor_names: bool = False
    # exclude_tensor_names + tensor_slices + tensor_dsts (model-streamer#420).
    direct_dst: bool = False


@dataclass(frozen=True)
class _CpuOffloadPlan:
    # GPU pass: identical on every rank of a distributed stream.
    gpu_files: List[str]
    gpu_extra: Dict[str, object]
    # CPU pass: this rank's own row slices.
    direct_files: List[str]
    cpu_dsts: Dict[str, torch.Tensor]
    cpu_slices: Dict[str, Tuple[int, int]]


def attach_runai_cpu_direct_load(
    param: nn.Parameter,
    row_slice: Tuple[int, int],
    dst: torch.Tensor,
) -> None:
    """Let RunAI stream this rank's dim-0 ``row_slice`` straight into ``dst``.

    Only contiguous CPU destinations qualify; anything else keeps the regular
    load path through the parameter's ``weight_loader``.
    """
    if (
        param.device.type != "cpu"
        or dst.device.type != "cpu"
        or not dst.is_contiguous()
    ):
        return
    setattr(param, RUNAI_CPU_DIRECT_LOAD_ATTR, RunaiCpuDirectLoadSpec(row_slice, dst))


def get_runai_cpu_direct_load(
    param: nn.Parameter,
) -> Optional[RunaiCpuDirectLoadSpec]:
    return getattr(param, RUNAI_CPU_DIRECT_LOAD_ATTR, None)


def get_runai_streamer_capabilities() -> RunaiStreamerCapabilities:
    """Inspect the installed ``SafetensorsStreamer.stream_files`` signature."""
    from runai_model_streamer import SafetensorsStreamer

    try:
        params = inspect.signature(SafetensorsStreamer.stream_files).parameters
    except (TypeError, ValueError):
        return RunaiStreamerCapabilities()
    return RunaiStreamerCapabilities(
        tensor_names="tensor_names" in params,
        direct_dst=all(
            name in params
            for name in ("exclude_tensor_names", "tensor_slices", "tensor_dsts")
        ),
    )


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
    hf_weights_files: List[str],
    weight_map: Dict[str, str],
) -> Tuple[List[Tuple[str, str]], Set[str]]:
    """Pair each indexed checkpoint tensor name with its matching shard path."""
    by_base = {os.path.basename(p): p for p in hf_weights_files}
    entries: List[Tuple[str, str]] = []
    indexed_paths: Set[str] = set()
    for ckpt_name, shard_file in weight_map.items():
        full_path = by_base.get(os.path.basename(shard_file))
        if full_path is not None:
            entries.append((ckpt_name, full_path))
            indexed_paths.add(full_path)
    return entries, indexed_paths


def _filter_indexed_weights(
    hf_weights_files: List[str],
    weight_map: Dict[str, str],
    prefix: str,
    model: Optional[nn.Module],
) -> Tuple[List[str], Optional[List[str]]]:
    """Narrow shard files and tensor names via ``model.filter_checkpoint_weight_names``.

    Used by draft models (e.g. NextN/MTP or DSpark) sharing a full multi-shard
    checkpoint so RunAI avoids fetching target layers and CPU Engram tables.
    """
    filter_fn = getattr(model, "filter_checkpoint_weight_names", None)
    if not callable(filter_fn):
        return hf_weights_files, None

    entries, indexed_paths = _resolve_indexed_entries(hf_weights_files, weight_map)
    # If any shard is unindexed (e.g. auto-added mtp.safetensors), keep the full
    # file list so unindexed tensors are never silently dropped.
    if not entries or any(p not in indexed_paths for p in hf_weights_files):
        return hf_weights_files, None

    prefixed_to_entry = {prefix + ckpt: (ckpt, path) for ckpt, path in entries}
    kept_prefixed = filter_fn(prefixed_to_entry.keys())
    if not kept_prefixed:
        return hf_weights_files, None

    kept_set = set(kept_prefixed)
    selected_names: List[str] = []
    selected_paths: Set[str] = set()
    for prefixed, (ckpt_name, full_path) in prefixed_to_entry.items():
        if prefixed in kept_set:
            selected_names.append(ckpt_name)
            selected_paths.add(full_path)
    if not selected_names:
        return hf_weights_files, None

    needed_files = [p for p in hf_weights_files if p in selected_paths]
    rank0_log(
        f"[RunAI Streamer] Filtered checkpoint for {type(model).__name__}: "
        f"{len(needed_files)}/{len(hf_weights_files)} shard(s), "
        f"{len(selected_names)}/{len(entries)} tensor(s)"
    )
    return needed_files, selected_names


def _collect_direct_load_params(
    model: Optional[nn.Module],
) -> Dict[str, nn.Parameter]:
    named_parameters = getattr(model, "named_parameters", None)
    if not callable(named_parameters):
        return {}
    return {
        name: param
        for name, param in named_parameters()
        if get_runai_cpu_direct_load(param) is not None
    }


def _match_direct_load_param(
    ckpt_name: str,
    prefix: str,
    params: Dict[str, nn.Parameter],
    model: nn.Module,
) -> Optional[nn.Parameter]:
    """Map a checkpoint tensor name onto an opted-in parameter, trying the raw
    name, the model's DeepSeek HF remap, and a ``model.`` prefix."""
    prefixed = prefix + ckpt_name
    if prefixed in params:
        return params[prefixed]
    remap_fn = getattr(model, "remap_weight_name_to_dpsk_hf_format", None)
    if callable(remap_fn):
        remapped = prefix + remap_fn(ckpt_name)
        if remapped in params:
            return params[remapped]
    if not prefixed.startswith("model."):
        return params.get(f"model.{prefixed}")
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
    """Gather every rank's name list over the world CPU group."""
    from sglang.srt.distributed.parallel_state import get_world_group

    world = get_world_group()
    if world.world_size == torch.distributed.get_world_size():
        return world.all_gather_object(sorted(names))
    gathered: List[Optional[List[str]]] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, sorted(names))
    return gathered


def _plan_cpu_offload(
    hf_weights_files: List[str],
    entries: List[Tuple[str, str]],
    indexed_paths: Set[str],
    local_cpu: Dict[str, Tuple[str, RunaiCpuDirectLoadSpec]],
    excluded_names: Set[str],
    allowed_ckpt_names: Optional[Set[str]],
) -> _CpuOffloadPlan:
    """Split the load into a GPU pass and this rank's direct CPU pass.

    The GPU pass is derived only from ``excluded_names`` (the union of the CPU
    tensors of every rank) and the checkpoint index, so every rank of a
    distributed stream issues the same request even when ranks own different
    CPU tensors (e.g. Engram layers on different PP stages).
    """
    gpu_files: Set[str] = {p for p in hf_weights_files if p not in indexed_paths}
    gpu_names: List[str] = []
    shared_excluded: List[str] = []
    excluded_paths: Dict[str, str] = {}
    for ckpt_name, full_path in entries:
        if allowed_ckpt_names is not None and ckpt_name not in allowed_ckpt_names:
            continue
        if ckpt_name in excluded_names:
            excluded_paths[ckpt_name] = full_path
        else:
            gpu_files.add(full_path)
            gpu_names.append(ckpt_name)
    for ckpt_name, full_path in excluded_paths.items():
        if full_path in gpu_files:
            shared_excluded.append(ckpt_name)

    gpu_extra: Dict[str, object] = {}
    if allowed_ckpt_names is not None:
        if gpu_names:
            gpu_extra["tensor_names"] = gpu_names
    elif shared_excluded:
        gpu_extra["exclude_tensor_names"] = shared_excluded

    direct_paths = {path for path, _ in local_cpu.values()}
    return _CpuOffloadPlan(
        gpu_files=[p for p in hf_weights_files if p in gpu_files],
        gpu_extra=gpu_extra,
        direct_files=[p for p in hf_weights_files if p in direct_paths],
        cpu_dsts={name: spec.dst for name, (_, spec) in local_cpu.items()},
        cpu_slices={name: spec.row_slice for name, (_, spec) in local_cpu.items()},
    )


def _prime_runai_rank_discovery() -> None:
    """Run RunAI's local-rank discovery on the calling thread before spawning a
    concurrent background streamer.

    Discovery writes ``RUNAI_STREAMER_PROCESS_GROUP_SIZE`` into ``os.environ``
    the first time a distributed stream starts; running it up front prevents
    that ``setenv`` from racing ``getenv`` calls in ``libstreamer``'s native
    threads. It is a collective, so every rank must call it. The result is
    cached per job, so the GPU stream adds no second collective.
    """
    try:
        from runai_model_streamer.distributed_streamer.distributed_streamer import (
            _distributedStreamerParams,
        )

        params = _distributedStreamerParams()
        params.broadcast_timeout = params.get_broadcast_timeout()
        params.discover_local_ranks()
    except Exception:
        # A failed discovery marks distribution lost inside runai_model_streamer;
        # the GPU stream then falls back on its own.
        logger.warning("RunAI rank discovery failed", exc_info=True)


def _overlap_gpu_and_cpu_direct_streams(
    plan: _CpuOffloadPlan,
    *,
    is_distributed: bool,
    target_device: str,
    load_group: Optional[LoadGroup],
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Stream CPU direct-dst tensors on a background thread while the GPU pass
    runs, then yield the (already populated) CPU destination tensors.

    Closing a ``libstreamer`` object-storage streamer cancels every S3 client
    in the process (``S3Stop -> cancel_all_reads``), not just its own. Neither
    streamer may close while the other still reads: the CPU streamer stays open
    until the GPU pass drains, and the GPU streamer closes only after the CPU
    thread finishes.
    """
    rank0_log(
        f"[RunAI Streamer] Streaming {len(plan.cpu_dsts)} CPU direct-dst tensor(s) "
        f"from {len(plan.direct_files)} shard(s) concurrently with the GPU pass "
        f"({len(plan.gpu_files)} shard(s))"
    )
    gpu_drained = threading.Event()
    cpu_results: List[Tuple[str, torch.Tensor]] = []
    cpu_error: List[BaseException] = []

    def _run_cpu_stream() -> None:
        try:
            cpu_results.extend(
                runai_safetensors_weights_iterator(
                    plan.direct_files,
                    False,
                    "cpu",
                    load_group=load_group,
                    tensor_names=list(plan.cpu_dsts.keys()),
                    tensor_slices=plan.cpu_slices,
                    tensor_dsts=plan.cpu_dsts,
                    disable_tqdm=True,
                    before_close=gpu_drained.wait,
                )
            )
        except BaseException as exc:
            cpu_error.append(exc)

    cpu_thread = threading.Thread(
        target=_run_cpu_stream, name="runai-cpu-direct-stream"
    )

    def _close_gpu_after_cpu() -> None:
        gpu_drained.set()
        cpu_thread.join()

    gpu_iter = runai_safetensors_weights_iterator(
        plan.gpu_files,
        is_distributed,
        target_device,
        load_group=load_group,
        before_close=_close_gpu_after_cpu,
        **plan.gpu_extra,
    )
    cpu_thread.start()
    try:
        for item in gpu_iter:
            # Fail fast (e.g. a rejected tensor_dsts buffer) instead of only
            # after the whole GPU pass.
            if cpu_error:
                raise cpu_error[0]
            yield item
    finally:
        gpu_drained.set()
        # Runs before_close if the GPU streamer is still open.
        gpu_iter.close()
        cpu_thread.join()

    if cpu_error:
        raise cpu_error[0]
    yield from cpu_results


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
    """Stream model weights with RunAI, applying draft pre-filtering and moving
    opted-in CPU parameters (see ``attach_runai_cpu_direct_load``) out of the
    GPU stream when the installed streamer supports it."""
    has_model_filter = callable(getattr(model, "filter_checkpoint_weight_names", None))
    direct_params = _collect_direct_load_params(model)
    # Every input of `split_candidate` is the same on all ranks of a distributed
    # stream, so the ranks agree on whether to run the collective below.
    distributed = _is_distributed_stream(is_distributed, load_group)
    caps = (
        get_runai_streamer_capabilities()
        if (has_model_filter or direct_params or distributed)
        else RunaiStreamerCapabilities()
    )
    split_candidate = caps.direct_dst and (bool(direct_params) or distributed)
    if direct_params and not caps.direct_dst:
        rank0_log(
            "[RunAI Streamer] The installed runai_model_streamer cannot stream "
            "CPU parameters directly into their buffers (needs "
            "dsx-ai-factory/model-streamer#420); using the single-pass load."
        )

    weight_map = (
        _load_index_weight_map(hf_folder, index_file)
        if (has_model_filter or split_candidate)
        else None
    )

    selected_tensor_names: Optional[List[str]] = None
    if has_model_filter and weight_map is not None:
        needed_files, selected_ckpt_names = _filter_indexed_weights(
            hf_weights_files, weight_map, prefix, model
        )
        if selected_ckpt_names is not None:
            hf_weights_files = needed_files
            selected_tensor_names = selected_ckpt_names if caps.tensor_names else None

    if split_candidate and weight_map is not None:
        allowed = (
            set(selected_tensor_names) if selected_tensor_names is not None else None
        )
        entries, indexed_paths = _resolve_indexed_entries(hf_weights_files, weight_map)
        local_cpu: Dict[str, Tuple[str, RunaiCpuDirectLoadSpec]] = {}
        if direct_params:
            for ckpt_name, full_path in entries:
                if allowed is not None and ckpt_name not in allowed:
                    continue
                param = _match_direct_load_param(
                    ckpt_name, prefix, direct_params, model
                )
                if param is not None:
                    local_cpu[ckpt_name] = (full_path, get_runai_cpu_direct_load(param))

        excluded_names = set(local_cpu)
        if distributed:
            for names in _all_gather_names(excluded_names):
                excluded_names.update(names)

        if excluded_names:
            plan = _plan_cpu_offload(
                hf_weights_files,
                entries,
                indexed_paths,
                local_cpu,
                excluded_names,
                allowed,
            )
            if distributed:
                _prime_runai_rank_discovery()
            if plan.cpu_dsts and plan.gpu_files:
                return _overlap_gpu_and_cpu_direct_streams(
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

    extra_kwargs = (
        {"tensor_names": selected_tensor_names}
        if selected_tensor_names is not None
        else {}
    )
    return runai_safetensors_weights_iterator(
        hf_weights_files,
        is_distributed,
        target_device,
        load_group=load_group,
        **extra_kwargs,
    )


def _run_cpu_offload_plan_serially(
    plan: _CpuOffloadPlan,
    *,
    is_distributed: bool,
    target_device: str,
    load_group: Optional[LoadGroup],
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    # Every rank of a distributed stream runs the GPU pass, even one that owns
    # no CPU tensors itself.
    if plan.gpu_files:
        yield from runai_safetensors_weights_iterator(
            plan.gpu_files,
            is_distributed,
            target_device,
            load_group=load_group,
            **plan.gpu_extra,
        )
    if plan.cpu_dsts:
        yield from runai_safetensors_weights_iterator(
            plan.direct_files,
            False,
            "cpu",
            load_group=load_group,
            tensor_names=list(plan.cpu_dsts.keys()),
            tensor_slices=plan.cpu_slices,
            tensor_dsts=plan.cpu_dsts,
        )
