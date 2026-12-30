"""RunAI Model Streamer orchestration for CPU-offloaded row-sharded tables.

Layers with contiguous CPU row-sharded tables (e.g. ``EngramEmbedding``) expose
``cpu_row_slice_target(param) -> ((row_start, row_end), dst)`` without importing
any model loader. When ``RunaiModelStreamerLoader`` runs, it discovers those
parameters on demand and:

* drops CPU-only shards from the GPU (distributed) ``SafetensorsStreamer`` pass
  and passes ``exclude_tensor_names`` (``dsx-ai-factory/model-streamer#555``) on
  mixed shards, so giant CPU tables never inflate the GPU ring sizing floor;
* streams only this rank's dim-0 byte range in bounded chunks via RunAI's public
  ``FileStreamer`` + ``FileChunks`` into the caller's CPU buffer, concurrently
  with the GPU pass.
"""

import inspect
import json
import logging
import math
import os
import struct
import threading
import time
from typing import (
    Callable,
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

logger = logging.getLogger(__name__)

# 64 MiB chunks with a 1 GiB host ring pack 16 exact slots without waste
# (under RunAI's default 18-buffer ring target) while bounding host RAM.
_CPU_SLICE_CHUNK_BYTES = 64 * 1024 * 1024
_CPU_SLICE_MEMORY_LIMIT = 1024 * 1024 * 1024
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


def _build_safetensors_dtype_map() -> Dict[str, torch.dtype]:
    dtypes: Dict[str, torch.dtype] = {
        "F64": torch.float64,
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    for st_name, torch_name in (
        ("U64", "uint64"),
        ("U32", "uint32"),
        ("U16", "uint16"),
        ("F8_E4M3", "float8_e4m3fn"),
        ("F8_E4M3FNUZ", "float8_e4m3fnuz"),
        ("F8_E5M2", "float8_e5m2"),
        ("F8_E5M2FNUZ", "float8_e5m2fnuz"),
        ("F8_E8M0", "float8_e8m0fnu"),
    ):
        torch_dtype = getattr(torch, torch_name, None)
        if torch_dtype is not None:
            dtypes[st_name] = torch_dtype
    return dtypes


_SAFETENSORS_DTYPES = _build_safetensors_dtype_map()


@runtime_checkable
class CpuRowSliceProvider(Protocol):
    def cpu_row_slice_target(
        self, param: nn.Parameter
    ) -> Optional[Tuple[Tuple[int, int], torch.Tensor]]: ...


class RunaiCpuSliceLoadSpec(msgspec.Struct, frozen=True):
    row_slice: Tuple[int, int]
    # View of the parameter's CPU storage; must stay valid while loading.
    dst: torch.Tensor


class RunaiStreamerCapabilities(msgspec.Struct, frozen=True):
    # SafetensorsStreamer.stream_files accepts exclude_tensor_names (model-streamer#555).
    exclude_tensor_names: bool = False
    # FileStreamer accepts memory_limit/owned and FileChunks accepts per-range offsets (>=0.17).
    bounded_file_chunks: bool = False


class _CpuOffloadPlan(msgspec.Struct, frozen=True):
    # GPU pass inputs are identical across every rank of a distributed stream.
    gpu_files: Tuple[str, ...]
    exclude_tensor_names: Optional[Tuple[str, ...]]
    # CPU pass inputs are rank-local: ckpt_name -> (shard_path, spec).
    cpu_slices: Dict[str, Tuple[str, RunaiCpuSliceLoadSpec]]
    skipped_mixed_names: Tuple[str, ...] = ()


def get_runai_streamer_capabilities() -> RunaiStreamerCapabilities:
    """Inspect the installed ``runai_model_streamer`` public signatures."""
    from runai_model_streamer import FileChunks, FileStreamer, SafetensorsStreamer

    try:
        st_params = inspect.signature(SafetensorsStreamer.stream_files).parameters
        fs_params = inspect.signature(FileStreamer.stream_files).parameters
        fc_params = inspect.signature(FileChunks.__init__).parameters
    except (TypeError, ValueError):
        return RunaiStreamerCapabilities()
    return RunaiStreamerCapabilities(
        exclude_tensor_names="exclude_tensor_names" in st_params,
        bounded_file_chunks=(
            "memory_limit" in fs_params
            and "owned" in fs_params
            and "offsets" in fc_params
            and "sizes" in fc_params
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


def _collect_cpu_slice_params(
    model: Optional[nn.Module],
) -> Dict[str, RunaiCpuSliceLoadSpec]:
    if model is None:
        return {}
    specs: Dict[str, RunaiCpuSliceLoadSpec] = {}
    for mod_name, module in model.named_modules():
        if not isinstance(module, CpuRowSliceProvider):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            target = module.cpu_row_slice_target(param)
            if target is None:
                continue
            row_slice, dst = target
            if (
                param.device.type != "cpu"
                or dst.device.type != "cpu"
                or not dst.is_contiguous()
            ):
                continue
            row_start, row_end = row_slice
            if (
                row_start < 0
                or row_end < row_start
                or (row_end - row_start) != dst.shape[0]
            ):
                raise ValueError(
                    f"Invalid RunAI CPU row slice {row_slice} for "
                    f"destination shape {tuple(dst.shape)}"
                )
            full_name = f"{mod_name}.{param_name}" if mod_name else param_name
            specs[full_name] = RunaiCpuSliceLoadSpec(row_slice=row_slice, dst=dst)
    return specs


def _match_cpu_slice_spec(
    ckpt_name: str,
    prefix: str,
    specs: Dict[str, RunaiCpuSliceLoadSpec],
) -> Optional[RunaiCpuSliceLoadSpec]:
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
    local_cpu: Dict[str, Tuple[str, RunaiCpuSliceLoadSpec]],
    excluded_names: Set[str],
    supports_exclude_tensor_names: bool,
) -> _CpuOffloadPlan:
    # Keep unindexed sidecar shards (e.g. auto-added mtp.safetensors) intact.
    gpu_files_set: Set[str] = {p for p in hf_weights_files if p not in indexed_paths}
    excluded_paths: Dict[str, str] = {}
    for ckpt_name, full_path in entries:
        if ckpt_name in excluded_names:
            excluded_paths[ckpt_name] = full_path
        else:
            gpu_files_set.add(full_path)

    # Pure CPU shards drop from gpu_files on every RunAI version; mixed shards
    # need exclude_tensor_names (model-streamer#555) to stay out of the GPU pass.
    shared_excluded: List[str] = []
    skipped_mixed: List[str] = []
    for ckpt_name, full_path in excluded_paths.items():
        if full_path not in gpu_files_set:
            continue
        if supports_exclude_tensor_names:
            shared_excluded.append(ckpt_name)
        else:
            skipped_mixed.append(ckpt_name)

    skipped_mixed_set = set(skipped_mixed)
    routed_cpu = {
        name: entry
        for name, entry in local_cpu.items()
        if name not in skipped_mixed_set
    }
    return _CpuOffloadPlan(
        gpu_files=tuple(p for p in hf_weights_files if p in gpu_files_set),
        exclude_tensor_names=(
            tuple(sorted(shared_excluded)) if shared_excluded else None
        ),
        cpu_slices=routed_cpu,
        skipped_mixed_names=tuple(sorted(skipped_mixed)),
    )


def _read_local_safetensors_header(path: str) -> Tuple[int, Dict[str, object]]:
    with open(path, "rb") as f:
        size_bytes = f.read(8)
        if len(size_bytes) < 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (header_len,) = struct.unpack("<Q", size_bytes)
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Invalid safetensors header size {header_len} in {path}")
        raw = f.read(header_len)
        if len(raw) < header_len:
            raise ValueError(f"Truncated safetensors header body in {path}")
    return 8 + header_len, json.loads(raw)


def _iter_flat_chunks(fs) -> Generator[Tuple[int, int, torch.Tensor], None, None]:
    # FileStreamer.get_chunks() yields [1, N] uint8 views.
    for file_idx, chunk_idx, buf in fs.get_chunks():
        yield file_idx, chunk_idx, buf.reshape(-1)


def _read_remote_safetensors_headers(
    fs, paths: Sequence[str]
) -> Dict[str, Tuple[int, Dict[str, object]]]:
    from runai_model_streamer import FileChunks

    if not paths:
        return {}

    fs.stream_files(
        [FileChunks(i, path, [0], [8]) for i, path in enumerate(paths)],
        device="cpu",
        owned=False,
        memory_limit=_CPU_SLICE_MEMORY_LIMIT,
    )
    header_lens: Dict[int, int] = {}
    for file_idx, _, buf in _iter_flat_chunks(fs):
        if buf.numel() < 8:
            raise ValueError(
                f"Truncated safetensors header length in {paths[file_idx]}"
            )
        (header_len,) = struct.unpack("<Q", buf[:8].numpy().tobytes())
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"Invalid safetensors header size {header_len} in {paths[file_idx]}"
            )
        header_lens[file_idx] = header_len
    if len(header_lens) != len(paths):
        raise ValueError(
            f"Expected {len(paths)} safetensors header lengths, got {len(header_lens)}"
        )

    fs.stream_files(
        [FileChunks(i, paths[i], [8], [header_lens[i]]) for i in range(len(paths))],
        device="cpu",
        owned=False,
        memory_limit=_CPU_SLICE_MEMORY_LIMIT,
    )
    headers: Dict[str, Tuple[int, Dict[str, object]]] = {}
    for file_idx, _, buf in _iter_flat_chunks(fs):
        expected = header_lens[file_idx]
        if buf.numel() < expected:
            raise ValueError(f"Truncated safetensors header body in {paths[file_idx]}")
        headers[paths[file_idx]] = (
            8 + expected,
            json.loads(buf[:expected].numpy().tobytes()),
        )
    if len(headers) != len(paths):
        raise ValueError(
            f"Expected {len(paths)} safetensors headers, got {len(headers)}"
        )
    return headers


def _read_safetensors_headers(
    fs, paths: Sequence[str]
) -> Dict[str, Tuple[int, Dict[str, object]]]:
    local_paths = [p for p in paths if not is_runai_obj_uri(p)]
    remote_paths = [p for p in paths if is_runai_obj_uri(p)]
    headers = {p: _read_local_safetensors_header(p) for p in local_paths}
    if remote_paths:
        headers.update(_read_remote_safetensors_headers(fs, remote_paths))
    return headers


def _resolve_tensor_slice_range(
    *,
    path: str,
    ckpt_name: str,
    data_offset: int,
    header: Dict[str, object],
    spec: RunaiCpuSliceLoadSpec,
) -> Tuple[int, int]:
    meta = header.get(ckpt_name)
    if not isinstance(meta, dict):
        raise ValueError(f"Tensor {ckpt_name!r} not found in {path}")
    st_dtype = meta["dtype"]
    ckpt_dtype = _SAFETENSORS_DTYPES.get(st_dtype)
    if ckpt_dtype is None:
        raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for {ckpt_name}")
    dst = spec.dst
    if ckpt_dtype != dst.dtype:
        raise ValueError(
            f"Checkpoint tensor {ckpt_name!r} has dtype {ckpt_dtype}, "
            f"expected {dst.dtype}"
        )
    shape = tuple(meta["shape"])
    if len(shape) == 0 or shape[1:] != tuple(dst.shape[1:]):
        raise ValueError(
            f"Checkpoint tensor {ckpt_name!r} has shape {shape}, "
            f"expected tail {tuple(dst.shape[1:])}"
        )
    row_start, row_end = spec.row_slice
    if row_end > shape[0]:
        raise ValueError(
            f"Row slice {spec.row_slice} out of bounds for {ckpt_name!r} shape {shape}"
        )
    start_off, end_off = meta["data_offsets"]
    row_bytes = math.prod(shape[1:]) * dst.element_size()
    if start_off < 0 or (end_off - start_off) != shape[0] * row_bytes:
        raise ValueError(
            f"Corrupted data_offsets {meta['data_offsets']} for {ckpt_name!r} "
            f"shape {shape} dtype {st_dtype}"
        )
    slice_offset = data_offset + start_off + row_start * row_bytes
    slice_nbytes = (row_end - row_start) * row_bytes
    if not is_runai_obj_uri(path):
        actual_size = os.path.getsize(path)
        if slice_offset + slice_nbytes > actual_size:
            raise ValueError(
                f"Truncated safetensors file {path}: slice [{slice_offset}, "
                f"{slice_offset + slice_nbytes}) exceeds {actual_size} bytes"
            )
    return slice_offset, slice_nbytes


def _build_chunked_file_requests(
    cpu_slices: Dict[str, Tuple[str, RunaiCpuSliceLoadSpec]],
    headers: Dict[str, Tuple[int, Dict[str, object]]],
) -> Tuple[List[object], Dict[int, List[Tuple[torch.Tensor, int, int]]]]:
    from runai_model_streamer import FileChunks

    by_file: Dict[str, List[Tuple[str, RunaiCpuSliceLoadSpec]]] = {}
    for ckpt_name, (path, spec) in cpu_slices.items():
        by_file.setdefault(path, []).append((ckpt_name, spec))

    requests: List[object] = []
    chunk_targets: Dict[int, List[Tuple[torch.Tensor, int, int]]] = {}
    for path, items in by_file.items():
        data_offset, header = headers[path]
        resolved = [
            (
                *_resolve_tensor_slice_range(
                    path=path,
                    ckpt_name=ckpt_name,
                    data_offset=data_offset,
                    header=header,
                    spec=spec,
                ),
                spec.dst,
            )
            for ckpt_name, spec in items
        ]
        # Submit ranges in ascending file order for sequential storage I/O.
        resolved.sort(key=lambda item: item[0])

        offsets: List[int] = []
        sizes: List[int] = []
        targets: List[Tuple[torch.Tensor, int, int]] = []
        for slice_offset, slice_nbytes, dst in resolved:
            if slice_nbytes == 0:
                continue
            dst_bytes = dst.view(torch.uint8).reshape(-1)
            pos = 0
            while pos < slice_nbytes:
                chunk_len = min(_CPU_SLICE_CHUNK_BYTES, slice_nbytes - pos)
                offsets.append(slice_offset + pos)
                sizes.append(chunk_len)
                targets.append((dst_bytes, pos, chunk_len))
                pos += chunk_len
        if sizes:
            file_id = len(requests)
            requests.append(FileChunks(file_id, path, offsets, sizes))
            chunk_targets[file_id] = targets
    return requests, chunk_targets


def _stream_cpu_slices(
    cpu_slices: Dict[str, Tuple[str, RunaiCpuSliceLoadSpec]],
    *,
    before_close: Optional[Callable[[], None]] = None,
    on_error: Optional[Callable[[BaseException], None]] = None,
) -> List[Tuple[str, torch.Tensor]]:
    from runai_model_streamer import FileStreamer

    unique_paths = list(dict.fromkeys(path for path, _ in cpu_slices.values()))
    with FileStreamer() as fs:
        try:
            headers = _read_safetensors_headers(fs, unique_paths)
            requests, chunk_targets = _build_chunked_file_requests(cpu_slices, headers)
            if requests:
                fs.stream_files(
                    requests,
                    device="cpu",
                    owned=False,
                    memory_limit=_CPU_SLICE_MEMORY_LIMIT,
                )
                total_chunks = sum(len(t) for t in chunk_targets.values())
                received = 0
                for file_idx, chunk_idx, buf in _iter_flat_chunks(fs):
                    dst_bytes, dst_offset, expected_size = chunk_targets[file_idx][
                        chunk_idx
                    ]
                    if buf.numel() != expected_size:
                        raise ValueError(
                            f"Truncated RunAI slice chunk: expected {expected_size} "
                            f"bytes, got {buf.numel()}"
                        )
                    dst_bytes[dst_offset : dst_offset + expected_size].copy_(buf)
                    received += 1
                if received != total_chunks:
                    raise ValueError(
                        f"Incomplete RunAI slice stream: expected {total_chunks} "
                        f"chunks, received {received}"
                    )
            return [(name, spec.dst) for name, (_, spec) in cpu_slices.items()]
        except BaseException as exc:
            if on_error is not None:
                on_error(exc)
            raise
        finally:
            if before_close is not None:
                before_close()


class _OverlapTimings(msgspec.Struct):
    gpu_start: float
    cpu_start: Optional[float] = None
    cpu_done: Optional[float] = None
    gpu_done: Optional[float] = None
    join_done: Optional[float] = None


def _log_overlap_summary(
    timings: _OverlapTimings,
    cpu_slices: Dict[str, Tuple[str, RunaiCpuSliceLoadSpec]],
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
    cpu_gib = sum(spec.dst.nbytes for _, spec in cpu_slices.values()) / (1024**3)
    cpu_rate = cpu_gib / cpu_sec if cpu_sec > 0 else 0.0
    rank0_log(
        f"[RunAI Streamer] Overlapped load finished in {total_sec:.2f}s: "
        f"GPU pass={gpu_sec:.2f}s, "
        f"CPU slices={cpu_sec:.2f}s ({cpu_gib:.2f} GiB, {cpu_rate:.2f} GiB/s), "
        f"tail={tail_side} (+{tail_sec:.2f}s)"
    )


def _overlap_gpu_and_cpu_streams(
    plan: _CpuOffloadPlan,
    *,
    is_distributed: bool,
    target_device: str,
    load_group: Optional[LoadGroup],
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    cpu_shard_count = len({path for path, _ in plan.cpu_slices.values()})
    rank0_log(
        f"[RunAI Streamer] Streaming {len(plan.cpu_slices)} CPU slice tensor(s) "
        f"from {cpu_shard_count} shard(s) concurrently with the GPU pass "
        f"({len(plan.gpu_files)} shard(s))"
    )
    gpu_drained = threading.Event()
    cpu_results: List[Tuple[str, torch.Tensor]] = []
    cpu_error: List[BaseException] = []
    timings = _OverlapTimings(gpu_start=time.perf_counter())

    def _wait_gpu_before_close() -> None:
        timings.cpu_done = time.perf_counter()
        gpu_drained.wait()

    def _run_cpu_stream() -> None:
        try:
            cpu_results.extend(
                _stream_cpu_slices(
                    plan.cpu_slices,
                    before_close=_wait_gpu_before_close,
                    on_error=cpu_error.append,
                )
            )
        except BaseException:
            # Already recorded via on_error before before_close waited.
            pass

    cpu_thread = threading.Thread(target=_run_cpu_stream, name="runai-cpu-slice-stream")

    def _start_cpu_stream() -> None:
        timings.cpu_start = time.perf_counter()
        cpu_thread.start()

    # Coordinate teardown so pre-#543 S3Stop cannot cancel an active peer
    # streamer while the other is still reading.
    def _close_gpu_after_cpu() -> None:
        timings.gpu_done = time.perf_counter()
        gpu_drained.set()
        if cpu_thread.ident is not None:
            cpu_thread.join()
        timings.join_done = time.perf_counter()

    # Start the CPU thread only after stream_files() finishes rank discovery on
    # the main thread, avoiding a setenv/getenv race on PROCESS_GROUP_SIZE.
    gpu_iter = runai_safetensors_weights_iterator(
        list(plan.gpu_files),
        is_distributed,
        target_device,
        load_group=load_group,
        exclude_tensor_names=plan.exclude_tensor_names,
        after_stream_start=_start_cpu_stream,
        before_close=_close_gpu_after_cpu,
    )
    try:
        for item in gpu_iter:
            if cpu_error:
                raise cpu_error[0]
            yield item
    finally:
        gpu_drained.set()
        gpu_iter.close()
        if cpu_thread.ident is not None:
            cpu_thread.join()

    if cpu_error:
        raise cpu_error[0]
    _log_overlap_summary(timings, plan.cpu_slices)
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
    if plan.cpu_slices:
        yield from _stream_cpu_slices(plan.cpu_slices)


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
    """Stream model weights with RunAI, offloading opted-in CPU row slices out of
    the GPU pass into bounded ``FileStreamer`` byte-range reads."""
    slice_specs = _collect_cpu_slice_params(model)
    distributed = _is_distributed_stream(is_distributed, load_group)
    caps = (
        get_runai_streamer_capabilities()
        if (slice_specs or distributed)
        else RunaiStreamerCapabilities()
    )
    # Every rank in a distributed load must enter _all_gather_names together,
    # even PP stages whose local layers hold no opted-in CPU tables.
    split_candidate = caps.bounded_file_chunks and (bool(slice_specs) or distributed)
    if slice_specs and not caps.bounded_file_chunks:
        rank0_log(
            "[RunAI Streamer] Installed runai_model_streamer lacks bounded "
            "FileStreamer slice support (>=0.17.0); using the single-pass load."
        )

    weight_map = (
        _load_index_weight_map(hf_folder, index_file) if split_candidate else None
    )
    if split_candidate and weight_map is not None:
        entries, indexed_paths = _resolve_indexed_entries(
            hf_folder, hf_weights_files, weight_map
        )
        local_cpu: Dict[str, Tuple[str, RunaiCpuSliceLoadSpec]] = {}
        if slice_specs:
            for ckpt_name, full_path in entries:
                spec = _match_cpu_slice_spec(ckpt_name, prefix, slice_specs)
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
                supports_exclude_tensor_names=caps.exclude_tensor_names,
            )
            if plan.skipped_mixed_names:
                rank0_log(
                    "[RunAI Streamer] Keeping "
                    f"{len(plan.skipped_mixed_names)} mixed-shard CPU tensor(s) in "
                    "the main pass because installed runai_model_streamer lacks "
                    "exclude_tensor_names (dsx-ai-factory/model-streamer#555)."
                )
            if plan.cpu_slices and plan.gpu_files:
                return _overlap_gpu_and_cpu_streams(
                    plan,
                    is_distributed=is_distributed,
                    target_device=target_device,
                    load_group=load_group,
                )
            if (
                plan.cpu_slices
                or plan.exclude_tensor_names is not None
                or len(plan.gpu_files) < len(hf_weights_files)
            ):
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
