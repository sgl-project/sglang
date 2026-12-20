"""Load safetensors shards into device memory through pinned host buffers.

The mmap iterators hand out pageable host tensors, so every weight loader's
copy to the device is a pageable H2D copy issued from Python. Here reader
threads pread each shard into their own pinned buffer and upload it, and the
weight loaders receive device tensors: their copies become device-to-device.
"""

import collections
import concurrent.futures
import json
import os
import struct
import threading
from typing import Deque, Dict, Generator, List, Tuple

import torch
from tqdm.auto import tqdm

# Arbitrary; large enough that the per-chunk Python overhead does not show.
_CHUNK_BYTES = 64 << 20
# Shards uploaded ahead of the one being consumed; bounds the transient device
# memory to this many shards on top of the model's own parameters.
_SHARDS_IN_FLIGHT = 2

SAFETENSORS_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "U16": torch.uint16,
    "I32": torch.int32,
    "U32": torch.uint32,
    "I64": torch.int64,
    "U64": torch.uint64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E8M0": torch.float8_e8m0fnu,
}


def read_safetensors_header(path: str) -> Tuple[Dict[str, dict], int]:
    """The shard's tensor table and the file offset its tensor data starts at."""
    with open(path, "rb") as f:
        (header_bytes,) = struct.unpack("<Q", f.read(8))
        tensors = json.loads(f.read(header_bytes))
    tensors.pop("__metadata__", None)
    return tensors, 8 + header_bytes


def _release_pinned(buffers: list) -> None:
    """Give pinned staging buffers back to the system. Freed pinned memory
    otherwise stays in torch's host allocator, which the system counts as used
    for as long as the process lives."""
    buffers.clear()
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        torch.accelerator.empty_host_cache()


class _PinnedUploader:
    def __init__(self, *, device: torch.device, num_threads: int):
        self._device = device
        self._local = threading.local()
        # every thread's staging buffer, to release them together
        self._staging: List[torch.Tensor] = []
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=num_threads, thread_name_prefix="pinned-upload"
        )

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._local = threading.local()
        _release_pinned(self._staging)

    def start_shard(
        self, path: str
    ) -> Tuple[Dict[str, dict], torch.Tensor, List[concurrent.futures.Future]]:
        tensors, data_start = read_safetensors_header(path)
        data_bytes = os.path.getsize(path) - data_start
        device_data = torch.empty(data_bytes, dtype=torch.uint8, device=self._device)
        futures = [
            self._executor.submit(
                self._upload_chunk,
                path=path,
                file_offset=data_start + offset,
                target=device_data[offset : offset + _CHUNK_BYTES],
            )
            for offset in range(0, data_bytes, _CHUNK_BYTES)
        ]
        return tensors, device_data, futures

    def _upload_chunk(self, *, path: str, file_offset: int, target: torch.Tensor):
        staging = getattr(self._local, "staging", None)
        if staging is None:
            if self._device.type == "cuda":
                torch.cuda.set_device(self._device)
            staging = torch.empty(_CHUNK_BYTES, dtype=torch.uint8)
            if self._device.type != "cpu":
                staging = staging.pin_memory()
            self._local.staging = staging
            self._staging.append(staging)
        size = target.numel()
        view = memoryview(staging.numpy())[:size]
        fd = os.open(path, os.O_RDONLY)
        try:
            done = 0
            while done < size:
                read = os.preadv(fd, [view[done:]], file_offset + done)
                if read == 0:
                    raise EOFError(f"{path} ended {size - done} bytes early")
                done += read
        finally:
            os.close(fd)
        target.copy_(staging[:size])


def _tensor_from_device_data(device_data: torch.Tensor, info: dict) -> torch.Tensor:
    dtype = SAFETENSORS_DTYPES[info["dtype"]]
    start, end = info["data_offsets"]
    raw = device_data[start:end]
    if start % dtype.itemsize != 0:
        # A dtype view needs the storage offset to be a multiple of the item size.
        raw = raw.clone()
    return raw.view(dtype).view(info["shape"])


def pinned_upload_safetensors_weights_iterator(
    hf_weights_files: List[str],
    *,
    device: torch.device,
    num_threads: int,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the safetensors files as tensors on `device`."""
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )
    uploader = _PinnedUploader(device=device, num_threads=num_threads)
    files = iter(hf_weights_files)
    in_flight: Deque[tuple] = collections.deque()

    def start_next() -> None:
        path = next(files, None)
        if path is not None:
            in_flight.append(uploader.start_shard(path))

    try:
        for _ in range(_SHARDS_IN_FLIGHT):
            start_next()
        with tqdm(
            total=len(hf_weights_files),
            desc="Uploading safetensors checkpoint shards",
            disable=not enable_tqdm,
        ) as progress:
            while in_flight:
                tensors, device_data, futures = in_flight.popleft()
                for future in futures:
                    future.result()
                start_next()
                for name in sorted(tensors):
                    yield name, _tensor_from_device_data(device_data, tensors[name])
                del device_data
                # Return the shard's block to the driver now: left in the caching
                # allocator it gets split by later small allocations and can no
                # longer be released, which shrinks the KV pool sized after loading.
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                progress.update(1)
    finally:
        uploader.close()
