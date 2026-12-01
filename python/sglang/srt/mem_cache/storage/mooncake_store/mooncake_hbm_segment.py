"""Device memory an engine lends to the Mooncake global pool.

The engine keeps only the KV pool it needs (bounded by --max-total-tokens);
the rest of its KV budget becomes a Mooncake segment that every engine on the
fabric can read and write, so HBM joins the cluster-wide cache pool.
"""

from __future__ import annotations

import ctypes
import logging

import torch

logger = logging.getLogger(__name__)

# Mooncake rejects segments whose base or size is not slab aligned.
SEGMENT_ALIGNMENT = 4 << 20


def parse_hbm_segment_size(value) -> int | str:
    """Bytes as an int, a "<n>gb"/"<n>mb" string, or "auto"; 0 disables."""
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    text = str(value).strip().lower()
    if text in ("", "0"):
        return 0
    if text == "auto":
        return "auto"
    for suffix, scale in (("gb", 1 << 30), ("mb", 1 << 20)):
        if text.endswith(suffix):
            return int(float(text[: -len(suffix)]) * scale)
    return int(text)


def startup_hbm_segment_size() -> int | str:
    """`hbm_segment_size` this worker was started with, from the Mooncake linker
    config. It applies with the linker off too: such a worker only lends."""
    from sglang.srt.runtime_context import get_memory

    memory = get_memory()
    config = memory.unified_cache_external_linker_config
    if memory.unified_cache_external_linker_backend != "mooncake" or not config:
        return 0
    return parse_hbm_segment_size(config.get("hbm_segment_size"))


def reserved_hbm_segment_bytes() -> int:
    """Device memory the KV pool must leave free for an explicit lend size.
    "auto" lends what is left once the pool exists, so it reserves nothing."""
    size = startup_hbm_segment_size()
    if size == "auto":
        return 0
    return max(0, size) // SEGMENT_ALIGNMENT * SEGMENT_ALIGNMENT


def resolve_hbm_segment_bytes(
    size: int | str, *, device: int, mem_fraction_static: float
) -> int:
    """With "auto", lend the free memory beyond the runtime slack that
    --mem-fraction-static reserves; KV pools and weights are already resident."""
    if size == "auto":
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        size = free_bytes - int(total_bytes * (1 - mem_fraction_static))
    return max(0, size) // SEGMENT_ALIGNMENT * SEGMENT_ALIGNMENT


def _fabric_supported(device: int) -> bool:
    from cuda.bindings import driver

    err, supported = driver.cuDeviceGetAttribute(
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
        device,
    )
    return err == driver.CUresult.CUDA_SUCCESS and bool(supported)


class MooncakeHbmSegment:
    """One device allocation mounted as a Mooncake segment for its lifetime."""

    def __init__(self, *, store, size: int, protocol: str, device: int):
        self.store = store
        self.size = size
        self.device = device
        # Fabric memory is what MNNVL peers can import; it is RDMA capable too.
        self.fabric = _fabric_supported(device)
        self.ptr = self._allocate()
        result = store.mount_segment(self.ptr, size, protocol, f"cuda:{device}")
        if result["ret"] != 0:
            self._free()
            raise RuntimeError(f"Mooncake mount_segment failed: ret={result['ret']}")
        self.segment_ids = list(result["segment_ids"])
        logger.info(
            "Lent %.2f GB of cuda:%d to the Mooncake pool (protocol=%s, fabric=%s).",
            size / (1 << 30),
            device,
            protocol,
            self.fabric,
        )

    def _allocate(self) -> int:
        with torch.cuda.device(self.device):
            if self.fabric:
                ptr = self._nvlink_lib().mc_nvlink_malloc(self.size, self.device, None)
                if not ptr:
                    raise RuntimeError("mc_nvlink_malloc returned a null pointer")
                return ptr
            from cuda.bindings import runtime

            err, ptr = runtime.cudaMalloc(self.size)
            if err != runtime.cudaError_t.cudaSuccess:
                raise RuntimeError(f"cudaMalloc({self.size}) failed: {err}")
            return int(ptr)

    def _free(self) -> None:
        with torch.cuda.device(self.device):
            if self.fabric:
                self._nvlink_lib().mc_nvlink_free(
                    self.ptr, self.size, self.device, None
                )
            else:
                from cuda.bindings import runtime

                runtime.cudaFree(self.ptr)

    @staticmethod
    def _nvlink_lib():
        from mooncake.fabric_allocator_utils import get_mooncake_so_path

        lib = ctypes.CDLL(
            get_mooncake_so_path(
                "nvlink_allocator.so",
                "Lending HBM needs a Mooncake build with nvlink_allocator.so.",
            )
        )
        lib.mc_nvlink_malloc.argtypes = [
            ctypes.c_ssize_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.mc_nvlink_malloc.restype = ctypes.c_void_p
        lib.mc_nvlink_free.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ssize_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.mc_nvlink_free.restype = None
        return lib

    def close(self) -> None:
        if self.store.unmount_segment(self.segment_ids) != 0:
            # Peers may still hold the mapping; leaking beats a use-after-free.
            logger.error("Mooncake unmount of the lent HBM failed; leaking it.")
            return
        self._free()
