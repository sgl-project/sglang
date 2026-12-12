"""NPU backend for paged-experts device-side kernels and pinned host memory.

Replaces the CUDA JIT kernels in ``paged_experts.cuh`` on Ascend:
- ``npu_paged_experts_decide`` runs as a single-program Triton-Ascend kernel on
  the NPU.
- Decode uses a compact device-side LRU plan and submits active transfers from all
  weight tensors in one MemFabric sparse_copy call. If MemFabric is unavailable,
  Triton gather_rows copies the same compact plan.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Sequence
from functools import partial
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_ACL_BASE_FORMATS = (0, 1, 2)  # NCHW, NHWC, ND
_ACL_MEMCPY_HOST_TO_DEVICE = 1
_ACL_MEMCPY_DEVICE_TO_HOST = 2

# Maps host tensor storage data_ptr -> device virtual address (DVA) when
# registered via MemFabric or ACL.
_HOST_DVA_MAP: Dict[int, int] = {}

# Maps (src_ptr, dst_ptr, count_ptr) -> (hosts, gpus, row_bytes, workspace)
# so npu_paged_experts_decide can fuse MemFabric descriptor preparation into
# decide_and_prepare_kernel without modifying shared executor/store code.
_DECIDE_TARGETS: Dict[tuple[int, int, int], tuple] = {}


def _unregister_decide_target(
    key: tuple[int, int, int], workspace: "NPUSparsePageIn"
) -> None:
    entry = _DECIDE_TARGETS.get(key)
    if entry is not None and entry[3] is workspace:
        _DECIDE_TARGETS.pop(key, None)


def _try_import_triton():
    import triton
    import triton.language as tl

    return triton, tl


def _build_triton_kernels():
    from sglang.kernels.ops.moe.paged_experts_npu_policy import (
        _prepare_gather_descriptors_kernel,
        decide_and_prepare_kernel,
        decide_kernel,
    )

    return (
        decide_kernel,
        decide_and_prepare_kernel,
        _prepare_gather_descriptors_kernel,
    )


_KERNELS = None


def _get_kernels():
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = _build_triton_kernels()
    return _KERNELS


def _query_dva(ptr: int, pinned: Optional[torch.Tensor] = None) -> int:
    """Resolve the device-visible address (DVA) for a registered host pointer."""
    # Query the registration table without handing foreign pointers to a pool.
    if pinned is not None:
        try:
            from sgl_kernel_npu.operators.mem_cache.memfabric.host_memory import (
                lookup_host_dva,
            )

            dva = lookup_host_dva(pinned)
            if dva:
                return int(dva)
        except ImportError:
            pass

    # Try ACL runtime DVA lookup (valid for aclrtHostRegister-mapped memory).
    try:
        import acl

        ret = acl.rt.host_get_device_pointer(ptr, 0)
        if isinstance(ret, tuple):
            dev_ptr, rc = ret[0], ret[1]
            if rc == 0 and dev_ptr:
                return int(dev_ptr)
        elif ret:
            return int(ret)
    except Exception:
        pass

    return 0


def npu_host_device_pointer(pinned: torch.Tensor) -> int:
    """Return the device-visible address (DVA) of a pinned host tensor on NPU."""
    ptr = pinned.data_ptr()
    if ptr in _HOST_DVA_MAP:
        return _HOST_DVA_MAP[ptr]
    dva = _query_dva(ptr, pinned)
    if not dva:
        # Both MTE and gather_rows dereference this address on the NPU.
        from sgl_kernel_npu.operators.mem_cache.memfabric.host_memory import (
            register_acl_host_memory,
        )

        dva = int(register_acl_host_memory(pinned).device_ptr)
    _HOST_DVA_MAP[ptr] = dva
    weakref.finalize(pinned, _HOST_DVA_MAP.pop, ptr, None)
    return dva


def npu_paged_experts_decide(
    topk: torch.Tensor,
    topk_weights: torch.Tensor,
    step: torch.Tensor,
    slot_expert: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_lastuse: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    run_ids: torch.Tensor,
    run_w: torch.Tensor,
) -> None:
    triton, _ = _try_import_triton()
    t_size = topk.numel()
    e_size = expert_slot.numel()
    k_size = slot_expert.numel()
    block_t = max(1, triton.next_power_of_2(t_size))
    block_k = max(1, triton.next_power_of_2(k_size))

    key = (src.data_ptr(), dst.data_ptr(), count.data_ptr())
    target = _DECIDE_TARGETS.get(key)
    if target is not None:
        hosts, gpus, row_bytes, workspace = target
        p_size = row_bytes.numel()
        if (
            workspace.sparse_copy is not None
            and p_size > 0
            and src.numel() == k_size
            and p_size * k_size <= workspace.sources.numel()
        ):
            _, decide_and_prepare_kernel, _ = _get_kernels()
            decide_and_prepare_kernel[(1,)](
                topk,
                topk_weights,
                step,
                slot_expert,
                expert_slot,
                slot_lastuse,
                src,
                dst,
                count,
                run_ids,
                run_w,
                hosts,
                gpus,
                row_bytes,
                workspace.sources,
                workspace.destinations,
                workspace.lengths,
                workspace.num_descriptors,
                T=t_size,
                E=e_size,
                K=k_size,
                P=p_size,
                BLOCK_P=triton.next_power_of_2(p_size),
                ADDRESS_TABLES=hosts.ndim == 2,
                BLOCK_T=block_t,
                BLOCK_K=block_k,
            )
            workspace._prepared = True
            return

    decide_kernel, _, _ = _get_kernels()
    decide_kernel[(1,)](
        topk,
        topk_weights,
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        src,
        dst,
        count,
        run_ids,
        run_w,
        T=t_size,
        E=e_size,
        K=k_size,
        BLOCK_T=block_t,
        BLOCK_K=block_k,
    )


class NPUSparsePageIn:
    """Stable device descriptor buffers for a layer's graph replays."""

    def __init__(self, num_tables, num_slots, device, layout=None, sparse_copy=None):
        self.layout = layout
        self.sparse_copy = sparse_copy
        self._prepare = None
        self._prepared = False
        if sparse_copy is None:
            return
        entries = num_tables * num_slots
        self.sources = torch.empty(entries, dtype=torch.int64, device=device)
        self.destinations = torch.empty_like(self.sources)
        self.lengths = torch.empty(entries, dtype=torch.uint32, device=device)
        self.num_descriptors = torch.empty(1, dtype=torch.uint32, device=device)

    def copy(self, hosts, gpus, row_bytes, src, dst, count):
        p, k = row_bytes.numel(), src.numel()
        if not p or not k:
            return
        if self.sparse_copy is not None:
            if self._prepared:
                self._prepared = False
            else:
                if self._prepare is None:
                    _, _, self._prepare = _get_kernels()
                self._prepare[(1,)](
                    hosts,
                    gpus,
                    row_bytes,
                    src,
                    dst,
                    count,
                    self.sources,
                    self.destinations,
                    self.lengths,
                    self.num_descriptors,
                    P=p,
                    K=k,
                    BLOCK_P=1 << (p - 1).bit_length(),
                    ADDRESS_TABLES=hosts.ndim == 2,
                )
                key = (src.data_ptr(), dst.data_ptr(), count.data_ptr())
                entry = _DECIDE_TARGETS.get(key)
                if entry is None or entry[3] is not self:
                    _DECIDE_TARGETS[key] = (hosts, gpus, row_bytes, self)
                    weakref.finalize(src, _unregister_decide_target, key, self)
            self.sparse_copy(
                self.sources,
                self.destinations,
                self.lengths,
                self.num_descriptors,
                src.device,
            )
            return

        from sglang.kernels.ops.moe.paged_experts_npu_gather import triton_page_in

        triton_page_in(hosts, gpus, row_bytes, src, dst, count, self.layout)


def bind_gather(
    host_ptrs: Sequence[int],
    device_ptrs: Sequence[int],
    row_bytes: Sequence[int],
    gather_args: Sequence[torch.Tensor],
    num_slots: int,
    device: torch.device,
    *,
    num_experts: Optional[int] = None,
    sparse_copy=None,
) -> Callable:
    """Keep this layer's sparse-copy workspace and physical row layout for graph replay."""
    # The mapped-row kernel tiles physical bytes, including padded NZ rows.
    layout = []
    for host_ptr, gpu_ptr, size in zip(host_ptrs, device_ptrs, row_bytes):
        word_bytes = 4 if (host_ptr | gpu_ptr | size) % 4 == 0 else 2
        layout.append((size // word_bytes, word_bytes))
    if sparse_copy is not None and any(size >= 1 << 32 for size in row_bytes):
        raise RuntimeError(
            "Paged experts: MemFabric sparse_copy requires each expert row to be < 4 GiB"
        )
    workspace = NPUSparsePageIn(
        len(host_ptrs), num_slots, device, layout, sparse_copy
    )

    hosts, gpus, sizes = gather_args
    if sparse_copy is not None and num_experts is not None and len(row_bytes) > 0:
        # Expert rows and slot rows keep their physical layout throughout graph replay.
        rows = torch.arange(
            max(num_experts, num_slots), dtype=torch.int64, device=device
        )
        offsets = rows[:, None] * sizes
        hosts = hosts + offsets[:num_experts]
        gpus = gpus + offsets[:num_slots]

    def _gather(src, dst, count, *, blocks=256):
        del blocks
        workspace.copy(hosts, gpus, sizes, src, dst, count)

    return _gather


def npu_paged_experts_gather(
    hosts: torch.Tensor,
    gpus: torch.Tensor,
    row_bytes: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    blocks: int = 256,
) -> None:
    del blocks
    # Raw callers provide addresses without an owning MemFabric pool.
    from sglang.kernels.ops.moe.paged_experts_npu_gather import triton_page_in

    triton_page_in(hosts, gpus, row_bytes, src, dst, count)


def is_opaque_npu_tensor(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` resides on NPU in a non-ND opaque format (e.g. FRACTAL_NZ)."""
    if tensor.device.type != "npu":
        return False
    fmt = int(torch.ops.npu.get_npu_format(tensor))
    return fmt not in _ACL_BASE_FORMATS


def get_npu_format(tensor: torch.Tensor) -> int:
    """Return the ACL format integer of an NPU tensor (2 = ND, 29 = FRACTAL_NZ)."""
    return int(torch.ops.npu.get_npu_format(tensor))


def npu_storage_nbytes(tensor: torch.Tensor) -> int:
    """Actual physical byte size of an NPU tensor's backing storage."""
    if tensor.device.type != "npu":
        return tensor.numel() * tensor.element_size()
    try:
        import torch_npu

        storage_elems = int(torch_npu.get_storage_size(tensor))
        nbytes = storage_elems * tensor.element_size()
        if nbytes > 0:
            return nbytes
    except Exception:
        pass
    return int(tensor.untyped_storage().nbytes())


def npu_row_nbytes(tensor: torch.Tensor) -> int:
    """Physical bytes per expert row (axis 0) of an NPU tensor."""
    if tensor.shape[0] == 0:
        return 0
    total = npu_storage_nbytes(tensor)
    if total % tensor.shape[0] != 0:
        raise RuntimeError(
            f"Opaque NPU tensor storage ({total} bytes) is not evenly divisible by "
            f"{tensor.shape[0]} expert slots"
        )
    return total // tensor.shape[0]


def npu_copy_storage_d2h(
    host_dst: torch.Tensor, gpu_src: torch.Tensor, num_rows: Optional[int] = None
) -> None:
    """Copy raw physical storage bytes of ``num_rows`` leading experts from NPU to CPU."""
    import acl

    rows = gpu_src.shape[0] if num_rows is None else num_rows
    if rows == 0:
        return
    row_bytes = npu_row_nbytes(gpu_src)
    total_bytes = rows * row_bytes
    if total_bytes == 0:
        return
    torch.npu.current_stream(gpu_src.device).synchronize()
    ret = acl.rt.memcpy(
        host_dst.data_ptr(),
        total_bytes,
        gpu_src.untyped_storage().data_ptr(),
        total_bytes,
        _ACL_MEMCPY_DEVICE_TO_HOST,
    )
    if ret != 0:
        raise RuntimeError(f"acl.rt.memcpy D2H failed with status={ret}")


def npu_copy_storage_h2d(
    gpu_dst: torch.Tensor,
    host_src: torch.Tensor,
    *,
    num_rows: Optional[int] = None,
    slot_offset: int = 0,
    non_blocking: bool = False,
    row_bytes: Optional[int] = None,
) -> None:
    """Copy raw physical storage bytes from CPU to NPU slot(s) without format conversion."""
    import acl

    rows = host_src.shape[0] if num_rows is None else num_rows
    if rows == 0:
        return
    if row_bytes is None:
        row_bytes = npu_row_nbytes(gpu_dst)
    total_bytes = rows * row_bytes
    if total_bytes == 0:
        return
    dst_ptr = gpu_dst.untyped_storage().data_ptr() + slot_offset * row_bytes
    src_ptr = host_src.data_ptr()
    stream = torch.npu.current_stream(gpu_dst.device)
    stream_ptr = (
        int(getattr(stream, "npu_stream", None) or getattr(stream, "cuda_stream", 0))
        if non_blocking
        else 0
    )
    if non_blocking and stream_ptr:
        ret = acl.rt.memcpy_async(
            dst_ptr,
            total_bytes,
            src_ptr,
            total_bytes,
            _ACL_MEMCPY_HOST_TO_DEVICE,
            stream_ptr,
        )
        if ret != 0:
            raise RuntimeError(f"acl.rt.memcpy_async H2D failed with status={ret}")
    else:
        stream.synchronize()
        ret = acl.rt.memcpy(
            dst_ptr,
            total_bytes,
            src_ptr,
            total_bytes,
            _ACL_MEMCPY_HOST_TO_DEVICE,
        )
        if ret != 0:
            raise RuntimeError(f"acl.rt.memcpy H2D failed with status={ret}")


def npu_alloc_opaque_slot_table(
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    npu_format: int,
) -> torch.Tensor:
    """Allocate a K-slot NPU tensor with the preserved ACL format descriptor."""
    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat, npu_format_cast

    raw = torch.empty(shape, dtype=dtype, device=device)
    try:
        acl_fmt = NPUACLFormat(npu_format)
    except ValueError:
        acl_fmt = None
    if acl_fmt is not None:
        return npu_format_cast(raw, acl_fmt)
    return torch.ops.npu.npu_format_cast(raw, npu_format)


def _not_implemented(op_name: str, /, *args, **kwargs) -> None:
    raise NotImplementedError(f"{op_name} is not implemented for 'npu'")


# Standard kernel-backend aliases matching ``sglang.kernels.ops.moe.paged_experts``.
paged_experts_decide = npu_paged_experts_decide
paged_experts_gather = npu_paged_experts_gather
paged_experts_host_device_pointer = npu_host_device_pointer

# The NPU backend does not yet support precopy planning or disk-tier offloading.
paged_experts_precopy_plan = partial(_not_implemented, "paged_experts_precopy_plan")
paged_experts_rows_to_slots = partial(_not_implemented, "paged_experts_rows_to_slots")
paged_experts_tiered_plan = partial(_not_implemented, "paged_experts_tiered_plan")
paged_experts_await_rows = partial(_not_implemented, "paged_experts_await_rows")
