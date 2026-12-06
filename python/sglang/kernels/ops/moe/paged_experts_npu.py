"""NPU backend for paged-experts device-side kernels and pinned host memory.

Replaces the CUDA JIT kernels in ``paged_experts.cuh`` without requiring UVA
from AI Core compute kernels:
- ``npu_paged_experts_decide`` and ``npu_paged_experts_precopy_plan`` run as
  single-program Triton-Ascend kernels on the NPU.
- ``npu_paged_experts_gather`` prepares per-entry byte descriptors in Triton and
  submits H2D transfers via ``memfabric_hybrid.offload.group_pack_copy`` (in
  chunks of at most 256 entries to fit UB), so the full sequence is capturable in
  ``torch.npu.NPUGraph`` without host synchronization.
"""

from __future__ import annotations

import logging
import math
import weakref
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_MAX_GROUP_ENTRIES = 256
_ACL_BASE_FORMATS = (0, 1, 2)  # NCHW, NHWC, ND
_ACL_MEMCPY_HOST_TO_DEVICE = 1
_ACL_MEMCPY_DEVICE_TO_HOST = 2

# Maps host tensor storage data_ptr -> device virtual address (DVA) when
# registered via MemFabric or ACL.
_HOST_DVA_MAP: Dict[int, int] = {}


def _try_import_triton():
    import triton
    import triton.language as tl

    return triton, tl


def _build_triton_kernels():
    triton, tl = _try_import_triton()

    @triton.jit
    def _paged_experts_decide_kernel(
        Topk,
        Weights,
        Step,
        SlotExpert,
        ExpertSlot,
        SlotLastuse,
        Src,
        Dst,
        Count,
        RunIds,
        RunW,
        T: tl.constexpr,
        E: tl.constexpr,
        K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        t_idx = tl.arange(0, BLOCK_T)
        k_idx = tl.arange(0, BLOCK_K)
        t_mask = t_idx < T
        k_mask = k_idx < K

        topk = tl.load(Topk + t_idx, mask=t_mask, other=-1).to(tl.int32)
        weights = tl.load(Weights + t_idx, mask=t_mask, other=0.0).to(tl.float32)

        now = tl.load(Step) + 1
        tl.store(Step, now)

        # Refresh last-use timestamp for experts already resident in slots.
        valid_e = t_mask & (topk >= 0) & (topk < E)
        safe_e = tl.where(valid_e, topk, 0)
        cur_slots = tl.load(ExpertSlot + safe_e, mask=valid_e, other=-1).to(tl.int32)
        hit = valid_e & (cur_slots >= 0) & (cur_slots < K)
        safe_hit_slots = tl.where(hit, cur_slots, 0)
        # Store `now` into hit slots; inactive lanes write to slot 0 only if masked off.
        tl.store(SlotLastuse + safe_hit_slots, now, mask=hit)

        lastuse = tl.load(SlotLastuse + k_idx, mask=k_mask, other=0).to(tl.int64)
        slot_expert = tl.load(SlotExpert + k_idx, mask=k_mask, other=-1).to(tl.int32)

        int64_max = 9223372036854775807
        n_miss = 0
        for i in range(T):
            e = tl.load(Topk + i).to(tl.int32)
            if e >= 0 and e < E:
                s = tl.load(ExpertSlot + e).to(tl.int32)
                if s < 0:
                    # Pick LRU slot not used in this step (lastuse != now); break ties by lowest slot id.
                    avail = k_mask & (lastuse != now)
                    score = tl.where(avail, (lastuse << 16) | k_idx.to(tl.int64), int64_max)
                    best = tl.min(score, axis=0)
                    if best < int64_max:
                        victim = (best & 0xFFFF).to(tl.int32)
                        old = tl.load(SlotExpert + victim).to(tl.int32)
                        if old >= 0 and old < E:
                            tl.store(ExpertSlot + old, -1)
                        tl.store(SlotExpert + victim, e)
                        tl.store(ExpertSlot + e, victim)
                        tl.store(SlotLastuse + victim, now)
                        lastuse = tl.where(k_idx == victim, now.to(tl.int64), lastuse)
                        tl.store(Src + n_miss, e)
                        tl.store(Dst + n_miss, victim)
                        n_miss += 1

        tl.store(Count, n_miss)

        # Build runner inputs (run_ids, run_w) after all evictions are committed.
        final_slots = tl.load(ExpertSlot + safe_e, mask=valid_e, other=-1).to(tl.int32)
        active_out = valid_e & (final_slots >= 0)
        tl.store(RunIds + t_idx, tl.where(active_out, final_slots, 0), mask=t_mask)
        tl.store(RunW + t_idx, tl.where(active_out, weights, 0.0), mask=t_mask)

    @triton.jit
    def _paged_experts_precopy_plan_kernel(
        Logits,
        Step,
        SlotExpert,
        ExpertSlot,
        SlotLastuse,
        Src,
        Dst,
        Count,
        Last,
        LastStamp,
        Counts,
        TOP_K: tl.constexpr,
        MARGIN: tl.constexpr,
        MAX_COPIES: tl.constexpr,
        E: tl.constexpr,
        K: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        e_idx = tl.arange(0, BLOCK_E)
        k_idx = tl.arange(0, BLOCK_K)
        e_mask = e_idx < E
        k_mask = k_idx < K

        now = tl.load(Step)
        then = tl.load(LastStamp)
        lastuse = tl.load(SlotLastuse + k_idx, mask=k_mask, other=0).to(tl.int64)

        # Tally previous precopy plan.
        used_cnt = 0
        wasted_cnt = 0
        for t in range(K):
            prev_e = tl.load(Last + t).to(tl.int32)
            if prev_e >= 0:
                if prev_e < E:
                    sl = tl.load(ExpertSlot + prev_e).to(tl.int32)
                    if sl >= 0 and sl < K:
                        lu = tl.load(SlotLastuse + sl).to(tl.int32)
                        if lu > then:
                            used_cnt += 1
                        else:
                            wasted_cnt += 1
                    else:
                        wasted_cnt += 1
                else:
                    wasted_cnt += 1
                tl.store(Last + t, -1)

        logits = tl.load(Logits + e_idx, mask=e_mask, other=-float("inf")).to(tl.float32)
        max_logit = tl.max(logits, axis=0)
        denom = tl.sum(tl.where(e_mask, tl.exp(logits - max_logit), 0.0), axis=0)

        # Find top_k + 1 highest logits (tie-break by lowest expert id).
        work = logits
        top_vals_k1 = 0.0
        # Store selected top_k experts in a temporary mask / keep vector.
        keep_slot = k_idx < 0  # all False
        # First pass: find the (top_k + 1)-th value.
        for r in range(TOP_K + 1):
            idx = tl.argmax(work, axis=0)
            val = tl.max(work, axis=0)
            if r == TOP_K:
                top_vals_k1 = val
            work = tl.where(e_idx == idx, -float("inf"), work)

        # Second pass: protect resident predicted experts and pick up to MAX_COPIES.
        work2 = logits
        for r in range(TOP_K):
            idx = tl.argmax(work2, axis=0).to(tl.int32)
            work2 = tl.where(e_idx == idx, -float("inf"), work2)
            if idx >= 0 and idx < E:
                sl = tl.load(ExpertSlot + idx).to(tl.int32)
                if sl >= 0 and sl < K:
                    keep_slot = keep_slot | (k_idx == sl)

        int64_max = 9223372036854775807
        work3 = logits
        n = 0
        skipped = 0
        for r in range(TOP_K):
            idx = tl.argmax(work3, axis=0).to(tl.int32)
            val = tl.max(work3, axis=0)
            work3 = tl.where(e_idx == idx, -float("inf"), work3)
            if idx >= 0 and idx < E and n < MAX_COPIES:
                margin = (tl.exp(val - max_logit) - tl.exp(top_vals_k1 - max_logit)) / denom
                sl = tl.load(ExpertSlot + idx).to(tl.int32)
                if margin > MARGIN and sl < 0:
                    avail = k_mask & (~keep_slot)
                    score = tl.where(avail, (lastuse << 16) | k_idx.to(tl.int64), int64_max)
                    best = tl.min(score, axis=0)
                    if best < int64_max:
                        victim = (best & 0xFFFF).to(tl.int32)
                        old = tl.load(SlotExpert + victim).to(tl.int32)
                        if old >= 0 and old < E:
                            tl.store(ExpertSlot + old, -1)
                        tl.store(SlotExpert + victim, idx)
                        tl.store(ExpertSlot + idx, victim)
                        tl.store(SlotLastuse + victim, now)
                        lastuse = tl.where(k_idx == victim, now.to(tl.int64), lastuse)
                        keep_slot = keep_slot | (k_idx == victim)
                        tl.store(Last + n, idx)
                        tl.store(Src + n, idx)
                        tl.store(Dst + n, victim)
                        n += 1
                else:
                    skipped += 1

        tl.store(Count, n)
        tl.store(LastStamp, now)
        tl.store(Counts + 0, tl.load(Counts + 0) + n)
        tl.store(Counts + 1, tl.load(Counts + 1) + used_cnt)
        tl.store(Counts + 2, tl.load(Counts + 2) + wasted_cnt)
        tl.store(Counts + 3, tl.load(Counts + 3) + skipped)

    @triton.jit
    def _prepare_gather_descriptors_kernel(
        Hosts,
        Gpus,
        RowBytes,
        Src,
        Dst,
        Count,
        OutSrcs,
        OutDsts,
        OutLens,
        P: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        i = tl.arange(0, BLOCK_K)
        n = tl.load(Count).to(tl.int32)
        active = (i < K) & (i < n)
        src_e = tl.load(Src + i, mask=active, other=0).to(tl.int64)
        dst_s = tl.load(Dst + i, mask=active, other=0).to(tl.int64)

        for p in tl.static_range(P):
            h_base = tl.load(Hosts + p).to(tl.int64)
            g_base = tl.load(Gpus + p).to(tl.int64)
            r_bytes = tl.load(RowBytes + p).to(tl.int64)
            s_addr = tl.where(active, h_base + src_e * r_bytes, h_base)
            d_addr = tl.where(active, g_base + dst_s * r_bytes, g_base)
            length = tl.where(active, r_bytes, 0).to(tl.uint32)
            tl.store(OutSrcs + p * K + i, s_addr, mask=i < K)
            tl.store(OutDsts + p * K + i, d_addr, mask=i < K)
            tl.store(OutLens + p * K + i, length, mask=i < K)

    return (
        _paged_experts_decide_kernel,
        _paged_experts_precopy_plan_kernel,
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
    # 1. Try sgl-kernel-npu's host_memory table (used by AclHostMemoryBackend / MemfabricHostMemoryBackend).
    try:
        from sgl_kernel_npu.operators.mem_cache.memfabric import host_memory as hm

        for fn_name in ("get_device_pointer", "get_dva"):
            fn = getattr(hm, fn_name, None)
            if fn is not None:
                arg = pinned if (pinned is not None and fn_name == "get_device_pointer") else ptr
                dva = int(fn(arg))
                if dva > 0:
                    return dva
    except Exception:
        pass

    # 2. Try ACL runtime DVA lookup (valid for aclrtHostRegister-mapped memory).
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

    # 3. Only query memfabric_hybrid.offload when the MemFabric host-memory backend is active,
    #    avoiding noisy GetDva C++ errors on ACL-registered buffers.
    try:
        from sglang.srt.mem_cache.pool_host.npu_host_memory import (
            memfabric_host_memory_enabled,
        )

        if memfabric_host_memory_enabled():
            from memfabric_hybrid import offload

            dva = int(offload.get_dva(ptr))
            if dva > 0:
                return dva
    except Exception:
        pass

    return 0


def alloc_pinned_npu_host(shape, dtype: torch.dtype) -> torch.Tensor:
    """Allocate pinned host memory on NPU, registering DVA when available."""
    nbytes = math.prod(shape) * dtype.itemsize
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype, device="cpu")
    tensor = torch.empty(shape, dtype=dtype, pin_memory=True)
    ptr = tensor.data_ptr()
    dva = _query_dva(ptr, tensor)
    if dva > 0:
        _HOST_DVA_MAP[ptr] = dva
        weakref.finalize(tensor, _HOST_DVA_MAP.pop, ptr, None)
    return tensor


def npu_host_device_pointer(pinned: torch.Tensor) -> int:
    """Return the device-visible address (DVA) of a pinned host tensor on NPU."""
    ptr = pinned.data_ptr()
    if ptr in _HOST_DVA_MAP:
        return _HOST_DVA_MAP[ptr]
    dva = _query_dva(ptr, pinned)
    if dva > 0:
        _HOST_DVA_MAP[ptr] = dva
        weakref.finalize(pinned, _HOST_DVA_MAP.pop, ptr, None)
        return dva
    # Fallback to host pointer (valid for host-side ACL batch copies or unified setups).
    return ptr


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
    decide_kernel, _, _ = _get_kernels()
    t_size = topk.numel()
    e_size = expert_slot.numel()
    k_size = slot_expert.numel()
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
        BLOCK_T=max(1, triton.next_power_of_2(t_size)),
        BLOCK_K=max(1, triton.next_power_of_2(k_size)),
    )


def npu_paged_experts_precopy_plan(
    logits: torch.Tensor,
    top_k: int,
    margin: float,
    max_copies: int,
    step: torch.Tensor,
    slot_expert: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_lastuse: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    last: torch.Tensor,
    last_stamp: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    triton, _ = _try_import_triton()
    _, precopy_kernel, _ = _get_kernels()
    e_size = expert_slot.numel()
    k_size = slot_expert.numel()
    precopy_kernel[(1,)](
        logits,
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        src,
        dst,
        count,
        last,
        last_stamp,
        counts,
        TOP_K=int(top_k),
        MARGIN=float(margin),
        MAX_COPIES=int(max_copies),
        E=e_size,
        K=k_size,
        BLOCK_E=max(1, triton.next_power_of_2(e_size)),
        BLOCK_K=max(1, triton.next_power_of_2(k_size)),
    )


class _NPUGatherWorkspace:
    """Preallocated descriptor buffers for graph-capturable MemFabric group_pack_copy."""

    def __init__(self, p: int, k: int, device: torch.device):
        self.p = p
        self.k = k
        self.out_srcs = torch.empty((p, k), dtype=torch.int64, device=device)
        self.out_dsts = torch.empty((p, k), dtype=torch.int64, device=device)
        self.out_lens = torch.empty((p, k), dtype=torch.uint32, device=device)
        self.chunks = []
        for begin in range(0, k, _MAX_GROUP_ENTRIES):
            end = min(k, begin + _MAX_GROUP_ENTRIES)
            n = end - begin
            self.chunks.append(
                (
                    begin,
                    end,
                    torch.tensor(n, dtype=torch.uint32, device=device),
                    torch.ones(n, dtype=torch.int64, device=device),
                    torch.zeros(n, dtype=torch.int64, device=device),
                )
            )


_GATHER_WORKSPACES: Dict[Tuple[int, int, int], _NPUGatherWorkspace] = {}


def npu_paged_experts_gather(
    hosts: torch.Tensor,
    gpus: torch.Tensor,
    row_bytes: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    blocks: int = 256,
) -> None:
    del blocks  # MemFabric group_pack_copy runs on SDMA/UB independently of SM grid.
    from memfabric_hybrid import offload

    triton, _ = _try_import_triton()
    _, _, prep_kernel = _get_kernels()
    p_size = hosts.numel()
    k_size = src.numel()
    device = hosts.device
    ws_key = (device.index or 0, p_size, k_size)
    ws = _GATHER_WORKSPACES.get(ws_key)
    if ws is None:
        ws = _NPUGatherWorkspace(p_size, k_size, device)
        _GATHER_WORKSPACES[ws_key] = ws

    prep_kernel[(1,)](
        hosts,
        gpus,
        row_bytes,
        src,
        dst,
        count,
        ws.out_srcs,
        ws.out_dsts,
        ws.out_lens,
        P=p_size,
        K=k_size,
        BLOCK_K=max(1, triton.next_power_of_2(k_size)),
    )
    for p in range(p_size):
        for begin, end, n_tensor, ones, zeros in ws.chunks:
            status = offload.group_pack_copy(
                ws.out_srcs[p, begin:end],
                ws.out_dsts[p, begin:end],
                ws.out_lens[p, begin:end],
                n_tensor,
                ones,
                zeros,
                device,
            )
            if status is not None and status != 0:
                raise RuntimeError(f"MemFabric group_pack_copy failed: status={status}")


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
) -> None:
    """Copy raw physical storage bytes from CPU to NPU slot(s) without format conversion."""
    import acl

    rows = host_src.shape[0] if num_rows is None else num_rows
    if rows == 0:
        return
    row_bytes = npu_row_nbytes(gpu_dst)
    total_bytes = rows * row_bytes
    if total_bytes == 0:
        return
    dst_ptr = gpu_dst.untyped_storage().data_ptr() + slot_offset * row_bytes
    src_ptr = host_src.data_ptr()
    stream = torch.npu.current_stream(gpu_dst.device)
    if non_blocking:
        stream_ptr = int(getattr(stream, "npu_stream", None) or getattr(stream, "cuda_stream", 0))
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
