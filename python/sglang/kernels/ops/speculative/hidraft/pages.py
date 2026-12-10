"""Dynamically page-pooled pinned host store and GPU LRU staging cache for HiDraft.

Unlike a static ``[R, P_MAX, ...]`` allocation, HiDraft maintains:
  - A flat pinned host page pool ``[H_CAP, L, 2, 64, KVH, D]`` accessed via UVA
    over PCIe, sized by ``host_memory_gb`` (instant startup, bounded RAM).
  - A per-request logical-to-physical host page table ``host_page_table[R, P_MAX]``
    (int32, ``-1`` = not allocated). Short requests allocate zero host pages and
    perform zero PCIe writes.
  - A flat GPU staging pool ``[G * S, L, 2, 64, KVH, D]`` shared across up to
    ``G`` concurrent long-context requests (``req_stage_group[R]`` maps active
    long requests to ``0 .. G-1``, ``-1`` otherwise). Short requests consume
    zero GPU staging memory; overflow degrades losslessly to the native window.

All decode-path kernels have fixed grids and zero host syncs (CUDA-graph safe).
"""

from __future__ import annotations

import ctypes
import mmap
from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.hidraft.scan import PAGE_SIZE

GATHER_CHUNKS = 160
GATHER_BLOCK = 512
GATHER_WARPS = 4
GATHER_PROGRAMS = 24
REGISTER_MIN_BYTES = 256 << 20

_CUDART = None


def _cudart():
    global _CUDART
    if _CUDART is None:
        major = (torch.version.cuda or "13").split(".")[0]
        for name in (f"libcudart.so.{major}", "libcudart.so"):
            try:
                _CUDART = ctypes.CDLL(name)
                break
            except OSError:
                continue
    return _CUDART


def _device_pointer(ptr: int):
    lib = _cudart()
    if lib is None:
        return None
    out = ctypes.c_void_p()
    err = lib.cudaHostGetDevicePointer(ctypes.byref(out), ctypes.c_void_p(ptr), 0)
    if err != 0:
        lib.cudaGetLastError()
        raise RuntimeError(
            f"cudaHostGetDevicePointer failed ({err}): host memory is not pinned / mapped"
        )
    return out.value


class _PinnedMap(mmap.mmap):
    ptr = None

    def __del__(self):
        if self.ptr is not None:
            try:
                torch.cuda.cudart().cudaHostUnregister(self.ptr)
            except Exception:
                pass


def alloc_host_pool(
    num_pages: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype = torch.bfloat16,
    register: bool | None = None,
) -> torch.Tensor:
    """Allocate a pinned host pool ``[num_pages, L, 2, 64, KVH, D]``."""
    if torch.version.hip is not None:
        raise RuntimeError(
            "HiDraft UVA pinned host pool requires CUDA; disable offload on ROCm/HIP."
        )
    shape = (num_pages, num_layers, 2, PAGE_SIZE, num_kv_heads, head_dim)
    elem_size = torch.empty((), dtype=dtype).element_size()
    nbytes = (
        num_pages * num_layers * 2 * PAGE_SIZE * num_kv_heads * head_dim * elem_size
    )
    if register is None:
        register = nbytes >= REGISTER_MIN_BYTES
    if not register:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    mm = _PinnedMap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        mm.madvise(mmap.MADV_HUGEPAGE)
    except (AttributeError, OSError):
        pass
    flat = torch.frombuffer(mm, dtype=torch.uint8)
    err = torch.cuda.cudart().cudaHostRegister(flat.data_ptr(), nbytes, 3)
    if int(err) != 0:
        raise RuntimeError(f"cudaHostRegister of {nbytes} bytes failed: {err}")
    mm.ptr = flat.data_ptr()
    return flat.view(dtype).view(shape)


class _CudaArray:
    def __init__(self, ptr: int, nbytes: int, keep):
        self.keep = keep
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
            "strides": None,
        }


def uva_view(host: torch.Tensor, device=None) -> torch.Tensor:
    """CUDA tensor aliasing pinned CPU memory ``host`` via UVA."""
    if not host.is_pinned():
        raise ValueError("uva_view requires pinned host memory (alloc_host_pool)")
    st = host.untyped_storage()
    base = st.data_ptr()
    dptr = _device_pointer(base)
    if dptr is not None and dptr != base:
        raise RuntimeError(
            f"device pointer {dptr:#x} != host pointer {base:#x}: no UVA alias"
        )
    with torch.cuda.device(
        device if device is not None else torch.cuda.current_device()
    ):
        flat = torch.as_tensor(_CudaArray(base, st.nbytes(), host), device="cuda")
    return flat.view(host.dtype).as_strided(
        host.shape, host.stride(), host.storage_offset()
    )


# --------------------------------------------------------------------------- kernels


@triton.jit(do_not_specialize=["s_k", "s_v", "s_hpt", "layer", "R", "P_MAX", "H_CAP"])
def _pooled_host_write_kernel(
    K,
    V,
    POS,
    SLOT,
    HOST,
    HOST_PT,
    s_k,
    s_v,
    s_hpt,
    layer,
    R,
    P_MAX,
    H_CAP,
    L: tl.constexpr,
    ROW: tl.constexpr,
    ROW_PAD: tl.constexpr,
):
    """Scatter committed K/V rows into pooled host pages when allocated (hp >= 0)."""
    i = tl.program_id(0).to(tl.int64)
    r = tl.load(SLOT + i).to(tl.int64)
    pos = tl.load(POS + i).to(tl.int64)
    pg = pos // 64
    if (r >= 0) & (r < R) & (pos >= 0) & (pg < P_MAX):
        hp = tl.load(HOST_PT + r * s_hpt + pg).to(tl.int64)
        if (hp >= 0) & (hp < H_CAP):
            base = ((hp * L + layer) * 2 * 64 + pos % 64) * ROW
            o = tl.arange(0, ROW_PAD)
            m = o < ROW
            tl.store(HOST + base + o, tl.load(K + i * s_k + o, mask=m), mask=m)
            tl.store(
                HOST + base + 64 * ROW + o, tl.load(V + i * s_v + o, mask=m), mask=m
            )


@triton.jit(
    do_not_specialize=[
        "s_rk",
        "s_rv",
        "s_hpt",
        "layer",
        "r",
        "min_pos",
        "rpr",
        "sink",
        "H_CAP",
    ]
)
def _spill_ring_pages_kernel(
    RK,
    RV,
    HOST,
    HOST_PT,
    PAGES,
    s_rk,
    s_rv,
    s_hpt,
    layer,
    r,
    min_pos,
    rpr,
    sink,
    H_CAP,
    L: tl.constexpr,
    ROW: tl.constexpr,
    ROW_PAD: tl.constexpr,
):
    """Grid (num_pages, 64). Lazily copy committed pages from the GPU ring to pooled host."""
    p_idx = tl.program_id(0)
    t = tl.program_id(1).to(tl.int64)
    pg = tl.load(PAGES + p_idx).to(tl.int64)
    hp = tl.load(HOST_PT + r.to(tl.int64) * s_hpt + pg).to(tl.int64)
    if (hp >= 0) & (hp < H_CAP):
        pos = pg * 64 + t
        rel = pos - min_pos.to(tl.int64)
        if rel >= 0:
            ring_row = (
                sink.to(tl.int64)
                + r.to(tl.int64) * rpr.to(tl.int64)
                + (rel % rpr.to(tl.int64))
            )
            base = ((hp * L + layer) * 2 * 64 + t) * ROW
            o = tl.arange(0, ROW_PAD)
            m = o < ROW
            tl.store(HOST + base + o, tl.load(RK + ring_row * s_rk + o, mask=m), mask=m)
            tl.store(
                HOST + base + 64 * ROW + o,
                tl.load(RV + ring_row * s_rv + o, mask=m),
                mask=m,
            )


@triton.jit(do_not_specialize=["R", "P_MAX", "H_CAP", "G"])
def _plan_pooled_kernel(
    RPI,
    ACT,
    FAR_N,
    FAR_TOK,
    FAR_PAGE,
    FAR_SLOT,
    HOST_PT,
    STAGE_GROUP,
    RESID,
    AGE,
    WORK,
    COUNT,
    STATS,
    s_fp,
    s_fs,
    s_hpt,
    s_res,
    s_age,
    R,
    P_MAX,
    H_CAP,
    G,
    CAP,
    NPK: tl.constexpr,
    NP_PAD: tl.constexpr,
    S: tl.constexpr,
    S_PAD: tl.constexpr,
    HAS_ACT: tl.constexpr,
):
    """Grid (bs,). Plan LRU stage slots for active long requests using pooled host & stage."""
    b = tl.program_id(0)
    r = tl.load(RPI + b).to(tl.int64)
    go = (r >= 0) & (r < R)
    if HAS_ACT:
        go = go & (tl.load(ACT + b) != 0)
    if not go:
        return

    g = tl.load(STAGE_GROUP + r).to(tl.int64)
    k = tl.arange(0, NP_PAD)
    kin = k < NPK
    if (g < 0) | (g >= G):
        # No GPU stage group assigned (pool full or short request): graceful native fallback.
        tl.store(FAR_N + r, 0)
        tl.store(FAR_TOK + r, 0)
        tl.store(FAR_SLOT + r * s_fs + k, tl.full([NP_PAD], -1, tl.int32), mask=kin)
        return

    s = tl.arange(0, S_PAD)
    n = tl.load(FAR_N + r)
    pk = kin & (k < n)
    page = tl.load(FAR_PAGE + r * s_fp + k, mask=pk, other=-2)
    sin = s < S
    res = tl.load(RESID + g * s_res + s, mask=sin, other=-1)
    age = tl.load(AGE + g * s_age + s, mask=sin, other=0)

    match = (
        (page[:, None] == res[None, :])
        & pk[:, None]
        & sin[None, :]
        & (res[None, :] >= 0)
    )
    hit_slot = tl.max(tl.where(match, s[None, :], -1), axis=1)
    hit = hit_slot >= 0
    miss = pk & (hit_slot < 0)

    # Resolve physical host page IDs for misses; if any miss is unbacked in host pool, fall back safely.
    hp_mask = miss & (page >= 0) & (page < P_MAX)
    hp = tl.load(HOST_PT + r * s_hpt + page, mask=hp_mask, other=-1).to(tl.int64)
    bad_miss = miss & ((hp < 0) | (hp >= H_CAP))
    if tl.sum(bad_miss.to(tl.int32), axis=0) > 0:
        tl.store(FAR_N + r, 0)
        tl.store(FAR_TOK + r, 0)
        tl.store(FAR_SLOT + r * s_fs + k, tl.full([NP_PAD], -1, tl.int32), mask=kin)
        return

    used = tl.max(match.to(tl.int32), axis=0)
    free = sin & (used == 0)
    key = tl.where(res < 0, -1, age).to(tl.int64) * S_PAD + s
    frank = tl.sum(((key[None, :] < key[:, None]) & free[None, :]).to(tl.int32), axis=1)
    mi = miss.to(tl.int32)
    mrank = tl.cumsum(mi, axis=0) - mi
    take = (frank[None, :] == mrank[:, None]) & free[None, :] & miss[:, None]
    mslot = tl.max(tl.where(take, s[None, :], -1), axis=1)
    local_slot = tl.where(hit, hit_slot, tl.where(miss, mslot, -1))
    global_slot = tl.where(local_slot >= 0, (g * S + local_slot).to(tl.int32), -1)

    tl.store(FAR_SLOT + r * s_fs + k, global_slot, mask=kin)
    tl.store(RESID + g * s_res + mslot, page, mask=miss & (mslot >= 0))
    stamp = tl.max(tl.where(sin, age, 0), axis=0) + 1
    tl.store(
        AGE + g * s_age + local_slot,
        tl.full([NP_PAD], 0, tl.int32) + stamp,
        mask=local_slot >= 0,
    )

    fetch = miss & (mslot >= 0)
    fi = fetch.to(tl.int32)
    w = (
        tl.atomic_add(COUNT, tl.sum(fi, axis=0), sem="relaxed")
        + tl.cumsum(fi, axis=0)
        - fi
    )
    wm = fetch & (w < CAP)
    tl.store(WORK + 2 * w, hp, mask=wm)
    tl.store(WORK + 2 * w + 1, g * S + mslot.to(tl.int64), mask=wm)
    tl.atomic_add(STATS + 0, tl.sum(fetch.to(tl.int64), axis=0), sem="relaxed")
    tl.atomic_add(STATS + 1, tl.sum(hit.to(tl.int64), axis=0), sem="relaxed")
    tl.atomic_add(STATS + 2, tl.full([], 1, tl.int64), sem="relaxed")


@triton.jit
def _gather_pooled_kernel(
    WORK,
    COUNT,
    HOST,
    STAGE,
    CAP,
    CPP: tl.constexpr,
    PAGE_W: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Persistent grid (GATHER_PROGRAMS,). Copies missed pages host -> flat GPU stage."""
    pid = tl.program_id(0)
    total = tl.minimum(tl.load(COUNT), CAP) * CPP
    hbase = HOST.to(tl.pointer_type(tl.int64))
    sbase = STAGE.to(tl.pointer_type(tl.int64))
    for it in range(pid, total, tl.num_programs(0)):
        w = it // CPP
        c0 = (it % CPP).to(tl.int64) * CHUNK
        src = hbase + tl.load(WORK + 2 * w) * PAGE_W + c0
        dst = sbase + tl.load(WORK + 2 * w + 1) * PAGE_W + c0
        for i in range(0, CHUNK, BLOCK):
            o = i + tl.arange(0, BLOCK)
            if EVEN:
                tl.store(dst + o, tl.load(src + o))
            else:
                m = c0 + o < PAGE_W
                tl.store(dst + o, tl.load(src + o, mask=m), mask=m)


# --------------------------------------------------------------------------- wrappers


def pooled_host_write(
    k: torch.Tensor,
    v: torch.Tensor,
    pos: torch.Tensor,
    slot: torch.Tensor,
    layer: int,
    host_dev: torch.Tensor,
    host_page_table: torch.Tensor,
) -> None:
    """Scatter one draft layer's committed K/V rows into pooled host pages (skips unallocated)."""
    h_cap, L, _, _, KVH, D = host_dev.shape
    R, P_MAX = host_page_table.shape
    N = int(k.shape[0])
    if N == 0:
        return
    row = KVH * D
    k2 = k.reshape(N, row)
    v2 = v.reshape(N, row)
    if k2.dtype != host_dev.dtype:
        k2 = k2.to(host_dev.dtype)
    if v2.dtype != host_dev.dtype:
        v2 = v2.to(host_dev.dtype)
    assert k2.stride(1) == 1 and v2.stride(1) == 1
    assert host_dev.is_contiguous() and host_page_table.stride(1) == 1
    _pooled_host_write_kernel[(N,)](
        k2,
        v2,
        pos,
        slot,
        host_dev,
        host_page_table,
        k2.stride(0),
        v2.stride(0),
        host_page_table.stride(0),
        layer,
        R,
        P_MAX,
        h_cap,
        L=L,
        ROW=row,
        ROW_PAD=triton.next_power_of_2(row),
        num_warps=4,
    )


def spill_ring_to_host(
    ring_k_list: list[torch.Tensor],
    ring_v_list: list[torch.Tensor],
    host_dev: torch.Tensor,
    host_page_table: torch.Tensor,
    req_slot: int,
    min_pos: int,
    page_ids: torch.Tensor,
    *,
    rpr: int,
    sink: int,
) -> None:
    """Lazily spill completed pages from a request's GPU ring into pooled host memory."""
    num_pages = int(page_ids.numel())
    if num_pages == 0:
        return
    h_cap, L, _, _, KVH, D = host_dev.shape
    row = KVH * D
    for layer in range(L):
        rk = ring_k_list[layer].reshape(-1, row)
        rv = ring_v_list[layer].reshape(-1, row)
        assert rk.stride(1) == 1 and rv.stride(1) == 1
        _spill_ring_pages_kernel[(num_pages, PAGE_SIZE)](
            rk,
            rv,
            host_dev,
            host_page_table,
            page_ids,
            rk.stride(0),
            rv.stride(0),
            host_page_table.stride(0),
            layer,
            req_slot,
            min_pos,
            rpr,
            sink,
            h_cap,
            L=L,
            ROW=row,
            ROW_PAD=triton.next_power_of_2(row),
            num_warps=4,
        )


@triton.jit
def _pooled_host_copy_from_ring_kernel(
    RK_PTRS,
    RV_PTRS,
    LOCS,
    POS,
    HPT,
    HOST,
    COMMIT_LENS,
    srk_r,
    srv_r,
    shpt_r,
    rpr,
    sink,
    h_cap,
    p_max,
    row_w,
    L: tl.constexpr,
    ROW: tl.constexpr,
    ROW_PAD: tl.constexpr,
    HAS_COMMIT: tl.constexpr,
):
    i = tl.program_id(0)
    li = tl.program_id(1)
    if HAS_COMMIT:
        b = i // row_w
        col = i % row_w
        if col >= tl.load(COMMIT_LENS + b).to(tl.int32):
            return
    loc = tl.load(LOCS + i).to(tl.int64)
    if loc < sink:
        return
    slot = (loc - sink) // rpr
    p = tl.load(POS + i).to(tl.int32)
    pg = p >> 6
    if (p < 0) | (pg >= p_max):
        return
    hp = tl.load(HPT + slot * shpt_r + pg).to(tl.int64)
    if (hp < 0) | (hp >= h_cap):
        return
    off = (p & 63).to(tl.int64)
    rk = tl.load(RK_PTRS + li).to(tl.pointer_type(HOST.dtype.element_ty))
    rv = tl.load(RV_PTRS + li).to(tl.pointer_type(HOST.dtype.element_ty))
    r_idx = tl.arange(0, ROW_PAD)
    rm = r_idx < ROW
    kv_k = tl.load(rk + loc * srk_r + r_idx, mask=rm)
    kv_v = tl.load(rv + loc * srv_r + r_idx, mask=rm)
    base = (((hp * L + li.to(tl.int64)) * 2) * 64 + off) * ROW + r_idx
    tl.store(HOST + base, kv_k, mask=rm)
    tl.store(HOST + base + 64 * ROW, kv_v, mask=rm)


def pooled_host_copy_from_ring(
    ring_k_ptrs: torch.Tensor,
    ring_v_ptrs: torch.Tensor,
    srk_r: int,
    srv_r: int,
    locs: torch.Tensor,
    positions: torch.Tensor,
    host_dev: torch.Tensor,
    host_page_table: torch.Tensor,
    *,
    rpr: int,
    sink: int,
    commit_lens: Optional[torch.Tensor] = None,
    row_width: int = 0,
) -> None:
    """Graph-safe mirror of freshly written ring rows into pooled host DRAM (no-op when hp < 0)."""
    T = int(locs.numel())
    if T == 0:
        return
    h_cap, L, _, _, KVH, D = host_dev.shape
    row = KVH * D
    has_commit = commit_lens is not None and row_width > 0
    _pooled_host_copy_from_ring_kernel[(T, L)](
        ring_k_ptrs,
        ring_v_ptrs,
        locs,
        positions,
        host_page_table,
        host_dev,
        commit_lens if has_commit else host_page_table,
        srk_r,
        srv_r,
        host_page_table.stride(0),
        rpr,
        sink,
        h_cap,
        host_page_table.shape[1],
        int(row_width),
        L=L,
        ROW=row,
        ROW_PAD=triton.next_power_of_2(row),
        HAS_COMMIT=has_commit,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["s_hpt", "r", "floor", "p0", "rpr", "sink", "h_cap"])
def _fill_ring_from_host_kernel(
    RK_PTRS,
    RV_PTRS,
    HOST,
    HPT,
    srk_r,
    srv_r,
    s_hpt,
    r,
    floor,
    p0,
    rpr,
    sink,
    h_cap,
    L: tl.constexpr,
    ROW: tl.constexpr,
    ROW_PAD: tl.constexpr,
):
    """Grid (num_positions, L). Copy host pages back into slot ``r``'s ring rows."""
    pos = p0.to(tl.int64) + tl.program_id(0)
    li = tl.program_id(1)
    hp = tl.load(HPT + r.to(tl.int64) * s_hpt + pos // 64).to(tl.int64)
    if (hp >= 0) & (hp < h_cap):
        ring_row = sink.to(tl.int64) + r.to(tl.int64) * rpr + (pos - floor) % rpr
        base = ((hp * L + li) * 2 * 64 + pos % 64) * ROW
        o = tl.arange(0, ROW_PAD)
        m = o < ROW
        rk = tl.load(RK_PTRS + li).to(tl.pointer_type(HOST.dtype.element_ty))
        rv = tl.load(RV_PTRS + li).to(tl.pointer_type(HOST.dtype.element_ty))
        tl.store(rk + ring_row * srk_r + o, tl.load(HOST + base + o, mask=m), mask=m)
        tl.store(
            rv + ring_row * srv_r + o,
            tl.load(HOST + base + 64 * ROW + o, mask=m),
            mask=m,
        )


def fill_ring_from_host(
    ring_k_ptrs: torch.Tensor,
    ring_v_ptrs: torch.Tensor,
    srk_r: int,
    srv_r: int,
    host_dev: torch.Tensor,
    host_page_table: torch.Tensor,
    req_slot: int,
    floor: int,
    p0: int,
    p1: int,
    *,
    rpr: int,
    sink: int,
) -> None:
    """Restore positions ``[p0, p1)`` of slot ``req_slot`` from host pages into its
    ring, whose rows are relative to ``floor``."""
    if p1 <= p0:
        return
    h_cap, L, _, _, KVH, D = host_dev.shape
    row = KVH * D
    _fill_ring_from_host_kernel[(p1 - p0, L)](
        ring_k_ptrs,
        ring_v_ptrs,
        host_dev,
        host_page_table,
        srk_r,
        srv_r,
        host_page_table.stride(0),
        req_slot,
        floor,
        p0,
        rpr,
        sink,
        h_cap,
        L=L,
        ROW=row,
        ROW_PAD=triton.next_power_of_2(row),
        num_warps=4,
    )


@dataclass
class PooledPageCache:
    """Shared GPU staging cache for up to ``G`` active long-context requests."""

    stage: torch.Tensor  # [G * S, L, 2, 64, KVH, D]
    resid: torch.Tensor  # [G, S] int32 (-1 = empty)
    age: torch.Tensor  # [G, S] int32
    work: torch.Tensor  # [G * NP, 2] int64
    count: torch.Tensor  # [1] int32
    stats: torch.Tensor  # [3] int64 (fetched, hits, planned)
    G: int
    S: int

    @classmethod
    def alloc(
        cls,
        num_groups: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        slots_per_group: int,
        npick: int,
        dtype: torch.dtype = torch.bfloat16,
        device="cuda",
    ) -> PooledPageCache:
        G = max(1, int(num_groups))
        S = int(slots_per_group)
        stage = torch.empty(
            (G * S, num_layers, 2, PAGE_SIZE, num_kv_heads, head_dim),
            dtype=dtype,
            device=device,
        )
        resid = torch.full((G, S), -1, dtype=torch.int32, device=device)
        age = torch.zeros((G, S), dtype=torch.int32, device=device)
        work = torch.empty((G * npick, 2), dtype=torch.int64, device=device)
        count = torch.zeros(1, dtype=torch.int32, device=device)
        stats = torch.zeros(3, dtype=torch.int64, device=device)
        return cls(
            stage=stage,
            resid=resid,
            age=age,
            work=work,
            count=count,
            stats=stats,
            G=G,
            S=S,
        )

    def reset_group(self, g: int) -> None:
        self.resid[g].fill_(-1)
        self.age[g].zero_()

    def plan_and_gather(
        self,
        host_dev: torch.Tensor,
        host_page_table: torch.Tensor,
        req_stage_group: torch.Tensor,
        rpi: torch.Tensor,
        far_n: torch.Tensor,
        far_tok: torch.Tensor,
        far_page: torch.Tensor,
        far_slot: torch.Tensor,
        *,
        active: Optional[torch.Tensor] = None,
        programs: int = GATHER_PROGRAMS,
    ) -> None:
        bs = int(rpi.shape[0])
        if bs == 0:
            return
        R, P_MAX = host_page_table.shape
        h_cap = host_dev.shape[0]
        npk = far_page.shape[1]
        self.count.zero_()
        _plan_pooled_kernel[(bs,)](
            rpi,
            active if active is not None else rpi,
            far_n,
            far_tok,
            far_page,
            far_slot,
            host_page_table,
            req_stage_group,
            self.resid,
            self.age,
            self.work,
            self.count,
            self.stats,
            far_page.stride(0),
            far_slot.stride(0),
            host_page_table.stride(0),
            self.resid.stride(0),
            self.age.stride(0),
            R,
            P_MAX,
            h_cap,
            self.G,
            self.work.shape[0],
            NPK=npk,
            NP_PAD=triton.next_power_of_2(npk),
            S=self.S,
            S_PAD=triton.next_power_of_2(self.S),
            HAS_ACT=active is not None,
            num_warps=4,
        )
        page_bytes = self.stage[0].numel() * self.stage.element_size()
        assert page_bytes % 8 == 0
        page_w = page_bytes // 8
        chunk = triton.cdiv(page_w, GATHER_CHUNKS)
        chunk = triton.cdiv(chunk, GATHER_BLOCK) * GATHER_BLOCK
        cpp = triton.cdiv(page_w, chunk)
        _gather_pooled_kernel[(programs,)](
            self.work,
            self.count,
            host_dev,
            self.stage,
            self.work.shape[0],
            CPP=cpp,
            PAGE_W=page_w,
            CHUNK=chunk,
            BLOCK=GATHER_BLOCK,
            EVEN=(page_w % chunk == 0),
            num_warps=GATHER_WARPS,
        )
