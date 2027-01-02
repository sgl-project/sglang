"""Kimi-K3.1 gfx950 TP8 post-MoE junction on HIP IPC peer memory
(csrc/kimi_k3/comm/moe_ar_junction_hip.cuh): what the served column tail runs as

    all-reduce([latent | shared] partials) -> latent RMSNorm -> up_proj on this rank's
    896 columns -> LL all-gather of the stream + the next attention-residual read

with the LL all-gather replaced by a pull-model all-gather fused with the
attention-residual read and the next input RMSNorm, and, by row count:

- 1-64 rows: the served all-reduce and split-K partials (k3_latent_tail_partials);
- 65-128 rows: the served all-reduce, aiter rmsnorm2d_fwd, and the up_proj slice as
  fp32 split-K partials (Triton, below) finished with a unit rms;
- 129-384 rows: the MoE partials written straight into this rank's IPC pool
  (``partials_buffer``), one pull launch for the latent all-reduce + RMSNorm and the
  shared column reduce-scatter, then the same split-K partials.

Coverage: gfx950, exactly 8 ranks, hidden 7168, latent 3584, 1-384 rows, bf16, a bank
of up to 8 rows read (one written), a prefix of the shared output's row stride. Every
rank must call with the same row counts in the same order (the pull and gather epochs
are rank-local). The kernels wait for their peers without a timeout, as AITER's custom
all-reduce does: a rank that fails or exits between its MoE GEMMs and the junction
leaves the others waiting in the pull or the gather.
"""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

WORLD_SIZE: int = 8
HIDDEN_SIZE: int = 7168
LATENT_SIZE: int = 3584
SLICE_SIZE: int = HIDDEN_SIZE // WORLD_SIZE
# must match kMaxRows in the kernel: 64 requests x 6 verify rows
MAX_ROWS: int = 384
MAX_NVB: int = 8
# k3_latent_tail_partials' rows (the served column tail's split)
PARTIALS_MAX_ROWS: int = 64
# Rows the pull collective takes; it loses to the served all-reduce at 80-96 rows
# (8-rank bench).
PULL_MIN_ROWS: int = 129
# Measured: 24 blocks of 512 threads, up to one wave per latent row (32 blocks).
_PULL_BLOCKS, _PULL_BLOCKS_MAX = 24, 32
_MAX_BLOCKS = 256  # kMaxBlocks: the pull's per-block epochs and flags
_SPLITS = 7  # kTailSplits: the gather's split-K partials
_PARTIALS_NUMEL = MAX_ROWS * (LATENT_SIZE + HIDDEN_SIZE)
# reduced latent chunks [rows, 448] bf16, then the per-row partial sums of squares fp32
_RED_SQ_OFFSET = MAX_ROWS * (LATENT_SIZE // WORLD_SIZE) * 2
_RED_BYTES = _RED_SQ_OFFSET + MAX_ROWS * 4
_PULL_FLAG_BYTES = _MAX_BLOCKS * WORLD_SIZE * 4
# stream slices [2 parities][MAX_ROWS][896] bf16; flags [MAX_ROWS][WORLD_SIZE] u32
_GATHER_SCRATCH_BYTES = 2 * MAX_ROWS * SLICE_SIZE * 2
_GATHER_FLAG_BYTES = MAX_ROWS * WORLD_SIZE * 4
# hipDeviceMallocUncached exports an IPC handle only at whole 2 MiB pages below 2 MiB
_UNCACHED_MIN_BYTES = 2 * 1024 * 1024


class JunctionComm(NamedTuple):
    rank: int
    # CPU int64 [5, 8]: every rank's pool, red, pull flags, gather scratch, gather flags
    peers: torch.Tensor
    # this rank's flat bf16 [MAX_ROWS * (3584 + 7168)] IPC partials pool
    pool: torch.Tensor
    # rank-local epochs: [256] pull blocks, [MAX_ROWS] gather rows
    pull_epochs: torch.Tensor
    gather_epochs: torch.Tensor
    # rows -> fp32 [7, rows] whose split sum is 3584: with tail_eps 0 the gather's
    # inv_rms is exactly 1, for split-K partials of an already RMSNorm'd latent
    unit_sq: dict


@cache_once
def _module() -> Module:
    return load_jit(
        "kimi_k3_moe_ar_junction",
        cuda_files=["kimi_k3/comm/moe_ar_junction_hip.cuh"],
        cuda_wrappers=[
            ("pull", "k3_moe_ar_junction::K3MoeArJunctionKernel::pull"),
            ("gather", "k3_moe_ar_junction::K3MoeArJunctionKernel::gather"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def covers(rows: int) -> bool:
    """Whether the junction takes a batch of ``rows`` (shape only, so every rank agrees)."""
    return 0 < rows <= MAX_ROWS


def uses_pull(rows: int) -> bool:
    """Whether ``rows`` take the pull collective (the partials in partials_buffer)."""
    return PULL_MIN_ROWS <= rows <= MAX_ROWS


def pull_blocks(rows: int) -> int:
    """One wave per latent row in the pull's row phases (8 waves a block), 24-32 blocks."""
    return max(_PULL_BLOCKS, min(_PULL_BLOCKS_MAX, (rows + 7) // 8))


def partials_buffer(comm: JunctionComm, rows: int) -> torch.Tensor:
    """The flat bf16 [rows * (3584 + 7168)] buffer the MoE GEMMs write their
    [latent | shared] TP partials into for a pull batch: this rank's IPC pool, which
    the peers read at the same offset. Safe to reuse every call: a rank's pull kernel
    completes only after every peer has read its partials."""
    assert uses_pull(rows)
    return comm.pool[: rows * (LATENT_SIZE + HIDDEN_SIZE)]


# ---------------------------------------------------------------- split-K up_proj slice


@triton.jit
def _slice_gemm_partials_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    M,
    stride_xm,
    stride_wn,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SUB_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for kk in tl.range(0, BLOCK_K, SUB_K):
        offs_k = pid_k * BLOCK_K + kk + tl.arange(0, SUB_K)
        xt = tl.load(
            x_ptr + offs_m[None, :] * stride_xm + offs_k[:, None],
            mask=mask_m[None, :],
            other=0.0,
        )
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :])
        acc += tl.dot(w, xt)
    tl.store(
        part_ptr + (pid_k * M + offs_m[None, :]) * N + offs_n[:, None],
        acc,
        mask=mask_m[None, :],
    )


def slice_gemm_partials(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """fp32 [7, M, N] split-K partials of x [M, 3584] bf16 @ w [N, 3584].T bf16.
    Measured launch: 32x32 tiles, sub-K 128 up to 128 rows else 64, 4 warps, 2 stages."""
    m, k = x.shape
    n = w.shape[0]
    part = torch.empty((_SPLITS, m, n), dtype=torch.float32, device=x.device)
    _slice_gemm_partials_kernel[(n // 32, _SPLITS, triton.cdiv(m, 32))](
        x,
        w,
        part,
        m,
        x.stride(0),
        w.stride(0),
        N=n,
        BLOCK_M=32,
        BLOCK_N=32,
        BLOCK_K=k // _SPLITS,
        SUB_K=128 if m <= 128 else 64,
        num_warps=4,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )
    return part


def make_unit_sq(rows: int, device: torch.device) -> torch.Tensor:
    """fp32 [7, rows] whose split sum is 3584 on every row."""
    sq = torch.zeros((_SPLITS, rows), dtype=torch.float32, device=device)
    sq[0].fill_(float(LATENT_SIZE))
    return sq


# ---------------------------------------------------------------- IPC setup


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


_HIP_DEVICE_MALLOC_UNCACHED = 0x3  # hipDeviceMallocUncached
_HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1


@cache_once
def _hip() -> ctypes.CDLL:
    """The HIP runtime torch already loaded (an unversioned ``CDLL("libamdhip64.so")``
    can bind a second, uninitialized copy), on this module's own handle so the
    argtypes set here do not clash with other modules' bindings."""
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        find_loaded_library,
    )

    torch.cuda.current_device()
    path = find_loaded_library("libamdhip64")
    if path is None:
        raise RuntimeError("libamdhip64 is not loaded in this process")
    hip = ctypes.CDLL(path)
    hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    hip.hipExtMallocWithFlags.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    hip.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    hip.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    hip.hipIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        _IpcHandle,
        ctypes.c_uint,
    ]
    return hip


def _alloc_shared(nbytes: int, *, uncached: bool) -> tuple[int, bytes]:
    """A zeroed buffer on the current device, never freed -> (its address, the raw
    bytes of its IPC handle). Cached memory is a plain hipMalloc; uncached memory
    (the flag words and scratch the peers poll) is
    hipExtMallocWithFlags(hipDeviceMallocUncached)."""
    hip = _hip()
    ptr = ctypes.c_void_p()
    if uncached:
        rc = hip.hipExtMallocWithFlags(
            ctypes.byref(ptr), nbytes, _HIP_DEVICE_MALLOC_UNCACHED
        )
    else:
        rc = hip.hipMalloc(ctypes.byref(ptr), nbytes)
    assert rc == 0 and ptr.value, f"device malloc({nbytes}) failed: {rc}"
    rc = hip.hipMemset(ptr, 0, nbytes)
    assert rc == 0, f"hipMemset failed: {rc}"
    torch.cuda.synchronize()
    h = _IpcHandle()
    rc = hip.hipIpcGetMemHandle(ctypes.byref(h), ptr)
    assert rc == 0, f"hipIpcGetMemHandle failed: {rc}"
    # the raw bytes: a c_char field reads back only up to its first NUL
    return ptr.value, ctypes.string_at(ctypes.addressof(h), ctypes.sizeof(h))


def _open_mem_handle(raw: bytes) -> int:
    """A peer's buffer mapped here (hipIpcOpenMemHandle, lazy peer access)."""
    h = _IpcHandle()
    assert len(raw) == ctypes.sizeof(h)
    ctypes.memmove(ctypes.addressof(h), raw, len(raw))
    ptr = ctypes.c_void_p()
    rc = _hip().hipIpcOpenMemHandle(
        ctypes.byref(ptr), h, _HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
    )
    assert rc == 0, f"hipIpcOpenMemHandle failed: {rc}"
    return ptr.value


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))),
]
_KDL_ROCM, _KDL_UINT = 10, 1
# The DLPack structs of the wrapped pools: the memory is never freed, so neither are they.
_KEEP_ALIVE: list = []


def _wrap_device_bytes(ptr: int, nbytes: int, device: torch.device) -> torch.Tensor:
    """A uint8 [nbytes] tensor over device memory torch does not own (DLPack, no deleter)."""
    import torch.utils.dlpack

    index = device.index if device.index is not None else torch.cuda.current_device()
    shape = (ctypes.c_int64 * 1)(nbytes)
    managed = _DLManagedTensor()
    managed.dl_tensor = _DLTensor(
        ctypes.c_void_p(ptr),
        _DLDevice(_KDL_ROCM, index),
        1,
        _DLDataType(_KDL_UINT, 8, 1),
        shape,
        None,
        0,
    )
    _KEEP_ALIVE.append((shape, managed))
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype = ctypes.py_object
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    capsule = new_capsule(ctypes.addressof(managed), b"dltensor", None)
    return torch.utils.dlpack.from_dlpack(capsule)


def _exchange(obj, rank: int, cpu_group) -> list:
    """Every rank's ``obj`` in rank order (broadcasts: all_gather_object fails on gloo
    under inference mode)."""
    import torch.distributed as dist

    out = [[None] for _ in range(WORLD_SIZE)]
    out[rank][0] = obj
    for i, r in enumerate(sorted(dist.get_process_group_ranks(group=cpu_group))):
        dist.broadcast_object_list(out[i], src=r, group=cpu_group, device="cpu")
    return [o[0] for o in out]


def _shared_region(nbytes: int, rank: int, cpu_group, *, uncached: bool) -> list[int]:
    """Every rank's base address of an IPC region (this rank's own, the peers' opened)."""
    if uncached:
        nbytes = max(nbytes, _UNCACHED_MIN_BYTES)
    ptr, handle = _alloc_shared(nbytes, uncached=uncached)
    handles = _exchange(handle, rank, cpu_group)
    return [ptr if r == rank else _open_mem_handle(h) for r, h in enumerate(handles)]


def peer_table(regions: list[list[int]]) -> torch.Tensor:
    """CPU int64 [5, 8] of every rank's region bases. The host wrappers read it at launch
    and pass the addresses by value in the kernel arguments (a captured graph keeps
    them), so it stays on the CPU even under a default CUDA device (model construction)."""
    return torch.tensor(regions, dtype=torch.int64, device="cpu")


def create_junction_comm(cpu_group, device: torch.device) -> Optional[JunctionComm]:
    """Collective over the 8 ranks of ``cpu_group`` (gloo): every rank calls it, outside
    graph capture. About 12 MB of device memory a rank, outside torch's allocator; the
    regions and the peers' mappings live as long as the process (never freed or closed)."""
    import torch.distributed as dist

    if dist.get_world_size(group=cpu_group) != WORLD_SIZE:
        return None
    rank = dist.get_rank(group=cpu_group)
    with torch.cuda.device(device):
        regions = [
            _shared_region(_PARTIALS_NUMEL * 2, rank, cpu_group, uncached=False),
            _shared_region(_RED_BYTES, rank, cpu_group, uncached=False),
            _shared_region(_PULL_FLAG_BYTES, rank, cpu_group, uncached=True),
            _shared_region(_GATHER_SCRATCH_BYTES, rank, cpu_group, uncached=True),
            _shared_region(_GATHER_FLAG_BYTES, rank, cpu_group, uncached=True),
        ]
        pool = _wrap_device_bytes(regions[0][rank], _PARTIALS_NUMEL * 2, device)
        comm = JunctionComm(
            rank=rank,
            peers=peer_table(regions),
            pool=pool.view(torch.bfloat16),
            pull_epochs=torch.zeros(_MAX_BLOCKS, dtype=torch.int32, device=device),
            gather_epochs=torch.zeros(MAX_ROWS, dtype=torch.int32, device=device),
            unit_sq={
                rows: make_unit_sq(rows, device)
                for rows in range(PARTIALS_MAX_ROWS + 1, MAX_ROWS + 1)
            },
        )
        torch.cuda.synchronize()
    dist.barrier(group=cpu_group)
    return comm


# ---------------------------------------------------------------- the junction


def moe_ar_junction(
    comm: JunctionComm,
    buf: torch.Tensor,
    *,
    lat_w: torch.Tensor,
    lat_eps: float,
    up_w: torch.Tensor,
    prefix: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    write_bank: bool,
    cw: torch.Tensor,
    ow: torch.Tensor,
    score_eps: float,
    out_eps: float,
    all_reduce: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """(normed, stream) of the post-MoE junction, each bf16 [rows, 7168]:
    stream = latent tail + shared + prefix, the all-gather of every rank's 896-column
    slice; normed = rmsnorm(softmax mix of bank[:, :nvb] and stream) * ow. buf is this
    rank's flat [rows * 3584 latent | rows * 7168 shared] bf16 TP partials (from
    partials_buffer when uses_pull(rows)); up_w is this rank's [896, 3584] rows of the
    up_proj; cw, ow fp32 [7168]. write_bank also stores the stream into bank[:, nvb].
    all_reduce is the TP all-reduce the batches below the pull take."""
    rows = bank.shape[0]
    assert covers(rows) and buf.numel() == rows * (LATENT_SIZE + HIDDEN_SIZE)
    from aiter import rmsnorm2d_fwd

    from sglang.kernels.ops.gemm.kimi_k3_latent_tail_hip import (
        k3_latent_tail_partials,
    )

    tail_eps = lat_eps
    if uses_pull(rows):
        assert buf.data_ptr() == comm.pool.data_ptr()
        # only this rank's 896 columns are written: the gather reads no others
        shared = buf.new_empty((rows, HIDDEN_SIZE))
        normed_latent = buf.new_empty((rows, LATENT_SIZE))
        _module().pull(
            comm.peers,
            0,
            comm.rank,
            shared,
            normed_latent,
            comm.pull_epochs,
            pull_blocks(rows),
            lat_w,
            float(lat_eps),
            _RED_SQ_OFFSET,
        )
        part, sq, tail_eps = (
            slice_gemm_partials(normed_latent, up_w),
            comm.unit_sq[rows],
            0.0,
        )
    else:
        reduced = all_reduce(buf)
        latent = reduced[: rows * LATENT_SIZE].view(rows, LATENT_SIZE)
        shared = reduced[rows * LATENT_SIZE :].view(rows, HIDDEN_SIZE)
        if rows <= PARTIALS_MAX_ROWS:
            part, sq = k3_latent_tail_partials(latent, lat_w, up_w)
        else:
            normed_latent = rmsnorm2d_fwd(latent, lat_w, lat_eps)
            part, sq, tail_eps = (
                slice_gemm_partials(normed_latent, up_w),
                comm.unit_sq[rows],
                0.0,
            )
    out = bank.new_empty((rows, HIDDEN_SIZE))
    stream = bank.new_empty((rows, HIDDEN_SIZE))
    _module().gather(
        comm.peers,
        comm.rank,
        part,
        sq,
        shared,
        prefix,
        True,
        float(tail_eps),
        bank,
        nvb,
        bool(write_bank),
        cw,
        ow,
        float(score_eps),
        float(out_eps),
        comm.gather_epochs,
        out,
        stream,
    )
    return out, stream
