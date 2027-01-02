# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

import contextlib
import math
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.tensor.experimental._attention import _cp_options

from sglang.kernels.ops.diffusion import (
    pack_qkv_destination_major,
    pack_qkv_destination_major_cpu,
    usp_merge_heads,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators import (
    flashinfer_ulysses,
)
from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
    diffusion_ulysses_all_to_all,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_sp_group,
    get_ulysses_parallel_rank,
    get_ulysses_parallel_world_size,
)
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

_cp_options.enable_load_balance = False
SHM_ALLTOALL_MAX_BYTES = 32 * 1024 * 1024

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
        AttentionImpl,
    )

logger = init_logger(__name__)


_A2A_STAGING_BUFFERS: dict[tuple[str, torch.dtype, int], torch.Tensor] = {}
# depth of open uncached_a2a_staging() blocks
_UNCACHED_STAGING = 0


@contextlib.contextmanager
def uncached_a2a_staging():
    """Run the Ulysses exchanges inside the block over NCCL on per-call buffers.

    For a one-off exchange the steady state never repeats (the pipelined
    attention's first-sight reference): the staging cache and the IPC
    transports' staging pairs would otherwise stay allocated at its size. An
    all-to-all is a permutation, so the transport never changes its bytes.
    """
    global _UNCACHED_STAGING
    _UNCACHED_STAGING += 1
    try:
        yield
    finally:
        _UNCACHED_STAGING -= 1


# Accelerators whose device module exposes is_current_stream_capturing() and can
# run the packed-QKV relayout kernel. "cuda" also covers ROCm, where is_cuda is True.
_A2A_DEVICE_TYPES = ("cuda", "xpu")


def drop_a2a_staging_buffers() -> None:
    """Release the cached all-to-all staging buffers on this rank.

    The cache only ever grows to the largest message seen, so a warmup probe
    at the full serving shape leaves buffers sized for it behind; the caller
    releases them at a point every rank reaches together.
    """
    if not _A2A_STAGING_BUFFERS:
        return
    device_module = torch.get_device_module()
    if device_module.is_available():
        device_module.synchronize()
    _A2A_STAGING_BUFFERS.clear()


def _a2a_staging_buffer(
    role: str, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Reusable staging buffer for a Ulysses collective.

    A buffer of a given role is fully consumed (in stream order) before the
    next collective with the same role overwrites it. Keep one grow-only
    backing allocation per (role, dtype, device), then return an exact-shape
    view into that allocation. This removes per-block allocator churn without
    retaining one device tensor for every request shape seen by the worker.
    Bypassed under autograd and graph capture: a buffer first allocated while
    capturing would live in the graph's private memory pool and must not be
    shared with eager replays.
    """
    if (
        _UNCACHED_STAGING
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or device.type not in _A2A_DEVICE_TYPES
        or torch.get_device_module(device).is_current_stream_capturing()
    ):
        return torch.empty(shape, dtype=dtype, device=device)
    device_index = device.index
    if device_index is None:
        device_index = torch.get_device_module(device).current_device()
    key = (role, dtype, device_index)
    required_numel = math.prod(shape)
    buffer = _A2A_STAGING_BUFFERS.get(key)
    if buffer is None or buffer.numel() < required_numel:
        # The previous same-role collective is fully consumed by contract, so
        # drop its cache reference before allocating a larger backing buffer.
        # Any outstanding tensor view still keeps the old storage alive.
        _A2A_STAGING_BUFFERS.pop(key, None)
        del buffer
        buffer = torch.empty(required_numel, dtype=dtype, device=device)
        _A2A_STAGING_BUFFERS[key] = buffer
    return buffer[:required_numel].view(shape)


def _usp_all_to_all_single(x: torch.Tensor, role: str | None = None) -> torch.Tensor:
    sp_group = get_sp_group()
    ulysses_pg = sp_group.ulysses_group
    assert ulysses_pg is not None, "Ulysses process group is not initialized."
    x_shape = x.shape
    x = x.flatten().contiguous()
    op_group = getattr(sp_group, "ulysses_all_to_all_op_group", None)
    if op_group is not None and not x.is_cpu and torch.compiler.is_compiling():
        # One opaque op per exchange instead of a functional collective; see
        # diffusion_ulysses_all_to_all.
        return diffusion_ulysses_all_to_all(x, group_name=op_group).reshape(x_shape)
    if x.is_cuda and not _UNCACHED_STAGING and not torch.compiler.is_compiling():
        from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
            IPC_A2A_MULTI,
            plain_exchange_ready,
        )

        if plain_exchange_ready(ulysses_pg, x.numel() * x.element_size()):
            world_size = torch.distributed.get_world_size(group=ulysses_pg)
            received = IPC_A2A_MULTI.exchange(x.view(world_size, -1))
            if received is not None:
                return received.view(x_shape)
    if role is None:
        output = torch.empty_like(x)
    else:
        output = _a2a_staging_buffer(role, x.shape, x.dtype, x.device)

    # USP calls this collective many times per denoising step and waits
    # immediately, so avoid the extra wrapper overhead of functional collectives.
    handle = sp_group.ulysses_shm_handle
    input_bytes = x.numel() * x.element_size()
    if (
        current_platform.is_cpu()
        and handle is not None
        and handle >= 0
        and input_bytes <= SHM_ALLTOALL_MAX_BYTES
    ):
        torch.ops.sgl_kernel.shm_alltoall(output, x, sp_group.ulysses_shm_handle)
    else:
        npu_safe_all_to_all_single(output, x, group=ulysses_pg)

    return output.reshape(x_shape)


_NPU_A2A_CHUNK_BYTES = 64 * 1024 * 1024


class _DoneWork:
    def wait(self) -> None:
        return None


def npu_safe_all_to_all_single(
    output: torch.Tensor,
    x: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
):
    """Chunk large equal-split NPU ``all_to_all_single`` transfers.

    Ascend PCIe HCCL can deadlock on single ``all_to_all_single`` transfers
    above 128 MiB (observed on 12s multi-reference MAGI-2 sequences). Transfers
    at or below 64 MiB and all non-NPU calls pass straight to
    ``dist.all_to_all_single``.
    """
    if (
        x.device.type == "npu"
        and x.numel() * x.element_size() > _NPU_A2A_CHUNK_BYTES
        and x.numel() > 0
    ):
        world_size = dist.get_world_size(group=group)
        if x.numel() % world_size == 0 and output.is_contiguous():
            per_peer = x.numel() // world_size
            col_bytes = world_size * x.element_size()
            max_cols = max(1, _NPU_A2A_CHUNK_BYTES // col_bytes)
            x2 = x.contiguous().view(world_size, per_peer)
            o2 = output.view(world_size, per_peer)
            for start in range(0, per_peer, max_cols):
                stop = min(start + max_cols, per_peer)
                s_chunk = x2[:, start:stop].contiguous()
                r_chunk = torch.empty_like(s_chunk)
                dist.all_to_all_single(r_chunk, s_chunk, group=group)
                o2[:, start:stop].copy_(r_chunk)
            return _DoneWork() if async_op else None
    return dist.all_to_all_single(output, x, group=group, async_op=async_op)


def npu_safe_all_gather_into_tensor(
    output: torch.Tensor,
    inp: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
):
    """Optionally route NPU ``all_gather_into_tensor`` via chunked AllToAll.

    On asymmetric cross-NUMA Ascend PCIe topologies, ``HcclAllgather`` can fail
    hierarchy planning (``hcclRet=5``). Setting
    ``SGLANG_MAGI2_NPU_SAFE_ALLGATHER=1`` performs the bit-exact gather through
    chunked ``all_to_all_single``.
    """
    if inp.device.type == "npu" and envs.SGLANG_MAGI2_NPU_SAFE_ALLGATHER:
        if output.numel() == 0:
            return _DoneWork() if async_op else None
        world = dist.get_world_size(group=group)
        flat = inp.contiguous().reshape(1, -1)
        per_peer = flat.shape[1]
        out2 = output.view(world, per_peer)
        max_cols = max(1, _NPU_A2A_CHUNK_BYTES // (world * flat.element_size()))
        for start in range(0, per_peer, max_cols):
            stop = min(start + max_cols, per_peer)
            sc = flat[:, start:stop].expand(world, stop - start).contiguous()
            rc = torch.empty_like(sc)
            dist.all_to_all_single(rc, sc, group=group)
            out2[:, start:stop].copy_(rc)
        return _DoneWork() if async_op else None
    return dist.all_gather_into_tensor(output, inp, group=group, async_op=async_op)


def _usp_all_gather(x: torch.Tensor) -> torch.Tensor:
    """Concatenate ``x`` from every Ulysses rank along dim 0, rank order."""
    ulysses_pg = get_sp_group().ulysses_group
    assert ulysses_pg is not None, "Ulysses process group is not initialized."
    x = x.contiguous()
    output = torch.empty(
        (get_ulysses_parallel_world_size() * x.shape[0], *x.shape[1:]),
        dtype=x.dtype,
        device=x.device,
    )
    npu_safe_all_gather_into_tensor(output, x, group=ulysses_pg)
    return output


def _usp_all_to_all_single_varlen(
    x: torch.Tensor,
    output_split_sizes: list[int],
    input_split_sizes: list[int],
) -> torch.Tensor:
    ulysses_pg = get_sp_group().ulysses_group
    assert ulysses_pg is not None, "Ulysses process group is not initialized."
    x = x.flatten().contiguous()
    output = torch.empty(sum(output_split_sizes), dtype=x.dtype, device=x.device)
    dist.all_to_all_single(
        output,
        x,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=ulysses_pg,
    )
    return output


def _ipc_ready_group():
    """The ulysses group when the 2-rank IPC transport is usable, else None."""
    from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
        ipc_a2a_ready,
    )

    # The transport's custom-class handles cannot be traced; a compiled graph
    # keeps the NCCL all-to-all (traceable) instead of breaking here.
    if _UNCACHED_STAGING or torch.compiler.is_compiling():
        return None
    group = get_sp_group().ulysses_group
    return group if ipc_a2a_ready(group) else None


def _ipc_varlen_fast(x, seq_lens, head_dim, direction):
    """2-rank IPC path for the varlen A2A pair; None when unavailable."""
    if head_dim != 2:
        return None
    group = _ipc_ready_group()
    if group is None:
        return None
    from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
        IPC_A2A,
    )

    r = IPC_A2A.rank
    off = [0, seq_lens[0]]
    if direction == "input":
        # [b, s_local, h_global, d] -> [b, sum(seq_lens), h_global/2, d]
        b, s_local, h_global, d = x.shape
        half = h_global // 2
        peer_len = seq_lens[1 - r]
        send = x[:, :, (1 - r) * half : (2 - r) * half].contiguous()
        out = x.new_empty(b, seq_lens[0] + seq_lens[1], half, d)
        out.narrow(1, off[r], s_local).copy_(x[:, :, r * half : (r + 1) * half])
        theirs = IPC_A2A.exchange(group, send, (b, peer_len, half, d))
        if theirs is None:
            return None
        out.narrow(1, off[1 - r], peer_len).copy_(theirs)
        return out
    # output: [b, s_global, h_local, d] -> [b, seq_lens[r], 2*h_local, d].
    # The staging buffer IS the gathered result: each rank writes its head
    # half of the peer's slot directly; no intermediate copy.
    b, s_global, h_local, d = x.shape
    my_len = seq_lens[r]
    peer_len = seq_lens[1 - r]
    n_out = b * my_len * 2 * h_local * d
    n_peer_out = b * peer_len * 2 * h_local * d
    pair = IPC_A2A.get_staging(n_out, n_peer_out, x.dtype, group)
    if pair is None:
        return None
    local, peer = pair
    slot = IPC_A2A.next_slot()
    pst = peer[slot].narrow(0, 0, n_peer_out).view(b, peer_len, 2 * h_local, d)
    pst[:, :, r * h_local : (r + 1) * h_local].copy_(
        x.narrow(1, off[1 - r], peer_len), non_blocking=True
    )
    IPC_A2A.signal()
    out = local[slot].narrow(0, 0, n_out).view(b, my_len, 2 * h_local, d)
    out[:, :, r * h_local : (r + 1) * h_local].copy_(x.narrow(1, off[r], my_len))
    IPC_A2A.wait()
    return out


def _ipc_input_a2a_qkv(q, k, v):
    """The three input A2As of one attention as a single IPC exchange;
    None when unavailable."""
    if get_ulysses_parallel_world_size() != 2:
        return None
    # One staging slot is sized from `q` and reused for all three, so unequal
    # k/v lengths would copy mismatched extents into it. The general exchange
    # guards the same way and handles them.
    if q.shape != k.shape or q.shape != v.shape:
        return None
    group = _ipc_ready_group()
    if group is None:
        return None
    from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
        IPC_A2A,
    )

    b, s_local, h_global, d = q.shape
    half = h_global // 2
    r = IPC_A2A.rank
    n = b * s_local * half * d
    pair = IPC_A2A.get_staging(3 * n, 3 * n, q.dtype, group)
    if pair is None:
        return None
    local, peer = pair
    slot = IPC_A2A.next_slot()
    outs = []
    for i, t in enumerate((q, k, v)):
        send = t[:, :, (1 - r) * half : (2 - r) * half].contiguous()
        peer[slot].narrow(0, i * n, n).copy_(send.view(-1), non_blocking=True)
        out = t.new_empty(b, 2 * s_local, half, d)
        out.narrow(1, r * s_local, s_local).copy_(t[:, :, r * half : (r + 1) * half])
        outs.append(out)
    IPC_A2A.signal_and_wait()
    for i, out in enumerate(outs):
        theirs = local[slot].narrow(0, i * n, n).view(b, s_local, half, d)
        out.narrow(1, (1 - r) * s_local, s_local).copy_(theirs)
    return tuple(outs)


def _ipc_input_a2a_qkv_segmented(txt_q, img_q, txt_k, img_k, txt_v, img_v, local_pad):
    """Joint-attention input A2A that reads the (txt, img) pair directly in
    join_seqs layout [txt_real | img | txt_pad], skipping the per-projection
    joint cats. The staging buffer IS the gathered q/k/v: each rank writes its
    own sequence span of the peer's slot; returns (q, k, v) staging views or
    None when unavailable."""
    if get_ulysses_parallel_world_size() != 2:
        return None
    group = _ipc_ready_group()
    if group is None:
        return None
    from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
        IPC_A2A,
    )

    b, txt_len, h_global, d = txt_q.shape
    img_len = img_q.shape[1]
    half = h_global // 2
    r = IPC_A2A.rank
    L = txt_len + img_len
    real = txt_len - local_pad
    n = b * 2 * L * half * d
    pair = IPC_A2A.get_staging(3 * n, 3 * n, txt_q.dtype, group)
    if pair is None:
        return None
    local, peer = pair
    slot = IPC_A2A.next_slot()
    ph = slice((1 - r) * half, (2 - r) * half)
    lh = slice(r * half, (r + 1) * half)
    base = r * L
    outs = []
    peer_dsts, peer_srcs = [], []
    loc_dsts, loc_srcs = [], []
    for i, (txt, img) in enumerate(((txt_q, img_q), (txt_k, img_k), (txt_v, img_v))):
        pst = peer[slot].narrow(0, i * n, n).view(b, 2 * L, half, d)
        pspan = pst[:, base : base + L]
        peer_dsts += [pspan[:, 0:real], pspan[:, real : real + img_len]]
        peer_srcs += [txt[:, 0:real, ph], img[:, :, ph]]
        if local_pad:
            peer_dsts.append(pspan[:, real + img_len :])
            peer_srcs.append(txt[:, real:, ph])
        out = local[slot].narrow(0, i * n, n).view(b, 2 * L, half, d)
        lspan = out[:, base : base + L]
        loc_dsts += [lspan[:, 0:real], lspan[:, real : real + img_len]]
        loc_srcs += [txt[:, 0:real, lh], img[:, :, lh]]
        if local_pad:
            loc_dsts.append(lspan[:, real + img_len :])
            loc_srcs.append(txt[:, real:, lh])
        outs.append(out)
    torch._foreach_copy_(peer_dsts, peer_srcs)
    # signal as soon as the peer's data is in flight; our local-half writes
    # overlap with the peer's wait
    IPC_A2A.signal()
    torch._foreach_copy_(loc_dsts, loc_srcs)
    IPC_A2A.wait()
    return tuple(outs)


def _usp_input_all_to_all(x: torch.Tensor, head_dim: int = 1) -> torch.Tensor:
    """
    Perform Ulysses-style input all-to-all over the head dimension.

    Default layout expects heads at dim=1 and sequence at dim=2:
        [b, h, s_local, d] -> [b, h_local, s_global, d]

    If heads are at dim=2 (input is [b, s_local, h, d]), set head_dim=2, and the
    function returns [b, s_global, h_local, d], preserving the original
    head/sequence dim ordering.

    Args:
        x: A 4D tensor with layout [b, *, *, d] where '*' are sequence and heads
        head_dim: Which dimension index corresponds to heads (1 or 2)

    Returns:
        Tensor with the same dim order as input, with heads sharded and sequence gathered.
    """
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return x

    if x.is_cuda and not _UNCACHED_STAGING:
        fast = flashinfer_ulysses.exchange(
            x, get_sp_group().ulysses_group, scatter=True, head_dim=head_dim
        )
        if fast is not None:
            return fast

    if world_size == 2 and head_dim == 2:
        fast = _ipc_varlen_fast(x, [x.shape[1], x.shape[1]], 2, "input")
        if fast is not None:
            return fast

    assert x.ndim == 4, f"x must have 4 dimensions, got {x.ndim}"
    assert head_dim in (1, 2), f"head_dim must be 1 or 2, got {head_dim}"

    # Move the dimension to be split (h_global) to dim 0 for all_to_all_single
    if head_dim == 1:
        b, h_global, s_local, d = x.shape
        # Shape transition: [b, h_global, s_local, d] -> [h_global, b, s_local, d]
        permute_order = (1, 0, 2, 3)
    else:  # head_dim == 2
        b, s_local, h_global, d = x.shape
        # Shape transition: [b, s_local, h_global, d] -> [h_global, b, s_local, d]
        permute_order = (2, 0, 1, 3)

    assert h_global % world_size == 0, (
        f"h_global ({h_global}) must be divisible by world_size ({world_size})"
    )

    h_local, s_global = h_global // world_size, s_local * world_size

    x = x.permute(permute_order).contiguous()
    x = _usp_all_to_all_single(x, role="usp_input")
    x = x.reshape(world_size, h_local, b, s_local, d)

    # Reorder dims to place 'world_size' adjacent to 's_local' to merge them into 's_global'
    # clone, not contiguous(): with one head and one batch row per rank the
    # reorder is a free view of the staging buffer the next exchange reuses.
    if head_dim == 1:
        # Shape transition: [world_size, h_local, b, s_local, d] -> [b, h_local, world_size, s_local, d]
        x = x.permute(2, 1, 0, 3, 4).clone(memory_format=torch.contiguous_format)
        x = x.reshape(b, h_local, s_global, d)
    else:  # head_dim == 2
        # Shape transition: [world_size, h_local, b, s_local, d] -> [b, world_size, s_local, h_local, d]
        x = x.permute(2, 0, 3, 1, 4).clone(memory_format=torch.contiguous_format)
        x = x.reshape(b, s_global, h_local, d)

    return x


def _usp_input_all_to_all_packed_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exchange 3D Q/K/V with one destination-major Ulysses collective."""
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return q, k, v

    if q.is_cuda and not _UNCACHED_STAGING:
        fast = flashinfer_ulysses.exchange_qkv(q, k, v, get_sp_group().ulysses_group)
        if fast is not None:
            return fast

    assert q.ndim == 3 and q.shape == k.shape == v.shape
    s_local, h_global, head_size = q.shape
    assert h_global % world_size == 0
    h_local = h_global // world_size

    if (
        q.device.type in _A2A_DEVICE_TYPES
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.dtype == k.dtype == v.dtype
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
        and not torch.compiler.is_compiling()
    ):
        packed = pack_qkv_destination_major(
            q,
            k,
            v,
            world_size,
            out=_a2a_staging_buffer(
                "usp_packed_qkv_src",
                (world_size, s_local, h_local, 3 * head_size),
                q.dtype,
                q.device,
            ),
        )
    elif (
        current_platform.is_cpu()
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.dtype == k.dtype == v.dtype
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
        and not torch.compiler.is_compiling()
    ):
        # CPU C++ fast path.
        packed = _a2a_staging_buffer(
            "usp_packed_qkv_src",
            (world_size, s_local, h_local, 3 * head_size),
            q.dtype,
            q.device,
        )

        pack_qkv_destination_major_cpu(q, k, v, world_size, out=packed)
    else:
        packed = torch.empty(
            (world_size, s_local, h_local, 3 * head_size),
            dtype=q.dtype,
            device=q.device,
        )
        for index, tensor in enumerate((q, k, v)):
            head_shards = tensor.view(s_local, world_size, h_local, head_size).permute(
                1, 0, 2, 3
            )
            packed[..., index * head_size : (index + 1) * head_size].copy_(head_shards)

    packed = _usp_all_to_all_single(packed, role="usp_packed_qkv_recv")
    packed = packed.reshape(s_local * world_size, h_local, 3 * head_size)
    q, k, v = packed.split(head_size, dim=-1)
    return q, k, v


def _usp_exchange_prepacked_qkv(
    packed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exchange pre-packed ``[world_size, s_local, h_local, 3 * head_size]`` QKV."""
    world_size, s_local, h_local, width = packed.shape
    head_size = width // 3
    received = _usp_all_to_all_single(packed, role="usp_packed_qkv_recv")
    received = received.reshape(s_local * world_size, h_local, width)
    return received.split(head_size, dim=-1)


_GROUP_AGREEMENT: dict[tuple, bool] = {}


def group_agrees(
    key,
    local_ok: bool,
    group: dist.ProcessGroup,
    device: torch.device,
    *,
    cache: dict[tuple, bool] | None = None,
    settled: bool = True,
) -> bool:
    """Whether ``local_ok`` holds on every rank in ``group``.

    Votes once via ``MIN`` all-reduce and caches the result once every rank
    reports ``settled=True``. While any rank has ``settled=False`` (e.g.
    pending per-layer autotuning), returns ``False`` without caching so all
    ranks re-vote together once settled.
    """
    store = _GROUP_AGREEMENT if cache is None else cache
    cache_key = (key, group, device)
    agreed = store.get(cache_key)
    if agreed is not None:
        return agreed
    if (
        device.type in _A2A_DEVICE_TYPES
        and torch.get_device_module(device).is_current_stream_capturing()
    ):
        return False
    vote = torch.tensor(
        [int(local_ok and settled), int(settled)], dtype=torch.int32, device=device
    )
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    all_ok = bool(vote[0].item())
    if bool(vote[1].item()):
        store[cache_key] = all_ok
    return all_ok


def ulysses_attention_in_format(fmt, q, k, v) -> torch.Tensor:
    """Ulysses attention over [B, S_local, H, D] shards, exchanged in ``fmt``.

    One all-to-all carries ``fmt.encode``'s records (a UlyssesQKVFormat);
    ``fmt.attend`` runs over the gathered sequence and the output exchange
    restores the sequence shards.
    """
    world = get_ulysses_parallel_world_size()
    batch, rows, heads, _ = q.shape
    record = (heads // world, fmt.record_bytes)
    send = _a2a_staging_buffer(
        "usp_format_src", (world, batch * rows, *record), torch.uint8, q.device
    )
    fmt.encode(q, k, v, send)
    received = _usp_all_to_all_single(send, role="usp_format_recv")
    if batch == 1:
        received = received.view(1, world * rows, *record)
    else:
        received = (
            received.view(world, batch, rows, *record)
            .permute(1, 0, 2, 3, 4)
            .reshape(batch, world * rows, *record)
        )
    out = fmt.attend(received)
    exchanged = fmt.exchange_output(out)
    if exchanged is None:
        exchanged = _usp_output_all_to_all(out, head_dim=2)
    return exchanged


def _run_head_group_pipelined_attention(
    exchanges: list[dist.Work],
    received: torch.Tensor,
    attend,
    group,
) -> torch.Tensor:
    groups, world_size, rows, group_heads, width = received.shape
    head_size = width // 3
    heads = world_size * groups * group_heads
    out = _a2a_staging_buffer(
        "usp_output",
        (groups, world_size, rows, group_heads, head_size),
        received.dtype,
        received.device,
    )
    for g in range(groups):
        exchanges[g].wait()
        group_qkv = received[g].view(world_size * rows, group_heads, width)
        group_out = attend(*group_qkv.split(head_size, dim=-1))
        exchanges.append(
            dist.all_to_all_single(
                out[g],
                group_out.reshape(world_size, rows, group_heads, head_size),
                group=group,
                async_op=True,
            )
        )
    for exchange in exchanges[groups:]:
        exchange.wait()
    # [group, rank, row, head, dim] -> [row, rank, group, head, dim]
    return out.permute(2, 1, 0, 3, 4).reshape(rows, heads, head_size)


def ulysses_head_group_pipelined_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attend,
    groups: int,
) -> torch.Tensor:
    """Ulysses attention with the collective exchange pipelined over head groups.

    q/k/v are matching ``[rows, heads, head_size]`` row shards and
    ``attend(q, k, v)`` attends one head group over the gathered rows; it must
    treat heads independently, so the result is the sequential exchange's
    bytes. Every input exchange is queued up front on the collective stream
    and group g's output exchange runs while group g + 1 attends.
    """
    group = get_sp_group().ulysses_group
    world_size = get_ulysses_parallel_world_size()
    rows, heads, head_size = q.shape
    group_heads = heads // (world_size * groups)
    # pack block w * groups + g holds rank w's heads of group g
    packed = pack_qkv_destination_major(
        q,
        k,
        v,
        world_size * groups,
        out=_a2a_staging_buffer(
            "usp_packed_qkv_src",
            (world_size * groups, rows, group_heads, 3 * head_size),
            q.dtype,
            q.device,
        ),
    ).view(world_size, groups, rows, group_heads, 3 * head_size)
    received = _a2a_staging_buffer(
        "usp_packed_qkv_recv",
        (groups, world_size, rows, group_heads, 3 * head_size),
        q.dtype,
        q.device,
    )
    exchanges = [
        dist.all_to_all(
            list(received[g].unbind(0)),
            list(packed[:, g].unbind(0)),
            group=group,
            async_op=True,
        )
        for g in range(groups)
    ]
    return _run_head_group_pipelined_attention(exchanges, received, attend, group)


def ulysses_head_group_pipelined_prepacked_attention(
    packed_qkv: torch.Tensor,
    attend,
) -> torch.Tensor:
    """Ulysses head-group pipelined attention for pre-packed QKV.

    ``packed_qkv`` has shape
    ``[groups, world_size, rows, group_heads, 3 * head_size]``, so each group
    slice is contiguous across ranks and exchanges via ``all_to_all_single``.
    """
    group = get_sp_group().ulysses_group
    world_size = get_ulysses_parallel_world_size()
    if (
        packed_qkv.ndim != 5
        or packed_qkv.shape[1] != world_size
        or packed_qkv.shape[-1] % 3 != 0
    ):
        raise ValueError(
            f"Expected packed_qkv shape [groups, {world_size}, rows, group_heads, 3 * head_size], "
            f"got {tuple(packed_qkv.shape)}"
        )
    groups = packed_qkv.shape[0]
    received = _a2a_staging_buffer(
        "usp_packed_qkv_recv",
        packed_qkv.shape,
        packed_qkv.dtype,
        packed_qkv.device,
    )
    exchanges = [
        dist.all_to_all_single(received[g], packed_qkv[g], group=group, async_op=True)
        for g in range(groups)
    ]
    return _run_head_group_pipelined_attention(exchanges, received, attend, group)


def _packed_qkv_row_view_is_free(x: torch.Tensor) -> bool:
    """True when ``x.view(b * s_local, h, d)`` costs no copy.

    The pack kernel reads q/k/v through explicit row/head strides, so only the
    head_size dim has to be unit-stride; full contiguity is not required. The
    batch and sequence dims still have to merge into one, which is free when
    batch is 1 or when the two dims are already adjacent in memory.
    """
    batch, seq_local = x.shape[0], x.shape[1]
    return x.stride(-1) == 1 and (batch == 1 or x.stride(0) == seq_local * x.stride(1))


def _can_use_packed_qkv_a2a_4d(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, world_size: int
) -> bool:
    return (
        (current_platform.is_cpu() or q.device.type in _A2A_DEVICE_TYPES)
        and q.ndim == 4
        and q.shape == k.shape == v.shape
        and q.dtype == k.dtype == v.dtype
        and q.dtype in (torch.float16, torch.bfloat16)
        and _packed_qkv_row_view_is_free(q)
        and _packed_qkv_row_view_is_free(k)
        and _packed_qkv_row_view_is_free(v)
        and q.shape[2] % world_size == 0
    )


def _expand_kv_heads_for_ulysses(
    k: torch.Tensor,
    v: torch.Tensor,
    num_q_heads: int,
    world_size: int,
    head_dim: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replicate KV heads along ``head_dim`` so Ulysses can shard them evenly.

    Uses the minimal factor ``lcm(kv_heads, world_size) // kv_heads``:
    - ``kv_heads % world_size == 0``: unchanged (zero overhead).
    - ``world_size % kv_heads == 0``: ``world_size`` KV heads (1 KV head/rank).
    - Mixed GQA ratios (e.g. 48Q/12KV at U=8, 6Q/3KV at U=2): ``lcm(kv_heads, U)``
      KV heads, preserving exact Q-to-KV head grouping on every rank.
    """
    kv_heads = k.shape[head_dim]
    if (
        world_size <= 1
        or kv_heads % world_size == 0
        or num_q_heads % world_size != 0
        or num_q_heads % kv_heads != 0
    ):
        return k, v
    repeat_factor = math.lcm(kv_heads, world_size) // kv_heads
    return (
        k.repeat_interleave(repeat_factor, dim=head_dim),
        v.repeat_interleave(repeat_factor, dim=head_dim),
    )


def _pad_heads_for_ulysses(
    tensors: tuple[torch.Tensor, ...], pad_heads: int
) -> tuple[torch.Tensor, ...]:
    """Zero-pad dim=2 by ``pad_heads`` for MHA Ulysses head divisibility."""
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return tuple(
            torch.cat(
                [t, t.new_zeros((*t.shape[:2], pad_heads, t.shape[3]))],
                dim=2,
            )
            for t in tensors
        )
    padded = []
    for index, tensor in enumerate(tensors):
        heads = tensor.shape[2]
        shape = (*tensor.shape[:2], heads + pad_heads, tensor.shape[3])
        buf = _a2a_staging_buffer(
            f"usp_pad_{index}", shape, tensor.dtype, tensor.device
        )
        buf[:, :, :heads].copy_(tensor)
        buf[:, :, heads:].zero_()
        padded.append(buf)
    return tuple(padded)


def _usp_input_all_to_all_gqa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One destination-major BF16 exchange for a single MAGI-2 sequence."""
    world = get_ulysses_parallel_world_size()
    if world <= 1:
        return q, k, v
    _, rows, heads, dim = q.shape
    kv_heads = k.shape[2]
    if (
        q.shape[0] != 1
        or k.shape != v.shape
        or k.shape[:2] != q.shape[:2]
        or k.shape[-1] != dim
        or heads % world
        or kv_heads % world
    ):
        return _usp_input_all_to_all_qkv(q, k, v)
    hq, hk = heads // world, kv_heads // world
    packed = _a2a_staging_buffer(
        "usp_gqa_qkv_src", (world, rows, hq + 2 * hk, dim), q.dtype, q.device
    )
    for tensor, shard in zip((q, k, v), packed.split((hq, hk, hk), dim=2)):
        shard.copy_(tensor.reshape(rows, world, -1, dim).transpose(0, 1))
    received = _usp_all_to_all_single(packed, role="usp_gqa_qkv_recv")
    return tuple(
        tensor.contiguous()
        for tensor in received.reshape(1, world * rows, -1, dim).split(
            (hq, hk, hk), dim=2
        )
    )


def _usp_input_all_to_all_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ulysses input exchange for Q/K/V with heads at dim=2.

    [b, s_local, h, d] x3 -> [b, s_global, h_local, d] x3. Q/K/V are packed
    destination-major by one relayout kernel and exchanged in a single
    collective instead of three; only data movement changes, so the result is
    bit-identical to the unpacked path, which stays as the fallback for
    ineligible inputs (CPU, GQA-mismatched shapes, layouts whose row view
    would copy). Under torch.compile the same layout is built with tensor
    ops, so a compiled DiT also issues one collective instead of three.
    Adapted from the NVlabs Sana sol-engine branch (Apache-2.0).
    """
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return q, k, v

    k, v = _expand_kv_heads_for_ulysses(k, v, q.shape[2], world_size, head_dim=2)

    if q.is_cuda and not _UNCACHED_STAGING:
        fast = flashinfer_ulysses.exchange_qkv(q, k, v, get_sp_group().ulysses_group)
        if fast is not None:
            return fast
    if not _can_use_packed_qkv_a2a_4d(q, k, v, world_size):
        return (
            _usp_input_all_to_all(q, head_dim=2),
            _usp_input_all_to_all(k, head_dim=2),
            _usp_input_all_to_all(v, head_dim=2),
        )

    b, s_local, h_global, d = q.shape
    h_local = h_global // world_size
    rows = b * s_local
    if torch.compiler.is_compiling():
        # The pack kernel launch and the reusable staging buffers cannot be
        # traced. Build the same destination-major layout with tensor ops
        # (Inductor fuses them into one kernel) and receive into a fresh
        # buffer: packed[dst, row, h, :] = [q | k | v][row, dst * h_local + h, :].
        packed = (
            torch.cat(
                [t.reshape(rows, world_size, h_local, d) for t in (q, k, v)],
                dim=-1,
            )
            .permute(1, 0, 2, 3)
            .contiguous()
        )
        packed = _usp_all_to_all_single(packed)
    else:
        if current_platform.is_cpu():
            pack_fn = pack_qkv_destination_major_cpu
        else:
            pack_fn = pack_qkv_destination_major

        packed = pack_fn(
            q.view(rows, h_global, d),
            k.view(rows, h_global, d),
            v.view(rows, h_global, d),
            world_size,
            out=_a2a_staging_buffer(
                "usp_packed_qkv_src",
                (world_size, rows, h_local, 3 * d),
                q.dtype,
                q.device,
            ),
        )
        packed = _usp_all_to_all_single(packed, role="usp_packed_qkv_recv")
    if b == 1:
        # Received chunks are already sequence-major: rank j's rows arrive at
        # offset j * s_local, so flattening the leading dims is a free view.
        packed = packed.view(1, world_size * s_local, h_local, 3 * d)
    else:
        packed = (
            packed.view(world_size, b, s_local, h_local, 3 * d)
            .permute(1, 0, 2, 3, 4)
            .contiguous()
            .view(b, world_size * s_local, h_local, 3 * d)
        )
    q, k, v = packed.split(d, dim=-1)
    # Copy out before the staging buffer is recycled by the next collective.
    return q.contiguous(), k.contiguous(), v.contiguous()


def _usp_input_all_to_all_varlen(
    x: torch.Tensor, seq_lens: list[int], head_dim: int = 1
) -> torch.Tensor:
    """
    Perform Ulysses-style input all-to-all over the head dimension with variable
    local sequence lengths.

    Default layout expects heads at dim=1 and sequence at dim=2:
        [b, h, s_local, d] -> [b, h_local, s_global, d]

    If heads are at dim=2 (input is [b, s_local, h, d]), set head_dim=2, and the
    function returns [b, s_global, h_local, d], preserving the original
    head/sequence dim ordering.

    Args:
        x: A 4D tensor with layout [b, *, *, d] where '*' are sequence and heads
        seq_lens: Local sequence lengths for each rank in the Ulysses group
        head_dim: Which dimension index corresponds to heads (1 or 2)

    Returns:
        Tensor with the same dim order as input, with heads sharded and sequence gathered.
    """
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return x

    if (
        flashinfer_ulysses.enabled()
        and len(seq_lens) == world_size
        and len(set(seq_lens)) == 1
        and x.shape[3 - head_dim] == seq_lens[0]
    ):
        return _usp_input_all_to_all(x, head_dim=head_dim)

    if world_size == 2:
        fast = _ipc_varlen_fast(x, seq_lens, head_dim, "input")
        if fast is not None:
            return fast

    assert x.ndim == 4, f"x must have 4 dimensions, got {x.ndim}"
    assert head_dim in (1, 2), f"head_dim must be 1 or 2, got {head_dim}"
    assert len(seq_lens) == world_size, (
        f"seq_lens must have length {world_size}, got {len(seq_lens)}"
    )

    rank = get_ulysses_parallel_rank()

    # Move the dimension to be split (h_global) to dim 0 for all_to_all_single
    if head_dim == 1:
        b, h_global, s_local, d = x.shape
        # Shape transition: [b, h_global, s_local, d] -> [h_global, b, s_local, d]
        permute_order = (1, 0, 2, 3)
    else:  # head_dim == 2
        b, s_local, h_global, d = x.shape
        # Shape transition: [b, s_local, h_global, d] -> [h_global, b, s_local, d]
        permute_order = (2, 0, 1, 3)

    assert s_local == seq_lens[rank], (
        f"s_local ({s_local}) must equal seq_lens[{rank}] ({seq_lens[rank]})"
    )
    assert h_global % world_size == 0, (
        f"h_global ({h_global}) must be divisible by world_size ({world_size})"
    )

    h_local = h_global // world_size

    x = x.permute(permute_order).contiguous()
    x = x.reshape(world_size, h_local, b, s_local, d)
    input_split_sizes = [h_local * b * s_local * d] * world_size
    output_split_sizes = [h_local * b * seq_len * d for seq_len in seq_lens]
    x = _usp_all_to_all_single_varlen(x, output_split_sizes, input_split_sizes)

    chunks = []
    offset = 0
    for seq_len, split_size in zip(seq_lens, output_split_sizes):
        chunk = x[offset : offset + split_size].reshape(h_local, b, seq_len, d)
        chunks.append(chunk)
        offset += split_size
    x = torch.cat(chunks, dim=2)

    if head_dim == 1:
        # Shape transition: [h_local, b, s_global, d] -> [b, h_local, s_global, d]
        x = x.permute(1, 0, 2, 3).contiguous()
    else:  # head_dim == 2
        # Shape transition: [h_local, b, s_global, d] -> [b, s_global, h_local, d]
        x = x.permute(1, 2, 0, 3).contiguous()

    return x


def _usp_output_all_to_all(x: torch.Tensor, head_dim: int = 1) -> torch.Tensor:
    """
    Perform Ulysses-style output all-to-all over the head dimension (inverse of input).

    Default layout expects heads at dim=1 and sequence at dim=2:
        [b, h_local, s, d] -> [b, h, s_local, d]

    If heads are at dim=2 (input is [b, s_global, h // world_size, d]), set head_dim=2,
    and the function returns [b, s_local, h, d], preserving the original head/sequence
    dim ordering.

    Args:
        x: A 4D tensor with layout [b, *, *, d] where '*' are sequence and heads
        head_dim: Which dimension index corresponds to heads (1 or 2)

    Returns:
        Tensor with the same dim order as input, with heads gathered and sequence sharded.
    """
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return x

    if x.is_cuda and not _UNCACHED_STAGING:
        fast = flashinfer_ulysses.exchange(
            x, get_sp_group().ulysses_group, scatter=False, head_dim=head_dim
        )
        if fast is not None:
            return fast

    if world_size == 2 and head_dim == 2 and x.shape[1] % 2 == 0:
        half_len = x.shape[1] // 2
        fast = _ipc_varlen_fast(x, [half_len, half_len], 2, "output")
        if fast is not None:
            return fast

    assert x.ndim == 4, f"x must have 4 dimensions, got {x.ndim}"
    assert head_dim in (1, 2), f"head_dim must be 1 or 2, got {head_dim}"

    # Move the dimension to be split (s_global) to dim 0 for all_to_all_single
    if head_dim == 1:
        b, h_local, s_global, d = x.shape
        # Shape transition: [b, h_local, s_global, d] -> [s_global, b, h_local, d]
        permute_order = (2, 0, 1, 3)
    else:  # head_dim == 2
        b, s_global, h_local, d = x.shape
        # Shape transition: [b, s_global, h_local, d] -> [s_global, b, h_local, d]
        permute_order = (1, 0, 2, 3)

    assert s_global % world_size == 0, (
        f"s_global ({s_global}) must be divisible by world_size ({world_size})"
    )

    s_local, h_global = s_global // world_size, h_local * world_size

    x = x.permute(permute_order).contiguous()
    x = _usp_all_to_all_single(x, role="usp_output")
    x = x.reshape(world_size, s_local, b, h_local, d)

    # Reorder dims to place 'world_size' adjacent to 'h_local' to merge them into 'h_global'
    if head_dim == 1:
        # Shape transition: [world_size, s_local, b, h_local, d] -> [b, world_size, h_local, s_local, d]
        x = x.permute(2, 0, 3, 1, 4).contiguous().reshape(b, h_global, s_local, d)
    else:  # head_dim == 2
        # Shape transition: [world_size, s_local, b, h_local, d] -> [b, s_local, world_size, h_local, d]
        x = usp_merge_heads(x).reshape(b, s_local, h_global, d)

    return x


def _usp_output_all_to_all_varlen(
    x: torch.Tensor, seq_lens: list[int], head_dim: int = 1
) -> torch.Tensor:
    """
    Perform Ulysses-style output all-to-all over the head dimension (inverse of input)
    with variable local sequence lengths.

    Default layout expects heads at dim=1 and sequence at dim=2:
        [b, h_local, s, d] -> [b, h, s_local, d]

    If heads are at dim=2 (input is [b, s_global, h // world_size, d]), set head_dim=2,
    and the function returns [b, s_local, h, d], preserving the original head/sequence
    dim ordering.

    Args:
        x: A 4D tensor with layout [b, *, *, d] where '*' are sequence and heads
        seq_lens: Local sequence lengths for each rank in the Ulysses group
        head_dim: Which dimension index corresponds to heads (1 or 2)

    Returns:
        Tensor with the same dim order as input, with heads gathered and sequence sharded.
    """
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return x

    if (
        flashinfer_ulysses.enabled()
        and len(seq_lens) == world_size
        and len(set(seq_lens)) == 1
        and x.shape[3 - head_dim] == seq_lens[0] * world_size
    ):
        return _usp_output_all_to_all(x, head_dim=head_dim)

    if world_size == 2:
        fast = _ipc_varlen_fast(x, seq_lens, head_dim, "output")
        if fast is not None:
            return fast

    assert x.ndim == 4, f"x must have 4 dimensions, got {x.ndim}"
    assert head_dim in (1, 2), f"head_dim must be 1 or 2, got {head_dim}"
    assert len(seq_lens) == world_size, (
        f"seq_lens must have length {world_size}, got {len(seq_lens)}"
    )

    rank = get_ulysses_parallel_rank()

    # Move the sequence dimension to dim 2 for splitting across seq_lens
    if head_dim == 1:
        b, h_local, s_global, d = x.shape
        # Shape transition: [b, h_local, s_global, d] -> [h_local, b, s_global, d]
        permute_order = (1, 0, 2, 3)
    else:  # head_dim == 2
        b, s_global, h_local, d = x.shape
        # Shape transition: [b, s_global, h_local, d] -> [h_local, b, s_global, d]
        permute_order = (2, 0, 1, 3)

    assert s_global == sum(seq_lens), (
        f"s_global ({s_global}) must equal sum(seq_lens) ({sum(seq_lens)})"
    )

    s_local = seq_lens[rank]

    x = x.permute(permute_order).contiguous()
    input_chunks = []
    start = 0
    for seq_len in seq_lens:
        end = start + seq_len
        input_chunks.append(x[:, :, start:end, :].contiguous().reshape(-1))
        start = end
    x = torch.cat(input_chunks, dim=0)
    input_split_sizes = [h_local * b * seq_len * d for seq_len in seq_lens]
    output_split_sizes = [h_local * b * s_local * d] * world_size
    x = _usp_all_to_all_single_varlen(x, output_split_sizes, input_split_sizes)

    chunks = []
    offset = 0
    for split_size in output_split_sizes:
        chunk = x[offset : offset + split_size].reshape(h_local, b, s_local, d)
        chunks.append(chunk)
        offset += split_size
    x = torch.cat(chunks, dim=0)

    if head_dim == 1:
        # Shape transition: [h_global, b, s_local, d] -> [b, h_global, s_local, d]
        x = x.permute(1, 0, 2, 3).contiguous()
    else:  # head_dim == 2
        # Shape transition: [h_global, b, s_local, d] -> [b, s_local, h_global, d]
        x = x.permute(1, 2, 0, 3).contiguous()

    return x


# Wan A14B, 81 frames at 480p, split over four GPUs.
_FUSED_RING_MIN_SEQ_LEN = 8190


def _local_fused_ring_supported(impl, device: torch.device) -> bool:
    if (
        device.type != "cuda"
        or torch.version.hip is not None
        or torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3))
    ):
        return False

    from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn

    return (
        isinstance(impl, flash_attn.FlashAttentionImpl)
        and flash_attn.fa_ver == 4
        and not impl.causal
    )


def _fused_ring_agreed(
    impl,
    group: dist.ProcessGroup,
    device: torch.device,
    *,
    agreement_cache: dict[tuple, bool] | None = None,
    agreement_key=None,
) -> bool:
    vote_key = ("fused_ring", agreement_key)
    store = _GROUP_AGREEMENT if agreement_cache is None else agreement_cache
    cache_key = (vote_key, group, device)
    agreed = store.get(cache_key)
    if agreed is not None:
        return agreed

    from sglang.multimodal_gen.runtime.layers.attention import autotune

    settled = not autotune.is_pending(impl)
    local_ok = _local_fused_ring_supported(impl, device)
    agreed = group_agrees(
        vote_key,
        local_ok,
        group,
        device,
        cache=store,
        settled=settled,
    )
    if local_ok and settled and not agreed and cache_key in store:
        logger.info_once(
            "Disabling fused ring attention because not all ring ranks "
            "support FA4 on Blackwell; falling back to P2P."
        )
    return agreed


def _try_fused_ring(
    query,
    key,
    value,
    impl,
    group,
    *,
    agreement_cache: dict[tuple, bool] | None = None,
    agreement_key=None,
):
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or query.shape[2:] != (40, 128)
        or query.shape[0] != 1
        or query.shape[1] < _FUSED_RING_MIN_SEQ_LEN
        or not (query.shape == key.shape == value.shape)
        or not (query.dtype == key.dtype == value.dtype == torch.bfloat16)
    ):
        return None

    from torch.distributed.tensor.experimental._attention import _RotateMethod

    world = dist.get_world_size(group)
    if (
        world not in (2, 4)
        or not _cp_options.convert_to_f32
        or _cp_options.enable_load_balance
        or _cp_options.rotate_method != _RotateMethod.ALL_GATHER
    ):
        return None

    # All ranks must agree on all-gather vs P2P before issuing either collective.
    if not _fused_ring_agreed(
        impl,
        group,
        query.device,
        agreement_cache=agreement_cache,
        agreement_key=agreement_key,
    ):
        return None

    # Stack [K, V] in BHSD; FA4 accepts the transposed gathered views directly.
    rank = dist.get_rank(group)
    kv = torch.stack((key.transpose(1, 2), value.transpose(1, 2)))
    gathered = kv.new_empty((world * 2, *kv.shape[1:]))
    work = dist.all_gather_into_tensor(gathered, kv, group=group, async_op=True)
    out, lse = impl.forward(
        query, key, value, attn_metadata=None, return_softmax_lse=True
    )
    work.wait()
    chunks = gathered.unflatten(0, (world, 2)).transpose(3, 4)
    for step in range(1, world):
        k, v = chunks[rank - step].unbind()
        block_out, block_lse = impl.forward(
            query, k, v, attn_metadata=None, return_softmax_lse=True
        )
        out, lse = _merge_ring_step(
            out, lse, block_out, block_lse, is_final_step=step == world - 1
        )
    return out.to(query.dtype), lse


def _merge_attention_pair(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # out_*: [T, H, D] or [B, T, H, D]; lse_*: [H, T] or [B, H, T].
    lse_a_f32 = lse_a.to(torch.float32)
    lse_b_f32 = lse_b.to(torch.float32)
    new_lse = torch.logaddexp(lse_a_f32, lse_b_f32)
    weight_a = torch.exp(lse_a_f32 - new_lse).transpose(-2, -1).unsqueeze(-1)
    weight_b = torch.exp(lse_b_f32 - new_lse).transpose(-2, -1).unsqueeze(-1)
    merged = out_a.to(torch.float32) * weight_a + out_b.to(torch.float32) * weight_b
    return merged, new_lse


def _merge_attention_partials(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> torch.Tensor:
    return _merge_attention_pair(out_a, lse_a, out_b, lse_b)[0]


def _ring_merge_attention(
    out_acc: torch.Tensor | None,
    lse_acc: torch.Tensor | None,
    step_out: torch.Tensor,
    step_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if out_acc is None:
        return step_out.to(torch.float32), step_lse.to(torch.float32)
    assert lse_acc is not None
    return _merge_attention_pair(out_acc, lse_acc, step_out, step_lse)


def _can_use_triton_ring_merge(
    step_out: torch.Tensor,
    step_lse: torch.Tensor,
) -> bool:
    return (
        not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and step_out.is_cuda
        and torch.version.hip is None
        and step_out.ndim == 4
        and step_out.shape[0] == 1
        and step_out.shape[3] == 128
        and step_out.dtype == torch.bfloat16
        and step_lse.dtype == torch.float32
        and step_out.is_contiguous()
        and step_lse.is_contiguous()
    )


def _make_dense_ring_chunk_fn(attn_impl: "AttentionImpl"):
    def attend_chunk(q_chunk, k_chunk, v_chunk):
        out, lse, *_ = attn_impl.forward(
            q_chunk, k_chunk, v_chunk, attn_metadata=None, return_softmax_lse=True
        )
        return out, lse

    return attend_chunk


def _merge_ring_step(
    out_acc: torch.Tensor | None,
    lse_acc: torch.Tensor | None,
    step_out: torch.Tensor,
    step_lse: torch.Tensor,
    *,
    is_final_step: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if out_acc is None:
        return step_out, step_lse.to(torch.float32)
    assert lse_acc is not None
    if _can_use_triton_ring_merge(step_out, step_lse):
        from sglang.kernels.ops.attention.ring_merge import ring_merge

        return ring_merge(out_acc, lse_acc, step_out, step_lse, final=is_final_step)
    return _ring_merge_attention(out_acc, lse_acc, step_out, step_lse)


def _ring_p2p_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attend_chunk,
    group: dist.ProcessGroup,
    real_seq_len: int | None = None,
    return_softmax_lse: bool = False,
):
    ring_ws = dist.get_world_size(group)
    ring_rank = dist.get_rank(group)
    ring_chunk_len = k.shape[-3]

    def _chunk_used(step: int) -> int:
        if real_seq_len is None:
            return ring_chunk_len
        src_rank = (ring_rank - step) % ring_ws
        return min(max(real_seq_len - src_rank * ring_chunk_len, 0), ring_chunk_len)

    def _empty_result():
        out = q.new_zeros((*q.shape[:-1], v.shape[-1]))
        if not return_softmax_lse:
            return out
        lse = q.new_full(
            (*q.shape[:-3], q.shape[-2], q.shape[-3]),
            float("-inf"),
            dtype=torch.float32,
        )
        return out, lse

    # isend/irecv address peers by global rank even on a subgroup.
    next_global_rank = dist.get_global_rank(group, (ring_rank + 1) % ring_ws)
    prev_global_rank = dist.get_global_rank(group, (ring_rank - 1) % ring_ws)

    # Reuse two stacked KV buffers across calls so queued layers do not keep
    # fresh P2P allocations alive waiting on the communication stream.
    kv_bufs = [
        _a2a_staging_buffer(f"ring_kv_{i}", (2, *k.shape), k.dtype, k.device)
        for i in range(2)
    ]
    torch.stack((k, v), out=kv_bufs[0])
    cur = 0

    last_active_step = max(
        (step for step in range(ring_ws) if _chunk_used(step) > 0), default=-1
    )
    out_acc: torch.Tensor | None = None
    lse_acc: torch.Tensor | None = None
    for step in range(ring_ws):
        nxt = 1 - cur
        pending_ops = None
        if step < ring_ws - 1:
            pending_ops = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, kv_bufs[cur], next_global_rank, group=group),
                    dist.P2POp(dist.irecv, kv_bufs[nxt], prev_global_rank, group=group),
                ]
            )

        remote_used = _chunk_used(step)
        if remote_used > 0:
            if remote_used == ring_chunk_len:
                key, value = kv_bufs[cur][0], kv_bufs[cur][1]
            else:
                key = kv_bufs[cur][0, ..., :remote_used, :, :]
                value = kv_bufs[cur][1, ..., :remote_used, :, :]
            step_out, step_lse = attend_chunk(q, key, value)
            out_acc, lse_acc = _merge_ring_step(
                out_acc,
                lse_acc,
                step_out,
                step_lse,
                is_final_step=step == last_active_step,
            )

        if pending_ops is not None:
            for op in pending_ops:
                op.wait()
            cur = nxt

    if out_acc is None:
        return _empty_result()
    out = out_acc.to(q.dtype)
    assert lse_acc is not None
    return (out, lse_acc) if return_softmax_lse else out


def _ring_attn_templated_fallback(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attn_impl: "AttentionImpl",
    ring_pg: dist.ProcessGroup,
    is_causal: bool,
    dropout_p: float,
    return_softmax_lse: bool,
):
    from torch.distributed.tensor.experimental._attention import (
        _templated_ring_attention,
    )

    # _templated_ring_attention expects [B, H, S, D] tensors.
    query = torch.permute(query, [0, 2, 1, 3]).contiguous()
    key = torch.permute(key, [0, 2, 1, 3]).contiguous()
    value = torch.permute(value, [0, 2, 1, 3]).contiguous()

    def attn_callable_adapter(q, k, v, *args, **kwargs):
        output, softmax_lse, *rest = attn_impl.forward(
            torch.permute(q, [0, 2, 1, 3]),
            torch.permute(k, [0, 2, 1, 3]),
            torch.permute(v, [0, 2, 1, 3]),
            attn_metadata=None,
            return_softmax_lse=True,
        )
        return torch.permute(output, [0, 2, 1, 3]), softmax_lse, *rest

    out, lse, *_ = _templated_ring_attention(
        seq_dim=1,
        op=attn_callable_adapter,
        dropout_p=dropout_p,
        is_causal=is_causal,
        query=query,
        key=key,
        value=value,
        group=ring_pg,
    )
    output = torch.permute(out, [0, 2, 1, 3])
    return (output, lse) if return_softmax_lse else output


def ring_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_impl: "AttentionImpl",
    is_causal: bool = False,
    dropout_p: float = 0.0,
    return_softmax_lse: bool = False,
    *,
    agreement_cache: dict[tuple, bool] | None = None,
    agreement_key=None,
):
    """Ring attention over [B, S, H, D] shards; returns out or (out, [B, H, S] fp32 lse)."""
    ring_pg = get_sp_group().ring_group
    assert ring_pg is not None, "Ring process group is not initialized."

    effective_causal = is_causal or bool(getattr(attn_impl, "causal", False))
    if not effective_causal and dropout_p == 0.0:
        result = _try_fused_ring(
            query,
            key,
            value,
            attn_impl,
            ring_pg,
            agreement_cache=agreement_cache,
            agreement_key=agreement_key,
        )
        if result is not None:
            return result if return_softmax_lse else result[0]

        return _ring_p2p_attention(
            query,
            key,
            value,
            attend_chunk=_make_dense_ring_chunk_fn(attn_impl),
            group=ring_pg,
            return_softmax_lse=return_softmax_lse,
        )

    return _ring_attn_templated_fallback(
        query,
        key,
        value,
        attn_impl=attn_impl,
        ring_pg=ring_pg,
        is_causal=effective_causal,
        dropout_p=dropout_p,
        return_softmax_lse=return_softmax_lse,
    )


def _ring_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_impl: "AttentionImpl",
    real_seq_len: int,
    ring_ws: int,
) -> torch.Tensor:
    ring_pg = get_sp_group().ring_group
    assert ring_pg is not None, "Ring process group is not initialized."
    assert dist.get_world_size(ring_pg) == ring_ws, (
        f"ring_ws ({ring_ws}) does not match ring_group world size "
        f"({dist.get_world_size(ring_pg)})"
    )
    attend_chunk = (
        attn_impl.forward_ring_kv_chunk
        if q.ndim == 3
        else _make_dense_ring_chunk_fn(attn_impl)
    )
    return _ring_p2p_attention(
        q,
        k,
        v,
        attend_chunk=attend_chunk,
        group=ring_pg,
        real_seq_len=real_seq_len,
    )
