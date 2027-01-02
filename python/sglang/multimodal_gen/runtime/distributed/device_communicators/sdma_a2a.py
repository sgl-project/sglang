# SPDX-License-Identifier: Apache-2.0
"""SDMA copy-engine transport for the Ulysses all-to-all on AMD GPUs.

RCCL's all-to-all is a kernel on the compute units. Here each rank's chunk for
a peer moves on an SDMA engine (one or two per peer link) straight into that
peer's IPC-mapped receive buffer: no compute units, no rendezvous, same bytes.
Adapted from Pika-Labs/Pika-H3-Flex@contrib/amd-mi350x (src/pika_h3/sdma.py).

One post with a flag, number n (the same on every rank):
  sender stream:   producers ... | write ready := 0
  sender engines:  ready == 0 -> data copies -> 8-byte copy of n into the
                   peer's flag for this sender
  receiver stream: wait until every peer's flag >= n and its own copies ended
An exchange fills one receive slot. A rank may send it in several posts (rows
it has ready go while it produces the rest): a post without a flag is covered
by a later one, whose flag follows both posts' copies, so peers need not split
alike there. Several posts of an exchange may each write a flag (the Ulysses
input: head groups 0..G-1, then outputs), so a receiver reads the first groups
while the rest travel; every rank must post those alike, and each flag follows
the earlier ones via ``last_flag_done``.
Three receive slots rotate. A peer writes the slot of exchange e again for
exchange e + 3, once its stream passed its waits of exchange e + 2; those need
this rank's flags of exchange e + 2, whose posts follow everything this rank's
stream reads of exchange e. Two slots would hang that on the flags of exchange
e + 1, and the attention pipeline posts its output exchange while its last
wave still reads the input exchange's keys.

On SR-IOV virtual functions (e.g. MI355X / MI350X VF),
``hsa_amd_memory_get_preferred_copy_engine`` returns 0 while
``hsa_amd_memory_copy_engine_status`` exposes the usable hardware SDMA engines
(e.g. 0xfffc, 14 engines on bits 2..15). We fall back to
``copy_engine_status`` to assign distinct hardware engines per peer link (and
optionally stripe large copies across two distinct engines per peer), falling
back cleanly to 64B-aligned RCCL if no dedicated engines are available.

Superseded receive buffers close their peer IPC mappings, synchronize across the
process group, and release the old ``hipMalloc`` allocation on growth so
ascending request shapes (5s -> 10s -> 20s -> 30s) never leak multi-GB HBM.
"""

import contextlib
import os
import ctypes
import dataclasses
import logging
import math
import subprocess
import time

import torch
import torch.distributed as dist

from sglang.kernels.ops.diffusion import copy_head_groups
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
    _Unsupported,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
    IpcPeerTimeoutError,
    _balanced_head_partition,
    _explicit_pipeline_group_sizes,
    _member_devices,
    _partition_shared_kv_q_groups,
    _PipelinePlan,
)
from sglang.multimodal_gen.runtime.utils.device_errors import exception_chain_has

logger = logging.getLogger(__name__)


def _get_merge_sdma_out_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _merge_sdma_out_kernel(
        recv_ptr,
        own_ptr,
        out_ptr,
        s_local,
        stride_rp,
        stride_rt,
        stride_ot,
        stride_out_t,
        WORLD: tl.constexpr,
        RANK: tl.constexpr,
        DST_H0: tl.constexpr,
        DST_HL: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
        peer = tl.program_id(1)
        toks = t0 + tl.arange(0, BLOCK_T)
        cols = tl.arange(0, BLOCK)
        mask = (toks[:, None] < s_local) & (cols[None, :] < WIDTH)
        dst_col = (peer * DST_HL + DST_H0) * HEAD_DIM
        if peer == RANK:
            val = tl.load(
                own_ptr + toks[:, None] * stride_ot + cols[None, :],
                mask=mask,
                other=0.0,
            )
        else:
            base = recv_ptr + peer.to(tl.int64) * stride_rp
            val = tl.load(
                base + toks[:, None] * stride_rt + cols[None, :],
                mask=mask,
                other=0.0,
            )
        tl.store(
            out_ptr + toks[:, None] * stride_out_t + dst_col + cols[None, :],
            val,
            mask=mask,
        )

    return _merge_sdma_out_kernel


_MERGE_SDMA_OUT_KERNEL = None
_PACK_SDMA_QKV_KERNEL = None


def _get_pack_sdma_qkv_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _pack_sdma_qkv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        qs_ptr,
        ks_ptr,
        vs_ptr,
        own_q_ptr,
        own_k_ptr,
        own_v_ptr,
        s_local,
        stride_qt,
        stride_kt,
        stride_vt,
        stride_sp,
        stride_st,
        stride_ot,
        RANK: tl.constexpr,
        H0: tl.constexpr,
        HL: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        t0 = tl.program_id(0).to(tl.int64) * BLOCK_T
        peer = tl.program_id(1)
        part = tl.program_id(2)
        toks = t0 + tl.arange(0, BLOCK_T)
        cols = tl.arange(0, BLOCK)
        mask = (toks[:, None] < s_local) & (cols[None, :] < WIDTH)
        src_col = (peer * HL + H0) * HEAD_DIM
        p64 = peer.to(tl.int64)
        if part == 0:
            val = tl.load(
                q_ptr + toks[:, None] * stride_qt + src_col + cols[None, :],
                mask=mask,
                other=0.0,
            )
            if peer == RANK:
                tl.store(
                    own_q_ptr + toks[:, None] * stride_ot + cols[None, :],
                    val,
                    mask=mask,
                )
            else:
                tl.store(
                    qs_ptr + p64 * stride_sp + toks[:, None] * stride_st + cols[None, :],
                    val,
                    mask=mask,
                )
        elif part == 1:
            val = tl.load(
                k_ptr + toks[:, None] * stride_kt + src_col + cols[None, :],
                mask=mask,
                other=0.0,
            )
            if peer == RANK:
                tl.store(
                    own_k_ptr + toks[:, None] * stride_ot + cols[None, :],
                    val,
                    mask=mask,
                )
            else:
                tl.store(
                    ks_ptr + p64 * stride_sp + toks[:, None] * stride_st + cols[None, :],
                    val,
                    mask=mask,
                )
        else:
            val = tl.load(
                v_ptr + toks[:, None] * stride_vt + src_col + cols[None, :],
                mask=mask,
                other=0.0,
            )
            if peer == RANK:
                tl.store(
                    own_v_ptr + toks[:, None] * stride_ot + cols[None, :],
                    val,
                    mask=mask,
                )
            else:
                tl.store(
                    vs_ptr + p64 * stride_sp + toks[:, None] * stride_st + cols[None, :],
                    val,
                    mask=mask,
                )

    return _pack_sdma_qkv_kernel


def _pack_sdma_qkv_in(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qs: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    own_q: torch.Tensor,
    own_k: torch.Tensor,
    own_v: torch.Tensor,
    *,
    world: int,
    rank: int,
    h0: int,
    hl: int,
    gh: int,
    head_dim: int,
) -> None:
    """Single-launch zero-copy pack of Q, K, V for one head group into peer send buffers and local slot."""
    global _PACK_SDMA_QKV_KERNEL
    import triton

    if _PACK_SDMA_QKV_KERNEL is None:
        _PACK_SDMA_QKV_KERNEL = _get_pack_sdma_qkv_kernel()
    s_local = own_q.shape[0]
    width = gh * head_dim
    # q, k, v are [1, s_local, world * hl, head_dim] with last 2 dims contiguous
    q2 = q[0].view(s_local, -1)
    k2 = k[0].view(s_local, -1)
    v2 = v[0].view(s_local, -1)
    qs3 = qs.view(world, s_local, width)
    ks3 = ks.view(world, s_local, width)
    vs3 = vs.view(world, s_local, width)
    oq2 = own_q.view(s_local, width)
    ok2 = own_k.view(s_local, width)
    ov2 = own_v.view(s_local, width)
    block_w = triton.next_power_of_2(width)
    block_t = 8 if block_w <= 256 else (4 if block_w <= 512 else 2)
    _PACK_SDMA_QKV_KERNEL[(triton.cdiv(s_local, block_t), world, 3)](
        q2,
        k2,
        v2,
        qs3,
        ks3,
        vs3,
        oq2,
        ok2,
        ov2,
        s_local,
        q2.stride(0),
        k2.stride(0),
        v2.stride(0),
        qs3.stride(0),
        qs3.stride(1),
        oq2.stride(0),
        RANK=rank,
        H0=h0,
        HL=hl,
        HEAD_DIM=head_dim,
        WIDTH=width,
        BLOCK=block_w,
        BLOCK_T=block_t,
        num_warps=4,
    )


def _merge_sdma_out_into(
    out_recv: torch.Tensor,
    own_out: torch.Tensor,
    dst: torch.Tensor,
    *,
    world: int,
    rank: int,
    dst_h0: int,
    dst_hl: int,
    head_dim: int,
) -> None:
    """Zero-copy merge of peer SDMA receive slots and local own_out into dst [s_local, world * dst_hl * head_dim]."""
    global _MERGE_SDMA_OUT_KERNEL
    import triton

    if _MERGE_SDMA_OUT_KERNEL is None:
        _MERGE_SDMA_OUT_KERNEL = _get_merge_sdma_out_kernel()
    s_local = own_out.shape[0]
    gh = own_out.shape[1]
    width = gh * head_dim
    recv_2d = out_recv.view(world, s_local, width)
    own_2d = own_out.view(s_local, width)
    dst_2d = dst.view(s_local, -1)
    block_w = triton.next_power_of_2(width)
    block_t = 8 if block_w <= 256 else (4 if block_w <= 512 else 2)
    _MERGE_SDMA_OUT_KERNEL[(triton.cdiv(s_local, block_t), world)](
        recv_2d,
        own_2d,
        dst_2d,
        s_local,
        recv_2d.stride(0),
        recv_2d.stride(1),
        own_2d.stride(0),
        dst_2d.stride(0),
        WORLD=world,
        RANK=rank,
        DST_H0=dst_h0,
        DST_HL=dst_hl,
        HEAD_DIM=head_dim,
        WIDTH=width,
        BLOCK=block_w,
        BLOCK_T=block_t,
        num_warps=4,
    )


# signal sets cycled over the calls; a set is re-armed only after its call ended
_RING = 1024
# receive slots rotated over the exchanges
_SLOTS = 3
# flag values the engines copy from; rewritten every _VALUES calls
_VALUES = 1 << 16
# int64 slots between two peers' flags (64 bytes: one cache line each)
_FLAG_STRIDE = 8
_HANDLE_BYTES = 64
# Exported flag buffers allocated via sd_malloc (hipMalloc) so HIP IPC export
# succeeds even when PYTORCH_HIP_ALLOC_CONF=expandable_segments:True (VMM).
# Entries: (flags_tensor, exported_handle, raw_ptr, device_index).
_FLAGS_POOL: list[tuple[torch.Tensor, tuple[bytes, int], int, int]] = []
# Exported or sender buffers retained permanently when safe teardown/completion
# cannot be confirmed (prevents HIP IPC UB or live SDMA DMA UAF).
_RETIRED_BUFFERS: list[object] = []


class _DevicePointer:
    """A raw device allocation as a ``__cuda_array_interface__`` source."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
            "strides": None,
        }


def _all_agree(ok: bool, group, buf: torch.Tensor | None = None) -> bool:
    if buf is not None:
        buf.fill_(int(ok))
        agreed = buf
    else:
        agreed = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
    return agreed.item() == 1


def _parse_timeout_budget(timeout_ms_raw: float, khz: int) -> tuple[int, int]:
    """Convert configured timeout (ms) into (host_ms, gpu_ticks).

    0 disables bounded waits; any positive finite duration rounds up to at least
    1 ms / 1 tick so sub-millisecond values never silently disable timeouts.
    """
    val = float(timeout_ms_raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"SGLANG_DIFFUSION_SDMA_TIMEOUT_MS must be finite and >= 0, got {timeout_ms_raw!r}"
        )
    if val == 0.0:
        return 0, 0
    eff_khz = khz if khz > 0 else 100_000
    host_ms = min(max(1, math.ceil(val)), (1 << 63) - 1)
    gpu_ticks = min(max(1, math.ceil(val * eff_khz)), (1 << 64) - 1)
    return host_ms, gpu_ticks


def _align64(n: int) -> int:
    return (n + 63) & ~63


class _AttentionLayout:
    """64-byte-aligned Q groups, unique interleaved K/V spans and returned outputs."""

    def __init__(self, plan: _PipelinePlan, element_size: int, kv_spans):
        self.recv_bytes = self.send_bytes = 0
        rows = plan.world * plan.batch * plan.s_local
        head_bytes = plan.head_dim * element_size

        def reserve(nbytes: int) -> int:
            offset = self.recv_bytes
            self.recv_bytes += _align64(nbytes)
            return offset

        def inputs(part: int, heads: int) -> int:
            # Replicated rows live in the receive slot and are never sent.
            width = heads * head_bytes
            self.send_bytes += _align64(rows * width)
            return reserve((plan.rows(part) if plan.batch == 1 else rows) * width)

        self.q_off = [inputs(0, n) for n in plan.part_group_sizes(0)]
        self.k_off, self.v_off = [], []
        for _, n, _ in kv_spans:
            self.k_off.append(inputs(1, n))
            self.v_off.append(inputs(2, n))
        self.out_peer_bytes = [
            plan.out_block_numel(g) * element_size for g in range(plan.groups)
        ]
        self.out_off = [reserve(plan.world * n) for n in self.out_peer_bytes]


def _extract_engine_bits(mask: int) -> list[int]:
    """Return individual single-bit SDMA engine masks from ``mask``, low to high."""
    bits: list[int] = []
    rem = int(mask)
    while rem:
        bit = rem & -rem
        bits.append(bit)
        rem ^= bit
    return bits


def _assign_engines(
    peers: list[int],
    preferred_masks: dict[int, int],
    status_masks: dict[int, int],
    *,
    engines_per_peer: int = 1,
    pairing: str = "strided",
) -> tuple[dict[int, int], dict[int, int], str] | None:
    """Assign distinct primary (and optional secondary) SDMA engine bits per peer.

    Tries ``preferred_masks`` first; when any peer lacks a distinct preferred
    engine (SR-IOV VF case where preferred is 0), falls back to
    ``status_masks`` from ``hsa_amd_memory_copy_engine_status``. Returns
    ``(primary, secondary, source)`` or ``None`` when no dedicated primary
    engine per peer exists.
    """
    if not peers:
        return {}, {}, "none"
    pref = {
        p: int(preferred_masks.get(p, 0)) & -int(preferred_masks.get(p, 0))
        for p in peers
    }
    pref_ok = len(set(pref.values())) == len(peers) and all(pref.values())
    if pref_ok and engines_per_peer <= 1:
        return pref, {}, "preferred"

    avail = {p: _extract_engine_bits(status_masks.get(p, 0)) for p in peers}
    if pref_ok:
        primary = dict(pref)
        used = set(primary.values())
        source = "preferred+status"
    else:
        n = len(peers)
        first_pool = avail[peers[0]]
        homogeneous = all(avail[p] == first_pool for p in peers)
        if homogeneous and engines_per_peer >= 2 and len(first_pool) >= 2 * n:
            if pairing == "adjacent":
                primary = {p: first_pool[2 * i] for i, p in enumerate(peers)}
                secondary = {p: first_pool[2 * i + 1] for i, p in enumerate(peers)}
            else:
                primary = {p: first_pool[i] for i, p in enumerate(peers)}
                secondary = {p: first_pool[i + n] for i, p in enumerate(peers)}
            return primary, secondary, "copy_engine_status"
        primary = {}
        used = set()
        for p in peers:
            bit = next((b for b in avail[p] if b not in used), 0)
            if not bit:
                return None
            primary[p] = bit
            used.add(bit)
        source = "copy_engine_status"

    if engines_per_peer >= 2:
        secondary: dict[int, int] = {}
        for p in peers:
            # On CDNA 4 (MI350X/MI355X), each xGMI link owns an adjacent pair
            # of SDMA engines (2k, 2k+1) on the same AID. HSA preferred_masks
            # reports one engine of the pair; preferring its adjacent twin
            # avoids routing secondary copies through a different AID/xGMI link.
            twin = 0
            if pref_ok:
                bit_idx = primary[p].bit_length() - 1
                twin = primary[p] << 1 if (bit_idx & 1) == 0 else primary[p] >> 1
            if twin and twin in avail[p] and twin not in used:
                bit = twin
            else:
                bit = next((b for b in avail[p] if b not in used), 0)
            if not bit:
                break
            secondary[p] = bit
            used.add(bit)
        if len(secondary) == len(peers):
            return primary, secondary, source
    return primary, {}, source


# On ROCm (e.g. MI355X, 256 CUs), AITER FMHA v3 / MHA v4 tiles 256 query rows
# per workgroup. Keep >= 2 query heads per group and >= 1 full wave of 256-row
# tiles with zero added partial waves compared to sequential attention.
_ROCM_TILE_ROWS = 256
_ROCM_MIN_GROUP_HEADS = 2
_ROCM_MIN_GROUP_WAVES = 1
_ROCM_MAX_AUTO_PIPELINE_GROUPS = 3


def _auto_rocm_group_sizes(plan: _PipelinePlan, cus: int) -> tuple[int, ...]:
    """Per-group query head counts that add no partial 256-row waves over the
    sequential call, or ``()`` for none."""
    if plan.world <= 0 or any(h % plan.world != 0 for h in plan.heads):
        return ()
    hq_local = plan.heads[0] // plan.world
    hk_local = plan.heads[1] // plan.world
    hv_local = plan.heads[2] // plan.world
    if hk_local != hv_local or hk_local <= 0 or hq_local % hk_local != 0:
        return ()
    tiles_rocm = plan.batch * -(-plan.rows(0) // _ROCM_TILE_ROWS)
    if tiles_rocm <= 0:
        return ()
    if cus <= 0:
        return ()
    floor_rocm = _ROCM_MIN_GROUP_WAVES * cus
    min_q_heads = max(_ROCM_MIN_GROUP_HEADS, -(-floor_rocm // tiles_rocm))
    seq_waves = -(-(hq_local * tiles_rocm) // cus)

    def _zero_wave_waste(sizes: tuple[int, ...]) -> bool:
        return (
            bool(sizes)
            and min(sizes) >= min_q_heads
            and sum(-(-(h * tiles_rocm) // cus) for h in sizes) <= seq_waves
        )

    ratio = hq_local // hk_local
    min_kv_heads = -(-min_q_heads // ratio)
    max_kv_groups = min(_ROCM_MAX_AUTO_PIPELINE_GROUPS, hk_local // min_kv_heads)
    for n_groups in range(max_kv_groups, 1, -1):
        kv_sizes = _balanced_head_partition(hk_local, n_groups)
        q_sizes = tuple(size * ratio for size in kv_sizes)
        if _zero_wave_waste(q_sizes):
            return q_sizes
    if hk_local < hq_local:
        max_q_groups = min(_ROCM_MAX_AUTO_PIPELINE_GROUPS, hq_local // min_q_heads)
        for n_q_groups in range(max_q_groups, 1, -1):
            q_sizes = _partition_shared_kv_q_groups(hq_local, hk_local, n_q_groups)
            if _zero_wave_waste(q_sizes):
                return q_sizes
    # On 2-rank xGMI (single link), hiding 10+ ms of Ulysses all-to-all across
    # head groups far outweighs 1-2 partial attention waves.
    if plan.world == 2 and hk_local == hq_local and hq_local >= 8:
        min_h = 4 if hq_local >= 16 else 2
        max_g = min(7, hq_local // min_h)
        for n_groups in range(max_g, 1, -1):
            if hq_local % n_groups == 0:
                return (hq_local // n_groups,) * n_groups
        return _balanced_head_partition(hq_local, max_g)
    return ()


class SdmaTransferError(IpcPeerTimeoutError):
    """A local in-flight failure that peers cannot collectively recover from."""

    @classmethod
    def caused(cls, error: BaseException) -> bool:
        return exception_chain_has(error, cls)


class SdmaA2AState:
    def __init__(self):
        self.lib = None
        self.group = None
        self.rank = None
        self.world = 0
        self.peers = []
        self.failed = False
        self.inited = False
        # flags[p * _FLAG_STRIDE]: the last call peer p delivered to this rank
        self.flags = None
        self.flags_export = None
        self.flags_raw_ptr = 0
        self.device_index = -1
        self.values = None
        self._agree_buf = None
        self.local_agent = 0
        self.peer_agent = {}
        self.engine = {}
        self.engine2 = {}
        self.engine_source = ""
        self.status_masks = {}
        self.stripe_min_bytes = 262144
        # where this rank's flag sits in each peer's flags
        self.peer_flag = {}
        self.peer_flag_bases = {}
        # _SLOTS receive slots of `capacity` bytes each; peers' mapped here
        self.recv = None
        self.recv_export = None
        self.recv_raw_ptr = 0
        self.peer_recv = {}
        self.peer_recv_bases = {}
        self.capacity = 0
        self.slot = 0
        self.calls = 0
        # posts with a flag so far: the flag value peers wait for
        self.finals = 0
        self.ready = []
        self.data_done = []
        self.flag_done = []
        self.last_flag_done = {}
        self.last_flag_slot = {}
        self.armed = []
        self.slot_call = []
        self.consumers = []
        self.events = []
        self.wait_addr = []
        self.wait_eq = None
        # bounded GPU/host wait timeout and device fault flag (0 = OK, 1 = timed out)
        self.timeout_ms = 0
        self.wait_timeout_ticks = 0
        self.fault_flag = None
        self._unconfirmed_post = False
        # pipelined attention first-sight parity, plan, and reusable scratch caches
        self.verified = set()
        self.mismatched = set()
        self.plans = {}
        self._send_scratch = None
        self._cus = 0
        self._ring_agreements: dict[object, object] = {}

    def _destroy_signals(self) -> None:
        if self.lib is None:
            return
        for sig in self.ready:
            if sig and self.lib.sd_signal_destroy(sig) != 0:
                logger.warning("SDMA transport: sd_signal_destroy failed for ready")
        for slot_map in self.data_done:
            for sig in slot_map.values():
                if sig and self.lib.sd_signal_destroy(sig) != 0:
                    logger.warning(
                        "SDMA transport: sd_signal_destroy failed for data_done"
                    )
        for slot_map in self.flag_done:
            for sig in slot_map.values():
                if sig and self.lib.sd_signal_destroy(sig) != 0:
                    logger.warning(
                        "SDMA transport: sd_signal_destroy failed for flag_done"
                    )
        self.ready.clear()
        self.data_done.clear()
        self.flag_done.clear()

    def _close_peer_handles(self, bases: dict[int, int]) -> bool:
        ok = True
        if self.lib is not None:
            for base in bases.values():
                if base and self.lib.sd_ipc_close(ctypes.c_void_p(base)) != 0:
                    logger.warning("SDMA transport: sd_ipc_close failed for %#x", base)
                    ok = False
        bases.clear()
        return ok

    def _free_raw(self, ptr: int, what: str) -> bool:
        if not ptr or self.lib is None:
            return True
        if self.lib.sd_free(ctypes.c_void_p(ptr)) != 0:
            logger.warning("SDMA transport: sd_free(%s) failed for %#x", what, ptr)
            return False
        return True

    def reset(self) -> None:
        """Tear down a model-parallel group cleanly with peer-coordinated IPC retirement.

        Exported HIP IPC buffers and HSA signals are freed/destroyed ONLY after
        all ranks confirm local drain, close imported peer mappings, and cross
        a group barrier. If drain or coordination fails, exported allocations
        and signals are retained rather than freed under UB and the transport
        stays permanently retired (``failed=True``).
        """
        if not self.inited:
            was_failed = self.failed
            self._destroy_signals()
            self._close_peer_handles(self.peer_recv_bases)
            self._close_peer_handles(self.peer_flag_bases)
            self.__init__()
            self.failed = was_failed
            return

        drained_ok = not self.failed
        if drained_ok:
            try:
                self._drain()
            except Exception as exc:
                logger.warning("SDMA transport: drain during reset failed: %s", exc)
                drained_ok = False
                self.failed = True

        coordinated = False
        can_sync = self.group is not None and dist.is_initialized()
        if can_sync:
            try:
                all_drained = _all_agree(drained_ok, self.group, self._agree_buf)
                closed_ok = self._close_peer_handles(self.peer_recv_bases)
                closed_ok &= self._close_peer_handles(self.peer_flag_bases)
                dist.barrier(group=self.group)
                coordinated = all_drained and closed_ok
            except Exception as exc:
                logger.warning(
                    "SDMA transport: coordinated reset failed; retaining exports: %s",
                    exc,
                )
                coordinated = False
        else:
            self._close_peer_handles(self.peer_recv_bases)
            self._close_peer_handles(self.peer_flag_bases)

        if coordinated:
            self._destroy_signals()
            if self.recv is not None:
                self._free_raw(self.recv_raw_ptr, "recv")
                self.recv = None
                self.recv_export = None
                self.recv_raw_ptr = 0
            if self.flags is not None and self.flags_export is not None:
                _FLAGS_POOL.append(
                    (
                        self.flags,
                        self.flags_export,
                        self.flags_raw_ptr,
                        self.device_index,
                    )
                )
            self.__init__()
            return

        # Uncoordinated teardown: retain exported allocations & signals so no
        # remote peer or in-flight engine hits UB, and keep transport retired.
        if self.recv is not None:
            _RETIRED_BUFFERS.append(self.recv)
        if self.flags is not None:
            _RETIRED_BUFFERS.append(self.flags)
        if self._send_scratch is not None:
            _RETIRED_BUFFERS.append(self._send_scratch)
        self.__init__()
        self.failed = True

    def check_fault(self) -> None:
        """Raise IpcPeerTimeoutError if this rank's GPU SDMA wait kernel faulted."""
        if self.fault_flag is None:
            return
        code = int(self.fault_flag.item())
        if code != 0:
            self.failed = True
            kind = "async copy error" if code == 2 else "peer wait timed out"
            raise SdmaTransferError(
                f"ROCm SDMA {kind} after {self.timeout_ms / 1000.0:g} s on rank {self.rank}; "
                "restart the server's process group (or disable with SGLANG_DIFFUSION_SDMA_A2A=0)."
            )

    def check_timeout(self) -> None:
        """Fail the request on every rank if any rank's GPU SDMA wait expired.

        Group collective called at the same stage/forward boundaries as
        ``IPC_A2A_MULTI.check_timeout()`` so no rank saves incomplete data or
        diverges onto RCCL alone.
        """
        if not self.inited or self.fault_flag is None:
            return
        codes = torch.empty(
            self.world, dtype=torch.int32, device=self.fault_flag.device
        )
        dist.all_gather_into_tensor(codes, self.fault_flag, group=self.group)
        codes_list = codes.tolist()
        if not any(codes_list):
            return
        self.failed = True
        ranks = dist.get_process_group_ranks(self.group)
        bad = [ranks[i] for i, c in enumerate(codes_list) if c != 0]
        kind = (
            "async copy error"
            if any(c == 2 for c in codes_list)
            else "peer wait timed out"
        )
        raise IpcPeerTimeoutError(
            f"ROCm SDMA {kind} after {self.timeout_ms / 1000.0:g} s on rank(s) {bad}; "
            "restart the server's process group (or disable with SGLANG_DIFFUSION_SDMA_A2A=0)."
        )

    def _wait_signal(self, sig: int, timeout_ms: int | None = None) -> None:
        budget = self.timeout_ms if timeout_ms is None else timeout_ms
        rc = self.lib.sd_wait_timeout(sig, budget)
        if rc == 0:
            return
        self.failed = True
        if rc == -2:
            raise SdmaTransferError(
                "ROCm SDMA HSA asynchronous copy reported a negative completion signal; "
                "restart the server's process group (or disable with SGLANG_DIFFUSION_SDMA_A2A=0)."
            )
        raise SdmaTransferError(
            f"ROCm SDMA host signal wait timed out after {budget / 1000.0:g} s; "
            "restart the server's process group (or disable with SGLANG_DIFFUSION_SDMA_A2A=0)."
        )

    def _wait_ring_slot(self, idx: int) -> None:
        if self.events[idx] is not None:
            self.events[idx].synchronize()
        for p in self.peers:
            self._wait_signal(self.data_done[idx][p])
            self._wait_signal(self.flag_done[idx][p])
        # Do NOT call self.check_fault() (fault_flag.item()) here: reading a
        # default-stream device scalar forces a full hipStreamSynchronize of
        # every queued kernel ahead of slot idx, draining the entire GPU
        # pipeline 4-14x per layer. HSA signal errors are caught by _wait_signal
        # above, and GPU wait timeouts are checked collectively in check_timeout().

    def _drain_on_error(self, tokens, *, keep):
        if not self._wait_local_sends(tokens, keep=keep):
            raise SdmaTransferError("Could not confirm outstanding SDMA copies")

    def _wait_local_sends(
        self,
        tokens: list[tuple[int, int, int]],
        *,
        keep: tuple[object, ...] = (),
    ) -> bool:
        """Wait ONLY on this rank's outgoing SDMA completion signals for ``tokens``.

        Never calls ``current_stream().synchronize()`` (which would block on
        unrelated peer waits already enqueued on the stream). Enforces one
        shared monotonic deadline across all tokens/peers, checks every token
        even after an earlier timeout, and permanently pins ``keep`` buffers
        if any outgoing copy cannot be confirmed complete. Returns ``True`` iff
        every local send completed cleanly.
        """
        if not tokens or not self.inited or self.lib is None:
            if self._unconfirmed_post:
                self._unconfirmed_post = False
                for obj in keep:
                    if obj is not None:
                        _RETIRED_BUFFERS.append(obj)
                return False
            return True
        bounded = self.timeout_ms > 0
        deadline = time.monotonic() + self.timeout_ms / 1000.0 if bounded else 0.0
        seen: set[int] = set()
        all_ok = True
        for _, k, _ in tokens:
            if k in seen:
                continue
            seen.add(k)
            for p in self.peers:
                for sig in (self.data_done[k][p], self.flag_done[k][p]):
                    if bounded:
                        rem = deadline - time.monotonic()
                        budget = max(1, math.ceil(rem * 1000.0)) if rem > 0 else 1
                    else:
                        budget = 0
                    rc = self.lib.sd_wait_timeout(sig, budget)
                    if rc != 0:
                        all_ok = False
                        self.failed = True
                        logger.warning(
                            "SDMA unwind wait failed (rc=%d) for slot %d peer %d",
                            rc,
                            k,
                            p,
                        )
        if not all_ok or self._unconfirmed_post:
            self._unconfirmed_post = False
            for obj in keep:
                if obj is not None:
                    _RETIRED_BUFFERS.append(obj)
            return False
        return True

    def _drain(self) -> None:
        """Wait until no engine copy of this rank is pending."""
        torch.cuda.synchronize()
        for k in range(_RING):
            if self.armed[k]:
                for p in self.peers:
                    self._wait_signal(self.data_done[k][p])
                    self._wait_signal(self.flag_done[k][p])
                self.armed[k] = False
        self.last_flag_done.clear()
        self.last_flag_slot.clear()
        for c in self.consumers:
            c.clear()
        self.check_fault()

    def _export(self, t: torch.Tensor) -> tuple[bytes, int]:
        """IPC handle of the allocation holding `t`, and `t`'s offset in it."""
        handle = ctypes.create_string_buffer(_HANDLE_BYTES)
        ptr = t.data_ptr()
        base = self.lib.sd_alloc_base(ctypes.c_void_p(ptr))
        if not base or self.lib.sd_ipc_get(ctypes.c_void_p(ptr), handle) != 0:
            raise RuntimeError("exporting a buffer over HIP IPC failed")
        return handle.raw, ptr - base

    def _open(self, exported: tuple[bytes, int]) -> tuple[int, int]:
        handle, offset = exported
        base = self.lib.sd_ipc_open(ctypes.create_string_buffer(handle, _HANDLE_BYTES))
        if not base:
            raise RuntimeError("opening a peer buffer over HIP IPC failed")
        return base + offset, base

    def _share(
        self, exported: tuple[bytes, int] | None
    ) -> tuple[dict[int, int], dict[int, int]] | None:
        """Every peer's exported buffer, mapped here, by rank; None when a
        rank failed (``exported`` is None where the export did)."""
        # agree before the handle exchange: a rank that bailed out here alone
        # would leave the others blocked inside that collective
        if not _all_agree(exported is not None, self.group, self._agree_buf):
            return None
        error = None
        handles = [None] * self.world
        dist.all_gather_object(handles, exported, group=self.group)
        opened: dict[int, int] = {}
        bases: dict[int, int] = {}
        try:
            for p in self.peers:
                addr, base = self._open(handles[p])
                opened[p] = addr
                bases[p] = base
        except RuntimeError as e:
            error = e
        if not _all_agree(error is None, self.group, self._agree_buf):
            self._close_peer_handles(bases)
            # Confirm every peer closed imported mappings before any caller frees
            # its local exported allocation.
            dist.barrier(group=self.group)
            return None
        return opened, bases

    def init(self, group) -> None:
        from sglang.kernels.ops.communication.sdma_copy import load_sdma_shim

        self.rank = dist.get_rank(group=group)
        self.world = dist.get_world_size(group=group)
        self.group = group
        self.peers = [p for p in range(self.world) if p != self.rank]
        cur_dev = torch.cuda.current_device()
        self.device_index = cur_dev
        _member_devices(group, cur_dev)
        self._agree_buf = torch.zeros(1, dtype=torch.int32, device="cuda")

        def _rollback_flags(with_barrier: bool) -> None:
            self._destroy_signals()
            closed = self._close_peer_handles(self.peer_flag_bases)
            if with_barrier:
                dist.barrier(group=group)
            if self.flags is not None and self.flags_export is not None:
                if closed:
                    _FLAGS_POOL.append(
                        (
                            self.flags,
                            self.flags_export,
                            self.flags_raw_ptr,
                            self.device_index,
                        )
                    )
                else:
                    _RETIRED_BUFFERS.append(self.flags)
                self.flags = None
                self.flags_export = None
                self.flags_raw_ptr = 0

        error = None
        exported = None
        try:
            self.lib = load_sdma_shim()
            if 2 * len(self.peers) > self.lib.sd_max_waits():
                raise RuntimeError(f"too many Ulysses ranks ({self.world})")
            if self.lib.sd_handle_size() != _HANDLE_BYTES:
                raise RuntimeError("unexpected HIP IPC handle size")
            flag_elems = self.world * _FLAG_STRIDE
            flag_bytes = flag_elems * 8
            pool_idx = next(
                (
                    i
                    for i, e in enumerate(_FLAGS_POOL)
                    if e[3] == cur_dev and e[0].numel() >= flag_elems
                ),
                None,
            )
            if pool_idx is not None:
                self.flags, exported, self.flags_raw_ptr, _ = _FLAGS_POOL.pop(pool_idx)
                self.flags.zero_()
            else:
                flag_ptr = self.lib.sd_malloc(flag_bytes)
                if not flag_ptr:
                    raise RuntimeError("allocating SDMA flags buffer failed")
                try:
                    self.flags = torch.as_tensor(
                        _DevicePointer(flag_ptr, flag_bytes), device="cuda"
                    ).view(torch.int64)
                    self.flags.zero_()
                    exported = self._export(self.flags)
                except BaseException:
                    self.flags = None
                    self._free_raw(int(flag_ptr), "flags")
                    raise
                self.flags_raw_ptr = int(flag_ptr)
            self.flags_export = exported
            self.local_agent = self.lib.sd_agent(ctypes.c_void_p(self.flags.data_ptr()))
            if not self.local_agent:
                raise RuntimeError("no HSA agent for this device")
        except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
            error, exported = e, None
        if not _all_agree(error is None, group, self._agree_buf):
            if self.flags is not None and self.flags_export is not None:
                _FLAGS_POOL.append(
                    (
                        self.flags,
                        self.flags_export,
                        self.flags_raw_ptr,
                        self.device_index,
                    )
                )
                self.flags = None
                self.flags_export = None
                self.flags_raw_ptr = 0
            raise _Unsupported(f"SDMA shim unavailable ({error or 'on a peer'})")
        shared_flags = self._share(exported)
        if shared_flags is None:
            _rollback_flags(with_barrier=False)
            raise _Unsupported("sharing the flags over HIP IPC failed")
        peer_flags, self.peer_flag_bases = shared_flags
        preferred_masks: dict[int, int] = {}
        status_masks: dict[int, int] = {}
        for p, address in peer_flags.items():
            self.peer_flag[p] = address + self.rank * _FLAG_STRIDE * 8
            self.peer_agent[p] = self.lib.sd_agent(ctypes.c_void_p(address))
            preferred_masks[p] = self.lib.sd_preferred(
                self.peer_agent[p], self.local_agent
            )
            status_masks[p] = self.lib.sd_copy_engine_status(
                self.peer_agent[p], self.local_agent
            )
        self.status_masks = status_masks
        engines_per_peer = max(1, int(envs.SGLANG_DIFFUSION_SDMA_ENGINES_PER_PEER))
        pairing = str(envs.SGLANG_DIFFUSION_SDMA_STRIPE_PAIRING).lower()
        assigned = _assign_engines(
            self.peers,
            preferred_masks,
            status_masks,
            engines_per_peer=engines_per_peer,
            pairing=pairing,
        )
        # Every rank must have a dedicated primary engine per peer link.
        if not _all_agree(assigned is not None, group, self._agree_buf):
            _rollback_flags(with_barrier=True)
            raise _Unsupported("no dedicated SDMA engine per peer link")
        assert assigned is not None
        self.engine, self.engine2, self.engine_source = assigned
        # Unconditional collective agreement on secondary engines so ranks
        # without engine2 never skip the collective.
        has_secondary = bool(self.engine2) and len(self.engine2) == len(self.peers)
        if not _all_agree(has_secondary, group, self._agree_buf):
            self.engine2 = {}
        self.stripe_min_bytes = max(
            128, int(envs.SGLANG_DIFFUSION_SDMA_STRIPE_MIN_BYTES)
        )

        # Unified rollback for timeout/control tensors + HSA signals.
        setup_error: Exception | None = None
        signal = self.lib.sd_signal
        try:
            khz = self.lib.sd_wall_clock_khz(cur_dev)
            self.timeout_ms, self.wait_timeout_ticks = _parse_timeout_budget(
                envs.SGLANG_DIFFUSION_SDMA_TIMEOUT_MS, khz
            )
            self.fault_flag = torch.zeros(1, dtype=torch.int32, device="cuda")
            self.values = torch.arange(_VALUES, dtype=torch.int64, device="cuda")
            self.ready = []
            self.data_done = []
            self.flag_done = []
            for _ in range(_RING):
                r_sig = signal()
                if not r_sig:
                    raise RuntimeError("hsa_signal_create failed for ready signal")
                self.ready.append(r_sig)
                d_map: dict[int, int] = {}
                f_map: dict[int, int] = {}
                self.data_done.append(d_map)
                self.flag_done.append(f_map)
                for p in self.peers:
                    d_sig = signal()
                    if not d_sig:
                        raise RuntimeError("hsa_signal_create failed for data_done")
                    d_map[p] = d_sig
                    f_sig = signal()
                    if not f_sig:
                        raise RuntimeError("hsa_signal_create failed for flag_done")
                    f_map[p] = f_sig
        except (RuntimeError, ValueError) as exc:
            setup_error = exc
        if not _all_agree(setup_error is None, group, self._agree_buf):
            _rollback_flags(with_barrier=True)
            if isinstance(setup_error, ValueError):
                raise setup_error
            raise _Unsupported(
                f"creating SDMA HSA signals failed ({setup_error or 'on a peer'})"
            )

        self.last_flag_done = {}
        self.last_flag_slot = {}
        self.armed = [False] * _RING
        self.slot_call = [0] * _RING
        self.consumers = [[] for _ in range(_RING)]
        self.events = [None] * _RING
        n = len(self.peers)
        flags = self.flags.data_ptr()
        # Local data_done (eq=1) first, peer arrival flags (eq=0) second:
        # matches sd_wait_values Phase 1 / Phase 2 ordering.
        self.wait_addr = [
            (ctypes.c_uint64 * (2 * n))(
                *[self.lib.sd_signal_addr(done[p]) for p in self.peers],
                *[flags + p * _FLAG_STRIDE * 8 for p in self.peers],
            )
            for done in self.data_done
        ]
        self.wait_eq = (ctypes.c_int32 * (2 * n))(*([1] * n + [0] * n))
        self.inited = True

    def _ensure_send_scratch(self, send_total_bytes: int, device: torch.device) -> bool:
        """Collectively ensure ``_send_scratch`` has at least ``send_total_bytes``.

        Runs before ``begin()`` so a single-rank OOM never advances ``slot``
        or desynchronizes peers; every rank agrees via preallocated
        ``_agree_buf`` and falls back together on OOM.
        """
        if send_total_bytes <= 0:
            return True
        need_alloc = (
            self._send_scratch is None
            or self._send_scratch.numel() < send_total_bytes
            or self._send_scratch.device != device
        )
        if not need_alloc:
            # Every rank allocates send scratch in lockstep (rolling back on any
            # collective OOM below), so steady-state hits need zero host sync.
            return True
        prev_scratch = self._send_scratch
        ok = True
        try:
            if prev_scratch is not None and self.inited:
                self._drain()
            self._send_scratch = torch.empty(
                send_total_bytes, dtype=torch.uint8, device=device
            )
        except SdmaTransferError:
            raise
        except Exception as exc:
            logger.warning(
                "SDMA transport: allocating %d-byte send scratch failed: %s",
                send_total_bytes,
                exc,
            )
            ok = False
        if self.group is not None and dist.is_initialized():
            if not _all_agree(ok, self.group, self._agree_buf):
                self._send_scratch = prev_scratch
                return False
        return ok

    def _reserve(self, nbytes: int) -> bool:
        """Grow the receive slots to `nbytes`; collective, so every rank must
        reach it at the same call (chunks are the same size on every rank).

        Closes old peer IPC mappings, synchronizes the group, and frees the
        superseded hipMalloc buffer so ascending request shapes (5s -> 10s ->
        20s -> 30s) never leak multi-GB receive buffers or double-spike HBM.
        """
        if self.failed:
            return False
        if nbytes <= self.capacity:
            return True
        drain_ok = True
        try:
            self._drain()
        except SdmaTransferError:
            # Earlier copies are incomplete, so falling back would hide bad data.
            raise
        except Exception as exc:
            logger.warning("SDMA transport: drain before recv growth failed: %s", exc)
            drain_ok = False
            self.failed = True
        if not _all_agree(drain_ok, self.group, self._agree_buf):
            self.failed = True
            return False
        if self.recv is not None:
            closed_ok = self._close_peer_handles(self.peer_recv_bases)
            dist.barrier(group=self.group)
            if closed_ok:
                self._free_raw(self.recv_raw_ptr, "recv")
            else:
                _RETIRED_BUFFERS.append(self.recv)
            self.recv = None
            self.recv_export = None
            self.recv_raw_ptr = 0
            self.peer_recv = {}
            self.capacity = 0
        capacity = -(-nbytes // (1 << 21)) << 21
        taken = self._take(_SLOTS * capacity)
        shared = self._share(taken[1] if taken else None)
        if shared is None:
            if taken is not None and taken[2]:
                # _share() already closed peer handles and crossed a barrier.
                self._free_raw(taken[2], "recv_failed_share")
            logger.warning("SDMA transport: sharing %d bytes failed", _SLOTS * capacity)
            self.failed = True
            return False
        self.recv, self.recv_export, self.recv_raw_ptr = taken
        self.peer_recv, self.peer_recv_bases = shared
        self.capacity = capacity
        return True

    def _take(self, nbytes: int) -> tuple[torch.Tensor, tuple[bytes, int], int] | None:
        """Allocate and export a fresh ``hipMalloc`` receive buffer of ``nbytes``."""
        ptr = self.lib.sd_malloc(nbytes)
        if not ptr:
            return None
        try:
            recv = torch.as_tensor(_DevicePointer(ptr, nbytes), device="cuda")
            exported = self._export(recv)
            return recv, exported, int(ptr)
        except BaseException:
            self._free_raw(int(ptr), "recv_take")
            return None

    def exchange(self, x: torch.Tensor) -> torch.Tensor | None:
        """All-to-all of a contiguous ``[world, chunk]``: row p goes to rank p.

        Returns the rows every rank sent here, a view of the receive slot that
        the third exchange from this one rewrites; None when the caller must
        use RCCL.
        """
        world, chunk = x.shape
        nbytes = chunk * x.element_size()
        slot = self.begin(world * nbytes)
        if slot is None:
            return None
        source = x.data_ptr()
        token: tuple[int, int, int] | None = None
        try:
            token = self.post(
                {
                    p: (source + p * nbytes, nbytes, slot + self.rank * nbytes)
                    for p in self.peers
                }
            )
            recv = self.view(slot, world * nbytes, x.dtype).view(world, chunk)
            recv[self.rank].copy_(x[self.rank])
            self.wait(token)
        except BaseException:
            self._drain_on_error([token] if token is not None else [], keep=(x,))
            raise
        return recv

    def exchange_beside(self, x: torch.Tensor, compute_fn):
        """All-to-all of ``x`` overlapped on SDMA engines while ``compute_fn()``
        runs on the compute units of the current stream.

        Returns ``(recv, compute_out)``, or ``(None, None)`` when SDMA cannot
        serve the exchange.
        """
        world, chunk = x.shape
        nbytes = chunk * x.element_size()
        slot = self.begin(world * nbytes)
        if slot is None:
            return None, None
        source = x.data_ptr()
        token: tuple[int, int, int] | None = None
        try:
            token = self.post(
                {
                    p: (source + p * nbytes, nbytes, slot + self.rank * nbytes)
                    for p in self.peers
                }
            )
            recv = self.view(slot, world * nbytes, x.dtype).view(world, chunk)
            recv[self.rank].copy_(x[self.rank])
            compute_out = compute_fn()
            self.wait(token)
        except BaseException:
            self._drain_on_error([token] if token is not None else [], keep=(x,))
            raise
        return recv, compute_out

    def begin(self, nbytes: int) -> int | None:
        """Start an exchange that delivers up to `nbytes` to each rank: the byte
        offset of its receive slot (the same on every rank), or None when the
        caller must use RCCL. Every rank must call this at the same point."""
        if not self._reserve(nbytes):
            return None
        self.slot = (self.slot + 1) % _SLOTS
        return self.slot * self.capacity

    def view(self, offset: int, nbytes: int, dtype: torch.dtype) -> torch.Tensor:
        """`nbytes` of this rank's receive buffer at `offset`, as a 1-D `dtype`."""
        return self.recv.narrow(0, offset, nbytes).view(dtype)

    def post_multi(
        self,
        sends: dict[int, list[tuple[int, int, int]]],
        *,
        final: bool = True,
        earlier: tuple[tuple[int, int, int], ...] = (),
    ) -> tuple[int, int, int]:
        """Queue one or more engine copy segments per peer
        ``{peer: [(source, nbytes, offset in peer's receive buffer), ...]}``
        in a single ring entry and flag notification."""
        lib = self.lib
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        next_call = self.calls + 1
        k = next_call % _RING
        if self.armed[k]:
            # Wait for this ring slot AND any later consumer post that listed
            # this slot's data_done/flag_done in its dep_signals (via `earlier`
            # or `last_flag_done`). Resetting a signal while a queued SDMA flag
            # copy still waits on it deadlocks when > _RING posts queue ahead
            # of the GPU without a host sync.
            self._wait_ring_slot(k)
            for consumer_call, c_k in self.consumers[k]:
                if c_k != k and self.slot_call[c_k] == consumer_call:
                    self._wait_ring_slot(c_k)
            self.consumers[k].clear()
            for p in self.peers:
                if self.last_flag_slot.get(p) == k:
                    self.last_flag_done.pop(p, None)
                    self.last_flag_slot.pop(p, None)
        number = 0
        if final:
            next_final = self.finals + 1
            index = next_final % _VALUES
            if index == 0:
                # Drain BEFORE arming the new slot so rollover never clears
                # self.armed[k] for the post being submitted right now.
                self._drain()
                self.values.add_(_VALUES)
            number = next_final
            value = ctypes.c_void_p(self.values.data_ptr() + 8 * index)
        self.calls = next_call
        if final:
            self.finals = number
        self.armed[k] = True
        self.slot_call[k] = self.calls
        ready = self.ready[k]
        lib.sd_signal_set(ready, 1)
        if lib.sd_stream_write(stream, ctypes.c_void_p(lib.sd_signal_addr(ready)), 0):
            lib.sd_signal_set(ready, 0)
            self.armed[k] = False
            self.failed = True
            raise SdmaTransferError("queueing SDMA ready signal write failed")
        after_ready = (ctypes.c_uint64 * 1)(ready)
        all_dep_slots: set[int] = set()
        failed = 0
        any_accepted = False
        for p, segs in sends.items():
            agent, engine = self.peer_agent[p], self.engine[p]
            eng2 = self.engine2.get(p, 0)
            data_done = self.data_done[k][p]
            ops: list[tuple[int, int, int, int]] = []
            for source, nbytes, offset in segs:
                if nbytes == 0:
                    continue
                if eng2 and nbytes >= self.stripe_min_bytes:
                    mid = (nbytes // 2) & ~63
                    if 0 < mid < nbytes:
                        ops.append((source, mid, offset, engine))
                        ops.append((source + mid, nbytes - mid, offset + mid, eng2))
                        continue
                ops.append((source, nbytes, offset, engine))
            lib.sd_signal_set(data_done, len(ops))
            rejected = 0
            for source, nbytes, offset, copy_eng in ops:
                rc = lib.sd_copy(
                    ctypes.c_void_p(self.peer_recv[p] + offset),
                    agent,
                    ctypes.c_void_p(source),
                    self.local_agent,
                    nbytes,
                    data_done,
                    copy_eng,
                    1,
                    after_ready,
                )
                if rc:
                    failed |= rc
                    rejected += 1
                else:
                    any_accepted = True
            if rejected:
                lib.sd_signal_add(data_done, -rejected)
            flag_done = self.flag_done[k][p]
            if not final:
                lib.sd_signal_set(flag_done, 0)
                continue
            lib.sd_signal_set(flag_done, 1)
            after = [data_done, ready]
            # an earlier flag is written after that post's copies
            for token in earlier:
                dep_k = token[1]
                dep = (self.flag_done if token[2] else self.data_done)[dep_k][p]
                if dep != flag_done and dep not in after:
                    after.append(dep)
                    if dep_k != k:
                        all_dep_slots.add(dep_k)
            # strict monotonic flag ordering across consecutive final posts
            # (critical for multi-group pipelines and 2-engine striping)
            prev_flag = self.last_flag_done.get(p, 0)
            prev_slot = self.last_flag_slot.get(p, -1)
            if prev_flag and prev_flag != flag_done and prev_flag not in after:
                after.append(prev_flag)
                if prev_slot >= 0 and prev_slot != k:
                    all_dep_slots.add(prev_slot)
            rc = lib.sd_copy(
                ctypes.c_void_p(self.peer_flag[p]),
                agent,
                value,
                self.local_agent,
                8,
                flag_done,
                engine,
                len(after),
                (ctypes.c_uint64 * len(after))(*after),
            )
            if rc:
                failed |= rc
                lib.sd_signal_add(flag_done, -1)
            else:
                any_accepted = True
                self.last_flag_done[p] = flag_done
                self.last_flag_slot[p] = k
        for dep_k in all_dep_slots:
            self.consumers[dep_k].append((self.calls, k))
        if failed:
            self.failed = True
            if any_accepted:
                if not self._wait_local_sends([(self.calls, k, number)]):
                    self._unconfirmed_post = True
            self.armed[k] = False
            raise SdmaTransferError("queueing SDMA copies failed")
        return self.calls, k, number

    def post(
        self,
        sends: dict[int, tuple[int, int, int]],
        *,
        final: bool = True,
        earlier: tuple[tuple[int, int, int], ...] = (),
    ) -> tuple[int, int, int]:
        """Queue engine copies ``{peer: (source, nbytes, offset in the peer's
        receive buffer)}`` that start once the current stream gets here.

        ``final=False`` writes no flag. A post with a flag passes the tokens
        of the exchange's posts before it as ``earlier``: its flag follows
        their copies and their flags. Every token must be waited on.
        """
        return self.post_multi(
            {p: [seg] for p, seg in sends.items()},
            final=final,
            earlier=earlier,
        )

    def wait(self, token: tuple[int, int, int]) -> None:
        """Block the current stream until this post's own copies ended (their
        sources are reusable after it) and, for a post with a flag, until
        every peer's post of that number arrived."""
        _, k, number = token
        n = len(self.peers)
        stream = torch.cuda.current_stream()
        # Local data_done == 0 first (eq=1), peer arrival flags >= number second (eq=0).
        values = (ctypes.c_int64 * (2 * n))(*([0] * n + [number] * n))
        fault_addr = self.fault_flag.data_ptr() if self.fault_flag is not None else 0
        if self.lib.sd_stream_wait(
            ctypes.c_void_p(stream.cuda_stream),
            2 * n,
            self.wait_addr[k],
            values,
            self.wait_eq,
            fault_addr,
            self.wait_timeout_ticks,
        ):
            self.failed = True
            raise SdmaTransferError("queueing the SDMA wait failed")
        event = torch.cuda.Event()
        event.record(stream)
        self.events[k] = event

    def _device_cus(self) -> int:
        if self._cus <= 0:
            self._cus = torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).multi_processor_count
        return self._cus

    def _auto_sdma_group_sizes(self, plan: _PipelinePlan) -> tuple[int, ...]:
        """Auto head-group partition for AMD SDMA pipelines.

        For GQA (``hq_local > hk_local``), prefer uniform power-of-two Q:KV
        group ratios (``G=4`` before ``G=2``) with zero added 256-row wave
        overhead over sequential attention so gfx950 MHA v4 stays engaged and
        long sequences (e.g. 10s ``S=227,280``) shrink exposed first/last SDMA
        transfers to 2 heads/group while short sequences (e.g. 2s ``S=46,936``)
        keep ``G=2`` (4 heads/group) with zero wave waste.

        If no uniform power-of-two partition has zero added wave overhead (e.g.
        8xMI350X at ``S=150,376`` where ``tiles=588``, ``seq_waves=19``, and
        both ``G=4`` and ``G=2`` take ``20`` waves), pick the min-wave valid
        uniform power-of-two split (breaking ties in favor of ``G=4`` before
        ``G=2``) rather than falling through to ``_auto_rocm_group_sizes``,
        which can emit non-power-of-two ratios such as ``(2, 3, 3)`` that force
        AITER MHA v4 back to BF16 on 75% of heads and disable uniform
        ``can_kv_q0_split``.
        """
        if plan.world > 0 and all(h % plan.world == 0 for h in plan.heads):
            hq_local = plan.heads[0] // plan.world
            hk_local = plan.heads[1] // plan.world
            hv_local = plan.heads[2] // plan.world
            if (
                hk_local == hv_local
                and hk_local > 0
                and hq_local > hk_local
                and hq_local % hk_local == 0
            ):
                tiles = plan.batch * -(-plan.rows(0) // 256)
                cus = self._device_cus()
                if tiles > 0 and cus > 0:
                    seq_waves = -(-(hq_local * tiles) // cus)
                    valid_candidates: list[tuple[int, int, tuple[int, ...]]] = []
                    for order_idx, n_groups in enumerate((4, 2)):
                        if hq_local % n_groups != 0:
                            continue
                        gh = hq_local // n_groups
                        if gh < 2 or gh * tiles < cus:
                            continue
                        if n_groups <= hk_local:
                            if hk_local % n_groups != 0:
                                continue
                            kvc = hk_local // n_groups
                        else:
                            if n_groups % hk_local != 0:
                                continue
                            kvc = 1
                        if gh % kvc != 0:
                            continue
                        ratio = gh // kvc
                        if ratio > 16 or (ratio & (ratio - 1)) != 0:
                            continue
                        total_waves = n_groups * -(-(gh * tiles) // cus)
                        sizes = (gh,) * n_groups
                        if total_waves <= seq_waves:
                            return sizes
                        valid_candidates.append((total_waves, order_idx, sizes))
                    if valid_candidates:
                        valid_candidates.sort(key=lambda item: (item[0], item[1]))
                        return valid_candidates[0][2]
        # Optimal gfx950 MHA group partitions aligned with adaptive MHA v4
        # tail-splitting (H=7 c16 = 4.41 ms) and 256-row preshuffled GEMM tiles.
        if (
            plan.world > 0
            and plan.batch == 1
            and plan.head_dim == 128
            and plan.heads[0] == plan.heads[1] == plan.heads[2]
            and plan.heads[0] % plan.world == 0
            and self._device_cus() == 256
        ):
            hl = plan.heads[0] // plan.world
            rows = plan.rows(0)
            if plan.world == 8 and hl == 7 and rows >= 8192:
                return (4, 3)
            if plan.world == 4 and hl == 14 and rows >= 16384:
                return (7, 7)
            if plan.world == 2 and hl == 28 and rows >= 16384:
                return (7, 7, 7, 7)
            if plan.world == 4 and hl == 10 and rows >= 32768:
                return (2, 6, 2)
            if plan.world == 2 and hl == 20 and rows >= 32768:
                return (2, 13, 3, 2)
        return _auto_rocm_group_sizes(plan, self._device_cus())

    def _plan_from_dims(
        self,
        batch: int,
        s_local: int,
        heads: tuple[int, int, int],
        head_dim: int,
        groups: int,
    ) -> _PipelinePlan | None:
        world = self.world
        if world < 2 or s_local <= 0 or head_dim <= 0 or heads[1] != heads[2]:
            return None
        plan = _PipelinePlan(
            batch=batch,
            s_local=s_local,
            heads=heads,
            head_dim=head_dim,
            replicated=(0, 0, 0),
            replicated_first=True,
            world=world,
            groups=groups,
        )
        group_sizes = (
            self._auto_sdma_group_sizes(plan)
            if groups < 0
            else _explicit_pipeline_group_sizes(plan, groups, allow_shared_kv=True)
        )
        if not group_sizes:
            return None
        return dataclasses.replace(
            plan, groups=len(group_sizes), group_sizes=group_sizes
        )

    def _plan(
        self, q, k, v, replicated, replicated_first, groups, filled
    ) -> _PipelinePlan | None:
        world = self.world
        batch, s_local, _, head_dim = q.shape
        parts = (q, k, v)
        rows = tuple(0 if t is None else t.shape[1] for t in replicated)
        if (
            world < 2
            or k.shape != v.shape
            or any(
                t.shape[:2] != (batch, s_local) or t.shape[3] != head_dim for t in parts
            )
            or rows[1] != rows[2]
            or any(
                t is not None and t.shape != (batch, n, parts[i].shape[2], head_dim)
                for i, (t, n) in enumerate(zip(replicated, rows))
            )
            or (filled and (batch != 1 or any(rows) or q.shape != k.shape))
        ):
            return None
        plan = _PipelinePlan(
            batch=batch,
            s_local=s_local,
            heads=tuple(t.shape[2] for t in parts),
            head_dim=head_dim,
            replicated=rows,
            replicated_first=replicated_first,
            world=world,
            groups=groups,
        )
        group_sizes = (
            self._auto_sdma_group_sizes(plan)
            if groups < 0
            else _explicit_pipeline_group_sizes(plan, groups, allow_shared_kv=True)
        )
        if not group_sizes:
            return None
        return dataclasses.replace(
            plan, groups=len(group_sizes), group_sizes=group_sizes
        )

    def _first_sight(self, check, merged: torch.Tensor, reference: torch.Tensor):
        """Keep the SDMA pipeline for ``check`` only if it matches ``reference``
        byte for byte on every rank; a group collective."""
        same = torch.tensor(
            [int(torch.equal(merged, reference))], dtype=torch.int32, device="cuda"
        )
        dist.all_reduce(same, op=dist.ReduceOp.MIN, group=self.group)
        plan = check[0][1]
        if same.item():
            self.verified.add(check)
            logger.info(
                "SDMA Ulysses pipeline over %d head groups %s (kv_shared=%s) "
                "matches the sequential exchange",
                plan.groups,
                plan.part_group_sizes(0),
                plan.kv_shared,
            )
            return merged
        diff = (merged.float() - reference.float()).abs()
        max_diff = float(diff.max().item()) if diff.numel() else 0.0
        mean_diff = float(diff.mean().item()) if diff.numel() else 0.0
        self.mismatched.add(check)
        logger.info(
            "SDMA Ulysses pipeline over %d head groups %s differs from the "
            "sequential exchange for %s under %s (max_diff=%.4e mean_diff=%.4e); "
            "keeping the sequential exchange",
            plan.groups,
            plan.part_group_sizes(0),
            plan,
            check[1],
            max_diff,
            mean_diff,
        )
        return reference

    def _begin_attention(self, layout: _AttentionLayout, device, *, needs_send: bool):
        # Reserve before begin() so an OOM never advances one rank's slot.
        if not self._ensure_send_scratch(
            layout.send_bytes if needs_send else 0, device
        ):
            return None
        return self.begin(layout.recv_bytes)

    def _send_allocator(self, dtype: torch.dtype, element_size: int):
        cursor = 0

        def allocate(shape: tuple[int, ...]) -> torch.Tensor:
            nonlocal cursor
            nbytes = math.prod(shape) * element_size
            offset = cursor
            cursor += _align64(nbytes)
            return self._send_scratch.narrow(0, offset, nbytes).view(dtype).view(shape)

        return allocate

    def pipelined_attention(
        self,
        q,
        k,
        v,
        attend,
        groups: int,
        fill=None,
        sequential=None,
        signature=None,
        replicated=(None, None, None),
        replicated_first: bool = True,
        attend_into=None,
        fill_all=None,
        merged_in_pool: bool = False,
        produce=None,
        stack_groups: bool = False,
        beside_first=None,
    ) -> torch.Tensor | None:
        """Universal head-group pipelined Ulysses attention over AMD SDMA engines.

        Supports 3D and 4D inputs, non-uniform head groups (e.g. ``(2, 3, 2)``
        for 56 heads at world 8 on MI355X), GQA including shared-KV partitions
        (e.g. 64 Q / 8 KV at world 8 -> 8 Q / 1 KV per rank where K/V exchange
        once with group 0 while Q and O pipeline across Q groups), replicated
        prefix/suffix/KV-prefix rows, ``fill``, ``fill_all``, ``produce``, and
        first-sight byte-exact verification against ``sequential()``.
        """
        del attend_into, merged_in_pool, stack_groups
        world, r, peers = self.world, self.rank, self.peers
        filled = fill is not None or fill_all is not None
        if produce is not None and (filled or any(t is not None for t in replicated)):
            return None
        squeeze = q.dim() == 3
        if squeeze:
            q, k, v = q[None], k[None], v[None]
        replicated = tuple(
            None if t is None else (t[None] if squeeze and t.dim() == 3 else t)
            for t in replicated
        )
        batch, s_local, _, head_dim = q.shape
        shapes = (
            q.shape,
            k.shape,
            v.shape,
            tuple(None if t is None else t.shape for t in replicated),
            replicated_first,
            groups,
            filled,
        )
        if shapes not in self.plans:
            self.plans[shapes] = self._plan(
                q, k, v, replicated, replicated_first, groups, filled
            )
        plan = self.plans[shapes]
        if plan is None or (produce is not None and (batch != 1 or plan.kv_shared)):
            return None
        groups = plan.groups

        copied = [v] if filled else [q, k, v]
        copied += [t for t in replicated if t is not None]
        if not all(t.stride(-1) == 1 and t.stride(-2) == head_dim for t in copied):
            return None

        key = ("sdma_pipeline", plan, q.dtype)
        check = None if sequential is None else (key, signature)
        if check in self.mismatched:
            return None
        if check in self.verified:
            check = None
        reference = None
        _aiter_mod = None
        _prev_suspend_ts = False
        if check is not None:
            try:
                from sglang.multimodal_gen.runtime.layers.attention.backends import (
                    aiter as _aiter_mod,
                )
                _prev_suspend_ts = getattr(_aiter_mod, "_SUSPEND_TAIL_SPLIT", False)
                _aiter_mod._SUSPEND_TAIL_SPLIT = True
            except Exception:
                _aiter_mod = None
            reference = sequential()

        esz = q.element_size()
        kv_spans = plan.kv_exchange_groups()
        kv_by_first_g: dict[int, list[tuple[int, int, int]]] = {}
        for idx, (kv0, kvc, first_g) in enumerate(kv_spans):
            kv_by_first_g.setdefault(first_g, []).append((idx, kv0, kvc))

        layout = _AttentionLayout(plan, esz, kv_spans)
        slot = self._begin_attention(layout, q.device, needs_send=produce is None)
        if slot is None:
            if _aiter_mod is not None:
                _aiter_mod._SUSPEND_TAIL_SPLIT = _prev_suspend_ts
            return None
        q_off, k_off, v_off = layout.q_off, layout.k_off, layout.v_off
        out_off, out_peer_bytes = layout.out_off, layout.out_peer_bytes
        alloc_send = self._send_allocator(q.dtype, esz)

        def pack_part(x: torch.Tensor, part: int, h0: int, gh: int) -> torch.Tensor:
            local_h = plan.local_heads(part)
            width = gh * head_dim
            src_view = x.as_strided(
                (world, batch, s_local, width),
                (local_h * head_dim, x.stride(0), x.stride(1), 1),
                x.storage_offset() + h0 * head_dim,
            )
            dst = alloc_send((world, batch, s_local, width))
            copy_head_groups(src_view, dst)
            return dst

        def seg_for_peer(
            buf: torch.Tensor, peer: int, dst_base: int, part: int, gh: int
        ) -> tuple[int, int, int]:
            pb = batch * s_local * gh * head_dim * esz
            src_ptr = buf.data_ptr() + peer * pb
            if batch == 1:
                dst = slot + dst_base + plan.shard_row(part, r) * gh * head_dim * esz
            else:
                dst = slot + dst_base + r * pb
            return src_ptr, pb, dst

        def slot_b1(dst_base: int, part: int, gh: int) -> torch.Tensor:
            return self.view(
                slot + dst_base, plan.rows(part) * gh * head_dim * esz, q.dtype
            ).view(1, plan.rows(part), gh, head_dim)

        def recv_blocks_bn(dst_base: int, gh: int) -> torch.Tensor:
            return self.view(
                slot + dst_base, world * batch * s_local * gh * head_dim * esz, q.dtype
            ).view(world, batch, s_local, gh, head_dim)

        def place_own_and_rep(
            buf: torch.Tensor, dst_base: int, part: int, h0: int, gh: int
        ) -> None:
            if batch == 1:
                sv = slot_b1(dst_base, part, gh)
                sr = plan.shard_row(part, r)
                sv[0, sr : sr + s_local].copy_(buf[r].view(s_local, gh, head_dim))
                n_rep = plan.replicated[part]
                if n_rep:
                    rr = plan.replicated_row(part)
                    my_h0 = r * plan.local_heads(part) + h0
                    sv[:, rr : rr + n_rep].copy_(
                        replicated[part][:, :, my_h0 : my_h0 + gh]
                    )
            else:
                recv_blocks_bn(dst_base, gh)[r].copy_(
                    buf[r].view(batch, s_local, gh, head_dim)
                )

        # Keep sender staging buffers alive until their SDMA reads complete,
        # even when an intermediate callback or attention kernel raises.
        in_keep: list[torch.Tensor] = []
        arrivals: list[tuple[int, int, int]] = []
        returns: list[tuple[int, int, int]] = []
        out_keep: list[torch.Tensor] = []
        local_by_group: dict[int, list[tuple[torch.Tensor, int, int, int, int]]] = {}

        try:
            if produce is not None:
                produced: dict[tuple[int, int], list[torch.Tensor]] = {}
                for part in (2, 1, 0):
                    for g in range(groups):
                        gh = plan.group_heads(part, g)
                        blocks = produce(part, g)
                        if len(blocks) != world or any(
                            b.shape != (s_local, gh, head_dim)
                            or b.dtype != q.dtype
                            or b.stride(-1) != 1
                            or b.stride(-2) != head_dim
                            for b in blocks
                        ):
                            raise ValueError(
                                f"produce({part}, {g}) must give {world} blocks of "
                                f"{(s_local, gh, head_dim)} {q.dtype} with dense heads"
                            )
                        blocks = [b.contiguous() for b in blocks]
                        produced[(part, g)] = blocks
                        in_keep.extend(blocks)
                        dst_base = (q_off[g], k_off[g], v_off[g])[part]
                        sv = slot_b1(dst_base, part, gh)
                        sr = plan.shard_row(part, r)
                        sv[0, sr : sr + s_local].copy_(blocks[r])
                        if part == 0:
                            pb = s_local * gh * head_dim * esz
                            sends = {}
                            for p in peers:
                                segs = []
                                for prt, base_off in (
                                    (0, q_off[g]),
                                    (1, k_off[g]),
                                    (2, v_off[g]),
                                ):
                                    blk = produced[(prt, g)][p]
                                    segs.append(
                                        (
                                            blk.data_ptr(),
                                            pb,
                                            slot
                                            + base_off
                                            + plan.shard_row(prt, r)
                                            * gh
                                            * head_dim
                                            * esz,
                                        )
                                    )
                                sends[p] = segs
                            arrivals.append(self.post_multi(sends))
                            if g == 0 and beside_first is not None:
                                beside_first()
            elif fill_all is not None:
                hl = plan.local_heads(0)
                q_sends: list[torch.Tensor] = []
                k_sends: list[torch.Tensor] = []
                blocks = []
                for g in range(groups):
                    gh = plan.group_heads(0, g)
                    h0 = plan.group_head_offset(0, g)
                    qs = alloc_send((world, s_local, gh, head_dim))
                    ks = alloc_send((world, s_local, gh, head_dim))
                    q_sends.append(qs)
                    k_sends.append(ks)
                    in_keep.extend((qs, ks))
                    for p in peers:
                        blocks.append((p * hl + h0, gh, qs[p], ks[p]))
                    sr0 = plan.shard_row(0, r)
                    sr1 = plan.shard_row(1, r)
                    own_q = slot_b1(q_off[g], 0, gh)[0, sr0 : sr0 + s_local]
                    own_k = slot_b1(k_off[g], 1, gh)[0, sr1 : sr1 + s_local]
                    blocks.append((r * hl + h0, gh, own_q, own_k))
                fill_all(blocks, 0)
                fill_all(blocks, 1)
                for g in range(groups):
                    gh = plan.group_heads(0, g)
                    h0 = plan.group_head_offset(0, g)
                    vs = pack_part(v, 2, h0, gh)
                    in_keep.append(vs)
                    sends = {
                        p: [
                            seg_for_peer(q_sends[g], p, q_off[g], 0, gh),
                            seg_for_peer(k_sends[g], p, k_off[g], 1, gh),
                            seg_for_peer(vs, p, v_off[g], 2, gh),
                        ]
                        for p in peers
                    }
                    arrivals.append(self.post_multi(sends))
                    if g == 0 and beside_first is not None:
                        beside_first()
                    local_by_group.setdefault(g, []).append((vs, v_off[g], 2, h0, gh))
            elif fill is not None:
                hl = plan.local_heads(0)
                for g in range(groups):
                    gh = plan.group_heads(0, g)
                    h0 = plan.group_head_offset(0, g)
                    qs = alloc_send((world, s_local, gh, head_dim))
                    ks = alloc_send((world, s_local, gh, head_dim))
                    in_keep.extend((qs, ks))
                    for p in peers:
                        fill(p * hl + h0, gh, qs[p], ks[p])
                    vs = pack_part(v, 2, h0, gh)
                    in_keep.append(vs)
                    sends = {
                        p: [
                            seg_for_peer(qs, p, q_off[g], 0, gh),
                            seg_for_peer(ks, p, k_off[g], 1, gh),
                            seg_for_peer(vs, p, v_off[g], 2, gh),
                        ]
                        for p in peers
                    }
                    arrivals.append(self.post_multi(sends))
                    if g == 0 and beside_first is not None:
                        beside_first()
                    sr0 = plan.shard_row(0, r)
                    sr1 = plan.shard_row(1, r)
                    own_q = slot_b1(q_off[g], 0, gh)[0, sr0 : sr0 + s_local]
                    own_k = slot_b1(k_off[g], 1, gh)[0, sr1 : sr1 + s_local]
                    fill(r * hl + h0, gh, own_q, own_k)
                    local_by_group.setdefault(g, []).append((vs, v_off[g], 2, h0, gh))
            else:
                # Pack & post group 0 first so group 0's SDMA transfer hides the
                # packing of groups 1..G-1 and this rank's local slot copies.
                use_zc_in = (
                    batch == 1
                    and not plan.kv_shared
                    and not any(plan.replicated)
                    and plan.heads[0] == plan.heads[1] == plan.heads[2]
                )
                hl_in = plan.local_heads(0)
                sr_in = plan.shard_row(0, r)
                for g in range(groups):
                    gh = plan.group_heads(0, g)
                    h0 = plan.group_head_offset(0, g)
                    if use_zc_in:
                        width = gh * head_dim
                        qs = alloc_send((world, 1, s_local, width))
                        ks = alloc_send((world, 1, s_local, width))
                        vs = alloc_send((world, 1, s_local, width))
                        in_keep.extend((qs, ks, vs))
                        own_q = slot_b1(q_off[g], 0, gh)[0, sr_in : sr_in + s_local]
                        own_k = slot_b1(k_off[g], 1, gh)[0, sr_in : sr_in + s_local]
                        own_v = slot_b1(v_off[g], 2, gh)[0, sr_in : sr_in + s_local]
                        _pack_sdma_qkv_in(
                            q,
                            k,
                            v,
                            qs,
                            ks,
                            vs,
                            own_q,
                            own_k,
                            own_v,
                            world=world,
                            rank=r,
                            h0=h0,
                            hl=hl_in,
                            gh=gh,
                            head_dim=head_dim,
                        )
                        sends = {
                            p: [
                                seg_for_peer(qs, p, q_off[g], 0, gh),
                                seg_for_peer(ks, p, k_off[g], 1, gh),
                                seg_for_peer(vs, p, v_off[g], 2, gh),
                            ]
                            for p in peers
                        }
                        arrivals.append(self.post_multi(sends))
                        if g == 0 and beside_first is not None:
                            beside_first()
                        continue
                    qs = pack_part(q, 0, h0, gh)
                    in_keep.append(qs)
                    sends = {p: [seg_for_peer(qs, p, q_off[g], 0, gh)] for p in peers}
                    local_by_group.setdefault(g, []).append((qs, q_off[g], 0, h0, gh))
                    for kv_idx, kv0, kvc in kv_by_first_g.get(g, ()):
                        ks = pack_part(k, 1, kv0, kvc)
                        vs = pack_part(v, 2, kv0, kvc)
                        in_keep.extend((ks, vs))
                        for p in peers:
                            sends[p].append(seg_for_peer(ks, p, k_off[kv_idx], 1, kvc))
                            sends[p].append(seg_for_peer(vs, p, v_off[kv_idx], 2, kvc))
                        local_by_group[g].append((ks, k_off[kv_idx], 1, kv0, kvc))
                        local_by_group[g].append((vs, v_off[kv_idx], 2, kv0, kvc))
                    arrivals.append(self.post_multi(sends))
                    if g == 0 and beside_first is not None:
                        beside_first()

            def unpack_bn(dst_base: int, part: int, h0: int, gh: int) -> torch.Tensor:
                blocks = recv_blocks_bn(dst_base, gh)
                full_t = torch.empty(
                    (batch, plan.rows(part), gh, head_dim),
                    dtype=q.dtype,
                    device=q.device,
                )
                s0 = plan.shard_row(part, 0)
                full_t[:, s0 : s0 + world * s_local].view(
                    batch, world, s_local, gh, head_dim
                ).copy_(blocks.transpose(0, 1))
                n_rep = plan.replicated[part]
                if n_rep:
                    rr = plan.replicated_row(part)
                    my_h0 = r * plan.local_heads(part) + h0
                    full_t[:, rr : rr + n_rep].copy_(
                        replicated[part][:, :, my_h0 : my_h0 + gh]
                    )
                return full_t

            kv_unpacked: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            merged = torch.empty(
                (batch, plan.out_rows, plan.heads[0], head_dim),
                dtype=q.dtype,
                device=q.device,
            )

            dual_stream = (
                groups >= 2
                and os.environ.get("SGLANG_DIFFUSION_SDMA_DUAL_STREAM", "0") == "1"
            )
            main_stream = torch.cuda.current_stream()
            group_done_events: list[torch.cuda.Event] = []
            if dual_stream:
                if not hasattr(self, "_attn_streams") or self._attn_streams is None:
                    self._attn_streams = (
                        torch.cuda.Stream(device=q.device),
                        torch.cuda.Stream(device=q.device),
                    )
                prep_ev = torch.cuda.Event()
                prep_ev.record(main_stream)
                for _s in self._attn_streams:
                    _s.wait_event(prep_ev)

            use_zc_out = batch == 1 and plan.replicated[0] == 0 and not dual_stream
            local_h0 = plan.local_heads(0)
            own_outs: list[torch.Tensor] = []
            for g in range(groups):
                _stream_ctx = (
                    torch.cuda.stream(self._attn_streams[g & 1])
                    if dual_stream
                    else contextlib.nullcontext()
                )
                with _stream_ctx:
                    # Place only group g's own local shard right before waiting on group
                    # g so group 0 launches attention as soon as its SDMA completes.
                    for buf, dst_base, part, h0_loc, gh_loc in local_by_group.get(g, ()):
                        place_own_and_rep(buf, dst_base, part, h0_loc, gh_loc)
                    self.wait(arrivals[g])
                    gh = plan.group_heads(0, g)
                    h0 = plan.group_head_offset(0, g)
                    kv_idx = plan.group_kv_slot(g)
                    kv0, kvc, _ = kv_spans[kv_idx]
                    if batch == 1:
                        q_g = slot_b1(q_off[g], 0, gh)
                        k_g = slot_b1(k_off[kv_idx], 1, kvc)
                        v_g = slot_b1(v_off[kv_idx], 2, kvc)
                    else:
                        q_g = unpack_bn(q_off[g], 0, h0, gh)
                        if kv_idx not in kv_unpacked:
                            kv_unpacked[kv_idx] = (
                                unpack_bn(k_off[kv_idx], 1, kv0, kvc),
                                unpack_bn(v_off[kv_idx], 2, kv0, kvc),
                            )
                        k_g, v_g = kv_unpacked[kv_idx]

                    if squeeze:
                        group_out = attend(q_g[0], k_g[0], v_g[0]).contiguous()[None]
                    else:
                        group_out = attend(q_g, k_g, v_g).contiguous()
                    out_keep.append(group_out)

                    out_recv = self.view(
                        slot + out_off[g], world * out_peer_bytes[g], q.dtype
                    ).view(world, batch, plan.out_rows, gh, head_dim)
                    n_rep = plan.replicated[0]
                    if batch == 1:
                        row_bytes = gh * head_dim * esz
                        out_ptr = group_out.data_ptr()
                        out_sends: dict[int, list[tuple[int, int, int]]] = {}
                        for p in peers:
                            peer_dst_base = slot + out_off[g] + r * out_peer_bytes[g]
                            segs = [
                                (
                                    out_ptr + plan.shard_row(0, p) * row_bytes,
                                    s_local * row_bytes,
                                    peer_dst_base + plan.out_shard_row * row_bytes,
                                )
                            ]
                            if n_rep:
                                segs.append(
                                    (
                                        out_ptr + plan.replicated_row(0) * row_bytes,
                                        n_rep * row_bytes,
                                        peer_dst_base + plan.out_replicated_row * row_bytes,
                                    )
                                )
                            out_sends[p] = segs
                        returns.append(self.post_multi(out_sends))
                        sr = plan.shard_row(0, r)
                        if use_zc_out:
                            own_outs.append(group_out[0, sr : sr + s_local])
                            if g >= 1:
                                pg = g - 1
                                self.wait(returns[pg])
                                pgh = plan.group_heads(0, pg)
                                ph0 = plan.group_head_offset(0, pg)
                                prev_recv = self.view(
                                    slot + out_off[pg],
                                    world * out_peer_bytes[pg],
                                    q.dtype,
                                ).view(world, s_local, pgh, head_dim)
                                _merge_sdma_out_into(
                                    prev_recv,
                                    own_outs[pg],
                                    merged[0],
                                    world=world,
                                    rank=r,
                                    dst_h0=ph0,
                                    dst_hl=local_h0,
                                    head_dim=head_dim,
                                )
                        else:
                            out_recv[
                                r, 0, plan.out_shard_row : plan.out_shard_row + s_local
                            ].copy_(group_out[0, sr : sr + s_local])
                            if n_rep:
                                rr = plan.replicated_row(0)
                                out_recv[
                                    r,
                                    0,
                                    plan.out_replicated_row : plan.out_replicated_row + n_rep,
                                ].copy_(group_out[0, rr : rr + n_rep])
                    else:
                        out_send = torch.empty(
                            (world, batch, plan.out_rows, gh, head_dim),
                            dtype=q.dtype,
                            device=q.device,
                        )
                        s0 = plan.shard_row(0, 0)
                        out_send[
                            :, :, plan.out_shard_row : plan.out_shard_row + s_local
                        ].copy_(
                            group_out[:, s0 : s0 + world * s_local]
                            .view(batch, world, s_local, gh, head_dim)
                            .transpose(0, 1)
                        )
                        if n_rep:
                            rr = plan.replicated_row(0)
                            out_send[
                                :,
                                :,
                                plan.out_replicated_row : plan.out_replicated_row + n_rep,
                            ].copy_(group_out[:, rr : rr + n_rep].unsqueeze(0))
                        out_keep.append(out_send)
                        pb = out_peer_bytes[g]
                        out_sends = {
                            p: [
                                (
                                    out_send.data_ptr() + p * pb,
                                    pb,
                                    slot + out_off[g] + r * pb,
                                )
                            ]
                            for p in peers
                        }
                        returns.append(self.post_multi(out_sends))
                        out_recv[r].copy_(out_send[r])
                    if dual_stream:
                        _ev = torch.cuda.Event()
                        _ev.record(self._attn_streams[g & 1])
                        group_done_events.append(_ev)

            if use_zc_out:
                lg = groups - 1
                self.wait(returns[lg])
                lgh = plan.group_heads(0, lg)
                lh0 = plan.group_head_offset(0, lg)
                last_recv = self.view(
                    slot + out_off[lg], world * out_peer_bytes[lg], q.dtype
                ).view(world, s_local, lgh, head_dim)
                _merge_sdma_out_into(
                    last_recv,
                    own_outs[lg],
                    merged[0],
                    world=world,
                    rank=r,
                    dst_h0=lh0,
                    dst_hl=local_h0,
                    head_dim=head_dim,
                )
            else:
                for g in range(groups):
                    if dual_stream:
                        main_stream.wait_event(group_done_events[g])
                    self.wait(returns[g])
                    gh = plan.group_heads(0, g)
                    h0 = plan.group_head_offset(0, g)
                    width = gh * head_dim
                    out_recv_4d = self.view(
                        slot + out_off[g], world * out_peer_bytes[g], q.dtype
                    ).view(world, batch, plan.out_rows, width)
                    merged_4d = merged.as_strided(
                        (world, batch, plan.out_rows, width),
                        (local_h0 * head_dim, merged.stride(0), merged.stride(1), 1),
                        merged.storage_offset() + h0 * head_dim,
                    )
                    copy_head_groups(out_recv_4d, merged_4d)

        except BaseException:
            self._drain_on_error(
                arrivals + returns,
                keep=tuple(in_keep) + tuple(out_keep) + (self._send_scratch,),
            )
            raise
        finally:
            if _aiter_mod is not None:
                _aiter_mod._SUSPEND_TAIL_SPLIT = _prev_suspend_ts
        if squeeze:
            merged = merged[0]
        if check is not None:
            return self._first_sight(check, merged, reference)
        return merged

    def resolve_fused_gqa_plan(
        self,
        *,
        s_local: int,
        heads: tuple[int, int, int],
        head_dim: int,
        groups: int,
    ) -> _PipelinePlan | None:
        """Return the cached ``_PipelinePlan`` for ``fused_gqa_attention``."""
        shapes = ("fused_gqa", s_local, heads, head_dim, groups)
        if shapes not in self.plans:
            self.plans[shapes] = self._plan_from_dims(
                1, s_local, heads, head_dim, groups
            )
        return self.plans[shapes]

    def fused_gqa_attention(
        self,
        *,
        s_local: int,
        heads: tuple[int, int, int],
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        groups: int,
        fill_kv=None,
        produce_q=None,
        fill_q_group=None,
        attend,
        consume_out,
        fill_q_rest=None,
        fill_kv_q0=None,
        produce_q_rest=None,
        post_rest_after_g0_wait: bool = False,
        beside_first_q=None,
        beside_last_out=None,
        sequential=None,
        signature=None,
    ) -> torch.Tensor | None:
        """Zero-copy KV-first or KV+Q_g0-first SDMA Ulysses GQA pipeline.

        Eliminates every intermediate staging tensor and copy kernel:
          - In **KV+Q_g0-first mode** (``fill_kv_q0`` provided): ``fill_kv_q0``
            writes K/V AND Q group 0 directly into SDMA peer send buffers and
            local receive slots, then posts ALL of ``K + V + Q_g0`` together in
            ONE combined ``post_multi(..., final=True)``. ``produce_q_rest``
            (the ``Q_rest`` GEMM) + ``fill_q_rest`` / ``fill_q_group(1..G-1)``
            then run on CUs while BOTH ``KV`` and ``Q_g0`` fly on SDMA, hiding
            ``wait(Q_g0)`` completely.
          - In **KV-first mode** (``fill_kv`` + ``produce_q``): ``fill_kv``
            posts ``KV`` with ``final=False`` while ``produce_q`` runs on CUs,
            then ``fill_q_group(0)`` posts ``Q_g0`` with ``earlier=(kv_tok,)``.
          - Each ``attend(g, q_g, k_g, v_g)`` overlaps the next Q group's SDMA
            and the previous group's output return SDMA, with no local
            ``out_recv[r].copy_``.
          - ``beside_last_out()`` runs immediately after posting ``O_{G-1}`` to
            hide the final output return transfer behind independent compute
            (e.g. ``linear_g``).
          - ``consume_out(out_recvs, own_outs, rank)`` reads peers directly from
            SDMA receive slots and local rows directly from ``own_outs`` into
            the final gated projection input, eliminating ``merged`` and every
            ``copy_head_groups`` launch.
        """
        world, r, peers = self.world, self.rank, self.peers
        plan = self.resolve_fused_gqa_plan(
            s_local=s_local,
            heads=heads,
            head_dim=head_dim,
            groups=groups,
        )
        if plan is None:
            return None
        groups = plan.groups

        key = ("sdma_fused_gqa", plan, dtype)
        check = None if sequential is None else (key, signature)
        if check in self.mismatched:
            return None
        if check in self.verified:
            check = None
        reference = sequential() if check is not None else None

        esz = torch.empty((), dtype=dtype).element_size()
        total_rows = world * s_local
        kv_spans = plan.kv_exchange_groups()

        layout = _AttentionLayout(plan, esz, kv_spans)
        slot = self._begin_attention(layout, device, needs_send=True)
        if slot is None:
            return None
        q_off, k_off, v_off = layout.q_off, layout.k_off, layout.v_off
        out_off, out_peer_bytes = layout.out_off, layout.out_peer_bytes
        alloc_send = self._send_allocator(dtype, esz)

        def slot_b1(dst_base: int, gh: int) -> torch.Tensor:
            return self.view(
                slot + dst_base, total_rows * gh * head_dim * esz, dtype
            ).view(1, total_rows, gh, head_dim)

        def seg_for_peer(
            buf: torch.Tensor, peer: int, dst_base: int, gh: int
        ) -> tuple[int, int, int]:
            pb = s_local * gh * head_dim * esz
            return (
                buf.data_ptr() + peer * pb,
                pb,
                slot + dst_base + r * pb,
            )

        in_keep: list[torch.Tensor] = []
        sr = r * s_local
        arrivals: list[tuple[int, int, int]] = []
        deferred_rest_bufs: list[tuple[int, int, torch.Tensor]] = []
        kv_tok: tuple[int, int, int] | None = None

        returns: list[tuple[int, int, int]] = []
        out_keep: list[torch.Tensor] = []
        try:
            if fill_kv_q0 is not None:
                # 1a. 2-slice KV+Q_g0-first mode: produce K/V + Q_g0 directly into
                #     SDMA send buffers & local slot, then post ALL of them together
                #     in ONE combined final post so KV + Q_g0 fly while Q_rest runs.
                kv_q0_sends: dict[int, list[tuple[int, int, int]]] = {
                    p: [] for p in peers
                }
                kv_specs: list[
                    tuple[
                        int,
                        int,
                        int,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                    ]
                ] = []
                for kv_idx, (kv0, kvc, _) in enumerate(kv_spans):
                    ks = alloc_send((world, s_local, kvc, head_dim))
                    vs = alloc_send((world, s_local, kvc, head_dim))
                    in_keep.extend((ks, vs))
                    own_k = slot_b1(k_off[kv_idx], kvc)[0, sr : sr + s_local]
                    own_v = slot_b1(v_off[kv_idx], kvc)[0, sr : sr + s_local]
                    kv_specs.append((kv_idx, kv0, kvc, ks, vs, own_k, own_v))
                    for p in peers:
                        kv_q0_sends[p].append(seg_for_peer(ks, p, k_off[kv_idx], kvc))
                        kv_q0_sends[p].append(seg_for_peer(vs, p, v_off[kv_idx], kvc))

                gh0 = plan.group_heads(0, 0)
                h0_0 = plan.group_head_offset(0, 0)
                qs0 = alloc_send((world, s_local, gh0, head_dim))
                in_keep.append(qs0)
                own_q0 = slot_b1(q_off[0], gh0)[0, sr : sr + s_local]
                for p in peers:
                    kv_q0_sends[p].append(seg_for_peer(qs0, p, q_off[0], gh0))

                fill_kv_q0(kv_specs, h0_0, gh0, qs0, own_q0)
                arrivals.append(self.post_multi(kv_q0_sends, final=True))
            else:
                # 1b. KV-first (or 3-slice KV -> Q_g0 -> Q_rest) mode: post K/V
                #     first, run produce_q (full Q or Q_g0 GEMM) while KV flies,
                #     then fill & post Q_g0 with ``earlier=(kv_tok,)``.
                kv_sends: dict[int, list[tuple[int, int, int]]] = {p: [] for p in peers}
                for kv_idx, (kv0, kvc, _) in enumerate(kv_spans):
                    ks = alloc_send((world, s_local, kvc, head_dim))
                    vs = alloc_send((world, s_local, kvc, head_dim))
                    in_keep.extend((ks, vs))
                    own_k = slot_b1(k_off[kv_idx], kvc)[0, sr : sr + s_local]
                    own_v = slot_b1(v_off[kv_idx], kvc)[0, sr : sr + s_local]
                    fill_kv(kv_idx, kv0, kvc, ks, vs, own_k, own_v)
                    for p in peers:
                        kv_sends[p].append(seg_for_peer(ks, p, k_off[kv_idx], kvc))
                        kv_sends[p].append(seg_for_peer(vs, p, v_off[kv_idx], kvc))
                kv_tok = self.post_multi(kv_sends, final=False)

                if produce_q is not None:
                    produce_q()

                gh0 = plan.group_heads(0, 0)
                h0_0 = plan.group_head_offset(0, 0)
                qs0 = alloc_send((world, s_local, gh0, head_dim))
                in_keep.append(qs0)
                own_q0 = slot_b1(q_off[0], gh0)[0, sr : sr + s_local]
                fill_q_group(0, h0_0, gh0, qs0, own_q0)
                q0_sends = {p: [seg_for_peer(qs0, p, q_off[0], gh0)] for p in peers}
                arrivals.append(
                    self.post_multi(q0_sends, final=True, earlier=(kv_tok,))
                )

            # 2. Run optional Q_rest GEMM + Q_g1..g_{G-1} norm/RoPE + beside_first_q
            #    on CUs while KV+Q_g0 (or Q_g0) flies on SDMA.
            if produce_q_rest is not None:
                produce_q_rest()

            rest_bufs: list[tuple[int, int, torch.Tensor]] = []
            if groups > 2 and fill_q_rest is not None:
                rest_specs: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
                for g in range(1, groups):
                    gh = plan.group_heads(0, g)
                    h0 = plan.group_head_offset(0, g)
                    qs = alloc_send((world, s_local, gh, head_dim))
                    in_keep.append(qs)
                    own_q = slot_b1(q_off[g], gh)[0, sr : sr + s_local]
                    rest_specs.append((h0, gh, qs, own_q))
                    rest_bufs.append((g, gh, qs))
                fill_q_rest(rest_specs)
            else:
                for g in range(1, groups):
                    gh = plan.group_heads(0, g)
                    h0 = plan.group_head_offset(0, g)
                    qs = alloc_send((world, s_local, gh, head_dim))
                    in_keep.append(qs)
                    own_q = slot_b1(q_off[g], gh)[0, sr : sr + s_local]
                    fill_q_group(g, h0, gh, qs, own_q)
                    rest_bufs.append((g, gh, qs))

            if beside_first_q is not None:
                beside_first_q()

            if post_rest_after_g0_wait:
                deferred_rest_bufs = rest_bufs
            else:
                for g, gh, qs in rest_bufs:
                    q_sends = {p: [seg_for_peer(qs, p, q_off[g], gh)] for p in peers}
                    arrivals.append(self.post_multi(q_sends, final=True))

            # 3. Retire non-final KV sender copies (already complete behind Q / Q_g0 GEMM).
            if kv_tok is not None:
                self.wait(kv_tok)

            out_recvs: list[torch.Tensor] = []
            own_outs: list[torch.Tensor] = []

            for g in range(groups):
                self.wait(arrivals[g])
                if g == 0 and deferred_rest_bufs:
                    for rg, rgh, rqs in deferred_rest_bufs:
                        q_sends = {
                            p: [seg_for_peer(rqs, p, q_off[rg], rgh)] for p in peers
                        }
                        arrivals.append(self.post_multi(q_sends, final=True))
                gh = plan.group_heads(0, g)
                kv_idx = plan.group_kv_slot(g)
                _, kvc, _ = kv_spans[kv_idx]
                q_g = slot_b1(q_off[g], gh)
                k_g = slot_b1(k_off[kv_idx], kvc)
                v_g = slot_b1(v_off[kv_idx], kvc)

                group_out = attend(g, q_g, k_g, v_g).contiguous()
                out_keep.append(group_out)

                row_bytes = gh * head_dim * esz
                out_ptr = group_out.data_ptr()
                peer_dst_base = slot + out_off[g] + r * out_peer_bytes[g]
                out_sends = {
                    p: [
                        (
                            out_ptr + p * s_local * row_bytes,
                            s_local * row_bytes,
                            peer_dst_base,
                        )
                    ]
                    for p in peers
                }
                returns.append(self.post_multi(out_sends))
                own_outs.append(group_out[0, sr : sr + s_local])
                out_recvs.append(
                    self.view(slot + out_off[g], world * out_peer_bytes[g], dtype).view(
                        world, s_local, gh, head_dim
                    )
                )

            # 5. Overlap O_{G-1} return SDMA behind independent compute (e.g. linear_g).
            if beside_last_out is not None:
                beside_last_out()

            for g in range(groups):
                self.wait(returns[g])
            out = consume_out(out_recvs, own_outs, r)
        except BaseException:
            posted = ([kv_tok] if kv_tok is not None else []) + arrivals + returns
            self._drain_on_error(
                posted,
                keep=tuple(in_keep) + tuple(out_keep) + (self._send_scratch,),
            )
            raise
        if check is not None:
            return self._first_sight(check, out, reference)
        return out


SDMA_A2A = SdmaA2AState()


def sdma_ready(state: SdmaA2AState, group, *, opt_in: bool = False) -> bool:
    """True when `state` is enabled and initialized on every member of `group`
    (initializes lazily on the first call). ``opt_in`` marks callers that use
    SDMA while SGLANG_DIFFUSION_SDMA_A2A is unset."""
    from sglang.multimodal_gen.runtime.platforms import current_platform

    enabled = envs.SGLANG_DIFFUSION_SDMA_A2A
    if not (opt_in if enabled is None else enabled):
        return False
    if state.group is not None and state.group is not group:
        state.reset()
    if state.failed:
        return False
    if state.inited:
        return True
    if not current_platform.is_rocm():
        return False
    try:
        state.init(group)
    except _Unsupported as e:
        # raised after every rank agreed, so every rank lands here together
        logger.info("SDMA transport unavailable (%s); using RCCL", e)
        state.failed = True
        return False
    n_eng = 2 if state.engine2 else 1
    status_sample = next(iter(state.status_masks.values()), 0)
    logger.info(
        "SDMA transport enabled for %d ranks (source=%s, %d engine(s)/peer, status=0x%x)",
        state.world,
        state.engine_source,
        n_eng,
        status_sample,
    )
    return True


def sdma_a2a_ready(group, *, opt_in: bool = False) -> bool:
    return sdma_ready(SDMA_A2A, group, opt_in=opt_in)
