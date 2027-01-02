"""Fused TP8 Lamport All-Reduce + mHC sublayer boundary on gfx950 (mhc_lamport_ar.hip).

Covers TP8 (8 ranks on one node), hc_mult=4, hidden_size=4096, bf16, 1 <= M <= 256.
Each dispatch variant (1s_g16, 2s_g16, 2s_g8, 2s_g4) owns a disjoint slice of a single
21.75 MiB uncached HIP IPC buffer and its own persistent round-counter array, so mixed
batch sizes and HIP graph replays never alias inbox slots.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
from typing import Dict, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.jit.utils.hipcc import HipKernel, build_gfx950_module
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mhc_lamport_ar.hip")
MAX_ROWS = 256
_NGPUS = 8
_LAMPORT_BUFS = 3

# (name, G, is_two_shot, max_slot_packs)
# Each kernel has its own disjoint inbox region inside the single IPC buffer:
#   1s_g16 (M <=   3): 1 team  * 16 parts * 128 packs =  2,048 packs (0.75 MiB)
#   2s_g16 (M <=  64): 16 teams * 16 parts *  16 packs =  4,096 packs (3.00 MiB)
#   2s_g8  (M <= 128): 32 teams *  8 parts *  32 packs =  8,192 packs (6.00 MiB)
#   2s_g4  (M <= 256): 64 teams *  4 parts *  64 packs = 16,384 packs (12.00 MiB)
_SPECS = (
    ("mhc_lamport_1s_g16", 16, False, 2048),
    ("mhc_lamport_2s_g16", 16, True, 4096),
    ("mhc_lamport_2s_g8", 8, True, 8192),
    ("mhc_lamport_2s_g4", 4, True, 16384),
)


class _Args(ctypes.Structure):
    _fields_ = [
        ("ptrs", ctypes.c_void_p * 15),
        ("peers", ctypes.c_uint64 * 8),
        ("i32s", ctypes.c_int32 * 5),
        ("f32s", ctypes.c_float * 4),
    ]


assert ctypes.sizeof(_Args) == 224  # sizeof(Args) in mhc_lamport_ar.hip


@cache_once
def _kernels() -> Optional[Dict[str, HipKernel]]:
    try:
        module = build_gfx950_module(_SRC, "sglang_mhc_lamport_ar_")
        return {name: HipKernel(module, name) for name, _, _, _ in _SPECS}
    except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
        logger.warning("mhc_lamport_ar (gfx950) disabled: %s", e)
        return None


def pack_hc_fn_lamport(hc_fn: torch.Tensor) -> torch.Tensor:
    """Pack hc_fn [24, 4 * 4096] -> [256, 3, 64, 8] bf16 (768 KiB, shared across G=16/8/4)."""
    # 256 chunks of 16 cols; lane = (h * 4 + c4) * 4 + mj; 8 bf16 = pair (xy, zw) of 4x4x4 MFMA.
    return (
        hc_fn.to(torch.bfloat16)
        .view(3, 2, 4, 4, 256, 4, 4)
        .permute(4, 0, 3, 5, 2, 1, 6)
        .contiguous()
        .view(256, 3, 64, 8)
    )


class _LamportMHCState:
    """Per-TP-group uncached IPC inboxes and persistent scratch for fused AR + mHC."""

    def __init__(self, tp_group) -> None:
        import aiter

        from sglang.srt.distributed.device_communicators.hip_ipc import (
            HipRTLibrary,
            agree,
            exchange,
        )

        self.rank: int = tp_group.rank_in_group
        self.world_size: int = tp_group.world_size
        self.device = torch.device("cuda", torch.cuda.current_device())

        # Compute disjoint byte offsets for the 4 kernels inside one uncached IPC buffer.
        offsets: Dict[str, int] = {}
        total_bytes = 0
        for name, _, is_2s, max_sp in _SPECS:
            offsets[name] = total_bytes
            n_inboxes = 2 if is_2s else 1
            total_bytes += n_inboxes * _LAMPORT_BUFS * _NGPUS * max_sp * 16

        lib = HipRTLibrary()
        cpu_group = tp_group.cpu_group
        my_ptr = 0
        my_handle = None
        err = None
        try:
            my_ptr = int(aiter.allocate_meta_buffer(total_bytes))
            lib.memset(ctypes.c_void_p(my_ptr), 0xFF, total_bytes)
            torch.cuda.synchronize()
            my_handle = lib.get_ipc_handle(ctypes.c_void_p(my_ptr))
        except Exception as exc:  # noqa: BLE001
            err = exc
        handles = exchange(cpu_group, my_handle, err, "mhc_lamport_ar inbox alloc")

        base_peers = []
        opened = []
        err = None
        try:
            for r, h in enumerate(handles):
                if r == self.rank:
                    base_peers.append(my_ptr)
                else:
                    p = lib.open_ipc_handle(h)
                    opened.append(p)
                    base_peers.append(p)
        except Exception as exc:  # noqa: BLE001
            err = exc
        agree(cpu_group, err, "mhc_lamport_ar inbox open")

        self._my_ptr = my_ptr
        self._opened = opened
        self.peers: Dict[str, Tuple[int, ...]] = {
            name: tuple(p + offsets[name] for p in base_peers)
            for name, _, _, _ in _SPECS
        }
        # Persistent rank-local round counters and XCD-L2 trade buffers (graph-capture safe).
        self.round_counters: Dict[str, torch.Tensor] = {
            name: torch.zeros(256, dtype=torch.uint32, device=self.device)
            for name, _, _, _ in _SPECS
        }
        # Max teams * G = 256 -> 256 * 4 * 40 floats = 160 KiB box, 256 * 2 u64 = 4 KiB flags.
        self.box = torch.empty(256 * 4 * 40, dtype=torch.float32, device=self.device)
        self.flags = torch.zeros(256 * 2, dtype=torch.uint64, device=self.device)
        logger.info(
            "mhc_lamport_ar: gfx950 fused TP8 Lamport AR + mHC active (%.2f MiB IPC inbox)",
            total_bytes / (1024 * 1024),
        )


_STATES: Dict[int, Optional[_LamportMHCState]] = {}


def _get_state(tp_group) -> Optional[_LamportMHCState]:
    key = id(tp_group)
    if key in _STATES:
        return _STATES[key]
    try:
        state = _LamportMHCState(tp_group)
    except Exception as e:  # noqa: BLE001
        logger.warning("mhc_lamport_ar: init failed, falling back to unfused: %s", e)
        state = None
    _STATES[key] = state
    return state


def supported(*, hc_mult: int, hidden_size: int, dtype: torch.dtype, tp_group) -> bool:
    """Whether fused TP8 Lamport AR + mHC is usable on this rank and group."""
    if not envs.SGLANG_ROCM_MHC_LAMPORT_AR.get():
        return False
    hip = current_arch().hip
    if (
        hip is None
        or hip.gcn_arch != "gfx950"
        or (hc_mult, hidden_size, dtype) != (4, 4096, torch.bfloat16)
        or tp_group is None
        or tp_group.world_size != _NGPUS
    ):
        return False
    if _kernels() is None:
        return False
    return _get_state(tp_group) is not None


def mhc_lamport_ar_post_pre_norm(
    x_partial: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    hc_fn_lamport: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    out_norm_weight: torch.Tensor,
    *,
    tp_group,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    post_mult_value: float,
    out_norm_eps: float,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused TP8 Lamport all-reduce of ``x_partial`` + mHC post + pre + Sinkhorn + RMSNorm.

    Returns ``(layer_input, streams, next_h_res, next_h_post)`` or ``None`` if the batch
    falls outside the validated decode regime (1 <= M <= 256, contiguous bf16).
    """
    m = x_partial.shape[0]
    if (
        m <= 0
        or m > MAX_ROWS
        or not x_partial.is_contiguous()
        or not residual.is_contiguous()
        or x_partial.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
    ):
        return None

    state = _get_state(tp_group)
    kernels = _kernels()
    if state is None or kernels is None:
        return None

    if m <= 3:
        name, G, _, max_sp = _SPECS[0]  # 1s_g16
    elif m <= 64:
        name, G, _, max_sp = _SPECS[1]  # 2s_g16
    elif m <= 128:
        name, G, _, max_sp = _SPECS[2]  # 2s_g8
    else:
        name, G, _, max_sp = _SPECS[3]  # 2s_g4

    teams = max(8, (((m + 3) // 4) + 7) // 8 * 8)
    streams = torch.empty_like(residual)
    layer_input = torch.empty_like(x_partial)
    next_h_post = torch.empty_like(h_post)
    next_h_res = torch.empty_like(h_res)

    args = _Args(
        tuple(
            t.data_ptr()
            for t in (
                x_partial,
                residual,
                h_post,
                h_res,
                hc_fn_lamport,
                hc_scale,
                hc_base,
                out_norm_weight,
                streams,
                layer_input,
                next_h_post,
                next_h_res,
                state.box,
                state.flags,
                state.round_counters[name],
            )
        ),
        state.peers[name],
        (m, teams, sinkhorn_iters, state.rank, max_sp),
        (rms_eps, hc_eps, out_norm_eps, post_mult_value),
    )
    stream = torch.cuda.current_stream().cuda_stream
    kernels[name].launch(teams * G, args, stream, block=512)
    return layer_input, streams, next_h_res, next_h_post
