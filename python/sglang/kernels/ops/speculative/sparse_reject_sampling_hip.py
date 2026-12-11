"""HIP sparse-q speculative sampling (block and chain verification, gfx942/gfx950)."""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
from typing import Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import HipKernel, build_hip_module, hipcc_path

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "sparse_reject_sampling_hip.hip"
)
_ARCHS = ("gfx950", "gfx942")
_BLOCK = 256
_BLOCK_V = 4096
SPARSE_Q_MAX_K = 4096
_MAX_SLOTS = 64

_kernels: Optional[tuple[HipKernel, HipKernel, HipKernel]] = None
_disabled = False
logger = logging.getLogger(__name__)


class _AcceptArgs(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("predicts", ctypes.c_void_p),
        ("accept_index", ctypes.c_void_p),
        ("accept_token_num", ctypes.c_void_p),
        ("candidates", ctypes.c_void_p),
        ("retrive_index", ctypes.c_void_p),
        ("uniform_samples", ctypes.c_void_p),
        ("target_probs", ctypes.c_void_p),
        ("q_ids", ctypes.c_void_p),
        ("q_vals", ctypes.c_void_p),
        ("sel_row_out", ctypes.c_void_p),
        ("res_scale_out", ctypes.c_void_p),
        ("last_idx_out", ctypes.c_void_p),
        ("dedup_ids_out", ctypes.c_void_p),
        ("dedup_vals_out", ctypes.c_void_p),
        ("dedup_n_out", ctypes.c_void_p),
        ("stride_cand_b", ctypes.c_int64),
        ("stride_cand_s", ctypes.c_int64),
        ("stride_idx_b", ctypes.c_int64),
        ("stride_idx_s", ctypes.c_int64),
        ("stride_ai_b", ctypes.c_int64),
        ("stride_ai_s", ctypes.c_int64),
        ("stride_uni_b", ctypes.c_int64),
        ("stride_uni_s", ctypes.c_int64),
        ("stride_tp_b", ctypes.c_int64),
        ("stride_tp_s", ctypes.c_int64),
        ("stride_tp_v", ctypes.c_int64),
        ("stride_qi_b", ctypes.c_int64),
        ("stride_qi_s", ctypes.c_int64),
        ("stride_qi_k", ctypes.c_int64),
        ("stride_qv_b", ctypes.c_int64),
        ("stride_qv_s", ctypes.c_int64),
        ("stride_qv_k", ctypes.c_int64),
        ("batch_size", ctypes.c_int32),
        ("num_slots", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("K", ctypes.c_int32),
        ("pow2_k", ctypes.c_int32),
        ("block_verification", ctypes.c_int32),
    ]


class _TileSumArgs(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("target_probs", ctypes.c_void_p),
        ("sel_row", ctypes.c_void_p),
        ("res_scale", ctypes.c_void_p),
        ("dedup_ids", ctypes.c_void_p),
        ("dedup_vals", ctypes.c_void_p),
        ("dedup_n", ctypes.c_void_p),
        ("tile_sums", ctypes.c_void_p),
        ("stride_tp_b", ctypes.c_int64),
        ("stride_tp_s", ctypes.c_int64),
        ("stride_tp_v", ctypes.c_int64),
        ("batch_size", ctypes.c_int32),
        ("num_slots", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("K", ctypes.c_int32),
        ("num_tiles", ctypes.c_int32),
    ]


class _FinalSampleArgs(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("predicts", ctypes.c_void_p),
        ("uniform_samples_final", ctypes.c_void_p),
        ("target_probs", ctypes.c_void_p),
        ("sel_row", ctypes.c_void_p),
        ("res_scale", ctypes.c_void_p),
        ("last_idx", ctypes.c_void_p),
        ("dedup_ids", ctypes.c_void_p),
        ("dedup_vals", ctypes.c_void_p),
        ("dedup_n", ctypes.c_void_p),
        ("tile_sums", ctypes.c_void_p),
        ("stride_tp_b", ctypes.c_int64),
        ("stride_tp_s", ctypes.c_int64),
        ("stride_tp_v", ctypes.c_int64),
        ("batch_size", ctypes.c_int32),
        ("num_slots", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("K", ctypes.c_int32),
        ("num_tiles", ctypes.c_int32),
    ]


def _load() -> bool:
    global _kernels, _disabled
    if _kernels is not None:
        return True
    if _disabled:
        return False
    hip = current_arch().hip
    if hip is None or hip.gcn_arch not in _ARCHS or not os.path.exists(hipcc_path()):
        _disabled = True
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        mod = build_hip_module(_SRC, "sglang_sparse_reject_", hip.gcn_arch)
        _kernels = (
            HipKernel(mod, "sparse_accept_kernel"),
            HipKernel(mod, "sparse_tile_sum_kernel"),
            HipKernel(mod, "sparse_final_sample_kernel"),
        )
    except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
        logger.warning("sparse_reject_sampling_hip disabled: %s", e)
        _kernels = None
        _disabled = True
        return False
    return True


def can_run_sparse_q_hip(
    *,
    target_probs: torch.Tensor,
    q_ids: torch.Tensor,
    q_vals: torch.Tensor,
    num_slots: int,
) -> bool:
    if (
        not target_probs.is_cuda
        or target_probs.dtype != torch.float32
        or q_ids.ndim != 3
        or q_vals.ndim != 3
        or q_ids.shape != q_vals.shape
        or num_slots < 1
        or num_slots > _MAX_SLOTS
        or q_ids.shape[-1] > SPARSE_Q_MAX_K
    ):
        return False
    return _load()


def chain_speculative_sampling_sparse_q_hip(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    q_ids: torch.Tensor,
    q_vals: torch.Tensor,
    *,
    block_verification: bool = False,
) -> bool:
    """Run sparse-q speculative sampling via HIP kernels. Returns True on success."""
    batch_size, num_slots = candidates.shape
    if batch_size == 0:
        return True
    if not can_run_sparse_q_hip(
        target_probs=target_probs,
        q_ids=q_ids,
        q_vals=q_vals,
        num_slots=num_slots,
    ):
        return False
    assert _kernels is not None
    k_accept, k_tile, k_final = _kernels

    vocab_size = int(target_probs.shape[-1])
    K = int(q_ids.shape[-1])
    pow2_k = 1 if K <= 1 else 1 << (K - 1).bit_length()
    num_tiles = (vocab_size + _BLOCK_V - 1) // _BLOCK_V
    device = target_probs.device

    # Ensure exact expected dtypes (zero-copy when already matching).
    cand_i64 = candidates if candidates.dtype == torch.int64 else candidates.to(torch.int64)
    idx_i64 = retrive_index if retrive_index.dtype == torch.int64 else retrive_index.to(torch.int64)
    q_ids_i64 = q_ids if q_ids.dtype == torch.int64 else q_ids.to(torch.int64)
    q_vals_f32 = q_vals if q_vals.dtype == torch.float32 else q_vals.float()
    uni_f32 = uniform_samples if uniform_samples.dtype == torch.float32 else uniform_samples.float()
    uni_final_f32 = (
        uniform_samples_for_final_sampling
        if (
            uniform_samples_for_final_sampling.dtype == torch.float32
            and uniform_samples_for_final_sampling.is_contiguous()
        )
        else uniform_samples_for_final_sampling.float().contiguous()
    )

    assert predicts.dtype == torch.int32 and predicts.is_contiguous()
    assert accept_index.dtype == torch.int32
    assert accept_token_num.dtype == torch.int32 and accept_token_num.is_contiguous()

    # Tiny per-step scratch (~100 KB total for B=96, K=64, V=163840).
    # Written in full before read, so CUDA/HIP graph capture is 100% safe.
    k_cap = max(K, 1)
    sel_row = torch.empty((batch_size,), dtype=torch.int32, device=device)
    res_scale = torch.empty((batch_size,), dtype=torch.float32, device=device)
    last_idx = torch.empty((batch_size,), dtype=torch.int64, device=device)
    dedup_ids = torch.empty((batch_size, k_cap), dtype=torch.int32, device=device)
    dedup_vals = torch.empty((batch_size, k_cap), dtype=torch.float32, device=device)
    dedup_n = torch.empty((batch_size,), dtype=torch.int32, device=device)
    tile_sums = torch.empty((batch_size, num_tiles), dtype=torch.float64, device=device)

    stream = torch.cuda.current_stream().cuda_stream

    accept_args = _AcceptArgs(
        predicts.data_ptr(),
        accept_index.data_ptr(),
        accept_token_num.data_ptr(),
        cand_i64.data_ptr(),
        idx_i64.data_ptr(),
        uni_f32.data_ptr(),
        target_probs.data_ptr(),
        q_ids_i64.data_ptr(),
        q_vals_f32.data_ptr(),
        sel_row.data_ptr(),
        res_scale.data_ptr(),
        last_idx.data_ptr(),
        dedup_ids.data_ptr(),
        dedup_vals.data_ptr(),
        dedup_n.data_ptr(),
        cand_i64.stride(0),
        cand_i64.stride(1),
        idx_i64.stride(0),
        idx_i64.stride(1),
        accept_index.stride(0),
        accept_index.stride(1),
        uni_f32.stride(0),
        uni_f32.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        q_ids_i64.stride(0),
        q_ids_i64.stride(1),
        q_ids_i64.stride(2),
        q_vals_f32.stride(0),
        q_vals_f32.stride(1),
        q_vals_f32.stride(2),
        batch_size,
        num_slots,
        vocab_size,
        K,
        pow2_k,
        1 if block_verification else 0,
    )
    k_accept.launch(batch_size, accept_args, stream, block=_BLOCK)

    tile_args = _TileSumArgs(
        target_probs.data_ptr(),
        sel_row.data_ptr(),
        res_scale.data_ptr(),
        dedup_ids.data_ptr(),
        dedup_vals.data_ptr(),
        dedup_n.data_ptr(),
        tile_sums.data_ptr(),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        batch_size,
        num_slots,
        vocab_size,
        k_cap,
        num_tiles,
    )
    k_tile.launch(batch_size * num_tiles, tile_args, stream, block=_BLOCK)

    final_args = _FinalSampleArgs(
        predicts.data_ptr(),
        uni_final_f32.data_ptr(),
        target_probs.data_ptr(),
        sel_row.data_ptr(),
        res_scale.data_ptr(),
        last_idx.data_ptr(),
        dedup_ids.data_ptr(),
        dedup_vals.data_ptr(),
        dedup_n.data_ptr(),
        tile_sums.data_ptr(),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        batch_size,
        num_slots,
        vocab_size,
        k_cap,
        num_tiles,
    )
    k_final.launch(batch_size, final_args, stream, block=_BLOCK)
    return True
