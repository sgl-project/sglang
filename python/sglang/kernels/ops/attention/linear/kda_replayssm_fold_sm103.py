# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM103 CUDA kernel wrapper for KDA ReplaySSM exact fold.

Environment controls:
  - SGLANG_OPT_KDA_FOLD_SM103=1          : enable SM103 CUDA fold (default 0)
  - SGLANG_OPT_KDA_FOLD_SM103_VARIANT=4  : kernel geometry variant (0..6; default 4)
  - SGLANG_OPT_KDA_FOLD_CACHE_DIR=<dir>  : override torch extension build directory
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
from torch.utils.cpp_extension import load as _load_cpp_ext

from sglang.srt.environ import envs

_THIS_DIR = Path(__file__).resolve().parent
_EXT = None


def is_kda_fold_sm103_enabled() -> bool:
    return bool(envs.SGLANG_OPT_KDA_FOLD_SM103.get())


def _load_extension():
    global _EXT
    if _EXT is not None:
        return _EXT
    assert not torch.cuda.is_current_stream_capturing(), (
        "kda_replayssm_fold_sm103: compile extension outside CUDA-graph capture "
        "(call prepare_kda_fold_sm103(device) during init)"
    )
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"

    os.environ.setdefault("MAX_JOBS", "8")
    os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "8")

    build_dir = os.environ.get("SGLANG_OPT_KDA_FOLD_CACHE_DIR")
    if not build_dir:
        base = (
            os.environ.get("TORCH_EXTENSIONS_DIR")
            or os.environ.get("TMPDIR")
            or "/tmp"
        )
        build_dir = str(Path(base) / f"kda_fold_sm103_{arch}")
    Path(build_dir).mkdir(parents=True, exist_ok=True)

    _EXT = _load_cpp_ext(
        name="kda_replayssm_fold_sm103_ext",
        sources=[str(_THIS_DIR / "kda_replayssm_fold_sm103.cu")],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            f"-gencode=arch=compute_{major}{minor}a,code={arch}"
            if major >= 9
            else f"-gencode=arch=compute_{major}{minor},code={arch}",
            "--diag-suppress=39,161,174,177,186,940",
        ],
        build_directory=build_dir,
        verbose=os.environ.get("KDA_FOLD_VERBOSE", "0") == "1",
    )
    return _EXT


def prepare_kda_fold_sm103(device: Optional[torch.device] = None) -> None:
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    with torch.cuda.device(dev):
        _load_extension()


def kda_fold_sm103_supported(
    checkpoint_state: torch.Tensor,
    rawv_cache: torch.Tensor,
    rawk_cache: torch.Tensor,
    gk_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    max_cache_len: int,
) -> bool:
    if not (
        checkpoint_state.is_cuda
        and checkpoint_state.dtype == torch.float32
        and gk_cache.dtype == torch.float32
        and beta_cache.dtype == torch.float32
        and rawv_cache.dtype == rawk_cache.dtype
        and rawv_cache.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return False
    V, K = checkpoint_state.shape[-2], checkpoint_state.shape[-1]
    if K != 128 or V != 128 or not (1 <= max_cache_len <= 16):
        return False
    # Inner [HV, V, K] must be contiguous for coalesced float4 loads/stores.
    if (
        checkpoint_state.stride(-1) != 1
        or checkpoint_state.stride(-2) != 128
        or checkpoint_state.stride(-3) != 128 * 128
    ):
        return False
    if (
        rawv_cache.stride(-1) != 1
        or rawk_cache.stride(-1) != 1
        or gk_cache.stride(-1) != 1
        or beta_cache.stride(-1) != 1
    ):
        return False
    return True


def commit_kda_replayssm_spec_all_layers_sm103(
    checkpoint_state: torch.Tensor,  # [num_layers, num_slots, HV, V, K] fp32
    rawv_cache: torch.Tensor,  # [num_layers, num_slots_r, HV, L, V]
    rawk_cache: torch.Tensor,  # [num_layers, num_slots_r, H,  L, K]
    gk_cache: torch.Tensor,  # [num_layers, num_slots_r, HV, L, K] fp32
    beta_cache: torch.Tensor,  # [num_layers, num_slots_r, HV, L] fp32
    ssm_state_indices: torch.Tensor,  # [B] int32/int64
    accept_lens: torch.Tensor,  # [B] int32/int64
    max_cache_len: int,
    num_k_heads: int,
    mamba_track_indices: Optional[torch.Tensor] = None,
    mamba_steps_to_track: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    ring_indices: Optional[torch.Tensor] = None,
    variant: Optional[int] = None,
) -> None:
    ext = _load_extension()
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    separate_ring = ring_indices is not None

    idx_dtype = ssm_state_indices.dtype
    acc_t = accept_lens if accept_lens.dtype == idx_dtype else accept_lens.to(idx_dtype)
    if has_track:
        trk_t = (
            mamba_track_indices
            if mamba_track_indices.dtype == idx_dtype
            else mamba_track_indices.to(idx_dtype)
        )
        stp_t = (
            mamba_steps_to_track
            if mamba_steps_to_track.dtype == idx_dtype
            else mamba_steps_to_track.to(idx_dtype)
        )
    else:
        trk_t = None
        stp_t = None
    if separate_ring:
        rng_t = (
            ring_indices
            if ring_indices.dtype == idx_dtype
            else ring_indices.to(idx_dtype)
        )
    else:
        rng_t = None

    v_sel = (
        int(envs.SGLANG_OPT_KDA_FOLD_SM103_VARIANT.get())
        if variant is None
        else int(variant)
    )

    ext.kda_replayssm_fold_sm103_run(
        checkpoint_state,
        rawv_cache,
        rawk_cache,
        gk_cache,
        beta_cache,
        ssm_state_indices,
        acc_t,
        trk_t,
        stp_t,
        rng_t,
        int(max_cache_len),
        int(num_k_heads),
        int(null_block_id),
        bool(use_qk_l2norm_in_kernel),
        int(v_sel),
    )


def commit_kda_replayssm_spec_sm103(
    checkpoint_state: torch.Tensor,  # [num_slots, HV, V, K] fp32
    rawv_cache: torch.Tensor,  # [num_slots_r, HV, L, V]
    rawk_cache: torch.Tensor,  # [num_slots_r, H,  L, K]
    gk_cache: torch.Tensor,  # [num_slots_r, HV, L, K] fp32
    beta_cache: torch.Tensor,  # [num_slots_r, HV, L] fp32
    ssm_state_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    max_cache_len: int,
    num_k_heads: int,
    mamba_track_indices: Optional[torch.Tensor] = None,
    mamba_steps_to_track: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    ring_indices: Optional[torch.Tensor] = None,
    variant: Optional[int] = None,
) -> None:
    commit_kda_replayssm_spec_all_layers_sm103(
        checkpoint_state=checkpoint_state.unsqueeze(0),
        rawv_cache=rawv_cache.unsqueeze(0),
        rawk_cache=rawk_cache.unsqueeze(0),
        gk_cache=gk_cache.unsqueeze(0),
        beta_cache=beta_cache.unsqueeze(0),
        ssm_state_indices=ssm_state_indices,
        accept_lens=accept_lens,
        max_cache_len=max_cache_len,
        num_k_heads=num_k_heads,
        mamba_track_indices=mamba_track_indices,
        mamba_steps_to_track=mamba_steps_to_track,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        null_block_id=null_block_id,
        ring_indices=ring_indices,
        variant=variant,
    )
