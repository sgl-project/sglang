# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM103 dual-half parallel Fused EH RMSNorm wrapper (H=4096 BF16).

Environment controls:
  - SGLANG_OPT_EH_NORM_SM103=1            : enable SM103 EH norm (default 0)
  - SGLANG_OPT_EH_NORM_SM103_HALF_WARPS=4 : warps per half-CTA (2, 4, or 8; default 4)
  - SGLANG_OPT_EH_NORM_CACHE_DIR=<dir>    : override torch extension build directory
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


def is_eh_norm_sm103_enabled() -> bool:
    return bool(envs.SGLANG_OPT_EH_NORM_SM103.get())


def _load_extension():
    global _EXT
    if _EXT is not None:
        return _EXT
    assert not torch.cuda.is_current_stream_capturing(), (
        "eh_norm_sm103: compile extension outside CUDA-graph capture "
        "(call prepare_eh_norm_sm103(device) during init)"
    )
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"

    os.environ.setdefault("MAX_JOBS", "8")
    os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "8")

    build_dir = os.environ.get("SGLANG_OPT_EH_NORM_CACHE_DIR")
    if not build_dir:
        base = (
            os.environ.get("TORCH_EXTENSIONS_DIR")
            or os.environ.get("TMPDIR")
            or "/tmp"
        )
        build_dir = str(Path(base) / f"eh_norm_sm103_{arch}")
    Path(build_dir).mkdir(parents=True, exist_ok=True)

    _EXT = _load_cpp_ext(
        name="eh_norm_sm103_ext",
        sources=[str(_THIS_DIR / "eh_norm_sm103.cu")],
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
        verbose=os.environ.get("EH_NORM_VERBOSE", "0") == "1",
    )
    return _EXT


def prepare_eh_norm_sm103(device: Optional[torch.device] = None) -> None:
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    with torch.cuda.device(dev):
        _load_extension()


def eh_norm_sm103_supported(
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
) -> bool:
    return (
        inputs_embeds.is_cuda
        and inputs_embeds.dtype == torch.bfloat16
        and previous_hidden.dtype == torch.bfloat16
        and enorm_weight.dtype == torch.bfloat16
        and hnorm_weight.dtype == torch.bfloat16
        and inputs_embeds.dim() == 2
        and inputs_embeds.shape[1] == 4096
        and previous_hidden.shape == inputs_embeds.shape
        and inputs_embeds.stride(1) == 1
        and previous_hidden.stride(1) == 1
    )


def fused_eh_norm_sm103(
    inputs_embeds: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
    *,
    output: Optional[torch.Tensor] = None,
    half_warps: Optional[int] = None,
) -> torch.Tensor:
    if output is None:
        output = torch.empty(
            (inputs_embeds.shape[0], 8192),
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )
    if inputs_embeds.shape[0] == 0:
        return output
    ext = _load_extension()
    hw = (
        int(envs.SGLANG_OPT_EH_NORM_SM103_HALF_WARPS.get())
        if half_warps is None
        else int(half_warps)
    )
    ext.eh_norm_sm103_run(
        inputs_embeds,
        previous_hidden,
        enorm_weight,
        hnorm_weight,
        output,
        float(eps),
        hw,
    )
    return output


def is_embed_eh_norm_fused_enabled() -> bool:
    """SGLANG_OPT_NEXTN_EMBED_EH_NORM_FUSED=1 (needs SGLANG_OPT_EH_NORM_SM103=1): the NextN draft's embedding gather
    (and its id cast) runs inside the eh_norm kernel. Bit-exact (same table rows, same kernel math)."""
    return is_eh_norm_sm103_enabled() and os.environ.get("SGLANG_OPT_NEXTN_EMBED_EH_NORM_FUSED", "0") == "1"


def embed_eh_norm_sm103_supported(
    input_ids: torch.Tensor,
    table: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
) -> bool:
    return (
        input_ids.is_cuda
        and input_ids.dim() == 1
        and input_ids.is_contiguous()
        and input_ids.dtype in (torch.int32, torch.int64)
        and table.is_cuda
        and table.dtype == torch.bfloat16
        and table.dim() == 2
        and table.shape[1] == 4096
        and table.stride(1) == 1
        and previous_hidden.dtype == torch.bfloat16
        and previous_hidden.dim() == 2
        and previous_hidden.shape[0] == input_ids.shape[0]
        and previous_hidden.shape[1] == 4096
        and previous_hidden.stride(1) == 1
        and enorm_weight.dtype == torch.bfloat16
        and hnorm_weight.dtype == torch.bfloat16
    )


def fused_embed_eh_norm_sm103(
    input_ids: torch.Tensor,
    table: torch.Tensor,
    previous_hidden: torch.Tensor,
    enorm_weight: torch.Tensor,
    hnorm_weight: torch.Tensor,
    eps: float,
    *,
    output: Optional[torch.Tensor] = None,
    half_warps: Optional[int] = None,
) -> torch.Tensor:
    """``fused_eh_norm_sm103(table[input_ids], previous_hidden, ...)`` in one launch (H86)."""
    if output is None:
        output = torch.empty(
            (input_ids.shape[0], 8192), dtype=table.dtype, device=table.device
        )
    if input_ids.shape[0] == 0:
        return output
    ext = _load_extension()
    hw = (
        int(envs.SGLANG_OPT_EH_NORM_SM103_HALF_WARPS.get())
        if half_warps is None
        else int(half_warps)
    )
    ext.eh_norm_sm103_gather_run(
        input_ids,
        table,
        previous_hidden,
        enorm_weight,
        hnorm_weight,
        output,
        float(eps),
        hw,
    )
    return output
