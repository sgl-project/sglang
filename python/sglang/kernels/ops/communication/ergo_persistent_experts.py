from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi import Module


@cache_once
def _jit_module() -> Module:
    if not current_arch().is_sm(10, 7):
        raise RuntimeError("ergo_persistent_experts requires CUDA SM107")
    return load_jit(
        "ergo_persistent_experts",
        cuda_files=["moe/ergo_persistent_experts.cuh"],
        cuda_wrappers=[("run", "ErgoPersistentExperts::run")],
        cuda_arch_policy="specific",
    )


@debug_kernel_api
def ergo_persistent_experts(
    *,
    wimg_ptrs: torch.Tensor,
    sm_dom: torch.Tensor,
    num_sms_per_domain: tuple[int, int],
    logits: torch.Tensor,
    bias: torch.Tensor,
    x: torch.Tensor,
    gain: torch.Tensor,
    workspace: dict[str, torch.Tensor],
    out: torch.Tensor,
    ar_peers: torch.Tensor,
    shared: Optional[torch.Tensor],
    shared_out: Optional[torch.Tensor],
    rank: int,
    windows: int,
    routed_scaling_factor: float,
    eps: float,
) -> None:
    w = workspace
    _jit_module().run(
        wimg_ptrs,
        sm_dom,
        num_sms_per_domain[0],
        num_sms_per_domain[1],
        logits,
        bias,
        x,
        gain,
        w["part"],
        w["part_flag"],
        w["h"],
        w["hsf"],
        w["h_flag"],
        w["y"],
        w["ssq"],
        w["y_flag"],
        out,
        w["epoch"],
        ar_peers,
        shared,
        shared_out,
        rank,
        windows,
        routed_scaling_factor,
        eps,
    )
