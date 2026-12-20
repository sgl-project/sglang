from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi import Module

_EPOCH_AR_MODE: dict[int, tuple[weakref.ref[torch.Tensor], bool]] = {}


def _check_workspace_ar_mode(
    epoch: torch.Tensor, ar_peers: torch.Tensor, rank: int
) -> None:
    if not ar_peers.is_cpu or ar_peers.ndim != 1 or ar_peers.shape[0] != 8:
        raise ValueError(
            f"ergo_persistent_experts (rank={rank}): ar_peers must be a 1-D CPU "
            f"tensor of length 8, got device={ar_peers.device}, shape={tuple(ar_peers.shape)}."
        )
    peers = ar_peers.tolist()
    has_ar = any(p != 0 for p in peers)
    if has_ar and not all(p != 0 for p in peers):
        raise ValueError(
            f"ergo_persistent_experts (rank={rank}): ar_peers must be all-zero "
            "or all-nonzero."
        )
    key = id(epoch)
    entry = _EPOCH_AR_MODE.get(key)
    if entry is not None and entry[0]() is epoch:
        if entry[1] != has_ar:
            raise ValueError(
                f"ergo_persistent_experts (rank={rank}): cannot mix ar_peers and "
                f"non-ar_peers launches on the same workspace (was has_ar={entry[1]}, "
                f"got has_ar={has_ar}); non-all-reduce launches advance epoch without "
                "clearing the AR ring."
            )
        return
    ref = weakref.ref(epoch)
    _EPOCH_AR_MODE[key] = (ref, has_ar)
    weakref.finalize(
        epoch,
        lambda k=key, r=ref: (
            _EPOCH_AR_MODE.pop(k, None)
            if (_EPOCH_AR_MODE.get(k) or (None,))[0] is r
            else None
        ),
    )


@cache_once
def _jit_module() -> Module:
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
    _check_workspace_ar_mode(w["epoch"], ar_peers, rank)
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
