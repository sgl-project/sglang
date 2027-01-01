"""SM100 EP8 split routing for 384 logical experts and 16 spares."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


def is_supported_arch() -> bool:
    return current_arch().is_sm(10, 0)


@cache_once
def _jit_module(dtype: torch.dtype) -> Module:
    if not is_supported_arch():
        raise RuntimeError("EPLB symmetric split dispatch requires SM100")
    args = make_cpp_args(dtype)
    return load_jit(
        "eplb_symm_split_dispatch",
        *args,
        cuda_files=["moe/eplb_symm_split_dispatch.cuh"],
        cuda_arch_policy="specific",
        cuda_wrappers=[
            ("check_peers", "moe::symm_eplb::check_peers"),
            ("dispatch", f"moe::symm_eplb::dispatch<{args}>"),
        ],
    )


def eplb_symm_split_check_peers() -> bool:
    return _jit_module(torch.int64).check_peers()


def eplb_symm_split_dispatch(
    ids: torch.Tensor,
    is_padding: torch.Tensor,
    cfg: torch.Tensor,
    out_ids: torch.Tensor,
    peers: torch.Tensor,
    seq: torch.Tensor,
    scratch: torch.Tensor,
    ep_rank: int,
) -> None:
    _jit_module(ids.dtype).dispatch(
        ids, is_padding, cfg, out_ids, peers, seq, scratch, ep_rank
    )
