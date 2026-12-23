"""Expert-parallel decode MoE for block-FP8 experts (e4m3 weights, power-of-two fp32 scale per 128 x 128; MXFP8
tokens and intermediate on the block-scaled tensor-core path): dispatch over a multicast symmetric buffer, the
block-FP8 decode MoE kernel on each rank's local experts, and the combine, in one call of four PDL-chained kernels.
y[t] = weight_scale * sum_k topk_weights[t, k] * expert_{topk_ids[t, k]}(x[t]) over all ranks.

Kernel source: ``kernels/jit/csrc/moe/fp8_block_decode/ep_moe_fp8_block.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.moe.fp8_block_decode_moe import cpp_activation

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# TODO(yz-wqf): FC2 claim window 3 (the TP kernel keeps 6): fewer FC2 items queued behind experts whose FC1
# still runs
EP_FC1_PREFETCH, EP_FC2_PREFETCH = 2, 3


@cache_once
def _jit_module(
    num_experts: int,
    top_k: int,
    hidden: int,
    inter: int,
    block_n: int,
    ranks: int,
    tokens_per_rank: int,
    domains: int,
    oversized: bool,
    swiglu_limit: Optional[float],
    ckpt: bool = False,
) -> Module:
    activation, tag = cpp_activation(swiglu_limit)
    args = make_cpp_args(
        num_experts,
        top_k,
        hidden,
        inter,
        block_n,
        ranks,
        tokens_per_rank,
        EP_FC1_PREFETCH,
        EP_FC2_PREFETCH,
    )
    cls = (
        f"EPFP8BlockDecodeMoE<{args}, {activation}, {domains}, {str(oversized).lower()}, "
        f"{str(ckpt).lower()}>"
    )
    return load_jit(
        "ep_fp8_block_decode_moe",
        *args,
        tag,
        f"d{domains}",
        "os" if oversized else "std",
        "ckpt" if ckpt else "mx",
        cuda_files=["moe/fp8_block_decode/ep_moe_fp8_block.cuh"],
        cuda_wrappers=[
            ("run", f"{cls}::run"),
            ("workspace_bytes", f"{cls}::workspace_bytes"),
            ("symm_bytes", f"{cls}::symm_bytes"),
            ("sentinel", f"{cls}::sentinel"),
        ],
    )


class EPBuffers:
    """The kernels, symmetric buffer, epoch counter and workspace that one EP group's calls share (one call at a
    time). `sm_domain` ([SMs] uint8, DeepGEMM's `get_sm_locality_domains()`): each expert's tiles are homed per
    locality domain as MegaMoE's localization leaves them (see the kernel source)."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        *,
        num_experts: int,  # local
        top_k: int,
        hidden: int,
        inter: int,
        tokens_per_rank: int,
        sm_domain: Optional[torch.Tensor] = None,
        oversized: bool = False,  # SM107: deeper pipeline in the oversized shared-memory carveout
        swiglu_limit: Optional[float] = None,
        block_n: int = 16,
        # experts in the checkpoint layout ([gate; up] W13) with fp32 128 x 128 block scales
        ckpt: bool = False,
    ):
        import torch.distributed._symmetric_memory as symm_mem

        self.rank, self.ranks = dist.get_rank(group), dist.get_world_size(group)
        self.top_k, self.tokens_per_rank, self.sm_domain = (
            top_k,
            tokens_per_rank,
            sm_domain,
        )
        self.module = _jit_module(
            num_experts,
            top_k,
            hidden,
            inter,
            block_n,
            self.ranks,
            tokens_per_rank,
            1 if sm_domain is None else 2,
            oversized,
            swiglu_limit,
            ckpt,
        )
        nbytes = int(self.module.symm_bytes())
        self.local = symm_mem.empty((nbytes,), dtype=torch.uint8, device=device)
        self.local.view(torch.int32).fill_(int(self.module.sentinel()))
        self.handle = symm_mem.rendezvous(self.local, group=group)
        self.peer_bases = torch.tensor(
            [
                self.handle.get_buffer(r, [nbytes], torch.uint8).data_ptr()
                for r in range(self.ranks)
            ],
            dtype=torch.int64,
            device="cpu",
        )
        self.mc_base = int(self.handle.multicast_ptr)
        assert self.mc_base != 0, "multicast is not available on this group"
        self.epoch = torch.zeros(8, dtype=torch.uint8, device=device)
        self.workspace = torch.empty(
            int(self.module.workspace_bytes()), dtype=torch.uint8, device=device
        )
        torch.cuda.synchronize(device)
        dist.barrier(group=group)


def ep_fp8_block_decode_moe(
    x: torch.Tensor,  # [T, H] bf16, T <= bufs.tokens_per_rank
    topk_ids: torch.Tensor,  # [T, top-k] int32 global expert ids, -1 for none
    topk_weights: torch.Tensor,  # [T, top-k] fp32
    # trtllm-gen MXFP8 layout ([up; gate]) with [E, rows, K / 32] uint8 128x4 atoms; with bufs built ckpt=True the
    # checkpoint layout ([gate; up] W13, plain W2) with [E, rows / 128, K / 128] fp32 power-of-two block scales
    w13: torch.Tensor,  # [E_local, 2 I, H] e4m3
    w13_scale: torch.Tensor,
    w2: torch.Tensor,  # [E_local, H, I] e4m3
    w2_scale: torch.Tensor,
    bufs: EPBuffers,
    *,
    weight_scale: float = 1.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    y = out if out is not None else torch.empty_like(x)
    bufs.module.run(
        x,
        topk_ids,
        topk_weights,
        float(weight_scale),
        w13.view(torch.uint8),
        w13_scale,
        w2.view(torch.uint8),
        w2_scale,
        bufs.rank,
        bufs.local,
        bufs.peer_bases,
        bufs.mc_base,
        bufs.epoch,
        bufs.workspace,
        y,
        bufs.sm_domain,
    )
    return y
