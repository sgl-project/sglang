# SPDX-License-Identifier: Apache-2.0
"""Column-sharded FP32 routing for Ling target verification on SM90 TP8."""

import logging

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.fused_op import get_fused_op_backend
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.configs.ling import resolve_ling_sparse_config
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    _all_gather_kernel_inner,
)
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.moe import is_tbo_enabled
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel, get_spec

logger = logging.getLogger(__name__)

# Static DSpark with 40 or 42 requests and six verify positions per request.
_VERIFY_ROWS = (240, 252)


class LingVerifyRouter:
    """Share one multicast workspace across sequential MoE gates."""

    def __init__(self, group: dist.ProcessGroup, rank: int, device: torch.device):
        self.rank = rank
        with torch.inference_mode(False), torch.no_grad():
            self.buffer = symm.empty(
                (max(_VERIFY_ROWS), 512), dtype=torch.float32, device=device
            )
        self.handle = symm.rendezvous(self.buffer, group=group)
        if not self.handle.multicast_ptr or self.handle.rank != rank:
            raise RuntimeError("Ling verify router requires TP8 NVLS in rank order")

    @staticmethod
    def supports(x: torch.Tensor, batch) -> bool:
        return (
            batch is not None
            and batch.forward_mode.is_target_verify()
            and x.shape[0] in _VERIFY_ROWS
            and not batch.can_run_tbo
        )

    def project(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        rows = x.shape[0]
        start = self.rank * 64
        shard = F.linear(x.float(), weight[start : start + 64])
        # The 16-byte multimem store moves four FP32 logits per thread.
        _all_gather_kernel_inner[(12,)](
            shard,
            self.handle.multicast_ptr,
            self.handle.signal_pad_ptrs_dev,
            rows,
            start,
            LOCAL_HIDDEN=64,
            TOTAL_HIDDEN=512,
            BLOCK_SIZE=256,
            NUMEL_PER_THREAD=4,
            RANK=self.rank,
            WORLD_SIZE=8,
            SKIP_ENTRY_SYNC=0,
            num_warps=8,
        )
        # Consumers can retain logits beyond the next collective.
        return self.buffer[:rows].clone()

    def matches_full(self, group: dist.ProcessGroup, weight: torch.Tensor) -> bool:
        # cuBLAS can pick a different split-K reduction tree for a narrower GEMM.
        gen = torch.Generator(device=weight.device).manual_seed(42)
        good = torch.ones((), dtype=torch.int32, device=weight.device)
        for rows in _VERIFY_ROWS:
            x = torch.randn(
                (rows, 4096), device=weight.device, dtype=torch.bfloat16, generator=gen
            )
            reference = F.linear(x.float(), weight)
            good.mul_(torch.all(reference == self.project(x, weight)))
        dist.all_reduce(good, op=dist.ReduceOp.MIN, group=group)
        return bool(good.item())


def configure_verify_router(model, x: torch.Tensor, batch) -> None:
    from sglang.srt.models.bailing_moe_v3 import BailingMoE, BailingMoEGate

    p = get_parallel()
    if (
        model.num_layers != 72
        or resolve_ling_sparse_config(model.config) is None
        or get_spec().speculative_algorithm != "DSPARK"
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.shape[-1] != 4096
        or not current_arch().is_sm(9, 0)
        or torch.cuda.is_current_stream_capturing()
        or torch.backends.cuda.matmul.allow_tf32
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or get_fused_op_backend() is not None
        or is_batch_invariant_mode_enabled()
        or get_lora().enable_lora
        or get_exec().deterministic.enable_deterministic_inference
        or get_exec().offload.cpu_offload_gb > 0
        or get_exec().offload.offload_group_size > 0
        or get_exec().comm.enable_quant_communications
        or get_exec().moe.enable_eplb
        or get_exec().moe.ep_num_redundant_experts
        or get_exec().features.enable_return_routed_experts
        or get_exec().moe.expert_distribution_recorder_mode is not None
        or p.nnodes != 1
        or p.tp_size != 8
        or p.pp_size != 1
        or p.moe_ep_size != 1
        or p.moe_tp_size != 8
        or p.attn_tp_size != 8
        or p.attn_cp_size != 1
        or p.dwdp_size != 1
        or p.dcp_enabled
        or is_dp_attention_enabled()
        or not p.tp_group.ranks == p.attn_tp_group.ranks == p.moe_tp_group.ranks
        or batch.can_run_tbo
        or is_tbo_enabled()
    ):
        return
    layers = [layer.mlp for layer in model.layers if type(layer.mlp) is BailingMoE]
    if len(layers) != 68 or any(
        m.multi_gate
        or m._enable_a2a_moe
        or type(m.gate) is not BailingMoEGate
        or m.gate.weight.shape != (512, 4096)
        or m.gate.weight.dtype != torch.float32
        or not m.gate.weight.is_contiguous()
        or m.gate._forward_hooks
        or m.gate._forward_pre_hooks
        or "forward" in vars(m.gate)
        for m in layers
    ):
        return
    group = p.tp_group.device_group
    router = LingVerifyRouter(group, p.tp_rank, x.device)
    if not router.matches_full(group, layers[0].gate.weight):
        logger.warning("Ling verify router disabled after FP32 comparison")
        return
    for layer in layers:
        layer._verify_router = router
    logger.info("Ling TP8 column router enabled for %s rows", _VERIFY_ROWS)
