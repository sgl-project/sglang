"""gfx950 FP8 block-scale MoE gate/up stage for prefill batches (GLM-5.3-Flash FP8: hidden 4096, per-rank intermediate
512 at TP4, top-8 plus the fused shared expert), in front of the down stage of down_prefill_gfx950.

aiter still sorts the routes and quantizes the input. In place of its gate/up kernel, which writes a bf16 intermediate,
and of the launch that quantizes it, two HIP kernels run (source `up_prefill.hip` next to this file, compiled with
hipcc):
  up_groups : lists the sorted 64-row blocks in runs of up to four of one expert, one queue per XCD.
  up_gemm   : one persistent workgroup per CU takes tiles from the queues until they are empty: FP8 MFMA on operands
              that DMA brings to LDS, gated SiLU with aiter's clamp, FP8 quantization per 128 columns.
The intermediate is quantized from the fp32 product instead of from its bf16 rounding.
"""

from __future__ import annotations

import os

import torch

from sglang.kernels.jit.utils.hipcc import (
    kernel_args,
    load_gfx950_kernels,
    persistent_workers,
)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "up_prefill.hip")
DIM, INTER, SLOTS, BLOCK_M = 4096, 512, 9, 64
# up_prefill.hip: its experts and blocks at most, and the ints of its scratch list for them
MAX_EXPERTS, MAX_BLOCKS, LIST_INTS = 512, 4096, 2048


def load():
    return load_gfx950_kernels(_SRC, "up_groups", "up_gemm", asm_reads_sgprs=True)


def up_prefill(
    hidden_states,
    w13,
    w13_scale,
    a1_scale,
    topk_weights,
    topk_ids,
    activation,
    extra: dict,
):
    """The operands of the down stage as aiter lays them out: (intermediate, its scales, sorted ids, sorted weights,
    sorted expert ids, valid counts). The kernels take up to 512 gated SiLU experts with a clamp and an input without a
    scale of its own; None for others or if they cannot be built. Call only after down_prefill_supported(), which
    checks the clamp and the shapes and layouts that both stages share."""
    from aiter import ActivationType
    from aiter.fused_moe import moe_sorting
    from aiter.ops.flydsl.moe_common import GateMode
    from aiter.ops.quant import per_group_quant_hip

    experts = w13.shape[0]
    if (
        w13.shape != (experts, 2 * INTER, DIM)
        or experts > MAX_EXPERTS
        or a1_scale is not None
        or activation != ActivationType.Silu
        or extra.get("gate_mode", GateMode.SEPARATED.value) != GateMode.SEPARATED.value
    ):
        return None
    kernels = load()
    if kernels is None:
        return None
    up_groups, up_gemm = kernels
    tok, device = hidden_states.shape[0], hidden_states.device
    sid, swt, seid, nvalid, _ = moe_sorting(
        topk_ids,
        topk_weights,
        experts,
        DIM,
        torch.bfloat16,
        BLOCK_M,
        dispatch_policy=extra.get("moe_sorting_dispatch_policy", 0),
        accumulate=False,  # the down stage writes its output once: nothing to zero
    )
    assert seid.numel() <= MAX_BLOCKS
    a1, a1_scale = per_group_quant_hip(
        hidden_states, quant_dtype=torch.float8_e4m3fn, group_size=128
    )
    a2 = torch.empty(tok * SLOTS, INTER, dtype=torch.float8_e4m3fn, device=device)
    a2_scale = torch.empty(
        tok * SLOTS, INTER // 128, dtype=torch.float32, device=device
    )
    tiles = torch.empty(LIST_INTS, dtype=torch.int32, device=device)
    args = kernel_args(
        a1,
        a1_scale,
        w13,
        w13_scale,
        sid,
        seid,
        nvalid,
        tiles,
        a2,
        a2_scale,
        tok,
        seid.numel(),
        float(extra["swiglu_limit"]),
        0,
    )
    stream = torch.cuda.current_stream().cuda_stream
    up_groups.launch(1, args, stream, block=512)
    up_gemm.launch(persistent_workers(), args, stream, block=512)
    return a2, a2_scale, sid, swt, seid, nvalid
