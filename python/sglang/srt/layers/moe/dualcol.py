"""Experimental DualCol TP with native Humming indexed MXFP4 GEMMs.

FC1 partitions intermediate columns, while FC2 partitions output columns.
The model's existing output reduction assembles the final column contributions.
"""

import torch
import torch.distributed as dist
import triton
import triton.language as tl


class HummingProjection(torch.nn.Module):
    """Prepare a packed MXFP4 projection without changing its TP partition."""

    def __init__(self, weight, scale):
        super().__init__()
        from humming.layer import HummingLayer, HummingMethod

        if (
            weight.ndim != 3
            or weight.shape[0] == 0
            or weight.shape[1] == 0
            or weight.shape[1] % 8
            or weight.shape[2] == 0
            or weight.shape[2] * 2 % 32
        ):
            raise ValueError(
                "DualCol requires experts > 0, N divisible by 8 and K by 32"
            )
        if weight.dtype not in (torch.int8, torch.uint8) or scale.dtype not in (
            torch.uint8,
            torch.float8_e8m0fnu,
        ):
            raise TypeError("DualCol requires packed byte weights and E8M0 scales")
        if scale.shape != (*weight.shape[:2], weight.shape[2] // 16):
            raise ValueError("DualCol scale must have shape [experts, N, K / 32]")
        if not weight.is_cuda or scale.device != weight.device:
            raise ValueError("DualCol weights and scales must share a CUDA device")
        self.output_size = weight.shape[1]
        with torch.cuda.device(weight.device), torch.device(weight.device):
            self.layer = HummingLayer(
                shape_n=weight.shape[1],
                shape_k=weight.shape[2] * 2,
                num_experts=weight.shape[0],
                torch_dtype=torch.bfloat16,
                weight_config={
                    "dtype": "float4e2m1",
                    "scale_dtype": "float8e8m0",
                    "group_size": 32,
                },
                pad_n_to_multiple=256,
                pad_k_to_multiple=128,
            )
            self.layer.load_from_tensors(
                {
                    "weight": weight.contiguous().view(torch.int32),
                    "weight_scale": scale.contiguous().view(torch.float8_e8m0fnu),
                }
            )
            self.layer.transform()
            self.tuning = HummingMethod.get_default_tuning_configs(
                self.layer, gemm_type="indexed"
            )

    def forward(self, x, ids, *, routed=False, alignment_cache=None):
        from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
            moe_align_block_size,
        )

        if (
            x.ndim != 2
            or x.dtype != torch.bfloat16
            or x.shape[1] != self.layer.shape_k
            or ids.ndim != 2
            or ids.shape[1] == 0
            or x.shape[0] != (ids.numel() if routed else ids.shape[0])
        ):
            raise ValueError("DualCol requires matching BF16 activations and 2D routes")
        x, ids = x.contiguous(), ids.contiguous()
        output = x.new_zeros((ids.numel(), self.layer.shape_n))
        if not ids.numel():
            return output
        config = next(c for lo, hi, c in self.tuning if lo < ids.numel() <= hi)
        # This cache belongs to one MoE call: both projections use the same IDs.
        key = (config["block_shape"][0], self.layer.num_experts)
        alignment = None if alignment_cache is None else alignment_cache.get(key)
        if alignment is None:
            alignment = moe_align_block_size(
                topk_ids=ids,
                block_size=key[0],
                num_experts=key[1],
                ignore_invalid_expert=True,
            )
            if alignment_cache is not None:
                alignment_cache[key] = alignment
        sorted_ids, experts, count = alignment
        self.layer(
            x,
            outputs=output,
            sorted_ids=sorted_ids,
            expert_ids=experts,
            num_tokens_padded=count,
            valid_shape_m=ids.numel(),
            top_k=1 if routed else ids.shape[1],
            compute_config={"gemm_type": "indexed", "use_f16_accum": False},
            tuning_config=self.tuning,
        )
        return output


@triton.jit
def _act_kernel(
    X, Y, SIZE: tl.constexpr, N: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr
):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = ix // N, ix % N
    up = tl.load(X + row * (N * 2) + col, ix < SIZE, other=0).to(tl.float32)
    gate = tl.load(X + row * (N * 2) + col + N, ix < SIZE, other=0).to(tl.float32)
    if LIMIT is not None:
        up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
        gate = tl.minimum(gate, LIMIT)
    # Match the native activation's BF16 intermediate rounding before multiply.
    activated = (gate * tl.sigmoid(gate)).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + ix, up * activated, ix < SIZE)


def _activate(z, limit):
    output = torch.empty((z.shape[0], z.shape[1] // 2), device=z.device, dtype=z.dtype)
    if output.numel():
        _act_kernel[(triton.cdiv(output.numel(), 256),)](
            z, output, output.numel(), output.shape[1], limit, 256
        )
    return output


@triton.jit
def _combine_columns(
    X,
    W,
    Y,
    T: tl.constexpr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = ix // (H * WORLD), ix % (H * WORLD)
    owned = (col // H == RANK) & (row < T)
    value = tl.full((BLOCK,), 0, tl.float32)
    for route in range(TOPK):
        x = tl.load(X + (row * TOPK + route) * H + col % H, owned, other=0).to(
            tl.float32
        )
        w = tl.load(W + row * TOPK + route, owned, other=0).to(tl.float32)
        value += x * w
    tl.store(Y + ix, value, row < T)


@triton.jit
def _reorder_gather(
    X, Y, R: tl.constexpr, I: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr
):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = ix // (I * WORLD), ix % (I * WORLD)
    src = (col // I) * R * I + row * I + col % I
    value = tl.load(X + src, row < R, other=0)
    tl.store(Y + ix, value, row < R)


def _gather_activation(a, group, world):
    raw = torch.empty((world * a.shape[0], a.shape[1]), device=a.device, dtype=a.dtype)
    dist.all_gather_into_tensor(raw, a, group=group)
    output = torch.empty(
        (a.shape[0], world * a.shape[1]), device=a.device, dtype=a.dtype
    )
    _reorder_gather[(triton.cdiv(output.numel(), 256),)](
        raw, output, a.shape[0], a.shape[1], world, 256
    )
    return output


def dualcol_moe(x, ids, weights, projections, group, world, limit):
    """Return column contributions for the model's existing output All-reduce.

    Tokens and routing must be replicated across this TP group. No tail
    All-to-all is needed: each rank writes its own columns and zeros the rest.
    """
    output = x.new_empty((x.shape[0], projections[1].output_size * world))
    if not x.shape[0]:
        return output
    ids, weights = ids.contiguous(), weights.contiguous()
    alignments = {}
    z = projections[0](x, ids, alignment_cache=alignments)
    a = _activate(z, limit)
    if world > 1:
        a = _gather_activation(a, group, world)
    y = projections[1](a, ids, routed=True, alignment_cache=alignments)
    _combine_columns[(triton.cdiv(output.numel(), 256),)](
        y,
        weights,
        output,
        ids.shape[0],
        y.shape[-1],
        ids.shape[1],
        world,
        dist.get_rank(group) if world > 1 else 0,
        256,
    )
    return output
