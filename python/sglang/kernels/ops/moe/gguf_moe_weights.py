"""Apply GGUF route weights without reading inactive expert outputs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _weighted_row(values, weight, expert_id, mask):
    active = tl.load(expert_id) >= 0
    x = tl.load(values, mask=active & mask, other=0).to(tl.float32)
    scale = tl.load(weight, mask=active, other=0).to(tl.float32)
    return (x * scale).to(values.dtype.element_ty)


@triton.jit(
    do_not_specialize=["weight_stride0", "weight_stride1", "id_stride0", "id_stride1"]
)
def _apply_gguf_moe_weights_kernel(
    outputs,
    weights,
    expert_ids,
    reduced,
    width: tl.constexpr,
    topk: tl.constexpr,
    weight_stride0,
    weight_stride1,
    id_stride0,
    id_stride1,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = columns < width
    if reduced is None:
        token = row // topk
        slot = row % topk
        values = outputs + row * width + columns
        weighted = _weighted_row(
            values,
            weights + token * weight_stride0 + slot * weight_stride1,
            expert_ids + token * id_stride0 + slot * id_stride1,
            mask,
        )
        tl.store(values, weighted, mask=mask)
    else:
        # Match the four FP32 accumulators in ATen's top-8 sum after
        # rounding each product to the expert output dtype.
        values = outputs + row * topk * width + columns
        weights += row * weight_stride0
        expert_ids += row * id_stride0
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in tl.static_range(4):
            pair = tl.zeros((BLOCK,), dtype=tl.float32)
            for j in tl.static_range(0, 8, 4):
                slot = i + j
                pair += _weighted_row(
                    values + slot * width,
                    weights + slot * weight_stride1,
                    expert_ids + slot * id_stride1,
                    mask,
                ).to(tl.float32)
            acc += pair
        tl.store(reduced + row * width + columns, acc, mask=mask)


def apply_gguf_moe_weights(
    outputs: torch.Tensor,
    weights: torch.Tensor,
    expert_ids: torch.Tensor,
    *,
    reduced: torch.Tensor | None = None,
) -> None:
    """Weight GGUF rows in place or sum eight weighted rows into ``reduced``.

    With a separate ``[tokens, hidden]`` destination, leave the expert rows
    unchanged and round each product to their dtype before summing.
    Inactive routes read neither outputs nor weights.
    """
    assert outputs.ndim == weights.ndim == expert_ids.ndim == 2
    assert outputs.is_contiguous()
    assert weights.shape == expert_ids.shape
    assert outputs.shape[0] == expert_ids.numel()
    assert outputs.device == weights.device == expert_ids.device
    assert outputs.dtype in (torch.float16, torch.bfloat16, torch.float32)
    assert weights.dtype in (torch.float16, torch.bfloat16, torch.float32)
    assert expert_ids.dtype in (torch.int32, torch.int64)
    if outputs.numel() == 0:
        return
    width = outputs.shape[1]
    if reduced is not None:
        assert weights.shape[1] == 8 and reduced.shape == (weights.shape[0], width)
        assert reduced.dtype == outputs.dtype and reduced.device == outputs.device
        assert reduced.is_contiguous()
        rows, block = weights.shape[0], 256
    else:
        rows, block = outputs.shape[0], min(1024, triton.next_power_of_2(width))
    _apply_gguf_moe_weights_kernel[(rows, triton.cdiv(width, block))](
        outputs,
        weights,
        expert_ids,
        reduced,
        width,
        weights.shape[1],
        weights.stride(0),
        weights.stride(1),
        expert_ids.stride(0),
        expert_ids.stride(1),
        BLOCK=block,
        enable_fp_fusion=False,
    )
