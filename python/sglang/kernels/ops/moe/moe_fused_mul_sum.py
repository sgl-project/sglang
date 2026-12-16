import torch
import triton
import triton.language as tl
from torch._subclasses.fake_tensor import FakeTensor

from sglang.srt.utils import get_device_capability


@triton.jit
def moe_fused_mul_sum_kernel(
    inputs_ptr,
    topk_weights_ptr,
    outputs_ptr,
    top_ids_ptr,
    expert_map_ptr,
    shared_ptr,
    num_tokens,
    stride_m,
    stride_shared_m,
    has_expert_map: tl.constexpr,
    has_topk_ids: tl.constexpr,
    top_k: tl.constexpr,
    size: tl.constexpr,
    routed_scaling_factor: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SHARED: tl.constexpr = False,
):
    # Flatten the grid so long prefills do not exceed CUDA's grid.y limit.
    pid = tl.program_id(0).to(tl.int64)
    num_k_blocks = tl.cdiv(size, BLOCK_K)
    pid_k = pid % num_k_blocks
    pid_m = pid // num_k_blocks

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    m_mask = offs_m < num_tokens
    k_mask = offs_k < size
    mask = m_mask[:, None] & k_mask[None, :]

    a_base = inputs_ptr + (offs_m * stride_m)[:, None] + offs_k[None, :]
    b_base = topk_weights_ptr + offs_m * top_k

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

    for n in tl.static_range(top_k):
        b_val = tl.load(b_base + n, mask=m_mask, other=0.0).to(tl.float32)
        if routed_scaling_factor != 1.0:
            b_val = b_val * routed_scaling_factor
        if has_expert_map:
            id_val = tl.load(top_ids_ptr + offs_m * top_k + n, mask=m_mask, other=-1)
            mapped_id = tl.load(
                expert_map_ptr + tl.maximum(id_val, 0),
                mask=m_mask & (id_val >= 0),
                other=-1,
            )
            expert_mask = mapped_id >= 0
            b_val = tl.where(expert_mask, b_val, 0.0)
            a_vec = tl.load(
                a_base + n * size,
                mask=mask & expert_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        elif has_topk_ids:
            id_val = tl.load(top_ids_ptr + offs_m * top_k + n, mask=m_mask, other=0)
            expert_mask = id_val >= 0
            b_val = tl.where(expert_mask, b_val, 0.0)
            a_vec = tl.load(
                a_base + n * size,
                mask=mask & expert_mask[:, None],
                other=0.0,
            ).to(tl.float32)
        else:
            a_vec = tl.load(
                a_base + n * size,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        acc += a_vec * b_val[:, None]

    out = acc.to(outputs_ptr.dtype.element_ty)
    if HAS_SHARED:
        # Round the routed sum to the output dtype first, then add in fp32 and
        # round again: bitwise ``routed += shared`` on the stored routed sum.
        shared = tl.load(
            shared_ptr + (offs_m * stride_shared_m)[:, None] + offs_k[None, :],
            mask=mask,
            other=0.0,
        )
        out = (out.to(tl.float32) + shared.to(tl.float32)).to(
            outputs_ptr.dtype.element_ty
        )
    out_ptrs = outputs_ptr + (offs_m * size)[:, None] + offs_k[None, :]
    tl.store(out_ptrs, out, mask=mask)


def _heuristic_config(
    num_tokens: int,
    top_k: int,
    size: int,
    element_size: int,
):
    is_fp32 = element_size > 2
    major, _ = get_device_capability()
    is_sm90_plus = major is not None and major >= 9
    is_sm80_before = major is None or major < 8

    if is_sm90_plus:
        # SM90/SM100+: prefer small tiles + many CTAs.
        if is_fp32:
            BLOCK_M = 1 if num_tokens <= 4 else 2
        else:
            if num_tokens <= 4:
                BLOCK_M = 1
            elif num_tokens <= 128:
                BLOCK_M = 2
            else:
                BLOCK_M = 4
    elif is_fp32:
        if num_tokens <= 4:
            BLOCK_M = 1
        elif num_tokens <= 32:
            BLOCK_M = 2
        elif num_tokens <= 128:
            BLOCK_M = 4
        else:
            BLOCK_M = 4
    else:
        if num_tokens <= 4:
            BLOCK_M = 1
        elif num_tokens <= 32:
            BLOCK_M = 2
        elif num_tokens <= 128:
            BLOCK_M = 4
        elif num_tokens <= 1024:
            BLOCK_M = 16
        else:
            BLOCK_M = 8

    if is_fp32:
        max_block_k = 256
    elif is_sm80_before or is_sm90_plus:
        max_block_k = 512
    else:
        max_block_k = 1024
    BLOCK_K = min(triton.next_power_of_2(size), max_block_k)
    BLOCK_K = max(BLOCK_K, 256)

    total = BLOCK_M * BLOCK_K
    if is_fp32:
        num_warps = max(8, min(16, total // 64))
    else:
        num_warps = max(4, min(16, total // 256))

    if is_sm80_before:
        num_warps = min(num_warps, 8)
        num_stages = 2
    elif is_sm90_plus:
        num_warps = min(num_warps, 8)
        num_stages = 4 if total <= 2048 else 2
    else:
        num_stages = 4 if total <= 2048 else 2

    return BLOCK_M, BLOCK_K, num_warps, num_stages


def moe_fused_mul_sum(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    outputs: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    routed_scaling_factor: float | None = None,
    is_ep: bool = False,
    shared: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Fused kernel for MoE (Mixture of Experts) to perform weighted summation
    of expert outputs.

    Args:
        inputs: The output from experts.
            Shape: (num_tokens, top_k, hidden_size).
        topk_weights: The weights assigned to each expert for each token.
            Shape: (num_tokens, top_k).
        outputs: Optional pre-allocated output tensor.
            Shape: (num_tokens, hidden_size).
        topk_ids: Optional indices of the top-k experts. Negative ids always
            skip the corresponding input load. Shape: (num_tokens, top_k).
        expert_map: Optional mapping for Expert Parallelism. A value < 0
            indicates an invalid token/expert pair that will be skipped.
        shared: Optional (num_tokens, hidden_size) tensor (e.g. the shared
            expert output) added to the weighted sum after it is rounded to
            the output dtype, exactly like a separate in-place add.

    Returns:
        The fused weighted sum of expert outputs.
        Shape: (num_tokens, hidden_size).
    """
    assert inputs.ndim == 3
    assert topk_weights.ndim == 2
    assert inputs.is_contiguous()
    assert topk_weights.is_contiguous()
    assert inputs.dtype in (torch.float32, torch.float16, torch.bfloat16)
    assert topk_weights.dtype in (torch.float32, torch.float16, torch.bfloat16)

    # Keep is_ep as a compatible host argument; route validity follows ids.
    num_tokens, top_k, size = inputs.shape
    output_shape = (num_tokens, size)
    if outputs is None:
        outputs = torch.empty(output_shape, dtype=inputs.dtype, device=inputs.device)

    assert outputs.shape == output_shape
    assert topk_weights.shape == (num_tokens, top_k)
    if shared is not None:
        assert shared.shape == output_shape and shared.stride(1) == 1

    if not isinstance(inputs, FakeTensor):
        BLOCK_M, BLOCK_K, num_warps, num_stages = _heuristic_config(
            num_tokens,
            top_k,
            size,
            inputs.element_size(),
        )
        grid = (triton.cdiv(size, BLOCK_K) * triton.cdiv(num_tokens, BLOCK_M),)
        moe_fused_mul_sum_kernel[grid](
            inputs,
            topk_weights,
            outputs,
            topk_ids,
            expert_map,
            shared,
            num_tokens,
            top_k * size,
            shared.stride(0) if shared is not None else 0,
            expert_map is not None,
            topk_ids is not None,
            top_k,
            size,
            1.0 if routed_scaling_factor is None else routed_scaling_factor,
            BLOCK_M,
            BLOCK_K,
            HAS_SHARED=shared is not None,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return outputs


@triton.jit
def _mul_sum_rows_store(
    inputs_ptr,
    topk_weights_ptr,
    top_ids_ptr,
    out_ptr,
    shared_ptr,
    offs_m,
    offs_r,
    offs_k,
    m_mask,
    mask,
    stride_m,
    top_k: tl.constexpr,
    size: tl.constexpr,
    routed_scaling_factor: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    # moe_fused_mul_sum_kernel's arithmetic (with topk_ids, no expert map) for rows
    # offs_m, stored at rows offs_r of out_ptr; shared_ptr rows are offs_r too.
    a_base = inputs_ptr + (offs_m * stride_m)[:, None] + offs_k[None, :]
    b_base = topk_weights_ptr + offs_m * top_k
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for n in tl.static_range(top_k):
        b_val = tl.load(b_base + n, mask=m_mask, other=0.0).to(tl.float32)
        if routed_scaling_factor != 1.0:
            b_val = b_val * routed_scaling_factor
        id_val = tl.load(top_ids_ptr + offs_m * top_k + n, mask=m_mask, other=0)
        expert_mask = id_val >= 0
        b_val = tl.where(expert_mask, b_val, 0.0)
        a_vec = tl.load(
            a_base + n * size, mask=mask & expert_mask[:, None], other=0.0
        ).to(tl.float32)
        acc += a_vec * b_val[:, None]
    out = acc.to(out_ptr.dtype.element_ty)
    if HAS_SHARED:
        shared = tl.load(
            shared_ptr + (offs_r * size)[:, None] + offs_k[None, :],
            mask=mask,
            other=0.0,
        )
        out = (out.to(tl.float32) + shared.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + (offs_r * size)[:, None] + offs_k[None, :], out, mask=mask)


@triton.jit(do_not_specialize=["rows", "rank"])
def _moe_fused_mul_sum_scatter_kernel(
    inputs_ptr,
    topk_weights_ptr,
    top_ids_ptr,
    out_ptrs,
    shared_ptrs,
    rows,
    rank,
    stride_m,
    top_k: tl.constexpr,
    size: tl.constexpr,
    routed_scaling_factor: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid = tl.program_id(1)
    # Consecutive programs take consecutive targets (own rows last), so every
    # target's writes are in flight at once.
    t = pid % WORLD
    m_block = (pid // WORLD).to(tl.int64)
    p = (rank + 1 + t) % WORLD
    offs_r = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_mask = offs_r < rows
    mask = m_mask[:, None] & (offs_k < size)[None, :]
    offs_m = p.to(tl.int64) * rows + offs_r
    for i in tl.static_range(WORLD):
        if p == i:
            _mul_sum_rows_store(
                inputs_ptr,
                topk_weights_ptr,
                top_ids_ptr,
                out_ptrs[i],
                shared_ptrs[i],
                offs_m,
                offs_r,
                offs_k,
                m_mask,
                mask,
                stride_m,
                top_k,
                size,
                routed_scaling_factor,
                BLOCK_M,
                BLOCK_K,
                HAS_SHARED,
            )


def moe_fused_mul_sum_scatter(
    inputs: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    rows: int,
    rank: int,
    outputs: list,
    shared: list | None = None,
    routed_scaling_factor: float | None = None,
) -> None:
    """moe_fused_mul_sum (with ``topk_ids``) of ``W = len(outputs)`` consecutive row
    blocks in one launch: the weighted sum of rows ``[p * rows, (p + 1) * rows)``,
    plus ``shared[p]`` as the ``shared=`` path adds it, goes to ``outputs[p]``
    ([rows, hidden] contiguous, e.g. a peer's symmetric slot). Bitwise
    ``moe_fused_mul_sum(inputs[p * rows:(p + 1) * rows], ..., outputs=outputs[p],
    shared=shared[p])`` for every p: the per-row arithmetic does not depend on the
    tiling."""
    assert inputs.ndim == 3 and inputs.is_contiguous() and topk_weights.is_contiguous()
    num_tokens, top_k, size = inputs.shape
    world = len(outputs)
    assert num_tokens == world * rows and topk_weights.shape == (num_tokens, top_k)
    assert topk_ids.shape == (num_tokens, top_k) and topk_ids.is_contiguous()
    for out in outputs:
        assert out.shape == (rows, size) and out.is_contiguous()
        assert out.dtype == inputs.dtype
    if shared is not None:
        assert len(shared) == world
        for sh in shared:
            assert sh.shape == (rows, size) and sh.is_contiguous()
    if rows == 0 or isinstance(inputs, FakeTensor):
        return
    BLOCK_M, BLOCK_K, num_warps, num_stages = _heuristic_config(
        rows, top_k, size, inputs.element_size()
    )
    grid = (triton.cdiv(size, BLOCK_K), world * triton.cdiv(rows, BLOCK_M))
    _moe_fused_mul_sum_scatter_kernel[grid](
        inputs,
        topk_weights,
        topk_ids,
        tuple(outputs),
        tuple(shared) if shared is not None else tuple(outputs),
        rows,
        rank,
        top_k * size,
        top_k,
        size,
        1.0 if routed_scaling_factor is None else routed_scaling_factor,
        world,
        BLOCK_M,
        BLOCK_K,
        HAS_SHARED=shared is not None,
        num_warps=num_warps,
        num_stages=num_stages,
    )
