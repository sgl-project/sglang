from typing import Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)


def make_name(name: str) -> str:
    return f"dpsk_v4_{name}"


@cache_once
def _jit_mask_topk_module():
    return load_jit(
        make_name("mask_topk"),
        cuda_files=["deepseek_v4/hash_topk.cuh"],
        cuda_wrappers=[("run", "MaskKernel::run")],
    )


@cache_once
def _jit_mask_topk_cast_to_i64_module():
    return load_jit(
        make_name("mask_topk_cast_to_i64"),
        cuda_files=["sail/mask_topk_ids_to_int64.cuh"],
        cuda_wrappers=[("run", "MaskCastInt64Kernel::run")],
    )


@cache_once
def _jit_hash_topk_module(dp_slots: bool = False):
    args = make_cpp_args(is_arch_support_pdl())
    target = (
        f"HashTopKKernel<{args}, true>::run_with_dp_rows"
        if dp_slots
        else f"HashTopKKernel<{args}>::run"
    )
    return load_jit(
        make_name("hash_topk_dp_slots" if dp_slots else "hash_topk"),
        *args,
        cuda_files=["deepseek_v4/hash_topk.cuh"],
        cuda_wrappers=[("hash_topk", target)],
    )


@cache_once
def _jit_mega_moe_pre_dispatch_module(
    quant_group_size: int,
    write_shared_sf: bool,
    copy_topk: bool = True,
    mask_padding: bool = False,
):
    args = make_cpp_args(
        quant_group_size,
        is_arch_support_pdl(),
        write_shared_sf,
        copy_topk,
        mask_padding,
    )
    return load_jit(
        make_name("mega_moe_pre_dispatch"),
        *args,
        cuda_files=["deepseek_v4/mega_moe_pre_dispatch.cuh"],
        cuda_wrappers=[("run", f"MegaMoEPreDispatchKernel<{args}>::run")],
    )


@cache_once
def _jit_silu_mul_quant_varlen_module(
    quant_group_size: int,
    scale_ue8m0: bool,
    swizzle: bool,
    apply_swiglu_limit: bool,
):
    args = make_cpp_args(
        quant_group_size,
        scale_ue8m0,
        swizzle,
        is_arch_support_pdl(),
        apply_swiglu_limit,
    )
    return load_jit(
        make_name("silu_mul_quant_varlen"),
        *args,
        cuda_files=["deepseek_v4/silu_and_mul_masked_post_quant.cuh"],
        cuda_wrappers=[("run", f"SiluAndMulMaskedPostQuantKernel<{args}>::run")],
        extra_cuda_cflags=["-use_fast_math"],
    )


def mask_topk_ids(topk_ids: torch.Tensor, num_token_non_padded: torch.Tensor):
    return _jit_mask_topk_module().run(topk_ids, num_token_non_padded)


def mask_topk_ids_to_int64(
    topk_ids: torch.Tensor, num_token_non_padded: torch.Tensor
) -> torch.Tensor:
    """Fuse the padding mask with the int32->int64 cast; the input is not modified."""
    out = torch.empty_like(topk_ids, dtype=torch.int64)
    if topk_ids.numel() == 0:
        return out
    _jit_mask_topk_cast_to_i64_module().run(topk_ids, out, num_token_non_padded)
    return out


def hash_topk(
    router_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: float = 1.0,
    scoring_func: str = "sqrtsoftplus",
    *,
    dp_live_rows: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert scoring_func == "sqrtsoftplus"
    if is_hip_runtime():
        if dp_live_rows is not None:
            raise ValueError("hash_topk DP slot masking requires CUDA")
        from sglang.kernels.ops.moe.triton_hash_topk import hash_topk_triton

        return hash_topk_triton(
            router_logits,
            input_ids,
            tid2eid,
            num_fused_shared_experts,
            routed_scaling_factor,
            scoring_func,
        )
    else:
        num_tokens = router_logits.size(0)
        topk_routed = tid2eid.size(1)
        topk_fused = topk_routed + num_fused_shared_experts
        topk_ids = torch.empty(
            (num_tokens, topk_fused), dtype=torch.int32, device=router_logits.device
        )
        topk_weights = torch.empty(
            (num_tokens, topk_fused), dtype=torch.float32, device=router_logits.device
        )
        if dp_live_rows is None:
            _jit_hash_topk_module().hash_topk(
                router_logits,
                input_ids,
                tid2eid,
                topk_weights,
                topk_ids,
                routed_scaling_factor,
            )
        else:
            _jit_hash_topk_module(dp_slots=True).hash_topk(
                router_logits,
                input_ids,
                tid2eid,
                topk_weights,
                topk_ids,
                routed_scaling_factor,
                dp_live_rows,
            )
        return topk_weights, topk_ids


def mega_moe_pre_dispatch(
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    buf_x: torch.Tensor,
    buf_x_sf: torch.Tensor,
    buf_topk_idx: torch.Tensor,
    buf_topk_weights: torch.Tensor,
    quant_group_size: int = 32,
    *,
    shared_x_sf: Optional[torch.Tensor] = None,
    shared_block_m: int = 0,
    copy_topk: bool = True,
    topk_weight_scale: float = 1.0,
    num_token_non_padded: Optional[torch.Tensor] = None,
) -> None:
    if x.shape[0] == 0 and x.stride(0) != x.shape[1]:
        x = x.new_empty(x.shape)
    # shared_block_m must match the consuming MoE's paged scale layout
    module = _jit_mega_moe_pre_dispatch_module(
        quant_group_size,
        shared_x_sf is not None,
        copy_topk,
        num_token_non_padded is not None,
    )
    module.run(
        x,
        topk_idx,
        topk_weights,
        buf_x,
        buf_x_sf,
        buf_topk_idx,
        buf_topk_weights,
        shared_x_sf,
        shared_block_m,
        topk_weight_scale,
        num_token_non_padded,
    )


def silu_and_mul_masked_post_quant(
    input: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
    quant_group_size: int,
    masked_m: torch.Tensor,
    scale_ue8m0: bool = False,
    topk: int = 8,
    transposed: bool = False,
    swiglu_limit: Optional[float] = None,
    swizzle: bool = False,
) -> None:
    apply_swiglu_limit = swiglu_limit is not None
    module = _jit_silu_mul_quant_varlen_module(
        quant_group_size, scale_ue8m0, swizzle, apply_swiglu_limit
    )
    module.run(
        input,
        output,
        output_scale,
        masked_m,
        topk,
        transposed,
        float(swiglu_limit) if apply_swiglu_limit else 0.0,
    )
