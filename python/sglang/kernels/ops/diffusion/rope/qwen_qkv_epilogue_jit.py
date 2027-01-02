from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def qwen_qkv_epilogue_module() -> Module:
    if not current_arch().is_sm_at_least(8):
        raise RuntimeError("qwen_qkv_epilogue requires NVIDIA CUDA SM80+")
    return load_jit(
        "qwen_qkv_epilogue_bf16",
        cuda_files=["diffusion/qwen_qkv_epilogue.cuh"],
        cuda_wrappers=[
            (
                "qwen_qkv_epilogue",
                "qwen_qkv_epilogue::QwenQKVEpilogueKernel::run",
            )
        ],
    )


def fused_qwen_qkv_epilogue(
    img_q: torch.Tensor,
    img_k: torch.Tensor,
    img_v: torch.Tensor,
    txt_q: torch.Tensor,
    txt_k: torch.Tensor,
    txt_v: torch.Tensor,
    img_q_weight: torch.Tensor,
    img_k_weight: torch.Tensor,
    txt_q_weight: torch.Tensor,
    txt_k_weight: torch.Tensor,
    img_cache: torch.Tensor,
    txt_cache: torch.Tensor,
    img_eps: float,
    txt_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse BF16 Q/K RMSNorm, RoPE, and joint [text, image] QKV buffer writes."""
    joint_shape = (1, txt_q.shape[1] + img_q.shape[1], img_q.shape[2], img_q.shape[3])
    joint_q = torch.empty(joint_shape, dtype=img_q.dtype, device=img_q.device)
    joint_k = torch.empty_like(joint_q)
    joint_v = torch.empty_like(joint_q)
    qwen_qkv_epilogue_module().qwen_qkv_epilogue(
        joint_q,
        joint_k,
        joint_v,
        img_q,
        img_k,
        img_v,
        txt_q,
        txt_k,
        txt_v,
        img_q_weight,
        img_k_weight,
        txt_q_weight,
        txt_k_weight,
        img_cache,
        txt_cache,
        img_eps,
        txt_eps,
    )
    return joint_q, joint_k, joint_v
