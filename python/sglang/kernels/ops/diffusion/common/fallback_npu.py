import torch
from sgl_kernel_npu.operators import rope as npu_rope_ops

NPU_ROTARY_MUL_MAX_NUM_HEADS = 1000
NPU_ROTARY_MUL_MAX_HEAD_SIZE = 896

_ROPE_NPU_MODULE = None
_ROPE_NPU_IMPORT_ATTEMPTED = False


def _get_rope_npu_module():
    global _ROPE_NPU_MODULE, _ROPE_NPU_IMPORT_ATTEMPTED
    if not _ROPE_NPU_IMPORT_ATTEMPTED:
        _ROPE_NPU_IMPORT_ATTEMPTED = True
        try:
            from sglang.kernels.ops.diffusion.rope import (
                rotary_npu_triton as _rope_npu_mod,
            )

            _ROPE_NPU_MODULE = _rope_npu_mod
        except ImportError:
            _ROPE_NPU_MODULE = None
    return _ROPE_NPU_MODULE


# TODO: remove this when triton ascend bug is fixed
def fuse_scale_shift_native(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    block_l: int = 128,
    block_c: int = 128,
):
    return x * (1 + scale) + shift


def apply_rotary_embedding_native(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = False
) -> torch.Tensor:
    use_npu_rotary_mul = (
        not interleaved
        and x.dim() == 3
        and cos.dim() == 2
        and x.shape[1] < NPU_ROTARY_MUL_MAX_NUM_HEADS
        and x.shape[2] < NPU_ROTARY_MUL_MAX_HEAD_SIZE
    )
    if not use_npu_rotary_mul:
        rope_npu = _get_rope_npu_module()
        if rope_npu is not None and rope_npu.can_use_rotary_embedding_npu(
            x, cos, sin, interleaved=interleaved
        ):
            return rope_npu.apply_rotary_embedding_npu(
                x, cos, sin, interleaved=interleaved
            )

    if interleaved and cos.shape[-1] == x.shape[-1]:
        cos = cos[..., ::2]
        sin = sin[..., ::2]
    cos = cos.unsqueeze(-2).to(x.dtype)
    sin = sin.unsqueeze(-2).to(x.dtype)

    if (
        cos.dim() == 3
        and x.dim() == 3
        and x.shape[1] < NPU_ROTARY_MUL_MAX_NUM_HEADS
        and x.shape[2] < NPU_ROTARY_MUL_MAX_HEAD_SIZE
        and not interleaved
    ):
        if cos.size(-1) * 2 == x.size(-1):
            cos = torch.cat([cos, cos], dim=-1)
            sin = torch.cat([sin, sin], dim=-1)
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        x = x.unsqueeze(0)
        x_embed = npu_rope_ops.rotary_mul(x, cos, sin)
        x_embed = x_embed.squeeze(0)
        return x_embed

    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return torch.stack((o1, o2), dim=-1).flatten(-2)
