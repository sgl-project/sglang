import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _fast_shear_module(rel_extent: int):
    return load_jit(
        "inkling2_shearing_bias_fast_v2",
        str(rel_extent),
        cuda_files=["inkling2/shearing_bias_fast.cuh"],
        cuda_wrappers=[("run", f"sglang::inkling2_shearing_bias_fast::run<{rel_extent}>")],
    )


def fast_shearing_bias_varlen(
    rel_bias: torch.Tensor,
    bias: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None,
    seqused_k: torch.Tensor | None,
    max_seqlen_k: int,
    has_window_left: bool,
) -> bool:
    rel_extent = rel_bias.shape[-1]
    if not (
        rel_bias.is_cuda
        and rel_bias.dtype == torch.bfloat16
        and bias.dtype == torch.bfloat16
        and rel_bias.is_contiguous()
        and bias.is_contiguous()
        and rel_extent % 256 == 0
        and rel_extent >= 256
        and cu_seqlens_q.dtype == torch.int32
        and (cu_seqlens_k is None or cu_seqlens_k.dtype == torch.int32)
        and (seqused_k is None or seqused_k.dtype == torch.int32)
    ):
        return False
    total_q, num_heads, _ = rel_bias.shape
    batch_size = cu_seqlens_q.shape[0] - 1
    if total_q == 0 or batch_size <= 0:
        return True
    _fast_shear_module(rel_extent).run(
        rel_bias,
        bias,
        cu_seqlens_q.data_ptr(),
        0 if cu_seqlens_k is None else cu_seqlens_k.data_ptr(),
        0 if seqused_k is None else seqused_k.data_ptr(),
        batch_size,
        total_q,
        num_heads,
        int(max_seqlen_k),
        1 if has_window_left else 0,
    )
    return True
