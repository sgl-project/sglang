import torch

from sglang.srt.layers.dcp.layout import remap_dcp_sparse_indices


def remap_dcp_sparse_indices_npu(
    topk_indices: torch.Tensor, dcp_size: int, dcp_rank: int
) -> torch.Tensor:
    op = getattr(torch.ops.npu, "sgl_dcp_sparse_index_remap", None)
    if (
        op is not None
        and topk_indices.device.type == "npu"
        and topk_indices.dtype == torch.int32
        and topk_indices.ndim == 2
        and topk_indices.shape[1] == 2048
        and topk_indices.is_contiguous()
        and dcp_size in (2, 4)
        and 0 <= dcp_rank < dcp_size
    ):
        # The operator takes the ownership granularity, not the KV page size.
        return op(topk_indices, dcp_size, dcp_rank, 1)
    return remap_dcp_sparse_indices(topk_indices, dcp_size, dcp_rank)
