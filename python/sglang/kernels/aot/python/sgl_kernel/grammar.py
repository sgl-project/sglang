from typing import List, Optional, Union

import torch


def apply_token_bitmask_inplace_cuda(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    indices: Optional[Union[List[int], torch.Tensor]] = None,
) -> None:
    if isinstance(indices, list):
        indices = torch.tensor(indices, dtype=torch.int32, device=logits.device)
    if indices is not None:
        indices = indices.to(logits.device)
        num_rows = logits.shape[0]
        # Reject before launch: out-of-range batch indices previously hit the
        # kernel unchecked and caused an illegal memory access (-1) or were
        # silently accepted as a no-op (positive overflow).
        if ((indices < 0) | (indices >= num_rows)).any().item():
            raise ValueError(
                f"indices must be within [0, {num_rows}) for logits with "
                f"{num_rows} rows, got {indices.tolist()}"
            )
    torch.ops.sgl_kernel.apply_token_bitmask_inplace_cuda(logits, bitmask, indices)
