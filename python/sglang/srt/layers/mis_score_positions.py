import torch


def mis_score_positions(
    delimiter_indices: list[torch.Tensor],
    seq_lens: list[int] | None,
) -> torch.Tensor:
    """Return CPU rows preceding the delimiters, in request and item order."""
    if seq_lens is None:
        return delimiter_indices[0] - 1
    offset = 0
    positions = []
    for seq_len, indices in zip(seq_lens, delimiter_indices, strict=True):
        if len(indices):
            # The first row can be -1 for an empty query; callers keep that
            # row because the score result pipeline discards it only later.
            positions.append(indices + (offset - 1))
        offset += seq_len
    return torch.cat(positions)
