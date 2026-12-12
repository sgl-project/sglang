import torch


def build_compact_chain_tree(
    bonus_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
):
    """Build QLEN_ONLY metadata for a chain containing every draft step."""
    bs, depth = draft_tokens.shape
    width = depth + 1
    device = seq_lens.device
    steps = torch.arange(width, dtype=torch.int64, device=device)
    positions = (seq_lens[:, None] + steps).flatten()
    retrieve_index = torch.arange(bs * width, dtype=torch.int64, device=device).view(
        bs, width
    )
    # Child indices are local to each request. Only retrieve_index is global.
    next_token = torch.where(steps < depth, steps + 1, -1)
    retrieve_next_token = next_token.expand(bs, width).contiguous()
    retrieve_next_sibling = torch.full_like(retrieve_index, -1)
    causal_mask = steps[None, :] <= steps[:, None]
    tree_mask = causal_mask.expand(bs, width, width).flatten()
    tokens = torch.cat((bonus_tokens.unsqueeze(1), draft_tokens), dim=1).flatten()
    return (
        tree_mask,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        tokens,
    )
