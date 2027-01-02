from typing import List, Optional, Sequence

import torch


def relabel_to_current_placement(
    new_p2l: torch.Tensor,
    old_p2l: torch.Tensor,
    num_local_physical_experts: int,
    movable_ranks: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Place each rank's expert set from ``new_p2l`` on the rank and slots that already
    hold most of it in ``old_p2l``. Every set and its load are unchanged, so balance is
    exactly that of ``new_p2l``; only the weights that must move are transferred.

    ``movable_ranks`` limits the permutation, e.g. to active ranks, so a slice the
    algorithm reserved for an inactive rank stays where it is.
    """
    from scipy.optimize import linear_sum_assignment

    if new_p2l.shape != old_p2l.shape:
        return new_p2l
    num_layers, num_physical = new_p2l.shape
    num_local = num_local_physical_experts
    num_ranks = num_physical // num_local
    if num_ranks * num_local != num_physical:
        return new_p2l
    ranks = list(range(num_ranks)) if movable_ranks is None else list(movable_ranks)

    new = new_p2l.cpu().view(num_layers, num_ranks, num_local)
    old = old_p2l.cpu().view(num_layers, num_ranks, num_local)
    num_logical = int(max(new.max().item(), old.max().item())) + 1
    new_sets = _presence(new[:, ranks], num_logical)
    old_sets = _presence(old[:, ranks], num_logical)
    overlap = torch.einsum("lpe,lre->lpr", new_sets, old_sets).numpy()

    out = new.clone()
    for layer in range(num_layers):
        packs, targets = linear_sum_assignment(overlap[layer], maximize=True)
        for pack, target in zip(packs.tolist(), targets.tolist()):
            rank = ranks[target]
            out[layer, rank] = torch.tensor(
                _align_slots(
                    new[layer, ranks[pack]].tolist(), old[layer, rank].tolist()
                ),
                dtype=new.dtype,
            )
    return out.view(num_layers, num_physical).to(new_p2l.device)


def _presence(p2l: torch.Tensor, num_logical: int) -> torch.Tensor:
    """[layers, ranks, num_logical] 1.0 where the rank holds the logical."""
    out = torch.zeros(*p2l.shape[:2], num_logical, dtype=torch.float32)
    valid = p2l >= 0
    out.scatter_add_(2, p2l.clamp(min=0), valid.float())
    return out.clamp_(max=1.0)


def _align_slots(pack: List[int], held: List[int]) -> List[int]:
    """Order ``pack`` so a logical sits in a slot that already holds it."""
    out: List[Optional[int]] = [None] * len(held)
    pending = list(pack)
    for slot, logical in enumerate(held):
        if logical in pending:
            out[slot] = logical
            pending.remove(logical)
    rest = iter(pending)
    return [next(rest) if x is None else x for x in out]
