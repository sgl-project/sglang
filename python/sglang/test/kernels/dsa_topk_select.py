"""Shared oracle for the DSA decode top-2048 + page_table_1 transform."""

import torch

TOPK = 2048


def slot_table(rows: int, width: int, seed: int) -> torch.Tensor:
    """Row-distinct slot tables, so a slot names its row and position."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    perm = torch.randperm(rows * width, device="cuda", generator=g)
    return perm.to(torch.int32).view(rows, width)


def assert_topk_set(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Every key above the 2048th largest value, then keys equal to it up to
    2048; rows up to 2048 long exactly their positions; -1 after."""
    slots = page_table.reshape(-1).long()
    # a slot's index in the table, and -1 (the last entry) for any other
    inverse = torch.full((int(slots.max()) + 2,), -1, device=slots.device)
    inverse[slots] = torch.arange(slots.numel(), device=slots.device)
    width = page_table.shape[1]
    for r, n in enumerate(lengths.tolist()):
        k = min(TOPK, n)
        got = out[r]
        assert bool((got[k:] == -1).all()), f"row {r}: padding"
        idx = got[:k].long()
        flat = inverse[torch.where((idx >= 0) & (idx < inverse.numel()), idx, -1)]
        assert bool((flat // width == r).all()), f"row {r}: table row"
        pos = flat % width
        assert int(pos.unique().numel()) == k, f"row {r}: repeats"
        assert bool((pos < n).all()), f"row {r}: past its length"
        if n <= TOPK:
            continue
        row = logits[r, :n]
        kth = torch.topk(row, TOPK).values[-1]
        sel = row[pos]
        assert bool((sel >= kth).all()), f"row {r}: below the 2048th"
        assert int((sel > kth).sum()) == int((row > kth).sum()), (
            f"row {r}: a larger key"
        )
