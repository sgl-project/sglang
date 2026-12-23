"""Request-owned FP8 cache for the AMD M3.1 DSpark draft.

The physical layout follows ATOM's spec_decode/draft_window.py, commit
fce1aa5f. Each request owns 33 pages, independent of target KV radix IDs.
The 4096-token prefix, 16-token read alignment and two 7-token lookaheads
fit in 4224 rows. Position zero always starts at the first row of the slot.
The draft's floor limits which rows may be read, never their addresses.
"""

import torch

from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing

PAGE = 128
WINDOW = 4096
GAMMA = 7
RING_PAGES = (WINDOW + 16 + 2 * GAMMA + PAGE - 1) // PAGE
ROWS = RING_PAGES * PAGE


def validate_draft(config, *, page_size, verify_width):
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_attention_sliding_window_size,
        get_dflash_layer_types,
    )

    layers = get_dflash_layer_types(config)
    if not (
        getattr(config, "architectures", None) == ["DSparkMiniMaxDraftModel"]
        and layers
        and all(layer == "sliding_attention" for layer in layers)
        and get_dflash_attention_sliding_window_size(config) == WINDOW - 1
        and page_size == PAGE
        and verify_width == GAMMA + 1
    ):
        raise ValueError(
            "The M3.1 DSpark ring requires all sliding-window 4096 draft layers, "
            "page size 128 and DSpark-7."
        )


class M31DraftRing(DFlashDraftKVRing):
    def __init__(self, *, pool, num_slots, device):
        if pool.page_size != PAGE or pool.size < num_slots * ROWS:
            raise ValueError("M3.1 DSpark ring pool cannot cover all request slots")
        super().__init__(
            pool=pool,
            req_to_token_rows=num_slots,
            device=device,
            rows_per_req=ROWS,
            window_left=WINDOW - 1,
            page_size=PAGE,
            dcp_size=1,
            dcp_rank=0,
        )

    def record_prefill(self, reqs, prefix_lens, req_generation):
        # Slots retain their floor across all chunks in one allocation. Only a
        # restored state at this exact prefix boundary owns any earlier KV.
        floors = [
            0 if length > 0 and getattr(req, "m31_draft_restore_tokens", 0) == length
            else length
            for req, length in zip(reqs, prefix_lens, strict=True)
        ]
        self.record_floors(reqs, floors, req_generation)

    def locs(self, req_pool_indices, positions):
        slots = req_pool_indices.to(torch.int64)
        locs = PAGE + slots * ROWS + positions.to(torch.int64).remainder(ROWS)
        return torch.where(slots >= 0, locs, 0)

    def block_locs(self, req_pool_indices, positions, block_size):
        return self.locs(
            req_pool_indices.reshape(-1, 1), positions.reshape(-1, block_size)
        ).flatten()

    def fill_indices(self, slots, starts, lengths, indptr, out, width):
        from sglang.srt.layers.attention.m31_window_fill import fill_ring_indices

        fill_ring_indices(
            slots, starts, lengths, indptr, out, width, PAGE, ROWS
        )
