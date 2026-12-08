"""Bitwise check: CorrectorContext.verify_locs' one-launch path vs its torch ops.

    python check_domino_verify_locs_fused.py
"""

import types

import torch

from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
from sglang.srt.speculative.domino_corrector import CorrectorContext


def make_ctx(window: int, rows: int, dcp: int) -> CorrectorContext:
    ctx = CorrectorContext.__new__(CorrectorContext)
    pool = types.SimpleNamespace(maybe_get_custom_mem_pool=lambda: None)
    ctx.ring = DFlashDraftKVRing(
        rows_per_req=window,
        req_to_token_rows=rows,
        window_left=window - 1,
        dcp_size=dcp,
        dcp_rank=0,
        pool=pool,
        device=torch.device("cuda"),
    )
    return ctx


def main():
    g = torch.Generator(device="cuda").manual_seed(0)
    n = 0
    for window, dcp in ((256, 1), (7, 1), (16, 8)):
        ctx = make_ctx(window, 300, dcp)
        for bs in (1, 2, 13, 19, 24, 64):
            for block in (6, 8, 16):
                for pos_dtype in (torch.int64, torch.int32):
                    for len_dtype in (torch.int32, torch.int64):
                        req = torch.randint(0, 300, (bs,), generator=g, device="cuda")
                        pos = torch.randint(
                            0, 200_000, (bs, block), generator=g, device="cuda"
                        ).to(pos_dtype)
                        lens = torch.randint(
                            0, block + 1, (bs,), generator=g, device="cuda"
                        ).to(len_dtype)
                        assert ctx._fused_verify_locs(req, pos, lens)
                        got = ctx.verify_locs(req, pos, lens)
                        ctx._fused_verify_locs = lambda *a: False
                        ref = ctx.verify_locs(req, pos, lens)
                        del ctx._fused_verify_locs
                        assert got.dtype == ref.dtype and torch.equal(got, ref), (
                            window,
                            dcp,
                            bs,
                            block,
                        )
                        n += 1
    print(f"ALL PASS ({n} cases)")


if __name__ == "__main__":
    main()
