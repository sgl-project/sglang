"""Single-rank gfx950 parity for the 4K DSpark draft's two index producers.

Submit with rx-slurm-v2 as a standalone GPU kernel test after integration.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.m31_window_fill import fill_draft_verify_metadata
from sglang.srt.speculative.dspark_components.m31_draft_ring import M31DraftRing, ROWS


@unittest.skipUnless(torch.version.hip is not None, "ROCm kernel")
class TestDraftRingMetadata(unittest.TestCase):
    def test_window_ids(self):
        pool = SimpleNamespace(
            page_size=128, size=258 * ROWS, maybe_get_custom_mem_pool=lambda: None
        )
        ring = M31DraftRing(pool=pool, num_slots=258, device="cuda")
        for bs in (1, 3, 8, 32, 65, 128, 256):
            slots = torch.arange(bs, 0, -1, device="cuda", dtype=torch.int64)
            lengths = torch.tensor(
                [1048573, 0, 3, 4095, 4096, 4223, 4224, 4225, 8828, 69217],
                device="cuda",
                dtype=torch.int32,
            ).repeat(26)[:bs]
            ring.min_pos[slots] = torch.where(
                slots % 3 == 2, (lengths - 121).clamp_min(0), 0
            )
            for width in (4095, 4096):
                n = ring.relative_seq_lens(slots, lengths).clamp_max(width)
                first = lengths - n
                ptr = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
                ptr[1:] = n.cumsum(0)
                indices = torch.full((bs * width,), -1, device="cuda", dtype=torch.int64)
                ring.fill_indices(slots, first, n, ptr, indices, width)
                cols = torch.arange(width, device="cuda")[None, :]
                expect = 128 + slots[:, None] * ROWS + (first[:, None] + cols) % ROWS
                expect = expect[cols < n[:, None]]
                torch.testing.assert_close(indices[: expect.numel()], expect)
                self.assertTrue(torch.all(indices[expect.numel() :] == -1))
                if width == 4096 or bs > 128:
                    continue
                fused = torch.full_like(indices, -1)
                wptr, offsets = torch.empty_like(ptr), torch.empty_like(n)
                fill_draft_verify_metadata(
                    bs=bs,
                    seq_lens=lengths,
                    req_pool_indices=slots,
                    # No target read is allowed in the ring specialization.
                    req_to_token=torch.zeros((1, 1), device="cuda", dtype=torch.int32),
                    num_tokens_per_req=7,
                    qo_indptr=ptr.long(),
                    kv_indptr=torch.empty_like(ptr),
                    mask_indptr=ptr.long(),
                    window_size=width,
                    window_kv_indptr=wptr,
                    window_kv_indices=fused,
                    window_kv_offsets=offsets,
                    ring=ring,
                )
                torch.testing.assert_close(wptr, ptr)
                torch.testing.assert_close(offsets, first)
                torch.testing.assert_close(fused, indices)


if __name__ == "__main__":
    unittest.main()
