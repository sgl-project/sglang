"""``fill_draft_verify_metadata``: one-launch DFlash draft verify attention
metadata against the per-request reference."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.dflash_draft_verify_metadata import (
    fill_draft_verify_metadata,
)
from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

DEV = "cuda"
L = 8  # tokens per verify step


class TestDFlashDraftVerifyMetadata(CustomTestCase):
    def test_window_only_metadata(self):
        # MiniMax DSpark packs only the last 4095 prefix tokens. The full
        # prefix lengths still index the masks and include empty prompts.
        seq = torch.tensor(
            [0, 1, 4094, 4095, 4096, 8193], device=DEV, dtype=torch.int32
        )
        bs = seq.numel()
        slots = torch.arange(bs * 8193, dtype=torch.int32, device=DEV).view(bs, -1)
        ids = torch.arange(bs - 1, -1, -1, device=DEV)
        qo = torch.empty(bs + 1, dtype=torch.int64, device=DEV)
        full = torch.empty(bs + 1, dtype=torch.int32, device=DEV)
        mask = torch.empty_like(qo)
        offsets = torch.empty_like(seq)
        indptr = torch.empty_like(full)
        indices = torch.full((bs * 4095,), -1, dtype=torch.int64, device=DEV)
        lens = seq.clamp(max=4095)

        def prefix(x):
            return torch.nn.functional.pad(x.long().cumsum(0), (1, 0))

        for length in (3, 7):
            fill_draft_verify_metadata(
                bs=bs,
                seq_lens=seq,
                req_pool_indices=ids,
                req_to_token=slots,
                num_tokens_per_req=length,
                qo_indptr=qo,
                kv_indptr=full,
                kv_indices=None,
                mask_indptr=mask,
                window_size=4095,
                window_kv_indptr=indptr,
                window_kv_indices=indices,
                window_kv_offsets=offsets,
            )
            expected = torch.cat(
                [slots[ids[b], seq[b] - lens[b] : seq[b]] for b in range(bs)]
            )
            torch.testing.assert_close(qo, torch.arange(bs + 1, device=DEV) * length)
            torch.testing.assert_close(full.long(), prefix(seq))
            torch.testing.assert_close(mask, prefix((seq + length) * length))
            torch.testing.assert_close(indptr.long(), prefix(lens))
            torch.testing.assert_close(offsets, seq - lens)
            torch.testing.assert_close(indices[: expected.numel()], expected.long())
            self.assertEqual(indices[expected.numel()].item(), -1)

    def test_paged_ring_window(self):
        # The kernel and the ring's own window indices name the same rows.
        window = 4095
        ring = DFlashDraftKVRing(
            rows_per_req=34 * 128,
            dcp_size=1,
            req_to_token_rows=258,
            device=DEV,
            window_left=window,
            dcp_rank=0,
            pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
            page_size=128,
        )
        for bs in (1, 3, 8, 65, 128):
            slots = torch.arange(bs, 0, -1, device=DEV)
            seq = torch.tensor(
                [1048573, 0, 3, 4095, 4096, 4352, 4353, 8828, 69217],
                device=DEV,
                dtype=torch.int32,
            ).repeat(15)[:bs]
            # From position 0, just behind the end, and another request's floor.
            floors = torch.stack([seq * 0, (seq - 121).clamp_min(0), seq + 5])
            ring.min_pos[slots] = floors.gather(0, (slots % 3)[None])[0]
            qo = torch.empty(bs + 1, dtype=torch.int64, device=DEV)
            full = torch.empty(bs + 1, dtype=torch.int32, device=DEV)
            indptr, offsets = torch.empty_like(full), torch.empty_like(seq)
            indices = torch.full((bs * window + 1,), -1, device=DEV)
            fill_draft_verify_metadata(
                bs=bs,
                seq_lens=seq,
                req_pool_indices=slots,
                # Too small to read: ring rows come from the slot alone.
                req_to_token=torch.zeros((1, 1), device=DEV, dtype=torch.int32),
                num_tokens_per_req=7,
                qo_indptr=qo,
                kv_indptr=full,
                kv_indices=None,
                mask_indptr=torch.empty_like(qo),
                window_size=window,
                window_kv_indptr=indptr,
                window_kv_indices=indices,
                window_kv_offsets=offsets,
                ring=ring,
            )
            want_ptr, want, first = ring.window_indices(slots, seq, window)
            torch.testing.assert_close(indptr, want_ptr)
            torch.testing.assert_close(offsets, first)
            torch.testing.assert_close(indices[: want.numel()], want)
            self.assertEqual(indices[want.numel()].item(), -1)

    def test_matches_reference(self):
        torch.manual_seed(0)
        r2t = torch.randint(0, 10**6, (70, 9000), device=DEV, dtype=torch.int32)

        def filled(n, dtype):
            return torch.full((n,), -7, dtype=dtype, device=DEV)

        def cumsum0(x):
            out = torch.zeros(x.numel() + 1, dtype=torch.int64, device=DEV)
            out[1:] = torch.cumsum(x, 0)
            return out

        for bs in (1, 2, 5, 8, 16, 64):
            for window in (4096, 0):
                seq = torch.randint(1, 8900, (bs,), device=DEV, dtype=torch.int32)
                seq[0] = 4160 if bs > 1 else 4100
                rpi = torch.randperm(70, device=DEV)[:bs]
                qo, mip = filled(bs + 2, torch.int64), filled(bs + 2, torch.int64)
                kvp, wp = filled(bs + 2, torch.int32), filled(bs + 2, torch.int32)
                kvi, wi = filled(bs * 9000, torch.int64), filled(bs * 9000, torch.int64)
                wo = filled(bs + 1, torch.int32)
                fill_draft_verify_metadata(
                    bs=bs, seq_lens=seq, req_pool_indices=rpi, req_to_token=r2t,
                    num_tokens_per_req=L, qo_indptr=qo, kv_indptr=kvp,
                    kv_indices=kvi, mask_indptr=mip, window_size=window or None,
                    window_kv_indptr=wp, window_kv_indices=wi, window_kv_offsets=wo,
                )  # fmt: skip
                s64 = seq.long()
                ref_kvi = torch.cat([r2t[rpi[b], : seq[b]].long() for b in range(bs)])
                self.assertTrue(
                    torch.equal(
                        qo[: bs + 1], torch.arange(0, (bs + 1) * L, L, device=DEV)
                    )
                )
                self.assertTrue(torch.equal(kvp[: bs + 1].long(), cumsum0(s64)))
                self.assertTrue(torch.equal(kvi[: ref_kvi.numel()], ref_kvi))
                self.assertEqual(int(kvi[ref_kvi.numel()]), -7)
                self.assertTrue(torch.equal(mip[: bs + 1], cumsum0(L * (s64 + L))))
                if window:
                    wl = torch.clamp(s64, max=window)
                    off = s64 - wl
                    ref_wi = torch.cat(
                        [r2t[rpi[b], off[b] : off[b] + wl[b]].long() for b in range(bs)]
                    )
                    self.assertTrue(torch.equal(wp[: bs + 1].long(), cumsum0(wl)))
                    self.assertTrue(torch.equal(wo[:bs].long(), off))
                    self.assertTrue(torch.equal(wi[: ref_wi.numel()], ref_wi))


if __name__ == "__main__":
    unittest.main()
