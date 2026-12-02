"""The rank-local DFLASH draft window ring holds, bit for bit, the draft KV rows the
DCP-sharded pool holds for each request's window, where the ring-layout window
indices (and the draft block's ring locs) read and write them. Eight DCP ranks are
simulated on one GPU: each rank's pool shard, its owned gather, the all-gather."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.mla_window_indices import mla_window_sparse_indices
from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
from sglang.srt.speculative.dflash_draft_window_ring import DFlashDraftWindowRing
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

DCP = 8
LAYERS = 5
ROW = 576  # kv_lora_rank 512 + rope 64, FP8 bytes
WINDOW_LEFT = 1023
BLOCK = 6
PAGE = 64


class _Pool:
    def __init__(
        self,
        size,
        page_size,
        dtype,
        kv_lora_rank,
        qk_rope_head_dim,
        layer_num,
        device,
        enable_memory_saver=False,
        start_layer=None,
        end_layer=None,
        dcp_replicated=False,
    ):
        self.size, self.page_size, self.dtype = size, page_size, dtype
        self.store_dtype = torch.uint8
        self.kv_lora_rank, self.qk_rope_head_dim = kv_lora_rank, qk_rope_head_dim
        self.kv_cache_dim = kv_lora_rank + qk_rope_head_dim
        self.layer_num, self.start_layer, self.end_layer = layer_num, 0, end_layer
        self.dcp_replicated, self.dsa_kv_cache_store_fp8 = dcp_replicated, False
        self.kv_buffer = [
            torch.zeros(
                (size + page_size, 1, self.kv_cache_dim),
                dtype=torch.uint8,
                device=device,
            )
            for _ in range(layer_num)
        ]

    def maybe_get_custom_mem_pool(self):
        return None

    def get_kv_size_bytes(self):
        return sum(b.nbytes for b in self.kv_buffer)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestDFlashDraftWindowRing(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.device = torch.device("cuda")
        self.req_rows, self.ctx = 8, 4096
        # Virtual locs: a request's positions are contiguous from a DCP-aligned base,
        # so loc % DCP == pos % DCP (the cyclic layout); rank pos % DCP owns row loc // DCP.
        base = torch.arange(self.req_rows, dtype=torch.int64) * self.ctx + DCP * PAGE
        self.req_to_token = (
            (base[:, None] + torch.arange(self.ctx)).to(torch.int32).to(self.device)
        )
        total = int(self.req_to_token.max()) + 1
        # The reference draft KV of every (slot, position), per layer.
        self.ref = torch.randint(
            0, 255, (LAYERS, total, ROW), dtype=torch.uint8, device=self.device
        )
        shard_rows = -(-total // DCP)
        shard_size = -(-shard_rows // PAGE) * PAGE
        self.shards = []
        for rank in range(DCP):
            pool = _Pool(
                shard_size, PAGE, torch.float8_e4m3fn, 512, 64, LAYERS, self.device
            )
            locs = torch.arange(rank, total, DCP, device=self.device)
            for i in range(LAYERS):
                pool.kv_buffer[i][locs // DCP, 0] = self.ref[i, locs]
            self.shards.append(pool)

    def _ring(self, rank):
        with patch("sglang.srt.mem_cache.memory_pool.MLATokenToKVPool", _Pool):
            return DFlashDraftWindowRing(
                source_pool=self.shards[rank],
                req_to_token=self.req_to_token,
                req_to_token_rows=self.req_rows,
                window_left=WINDOW_LEFT,
                block_size=BLOCK,
                page_size=PAGE,
                dcp_size=DCP,
                dcp_rank=rank,
                dcp_group=None,
                device=self.device,
            )

    def _fill(self, req, lens):
        rings = [self._ring(rank) for rank in range(DCP)]
        last = lens.to(torch.int64) - 1
        gathered = torch.stack([r.gather_owned(req, last) for r in rings])
        for ring in rings:
            ring.scatter_gathered(gathered, req, last)
        return rings

    def test_fill_holds_the_pools_window_on_every_rank(self):
        req = torch.tensor([3, 1, 6, 2], dtype=torch.int64, device=self.device)
        # Shorter than the window, exactly a window, just past it, far past it.
        lens = torch.tensor([5, 1024, 1031, 3000], device=self.device)
        rings = self._fill(req, lens)
        for slot, n in zip(req.tolist(), lens.tolist()):
            positions = torch.arange(max(0, n - WINDOW_LEFT - 1), n, device=self.device)
            locs = self.req_to_token[slot, positions].to(torch.int64)
            for ring in rings:
                rows = ring.ring.locs(torch.full_like(positions, slot), positions)
                for i in range(LAYERS):
                    got = ring.pool.kv_buffer[i][rows, 0]
                    self.assertTrue(torch.equal(got, self.ref[i, locs]), (slot, n, i))
        self.assertTrue(
            all(
                torch.equal(rings[0].pool.kv_buffer[i][1:], r.pool.kv_buffer[i][1:])
                for r in rings[1:]
                for i in range(LAYERS)
            )
        )

    def test_window_indices_read_the_filled_rows(self):
        req = torch.tensor([5, 0, 7], dtype=torch.int64, device=self.device)
        lens = torch.tensor([700, 2049, 1500], device=self.device)
        ring = self._fill(req, lens)[0]
        # The draft block's query rows: positions [len, len + BLOCK).
        positions = (lens[:, None] + torch.arange(BLOCK, device=self.device)).view(-1)
        block_locs = ring.block_locs(req, positions, BLOCK)
        # The block writes its own rows (here: marker bytes) at its ring locs.
        marker = torch.full(
            (positions.numel(), ROW), 7, dtype=torch.uint8, device=self.device
        )
        ring.pool.kv_buffer[0][block_locs, 0] = marker
        indices, counts = mla_window_sparse_indices(
            req_to_token=self.req_to_token,
            req_pool_indices=req,
            positions=positions,
            window_left=WINDOW_LEFT,
            dcp_size=1,
            dcp_rank=0,
            page_size=PAGE,
            ring_rows_per_req=ring.rows_per_req,
            min_pos=ring.ring.min_pos,
        )
        flat = ring.pool.kv_buffer[0].view(-1, ROW)
        for row, pos in enumerate(positions.tolist()):
            r = row // BLOCK
            slot, n = int(req[r]), int(lens[r])
            keys = list(range(max(0, pos - WINDOW_LEFT), pos + 1))
            self.assertEqual(int(counts[row]), len(keys))
            got = flat[indices[row, : len(keys)].to(torch.int64)]
            context = [k for k in keys if k < n]
            locs = self.req_to_token[slot, context].to(torch.int64)
            self.assertTrue(torch.equal(got[: len(context)], self.ref[0, locs]))
            self.assertTrue(bool((got[len(context) :] == 7).all()))

    def test_block_locs_match_the_dcp1_ring_layout(self):
        ring = self._ring(0)
        req = torch.tensor([4, 2], dtype=torch.int64, device=self.device)
        positions = torch.tensor(
            [1030, 1031, 1032, 1033, 1034, 1035, 0, 1, 2, 3, 4, 5], device=self.device
        )
        reference = DFlashDraftKVRing.locs(
            ring.ring, req.repeat_interleave(BLOCK), positions
        )
        self.assertTrue(torch.equal(ring.block_locs(req, positions, BLOCK), reference))
        self.assertTrue(bool((reference >= 1).all()))
        self.assertTrue(bool((reference < ring.rows).all()))


if __name__ == "__main__":
    unittest.main()
