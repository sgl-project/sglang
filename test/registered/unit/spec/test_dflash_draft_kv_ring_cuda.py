import unittest
from types import SimpleNamespace

import torch
from test_dflash_draft_kv_ring import _ml4_config

from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    SpecAuxHiddenStateConfig,
)
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.runtime_context import get_server_args, get_spec
from sglang.srt.speculative.dflash_draft_ring import build_draft_kv_ring
from sglang.srt.speculative.dspark_components.dspark_config import (
    normalize_dspark_draft_hf_config,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

PAGE = 64
BLOCK = 4
MAX_KV_LEN = 8192
# KV the draft writes for its proposed block; a committed position is never negative.
DRAFTED = -1


def _draft_pool(*, draft_hf_config, req_pool):
    model_config = SimpleNamespace(
        hf_config=draft_hf_config,
        head_dim=16,
        v_head_dim=16,
        get_num_kv_heads=lambda tp_size, dcp_size=1: 1,
        vocab_size=32,
        linear_attn_registry_result=None,
    )
    configurator = KVCacheConfigurator(
        device="cuda",
        gpu_id=0,
        attn_dp_size=1,
        pp_size=1,
        pp_group=None,
        model=None,
        model_config=model_config,
        server_args=get_server_args(),
        # fp32 so a position round-trips exactly.
        kv_cache_dtype=torch.float32,
        model_dtype=torch.bfloat16,
        page_size=PAGE,
        sliding_window_size=None,
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        is_draft_worker=True,
        post_capture_kv_active=False,
        spec_aux_config=SpecAuxHiddenStateConfig(),
        is_hybrid_swa=False,
        is_hybrid_swa_compress=False,
        use_mla_backend=False,
        layer_info=SimpleNamespace(
            start_layer=0,
            end_layer=1,
            num_effective_layers=1,
            swa_attention_layer_ids=[],
            draft_owns_its_depth=False,
        ),
        forward_stream=None,
        req_to_token_pool=req_pool,
        sampling_params_pool=None,
        # The target's static allocator, which the draft shares.
        token_to_kv_pool_allocator=SimpleNamespace(
            hands_out_virtual_ids=False, state=None
        ),
        # Arbitrary; the ring sets the draft pool's size.
        memory_pool_config=MemoryPoolConfig(
            max_total_num_tokens=1 << 16, max_running_requests=req_pool.size
        ),
    )
    return configurator.configure(pre_model_load_memory=0).token_to_kv_pool


def _write_positions(*, pool, locs, positions):
    # K holds the position and V its negation, so a K/V mix-up shows.
    k = positions.float()[:, None, None].repeat(1, 1, pool.head_dim)
    pool.set_kv_buffer(SimpleNamespace(layer_id=0), locs, k, -k)


def _draft_block(*, pool, ring, slots, seq_lens):
    block = seq_lens[:, None] + torch.arange(BLOCK, device="cuda")
    locs = ring.block_locs(slots, block.flatten(), BLOCK)
    _write_positions(pool=pool, locs=locs, positions=torch.full_like(locs, DRAFTED))
    return block, locs.view_as(block)


class TestDCPDraftKVRingReads(CustomTestCase):
    def test_verify_reads_committed_kv_after_a_prefix_hit_and_wraparound(self):
        """Under DCP the ML4 draft ring's pool pages at the kernel's page size,
        not page_size * dcp_size; verify reads each window position's committed KV."""
        draft_hf_config = normalize_dspark_draft_hf_config(_ml4_config())
        self.enterContext(published_topology(tp_size=4, dcp_size=4, page_size=PAGE))
        self.enterContext(
            get_spec().override(
                speculative_dflash_draft_kv_ring=True,
                speculative_num_draft_tokens=BLOCK,
            )
        )
        req_pool = ReqToTokenPool(
            size=4, row_width=MAX_KV_LEN, device="cuda", enable_memory_saver=False
        )
        pool = _draft_pool(draft_hf_config=draft_hf_config, req_pool=req_pool)
        num_rows = req_pool.req_to_token.shape[0]
        ring = build_draft_kv_ring(
            pool=pool,
            draft_hf_config=draft_hf_config,
            req_to_token_rows=num_rows,
            block_size=BLOCK,
            device="cuda",
        )
        # trtllm_mha.set_draft_kv_ring rejects a ring paged unlike its kernel.
        self.assertEqual(pool.page_size, PAGE)
        self.assertEqual(pool.size, ring.sink_rows + num_rows * ring.rows_per_req)

        slot_ids = req_pool.alloc_rows(2)
        slots = torch.tensor(slot_ids, device="cuda")
        reqs = [SimpleNamespace(kv=SimpleNamespace(req_pool_idx=s)) for s in slot_ids]
        # The first request hits a 12-page cached prefix; the second's extend
        # is longer than the ring, so only its tail is kept.
        floors = [12 * PAGE, 0]
        extend_lens = torch.tensor([1500, 3000], device="cuda")
        ring.record_floors(reqs, floors, req_pool.req_generation)
        seq_lens = torch.tensor(floors, device="cuda") + extend_lens
        positions = torch.cat(
            [
                torch.arange(a, a + n, device="cuda")
                for a, n in zip(floors, extend_lens.tolist())
            ]
        )
        locs = ring.extend_locs(
            req_pool_indices=slots,
            positions=positions,
            extend_lens=extend_lens,
            seq_ends=seq_lens,
        )
        _write_positions(pool=pool, locs=locs, positions=positions)

        # DCP commits the accepted tokens to the block's rows (draft_ring_locs);
        # accept 1-4 a step so the read window crosses the ring's seam.
        offsets = torch.arange(BLOCK, device="cuda")
        for step in range(400):
            block, locs = _draft_block(
                pool=pool, ring=ring, slots=slots, seq_lens=seq_lens
            )
            accept = torch.tensor(
                [1 + step % BLOCK, BLOCK - step % BLOCK], device="cuda"
            )
            committed = offsets < accept[:, None]
            _write_positions(
                pool=pool, locs=locs[committed], positions=block[committed]
            )
            seq_lens += accept
        _draft_block(pool=pool, ring=ring, slots=slots, seq_lens=seq_lens)

        # The non-causal draft's verify rows each read the last window_left + 1
        # keys of cache_seqlens; test_trtllm_mha_graph_metadata.py pins the backend.
        cache_seqlens = ring.relative_seq_lens(slots, seq_lens) + BLOCK
        cols = (
            torch.arange(MAX_KV_LEN // PAGE, device="cuda") % ring.pages_per_req
        ).to(torch.int32)
        page_table = torch.empty(
            (len(slot_ids), cols.numel()), dtype=torch.int32, device="cuda"
        )
        ring.fill_page_table(slots, cols, page_table)
        kv = torch.stack([pool.get_key_buffer(0), pool.get_value_buffer(0)])
        for row, floor in enumerate(floors):
            end = int(cache_seqlens[row])
            rel = torch.arange(end - 1 - ring.window_left, end, device="cuda")
            self.assertLess(int(rel[0]) // ring.span, (end - 1) // ring.span)
            pages = page_table[row, rel // PAGE].long()
            got = kv[:, pages * PAGE + rel % PAGE, 0, 0]
            expected = torch.where(rel < end - BLOCK, rel + floor, DRAFTED).float()
            self.assertTrue(torch.equal(got, torch.stack([expected, -expected])))


if __name__ == "__main__":
    unittest.main()
