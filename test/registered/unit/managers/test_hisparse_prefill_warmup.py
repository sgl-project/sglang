"""Unit tests for HiSparse prefill tail Top-k union warm-up (MFlashKV §6.3)."""

from __future__ import annotations

import os
import unittest

import torch

from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
from sglang.srt.managers.hisparse_prefill_warmup import (
    HiSparsePrefillWarmup,
    select_tail_topk_union,
)
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseDSATokenToKVPool
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    alloc_with_pin_memory,
)
from sglang.srt.mem_cache.sparsity import parse_hisparse_config
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.utils import get_device, is_cuda, is_hip, is_xpu
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

DEVICE = get_device()


def _make_req(rid: str, prompt_len: int, req_pool_idx: int) -> FakeReq:
    ids = list(range(prompt_len))
    req = FakeReq(
        rid=rid,
        origin_input_ids=ids,
        output_ids=[],
        fill_ids=list(ids),
        seqlen=prompt_len,
        kv=ReqKvInfo(req_pool_idx=req_pool_idx, kv_allocated_len=prompt_len),
        finished_reason=None,
        hisparse_staging=False,
        staging=False,
    )
    req.extend_end = prompt_len
    req.finished = lambda: req.finished_reason is not None
    return req


class TestHiSparsePrefillWarmupUnit(CustomTestCase):
    def tearDown(self):
        reset_context()

    def test_select_tail_topk_union_recency_and_multichunk(self):
        # Row 0 selects [10, 20, 30]; Row 1 selects [20, 40, -1];
        # Row 2 selects [50, 999 (newest_token -> excluded), 10].
        tail = torch.tensor(
            [[10, 20, 30], [20, 40, -1], [50, 999, 10]],
            dtype=torch.int32,
        )
        toks, ranks = select_tail_topk_union(
            tail, max_token_exclusive=999, capacity=4, rank_offset=0
        )
        # Expected descending recency:
        # rank 3: 50, 10 (tie-break higher token ID -> 50 then 10)
        # rank 2: 40, 20 (tie-break higher token ID -> 40 then 20)
        # rank 1: 30 (truncated by capacity=4)
        self.assertEqual(toks.tolist(), [50, 10, 40, 20])
        self.assertEqual(ranks.tolist(), [3, 3, 2, 2])

        # Second chunk (short tail) merges with first chunk using rank_offset=3.
        tail2 = torch.tensor([[30, 60, -1]], dtype=torch.int32)
        toks2, ranks2 = select_tail_topk_union(
            tail2,
            max_token_exclusive=1000,
            capacity=4,
            rank_offset=3,
            prev_tokens=toks,
            prev_ranks=ranks,
        )
        self.assertEqual(toks2.tolist(), [60, 30, 50, 10])
        self.assertEqual(ranks2.tolist(), [4, 4, 3, 3])

    def test_compressed_c4_coordinates_record_extend_topk(self):
        # DeepSeek-V4 C4: compress_ratio=4, device_buffer_size=8, seq_len=64 -> 16 C4 slots.
        warmup = HiSparsePrefillWarmup(
            warmup_tokens=4,
            device_buffer_size=8,
            layer_num=2,
            compress_ratio=4,
        )
        # Raw C4 indices in [0..15]; slot 15 == host_seq_len - 1 is excluded.
        c4_topk = torch.tensor([[1, 5, 10, 15], [5, 11, 14, -1]], dtype=torch.int32)
        warmup.record_extend_topk(
            req_pool_indices=torch.tensor([0]),
            extend_seq_lens=[2],
            seq_lens=[64],
            layer_id=0,
            topk_indices=c4_topk,
            already_compressed=True,
        )
        exported = warmup.export_warm_tokens(0)
        self.assertEqual(exported[0].tolist(), [14, 11, 5, 10, 1])

    def test_parse_hisparse_config_prefill_warmup_tokens(self):
        reset_context()
        set_global_server_args_for_scheduler(
            ServerArgs(
                model_path="dummy",
                hisparse_config='{"top_k": 256, "device_buffer_size": 512, "prefill_warmup_tokens": 512}',
            )
        )
        cfg = parse_hisparse_config()
        self.assertEqual(cfg.prefill_warmup_tokens, 512)

        reset_context()
        set_global_server_args_for_scheduler(
            ServerArgs(
                model_path="dummy",
                hisparse_config='{"prefill_warmup_tokens": -1}',
            )
        )
        with self.assertRaises(ValueError):
            parse_hisparse_config()

        reset_context()
        set_global_server_args_for_scheduler(
            ServerArgs(
                model_path="dummy",
                hisparse_config='{"prefill_warmup_tokens": true}',
            )
        )
        with self.assertRaises(ValueError):
            parse_hisparse_config()


class TestHiSparsePrefillWarmupCUDA(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not (is_cuda() or is_hip() or is_xpu()):
            raise unittest.SkipTest("CUDA/ROCm/XPU not available.")
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29611")
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="gloo", rank=0, world_size=1)
        cls.tp_group = torch.distributed.group.WORLD
        cls._orig_alloc = ALLOC_MEMORY_FUNCS[DEVICE]
        ALLOC_MEMORY_FUNCS[DEVICE] = alloc_with_pin_memory

    @classmethod
    def tearDownClass(cls):
        ALLOC_MEMORY_FUNCS[DEVICE] = cls._orig_alloc

    def _build_coordinator(
        self,
        *,
        size: int = 4096,
        page_size: int = 64,
        top_k: int = 256,
        device_buffer_size: int = 512,
        layer_num: int = 2,
        max_reqs: int = 4,
        max_context: int = 2048,
        shared_index_layers: list[bool] | None = None,
        num_draft_tokens: int = 0,
        prefill_warmup_tokens: int = 0,
    ):
        kv_pool = HiSparseDSATokenToKVPool(
            size=size,
            page_size=page_size,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            dtype=torch.bfloat16,
            layer_num=layer_num,
            device=DEVICE,
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=576,
            host_to_device_ratio=2,
        )
        allocator = HiSparseTokenToKVPoolAllocator(
            size=size,
            page_size=page_size,
            dtype=torch.bfloat16,
            device=DEVICE,
            kvcache=kv_pool,
            need_sort=False,
        )
        req_to_token = ReqToTokenPool(
            size=max_reqs,
            row_width=max_context,
            device=DEVICE,
            enable_memory_saver=False,
        )
        coord = HiSparseCoordinator(
            req_to_token_pool=req_to_token,
            token_to_kv_pool_allocator=allocator,
            top_k=top_k,
            device_buffer_size=device_buffer_size,
            device=DEVICE,
            tp_group=self.tp_group,
            host_to_device_ratio=2,
            shared_index_layers=shared_index_layers,
            num_draft_tokens=num_draft_tokens,
            prefill_warmup_tokens=prefill_warmup_tokens,
        )
        return coord, kv_pool, allocator, req_to_token

    def test_staging_warmup_eliminates_step1_misses_and_preserves_shared_index_lockstep(
        self,
    ):
        """Compare prefill_warmup_tokens=0 vs 64 on a 1536-token prompt (> 512 buffer)
        with shared-index prefetch ([False, True]) and verify exact KV values."""
        prompt_len = 1536
        top_k = 256
        buf_size = 512
        # Salient tokens live deep in the prompt [700..1150], outside [0..511].
        salient = torch.arange(700, 700 + top_k, dtype=torch.int32, device=DEVICE)

        step1_misses = {}
        for warmup_tokens in (0, 64):
            coord, kv_pool, allocator, req_to_token = self._build_coordinator(
                top_k=top_k,
                device_buffer_size=buf_size,
                layer_num=2,
                shared_index_layers=[False, True],
                prefill_warmup_tokens=warmup_tokens,
            )
            try:
                req_idx = 0
                req = _make_req(f"req-w{warmup_tokens}", prompt_len, req_idx)
                locs = allocator.alloc_extend(
                    prefix_lens=torch.tensor([0], dtype=torch.int64, device=DEVICE),
                    prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
                    seq_lens=torch.tensor(
                        [prompt_len], dtype=torch.int64, device=DEVICE
                    ),
                    seq_lens_cpu=torch.tensor([prompt_len], dtype=torch.int64),
                    last_loc=torch.tensor([-1], dtype=torch.int64, device=DEVICE),
                    extend_num_tokens=prompt_len,
                )
                assert locs is not None
                req_to_token.req_to_token[req_idx, :prompt_len] = locs.to(torch.int32)

                # Fill deterministic ground-truth KV per (layer, logical position).
                hi_locs = kv_pool.translate_loc_from_full_to_hisparse_device(locs)
                gt_kv = {}
                for lid in range(2):
                    vals = (
                        torch.arange(prompt_len, dtype=torch.float32, device=DEVICE)
                        .unsqueeze(1)
                        .expand(prompt_len, 576)
                        + lid * 10000.0
                    ).to(torch.bfloat16)
                    kv_pool.kv_buffer[lid][hi_locs] = vals.unsqueeze(1)
                    gt_kv[lid] = vals

                # Record trailing prefill Top-k selections on anchor layer 0 (and skip layer 1).
                prefill_topk = (
                    salient.unsqueeze(0).expand(prompt_len, top_k).contiguous()
                )
                for lid in range(2):
                    coord.record_prefill_tail_topk(
                        req_pool_indices=torch.tensor([req_idx], device=DEVICE),
                        extend_seq_lens=[prompt_len],
                        seq_lens=[prompt_len],
                        layer_id=lid,
                        topk_indices=prefill_topk,
                    )

                # Stage -> wait -> move_ready_reqs (allocates device buffer + applies warmup).
                coord.admit_request_into_staging(req)
                coord.write_staging_stream.synchronize()
                running = KeyedReqList(ListKind.DECODING)
                ready = coord.move_ready_reqs(running)
                self.assertEqual(len(ready), 1)
                self.assertFalse(coord.prefill_warmup.has_warm_tokens(req_idx))

                # Decode step 1: request selects the exact salient tokens.
                coord.num_real_reqs.fill_(1)
                req_ids = torch.tensor([req_idx], dtype=torch.int32, device=DEVICE)
                seq_lens = torch.tensor([prompt_len], dtype=torch.int32, device=DEVICE)
                step1_topk = salient.unsqueeze(0)

                locs_l0 = coord.swap_in_selected_pages(req_ids, seq_lens, step1_topk, 0)
                misses_l0 = int(coord._miss_count[0].item())
                locs_l1 = coord.swap_in_selected_pages(req_ids, seq_lens, step1_topk, 1)
                torch.cuda.synchronize()

                step1_misses[warmup_tokens] = misses_l0
                # Verify exact KV data on BOTH anchor layer 0 AND shared-index skip layer 1!
                for lid, dev_locs in ((0, locs_l0[0]), (1, locs_l1[0])):
                    got = kv_pool.kv_buffer[lid][dev_locs.long()].squeeze(1)
                    expected = gt_kv[lid][salient.long()]
                    self.assertTrue(
                        torch.equal(got, expected),
                        f"KV mismatch on layer {lid} with warmup_tokens={warmup_tokens}",
                    )

                # Decode step 2: select completely new tokens [1200..1455] to verify LRU eviction works.
                step2_sel = torch.arange(
                    1200, 1200 + top_k, dtype=torch.int32, device=DEVICE
                )
                locs2_l0 = coord.swap_in_selected_pages(
                    req_ids, seq_lens, step2_sel.unsqueeze(0), 0
                )
                locs2_l1 = coord.swap_in_selected_pages(
                    req_ids, seq_lens, step2_sel.unsqueeze(0), 1
                )
                torch.cuda.synchronize()
                for lid, dev_locs in ((0, locs2_l0[0]), (1, locs2_l1[0])):
                    got = kv_pool.kv_buffer[lid][dev_locs.long()].squeeze(1)
                    expected = gt_kv[lid][step2_sel.long()]
                    self.assertTrue(torch.equal(got, expected))

                coord.release_request(req)
                torch.cuda.synchronize()
            finally:
                coord.prefill_warmup.clear_all()

        # Without warm-up: all 256 salient tokens in [700..955] miss on step 1.
        # With warm-up: 0 misses on step 1!
        self.assertEqual(step1_misses[0], top_k)
        self.assertEqual(step1_misses[64], 0)

    def test_direct_pd_path_with_spec_swap_warmup(self):
        """Verify export/import warm tokens on admit_request_direct with real SpecSwap CUDA kernel."""
        if not is_cuda():
            raise unittest.SkipTest("SpecSwap CUDA kernel test requires CUDA.")
        prompt_len = 3072
        top_k = 1024
        buf_size = 2048
        num_draft = 2

        coord, kv_pool, allocator, req_to_token = self._build_coordinator(
            size=8192,
            top_k=top_k,
            device_buffer_size=buf_size,
            layer_num=2,
            max_reqs=4,
            max_context=4096,
            num_draft_tokens=num_draft,
            prefill_warmup_tokens=128,
        )
        try:
            req_idx = 0
            req = _make_req("pd-spec-req", prompt_len, req_idx)
            # Simulate RDMA-populated host pool on decode node (no GPU prefill pages).
            host_slots = coord.mem_pool_host.alloc_paged_token_slots(
                coord.req_to_host_pool,
                coord.req_to_host_pool_allocated_len,
                req_idx,
                0,
                prompt_len,
            )
            gt_kv = {}
            for lid in range(2):
                vals = (
                    torch.arange(prompt_len, dtype=torch.float32)
                    .unsqueeze(1)
                    .expand(prompt_len, 576)
                    + lid * 20000.0
                ).to(torch.bfloat16)
                coord.mem_pool_host.kv_buffer[lid][host_slots.cpu()] = vals.unsqueeze(1)
                gt_kv[lid] = vals.to(DEVICE)

            # Import prefill-side warm tokens (salient positions [1800..2823] per layer).
            salient_l0 = torch.arange(
                1800, 1800 + top_k, dtype=torch.int32, device=DEVICE
            )
            salient_l1 = torch.arange(
                1200, 1200 + top_k, dtype=torch.int32, device=DEVICE
            )
            coord.prefill_warmup.import_warm_tokens(
                req_idx, {0: salient_l0, 1: salient_l1}
            )
            coord.admit_request_direct(req)

            # Speculative verify step 1 selecting from warmed tokens!
            coord.num_real_reqs.fill_(1)
            req_ids = torch.tensor([req_idx], dtype=torch.int64, device=DEVICE)
            seq_lens = torch.tensor(
                [prompt_len, prompt_len + 1], dtype=torch.int32, device=DEVICE
            )

            for lid, sal in ((0, salient_l0), (1, salient_l1)):
                # 2 draft steps: step 0 selects sal, step 1 selects shifted mix (sal + 10 new misses).
                step1_toks = torch.cat(
                    [sal[10:], torch.arange(50, 60, dtype=torch.int32, device=DEVICE)]
                )
                topk_3d = torch.stack([sal, step1_toks], dim=0).unsqueeze(0)
                dev_locs = coord.swap_in_selected_pages(req_ids, seq_lens, topk_3d, lid)
                torch.cuda.synchronize()
                for s_idx, expected_toks in ((0, sal), (1, step1_toks)):
                    got = kv_pool.kv_buffer[lid][dev_locs[0, s_idx].long()].squeeze(1)
                    self.assertTrue(
                        torch.equal(got, gt_kv[lid][expected_toks.long()]),
                        f"SpecSwap KV mismatch on layer {lid} step {s_idx}",
                    )

            coord.release_request(req)
            torch.cuda.synchronize()
        finally:
            coord.prefill_warmup.clear_all()


if __name__ == "__main__":
    unittest.main()
