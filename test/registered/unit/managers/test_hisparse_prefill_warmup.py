"""Unit tests for HiSparse prefill tail Top-k union warm-up."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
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
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import publish, reset_context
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


def _make_dsa_backend(prefill_impl: str, coordinator) -> DeepseekSparseAttnBackend:
    publish(
        ServerArgs(
            model_path="dummy",
            dsa_prefill_backend=prefill_impl,
            dsa_decode_backend="tilelang",
        ),
        role="scheduler",
    )
    runner = SimpleNamespace(
        device="cpu",
        page_size=64,
        is_draft_worker=False,
        runner_ids=None,
        hisparse_coordinator=coordinator,
        kv_cache_dtype=torch.bfloat16,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["DeepseekV3ForCausalLM"], index_topk=2
            ),
            num_attention_heads=1,
            kv_lora_rank=4,
            qk_nope_head_dim=4,
            qk_rope_head_dim=2,
        ),
        req_to_token_pool=ReqToTokenPool(
            size=8, row_width=4, device="cpu", enable_memory_saver=False
        ),
        token_to_kv_pool=SimpleNamespace(
            dtype=torch.bfloat16,
            dsa_kv_cache_store_fp8=False,
            kv_scale_ue8m0=False,
            kv_cache_dim=6,
            layer_router=SimpleNamespace(
                read=lambda lid: SimpleNamespace(key=lambda: torch.zeros(1))
            ),
            translate_loc_to_hisparse_device=lambda t: t + 1000,
        ),
    )
    with (
        envs.SGLANG_DSA_FUSE_TOPK.override(True),
        patch("torch.cuda.get_device_capability", return_value=(9, 0)),
    ):
        return DeepseekSparseAttnBackend(runner)


class TestHiSparsePrefillWarmupUnit(CustomTestCase):
    def tearDown(self):
        reset_context()

    def test_select_tail_topk_union_recency_and_multichunk(self):
        tail = torch.tensor(
            [[10, 20, 30], [20, 40, -1], [50, 999, 10]],
            dtype=torch.int32,
        )
        toks, ranks = select_tail_topk_union(
            tail, max_token_exclusive=999, capacity=4, rank_offset=0
        )
        # Descending recency: rank 3 -> 50, 10; rank 2 -> 40, 20; rank 1 truncated.
        self.assertEqual(toks.tolist(), [50, 10, 40, 20])
        self.assertEqual(ranks.tolist(), [3, 3, 2, 2])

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

        # Fewer valid tokens than capacity pads tail with (-1, 0) without host sync.
        sparse = torch.tensor([[0, 7, -1]], dtype=torch.int32)
        ptoks, pranks = select_tail_topk_union(
            sparse, max_token_exclusive=100, capacity=5
        )
        self.assertEqual(ptoks.tolist(), [7, 0, -1])
        self.assertEqual(pranks.tolist(), [1, 1, 0])

    def test_compressed_c4_coordinates_record_extend_topk(self):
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
        toks = warmup._pending[0][0][0]
        valid = toks[toks >= 0]
        self.assertEqual(valid.tolist(), [14, 11, 5, 10, 1])

    def test_short_batch_returns_without_reading_req_pool_indices(self):
        warmup = HiSparsePrefillWarmup(
            warmup_tokens=4,
            device_buffer_size=64,
            layer_num=1,
        )

        class _NoReadIndices:
            def tolist(self):
                raise AssertionError("must not sync req_pool_indices for short batch")

        warmup.record_extend_topk(
            req_pool_indices=_NoReadIndices(),
            extend_seq_lens=[16],
            seq_lens=[32],
            layer_id=0,
            topk_indices=torch.zeros((16, 4), dtype=torch.int32),
        )
        self.assertEqual(warmup._pending, {})

    def test_dsa_get_indexer_metadata_forces_unfused_for_prefill_warmup(self):
        coordinator = SimpleNamespace(prefill_warmup_enabled=False)
        backend = _make_dsa_backend("flashmla_sparse", coordinator)
        backend.forward_metadata = SimpleNamespace(
            indexer_page_table=None,
            paged_mqa_schedule_metadata=None,
            paged_mqa_ctx_lens_2d=None,
            dcp_gathered_prefill=False,
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND)

        meta_off = backend.get_indexer_metadata(0, fb)
        self.assertFalse(meta_off.force_unfused_topk)
        self.assertEqual(meta_off.topk_transform_method, TopkTransformMethod.PAGED)

        coordinator.prefill_warmup_enabled = True
        meta_on = backend.get_indexer_metadata(0, fb)
        self.assertTrue(meta_on.force_unfused_topk)

    def test_dsa_forward_extend_records_unfused_positions_when_fused_topk_enabled(self):
        recorded = {}
        coordinator = SimpleNamespace(
            prefill_warmup_enabled=True,
            record_prefill_tail_topk=lambda **kw: recorded.update(kw),
        )
        backend = _make_dsa_backend("tilelang", coordinator)
        self.assertTrue(backend.use_fused_topk)
        backend.forward_metadata = SimpleNamespace(
            dcp_gathered_prefill=False,
            dsa_extend_seq_lens_list=[2],
            page_table_1=torch.tensor([[100, 101, 102, 103]], dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32),
        )
        raw_positions = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([7], dtype=torch.int32),
            req_pool_indices_cpu=torch.tensor([7], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([4], dtype=torch.int32),
        )
        layer = SimpleNamespace(
            layer_id=3,
            tp_q_head_num=1,
            v_head_dim=4,
            head_dim=6,
            scaling=1.0,
            is_cross_attention=False,
        )
        q = torch.zeros((2, 1, 6))
        transformed = torch.tensor([[100, 102], [101, 103]], dtype=torch.int32)
        with (
            patch(
                "sglang.srt.layers.attention.dsa_backend.transform_index_page_table_prefill",
                return_value=transformed,
            ) as mock_xform,
            patch.object(backend, "_forward_tilelang") as forward,
        ):
            backend.forward_extend(
                q=q,
                k=None,
                v=None,
                layer=layer,
                forward_batch=fb,
                save_kv_cache=False,
                topk_indices=raw_positions,
            )
        mock_xform.assert_called_once()
        self.assertTrue(
            torch.equal(mock_xform.call_args.kwargs["topk_indices"], raw_positions)
        )
        self.assertTrue(torch.equal(recorded["topk_indices"], raw_positions))
        self.assertIs(recorded["req_pool_indices"], fb.req_pool_indices_cpu)
        self.assertEqual(recorded["layer_id"], 3)
        self.assertTrue(
            torch.equal(forward.call_args.kwargs["page_table_1"], transformed + 1000)
        )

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

        for bad in ('{"prefill_warmup_tokens": -1}', '{"prefill_warmup_tokens": true}'):
            reset_context()
            set_global_server_args_for_scheduler(
                ServerArgs(model_path="dummy", hisparse_config=bad)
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

    def _stage_long_prompt(
        self, coord, kv_pool, allocator, req_to_token, *, prompt_len, layer_num
    ):
        req_idx = 0
        req = _make_req(f"req-{prompt_len}", prompt_len, req_idx)
        locs = allocator.alloc_extend(
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=DEVICE),
            prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
            seq_lens=torch.tensor([prompt_len], dtype=torch.int64, device=DEVICE),
            seq_lens_cpu=torch.tensor([prompt_len], dtype=torch.int64),
            last_loc=torch.tensor([-1], dtype=torch.int64, device=DEVICE),
            extend_num_tokens=prompt_len,
        )
        assert locs is not None
        req_to_token.req_to_token[req_idx, :prompt_len] = locs.to(torch.int32)
        hi_locs = kv_pool.translate_loc_from_full_to_hisparse_device(locs)
        gt_kv = {}
        for lid in range(layer_num):
            vals = (
                torch.arange(prompt_len, dtype=torch.float32, device=DEVICE)
                .unsqueeze(1)
                .expand(prompt_len, 576)
                + lid * 10000.0
            ).to(torch.bfloat16)
            kv_pool.kv_buffer[lid][hi_locs] = vals.unsqueeze(1)
            gt_kv[lid] = vals
        return req, req_idx, gt_kv

    def test_staging_warmup_eliminates_step1_misses_and_preserves_shared_index_lockstep(
        self,
    ):
        prompt_len = 1536
        top_k = 256
        buf_size = 512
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
                req, req_idx, gt_kv = self._stage_long_prompt(
                    coord,
                    kv_pool,
                    allocator,
                    req_to_token,
                    prompt_len=prompt_len,
                    layer_num=2,
                )
                prefill_topk = (
                    salient.unsqueeze(0).expand(prompt_len, top_k).contiguous()
                )
                for lid in range(2):
                    coord.record_prefill_tail_topk(
                        req_pool_indices=torch.tensor([req_idx]),
                        extend_seq_lens=[prompt_len],
                        seq_lens=[prompt_len],
                        layer_id=lid,
                        topk_indices=prefill_topk,
                    )

                coord.admit_request_into_staging(req)
                coord.write_staging_stream.synchronize()
                running = KeyedReqList(ListKind.DECODING)
                ready = coord.move_ready_reqs(running)
                self.assertEqual(len(ready), 1)
                self.assertFalse(coord.prefill_warmup.has_warm_tokens(req_idx))

                coord.num_real_reqs.fill_(1)
                req_ids = torch.tensor([req_idx], dtype=torch.int32, device=DEVICE)
                seq_lens = torch.tensor([prompt_len], dtype=torch.int32, device=DEVICE)
                locs_l0 = coord.swap_in_selected_pages(
                    req_ids, seq_lens, salient.unsqueeze(0), 0
                )
                misses_l0 = int(coord._miss_count[0].item())
                locs_l1 = coord.swap_in_selected_pages(
                    req_ids, seq_lens, salient.unsqueeze(0), 1
                )
                torch.cuda.synchronize()

                step1_misses[warmup_tokens] = misses_l0
                for lid, dev_locs in ((0, locs_l0[0]), (1, locs_l1[0])):
                    got = kv_pool.kv_buffer[lid][dev_locs.long()].squeeze(1)
                    self.assertTrue(torch.equal(got, gt_kv[lid][salient.long()]))

                # Step 2 selects 256 brand-new tokens: with n=256 < buf=512,
                # misses must fill the 256 empty slots first and keep all 256
                # warmed salient tokens resident for step 3 (0 misses).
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
                    self.assertTrue(torch.equal(got, gt_kv[lid][step2_sel.long()]))

                if warmup_tokens > 0:
                    coord.swap_in_selected_pages(
                        req_ids, seq_lens, salient.unsqueeze(0), 0
                    )
                    torch.cuda.synchronize()
                    self.assertEqual(int(coord._miss_count[0].item()), 0)

                coord.release_request(req)
                torch.cuda.synchronize()
            finally:
                coord.prefill_warmup.clear_all()

        self.assertEqual(step1_misses[0], top_k)
        self.assertEqual(step1_misses[64], 0)

    def test_staging_warmup_with_spec_swap_gpu_seeding(self):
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
            req, req_idx, gt_kv = self._stage_long_prompt(
                coord,
                kv_pool,
                allocator,
                req_to_token,
                prompt_len=prompt_len,
                layer_num=2,
            )
            salient_l0 = torch.arange(
                1800, 1800 + top_k, dtype=torch.int32, device=DEVICE
            )
            salient_l1 = torch.arange(
                1200, 1200 + top_k, dtype=torch.int32, device=DEVICE
            )
            for lid, sal in ((0, salient_l0), (1, salient_l1)):
                coord.record_prefill_tail_topk(
                    req_pool_indices=torch.tensor([req_idx]),
                    extend_seq_lens=[prompt_len],
                    seq_lens=[prompt_len],
                    layer_id=lid,
                    topk_indices=sal.unsqueeze(0)
                    .expand(prompt_len, top_k)
                    .contiguous(),
                )

            coord.admit_request_into_staging(req)
            coord.write_staging_stream.synchronize()
            running = KeyedReqList(ListKind.DECODING)
            self.assertEqual(len(coord.move_ready_reqs(running)), 1)

            # With n < buf_size, CLOCK cursor must start at the first empty slot n,
            # and placed warm tokens sit coldest-first in [0..n-1].
            buf0_before = coord.req_device_buffer_tokens[0, req_idx, :buf_size]
            n_placed_l0 = int((buf0_before >= 0).sum().item())
            self.assertGreater(n_placed_l0, 512)
            self.assertLess(n_placed_l0, buf_size)
            self.assertEqual(
                int(coord.spec_swap._cache_policy[0, 0, req_idx].item()),
                n_placed_l0,
            )
            # Hottest warm tokens sit at the tail of [0..n_placed_l0-1].
            hottest_unselected = buf0_before[n_placed_l0 - 512 : n_placed_l0].clone()
            colder_warm = buf0_before[:512].clone()

            coord.num_real_reqs.fill_(1)
            req_ids = torch.tensor([req_idx], dtype=torch.int64, device=DEVICE)
            seq_lens = torch.tensor(
                [prompt_len, prompt_len + 1], dtype=torch.int32, device=DEVICE
            )
            # Layer 0 step 1 hits the colder 512 warm tokens and misses 512 new tokens:
            # misses must consume empty slots [n..n+511], leaving hottest_unselected intact.
            new_misses = torch.arange(100, 612, dtype=torch.int32, device=DEVICE)
            mixed_l0 = torch.cat([colder_warm, new_misses])
            topk_l0 = torch.stack([mixed_l0, mixed_l0], dim=0).unsqueeze(0)
            dev_locs_l0 = coord.swap_in_selected_pages(req_ids, seq_lens, topk_l0, 0)
            torch.cuda.synchronize()
            got_l0 = kv_pool.kv_buffer[0][dev_locs_l0[0, 0].long()].squeeze(1)
            self.assertTrue(torch.equal(got_l0, gt_kv[0][mixed_l0.long()]))
            buf0_after = set(
                coord.req_device_buffer_tokens[0, req_idx, :buf_size].tolist()
            )
            for tok in hottest_unselected.tolist():
                self.assertIn(tok, buf0_after)

            # Layer 1 verifies full multi-step spec verify parity.
            step1_l1 = torch.cat(
                [
                    salient_l1[10:],
                    torch.arange(50, 60, dtype=torch.int32, device=DEVICE),
                ]
            )
            topk_l1 = torch.stack([salient_l1, step1_l1], dim=0).unsqueeze(0)
            dev_locs_l1 = coord.swap_in_selected_pages(req_ids, seq_lens, topk_l1, 1)
            torch.cuda.synchronize()
            for s_idx, expected_toks in ((0, salient_l1), (1, step1_l1)):
                got = kv_pool.kv_buffer[1][dev_locs_l1[0, s_idx].long()].squeeze(1)
                self.assertTrue(
                    torch.equal(got, gt_kv[1][expected_toks.long()]),
                    f"SpecSwap KV mismatch on layer 1 step {s_idx}",
                )

            coord.release_request(req)
            torch.cuda.synchronize()
        finally:
            coord.prefill_warmup.clear_all()


if __name__ == "__main__":
    unittest.main()
