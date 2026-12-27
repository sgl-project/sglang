"""Invariants for StrideKV periodic KV retrieval reuse in HiSparse.

Guards the five production StrideKV invariants on CUDA:
1. Zero-overhead default (retrieve_stride == 1): zero extra GPU allocations,
   unmodified padded_buffer_size, and bit-identical MLA/MHA swap-in behavior.
2. Startup validation: invalid retrieve_stride values and retrieve_stride > 1
   combined with speculative decoding raise ValueError before serving.
3. Global decode step clock and stride-window tail slots [B .. B + S - 1]:
   tokens written across reuse steps never overwrite each other, remain
   recoverable from host DRAM via _eager_backup_previous_token, and survive
   mid-stride batch row compaction (rid-indexed caches) for both MLA and MHA.
4. Cold-start snap-to-grid (staging and direct admission): warm requests
   incur zero host loads and zero LRU mutations while cold rows retrieve and
   synchronize onto the next global retrieve tick.
5. Mid-stride eviction invalidation and IndexShare prefetch safety: freeing or
   evicting hot slots invalidates only the affected request, warm rows zero
   miss_count_out[bid] so skip layers copy nothing for them, and overlap-safe
   depth-4 pinned ring plans prevent step t+1 from clobbering step t.
6. Dual-variant CUDA Graph capture/replay parity (`StrideKVGraphVariants`):
   `stridekv_reuse` and `stridekv_retrieve` graphs capture without polluting
   counters, switch dynamically across padded buckets (`raw_bs < captured_bs`),
   handle cold-start snaps and mid-stride eviction fallbacks, and match eager
   decode outputs bit-for-bit.
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.hisparse_hook import validate_hisparse
from sglang.srt.layers.attention.graph_variants import (
    STRIDEKV_RETRIEVE,
    STRIDEKV_REUSE,
    StrideKVGraphVariants,
)
from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.mem_cache.allocator.hisparse import HiSparseTokenToKVPoolAllocator
from sglang.srt.mem_cache.hisparse_memory_pool import (
    HiSparseDSATokenToKVPool,
    HiSparseHiCacheBuffer,
)
from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool, ReqToTokenPool
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    alloc_with_pin_memory,
)
from sglang.srt.mem_cache.sparsity.factory import parse_hisparse_config
from sglang.srt.model_executor.runner_utils.capture_mode import (
    _set_capture_attention_variant,
    model_capture_mode,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_device, get_device_module, is_cuda
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

DEVICE = get_device()
PAGE_SIZE = 64
MLA_POOL_SIZE = 4096
MLA_TOP_K = 256
MLA_BUF_SIZE = 512
MLA_KV_DIM = 576
MLA_LAYERS = 2
MAX_NUM_REQS = 8
MAX_CONTEXT_LEN = 2048
HOST_TO_DEVICE_RATIO = 2

M3_POOL_SIZE = 4096
M3_BUF_SIZE = 512
M3_BLOCK_SIZE = 64
M3_TOPK_BLOCKS = 4
M3_HEAD_DIM = 128


def _make_req(rid: str, prefill_len: int) -> FakeReq:
    origin_input_ids = list(range(prefill_len))
    req = FakeReq(
        rid=rid,
        origin_input_ids=origin_input_ids,
        output_ids=[],
        fill_ids=list(origin_input_ids),
        seqlen=prefill_len,
        kv=ReqKvInfo(),
        finished_reason=None,
        hisparse_staging=False,
        staging=False,
    )
    req.finished = lambda: req.finished_reason is not None
    return req


def _mla_token_value(req_tag: int, pos: int, layer_id: int) -> float:
    raw = float((req_tag * 10000 + pos * 7 + layer_id * 3 + 1) % 2048) * 0.25
    return float(torch.tensor(raw, dtype=torch.bfloat16).item())


def _m3_token_value(req_tag: int, pos: int, layer_id: int, is_v: bool) -> float:
    base = (req_tag * 10000 + pos * 5 + layer_id * 11 + (13 if is_v else 1)) % 2048
    return float(torch.tensor(float(base) * 0.25, dtype=torch.bfloat16).item())


class _MLAStack:
    def __init__(
        self,
        *,
        tp_group,
        retrieve_stride: int,
        shared_index_layers: list[bool] | None = None,
    ):
        self.device_pool = HiSparseDSATokenToKVPool(
            size=MLA_POOL_SIZE,
            page_size=PAGE_SIZE,
            kv_lora_rank=512,
            dtype=torch.bfloat16,
            qk_rope_head_dim=64,
            layer_num=MLA_LAYERS,
            device=DEVICE,
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=MLA_KV_DIM,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )
        self.allocator = HiSparseTokenToKVPoolAllocator(
            size=MLA_POOL_SIZE,
            page_size=PAGE_SIZE,
            dtype=torch.bfloat16,
            device=DEVICE,
            kvcache=self.device_pool,
            need_sort=False,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )
        self.req_to_token_pool = ReqToTokenPool(
            size=MAX_NUM_REQS,
            row_width=MAX_CONTEXT_LEN,
            device=DEVICE,
            enable_memory_saver=False,
        )
        self.coordinator = HiSparseCoordinator(
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator,
            top_k=MLA_TOP_K,
            device_buffer_size=MLA_BUF_SIZE,
            device=DEVICE,
            tp_group=tp_group,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
            shared_index_layers=shared_index_layers,
            retrieve_stride=retrieve_stride,
        )

    def admit_via_staging(self, req: FakeReq, req_tag: int) -> int:
        prefill_len = len(req.origin_input_ids)
        self.req_to_token_pool.alloc([req])
        req_pool_idx = req.kv.req_pool_idx
        req.kv.kv_allocated_len = prefill_len
        req.extend_end = prefill_len

        logical_locs = self.allocator.alloc_extend(
            prefix_lens=torch.zeros(1, dtype=torch.int64, device=DEVICE),
            prefix_lens_cpu=torch.zeros(1, dtype=torch.int64, device="cpu"),
            seq_lens=torch.tensor([prefill_len], dtype=torch.int64, device=DEVICE),
            seq_lens_cpu=torch.tensor([prefill_len], dtype=torch.int64, device="cpu"),
            last_loc=torch.tensor([-1], dtype=torch.int64, device=DEVICE),
            extend_num_tokens=prefill_len,
        )
        assert logical_locs is not None
        self.req_to_token_pool.req_to_token[req_pool_idx, :prefill_len] = logical_locs
        phys_locs = self.device_pool.translate_loc_from_full_to_hisparse_device(
            logical_locs
        )
        for layer_id in range(MLA_LAYERS):
            vals = torch.tensor(
                [_mla_token_value(req_tag, p, layer_id) for p in range(prefill_len)],
                dtype=torch.bfloat16,
                device=DEVICE,
            ).view(prefill_len, 1, 1)
            self.device_pool.kv_buffer[layer_id][phys_locs] = vals.expand(
                prefill_len, 1, MLA_KV_DIM
            )

        self.coordinator.admit_request_into_staging(req)
        self.coordinator.write_staging_stream.synchronize()
        ready_dst = KeyedReqList(ListKind.DECODING)
        moved = self.coordinator.move_ready_reqs(ready_dst)
        assert req in moved
        return req_pool_idx

    def admit_direct(self, req: FakeReq, req_tag: int) -> int:
        prefill_len = len(req.origin_input_ids)
        self.req_to_token_pool.alloc([req])
        req_pool_idx = req.kv.req_pool_idx
        req.kv.kv_allocated_len = prefill_len
        req.extend_end = prefill_len

        logical_locs = self.allocator.alloc_logical_only(
            prefix_lens=torch.zeros(1, dtype=torch.int64, device=DEVICE),
            prefix_lens_cpu=torch.zeros(1, dtype=torch.int64, device="cpu"),
            seq_lens=torch.tensor([prefill_len], dtype=torch.int64, device=DEVICE),
            seq_lens_cpu=torch.tensor([prefill_len], dtype=torch.int64, device="cpu"),
            last_loc=torch.tensor([-1], dtype=torch.int64, device=DEVICE),
            extend_num_tokens=prefill_len,
        )
        assert logical_locs is not None
        self.req_to_token_pool.req_to_token[req_pool_idx, :prefill_len] = logical_locs

        host_locs = self.coordinator.mem_pool_host.alloc_paged_token_slots(
            self.coordinator.req_to_host_pool,
            self.coordinator.req_to_host_pool_allocated_len,
            req_pool_idx,
            0,
            prefill_len,
        )
        host_locs_cpu = host_locs.cpu()
        for layer_id in range(MLA_LAYERS):
            vals = torch.tensor(
                [_mla_token_value(req_tag, p, layer_id) for p in range(prefill_len)],
                dtype=torch.bfloat16,
                device="cpu",
            ).view(prefill_len, 1, 1)
            self.coordinator.mem_pool_host.kv_buffer[layer_id][host_locs_cpu] = (
                vals.expand(prefill_len, 1, MLA_KV_DIM)
            )

        self.coordinator.admit_request_direct(req)
        return req_pool_idx

    def step_decode(
        self,
        reqs: list[FakeReq],
        req_tags: list[int],
        top_k_tokens: torch.Tensor,
        *,
        stage_separately: bool = False,
    ):
        bs = len(reqs)
        rids_list = [r.kv.req_pool_idx for r in reqs]
        prev_lens_list = [r.kv.kv_allocated_len for r in reqs]
        last_locs = torch.tensor(
            [
                int(self.req_to_token_pool.req_to_token[rid, plen - 1].item())
                for rid, plen in zip(rids_list, prev_lens_list)
            ],
            dtype=torch.int64,
            device=DEVICE,
        )
        prev_lens_cpu = torch.tensor(prev_lens_list, dtype=torch.int64, device="cpu")
        prev_lens_gpu = prev_lens_cpu.to(DEVICE)
        out_cache_loc = self.allocator.alloc_decode(
            prev_lens_gpu, prev_lens_cpu, last_locs
        )
        assert out_cache_loc is not None

        new_lens_list = [plen + 1 for plen in prev_lens_list]
        for r, rid, plen, loc in zip(reqs, rids_list, prev_lens_list, out_cache_loc):
            self.req_to_token_pool.req_to_token[rid, plen] = loc
            r.kv.kv_allocated_len = plen + 1
            r.seqlen = plen + 1

        req_pool_indices_cpu = torch.tensor(rids_list, dtype=torch.int64, device="cpu")
        req_pool_indices_gpu = req_pool_indices_cpu.to(DEVICE)
        seq_lens_cpu = torch.tensor(new_lens_list, dtype=torch.int64, device="cpu")
        seq_lens_gpu = seq_lens_cpu.to(DEVICE)

        plan = self.coordinator.map_last_loc_to_buffer(
            seq_lens_gpu,
            out_cache_loc,
            req_pool_indices_gpu,
            seq_lens_cpu,
            req_pool_indices_cpu,
        )
        if not stage_separately:
            self.coordinator.wait_for_pending_backup()
            self.coordinator.num_real_reqs.fill_(bs)
            if plan is not None:
                self.coordinator.stage_stridekv_step_plan(plan)

        # Write newly generated token's KV into translated physical slot.
        phys_write_locs = self.device_pool.translate_loc_from_full_to_hisparse_device(
            out_cache_loc
        )
        for layer_id in range(MLA_LAYERS):
            for b, (tag, new_len) in enumerate(zip(req_tags, new_lens_list)):
                pos = new_len - 1
                self.device_pool.kv_buffer[layer_id][phys_write_locs[b]] = (
                    _mla_token_value(tag, pos, layer_id)
                )

        if stage_separately:
            return plan, req_pool_indices_gpu, seq_lens_gpu, phys_write_locs

        layer_locs = []
        for layer_id in range(MLA_LAYERS):
            locs = self.coordinator.swap_in_selected_pages(
                req_pool_indices_gpu,
                seq_lens_gpu,
                top_k_tokens,
                layer_id,
            )
            layer_locs.append(locs.clone())
        return plan, layer_locs, phys_write_locs

    def destroy(self) -> None:
        self.coordinator.write_staging_stream.synchronize()
        self.coordinator.decode_backup_stream.synchronize()
        if self.coordinator.enable_prefetch:
            self.coordinator.prefetch_stream.synchronize()


class _M3Stack:
    """MiniMax-M3 hybrid stack: 2 dense layers [0, 1] + 2 sparse layers [2, 3]."""

    def __init__(self, *, tp_group, retrieve_stride: int):
        self.dense_layers = [0, 1]
        self.sparse_layers = [2, 3]
        self.kv_pool = MiniMaxSparseKVPool(
            size=M3_POOL_SIZE,
            page_size=PAGE_SIZE,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=M3_HEAD_DIM,
            idx_head_dim=M3_HEAD_DIM,
            dense_layer_ids=self.dense_layers,
            sparse_layer_ids=self.sparse_layers,
            device=DEVICE,
            disable_value_sparse_layer_ids=[3],
            enable_memory_saver=False,
            start_layer=0,
            end_layer=4,
            enable_hisparse=True,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )
        self.allocator = HiSparseTokenToKVPoolAllocator(
            size=M3_POOL_SIZE,
            page_size=PAGE_SIZE,
            dtype=torch.bfloat16,
            device=DEVICE,
            kvcache=self.kv_pool,
            need_sort=False,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )
        self.req_to_token_pool = ReqToTokenPool(
            size=MAX_NUM_REQS,
            row_width=MAX_CONTEXT_LEN,
            device=DEVICE,
            enable_memory_saver=False,
        )
        self.coordinator = HiSparseCoordinator(
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator,
            top_k=M3_TOPK_BLOCKS * M3_BLOCK_SIZE,
            device_buffer_size=M3_BUF_SIZE,
            device=DEVICE,
            tp_group=tp_group,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
            retrieve_stride=retrieve_stride,
        )
        if self.coordinator.enable_stridekv:
            self.coordinator.configure_m3_stridekv(
                sparse_block_size=M3_BLOCK_SIZE,
                max_topk_blocks=M3_TOPK_BLOCKS,
            )

    def admit_via_staging(self, req: FakeReq, req_tag: int) -> int:
        prefill_len = len(req.origin_input_ids)
        self.req_to_token_pool.alloc([req])
        req_pool_idx = req.kv.req_pool_idx
        req.kv.kv_allocated_len = prefill_len
        req.extend_end = prefill_len

        logical_locs = self.allocator.alloc_extend(
            prefix_lens=torch.zeros(1, dtype=torch.int64, device=DEVICE),
            prefix_lens_cpu=torch.zeros(1, dtype=torch.int64, device="cpu"),
            seq_lens=torch.tensor([prefill_len], dtype=torch.int64, device=DEVICE),
            seq_lens_cpu=torch.tensor([prefill_len], dtype=torch.int64, device="cpu"),
            last_loc=torch.tensor([-1], dtype=torch.int64, device=DEVICE),
            extend_num_tokens=prefill_len,
        )
        assert logical_locs is not None
        self.req_to_token_pool.req_to_token[req_pool_idx, :prefill_len] = logical_locs
        phys_locs = self.kv_pool.translate_loc_from_full_to_hisparse_device(
            logical_locs
        )
        for lid in self.sparse_layers:
            k_buf = self.kv_pool.main_pool.get_key_buffer(lid)
            v_buf = self.kv_pool.main_pool.get_value_buffer(lid)
            k_vals = torch.tensor(
                [_m3_token_value(req_tag, p, lid, False) for p in range(prefill_len)],
                dtype=torch.bfloat16,
                device=DEVICE,
            ).view(prefill_len, 1, 1)
            v_vals = torch.tensor(
                [_m3_token_value(req_tag, p, lid, True) for p in range(prefill_len)],
                dtype=torch.bfloat16,
                device=DEVICE,
            ).view(prefill_len, 1, 1)
            k_buf[phys_locs] = k_vals.expand(prefill_len, 1, M3_HEAD_DIM)
            v_buf[phys_locs] = v_vals.expand(prefill_len, 1, M3_HEAD_DIM)

        self.coordinator.admit_request_into_staging(req)
        self.coordinator.write_staging_stream.synchronize()
        ready_dst = KeyedReqList(ListKind.DECODING)
        moved = self.coordinator.move_ready_reqs(ready_dst)
        assert req in moved
        return req_pool_idx

    def step_decode(
        self,
        reqs: list[FakeReq],
        req_tags: list[int],
        top_k_blocks: torch.Tensor,
    ):
        bs = len(reqs)
        rids_list = [r.kv.req_pool_idx for r in reqs]
        prev_lens_list = [r.kv.kv_allocated_len for r in reqs]
        last_locs = torch.tensor(
            [
                int(self.req_to_token_pool.req_to_token[rid, plen - 1].item())
                for rid, plen in zip(rids_list, prev_lens_list)
            ],
            dtype=torch.int64,
            device=DEVICE,
        )
        prev_lens_cpu = torch.tensor(prev_lens_list, dtype=torch.int64, device="cpu")
        prev_lens_gpu = prev_lens_cpu.to(DEVICE)
        out_cache_loc = self.allocator.alloc_decode(
            prev_lens_gpu, prev_lens_cpu, last_locs
        )
        assert out_cache_loc is not None

        new_lens_list = [plen + 1 for plen in prev_lens_list]
        for r, rid, plen, loc in zip(reqs, rids_list, prev_lens_list, out_cache_loc):
            self.req_to_token_pool.req_to_token[rid, plen] = loc
            r.kv.kv_allocated_len = plen + 1
            r.seqlen = plen + 1

        req_pool_indices_cpu = torch.tensor(rids_list, dtype=torch.int64, device="cpu")
        req_pool_indices_gpu = req_pool_indices_cpu.to(DEVICE)
        seq_lens_cpu = torch.tensor(new_lens_list, dtype=torch.int64, device="cpu")
        seq_lens_gpu = seq_lens_cpu.to(DEVICE)

        plan = self.coordinator.map_last_loc_to_buffer(
            seq_lens_gpu,
            out_cache_loc,
            req_pool_indices_gpu,
            seq_lens_cpu,
            req_pool_indices_cpu,
        )
        self.coordinator.wait_for_pending_backup()
        self.coordinator.num_real_reqs.fill_(bs)
        if plan is not None:
            self.coordinator.stage_stridekv_step_plan(plan)

        phys_write_locs = self.kv_pool.translate_loc_from_full_to_hisparse_device(
            out_cache_loc
        )
        for lid in self.sparse_layers:
            k_buf = self.kv_pool.main_pool.get_key_buffer(lid)
            v_buf = self.kv_pool.main_pool.get_value_buffer(lid)
            for b, (tag, new_len) in enumerate(zip(req_tags, new_lens_list)):
                pos = new_len - 1
                k_buf[phys_write_locs[b]] = _m3_token_value(tag, pos, lid, False)
                v_buf[phys_write_locs[b]] = _m3_token_value(tag, pos, lid, True)

        layer_locs = {}
        layer_blks = {}
        for lid in self.sparse_layers:
            blks = top_k_blocks.clone()
            if (
                self.coordinator.enable_stridekv
                and self.coordinator.is_current_step_pure_reuse()
            ):
                gathered_blks = self.coordinator.gather_reuse_topk_blocks(
                    req_pool_indices_gpu, lid, M3_TOPK_BLOCKS
                )
                locs = self.coordinator.gather_reuse_selected_blocks(
                    req_pool_indices_gpu, lid, M3_TOPK_BLOCKS * M3_BLOCK_SIZE
                )
                layer_blks[lid] = gathered_blks[0].clone()
                layer_locs[lid] = locs.clone()
            else:
                locs = self.coordinator.swap_in_selected_blocks(
                    req_pool_indices_gpu,
                    seq_lens_gpu,
                    blks,
                    lid,
                    M3_BLOCK_SIZE,
                )
                layer_blks[lid] = blks.clone()
                layer_locs[lid] = locs.clone()
        return plan, layer_locs, layer_blks, phys_write_locs

    def destroy(self) -> None:
        self.coordinator.write_staging_stream.synchronize()
        self.coordinator.decode_backup_stream.synchronize()
        if self.coordinator.enable_prefetch:
            self.coordinator.prefetch_stream.synchronize()


class TestHiSparseStrideKV(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not is_cuda():
            raise unittest.SkipTest("StrideKV HiSparse tests require CUDA.")
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29597")
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="gloo", rank=0, world_size=1)
        cls.tp_group = torch.distributed.group.WORLD
        cls._original_alloc = ALLOC_MEMORY_FUNCS[DEVICE]
        ALLOC_MEMORY_FUNCS[DEVICE] = alloc_with_pin_memory

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_original_alloc"):
            ALLOC_MEMORY_FUNCS[DEVICE] = cls._original_alloc

    def test_startup_config_validation(self):
        for bad_val in (0, -2, True, "4"):
            cfg_json = (
                f'{{"top_k": 512, "device_buffer_size": 1024, '
                f'"retrieve_stride": {bad_val!r}}}'
                if not isinstance(bad_val, bool)
                else '{"top_k": 512, "device_buffer_size": 1024, "retrieve_stride": true}'
            )
            if isinstance(bad_val, str):
                cfg_json = (
                    '{"top_k": 512, "device_buffer_size": 1024, "retrieve_stride": "4"}'
                )
            with get_context().override_server_args(hisparse_config=cfg_json):
                with self.assertRaisesRegex(ValueError, "retrieve_stride"):
                    parse_hisparse_config()

        with get_context().override_server_args(
            hisparse_config='{"top_k": 512, "device_buffer_size": 1024, "retrieve_stride": 4}'
        ):
            parsed = parse_hisparse_config()
            self.assertEqual(parsed.retrieve_stride, 4)

        server_args = ServerArgs(
            model_path="dummy",
            enable_hisparse=True,
            disable_radix_cache=True,
            hisparse_config='{"top_k": 512, "device_buffer_size": 1024, "retrieve_stride": 2}',
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
        )
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"])
        )
        with (
            patch(
                "sglang.srt.arg_groups.hisparse_hook.model_config_of",
                return_value=model_config,
            ),
            patch(
                "sglang.srt.configs.model_config.is_deepseek_dsa",
                return_value=True,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "retrieve_stride > 1"):
                validate_hisparse(server_args)

    def test_stride1_zero_overhead_and_exact_parity_mla_and_mha(self):
        mla_a = _MLAStack(tp_group=self.tp_group, retrieve_stride=1)
        mla_b = _MLAStack(tp_group=self.tp_group, retrieve_stride=1)
        try:
            self.assertFalse(mla_a.coordinator.enable_stridekv)
            self.assertEqual(mla_a.coordinator.stridekv_gpu_memory_bytes(), 0)
            self.assertIsNone(mla_a.coordinator.req_cached_device_locs)
            self.assertEqual(
                mla_a.coordinator.padded_buffer_size, MLA_BUF_SIZE + PAGE_SIZE
            )

            req_a = _make_req("mla-a", 700)
            req_b = _make_req("mla-b", 700)
            rid_a = mla_a.admit_via_staging(req_a, 1)
            rid_b = mla_b.admit_via_staging(req_b, 1)
            self.assertEqual(rid_a, rid_b)

            for step in range(12):
                cur_len = req_a.kv.kv_allocated_len + 1
                start = (step * 37) % (cur_len - MLA_TOP_K)
                topk = (
                    torch.arange(
                        start, start + MLA_TOP_K, dtype=torch.int32, device=DEVICE
                    )
                    .unsqueeze(0)
                    .contiguous()
                )
                topk[0, -1] = cur_len - 1
                plan_a, locs_a, _ = mla_a.step_decode([req_a], [1], topk)
                plan_b, locs_b, _ = mla_b.step_decode([req_b], [1], topk)
                self.assertIsNone(plan_a)
                self.assertIsNone(plan_b)
                for lid in range(MLA_LAYERS):
                    self.assertTrue(torch.equal(locs_a[lid], locs_b[lid]))
                    vals_a = mla_a.device_pool.kv_buffer[lid][locs_a[lid][0]][:, 0, 0]
                    expected = torch.tensor(
                        [_mla_token_value(1, int(p), lid) for p in topk[0].tolist()],
                        dtype=torch.bfloat16,
                        device=DEVICE,
                    )
                    self.assertTrue(torch.equal(vals_a, expected))
            self.assertTrue(
                torch.equal(mla_a.coordinator.lru_slots, mla_b.coordinator.lru_slots)
            )
            self.assertTrue(
                torch.equal(
                    mla_a.coordinator.req_device_buffer_tokens,
                    mla_b.coordinator.req_device_buffer_tokens,
                )
            )
        finally:
            mla_a.destroy()
            mla_b.destroy()

        m3 = _M3Stack(tp_group=self.tp_group, retrieve_stride=1)
        try:
            self.assertFalse(m3.coordinator.enable_stridekv)
            self.assertEqual(m3.coordinator.stridekv_gpu_memory_bytes(), 0)
            self.assertIsNone(m3.coordinator.req_cached_device_locs)
            self.assertIsNone(m3.coordinator.req_cached_topk_blocks)
            req = _make_req("m3-s1", 700)
            m3.admit_via_staging(req, 2)
            for step in range(12):
                cur_len = req.kv.kv_allocated_len + 1
                last_blk = (cur_len - 1) // M3_BLOCK_SIZE
                blks = torch.tensor(
                    [[0, (step % 4) + 1, last_blk - 1, last_blk]],
                    dtype=torch.int32,
                    device=DEVICE,
                )
                plan, layer_locs, _, _ = m3.step_decode([req], [2], blks)
                self.assertIsNone(plan)
                for lid in m3.sparse_layers:
                    slots = layer_locs[lid][0]
                    k_buf = m3.kv_pool.main_pool.get_key_buffer(lid)
                    v_buf = m3.kv_pool.main_pool.get_value_buffer(lid)
                    for bi, blk_id in enumerate(blks[0].tolist()):
                        for off in range(M3_BLOCK_SIZE):
                            pos = blk_id * M3_BLOCK_SIZE + off
                            slot = int(slots[bi * M3_BLOCK_SIZE + off].item())
                            if pos < cur_len:
                                self.assertGreater(slot, 0)
                                self.assertEqual(
                                    float(k_buf[slot, 0, 0].item()),
                                    _m3_token_value(2, pos, lid, False),
                                )
                                self.assertEqual(
                                    float(v_buf[slot, 0, 0].item()),
                                    _m3_token_value(2, pos, lid, True),
                                )
                            else:
                                self.assertEqual(slot, -1)
        finally:
            m3.destroy()

    def test_global_clock_stride_window_ring_and_host_recall_mla_and_mha(self):
        # Part 1: MLA stride=4 across 20 decode steps with mid-stride batch compaction.
        mla = _MLAStack(tp_group=self.tp_group, retrieve_stride=4)
        try:
            self.assertTrue(mla.coordinator.enable_stridekv)
            max_req_slots = mla.req_to_token_pool.req_to_token.shape[0]
            self.assertEqual(
                mla.coordinator.req_cached_device_locs.shape,
                (MLA_LAYERS, max_req_slots, MLA_TOP_K + 3),
            )
            self.assertGreater(mla.coordinator.stridekv_gpu_memory_bytes(), 0)

            req0 = _make_req("mla-r0", 700)
            req1 = _make_req("mla-r1", 720)
            rid0 = mla.admit_via_staging(req0, 1)
            rid1 = mla.admit_via_staging(req1, 2)
            active_reqs = [req0, req1]
            active_tags = [1, 2]

            window_written_slots: dict[int, list[tuple[int, int]]] = {
                rid0: [],
                rid1: [],
            }
            for step in range(20):
                # Drop row 0 mid-stride at step 6 (a reuse step!) to test rid-indexed compaction.
                if step == 6:
                    mla.coordinator.release_request(req0)
                    mla.req_to_token_pool.free(req0)
                    active_reqs = [req1]
                    active_tags = [2]

                bs = len(active_reqs)
                topk = torch.empty((bs, MLA_TOP_K), dtype=torch.int32, device=DEVICE)
                for b, r in enumerate(active_reqs):
                    cur_len = r.kv.kv_allocated_len + 1
                    # Include recently generated tokens on retrieve steps to verify host recall.
                    tail_start = cur_len - MLA_TOP_K
                    topk[b] = torch.arange(
                        tail_start, cur_len, dtype=torch.int32, device=DEVICE
                    )

                plan, layer_locs, write_locs = mla.step_decode(
                    active_reqs, active_tags, topk
                )
                is_global_retrieve = (step % 4) == 0
                if is_global_retrieve:
                    self.assertFalse(plan.is_pure_reuse)
                    for r in active_reqs:
                        window_written_slots[r.kv.req_pool_idx] = []
                else:
                    self.assertTrue(plan.is_pure_reuse)

                for b, (r, tag) in enumerate(zip(active_reqs, active_tags)):
                    rid = r.kv.req_pool_idx
                    cur_pos = r.kv.kv_allocated_len - 1
                    w_loc = int(write_locs[b].item())
                    window_written_slots[rid].append((cur_pos, w_loc))
                    # Every slot in the current stride window [B .. B + w] must be distinct
                    # and hold its own uncorrupted KV payload in GPU HBM.
                    seen_locs = [slot for _, slot in window_written_slots[rid]]
                    self.assertEqual(len(seen_locs), len(set(seen_locs)))
                    for lid in range(MLA_LAYERS):
                        for saved_pos, saved_slot in window_written_slots[rid]:
                            self.assertEqual(
                                float(
                                    mla.device_pool.kv_buffer[lid][
                                        saved_slot, 0, 0
                                    ].item()
                                ),
                                _mla_token_value(tag, saved_pos, lid),
                            )
                        # On reuse steps, tail column top_k + w - 1 must carry w_loc.
                        w = int(plan.window_offset_cpu[b].item())
                        if w >= 1:
                            self.assertEqual(
                                int(layer_locs[lid][b, MLA_TOP_K + w - 1].item()),
                                w_loc,
                            )
                        else:
                            # On retrieve steps, all recently generated tokens recalled from host!
                            vals = mla.device_pool.kv_buffer[lid][
                                layer_locs[lid][b, :MLA_TOP_K]
                            ][:, 0, 0]
                            expected = torch.tensor(
                                [
                                    _mla_token_value(tag, int(p), lid)
                                    for p in topk[b].tolist()
                                ],
                                dtype=torch.bfloat16,
                                device=DEVICE,
                            )
                            self.assertTrue(torch.equal(vals, expected))

            s = mla.coordinator.stridekv_stats
            self.assertEqual(s.total_decode_steps, 20)
            self.assertEqual(s.retrieve_steps, 5)
            self.assertEqual(s.pure_reuse_steps, 15)
            self.assertEqual(s.swap_in_layer_launches, 5 * MLA_LAYERS)
            self.assertEqual(s.reuse_gather_layer_launches, 15 * MLA_LAYERS)
        finally:
            mla.destroy()

        # Part 2: MiniMax-M3 MHA stride=4 verifying sparse-layers-only allocation,
        # block-boundary refresh, intra-block tail updates, and host recall.
        m3 = _M3Stack(tp_group=self.tp_group, retrieve_stride=4)
        try:
            # 2 dense + 2 sparse layers -> strictly 2 sparse layers allocated!
            self.assertEqual(m3.coordinator.req_cached_device_locs.shape[0], 2)
            self.assertEqual(m3.coordinator.req_cached_topk_blocks.shape[0], 2)
            m3_req_slots = m3.req_to_token_pool.req_to_token.shape[0]
            self.assertEqual(
                m3.coordinator.req_cached_device_locs.shape,
                (2, m3_req_slots, M3_TOPK_BLOCKS * M3_BLOCK_SIZE),
            )
            # Start at 700 (700 % 64 == 60): crosses block boundary 704 -> 705 mid-stride!
            req = _make_req("m3-r0", 700)
            m3.admit_via_staging(req, 3)

            for step in range(16):
                cur_len = req.kv.kv_allocated_len + 1
                last_blk = (cur_len - 1) // M3_BLOCK_SIZE
                blks = torch.tensor(
                    [[0, 2, last_blk - 1, last_blk]],
                    dtype=torch.int32,
                    device=DEVICE,
                )
                plan, layer_locs, layer_blks, _ = m3.step_decode([req], [3], blks)
                for lid in m3.sparse_layers:
                    slots = layer_locs[lid][0]
                    used_blks = layer_blks[lid][0].tolist()
                    self.assertIn(last_blk, used_blks)
                    k_buf = m3.kv_pool.main_pool.get_key_buffer(lid)
                    v_buf = m3.kv_pool.main_pool.get_value_buffer(lid)
                    for bi, blk_id in enumerate(used_blks):
                        for off in range(M3_BLOCK_SIZE):
                            pos = blk_id * M3_BLOCK_SIZE + off
                            slot = int(slots[bi * M3_BLOCK_SIZE + off].item())
                            if pos < cur_len:
                                self.assertGreater(slot, 0)
                                self.assertEqual(
                                    float(k_buf[slot, 0, 0].item()),
                                    _m3_token_value(3, pos, lid, False),
                                )
                                self.assertEqual(
                                    float(v_buf[slot, 0, 0].item()),
                                    _m3_token_value(3, pos, lid, True),
                                )
                            else:
                                self.assertEqual(slot, -1)
            s = m3.coordinator.stridekv_stats
            self.assertEqual(s.total_decode_steps, 16)
            self.assertGreater(s.pure_reuse_steps, 0)
            self.assertEqual(s.swap_in_layer_launches, s.retrieve_steps * 2)
            self.assertEqual(s.reuse_gather_layer_launches, s.pure_reuse_steps * 2)
        finally:
            m3.destroy()

    def test_cold_start_snap_to_grid_staging_and_direct(self):
        for admit_mode in ("staging", "direct"):
            mla = _MLAStack(tp_group=self.tp_group, retrieve_stride=4)
            try:
                req0 = _make_req(f"warm-{admit_mode}", 700)
                rid0 = mla.admit_via_staging(req0, 1)

                # Step 0 (global retrieve tick 0): req0 populates hot buffer.
                topk0 = (
                    torch.arange(0, MLA_TOP_K, dtype=torch.int32, device=DEVICE)
                    .unsqueeze(0)
                    .contiguous()
                )
                plan0, _, _ = mla.step_decode([req0], [1], topk0)
                self.assertFalse(plan0.is_pure_reuse)

                # Snapshot warm req0 LRU and poison req0's host DRAM for positions 0..TOP_K-1.
                lru_before = mla.coordinator.lru_slots[:, rid0, :].clone()
                host_locs_r0 = mla.coordinator.req_to_host_pool[rid0, :MLA_TOP_K].cpu()
                for lid in range(MLA_LAYERS):
                    mla.coordinator.mem_pool_host.kv_buffer[lid][host_locs_r0] = -999.0

                # Step 1 (reuse tick 1): admit cold req1 mid-stride!
                req1 = _make_req(f"cold-{admit_mode}", 740)
                if admit_mode == "staging":
                    rid1 = mla.admit_via_staging(req1, 5)
                else:
                    rid1 = mla.admit_direct(req1, 5)

                topk_mixed = torch.stack(
                    [
                        torch.arange(
                            100, 100 + MLA_TOP_K, dtype=torch.int32, device=DEVICE
                        ),
                        torch.arange(
                            200, 200 + MLA_TOP_K, dtype=torch.int32, device=DEVICE
                        ),
                    ],
                    dim=0,
                )
                plan1, locs1, _ = mla.step_decode([req0, req1], [1, 5], topk_mixed)
                self.assertFalse(plan1.is_pure_reuse)
                self.assertEqual(plan1.retrieve_mask_cpu.tolist(), [0, 1])
                self.assertEqual(plan1.window_offset_cpu.tolist(), [1, 0])
                self.assertEqual(mla.coordinator.stridekv_stats.cold_start_snap_rows, 1)

                # Warm req0 MUST have zero LRU mutation and zero poisoned host loads!
                self.assertTrue(
                    torch.equal(mla.coordinator.lru_slots[:, rid0, :], lru_before)
                )
                for lid in range(MLA_LAYERS):
                    warm_vals = mla.device_pool.kv_buffer[lid][
                        locs1[lid][0, :MLA_TOP_K]
                    ][:, 0, 0]
                    self.assertFalse(torch.any(warm_vals < 0).item())
                    # Cold req1 MUST have retrieved its exact KV payload from host!
                    cold_vals = mla.device_pool.kv_buffer[lid][
                        locs1[lid][1, :MLA_TOP_K]
                    ][:, 0, 0]
                    expected_cold = torch.tensor(
                        [
                            _mla_token_value(5, p, lid)
                            for p in range(200, 200 + MLA_TOP_K)
                        ],
                        dtype=torch.bfloat16,
                        device=DEVICE,
                    )
                    self.assertTrue(torch.equal(cold_vals, expected_cold))

                # Step 2 (reuse tick 2): BOTH req0 and req1 are now warm -> pure reuse!
                plan2, _, _ = mla.step_decode([req0, req1], [1, 5], topk_mixed)
                self.assertTrue(plan2.is_pure_reuse)
                self.assertEqual(plan2.window_offset_cpu.tolist(), [2, 1])
                self.assertTrue(
                    torch.equal(mla.coordinator.lru_slots[:, rid0, :], lru_before)
                )

                # Step 3 (reuse tick 3): still pure reuse; Step 4 (tick 4): BOTH snap onto global grid!
                plan3, _, _ = mla.step_decode([req0, req1], [1, 5], topk_mixed)
                self.assertTrue(plan3.is_pure_reuse)
                self.assertEqual(plan3.window_offset_cpu.tolist(), [3, 2])

                # Restore req0 host DRAM before global retrieve tick 4.
                for lid in range(MLA_LAYERS):
                    restored = torch.tensor(
                        [_mla_token_value(1, p, lid) for p in range(MLA_TOP_K)],
                        dtype=torch.bfloat16,
                        device="cpu",
                    ).view(MLA_TOP_K, 1, 1)
                    mla.coordinator.mem_pool_host.kv_buffer[lid][host_locs_r0] = (
                        restored.expand(MLA_TOP_K, 1, MLA_KV_DIM)
                    )
                plan4, _, _ = mla.step_decode([req0, req1], [1, 5], topk_mixed)
                self.assertFalse(plan4.is_pure_reuse)
                self.assertEqual(plan4.retrieve_mask_cpu.tolist(), [1, 1])
                self.assertEqual(plan4.window_offset_cpu.tolist(), [0, 0])
                self.assertNotEqual(rid0, rid1)
            finally:
                mla.destroy()

    def test_mid_stride_eviction_invalidation_and_indexshare_prefetch(self):
        mla = _MLAStack(
            tp_group=self.tp_group,
            retrieve_stride=4,
            shared_index_layers=[False, True],
        )
        try:
            self.assertTrue(mla.coordinator.enable_prefetch)
            req0 = _make_req("idxshare-r0", 700)
            req1 = _make_req("idxshare-r1", 720)
            rid0 = mla.admit_via_staging(req0, 1)
            rid1 = mla.admit_via_staging(req1, 2)

            topk = torch.stack(
                [
                    torch.arange(0, MLA_TOP_K, dtype=torch.int32, device=DEVICE),
                    torch.arange(64, 64 + MLA_TOP_K, dtype=torch.int32, device=DEVICE),
                ],
                dim=0,
            )
            # Step 0: global retrieve tick populates both anchor layer 0 and skip layer 1.
            plan0, locs0, _ = mla.step_decode([req0, req1], [1, 2], topk)
            self.assertFalse(plan0.is_pure_reuse)
            self.assertTrue(torch.equal(locs0[0], locs0[1]))

            # (a) Mid-stride hot-buffer eviction on rid1 ONLY!
            mla.coordinator.evict_hot_buffer_slots(rid1)
            self.assertFalse(bool(mla.coordinator.req_cache_valid[rid1]))
            self.assertTrue(bool(mla.coordinator.req_cache_valid[rid0]))
            self.assertEqual(mla.coordinator.stridekv_stats.eviction_invalidations, 1)

            # Poison rid0's hot-buffer LRU check & step 1 (reuse tick 1):
            # rid0 stays warm (miss_count_out[0] == 0!), rid1 falls back to host retrieval!
            lru0_before = mla.coordinator.lru_slots[0, rid0, :].clone()
            plan1, locs1, _ = mla.step_decode([req0, req1], [1, 2], topk)
            self.assertFalse(plan1.is_pure_reuse)
            self.assertEqual(plan1.retrieve_mask_cpu.tolist(), [0, 1])
            self.assertEqual(int(mla.coordinator._miss_count[0].item()), 0)
            self.assertGreater(int(mla.coordinator._miss_count[1].item()), 0)
            self.assertTrue(
                torch.equal(mla.coordinator.lru_slots[0, rid0, :], lru0_before)
            )
            # Verify skip layer 1 received exact KV bytes for rid1 via copy_cache_planned_mla!
            skip_vals_r1 = mla.device_pool.kv_buffer[1][locs1[1][1, :MLA_TOP_K]][
                :, 0, 0
            ]
            expected_r1_l1 = torch.tensor(
                [_mla_token_value(2, p, 1) for p in range(64, 64 + MLA_TOP_K)],
                dtype=torch.bfloat16,
                device=DEVICE,
            )
            self.assertTrue(torch.equal(skip_vals_r1, expected_r1_l1))

            # Step 2 (reuse tick 2): pure reuse -> skip layer 1 returns exact lockstep slots!
            plan2, locs2, _ = mla.step_decode([req0, req1], [1, 2], topk)
            self.assertTrue(plan2.is_pure_reuse)
            self.assertTrue(torch.equal(locs2[0], locs2[1]))

            # (b) Mid-stride allocator free_hisparse_indices on one page owned by rid1:
            one_page_slot = mla.coordinator.req_to_device_buffer[
                rid1, :PAGE_SIZE
            ].clone()
            mla.allocator.free_hisparse_indices(one_page_slot)
            self.assertFalse(bool(mla.coordinator.req_cache_valid[rid1]))
            self.assertTrue(bool(mla.coordinator.req_cache_valid[rid0]))
            self.assertEqual(mla.coordinator.stridekv_stats.eviction_invalidations, 2)
            # Re-allocate that page back into rid1 cleanly before release.
            re_alloc = mla.allocator.hisparse_attn_allocator.alloc(PAGE_SIZE)
            self.assertIsNotNone(re_alloc)
            mla.coordinator.req_to_device_buffer[rid1, :PAGE_SIZE] = re_alloc
            mla.coordinator.req_device_buffer_token_locs[:, rid1, :PAGE_SIZE] = (
                re_alloc.to(torch.int32)
            )

            # (c) Release rid1 + recycle req_pool_idx -> must start cold (cache_valid=False)!
            mla.coordinator.release_request(req1)
            mla.req_to_token_pool.free(req1)
            self.assertFalse(bool(mla.coordinator.req_cache_valid[rid1]))
            self.assertTrue(
                torch.all(
                    mla.coordinator.req_cached_device_locs[:, rid1, :] == -1
                ).item()
            )

            # (d) HiSparseHiCacheBuffer demotion invalidation hook:
            hicache_buf = HiSparseHiCacheBuffer(
                req_to_token_pool=mla.req_to_token_pool,
                token_to_kv_pool=mla.device_pool,
                top_k=MLA_TOP_K,
                buffer_tokens=MLA_BUF_SIZE,
                block_size=256,
                device=DEVICE,
                retrieve_stride=4,
            )
            self.assertTrue(hicache_buf.enable_stridekv)
            hicache_buf.req_cache_valid[rid0] = True
            hicache_buf.invalidate_requests_on_demote([rid0])
            self.assertFalse(bool(hicache_buf.req_cache_valid[rid0]))
        finally:
            mla.destroy()

    def test_overlap_plan_ring_stream_safety(self):
        mla = _MLAStack(tp_group=self.tp_group, retrieve_stride=4)
        try:
            forward_stream = get_device_module().Stream()
            mla.coordinator.set_decode_producer_stream(forward_stream)

            req0 = _make_req("ovl-r0", 700)
            req1 = _make_req("ovl-r1", 720)
            rid0 = mla.admit_via_staging(req0, 1)

            topk0 = (
                torch.arange(0, MLA_TOP_K, dtype=torch.int32, device=DEVICE)
                .unsqueeze(0)
                .contiguous()
            )
            # Step 0: prepare on schedule stream, then run on forward_stream.
            plan0, rpi0, sl0, _ = mla.step_decode(
                [req0], [1], topk0, stage_separately=True
            )
            with get_device_module().stream(forward_stream):
                forward_stream.wait_stream(get_device_module().default_stream())
                mla.coordinator.wait_for_pending_backup()
                mla.coordinator.num_real_reqs.fill_(1)
                mla.coordinator.stage_stridekv_step_plan(plan0)
                mla.coordinator.swap_in_selected_pages(rpi0, sl0, topk0, 0)
                mla.coordinator.swap_in_selected_pages(rpi0, sl0, topk0, 1)
            forward_stream.synchronize()

            # Now queue TWO back-to-back steps on the schedule stream BEFORE
            # forward_stream stages either of them (simulating aggressive overlap):
            # Step 1 (tick 1): pure reuse for [req0] -> mask [0], offset [1].
            # Step 2 (tick 2): cold req1 joins -> mask [0, 1], offset [2, 0].
            plan1, rpi1, sl1, _ = mla.step_decode(
                [req0], [1], topk0, stage_separately=True
            )
            rid1 = mla.admit_via_staging(req1, 2)
            self.assertNotEqual(rid0, rid1)
            topk2 = torch.stack(
                [
                    torch.arange(0, MLA_TOP_K, dtype=torch.int32, device=DEVICE),
                    torch.arange(16, 16 + MLA_TOP_K, dtype=torch.int32, device=DEVICE),
                ],
                dim=0,
            )
            plan2, rpi2, sl2, _ = mla.step_decode(
                [req0, req1], [1, 2], topk2, stage_separately=True
            )

            # Verify ring slots are distinct and step 2 did NOT overwrite step 1's pinned tensors!
            self.assertNotEqual(plan1.ring_slot, plan2.ring_slot)
            self.assertTrue(plan1.is_pure_reuse)
            self.assertEqual(plan1.retrieve_mask_cpu.tolist(), [0])
            self.assertEqual(plan1.window_offset_cpu.tolist(), [1])
            self.assertFalse(plan2.is_pure_reuse)
            self.assertEqual(plan2.retrieve_mask_cpu.tolist(), [0, 1])
            self.assertEqual(plan2.window_offset_cpu.tolist(), [2, 0])

            # Execute step 1 then step 2 sequentially on forward_stream.
            with get_device_module().stream(forward_stream):
                forward_stream.wait_stream(get_device_module().default_stream())
                mla.coordinator.wait_for_pending_backup()
                mla.coordinator.num_real_reqs.fill_(1)
                mla.coordinator.stage_stridekv_step_plan(plan1)
                locs1 = mla.coordinator.swap_in_selected_pages(
                    rpi1, sl1, topk0, 0
                ).clone()

                mla.coordinator.num_real_reqs.fill_(2)
                mla.coordinator.stage_stridekv_step_plan(plan2)
                locs2 = mla.coordinator.swap_in_selected_pages(
                    rpi2, sl2, topk2, 0
                ).clone()
            forward_stream.synchronize()

            # Step 1 tail column top_k + 0 must match plan1's write loc;
            # Step 2 row 0 tail column top_k + 1 must match plan2's write loc,
            # and row 1 must have retrieved rid1's KV from host!
            self.assertEqual(
                int(locs1[0, MLA_TOP_K].item()),
                int(plan1.write_phys_locs_gpu[0].item()),
            )
            self.assertEqual(
                int(locs2[0, MLA_TOP_K + 1].item()),
                int(plan2.write_phys_locs_gpu[0].item()),
            )
            vals_r1 = mla.device_pool.kv_buffer[0][locs2[1, :MLA_TOP_K]][:, 0, 0]
            expected_r1 = torch.tensor(
                [_mla_token_value(2, p, 0) for p in range(16, 16 + MLA_TOP_K)],
                dtype=torch.bfloat16,
                device=DEVICE,
            )
            self.assertTrue(torch.equal(vals_r1, expected_r1))
        finally:
            mla.destroy()

    def test_cuda_graph_dual_variant_capture_replay_and_eviction_fallback(self):
        captured_bs = 4
        cg = _M3Stack(tp_group=self.tp_group, retrieve_stride=4)
        eager = _M3Stack(tp_group=self.tp_group, retrieve_stride=4)
        try:
            static_rpi = torch.zeros(captured_bs, dtype=torch.int64, device=DEVICE)
            static_seq_lens = torch.ones(captured_bs, dtype=torch.int64, device=DEVICE)
            static_blks = torch.full(
                (captured_bs, M3_TOPK_BLOCKS), -1, dtype=torch.int32, device=DEVICE
            )
            static_blks[:, 0] = 0
            cg.coordinator.num_real_reqs.fill_(captured_bs)

            def _run_m3_layers():
                out_locs = {}
                out_blks = {}
                for lid in cg.sparse_layers:
                    if cg.coordinator.is_current_step_pure_reuse():
                        blks = cg.coordinator.gather_reuse_topk_blocks(
                            static_rpi, lid, M3_TOPK_BLOCKS
                        )[0]
                        locs = cg.coordinator.gather_reuse_selected_blocks(
                            static_rpi, lid, M3_TOPK_BLOCKS * M3_BLOCK_SIZE
                        )
                    else:
                        blks = static_blks
                        locs = cg.coordinator.swap_in_selected_blocks(
                            static_rpi,
                            static_seq_lens,
                            static_blks,
                            lid,
                            M3_BLOCK_SIZE,
                        )
                    out_locs[lid] = locs.clone()
                    out_blks[lid] = blks.clone()
                return out_locs, out_blks

            variants = StrideKVGraphVariants()
            graphs: dict[str, torch.cuda.CUDAGraph] = {}
            graph_outputs: dict[
                str, tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]
            ] = {}
            capture_stream = torch.cuda.Stream()
            pool = torch.cuda.graphs.graph_pool_handle()

            with model_capture_mode():
                try:
                    for label in variants.capture_labels:
                        _set_capture_attention_variant(label)
                        with torch.cuda.stream(capture_stream):
                            for _ in range(2):
                                _run_m3_layers()
                        torch.cuda.synchronize()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=pool, stream=capture_stream):
                            graph_outputs[label] = _run_m3_layers()
                        graphs[label] = g
                finally:
                    _set_capture_attention_variant(None)
            torch.cuda.synchronize()

            # Capture warmups and recording must not pollute decode launch counters.
            self.assertEqual(cg.coordinator.stridekv_stats.swap_in_layer_launches, 0)
            self.assertEqual(
                cg.coordinator.stridekv_stats.reuse_gather_layer_launches, 0
            )

            cg_req0 = _make_req("cg-r0", 700)
            eg_req0 = _make_req("eg-r0", 700)
            cg_rid0 = cg.admit_via_staging(cg_req0, 1)
            eg_rid0 = eager.admit_via_staging(eg_req0, 1)
            self.assertEqual(cg_rid0, eg_rid0)

            cg_reqs = [cg_req0]
            eg_reqs = [eg_req0]
            tags = [1]
            cg_rid1 = None
            eg_rid1 = None
            saved_host_k: dict[int, torch.Tensor] = {}
            saved_host_v: dict[int, torch.Tensor] = {}
            poison_host_locs = None
            selected_variants: list[str] = []

            for step in range(10):
                if step == 2:
                    # Poison req0 host DRAM for block 0 & block 2 before mid-stride cold admission.
                    poison_positions = torch.cat(
                        [
                            torch.arange(0, M3_BLOCK_SIZE, dtype=torch.int64),
                            torch.arange(
                                2 * M3_BLOCK_SIZE, 3 * M3_BLOCK_SIZE, dtype=torch.int64
                            ),
                        ]
                    )
                    poison_host_locs = cg.coordinator.req_to_host_pool[
                        cg_rid0, poison_positions
                    ].cpu()
                    for lid in cg.sparse_layers:
                        hl = cg.coordinator._resolve_m3_host_layer(lid)
                        saved_host_k[lid] = cg.coordinator.mem_pool_host.k_buffer[hl][
                            poison_host_locs
                        ].clone()
                        saved_host_v[lid] = cg.coordinator.mem_pool_host.v_buffer[hl][
                            poison_host_locs
                        ].clone()
                        cg.coordinator.mem_pool_host.k_buffer[hl][
                            poison_host_locs
                        ] = -999.0
                        cg.coordinator.mem_pool_host.v_buffer[hl][
                            poison_host_locs
                        ] = -999.0
                    lru0_before_cold = cg.coordinator.lru_slots[:, cg_rid0, :].clone()

                    cg_req1 = _make_req("cg-r1", 720)
                    eg_req1 = _make_req("eg-r1", 720)
                    cg_rid1 = cg.admit_via_staging(cg_req1, 4)
                    eg_rid1 = eager.admit_via_staging(eg_req1, 4)
                    self.assertEqual(cg_rid1, eg_rid1)
                    cg_reqs.append(cg_req1)
                    eg_reqs.append(eg_req1)
                    tags.append(4)

                if step == 4:
                    # Restore req0 host DRAM ahead of global retrieve tick 4.
                    assert poison_host_locs is not None
                    for lid in cg.sparse_layers:
                        hl = cg.coordinator._resolve_m3_host_layer(lid)
                        cg.coordinator.mem_pool_host.k_buffer[hl][poison_host_locs] = (
                            saved_host_k[lid]
                        )
                        cg.coordinator.mem_pool_host.v_buffer[hl][poison_host_locs] = (
                            saved_host_v[lid]
                        )

                if step == 5:
                    # Mid-stride hot-buffer eviction on rid1 must trigger retrieve fallback!
                    assert cg_rid1 is not None and eg_rid1 is not None
                    cg.coordinator.evict_hot_buffer_slots(cg_rid1)
                    eager.coordinator.evict_hot_buffer_slots(eg_rid1)

                raw_bs = len(cg_reqs)
                blks_rows = []
                for r in cg_reqs:
                    cur_len = r.kv.kv_allocated_len + 1
                    last_blk = (cur_len - 1) // M3_BLOCK_SIZE
                    blks_rows.append([0, 2, last_blk - 1, last_blk])
                step_blks = torch.tensor(blks_rows, dtype=torch.int32, device=DEVICE)

                # --- Eager reference step ---
                eg_plan, eg_locs, eg_blks, _ = eager.step_decode(
                    eg_reqs, tags, step_blks
                )

                # --- Captured CUDA Graph step (padded raw_bs < captured_bs) ---
                rids_list = [r.kv.req_pool_idx for r in cg_reqs]
                prev_lens_list = [r.kv.kv_allocated_len for r in cg_reqs]
                last_locs = torch.tensor(
                    [
                        int(cg.req_to_token_pool.req_to_token[rid, plen - 1].item())
                        for rid, plen in zip(rids_list, prev_lens_list)
                    ],
                    dtype=torch.int64,
                    device=DEVICE,
                )
                prev_lens_cpu = torch.tensor(
                    prev_lens_list, dtype=torch.int64, device="cpu"
                )
                out_cache_loc = cg.allocator.alloc_decode(
                    prev_lens_cpu.to(DEVICE), prev_lens_cpu, last_locs
                )
                assert out_cache_loc is not None
                new_lens_list = [plen + 1 for plen in prev_lens_list]
                for r, rid, plen, loc in zip(
                    cg_reqs, rids_list, prev_lens_list, out_cache_loc
                ):
                    cg.req_to_token_pool.req_to_token[rid, plen] = loc
                    r.kv.kv_allocated_len = plen + 1
                    r.seqlen = plen + 1

                rpi_cpu = torch.tensor(rids_list, dtype=torch.int64, device="cpu")
                sl_cpu = torch.tensor(new_lens_list, dtype=torch.int64, device="cpu")
                cg_plan = cg.coordinator.map_last_loc_to_buffer(
                    sl_cpu.to(DEVICE),
                    out_cache_loc,
                    rpi_cpu.to(DEVICE),
                    sl_cpu,
                    rpi_cpu,
                )
                assert cg_plan is not None and eg_plan is not None

                phys_write_locs = cg.kv_pool.translate_loc_from_full_to_hisparse_device(
                    out_cache_loc
                )
                for lid in cg.sparse_layers:
                    k_buf = cg.kv_pool.main_pool.get_key_buffer(lid)
                    v_buf = cg.kv_pool.main_pool.get_value_buffer(lid)
                    for b, (tag, new_len) in enumerate(zip(tags, new_lens_list)):
                        pos = new_len - 1
                        k_buf[phys_write_locs[b]] = _m3_token_value(
                            tag, pos, lid, False
                        )
                        v_buf[phys_write_locs[b]] = _m3_token_value(tag, pos, lid, True)

                # Fill static padded buffers and replay selected variant graph.
                static_rpi.zero_()
                static_seq_lens.fill_(1)
                static_blks.fill_(-1)
                static_rpi[:raw_bs].copy_(rpi_cpu.to(DEVICE))
                static_seq_lens[:raw_bs].copy_(sl_cpu.to(DEVICE))
                static_blks[:raw_bs].copy_(step_blks)

                fb = SimpleNamespace(batch_size=raw_bs, stridekv_step_plan=cg_plan)
                variant = variants.select(fb)
                selected_variants.append(variant)
                cg.coordinator.prepare_decode_forward(fb, replays_graph=True)
                graphs[variant].replay()
                torch.cuda.synchronize()

                if step == 2:
                    self.assertEqual(variant, STRIDEKV_RETRIEVE)
                    self.assertTrue(
                        torch.equal(
                            cg.coordinator.lru_slots[:, cg_rid0, :],
                            lru0_before_cold,
                        )
                    )
                if step == 5:
                    self.assertEqual(variant, STRIDEKV_RETRIEVE)

                cg_locs, cg_blks = graph_outputs[variant]
                for lid in cg.sparse_layers:
                    # Padded rows [raw_bs .. captured_bs - 1] must stay -1.
                    self.assertTrue(torch.all(cg_locs[lid][raw_bs:] == -1).item())
                    # Active rows [0 .. raw_bs - 1] must match eager KV payloads bit-for-bit.
                    self.assertTrue(torch.equal(cg_blks[lid][:raw_bs], eg_blks[lid]))
                    cg_k = cg.kv_pool.main_pool.get_key_buffer(lid)
                    cg_v = cg.kv_pool.main_pool.get_value_buffer(lid)
                    eg_k = eager.kv_pool.main_pool.get_key_buffer(lid)
                    eg_v = eager.kv_pool.main_pool.get_value_buffer(lid)
                    for b in range(raw_bs):
                        cg_slots = cg_locs[lid][b]
                        eg_slots = eg_locs[lid][b]
                        valid = eg_slots >= 0
                        self.assertTrue(torch.equal(cg_slots >= 0, valid))
                        self.assertTrue(
                            torch.equal(cg_k[cg_slots[valid]], eg_k[eg_slots[valid]])
                        )
                        self.assertTrue(
                            torch.equal(cg_v[cg_slots[valid]], eg_v[eg_slots[valid]])
                        )

            self.assertIn(STRIDEKV_REUSE, selected_variants)
            self.assertIn(STRIDEKV_RETRIEVE, selected_variants)
            # Step 1, 3, 6, 7, 9 are pure reuse (req0 starts at 700 -> crosses 704 at step 4 which is already global retrieve).
            self.assertEqual(selected_variants[0], STRIDEKV_RETRIEVE)
            self.assertEqual(selected_variants[1], STRIDEKV_REUSE)
            self.assertEqual(selected_variants[2], STRIDEKV_RETRIEVE)
            self.assertEqual(selected_variants[3], STRIDEKV_REUSE)
            self.assertEqual(selected_variants[4], STRIDEKV_RETRIEVE)
            self.assertEqual(selected_variants[5], STRIDEKV_RETRIEVE)
            self.assertEqual(selected_variants[6], STRIDEKV_REUSE)
            self.assertEqual(selected_variants[8], STRIDEKV_RETRIEVE)
            self.assertTrue(
                torch.equal(cg.coordinator.lru_slots, eager.coordinator.lru_slots)
            )
            self.assertEqual(
                cg.coordinator.stridekv_stats, eager.coordinator.stridekv_stats
            )
        finally:
            cg.destroy()
            eager.destroy()


if __name__ == "__main__":
    unittest.main()
