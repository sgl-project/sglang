"""Memory/parity tests for HiSparse compact shared-index anchor tables.

Covers CANDIDATE-6: when plan-then-IO shared-index prefetch is active, the six
persistent per-layer GPU tables are compacted from ``layer_num`` rows to the
anchor (non-skip) layer count. Skip layers share their anchor's row.

CPU-only checks exercise the resolution/layout logic without CUDA; GPU checks
build real HiSparse MLA pools and measure persistent HBM plus swap-in parity.
"""

import gc
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.hisparse_coordinator import (
    HiSparseCoordinator,
    _build_prefetch_groups,
    resolve_shared_index_layers,
)
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_device, is_cuda
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")

DEVICE = get_device()
CUDA_AVAILABLE = torch.cuda.is_available() and is_cuda()
PAGE_SIZE = 64
TOP_K = 1024
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
KV_CACHE_DIM = 576
HOST_TO_DEVICE_RATIO = 1
MEM_TOLERANCE_BYTES = 2 << 20

# 16-layer GLM-5.2-style pattern: ~3/4 skip layers, layer 0 is the anchor.
GLM_PATTERN_16 = [i % 4 != 0 for i in range(16)]
# 61-layer large pattern, same shape as GLM-5.2's 45/61 skip ratio.
GLM_PATTERN_61 = [i % 4 != 0 for i in range(61)]
TABLE_ATTRS = (
    "req_device_buffer_tokens",
    "req_device_buffer_token_locs",
    "lru_slots",
)
SPEC_TABLE_ATTRS = ("req_to_scratch", "_cache_index", "_cache_policy")


def _table_tensors(coordinator):
    tables = [getattr(coordinator, name) for name in TABLE_ATTRS]
    spec = coordinator.spec_swap
    tables.extend(
        getattr(spec, name) for name in SPEC_TABLE_ATTRS if hasattr(spec, name)
    )
    return tables


def _table_bytes(coordinator) -> int:
    return sum(t.numel() * t.element_size() for t in _table_tensors(coordinator))


def _anchor_count(pattern):
    return sum(not skip for skip in pattern)


def _make_req(rid):
    return FakeReq(
        rid=rid,
        origin_input_ids=list(range(4)),
        output_ids=[],
        fill_ids=list(range(4)),
        seqlen=4,
        kv=ReqKvInfo(),
        finished_reason=None,
        hisparse_staging=False,
        staging=False,
    )


class _HiSparseStack:
    """Minimal real HiSparse component stack for a given layer pattern."""

    def __init__(
        self,
        *,
        layer_num,
        shared_index_layers,
        device_buffer_size,
        size=512,
        max_num_reqs=32,
        row_width=1024,
        num_draft_tokens=0,
        top_k=TOP_K,
    ):
        from sglang.srt.mem_cache.allocator.hisparse import (
            HiSparseTokenToKVPoolAllocator,
        )
        from sglang.srt.mem_cache.hisparse_memory_pool import (
            HiSparseDSATokenToKVPool,
        )
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

        self.layer_num = layer_num
        self.device_pool = HiSparseDSATokenToKVPool(
            size=size,
            page_size=PAGE_SIZE,
            kv_lora_rank=KV_LORA_RANK,
            dtype=torch.bfloat16,
            qk_rope_head_dim=QK_ROPE_HEAD_DIM,
            layer_num=layer_num,
            device=DEVICE,
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=KV_CACHE_DIM,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )
        self.allocator = HiSparseTokenToKVPoolAllocator(
            size=size,
            page_size=PAGE_SIZE,
            dtype=torch.bfloat16,
            device=DEVICE,
            kvcache=self.device_pool,
            need_sort=False,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
        )
        self.req_to_token_pool = ReqToTokenPool(
            size=max_num_reqs,
            row_width=row_width,
            device=DEVICE,
            enable_memory_saver=False,
        )
        self.coordinator = HiSparseCoordinator(
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.allocator,
            top_k=top_k,
            device_buffer_size=device_buffer_size,
            device=DEVICE,
            tp_group=torch.distributed.group.WORLD,
            host_to_device_ratio=HOST_TO_DEVICE_RATIO,
            shared_index_layers=shared_index_layers,
            num_draft_tokens=num_draft_tokens,
        )


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required for real HiSparse MLA pools")
class TestHiSparseSharedIndexMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29631")
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="gloo", rank=0, world_size=1)
        from sglang.srt.mem_cache.pool_host.common import (
            ALLOC_MEMORY_FUNCS,
            alloc_with_pin_memory,
        )

        cls._original_alloc = ALLOC_MEMORY_FUNCS[DEVICE]
        ALLOC_MEMORY_FUNCS[DEVICE] = alloc_with_pin_memory

    @classmethod
    def tearDownClass(cls):
        from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS

        ALLOC_MEMORY_FUNCS[DEVICE] = cls._original_alloc
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="scheduler")
        reserve_patch = patch(
            "sglang.srt.mem_cache.pool_host.base.HICACHE_HOST_MEMORY_RESERVE_BYTES",
            1 << 30,
        )
        reserve_patch.start()
        self.addCleanup(reserve_patch.stop)

    def _build_pair(self, **kwargs):
        pattern = kwargs.pop("pattern")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline_pre = torch.cuda.memory_allocated()
        full = _HiSparseStack(shared_index_layers=None, **kwargs)
        torch.cuda.synchronize()
        full_alloc = torch.cuda.memory_allocated() - baseline_pre
        fc = full.coordinator
        base_bytes = _table_bytes(fc)
        full_table_rows = fc.req_device_buffer_tokens.shape[0]
        del full, fc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        compact_pre = torch.cuda.memory_allocated()
        compact = _HiSparseStack(shared_index_layers=pattern, **kwargs)
        torch.cuda.synchronize()
        comp_alloc = torch.cuda.memory_allocated() - compact_pre
        return compact, full_alloc, comp_alloc, base_bytes, full_table_rows

    # ------------------------------------------------------------------
    # 1. Exact table dims + exact persistent HBM reduction.
    # ------------------------------------------------------------------
    def test_shared_index_compacts_coordinator_and_spec_tables_exact_bytes(self):
        for num_draft_tokens in (0, 3):
            with self.subTest(num_draft_tokens=num_draft_tokens):
                pattern = GLM_PATTERN_16
                anchors = _anchor_count(pattern)
                self.assertFalse(pattern[0])
                kwargs = dict(
                    layer_num=16,
                    device_buffer_size=256,
                    max_num_reqs=32,
                    row_width=1024,
                    num_draft_tokens=num_draft_tokens,
                )
                compact, full_alloc, comp_alloc, base_bytes, full_table_rows = (
                    self._build_pair(pattern=pattern, **kwargs)
                )
                cc = compact.coordinator
                self.assertEqual(full_table_rows, 16)
                self.assertEqual(cc._table_layer_num, anchors)
                for table in _table_tensors(cc):
                    self.assertEqual(table.shape[0], anchors)
                    self.assertLess(table.shape[0], 16)
                if num_draft_tokens:
                    for table in (
                        cc.req_device_buffer_tokens,
                        cc.req_device_buffer_token_locs,
                        cc.lru_slots,
                        cc.spec_swap.req_to_scratch,
                        cc.spec_swap._cache_index,
                        cc.spec_swap._cache_policy,
                    ):
                        self.assertEqual(table.shape[0], anchors)
                    self.assertEqual(len(cc.spec_swap.states), anchors)
                    # Map must be anchor-only, and skip access must fail loudly.
                    for layer_id, skip in enumerate(pattern):
                        if skip:
                            self.assertIsNone(cc._table_slot_of_layer[layer_id])
                            with self.assertRaisesRegex(RuntimeError, "skip layer"):
                                cc._table_slot_for_layer(layer_id)
                        else:
                            self.assertIsInstance(
                                cc._table_slot_for_layer(layer_id), int
                            )
                expected_saving = base_bytes - _table_bytes(cc)
                self.assertGreater(expected_saving, 0)
                # Compact mode also owns the fixed-size plan-then-IO scratch
                # buffers; account for them in the measured HBM delta.
                prefetch_plan_bytes = 0
                if cc.enable_prefetch:
                    for name in ("_miss_src", "_miss_dst", "_miss_count"):
                        tensor = getattr(cc, name)
                        prefetch_plan_bytes += tensor.numel() * tensor.element_size()
                measured = full_alloc - comp_alloc
                self.assertAlmostEqual(
                    measured,
                    expected_saving - prefetch_plan_bytes,
                    delta=MEM_TOLERANCE_BYTES,
                )
                del compact, cc
                gc.collect()
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Adaptive HBM savings on real 16/24/80 GiB pools.
    # ------------------------------------------------------------------
    def test_cuda_hbm_savings(self):
        total_gb = torch.cuda.get_device_properties(DEVICE).total_memory / (1 << 30)
        if total_gb >= 60:
            layer_num, anchors, max_reqs, dev_buf = 78, 20, 3072, 4096
            required = 4.5 * (1 << 30)
        elif total_gb >= 32:
            layer_num, anchors, max_reqs, dev_buf = 61, 16, 2048, 4096
            required = 3.0 * (1 << 30)
        elif total_gb >= 20:
            # L4/G4 (22.5 GiB) cannot hold the 2048/4096 tier (~24.7 GiB);
            # the 1280/2048 tier still proves a >1 GiB real drop.
            layer_num, anchors, max_reqs, dev_buf = 61, 16, 1280, 2048
            required = 1.0 * (1 << 30)
        elif os.environ.get("SGLANG_RUN_HISPARSE_MEM_STRESS") == "1":
            layer_num, anchors, max_reqs, dev_buf = 61, 16, 1280, 2048
            required = 1.0 * (1 << 30)
        else:
            self.skipTest(
                f"GPU has only {total_gb:.1f} GiB; set "
                "SGLANG_RUN_HISPARSE_MEM_STRESS=1 to force the 61-layer tier"
            )
        pattern = [i % 4 != 0 for i in range(layer_num)]
        for num_draft_tokens in (0, 3):
            with self.subTest(num_draft_tokens=num_draft_tokens):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                baseline_pre = torch.cuda.memory_allocated()
                full = _HiSparseStack(
                    layer_num=layer_num,
                    shared_index_layers=None,
                    device_buffer_size=dev_buf,
                    size=dev_buf + 512,
                    max_num_reqs=max_reqs,
                    row_width=dev_buf + 512,
                    num_draft_tokens=num_draft_tokens,
                )
                torch.cuda.synchronize()
                full_alloc = torch.cuda.memory_allocated() - baseline_pre
                full_c = full.coordinator
                full_bytes = _table_bytes(full_c)
                del full, full_c
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                compact_pre = torch.cuda.memory_allocated()
                compact = _HiSparseStack(
                    layer_num=layer_num,
                    shared_index_layers=pattern,
                    device_buffer_size=dev_buf,
                    size=dev_buf + 512,
                    max_num_reqs=max_reqs,
                    row_width=dev_buf + 512,
                    num_draft_tokens=num_draft_tokens,
                )
                torch.cuda.synchronize()
                comp_alloc = torch.cuda.memory_allocated() - compact_pre
                compact_bytes = _table_bytes(compact.coordinator)
                # Compact mode also owns the fixed-size plan-then-IO scratch
                # buffers; they are not per-layer tables, so account for them
                # explicitly when reconciling the measured HBM delta.
                prefetch_plan_bytes = 0
                if compact.coordinator.enable_prefetch:
                    for name in ("_miss_src", "_miss_dst", "_miss_count"):
                        tensor = getattr(compact.coordinator, name)
                        prefetch_plan_bytes += tensor.numel() * tensor.element_size()
                self.assertEqual(compact.coordinator._table_layer_num, anchors)
                saved = full_alloc - comp_alloc
                self.assertGreaterEqual(saved, required)
                self.assertAlmostEqual(
                    saved,
                    full_bytes - compact_bytes - prefetch_plan_bytes,
                    delta=MEM_TOLERANCE_BYTES,
                )
                del compact
                gc.collect()
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. Swap-in / grow / release parity anchor vs skip, zero leak.
    # ------------------------------------------------------------------
    def _expected_kv(self, layer_id, token):
        return float((layer_id + 1) * 4 + (token % 4))

    def _populate_request(self, stack, rid, fill_len=256, top_n=None):
        from array import array

        coordinator = stack.coordinator
        allocator = stack.allocator
        req = _make_req(rid)
        req_pool_indices = stack.req_to_token_pool.alloc([req])
        self.assertIsNotNone(req_pool_indices)
        kv_loc = allocator.alloc_extend(
            prefix_lens=torch.tensor([0], dtype=torch.int64, device=DEVICE),
            prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
            seq_lens=torch.tensor([fill_len], dtype=torch.int64, device=DEVICE),
            seq_lens_cpu=torch.tensor([fill_len], dtype=torch.int64),
            last_loc=torch.tensor([-1], dtype=torch.int64, device=DEVICE),
            extend_num_tokens=fill_len,
        )
        self.assertIsNotNone(kv_loc)
        stack.req_to_token_pool.write(
            (req.kv.req_pool_idx, slice(0, len(kv_loc))), kv_loc
        )
        req.kv.kv_allocated_len = fill_len
        req.kv.kv_committed_len = fill_len
        req.full_untruncated_fill_ids = array("q", range(fill_len))
        req.extend_end = fill_len

        if top_n is None:
            top_n = stack.coordinator.top_k
        host_pool = coordinator.mem_pool_host
        host_indices_cpu = host_pool.alloc(fill_len)
        self.assertIsNotNone(host_indices_cpu)
        host_indices = host_indices_cpu.to(device=DEVICE)
        coordinator.req_to_host_pool[req.kv.req_pool_idx, :fill_len] = host_indices
        coordinator.req_to_host_pool_allocated_len[req.kv.req_pool_idx] = fill_len
        kv_device = host_pool.kv_buffer[0].device
        idx_for_kv = host_indices_cpu.to(device=kv_device)
        for layer_id in range(stack.layer_num):
            values = (
                (layer_id + 1) * 4.0
                + (torch.arange(fill_len, dtype=torch.float32, device=kv_device) % 4)
            ).to(torch.bfloat16)
            host_pool.kv_buffer[layer_id][idx_for_kv] = values.view(fill_len, 1, 1)

        coordinator.admit_request_direct(req)
        top_k = torch.arange(top_n, dtype=torch.int32, device=DEVICE).unsqueeze(0)
        return req, kv_loc, top_k

    def test_swap_in_grow_and_release_parity(self):
        pattern = [i % 4 != 0 for i in range(4)]
        kwargs = dict(
            layer_num=4,
            device_buffer_size=128,
            size=512,
            max_num_reqs=8,
            row_width=1024,
            num_draft_tokens=0,
            top_k=64,
        )
        full = _HiSparseStack(shared_index_layers=None, **kwargs)
        compact = _HiSparseStack(shared_index_layers=pattern, **kwargs)
        results = {}
        results_grow = {}
        initial = {}
        for name, stack in (("full", full), ("compact", compact)):
            coordinator = stack.coordinator
            initial[name] = (
                stack.allocator.logical_attn_allocator.available_size(),
                stack.allocator.hisparse_attn_allocator.available_size(),
                coordinator.mem_pool_host.available_size(),
            )
            req, kv_loc, top_k = self._populate_request(stack, f"{name}-req")
            rpi = torch.tensor([req.kv.req_pool_idx], dtype=torch.int64, device=DEVICE)
            sls = torch.tensor([256], dtype=torch.int32, device=DEVICE)
            out = {}
            for layer_id in range(4):
                coordinator.num_real_reqs[0] = 1
                out[layer_id] = coordinator.swap_in_selected_pages(
                    rpi, sls, top_k, layer_id
                ).clone()
                # Every physical layer must retain its own KV content.
                for i in range(64):
                    loc = int(out[layer_id][0, i].item())
                    token = int(top_k[0, i].item())
                    actual = stack.device_pool.kv_buffer[layer_id][loc].float()
                    expected = self._expected_kv(layer_id, token)
                    self.assertTrue(
                        torch.allclose(
                            actual, torch.full_like(actual, expected), atol=1e-2
                        ),
                        f"{name} layer {layer_id} token {token} KV mismatch",
                    )
            coordinator.release_request(req)
            stack.allocator.free(kv_loc)
            stack.req_to_token_pool.free(req)
            after = (
                stack.allocator.logical_attn_allocator.available_size(),
                stack.allocator.hisparse_attn_allocator.available_size(),
                coordinator.mem_pool_host.available_size(),
            )
            self.assertEqual(after, initial[name], f"{name}: resource leak on release")
            self.assertTrue(
                torch.all(
                    coordinator.req_device_buffer_tokens[: coordinator._table_layer_num]
                    == -1
                )
            )
            results[name] = out

            # Real buffer growth on a short request: 64 -> 128 -> 192 slots.
            req2, kv_loc2, _ = self._populate_request(
                stack, f"{name}-grow", fill_len=64, top_n=64
            )
            rpi2 = torch.tensor(
                [req2.kv.req_pool_idx], dtype=torch.int64, device=DEVICE
            )
            reserved = coordinator._grow_device_buffers(
                torch.tensor([128], dtype=torch.int32, device=DEVICE),
                rpi2,
                torch.tensor([128], dtype=torch.int64),
                torch.tensor([req2.kv.req_pool_idx], dtype=torch.int64),
            )
            self.assertEqual(reserved.numel(), 1)
            results_grow[name] = reserved
            coordinator.release_request(req2)
            stack.allocator.free(kv_loc2)
            stack.req_to_token_pool.free(req2)
            after2 = (
                stack.allocator.logical_attn_allocator.available_size(),
                stack.allocator.hisparse_attn_allocator.available_size(),
                coordinator.mem_pool_host.available_size(),
            )
            self.assertEqual(
                after2, initial[name], f"{name}: resource leak after grow release"
            )
            self.assertTrue(
                torch.all(
                    coordinator.req_device_buffer_tokens[: coordinator._table_layer_num]
                    == -1
                )
            )
        for layer_id in range(4):
            self.assertTrue(
                torch.equal(results["full"][layer_id], results["compact"][layer_id]),
                f"layer {layer_id}: anchor/skip table mismatch",
            )
        self.assertEqual(results_grow["full"].shape, results_grow["compact"].shape)
        del full, compact
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. Speculative (3-step, 3-D top-k) swap-in parity + zero leak.
    # ------------------------------------------------------------------
    def test_spec_swap_in_and_release_parity(self):
        pattern = [i % 4 != 0 for i in range(4)]
        kwargs = dict(
            layer_num=4,
            top_k=1024,
            device_buffer_size=1024,
            size=3584,
            max_num_reqs=4,
            row_width=2048,
            num_draft_tokens=3,
        )
        full = _HiSparseStack(shared_index_layers=None, **kwargs)
        compact = _HiSparseStack(shared_index_layers=pattern, **kwargs)
        results = {}
        initial = {}
        gathered_by_stack = {"full": {}, "compact": {}}
        for name, stack in (("full", full), ("compact", compact)):
            coordinator = stack.coordinator
            initial[name] = (
                stack.allocator.logical_attn_allocator.available_size(),
                stack.allocator.hisparse_attn_allocator.available_size(),
                coordinator.mem_pool_host.available_size(),
            )
            req, kv_loc, _ = self._populate_request(
                stack, f"{name}-spec", fill_len=1280, top_n=1024
            )
            rpi = torch.tensor([req.kv.req_pool_idx], dtype=torch.int64, device=DEVICE)
            top_k_spec = torch.stack(
                [
                    torch.arange(
                        s * 32, s * 32 + 1024, dtype=torch.int32, device=DEVICE
                    )
                    for s in range(3)
                ],
                dim=0,
            ).unsqueeze(0)
            sls_spec = torch.full(
                (1, 3), 1280, dtype=torch.int32, device=DEVICE
            ).reshape(-1)
            out = {}
            for layer_id in range(4):
                coordinator.num_real_reqs[0] = 1
                out[layer_id] = coordinator.swap_in_selected_pages(
                    rpi, sls_spec, top_k_spec, layer_id
                ).clone()
                for step in (0, 2):
                    for i in range(0, 1024, 64):
                        loc = int(out[layer_id][0, step, i].item())
                        token = int(top_k_spec[0, step, i].item())
                        actual = stack.device_pool.kv_buffer[layer_id][loc].float()
                        expected = self._expected_kv(layer_id, token)
                        self.assertTrue(
                            torch.allclose(
                                actual, torch.full_like(actual, expected), atol=1e-2
                            ),
                            f"{name} layer {layer_id} step {step} token {token} "
                            "spec KV mismatch",
                        )
                # Full-coverage content parity: every occurrence must hold its
                # own token's KV, independent of which physical slot the kernel
                # claimed for it.
                gathered = stack.device_pool.kv_buffer[layer_id][
                    out[layer_id].to(torch.long)
                ].float()
                gathered_by_stack[name][layer_id] = gathered.cpu()
                expected_all = (
                    ((layer_id + 1) * 4.0 + (top_k_spec.to(torch.int64) % 4))
                    .unsqueeze(-1)
                    .unsqueeze(-1)
                    .expand_as(gathered)
                )
                self.assertTrue(
                    torch.allclose(gathered, expected_all, atol=1e-2),
                    f"{name} layer {layer_id}: exhaustive spec KV mismatch",
                )
            coordinator.release_request(req)
            stack.allocator.free(kv_loc)
            stack.req_to_token_pool.free(req)
            after = (
                stack.allocator.logical_attn_allocator.available_size(),
                stack.allocator.hisparse_attn_allocator.available_size(),
                coordinator.mem_pool_host.available_size(),
            )
            self.assertEqual(after, initial[name], f"{name}: resource leak on release")
            results[name] = out
        for layer_id in range(4):
            self.assertEqual(
                results["full"][layer_id].shape,
                results["compact"][layer_id].shape,
                f"layer {layer_id}: spec output shape mismatch",
            )
            self.assertTrue(
                torch.equal(
                    gathered_by_stack["full"][layer_id],
                    gathered_by_stack["compact"][layer_id],
                ),
                f"layer {layer_id}: full vs compact gathered KV mismatch",
            )
        # The speculative kernel assigns scratch slots by atomic claim order, so
        # the token -> physical-slot mapping is not a stable cross-instantiation
        # observable.  Assert the meaningful invariants instead: exhaustive
        # per-token KV content (above), bit-exact cross-stack gathered KV,
        # skip layers reusing the anchor's slot table in lockstep, and equal
        # shapes.
        for layer_id in range(1, 4):
            self.assertTrue(
                torch.equal(results["compact"][layer_id], results["compact"][0]),
                f"layer {layer_id}: compact skip layer not lockstep with anchor",
            )
        del full, compact
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 5. Disabled prefetch keeps the full table dim on real pools.
    # ------------------------------------------------------------------
    def test_disabled_prefetch_keeps_full_table_dim(self):
        full = _HiSparseStack(
            layer_num=16,
            shared_index_layers=None,
            device_buffer_size=256,
            max_num_reqs=8,
            row_width=512,
        )
        self.assertFalse(full.coordinator.enable_prefetch)
        self.assertEqual(full.coordinator.req_device_buffer_tokens.shape[0], 16)
        self.assertEqual(full.coordinator._table_slot_of_layer, list(range(16)))
        del full
        gc.collect()
        torch.cuda.empty_cache()


class _HfTextConfig:
    num_hidden_layers = 16
    index_topk_pattern = None
    index_topk_freq = 1
    cli_factor = 1


class TestHiSparseSharedIndexCPU(unittest.TestCase):
    """CPU-only shared-index resolution and prefetch-group layout checks."""

    def test_env_kill_switch_disables_shared_index(self):
        with patch.dict(
            os.environ, {"SGLANG_DISABLE_HISPARSE_PREFETCH": "1"}, clear=False
        ):
            with (
                patch(
                    "sglang.srt.managers.hisparse_coordinator.is_deepseek_dsa",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.managers.hisparse_coordinator.dsa_layer_skips_topk",
                    side_effect=lambda cfg, i: i % 4 != 0,
                ),
                patch(
                    "sglang.srt.managers.hisparse_coordinator.get_parallel",
                    return_value=SimpleNamespace(pp_size=1),
                ),
            ):
                self.assertIsNone(
                    resolve_shared_index_layers(hf_text_config=_HfTextConfig())
                )

    def test_pp_size_two_falls_back_to_full_tables(self):
        with patch.dict(
            os.environ, {"SGLANG_DISABLE_HISPARSE_PREFETCH": ""}, clear=False
        ):
            os.environ.pop("SGLANG_DISABLE_HISPARSE_PREFETCH", None)
            with (
                patch(
                    "sglang.srt.managers.hisparse_coordinator.is_deepseek_dsa",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.managers.hisparse_coordinator.dsa_layer_skips_topk",
                    side_effect=lambda cfg, i: i % 4 != 0,
                ),
                patch(
                    "sglang.srt.managers.hisparse_coordinator.get_parallel",
                    return_value=SimpleNamespace(pp_size=2),
                ),
            ):
                self.assertIsNone(
                    resolve_shared_index_layers(hf_text_config=_HfTextConfig())
                )

    def test_positive_pattern_resolves_non_empty_shared_index_layers(self):
        with patch.dict(
            os.environ, {"SGLANG_DISABLE_HISPARSE_PREFETCH": ""}, clear=False
        ):
            os.environ.pop("SGLANG_DISABLE_HISPARSE_PREFETCH", None)
            with (
                patch(
                    "sglang.srt.managers.hisparse_coordinator.is_deepseek_dsa",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.managers.hisparse_coordinator.dsa_layer_skips_topk",
                    side_effect=lambda cfg, i: i % 4 != 0,
                ),
                patch(
                    "sglang.srt.managers.hisparse_coordinator.get_parallel",
                    return_value=SimpleNamespace(pp_size=1),
                ),
            ):
                layers = resolve_shared_index_layers(hf_text_config=_HfTextConfig())

        self.assertIsNotNone(layers)
        self.assertTrue(layers)

    def test_build_prefetch_groups_validates_anchor_layout(self):
        pattern = GLM_PATTERN_16
        groups, slot = _build_prefetch_groups(pattern)
        self.assertEqual(sum(len(g) for g in groups.values()), sum(pattern))
        self.assertEqual(slot[0], 0)
        self.assertEqual(len(slot), len(pattern))
