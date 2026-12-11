"""Unit tests for native Metal paged decode attention in the MLX backend."""

from __future__ import annotations

import importlib.util
import math
import platform
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.test.ci.ci_register import register_mlx_ci
from sglang.test.test_utils import CustomTestCase

register_mlx_ci(est_time=10, suite="extra-unit-test-mlx")

_IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
_HAS_MLX = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("mlx_lm") is not None
)


def _has_metal_paged_decode():
    if not (_IS_APPLE_SILICON and _HAS_MLX):
        return False
    try:
        from sgl_kernel import metal
    except ImportError:
        return False
    return getattr(metal, "_metal", None) is not None and hasattr(
        metal._metal, "paged_decode_attn"
    )


if _HAS_MLX:
    import mlx.core as mx
    import mlx.nn as nn
    import torch
    from mlx_lm.models import llama

    import sglang.srt.hardware_backend.mlx.aot as mlx_aot
    from sglang.srt.hardware_backend.mlx.aot import (
        MLX_AOT_KERNEL_REGISTRY,
        MlxAOTKernelBuildInputs,
        MlxAOTKernelContext,
        MlxAOTKernelSet,
        MlxAOTPagedDecodeKernel,
        MlxAOTRoPEKernel,
        _build_paged_decode_attn_kernel,
    )
    from sglang.srt.hardware_backend.mlx.kv_cache import (
        BatchedDecodeContext,
        ContiguousAttentionKVCache,
        MlxAttentionKVPool,
        MLXAttentionWrapper,
        MlxModelCacheLayout,
        find_attention_layers,
        get_layer_window_sizes,
        patch_model_attention,
    )
    from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner
    from sglang.srt.hardware_backend.mlx.scheduler_mixin import (
        SchedulerMlxOverlapMixin,
    )
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool


def _make_llama_runner(
    req_to_token_pool,
    *,
    head_dim: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    num_layers: int = 2,
    use_paged_decode: bool = True,
    use_custom_rope: bool = False,
):
    model = llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=num_heads * head_dim,
            num_hidden_layers=num_layers,
            intermediate_size=num_heads * head_dim * 2,
            num_attention_heads=num_heads,
            rms_norm_eps=1e-5,
            vocab_size=64,
            head_dim=head_dim,
            num_key_value_heads=num_kv_heads,
        )
    )
    patch_model_attention(model)
    layers, attrs = find_attention_layers(model)

    runner = MlxModelRunner.__new__(MlxModelRunner)
    runner.model = model
    runner.disable_radix_cache = False
    runner._cache_layout = MlxModelCacheLayout.from_attention_discovery(
        layers, attrs, layer_window_sizes=get_layer_window_sizes(model)
    )
    runner._max_seq_len = 256
    runner._cache_pool = []
    runner._req_caches = {}
    runner._req_token_ids = {}
    runner._req_sampling = {}
    runner._req_pool_idx = {}
    runner._req_synced_offset = {}
    runner._req_kv_info = {}
    runner._req_owned_len = {}
    runner._attention_kv_pool = None
    runner._decode_step_ct = 0
    runner._clear_steps = 0
    runner._enable_sampling = False
    runner._sanitize_nan = False
    runner._pool_size = 128

    with (
        envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(use_paged_decode),
        envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(use_custom_rope),
    ):
        runner._aot_kernels = runner._build_aot_kernels()
    runner.init_cache_pools(req_to_token_pool)
    return runner


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, "requires Apple Silicon + MLX")
class TestMlxPagedDecodeRegistryAndSafety(CustomTestCase):
    def test_registry_gating_and_uncompiled_fallback(self):
        attn = SimpleNamespace(n_heads=8, n_kv_heads=2, head_dim=128)
        inputs = MlxAOTKernelBuildInputs(sample_attn=attn, n_kv_heads=2, head_dim=128)

        with envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(False):
            kset = MLX_AOT_KERNEL_REGISTRY.build_kernel_set(
                sample_attn=attn, n_kv_heads=2, head_dim=128
            )
            self.assertFalse(kset.paged_decode_attn.enabled)

        # Unsupported head_dim falls back cleanly.
        bad_inputs = MlxAOTKernelBuildInputs(
            sample_attn=attn, n_kv_heads=2, head_dim=96
        )
        self.assertFalse(_build_paged_decode_attn_kernel(bad_inputs).enabled)

        # Uncompiled extension falls back without raising.
        with patch.object(
            mlx_aot,
            "_load_metal_paged_decode_attn",
            side_effect=ImportError("no _metal"),
        ):
            self.assertFalse(_build_paged_decode_attn_kernel(inputs).enabled)

    def test_quantized_kernel_exposure_and_old_metallib_fallback(self):
        attn = SimpleNamespace(n_heads=8, n_kv_heads=2, head_dim=128)
        inputs = MlxAOTKernelBuildInputs(sample_attn=attn, n_kv_heads=2, head_dim=128)
        r2t = ReqToTokenPool(
            size=2, row_width=32, device="cpu", enable_memory_saver=False
        )
        r2t.req_to_token[0, :3] = torch.tensor([1, 2, 3], dtype=torch.int32)
        quant_pool = MlxAttentionKVPool(
            pool_size=16,
            num_layers=1,
            n_kv_heads=2,
            head_dim=128,
            dtype=mx.float16,
            quant_bits=8,
            quant_group_size=64,
        )
        c0 = ContiguousAttentionKVCache(
            max_seq_len=16, quant_bits=8, quant_group_size=64
        )
        c0.offset = 2

        if _has_metal_paged_decode():
            kernel = _build_paged_decode_attn_kernel(inputs)
            self.assertTrue(kernel.enabled)
            self.assertTrue(kernel.supports_quantized)
            self.assertIsNotNone(kernel.paged_decode_attn_quant)
            self.assertIsNotNone(kernel.paged_decode_attn_quant_write_kv)

        # Older .metallib without quant ops must keep float paged decode enabled
        # while reporting supports_quantized == False and skipping quant contexts.
        with (
            patch.object(
                mlx_aot,
                "_load_metal_paged_decode_attn",
                return_value=(lambda *a, **kw: None, lambda *a, **kw: None),
            ),
            patch.object(
                mlx_aot,
                "_load_metal_paged_decode_attn_quant",
                return_value=(None, None),
            ),
        ):
            old_kernel = _build_paged_decode_attn_kernel(inputs)
            self.assertTrue(old_kernel.enabled)
            self.assertFalse(old_kernel.supports_quantized)

        old_kset = MlxAOTKernelSet(
            rope=MlxAOTRoPEKernel(
                base=10000.0,
                config={
                    "head_dim": 128,
                    "rope_dim": 128,
                    "num_qo_heads": 8,
                    "num_kv_heads": 2,
                },
                rope_pool_fused=lambda *a, **kw: None,
            ),
            paged_decode_attn=old_kernel,
        )
        ctx_old = MlxAOTKernelContext.from_decode(
            aot_kernels=old_kset,
            kv_pool=quant_pool,
            req_ids=["r0"],
            req_pool_idx={"r0": 0},
            req_to_token_pool=r2t,
            layer_caches=[[c0]],
            req_owned_lens={"r0": 3},
        )
        self.assertIsNone(ctx_old.rope)
        self.assertIsNone(ctx_old.paged_decode)

        quant_kset = MlxAOTKernelSet(
            rope=old_kset.rope,
            paged_decode_attn=MlxAOTPagedDecodeKernel(
                head_dim=128,
                num_qo_heads=8,
                num_kv_heads=2,
                paged_decode_attn=lambda *a, **kw: None,
                paged_decode_attn_write_kv=lambda *a, **kw: None,
                paged_decode_attn_quant=lambda *a, **kw: None,
                paged_decode_attn_quant_write_kv=lambda *a, **kw: None,
            ),
        )
        self.assertTrue(quant_kset.paged_decode_attn.supports_quantized)
        ctx_q = MlxAOTKernelContext.from_decode(
            aot_kernels=quant_kset,
            kv_pool=quant_pool,
            req_ids=["r0"],
            req_pool_idx={"r0": 0},
            req_to_token_pool=r2t,
            layer_caches=[[c0]],
            req_owned_lens={"r0": 3},
        )
        # Critical SGLANG_MLX_USE_CUSTOM_ROPE=1 gate: rope context is NEVER built for quantized pool
        self.assertIsNone(ctx_q.rope)
        self.assertIsNotNone(ctx_q.paged_decode)

    def test_unowned_slots_are_not_read_or_written(self):
        req_to_token_pool = ReqToTokenPool(
            size=2, row_width=32, device="cpu", enable_memory_saver=False
        )
        own_slots = [1, 2, 3, 4]
        foreign_slots = [20, 21, 22]
        row = req_to_token_pool.req_to_token[0]
        row[: len(own_slots)] = torch.tensor(own_slots, dtype=torch.int32)
        row[len(own_slots) : len(own_slots) + len(foreign_slots)] = torch.tensor(
            foreign_slots, dtype=torch.int32
        )

        pool = MlxAttentionKVPool(
            pool_size=32, num_layers=1, n_kv_heads=2, head_dim=64, dtype=mx.float16
        )
        kset = MlxAOTKernelSet(
            paged_decode_attn=MlxAOTPagedDecodeKernel(
                head_dim=64,
                num_qo_heads=4,
                num_kv_heads=2,
                paged_decode_attn=lambda *a, **kw: None,
                paged_decode_attn_write_kv=lambda *a, **kw: None,
            )
        )
        cache = ContiguousAttentionKVCache()
        cache.offset = len(own_slots)

        ctx = MlxAOTKernelContext.from_decode(
            aot_kernels=kset,
            kv_pool=pool,
            req_ids=["r0"],
            req_pool_idx={"r0": 0},
            req_to_token_pool=req_to_token_pool,
            layer_caches=[[cache]],
            req_owned_lens={"r0": len(own_slots)},
        )
        self.assertIsNone(ctx.paged_decode)

    def test_contiguous_cache_lazy_hydration_on_midflight_fallback(self):
        pool = MlxAttentionKVPool(
            pool_size=16, num_layers=1, n_kv_heads=2, head_dim=4, dtype=mx.float32
        )
        k_pref = mx.ones((1, 2, 2, 4), dtype=mx.float32) * 3.0
        v_pref = mx.ones((1, 2, 2, 4), dtype=mx.float32) * 4.0
        cache = ContiguousAttentionKVCache(
            n_kv_heads=2, head_dim=4, max_seq_len=8, dtype=mx.float32
        )
        cache.update_and_fetch(k_pref, v_pref)

        # Simulate 2 paged decode tokens written to pool slots 5 and 9.
        k_s5 = mx.full((1, 2, 4), 5.0, dtype=mx.float32)
        v_s5 = mx.full((1, 2, 4), -5.0, dtype=mx.float32)
        k_s9 = mx.full((1, 2, 4), 9.0, dtype=mx.float32)
        v_s9 = mx.full((1, 2, 4), -9.0, dtype=mx.float32)
        pool.set_kv(
            0,
            mx.array([5, 9], dtype=mx.int32),
            mx.concatenate([k_s5, k_s9]),
            mx.concatenate([v_s5, v_s9]),
        )
        mx.eval(*pool.all_buffers())

        cache.record_pooled_token(pool, 0, 5, 2, 4, mx.float32)
        cache.record_pooled_token(pool, 0, 9, 2, 4, mx.float32)
        self.assertEqual(cache.offset, 4)
        self.assertEqual(cache._materialized_offset, 2)

        # Fallback write_token triggers lazy hydration of slots 5 and 9 first.
        k_next = mx.full((1, 2, 1, 4), 11.0, dtype=mx.float32)
        v_next = mx.full((1, 2, 1, 4), -11.0, dtype=mx.float32)
        cache.write_token(k_next, v_next)
        k_all, v_all = cache.get_kv()
        mx.eval(k_all, v_all)
        self.assertEqual(k_all.shape, (1, 2, 5, 4))
        self.assertEqual(k_all[0, 0, 2, 0].item(), 5.0)
        self.assertEqual(k_all[0, 0, 3, 0].item(), 9.0)
        self.assertEqual(k_all[0, 0, 4, 0].item(), 11.0)
        self.assertEqual(v_all[0, 0, 3, 0].item(), -9.0)

    def test_overlap_chained_decode_allocates_slot_and_honors_capacity(self):
        req = MagicMock()
        req.finished.return_value = False
        batch = MagicMock()
        batch.reqs = [req]
        batch.check_decode_mem.return_value = True
        fresh_copy = MagicMock()
        chained_copy = MagicMock()
        chained_copy.launch_ts = None
        batch.copy.return_value = fresh_copy
        fresh_copy.copy.return_value = chained_copy

        scheduler = MagicMock()
        scheduler.forward_ct = 0
        scheduler._sched_idled = False
        scheduler.gracefully_exit = False
        scheduler.pause_state = PauseState()
        scheduler.waiting_queue = []
        scheduler.result_queue = deque()
        scheduler.running_reqs = [req]
        scheduler._prepare_mlx_launch.side_effect = lambda b: (
            SchedulerMlxOverlapMixin._prepare_mlx_launch(scheduler, b)
        )
        from sglang.srt.managers.scheduler import Scheduler

        scheduler._on_step_launch.side_effect = Scheduler._on_step_launch.__get__(
            scheduler
        )

        class _Stop(Exception):
            pass

        scheduler.ingest_requests.side_effect = [[], [], _Stop()]
        plan = MagicMock()
        plan.batch_to_run = batch
        scheduler.get_next_batch_to_run.return_value = plan
        scheduler.tp_worker.async_forward_batch_generation_mlx.return_value = MagicMock(
            mode="decode", decode=MagicMock()
        )
        scheduler.tp_worker.async_chained_decode_mlx.return_value = MagicMock(
            mode="decode", decode=MagicMock()
        )
        scheduler.tp_worker.finalize_mlx_result.return_value = MagicMock(
            next_token_ids=None
        )

        with (
            patch(
                "sglang.srt.managers.scheduler.time.monotonic", side_effect=[1.0, 2.0]
            ),
            patch(
                "sglang.srt.hardware_backend.mlx.scheduler_mixin.resolve_forward_inputs"
            ),
            self.assertRaises(_Stop),
        ):
            SchedulerMlxOverlapMixin.event_loop_overlap_mlx(scheduler)

        batch.check_decode_mem.assert_called_once_with()
        batch.prepare_for_decode.assert_called_once_with()
        scheduler.tp_worker.async_chained_decode_mlx.assert_called_once()

        # When check_decode_mem returns False, chaining must not occur.
        batch.check_decode_mem.reset_mock()
        batch.prepare_for_decode.reset_mock()
        scheduler.tp_worker.async_chained_decode_mlx.reset_mock()
        batch.check_decode_mem.return_value = False
        scheduler.result_queue = deque()
        scheduler.ingest_requests.side_effect = [[], [], _Stop()]
        with (
            patch(
                "sglang.srt.managers.scheduler.time.monotonic", side_effect=[1.0, 2.0]
            ),
            patch(
                "sglang.srt.hardware_backend.mlx.scheduler_mixin.resolve_forward_inputs"
            ),
            self.assertRaises(_Stop),
        ):
            SchedulerMlxOverlapMixin.event_loop_overlap_mlx(scheduler)
        scheduler.tp_worker.async_chained_decode_mlx.assert_not_called()
        batch.prepare_for_decode.assert_not_called()


@unittest.skipUnless(
    _has_metal_paged_decode(),
    "Requires Apple Silicon MLX and compiled sgl_kernel._metal",
)
class TestMlxPagedDecodeExecution(CustomTestCase):
    def test_runner_decode_and_chained_match_sdpa_baseline(self):
        for use_custom_rope in (False, True):
            with self.subTest(use_custom_rope=use_custom_rope):
                pool_ref = ReqToTokenPool(
                    size=4, row_width=64, device="cpu", enable_memory_saver=False
                )
                pool_paged = ReqToTokenPool(
                    size=4, row_width=64, device="cpu", enable_memory_saver=False
                )
                prompts = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10, 11, 12]]
                slot_cursor = 1
                prefill_slots = []
                decode_slots_per_step = [[] for _ in range(4)]
                for req_idx, p in enumerate(prompts):
                    p_slots = list(range(slot_cursor, slot_cursor + len(p)))
                    slot_cursor += len(p)
                    prefill_slots.append(p_slots)
                    pool_ref.req_to_token[req_idx, : len(p)] = torch.tensor(
                        p_slots, dtype=torch.int32
                    )
                    pool_paged.req_to_token[req_idx, : len(p)] = torch.tensor(
                        p_slots, dtype=torch.int32
                    )
                for step in range(4):
                    for req_idx, p in enumerate(prompts):
                        pos = len(p) + step
                        slot = slot_cursor
                        slot_cursor += 1
                        decode_slots_per_step[step].append((req_idx, pos, slot))
                        pool_ref.req_to_token[req_idx, pos] = slot
                        pool_paged.req_to_token[req_idx, pos] = slot

                mx.random.seed(7)
                runner_ref = _make_llama_runner(
                    pool_ref,
                    use_paged_decode=False,
                    use_custom_rope=False,
                )
                mx.random.seed(7)
                runner_paged = _make_llama_runner(
                    pool_paged,
                    use_paged_decode=True,
                    use_custom_rope=use_custom_rope,
                )
                self.assertTrue(runner_paged._aot_kernels.paged_decode_attn.enabled)

                rids = ["r0", "r1", "r2"]
                kv_infos_ref = []
                kv_infos_paged = []
                out_ref = []
                out_paged = []
                for req_idx, (rid, p) in enumerate(zip(rids, prompts)):
                    kv_r = SimpleNamespace(
                        kv_allocated_len=len(p),
                        kv_committed_len=len(p),
                        mamba_last_track_seqlen=None,
                    )
                    kv_p = SimpleNamespace(
                        kv_allocated_len=len(p),
                        kv_committed_len=len(p),
                        mamba_last_track_seqlen=None,
                    )
                    kv_infos_ref.append(kv_r)
                    kv_infos_paged.append(kv_p)
                    tok_r = runner_ref.prefill(
                        req_id=rid,
                        new_token_ids=p,
                        full_token_ids=p,
                        prefix_slot_ids=[],
                        new_slot_ids=prefill_slots[req_idx],
                        req_pool_idx=req_idx,
                        req=SimpleNamespace(kv=kv_r),
                    )
                    tok_p = runner_paged.prefill(
                        req_id=rid,
                        new_token_ids=p,
                        full_token_ids=p,
                        prefix_slot_ids=[],
                        new_slot_ids=prefill_slots[req_idx],
                        req_pool_idx=req_idx,
                        req=SimpleNamespace(kv=kv_p),
                    )
                    out_ref.append([tok_r])
                    out_paged.append([tok_p])

                # Step 0: fresh decode_batch_start
                for req_idx, _, _ in decode_slots_per_step[0]:
                    kv_infos_ref[req_idx].kv_allocated_len += 1
                    kv_infos_paged[req_idx].kv_allocated_len += 1
                pend_r = runner_ref.decode_batch_start(rids)
                pend_p = runner_paged.decode_batch_start(rids)
                # Ensure pool-direct prefill + paged decode skipped allocating ContiguousAttentionKVCache buffers
                first_cache_p = runner_paged._req_caches["r0"][0]
                self.assertEqual(first_cache_p.offset, len(prompts[0]) + 1)
                self.assertEqual(first_cache_p._materialized_offset, 0)
                self.assertIsNone(first_cache_p.keys)
                self.assertIsNone(first_cache_p.values)

                # Steps 1..3: chained decode on top of lazy pending
                pend_r_list = [pend_r]
                pend_p_list = [pend_p]
                for step in range(1, 4):
                    for req_idx, _, _ in decode_slots_per_step[step]:
                        kv_infos_ref[req_idx].kv_allocated_len += 1
                        kv_infos_paged[req_idx].kv_allocated_len += 1
                    pend_r = runner_ref.decode_batch_start_chained(pend_r)
                    pend_p = runner_paged.decode_batch_start_chained(pend_p)
                    pend_r_list.append(pend_r)
                    pend_p_list.append(pend_p)

                for pr, pp in zip(pend_r_list, pend_p_list):
                    toks_r = runner_ref.decode_batch_finalize(pr)
                    toks_p = runner_paged.decode_batch_finalize(pp)
                    self.assertEqual(toks_p, toks_r)
                    for i in range(len(rids)):
                        out_ref[i].append(toks_r[i])
                        out_paged[i].append(toks_p[i])

                self.assertEqual(out_paged, out_ref)

                # Release request rows and verify no pool corruption
                for req_idx, rid in enumerate(rids):
                    runner_paged.release_request_row(
                        rid, kv_infos_paged[req_idx].kv_allocated_len
                    )
                    runner_paged.remove_request(rid)

    def test_wrapper_partial_rope_gated_q_and_sinks_match_sdpa(self):
        class _PartialGatedSinksAttn(nn.Module):
            def __init__(self, n_heads=8, n_kv_heads=2, head_dim=64):
                super().__init__()
                self.n_heads = n_heads
                self.n_kv_heads = n_kv_heads
                self.head_dim = head_dim
                self.scale = 1.0 / math.sqrt(head_dim)
                self.q_proj = nn.Linear(
                    n_heads * head_dim, 2 * n_heads * head_dim, bias=False
                )
                self.k_proj = nn.Linear(
                    n_heads * head_dim, n_kv_heads * head_dim, bias=False
                )
                self.v_proj = nn.Linear(
                    n_heads * head_dim, n_kv_heads * head_dim, bias=False
                )
                self.o_proj = nn.Linear(
                    n_heads * head_dim, n_heads * head_dim, bias=False
                )
                self.q_norm = nn.RMSNorm(head_dim)
                self.k_norm = nn.RMSNorm(head_dim)
                # Partial RoPE (dims=32 < head_dim=64) keeps aot.rope disabled,
                # forcing paged_decode_attn_write_kv to scatter K/V.
                self.rope = nn.RoPE(dims=32, traditional=False, base=10000.0)
                self.sinks = mx.random.normal((n_heads,)).astype(mx.float16) * 0.25

        mx.random.seed(123)
        inner = _PartialGatedSinksAttn()
        from mlx.utils import tree_map

        # Cast nested module weights to float16 (sinks is already float16 so SDPA accepts it)
        inner.update(tree_map(lambda w: w.astype(mx.float16), inner.parameters()))
        mx.eval(inner.parameters(), inner.sinks)

        wrapper = MLXAttentionWrapper(inner, layer_idx=0)
        bs = 3
        prefix_lens = [4, 17, 300]
        r2t = ReqToTokenPool(
            size=4, row_width=512, device="cpu", enable_memory_saver=False
        )
        pool = MlxAttentionKVPool(
            pool_size=512, num_layers=1, n_kv_heads=2, head_dim=64, dtype=mx.float16
        )

        caches_sdpa = []
        caches_paged = []
        slot_cursor = 1
        for i, plen in enumerate(prefix_lens):
            k_pref = mx.random.normal((1, 2, plen, 64)).astype(mx.float16) * 0.2
            v_pref = mx.random.normal((1, 2, plen, 64)).astype(mx.float16) * 0.2
            c_s = ContiguousAttentionKVCache(
                n_kv_heads=2, head_dim=64, max_seq_len=512, dtype=mx.float16
            )
            c_s.update_and_fetch(k_pref, v_pref)
            caches_sdpa.append(c_s)

            slots = list(range(slot_cursor, slot_cursor + plen + 1))
            slot_cursor += plen + 1
            r2t.req_to_token[i, : plen + 1] = torch.tensor(slots, dtype=torch.int32)
            pool.set_kv(
                0,
                mx.array(slots[:plen], dtype=mx.int32),
                k_pref[0].transpose(1, 0, 2),
                v_pref[0].transpose(1, 0, 2),
            )

            c_p = ContiguousAttentionKVCache(max_seq_len=512)
            c_p.bind_pooled_slots(pool, 0, slots[:plen], 2, 64, mx.float16)
            caches_paged.append(c_p)
        mx.eval(*pool.all_buffers())

        x = mx.random.normal((bs, 1, 8 * 64)).astype(mx.float16) * 0.2
        mx.eval(x)

        with envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(False):
            kset_off = MLX_AOT_KERNEL_REGISTRY.build_kernel_set(
                sample_attn=inner, n_kv_heads=2, head_dim=64
            )
        with envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(True):
            kset_on = MLX_AOT_KERNEL_REGISTRY.build_kernel_set(
                sample_attn=inner, n_kv_heads=2, head_dim=64
            )
        self.assertTrue(kset_on.paged_decode_attn.enabled)
        self.assertFalse(kset_on.rope.enabled)

        rids = ["r0", "r1", "r2"]
        req_pool_idx = {"r0": 0, "r1": 1, "r2": 2}
        owned = {rid: prefix_lens[i] + 1 for i, rid in enumerate(rids)}

        ctx_off = BatchedDecodeContext.from_decode(
            caches=[[c] for c in caches_sdpa],
            req_ids=rids,
            aot_kernels=kset_off,
            kv_pool=pool,
            req_pool_idx=req_pool_idx,
            req_to_token_pool=r2t,
            attention_layer_indices=[0],
            attention_pool_index_by_layer={0: 0},
            full_kv_pool_index_by_layer={0: 0},
            req_owned_lens=owned,
        )
        ctx_on = BatchedDecodeContext.from_decode(
            caches=[[c] for c in caches_paged],
            req_ids=rids,
            aot_kernels=kset_on,
            kv_pool=pool,
            req_pool_idx=req_pool_idx,
            req_to_token_pool=r2t,
            attention_layer_indices=[0],
            attention_pool_index_by_layer={0: 0},
            full_kv_pool_index_by_layer={0: 0},
            req_owned_lens=owned,
        )

        out_off = wrapper._batched_decode(x, ctx_off)
        out_on = wrapper._batched_decode(x, ctx_on)
        mx.eval(out_off, out_on)
        self.assertIsNone(caches_paged[0].keys)
        self.assertIsNone(caches_paged[0].values)
        self.assertEqual(caches_paged[0]._materialized_offset, 0)
        self.assertEqual(caches_paged[0].offset, prefix_lens[0] + 1)
        self.assertTrue(
            mx.allclose(
                out_on.astype(mx.float32),
                out_off.astype(mx.float32),
                atol=3e-3,
                rtol=3e-3,
            ).item()
        )

    def test_wrapper_quantized_paged_decode_matches_sdpa_and_gates_rope(self):
        class _QuantGatedAttn(nn.Module):
            def __init__(self, n_heads=8, n_kv_heads=2, head_dim=64):
                super().__init__()
                self.n_heads = n_heads
                self.n_kv_heads = n_kv_heads
                self.head_dim = head_dim
                self.scale = 1.0 / math.sqrt(head_dim)
                self.q_proj = nn.Linear(
                    n_heads * head_dim, 2 * n_heads * head_dim, bias=False
                )
                self.k_proj = nn.Linear(
                    n_heads * head_dim, n_kv_heads * head_dim, bias=False
                )
                self.v_proj = nn.Linear(
                    n_heads * head_dim, n_kv_heads * head_dim, bias=False
                )
                self.o_proj = nn.Linear(
                    n_heads * head_dim, n_heads * head_dim, bias=False
                )
                self.q_norm = nn.RMSNorm(head_dim)
                self.k_norm = nn.RMSNorm(head_dim)
                self.rope = nn.RoPE(dims=head_dim, traditional=False, base=10000.0)

        from mlx.utils import tree_map

        for bits in (8, 4):
            with self.subTest(bits=bits):
                mx.random.seed(200 + bits)
                inner = _QuantGatedAttn()
                inner.update(
                    tree_map(lambda w: w.astype(mx.float16), inner.parameters())
                )
                mx.eval(inner.parameters())
                wrapper = MLXAttentionWrapper(inner, layer_idx=0)

                bs = 3
                prefix_lens = [4, 17, 300]
                r2t = ReqToTokenPool(
                    size=4, row_width=512, device="cpu", enable_memory_saver=False
                )
                pool = MlxAttentionKVPool(
                    pool_size=512,
                    num_layers=1,
                    n_kv_heads=2,
                    head_dim=64,
                    dtype=mx.float16,
                    quant_bits=bits,
                    quant_group_size=64,
                )

                caches_sdpa = []
                caches_paged = []
                slot_cursor = 1
                for i, plen in enumerate(prefix_lens):
                    k_pref = mx.random.normal((1, 2, plen, 64)).astype(mx.float16) * 0.2
                    v_pref = mx.random.normal((1, 2, plen, 64)).astype(mx.float16) * 0.2
                    c_s = ContiguousAttentionKVCache(
                        n_kv_heads=2,
                        head_dim=64,
                        max_seq_len=512,
                        dtype=mx.float16,
                        quant_bits=bits,
                        quant_group_size=64,
                    )
                    c_s.update_and_fetch(k_pref, v_pref)
                    caches_sdpa.append(c_s)

                    slots = list(range(slot_cursor, slot_cursor + plen + 1))
                    slot_cursor += plen + 1
                    r2t.req_to_token[i, : plen + 1] = torch.tensor(
                        slots, dtype=torch.int32
                    )
                    qk = mx.quantize(
                        k_pref[0].transpose(1, 0, 2), group_size=64, bits=bits
                    )
                    qv = mx.quantize(
                        v_pref[0].transpose(1, 0, 2), group_size=64, bits=bits
                    )
                    pool.set_kv(0, mx.array(slots[:plen], dtype=mx.int32), qk, qv)

                    c_p = ContiguousAttentionKVCache(
                        max_seq_len=512, quant_bits=bits, quant_group_size=64
                    )
                    c_p.bind_pooled_slots(pool, 0, slots[:plen], 2, 64, mx.float16)
                    caches_paged.append(c_p)
                mx.eval(*pool.all_buffers())

                x = mx.random.normal((bs, 1, 8 * 64)).astype(mx.float16) * 0.2
                mx.eval(x)

                with (
                    envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(False),
                    envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(True),
                ):
                    kset_off = MLX_AOT_KERNEL_REGISTRY.build_kernel_set(
                        sample_attn=inner, n_kv_heads=2, head_dim=64
                    )
                with (
                    envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(True),
                    envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(True),
                ):
                    kset_on = MLX_AOT_KERNEL_REGISTRY.build_kernel_set(
                        sample_attn=inner, n_kv_heads=2, head_dim=64
                    )
                self.assertTrue(kset_on.paged_decode_attn.supports_quantized)

                rids = ["r0", "r1", "r2"]
                req_pool_idx = {"r0": 0, "r1": 1, "r2": 2}
                owned = {rid: prefix_lens[i] + 1 for i, rid in enumerate(rids)}

                ctx_off = BatchedDecodeContext.from_decode(
                    caches=[[c] for c in caches_sdpa],
                    req_ids=rids,
                    aot_kernels=kset_off,
                    kv_pool=pool,
                    req_pool_idx=req_pool_idx,
                    req_to_token_pool=r2t,
                    attention_layer_indices=[0],
                    attention_pool_index_by_layer={0: 0},
                    full_kv_pool_index_by_layer={0: 0},
                    req_owned_lens=owned,
                )
                ctx_on = BatchedDecodeContext.from_decode(
                    caches=[[c] for c in caches_paged],
                    req_ids=rids,
                    aot_kernels=kset_on,
                    kv_pool=pool,
                    req_pool_idx=req_pool_idx,
                    req_to_token_pool=r2t,
                    attention_layer_indices=[0],
                    attention_pool_index_by_layer={0: 0},
                    full_kv_pool_index_by_layer={0: 0},
                    req_owned_lens=owned,
                )
                self.assertIsNone(ctx_on.aot.rope)
                self.assertIsNotNone(ctx_on.aot.paged_decode)

                # Even if a caller forcefully injects a rope context, wrapper guards it off.
                fake_rope_fn = MagicMock(
                    side_effect=AssertionError(
                        "rope_pool_fused must not run on quantized KV"
                    )
                )
                ctx_on.aot.rope = SimpleNamespace(
                    kernel=MlxAOTRoPEKernel(
                        base=10000.0,
                        config={
                            "head_dim": 64,
                            "rope_dim": 64,
                            "num_qo_heads": 8,
                            "num_kv_heads": 2,
                        },
                        rope_pool_fused=fake_rope_fn,
                    ),
                    kv_pool=pool,
                    new_token_slots=mx.array(
                        ctx_on.aot.paged_decode.new_token_slots_list, dtype=mx.int32
                    ),
                )

                out_off = wrapper._batched_decode(x, ctx_off)
                out_on = wrapper._batched_decode(x, ctx_on)
                mx.eval(out_off, out_on, *pool.all_buffers())

                fake_rope_fn.assert_not_called()
                for i, c in enumerate(caches_paged):
                    self.assertIsNone(c.keys)
                    self.assertIsNone(c.values)
                    self.assertEqual(c._materialized_offset, 0)
                    self.assertEqual(c.offset, prefix_lens[i] + 1)

                tol = 4e-3 if bits == 8 else 2e-2
                self.assertTrue(
                    mx.allclose(
                        out_on.astype(mx.float32),
                        out_off.astype(mx.float32),
                        atol=tol,
                        rtol=tol,
                    ).item()
                )


if __name__ == "__main__":
    unittest.main()
