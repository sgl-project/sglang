"""Unit and integration tests for single-copy pool-direct MLX KV lifecycle (R3.5b)."""

from __future__ import annotations

import gc
import importlib.util
import os
import platform
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_mlx_ci
from sglang.test.test_utils import CustomTestCase

register_mlx_ci(est_time=6, suite="extra-unit-test-mlx")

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
    import torch
    from mlx_lm.models import llama

    from sglang.srt.hardware_backend.mlx.aot import (
        MlxAOTKernelContext,
        MlxAOTKernelSet,
        MlxAOTPagedDecodeKernel,
    )
    from sglang.srt.hardware_backend.mlx.kv_cache import (
        BatchedDecodeContext,
        ContiguousAttentionKVCache,
        MlxAttentionKVPool,
        MlxModelCacheLayout,
        clear_context,
        find_attention_layers,
        get_layer_window_sizes,
        patch_model_attention,
        set_context,
    )
    from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner
    from sglang.srt.hardware_backend.mlx.tp_worker import MlxTpModelWorker
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.runtime_context import get_context


def _make_llama_runner(
    req_to_token_pool=None,
    *,
    head_dim: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    num_layers: int = 4,
    use_paged_decode: bool = True,
    disable_radix_cache: bool = False,
    pool_size: int = 128,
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
    runner._trunk = getattr(model, "model", None)
    runner.disable_radix_cache = disable_radix_cache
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
    runner._pool_size = pool_size

    if use_paged_decode and _has_metal_paged_decode():
        with (
            envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(True),
            envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(False),
        ):
            runner._aot_kernels = runner._build_aot_kernels()
    elif use_paged_decode:
        runner._aot_kernels = MlxAOTKernelSet(
            paged_decode_attn=MlxAOTPagedDecodeKernel(
                head_dim=head_dim,
                num_qo_heads=num_heads,
                num_kv_heads=num_kv_heads,
                paged_decode_attn=lambda *a, **kw: None,
                paged_decode_attn_write_kv=lambda *a, **kw: None,
            )
        )
    else:
        runner._aot_kernels = MlxAOTKernelSet()
    runner.init_cache_pools(req_to_token_pool)
    return runner


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, "requires Apple Silicon + MLX")
class TestZeroBufferPoolBoundCache(CustomTestCase):
    """Seam 1: ContiguousAttentionKVCache zero-buffer bind, lazy hydration, and reset."""

    @staticmethod
    def _populated_pool():
        pool = MlxAttentionKVPool(
            pool_size=16, num_layers=1, n_kv_heads=2, head_dim=4, dtype=mx.float16
        )
        slots = [2, 5, 7, 9]
        k_vals = mx.stack(
            [mx.full((2, 4), float(slot), dtype=mx.float16) for slot in slots],
            axis=0,
        )
        v_vals = -k_vals
        pool.set_kv(0, mx.array(slots, dtype=mx.int32), k_vals, v_vals)
        mx.eval(*pool.all_buffers())
        return pool, slots

    def test_bind_pooled_slots_leaves_zero_buffers_and_eval_safe_state(self):
        pool, _ = self._populated_pool()
        cache = ContiguousAttentionKVCache(max_seq_len=8)
        cache.bind_pooled_slots(pool, 0, [2, 5, 7], 2, 4, mx.float16)

        self.assertIsNone(cache.keys)
        self.assertIsNone(cache.values)
        self.assertEqual(cache.offset, 3)
        self.assertEqual(cache._materialized_offset, 0)
        self.assertFalse(hasattr(cache, "bits"))
        mx.async_eval(*cache.state)
        mx.eval(*cache.state)

        cache.record_pooled_token(pool, 0, 9, 2, 4, mx.float16)
        self.assertIsNone(cache.keys)
        self.assertIsNone(cache.values)
        self.assertEqual(cache.offset, 4)

    def test_lazy_hydration_on_fallback_get_kv_write_token_and_update_and_fetch(self):
        pool, _ = self._populated_pool()

        # 1) get_kv() + windowed get_kv()
        cache_get = ContiguousAttentionKVCache(max_seq_len=8)
        cache_get.bind_pooled_slots(pool, 0, [2, 5, 7], 2, 4, mx.float16)
        cache_get.record_pooled_token(pool, 0, 9, 2, 4, mx.float16)
        k_all, v_all = cache_get.get_kv()
        mx.eval(k_all, v_all)
        self.assertEqual(k_all.shape, (1, 2, 4, 4))
        self.assertEqual(
            [k_all[0, 0, t, 0].item() for t in range(4)], [2.0, 5.0, 7.0, 9.0]
        )
        self.assertEqual(
            [v_all[0, 1, t, 3].item() for t in range(4)], [-2.0, -5.0, -7.0, -9.0]
        )
        self.assertEqual(cache_get._materialized_offset, 4)
        k_win, _ = cache_get.get_kv(window=2)
        mx.eval(k_win)
        self.assertEqual([k_win[0, 0, t, 0].item() for t in range(2)], [7.0, 9.0])

        # 2) write_token() after bind + record_pooled_token
        cache_write = ContiguousAttentionKVCache(max_seq_len=8)
        cache_write.bind_pooled_slots(pool, 0, [2, 5, 7], 2, 4, mx.float16)
        cache_write.record_pooled_token(pool, 0, 9, 2, 4, mx.float16)
        k_new = mx.full((1, 2, 1, 4), 11.0, dtype=mx.float16)
        v_new = mx.full((1, 2, 1, 4), -11.0, dtype=mx.float16)
        cache_write.write_token(k_new, v_new)
        k_w, v_w = cache_write.get_kv()
        mx.eval(k_w, v_w)
        self.assertEqual(k_w.shape, (1, 2, 5, 4))
        self.assertEqual(
            [k_w[0, 0, t, 0].item() for t in range(5)], [2.0, 5.0, 7.0, 9.0, 11.0]
        )
        self.assertEqual(cache_write._materialized_offset, 5)

        # 3) update_and_fetch() with sequence growing past initial max_seq_len=2
        cache_upd = ContiguousAttentionKVCache(max_seq_len=2)
        cache_upd.bind_pooled_slots(pool, 0, [2, 5, 7], 2, 4, mx.float16)
        k_chunk = mx.stack(
            [
                mx.full((1, 2, 4), 13.0, dtype=mx.float16),
                mx.full((1, 2, 4), 15.0, dtype=mx.float16),
            ],
            axis=2,
        )
        k_u, v_u = cache_upd.update_and_fetch(k_chunk, -k_chunk)
        mx.eval(k_u, v_u)
        self.assertEqual(k_u.shape, (1, 2, 5, 4))
        self.assertEqual(
            [k_u[0, 0, t, 0].item() for t in range(5)], [2.0, 5.0, 7.0, 13.0, 15.0]
        )
        self.assertEqual(cache_upd.offset, 5)
        self.assertEqual(cache_upd._materialized_offset, 5)

    def test_reset_reclaims_oversized_buffers_only(self):
        cache = ContiguousAttentionKVCache(
            n_kv_heads=2, head_dim=4, max_seq_len=4, dtype=mx.float16
        )
        k_small = mx.ones((1, 2, 2, 4), dtype=mx.float16)
        cache.update_and_fetch(k_small, -k_small)
        cache.reset()
        self.assertIsNotNone(cache.keys)
        self.assertEqual(cache.offset, 0)
        self.assertEqual(cache.max_seq_len, 4)

        k_big = mx.ones((1, 2, 6, 4), dtype=mx.float16)
        cache.update_and_fetch(k_big, -k_big)
        self.assertGreater(cache.max_seq_len, 4)
        cache.reset()
        self.assertIsNone(cache.keys)
        self.assertIsNone(cache.values)
        self.assertEqual(cache.max_seq_len, 4)
        self.assertEqual(cache.offset, 0)
        self.assertEqual(cache._materialized_offset, 0)

    def test_is_pool_backed_for_decode_and_unpooled_write_tracking(self):
        pool, _ = self._populated_pool()
        cache = ContiguousAttentionKVCache(max_seq_len=8)
        self.assertFalse(cache.is_pool_backed_for_decode)

        cache.bind_pooled_slots(pool, 0, [2, 5, 7], 2, 4, mx.float16)
        self.assertTrue(cache.is_pool_backed_for_decode)

        k_tok = mx.ones((1, 2, 1, 4), dtype=mx.float16)
        cache.write_token(k_tok, -k_tok)
        self.assertFalse(cache.is_pool_backed_for_decode)
        self.assertTrue(cache._has_unpooled_writes)

        # Re-binding clears _has_unpooled_writes; reset also clears it.
        cache.bind_pooled_slots(pool, 0, [2, 5, 7, 9], 2, 4, mx.float16)
        self.assertTrue(cache.is_pool_backed_for_decode)
        cache.update_and_fetch(k_tok, -k_tok)
        self.assertFalse(cache.is_pool_backed_for_decode)
        cache.reset()
        self.assertFalse(cache._has_unpooled_writes)
        self.assertFalse(cache.is_pool_backed_for_decode)

    def test_from_decode_and_wrapper_refuse_paged_decode_when_unpooled_or_unsynced(
        self,
    ):
        from unittest.mock import MagicMock

        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

        pool, _ = self._populated_pool()
        r2t = ReqToTokenPool(
            size=2, row_width=16, device="cpu", enable_memory_saver=False
        )
        r2t.req_to_token[0, :6] = torch.tensor([2, 5, 7, 9, 10, 11], dtype=torch.int32)

        fake_paged_fn = MagicMock(
            side_effect=AssertionError("paged_decode_attn must not run")
        )
        fake_paged_write_fn = MagicMock(
            side_effect=AssertionError("paged_decode_attn_write_kv must not run")
        )
        kset = MlxAOTKernelSet(
            paged_decode_attn=MlxAOTPagedDecodeKernel(
                head_dim=64,
                num_qo_heads=4,
                num_kv_heads=2,
                paged_decode_attn=fake_paged_fn,
                paged_decode_attn_write_kv=fake_paged_write_fn,
            )
        )

        # 1) req_synced_offset lagging behind cache.offset disables paged_decode
        c0 = ContiguousAttentionKVCache(max_seq_len=16)
        c0.bind_pooled_slots(pool, 0, [2, 5, 7], 2, 4, mx.float16)
        c0.offset = 4
        aot_ctx = MlxAOTKernelContext.from_decode(
            aot_kernels=kset,
            kv_pool=pool,
            req_ids=["r0"],
            req_pool_idx={"r0": 0},
            req_to_token_pool=r2t,
            layer_caches=[[c0]],
            req_owned_lens={"r0": 5},
            req_synced_offset={"r0": 3},
        )
        self.assertIsNone(aot_ctx.paged_decode)

        # 2) Wrapper refuses paged_decode if cache._has_unpooled_writes is True
        model = llama.Model(
            llama.ModelArgs(
                model_type="llama",
                hidden_size=4 * 64,
                num_hidden_layers=1,
                intermediate_size=4 * 64 * 2,
                num_attention_heads=4,
                rms_norm_eps=1e-5,
                vocab_size=64,
                head_dim=64,
                num_key_value_heads=2,
            )
        )
        patch_model_attention(model)
        wrapper = model.model.layers[0].self_attn
        q_pool = MlxAttentionKVPool(
            pool_size=16, num_layers=1, n_kv_heads=2, head_dim=64, dtype=mx.float16
        )
        c_unpooled = ContiguousAttentionKVCache(max_seq_len=16)
        c_unpooled.update_and_fetch(
            mx.ones((1, 2, 2, 64), dtype=mx.float16),
            mx.ones((1, 2, 2, 64), dtype=mx.float16),
        )
        self.assertTrue(c_unpooled._has_unpooled_writes)
        ctx = BatchedDecodeContext(
            batch_size=1,
            seq_lens=[2],
            attention_layer_caches=[[c_unpooled]],
            full_kv_pool_index_by_layer={0: 0},
        )
        ctx.aot.paged_decode = SimpleNamespace(
            kernel=kset.paged_decode_attn,
            kv_pool=q_pool,
            page_table=mx.array([[1, 2, 3]], dtype=mx.int32),
            new_token_slots=mx.array([3], dtype=mx.int32),
            new_token_slots_list=[3],
        )
        x_step = mx.random.normal((1, 1, 4 * 64)).astype(mx.float16)
        set_context(ctx)
        try:
            out = wrapper(x_step)
            mx.eval(out)
        finally:
            clear_context()
        fake_paged_fn.assert_not_called()
        fake_paged_write_fn.assert_not_called()


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, "requires Apple Silicon + MLX")
class TestPoolDirectPrefillAndLazyEval(CustomTestCase):
    """Seam 2 (prefill) & Seam 3 (lazy-graph pool eval) lifecycle tests."""

    def test_can_use_paged_decode_pool_direct_gating(self):
        mx.random.seed(11)
        runner = _make_llama_runner(num_layers=2, use_paged_decode=True)
        self.assertTrue(runner._can_use_paged_decode_pool_direct())

        runner.disable_radix_cache = True
        self.assertFalse(runner._can_use_paged_decode_pool_direct())
        runner.disable_radix_cache = False

        saved_pool = runner._attention_kv_pool
        runner._attention_kv_pool = None
        self.assertFalse(runner._can_use_paged_decode_pool_direct())
        runner._attention_kv_pool = saved_pool

        saved_pool.quant_bits = 8
        self.assertTrue(saved_pool.is_quantized)
        if runner._aot_kernels.paged_decode_attn.supports_quantized:
            self.assertTrue(runner._can_use_paged_decode_pool_direct())
        else:
            self.assertFalse(runner._can_use_paged_decode_pool_direct())
        saved_pool.quant_group_size = 32
        self.assertFalse(runner._can_use_paged_decode_pool_direct())
        saved_pool.quant_group_size = 64
        saved_pool.quant_bits = None

        saved_layout = runner._cache_layout
        runner._cache_layout = SimpleNamespace(
            has_sliding_window_layers=True, num_full_attention_layers=2
        )
        self.assertFalse(runner._can_use_paged_decode_pool_direct())
        runner._cache_layout = saved_layout

        runner._aot_kernels = MlxAOTKernelSet()
        self.assertFalse(runner._can_use_paged_decode_pool_direct())

    def test_prefill_pool_direct_zero_buffer_and_lazy_pool_eval_all_layers(self):
        mx.random.seed(17)
        runner_ref = _make_llama_runner(num_layers=4, use_paged_decode=False)
        mx.random.seed(17)
        runner_pd = _make_llama_runner(num_layers=4, use_paged_decode=True)

        prompt = [1, 5, 9, 13, 17]
        slots = [10, 11, 12, 13, 14]

        # Run non-pool-direct baseline (needs explicit pool eval for comparison)
        tok_ref = runner_ref.prefill(
            req_id="r_ref",
            new_token_ids=prompt,
            full_token_ids=prompt,
            prefix_slot_ids=[],
            new_slot_ids=slots,
            req_pool_idx=0,
        )
        mx.eval(*runner_ref._attention_kv_pool.all_buffers())

        # Spy on mx.eval inside eval_pending to verify pool buffers are passed
        # directly, even for the last layer whose pool write is disconnected from logits.
        orig_mx_eval = mx.eval
        eval_calls = []

        def recording_eval(*args, **kwargs):
            eval_calls.append([id(a) for a in args if isinstance(a, mx.array)])
            return orig_mx_eval(*args, **kwargs)

        pending = runner_pd.prefill_start(
            req_id="r_pd",
            new_token_ids=prompt,
            full_token_ids=prompt,
            prefix_slot_ids=[],
            new_slot_ids=slots,
            req_pool_idx=0,
            needs_logits=False,
        )
        for layer_idx in range(4):
            c = pending.cache[layer_idx]
            self.assertIsInstance(c, ContiguousAttentionKVCache)
            self.assertIsNone(c.keys)
            self.assertIsNone(c.values)
            self.assertEqual(c._materialized_offset, 0)
            self.assertEqual(c.offset, len(prompt))
            self.assertEqual(c.state, ())

        state_arrays = MlxModelRunner.cache_state_arrays([pending.cache])
        state_ids = {id(a) for a in state_arrays}
        for buf in runner_pd._attention_kv_pool.all_buffers():
            self.assertIn(id(buf), state_ids)

        with patch("mlx.core.eval", side_effect=recording_eval):
            runner_pd.eval_pending(pending)
        tok_pd_no_logits = runner_pd.prefill_finalize(pending)
        self.assertEqual(tok_pd_no_logits, 0)
        flat_eval_ids = {arr_id for call in eval_calls for arr_id in call}
        for buf in runner_pd._attention_kv_pool.all_buffers():
            self.assertIn(id(buf), flat_eval_ids)

        # Verify ALL 4 layers' pool KV match reference without extra mx.eval on pool
        slots_mx = mx.array(slots, dtype=mx.int32)
        for layer_idx in range(4):
            k_ref, v_ref = runner_ref._attention_kv_pool.get_kv(layer_idx, slots_mx)
            k_pd, v_pd = runner_pd._attention_kv_pool.get_kv(layer_idx, slots_mx)
            self.assertTrue(mx.array_equal(k_pd, k_ref).item(), f"layer {layer_idx} K")
            self.assertTrue(mx.array_equal(v_pd, v_ref).item(), f"layer {layer_idx} V")

        # Partial prefix hit + full prefix hit (rerun last token) keep zero buffers
        # and match baseline token-for-token.
        partial_new = [21, 25]
        partial_slots = [20, 21]
        tok_ref_hit = runner_ref.prefill(
            req_id="r_ref_hit",
            new_token_ids=partial_new,
            full_token_ids=prompt + partial_new,
            prefix_slot_ids=slots,
            new_slot_ids=partial_slots,
            req_pool_idx=1,
        )
        tok_pd_hit = runner_pd.prefill(
            req_id="r_pd_hit",
            new_token_ids=partial_new,
            full_token_ids=prompt + partial_new,
            prefix_slot_ids=slots,
            new_slot_ids=partial_slots,
            req_pool_idx=1,
        )
        self.assertEqual(tok_pd_hit, tok_ref_hit)
        for c in runner_pd._req_caches["r_pd_hit"]:
            self.assertIsNone(c.keys)
            self.assertIsNone(c.values)
            self.assertEqual(c.offset, len(prompt) + len(partial_new))

        # Full cache hit (new_token_ids=[], new_slot_ids=[]): reruns last token
        tok_ref_full = runner_ref.prefill(
            req_id="r_ref_full",
            new_token_ids=[],
            full_token_ids=prompt + partial_new,
            prefix_slot_ids=slots + partial_slots,
            new_slot_ids=[],
            req_pool_idx=2,
        )
        tok_pd_full = runner_pd.prefill(
            req_id="r_pd_full",
            new_token_ids=[],
            full_token_ids=prompt + partial_new,
            prefix_slot_ids=slots + partial_slots,
            new_slot_ids=[],
            req_pool_idx=2,
        )
        self.assertEqual(tok_pd_full, tok_ref_full)
        for c in runner_pd._req_caches["r_pd_full"]:
            self.assertIsNone(c.keys)
            self.assertIsNone(c.values)
            self.assertEqual(c.offset, len(prompt) + len(partial_new))

        # Empty new_slot_ids with non-empty new_token_ids falls back safely to contiguous
        tok_pd_fallback = runner_pd.prefill(
            req_id="r_pd_empty_slots",
            new_token_ids=prompt,
            full_token_ids=prompt,
            prefix_slot_ids=[],
            new_slot_ids=[],
            req_pool_idx=3,
        )
        self.assertEqual(tok_pd_fallback, tok_ref)
        for c in runner_pd._req_caches["r_pd_empty_slots"]:
            self.assertIsNotNone(c.keys)
            self.assertEqual(c.offset, len(prompt))

    def test_prefill_pool_direct_handles_auxiliary_track_len_and_unrestored_fallback(
        self,
    ):
        class _AuxNativeCache:
            def __init__(self):
                self._state = [mx.array([0.0], dtype=mx.float32)]

            @property
            def state(self):
                return self._state

            @state.setter
            def state(self, val):
                self._state = val

        class _HybridModel:
            def make_cache(self):
                return [_AuxNativeCache(), None]

            def __call__(self, inputs, cache=None):
                B, S = inputs.shape
                cache[0].state = [cache[0].state[0] + float(S)]
                k = mx.ones((B, 2, S, 64), dtype=mx.float16)
                cache[1].update_and_fetch(k, -k)
                return mx.zeros((B, S, 16), dtype=mx.float16)

        model = _HybridModel()
        runner = MlxModelRunner.__new__(MlxModelRunner)
        runner.model = model
        runner._trunk = None
        runner.disable_radix_cache = False
        runner._cache_layout = MlxModelCacheLayout.from_attention_discovery(
            [SimpleNamespace(), SimpleNamespace(self_attn=object())],
            [None, "self_attn"],
        )
        runner._max_seq_len = 64
        runner._cache_pool = []
        runner._req_caches = {}
        runner._req_token_ids = {}
        runner._req_sampling = {}
        runner._req_pool_idx = {}
        runner._req_synced_offset = {}
        runner._req_kv_info = {}
        runner._req_owned_len = {}
        runner._decode_step_ct = 0
        runner._clear_steps = 0
        runner._enable_sampling = False
        runner._sanitize_nan = False
        runner._pool_size = 64
        runner._attention_kv_pool = MlxAttentionKVPool(
            pool_size=65, num_layers=1, n_kv_heads=2, head_dim=64, dtype=mx.float16
        )
        runner._req_to_token_pool = None
        runner._aot_kernels = MlxAOTKernelSet(
            paged_decode_attn=MlxAOTPagedDecodeKernel(
                head_dim=64,
                num_qo_heads=4,
                num_kv_heads=2,
                paged_decode_attn=lambda *a, **kw: None,
                paged_decode_attn_write_kv=lambda *a, **kw: None,
            )
        )
        self.assertTrue(runner._can_use_paged_decode_pool_direct())

        req = SimpleNamespace(
            kv=SimpleNamespace(
                mamba_last_track_seqlen=None, mamba_ping_pong_track_buffer=None
            ),
            mamba_branching_seqlen=None,
        )
        with patch(
            "sglang.srt.hardware_backend.mlx.model_runner.mamba_cache_chunk_size",
            return_value=4,
        ):
            # 1) track_len split: 6 new tokens with chunk_size=4 splits 4 + 2
            runner.prefill(
                req_id="aux_track",
                new_token_ids=[1, 2, 3, 4, 5, 6],
                full_token_ids=[1, 2, 3, 4, 5, 6],
                prefix_slot_ids=[],
                new_slot_ids=[1, 2, 3, 4, 5, 6],
                req_pool_idx=0,
                req=req,
            )
            attn_c = runner._req_caches["aux_track"][1]
            self.assertIsInstance(attn_c, ContiguousAttentionKVCache)
            self.assertIsNone(attn_c.keys)
            self.assertIsNone(attn_c.values)
            self.assertEqual(attn_c.offset, 6)
            self.assertEqual(runner._req_caches["aux_track"][0].state[0].item(), 6.0)

            # 2) Unrestored auxiliary state prefix hit fallback (full prompt rerun)
            runner.prefill(
                req_id="aux_unrestored",
                new_token_ids=[5, 6],
                full_token_ids=[1, 2, 3, 4, 5, 6],
                prefix_slot_ids=[1, 2, 3, 4],
                new_slot_ids=[7, 8],
                req_pool_idx=1,
                req=req,
            )
            attn_c2 = runner._req_caches["aux_unrestored"][1]
            self.assertIsInstance(attn_c2, ContiguousAttentionKVCache)
            self.assertIsNone(attn_c2.keys)
            self.assertIsNone(attn_c2.values)
            self.assertEqual(attn_c2.offset, 6)
            self.assertEqual(attn_c2._pool_ref.pending_slots, [1, 2, 3, 4, 7, 8])


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, "requires Apple Silicon + MLX")
class TestPoolDirectChunkedExtendLifecycle(CustomTestCase):
    """Seam 2 (extend_start) + end-to-end single-copy lifecycle tests."""

    def test_chunked_extend_keeps_zero_buffers_and_falls_back_when_no_slots(self):
        mx.random.seed(23)
        runner_ref = _make_llama_runner(num_layers=4, use_paged_decode=False)
        mx.random.seed(23)
        runner_pd = _make_llama_runner(num_layers=4, use_paged_decode=True)

        chunks = [[1, 2, 3], [4, 5, 6, 7], [8, 9]]
        slot_chunks = [[10, 11, 12], [13, 14, 15, 16], [17, 18]]
        full_prompt = [t for ch in chunks for t in ch]

        # Chunk 1 (prefill, needs_logits=False)
        runner_ref.prefill(
            req_id="r_ref",
            new_token_ids=chunks[0],
            full_token_ids=chunks[0],
            prefix_slot_ids=[],
            new_slot_ids=slot_chunks[0],
            req_pool_idx=0,
            needs_logits=False,
        )
        runner_pd.prefill(
            req_id="r_pd",
            new_token_ids=chunks[0],
            full_token_ids=chunks[0],
            prefix_slot_ids=[],
            new_slot_ids=slot_chunks[0],
            req_pool_idx=0,
            needs_logits=False,
        )

        # Chunk 2 (extend, needs_logits=False) -> must stay zero-buffer
        runner_ref.extend(
            req_id="r_ref",
            new_token_ids=chunks[1],
            new_slot_ids=slot_chunks[1],
            needs_logits=False,
        )
        pending_e2 = runner_pd.extend_start(
            req_id="r_pd",
            new_token_ids=chunks[1],
            new_slot_ids=slot_chunks[1],
            needs_logits=False,
        )
        for c in runner_pd._req_caches["r_pd"]:
            self.assertIsNone(c.keys)
            self.assertIsNone(c.values)
            self.assertEqual(c._materialized_offset, 0)
            self.assertEqual(c.offset, 7)
        state_ids = {id(a) for a in runner_pd.cache_state_arrays([pending_e2.cache])}
        for buf in runner_pd._attention_kv_pool.all_buffers():
            self.assertIn(id(buf), state_ids)
        runner_pd.eval_pending(pending_e2)
        runner_pd.extend_finalize(pending_e2)

        # Chunk 3 (final extend, needs_logits=True)
        tok_ref = runner_ref.extend(
            req_id="r_ref",
            new_token_ids=chunks[2],
            new_slot_ids=slot_chunks[2],
            needs_logits=True,
        )
        tok_pd = runner_pd.extend(
            req_id="r_pd",
            new_token_ids=chunks[2],
            new_slot_ids=slot_chunks[2],
            needs_logits=True,
        )
        self.assertEqual(tok_pd, tok_ref)
        for c in runner_pd._req_caches["r_pd"]:
            self.assertIsNone(c.keys)
            self.assertIsNone(c.values)
            self.assertEqual(c.offset, len(full_prompt))
            self.assertEqual(
                c._pool_ref.pending_slots, [s for sc in slot_chunks for s in sc]
            )

        # Verify ALL 4 layers in pool match reference without extra eval
        mx.eval(*runner_ref._attention_kv_pool.all_buffers())
        all_slots = mx.array([s for sc in slot_chunks for s in sc], dtype=mx.int32)
        for layer_idx in range(4):
            k_ref, v_ref = runner_ref._attention_kv_pool.get_kv(layer_idx, all_slots)
            k_pd, v_pd = runner_pd._attention_kv_pool.get_kv(layer_idx, all_slots)
            self.assertTrue(mx.array_equal(k_pd, k_ref).item(), f"layer {layer_idx} K")
            self.assertTrue(mx.array_equal(v_pd, v_ref).item(), f"layer {layer_idx} V")

        # Fallback test: extend with empty new_slot_ids hydrates prefix safely
        runner_ref.prefill(
            req_id="r_ref2",
            new_token_ids=chunks[0],
            full_token_ids=chunks[0],
            prefix_slot_ids=[],
            new_slot_ids=[30, 31, 32],
            req_pool_idx=1,
            needs_logits=False,
        )
        runner_pd.prefill(
            req_id="r_pd2",
            new_token_ids=chunks[0],
            full_token_ids=chunks[0],
            prefix_slot_ids=[],
            new_slot_ids=[30, 31, 32],
            req_pool_idx=1,
            needs_logits=False,
        )
        tok_ref2 = runner_ref.extend(
            req_id="r_ref2", new_token_ids=chunks[1], new_slot_ids=[], needs_logits=True
        )
        tok_pd2 = runner_pd.extend(
            req_id="r_pd2", new_token_ids=chunks[1], new_slot_ids=[], needs_logits=True
        )
        self.assertEqual(tok_pd2, tok_ref2)
        for c in runner_pd._req_caches["r_pd2"]:
            self.assertIsNotNone(c.keys)
            self.assertEqual(c.offset, 7)

    def test_extend_pool_direct_preserves_auxiliary_state_in_hybrid_model(self):
        class _AuxNativeCache:
            def __init__(self):
                self._state = [mx.array([0.0], dtype=mx.float32)]

            @property
            def state(self):
                return self._state

            @state.setter
            def state(self, val):
                self._state = val

        class _HybridModel:
            def make_cache(self):
                return [_AuxNativeCache(), None]

            def __call__(self, inputs, cache=None):
                B, S = inputs.shape
                cache[0].state = [cache[0].state[0] + float(S)]
                k = mx.ones((B, 2, S, 64), dtype=mx.float16)
                cache[1].update_and_fetch(k, -k)
                return mx.zeros((B, S, 16), dtype=mx.float16)

        runner = MlxModelRunner.__new__(MlxModelRunner)
        runner.model = _HybridModel()
        runner._trunk = None
        runner.disable_radix_cache = False
        runner._cache_layout = MlxModelCacheLayout.from_attention_discovery(
            [SimpleNamespace(), SimpleNamespace(self_attn=object())],
            [None, "self_attn"],
        )
        runner._max_seq_len = 64
        runner._cache_pool = []
        runner._req_caches = {}
        runner._req_token_ids = {}
        runner._req_sampling = {}
        runner._req_pool_idx = {}
        runner._req_synced_offset = {}
        runner._req_kv_info = {}
        runner._req_owned_len = {}
        runner._decode_step_ct = 0
        runner._clear_steps = 0
        runner._enable_sampling = False
        runner._sanitize_nan = False
        runner._pool_size = 64
        runner._attention_kv_pool = MlxAttentionKVPool(
            pool_size=65, num_layers=1, n_kv_heads=2, head_dim=64, dtype=mx.float16
        )
        runner._req_to_token_pool = None
        runner._aot_kernels = MlxAOTKernelSet(
            paged_decode_attn=MlxAOTPagedDecodeKernel(
                head_dim=64,
                num_qo_heads=4,
                num_kv_heads=2,
                paged_decode_attn=lambda *a, **kw: None,
                paged_decode_attn_write_kv=lambda *a, **kw: None,
            )
        )
        runner.prefill(
            req_id="h0",
            new_token_ids=[1, 2, 3],
            full_token_ids=[1, 2, 3],
            prefix_slot_ids=[],
            new_slot_ids=[1, 2, 3],
            req_pool_idx=0,
            needs_logits=False,
        )
        runner.extend(
            req_id="h0",
            new_token_ids=[4, 5],
            new_slot_ids=[4, 5],
            needs_logits=True,
        )
        self.assertEqual(runner._req_caches["h0"][0].state[0].item(), 5.0)
        attn_c = runner._req_caches["h0"][1]
        self.assertIsNone(attn_c.keys)
        self.assertIsNone(attn_c.values)
        self.assertEqual(attn_c.offset, 5)
        self.assertEqual(attn_c._pool_ref.pending_slots, [1, 2, 3, 4, 5])

    @unittest.skipUnless(
        _has_metal_paged_decode(),
        "Requires compiled sgl_kernel._metal paged_decode_attn",
    )
    def test_synthetic_chunked_prefill_chained_decode_release_radix_hit_and_fallback(
        self,
    ):
        r2t_ref = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        r2t_pd = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        mx.random.seed(42)
        runner_ref = _make_llama_runner(r2t_ref, num_layers=3, use_paged_decode=False)
        mx.random.seed(42)
        runner_pd = _make_llama_runner(r2t_pd, num_layers=3, use_paged_decode=True)
        self.assertTrue(runner_pd._can_use_paged_decode_pool_direct())

        c1, c2 = [1, 2, 3, 4], [5, 6, 7]
        s1, s2 = [1, 2, 3, 4], [5, 6, 7]
        decode_slots = [8, 9, 10, 11]
        all_req0_slots = s1 + s2 + decode_slots
        r2t_ref.req_to_token[0, : len(all_req0_slots)] = torch.tensor(
            all_req0_slots, dtype=torch.int32
        )
        r2t_pd.req_to_token[0, : len(all_req0_slots)] = torch.tensor(
            all_req0_slots, dtype=torch.int32
        )
        kv_ref = SimpleNamespace(
            kv_allocated_len=len(s1) + len(s2),
            kv_committed_len=len(s1) + len(s2),
            mamba_last_track_seqlen=None,
        )
        kv_pd = SimpleNamespace(
            kv_allocated_len=len(s1) + len(s2),
            kv_committed_len=len(s1) + len(s2),
            mamba_last_track_seqlen=None,
        )

        # Chunked prefill + extend
        runner_ref.prefill(
            req_id="r0",
            new_token_ids=c1,
            full_token_ids=c1,
            prefix_slot_ids=[],
            new_slot_ids=s1,
            req_pool_idx=0,
            req=SimpleNamespace(kv=kv_ref),
            needs_logits=False,
        )
        runner_pd.prefill(
            req_id="r0",
            new_token_ids=c1,
            full_token_ids=c1,
            prefix_slot_ids=[],
            new_slot_ids=s1,
            req_pool_idx=0,
            req=SimpleNamespace(kv=kv_pd),
            needs_logits=False,
        )
        tok0_ref = runner_ref.extend(
            req_id="r0", new_token_ids=c2, new_slot_ids=s2, needs_logits=True
        )
        tok0_pd = runner_pd.extend(
            req_id="r0", new_token_ids=c2, new_slot_ids=s2, needs_logits=True
        )
        self.assertEqual(tok0_pd, tok0_ref)

        # Sync + chained paged decode (3 steps)
        out_ref, out_pd = [tok0_ref], [tok0_pd]
        for _ in range(3):
            kv_ref.kv_allocated_len += 1
            kv_pd.kv_allocated_len += 1
        p_ref0 = runner_ref.decode_batch_start(["r0"])
        p_pd0 = runner_pd.decode_batch_start(["r0"])
        p_ref1 = runner_ref.decode_batch_start_chained(p_ref0)
        p_pd1 = runner_pd.decode_batch_start_chained(p_pd0)
        p_ref2 = runner_ref.decode_batch_start_chained(p_ref1)
        p_pd2 = runner_pd.decode_batch_start_chained(p_pd1)

        for pr, pp in ((p_ref0, p_pd0), (p_ref1, p_pd1), (p_ref2, p_pd2)):
            out_ref.append(runner_ref.decode_batch_finalize(pr)[0])
            out_pd.append(runner_pd.decode_batch_finalize(pp)[0])
        self.assertEqual(out_pd, out_ref)

        # Still zero-buffer across ALL layers after sync + chained paged decode!
        for c in runner_pd._req_caches["r0"]:
            self.assertIsNone(c.keys)
            self.assertIsNone(c.values)
            self.assertEqual(c._materialized_offset, 0)
            self.assertEqual(c.offset, len(c1) + len(c2) + 3)

        # Mid-decode fallback (4th decode step without owned slot -> forces SDPA hydration)
        # Note: kv_pd.kv_allocated_len stays at 10 while valid_len=11 -> triggers fallback!
        tok4_ref = runner_ref.decode_batch(["r0"])[0]
        tok4_pd = runner_pd.decode_batch(["r0"])[0]
        self.assertEqual(tok4_pd, tok4_ref)
        for c in runner_pd._req_caches["r0"]:
            self.assertIsNotNone(c.keys)
            self.assertEqual(c._materialized_offset, len(c1) + len(c2) + 4)

        # Release owned prefix (10 tokens: 7 prompt + 3 paged decode steps)
        runner_ref.release_request_row("r0", kv_ref.kv_allocated_len)
        runner_ref.remove_request("r0")
        runner_pd.release_request_row("r0", kv_pd.kv_allocated_len)
        runner_pd.remove_request("r0")

        # RadixCache prefix hit on those 10 slots + 2 new tokens -> paged decode
        hit_slots = all_req0_slots[:10]
        hit_new_slots = [20, 21]
        hit_decode_slot = [22]
        r2t_ref.req_to_token[1, :13] = torch.tensor(
            hit_slots + hit_new_slots + hit_decode_slot, dtype=torch.int32
        )
        r2t_pd.req_to_token[1, :13] = torch.tensor(
            hit_slots + hit_new_slots + hit_decode_slot, dtype=torch.int32
        )
        kv_ref1 = SimpleNamespace(
            kv_allocated_len=12, kv_committed_len=12, mamba_last_track_seqlen=None
        )
        kv_pd1 = SimpleNamespace(
            kv_allocated_len=12, kv_committed_len=12, mamba_last_track_seqlen=None
        )
        prefix_tokens = c1 + c2 + out_pd[:3]
        new_tokens = [14, 15]
        tok_hit_ref = runner_ref.prefill(
            req_id="r1",
            new_token_ids=new_tokens,
            full_token_ids=prefix_tokens + new_tokens,
            prefix_slot_ids=hit_slots,
            new_slot_ids=hit_new_slots,
            req_pool_idx=1,
            req=SimpleNamespace(kv=kv_ref1),
        )
        tok_hit_pd = runner_pd.prefill(
            req_id="r1",
            new_token_ids=new_tokens,
            full_token_ids=prefix_tokens + new_tokens,
            prefix_slot_ids=hit_slots,
            new_slot_ids=hit_new_slots,
            req_pool_idx=1,
            req=SimpleNamespace(kv=kv_pd1),
        )
        self.assertEqual(tok_hit_pd, tok_hit_ref)
        for c in runner_pd._req_caches["r1"]:
            self.assertIsNone(c.keys)
            self.assertIsNone(c.values)
            self.assertEqual(c.offset, 12)

        kv_ref1.kv_allocated_len += 1
        kv_pd1.kv_allocated_len += 1
        d_hit_ref = runner_ref.decode_batch(["r1"])[0]
        d_hit_pd = runner_pd.decode_batch(["r1"])[0]
        self.assertEqual(d_hit_pd, d_hit_ref)
        for c in runner_pd._req_caches["r1"]:
            self.assertIsNone(c.keys)
            self.assertIsNone(c.values)
            self.assertEqual(c.offset, 13)

    @unittest.skipUnless(
        _has_metal_paged_decode(),
        "Requires compiled sgl_kernel._metal paged_decode_attn",
    )
    def test_reentering_paged_decode_after_single_step_fallback_does_not_lose_token(
        self,
    ):
        r2t_ref = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        r2t_pd = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        mx.random.seed(99)
        runner_ref = _make_llama_runner(r2t_ref, num_layers=3, use_paged_decode=False)
        mx.random.seed(99)
        runner_pd = _make_llama_runner(r2t_pd, num_layers=3, use_paged_decode=True)
        self.assertTrue(runner_pd._can_use_paged_decode_pool_direct())

        r0_prefill, r0_slots = [1, 2, 3, 4], [1, 2, 3, 4]
        r0_dec_slots = [5, 6, 7]
        r1_prefill, r1_slots = [8, 9, 10], [20, 21, 22]

        r2t_ref.req_to_token[0, :7] = torch.tensor(
            r0_slots + r0_dec_slots, dtype=torch.int32
        )
        r2t_pd.req_to_token[0, :7] = torch.tensor(
            r0_slots + r0_dec_slots, dtype=torch.int32
        )
        r2t_ref.req_to_token[1, :4] = torch.tensor(r1_slots + [23], dtype=torch.int32)
        r2t_pd.req_to_token[1, :4] = torch.tensor(r1_slots + [23], dtype=torch.int32)

        # Poison slot 5 in runner_pd so reading unwritten slot 5 corrupts logits immediately.
        poison = mx.full((1, 2, 64), 999.0, dtype=mx.float16)
        for li in range(3):
            runner_pd._attention_kv_pool.set_kv(
                li, mx.array([5], dtype=mx.int32), poison, poison
            )
        mx.eval(*runner_pd._attention_kv_pool.all_buffers())

        kv_r0_ref = SimpleNamespace(
            kv_allocated_len=4, kv_committed_len=4, mamba_last_track_seqlen=None
        )
        kv_r0_pd = SimpleNamespace(
            kv_allocated_len=4, kv_committed_len=4, mamba_last_track_seqlen=None
        )
        kv_r1_ref = SimpleNamespace(
            kv_allocated_len=3, kv_committed_len=3, mamba_last_track_seqlen=None
        )
        kv_r1_pd = SimpleNamespace(
            kv_allocated_len=3, kv_committed_len=3, mamba_last_track_seqlen=None
        )

        t0_ref = runner_ref.prefill(
            req_id="r0",
            new_token_ids=r0_prefill,
            full_token_ids=r0_prefill,
            prefix_slot_ids=[],
            new_slot_ids=r0_slots,
            req_pool_idx=0,
            req=SimpleNamespace(kv=kv_r0_ref),
        )
        t0_pd = runner_pd.prefill(
            req_id="r0",
            new_token_ids=r0_prefill,
            full_token_ids=r0_prefill,
            prefix_slot_ids=[],
            new_slot_ids=r0_slots,
            req_pool_idx=0,
            req=SimpleNamespace(kv=kv_r0_pd),
        )
        self.assertEqual(t0_pd, t0_ref)

        runner_ref.prefill(
            req_id="r1",
            new_token_ids=r1_prefill,
            full_token_ids=r1_prefill,
            prefix_slot_ids=[],
            new_slot_ids=r1_slots,
            req_pool_idx=1,
            req=SimpleNamespace(kv=kv_r1_ref),
        )
        runner_pd.prefill(
            req_id="r1",
            new_token_ids=r1_prefill,
            full_token_ids=r1_prefill,
            prefix_slot_ids=[],
            new_slot_ids=r1_slots,
            req_pool_idx=1,
            req=SimpleNamespace(kv=kv_r1_pd),
        )

        # Step 1: r0 owns slot 5, but batchmate r1 lacks slot ownership (3 < 4),
        # forcing a 1-step non-paged fallback for the batch.
        kv_r0_ref.kv_allocated_len += 1
        kv_r0_pd.kv_allocated_len += 1
        step1_ref = runner_ref.decode_batch(["r0", "r1"])
        step1_pd = runner_pd.decode_batch(["r0", "r1"])
        self.assertEqual(step1_pd, step1_ref)
        self.assertEqual(runner_pd._req_synced_offset["r0"], 4)
        for c in runner_pd._req_caches["r0"]:
            self.assertFalse(c.is_pool_backed_for_decode)

        # Remove batchmate r1; r0 now has owned_len covering step 2 & 3,
        # so it looks slot-eligible again, yet must NOT re-enter paged decode
        # because position 4 (slot 5) only exists in contiguous cache.
        runner_ref.remove_request("r1")
        runner_pd.remove_request("r1")

        out_ref, out_pd = [], []
        for _ in range(2):
            kv_r0_ref.kv_allocated_len += 1
            kv_r0_pd.kv_allocated_len += 1
            out_ref.append(runner_ref.decode_batch(["r0"])[0])
            out_pd.append(runner_pd.decode_batch(["r0"])[0])
        self.assertEqual(out_pd, out_ref)
        self.assertEqual(runner_pd._req_synced_offset["r0"], 4)

        # Release syncs [4..7] cleanly into the pool, overwriting poisoned slot 5.
        runner_ref.release_request_row("r0", kv_r0_ref.kv_allocated_len)
        runner_pd.release_request_row("r0", kv_r0_pd.kv_allocated_len)
        mx.eval(
            *runner_ref._attention_kv_pool.all_buffers(),
            *runner_pd._attention_kv_pool.all_buffers(),
        )
        all_r0_slots = mx.array(r0_slots + r0_dec_slots, dtype=mx.int32)
        for li in range(3):
            k_r, v_r = runner_ref._attention_kv_pool.get_kv(li, all_r0_slots)
            k_p, v_p = runner_pd._attention_kv_pool.get_kv(li, all_r0_slots)
            self.assertTrue(mx.array_equal(k_p, k_r).item())
            self.assertTrue(mx.array_equal(v_p, v_r).item())

    def test_tp_worker_async_extend_evals_pool_buffers(self):
        mx.random.seed(55)
        runner = _make_llama_runner(num_layers=4, use_paged_decode=True)
        worker = MlxTpModelWorker.__new__(MlxTpModelWorker)
        worker._mlx_runner = runner
        worker._mlx_active_rids = set()
        worker._req_retraction_count = {}
        worker._mlx_pool_initialized = True
        worker._inflight_chained_tokens = None
        worker._model_runner = SimpleNamespace(req_to_token_pool=None)

        req = SimpleNamespace(
            rid="w0",
            retraction_count=0,
            prefix_len=0,
            fill_ids=[1, 2, 3, 4],
            full_untruncated_fill_ids=[1, 2, 3, 4, 5, 6],
            extend_end=4,
            kv=SimpleNamespace(req_pool_idx=0, mamba_last_track_seqlen=None),
            get_fill_ids=lambda: [1, 2, 3, 4],
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reqs=[req],
            extend_lens=[4],
            decoding_reqs=[],
            sampling_info=None,
            return_logprob=False,
            input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
            out_cache_loc=torch.tensor([5, 6, 7, 8], dtype=torch.long),
        )

        async_eval_calls = []
        orig_async_eval = mx.async_eval

        def recording_async_eval(*args, **kwargs):
            async_eval_calls.append([id(a) for a in args if isinstance(a, mx.array)])
            return orig_async_eval(*args, **kwargs)

        with (
            get_context().override_server_args(mlx_enable_sampling=False),
            patch("mlx.core.async_eval", side_effect=recording_async_eval),
        ):
            launch = worker.async_forward_batch_generation_mlx(batch)

        eval_ids = {arr_id for call in async_eval_calls for arr_id in call}
        for buf in runner._attention_kv_pool.all_buffers():
            self.assertIn(id(buf), eval_ids)

        res = worker.finalize_mlx_result(launch, [req])
        self.assertEqual(len(res.next_token_ids), 1)
        for c in runner._req_caches["w0"]:
            self.assertIsNone(c.keys)
            self.assertIsNone(c.values)


def _resolve_qwen3_4bit_model_path() -> str | None:
    env_path = os.environ.get("SGLANG_MLX_TEST_MODEL_DIR")
    if env_path and os.path.isfile(os.path.join(env_path, "config.json")):
        return env_path
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

        return snapshot_download("mlx-community/Qwen3-0.6B-4bit", local_files_only=True)
    except (
        OSError,
        ImportError,
        ValueError,
        HFValidationError,
        LocalEntryNotFoundError,
    ):
        return None


@unittest.skipUnless(
    _has_metal_paged_decode(),
    "Requires Apple Silicon MLX and compiled sgl_kernel._metal",
)
class TestRealModelSingleCopyPoolLifecycle(CustomTestCase):
    """Real-model (Qwen3-0.6B-4bit) greedy equivalence and ~50% KV memory drop."""

    @classmethod
    def setUpClass(cls):
        model_path = _resolve_qwen3_4bit_model_path()
        if not model_path:
            raise unittest.SkipTest(
                "mlx-community/Qwen3-0.6B-4bit is not cached locally"
            )
        cls.model_path = model_path
        from transformers import AutoTokenizer

        cls.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        )
        cls.prompt_ids = list(
            cls.tokenizer.encode(
                "Explain why paged KV caching reduces memory fragmentation in one clear paragraph.",
                add_special_tokens=True,
            )
        )

    @staticmethod
    def _clear_mlx():
        gc.collect()
        mx.clear_cache()

    def _build_real_runner(
        self, *, use_paged_decode: bool, pool_size: int, max_seq_len: int
    ):
        r2t = ReqToTokenPool(
            size=4, row_width=pool_size, device="cpu", enable_memory_saver=False
        )
        with (
            envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(use_paged_decode),
            envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(False),
        ):
            runner = MlxModelRunner(
                model_path=self.model_path,
                trust_remote_code=True,
                disable_radix_cache=False,
                pool_size=pool_size,
            )
        runner._max_seq_len = max_seq_len
        runner.init_cache_pools(r2t)
        return runner, r2t

    def test_qwen3_chunked_paged_decode_radix_hit_fallback_and_memory_drop(self):
        pool_size = 1024
        max_seq_len = 1024
        self.assertGreaterEqual(len(self.prompt_ids), 8)
        split = len(self.prompt_ids) // 2
        chunk1 = self.prompt_ids[:split]
        chunk2 = self.prompt_ids[split:]
        prompt_len = len(self.prompt_ids)
        decode_steps = 6

        def run_lifecycle(runner, r2t, expect_pool_direct: bool):
            mx.eval(*runner._attention_kv_pool.all_buffers())
            self._clear_mlx()
            mem_before_reqs = mx.get_active_memory()

            s1 = list(range(1, split + 1))
            s2 = list(range(split + 1, prompt_len + 1))
            dec_slots = list(range(prompt_len + 1, prompt_len + decode_steps + 1))
            r2t.req_to_token[0, : prompt_len + decode_steps] = torch.tensor(
                s1 + s2 + dec_slots, dtype=torch.int32
            )
            kv0 = SimpleNamespace(
                kv_allocated_len=prompt_len,
                kv_committed_len=prompt_len,
                mamba_last_track_seqlen=None,
            )

            runner.prefill(
                req_id="req0",
                new_token_ids=chunk1,
                full_token_ids=chunk1,
                prefix_slot_ids=[],
                new_slot_ids=s1,
                req_pool_idx=0,
                req=SimpleNamespace(kv=kv0),
                needs_logits=False,
            )
            first_tok = runner.extend(
                req_id="req0",
                new_token_ids=chunk2,
                new_slot_ids=s2,
                needs_logits=True,
            )
            if expect_pool_direct:
                for c in runner._req_caches["req0"]:
                    self.assertIsNone(c.keys)
                    self.assertIsNone(c.values)
                    self.assertEqual(c._materialized_offset, 0)

            # Sync + Chained decode (first 4 tokens via paged decode)
            out0 = [first_tok]
            for _ in range(4):
                kv0.kv_allocated_len += 1
            p0 = runner.decode_batch_start(["req0"])
            p1 = runner.decode_batch_start_chained(p0)
            p2 = runner.decode_batch_start_chained(p1)
            p3 = runner.decode_batch_start_chained(p2)
            for pend in (p0, p1, p2, p3):
                out0.append(runner.decode_batch_finalize(pend)[0])

            if expect_pool_direct:
                for c in runner._req_caches["req0"]:
                    self.assertIsNone(c.keys)
                    self.assertIsNone(c.values)
                    self.assertEqual(c.offset, prompt_len + 4)

            self._clear_mlx()
            kv_delta = mx.get_active_memory() - mem_before_reqs

            # Mid-decode fallback (steps 5..6 without increasing owned_len)
            out0.append(runner.decode_batch(["req0"])[0])
            out0.append(runner.decode_batch(["req0"])[0])
            if expect_pool_direct:
                for c in runner._req_caches["req0"]:
                    self.assertIsNotNone(c.keys)
                    self.assertEqual(c._materialized_offset, prompt_len + 6)

            # Release owned prefix (prompt + first 4 decode tokens)
            runner.release_request_row("req0", kv0.kv_allocated_len)
            runner.remove_request("req0")

            # RadixCache prefix hit on req1 -> 2 new tokens -> 3 decode steps
            hit_slots = (s1 + s2 + dec_slots)[: prompt_len + 4]
            new_tokens = self.prompt_ids[-2:]
            new_slots = [100, 101]
            r1_dec_slots = [102, 103, 104]
            r2t.req_to_token[1, : len(hit_slots) + len(new_slots) + 3] = torch.tensor(
                hit_slots + new_slots + r1_dec_slots, dtype=torch.int32
            )
            kv1 = SimpleNamespace(
                kv_allocated_len=len(hit_slots) + len(new_slots),
                kv_committed_len=len(hit_slots) + len(new_slots),
                mamba_last_track_seqlen=None,
            )
            hit_prefix_tokens = self.prompt_ids + out0[:4]
            tok1 = runner.prefill(
                req_id="req1",
                new_token_ids=new_tokens,
                full_token_ids=hit_prefix_tokens + new_tokens,
                prefix_slot_ids=hit_slots,
                new_slot_ids=new_slots,
                req_pool_idx=1,
                req=SimpleNamespace(kv=kv1),
            )
            out1 = [tok1]
            for _ in range(3):
                kv1.kv_allocated_len += 1
            q0 = runner.decode_batch_start(["req1"])
            q1 = runner.decode_batch_start_chained(q0)
            q2 = runner.decode_batch_start_chained(q1)
            for pend in (q0, q1, q2):
                out1.append(runner.decode_batch_finalize(pend)[0])
            if expect_pool_direct:
                for c in runner._req_caches["req1"]:
                    self.assertIsNone(c.keys)
                    self.assertIsNone(c.values)
            runner.release_request_row("req1", kv1.kv_allocated_len)
            runner.remove_request("req1")
            return out0, out1, kv_delta

        # Phase 1: non-pool-direct baseline (release before building second runner)
        self._clear_mlx()
        runner_ref, r2t_ref = self._build_real_runner(
            use_paged_decode=False, pool_size=pool_size, max_seq_len=max_seq_len
        )
        pool_bytes = sum(b.nbytes for b in runner_ref._attention_kv_pool.all_buffers())
        out0_ref, out1_ref, delta_ref = run_lifecycle(
            runner_ref, r2t_ref, expect_pool_direct=False
        )
        runner_ref.clear()
        del runner_ref, r2t_ref
        self._clear_mlx()

        # Phase 2: pool-direct single-copy lifecycle
        runner_pd, r2t_pd = self._build_real_runner(
            use_paged_decode=True, pool_size=pool_size, max_seq_len=max_seq_len
        )
        self.assertTrue(runner_pd._can_use_paged_decode_pool_direct())
        out0_pd, out1_pd, delta_pd = run_lifecycle(
            runner_pd, r2t_pd, expect_pool_direct=True
        )
        runner_pd.clear()
        del runner_pd, r2t_pd
        self._clear_mlx()

        self.assertEqual(out0_pd, out0_ref)
        self.assertEqual(out1_pd, out1_ref)

        # Total active KV memory = pool_bytes (1x) + active request contiguous KV.
        # In non-pool-direct mode total active KV is ~2x pool_bytes; in pool-direct
        # mode request contiguous KV is 0, reducing total active KV by ~50%.
        total_kv_ref = pool_bytes + delta_ref
        total_kv_pd = pool_bytes + delta_pd
        reduction = 1.0 - (total_kv_pd / max(total_kv_ref, 1))
        self.assertGreater(
            reduction,
            0.40,
            f"Expected ~50% active KV drop, got {reduction * 100:.1f}% "
            f"(ref={total_kv_ref / 1024**2:.1f} MB, pd={total_kv_pd / 1024**2:.1f} MB)",
        )


if __name__ == "__main__":
    unittest.main()
