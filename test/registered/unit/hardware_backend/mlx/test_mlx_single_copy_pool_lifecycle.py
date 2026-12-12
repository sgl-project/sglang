"""Unit and integration tests for single-copy pool-direct MLX KV lifecycle (R3.5b)."""

from __future__ import annotations

import gc
import importlib.util
import os
import platform
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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


def _kv_req(alloc_len: int):
    kv = SimpleNamespace(
        kv_allocated_len=alloc_len,
        kv_committed_len=alloc_len,
        mamba_last_track_seqlen=None,
        mamba_ping_pong_track_buffer=None,
    )
    return SimpleNamespace(kv=kv, mamba_branching_seqlen=None)


def _set_slots(r2t, row: int, slots: list[int]) -> None:
    r2t.req_to_token[row, : len(slots)] = torch.tensor(slots, dtype=torch.int32)


def _chain_decode(runner, req_ids: list[str], kv_reqs: list, steps: int) -> list[int]:
    for req in kv_reqs:
        req.kv.kv_allocated_len += steps
    pends = [runner.decode_batch_start(req_ids)]
    for _ in range(steps - 1):
        pends.append(runner.decode_batch_start_chained(pends[-1]))
    return [runner.decode_batch_finalize(p)[0] for p in pends]


def _make_llama_runner(r2t=None, *, num_layers=4, use_paged=True, pool_size=128):
    model = llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=256,
            num_hidden_layers=num_layers,
            intermediate_size=512,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=64,
            head_dim=64,
            num_key_value_heads=2,
        )
    )
    patch_model_attention(model)
    layers, attrs = find_attention_layers(model)
    r = MlxModelRunner.__new__(MlxModelRunner)
    r.model, r._trunk, r.disable_radix_cache = (
        model,
        getattr(model, "model", None),
        False,
    )
    r._cache_layout = MlxModelCacheLayout.from_attention_discovery(
        layers, attrs, layer_window_sizes=get_layer_window_sizes(model)
    )
    r._max_seq_len, r._pool_size = 256, pool_size
    r._cache_pool = []
    for k in (
        "_req_caches",
        "_req_token_ids",
        "_req_sampling",
        "_req_pool_idx",
        "_req_synced_offset",
        "_req_kv_info",
        "_req_owned_len",
    ):
        setattr(r, k, {})
    r._attention_kv_pool, r._req_to_token_pool = None, None
    r._decode_step_ct = r._clear_steps = 0
    r._enable_sampling = r._sanitize_nan = False
    if use_paged and _has_metal_paged_decode():
        with (
            envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(True),
            envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(False),
        ):
            r._aot_kernels = r._build_aot_kernels()
    elif use_paged:
        noop = lambda *a, **kw: None
        r._aot_kernels = MlxAOTKernelSet(
            paged_decode_attn=MlxAOTPagedDecodeKernel(64, 4, 2, noop, noop)
        )
    else:
        r._aot_kernels = MlxAOTKernelSet()
    r.init_cache_pools(r2t)
    return r


def _make_hybrid_runner():
    class _AuxCache:
        def __init__(self):
            self.state = [mx.array([0.0], dtype=mx.float32)]

    class _HybridModel:
        def make_cache(self):
            return [_AuxCache(), None]

        def __call__(self, inputs, cache=None):
            b, s = inputs.shape
            cache[0].state = [cache[0].state[0] + float(s)]
            k = mx.ones((b, 2, s, 64), dtype=mx.float16)
            cache[1].update_and_fetch(k, -k)
            return mx.zeros((b, s, 16), dtype=mx.float16)

    noop = lambda *a, **kw: None
    r = MlxModelRunner.__new__(MlxModelRunner)
    r.model, r._trunk, r.disable_radix_cache = _HybridModel(), None, False
    r._cache_layout = MlxModelCacheLayout.from_attention_discovery(
        [SimpleNamespace(), SimpleNamespace(self_attn=object())], [None, "self_attn"]
    )
    r._max_seq_len, r._pool_size, r._cache_pool = 64, 64, []
    for k in (
        "_req_caches",
        "_req_token_ids",
        "_req_sampling",
        "_req_pool_idx",
        "_req_synced_offset",
        "_req_kv_info",
        "_req_owned_len",
    ):
        setattr(r, k, {})
    r._decode_step_ct = r._clear_steps = 0
    r._enable_sampling = r._sanitize_nan = False
    r._attention_kv_pool = MlxAttentionKVPool(65, 1, 2, 64, mx.float16)
    r._req_to_token_pool = None
    r._aot_kernels = MlxAOTKernelSet(
        paged_decode_attn=MlxAOTPagedDecodeKernel(64, 4, 2, noop, noop)
    )
    return r


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, "requires Apple Silicon + MLX")
class TestZeroBufferPoolBoundCache(CustomTestCase):
    """ContiguousAttentionKVCache zero-buffer bind, lazy hydration, and reset."""

    @staticmethod
    def _populated_pool():
        pool = MlxAttentionKVPool(16, 1, 2, 4, mx.float16)
        slots = [2, 5, 7, 9]
        kv = mx.stack([mx.full((2, 4), float(s), dtype=mx.float16) for s in slots])
        pool.set_kv(0, mx.array(slots, dtype=mx.int32), kv, -kv)
        mx.eval(*pool.all_buffers())
        return pool

    def test_bind_lazy_hydration_reset_and_unpooled_guards(self):
        pool = self._populated_pool()

        c = ContiguousAttentionKVCache(max_seq_len=8)
        c.bind_pooled_slots(pool, 0, [2, 5, 7], 2, 4, mx.float16)
        self.assertIsNone(c.keys)
        self.assertIsNone(c.values)
        self.assertEqual((c.offset, c._materialized_offset), (3, 0))
        self.assertFalse(hasattr(c, "bits"))
        self.assertTrue(c.is_pool_backed_for_decode)
        mx.async_eval(*c.state)
        mx.eval(*c.state)
        c.record_pooled_token(pool, 0, 9, 2, 4, mx.float16)

        k_all, v_all = c.get_kv()
        mx.eval(k_all, v_all)
        self.assertEqual([k_all[0, 0, t, 0].item() for t in range(4)], [2, 5, 7, 9])
        self.assertEqual([v_all[0, 1, t, 3].item() for t in range(4)], [-2, -5, -7, -9])
        k_win, _ = c.get_kv(window=2)
        mx.eval(k_win)
        self.assertEqual([k_win[0, 0, t, 0].item() for t in range(2)], [7, 9])

        cw = ContiguousAttentionKVCache(max_seq_len=8)
        cw.bind_pooled_slots(pool, 0, [2, 5, 7], 2, 4, mx.float16)
        cw.record_pooled_token(pool, 0, 9, 2, 4, mx.float16)
        k11 = mx.full((1, 2, 1, 4), 11.0, dtype=mx.float16)
        cw.write_token(k11, -k11)
        self.assertFalse(cw.is_pool_backed_for_decode)
        self.assertTrue(cw._has_unpooled_writes)
        kw, _ = cw.get_kv()
        mx.eval(kw)
        self.assertEqual([kw[0, 0, t, 0].item() for t in range(5)], [2, 5, 7, 9, 11])

        cu = ContiguousAttentionKVCache(max_seq_len=2)
        cu.bind_pooled_slots(pool, 0, [2, 5, 7], 2, 4, mx.float16)
        kc = mx.full((1, 2, 2, 4), 13.0, dtype=mx.float16)
        ku, _ = cu.update_and_fetch(kc, -kc)
        mx.eval(ku)
        self.assertEqual([ku[0, 0, t, 0].item() for t in range(5)], [2, 5, 7, 13, 13])
        self.assertEqual((cu.offset, cu.is_pool_backed_for_decode), (5, False))

        cr = ContiguousAttentionKVCache(2, 4, max_seq_len=4, dtype=mx.float16)
        o2, o6 = (
            mx.ones((1, 2, 2, 4), dtype=mx.float16),
            mx.ones((1, 2, 6, 4), dtype=mx.float16),
        )
        cr.update_and_fetch(o2, o2)
        cr.reset()
        self.assertIsNotNone(cr.keys)
        cr.update_and_fetch(o6, o6)
        self.assertGreater(cr.max_seq_len, 4)
        cr.reset()
        self.assertIsNone(cr.keys)
        self.assertEqual((cr.max_seq_len, cr._has_unpooled_writes), (4, False))

    def test_from_decode_and_wrapper_refuse_paged_decode_when_unpooled_or_unsynced(
        self,
    ):
        pool = self._populated_pool()
        r2t = ReqToTokenPool(2, 16, device="cpu", enable_memory_saver=False)
        _set_slots(r2t, 0, [2, 5, 7, 9, 10, 11])
        fake_fn = MagicMock(side_effect=AssertionError("paged decode must not run"))
        kset = MlxAOTKernelSet(
            paged_decode_attn=MlxAOTPagedDecodeKernel(64, 4, 2, fake_fn, fake_fn)
        )
        c0 = ContiguousAttentionKVCache(max_seq_len=16)
        c0.bind_pooled_slots(pool, 0, [2, 5, 7], 2, 4, mx.float16)
        c0.offset = 4
        self.assertIsNone(
            MlxAOTKernelContext.from_decode(
                aot_kernels=kset,
                kv_pool=pool,
                req_ids=["r0"],
                req_pool_idx={"r0": 0},
                req_to_token_pool=r2t,
                layer_caches=[[c0]],
                req_owned_lens={"r0": 5},
                req_synced_offset={"r0": 3},
            ).paged_decode
        )

        runner = _make_llama_runner(num_layers=1, use_paged=False)
        cu = ContiguousAttentionKVCache(max_seq_len=16)
        cu.update_and_fetch(
            mx.ones((1, 2, 2, 64), dtype=mx.float16),
            mx.ones((1, 2, 2, 64), dtype=mx.float16),
        )
        ctx = BatchedDecodeContext(1, [2], [[cu]], full_kv_pool_index_by_layer={0: 0})
        ctx.aot.paged_decode = SimpleNamespace(
            kernel=kset.paged_decode_attn,
            kv_pool=MlxAttentionKVPool(16, 1, 2, 64, mx.float16),
            page_table=mx.array([[1, 2, 3]], dtype=mx.int32),
            new_token_slots=mx.array([3], dtype=mx.int32),
            new_token_slots_list=[3],
        )
        set_context(ctx)
        try:
            mx.eval(
                runner.model.model.layers[0].self_attn(
                    mx.random.normal((1, 1, 256)).astype(mx.float16)
                )
            )
        finally:
            clear_context()
        fake_fn.assert_not_called()


@unittest.skipUnless(_IS_APPLE_SILICON and _HAS_MLX, "requires Apple Silicon + MLX")
class TestPoolDirectRunnerLifecycle(CustomTestCase):
    """Pool-direct prefill, chunked extend, lazy pool eval, and full lifecycle."""

    def _assert_zero_buffers(self, caches, expected_offset: int | None = None):
        for c in caches:
            self.assertIsNone(c.keys)
            self.assertIsNone(c.values)
            self.assertEqual(c._materialized_offset, 0)
            if expected_offset is not None:
                self.assertEqual(c.offset, expected_offset)

    def test_can_use_paged_decode_pool_direct_gating(self):
        r = _make_llama_runner(num_layers=2, use_paged=True)
        self.assertTrue(r._can_use_paged_decode_pool_direct())
        for attr, val in (("disable_radix_cache", True), ("_attention_kv_pool", None)):
            prev = getattr(r, attr)
            setattr(r, attr, val)
            self.assertFalse(r._can_use_paged_decode_pool_direct())
            setattr(r, attr, prev)
        r._attention_kv_pool.quant_bits = 8
        self.assertEqual(
            r._can_use_paged_decode_pool_direct(),
            r._aot_kernels.paged_decode_attn.supports_quantized,
        )
        r._attention_kv_pool.quant_group_size = 32
        self.assertFalse(r._can_use_paged_decode_pool_direct())
        r._attention_kv_pool.quant_group_size, r._attention_kv_pool.quant_bits = (
            64,
            None,
        )
        r._cache_layout = SimpleNamespace(
            has_sliding_window_layers=True, num_full_attention_layers=2
        )
        self.assertFalse(r._can_use_paged_decode_pool_direct())
        r._aot_kernels = MlxAOTKernelSet()
        self.assertFalse(r._can_use_paged_decode_pool_direct())

    def test_prefill_and_extend_zero_buffer_lazy_eval_and_fallbacks(self):
        mx.random.seed(17)
        r_ref = _make_llama_runner(num_layers=4, use_paged=False)
        mx.random.seed(17)
        r_pd = _make_llama_runner(num_layers=4, use_paged=True)
        c0, c1, c2 = [1, 5, 9, 13, 17], [21, 25, 29], [33, 37]
        s0, s1, s2 = [10, 11, 12, 13, 14], [15, 16, 17], [18, 19]

        r_ref.prefill("ref", c0, c0, [], s0, 0, needs_logits=False)
        orig_eval, eval_ids = mx.eval, set()
        pend = r_pd.prefill_start("pd", c0, c0, [], s0, 0, needs_logits=False)
        self._assert_zero_buffers(pend.cache, len(c0))
        state_ids = {id(a) for a in MlxModelRunner.cache_state_arrays([pend.cache])}
        for buf in r_pd._attention_kv_pool.all_buffers():
            self.assertIn(id(buf), state_ids)
        with patch(
            "mlx.core.eval",
            side_effect=lambda *a, **kw: (
                eval_ids.update(id(x) for x in a if isinstance(x, mx.array)),
                orig_eval(*a, **kw),
            )[-1],
        ):
            r_pd.eval_pending(pend)
        self.assertEqual(r_pd.prefill_finalize(pend), 0)
        for buf in r_pd._attention_kv_pool.all_buffers():
            self.assertIn(id(buf), eval_ids)

        r_ref.extend("ref", c1, s1, needs_logits=False)
        pe1 = r_pd.extend_start("pd", c1, s1, needs_logits=False)
        self._assert_zero_buffers(r_pd._req_caches["pd"], 8)
        r_pd.eval_pending(pe1)
        r_pd.extend_finalize(pe1)
        self.assertEqual(
            r_pd.extend("pd", c2, s2, needs_logits=True),
            r_ref.extend("ref", c2, s2, needs_logits=True),
        )
        self._assert_zero_buffers(r_pd._req_caches["pd"], 10)
        mx.eval(*r_ref._attention_kv_pool.all_buffers())
        slots_mx = mx.array(s0 + s1 + s2, dtype=mx.int32)
        for li in range(4):
            kr, vr = r_ref._attention_kv_pool.get_kv(li, slots_mx)
            kp, vp = r_pd._attention_kv_pool.get_kv(li, slots_mx)
            self.assertTrue(
                mx.array_equal(kp, kr).item() and mx.array_equal(vp, vr).item()
            )

        self.assertEqual(
            r_pd.prefill("pd_h", [41, 45], c0 + [41, 45], s0, [20, 21], 1),
            r_ref.prefill("rf_h", [41, 45], c0 + [41, 45], s0, [20, 21], 1),
        )
        self._assert_zero_buffers(r_pd._req_caches["pd_h"], 7)
        self.assertEqual(
            r_pd.prefill("pd_f", [], c0 + [41, 45], s0 + [20, 21], [], 2),
            r_ref.prefill("rf_f", [], c0 + [41, 45], s0 + [20, 21], [], 2),
        )
        self._assert_zero_buffers(r_pd._req_caches["pd_f"], 7)
        self.assertEqual(
            r_pd.prefill("pd_fb", c0, c0, [], [], 3),
            r_ref.prefill("rf_fb", c0, c0, [], [], 3),
        )
        self.assertIsNotNone(r_pd._req_caches["pd_fb"][0].keys)
        r_ref.prefill("rf_fb2", c0, c0, [], [30, 31, 32, 33, 34], 3)
        r_pd.prefill("pd_fb2", c0, c0, [], [30, 31, 32, 33, 34], 3)
        self.assertEqual(
            r_pd.extend("pd_fb2", c1, [], needs_logits=True),
            r_ref.extend("rf_fb2", c1, [], needs_logits=True),
        )
        self.assertIsNotNone(r_pd._req_caches["pd_fb2"][0].keys)

    def test_hybrid_auxiliary_state_preserved_across_prefill_track_len_and_extend(self):
        r, req = _make_hybrid_runner(), _kv_req(0)
        with patch(
            "sglang.srt.hardware_backend.mlx.model_runner.mamba_cache_chunk_size",
            return_value=4,
        ):
            r.prefill(
                "aux",
                [1, 2, 3, 4, 5, 6],
                [1, 2, 3, 4, 5, 6],
                [],
                [1, 2, 3, 4, 5, 6],
                0,
                req=req,
                needs_logits=False,
            )
            r.extend("aux", [7, 8], [7, 8], needs_logits=True)
            self.assertEqual(r._req_caches["aux"][0].state[0].item(), 8.0)
            self._assert_zero_buffers([r._req_caches["aux"][1]], 8)
            r.prefill(
                "aux2", [5, 6], [1, 2, 3, 4, 5, 6], [1, 2, 3, 4], [9, 10], 1, req=req
            )
            c2 = r._req_caches["aux2"][1]
            self._assert_zero_buffers([c2], 6)
            self.assertEqual(c2._pool_ref.pending_slots, [1, 2, 3, 4, 9, 10])

    @unittest.skipUnless(_has_metal_paged_decode(), "Requires Metal paged_decode_attn")
    def test_synthetic_chunked_prefill_chained_decode_radix_hit_and_fallback(self):
        r2t_r, r2t_p = (
            ReqToTokenPool(4, 64, device="cpu", enable_memory_saver=False),
            ReqToTokenPool(4, 64, device="cpu", enable_memory_saver=False),
        )
        mx.random.seed(42)
        r_ref = _make_llama_runner(r2t_r, num_layers=3, use_paged=False)
        mx.random.seed(42)
        r_pd = _make_llama_runner(r2t_p, num_layers=3, use_paged=True)
        for r2t in (r2t_r, r2t_p):
            _set_slots(r2t, 0, list(range(1, 12)))
            _set_slots(r2t, 1, list(range(1, 11)) + [20, 21, 22])
        kv_r, kv_p = _kv_req(7), _kv_req(7)
        for r, kv in ((r_ref, kv_r), (r_pd, kv_p)):
            r.prefill(
                "r0",
                [1, 2, 3, 4],
                [1, 2, 3, 4],
                [],
                [1, 2, 3, 4],
                0,
                req=kv,
                needs_logits=False,
            )
        t0_r, t0_p = (
            r_ref.extend("r0", [5, 6, 7], [5, 6, 7], needs_logits=True),
            r_pd.extend("r0", [5, 6, 7], [5, 6, 7], needs_logits=True),
        )
        out_r, out_p = (
            [t0_r] + _chain_decode(r_ref, ["r0"], [kv_r], 3),
            [t0_p] + _chain_decode(r_pd, ["r0"], [kv_p], 3),
        )
        self.assertEqual(out_p, out_r)
        self._assert_zero_buffers(r_pd._req_caches["r0"], 10)
        self.assertEqual(r_pd.decode_batch(["r0"])[0], r_ref.decode_batch(["r0"])[0])
        self.assertEqual(r_pd._req_caches["r0"][0]._materialized_offset, 11)

        for r, kv in ((r_ref, kv_r), (r_pd, kv_p)):
            r.release_request_row("r0", kv.kv.kv_allocated_len)
            r.remove_request("r0")
        kv_r1, kv_p1 = _kv_req(12), _kv_req(12)
        full_p = [1, 2, 3, 4, 5, 6, 7] + out_p[:3] + [14, 15]
        self.assertEqual(
            r_pd.prefill(
                "r1", [14, 15], full_p, list(range(1, 11)), [20, 21], 1, req=kv_p1
            ),
            r_ref.prefill(
                "r1", [14, 15], full_p, list(range(1, 11)), [20, 21], 1, req=kv_r1
            ),
        )
        kv_r1.kv.kv_allocated_len += 1
        kv_p1.kv.kv_allocated_len += 1
        self.assertEqual(r_pd.decode_batch(["r1"])[0], r_ref.decode_batch(["r1"])[0])
        self._assert_zero_buffers(r_pd._req_caches["r1"], 13)

    @unittest.skipUnless(_has_metal_paged_decode(), "Requires Metal paged_decode_attn")
    def test_reentering_paged_decode_after_single_step_fallback_does_not_lose_token(
        self,
    ):
        r2t_r, r2t_p = (
            ReqToTokenPool(4, 64, device="cpu", enable_memory_saver=False),
            ReqToTokenPool(4, 64, device="cpu", enable_memory_saver=False),
        )
        mx.random.seed(99)
        r_ref = _make_llama_runner(r2t_r, num_layers=3, use_paged=False)
        mx.random.seed(99)
        r_pd = _make_llama_runner(r2t_p, num_layers=3, use_paged=True)
        for r2t in (r2t_r, r2t_p):
            _set_slots(r2t, 0, [1, 2, 3, 4, 5, 6, 7])
            _set_slots(r2t, 1, [20, 21, 22, 23])
        poison = mx.full((1, 2, 64), 999.0, dtype=mx.float16)
        for li in range(3):
            r_pd._attention_kv_pool.set_kv(
                li, mx.array([5], dtype=mx.int32), poison, poison
            )
        mx.eval(*r_pd._attention_kv_pool.all_buffers())

        kv_r, kv_p = _kv_req(4), _kv_req(4)
        for r, kv in ((r_ref, kv_r), (r_pd, kv_p)):
            r.prefill("r0", [1, 2, 3, 4], [1, 2, 3, 4], [], [1, 2, 3, 4], 0, req=kv)
            r.prefill("r1", [8, 9, 10], [8, 9, 10], [], [20, 21, 22], 1, req=_kv_req(3))
        kv_r.kv.kv_allocated_len += 1
        kv_p.kv.kv_allocated_len += 1
        self.assertEqual(
            r_pd.decode_batch(["r0", "r1"]), r_ref.decode_batch(["r0", "r1"])
        )
        self.assertFalse(r_pd._req_caches["r0"][0].is_pool_backed_for_decode)
        r_ref.remove_request("r1")
        r_pd.remove_request("r1")
        for _ in range(2):
            kv_r.kv.kv_allocated_len += 1
            kv_p.kv.kv_allocated_len += 1
            self.assertEqual(r_pd.decode_batch(["r0"]), r_ref.decode_batch(["r0"]))
        self.assertEqual(r_pd._req_synced_offset["r0"], 4)

        r_ref.release_request_row("r0", kv_r.kv.kv_allocated_len)
        r_pd.release_request_row("r0", kv_p.kv.kv_allocated_len)
        mx.eval(
            *r_ref._attention_kv_pool.all_buffers(),
            *r_pd._attention_kv_pool.all_buffers(),
        )
        slots_mx = mx.array([1, 2, 3, 4, 5, 6, 7], dtype=mx.int32)
        for li in range(3):
            kr, vr = r_ref._attention_kv_pool.get_kv(li, slots_mx)
            kp, vp = r_pd._attention_kv_pool.get_kv(li, slots_mx)
            self.assertTrue(
                mx.array_equal(kp, kr).item() and mx.array_equal(vp, vr).item()
            )

    def test_tp_worker_async_extend_evals_pool_buffers(self):
        mx.random.seed(55)
        r = _make_llama_runner(num_layers=4, use_paged=True)
        w = MlxTpModelWorker.__new__(MlxTpModelWorker)
        (
            w._mlx_runner,
            w._mlx_active_rids,
            w._req_retraction_count,
            w._mlx_pool_initialized,
        ) = r, set(), {}, True
        w._inflight_chained_tokens, w._model_runner = (
            None,
            SimpleNamespace(req_to_token_pool=None),
        )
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
        orig_async_eval, eval_ids = mx.async_eval, set()
        with (
            get_context().override_server_args(mlx_enable_sampling=False),
            patch(
                "mlx.core.async_eval",
                side_effect=lambda *a, **kw: (
                    eval_ids.update(id(x) for x in a if isinstance(x, mx.array)),
                    orig_async_eval(*a, **kw),
                )[-1],
            ),
        ):
            launch = w.async_forward_batch_generation_mlx(batch)
        for buf in r._attention_kv_pool.all_buffers():
            self.assertIn(id(buf), eval_ids)
        self.assertEqual(len(w.finalize_mlx_result(launch, [req]).next_token_ids), 1)
        self._assert_zero_buffers(r._req_caches["w0"])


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


@unittest.skipUnless(_has_metal_paged_decode(), "Requires Apple Silicon MLX + _metal")
class TestRealModelSingleCopyPoolLifecycle(CustomTestCase):
    """Real-model (Qwen3-0.6B-4bit) greedy equivalence and ~50% KV memory drop."""

    def test_qwen3_chunked_paged_decode_radix_hit_fallback_and_memory_drop(self):
        model_path = _resolve_qwen3_4bit_model_path()
        if not model_path:
            self.skipTest("mlx-community/Qwen3-0.6B-4bit is not cached locally")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, local_files_only=True
        )
        prompt_ids = list(
            tok.encode(
                "Explain why paged KV caching reduces memory fragmentation in one clear paragraph.",
                add_special_tokens=True,
            )
        )
        plen, split, pool_size = len(prompt_ids), len(prompt_ids) // 2, 1024

        def run_mode(use_paged: bool):
            gc.collect()
            mx.clear_cache()
            r2t = ReqToTokenPool(4, pool_size, device="cpu", enable_memory_saver=False)
            with (
                envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.override(use_paged),
                envs.SGLANG_MLX_USE_CUSTOM_ROPE.override(False),
            ):
                runner = MlxModelRunner(
                    model_path=model_path,
                    trust_remote_code=True,
                    disable_radix_cache=False,
                    pool_size=pool_size,
                )
            try:
                runner._max_seq_len = pool_size
                runner.init_cache_pools(r2t)
                mx.eval(*runner._attention_kv_pool.all_buffers())
                gc.collect()
                mx.clear_cache()
                mem0, pbytes = (
                    mx.get_active_memory(),
                    sum(b.nbytes for b in runner._attention_kv_pool.all_buffers()),
                )
                s1, s2 = list(range(1, split + 1)), list(range(split + 1, plen + 1))
                _set_slots(r2t, 0, s1 + s2 + list(range(plen + 1, plen + 7)))
                kv0 = _kv_req(plen)
                runner.prefill(
                    "req0",
                    prompt_ids[:split],
                    prompt_ids[:split],
                    [],
                    s1,
                    0,
                    req=kv0,
                    needs_logits=False,
                )
                out0 = [
                    runner.extend("req0", prompt_ids[split:], s2, needs_logits=True)
                ] + _chain_decode(runner, ["req0"], [kv0], 4)
                if use_paged:
                    self.assertIsNone(runner._req_caches["req0"][0].keys)
                gc.collect()
                mx.clear_cache()
                kv_delta = mx.get_active_memory() - mem0
                out0.extend(
                    [runner.decode_batch(["req0"])[0], runner.decode_batch(["req0"])[0]]
                )
                if use_paged:
                    self.assertIsNotNone(runner._req_caches["req0"][0].keys)
                runner.release_request_row("req0", kv0.kv.kv_allocated_len)
                runner.remove_request("req0")

                hit_slots, new_toks = list(range(1, plen + 5)), prompt_ids[-2:]
                _set_slots(r2t, 1, hit_slots + [100, 101, 102, 103, 104])
                kv1 = _kv_req(len(hit_slots) + 2)
                out1 = [
                    runner.prefill(
                        "req1",
                        new_toks,
                        prompt_ids + out0[:4] + new_toks,
                        hit_slots,
                        [100, 101],
                        1,
                        req=kv1,
                    )
                ] + _chain_decode(runner, ["req1"], [kv1], 3)
                if use_paged:
                    self.assertIsNone(runner._req_caches["req1"][0].keys)
                return out0, out1, pbytes, kv_delta
            finally:
                runner.clear()
                del runner, r2t
                gc.collect()
                mx.clear_cache()

        o0_r, o1_r, pbytes, d_ref = run_mode(False)
        o0_p, o1_p, _, d_pd = run_mode(True)
        self.assertEqual((o0_p, o1_p), (o0_r, o1_r))
        reduction = 1.0 - ((pbytes + d_pd) / max(pbytes + d_ref, 1))
        self.assertGreater(
            reduction, 0.40, f"Expected ~50% KV drop, got {reduction * 100:.1f}%"
        )


if __name__ == "__main__":
    unittest.main()
