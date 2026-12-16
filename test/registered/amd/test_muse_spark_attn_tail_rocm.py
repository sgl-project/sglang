"""ROCm Muse Spark SP last-layer attention tail (SGLANG_ROCM_MUSE_LAST_LAYER_ATTN_TAIL) on gfx1250:
``AiterAttnBackend.forward_extend_trailing_rows`` -- every token's K/V stored, attention on each request's
trailing query tile only -- against the full extend through the same Triton kernel (``_forward_extend_unified``):
the kept rows bitwise, the KV cache identical afterwards; ragged requests, a cached prefix, a full layer and the
2047-key sliding layer; and the gates of ``can_attend_trailing_rows``.

One gfx1250 GPU: python3 -m pytest -q test/registered/amd/test_muse_spark_attn_tail_rocm.py
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd")

HK, GQA, D = 2, 8, 64
HQ = HK * GQA
PAGE = 16
# extend rows per request (one shorter than a tile, one tile, one row past two tiles, 300) and cached prefixes
LENS = (300, 128, 5, 257)
PREFIXES = (40, 0, 0, 16)


def _gfx1250() -> bool:
    try:
        from sglang.srt.utils import is_gfx1250_supported

        return bool(
            torch.cuda.is_available() and torch.version.hip and is_gfx1250_supported()
        )
    except Exception:
        return False


class _Layer(SimpleNamespace):
    pass


def _layer(sliding_window_size=-1):
    return _Layer(
        layer_id=0,
        tp_q_head_num=HQ,
        tp_k_head_num=HK,
        tp_v_head_num=HK,
        qk_head_dim=D,
        v_head_dim=D,
        head_dim=D,
        k_scale=None,
        v_scale=None,
        sliding_window_size=sliding_window_size,
        scaling=D**-0.5,
        logit_cap=0.0,
        is_cross_attention=False,
    )


@unittest.skipUnless(
    _gfx1250(), "requires a gfx1250 ROCm GPU (the Triton Muse extend kernel)"
)
class TestMuseSparkAttnTailRocm(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.attention import aiter_backend as ab

        cls.ab = ab
        cls.dev = torch.device("cuda")
        if ab.muse_extend_attention_gfx1250 is None:
            raise unittest.SkipTest("muse_extend_gfx1250 kernel not importable")
        # Page-aligned slot ranges per request; every request's tokens are contiguous slots.
        cls.seq_lens = [n + p for n, p in zip(LENS, PREFIXES)]
        bases, base = [], 0
        for s in cls.seq_lens:
            bases.append(base)
            base += -(-s // PAGE) * PAGE
        cls.num_slots = base + PAGE
        cls.bases = bases
        cls.tokens = sum(LENS)
        gen = torch.Generator(device="cuda").manual_seed(7)
        width = HQ * D + 2 * HK * D
        # q | k | v as one row-strided projection output, like the model's split

        def randn(*shape):
            t = torch.randn(*shape, device=cls.dev, generator=gen)
            return t.to(torch.bfloat16)

        cls.qkv = randn(cls.tokens, width)
        cls.prefix_k = randn(cls.num_slots, HK, D)
        cls.prefix_v = randn(cls.num_slots, HK, D)

    def _backend(self, fly=False):
        ab = self.ab
        b = object.__new__(ab.AiterAttnBackend)
        b.use_mla = False
        b.kv_cache_is_vectorized_5d = False
        b.use_triton_unified_attention = True
        b.use_sliding_window_kv_pool = True
        b.kv_cache_dtype = ab.fp8_dtype
        b.input_dtype = torch.bfloat16
        b.page_size = PAGE
        b.logits_soft_cap = 0.0
        b.dcp_world_size = 1
        b.muse_extend_fp8_q = True
        b.muse_extend_gluon = False
        b.muse_extend_swa_gluon = False
        b.muse_extend_fly = False
        b.muse_extend_gfx1250 = True
        b.muse_extend_fly_gfx1250 = fly
        b.muse_reuse_extend_metadata = False
        b._muse_extend_fp8_logged = True
        b.k_scale = torch.full((1,), 0.05, dtype=torch.float32, device=self.dev)
        b.v_scale = torch.full((1,), 0.05, dtype=torch.float32, device=self.dev)
        k_cache = torch.zeros(
            self.num_slots, HK, D, dtype=ab.fp8_dtype, device=self.dev
        )
        v_cache = torch.zeros_like(k_cache)
        # cached prefixes already in the FP8 cache
        for s, p in zip(self.bases, PREFIXES):
            if p:
                pk = self.prefix_k[s : s + p].float() / b.k_scale
                pv = self.prefix_v[s : s + p].float() / b.v_scale
                k_cache[s : s + p] = pk.to(ab.fp8_dtype)
                v_cache[s : s + p] = pv.to(ab.fp8_dtype)
        # ``kv_layers`` is a read-only property over ``token_to_kv_pool.layer_router``: fake the pool.
        layer = SimpleNamespace(kv=lambda: (k_cache, v_cache))
        b.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(read=lambda layer_id, part=None: layer)
        )
        b.swa_kv_pool = SimpleNamespace(
            full_to_swa_index_mapping=torch.arange(
                self.num_slots, dtype=torch.int64, device=self.dev
            )
        )
        max_ctx = max(self.seq_lens)
        req_to_token = torch.zeros(
            len(LENS), max_ctx, dtype=torch.int32, device=self.dev
        )
        for r, (s, total) in enumerate(zip(self.bases, self.seq_lens)):
            req_to_token[r, :total] = torch.arange(
                s, s + total, dtype=torch.int32, device=self.dev
            )
        b.req_to_token = req_to_token
        b.forward_metadata = SimpleNamespace(
            max_q_len=max(LENS),
            qo_indptr=None,
            kv_indices=None,
            swa_page_table=None,
            batch_max_kv_len=max_ctx,
        )
        return b, k_cache, v_cache

    def _batch(self):
        locs = torch.cat(
            [
                torch.arange(s + p, s + p + n, dtype=torch.int64, device=self.dev)
                for s, n, p in zip(self.bases, LENS, PREFIXES)
            ]
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        return SimpleNamespace(
            batch_size=len(LENS),
            forward_mode=ForwardMode.EXTEND,
            spec_info=None,
            attn_attend_prefix_cache=False,
            attn_cp_metadata=None,
            seq_lens=torch.tensor(self.seq_lens, dtype=torch.int64, device=self.dev),
            seq_lens_cpu=torch.tensor(self.seq_lens, dtype=torch.int64),
            req_pool_indices=torch.arange(
                len(LENS), dtype=torch.int64, device=self.dev
            ),
            extend_seq_lens=torch.tensor(LENS, dtype=torch.int64, device=self.dev),
            extend_seq_lens_cpu=list(LENS),
            extend_prefix_lens_cpu=list(PREFIXES),
            out_cache_loc=locs,
            _attn_output=None,
        )

    def _qkv(self):
        q = self.qkv[:, : HQ * D]
        k = self.qkv[:, HQ * D : HQ * D + HK * D]
        v = self.qkv[:, HQ * D + HK * D :]
        return q, k, v

    def _full(self, layer):
        """The full extend as forward_extend runs it on this path: store every K/V, the unified Muse kernel."""
        b, k_cache, v_cache = self._backend()
        fb = self._batch()
        q, k, v = self._qkv()
        b._store_extend_kv_swa(layer, k, v, fb.out_cache_loc, b.k_scale, b.v_scale)
        window = (-1, -1)
        if layer.sliding_window_size > -1:
            window = (layer.sliding_window_size, -1)
        out = b._forward_extend_unified(
            q, layer, fb, fb.batch_size + 1, window, None, b.k_scale, b.v_scale
        )
        return out, k_cache, v_cache

    def _tail(self, layer):
        from sglang.srt.rocm_muse_spark.sequence_parallel import sp_attn_tail

        b, k_cache, v_cache = self._backend()
        fb = self._batch()
        q, k, v = self._qkv()
        rows, cu = sp_attn_tail(fb)
        out = b.forward_extend_trailing_rows(q, k, v, layer, fb, rows, cu)
        return out, rows, k_cache, v_cache

    @torch.no_grad()
    def _check_layer(self, layer):
        full, k_full, v_full = self._full(layer)
        kept, rows, k_tail, v_tail = self._tail(layer)
        self.assertEqual(
            rows.tolist(), [*range(256, 300), *range(300, 428), *range(428, 433), 689]
        )
        self.assertEqual(kept.shape, (len(rows), HQ * D))
        self.assertTrue(torch.isfinite(full).all())
        self.assertTrue(torch.isfinite(kept).all())
        k_full, v_full = k_full.view(torch.uint8), v_full.view(torch.uint8)
        k_tail, v_tail = k_tail.view(torch.uint8), v_tail.view(torch.uint8)
        self.assertTrue(torch.equal(k_full, k_tail), "K cache differs")
        self.assertTrue(torch.equal(v_full, v_tail), "V cache differs")
        # the extend's K/V landed in the cache (not still zero)
        written = k_full[self._batch().out_cache_loc]
        self.assertGreater(written.count_nonzero().item(), 0)
        ref = full.index_select(0, rows)
        diff = (ref.float() - kept.float()).abs().max().item()
        self.assertTrue(
            torch.equal(ref, kept),
            f"kept rows differ from the full extend, max |diff| {diff}",
        )

    def test_full_layer_bitwise(self):
        self._check_layer(_layer(-1))

    def test_sliding_layer_bitwise(self):
        self._check_layer(_layer(2047))

    def test_gates(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        b, _, _ = self._backend()
        fb = self._batch()
        layer = _layer(-1)
        self.assertTrue(b.serves_trailing_rows(layer))
        self.assertTrue(b.can_attend_trailing_rows(layer, fb, self.tokens))
        # the FlyDSL kernel serves a prefix-free extend: refused unless over_fly
        b_fly, _, _ = self._backend(fly=True)
        # this batch has cached prefixes: not the FlyDSL kernel's
        self.assertFalse(b_fly.fly_serves_extend(layer, fb, self.tokens))
        fb0 = self._batch()
        fb0.extend_prefix_lens_cpu = [0] * len(LENS)
        self.assertTrue(b_fly.fly_serves_extend(layer, fb0, self.tokens))
        self.assertFalse(b_fly.can_attend_trailing_rows(layer, fb0, self.tokens))
        self.assertTrue(
            b_fly.can_attend_trailing_rows(layer, fb0, self.tokens, over_fly=True)
        )
        self.assertTrue(b.can_attend_trailing_rows(layer, fb0, self.tokens))
        # refusals
        self.assertFalse(b.can_attend_trailing_rows(layer, fb, 255))
        fb_d = self._batch()
        fb_d.forward_mode = ForwardMode.DECODE
        self.assertFalse(b.can_attend_trailing_rows(layer, fb_d, self.tokens))
        fb_p = self._batch()
        fb_p.attn_attend_prefix_cache = True
        self.assertFalse(b.can_attend_trailing_rows(layer, fb_p, self.tokens))
        fb_s = self._batch()
        fb_s.spec_info = object()
        self.assertFalse(b.can_attend_trailing_rows(layer, fb_s, self.tokens))
        self.assertFalse(b.serves_trailing_rows(_layer(1023)))
        capped = _layer(-1)
        capped.logit_cap = 30.0
        self.assertFalse(b.serves_trailing_rows(capped))
        scaled = _layer(-1)
        scaled.k_scale = torch.ones(1, device=self.dev)
        self.assertFalse(b.serves_trailing_rows(scaled))
        b.muse_extend_gfx1250 = False
        self.assertFalse(b.serves_trailing_rows(layer))

        class Sub(self.ab.AiterAttnBackend):
            def forward_extend(self, *a, **k):  # another kernel runs the full extend
                return None

        sub = object.__new__(Sub)
        sub.__dict__.update(self._backend()[0].__dict__)
        self.assertFalse(sub.serves_trailing_rows(layer))


if __name__ == "__main__":
    unittest.main()
