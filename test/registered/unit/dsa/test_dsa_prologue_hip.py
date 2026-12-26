"""The gfx950 fused DSA prologue must leave the stock path's inputs unchanged: the merged
front GEMM re-points the four projections at row views of one buffer (same values), its
split hands each consumer the columns its own GEMM would have produced, every hand-over
is consumed or cleared within one layer forward, and only gfx950 runs any part."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.dsa import dsa_prologue_hip as prologue
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HIDDEN = 64
# Kimi-K3.1 at TP8 is (1536 + 576, 128, 32, 12 * 128) over K = 7168
Q_LORA, KV_A, KEY, HEADS, GATE = 24, 9, 8, 4, 12


def _linear(rows, gen, dtype=torch.bfloat16):
    weight = torch.nn.Parameter(
        torch.randn(rows, HIDDEN, generator=gen).to(dtype), requires_grad=False
    )
    return SimpleNamespace(
        weight=weight, bias=None, quant_method=UnquantizedLinearMethod()
    )


def _attn(seed=0, gate_dtype=torch.bfloat16, merged_k_gate=True):
    g = torch.Generator().manual_seed(seed)
    wk, wp = _linear(KEY, g), _linear(HEADS, g)
    nope = SimpleNamespace(k_gate_weight=None, front_key_gate=None)
    if merged_k_gate:
        merged = torch.cat([wk.weight.data, wp.weight.data])
        wk.weight.data, wp.weight.data = merged[:KEY], merged[KEY:]
        nope.k_gate_weight = merged
    indexer = SimpleNamespace(
        wk=wk, weights_proj=wp, head_dim=KEY, n_heads=HEADS, rocm_nope_prologue=nope
    )
    return SimpleNamespace(
        fused_qkv_a_proj_with_mqa=_linear(Q_LORA + KV_A, g),
        g_proj=_linear(GATE, g, gate_dtype),
        indexer=indexer,
        use_output_gate=True,
        dsa_front=None,
        front_output_gate=None,
    )


class TestParts(CustomTestCase):
    """Every part is on by structure on gfx950 and off elsewhere; each part still
    declines at its own call site outside the layouts it mirrors."""

    def _parts(self, gfx95):
        prologue.enabled_parts.cache_clear()
        self.addCleanup(prologue.enabled_parts.cache_clear)
        with mock.patch.object(prologue, "_is_gfx95", gfx95):
            return prologue.enabled_parts()

    def test_all_parts_on_gfx950(self):
        self.assertEqual(self._parts(True), frozenset(prologue.PARTS))

    def test_none_off_gfx950(self):
        self.assertEqual(self._parts(False), frozenset())


_NO_LORA = SimpleNamespace(enable_lora=False, lora_paths=None)


class TestMergedFront(CustomTestCase):
    def setUp(self):
        for patch in (
            mock.patch.object(
                prologue, "part_enabled", side_effect=lambda part: part == "gemm"
            ),
            mock.patch("sglang.srt.runtime_context.get_lora", return_value=_NO_LORA),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _merge(self, attn):
        front = prologue.merge_front_weights(attn)
        attn.dsa_front = front
        return front

    def test_weights_become_views_with_same_values(self):
        attn = _attn()
        mods = [
            attn.fused_qkv_a_proj_with_mqa,
            attn.indexer.wk,
            attn.indexer.weights_proj,
            attn.g_proj,
        ]
        before = [m.weight.data.clone() for m in mods]
        front = self._merge(attn)
        self.assertIsNotNone(front)
        self.assertEqual(front.split, (Q_LORA + KV_A, KEY, HEADS, GATE))
        self.assertEqual(
            front.weight.shape, (Q_LORA + KV_A + KEY + HEADS + GATE, HIDDEN)
        )
        for m, w in zip(mods, before):
            self.assertTrue(torch.equal(m.weight.data, w))
            self.assertEqual(
                m.weight.data.untyped_storage().data_ptr(),
                front.weight.untyped_storage().data_ptr(),
            )
        # the stock [wk | weights_proj] GEMM keeps reading the same rows
        k_gate = attn.indexer.rocm_nope_prologue.k_gate_weight
        self.assertTrue(torch.equal(k_gate, torch.cat(before[1:3])))
        self.assertTrue(k_gate.is_contiguous())

    def test_reload_reuses_storage(self):
        attn = _attn()
        first = self._merge(attn).weight
        ptr = first.data_ptr()
        attn.fused_qkv_a_proj_with_mqa.weight.data = torch.ones(
            Q_LORA + KV_A, HIDDEN, dtype=torch.bfloat16
        )
        second = self._merge(attn).weight
        self.assertEqual(second.data_ptr(), ptr)
        self.assertTrue(torch.all(second[: Q_LORA + KV_A] == 1))

    def test_declines(self):
        self.assertIsNone(self._merge(_attn(gate_dtype=torch.float16)))
        attn = _attn()
        attn.use_output_gate = False
        self.assertIsNone(self._merge(attn))
        attn = _attn()
        attn.indexer.rocm_nope_prologue = None
        self.assertIsNone(self._merge(attn))
        attn = _attn()
        attn.indexer.wk.quant_method = object()
        self.assertIsNone(self._merge(attn))
        # the merged GEMM has no bias term
        attn = _attn()
        attn.g_proj.bias = torch.zeros(GATE, dtype=torch.bfloat16)
        self.assertIsNone(self._merge(attn))

    def test_lora_declines(self):
        # adapters wrap the four projections after this runs; the merged GEMM would
        # bypass them (an adapter on g_proj lost, one on qkv_a without a quant_method)
        for lora in (
            SimpleNamespace(enable_lora=True, lora_paths=None),
            SimpleNamespace(enable_lora=None, lora_paths=["adapter"]),
        ):
            with (
                self.subTest(lora=lora),
                mock.patch("sglang.srt.runtime_context.get_lora", return_value=lora),
            ):
                attn = _attn()
                before = attn.g_proj.weight.data_ptr()
                self.assertIsNone(self._merge(attn))
                self.assertEqual(attn.g_proj.weight.data_ptr(), before)

    def test_split_matches_separate_gemms(self):
        attn = _attn(seed=3, merged_k_gate=False)
        ref_w = [
            attn.fused_qkv_a_proj_with_mqa.weight.data.float(),
            attn.indexer.wk.weight.data.float(),
            attn.indexer.weights_proj.weight.data.float(),
            attn.g_proj.weight.data.float(),
        ]
        self._merge(attn)
        x = torch.randn(5, HIDDEN).to(torch.bfloat16)
        qkv = prologue.run_front(attn, x)
        key, gate = attn.indexer.rocm_nope_prologue.front_key_gate
        out_gate = attn.front_output_gate
        for got, w in zip((qkv, key, gate, out_gate), ref_w):
            torch.testing.assert_close(
                got.float(), x.float() @ w.t(), rtol=2e-2, atol=2e-2
            )
        self.assertEqual(key.stride(-1), 1)
        self.assertEqual(gate.stride(-1), 1)
        prologue.clear_front(attn)
        self.assertIsNone(attn.front_output_gate)
        self.assertIsNone(attn.indexer.rocm_nope_prologue.front_key_gate)

    def test_front_applies_only_to_decode_and_verify(self):
        attn = _attn()
        self._merge(attn)
        x = torch.zeros(3, HIDDEN, dtype=torch.bfloat16)

        def batch(decode=False, verify=False):
            mode = SimpleNamespace(
                is_decode_or_idle=lambda: decode, is_target_verify=lambda: verify
            )
            return SimpleNamespace(forward_mode=mode)

        graph = "sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph"
        with (
            mock.patch("sglang.srt.layers.cp.utils.is_cp_active", return_value=False),
            mock.patch(
                f"{graph}._is_in_piecewise_or_breakable_cuda_graph", return_value=True
            ),
        ):
            # the indexer skips RocmNoPEPrologue there: no front either
            self.assertFalse(prologue.front_applies(attn, x, batch(decode=True)))
        with (
            mock.patch("sglang.srt.layers.cp.utils.is_cp_active", return_value=False),
            mock.patch(
                f"{graph}._is_in_piecewise_or_breakable_cuda_graph", return_value=False
            ),
        ):
            self.assertTrue(prologue.front_applies(attn, x, batch(decode=True)))
            self.assertTrue(prologue.front_applies(attn, x, batch(verify=True)))
            self.assertFalse(prologue.front_applies(attn, x, batch()))
            self.assertFalse(
                prologue.front_applies(attn, (x, x, x), batch(decode=True))
            )
            attn._mono_pre = {}
            self.assertFalse(prologue.front_applies(attn, x, batch(decode=True)))


class TestKvStoreDeclines(CustomTestCase):
    def test_declines_unsupported_shapes(self):
        pool = SimpleNamespace(
            write_loc_is_dcp_resolved=False, dcp_replicated=False, kv_scale_ue8m0=True
        )
        buf = torch.zeros(16, 1, 656, dtype=torch.uint8)
        loc = torch.arange(4)
        nope = torch.zeros(4, 1, 512, dtype=torch.bfloat16)
        rope = torch.zeros(4, 1, 64, dtype=torch.bfloat16)
        self.assertFalse(prologue.fp8_ds_mla_store(pool, buf, loc, nope.float(), rope))
        self.assertFalse(
            prologue.fp8_ds_mla_store(pool, buf, loc, nope, rope[..., :32])
        )
        # one write slot per row, or the stock write
        self.assertFalse(prologue.fp8_ds_mla_store(pool, buf, loc[:3], nope, rope))

    def test_declines_unequal_rope_rows_and_odd_tile_counts(self):
        pool = SimpleNamespace(_write_loc_dcp_span=1, kv_scale_ue8m0=True)
        loc = torch.arange(8)
        nope = torch.zeros(8, 512, dtype=torch.bfloat16)
        buf = torch.zeros(16, 656, dtype=torch.uint8)
        # the stock quantizer raises on unequal token counts, so the plan leaves it
        for rows in (7, 9):
            with self.subTest(rope_rows=rows):
                rope = torch.zeros(rows, 64, dtype=torch.bfloat16)
                self.assertIsNone(
                    prologue.fp8_ds_mla_store_plan(pool, buf, loc, nope, rope)
                )
        # tl.arange(0, TILES) needs a power of two: 3 and 5 tiles take the stock write
        for width in (384, 640):
            with self.subTest(nope_width=width):
                n = torch.zeros(8, width, dtype=torch.bfloat16)
                r = torch.zeros(8, 64, dtype=torch.bfloat16)
                b = torch.zeros(16, width + 4 * (width // 128) + 128, dtype=torch.uint8)
                self.assertIsNone(prologue.fp8_ds_mla_store_plan(pool, b, loc, n, r))


class TestKOnlyKeyReuse(CustomTestCase):
    """Short unsharded decode (eager, or the DSA_DENSE capture variant) takes the
    indexer's K-only path; it reuses the merged front's raw key instead of a second
    wk projection, then normalizes, rotates and stores it as before."""

    def _key(self, front):
        from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

        wk_key = torch.full((3, KEY), 2.0)
        indexer = SimpleNamespace(
            rocm_nope_prologue=SimpleNamespace(front_key_gate=front),
            use_dsa_indexer_fusion=False,
            wk=mock.Mock(return_value=(wk_key, None)),
            k_norm=lambda key: key + 1,
            skip_rope=True,
            _maybe_rotate=lambda key: key,
        )
        key = Indexer._get_k_bf16(indexer, torch.zeros(3, HIDDEN), None)
        return key, indexer

    def test_merged_key_skips_wk(self):
        front_key = torch.full((3, KEY), 5.0)
        key, indexer = self._key((front_key, torch.zeros(3, HEADS)))
        indexer.wk.assert_not_called()
        self.assertTrue(torch.equal(key, front_key + 1))  # k_norm as before
        self.assertIsNone(indexer.rocm_nope_prologue.front_key_gate)  # consumed

    def test_without_a_front_wk_runs_once(self):
        key, indexer = self._key(None)
        indexer.wk.assert_called_once()
        self.assertTrue(torch.equal(key, torch.full((3, KEY), 3.0)))


class TestKvStoreLauncherGuards(CustomTestCase):
    """The one-launch fp8_ds_mla writer checks token counts before anything else and
    returns on zero rows before reshaping, launching nothing in either case."""

    def _store(self, nope, rope, loc, buf):
        from sglang.kernels.ops.attention.dsa import dsa_prologue_hip as kernels

        with mock.patch.object(kernels, "_fp8_ds_mla_store_kernel") as launch:
            kernels.fp8_ds_mla_store(buf, loc, nope, rope, scale_ue8m0=True)
        return launch

    def test_unequal_rope_rows_raise_without_launching(self):
        buf = torch.full((16, 656), 7, dtype=torch.uint8)
        nope = torch.zeros(8, 512, dtype=torch.bfloat16)
        for rows in (7, 9):
            with self.subTest(rope_rows=rows), self.assertRaises(ValueError):
                self._store(nope, torch.zeros(rows, 64), torch.arange(8), buf)
        self.assertTrue(torch.all(buf == 7))

    def test_empty_writes_launch_nothing(self):
        buf = torch.full((16, 656), 7, dtype=torch.uint8)
        loc = torch.arange(0)
        for nope, rope in (
            (torch.zeros(0, 1, 512), torch.zeros(0, 1, 64)),
            (torch.zeros(0, 512), torch.zeros(0, 64)),
        ):
            with self.subTest(rank=nope.ndim):
                nope, rope = nope.bfloat16(), rope.bfloat16()
                self._store(nope, rope, loc, buf).__getitem__.assert_not_called()
        self.assertTrue(torch.all(buf == 7))


class TestKvStorePlan(CustomTestCase):
    """fp8_ds_mla_store_plan on its success path: the pool's own DCP span and scale
    format, and the attention DCP rank only when the span is above 1."""

    def _plan(self, span, ue8m0, rank=3):
        pool = SimpleNamespace(_write_loc_dcp_span=span, kv_scale_ue8m0=ue8m0)
        buf = torch.zeros(16, 1, 656, dtype=torch.uint8)
        latent = torch.zeros(4, 3808, dtype=torch.bfloat16)
        nope = latent[:, 1536:2048].unsqueeze(1)
        rope = latent[:, 2048:2112].unsqueeze(1)
        loc = torch.arange(8)[::2]  # a strided slot view: the plan passes a copy
        with mock.patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(attn_dcp_rank=rank),
        ):
            return prologue.fp8_ds_mla_store_plan(pool, buf, loc, nope, rope), nope

    def test_dcp_sharded_pool(self):
        plan, nope = self._plan(span=8, ue8m0=True)
        self.assertEqual((plan["dcp_size"], plan["dcp_rank"]), (8, 3))
        self.assertTrue(plan["scale_ue8m0"])
        self.assertTrue(plan["loc"].is_contiguous())
        self.assertTrue(torch.equal(plan["loc"], torch.tensor([0, 2, 4, 6])))
        self.assertIs(plan["k_nope"], nope)

    def test_replicated_pool_writes_every_row(self):
        # dcp_replicated (or resolved) pools span 1: rank 0, whatever the DCP rank
        plan, _ = self._plan(span=1, ue8m0=False)
        self.assertEqual((plan["dcp_size"], plan["dcp_rank"]), (1, 0))
        self.assertFalse(plan["scale_ue8m0"])


def _mode_batch(tokens, decode=False, verify=False):
    mode = SimpleNamespace(
        is_decode_or_idle=lambda: decode, is_target_verify=lambda: verify
    )
    return SimpleNamespace(
        forward_mode=mode, out_cache_loc=torch.arange(tokens, dtype=torch.int64)
    )


class TestIndexPrepDeclines(CustomTestCase):
    """index_layer (static, once per layer) and index_qk_prep_plan (per forward):
    decode / verify only, no CP, one slot per key, the FP4 store's 64-slot pages and
    the FP8 store's 128-wide blocks; a decline happens before any pool hook runs."""

    def _indexer(self, fp4=True, block_size=128):
        return SimpleNamespace(
            head_dim=128,
            n_heads=2,
            fp4_index_k=fp4,
            softmax_scale=1.0,
            block_size=block_size,
            scale_fmt="ue8m0",
        )

    def _layer(self, use_aiter=True, **kw):
        from sglang.srt.layers.attention.dsa import dsa_indexer as stock

        norm = (torch.ones(128), torch.zeros(128), 1e-6)
        with (
            mock.patch.object(stock, "_use_aiter", use_aiter, create=True),
            mock.patch.object(stock, "_use_aiter_preshuffle", True, create=True),
            mock.patch.object(prologue, "_key_norm_params", return_value=norm),
        ):
            return prologue.index_layer(self._indexer(**kw))

    def _plan(
        self, batch, page_size=64, cp=False, tokens=4, fp4=True, pool=None, dcp=(1, 0)
    ):
        from sglang.srt.layers.attention.dsa import dsa_indexer as stock

        if pool is None:
            pool = mock.MagicMock(index_page_size=page_size)
        pool.get_index_k_fp4_buffers.return_value = ("payload", "scale")
        pool.get_index_k_with_scale_buffer.return_value = "cache"
        key = torch.zeros(tokens, 128, dtype=torch.bfloat16)
        query = torch.zeros(tokens, 256, dtype=torch.bfloat16)
        gate = torch.zeros(tokens, 2, dtype=torch.bfloat16)
        layer = self._layer(fp4=fp4)
        with (
            mock.patch.object(stock, "_index_k_dcp", return_value=dcp, create=True),
            mock.patch(
                "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                return_value=pool,
            ),
            mock.patch("sglang.srt.layers.cp.utils.is_cp_active", return_value=cp),
        ):
            plan = prologue.index_qk_prep_plan(layer, batch, 0, query, gate, key)
        return plan, pool

    def test_static_layer_declines(self):
        self.assertIsNotNone(self._layer())
        self.assertTrue(self._layer().fp4)
        self.assertIsNone(self._layer(use_aiter=False))
        # FP8 keys need the stock store's 128-wide quant blocks
        self.assertIsNone(self._layer(fp4=False, block_size=64))
        self.assertIsNotNone(self._layer(fp4=True, block_size=64))

    def test_routes_decode_and_verify_only(self):
        plan, pool = self._plan(_mode_batch(4, decode=True))
        self.assertEqual((plan["payload"], plan["scale"]), ("payload", "scale"))
        pool.invalidate_index_buffer_for_layer.assert_called_once_with(0)
        plan, _ = self._plan(_mode_batch(4, verify=True))
        self.assertIsNotNone(plan)
        for batch, kw in (
            (_mode_batch(4), {}),  # prefill
            (_mode_batch(4, decode=True), {"cp": True}),
            (_mode_batch(4, decode=True), {"page_size": 32}),
            (_mode_batch(5, decode=True), {}),  # slots != keys
        ):
            with self.subTest(kw=kw):
                plan, pool = self._plan(batch, **kw)
                self.assertIsNone(plan)
                pool.get_index_k_fp4_buffers.assert_not_called()
                pool.invalidate_index_buffer_for_layer.assert_not_called()

    def test_fp8_keys_need_16_slot_pages(self):
        plan, pool = self._plan(_mode_batch(4, verify=True), fp4=False)
        self.assertEqual(plan["index_k_cache"], "cache")
        self.assertEqual(plan["page_size"], 64)
        self.assertTrue(plan["preshuffle"])
        plan, pool = self._plan(_mode_batch(4, verify=True), fp4=False, page_size=72)
        self.assertIsNone(plan)
        pool.get_index_k_with_scale_buffer.assert_not_called()
        pool.invalidate_index_buffer_for_layer.assert_not_called()

    def test_index_k_dcp_reaches_the_kernel(self):
        # the stock store's index-K owner rule (_index_k_dcp), not the KV pool's
        for fp4 in (True, False):
            with self.subTest(fp4=fp4):
                plan, _ = self._plan(_mode_batch(4, verify=True), fp4=fp4, dcp=(8, 3))
                self.assertEqual((plan["dcp_size"], plan["dcp_rank"]), (8, 3))
                self.assertTrue(plan["loc"].is_contiguous())
                self.assertTrue(torch.equal(plan["loc"], torch.arange(4)))

    def test_layer_split_pool_declines(self):
        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            LayerSplitDSATokenToKVPool,
        )

        pool = mock.MagicMock(spec=LayerSplitDSATokenToKVPool)
        pool.index_page_size = 64
        plan, _ = self._plan(_mode_batch(4, decode=True), pool=pool)
        self.assertIsNone(plan)
        pool.invalidate_index_buffer_for_layer.assert_not_called()


class TestIndexPrep(CustomTestCase):
    """index_qk_prep runs the kernel of the layer's key format, and none when the plan
    declines."""

    def _run(self, fp4, plan):
        from sglang.kernels.ops.attention.dsa import dsa_prologue_hip as kernels

        layer = SimpleNamespace(fp4=fp4)
        with (
            mock.patch.object(prologue, "index_qk_prep_plan", return_value=plan),
            mock.patch.object(kernels, "index_qk_prep_fp4", return_value="fp4") as fp4k,
            mock.patch.object(kernels, "index_qk_prep_fp8", return_value="fp8") as fp8k,
        ):
            got = prologue.index_qk_prep(layer, None, 0, None, None, None)
        return got, fp4k, fp8k

    def test_routes_to_the_layers_kernel(self):
        got, fp4, fp8 = self._run(True, {"loc": 1})
        self.assertEqual(got, "fp4")
        fp4.assert_called_once_with(loc=1)
        fp8.assert_not_called()
        got, fp4, fp8 = self._run(False, {"loc": 2})
        self.assertEqual(got, "fp8")
        fp8.assert_called_once_with(loc=2)
        fp4.assert_not_called()

    def test_decline_launches_nothing(self):
        for fp4 in (True, False):
            got, fp4k, fp8k = self._run(fp4, None)
            self.assertIsNone(got)
            fp4k.assert_not_called()
            fp8k.assert_not_called()


def _pool(**kw):
    from sglang.srt.mem_cache import memory_pool

    attrs = dict(
        use_dsa=True,
        kv_scale_ue8m0=True,
        dsa_kv_cache_store_fp8=True,
        write_loc_is_dcp_resolved=False,
        dtype=torch.float8_e4m3fn,
    )
    attrs.update(kw)
    pool = memory_pool.MLATokenToKVPool.__new__(memory_pool.MLATokenToKVPool)
    pool.__dict__.update(attrs)
    return pool


class TestPoolKvWrite(CustomTestCase):
    """MLATokenToKVPool takes the fused fp8_ds_mla write only for Kimi-K3.1 rows
    (kv_scale_ue8m0) on HIP with the kv part on; otherwise it keeps its own write, and
    pools of other models never import the prologue module."""

    def _resolve(self, pool, kv_part=True, hip=True):
        from sglang.srt.mem_cache import memory_pool

        with (
            mock.patch.object(memory_pool, "_is_hip", hip),
            mock.patch.object(prologue, "part_enabled", return_value=kv_part),
        ):
            return pool._fused_dsa_kv_store

    def test_kimi_rows_with_the_part_on(self):
        self.assertIs(self._resolve(_pool()), prologue.fp8_ds_mla_store)

    def test_declines(self):
        for pool, kw in (
            (_pool(kv_scale_ue8m0=False), {}),  # another DSA model's fp8_ds_mla rows
            (_pool(use_dsa=False), {}),
            (_pool(), {"hip": False}),
            (_pool(), {"kv_part": False}),
        ):
            with self.subTest(kw=kw, scale_ue8m0=pool.kv_scale_ue8m0):
                self.assertIsNone(self._resolve(pool, **kw))

    def test_other_models_import_nothing(self):
        import builtins

        real_import = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.endswith("dsa_prologue_hip") or "dsa_prologue_hip" in (
                args[2] if len(args) > 2 and args[2] else ()
            ):
                raise AssertionError(
                    "imported dsa_prologue_hip for another model's rows"
                )
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guarded):
            self.assertIsNone(self._resolve(_pool(kv_scale_ue8m0=False)))

    def test_write_returns_after_the_fused_store(self):
        from sglang.srt.mem_cache import memory_pool

        calls = []
        pool = _pool()
        pool.__dict__["_fused_dsa_kv_store"] = lambda *a: calls.append(a) or True
        with mock.patch.object(
            memory_pool, "quantize_k_cache_separate", side_effect=AssertionError
        ):
            pool._write_mla_kv_buffer("buf", "loc", "nope", "rope")
        self.assertEqual(calls, [(pool, "buf", "loc", "nope", "rope")])

    def test_declined_fused_store_keeps_the_stock_write(self):
        from sglang.srt.mem_cache import memory_pool

        pool = _pool()
        pool.__dict__["_fused_dsa_kv_store"] = lambda *a: False
        with (
            mock.patch.object(
                memory_pool, "quantize_k_cache_separate", return_value=("n", "r")
            ) as quant,
            mock.patch.object(
                memory_pool.MLATokenToKVPool, "_scatter_mla_rows"
            ) as scatter,
        ):
            pool._write_mla_kv_buffer("buf", "loc", "nope", "rope")
        quant.assert_called_once()
        scatter.assert_called_once_with("buf", "loc", "n", "r")


class TestKimiK3Glue(CustomTestCase):
    """KimiK3MLAAttention's hooks: the merged front replaces the latent GEMM only when it
    applies, its output gate is consumed once, and every hand-over is cleared after the
    layer forward, an exception included."""

    def _attn(self, front=None):
        from sglang.srt.models import kimi_k3

        attn = kimi_k3.KimiK3MLAAttention.__new__(kimi_k3.KimiK3MLAAttention)
        torch.nn.Module.__init__(attn)
        attn.dsa_front = front
        attn.front_output_gate = None
        attn.use_output_gate = False
        attn._gate_pending_stream = None
        return attn

    def _patch_prologue(self, applies):
        from sglang.srt.models import kimi_k3

        fake = SimpleNamespace(
            front_applies=mock.Mock(return_value=applies),
            run_front=mock.Mock(return_value="merged"),
            clear_front=mock.Mock(),
        )
        return fake, mock.patch.object(kimi_k3, "dsa_prologue_hip", fake, create=True)

    def test_prepare_qkv_latent_routes_through_the_front(self):
        from sglang.srt.models import kimi_k3

        parent = kimi_k3.DeepseekV2AttentionMLA
        for front, applies, expected in (
            (None, True, "stock"),
            ("front", False, "stock"),
            ("front", True, "merged"),
        ):
            attn = self._attn(front)
            fake, patch_prologue = self._patch_prologue(applies)
            with (
                self.subTest(front=front, applies=applies),
                patch_prologue,
                mock.patch.object(
                    parent, "prepare_qkv_latent", return_value="stock", create=True
                ),
            ):
                self.assertEqual(attn.prepare_qkv_latent("x", "batch"), expected)
                if front is None:
                    fake.front_applies.assert_not_called()

    def test_output_gate_from_the_front_is_consumed_once(self):
        from sglang.srt.models import kimi_k3

        attn = self._attn("front")
        gate = torch.ones(2, 3)
        attn.front_output_gate = gate
        attn.g_proj = mock.Mock(side_effect=AssertionError("g_proj ran"))
        mono = mock.Mock(return_value="joined")
        with mock.patch.object(kimi_k3, "mono_output_gate_hip", mono, create=True):
            self.assertEqual(attn._compute_output_gate(None), "joined")
        self.assertIs(mono.call_args.args[0]["gate"], gate)
        self.assertIsNone(attn.front_output_gate)

    def test_forward_clears_the_hand_over(self):
        from sglang.srt.models import kimi_k3

        parent = kimi_k3.DeepseekV2AttentionMLA
        for front, raises in ((None, False), ("front", False), ("front", True)):
            attn = self._attn(front)
            fake, patch_prologue = self._patch_prologue(True)
            effect = RuntimeError("boom") if raises else None
            with (
                self.subTest(front=front, raises=raises),
                patch_prologue,
                mock.patch.object(
                    parent, "forward", return_value="out", side_effect=effect
                ),
            ):
                if raises:
                    with self.assertRaises(RuntimeError):
                        attn.forward(None, "x", None, None)
                else:
                    self.assertEqual(attn.forward(None, "x", None, None), "out")
                if front is None:
                    fake.clear_front.assert_not_called()
                else:
                    fake.clear_front.assert_called_once_with(attn)


class TestPrologueDraftExtend(CustomTestCase):
    """Draft extend never takes the fused index prep, so the prologue skips it."""

    def _run(self, mode_name):
        from sglang.srt.layers.attention.dsa import indexer_prologue_hip as nope_hip
        from sglang.srt.model_executor.forward_mode import ForwardMode

        nope = nope_hip.RocmNoPEPrologue(allow_draft_extend_v2=True)
        nope.fused_index_prep, nope.index_layer = True, "layer"
        heads, dim = 4, 8
        indexer = SimpleNamespace(
            _mono_pre={
                "k": torch.zeros(2, dim),
                "w": torch.zeros(2, heads),
                "q": torch.zeros(2, heads * dim),
            },
            _store_index_k_cache=mock.Mock(),
            k_norm=lambda k: k,
            fp4_index_k=False,
            n_heads=heads,
            head_dim=dim,
            softmax_scale=1.0,
            scale_fmt="ue8m0",
        )
        batch = SimpleNamespace(forward_mode=getattr(ForwardMode, mode_name))
        with (
            mock.patch.object(prologue, "index_qk_prep", return_value="fused") as fused,
            mock.patch.object(
                nope_hip, "indexer_q_quant_head_gate", return_value="stock"
            ),
        ):
            out = nope.forward(indexer, None, None, batch, 0, None)
        return out, fused, indexer._store_index_k_cache

    def test_draft_extend_skips_the_fused_prep(self):
        out, fused, store = self._run("DRAFT_EXTEND_V2")
        fused.assert_not_called()
        store.assert_called_once()
        self.assertEqual(out, "stock")

    def test_decode_takes_the_fused_prep(self):
        out, fused, store = self._run("DECODE")
        fused.assert_called_once()
        store.assert_not_called()
        self.assertEqual(out, "fused")


if __name__ == "__main__":
    unittest.main()
