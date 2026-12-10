"""The fused DSA verify front must write exactly what the stock launches it replaces
write (the index query codes and head-gate weights, the index-K page bytes and the
fp8_ds_mla KV rows), also under graph replay, and must store each layer forward's latent
KV exactly once on every branch of the hand-over: fused, alone, by the pool or by the
attention core. Kernels run on the GPU of an AMD runner and in the Triton interpreter on
a CPU runner."""

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import triton.language as tl
from triton.runtime.interpreter import InterpretedFunction

from sglang.kernels.ops.attention.dsa import dsa_prologue_hip as kernels
from sglang.kernels.ops.attention.dsa import head_gate
from sglang.kernels.ops.attention.dsa.dsa_fused_front import KvRowsStore, dsa_front_fp8
from sglang.kernels.ops.attention.dsa.index_k_norm_store import index_k_norm_store
from sglang.kernels.ops.kvcache.mla_buffer import _set_mla_kv_buffer_impl
from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache_separate
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_fused_front_hip as front_hip
from sglang.srt.layers.attention.dsa import dsa_prologue_hip as glue
from sglang.srt.layers.attention.dsa import indexer_prologue_hip as prologue_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
# the front is gated to gfx950: its device run is on the MI35x runner
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Triton picks the interpreter when a kernel is decorated, so TRITON_INTERPRET=1 must be set
# before triton is imported; a CPU runner that imported it first reruns the kernels in a child.
KERNELS_RUN_HERE = DEVICE == "cuda" or isinstance(tl.max, InterpretedFunction)
needs_kernels = unittest.skipUnless(
    KERNELS_RUN_HERE, "run by TestFusedFrontInTritonInterpreter"
)

HEADS, D, PAGE, PAGES = 32, 128, 64, 6
KV_ROWS, KV_ROW_BYTES = PAGE * PAGES, 656
EPS = 1e-6
SOFTMAX = D**-0.5


def _inputs(tokens, seed):
    """Index query, key and gate (key and gate as column views of the merged front GEMM
    output, row stride 3808) and the latent NoPE / RoPE rows."""
    g = torch.Generator().manual_seed(seed)
    merged = (torch.randn(tokens, 3808, generator=g) * 3).to(DEVICE, torch.bfloat16)
    key = merged[:, 2112 : 2112 + D]
    gate = merged[:, 2240 : 2240 + HEADS]
    query = (torch.randn(tokens, HEADS, D, generator=g) * 2).to(DEVICE, torch.bfloat16)
    w = (1 + 0.1 * torch.randn(D, generator=g)).to(DEVICE)
    b = (0.1 * torch.randn(D, generator=g)).to(DEVICE)
    latent = (torch.randn(tokens, 576, generator=g) * 4).to(DEVICE, torch.bfloat16)
    return query, gate, key, w, b, latent[:, :512].unsqueeze(1), latent[:, 512:]


def _loc(tokens, seed, dcp_size):
    """Write slots with negative (padding) slots and the reserved slot 0."""
    g = torch.Generator().manual_seed(seed + 100)
    loc = torch.randperm(KV_ROWS * dcp_size, generator=g)[:tokens].to(torch.int64)
    loc[::5] = -1
    loc[1] = 0
    return loc.to(DEVICE)


def _local(loc, dcp_size, dcp_rank):
    # dsa_indexer_hip._localize_store_loc
    if dcp_size == 1:
        return loc
    owned = (loc >= 0) & (loc % dcp_size == dcp_rank)
    return torch.where(owned, loc // dcp_size, -1)


def _stock_query(query, gate, scale_fmt):
    """indexer_q_quant_head_gate's launch (its wrapper asserts a GPU tensor)."""
    tokens, heads, _ = query.shape
    q8 = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    weights = torch.empty((tokens, heads, 1), dtype=torch.float32, device=DEVICE)
    head_gate._indexer_q_quant_head_gate_kernel[(-(-tokens * heads // 32),)](
        query,
        gate,
        q8,
        weights,
        tokens * heads,
        heads,
        gate.stride(0),
        heads**-0.5,
        SOFTMAX,
        scale_fmt is not None,
        32,
    )
    return q8, weights


def _stock_kv(buf, loc, k_nope, k_rope, ue8m0, dcp_size, dcp_rank):
    """The pool's stock fp8_ds_mla write: quantize_k_cache_separate, then its scatter
    (padding slots left out, as the stock caller never passes them)."""
    nope_b, rope_b = quantize_k_cache_separate(k_nope, k_rope, scale_ue8m0=ue8m0)
    keep = loc >= 0
    _set_mla_kv_buffer_impl(
        buf,
        loc[keep],
        nope_b[keep],
        rope_b[keep],
        reserved_skip_index=0,
        dcp_world_size=dcp_size,
        dcp_rank=dcp_rank,
    )


def _case(tokens, scale_fmt, ue8m0, preshuffle, dcp=(1, 0)):
    dcp_size, dcp_rank = dcp
    query, gate, key, w, b, k_nope, k_rope = _inputs(tokens, tokens)
    loc = _loc(tokens, tokens, dcp_size)
    # seeded: two cases of one size start from the same bytes (slots no write reaches
    # included), so their buffers can be compared whole
    g = torch.Generator().manual_seed(tokens + 200)
    cache = torch.randint(
        0, 255, (PAGES, PAGE * (D + 4)), dtype=torch.uint8, generator=g
    )
    kv_buf = torch.randint(
        0, 255, (KV_ROWS, 1, KV_ROW_BYTES), dtype=torch.uint8, generator=g
    )
    kv = KvRowsStore(kv_buf.to(DEVICE), loc, k_nope, k_rope, ue8m0, dcp_size, dcp_rank)
    index = dict(
        query=query,
        gate=gate,
        softmax_scale=SOFTMAX,
        scale_fmt=scale_fmt,
        key=key,
        norm_weight=w,
        norm_bias=b,
        eps=EPS,
        index_k_cache=cache.to(DEVICE),
        loc=loc,
        page_size=PAGE,
        preshuffle=preshuffle,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
    )
    return index, kv


def _bytes(t):
    return t.contiguous().view(torch.uint8)


@needs_kernels
class TestFusedFrontKernel(CustomTestCase):
    def _check(self, tokens, scale_fmt, ue8m0, preshuffle, dcp=(1, 0)):
        index, kv = _case(tokens, scale_fmt, ue8m0, preshuffle, dcp)
        cache, kv_buf = index["index_k_cache"], kv.kv_buffer
        init_cache, init_kv = cache.clone(), kv_buf.clone()
        stock_cache, stock_kv = cache.clone(), kv_buf.clone()
        launches_cache, launches_kv = cache.clone(), kv_buf.clone()

        q8, weights = dsa_front_fp8(kv=kv, **index)

        # the stock launches: head gate, index-K LayerNorm + store, KV quant + scatter
        ref_q8, ref_weights = _stock_query(index["query"], index["gate"], scale_fmt)
        if preshuffle:
            index_k_norm_store(
                index["key"].contiguous(),
                index["norm_weight"],
                index["norm_bias"],
                EPS,
                stock_cache.view(torch.float8_e4m3fn),
                _local(index["loc"], *dcp),
            )
        _stock_kv(stock_kv, kv.loc, kv.k_nope, kv.k_rope, ue8m0, *dcp)
        # and the two launches of the fused prologue it merges
        two_q8, two_weights = kernels.index_qk_prep_fp8(
            **{**index, "index_k_cache": launches_cache}
        )
        kernels.fp8_ds_mla_store(
            launches_kv,
            kv.loc,
            kv.k_nope,
            kv.k_rope,
            scale_ue8m0=ue8m0,
            dcp_size=kv.dcp_size,
            dcp_rank=kv.dcp_rank,
        )

        self.assertTrue(torch.equal(_bytes(q8), _bytes(ref_q8)))
        self.assertTrue(torch.equal(_bytes(weights), _bytes(ref_weights)))
        self.assertTrue(torch.equal(kv_buf, stock_kv))
        if preshuffle:
            # index_k_norm_store writes the preshuffled page layout only
            self.assertTrue(torch.equal(cache, stock_cache))
        self.assertTrue(torch.equal(_bytes(q8), _bytes(two_q8)))
        self.assertTrue(torch.equal(_bytes(weights), _bytes(two_weights)))
        self.assertTrue(torch.equal(cache, launches_cache))
        self.assertTrue(torch.equal(kv_buf, launches_kv))
        # the outputs were written, not left equal by every path being a no-op
        self.assertFalse(torch.equal(kv_buf, init_kv))
        self.assertFalse(torch.equal(cache, init_cache))

    def test_matches_stock_launches(self):
        # 1 and 6 requests x 8 verify rows, and an odd row count
        self._check(tokens=8, scale_fmt="ue8m0", ue8m0=True, preshuffle=True)
        self._check(tokens=48, scale_fmt="ue8m0", ue8m0=True, preshuffle=True)
        self._check(tokens=17, scale_fmt=None, ue8m0=False, preshuffle=False)

    def test_pool_write_recorded_then_stored_by_the_launch(self):
        # the real hand-over: the MLA pool's fp8_ds_mla write inside a capture is
        # recorded, not written; the fused launch then writes the stock bytes
        index, kv = _case(8, "ue8m0", True, True)
        pool = _pool(dcp_replicated=True)
        pool.__dict__["_fused_front_kv_capture"] = front_hip.capture_kv_write
        pool.__dict__["_fused_dsa_kv_store"] = None
        before = kv.kv_buffer.clone()
        with front_hip._capturing() as records:
            pool._write_mla_kv_buffer(kv.kv_buffer, kv.loc, kv.k_nope, kv.k_rope)
        self.assertTrue(torch.equal(kv.kv_buffer, before))
        self.assertEqual(len(records), 1)
        dsa_front_fp8(kv=records[0], **index)
        _stock_kv(before, kv.loc, kv.k_nope, kv.k_rope, True, 1, 0)
        self.assertTrue(torch.equal(kv.kv_buffer, before))

    def test_dcp_owner_rows_match(self):
        self._check(
            tokens=24, scale_fmt="ue8m0", ue8m0=True, preshuffle=True, dcp=(8, 3)
        )


@unittest.skipUnless(DEVICE == "cuda", "graph capture needs a GPU")
class TestFusedFrontGraphReplay(CustomTestCase):
    def test_replay_matches_eager(self):
        index, kv = _case(16, "ue8m0", True, True)
        eager_index, eager_kv = _case(16, "ue8m0", True, True)
        self.assertTrue(
            torch.equal(index["index_k_cache"], eager_index["index_k_cache"])
        )
        self.assertTrue(torch.equal(kv.kv_buffer, eager_kv.kv_buffer))
        dsa_front_fp8(kv=kv, **index)  # compile outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q8, weights = dsa_front_fp8(kv=kv, **index)
        for seed in (1, 2, 3):
            fresh, _ = _case(16, "ue8m0", True, True)
            g = torch.Generator().manual_seed(seed)
            for name in ("query", "key", "gate"):
                index[name].copy_(fresh[name].roll(seed, 0))
                eager_index[name].copy_(index[name])
            nope = (torch.randn(16, 1, 512, generator=g) * 4).to(DEVICE, torch.bfloat16)
            kv.k_nope.copy_(nope)
            eager_kv.k_nope.copy_(nope)
            graph.replay()
            ref_q8, ref_weights = dsa_front_fp8(kv=eager_kv, **eager_index)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(_bytes(q8), _bytes(ref_q8)))
            self.assertTrue(torch.equal(_bytes(weights), _bytes(ref_weights)))
            self.assertTrue(
                torch.equal(index["index_k_cache"], eager_index["index_k_cache"])
            )
            self.assertTrue(torch.equal(kv.kv_buffer, eager_kv.kv_buffer))


def _verify_attn(
    target_verify=True, fp4=False, rotary=None, dcp_size=1, save_kv_cache=True
):
    prologue = prologue_hip.RocmNoPEPrologue()
    attn = SimpleNamespace(
        dcp_size=dcp_size,
        save_kv_cache=save_kv_cache,
        use_dsa=True,
        current_attention_backend="dsa",
        rotary_emb=rotary,
        indexer=SimpleNamespace(rocm_nope_prologue=prologue, fp4_index_k=fp4),
        attn_mqa=SimpleNamespace(layer_id=0),
        kv_lora_rank=512,
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: target_verify)
    )
    return attn, batch


class TestArm(CustomTestCase):
    def setUp(self):
        front_hip.front_enabled.cache_clear()
        self.addCleanup(front_hip.front_enabled.cache_clear)

    def _arm(self, enabled=True, layer="layer", **attn_kwargs):
        attn, batch = _verify_attn(**attn_kwargs)
        latent = torch.zeros(4, 576, dtype=torch.bfloat16)
        with (
            mock.patch.object(front_hip, "_is_gfx95", True),
            envs.SGLANG_OPT_K3_DSA_FUSED_FRONT.override(enabled),
            mock.patch.object(glue, "index_layer", return_value=layer) as resolve,
        ):
            front_hip.front_enabled.cache_clear()
            front = front_hip.arm_front(attn, batch, latent, latent[:, :512, None])
        return attn, front, resolve

    def test_switch_and_gfx950(self):
        for gfx95, enabled in ((True, True), (True, False), (False, True)):
            with (
                self.subTest(gfx95=gfx95, enabled=enabled),
                mock.patch.object(front_hip, "_is_gfx95", gfx95),
                envs.SGLANG_OPT_K3_DSA_FUSED_FRONT.override(enabled),
            ):
                front_hip.front_enabled.cache_clear()
                self.assertEqual(front_hip.front_enabled(), gfx95 and enabled)

    def test_declines(self):
        for kwargs in (
            dict(enabled=False),
            dict(target_verify=False),
            dict(fp4=True),
            dict(rotary=object()),  # RoPE: the core's fused rope-cache branch saves
            dict(dcp_size=2),
            dict(save_kv_cache=False),  # a layer that reuses another layer's KV
            dict(layer=None),  # the layer's index plan declines for good
        ):
            with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
                attn, front, _ = self._arm(**kwargs)
                self.assertIsNone(front)
                self.assertIsNone(attn.indexer.rocm_nope_prologue.front_kv)
                self.assertFalse(front_hip.disarm_front(attn, front))

    def test_arm_then_disarm(self):
        attn, front, resolve = self._arm()
        prologue = attn.indexer.rocm_nope_prologue
        self.assertIs(prologue.front_kv, front)
        self.assertEqual(tuple(front.k_pe.shape), (4, 1, 64))
        self.assertFalse(front_hip.disarm_front(attn, front))
        self.assertIsNone(prologue.front_kv)
        # the static plan is resolved once per layer
        with (
            mock.patch.object(front_hip, "_is_gfx95", True),
            envs.SGLANG_OPT_K3_DSA_FUSED_FRONT.override(True),
            mock.patch.object(glue, "index_layer") as again,
        ):
            front_hip.front_enabled.cache_clear()
            attn2, batch = attn, _verify_attn()[1]
            latent = torch.zeros(4, 576, dtype=torch.bfloat16)
            front_hip.arm_front(attn2, batch, latent, latent[:, :512, None])
        again.assert_not_called()
        self.assertEqual(resolve.call_count, 1)


class TestCaptureKvWrite(CustomTestCase):
    PLAN = dict(
        kv_buffer="kv",
        loc="loc",
        k_nope="n",
        k_rope="r",
        scale_ue8m0=True,
        dcp_size=1,
        dcp_rank=0,
    )

    def test_outside_a_capture_records_nothing(self):
        with mock.patch.object(glue, "fp8_ds_mla_store_plan") as plan:
            self.assertFalse(front_hip.capture_kv_write("pool", 1, 2, 3, 4))
        plan.assert_not_called()

    def test_records_one_write_per_capture(self):
        with (
            mock.patch.object(glue, "fp8_ds_mla_store_plan", return_value=self.PLAN),
            front_hip._capturing() as records,
        ):
            self.assertTrue(front_hip.capture_kv_write("pool", 1, 2, 3, 4))
            # a second write is the pool's own
            self.assertFalse(front_hip.capture_kv_write("pool", 1, 2, 3, 4))
        self.assertEqual(records, [KvRowsStore(**self.PLAN)])
        self.assertIsNone(front_hip._kv_capture)

    def test_declined_plan_leaves_the_write_to_the_pool(self):
        with (
            mock.patch.object(glue, "fp8_ds_mla_store_plan", return_value=None),
            front_hip._capturing() as records,
        ):
            self.assertFalse(front_hip.capture_kv_write("pool", 1, 2, 3, 4))
        self.assertEqual(records, [])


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


class TestPoolHook(CustomTestCase):
    def _resolve(self, pool, switch, hip=True, gfx95=True):
        from sglang.srt.mem_cache import memory_pool

        self.addCleanup(front_hip.front_enabled.cache_clear)
        with (
            mock.patch.object(memory_pool, "_is_hip", hip),
            mock.patch.object(front_hip, "_is_gfx95", gfx95),
            envs.SGLANG_OPT_K3_DSA_FUSED_FRONT.override(switch),
        ):
            front_hip.front_enabled.cache_clear()
            return pool._fused_front_kv_capture

    def test_kimi_rows_with_the_switch_on(self):
        self.assertIs(self._resolve(_pool(), switch=True), front_hip.capture_kv_write)

    def test_declines(self):
        for pool, kw in (
            (_pool(), dict(switch=False)),
            (_pool(), dict(switch=True, hip=False)),
            (_pool(), dict(switch=True, gfx95=False)),
            (_pool(kv_scale_ue8m0=False), dict(switch=True)),
            (_pool(use_dsa=False), dict(switch=True)),
        ):
            with self.subTest(**kw):
                self.assertIsNone(self._resolve(pool, **kw))

    def test_write_is_recorded_or_issued_once(self):
        from sglang.srt.mem_cache import memory_pool

        for recorded in (True, False):
            with self.subTest(recorded=recorded):
                pool = _pool()
                capture = mock.Mock(return_value=recorded)
                store = mock.Mock(return_value=True)
                pool.__dict__["_fused_front_kv_capture"] = capture
                pool.__dict__["_fused_dsa_kv_store"] = store
                with mock.patch.object(
                    memory_pool, "quantize_k_cache_separate", side_effect=AssertionError
                ):
                    pool._write_mla_kv_buffer("buf", "loc", "nope", "rope")
                capture.assert_called_once_with(pool, "buf", "loc", "nope", "rope")
                self.assertEqual(store.call_count, 0 if recorded else 1)


class TestKvStoredOnce(CustomTestCase):
    """index_kv_prep issues the latent KV write exactly once on every branch."""

    def setUp(self):
        self.front = front_hip.FrontKv(object(), object(), None, None)
        self.prologue = prologue_hip.RocmNoPEPrologue()
        self.prologue.index_layer = "layer"
        self.record = KvRowsStore(
            kv_buffer="kv",
            loc="loc",
            k_nope="n",
            k_rope="r",
            scale_ue8m0=True,
            dcp_size=1,
            dcp_rank=0,
        )

    def _prep(self, record, plan):
        with (
            mock.patch.object(
                front_hip, "_capture_latent_store", return_value=record
            ) as capture,
            mock.patch.object(glue, "index_qk_prep_plan", return_value=plan) as plans,
            mock.patch.object(kernels, "fp8_ds_mla_store") as kv_alone,
            mock.patch.object(
                kernels, "index_qk_prep_fp8", return_value="index"
            ) as idx,
            mock.patch(
                "sglang.kernels.ops.attention.dsa.dsa_fused_front.dsa_front_fp8",
                return_value="fused",
            ) as fused,
        ):
            out = front_hip.index_kv_prep(
                self.prologue, "batch", 0, "q", "g", "k", self.front
            )
        self.assertEqual(plans.call_count, 1)
        self.assertEqual(plans.call_args.args[0], "layer")
        self.assertTrue(self.front.stored)
        return out, capture.call_count, kv_alone.call_count, idx.call_count, fused

    def test_fused_launch(self):
        out, captures, alone, idx, fused = self._prep(self.record, {"p": 1})
        self.assertEqual((out, captures, alone, idx), ("fused", 1, 0, 0))
        fused.assert_called_once_with(kv=self.record, p=1)

    def test_index_plan_declined_stores_the_kv_alone(self):
        out, captures, alone, idx, fused = self._prep(self.record, None)
        self.assertEqual(
            (out, captures, alone, idx, fused.call_count), (None, 1, 1, 0, 0)
        )

    def test_pool_wrote_the_kv_itself(self):
        out, captures, alone, idx, fused = self._prep(None, {"p": 1})
        self.assertEqual(
            (out, captures, alone, idx, fused.call_count), ("index", 1, 0, 1, 0)
        )

    def test_both_declined(self):
        out, captures, alone, idx, fused = self._prep(None, None)
        self.assertEqual(
            (out, captures, alone, idx, fused.call_count), (None, 1, 0, 0, 0)
        )


class TestPrologueHandOver(CustomTestCase):
    """RocmNoPEPrologue.forward takes the armed front on the arming stream only, and
    then never also runs the fused prologue's index prep."""

    def _forward(self, front, same_stream, front_out="front"):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        self.batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        prologue = prologue_hip.RocmNoPEPrologue()
        prologue.fused_index_prep = True
        prologue.index_layer = "index-layer"
        prologue.front_kv = front
        self.indexer = SimpleNamespace(
            _mono_pre={"k": "k", "w": "w", "q": mock.Mock()},
            fp4_index_k=False,
            n_heads=HEADS,
            head_dim=D,
            softmax_scale=SOFTMAX,
            scale_fmt="ue8m0",
            k_norm=lambda key: "normed " + key,
            _store_index_k_cache=mock.Mock(),
        )
        with (
            mock.patch.object(
                front_hip.FrontKv, "on_arming_stream", return_value=same_stream
            ),
            mock.patch.object(
                front_hip, "index_kv_prep", return_value=front_out
            ) as front_prep,
            mock.patch.object(glue, "index_qk_prep", return_value="prologue") as prep,
            mock.patch.object(
                prologue_hip, "indexer_q_quant_head_gate", return_value="stock"
            ),
        ):
            out = prologue.forward(self.indexer, None, None, self.batch, 3, None)
        self.assertIsNone(prologue.front_kv)  # consumed by this forward
        return out, front_prep.call_count, prep.call_count

    def test_arming_stream_takes_the_front(self):
        front = front_hip.FrontKv(object(), object(), None, None)
        self.assertEqual(self._forward(front, True), ("front", 1, 0))

    def test_other_stream_leaves_the_kv_to_the_core(self):
        front = front_hip.FrontKv(object(), object(), None, None)
        self.assertEqual(self._forward(front, False), ("prologue", 0, 1))
        self.assertFalse(front.stored)

    def test_declined_index_plan_runs_the_stock_index_path_once(self):
        # index_kv_prep stored the KV but its index plan declined: the stock index-K
        # store and query quant run, and the prologue's own fused index prep does not
        front = front_hip.FrontKv(object(), object(), None, None)
        self.assertEqual(self._forward(front, True, front_out=None), ("stock", 1, 0))
        self.indexer._store_index_k_cache.assert_called_once_with(
            self.batch, 3, "normed k", act_quant=None
        )


class TestCoreSave(CustomTestCase):
    def _core(self, stored, **attn_kwargs):
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
            DeepseekMLARocmForwardMixin,
        )

        class _Attended(Exception):
            pass

        attn = SimpleNamespace(
            current_attention_backend="dsa",
            rotary_emb=None,
            dcp_size=1,
            save_kv_cache=True,
            _skip_rope_for_dsa_tilelang_fused=lambda: False,
            _fuse_rope_for_trtllm_mla=lambda fb: False,
            is_dcp_mla_decode_phase=lambda fb: False,
            attn_mqa=mock.Mock(side_effect=_Attended),
        )
        attn.__dict__.update(attn_kwargs)
        inner_state = ("q_pe", "k_pe", "q_nope", "k_nope", None, None, None, None)
        with self.assertRaises(_Attended):
            DeepseekMLARocmForwardMixin.forward_absorb_rocm_core(
                attn, *inner_state, None, None, front_kv_stored=stored
            )
        return attn.attn_mqa.call_args.kwargs["save_kv_cache"]

    def test_skips_its_save_only_after_the_front_stored(self):
        self.assertFalse(self._core(stored=True))
        self.assertTrue(self._core(stored=False))
        # a layer that reuses another layer's KV never saves
        self.assertFalse(self._core(stored=False, save_kv_cache=False))

    def test_refuses_the_mark_where_the_core_saves_itself(self):
        with self.assertRaises(AssertionError):
            self._core(stored=True, rotary_emb=object())


if not KERNELS_RUN_HERE:
    # defined only on a CPU runner that imported triton first, so a GPU or interpreted run
    # (the kernel checks above run in-process) reports no skip
    class TestFusedFrontInTritonInterpreter(CustomTestCase):
        def test_kernel_checks_pass_in_the_interpreter(self):
            child = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "TestFusedFrontKernel"],
                env={**os.environ, "TRITON_INTERPRET": "1"},
                capture_output=True,
                text=True,
                timeout=900,
            )
            self.assertEqual(child.returncode, 0, child.stderr[-4000:])
            self.assertRegex(child.stderr, r"Ran [1-9]\d* tests?.*\n\nOK\n")


if __name__ == "__main__":
    unittest.main()
