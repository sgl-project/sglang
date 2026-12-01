"""The fused DSA verify front must write exactly what the two prologue launches it replaces
write (index_qk_prep_fp8 + fp8_ds_mla_store): index-K page bytes, query FP8 codes,
head-gate weights and fp8_ds_mla KV rows. Runs the Triton kernels in the interpreter on
CPU; also pins the host-side declines that leave the stock path to run."""

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsa import dsa_prologue_hip as prologue
from sglang.kernels.ops.attention.dsa.dsa_fused_front import KvRowsStore, dsa_front_fp8
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_fused_front_hip as front_hip
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

HEADS, D, PAGE, PAGES = 32, 128, 64, 6
KV_ROWS, KV_ROW_BYTES = PAGE * PAGES, 656
EPS = 1e-6
SOFTMAX = D**-0.5
_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def _inputs(tokens, seed):
    """Index query/key/gate as in the prologue test, plus the latent NoPE / RoPE."""
    g = torch.Generator().manual_seed(seed)
    merged = (torch.randn(tokens, 3808, generator=g) * 3).to(torch.bfloat16)
    key = merged[:, 2112 : 2112 + D]
    gate = merged[:, 2240 : 2240 + HEADS]
    query = (torch.randn(tokens, HEADS, D, generator=g) * 2).to(torch.bfloat16)
    w = 1 + 0.1 * torch.randn(D, generator=g)
    b = 0.1 * torch.randn(D, generator=g)
    latent = (torch.randn(tokens, 576, generator=g) * 4).to(torch.bfloat16)
    k_nope = latent[:, :512].unsqueeze(1)
    k_rope = latent[:, 512:].unsqueeze(1)
    return query, gate, key, w, b, k_nope, k_rope


def _locs(tokens, seed, dcp_size):
    """Index-K slots with -1 (skipped) rows; the KV write maps them to reserved slot 0."""
    g = torch.Generator().manual_seed(seed + 100)
    loc = torch.randperm(KV_ROWS * dcp_size, generator=g)[:tokens].to(torch.int64)
    loc[::5] = -1
    return loc, loc.clamp(min=0)


def _capture(kv_buffer, kv_loc, k_nope, k_rope, ue8m0):
    """The KvRowsStore the MLA pool write records inside a front capture."""
    pool = SimpleNamespace(
        write_loc_is_dcp_resolved=True, dcp_replicated=False, kv_scale_ue8m0=ue8m0
    )
    with front_hip._capturing() as records:
        assert front_hip.capture_kv_write(pool, kv_buffer, kv_loc, k_nope, k_rope)
        # one record per capture: a second write is left to the pool
        assert not front_hip.capture_kv_write(pool, kv_buffer, kv_loc, k_nope, k_rope)
    assert len(records) == 1
    return records[0]


@unittest.skipUnless(_INTERPRET, "runs in the interpreter process")
class TestFusedFrontKernel(CustomTestCase):
    def _run(self, tokens, scale_fmt, ue8m0, preshuffle, dcp=(1, 0), owned=True):
        dcp_size, dcp_rank = dcp
        query, gate, key, w, b, k_nope, k_rope = _inputs(tokens, tokens)
        loc, kv_loc = _locs(tokens, tokens, dcp_size)
        cache = torch.randint(0, 255, (PAGES, PAGE * (D + 4)), dtype=torch.uint8)
        kv_buf = torch.randint(0, 255, (KV_ROWS, 1, KV_ROW_BYTES), dtype=torch.uint8)
        ref_cache, ref_kv_buf = cache.clone(), kv_buf.clone()
        init_cache, init_kv_buf = cache.clone(), kv_buf.clone()

        if dcp_size == 1:
            kv = _capture(kv_buf, kv_loc, k_nope, k_rope, ue8m0)
        else:
            kv = KvRowsStore(kv_buf, kv_loc, k_nope, k_rope, ue8m0, dcp_size, dcp_rank)
        index_kwargs = dict(
            query=query,
            gate=gate,
            softmax_scale=SOFTMAX,
            scale_fmt=scale_fmt,
            key=key,
            norm_weight=w,
            norm_bias=b,
            eps=EPS,
            loc=loc,
            page_size=PAGE,
            preshuffle=preshuffle,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
        q8, weights = dsa_front_fp8(
            index_k_cache=cache if owned else None, kv=kv, **index_kwargs
        )
        ref_q8, ref_weights = prologue.index_qk_prep_fp8(
            index_k_cache=ref_cache if owned else None, **index_kwargs
        )
        prologue.fp8_ds_mla_store(
            ref_kv_buf,
            kv_loc,
            k_nope,
            k_rope,
            scale_ue8m0=ue8m0,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
        self.assertTrue(torch.equal(q8.view(torch.uint8), ref_q8.view(torch.uint8)))
        self.assertTrue(
            torch.equal(weights.view(torch.int32), ref_weights.view(torch.int32))
        )
        self.assertTrue(torch.equal(cache, ref_cache))
        self.assertTrue(torch.equal(kv_buf, ref_kv_buf))
        # the outputs were actually written, not left equal by both being no-ops
        self.assertFalse(torch.equal(kv_buf, init_kv_buf))
        self.assertEqual(not torch.equal(cache, init_cache), owned)

    def test_matches_prologue_launches(self):
        self._run(tokens=8, scale_fmt="ue8m0", ue8m0=True, preshuffle=True)
        self._run(tokens=17, scale_fmt=None, ue8m0=False, preshuffle=False)
        self._run(tokens=48, scale_fmt="ue8m0", ue8m0=True, preshuffle=True)

    def test_dcp_owner_rows_match(self):
        self._run(tokens=24, scale_fmt="ue8m0", ue8m0=True, preshuffle=True, dcp=(8, 3))

    def test_layer_without_index_k_cache(self):
        # a layer this rank does not own: KV rows and query outputs only
        self._run(tokens=8, scale_fmt="ue8m0", ue8m0=True, preshuffle=True, owned=False)


def _attn(target_verify=True, fp4=False, mono=True):
    prologue_mod = SimpleNamespace(front_kv=None)
    attn = SimpleNamespace(
        dcp_size=1,
        use_dsa=True,
        current_attention_backend="dsa",
        rotary_emb=None,
        indexer=SimpleNamespace(rocm_nope_prologue=prologue_mod, fp4_index_k=fp4),
        attn_mqa=object(),
        kv_lora_rank=512,
    )
    if mono:
        attn._mono_pre = {}
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: target_verify)
    )
    return attn, batch


class TestFrontHostLogic(CustomTestCase):
    def setUp(self):
        front_hip.front_enabled.cache_clear()
        self.addCleanup(front_hip.front_enabled.cache_clear)

    def _arm(self, enabled, **attn_kwargs):
        attn, batch = _attn(**attn_kwargs)
        latent = torch.zeros(4, 576, dtype=torch.bfloat16)
        k_nope = latent[:, :512].unsqueeze(1)
        with (
            mock.patch.object(front_hip, "_is_gfx95", True),
            envs.SGLANG_OPT_K3_DSA_FUSED_FRONT.override(enabled),
        ):
            front_hip.front_enabled.cache_clear()
            return attn, front_hip.arm_front(attn, batch, latent, k_nope)

    def test_front_enabled_follows_switch(self):
        with mock.patch.object(front_hip, "_is_gfx95", True):
            with envs.SGLANG_OPT_K3_DSA_FUSED_FRONT.override(False):
                front_hip.front_enabled.cache_clear()
                self.assertFalse(front_hip.front_enabled())
            with envs.SGLANG_OPT_K3_DSA_FUSED_FRONT.override(True):
                front_hip.front_enabled.cache_clear()
                self.assertTrue(front_hip.front_enabled())

    def test_capture_kv_write_outside_capture_declines(self):
        self.assertFalse(front_hip.capture_kv_write(None, None, None, None, None))

    def test_arm_front_declines(self):
        for enabled, kwargs in (
            (False, {}),
            (True, dict(target_verify=False)),
            (True, dict(fp4=True)),
            (True, dict(mono=False)),
        ):
            with self.subTest(enabled=enabled, **kwargs):
                attn, front = self._arm(enabled, **kwargs)
                self.assertIsNone(front)
                self.assertIsNone(attn.indexer.rocm_nope_prologue.front_kv)
                self.assertFalse(front_hip.disarm_front(attn, front))

    def test_arm_then_disarm(self):
        attn, front = self._arm(True)
        self.assertIs(attn.indexer.rocm_nope_prologue.front_kv, front)
        self.assertEqual(tuple(front.k_pe.shape), (4, 1, 64))
        self.assertFalse(front_hip.disarm_front(attn, front))
        self.assertIsNone(attn.indexer.rocm_nope_prologue.front_kv)


@unittest.skipIf(_INTERPRET, "already in the interpreter process")
class TestUnderTritonInterpreter(CustomTestCase):
    def test_kernels_in_a_fresh_interpreter_process(self):
        # Triton reads TRITON_INTERPRET when each kernel is decorated, so a process
        # that already imported kernels (the CI runner preloads them) cannot switch.
        r = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "TestFusedFrontKernel"],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr[-4000:])
        self.assertRegex(r.stderr, r"Ran [1-9]\d* tests?.*\n\nOK\n")


if __name__ == "__main__":
    unittest.main()
