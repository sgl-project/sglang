"""The aiter MLA prefix-prefill fused K path (SGLANG_AITER_MLA_PREFIX_FUSED_K) and its
gfx1250 FP8 FMHA variant (SGLANG_AITER_GFX1250_FP8_PREFILL_ATTN).

`_mla_prefix_attn_fused` runs against a float32 reference of causal attention over
prefix + chunk, with the cached latent behind a stand-in KV layer and kv_b_proj as a
plain matmul. The metadata is a real ForwardMetadata, so a renamed field fails here.
"""

import dataclasses
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention import aiter_backend
from sglang.srt.layers.attention.aiter_backend import (
    AiterAttnBackend,
    ForwardMetadata,
    _check_gfx1250_fp8_prefill_attn_aiter,
)
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd")

HEADS = 8
NOPE = 128
ROPE = 64
V = 128
LORA = 512
# (cached prefix, chunk) per sequence; prefix 0 checks the plain causal case.
SEQS = [(300, 100), (0, 64), (1000, 37), (5, 200)]


def _backend():
    return object.__new__(AiterAttnBackend)


def _layer(qk_head_dim=NOPE + ROPE, v_head_dim=V):
    return SimpleNamespace(qk_head_dim=qk_head_dim, v_head_dim=v_head_dim)


class TestDispatch(unittest.TestCase):
    def test_fused_k_follows_the_flag(self):
        for on in (False, True):
            with mock.patch.object(aiter_backend, "_use_mla_prefix_fused_k", on):
                self.assertIs(_backend()._mla_prefix_fused_k_applies(ROPE), on)

    def test_fused_k_leaves_nope_mla(self):
        with mock.patch.object(aiter_backend, "_use_mla_prefix_fused_k", True):
            self.assertFalse(_backend()._mla_prefix_fused_k_applies(0))

    def test_fp8_fmha_needs_the_flag_and_hd192x128(self):
        with mock.patch.object(aiter_backend, "_use_gfx1250_fp8_prefill_attn", True):
            self.assertTrue(_backend()._mla_prefix_fp8_fmha_applies(_layer()))
            self.assertFalse(
                _backend()._mla_prefix_fp8_fmha_applies(_layer(qk_head_dim=128))
            )
            self.assertFalse(
                _backend()._mla_prefix_fp8_fmha_applies(_layer(v_head_dim=192))
            )
        with mock.patch.object(aiter_backend, "_use_gfx1250_fp8_prefill_attn", False):
            self.assertFalse(_backend()._mla_prefix_fp8_fmha_applies(_layer()))


class TestFp8Default(unittest.TestCase):
    NAME = "SGLANG_AITER_GFX1250_FP8_PREFILL_ATTN"

    def _resolve(self, value, has_kernel, fused_k=True):
        env = {} if value is None else {self.NAME: value}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(
                aiter_backend, "_aiter_has_fp8_varlen_asm", lambda: has_kernel
            ),
        ):
            if value is None:
                os.environ.pop(self.NAME, None)
            return aiter_backend._resolve_gfx1250_fp8_prefill_attn(fused_k)

    def test_follows_aiter_when_unset(self):
        self.assertTrue(self._resolve(None, True))
        self.assertFalse(self._resolve(None, False))

    def test_explicit_value_wins(self):
        self.assertFalse(self._resolve("0", True))
        # The backend raises on this one at init.
        self.assertTrue(self._resolve("1", False))

    def test_needs_the_fused_k_path(self):
        self.assertFalse(self._resolve("1", True, fused_k=False))


class TestAiterCheck(unittest.TestCase):
    def test_accepts_aiter_with_the_fp8_varlen_kernel(self):
        import aiter.ops.mha as aiter_mha

        with mock.patch.object(
            aiter_mha, "fmha_fwd_fp8_varlen_asm", object(), create=True
        ):
            _check_gfx1250_fp8_prefill_attn_aiter()

    def test_rejects_older_aiter(self):
        import aiter.ops.mha as aiter_mha

        with mock.patch.dict(aiter_mha.__dict__):
            aiter_mha.__dict__.pop("fmha_fwd_fp8_varlen_asm", None)
            with self.assertRaisesRegex(RuntimeError, "ROCm/aiter#7375"):
                _check_gfx1250_fp8_prefill_attn_aiter()


def _metadata(**kw):
    md = ForwardMetadata(**{f.name: None for f in dataclasses.fields(ForwardMetadata)})
    return dataclasses.replace(md, **kw)


def _reference(q, k, v, qo_indptr, kv_indptr, scale):
    out = []
    for i in range(len(SEQS)):
        qi = q[qo_indptr[i] : qo_indptr[i + 1]].float()
        ki = k[kv_indptr[i] : kv_indptr[i + 1]].float()
        vi = v[kv_indptr[i] : kv_indptr[i + 1]].float()
        lq, lk = qi.shape[0], ki.shape[0]
        s = torch.einsum("qhd,khd->hqk", qi, ki) * scale
        visible = torch.arange(lk, device=q.device)[None, :] <= (
            torch.arange(lq, device=q.device)[:, None] + lk - lq
        )
        s = s.masked_fill(~visible, float("-inf"))
        out.append(torch.einsum("hqk,khd->qhd", s.softmax(-1), vi))
    return torch.cat(out)


@unittest.skipUnless(is_gfx1250_supported(), "the fused prefix path is gfx1250 only")
class TestPrefixAttnFused(unittest.TestCase):
    def _run(self, fp8):
        torch.manual_seed(0)
        dev = "cuda"
        q_lens = [c for _, c in SEQS]
        kv_lens = [p + c for p, c in SEQS]
        qo_indptr = torch.tensor([0] + q_lens, device=dev).cumsum(0).int()
        kv_indptr = torch.tensor([0] + kv_lens, device=dev).cumsum(0).int()
        n_kv = sum(kv_lens)

        pool_kvc = torch.randn(2 * n_kv, 1, LORA, device=dev, dtype=torch.bfloat16)
        pool_kpe = torch.randn(2 * n_kv, 1, ROPE, device=dev, dtype=torch.bfloat16)
        kv_indices = torch.randperm(2 * n_kv, device=dev)[:n_kv]
        w = torch.randn(LORA, HEADS * (NOPE + V), device=dev, dtype=torch.bfloat16)
        w /= LORA**0.5

        def read_mla(layer, loc, dtype):
            return pool_kvc[loc].to(dtype), pool_kpe[loc].to(dtype)

        layer = SimpleNamespace(
            layer_id=0,
            tp_k_head_num=HEADS,
            qk_head_dim=NOPE + ROPE,
            v_head_dim=V,
            scaling=(NOPE + ROPE) ** -0.5,
            kv_b_proj=lambda x: (x @ w,),
        )
        backend = _backend()
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda _: SimpleNamespace(read_mla=read_mla)
            )
        )
        backend.q_scale = backend.k_scale = backend.v_scale = torch.ones(
            1, dtype=torch.float32, device=dev
        )
        backend.forward_metadata = _metadata(
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            max_q_len=max(q_lens),
            batch_max_kv_len=max(kv_lens),
        )
        q = torch.randn(
            sum(q_lens), HEADS, NOPE + ROPE, device=dev, dtype=torch.bfloat16
        )

        with mock.patch.object(aiter_backend, "_use_gfx1250_fp8_prefill_attn", fp8):
            out = backend._mla_prefix_attn_fused(q, layer, kv_indices, NOPE)

        kv = (pool_kvc[kv_indices] @ w).view(-1, HEADS, NOPE + V)
        k_nope, v = kv.split([NOPE, V], dim=-1)
        k = torch.cat([k_nope, pool_kpe[kv_indices].expand(-1, HEADS, -1)], dim=-1)
        ref = _reference(q, k, v, qo_indptr.tolist(), kv_indptr.tolist(), layer.scaling)
        self.assertEqual(out.shape, (sum(q_lens), HEADS, V))
        self.assertEqual(out.dtype, q.dtype)
        return out.float(), ref

    def test_bf16_matches_reference(self):
        out, ref = self._run(fp8=False)
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_fp8_fmha_close_to_reference(self):
        out, ref = self._run(fp8=True)
        rel_l2 = ((out - ref).norm() / ref.norm()).item()
        cos = torch.nn.functional.cosine_similarity(
            out.flatten(), ref.flatten(), dim=0
        ).item()
        self.assertLess(rel_l2, 0.1)
        self.assertGreater(cos, 0.995)


if __name__ == "__main__":
    unittest.main()
