# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""BF16 attention query in trtllm_mha (InferenceX Ergo precision policy).

- SGLANG_ATTN_Q_BF16_STRICT: _check_attn_q refuses a non-model-dtype (FP8) query and
  _init_q_precision_policy refuses native FP4 KV on trtllm-gen under it.
- The trtllm-gen transform-mode kwargs only for a BF16 Q over FP8 K/V.
- Per-layer KV dtypes and BMM scales with a BF16 window sub-pool next to an FP8 pool.
- The k_only V-swizzle fix's kernelParams.h patch text (CPU), its self-test (sm_10x).
- GPU (skipped without CUDA): gather_dequant_fp8_pages is exact and its table
  addresses the scratch pages.

    python -m pytest test/registered/unit/layers/attention/test_trtllm_mha_bf16_q.py -v
"""

import contextlib
import types
import unittest
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FP8, BF16 = torch.float8_e4m3fn, torch.bfloat16
# FP8 E4M3 kernels need sm_89+.
_FP8_GPU = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)


def _mod():
    try:
        from sglang.srt.layers.attention import trtllm_mha_backend as mod
    except Exception as e:  # noqa: BLE001 - GPU-only packages missing on this host
        raise unittest.SkipTest(f"trtllm_mha_backend not importable: {e!r}")
    return mod


def _policy_backend(mod, **attrs):
    b = mod.TRTLLMHAAttnBackend.__new__(mod.TRTLLMHAAttnBackend)
    b.is_xqa_impl = False
    b.is_draft_runner = False
    b.decode_uses_native_fp4 = False
    b.prefill_uses_native_fp4 = False
    b.data_type = FP8
    b.swa_data_type = BF16
    b.q_data_type = BF16
    b.device = "cuda:0"
    for k, v in attrs.items():
        setattr(b, k, v)
    return b


def _init(mod, b, **env):
    with contextlib.ExitStack() as st:
        for name, value in env.items():
            st.enter_context(getattr(envs, name).override(value))
        st.enter_context(
            mock.patch.object(mod, "print_info_once", lambda *a, **k: None)
        )
        b._init_q_precision_policy()
    return b


class TestPolicy(CustomTestCase):
    def test_defaults_are_compliant(self):
        mod = _mod()
        b = _init(mod, _policy_backend(mod))
        self.assertTrue(b._q_strict)
        self.assertEqual(b._bf16q_fp8kv_transform, "k_only")

    def test_strict_refuses_fp8_q(self):
        mod = _mod()
        b = _init(mod, _policy_backend(mod))
        with self.assertRaisesRegex(RuntimeError, "SGLANG_ATTN_Q_BF16_STRICT"):
            b._check_attn_q(torch.zeros(2, 8, 128, dtype=FP8), "decode")
        b._check_attn_q(torch.zeros(2, 8, 128, dtype=BF16), "decode")
        b = _init(mod, _policy_backend(mod), SGLANG_ATTN_Q_BF16_STRICT=False)
        b._check_attn_q(torch.zeros(2, 8, 128, dtype=FP8), "decode")

    def test_native_fp4_refused_under_strict(self):
        mod = _mod()
        with self.assertRaisesRegex(RuntimeError, "native FP4"):
            _init(mod, _policy_backend(mod, decode_uses_native_fp4=True))
        _init(
            mod,
            _policy_backend(mod, decode_uses_native_fp4=True),
            SGLANG_ATTN_Q_BF16_STRICT=False,
        )

    def test_bad_mode(self):
        mod = _mod()
        with self.assertRaises(ValueError):
            _init(mod, _policy_backend(mod), SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM="both")

    def test_transform_kwargs(self):
        mod = _mod()
        kv8 = (torch.zeros(1, 1, 64, 128, dtype=FP8),) * 2
        kvb = (torch.zeros(1, 1, 64, 128, dtype=BF16),) * 2
        qb = torch.zeros(2, 8, 128, dtype=BF16)
        b = _init(mod, _policy_backend(mod))
        self.assertEqual(
            b._bf16q_fp8kv_kwargs(qb, kv8), {"bf16q_fp8kv_transform_mode": "k_only"}
        )
        self.assertEqual(b._bf16q_fp8kv_kwargs(qb, kvb), {})
        self.assertEqual(b._bf16q_fp8kv_kwargs(qb.to(FP8), kv8), {})
        b = _init(
            mod, _policy_backend(mod), SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM="separate_kv"
        )
        self.assertEqual(
            b._bf16q_fp8kv_kwargs(qb, kv8),
            {"bf16q_fp8kv_transform_mode": "separate_kv"},
        )
        b = _init(mod, _policy_backend(mod, is_xqa_impl=True))
        self.assertEqual(b._bf16q_fp8kv_kwargs(qb, kv8), {})


class _Pool:
    """The SWAKVPool surface layer_kv_dtype reads (swa_dtype, layer_kv_dtype)."""

    def __init__(self, dtype, swa_dtype, swa_layers):
        self.dtype, self.swa_dtype, self.swa_layers = dtype, swa_dtype, swa_layers

    def layer_kv_dtype(self, layer_id):
        return self.swa_dtype if layer_id in self.swa_layers else self.dtype


class TestLayerDtypes(CustomTestCase):
    def test_bf16_window_next_to_fp8_pool(self):
        mod = _mod()
        b = _policy_backend(mod, _swa_kv_pool=_Pool(FP8, BF16, {1}))
        glob = types.SimpleNamespace(layer_id=0, scaling=0.5)
        swa = types.SimpleNamespace(layer_id=1, scaling=0.5)
        self.assertEqual(b.layer_kv_dtype(glob), FP8)
        self.assertEqual(b.layer_kv_dtype(swa), BF16)
        # The BF16 window reads without descales; the FP8 global layer keeps them.
        self.assertEqual(b._get_bmm_scales(swa), (0.5, 1.0))
        glob.k_scale_float, glob.v_scale_float = 2.0, 4.0
        self.assertEqual(b._get_bmm_scales(glob), (1.0, 4.0))

    def test_one_dtype_pool(self):
        mod = _mod()
        b = _policy_backend(mod, swa_data_type=FP8, _swa_kv_pool=None)
        self.assertEqual(b.layer_kv_dtype(types.SimpleNamespace(layer_id=3)), FP8)


class TestKOnlyFixPatch(CustomTestCase):
    def test_patch_text(self):
        from sglang.srt.layers.attention import trtllm_gen_konly_fix as fix

        text = (
            "x\n"
            + fix._ANCHOR_SWIZZLE
            + "y "
            + fix._ANCHOR_RESHAPE
            + " z\n"
            + fix._ANCHOR_TMA_V
            + "\n"
        )
        out = fix._patched_kernel_params(text)
        self.assertIn(
            "bool const swizzleV{swizzleKv || kernelMeta.mEnablesBf16QFp8KvKOnlyTransform};",
            out,
        )
        self.assertIn("!swizzleKv && !swizzleV &&", out)
        self.assertIn(
            "/*swizzled = */ swizzleV, /*unpack4b = */ storeTransformedKvInTmem);", out
        )
        self.assertEqual(fix._patched_kernel_params(out), out)
        self.assertIsNone(fix._patched_kernel_params("no anchors"))


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    "trtllm-gen K-only cubins: sm_10x only",
)
class TestKOnlyFixGpu(CustomTestCase):
    def test_self_test_passes(self):
        try:
            from sglang.srt.layers.attention.trtllm_gen_konly_fix import (
                ensure_konly_fmha,
            )
        except Exception as e:  # noqa: BLE001
            raise unittest.SkipTest(repr(e))
        self.assertIn("fmha_gen_sgl_konly1", ensure_konly_fmha(torch.device("cuda", 0)))


@unittest.skipUnless(_FP8_GPU, "needs an FP8 (sm_89+) GPU")
class TestGatherDequant(CustomTestCase):
    def test_exact_and_table(self):
        from sglang.kernels.ops.attention.fp8_kv_page_dequant import (
            gather_dequant_fp8_pages,
        )

        g = torch.Generator(device="cuda").manual_seed(0)
        pages, heads, page, dim = 64, 2, 64, 128
        nhd = torch.randn(pages, page, heads, dim, device="cuda", generator=g).to(FP8)
        k = nhd.permute(0, 2, 1, 3)  # the backend's HND view of an NHD pool
        v = (nhd.float() * 0.5).to(FP8).permute(0, 2, 1, 3)
        lens = [130, 1, 64 * 5]
        table = (
            torch.randperm(pages, device="cuda", generator=g)[:15]
            .view(3, 5)
            .to(torch.int32)
        )
        seq = torch.tensor(lens, device="cuda", dtype=torch.int32)
        kd, vd, nt = gather_dequant_fp8_pages(k, v, table, seq, lens)
        self.assertEqual(kd.dtype, BF16)
        self.assertEqual(kd.shape, (3 + 1 + 5, heads, page, dim))
        for b, n in enumerate(lens):
            pos = torch.arange(n, device="cuda")
            src = k[table[b][pos // page].long(), :, pos % page].to(BF16)
            dst = kd[nt[b][pos // page].long(), :, pos % page]
            self.assertTrue(torch.equal(src, dst))
            srcv = v[table[b][pos // page].long(), :, pos % page].to(BF16)
            self.assertTrue(
                torch.equal(srcv, vd[nt[b][pos // page].long(), :, pos % page])
            )


if __name__ == "__main__":
    unittest.main()
