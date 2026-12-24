# SPDX-License-Identifier: Apache-2.0
"""Dispatch & fallback contract tests for Ascend 950 Muse Glimmer TileLang hooks.

Operator-level TileLang kernel tests live in ``sgl-kernel-npu``
(``tests/python/operators/speculative/test_muse_glimmer_tilelang.py``).
These SGLang unit tests verify:
1. ``muse_glimmer_tilelang`` thin shim exports all 13 public symbols, falls back
   cleanly when ``sgl_kernel_npu`` ops are absent or on non-arch35, and forwards
   to ``sgl_kernel_npu`` with ``impl="tilelang"`` when available.
2. ``LogitsProcessor`` and ``dflash_candidate_topk`` run standalone on NPU
   without ``npu_arch35_maybe_project_mxfp8_lm_head`` (no ``ImportError``) and
   without ``sgl_kernel_npu.operators.speculative.muse_glimmer`` installed.
3. ``LogitsProcessor`` fused softcap, ``finish_deferred_gather``, and
   ``deferred_argmax`` preserve BF16 scale rounding on ``[21.125, 21.25]`` with
   ``logit_scale=0.19611613513818404`` under both TileLang dispatch and fallback.
"""

from __future__ import annotations

import types
import unittest
from unittest import mock

import torch
from torch import nn

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-a-test-npu")

_IS_NPU = is_npu()
_MUSE_LOGIT_SCALE = 0.19611613513818404
_MUSE_SOFTCAP = 30.0


def _is_arch35_with_muse_ops() -> bool:
    if not _IS_NPU:
        return False
    from sglang.srt.hardware_backend.npu.modules.muse_glimmer_tilelang import (
        is_tilelang_available,
    )

    return bool(is_tilelang_available())


def _ref_bf16_scale_softcap_to_fp32(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: float | None,
    softcap: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    scaled = logits[:, :valid_vocab]
    if logit_scale is not None and logit_scale != 1.0:
        scaled = (scaled.float() * float(logit_scale)).to(torch.bfloat16)
    res = float(softcap) * torch.tanh(scaled.float() / float(softcap))
    if out is not None:
        out.copy_(res)
        return out
    return res


def _ref_bf16_argmax(
    logits: torch.Tensor,
    valid_vocab: int,
    logit_scale: float | None = None,
    softcap: float | None = None,
) -> torch.Tensor:
    scaled = logits[:, :valid_vocab]
    if logit_scale is not None and logit_scale != 1.0:
        scaled = (scaled.float() * float(logit_scale)).to(torch.bfloat16)
    vals = scaled.float()
    if softcap is not None and float(softcap) > 0:
        vals = float(softcap) * torch.tanh(vals / float(softcap))
    return vals.argmax(dim=-1).long()


class _DummyForwardMode:
    def __init__(self, target_verify: bool):
        self._target_verify = target_verify

    def is_target_verify(self) -> bool:
        return self._target_verify


class _DummyLogitsMetadata:
    def __init__(
        self,
        *,
        target_verify: bool = False,
        logits_in_lm_head_dtype: bool = False,
        next_token_logits_buffer: torch.Tensor | None = None,
    ):
        self.forward_mode = _DummyForwardMode(target_verify)
        self.logits_in_lm_head_dtype = logits_in_lm_head_dtype
        self.next_token_logits_buffer = next_token_logits_buffer
        self.dp_local_num_tokens = None


def _make_stub_logits_processor(
    *,
    vocab_size: int = 64,
    logit_scale: float | None = _MUSE_LOGIT_SCALE,
    softcap: float | None = _MUSE_SOFTCAP,
    defer_verify_gather: bool = False,
):
    from sglang.srt.layers.logits_processor import LogitsProcessor

    lp = LogitsProcessor.__new__(LogitsProcessor)
    nn.Module.__init__(lp)
    lp.vocab_size = vocab_size
    lp.valid_vocab_size = None
    lp._lm_head_vp_group = None
    lp.logit_scale = logit_scale
    lp.final_logit_softcapping = softcap
    lp.do_tensor_parallel_all_gather = False
    lp.do_tensor_parallel_all_gather_dp_attn = False
    lp.use_attn_tp_group = False
    lp.defer_verify_gather = defer_verify_gather
    lp.defer_plain_gather = False
    lp.use_fp32_lm_head = False
    lp.use_fp32_lm_head_output = False
    lp.rl_on_policy_target = None
    lp.verify_lm_head = None
    lp.lm_head_dtype_override = None
    lp.use_row_gather = False
    return lp


class TestMuseGlimmerDispatchAndFallback(unittest.TestCase):
    def test_shim_exports_and_fallback_when_ops_absent_or_non_arch35(self):
        from sglang.srt.hardware_backend.npu.modules import (
            muse_glimmer_tilelang as tl_mod,
        )

        expected_symbols = {
            "is_tilelang_available",
            "fused_split_qkv_qknorm_rope_kvcache",
            "fused_split_qkv_qknorm_rope",
            "fused_sigmoid_mul_mx_quant",
            "fused_postnorm_add_prenorm_mxquant",
            "tilelang_dflash_grouped_conv",
            "fused_scale_softcap_to_fp32",
            "fused_bf16_argmax",
            "fused_bf16_topk16",
            "fused_bf16_softcap_lse",
            "fused_dflash_sparse_chain_accept",
            "fused_draft_split_qkv_qknorm_rope",
            "fused_draft_split_qkv_qknorm_rope_kvcache",
            "fused_dflash_conv_finish_add_rmsnorm",
            "fused_draft_kv_knorm_rope_store",
            "fused_draft_kv_knorm_rope_store_all_layers",
            "fused_dflash_selector_walk_and_confidence",
        }
        self.assertTrue(expected_symbols.issubset(set(tl_mod.__all__)))

        x = torch.zeros((4, 64), dtype=torch.bfloat16)
        coef = torch.zeros((4, 4, 8), dtype=torch.bfloat16)
        base = torch.zeros((2, 64), dtype=torch.bfloat16)
        w = torch.ones((64,), dtype=torch.bfloat16)
        pos = torch.zeros((4,), dtype=torch.int64)
        cs = torch.ones((8, 128), dtype=torch.bfloat16)
        wk = torch.ones((128,), dtype=torch.bfloat16)
        kc = torch.zeros((8, 1, 128), dtype=torch.bfloat16)
        vc = torch.zeros_like(kc)
        loc = torch.arange(4, dtype=torch.int64)

        for patch_target, patch_val in (
            (
                "sglang.srt.hardware_backend.npu.modules.muse_glimmer_tilelang._is_arch35_npu",
                False,
            ),
            (
                "sglang.srt.hardware_backend.npu.modules.muse_glimmer_tilelang._load_muse_glimmer_ops",
                None,
            ),
        ):
            tl_mod.is_tilelang_available.cache_clear()
            try:
                with mock.patch(patch_target, return_value=patch_val):
                    self.assertFalse(tl_mod.is_tilelang_available())
                    self.assertIsNone(
                        tl_mod.fused_split_qkv_qknorm_rope_kvcache(
                            x, 1, 1, 128, 1e-6, kc, vc, loc
                        )
                    )
                    self.assertIsNone(
                        tl_mod.fused_split_qkv_qknorm_rope(x, 1, 1, 128, 1e-6)
                    )
                    self.assertIsNone(tl_mod.fused_sigmoid_mul_mx_quant(x, x))
                    self.assertIsNone(
                        tl_mod.fused_postnorm_add_prenorm_mxquant(
                            x, x, w, w, 1e-6, 1e-6
                        )
                    )
                    self.assertIsNone(
                        tl_mod.tilelang_dflash_grouped_conv(x, coef, base, 0, 4, 8, 2)
                    )
                    self.assertIsNone(
                        tl_mod.fused_scale_softcap_to_fp32(x, 64, 1.0, 30.0)
                    )
                    self.assertIsNone(tl_mod.fused_bf16_argmax(x, 64))
                    self.assertIsNone(tl_mod.fused_bf16_topk16(x, 16, 64))
                    self.assertIsNone(
                        tl_mod.fused_draft_split_qkv_qknorm_rope(
                            x, pos, cs, wk, wk, 1, 1, 128, 1e-6
                        )
                    )
                    self.assertIsNone(
                        tl_mod.fused_draft_split_qkv_qknorm_rope_kvcache(
                            x, pos, cs, wk, wk, kc, vc, loc, 1, 1, 128, 1e-6
                        )
                    )
                    self.assertIsNone(
                        tl_mod.fused_dflash_conv_finish_add_rmsnorm(
                            x, coef, base, x, w, 1e-6, 4, 8, 2
                        )
                    )
                    self.assertFalse(
                        tl_mod.fused_draft_kv_knorm_rope_store(
                            x, 0, pos, cs, wk, kc, vc, loc, 1, 128, 1e-6
                        )
                    )
                    self.assertFalse(
                        tl_mod.fused_draft_kv_knorm_rope_store_all_layers(
                            x, pos, cs, wk.unsqueeze(0), [kc], [vc], loc, 1, 128, 1e-6
                        )
                    )
                    self.assertFalse(
                        tl_mod.fused_dflash_selector_walk_and_confidence(
                            predecessor_codebook=x,
                            successor_codebook=x,
                            hidden_proj=x.unsqueeze(0),
                            candidate_ids=loc.view(1, 4, 1),
                            unary_logits=torch.zeros((1, 4, 1)),
                            anchor_token_ids=pos[:1],
                            uniforms=torch.zeros((1, 4)),
                            temperatures=torch.ones((1,)),
                            greedy_mask=torch.ones((1,), dtype=torch.bool),
                            tokens_out=torch.zeros((1, 4), dtype=torch.int64),
                            candidate_out=torch.zeros((1, 4, 1), dtype=torch.int64),
                            q_out=torch.zeros((1, 4, 1)),
                        )
                    )
                    self.assertIsNone(
                        tl_mod.fused_bf16_softcap_lse(x, torch.ones((4,)), 64)
                    )
                    self.assertIsNone(
                        tl_mod.fused_dflash_sparse_chain_accept(
                            topk_vals=x,
                            topk_ids=torch.zeros((4, 64), dtype=torch.int64),
                            full_lse=None,
                            candidates=torch.zeros((1, 4), dtype=torch.int64),
                            candidate_ids=torch.zeros((1, 3, 2), dtype=torch.int64),
                            q_rows=torch.zeros((1, 3, 2)),
                            temperatures=torch.ones((1,)),
                            top_ks=torch.ones((1,), dtype=torch.int32),
                            top_ps=torch.ones((1,)),
                            min_ps=torch.zeros((1,)),
                            coins=torch.zeros((1, 3)),
                            coins_final=torch.zeros((1,)),
                            starts=torch.zeros((1,), dtype=torch.int32),
                            vlens=torch.full((1,), 4, dtype=torch.int32),
                            compact_mode=True,
                            need_top_p=False,
                            need_min_p=False,
                        )
                    )
            finally:
                tl_mod.is_tilelang_available.cache_clear()

    def test_shim_forwards_with_tilelang_impl(self):
        from sglang.srt.hardware_backend.npu.modules import (
            muse_glimmer_tilelang as tl_mod,
        )

        recorded = {}

        def _fake_softcap(logits, valid_vocab, logit_scale, softcap, out=None, *, impl):
            recorded["softcap_impl"] = impl
            return _ref_bf16_scale_softcap_to_fp32(
                logits, valid_vocab, logit_scale, softcap, out=out
            )

        def _fake_argmax(logits, valid_vocab, logit_scale=None, softcap=None, *, impl):
            recorded["argmax_impl"] = impl
            return _ref_bf16_argmax(
                logits, valid_vocab, logit_scale=logit_scale, softcap=softcap
            )

        def _fake_lse(logits, temps, valid_vocab, logit_scale=None, softcap=None, row_max=None, *, impl):
            recorded["lse_impl"] = impl
            return torch.zeros((logits.shape[0],), dtype=torch.float32)

        fake_ops = types.SimpleNamespace(
            is_muse_glimmer_tilelang_available=lambda: True,
            fused_scale_softcap_to_fp32=_fake_softcap,
            fused_bf16_argmax=_fake_argmax,
            fused_bf16_softcap_lse=_fake_lse,
        )
        x = torch.tensor([[21.125, 21.25] + [0.0] * 62], dtype=torch.bfloat16)

        tl_mod.is_tilelang_available.cache_clear()
        try:
            with (
                mock.patch.object(tl_mod, "_is_arch35_npu", return_value=True),
                mock.patch.object(
                    tl_mod, "_load_muse_glimmer_ops", return_value=fake_ops
                ),
            ):
                self.assertTrue(tl_mod.is_tilelang_available())
                mat = tl_mod.fused_scale_softcap_to_fp32(
                    x, 64, _MUSE_LOGIT_SCALE, _MUSE_SOFTCAP
                )
                ids = tl_mod.fused_bf16_argmax(
                    x, 64, logit_scale=_MUSE_LOGIT_SCALE, softcap=_MUSE_SOFTCAP
                )
                lse = tl_mod.fused_bf16_softcap_lse(x, torch.ones((1,)), 64)
                # Missing newer op on older sgl_kernel_npu returns None cleanly.
                self.assertIsNone(
                    tl_mod.fused_dflash_sparse_chain_accept(
                        topk_vals=x,
                        topk_ids=torch.zeros((1, 64), dtype=torch.int64),
                        full_lse=None,
                        candidates=torch.zeros((1, 4), dtype=torch.int64),
                        candidate_ids=torch.zeros((1, 3, 2), dtype=torch.int64),
                        q_rows=torch.zeros((1, 3, 2)),
                        temperatures=torch.ones((1,)),
                        top_ks=torch.ones((1,), dtype=torch.int32),
                        top_ps=torch.ones((1,)),
                        min_ps=torch.zeros((1,)),
                        coins=torch.zeros((1, 3)),
                        coins_final=torch.zeros((1,)),
                        starts=torch.zeros((1,), dtype=torch.int32),
                        vlens=torch.full((1,), 4, dtype=torch.int32),
                        compact_mode=True,
                        need_top_p=False,
                        need_min_p=False,
                    )
                )
        finally:
            tl_mod.is_tilelang_available.cache_clear()

        self.assertEqual(recorded["softcap_impl"], "tilelang")
        self.assertEqual(recorded["argmax_impl"], "tilelang")
        self.assertEqual(recorded["lse_impl"], "tilelang")
        self.assertEqual(tuple(lse.shape), (1,))
        self.assertEqual(mat.argmax(dim=-1).item(), 0)
        self.assertEqual(ids.item(), 0)

    def test_logits_processor_standalone_npu_no_importerror_and_bf16_rounding(self):
        from sglang.srt.layers import logits_processor as lp_mod

        lp = _make_stub_logits_processor(
            vocab_size=64,
            logit_scale=_MUSE_LOGIT_SCALE,
            softcap=_MUSE_SOFTCAP,
            defer_verify_gather=True,
        )
        # Plain dense bias-free LM head on mocked NPU must never ImportError.
        lm_head = nn.Linear(16, 64, bias=False).to(torch.bfloat16)
        hidden = torch.randn((2, 16), dtype=torch.bfloat16)
        with (
            mock.patch.object(lp_mod, "_is_npu", True),
            mock.patch.object(lp_mod, "_tl_scale_softcap_to_fp32", None),
            mock.patch.object(lp_mod, "_tl_bf16_argmax", None),
        ):
            raw = lp._compute_lm_head(hidden, lm_head, embedding_bias=None)
            torch.testing.assert_close(
                raw, torch.matmul(hidden, lm_head.weight.T), rtol=0, atol=0
            )
            # Without sgl_kernel_npu ops, deferred BF16 path must stay disabled.
            meta_verify = _DummyLogitsMetadata(target_verify=True)
            self.assertFalse(lp._can_npu_defer_verify_bf16(raw, meta_verify))
            self.assertFalse(lp.is_deferred_shard(raw))

        # Check BF16 scale rounding on exact [21.125, 21.25] tie in both dispatch
        # and fallback paths for _get_logits, finish_deferred_gather, and deferred_argmax.
        x = torch.tensor([[21.125, 21.25] + [0.0] * 62], dtype=torch.bfloat16)
        expected_fp32 = _ref_bf16_scale_softcap_to_fp32(
            x, 64, _MUSE_LOGIT_SCALE, _MUSE_SOFTCAP
        )
        self.assertEqual(expected_fp32.argmax(dim=-1).item(), 0)

        tie_head = nn.Linear(1, 64, bias=False).to(torch.bfloat16)
        with torch.no_grad():
            tie_head.weight[:, 0].copy_(x[0])
        tie_hidden = torch.ones((1, 1), dtype=torch.bfloat16)
        meta_decode = _DummyLogitsMetadata(target_verify=False)

        # Case 1: TileLang ops absent -> fallback paths preserve BF16 rounding.
        with (
            mock.patch.object(lp_mod, "_is_npu", True),
            mock.patch.object(lp_mod, "_tl_scale_softcap_to_fp32", None),
            mock.patch.object(lp_mod, "_tl_bf16_argmax", None),
        ):
            get_fb = lp._get_logits(tie_hidden, tie_head, meta_decode)
            torch.testing.assert_close(get_fb, expected_fp32, rtol=0, atol=0)
            self.assertEqual(get_fb.argmax(dim=-1).item(), 0)

            fb_fp32 = lp.finish_deferred_gather(x)
            torch.testing.assert_close(fb_fp32, expected_fp32, rtol=0, atol=0)
            self.assertEqual(fb_fp32.argmax(dim=-1).item(), 0)
            self.assertEqual(lp.deferred_argmax(x).item(), 0)

            lp_nocap = _make_stub_logits_processor(
                vocab_size=64,
                logit_scale=_MUSE_LOGIT_SCALE,
                softcap=None,
                defer_verify_gather=True,
            )
            self.assertEqual(lp_nocap.deferred_argmax(x).item(), 0)

        # Case 2: TileLang ops present -> dispatch forwards logit_scale & softcap.
        seen_calls = []

        def _dispatch_softcap(logits, valid_vocab, logit_scale, softcap, out=None):
            seen_calls.append(("softcap", valid_vocab, logit_scale, softcap))
            return _ref_bf16_scale_softcap_to_fp32(
                logits, valid_vocab, logit_scale, softcap, out=out
            )

        def _dispatch_argmax(logits, valid_vocab, logit_scale=None, softcap=None):
            seen_calls.append(("argmax", valid_vocab, logit_scale, softcap))
            return _ref_bf16_argmax(
                logits, valid_vocab, logit_scale=logit_scale, softcap=softcap
            )

        with (
            mock.patch.object(lp_mod, "_is_npu", True),
            mock.patch.object(lp_mod, "_tl_scale_softcap_to_fp32", _dispatch_softcap),
            mock.patch.object(lp_mod, "_tl_bf16_argmax", _dispatch_argmax),
        ):
            meta_verify = _DummyLogitsMetadata(target_verify=True)
            self.assertTrue(lp._can_npu_defer_verify_bf16(x, meta_verify))
            self.assertTrue(lp.is_deferred_shard(x))

            get_tl = lp._get_logits(tie_hidden, tie_head, meta_decode)
            torch.testing.assert_close(get_tl, expected_fp32, rtol=0, atol=0)
            self.assertEqual(get_tl.argmax(dim=-1).item(), 0)

            deferred_raw = lp._get_logits(tie_hidden, tie_head, meta_verify)
            self.assertEqual(deferred_raw.dtype, torch.bfloat16)
            torch.testing.assert_close(deferred_raw, x, rtol=0, atol=0)

            got_fp32 = lp.finish_deferred_gather(deferred_raw)
            torch.testing.assert_close(got_fp32, expected_fp32, rtol=0, atol=0)
            self.assertEqual(got_fp32.argmax(dim=-1).item(), 0)
            self.assertEqual(lp.deferred_argmax(deferred_raw).item(), 0)

        self.assertIn(("softcap", 64, _MUSE_LOGIT_SCALE, _MUSE_SOFTCAP), seen_calls)
        self.assertIn(("argmax", 64, _MUSE_LOGIT_SCALE, _MUSE_SOFTCAP), seen_calls)

    def test_dflash_candidate_topk_standalone_npu_no_importerror_and_fallback(self):
        from sglang.srt.speculative import dflash_candidate_topk as topk_mod

        vocab, hidden_dim, rows = 64, 16, 24
        lm_head = nn.Embedding(vocab, hidden_dim).to(torch.bfloat16)
        hidden = torch.randn((rows, hidden_dim), dtype=torch.bfloat16)

        def _cpu_radix_topk(logits, k):
            vals, ids = torch.topk(logits, k, dim=-1)
            return vals, ids.to(torch.int32)

        # Without sgl_kernel_npu ops and without #59805 MXFP8 helper -> zero ImportError.
        with (
            mock.patch.object(topk_mod, "_is_npu", True),
            mock.patch.object(topk_mod, "_tl_bf16_topk16", None),
            mock.patch.object(topk_mod, "radix_topk", side_effect=_cpu_radix_topk),
        ):
            ids, vals, lse = topk_mod.candidate_topk(hidden, lm_head, 16)
            self.assertIsNone(lse)
            self.assertEqual(tuple(ids.shape), (rows, 16))
            self.assertEqual(tuple(vals.shape), (rows, 16))
            ref_vals, ref_ids = torch.topk(
                torch.matmul(hidden, lm_head.weight.T), 16, dim=-1
            )
            torch.testing.assert_close(vals, ref_vals, rtol=0, atol=0)
            torch.testing.assert_close(ids, ref_ids.long(), rtol=0, atol=0)

        # When TileLang topk16 hook is installed and returns None -> clean fallback.
        tl_mock = mock.Mock(return_value=None)
        with (
            mock.patch.object(topk_mod, "_is_npu", True),
            mock.patch.object(topk_mod, "_tl_bf16_topk16", tl_mock),
            mock.patch.object(topk_mod, "radix_topk", side_effect=_cpu_radix_topk),
        ):
            ids_fb, vals_fb, _ = topk_mod.candidate_topk(hidden, lm_head, 16)
            tl_mock.assert_called_once()
            torch.testing.assert_close(vals_fb, ref_vals, rtol=0, atol=0)
            torch.testing.assert_close(ids_fb, ref_ids.long(), rtol=0, atol=0)

    @unittest.skipUnless(
        _is_arch35_with_muse_ops(),
        "Requires Ascend 950 (arch35) with sgl_kernel_npu Muse Glimmer TileLang ops",
    )
    def test_npu_logits_processor_live_bf16_scale_rounding(self):
        lp = _make_stub_logits_processor(
            vocab_size=64,
            logit_scale=_MUSE_LOGIT_SCALE,
            softcap=_MUSE_SOFTCAP,
            defer_verify_gather=True,
        )
        x = torch.tensor(
            [[21.125, 21.25] + [0.0] * 62], dtype=torch.bfloat16, device="npu"
        )
        mat = lp.finish_deferred_gather(x)
        ids = lp.deferred_argmax(x)
        self.assertEqual(mat.argmax(dim=-1).item(), 0)
        self.assertEqual(ids.item(), 0)


if __name__ == "__main__":
    unittest.main()
