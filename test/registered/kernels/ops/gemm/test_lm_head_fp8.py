"""lm_head block-FP8: numerical closeness + rewrite/propagation/guard coverage.

The path halves the lm_head weight read, so the math tests assert the statistics the
sampler sees are preserved against the *shipped bf16 baseline* (not an ideal fp32
reference). Two fixtures:

* isotropic randn weights -- near-tied logits, so only distribution-robust relative
  L2 is gated. argmax / top-k agreement is intentionally NOT a gate here: fp8 noise
  legitimately reshuffles near-tied top-k.
* heavy-tailed row norms with activations aligned to weight rows -- separated
  logits, where top-20 set overlap and a per-row error bound are meaningful.

The authoritative quality evidence for a real checkpoint head is the offline
real-head oracle plus serving task-level runs; this CI test is a smoke + regression
guard (CI does not ship a 1 GB head).

The CPU class covers the rewrite / propagation / online-update logic, including the
shared speculative head: a draft that borrows the target's head must not run the
restore -> load -> re-quantize cycle a second time.
"""

import os
import unittest
import weakref
from unittest import mock

import torch

from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.layers.quantization.lm_head_fp8 import (
    LmHeadFp8Method,
    _install_fp8_head,
    _spec_head_quant_compatible,
    install_lm_head_fp8_from_tensor,
    maybe_quantize_lm_head_fp8,
    per_block_cast,
    per_token_group_cast,
    propagate_lm_head_fp8_state,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

VOCAB = 16384  # 128 blocks of BLOCK_N, a 32 MB bf16 head: fast to build in CI
HIDDEN = 2048
BLOCK = [128, 128]
SCALE_ATTR = "weight_scale_inv"
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def _make_cpu_head(cls, vocab=4096, hidden=256, dtype=torch.bfloat16):
    """Real ParallelLMHead if constructible on CPU, else a faithful stub that still
    passes the isinstance gate."""
    try:
        return cls(vocab, hidden, enable_tp=False, params_dtype=dtype)
    except Exception:
        h = object.__new__(cls)
        torch.nn.Module.__init__(h)
        h.weight = torch.nn.Parameter(
            torch.randn(vocab, hidden, dtype=dtype), requires_grad=False
        )
        h.quant_method = None
        return h


def _topk_overlap(out, ref, k=20):
    """Mean per-row top-k set overlap (mean, not min: a single near-tied row is noisy)."""
    a = out.topk(k, dim=-1).indices
    b = ref.topk(k, dim=-1).indices
    hits = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).sum(-1).float()
    return (hits / k).mean().item()


def _row_rel_l2(out, ref):
    return (out - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)


class TestLmHeadFp8(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.weight = (torch.randn(VOCAB, HIDDEN, device="cuda") / HIDDEN**0.5).to(
            torch.bfloat16
        )
        cls.weight_fp8, cls.weight_scale = per_block_cast(cls.weight, *BLOCK)

    def _layer(self):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(self.weight_fp8, requires_grad=False)
        layer.register_parameter(
            SCALE_ATTR, torch.nn.Parameter(self.weight_scale, requires_grad=False)
        )
        return layer

    def test_cast_layout(self):
        self.assertEqual(self.weight_fp8.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(self.weight_fp8.shape), (VOCAB, HIDDEN))
        self.assertEqual(
            tuple(self.weight_scale.shape), (VOCAB // BLOCK[0], HIDDEN // BLOCK[1])
        )
        x = torch.randn(4, HIDDEN, device="cuda").to(torch.bfloat16)
        xq, xs = per_token_group_cast(x, BLOCK[1])
        self.assertEqual(xq.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(xq.shape), (4, HIDDEN))
        self.assertEqual(tuple(xs.shape), (4, HIDDEN // BLOCK[1]))

    def test_logits_match_bf16(self):
        method = LmHeadFp8Method(*BLOCK)
        layer = self._layer()
        for m in (1, 64):
            with self.subTest(m=m):
                x = torch.randn(m, HIDDEN, device="cuda").to(torch.bfloat16)
                # shipped bf16 head baseline (bf16 matmul, then upcast), not ideal fp32
                ref = torch.matmul(x, self.weight.T).float()
                out = method.apply(layer, x).float()
                self.assertEqual(tuple(out.shape), (m, VOCAB))
                self.assertTrue(torch.isfinite(out).all())
                rel = ((out - ref).norm() / ref.norm()).item()
                self.assertLess(rel, 5e-2, f"relative L2 {rel} at M={m}")
                # NOTE: top-k set overlap / per-row error gates are distribution-dependent
                # (isotropic randn weights give near-tied logits, so fp8 noise legitimately
                # reshuffles the top-k). Those gates live in test_logits_structured_topk
                # below and, for a real head, in the offline oracle + serving runs.

    def test_logits_structured_topk(self):
        """Heavy-tailed row norms + row-aligned activations: logits are separated, so
        top-20 set overlap and a per-row error bound are meaningful gates.

        This is the fixture that catches a row-block scale mismatch (a mis-scaled
        128-row block moves whole rows, not just noise), which isotropic randn hides.
        """
        gen = torch.Generator(device="cuda").manual_seed(1234)
        g = torch.exp(torch.randn(VOCAB, device="cuda", generator=gen) * 1.5)
        w = (
            torch.randn(VOCAB, HIDDEN, device="cuda", generator=gen)
            * g[:, None]
            / HIDDEN**0.5
        ).to(torch.bfloat16)
        q, scale = per_block_cast(w, *BLOCK)
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(q, requires_grad=False)
        layer.register_parameter(SCALE_ATTR, torch.nn.Parameter(scale, requires_grad=False))
        method = LmHeadFp8Method(*BLOCK)
        for m in (1, 64):
            with self.subTest(m=m):
                idx = torch.randint(0, VOCAB, (m,), device="cuda", generator=gen)
                x = (
                    w[idx].float() * 3
                    + torch.randn(m, HIDDEN, device="cuda", generator=gen) * 0.05
                ).to(torch.bfloat16)
                ref = torch.matmul(x, w.T).float()
                out = method.apply(layer, x).float()
                self.assertTrue(torch.isfinite(out).all())
                rel = ((out - ref).norm() / ref.norm()).item()
                self.assertLess(rel, 5e-2, f"relative L2 {rel} at M={m}")
                overlap = _topk_overlap(out, ref)
                self.assertGreaterEqual(overlap, 0.90, f"top-20 overlap {overlap} at M={m}")
                p95 = torch.quantile(_row_rel_l2(out, ref), 0.95).item()
                self.assertLessEqual(p95, 0.06, f"per-row relL2 p95 {p95} at M={m}")


class TestLmHeadFp8Rewrite(CustomTestCase):
    """CPU-only coverage of the rewrite / propagation / update logic (no GPU)."""

    def test_method_contract(self):
        m = LmHeadFp8Method(*BLOCK)
        self.assertIsInstance(m, QuantizeMethodBase)
        self.assertTrue(callable(m.process_weights_after_loading))
        self.assertTrue(callable(m.restore_weights_before_loading))

    def test_device_gate_skips_cpu(self):
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        head = _make_cpu_head(ParallelLMHead)
        holder = torch.nn.Module()
        holder.lm_head = head
        with mock.patch.dict(os.environ, {"SGLANG_QUANTIZE_LM_HEAD_FP8": "1"}):
            n = maybe_quantize_lm_head_fp8(holder, is_draft_worker=False)
        self.assertEqual(n, 0)  # CPU bf16 head must NOT be replaced (device gate)
        self.assertEqual(head.weight.dtype, torch.bfloat16)

    def test_spec_gate_plain_decode(self):
        # No speculative namespace published -> compatible (nothing slices the head).
        self.assertTrue(_spec_head_quant_compatible())

    def test_spec_gate_rejects_token_map(self):
        import sglang.srt.runtime_context as rc

        fake_ctx = mock.Mock()
        fake_ctx.is_config_namespace_published.return_value = True
        fake_spec = mock.Mock(speculative_token_map="/tmp/hot.pt", speculative_algorithm="EAGLE")
        with mock.patch.object(rc, "get_context", return_value=fake_ctx), \
                mock.patch.object(rc, "get_spec", return_value=fake_spec):
            self.assertFalse(_spec_head_quant_compatible())

    def test_update_cycle(self):
        # process_weights_after_loading quantizes a reloaded bf16 head; restore undoes
        # it so checkpoint weights can load again (online-update compatibility).
        layer = torch.nn.Module()
        w = torch.nn.Parameter(torch.randn(256, 256, dtype=torch.bfloat16), requires_grad=False)
        w.output_dim = 0
        w.weight_loader = lambda *a: None
        layer.weight = w
        layer.quant_method = LmHeadFp8Method(*BLOCK)
        layer.quant_method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertIsNotNone(getattr(layer, SCALE_ATTR))
        self.assertEqual(layer.weight.output_dim, 0)  # loader attrs preserved
        self.assertTrue(hasattr(layer.weight, "weight_loader"))
        # idempotent
        layer.quant_method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        layer.quant_method.restore_weights_before_loading(layer)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertIsNone(getattr(layer, SCALE_ATTR))
        self.assertEqual(layer.weight.output_dim, 0)

    def test_propagation(self):
        # A draft binding the target's fp8 tensor recovers scale + method.
        src, _ = self._fp8_head()
        dst = torch.nn.Module()
        dst.weight = src.weight  # shares the target tensor (set_embed_and_head)
        dst.quant_method = None
        propagate_lm_head_fp8_state(dst, src)
        self.assertIsNotNone(getattr(dst, SCALE_ATTR))
        self.assertIsInstance(dst.quant_method, LmHeadFp8Method)
        self.assertIs(getattr(dst, SCALE_ATTR), getattr(src, SCALE_ATTR))

    def test_install_from_tensor(self):
        # set_embed_and_head only receives the weight tensor: the quant state rides
        # on the tensor. Idempotent, and a clone (token-map slice) carries nothing.
        src, _ = self._fp8_head()
        dst_model = torch.nn.Module()
        dst = torch.nn.Module()
        dst.weight = src.weight
        dst.quant_method = None
        dst_model.lm_head = dst
        install_lm_head_fp8_from_tensor(dst, src.weight, dst_model=dst_model)
        self.assertIs(getattr(dst, SCALE_ATTR), getattr(src, SCALE_ATTR))
        self.assertIsInstance(dst.quant_method, LmHeadFp8Method)
        scale, method = getattr(dst, SCALE_ATTR), dst.quant_method
        install_lm_head_fp8_from_tensor(dst, src.weight, dst_model=dst_model)
        self.assertIs(getattr(dst, SCALE_ATTR), scale)  # idempotent
        self.assertIs(dst.quant_method, method)
        # a clone drops the tensor attrs -> nothing to install (token-map path)
        cloned = src.weight.clone()
        self.assertFalse(hasattr(cloned, "_lm_head_fp8_scale"))
        other = torch.nn.Module()
        other.weight = cloned
        other.quant_method = None
        install_lm_head_fp8_from_tensor(other, cloned)
        self.assertIsNone(getattr(other, SCALE_ATTR, None))
        self.assertIsNone(other.quant_method)

    def test_rewrite_creates_no_module_cycle(self):
        # Assigning an nn.Module to a module attribute registers it as a *child*, so
        # the owner back-reference must stay weak: model -> head -> model would recurse
        # forever in every children() walk (e.g. reserve_rope_cache_for_long_sequences).
        import sglang.srt.layers.quantization.lm_head_fp8 as mod
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        head = _make_cpu_head(ParallelLMHead, vocab=256, hidden=256)
        model = torch.nn.Module()
        model.lm_head = head
        with mock.patch.dict(os.environ, {"SGLANG_QUANTIZE_LM_HEAD_FP8": "1"}), \
                mock.patch.object(mod, "_device_supports_fp8_head", return_value=True):
            n = mod.maybe_quantize_lm_head_fp8(model, is_draft_worker=False)
        self.assertEqual(n, 1)
        self.assertEqual(head.weight.dtype, torch.float8_e4m3fn)
        self.assertNotIn("_lm_head_fp8_owner_model", head._modules)
        self.assertIs(mod._deref(head._lm_head_fp8_owner_model), model)
        self.assertFalse(any(m is model for m in head.modules()))
        self.assertEqual(sum(1 for _ in model.modules()), 2)

    def test_padding_non_divisible(self):
        # A non-128-divisible vocab shard is quantized, not skipped; scale rows are
        # ceil(N/128), exactly what prepare_block_fp8_matmul_inputs asserts.
        torch.manual_seed(7)
        w = torch.randn(4000, 256, dtype=torch.bfloat16)
        q, scale = per_block_cast(w, *BLOCK)
        self.assertEqual(tuple(q.shape), (4000, 256))
        self.assertEqual(tuple(scale.shape), (32, 2))  # ceil(4000/128)=32
        self.assertEqual(q.dtype, torch.float8_e4m3fn)
        # multi-chunk + a partial tail block: padding rows are zeros, so the tail
        # scale is the amax of the *real* rows only, and chunking changes nothing.
        q2, scale2 = per_block_cast(w, *BLOCK, row_chunk=1024)
        self.assertTrue(torch.equal(q, q2))
        self.assertTrue(torch.equal(scale, scale2))
        for blk in (30, 31):  # block 31 holds only 32 real rows (3968..3999)
            r0, r1 = blk * 128, min(blk * 128 + 128, w.shape[0])
            real = w[r0:r1].float().abs().view(r1 - r0, 2, 128).amax(dim=(0, 2))
            expect = real.clamp_min(1e-12) / FP8_MAX
            self.assertTrue(
                torch.equal(scale2[blk], expect), f"tail block {blk} scale mismatch"
            )

    # --- shared speculative head: the online update must run once, on the owner ---

    def _fp8_head(self, n=256, k=256):
        torch.manual_seed(3)
        w = torch.randn(n, k, dtype=torch.bfloat16)
        head = torch.nn.Module()
        p = torch.nn.Parameter(w, requires_grad=False)
        p.output_dim = 0
        p.weight_loader = lambda param, loaded, *a, **kw: param.data.copy_(loaded)
        head.weight = p
        head.quant_method = LmHeadFp8Method(*BLOCK)
        q, scale = per_block_cast(w, *BLOCK)
        _install_fp8_head(head, q, scale, head.quant_method)
        return head, w

    def _reload(self, head, fresh):
        """One owner update pass: restore -> checkpoint write -> re-quantize."""
        from sglang.srt.model_loader.loader import DefaultModelLoader

        model = head._lm_head_fp8_owner_model()
        dev = torch.device("cpu")
        DefaultModelLoader.restore_weights_before_loading(model, dev)
        self.assertEqual(head.weight.dtype, torch.bfloat16)
        head.weight.weight_loader(head.weight, fresh)  # the checkpoint write
        DefaultModelLoader.postprocess_weights(model, dev)
        self.assertEqual(head.weight.dtype, torch.float8_e4m3fn)

    def test_shared_module_head_update(self):
        # set_lm_head_from_target: the draft model holds the *same module*. Both
        # models are visited on an online update; the second pass must not restore
        # the freshly quantized head to uninitialized memory and quantize garbage.
        head, _ = self._fp8_head()
        target, draft = torch.nn.Module(), torch.nn.Module()
        target.lm_head = head
        draft.lm_head = head  # module sharing (dst IS src)
        head._lm_head_fp8_owner_model = weakref.ref(target)
        propagate_lm_head_fp8_state(draft.lm_head, target.lm_head, dst_model=draft)
        fresh = torch.randn(256, 256, dtype=torch.bfloat16)
        self._reload(head, fresh)
        expect_q, expect_s = per_block_cast(fresh, *BLOCK)
        param, scale = head.weight, getattr(head, SCALE_ATTR)
        # the draft's pass (its checkpoint has no lm_head weight)
        from sglang.srt.model_loader.loader import DefaultModelLoader

        dev = torch.device("cpu")
        DefaultModelLoader.restore_weights_before_loading(draft, dev)
        DefaultModelLoader.postprocess_weights(draft, dev)
        self.assertIs(head.weight, param)
        self.assertIs(getattr(head, SCALE_ATTR), scale)
        self.assertTrue(torch.equal(head.weight.data, expect_q))
        self.assertTrue(torch.equal(getattr(head, SCALE_ATTR).data, expect_s))
        self.assertIsNone(getattr(target, "_weights_invalid_error", None))
        self.assertIsNone(getattr(draft, "_weights_invalid_error", None))

    def test_shared_tensor_head_update(self):
        # set_embed_and_head: the draft has its own module holding the target's
        # tensor. It sits the update cycle out and is rebound to the new FP8 copy.
        head, _ = self._fp8_head()
        target, draft = torch.nn.Module(), torch.nn.Module()
        target.lm_head = head
        draft_head = torch.nn.Module()
        draft_head.weight = head.weight
        draft_head.quant_method = None
        draft.lm_head = draft_head
        head._lm_head_fp8_owner_model = weakref.ref(target)
        propagate_lm_head_fp8_state(draft_head, head, dst_model=draft)
        self.assertTrue(draft_head._lm_head_fp8_borrowed)
        fresh = torch.randn(256, 256, dtype=torch.bfloat16)
        self._reload(head, fresh)
        expect_q, expect_s = per_block_cast(fresh, *BLOCK)
        from sglang.srt.model_loader.loader import DefaultModelLoader

        dev = torch.device("cpu")
        DefaultModelLoader.restore_weights_before_loading(draft, dev)
        DefaultModelLoader.postprocess_weights(draft, dev)
        self.assertIs(draft_head.weight, head.weight)  # re-propagated, not stale
        self.assertIs(getattr(draft_head, SCALE_ATTR), getattr(head, SCALE_ATTR))
        self.assertIsInstance(draft_head.quant_method, LmHeadFp8Method)
        self.assertTrue(torch.equal(draft_head.weight.data, expect_q))
        self.assertTrue(torch.equal(getattr(draft_head, SCALE_ATTR).data, expect_s))
        self.assertIsNone(getattr(draft, "_weights_invalid_error", None))

    def test_partial_update_keeps_previous_copy(self):
        # A restore with no checkpoint write for the head (partial update) must not
        # quantize uninitialized memory: the previous FP8 copy goes back verbatim.
        head, _ = self._fp8_head()
        target = torch.nn.Module()
        target.lm_head = head
        head._lm_head_fp8_owner_model = weakref.ref(target)
        before_q, before_s = head.weight.data.clone(), getattr(head, SCALE_ATTR).data.clone()
        from sglang.srt.model_loader.loader import DefaultModelLoader

        dev = torch.device("cpu")
        DefaultModelLoader.restore_weights_before_loading(target, dev)
        DefaultModelLoader.postprocess_weights(target, dev)  # no checkpoint write
        self.assertEqual(head.weight.dtype, torch.float8_e4m3fn)
        self.assertTrue(torch.equal(head.weight.data, before_q))
        self.assertTrue(torch.equal(getattr(head, SCALE_ATTR).data, before_s))
        self.assertIsNone(getattr(target, "_weights_invalid_error", None))


if __name__ == "__main__":
    unittest.main()
