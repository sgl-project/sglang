"""Unit tests for grammar mask buffer pooling, compact mixed-batch masking,
and 3-way vectorized Triton bitmask application."""

import json
import unittest
from unittest.mock import MagicMock

import torch
import xgrammar as xgr
from llguidance import LLTokenizer, grammar_from

from sglang.kernels.ops.grammar.bitmask_ops import apply_token_bitmask_inplace_triton
from sglang.srt.constrained.llguidance_backend import GuidanceGrammar
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.constrained.xgrammar_backend import (
    XGrammarGrammarBackend,
    XGrammarThinkingGrammar,
)
from sglang.srt.runtime_context import reset_context
from sglang.srt.sampling.grammar_mask import (
    _POOL_SLOTS,
    _get_grammar_mask_pool,
    build_grammar_mask,
)
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class _RawTokenizer:
    def init_xgrammar(self):
        info = xgr.TokenizerInfo(
            [bytes([i]) for i in range(256)] + [b"<eos>"],
            vocab_type=xgr.VocabType.RAW,
            stop_token_ids=[256],
        )
        return info, [256]


def _apply_cpu_reference_bitmask(logits: torch.Tensor, bitmask: torch.Tensor) -> None:
    """Pure-PyTorch bitmask application reference for CUDA parity checks."""
    vocab_size = logits.shape[-1]
    bits = torch.arange(32, dtype=torch.int32)
    unpacked = ((bitmask.unsqueeze(-1) >> bits) & 1).reshape(bitmask.shape[0], -1)[
        :, :vocab_size
    ]
    logits.masked_fill_(unpacked == 0, float("-inf"))


class TestGrammarMaskPoolAndCompact(CustomTestCase):
    def setUp(self):
        self.backend = XGrammarGrammarBackend(_RawTokenizer(), vocab_size=257)

    def test_build_grammar_mask_returns_none_when_no_active_rows(self):
        self.assertIsNone(
            build_grammar_mask([None, None], vocab_size=257, device="cpu")
        )

        finished = MagicMock()
        finished.finished = True
        finished.is_terminated.return_value = False

        terminated = MagicMock()
        terminated.finished = False
        terminated.is_terminated.return_value = True

        result = build_grammar_mask(
            [None, finished, terminated], vocab_size=257, device="cpu"
        )
        self.assertIsNone(result)
        finished.allocate_vocab_mask.assert_not_called()
        terminated.allocate_vocab_mask.assert_not_called()

    def test_capabilities_and_override_guards(self):
        g = self.backend.dispatch_regex(r"[ab][0-9]+")
        self.assertFalse(g.supports_reusable_vocab_mask("cpu"))
        self.assertTrue(g.supports_reusable_vocab_mask("cuda"))
        self.assertFalse(g.supports_compact_vocab_mask("cpu"))
        self.assertEqual(g.supports_compact_vocab_mask("cuda"), not is_hip())
        self.assertTrue(g.overwrites_full_vocab_mask_row())
        self.assertEqual(g.vocab_mask_width(257), xgr.get_bitmask_shape(1, 257)[1])
        self.assertEqual(
            g.vocab_mask_width(151936), xgr.get_bitmask_shape(1, 151936)[1]
        )

        # XGrammarThinkingGrammar also overwrites every word in both phases.
        thinking_mask = g.allocate_vocab_mask(257, 1, "cpu")
        tg = XGrammarThinkingGrammar(g.copy(), thinking_mask, bytes(257))
        self.assertTrue(tg.overwrites_full_vocab_mask_row())

        # Instance-level monkeypatches disable fast paths.
        g_patched_alloc = g.copy()
        g_patched_alloc.allocate_vocab_mask = lambda *a, **k: None
        self.assertFalse(g_patched_alloc.supports_reusable_vocab_mask("cuda"))

        g_patched_apply = g.copy()
        g_patched_apply.apply_vocab_mask = lambda *a, **k: None
        self.assertFalse(g_patched_apply.supports_compact_vocab_mask("cuda"))

        g_patched_fill = g.copy()
        g_patched_fill.fill_vocab_mask = lambda *a, **k: None
        self.assertFalse(g_patched_fill.overwrites_full_vocab_mask_row())

        # Reasoner wrapping XGrammar delegates pool/compact capabilities, but never
        # skips reset_vocab_mask (unfiltered thinking phase leaves rows untouched).
        reasoner_wrapped = ReasonerGrammarObject(
            g.copy(),
            think_end_ids=[255],
            enable_token_filter=True,
            token_filter_fn=self.backend.set_token_filter,
        )
        self.assertTrue(reasoner_wrapped.supports_reusable_vocab_mask("cuda"))
        self.assertEqual(
            reasoner_wrapped.supports_compact_vocab_mask("cuda"), not is_hip()
        )
        self.assertFalse(reasoner_wrapped.overwrites_full_vocab_mask_row())
        self.assertEqual(
            reasoner_wrapped.vocab_mask_width(257), xgr.get_bitmask_shape(1, 257)[1]
        )

        reasoner_strict_only = ReasonerGrammarObject(
            None,
            think_end_ids=[255],
            enable_token_filter=True,
            token_filter_fn=self.backend.set_token_filter,
        )
        self.assertFalse(reasoner_strict_only.supports_reusable_vocab_mask("cuda"))
        self.assertFalse(reasoner_strict_only.supports_compact_vocab_mask("cuda"))
        self.assertFalse(reasoner_strict_only.overwrites_full_vocab_mask_row())
        self.assertIsNone(reasoner_strict_only.vocab_mask_width(257))

        # GuidanceGrammar (llguidance) supports reusable CUDA masks and reports
        # bitmask width from its tokenizer vocab size, while respecting overrides.
        llg_tok = LLTokenizer("byte")
        gg = GuidanceGrammar(
            llguidance_tokenizer=llg_tok,
            serialized_grammar=grammar_from("regex", "ab|ac"),
        )
        self.assertFalse(gg.supports_reusable_vocab_mask("cpu"))
        self.assertTrue(gg.supports_reusable_vocab_mask("cuda"))
        self.assertFalse(gg.supports_compact_vocab_mask("cuda"))
        self.assertEqual(gg.vocab_mask_width(257), (llg_tok.vocab_size + 31) // 32)
        gg_mask = torch.zeros((2, gg.vocab_mask_width(257)), dtype=torch.int32)
        gg.reset_vocab_mask(gg_mask)
        self.assertTrue(torch.all(gg_mask == -1))

        gg_patched = gg.copy()
        gg_patched.allocate_vocab_mask = lambda *a, **k: None
        self.assertFalse(gg_patched.supports_reusable_vocab_mask("cuda"))

    def test_grammar_mask_pool_reset_context_clears_state(self):
        pool_before = _get_grammar_mask_pool()
        reset_context()
        pool_after = _get_grammar_mask_pool()
        self.assertIsNot(pool_before, pool_after)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_vectorized_and_compact_triton_bitmask_parity(self):
        if is_hip():
            self.skipTest("compact Triton bitmask is not enabled on HIP")
        dtypes = [torch.float16, torch.float32]
        if torch.cuda.is_bf16_supported():
            dtypes.append(torch.bfloat16)

        configs = [
            (1, 257, [0]),
            (8, 257, [1, 5, 7]),
            (64, 151936, [0]),
            (64, 151936, [2, 17, 31, 45, 63]),
            (64, 151936, list(range(64))),
            (128, 262144, [0, 33, 64, 99, 127]),
            (16, 257, []),
        ]
        gen = torch.Generator(device="cpu").manual_seed(42)

        for dtype in dtypes:
            for batch_size, vocab_size, active_rows in configs:
                width = (vocab_size + 31) // 32
                logits_orig = torch.randn(
                    (batch_size, vocab_size), generator=gen, dtype=dtype
                )

                # Build full bitmask exercising ALL 3 fast-path block patterns:
                # all-1s (-1), all-0s (0), and mixed random words.
                full_mask_cpu = torch.full((batch_size, width), -1, dtype=torch.int32)
                compact_mask_cpu = torch.empty(
                    (len(active_rows), width), dtype=torch.int32
                )
                for compact_idx, row in enumerate(active_rows):
                    if compact_idx % 3 == 0:
                        row_bits = torch.zeros((width,), dtype=torch.int32)
                    elif compact_idx % 3 == 1:
                        row_bits = torch.full((width,), -1, dtype=torch.int32)
                    else:
                        row_bits = torch.randint(
                            -(2**31),
                            2**31 - 1,
                            (width,),
                            generator=gen,
                            dtype=torch.int32,
                        )
                        # Mix block-aligned all-0 and all-1 spans inside the same row.
                        if width >= 256:
                            row_bits[:128] = 0
                            row_bits[128:256] = -1
                    full_mask_cpu[row] = row_bits
                    compact_mask_cpu[compact_idx] = row_bits

                logits_ref = logits_orig.clone()
                _apply_cpu_reference_bitmask(logits_ref, full_mask_cpu)

                logits_full = logits_orig.cuda()
                apply_token_bitmask_inplace_triton(logits_full, full_mask_cpu.cuda())
                self.assertTrue(
                    torch.equal(logits_full.cpu(), logits_ref),
                    f"Full Triton mismatch for dtype={dtype}, B={batch_size}, V={vocab_size}",
                )

                logits_compact = logits_orig.cuda()
                row_indices = torch.tensor(
                    active_rows, dtype=torch.int32, device="cuda"
                )
                apply_token_bitmask_inplace_triton(
                    logits_compact,
                    compact_mask_cpu.cuda(),
                    indices=row_indices,
                    compact_bitmask=True,
                )
                self.assertTrue(
                    torch.equal(logits_compact.cpu(), logits_ref),
                    f"Compact Triton mismatch for dtype={dtype}, B={batch_size}, V={vocab_size}, k={len(active_rows)}",
                )

                active_set = set(active_rows)
                inactive = [r for r in range(batch_size) if r not in active_set]
                if inactive:
                    self.assertTrue(
                        torch.equal(
                            logits_compact[inactive].cpu(), logits_orig[inactive]
                        )
                    )

        # Verify NaN preservation on allowed tokens and replacement on masked tokens
        # across all 3 block branches (all-1s, all-0s, mixed) + unaligned tail word.
        vocab_size = 4096 * 3 + 17
        width = (vocab_size + 31) // 32
        logits_nan = torch.randn((1, vocab_size), dtype=torch.float16)
        logits_nan[0, 5] = float("nan")  # block 0 (all-allowed) -> stays NaN
        logits_nan[0, 4096 + 5] = float("nan")  # block 1 (all-masked) -> becomes -inf
        logits_nan[0, 8192 + 0] = float("nan")  # block 2 (mixed, bit 0=1) -> stays NaN
        logits_nan[0, 8192 + 1] = float(
            "nan"
        )  # block 2 (mixed, bit 1=0) -> becomes -inf
        logits_nan[0, vocab_size - 1] = float("nan")  # unaligned tail (masked) -> -inf

        mask_nan = torch.zeros((1, width), dtype=torch.int32)
        mask_nan[0, :128] = -1  # block 0: all allowed
        mask_nan[0, 128:256] = 0  # block 1: all masked
        mask_nan[0, 256] = 1  # block 2: only bit 0 allowed
        logits_nan_gpu = logits_nan.cuda()
        apply_token_bitmask_inplace_triton(logits_nan_gpu, mask_nan.cuda())
        out_nan = logits_nan_gpu.cpu()
        self.assertTrue(torch.isnan(out_nan[0, 5]))
        self.assertEqual(out_nan[0, 4096 + 5].item(), float("-inf"))
        self.assertTrue(torch.isnan(out_nan[0, 8192 + 0]))
        self.assertEqual(out_nan[0, 8192 + 1].item(), float("-inf"))
        self.assertEqual(out_nan[0, vocab_size - 1].item(), float("-inf"))

        # Non-contiguous logits and bitmask slices + int64 indices fallback.
        full_parent = torch.randn((16, 257), dtype=torch.float16, device="cuda")
        sliced_full = full_parent[::2].clone()
        sliced_compact = full_parent[::2].clone()
        width = (257 + 31) // 32
        active_rows = [1, 4, 7]
        full_mask = torch.full((8, width), -1, dtype=torch.int32, device="cuda")
        compact_parent = torch.randint(
            -(2**31), 2**31 - 1, (6, width + 7), dtype=torch.int32, device="cuda"
        )
        compact_mask = compact_parent[::2, :width]
        self.assertGreater(compact_mask.stride(0), width)
        for ci, r in enumerate(active_rows):
            full_mask[r] = compact_mask[ci]
        apply_token_bitmask_inplace_triton(sliced_full, full_mask)
        apply_token_bitmask_inplace_triton(
            sliced_compact,
            compact_mask,
            indices=torch.tensor(active_rows, dtype=torch.int64, device="cuda"),
            compact_bitmask=True,
        )
        self.assertTrue(torch.equal(sliced_compact, sliced_full))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_build_grammar_mask_cuda_compact_and_full_pool_parity(self):
        if is_hip():
            self.skipTest("compact Triton bitmask is not enabled on HIP")
        reset_context()
        vocab_size = 257
        regex_g = self.backend.dispatch_regex(r"[ab][0-9]+")
        # Structural tag outside trigger accepts ALL tokens (fill returns False),
        # exercising no-reset overwrite safety on dirty pooled slots.
        all_accept_g = self.backend.dispatch_structural_tag(
            json.dumps(
                {
                    "type": "structural_tag",
                    "format": {
                        "type": "triggered_tags",
                        "triggers": ["<tool>"],
                        "tags": [
                            {
                                "begin": "<tool>",
                                "content": {
                                    "type": "json_schema",
                                    "json_schema": {"type": "object"},
                                },
                                "end": "</tool>",
                            }
                        ],
                        "at_least_one": False,
                        "stop_after_first": False,
                    },
                }
            )
        )
        gen = torch.Generator(device="cpu").manual_seed(123)

        # 1. Mixed batch: compact pooled mask + exact parity with CPU reference.
        g1 = regex_g.copy()
        g2 = regex_g.copy()
        g2.accept_token(ord("a"))
        g3 = all_accept_g.copy()
        finished = regex_g.copy()
        finished.finished = True
        terminated = self.backend.dispatch_regex(r"x")
        terminated.accept_token(ord("x"))
        terminated.accept_token(256)

        grammars = [None, g1, finished, g2, terminated, None, g3, None]
        mask = build_grammar_mask(grammars, vocab_size=vocab_size, device="cuda")
        self.assertIsNotNone(mask)
        self.assertIsNotNone(mask.row_indices)
        self.assertEqual(mask.vocab_mask.shape[0], 3)
        self.assertEqual(mask.row_indices.tolist(), [1, 3, 6])

        logits_base = torch.randn((len(grammars), vocab_size), generator=gen).half()
        logits_gpu = logits_base.cuda()
        mask.apply(logits_gpu)

        ref_mask_cpu = g1.allocate_vocab_mask(vocab_size, len(grammars), "cpu")
        for r, g in enumerate(grammars):
            if g and not g.finished and not g.is_terminated():
                g.fill_vocab_mask(ref_mask_cpu, r)
        logits_ref = logits_base.clone()
        _apply_cpu_reference_bitmask(logits_ref, ref_mask_cpu)
        self.assertTrue(torch.equal(logits_gpu.cpu(), logits_ref))

        # 2. Full batch: full pooled mask (row_indices is None) + parity,
        #    including all-accept structural_tag overwriting dirty pooled slots.
        full_grammars = [
            all_accept_g.copy() if idx % 5 == 0 else regex_g.copy() for idx in range(20)
        ]
        for idx, g in enumerate(full_grammars):
            if idx % 5 != 0 and idx % 2 == 1:
                g.accept_token(ord("a"))
        full_mask = build_grammar_mask(
            full_grammars, vocab_size=vocab_size, device="cuda"
        )
        self.assertIsNotNone(full_mask)
        self.assertIsNone(full_mask.row_indices)
        self.assertEqual(full_mask.vocab_mask.shape[0], 20)

        logits_full_base = torch.randn((20, vocab_size), generator=gen).half()
        logits_full_gpu = logits_full_base.cuda()
        full_mask.apply(logits_full_gpu)

        ref_full_cpu = regex_g.allocate_vocab_mask(vocab_size, 20, "cpu")
        for r, g in enumerate(full_grammars):
            g.fill_vocab_mask(ref_full_cpu, r)
        logits_full_ref = logits_full_base.clone()
        _apply_cpu_reference_bitmask(logits_full_ref, ref_full_cpu)
        self.assertTrue(torch.equal(logits_full_gpu.cpu(), logits_full_ref))

        # 3. Repeated pool rotation across 24 steps with mutating grammar states,
        #    including dirty slots followed by all-accept structural_tag & unfiltered
        #    ReasonerGrammarObject; verify pointer reuse & zero stale bits.
        seen_ptrs = set()
        step_grammars = [regex_g.copy() for _ in range(8)]
        unfiltered_reasoner = ReasonerGrammarObject(
            regex_g.copy(),
            think_end_ids=[255],
            enable_token_filter=False,
        )
        unfiltered_reasoner.maybe_init_reasoning(True)
        for step in range(24):
            mixed = [None] * 16
            active_count = (step % 7) + 1
            for j in range(active_count):
                if j == 0 and step % 4 == 1:
                    g = all_accept_g.copy()
                elif j == 0 and step % 4 == 2:
                    g = unfiltered_reasoner.copy()
                else:
                    g = step_grammars[j]
                    if step % 3 == 0:
                        g = regex_g.copy()
                        step_grammars[j] = g
                    elif len(g.accepted_tokens) == 0:
                        g.accept_token(ord("a") if j % 2 == 0 else ord("b"))
                    else:
                        g.accept_token(ord(str((step + j) % 10)))
                mixed[j * 2 + (step % 2)] = g

            m = build_grammar_mask(mixed, vocab_size=vocab_size, device="cuda")
            self.assertIsNotNone(m)
            if step >= _POOL_SLOTS:
                self.assertIn(m.vocab_mask.data_ptr(), seen_ptrs)
            seen_ptrs.add(m.vocab_mask.data_ptr())

            logits_step = torch.randn((16, vocab_size), generator=gen).half()
            logits_step_gpu = logits_step.cuda()
            m.apply(logits_step_gpu)

            ref_step_mask = regex_g.allocate_vocab_mask(vocab_size, 16, "cpu")
            for r, g in enumerate(mixed):
                if g is not None:
                    g.fill_vocab_mask(ref_step_mask, r)
            logits_step_ref = logits_step.clone()
            _apply_cpu_reference_bitmask(logits_step_ref, ref_step_mask)
            self.assertTrue(
                torch.equal(logits_step_gpu.cpu(), logits_step_ref),
                f"Pool rotation mismatch at step {step}",
            )

        # 4. Cross-stream safety check: alternating CUDA streams across steps.
        stream_a = torch.cuda.Stream()
        stream_b = torch.cuda.Stream()
        for step in range(12):
            stream = stream_a if step % 2 == 0 else stream_b
            g_a = regex_g.copy()
            if step % 2 == 1:
                g_a.accept_token(ord("a"))
            mixed = [None, g_a, None, regex_g.copy()]
            logits_s = torch.randn((4, vocab_size), generator=gen).half()
            with torch.cuda.stream(stream):
                logits_s_gpu = logits_s.cuda(non_blocking=True)
                m = build_grammar_mask(mixed, vocab_size=vocab_size, device="cuda")
                m.apply(logits_s_gpu)
            stream.synchronize()

            ref_m = regex_g.allocate_vocab_mask(vocab_size, 4, "cpu")
            for r, g in enumerate(mixed):
                if g is not None:
                    g.fill_vocab_mask(ref_m, r)
            logits_s_ref = logits_s.clone()
            _apply_cpu_reference_bitmask(logits_s_ref, ref_m)
            self.assertTrue(torch.equal(logits_s_gpu.cpu(), logits_s_ref))

        # 5. Mixed ReasonerGrammarObject (wrapped + strict-only None) gracefully falls back.
        r_wrapped = ReasonerGrammarObject(
            regex_g.copy(),
            think_end_ids=[255],
            think_excluded_token_ids=[3, 4],
            enable_token_filter=True,
            token_filter_fn=self.backend.set_token_filter,
        )
        r_wrapped.maybe_init_reasoning(True)
        r_strict = ReasonerGrammarObject(
            None,
            think_end_ids=[255],
            think_excluded_token_ids=[5, 6],
            enable_token_filter=True,
            token_filter_fn=self.backend.set_token_filter,
            allocate_vocab_mask_fn=self.backend.allocate_vocab_mask,
            move_vocab_mask_fn=self.backend.move_vocab_mask,
            apply_vocab_mask_fn=self.backend.apply_vocab_mask,
        )
        r_strict.maybe_init_reasoning(True)
        mixed_reasoners = [r_wrapped, None, r_strict]
        rm = build_grammar_mask(mixed_reasoners, vocab_size=vocab_size, device="cuda")
        self.assertIsNotNone(rm)
        self.assertIsNone(rm.row_indices)
        logits_r = torch.randn((3, vocab_size), generator=gen).half()
        logits_r_gpu = logits_r.cuda()
        rm.apply(logits_r_gpu)
        ref_rm = regex_g.allocate_vocab_mask(vocab_size, 3, "cpu")
        r_wrapped.fill_vocab_mask(ref_rm, 0)
        r_strict.fill_vocab_mask(ref_rm, 2)
        logits_r_ref = logits_r.clone()
        _apply_cpu_reference_bitmask(logits_r_ref, ref_rm)
        self.assertTrue(torch.equal(logits_r_gpu.cpu(), logits_r_ref))


if __name__ == "__main__":
    unittest.main()
