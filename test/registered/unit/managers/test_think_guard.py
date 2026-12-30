"""Unit tests for srt/managers/think_guard.py — zero-hot-path-overhead thinking loop & dynamic budget guard."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.managers import think_guard as tg

THINK_END_ID = 128822  # </think> in DeepSeek-V4 / V4.1
NEWLINE_ID = 201  # \n in DeepSeek-V4 / V4.1


class _MockReq:
    def __init__(
        self,
        *,
        rid: str = "req-0",
        max_new_tokens: int = 2048,
        require_reasoning: bool = True,
        ignore_eos: bool = False,
        custom_params: dict | None = None,
        grammar: object | None = None,
    ) -> None:
        self.rid = rid
        self.require_reasoning = require_reasoning
        self.sampling_params = SimpleNamespace(
            max_new_tokens=max_new_tokens,
            ignore_eos=ignore_eos,
            custom_params=custom_params,
        )
        self.output_ids = array("q")
        self.reasoning_tokens = 0
        self._is_reasoning_over = False
        self._think_end_match_len = 0
        self.to_finish = None
        self.grammar = grammar
        self._think_guard_pending_ids = None
        self._think_guard_fired_reason = None
        self._think_guard_end_seq = None

    def finished(self) -> bool:
        return (
            self.to_finish is not None
            or len(self.output_ids) >= self.sampling_params.max_new_tokens
        )

    def commit_tokens(
        self,
        tokens: list[int],
        think_end_ids: tuple[int, ...] = (THINK_END_ID,),
        *,
        cfg: tg.ThinkGuardConfig | None = None,
    ) -> bool:
        self.output_ids.extend(tokens)
        if not self._is_reasoning_over and self.require_reasoning:
            for pos, tok in enumerate(tokens):
                new_m, done = tg.advance_seq_match(
                    think_end_ids, self._think_end_match_len, (tok,)
                )
                self._think_end_match_len = new_m
                if done:
                    self.reasoning_tokens += pos + 1
                    self._is_reasoning_over = True
                    break
            else:
                self.reasoning_tokens += len(tokens)
        return tg.maybe_arm_think_guard(self, think_end_ids, cfg=cfg)


def _cfg(**overrides) -> tg.ThinkGuardConfig:
    base = dict(
        enabled=True,
        budget_enabled=True,
        answer_reserve_ratio=0.25,
        min_answer_tokens=512,
        hard_max_think_tokens=12000,
        newline_snap_margin=32,
        loop_enabled=True,
    )
    base.update(overrides)
    return tg.ThinkGuardConfig(**base)


class TestThinkGuard(unittest.TestCase):
    def setUp(self):
        tg.reset_think_guard_stats()

    def test_default_env_is_disabled_noop(self):
        with envs.SGLANG_THINK_GUARD_ENABLE.override(False):
            req = _MockReq(max_new_tokens=2048, require_reasoning=True)
            for _ in range(10):
                self.assertFalse(req.commit_tokens([50249, 4087, 16, 539]))
            self.assertFalse(tg.batch_has_active_think_guard([req]))

    def test_periodic_and_jittered_loops_detected_early(self):
        cfg = _cfg()
        prefix = [1001, 1002, 1003, 1004, 1005]
        pat4 = [50249, 4087, 16, 539]  # 'Need final. \n'
        self.assertIsNone(tg.detect_thinking_loop(prefix + pat4 * 5, cfg))
        self.assertEqual(
            tg.detect_thinking_loop(prefix + pat4 * 6, cfg), "loop:period=4x6"
        )

        # Single-token run must not trip period-2 before single_tok_min_count=16
        self.assertIsNone(tg.detect_thinking_loop(prefix + [NEWLINE_ID] * 15, cfg))
        self.assertEqual(
            tg.detect_thinking_loop(prefix + [NEWLINE_ID] * 16, cfg),
            "loop:period=1x16",
        )

        # Aperiodic 3-phrase telegraphic stutter caught by 4-gram collapse
        phrases = (
            [50249, 4087, 16, 539],
            [50249, 9123, 603],
            [50249, 4087, 8812, 603],
        )
        seq: list[int] = []
        state = 17
        while len(seq) < 160:
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            seq.extend(phrases[(state >> 16) % 3])
        reason = tg.detect_thinking_loop(seq[-128:], cfg)
        self.assertIsNotNone(reason)
        self.assertTrue(reason.startswith("loop:4gram_unique="))

    def test_legitimate_code_tables_and_math_never_false_trigger(self):
        cfg = _cfg()
        py_tokens = [
            tok
            for i in range(40)
            for tok in (700, 91, 5000 + i, 93, 61, 701, 91, 5000 + i, 93, 42, 702, 201)
        ]
        self.assertIsNone(tg.detect_thinking_loop(py_tokens[-256:], cfg))

        md_tokens = [900, 8001, 900, 8002, 900, 8003, 900, 201] + [
            900,
            901,
            900,
            901,
            900,
            901,
            900,
            201,
        ]
        for row in range(30):
            md_tokens.extend(
                [
                    900,
                    10000 + row * 3,
                    900,
                    10001 + row * 3,
                    900,
                    10002 + row * 3,
                    900,
                    201,
                ]
            )
        self.assertIsNone(tg.detect_thinking_loop(md_tokens[-256:], cfg))

    def test_dynamic_budget_curve_and_newline_snap(self):
        cfg = _cfg()
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(max_new_tokens=2048, custom_params=None), cfg
            ),
            1536,
        )
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(max_new_tokens=4096, custom_params=None), cfg
            ),
            3072,
        )
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(max_new_tokens=16000, custom_params=None), cfg
            ),
            12000,
        )
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(
                    max_new_tokens=16000, custom_params={"thinking_budget": 750}
                ),
                cfg,
            ),
            750,
        )

        req = _MockReq(max_new_tokens=2048, require_reasoning=True)
        for i in range(1509):
            self.assertFalse(req.commit_tokens([10000 + i], cfg=cfg))
        self.assertTrue(req.commit_tokens([NEWLINE_ID], cfg=cfg))
        self.assertEqual(req._think_guard_pending_ids, [THINK_END_ID])

    def test_overlap_single_step_forcing_and_natural_close_cancel(self):
        cfg = _cfg()
        think_end = 60
        stride = 6
        vocab = 128

        # 1. Normal overlap forcing consumes pending close IDs at launch (no double emit)
        req1 = _MockReq(max_new_tokens=128, require_reasoning=True)
        self.assertTrue(
            req1.commit_tokens(list(range(200, 264)), (think_end,), cfg=cfg)
        )
        cand1 = torch.tensor([[10, 11, 12, 13, 14, 15]], dtype=torch.int64)
        logits1 = torch.zeros((stride, vocab), dtype=torch.float32)
        self.assertEqual(
            tg.apply_think_guard_to_verify_logits(
                [req1],
                cand1,
                logits1,
                stride=stride,
                barrier=lambda: {req1: [11, 12]},
            ),
            1,
        )
        self.assertFalse(tg.batch_has_active_think_guard([req1]))
        self.assertEqual(
            torch.isfinite(logits1[0]).nonzero().flatten().tolist(), [think_end]
        )

        # 2. If overlap-in-flight step naturally emitted think_end, forcing is cancelled
        req2 = _MockReq(max_new_tokens=128, require_reasoning=True)
        self.assertTrue(
            req2.commit_tokens(list(range(200, 264)), (think_end,), cfg=cfg)
        )
        orig_logits = torch.randn((stride, vocab), dtype=torch.float32)
        logits2 = orig_logits.clone()
        self.assertEqual(
            tg.apply_think_guard_to_verify_logits(
                [req2],
                cand1,
                logits2,
                stride=stride,
                barrier=lambda: {req2: [11, think_end, 20]},
            ),
            0,
        )
        self.assertTrue(torch.equal(logits2, orig_logits))
        self.assertFalse(tg.batch_has_active_think_guard([req2]))


if __name__ == "__main__":
    unittest.main()
