"""Invariants for ThinkGuard reasoning budget clamping, periodic/4-gram loop closure,
overlap KMP state derivation, and block/tree verify logit forcing."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.managers import think_guard as tg
from sglang.srt.managers.req_types import InitialReasoningState
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
    update_req_reasoning_tokens,
)
from sglang.srt.sampling.sampling_params import REQUEST_REASONING_END_TOKEN_IDS_KEY
from sglang.srt.utils.token_sequence_matcher import TokenSequenceMatcher

THINK_END_ID = 128822
NEWLINE_ID = 201


class _MockReq:
    def __init__(
        self,
        *,
        rid: str = "req-0",
        max_new_tokens: int = 2048,
        require_reasoning: bool = True,
        ignore_eos: bool = False,
        ignore_stop_in_reasoning: bool = True,
        custom_params: dict | None = None,
        grammar: object | None = None,
    ) -> None:
        self.rid = rid
        self.require_reasoning = require_reasoning
        self.initial_reasoning_state = (
            InitialReasoningState.OPEN
            if require_reasoning
            else InitialReasoningState.CLOSED
        )
        self.sampling_params = SimpleNamespace(
            max_new_tokens=max_new_tokens,
            ignore_eos=ignore_eos,
            ignore_stop_in_reasoning=ignore_stop_in_reasoning,
            stop_strs=None,
            stop_regex_strs=None,
            custom_params=custom_params,
        )
        self.output_ids = array("q")
        self.reasoning_tokens = 0
        self._is_reasoning_over = False
        self._reasoning_end_idx = 0
        self._think_end_matcher = None
        self._think_end_match_len = 0
        self._think_implicit_end_matchers = None
        self._think_implicit_end_match_lens = None
        self._think_start_match_len = 0
        self.to_finish = None
        self.grammar = grammar

    def finished(self) -> bool:
        return (
            self.to_finish is not None
            or len(self.output_ids) >= self.sampling_params.max_new_tokens
        )

    def mark_reasoning_over(self, reasoning_end_idx: int) -> None:
        self._is_reasoning_over = True
        self._reasoning_end_idx = reasoning_end_idx

    def update_reasoning_tokens(
        self,
        token_id,
        think_end_ids,
        think_end_lookahead_id=None,
        think_implicit_end_ids=None,
    ) -> None:
        tokens = token_id if isinstance(token_id, list) else [token_id]
        if self._think_end_matcher is None:
            self._think_end_matcher = TokenSequenceMatcher(think_end_ids)
        for pos, tok in enumerate(tokens):
            new_m = self._think_end_matcher.advance(self._think_end_match_len, int(tok))
            self._think_end_match_len = new_m
            if new_m >= len(self._think_end_matcher):
                self.reasoning_tokens += pos + 1
                self._is_reasoning_over = True
                break
        else:
            self.reasoning_tokens += len(tokens)

    def commit_tokens(
        self,
        tokens: list[int],
        think_end_ids: tuple[int, ...] = (THINK_END_ID,),
        *,
        cfg: tg.ThinkGuardConfig | None = None,
    ) -> bool:
        self.output_ids.extend(tokens)
        if not self._is_reasoning_over and self.require_reasoning:
            self.update_reasoning_tokens(tokens, think_end_ids)
        return tg.maybe_arm_think_guard(self, think_end_ids, cfg=cfg)


def _cfg(**overrides) -> tg.ThinkGuardConfig:
    base = dict(
        enabled=True,
        budget_enabled=True,
        answer_reserve_ratio=0.25,
        min_answer_tokens=512,
        hard_max_think_tokens=0,
        global_max_think_tokens=-1,
        newline_snap_margin=32,
        loop_enabled=True,
    )
    base.update(overrides)
    return tg.ThinkGuardConfig(**base)


class TestThinkGuard(unittest.TestCase):
    def setUp(self):
        tg.reset_think_guard_stats()

    def test_default_env_is_disabled_and_config_cache_is_coherent(self):
        with envs.SGLANG_THINK_GUARD_ENABLE.override(False):
            cfg1 = tg.get_think_guard_config()
            cfg2 = tg.get_think_guard_config()
            self.assertIs(cfg1, cfg2)
            self.assertFalse(cfg1.enabled)
            req = _MockReq(max_new_tokens=2048, require_reasoning=True)
            for _ in range(10):
                self.assertFalse(req.commit_tokens([50249, 4087, 16, 539]))
            self.assertFalse(tg.batch_has_active_think_guard([req]))

        with envs.SGLANG_THINK_GUARD_ENABLE.override(True):
            cfg3 = tg.get_think_guard_config()
            self.assertTrue(cfg3.enabled)
            self.assertIsNot(cfg1, cfg3)

    def test_periodic_and_jittered_loops_and_long_number_zero_safety(self):
        cfg = _cfg()
        prefix = [1001, 1002, 1003, 1004, 1005]
        pat4 = [50249, 4087, 16, 539]  # 'Need final. \n'
        self.assertIsNone(tg.detect_thinking_loop(prefix + pat4 * 5, cfg))
        self.assertEqual(
            tg.detect_thinking_loop(prefix + pat4 * 6, cfg), "loop:period=4x6"
        )

        # Long decimal zero-runs (e.g. 24 consecutive '0' digit tokens) or 31 repeats must not false-trigger
        self.assertIsNone(tg.detect_thinking_loop(prefix + [48] * 24, cfg))
        self.assertIsNone(tg.detect_thinking_loop(prefix + [NEWLINE_ID] * 31, cfg))
        self.assertEqual(
            tg.detect_thinking_loop(prefix + [NEWLINE_ID] * 32, cfg),
            "loop:period=1x32",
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

        # Repetitive Python arrays & Markdown tables never false-trigger
        py_tokens = [
            tok
            for i in range(40)
            for tok in (700, 91, 5000 + i, 93, 61, 701, 91, 5000 + i, 93, 42, 702, 201)
        ]
        self.assertIsNone(tg.detect_thinking_loop(py_tokens[-256:], cfg))

    def test_dynamic_budget_curve_no_silent_12k_cap_and_global_max_think_tokens(self):
        cfg = _cfg()
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(max_new_tokens=2048, custom_params=None), cfg
            ),
            1536,
        )
        # Default hard_max_think_tokens=0 scales proportionally without silently truncating at 12000
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(max_new_tokens=65536, custom_params=None), cfg
            ),
            49152,
        )
        # Honors SGLANG_MAX_THINK_TOKENS (>= 0, including 0) and SGLANG_THINK_MAX_TOKENS (> 0)
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(max_new_tokens=65536, custom_params=None),
                _cfg(global_max_think_tokens=4000),
            ),
            4000,
        )
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(max_new_tokens=2048, custom_params=None),
                _cfg(global_max_think_tokens=0),
            ),
            0,
        )
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(max_new_tokens=65536, custom_params=None),
                _cfg(hard_max_think_tokens=12000),
            ),
            12000,
        )
        # Per-request custom_params override can tighten the budget, or expand it when no
        # operator server hard cap is set, while never bypassing an operator hard cap.
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(
                    max_new_tokens=16000, custom_params={"thinking_budget": 750}
                ),
                _cfg(hard_max_think_tokens=12000),
            ),
            750,
        )
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(
                    max_new_tokens=16000, custom_params={"thinking_budget": 50000}
                ),
                _cfg(global_max_think_tokens=4000),
            ),
            4000,
        )
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(
                    max_new_tokens=16000, custom_params={"thinking_budget": 50000}
                ),
                _cfg(hard_max_think_tokens=12000),
            ),
            12000,
        )
        self.assertEqual(
            tg.compute_effective_think_budget(
                SimpleNamespace(
                    max_new_tokens=16000, custom_params={"thinking_budget": 50000}
                ),
                cfg,
            ),
            50000,
        )

        req = _MockReq(max_new_tokens=2048, require_reasoning=True)
        for i in range(1509):
            self.assertFalse(req.commit_tokens([10000 + i], cfg=cfg))
        self.assertTrue(req.commit_tokens([NEWLINE_ID], cfg=cfg))
        self.assertTrue(tg.is_req_think_guard_active(req))

    def test_uno_bypass_and_decode_row_mismatch_recovery(self):
        cfg = _cfg()
        req_uno = _MockReq(max_new_tokens=128, require_reasoning=True)
        req_uno.output_ids.extend(range(100, 170))
        req_uno.reasoning_tokens = 70
        self.assertFalse(
            tg.maybe_arm_think_guard(
                req_uno,
                (THINK_END_ID,),
                spec_supports_logit_edits=False,
                cfg=cfg,
            )
        )
        self.assertFalse(tg.batch_has_active_think_guard([req_uno]))

        # Row mismatch in decode clears armed state instead of leaving batch permanently slow
        req_dec = _MockReq(max_new_tokens=128, require_reasoning=True)
        self.assertTrue(req_dec.commit_tokens(list(range(100, 165)), cfg=cfg))
        self.assertTrue(tg.batch_has_active_think_guard([req_dec]))
        bad_logits = torch.zeros((2, 64), dtype=torch.float32)
        self.assertEqual(tg.apply_think_guard_to_decode_logits([req_dec], bad_logits), 0)
        self.assertFalse(tg.batch_has_active_think_guard([req_dec]))

    def test_preview_stop_search_never_leaks_and_selectable_end_ids_preserved(self):
        model_cfg = SimpleNamespace(
            think_end_ids=[800],
            think_start_ids=None,
            self_opened_think_start_ids=None,
            think_end_lookahead_id=None,
            think_implicit_end_ids=None,
            request_selectable_think_end_id_sequences=[[800], [901, 902]],
        )
        with envs.SGLANG_THINK_GUARD_ENABLE.override(True):
            # 1. Calling update_req_reasoning_tokens directly (as _preview_stop_search_start_idx does)
            #    must NEVER arm ThinkGuard or increment stats!
            req_prev = _MockReq(
                max_new_tokens=128,
                require_reasoning=True,
                custom_params={REQUEST_REASONING_END_TOKEN_IDS_KEY: [901, 902]},
            )
            req_prev.output_ids.extend(range(200, 270))
            update_req_reasoning_tokens(req_prev, list(range(200, 270)), model_cfg)
            self.assertFalse(tg.batch_has_active_think_guard([req_prev]))
            self.assertEqual(tg.get_think_guard_stats()["armed_total"], 0)

            # 2. SchedulerBatchResultProcessor._maybe_update_reasoning_tokens preserves
            #    per-request [901, 902] across multiple steps (not falling back to [800])!
            brp = SimpleNamespace(
                model_config=model_cfg,
                spec_worker=None,
            )
            req_sel = _MockReq(
                max_new_tokens=128,
                require_reasoning=True,
                custom_params={REQUEST_REASONING_END_TOKEN_IDS_KEY: [901, 902]},
            )
            for step in range(65):
                tok = 300 + step
                req_sel.output_ids.append(tok)
                SchedulerBatchResultProcessor._maybe_update_reasoning_tokens(
                    brp, req_sel, tok
                )
            self.assertTrue(tg.batch_has_active_think_guard([req_sel]))
            self.assertEqual(req_sel._think_guard_end_seq, (901, 902))

            # 3. A BaseSpecWorker subclass declaring supports_logit_edits=False skips arming
            #    so unsupported speculative verify loops never latch facts.think_guard=True.
            from sglang.srt.speculative.base_spec_worker import BaseSpecWorker

            class _UnsupportedEditSpecWorker(BaseSpecWorker):
                supports_logit_edits = False

                def forward_batch_generation(self, *args, **kwargs):
                    raise NotImplementedError

                def cuda_graph_runners(self):
                    return []

            brp_uno = SimpleNamespace(
                model_config=model_cfg, spec_worker=_UnsupportedEditSpecWorker()
            )
            req_u = _MockReq(max_new_tokens=128, require_reasoning=True)
            for step in range(70):
                tok = 400 + step
                req_u.output_ids.append(tok)
                SchedulerBatchResultProcessor._maybe_update_reasoning_tokens(
                    brp_uno, req_u, tok
                )
            self.assertFalse(tg.batch_has_active_think_guard([req_u]))

    def test_self_overlapping_multi_token_end_seq_under_overlap(self):
        """Self-overlapping end_seq=(10, 10, 20) ('[a, a, b]') must never skip the second 'a'."""
        cfg = _cfg()
        end_seq = (10, 10, 20)
        vocab = 64

        req = _MockReq(max_new_tokens=128, require_reasoning=True)
        self.assertTrue(req.commit_tokens(list(range(200, 264)), end_seq, cfg=cfg))

        # Step t is in flight emitting [88]; Step t+1 launches decode -> forces first 10
        logits1 = torch.zeros((1, vocab), dtype=torch.float32)
        self.assertEqual(
            tg.apply_think_guard_to_decode_logits(
                [req], logits1, pending_output_ids={req: [88]}
            ),
            1,
        )
        self.assertEqual(int(logits1[0].argmax().item()), 10)
        self.assertTrue(tg.batch_has_active_think_guard([req]))

        # Step t retires ([88], committed_matched still 0); Step t+1 ([10]) is now in flight!
        # Step t+2 launches -> must derive cur_matched=1 and force the SECOND 10 (NOT 20!)
        req.commit_tokens([88], end_seq, cfg=cfg)
        logits2 = torch.zeros((1, vocab), dtype=torch.float32)
        self.assertEqual(
            tg.apply_think_guard_to_decode_logits(
                [req], logits2, pending_output_ids={req: [10]}
            ),
            1,
        )
        self.assertEqual(int(logits2[0].argmax().item()), 10)
        self.assertTrue(tg.batch_has_active_think_guard([req]))

        # Step t+1 retires ([10], committed_matched becomes 1); Step t+2 ([10]) is in flight!
        # Step t+3 launches -> derives cur_matched=2, forces 20, and disarms!
        req.commit_tokens([10], end_seq, cfg=cfg)
        logits3 = torch.zeros((1, vocab), dtype=torch.float32)
        self.assertEqual(
            tg.apply_think_guard_to_decode_logits(
                [req], logits3, pending_output_ids={req: [10]}
            ),
            1,
        )
        self.assertEqual(int(logits3[0].argmax().item()), 20)
        self.assertFalse(tg.batch_has_active_think_guard([req]))

        # If in-flight step already naturally completed end_seq, forcing is cancelled
        req2 = _MockReq(max_new_tokens=128, require_reasoning=True)
        self.assertTrue(req2.commit_tokens(list(range(200, 264)), (60,), cfg=cfg))
        orig = torch.randn((1, vocab), dtype=torch.float32)
        copy_logits = orig.clone()
        self.assertEqual(
            tg.apply_think_guard_to_decode_logits(
                [req2], copy_logits, pending_output_ids={req2: [11, 60, 22]}
            ),
            0,
        )
        self.assertTrue(torch.equal(copy_logits, orig))
        self.assertFalse(tg.batch_has_active_think_guard([req2]))

    def test_verify_step_block_tree_and_stage_order_before_sanitize(self):
        from sglang.srt.sampling.custom_logit_processor import (
            CustomLogitProcessor,
        )
        from sglang.srt.sampling.sampling_batch_info import (
            ProcessorRows,
            SamplingFacts,
        )
        from sglang.srt.sampling.sampling_pipeline import (
            VerifyStep,
            _adjust_after_watermark,
        )
        from sglang.srt.sampling.verify_rows import VerifyRows

        cfg = _cfg()
        vocab = 128
        width = 6

        self.assertFalse(SamplingFacts(think_guard=False).edits_logits)
        self.assertTrue(SamplingFacts(think_guard=True).edits_logits)

        class _FakeForwardMode:
            def is_idle(self) -> bool:
                return False

        class _FakeLogitsOutput:
            def __init__(self, logits: torch.Tensor):
                self.next_token_logits = logits
                self.gathered = 0

            def gather_vocab_shard(self) -> torch.Tensor:
                self.gathered += 1
                return self.next_token_logits

        def _greedy_tree_walk(
            draft: torch.Tensor,
            child: torch.Tensor,
            sib: torch.Tensor,
            logits_flat: torch.Tensor,
        ) -> list[int]:
            preds = logits_flat.view(1, width, -1).argmax(dim=-1)
            emitted: list[int] = []
            cur = 0
            while True:
                p_tok = int(preds[0, cur].item())
                emitted.append(p_tok)
                c = int(child[0, cur].item())
                matched = -1
                while c >= 0:
                    if int(draft[0, c].item()) == p_tok:
                        matched = c
                        break
                    c = int(sib[0, c].item())
                if matched < 0:
                    break
                cur = matched
            return emitted

        # 1. Block VerifyStep (DSPARK / DFLASH / DFLY)
        req_blk = _MockReq(max_new_tokens=128, require_reasoning=True)
        self.assertTrue(
            req_blk.commit_tokens(list(range(101, 165)), (55,), cfg=cfg)
        )
        batch_blk = SimpleNamespace(
            reqs=[req_blk],
            forward_mode=_FakeForwardMode(),
            return_logprob=False,
            sampling_info=SimpleNamespace(
                facts=SamplingFacts(think_guard=True),
                vocab_size=vocab,
                penalties=None,
                logit_bias=None,
                grammars=None,
                custom_logit_processors=None,
                custom_params=None,
            ),
        )
        rows_blk = VerifyRows.block(
            torch.tensor([[9, 55, 21, 55, 22, 23]], dtype=torch.int64)
        )
        step_blk = VerifyStep(batch=batch_blk, rows=rows_blk, watermark=None)
        self.assertFalse(step_blk.needs_host_tree)

        logits_blk = torch.full((width, vocab), -4.0, dtype=torch.float32)
        logits_blk[0, 12] = 9.0
        logits_blk[1, 21] = 8.0
        logits_blk[2, 55] = 11.0
        logits_blk[2, 22] = 7.0
        lo_blk = _FakeLogitsOutput(logits_blk)
        barrier_calls = 0

        def _barrier():
            nonlocal barrier_calls
            barrier_calls += 1
            return {req_blk: [11, 12]}

        adj_blk, _ = step_blk.adjust(lo_blk, host_tree=None, barrier=_barrier)
        self.assertEqual(lo_blk.gathered, 1)
        self.assertEqual(barrier_calls, 1)
        self.assertEqual(int(adj_blk[0].argmax().item()), 55)
        self.assertEqual(int(adj_blk[2].argmax().item()), 22)
        self.assertFalse(tg.batch_has_active_think_guard([req_blk]))

        # 2. Tree VerifyStep (EAGLE / NEXTN / NGRAM) multi-token close + descendant duplicate mask
        req_tree = _MockReq(max_new_tokens=128, require_reasoning=True)
        self.assertTrue(
            req_tree.commit_tokens(list(range(101, 165)), (30, 31, 32), cfg=cfg)
        )
        batch_tree = SimpleNamespace(
            reqs=[req_tree],
            forward_mode=_FakeForwardMode(),
            return_logprob=False,
            sampling_info=SimpleNamespace(
                facts=SamplingFacts(think_guard=True),
                vocab_size=vocab,
                penalties=None,
                logit_bias=None,
                grammars=None,
                custom_logit_processors=None,
                custom_params=None,
            ),
        )
        tree_in = SimpleNamespace(
            draft_token=torch.tensor([9, 90, 30, 31, 32, 32], dtype=torch.int64),
            draft_token_num=width,
            positions=None,
            retrieve_next_token=torch.tensor(
                [[1, -1, 3, 4, 5, -1]], dtype=torch.int64
            ),
            retrieve_next_sibling=torch.tensor(
                [[-1, 2, -1, -1, -1, -1]], dtype=torch.int64
            ),
            custom_mask=torch.zeros((1,), dtype=torch.bool),
        )
        rows_tree = VerifyRows.tree(tree_in, full_mask=False)
        step_tree = VerifyStep(batch=batch_tree, rows=rows_tree, watermark=None)
        self.assertFalse(step_tree.needs_host_tree)

        logits_tree = torch.full((width, vocab), -4.0, dtype=torch.float32)
        logits_tree[4, 32] = 12.0
        logits_tree[4, 77] = 6.0
        lo_tree = _FakeLogitsOutput(logits_tree)
        adj_tree, _ = step_tree.adjust(lo_tree, host_tree=None, barrier=None)
        self.assertEqual(
            _greedy_tree_walk(
                rows_tree.draft_tokens,
                rows_tree.next_child,
                rows_tree.next_sibling,
                adj_tree,
            ),
            [30, 31, 32, 77],
        )
        self.assertFalse(tg.batch_has_active_think_guard([req_tree]))

        # 3. Stage ordering: CustomLogitProcessor runs BEFORE ThinkGuard, and _sanitize_stage runs LAST
        class _HostileClp(CustomLogitProcessor):
            def __call__(self, logits, custom_param_list):
                logits[:, 55] = -float("inf")
                logits[:, 10] = float("nan")
                return logits

        req_ord = _MockReq(max_new_tokens=128, require_reasoning=True)
        self.assertTrue(
            req_ord.commit_tokens(list(range(101, 165)), (55,), cfg=cfg)
        )
        s_info = SimpleNamespace(
            facts=SamplingFacts(
                custom_logit_processor=True, think_guard=True, sanitize=True
            ),
            custom_logit_processors=[
                ProcessorRows(
                    processor=_HostileClp(),
                    rows_host=[0],
                    rows=torch.tensor([0], dtype=torch.long),
                )
            ],
            custom_params=[{}],
        )
        dec_logits = torch.zeros((1, vocab), dtype=torch.float32)
        with envs.SGLANG_SANITIZE_NAN_LOGITS.override(True):
            _adjust_after_watermark(
                dec_logits,
                s_info,
                uncommitted_output_ids=[[]],
                reqs=[req_ord],
            )
        self.assertFalse(torch.isnan(dec_logits).any())
        self.assertEqual(int(dec_logits[0].argmax().item()), 55)

        # 4. Kimi DFlash RoundVerify & DFlashBinding.bind_verify barrier wiring
        from sglang.srt.kernel_plugins.nvidia.kimi_k31_dflash_binding import (
            DFlashBinding,
            RoundVerify,
        )

        req_rv = _MockReq(max_new_tokens=128, require_reasoning=True)
        self.assertTrue(
            req_rv.commit_tokens(list(range(101, 165)), (55,), cfg=cfg)
        )
        batch_rv = SimpleNamespace(
            reqs=[req_rv],
            forward_mode=_FakeForwardMode(),
            return_logprob=False,
            sampling_info=SimpleNamespace(
                facts=SamplingFacts(think_guard=True),
                vocab_size=vocab,
                penalties=None,
                logit_bias=None,
                grammars=None,
                custom_logit_processors=None,
                custom_params=None,
            ),
        )
        rv_barrier_calls = 0

        def _rv_barrier():
            nonlocal rv_barrier_calls
            rv_barrier_calls += 1
            return {req_rv: [19]}

        fake_pipeline = SimpleNamespace(
            bind_verify=lambda b, rows: VerifyStep(batch=b, rows=rows, watermark=None)
        )
        fake_dflash_worker = SimpleNamespace(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(sampling_pipeline=fake_pipeline),
                sampling_barrier=_rv_barrier,
            )
        )
        binding = DFlashBinding(fake_dflash_worker, frozenset())
        round_verify = binding.bind_verify(
            batch_rv,
            torch.tensor([[9, 55, 21, 55, 22, 23]], dtype=torch.int64),
            torch.arange(width, dtype=torch.int64).unsqueeze(0),
        )
        self.assertIsInstance(round_verify, RoundVerify)
        lo_rv = _FakeLogitsOutput(torch.full((width, vocab), -3.0, dtype=torch.float32))
        adj_rv, _ = round_verify.adjust(lo_rv)
        self.assertEqual(rv_barrier_calls, 1)
        self.assertEqual(int(adj_rv[0].argmax().item()), 55)
        self.assertFalse(tg.batch_has_active_think_guard([req_rv]))

        # Default barrier=None constructor also works cleanly
        req_rv2 = _MockReq(max_new_tokens=128, require_reasoning=True)
        self.assertTrue(
            req_rv2.commit_tokens(list(range(101, 165)), (61,), cfg=cfg)
        )
        batch_rv2 = SimpleNamespace(
            reqs=[req_rv2],
            forward_mode=_FakeForwardMode(),
            return_logprob=False,
            sampling_info=SimpleNamespace(
                facts=SamplingFacts(think_guard=True),
                vocab_size=vocab,
                penalties=None,
                logit_bias=None,
                grammars=None,
                custom_logit_processors=None,
                custom_params=None,
            ),
        )
        rv_default = RoundVerify(
            VerifyStep(batch=batch_rv2, rows=rows_blk, watermark=None)
        )
        adj_rv2, _ = rv_default.adjust(
            _FakeLogitsOutput(torch.full((width, vocab), -2.0, dtype=torch.float32))
        )
        self.assertEqual(int(adj_rv2[0].argmax().item()), 61)
        self.assertFalse(tg.batch_has_active_think_guard([req_rv2]))


if __name__ == "__main__":
    unittest.main()
