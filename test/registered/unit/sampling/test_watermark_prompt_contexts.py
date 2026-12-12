import unittest
from types import SimpleNamespace

import torch

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.watermarking.config import (
    WatermarkConfigError,
    load_watermark_config,
)
from sglang.srt.sampling.watermarking.gumbel.adapter import (
    build_prefill,
    check_server_args,
)
from sglang.srt.sampling.watermarking.gumbel.detector import (
    WatermarkDetector,
    hash_context,
)
from sglang.srt.sampling.watermarking.gumbel.state import WatermarkState
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_KEY = "0123456789abcdef"
_WINDOW = 2
_VOCAB = 64


def _features(deduplicate_contexts="single_turn", max_history=8192):
    return SimpleNamespace(
        watermark_key=_KEY,
        watermark_context_window=_WINDOW,
        watermark_default_enabled=True,
        watermark_enforce_all=False,
        watermark_deduplicate_contexts=deduplicate_contexts,
        watermark_deduplicate_contexts_max_history=max_history,
    )


def _request(prompt_ids):
    return SimpleNamespace(
        retracted_stain=False,
        origin_input_ids=list(prompt_ids),
        output_ids=[],
        sampling_params=SimpleNamespace(watermark=None, top_k=64),
        extend_is_final=True,
        get_fill_ids=lambda: list(prompt_ids),
    )


def _sampling_info():
    return SimpleNamespace(
        temperatures=torch.ones((1, 1)),
        top_ks=torch.tensor([64], dtype=torch.int32),
        top_ps=torch.ones(1),
        min_ps=torch.zeros(1),
        facts=SamplingFacts(max_top_k=64),
    )


def _force_after_prompt(prompt_ids, *, prompt_history):
    """Seed a state from the prompt, force one step, return the new logits."""
    state = WatermarkState(
        max_num_reqs=2,
        context_window=_WINDOW,
        max_contexts_per_req=8,
        device="cpu",
        prompt_history=prompt_history,
    )
    features = _features(
        "all" if prompt_history else "single_turn", prompt_history or 1
    )
    prefill = build_prefill(None, [_request(prompt_ids)], 1, features=features)
    req_pool_indices = torch.tensor([1], dtype=torch.int32)
    state.init_from_prompt(
        req_pool_indices,
        prefill.prompt_tails,
        prefill.histories,
        prefill.prompt_context_ids,
        prefill.prompt_context_windows,
    )
    logits = torch.zeros((1, _VOCAB))
    state.force(
        logits,
        req_pool_indices,
        _sampling_info(),
        torch.tensor([0x0123456789ABCDEF], dtype=torch.int64),
        torch.tensor([_WINDOW], dtype=torch.int32),
        torch.tensor([True]),
    )
    return state, logits


class TestWatermarkConfigDeduplicateContexts(CustomTestCase):
    def test_accepts_gumbel_fields(self):
        config = load_watermark_config(
            '{"key": "ab", "deduplicate_contexts": "all", '
            '"deduplicate_contexts_max_history": 16384}',
            algorithm="gumbel",
        )
        self.assertEqual(config.deduplicate_contexts, "all")
        self.assertEqual(config.deduplicate_contexts_max_history, 16384)

    def test_defaults_are_left_unset(self):
        config = load_watermark_config('{"key": "ab"}', algorithm="gumbel")
        self.assertIsNone(config.deduplicate_contexts)
        self.assertIsNone(config.deduplicate_contexts_max_history)

    def test_rejects_invalid_values(self):
        for body in (
            '{"deduplicate_contexts": "none"}',
            '{"deduplicate_contexts": true}',
            '{"deduplicate_contexts_max_history": 0}',
            '{"deduplicate_contexts_max_history": 65537}',
            '{"deduplicate_contexts_max_history": true}',
            '{"deduplicate_contexts_max_history": 1.5}',
        ):
            with self.subTest(body=body), self.assertRaises(WatermarkConfigError):
                load_watermark_config(body, algorithm="gumbel")

    def test_synthid_rejects_the_fields(self):
        with self.assertRaises(WatermarkConfigError):
            load_watermark_config(
                '{"deduplicate_contexts": "all"}', algorithm="synthid"
            )

    def test_server_args_check(self):
        def cfg(**overrides):
            fields = dict(
                watermark_key=_KEY,
                watermark_key_b=None,
                watermark_context_window=_WINDOW,
                watermark_mixing_probability=0.5,
                watermark_max_probability=1.0,
                watermark_default_enabled=False,
                watermark_enforce_all=False,
                watermark_deduplicate_contexts="single_turn",
                watermark_deduplicate_contexts_max_history=8192,
                speculative_use_rejection_sampling=False,
            )
            fields.update(overrides)
            return SimpleNamespace(**fields)

        check_server_args(cfg())
        check_server_args(cfg(watermark_deduplicate_contexts="all"))
        for overrides in (
            {"watermark_deduplicate_contexts": "none"},
            {"watermark_deduplicate_contexts_max_history": 0},
            {"watermark_deduplicate_contexts_max_history": 65537},
            {"watermark_deduplicate_contexts_max_history": True},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                check_server_args(cfg(**overrides))


class TestDetectorPromptContexts(CustomTestCase):
    # The prompt repeats the context (1, 2); the completion lands on it again.
    PROMPT = [1, 2, 3, 1, 2]
    COMPLETION = [3, 5, 1, 2, 7]

    def detect(self, **kwargs):
        detector = WatermarkDetector(_KEY, context_window=_WINDOW, **kwargs)
        return detector.detect_tokens(self.COMPLETION, prompt_token_ids=self.PROMPT)

    def test_default_scores_prompt_contexts(self):
        result = self.detect()
        self.assertEqual(result.prompt_repeated_contexts, 0)
        # (1, 2) occurs twice in the completion; the second is an in-text repeat.
        self.assertEqual(result.repeated_contexts, 1)
        self.assertEqual(result.combined.num_contexts, 4)

    def test_all_skips_contexts_that_precede_a_prompt_token(self):
        result = self.detect(deduplicate_contexts="all")
        # (1, 2) and (2, 3) precede prompt tokens 3 and 1, so all three positions
        # that land on them (twice on (1, 2)) are skipped; (3, 5) and (5, 1) score.
        self.assertEqual(result.prompt_repeated_contexts, 3)
        self.assertEqual(result.combined.num_contexts, 2)

    def test_all_matches_single_turn_without_a_prompt(self):
        detector = WatermarkDetector(_KEY, context_window=_WINDOW)
        deduplicating = WatermarkDetector(
            _KEY, context_window=_WINDOW, deduplicate_contexts="all"
        )
        tokens = [4, 5, 4, 5, 6, 7]
        self.assertEqual(
            detector.detect_tokens(tokens), deduplicating.detect_tokens(tokens)
        )

    def test_history_limit_bounds_the_prompt_search(self):
        # Only the last prompt token is searched, and (1, 2) precedes the first.
        result = self.detect(
            deduplicate_contexts="all", deduplicate_contexts_max_history=1
        )
        self.assertEqual(result.prompt_repeated_contexts, 0)

    def test_rejects_invalid_settings(self):
        with self.assertRaises(ValueError):
            WatermarkDetector(_KEY, deduplicate_contexts="none")
        with self.assertRaises(ValueError):
            WatermarkDetector(
                _KEY, deduplicate_contexts="all", deduplicate_contexts_max_history=0
            )


class TestStatePromptContexts(CustomTestCase):
    def test_single_turn_keeps_no_prompt_table(self):
        state, logits = _force_after_prompt([1, 2, 3, 1, 2], prompt_history=0)
        self.assertIsNone(state.prompt_context_hashes)
        self.assertEqual(torch.isfinite(logits).sum().item(), 1)
        self.assertEqual(state.num_watermarked_contexts[1].item(), 1)

    def test_context_seen_in_the_prompt_is_sampled_normally(self):
        # The step's context (1, 2) also precedes prompt token 3.
        state, logits = _force_after_prompt([1, 2, 3, 1, 2], prompt_history=16)
        self.assertTrue(torch.equal(logits, torch.zeros_like(logits)))
        self.assertEqual(state.num_watermarked_contexts[1].item(), 0)

    def test_new_context_is_still_watermarked(self):
        state, logits = _force_after_prompt([1, 2, 3, 4, 5], prompt_history=16)
        self.assertEqual(torch.isfinite(logits).sum().item(), 1)
        self.assertEqual(state.num_watermarked_contexts[1].item(), 1)

    def test_history_limit_drops_older_prompt_contexts(self):
        # With one prompt position searched, only the context before the last
        # prompt token (3, 1) is kept, not (1, 2).
        state, logits = _force_after_prompt([1, 2, 3, 1, 2], prompt_history=1)
        self.assertEqual(torch.isfinite(logits).sum().item(), 1)

    def test_table_holds_sorted_hashes_and_resets_per_request(self):
        state = WatermarkState(
            max_num_reqs=2,
            context_window=_WINDOW,
            max_contexts_per_req=8,
            device="cpu",
            prompt_history=8,
        )
        pool = torch.tensor([0], dtype=torch.int32)
        state.init_from_prompt(pool, [[3, 1]], None, [[1, 2, 3, 1, 2]], [_WINDOW])
        count = state.num_prompt_contexts[0].item()
        self.assertEqual(count, 3)
        row = state.prompt_context_hashes[0, :count].tolist()
        self.assertEqual(row, sorted(row))
        expected = {hash_context(context) for context in ([1, 2], [2, 3], [3, 1])}
        self.assertEqual({value % 2**32 for value in row}, expected)
        # A new request in the same slot starts empty.
        state.init_from_prompt(pool, [[3, 1]], None, [[7, 8]], [_WINDOW])
        self.assertEqual(state.num_prompt_contexts[0].item(), 0)

    def test_speculative_rows_skip_prompt_contexts(self):
        def forced_rows(prompt_history, contexts):
            state = WatermarkState(
                max_num_reqs=2,
                context_window=_WINDOW,
                max_contexts_per_req=8,
                device="cpu",
                prompt_history=prompt_history,
            )
            req_pool_indices = torch.tensor([1], dtype=torch.int32)
            state.init_from_prompt(
                req_pool_indices,
                [[3, 1]],
                None,
                [[1, 2, 3, 1, 2]] if prompt_history else None,
                [_WINDOW] if prompt_history else None,
            )
            _, selected = state.force_speculative(
                torch.zeros((len(contexts), _VOCAB)),
                req_pool_indices,
                torch.tensor(contexts, dtype=torch.int32),
                torch.full((len(contexts),), _WINDOW, dtype=torch.int32),
                _sampling_info(),
                len(contexts),
                torch.tensor([0x0123456789ABCDEF], dtype=torch.int64),
                torch.tensor([True]),
            )
            return selected.tolist()

        # Rows hold one request's draft tree: (1, 2) is in the prompt, (5, 6) is not.
        contexts = [[1, 2], [5, 6]]
        self.assertEqual(forced_rows(0, contexts), [True, True])
        self.assertEqual(forced_rows(16, contexts), [False, True])

    def test_request_without_prompt_ids_keeps_an_empty_set(self):
        state = WatermarkState(
            max_num_reqs=1,
            context_window=_WINDOW,
            max_contexts_per_req=8,
            device="cpu",
            prompt_history=8,
        )
        state.init_from_prompt(torch.tensor([0], dtype=torch.int32), [[1, 2]])
        self.assertEqual(state.num_prompt_contexts[0].item(), 0)


class TestBuildPrefillPromptContexts(CustomTestCase):
    def test_off_by_default(self):
        prefill = build_prefill(None, [_request([1, 2, 3])], 1, features=_features())
        self.assertIsNone(prefill.prompt_context_ids)
        self.assertIsNone(prefill.prompt_context_windows)

    def test_all_carries_the_prompt_tail_and_window(self):
        prefill = build_prefill(
            None,
            [_request(list(range(10)))],
            1,
            features=_features("all", max_history=4),
        )
        self.assertEqual(prefill.prompt_context_windows, [_WINDOW])
        self.assertEqual(prefill.prompt_context_ids, [[4, 5, 6, 7, 8, 9]])

    def test_rows_that_do_not_seed_carry_nothing(self):
        request = _request([1, 2, 3])
        request.extend_is_final = False
        rows = SimpleNamespace(keys=torch.zeros(1, dtype=torch.int64))
        prefill = build_prefill(
            rows, [request], 1, features=_features("all", max_history=4)
        )
        self.assertEqual(prefill.prompt_context_ids, [None])
        self.assertEqual(prefill.prompt_context_windows, [None])


if __name__ == "__main__":
    unittest.main()
