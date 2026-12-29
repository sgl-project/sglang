import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.custom_logit_processor import (
    DisallowedTokensLogitsProcessor,
    Qwen3ThinkingBudgetLogitProcessor,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSamplingMaskValidation(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            enable_custom_logit_processor=True
        )
        override.install()
        self.addCleanup(override.restore)
        self.manager = TokenizerManager.__new__(TokenizerManager)
        self.manager.mm_processor = None
        self.manager.is_single_token_read = False
        self.manager.decision_packing_error = None
        self.manager.max_req_len = 128
        self.manager.max_req_input_len = 122
        self.manager.num_reserved_tokens = 0
        self.manager.allow_auto_truncate = False
        self.manager.validate_total_tokens = False
        self.manager.is_generation = True
        self.manager.disaggregation_mode = DisaggregationMode.NULL
        self.manager.model_config = SimpleNamespace(
            joint_head_config=None, pointer_head=None
        )

    def _validate(
        self,
        processor,
        return_sampling_mask=True,
        return_sampling_logprobs=False,
        return_logprob=False,
        return_flat_raw_sampling_mask=False,
    ):
        req = GenerateReqInput(
            input_ids=[1, 2, 3],
            sampling_params={"top_k": 10},
            custom_logit_processor=processor,
            return_logprob=return_logprob,
            return_sampling_mask=return_sampling_mask,
            return_sampling_logprobs=return_sampling_logprobs,
            return_flat_raw_sampling_mask=return_flat_raw_sampling_mask,
        )
        self.manager._validate_one_request(req, req.input_ids)

    def test_top_logprobs_num_must_be_a_valid_count_when_logprobs_requested(self):
        """A malformed or oversized candidate count must not reach the scheduler."""
        self.manager.model_config.vocab_size = 32
        self.manager.model_config.token_id_vocab_size = 32
        for top_logprobs_num, return_logprob, accepted in (
            (None, True, True),
            (0, True, True),
            (32, True, True),
            (33, True, False),
            (-3, True, False),
            ([33], True, False),
            (33, False, True),
        ):
            with self.subTest(top_logprobs_num=top_logprobs_num, rl=return_logprob):
                req = GenerateReqInput(
                    input_ids=[1, 2, 3],
                    sampling_params={},
                    return_logprob=return_logprob,
                    top_logprobs_num=top_logprobs_num,
                )
                if accepted:
                    self.manager._validate_one_request(req, req.input_ids)
                else:
                    with self.assertRaisesRegex(ValueError, "top_logprobs"):
                        self.manager._validate_one_request(req, req.input_ids)

    def test_packed_decision_layout_rejects_misaligned_reads_before_scheduling(self):
        self.manager.model_config.hf_config = SimpleNamespace(
            mask_token_id=100, state_end_token_id=101
        )
        self.manager.model_config.nemotron_decision_config = {"max_questions": 2}
        self.manager.model_config.vocab_size = 128
        self.manager.model_config.token_id_vocab_size = 128
        self.manager.max_req_input_len = 128
        self.manager.single_read_max_input_tokens = 128
        ids = [1, 101, 3, 100, 4, 100]

        def request(**updates):
            values = dict(
                input_ids=ids,
                decision_layout=[2, 2, 2],
                token_indices_to_pool=[3, 5],
                token_ids_logprob=[10, 11],
                return_logprob=True,
                logprob_start_len=0,
                sampling_params={"max_new_tokens": 0},
            )
            values.update(updates)
            return GenerateReqInput(**values)

        with self.assertRaisesRegex(ValueError, "requires Nemotron"):
            self.manager._validate_one_request(request(), ids)
        self.manager.is_single_token_read = True
        self.manager.decision_packing_error = "Packed decision reads require CUDA"
        with self.assertRaisesRegex(
            ValueError, "packed decision_layout: Packed decision reads require CUDA"
        ):
            self.manager._validate_one_request(request(), ids)
        self.manager.decision_packing_error = None
        self.manager._validate_one_request(request(), ids)
        for updates, error in (
            (
                {"input_ids": None, "input_embeds": [[0.1, 0.2]] * len(ids)},
                "requires input token IDs",
            ),
            ({"decision_layout": [2, 2, 1]}, "decision_layout"),
            ({"decision_layout": [True, 2, 3]}, "decision_layout"),
            ({"decision_layout": [1, 1, 2, 2]}, "decision_layout"),
            ({"decision_layout": [2, 1, 3]}, "mask token"),
            ({"input_ids": [1, 2, 3, 100, 4, 100]}, "state-end token"),
            ({"input_ids": [101, 2, 3, 100, 4, 100]}, "state-end token"),
            ({"input_ids": [101, 101, 3, 100, 4, 100]}, "state-end token"),
            ({"token_indices_to_pool": [5]}, "packed Decision reads"),
            ({"session_id": "session"}, "packed Decision reads"),
        ):
            with (
                self.subTest(updates=updates),
                self.assertRaisesRegex(ValueError, error),
            ):
                req = request(**updates)
                self.manager._validate_one_request(req, req.input_ids)
        batch = GenerateReqInput(
            input_ids=[ids, ids],
            decision_layout=[[2, 2, 1], None],
            token_indices_to_pool=[[3, 5], None],
            token_ids_logprob=[[10, 11], None],
            logprob_start_len=[0, None],
            return_logprob=[True, False],
            sampling_params={"max_new_tokens": 0},
        )
        batch.normalize_batch_and_arguments()
        with self.assertRaisesRegex(ValueError, "decision_layout"):
            self.manager._validate_one_request(batch[0], ids)
        self.manager._validate_one_request(batch[1], ids)

    def test_packed_layouts_stay_with_their_inputs_during_normalization(self):
        ids = [1, 101, 3, 100]
        valid = GenerateReqInput(
            input_ids=[ids, ids],
            decision_layout=[[2, 2], None],
            sampling_params={"max_new_tokens": 0},
        )
        valid.normalize_batch_and_arguments()
        self.assertEqual(valid[0].decision_layout, [2, 2])
        self.assertIsNone(valid[1].decision_layout)
        for layout in ([[2, 2]], [2, None]):
            with (
                self.subTest(layout=layout),
                self.assertRaisesRegex(ValueError, "one layout per input"),
            ):
                GenerateReqInput(
                    input_ids=[ids, ids],
                    decision_layout=layout,
                    sampling_params={"max_new_tokens": 0},
                ).normalize_batch_and_arguments()
        with self.assertRaisesRegex(ValueError, "parallel sampling"):
            GenerateReqInput(
                input_ids=ids,
                decision_layout=[2, 2],
                sampling_params={"n": 2},
            ).normalize_batch_and_arguments()

    def test_token_indices_to_pool_must_be_prompt_positions(self):
        prompt_only = {"max_new_tokens": 0}
        for indices, sampling_params, accepted in (
            ([0, 2], prompt_only, True),
            ([], prompt_only, False),
            ([3], prompt_only, False),
            ([0], {}, False),
        ):
            with self.subTest(indices=indices, sampling_params=sampling_params):
                req = GenerateReqInput(
                    input_ids=[1, 2, 3],
                    sampling_params=sampling_params,
                    token_indices_to_pool=indices,
                    return_logprob=True,
                    logprob_start_len=0,
                )
                if accepted:
                    self.manager._validate_one_request(req, req.input_ids)
                else:
                    with self.assertRaisesRegex(ValueError, "token_indices_to_pool"):
                        self.manager._validate_one_request(req, req.input_ids)

    def _positions_read(self, indices, return_logprob=True, logprob_start_len=0):
        req = GenerateReqInput(
            input_ids=[1, 2, 3],
            sampling_params={"max_new_tokens": 0},
            token_indices_to_pool=indices,
            return_logprob=return_logprob,
            logprob_start_len=logprob_start_len,
        )
        self.manager._validate_one_request(req, req.input_ids)

    def test_token_indices_to_pool_on_a_generation_model_requires_return_logprob(self):
        """The positions are read as next-token logprobs: without them no row returns."""
        self._positions_read([1, 2])
        with self.assertRaisesRegex(ValueError, "requires return_logprob"):
            self._positions_read([1, 2], return_logprob=False)

    def test_position_reads_require_local_logits_and_result_processing(self):
        with get_parallel().override(tp_size=2, attn_dp_size=2, moe_tp_size=2):
            with get_parallel().override(enable_dp_lm_head=False):
                with self.assertRaisesRegex(ValueError, "independent LM head"):
                    self._positions_read([1])
            with get_parallel().override(enable_dp_lm_head=True, lm_head_vp_size=0):
                self._positions_read([1])
            with get_parallel().override(enable_dp_lm_head=True, lm_head_vp_size=2):
                with self.assertRaisesRegex(ValueError, "independent LM head"):
                    self._positions_read([1])
        with get_parallel().override(pp_size=2):
            with self.assertRaisesRegex(ValueError, "pipeline parallelism"):
                self._positions_read([1])
        self.manager.disaggregation_mode = DisaggregationMode.PREFILL
        with self.assertRaisesRegex(ValueError, "disaggregated"):
            self._positions_read([1])

    def test_token_indices_to_pool_starts_at_or_after_logprob_start_len(self):
        """A position before logprob_start_len has no row and may be in a cached prefix."""
        for indices, logprob_start_len, accepted in (
            ([1, 2], 0, True),
            ([1, 2], 1, True),
            ([1, 2], 2, False),
            ([2, 1], 2, False),
            ([1, 2], -1, False),  # the default: the rows start after the prompt
            ([1, 2], None, False),
        ):
            with self.subTest(indices=indices, logprob_start_len=logprob_start_len):
                if accepted:
                    self._positions_read(indices, logprob_start_len=logprob_start_len)
                else:
                    with self.assertRaisesRegex(
                        ValueError, "requires logprob_start_len"
                    ):
                        self._positions_read(
                            indices, logprob_start_len=logprob_start_len
                        )

    def test_token_indices_to_pool_on_a_generation_model_is_in_ascending_order(self):
        """A prompt split into prefill chunks returns its rows chunk by chunk."""
        self._positions_read([1, 1, 2])
        with self.assertRaisesRegex(ValueError, "ascending order"):
            self._positions_read([2, 1])

    def test_token_indices_to_pool_rules_are_for_generate_on_a_generation_model(self):
        """Pooling hidden states (embedding or non-generation) skips logprob rules."""
        self.manager.is_generation = False
        requests = [
            request_type(
                input_ids=[1, 2, 3],
                sampling_params={"max_new_tokens": 0},
                token_indices_to_pool=[2, 1],
            )
            for request_type in (EmbeddingReqInput, GenerateReqInput)
        ]
        for req in requests:
            with self.subTest(request=type(req).__name__):
                self.manager._validate_token_indices_to_pool(req, req.input_ids)

    def test_logprob_start_len_must_be_at_least_minus_one(self):
        for logprob_start_len, return_logprob, accepted in (
            (None, True, True),
            (-1, True, True),
            (0, True, True),
            (2, True, True),
            (-2, True, False),
            (-5, True, False),
            ([0], True, False),
            (-5, False, True),
        ):
            with self.subTest(logprob_start_len=logprob_start_len, rl=return_logprob):
                req = GenerateReqInput(
                    input_ids=[1, 2, 3],
                    sampling_params={},
                    return_logprob=return_logprob,
                    logprob_start_len=logprob_start_len,
                )
                if accepted:
                    self.manager._validate_one_request(req, req.input_ids)
                else:
                    with self.assertRaisesRegex(ValueError, "logprob_start_len"):
                        self.manager._validate_one_request(req, req.input_ids)

    def test_mixed_batch_forwards_zero_count_for_logprob_disabled_items(self):
        """Disabled items must not contribute their raw count to a shared topk.

        Each enabled item keeps its own count.
        """
        self.manager.model_config.vocab_size = 32
        self.manager.model_config.token_id_vocab_size = 32
        self.manager.preferred_sampling_params = None
        self.manager.sampling_params_class = SamplingParams
        self.manager.tokenizer = None
        self.manager.fake_bootstrap_room_counter = 0
        req = GenerateReqInput(
            input_ids=[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]],
            sampling_params={},
            return_logprob=[True, False, False, True],
            top_logprobs_num=[5, 33, "many", 7],
        )
        req.normalize_batch_and_arguments()
        self.manager.rid_to_state = {
            rid: SimpleNamespace(time_stats=APIServerReqTimeStats()) for rid in req.rid
        }
        forwarded_counts = []
        for i in range(4):
            self.manager._validate_one_request(req[i], req[i].input_ids)
            tokenized_request = self.manager._create_tokenized_object(
                req[i], "", req[i].input_ids
            )
            forwarded_counts.append(tokenized_request.top_logprobs_num)
        self.assertEqual(forwarded_counts, [5, 0, 0, 7])

    def test_hy4_dfly_native_sampling_defaults_preserve_explicit_policy(self):
        self.manager.model_config.vocab_size = 32
        self.manager.model_config.token_id_vocab_size = 32
        self.manager.model_config.hf_config = SimpleNamespace(
            architectures=["HYV4VLForConditionalGeneration"]
        )
        self.manager.sampling_params_class = SamplingParams
        self.manager.tokenizer = None
        self.manager.fake_bootstrap_room_counter = 0
        for preferred, requested, greedy in [
            (None, {}, True),
            (None, {"temperature": 0.9}, False),
            ({"temperature": 0.9}, {}, False),
            ({"temperature": 0.9}, {"temperature": 0}, True),
        ]:
            with (
                self.subTest(preferred=preferred, requested=requested),
                get_context().override_server_args(speculative_algorithm="DFLY"),
            ):
                self.manager.preferred_sampling_params = preferred
                req = GenerateReqInput(input_ids=[1, 2], sampling_params=requested)
                req.normalize_batch_and_arguments()
                self.manager.rid_to_state = {
                    req.rid: SimpleNamespace(time_stats=APIServerReqTimeStats())
                }
                tokenized = self.manager._create_tokenized_object(
                    req, "", req.input_ids
                )
                self.assertEqual(tokenized.sampling_params.top_k == 1, greedy)

    def test_max_thinking_tokens_keeps_custom_params_validation(self):
        """Merging thinking_budget into custom_params must not coerce a malformed
        value into an object or fail with a non-400 error."""
        self.manager.model_config.token_id_vocab_size = 32
        self.manager.preferred_sampling_params = None
        self.manager.sampling_params_class = SamplingParams
        self.manager.tokenizer = None
        self.manager.fake_bootstrap_room_counter = 0

        def create(custom_params):
            req = GenerateReqInput(
                input_ids=[1, 2, 3],
                sampling_params={"custom_params": custom_params},
                max_thinking_tokens=8,
            )
            req.normalize_batch_and_arguments()
            self.manager.rid_to_state = {
                req.rid: SimpleNamespace(time_stats=APIServerReqTimeStats())
            }
            return self.manager._create_tokenized_object(req, "", req.input_ids)

        for custom_params, merged in (
            (None, {"thinking_budget": 8}),
            ({"a": 1}, {"a": 1, "thinking_budget": 8}),
        ):
            with self.subTest(custom_params=custom_params):
                tokenized = create(custom_params)
                self.assertEqual(tokenized.sampling_params.custom_params, merged)

        for custom_params in ([], "", [1], [["a", 1]]):
            with (
                self.subTest(custom_params=custom_params),
                self.assertRaisesRegex(ValueError, "custom_params must be an object"),
            ):
                create(custom_params)

    def test_accepts_hard_exclusion(self):
        class BoundMask(DisallowedTokensLogitsProcessor):
            def __call__(self, logits, custom_param_list=None):
                logits[..., [2]] = -float("inf")
                return logits

        for processor in (
            DisallowedTokensLogitsProcessor.to_str(),
            BoundMask.to_str(),
        ):
            with self.subTest(processor=processor):
                self._validate(processor)

    def test_rejects_unsupported_or_malformed_processors(self):
        for processor in (
            Qwen3ThinkingBudgetLogitProcessor.to_str(),
            "invalid processor",
            '{"callable": "00"}',
        ):
            with self.subTest(processor=processor):
                with self.assertRaisesRegex(
                    ValueError, "only supports DisallowedTokensLogitsProcessor"
                ):
                    self._validate(processor)

    def test_other_processors_still_work_without_sampling_masks(self):
        for return_sampling_logprobs in (False, True):
            with self.subTest(return_sampling_logprobs=return_sampling_logprobs):
                self._validate(
                    Qwen3ThinkingBudgetLogitProcessor.to_str(),
                    return_sampling_mask=False,
                    return_sampling_logprobs=return_sampling_logprobs,
                    return_logprob=return_sampling_logprobs,
                )

    def test_unfiltered_sampling_logprobs_requires_return_logprob(self):
        self.manager.model_config.vocab_size = 32
        self.manager.model_config.token_id_vocab_size = 32
        self.manager.sampling_params_class = SamplingParams
        self.manager.tokenizer = None
        self.manager.fake_bootstrap_room_counter = 0
        for name, preferred, params, flags, accepted in (
            (
                "unfiltered logprobs without return_logprob",
                None,
                {"temperature": 0.8},
                {"return_sampling_logprobs": True, "return_logprob": False},
                False,
            ),
            (
                "preferred-params filtered logprobs without return_logprob",
                {"top_k": 10},
                {"temperature": 0.8},
                {"return_sampling_logprobs": True, "return_logprob": False},
                True,
            ),
            (
                "unfiltered mask-only without return_logprob",
                None,
                {"temperature": 0.8},
                {"return_sampling_mask": True, "return_logprob": False},
                True,
            ),
        ):
            with self.subTest(name=name):
                self.manager.preferred_sampling_params = preferred
                req = GenerateReqInput(
                    input_ids=[1, 2, 3], sampling_params=params, **flags
                )
                req.normalize_batch_and_arguments()
                self.manager.rid_to_state = {
                    req.rid: SimpleNamespace(time_stats=APIServerReqTimeStats())
                }
                if accepted:
                    self.manager._create_tokenized_object(req, "", req.input_ids)
                else:
                    with self.assertRaisesRegex(ValueError, "requires return_logprob"):
                        self.manager._create_tokenized_object(req, "", req.input_ids)

    def test_unfiltered_sampling_logprobs_needs_a_logprob_of_the_draw(self):
        self.manager.model_config.vocab_size = 32
        self.manager.model_config.token_id_vocab_size = 32
        self.manager.sampling_params_class = SamplingParams
        self.manager.tokenizer = None
        self.manager.fake_bootstrap_room_counter = 0
        self.manager.preferred_sampling_params = None
        for original, watermarked, params, accepted in (
            (True, False, {}, False),
            (False, True, {}, False),
            (True, True, {"top_p": 0.9}, True),
            (False, False, {}, True),
        ):
            with (
                self.subTest(original=original, watermarked=watermarked, params=params),
                envs.SGLANG_RETURN_ORIGINAL_LOGPROB.override(original),
                patch(
                    "sglang.srt.managers.tokenizer_manager.watermark_request_enabled",
                    return_value=watermarked,
                ),
            ):
                req = GenerateReqInput(
                    input_ids=[1, 2, 3],
                    sampling_params=params,
                    return_logprob=True,
                    return_sampling_logprobs=True,
                )
                req.normalize_batch_and_arguments()
                self.manager.rid_to_state = {
                    req.rid: SimpleNamespace(time_stats=APIServerReqTimeStats())
                }
                if accepted:
                    self.manager._create_tokenized_object(req, "", req.input_ids)
                else:
                    with self.assertRaisesRegex(ValueError, "was sampled from"):
                        self.manager._create_tokenized_object(req, "", req.input_ids)

    def test_flat_raw_sampling_mask_requires_sampling_mask(self):
        self._validate(None, return_flat_raw_sampling_mask=True)
        with self.assertRaisesRegex(
            ValueError, "return_flat_raw_sampling_mask can only be set when"
        ):
            self._validate(
                None, return_sampling_mask=False, return_flat_raw_sampling_mask=True
            )


if __name__ == "__main__":
    unittest.main()
