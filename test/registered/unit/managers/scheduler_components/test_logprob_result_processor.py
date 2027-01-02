"""The input-logprob index clip keeps every valid token ID, including the
highest one (``token_id_vocab_size - 1``), and replaces only padded
out-of-vocabulary hash values with 0."""

from types import SimpleNamespace

from sglang.srt.managers.scheduler_components.logprob_result_processor import (
    SchedulerLogprobResultProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

VOCAB_SIZE = 32000


def _clipped_indices(ids, vocab_size=VOCAB_SIZE):
    processor = SchedulerLogprobResultProcessor(
        model_config=SimpleNamespace(
            vocab_size=vocab_size, token_id_vocab_size=vocab_size
        )
    )
    req = SimpleNamespace(
        is_prefill_only=False,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        origin_input_ids=list(ids),
        logprob_start_len=0,
        logprob=SimpleNamespace(),
    )
    processor._process_input_token_logprobs(req, [0.0] * len(ids))
    return req.logprob.input_token_logprobs_idx


def test_highest_valid_token_id_is_kept():
    assert _clipped_indices([10, VOCAB_SIZE - 1]) == [10, VOCAB_SIZE - 1]


def test_padded_hash_values_are_replaced_with_zero():
    ids = [VOCAB_SIZE, VOCAB_SIZE + 100, 10**9, 7]
    assert _clipped_indices(ids) == [0, 0, 0, 7]
