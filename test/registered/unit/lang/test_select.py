"""CPU coverage of select against the server's padded logprob spans."""

import sys
from types import SimpleNamespace

import pytest

from sglang.lang.backend.runtime_endpoint import RuntimeEndpoint
from sglang.lang.choices import (
    greedy_token_selection,
    token_length_normalized,
    unconditional_likelihood_normalized,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def select(prompt, rows, method):
    endpoint = RuntimeEndpoint.__new__(RuntimeEndpoint)

    def generate(state, data):
        if "input_ids" in data:
            assert data.get("logprob_start_len") == 0
            assert data["input_ids"] == [[4], [5, 6]]
            return [
                {"meta_info": {"input_token_logprobs": [[None, 4]]}},
                {"meta_info": {"input_token_logprobs": [[None, 5], [-1.0, 6]]}},
            ]
        if isinstance(data["text"], str):
            return {"meta_info": {"prompt_tokens": len(rows[""])}}

        results = []
        for text in data["text"]:
            tokens = rows[text[len(prompt) :]][data["logprob_start_len"] :]
            span = [
                [score if i else None, tid, piece]
                for i, (score, tid, piece) in enumerate(tokens)
            ]
            results.append(
                {
                    "meta_info": {
                        "input_token_logprobs": span,
                        "output_token_logprobs": [],
                    }
                }
            )
        return results

    endpoint._generate_http_request = generate
    return endpoint.select(SimpleNamespace(text_=prompt), list(rows)[1:], 0, method)


@pytest.mark.parametrize(
    "method,expected",
    [
        (token_length_normalized, " yes"),
        (greedy_token_selection, " yes"),
        (unconditional_likelihood_normalized, " no idea"),
    ],
)
def test_select_excludes_shared_prompt(method, expected):
    prefix = [(None, 1, "Q"), (-2, 2, " Answer"), (-6, 3, ":")]
    rows = {
        "": prefix,
        " yes": prefix + [(-1, 4, " yes")],
        " no idea": prefix + [(-2, 5, " no"), (-0.05, 6, " idea")],
    }
    result = select("Q Answer:", rows, method)
    assert result.decision == expected
    assert result.meta_info["normalized_prompt_logprobs"] == pytest.approx([-1, -1.025])


@pytest.mark.parametrize("merged", [1, 2, 4, 8])
def test_select_keeps_retokenized_boundary(merged):
    prefix = [(None, 1, "A")] + [(-2, 2, " red")] * 10
    rows = {"": prefix, "!": prefix[:-merged] + [(-0.5, 3, " red" * merged + "!")]}
    result = select("A" + " red" * 10, rows, token_length_normalized)
    assert result.meta_info["input_token_logprobs"] == [[list(rows["!"][-1])]]


def test_select_rejects_empty_choice():
    with pytest.raises(ValueError, match="empty"):
        RuntimeEndpoint.__new__(RuntimeEndpoint).select(
            SimpleNamespace(text_="Q"), [""], 0, token_length_normalized
        )


def test_select_keeps_zero_score_after_prompt_removal():
    prefix = [(None, 1, "Q"), (-5, 2, ":")]
    rows = {"": prefix, " OK": prefix + [(0.0, 3, " OK")]}
    result = select("Q:", rows, token_length_normalized)
    assert result.meta_info["normalized_prompt_logprobs"] == [0.0]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
