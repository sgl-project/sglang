"""Tests for JinaForRanking document scoring, no model loading."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.embedding_model_spec import (  # noqa: E402
    JINA_DOC_EMBED_TOKEN_ID,
    JINA_QUERY_EMBED_TOKEN_ID,
    validate_jina_rerank_markers,
)
from sglang.srt.models.jina_reranker import JinaForRanking  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_DOC, _QUERY = JINA_DOC_EMBED_TOKEN_ID, JINA_QUERY_EMBED_TOKEN_ID


def _scores(token_ids):
    model = SimpleNamespace(projector=nn.Identity())
    return JinaForRanking._score_documents(
        model,
        token_ids=torch.tensor(token_ids),
        hidden_states=torch.randn(len(token_ids), 8),
    )


class TestJinaForRankingScores(CustomTestCase):
    def test_malformed_prompt_returns_no_scores_instead_of_raising(self):
        """A prompt without exactly one query marker gets no scores; raising stops the scheduler."""
        self.assertEqual(_scores([1, _DOC, 2, _QUERY, 3, _QUERY]).numel(), 0)
        self.assertEqual(_scores([1, _DOC, 2, _DOC]).numel(), 0)
        self.assertEqual(_scores([1, _DOC, 2, _DOC, _QUERY]).numel(), 2)

    def test_incomplete_marker_set_is_rejected_before_dispatch(self):
        """Raw /encode input needs a full marker set; marker-free warmup still passes."""
        validate_jina_rerank_markers([1, 2, 3])
        validate_jina_rerank_markers([1, _DOC, 2, _DOC, _QUERY])
        for token_ids in ([_DOC], [_QUERY], [_DOC, _DOC], [_DOC, _QUERY, _QUERY]):
            with self.assertRaises(ValueError):
                validate_jina_rerank_markers(token_ids)


if __name__ == "__main__":
    unittest.main()
