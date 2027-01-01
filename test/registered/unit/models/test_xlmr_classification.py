# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import XLMRobertaConfig

from sglang.srt.layers.pooler import CrossEncodingPooler
from sglang.srt.models import roberta
from sglang.srt.models.bert import BertPooler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestXLMRobertaClassification(CustomTestCase):
    def test_packed_head_matches_individual_sequences(self):
        for lengths in ([3], [2, 1, 4]):
            for labels in (1, 3):
                with self.subTest(lengths=lengths, labels=labels):
                    config = XLMRobertaConfig(hidden_size=8, num_labels=labels)
                    config.sbert_ce_default_activation_function = (
                        "torch.nn.modules.activation.Sigmoid"
                    )
                    # Exercise the model's real classifier and pooler without a TP group.
                    with patch.object(roberta, "XLMRobertaBaseModel") as encoder:
                        encoder.return_value.pooler = None
                        model = roberta.XLMRobertaForSequenceClassification(
                            config=config
                        )
                    batch = SimpleNamespace(
                        extend_seq_lens=torch.tensor(lengths),
                        extend_seq_lens_cpu=lengths,
                    )
                    hidden = torch.randn(sum(lengths), 16)[:, ::2]
                    head = model.classifier
                    expected = torch.stack([head(seq) for seq in hidden.split(lengths)])
                    expected = expected.sigmoid().squeeze(-1)

                    calls = []
                    hook = head.dense.register_forward_pre_hook(
                        lambda _, args: calls.append(args[0].shape)
                    )
                    try:
                        actual = model.pooler(hidden, batch).embeddings
                    finally:
                        hook.remove()

                    torch.testing.assert_close(actual, expected)
                    self.assertEqual(calls, [(len(lengths), 8)])

    def test_separate_bert_pooler(self):
        config = XLMRobertaConfig(hidden_size=8)
        pooler = BertPooler(config)
        classifier = torch.nn.Linear(8, 1)
        layer = CrossEncodingPooler(config, classifier, pooler)
        hidden = torch.randn(5, 8)
        batch = SimpleNamespace(
            extend_seq_lens=torch.tensor([2, 3]), extend_seq_lens_cpu=None
        )
        expected = classifier(pooler.activation(pooler.dense(hidden[[0, 2]])))
        actual = layer(hidden, batch).embeddings
        torch.testing.assert_close(actual, expected.squeeze(-1))


if __name__ == "__main__":
    unittest.main()
