import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import BertConfig, XLMRobertaConfig

from sglang.srt.layers.pooler import PoolingType
from sglang.srt.models.bert import BertModel, BertPooler
from sglang.srt.models.roberta import XLMRobertaModel
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestXLMRobertaPooling(CustomTestCase):
    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.root = Path(tmpdir.name)
        reset_context()
        self.addCleanup(reset_context)
        self.config = XLMRobertaConfig(
            architectures=["XLMRobertaModel"],
            vocab_size=8,
            hidden_size=2,
            num_hidden_layers=0,
            num_attention_heads=1,
            position_embedding_type="absolute",
        )
        self.config.save_pretrained(self.root)
        publish(ServerArgs(model_path=str(self.root), is_embedding=True), role="test")

    def set_pooling(self, config, module_type="sentence_transformers.models.Pooling"):
        (self.root / "modules.json").write_text(
            json.dumps([{"type": module_type, "path": "pool"}])
        )
        (self.root / "pool").mkdir(exist_ok=True)
        (self.root / "pool/config.json").write_text(json.dumps(config))

    def test_dense_pooling_from_checkpoint(self):
        hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
        batch = SimpleNamespace(extend_seq_lens=torch.tensor([2, 1]), dimensions=None)
        expected = torch.nn.functional.normalize(
            torch.stack((hidden[:2].mean(0), hidden[2]))
        )
        for config in (
            {"pooling_mode_mean_tokens": True, "pooling_mode_cls_token": False},
            {"pooling_mode": "mean"},
        ):
            with self.subTest(config=config):
                self.set_pooling(config)
                pooler = XLMRobertaModel(config=self.config).pooler
                torch.testing.assert_close(pooler(hidden, batch).embeddings, expected)

    def test_bert_embedding_reads_pooling_and_classification_keeps_its_head(self):
        config = BertConfig(
            hidden_size=2,
            vocab_size=8,
            num_hidden_layers=0,
            num_attention_heads=1,
            position_embedding_type="absolute",
        )
        config.save_pretrained(self.root)
        self.assertEqual(BertModel(config=config).pooler.pooling_type, PoolingType.CLS)
        self.set_pooling({"pooling_mode_mean_tokens": True})
        self.assertEqual(BertModel(config=config).pooler.pooling_type, PoolingType.MEAN)
        self.set_pooling({"pooling_mode": ["mean", "max"]})
        self.assertIsInstance(
            BertModel(config=config, use_bert_pooler=True).pooler, BertPooler
        )

    def test_cls_fallback_and_explicit_last(self):
        self.assertEqual(
            XLMRobertaModel(config=self.config).pooler.pooling_type, PoolingType.CLS
        )
        self.set_pooling(
            {"pooling_mode": ["lasttoken"]},
            "sentence_transformers.sentence_transformer.modules.pooling.Pooling",
        )
        self.assertEqual(
            XLMRobertaModel(config=self.config).pooler.pooling_type, PoolingType.LAST
        )

    def test_unsupported_concatenated_pooling(self):
        self.set_pooling(
            {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": True}
        )
        with self.assertRaisesRegex(ValueError, "pooling"):
            XLMRobertaModel(config=self.config)


if __name__ == "__main__":
    unittest.main()
