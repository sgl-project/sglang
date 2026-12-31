import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from transformers import BertConfig, XLMRobertaConfig

from sglang.srt.configs.embedding_model_spec import resolved_embedding_plan
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.pooler import PoolingType
from sglang.srt.model_loader.loader import DefaultModelLoader, _load_validated_weights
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
        publish(
            ServerArgs(model_path=str(self.root), is_embedding=True, device="cpu"),
            role="test",
        )

    def set_pooling(self, config, module_type="sentence_transformers.models.Pooling"):
        (self.root / "modules.json").write_text(
            json.dumps([{"type": module_type, "path": "pool"}])
        )
        (self.root / "pool").mkdir(exist_ok=True)
        (self.root / "pool/config.json").write_text(json.dumps(config))

    def test_dense_pooling_from_checkpoint(self):
        spec = ModelConfig(str(self.root), is_embedding=True).embedding_model_spec
        self.assertTrue(spec.safe_disable_radix_cache)
        self.assertTrue(spec.safe_disable_chunked_prefill)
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

    def test_bert_loads_projected_embeddings_from_each_checkpoint(self):
        config = BertConfig(
            architectures=["BertModel"],
            hidden_size=2,
            vocab_size=8,
            num_hidden_layers=0,
            num_attention_heads=1,
            position_embedding_type="absolute",
        )
        config.save_pretrained(self.root)
        self.set_pooling({"pooling_mode_mean_tokens": True})
        modules = json.loads((self.root / "modules.json").read_text())
        modules.insert(
            0, {"type": "sentence_transformers.models.Transformer", "path": ""}
        )
        modules.append(
            {"type": "sentence_transformers.models.Dense", "path": "2_Dense"}
        )
        (self.root / "modules.json").write_text(json.dumps(modules))
        dense = self.root / "2_Dense"
        dense.mkdir()
        (dense / "config.json").write_text(
            json.dumps(
                {
                    "in_features": 2,
                    "out_features": 3,
                    "bias": True,
                    "activation_function": "torch.nn.modules.activation.Tanh",
                }
            )
        )
        weight = torch.tensor([[1.0, 2.0], [5.0, -1.0], [0.0, 2.0]])
        hidden = torch.tensor([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0]])
        batch = SimpleNamespace(extend_seq_lens=torch.tensor([2, 1]), dimensions=None)
        pooled = torch.stack([hidden[:2].mean(0), hidden[2]])
        model = BertModel(config=config)
        loader = DefaultModelLoader(LoadConfig(load_format="safetensors"))
        for folder, bias in [
            (self.root, torch.zeros(3)),
            (self.root / "next", torch.ones(3)),
        ]:
            (folder / "2_Dense").mkdir(exist_ok=True, parents=True)
            save_file(
                {
                    "embeddings.position_embeddings.weight": model.embeddings.position_embeddings.weight.detach().cpu()
                },
                folder / "model.safetensors",
            )
            save_file(
                {"linear.weight": weight, "linear.bias": bias},
                folder / "2_Dense/model.safetensors",
            )
            conf = ModelConfig(str(self.root), is_embedding=True)
            self.assertFalse(conf.embedding_model_spec.normalize)
            conf.model_path = str(folder)
            _load_validated_weights(model, loader._get_all_weights(conf, model))
            result = model.pooler(hidden, batch).embeddings
            torch.testing.assert_close(result, torch.tanh(pooled @ weight.T + bias))

        # A later checkpoint must supply its own bias, even after a successful load.
        save_file({"linear.weight": weight}, folder / "2_Dense/model.safetensors")
        with self.assertRaisesRegex(ValueError, "linear.bias"):
            _load_validated_weights(model, loader._get_all_weights(conf, model))

        modules.append(
            {"type": "sentence_transformers.models.Normalize", "path": "3_Normalize"}
        )
        (self.root / "modules.json").write_text(json.dumps(modules))
        conf = ModelConfig(str(self.root), is_embedding=True)
        self.assertTrue(conf.embedding_model_spec.normalize)
        plan = resolved_embedding_plan(
            conf.embedding_model_spec,
            config=SimpleNamespace(disable_normalize_embedding=True),
            model_config=conf,
        )
        self.assertFalse(plan["normalize"])

        modules.pop()
        (self.root / "modules.json").write_text(json.dumps(modules))
        for architectures, normalize in [
            (["BertModel", "UnknownFallback"], False),
            (["UnknownFallback", "BertModel"], False),
            (["XLMRobertaModel", "BertModel"], True),
        ]:
            folder = self.root / architectures[0]
            folder.mkdir()
            (folder / "modules.json").write_text(json.dumps(modules))
            config.architectures = architectures
            config.save_pretrained(folder)
            spec = ModelConfig(str(folder), is_embedding=True).embedding_model_spec
            self.assertEqual(spec.normalize, normalize)
            self.assertTrue(spec.safe_disable_radix_cache)
            self.assertTrue(spec.safe_disable_chunked_prefill)

    def test_unsupported_concatenated_pooling(self):
        self.set_pooling(
            {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": True}
        )
        with self.assertRaisesRegex(ValueError, "pooling"):
            XLMRobertaModel(config=self.config)

    def test_custom_projection_cannot_be_loaded_as_sentence_transformers_dense(self):
        self.set_pooling({"pooling_mode_mean_tokens": True})
        modules = json.loads((self.root / "modules.json").read_text())
        modules.append({"type": "my_package.Dense", "path": "head"})
        (self.root / "modules.json").write_text(json.dumps(modules))
        with self.assertRaisesRegex(ValueError, "my_package.Dense"):
            BertModel(config=self.config)
        BertConfig(architectures=["BertModel"]).save_pretrained(self.root)
        ModelConfig(str(self.root), is_embedding=True, model_impl="transformers")


if __name__ == "__main__":
    unittest.main()
