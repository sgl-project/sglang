"""Qwen4-Exp attaches the joint schema head of a Clef-2 checkpoint.

Cloudflare/clef-2 is a Clef decision checkpoint on a Qwen4 backbone: a Qwen4
checkpoint plus joint_head_config.json and joint_head.safetensors. Qwen4 configs
load as Qwen4-Exp, so the head files are the only thing that tells it apart from
a plain Qwen4 checkpoint. Qwen4ExpForConditionalGeneration builds its pooler with
build_joint_schema_pooler and loads the head with load_joint_head_weights; these
tests call both on a checkpoint directory, without building the backbone.
"""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang.srt.configs.model_config import load_joint_head_config
from sglang.srt.layers.joint_schema_head import JointSchemaHead, JointSchemaPooler
from sglang.srt.models.qwen4_exp import (
    build_joint_schema_pooler,
    load_joint_head_weights,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# A small head in the layout load_joint_head_config returns for Clef-2.
_HEAD_CONFIG = {
    "feedforward": 64,
    "heads": 2,
    "hidden_size": 16,
    "layers": 1,
    "routing_layers": 1,
    "width": 8,
}


def _checkpoint(path, head_config=None, head_state=None):
    """Write the head files a Clef-2 checkpoint carries next to its backbone."""
    if head_config is not None:
        (Path(path) / "joint_head_config.json").write_text(json.dumps(head_config))
    if head_state is not None:
        save_file(
            {k: v.contiguous() for k, v in head_state.items()},
            str(Path(path) / "joint_head.safetensors"),
        )
    return path


def _pooler(path, lm_head):
    load_joint_head_config.cache_clear()
    return build_joint_schema_pooler(path, None, lambda: lm_head.weight)


class TestLoadJointHeadConfig(CustomTestCase):
    def test_drops_clef2_training_dropout(self):
        # Cloudflare/clef-2's joint_head_config.json, which records the dropout it
        # trained with. The head runs in eval mode, so the config must still build
        # a JointSchemaHead.
        clef2_config = {**_HEAD_CONFIG, "dropout": 0.1}
        with tempfile.TemporaryDirectory() as path:
            (Path(path) / "joint_head_config.json").write_text(json.dumps(clef2_config))
            config = load_joint_head_config(path, None)
        self.assertEqual(config, _HEAD_CONFIG)
        JointSchemaHead(**config)

    def test_checkpoint_without_head_config(self):
        with tempfile.TemporaryDirectory() as path:
            self.assertIsNone(load_joint_head_config(path, None))


class TestQwen4ExpJointSchemaHead(CustomTestCase):
    def setUp(self):
        self.lm_head = torch.nn.Linear(_HEAD_CONFIG["hidden_size"], 32, bias=False)

    def test_clef2_checkpoint_gets_the_joint_schema_head(self):
        with tempfile.TemporaryDirectory() as path:
            pooler = _pooler(_checkpoint(path, dict(_HEAD_CONFIG)), self.lm_head)
        self.assertIsInstance(pooler, JointSchemaPooler)
        self.assertIsInstance(pooler.head, JointSchemaHead)

    def test_clef2_training_dropout_does_not_break_the_head(self):
        with tempfile.TemporaryDirectory() as path:
            config = {**_HEAD_CONFIG, "dropout": 0.1}
            pooler = _pooler(_checkpoint(path, config), self.lm_head)
        self.assertIsInstance(pooler, JointSchemaPooler)

    def test_plain_qwen4_checkpoint_gets_no_head(self):
        # None tells Qwen4ExpForConditionalGeneration to keep its default pooler.
        with tempfile.TemporaryDirectory() as path:
            self.assertIsNone(_pooler(_checkpoint(path), self.lm_head))

    def test_head_reads_the_lm_head_at_call_time(self):
        # The lexical prior must see the loaded LM head, not the weights at
        # construction, since load_weights replaces lm_head.weight afterwards.
        with tempfile.TemporaryDirectory() as path:
            pooler = _pooler(_checkpoint(path, dict(_HEAD_CONFIG)), self.lm_head)
        loaded = torch.nn.Parameter(torch.randn_like(self.lm_head.weight))
        self.lm_head.weight = loaded
        self.assertIs(pooler._output_embedding(), loaded)

    def test_lm_head_is_not_registered_as_a_pooler_parameter(self):
        with tempfile.TemporaryDirectory() as path:
            pooler = _pooler(_checkpoint(path, dict(_HEAD_CONFIG)), self.lm_head)
        names = {name for name, _ in pooler.named_parameters()}
        self.assertTrue(names and all(name.startswith("head.") for name in names))

    def test_load_joint_head_weights_reads_joint_head_safetensors(self):
        reference = JointSchemaHead(**_HEAD_CONFIG)
        state = {k: torch.randn_like(v) for k, v in reference.state_dict().items()}
        head = JointSchemaHead(**_HEAD_CONFIG)
        with tempfile.TemporaryDirectory() as path:
            load_joint_head_weights(head, _checkpoint(path, head_state=state), None)
        for name, tensor in head.state_dict().items():
            torch.testing.assert_close(tensor, state[name])

    def test_load_joint_head_weights_rejects_a_mismatched_head(self):
        wrong = JointSchemaHead(**{**_HEAD_CONFIG, "width": 4}).state_dict()
        head = JointSchemaHead(**_HEAD_CONFIG)
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaises(RuntimeError):
                load_joint_head_weights(head, _checkpoint(path, head_state=wrong), None)


if __name__ == "__main__":
    unittest.main()
