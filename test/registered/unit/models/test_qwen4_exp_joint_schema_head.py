"""Qwen4-Exp attaches the joint schema head of a Clef-2 checkpoint.

Cloudflare/clef-2 is a Clef decision checkpoint on a Qwen4 backbone: a Qwen4
checkpoint plus joint_head_config.json and joint_head.safetensors. Qwen4 configs
load as Qwen4-Exp, so the head files are the only thing that tells it apart from
a plain Qwen4 checkpoint. These tests run the attach and load steps on a bare
model object, without building the backbone.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import save_file

from sglang.srt.configs.model_config import load_joint_head_config
from sglang.srt.layers.joint_schema_head import JointSchemaHead, JointSchemaPooler
from sglang.srt.models import qwen4_exp as qwen4_exp_module
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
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


def _bare_model():
    """A Qwen4ExpForConditionalGeneration with only the attributes the head uses."""
    model = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.lm_head = SimpleNamespace(weight=torch.randn(32, _HEAD_CONFIG["hidden_size"]))
    model.pooler = object()  # stands in for the default LAST-token Pooler
    return model


def _attach_head(model, joint_head_config, model_path="/m"):
    """Run the head-attach step of Qwen4ExpForConditionalGeneration.__init__."""
    runtime_model = SimpleNamespace(model_path=model_path, revision=None)
    with (
        mock.patch.object(qwen4_exp_module, "get_model", return_value=runtime_model),
        mock.patch.object(
            qwen4_exp_module, "get_num_fused_shared_experts", return_value=0
        ),
        mock.patch.object(
            qwen4_exp_module, "load_joint_head_config", return_value=joint_head_config
        ) as load_config,
        mock.patch(
            "sglang.srt.models.qwen3_vl.Qwen3VLForConditionalGeneration.__init__",
            lambda self, *args, **kwargs: None,
        ),
    ):
        model.config = SimpleNamespace(rope_parameters={}, rope_scaling={})
        model.language_model_only = True
        model.visual = None
        Qwen4ExpForConditionalGeneration.__init__(model, model.config)
    return load_config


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
    def test_clef2_checkpoint_gets_the_joint_schema_head(self):
        model = _bare_model()
        load_config = _attach_head(model, dict(_HEAD_CONFIG))
        load_config.assert_called_once_with("/m", None)
        self.assertIsInstance(model.pooler, JointSchemaPooler)
        self.assertIsInstance(model.pooler.head, JointSchemaHead)

    def test_plain_qwen4_checkpoint_keeps_its_pooler(self):
        model = _bare_model()
        default_pooler = model.pooler
        _attach_head(model, None)
        self.assertIs(model.pooler, default_pooler)

    def test_head_reads_the_lm_head_at_call_time(self):
        # The lexical prior must see the loaded LM head, not the weights at
        # construction, since load_weights replaces lm_head.weight afterwards.
        model = _bare_model()
        _attach_head(model, dict(_HEAD_CONFIG))
        loaded = torch.randn_like(model.lm_head.weight)
        model.lm_head.weight = loaded
        self.assertIs(model.pooler._output_embedding(), loaded)

    def test_load_joint_head_reads_joint_head_safetensors(self):
        model = _bare_model()
        _attach_head(model, dict(_HEAD_CONFIG))
        reference = JointSchemaHead(**_HEAD_CONFIG)
        state = {k: torch.randn_like(v) for k, v in reference.state_dict().items()}
        with tempfile.TemporaryDirectory() as path:
            save_file(state, str(Path(path) / "joint_head.safetensors"))
            runtime_model = SimpleNamespace(model_path=path, revision=None)
            with mock.patch.object(
                qwen4_exp_module, "get_model", return_value=runtime_model
            ):
                model._load_joint_head()
        for name, tensor in model.pooler.head.state_dict().items():
            torch.testing.assert_close(tensor, state[name])

    def test_load_joint_head_rejects_a_mismatched_head(self):
        model = _bare_model()
        _attach_head(model, dict(_HEAD_CONFIG))
        wrong = JointSchemaHead(**{**_HEAD_CONFIG, "width": 4}).state_dict()
        with tempfile.TemporaryDirectory() as path:
            save_file(
                {k: v.contiguous() for k, v in wrong.items()},
                str(Path(path) / "joint_head.safetensors"),
            )
            runtime_model = SimpleNamespace(model_path=path, revision=None)
            with mock.patch.object(
                qwen4_exp_module, "get_model", return_value=runtime_model
            ):
                with self.assertRaises(RuntimeError):
                    model._load_joint_head()


if __name__ == "__main__":
    unittest.main()
