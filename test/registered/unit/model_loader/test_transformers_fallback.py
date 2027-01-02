"""Unit tests for the loader paths that read a checkpoint's `auto_map`: without
trust_remote_code, none of them may import the checkpoint's Python."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from transformers import AutoConfig, AutoModel  # noqa: E402

import sglang.srt.models.transformers as transformers_backend  # noqa: E402
from sglang.srt.configs.load_config import LoadConfig  # noqa: E402
from sglang.srt.configs.model_config import ModelConfig  # noqa: E402
from sglang.srt.model_loader import loader as loader_module  # noqa: E402
from sglang.srt.model_loader.loader import DefaultModelLoader  # noqa: E402
from sglang.srt.model_loader.utils import resolve_transformers_arch  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402

register_cpu_ci(est_time=11, suite="base-a-test-cpu")
register_cpu_ci(est_time=11, stage="nightly", runner_config="cpu-intel-ut")


class _Stop(Exception):
    """Raised by a patched loader call to end the load there; keeps its kwargs."""

    def __init__(self, kwargs):
        super().__init__()
        self.kwargs = kwargs


def _stop(*args, **kwargs):
    raise _Stop(kwargs)


class TestTransformersFallbackRemoteCode(CustomTestCase):
    """Without trust_remote_code, no module a checkpoint's auto_map names runs."""

    def setUp(self):
        self.model_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.imported = self.model_dir / "imported"
        config = {
            "model_type": "llama",
            "architectures": ["CustomForCausalLM"],
            "auto_map": {
                "AutoModel": "modeling_custom.CustomModel",
                "AutoModelForCausalLM": "modeling_custom.CustomModel",
            },
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "vocab_size": 32,
        }
        (self.model_dir / "config.json").write_text(json.dumps(config))
        (self.model_dir / "modeling_custom.py").write_text(
            f"open({str(self.imported)!r}, 'w').close()\n\n"
            "class CustomModel:\n    pass\n"
        )

    def test_architecture_resolution(self):
        model_config = ModelConfig(str(self.model_dir), trust_remote_code=False)

        with self.assertRaisesRegex(ValueError, "trust_remote_code"):
            resolve_transformers_arch(model_config, ["CustomForCausalLM"])
        self.assertFalse(self.imported.exists())

    def test_attention_backend_probe(self):
        config = AutoConfig.from_pretrained(self.model_dir, trust_remote_code=False)

        with get_context().override_server_args(trust_remote_code=False):
            self.assertIsNone(
                transformers_backend._resolve_attention_backend_model_cls(config)
            )
        self.assertFalse(self.imported.exists())

    def test_backend_model_is_built_without_the_checkpoint_code(self):
        # AutoModel.from_config imports auto_map.AutoModel when it is told to
        # trust the checkpoint; it used to be told so unconditionally.
        config = AutoConfig.from_pretrained(self.model_dir, trust_remote_code=False)
        build = AutoModel.from_config

        def build_then_stop(*args, **kwargs):
            build(*args, **kwargs)
            raise _Stop(kwargs)

        with (
            get_context().override_server_args(trust_remote_code=False),
            patch.object(
                transformers_backend,
                "get_parallel",
                return_value=SimpleNamespace(pp_group=None),
            ),
            patch.object(AutoModel, "from_config", side_effect=build_then_stop),
            self.assertRaises(_Stop) as stop,
        ):
            transformers_backend.TransformersForCausalLM(config)
        self.assertIs(stop.exception.kwargs["trust_remote_code"], False)
        self.assertFalse(self.imported.exists())

    def test_modelopt_base_model_load(self):
        model_config = ModelConfig(str(self.model_dir), trust_remote_code=False)

        with (
            patch.object(
                loader_module.AutoModelForCausalLM, "from_pretrained", side_effect=_stop
            ),
            self.assertRaises(_Stop) as stop,
        ):
            DefaultModelLoader(LoadConfig())._load_modelopt_base_model(model_config)
        self.assertIs(stop.exception.kwargs["trust_remote_code"], False)
        self.assertFalse(self.imported.exists())


if __name__ == "__main__":
    unittest.main()
