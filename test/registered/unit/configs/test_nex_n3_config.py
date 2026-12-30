"""NexN3 checkpoints load as the DeepSeek-V4 runtime's flat config schema, and any
setting that runtime would silently ignore is refused."""

import copy
import itertools
import json
import tempfile
import unittest
from pathlib import Path

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.configs.nex_n3 import NexN3Config
from sglang.srt.hf_transformers.common import _DeepseekV4ConfigAlias, get_rope_config
from sglang.srt.hf_transformers.config import get_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

# rope_scaling of deepseek-ai/DeepSeek-V4-Flash-Base, the flat schema the runtime reads.
PUBLIC_V4_YARN = {
    "beta_fast": 32,
    "beta_slow": 1,
    "factor": 16,
    "original_max_position_embeddings": 65536,
    "type": "yarn",
}

# Fields of the released NexN3 config.json that the adapter reads.
NEX_N3 = {
    "architectures": ["NexN3ForCausalLM"],
    "model_type": "nex_n3",
    "num_hidden_layers": 43,
    "num_nextn_predict_layers": 0,
    "scoring_func": "softmax",
    "topk_method": "noaux_tc",
    "rope_scaling": {
        "main": {
            "partial_rotary_factor": 0.125,
            "rope_theta": 10000.0,
            "rope_type": "default",
            "type": "default",
        },
        "compress": {
            **PUBLIC_V4_YARN,
            "rope_type": "yarn",
            "rope_theta": 160000.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "partial_rotary_factor": 0.125,
            "attention_factor": 1.0,
        },
    },
    "first_k_dense_replace": 3,
    "n_dense_layers": 3,
    "dmodel_router_dtype": "float32",
    "hc_residual_mode": "identity",
    "sliding_window": 128,
    "index_head_dim": 128,
    "compress_ratios": [0, 0] + [4, 128] * 20 + [4],
}

# RoPE of a checkpoint already in the flat V4 schema.
FLAT_V4_ROPE = {
    "rope_scaling": PUBLIC_V4_YARN,
    "rope_theta": 10000.0,
    "compress_rope_theta": 160000.0,
}


def _checkpoint(**overrides):
    return copy.deepcopy({**NEX_N3, **overrides})


class TestNexN3Config(CustomTestCase):
    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _write(self, values):
        path = Path(tempfile.mkdtemp(dir=self.root))
        (path / "config.json").write_text(json.dumps(values))
        return str(path)

    def _write_and_resave(self):
        """The nested released checkpoint, and the flat copy its config saves."""
        checkpoint, saved = self._write(_checkpoint()), str(self.root / "saved")
        get_config(checkpoint, trust_remote_code=False).save_pretrained(saved)
        return checkpoint, saved

    def test_checkpoint_loads_as_the_runtime_schema(self):
        public = _DeepseekV4ConfigAlias(
            rope_scaling=dict(PUBLIC_V4_YARN), rope_theta=10000
        )
        for path in self._write_and_resave():
            config = get_config(path, trust_remote_code=False)
            with self.subTest(path=path):
                self.assertIsInstance(config, NexN3Config)
                self.assertEqual(get_rope_config(config), get_rope_config(public))
                self.assertEqual(config.compress_rope_theta, 160000)
                self.assertIs(config.router_fp32, True)
                self.assertEqual(config.n_dense_layers, 3)
                # Absent from the checkpoint, where DeepseekV3Config defaults to a
                # grouped 8/4 pair and a head_dim copied from qk_rope_head_dim.
                self.assertEqual(config.topk_group, config.n_group)
                self.assertEqual((config.qk_rope_head_dim, config.head_dim), (64, 512))
                # The runtime reads the rope dict's theta, not the attribute.
                config = get_config(
                    path,
                    trust_remote_code=False,
                    model_override_args={"rope_theta": 20000.0},
                )
                self.assertEqual(get_rope_config(config)[0], 20000.0)

    def test_declares_every_v4_runtime_default(self):
        """NexN3Config stands alone on DeepseekV3Config, so a runtime default the V4
        config alias gains upstream must be declared here as well, or NexN3
        checkpoints, which omit the key, fail on the missing attribute."""
        v4_defaults = {
            key
            for key in vars(_DeepseekV4ConfigAlias)
            if not key.startswith("__") and key != "model_type"
        }
        self.assertEqual(v4_defaults - set(vars(NexN3Config)), set())

    def test_rejects_settings_the_runtime_ignores(self):
        for key, value in (
            ("csa_stage_mode", "dense"),
            ("enable_attnres", True),
            ("dmodel_router_dtype", "fp32"),
            ("hc_residual_mode", "attnres"),
            ("first_k_dense_replace", 2),
            ("topk_group", 4),
            ("rope_scaling", {**PUBLIC_V4_YARN, "attention_factor": 2.0}),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                NexN3Config(**_checkpoint(**{key: value}))
        no_scale = dict.fromkeys(("attention_factor", "mscale", "mscale_all_dim"))
        for refused, branch, settings in (
            ("rope_scaling.main.factor=2.0", "main", {"factor": 2.0}),
            ("attention factor of 2.0", "compress", {"attention_factor": 2.0}),
            # YaRN's default magnitude at factor 16.
            ("attention factor of 1.2772", "compress", no_scale),
        ):
            values = _checkpoint()
            values["rope_scaling"][branch].update(settings)
            with (
                self.subTest(refused=refused),
                self.assertRaisesRegex(ValueError, refused),
            ):
                NexN3Config(**values)

    def test_overrides_are_judged_with_the_values_they_leave_out(self):
        """An override may give one half of a pair, and the flat schema drops the
        nested RoPE scales, so the other half must still come from the checkpoint,
        or from the copy its config saved."""
        for path, (refused, override) in itertools.product(
            self._write_and_resave(),
            (
                ("topk_group=1", {"topk_group": 1}),
                # Keeps the released 1/8 rotary ratio, at a width the runtime lacks.
                ("qk_rope_head_dim=32", {"head_dim": 256, "qk_rope_head_dim": 32}),
                # A flat dict is the compress branch, under either name.
                ("factor=0.25", {"rope_scaling": {"partial_rotary_factor": 0.25}}),
                ("factor=2.0", {"rope_parameters": {"attention_factor": 2.0}}),
                (
                    "give only one",
                    {
                        "rope_scaling": {"factor": 16},
                        "rope_parameters": {"partial_rotary_factor": 0.25},
                    },
                ),
                (
                    "attention factor of 2.0",
                    {"rope_scaling": {"compress": {"attention_factor": 2.0}}},
                ),
            ),
        ):
            with (
                self.subTest(path=path, override=override),
                self.assertRaisesRegex(ValueError, refused),
            ):
                get_config(path, trust_remote_code=False, model_override_args=override)

    def _serve_rope(self, *, nested, loaded_type, override=None):
        values = _checkpoint(**({} if nested else FLAT_V4_ROPE))
        rope = values["rope_scaling"]
        (rope["compress"] if nested else rope).update(
            type=loaded_type, rope_type=loaded_type
        )
        path, overrides = self._write(values), {}
        if override is not None:
            overrides["rope_scaling"] = {"compress": override} if nested else override
        # Startup hooks read the checkpoint this way before the override applies.
        get_config(path, trust_remote_code=False)
        model = ModelConfig(
            path, trust_remote_code=False, model_override_args=json.dumps(overrides)
        )
        return model.hf_config.rope_parameters

    def test_compress_rope_type_is_judged_once_overridden(self):
        """The compressed layers run YaRN tables whatever type the config names, so
        another type must fail, unless an override naming either alias corrects it."""
        for nested in (True, False):
            for loaded_type, override in (
                ("linear", None),
                ("yarn", {"rope_type": "linear"}),
            ):
                with (
                    self.subTest(nested=nested, override=override),
                    self.assertRaisesRegex(ValueError, "type='linear' with factor=16"),
                ):
                    self._serve_rope(
                        nested=nested, loaded_type=loaded_type, override=override
                    )
            with self.subTest(nested=nested, corrected=True):
                rope = self._serve_rope(
                    nested=nested, loaded_type="linear", override={"type": "yarn"}
                )
                self.assertEqual((rope["type"], rope["rope_type"]), ("yarn", "yarn"))

    def test_only_a_sinkhorn_dspark_head_serves_as_draft(self):
        """The V4 draft layers run Sinkhorn hyper-connections and would silently
        mis-execute identity weights, even those of a bundled DSpark head."""

        def draft(algorithm, **overrides):
            return ModelConfig(
                self._write(_checkpoint(**overrides)),
                trust_remote_code=False,
                is_draft_model=True,
                speculative_algorithm=algorithm,
            )

        sinkhorn = dict(hc_residual_mode="sinkhorn")
        for refused, algorithm, overrides in (
            ("NextN draft layers", "EAGLE", sinkhorn),
            ("DSpark draft head", "DSPARK", sinkhorn),
            ("hc_residual_mode=identity", "DSPARK", dict(dspark_block_size=8)),
        ):
            with (
                self.subTest(refused=refused),
                self.assertRaisesRegex(ValueError, refused),
            ):
                draft(algorithm, **overrides)
        model = draft("DSPARK", dspark_block_size=8, **sinkhorn)
        self.assertEqual(model.hf_config.architectures, ["DeepseekV4ForCausalLMDSpark"])


if __name__ == "__main__":
    unittest.main()
