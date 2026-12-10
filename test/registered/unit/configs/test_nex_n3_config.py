"""NexN3 release config compatibility with the DeepSeek-V4 runtime."""

import copy
import json
import tempfile
import unittest
from functools import partial
from pathlib import Path

from sglang.srt.configs.model_config import (
    ModelConfig,
    _is_listed_hybrid_swa_model,
    is_deepseek_v4,
    is_piecewise_cuda_graph_disabled_model,
)
from sglang.srt.configs.nex_n3 import (
    NexN3Config,
    normalize_nex_n3_config,
    normalize_nex_n3_overrides,
)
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
    "num_hash_layers": 0,
    "scoring_func": "softmax",
    "topk_method": "noaux_tc",
    "rope_scaling": {
        "main": {"rope_type": "default", "rope_theta": 10000.0},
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
    "enable_hyper_connection": True,
    "enable_attnres": False,
    "csa_stage_mode": "sparse",
    "dsa_indexer_enabled": True,
    "dsa_indexer_use_for_attention": True,
    "layer_types": ["sliding_attention"] * 2
    + ["compressed_sparse_attention", "heavily_compressed_attention"] * 20
    + ["compressed_sparse_attention"],
}


def _checkpoint(**overrides):
    return copy.deepcopy({**NEX_N3, **overrides})


def _public_rope():
    public = _DeepseekV4ConfigAlias(rope_scaling=dict(PUBLIC_V4_YARN), rope_theta=10000)
    return get_rope_config(public)


def _assert_runtime_schema(test, config):
    test.assertEqual(config.architectures, ["NexN3ForCausalLM"])
    test.assertEqual(get_rope_config(config), _public_rope())
    test.assertEqual(config.compress_rope_theta, 160000)
    test.assertIs(config.router_fp32, True)
    test.assertEqual((config.n_dense_layers, config.first_k_dense_replace), (3, 3))
    test.assertEqual((config.scoring_func, config.topk_method), ("softmax", "noaux_tc"))
    test.assertEqual((config.num_nextn_predict_layers, config.num_hash_layers), (0, 0))
    # The checkpoint omits both group keys; V3's 8/4 default would read as grouped.
    test.assertEqual(config.topk_group, config.n_group)


class TestNexN3Config(CustomTestCase):
    def test_checkpoint_translates_to_runtime_schema(self):
        for rope_key in ("rope_scaling", "rope_parameters"):
            values = _checkpoint()
            values[rope_key] = values.pop("rope_scaling")
            with self.subTest(rope_key=rope_key):
                _assert_runtime_schema(self, NexN3Config(**values))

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

    def test_absent_and_null_keys(self):
        values = _checkpoint(num_nextn_predict_layers=None, num_hash_layers=None)
        del values["architectures"], values["n_dense_layers"]
        _assert_runtime_schema(self, NexN3Config(**values))
        del values["num_nextn_predict_layers"]
        self.assertEqual(NexN3Config(**values).num_nextn_predict_layers, 0)

    def test_every_architectures_spelling_serves_nex_n3(self):
        """NexN3 checkpoints name NexN3ForCausalLM, while legacy checkpoints may
        name DeepseekV4ForCausalLM or omit the key; all of these spellings and
        overrides must select NexN3ForCausalLM."""
        omitted = _checkpoint()
        del omitted["architectures"]
        for spelling, values in (
            ("nex_n3", _checkpoint()),
            ("legacy_v4", _checkpoint(architectures=["DeepseekV4ForCausalLM"])),
            ("omitted", omitted),
            ("null", _checkpoint(architectures=None)),
            ("empty", _checkpoint(architectures=[])),
        ):
            with self.subTest(spelling=spelling):
                config = NexN3Config(**values)
                self.assertEqual(config.architectures, ["NexN3ForCausalLM"])
        overrides = normalize_nex_n3_overrides(
            overrides={"architectures": ["DeepseekV4ForCausalLM"]},
            config=NexN3Config(**_checkpoint()),
        )
        self.assertEqual(overrides["architectures"], ["NexN3ForCausalLM"])

    def test_dense_layer_count_comes_from_either_key(self):
        """A null key defers to the other; two different counts are refused rather
        than letting the runtime and generic code read different dense layers."""
        for n_dense, first_k in ((None, 3), (3, None)):
            with self.subTest(n_dense_layers=n_dense, first_k_dense_replace=first_k):
                values = _checkpoint(
                    n_dense_layers=n_dense, first_k_dense_replace=first_k
                )
                config = NexN3Config(**values)
                self.assertEqual(
                    (config.n_dense_layers, config.first_k_dense_replace), (3, 3)
                )
        with self.assertRaisesRegex(ValueError, "first_k_dense_replace"):
            normalize_nex_n3_config({"n_dense_layers": 3, "first_k_dense_replace": 2})

    def test_absent_dense_keys_build_no_dense_layer(self):
        """DeepseekV3Config defaults first_k_dense_replace to 3; with neither key
        given, generic code must not see dense layers the runtime never builds."""
        values = _checkpoint()
        del values["n_dense_layers"], values["first_k_dense_replace"]
        config = NexN3Config(**values)
        self.assertEqual((config.n_dense_layers, config.first_k_dense_replace), (0, 0))

    def test_rejects_grouped_routing(self):
        """The runtime never limits routing to expert groups, so a grouped pair must
        fail even when its other half is a default or the loaded config's value."""
        for groups in ({"n_group": 2, "topk_group": 1}, {"topk_group": 4}):
            with (
                self.subTest(**groups),
                self.assertRaisesRegex(ValueError, "topk_group"),
            ):
                NexN3Config(**_checkpoint(**groups))
        config = NexN3Config(**_checkpoint())
        for overrides in ({"topk_group": 1}, {"n_group": 16}):
            with (
                self.subTest(overrides=overrides),
                self.assertRaisesRegex(ValueError, "topk_group"),
            ):
                normalize_nex_n3_overrides(overrides=overrides, config=config)

    def test_main_rope_must_be_unscaled(self):
        """Uncompressed layers run unscaled RoPE at main's rope_theta, so any other
        main setting would be silently dropped; the released main must still pass."""
        # Released NexN3 main branch; the head dims are DeepSeek-V4-Flash's.
        released_main = {
            "partial_rotary_factor": 0.125,
            "rope_theta": 10000.0,
            "rope_type": "default",
            "type": "default",
        }
        head_dims = {"qk_rope_head_dim": 64, "head_dim": 512}

        def normalize(main):
            values = _checkpoint(**head_dims)
            values["rope_scaling"]["main"] = main
            return normalize_nex_n3_config(values)

        self.assertEqual(normalize(released_main)["rope_theta"], 10000.0)
        for refused, main in (
            ("rope_scaling.main.", {**PUBLIC_V4_YARN, "rope_type": "yarn"}),
            ("main.factor=", {"rope_type": "default", "factor": 2.0}),
            (
                "main.partial_rotary_factor=",
                {**released_main, "partial_rotary_factor": 0.25},
            ),
        ):
            with self.subTest(main=main), self.assertRaisesRegex(ValueError, refused):
                normalize(main)

        config = NexN3Config(**_checkpoint(**head_dims))
        with self.assertRaisesRegex(ValueError, "main.partial_rotary_factor="):
            normalize_nex_n3_overrides(
                overrides={"rope_scaling": {"main": {"partial_rotary_factor": 0.25}}},
                config=config,
            )

    def test_normalization_is_idempotent(self):
        values = normalize_nex_n3_config(_checkpoint())
        self.assertEqual(normalize_nex_n3_config(values), values)

    def test_rejects_switches_the_runtime_ignores(self):
        for key, value in (
            ("csa_stage_mode", "dense"),
            ("dsa_indexer_enabled", False),
            ("dsa_indexer_use_for_attention", False),
            ("enable_attnres", True),
            ("enable_hyper_connection", False),
            ("dmodel_router_dtype", "fp32"),
            ("hc_residual_mode", "attnres"),
            ("hc_residual_mode", None),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                normalize_nex_n3_config({key: value})

    def test_dmodel_router_dtype_maps_to_router_fp32(self):
        """dmodel_router_dtype maps to router_fp32 and is consumed on load."""
        fp32 = NexN3Config(**_checkpoint(dmodel_router_dtype="float32"))
        self.assertIs(fp32.router_fp32, True)
        self.assertFalse(hasattr(fp32, "dmodel_router_dtype"))

        bf16 = NexN3Config(**_checkpoint(dmodel_router_dtype="bfloat16"))
        self.assertIs(bf16.router_fp32, False)
        self.assertFalse(hasattr(bf16, "dmodel_router_dtype"))


class TestNexN3LocalCheckpoint(CustomTestCase):
    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        (self.path / "config.json").write_text(json.dumps(NEX_N3))
        self.load = partial(get_config, directory.name, trust_remote_code=False)

    def test_save_and_reload(self):
        loaded = self.load()
        loaded.save_pretrained(self.path / "saved")
        reloaded = get_config(str(self.path / "saved"), trust_remote_code=False)
        for stage, config in (("loaded", loaded), ("reloaded", reloaded)):
            with self.subTest(stage=stage):
                self.assertIsInstance(config, NexN3Config)
                _assert_runtime_schema(self, config)

    def test_partial_overrides_stay_consistent(self):
        rope = {"main": {"rope_theta": 2e4}, "compress": {"factor": 32}}
        config = self.load(model_override_args={"rope_scaling": rope})
        _, params = _public_rope()
        expected = (2e4, {**params, "factor": 32, "rope_theta": 2e4})
        self.assertEqual(get_rope_config(config), expected)
        dense = self.load(model_override_args={"first_k_dense_replace": 2})
        self.assertEqual((dense.n_dense_layers, dense.first_k_dense_replace), (2, 2))
        router = self.load(model_override_args={"dmodel_router_dtype": "bfloat16"})
        self.assertIs(router.router_fp32, False)


class TestNexN3DraftModel(CustomTestCase):
    def _draft_config(self, algorithm, **overrides):
        model = object.__new__(ModelConfig)
        model.hf_config = model.hf_text_config = NexN3Config(**_checkpoint(**overrides))
        model.is_draft_model = True
        model.speculative_algorithm = algorithm
        return model

    def test_rejects_self_draft_after_bundled_dspark_check(self):
        sinkhorn = dict(hc_residual_mode="sinkhorn")
        with self.assertRaisesRegex(ValueError, "NextN"):
            self._draft_config("EAGLE", **sinkhorn)._config_draft_model()
        with self.assertRaisesRegex(ValueError, "DSpark"):
            self._draft_config("DSPARK", **sinkhorn)._config_draft_model()
        model = self._draft_config("DSPARK", dspark_block_size=8, **sinkhorn)
        model._config_draft_model()
        self.assertEqual(model.hf_config.architectures, ["DeepseekV4ForCausalLMDSpark"])

    def test_identity_checkpoint_is_refused_as_any_draft(self):
        """The V4 NextN and DSpark draft layers run Sinkhorn hyper-connections and
        would silently mis-execute identity weights, so even a bundled DSpark
        head must not bypass the guard."""
        for algorithm, bundled in (("DSPARK", True), (None, True), ("EAGLE", False)):
            model = self._draft_config(
                algorithm, **(dict(dspark_block_size=8) if bundled else {})
            )
            with (
                self.subTest(algorithm=algorithm),
                self.assertRaisesRegex(ValueError, "hc_residual_mode=identity"),
            ):
                model._config_draft_model()


class TestNexN3RuntimeArchitecture(CustomTestCase):
    def test_entry_class_matches_config_and_runs_the_v4_model(self):
        """The registry keys entry classes by __name__, so the adapter's architecture
        must name a registered class, and that class must be the V4 model."""
        from sglang.srt.models import nex_n3
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

        config = NexN3Config(**_checkpoint())
        self.assertEqual(
            [cls.__name__ for cls in nex_n3.EntryClass], config.architectures
        )
        self.assertTrue(issubclass(nex_n3.EntryClass[0], DeepseekV4ForCausalLM))

    def test_supported_serving_dispatch_routes_nex_n3(self):
        """Verify the concrete serving dispatch gates that NexN3 relies on:
        V4 attention/SWA/piecewise-CG identification, model override registration,
        boundary reduction default, OpenAI chat encoding, and auto parser selection."""
        from types import SimpleNamespace

        from sglang.srt.arg_groups.boundary_reduction import model_boundary_reduction
        from sglang.srt.arg_groups.model_override_base import _MODEL_OVERRIDE_FNS
        from sglang.srt.arg_groups.model_overrides import (
            deepseek_v4,
        )
        from sglang.srt.arg_groups.model_overrides import nex_n3 as nex_n3_override
        from sglang.srt.entrypoints.openai.chat_encoding import (
            resolve_chat_encoding_spec,
        )
        from sglang.srt.environ import envs
        from sglang.srt.parser.template_detection import _architecture_auto_parsers

        config = NexN3Config(**_checkpoint())
        self.assertTrue(is_deepseek_v4(config))
        self.assertTrue(is_piecewise_cuda_graph_disabled_model(config.architectures))
        self.assertTrue(
            _is_listed_hybrid_swa_model(
                model_architectures=config.architectures, hf_text_config=config
            )
        )
        self.assertIn(
            deepseek_v4._deepseek_v4_overrides,
            _MODEL_OVERRIDE_FNS["NexN3ForCausalLM"],
        )
        self.assertIn(
            nex_n3_override._nex_n3_overrides,
            _MODEL_OVERRIDE_FNS["NexN3ForCausalLM"],
        )
        for fixed_rs, expected in ((False, "rsv"), (True, "rs+rsv")):
            with (
                self.subTest(fixed_rs=fixed_rs),
                envs.SGLANG_DP_USE_REDUCE_SCATTER.override(fixed_rs),
            ):
                self.assertEqual(model_boundary_reduction(config), expected)
        self.assertEqual(
            resolve_chat_encoding_spec(
                hf_config=config,
                tokenizer=None,
                tool_call_parser=None,
            ),
            "dsv4",
        )
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "config.json").write_text(json.dumps(NEX_N3))
            fake_server_args = SimpleNamespace(
                model_path=directory,
                revision=None,
                trust_remote_code=False,
                model_config_parser="auto",
            )
            self.assertEqual(
                _architecture_auto_parsers(
                    fake_server_args, ("reasoning_parser", "tool_call_parser")
                ),
                {"reasoning_parser": "deepseek-v4", "tool_call_parser": "deepseekv4"},
            )


if __name__ == "__main__":
    unittest.main()
