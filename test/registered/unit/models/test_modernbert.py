"""ModernBERT layers against transformers, the gated MLP's shards, the KV pool and
cache settings that the default flags resolve to, and the local attention mask."""

import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.masking_utils import (
    create_bidirectional_mask,
    create_bidirectional_sliding_window_mask,
)
from transformers.models.modernbert.configuration_modernbert import ModernBertConfig
from transformers.models.modernbert.modeling_modernbert import (
    ModernBertEncoderLayer as HFModernBertEncoderLayer,
)
from transformers.models.modernbert.modeling_modernbert import (
    ModernBertModel as HFModernBertModel,
)
from transformers.models.modernbert.modeling_modernbert import (
    ModernBertRotaryEmbedding,
)

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.environ import envs
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import base as rope_base
from sglang.srt.layers.rotary_embedding import factory as rope_factory
from sglang.srt.managers.utils import (
    get_input_length_error,
    get_request_length_limits,
)
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    check_layer_types_hybrid_swa_split,
)
from sglang.srt.models.modernbert import (
    ModernBertEncoderLayer,
    ModernBertModel,
)
from sglang.srt.runtime_context import get_memory, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Layer 1 is local: global_attn_every_n_layers=2 makes layer 0 global. A
# local_attention of 16 keeps the layer cheap while putting the table bound
# within reach of a 48-token input.
CONFIG = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    global_attn_every_n_layers=2,
    local_attention=16,
    max_position_embeddings=64,
    vocab_size=99,
    attention_bias=True,
)
LOCAL_LAYER = 1

# HF layer parameter -> SGLang layer parameter, at tp=1.
WEIGHTS = {
    "attn_norm.weight": "attn_norm.weight",
    "attn.Wqkv.weight": "attention.qkv_proj.weight",
    "attn.Wqkv.bias": "attention.qkv_proj.bias",
    "attn.Wo.weight": "attention.out_proj.weight",
    "attn.Wo.bias": "attention.out_proj.bias",
    "mlp_norm.weight": "mlp_norm.weight",
    "mlp.Wi.weight": "mlp.gate_up_proj.weight",
    "mlp.Wo.weight": "mlp.down_proj.weight",
}


def _config(**overrides):
    config = ModernBertConfig(**{**CONFIG, **overrides})
    # from_pretrained sets the attention implementation; the mask builder
    # reads it to decide which mask to materialize.
    config._attn_implementation = "sdpa"
    return config


def _publish(tp_size):
    reset_context()
    publish(ServerArgs(model_path="dummy", device="cpu", tp_size=tp_size), role="test")


def _use_native_rope(test_case):
    # _is_cpu is False in the CPU suite (it needs SGLANG_USE_CPU_ENGINE), and
    # without CUDA either, RotaryEmbedding imports the vllm kernel.
    for patcher in (
        patch.object(rope_base, "_is_cpu", True),
        patch.object(rope_factory, "_ROPE_DICT", {}),
    ):
        patcher.start()
        test_case.addCleanup(patcher.stop)


def _bidirectional_attention(q, k, v, layer, forward_batch, save_kv_cache):
    heads = (layer.tp_q_head_num, layer.head_dim)
    q, k, v = (x.reshape(1, -1, *heads).transpose(1, 2) for x in (q, k, v))
    output = F.scaled_dot_product_attention(q, k, v, scale=layer.scaling)
    return output.transpose(1, 2).reshape(-1, heads[0] * heads[1])


class _LayerParityCase(CustomTestCase):
    def setUp(self):
        _publish(tp_size=1)
        self.addCleanup(reset_context)
        _use_native_rope(self)
        torch.manual_seed(0)

    def _assert_layer_matches_hf(self, config, layer_id, num_tokens):
        layer_type = config.layer_types[layer_id]
        hf_layer = HFModernBertEncoderLayer(config, layer_idx=layer_id).eval()
        sgl_layer = ModernBertEncoderLayer(config, layer_id=layer_id).eval()
        params = dict(sgl_layer.named_parameters())
        # Every SGLang parameter must be covered, so a renamed or added
        # parameter cannot silently keep its random init.
        sources = {WEIGHTS[name]: p for name, p in hf_layer.named_parameters()}
        self.assertEqual(set(params), set(sources))

        hidden_states = torch.randn(1, num_tokens, config.hidden_size)
        positions = torch.arange(num_tokens)
        mask_kwargs = dict(
            config=config, inputs_embeds=hidden_states, attention_mask=None
        )
        attention_mask = {
            "full_attention": create_bidirectional_mask,
            "sliding_attention": create_bidirectional_sliding_window_mask,
        }[layer_type](**mask_kwargs)
        with torch.no_grad():
            for name, source in sources.items():
                self.assertEqual(params[name].shape, source.shape, name)
                params[name].copy_(source)
            expected = hf_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=ModernBertRotaryEmbedding(config)(
                    hidden_states, positions[None], layer_type
                ),
            )
            # A full layer goes through the attention backend, whose kernels
            # need a GPU; a sliding layer runs its own SDPA.
            backend = SimpleNamespace(forward=_bidirectional_attention)
            with forward_context(ForwardContext(attn_backend=backend)):
                actual = sgl_layer(
                    hidden_states[0],
                    SimpleNamespace(
                        positions=positions,
                        extend_seq_lens_cpu=[num_tokens],
                        forward_mode=ForwardMode.EXTEND,
                        global_num_token_non_padded_cpu=num_tokens,
                    ),
                )
        torch.testing.assert_close(actual, expected[0], atol=1e-3, rtol=1e-4)


class TestModernBertLocalLayerRope(_LayerParityCase):
    def test_matches_hf_past_the_window(self):
        """A local layer rotates true positions past its window, as transformers does."""
        config = _config()
        # Clamping positions to the window is harmless up to its size, so only
        # the longer input can expose it.
        for num_tokens in (config.local_attention, 3 * config.local_attention):
            with self.subTest(num_tokens=num_tokens):
                self._assert_layer_matches_hf(config, LOCAL_LAYER, num_tokens)


class TestModernBertLayerTypes(_LayerParityCase):
    def test_each_layer_follows_layer_types(self):
        """Each layer takes its window and theta from its layer_types entry."""
        # No period describes this list, and transformers 5 writes new configs
        # without global_attn_every_n_layers.
        config = _config(
            num_hidden_layers=4,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "full_attention",
                "sliding_attention",
            ],
        )
        del config.global_attn_every_n_layers
        for layer_id, layer_type in enumerate(config.layer_types):
            with self.subTest(layer_id=layer_id, layer_type=layer_type):
                self._assert_layer_matches_hf(
                    config, layer_id, 3 * config.local_attention
                )


class TestModernBertLayerLayoutOverrides(_LayerParityCase):
    """A layer-count, layer-list or legacy-period override decides the layout."""

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        # Period 3 derives [full, sliding, sliding, full], and a checkpoint saved
        # by transformers 5 carries that list next to the scalar.
        self._derived = f"{self._tmp.name}/derived"
        derived = _config(num_hidden_layers=4, global_attn_every_n_layers=3)
        derived.architectures = ["ModernBertForMaskedLM"]
        derived.save_pretrained(self._derived)
        # A checkpoint whose own list disagrees with the scalar it also carries.
        self._listed = f"{self._tmp.name}/listed"
        listed = _config(
            num_hidden_layers=4,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "full_attention",
                "sliding_attention",
            ],
        )
        listed.architectures = ["ModernBertForMaskedLM"]
        listed.save_pretrained(self._listed)
        # The same list with the scalar removed: a layer count has nothing to
        # extend it with, which a checkpoint from transformers 5 really looks like.
        self._noperiod = f"{self._tmp.name}/noperiod"
        listed.save_pretrained(self._noperiod)
        with open(f"{self._noperiod}/config.json") as handle:
            saved = json.load(handle)
        saved.pop("global_attn_every_n_layers")
        with open(f"{self._noperiod}/config.json", "w") as handle:
            json.dump(saved, handle)

    def _global_layers(self, model_path, override=None):
        """The layer ids the built model treats as global."""
        kwargs = {}
        if override is not None:
            kwargs["model_override_args"] = json.dumps(override)
        model = ModernBertModel(ModelConfig(model_path, **kwargs).hf_config)
        return [
            layer_id
            for layer_id, layer in enumerate(model.encoder.layers)
            if layer.attention.is_global_layer
        ]

    def test_a_period_override_sets_the_schedule_the_scalar_alone_gave(self):
        """A period override picks layers 0 and 2, over the checkpoint's list too."""
        for name in ("derived", "listed"):
            for period in (2, 2.0):
                with self.subTest(name=name, period=period):
                    self.assertEqual(
                        self._global_layers(
                            getattr(self, f"_{name}"),
                            {"global_attn_every_n_layers": period},
                        ),
                        [0, 2],
                    )

    def test_a_non_positive_period_makes_every_layer_global(self):
        """A period of 0 meant no local layers, and still does."""
        self.assertEqual(
            self._global_layers(self._derived, {"global_attn_every_n_layers": 0}),
            [0, 1, 2, 3],
        )

    def test_a_checkpoint_carrying_a_legacy_period_keeps_its_schedule(self):
        """A legacy period in config.json alone changes nothing and raises nothing."""
        expected = {"derived": [0, 3], "listed": [1, 2]}
        for name, global_layers in expected.items():
            with self.subTest(name=name):
                self.assertEqual(
                    self._global_layers(getattr(self, f"_{name}")), global_layers
                )

    def test_naming_both_the_period_and_layer_types_is_refused(self):
        """Both keys would drop one of them, so loading names both and says which."""
        override = {
            "global_attn_every_n_layers": 2,
            "layer_types": ["full_attention"] * 4,
        }
        with self.assertRaises(ValueError) as raised:
            self._global_layers(self._derived, override)
        for key in ("layer_types", "global_attn_every_n_layers"):
            self.assertIn(key, str(raised.exception))

    def test_a_period_that_is_not_a_whole_number_is_refused(self):
        """A period that is not a whole number cannot describe a schedule."""
        with self.assertRaisesRegex(
            ValueError, "'global_attn_every_n_layers'.*whole number"
        ):
            self._global_layers(self._derived, {"global_attn_every_n_layers": 2.5})

    def test_a_layer_count_override_extends_the_checkpoints_schedule(self):
        """A longer layer count keeps the checkpoint's kinds and extends them."""
        # A dummy-weight run builds the model from config.json alone, so a count
        # above the checkpoint's is an architecture test, not a bad input.
        # The derived checkpoint extends with its own period 3, so layer 4 is
        # local; the listed one extends its custom prefix with its period 2.
        expected = {"derived": [0, 3], "listed": [1, 2, 4]}
        for name, global_layers in expected.items():
            with self.subTest(name=name):
                self.assertEqual(
                    self._global_layers(
                        getattr(self, f"_{name}"), {"num_hidden_layers": 5}
                    ),
                    global_layers,
                )

    def test_a_layer_count_and_period_override_build_the_whole_list(self):
        """A count with a period rebuilds every layer from the period."""
        for name in ("derived", "listed"):
            with self.subTest(name=name):
                self.assertEqual(
                    self._global_layers(
                        getattr(self, f"_{name}"),
                        {"num_hidden_layers": 5, "global_attn_every_n_layers": 2.0},
                    ),
                    [0, 2, 4],
                )

    def test_a_layer_count_without_a_period_to_extend_is_refused(self):
        """A count that needs more kinds than exist, and no period, names both."""
        with self.assertRaises(ValueError) as raised:
            self._global_layers(self._noperiod, {"num_hidden_layers": 5})
        message = str(raised.exception)
        for key in ("num_hidden_layers", "layer_types"):
            self.assertIn(key, message)

    def test_an_override_list_that_cannot_name_every_layer_is_refused(self):
        """A null, non-list or short layer_types says which key and what it needs."""
        four = ["full_attention"] * 4
        cases = {
            "null": {"layer_types": None},
            "not a list": {"layer_types": "full_attention"},
            "too short": {"layer_types": ["full_attention"]},
            "too short for the count": {
                "num_hidden_layers": 5,
                "layer_types": four,
            },
        }
        for name, override in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as raised:
                    self._global_layers(self._derived, override)
                self.assertIn("layer_types", str(raised.exception))

    def test_an_override_list_that_already_names_every_layer_is_kept(self):
        """A list at or beyond the layer count is used as it stands."""
        listed = [
            "sliding_attention",
            "full_attention",
            "full_attention",
            "sliding_attention",
        ]
        cases = {
            "same length": ({"layer_types": listed}, [1, 2]),
            "longer than the count": (
                {"num_hidden_layers": 2, "layer_types": listed},
                [1],
            ),
        }
        for name, (override, global_layers) in cases.items():
            with self.subTest(name=name):
                self.assertEqual(
                    self._global_layers(self._derived, override), global_layers
                )


class TestModernBertRopeType(_LayerParityCase):
    def test_unsupported_rope_type_is_refused(self):
        """A scaled rope_type raises a ValueError that names the kind and the type."""
        yarn = dict(
            rope_type="yarn",
            factor=4.0,
            original_max_position_embeddings=16,
            rope_theta=10000.0,
        )
        default = dict(rope_type="default", rope_theta=10000.0)
        for layer_type in ("full_attention", "sliding_attention"):
            rope_parameters = {
                "full_attention": default,
                "sliding_attention": default,
                layer_type: yarn,
            }
            with self.subTest(layer_type=layer_type):
                with self.assertRaisesRegex(ValueError, f"{layer_type}.*'yarn'"):
                    ModernBertModel(_config(rope_parameters=rope_parameters))

    def test_a_kind_without_a_rope_type_names_the_kind(self):
        """A kind dict that names no rope_type raises and says which kind."""
        config = _config()
        config.rope_parameters["full_attention"].pop("rope_type")
        with self.assertRaisesRegex(ValueError, "full_attention.*rope_type"):
            ModernBertModel(config)


class TestModernBertRopeOverride(_LayerParityCase):
    """Each layer kind gets the theta its override names, and nothing else."""

    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        config = _config()
        config.architectures = ["ModernBertForMaskedLM"]
        config.save_pretrained(self._tmp.name)

    def _bases(self, override):
        model_config = ModelConfig(
            self._tmp.name, model_override_args=json.dumps(override)
        )
        model = ModernBertModel(model_config.hf_config)
        bases = {}
        for layer in model.encoder.layers:
            kind = (
                "full_attention"
                if layer.attention.is_global_layer
                else "sliding_attention"
            )
            bases.setdefault(kind, set()).add(float(layer.attention.rotary_emb.base))
        return {kind: sorted(values) for kind, values in bases.items()}

    def test_a_typed_per_kind_override_leaves_the_other_kind_alone(self):
        """A per-kind override with its rope_type sets that kind's theta only."""
        cases = {
            "full only": (
                {
                    "rope_parameters": {
                        "full_attention": {"rope_type": "default", "rope_theta": 200000}
                    }
                },
                {"full_attention": [200000.0], "sliding_attention": [10000.0]},
            ),
            "sliding only": (
                {
                    "rope_parameters": {
                        "sliding_attention": {
                            "rope_type": "default",
                            "rope_theta": 20000,
                        }
                    }
                },
                {"full_attention": [160000.0], "sliding_attention": [20000.0]},
            ),
            "both": (
                {
                    "rope_parameters": {
                        "full_attention": {
                            "rope_type": "default",
                            "rope_theta": 200000,
                        },
                        "sliding_attention": {
                            "rope_type": "default",
                            "rope_theta": 20000,
                        },
                    }
                },
                {"full_attention": [200000.0], "sliding_attention": [20000.0]},
            ),
        }
        for name, (override, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(self._bases(override), expected)

    def test_a_theta_only_override_keeps_the_checkpoints_rope_type(self):
        """A per-kind theta override sets the theta and keeps the checkpoint's type."""
        override = {"rope_parameters": {"full_attention": {"rope_theta": 200000}}}
        self.assertEqual(
            self._bases(override),
            {"full_attention": [200000.0], "sliding_attention": [10000.0]},
        )

    def test_a_scalar_theta_overrides_the_per_kind_dict(self):
        """A legacy scalar key in the override sets its own kind's theta."""
        cases = {
            "global": (
                {"global_rope_theta": 200000},
                {"full_attention": [200000.0], "sliding_attention": [10000.0]},
            ),
            "local": (
                {"local_rope_theta": 20000},
                {"full_attention": [160000.0], "sliding_attention": [20000.0]},
            ),
        }
        for name, (override, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(self._bases(override), expected)

    def test_a_kind_without_a_theta_names_itself(self):
        """A kind with no theta left raises an error that names the kind."""
        config = _config()
        config.rope_parameters["full_attention"].pop("rope_theta")
        config.global_rope_theta = None
        with self.assertRaisesRegex(ValueError, "full_attention.*rope_theta"):
            ModernBertModel(config)

    def test_a_scaling_field_with_the_default_type_is_refused(self):
        """A factor default RoPE cannot apply raises and names the kind."""
        override = {"rope_parameters": {"full_attention": {"factor": 2.0}}}
        with self.assertRaisesRegex(ValueError, "full_attention.*factor"):
            self._bases(override)

    def test_a_scaled_rope_under_the_legacy_key_is_refused(self):
        """An override that spells YaRN as `type` is refused, not ignored."""
        for layer_type in ("full_attention", "sliding_attention"):
            override = {
                "rope_parameters": {
                    layer_type: {"type": "yarn", "factor": 2.0, "rope_theta": 10000.0}
                }
            }
            with self.subTest(layer_type=layer_type):
                with self.assertRaisesRegex(ValueError, f"{layer_type}.*'yarn'"):
                    self._bases(override)

    def test_a_legacy_rope_scaling_yarn_in_config_json_is_refused(self):
        """A config with the scalar thetas and rope_scaling yarn is refused, not defaulted."""
        config = _config()
        config.architectures = ["ModernBertForMaskedLM"]
        with tempfile.TemporaryDirectory() as model_path:
            config.save_pretrained(model_path)
            with open(f"{model_path}/config.json") as handle:
                saved = json.load(handle)
            saved.pop("rope_parameters", None)
            saved["global_rope_theta"] = 160000.0
            saved["local_rope_theta"] = 10000.0
            saved["rope_scaling"] = {"type": "yarn", "factor": 2.0}
            with open(f"{model_path}/config.json", "w") as handle:
                json.dump(saved, handle)
            # Loading applies rope_scaling over the default dicts and leaves both
            # keys behind: rope_type says default while type says yarn.
            model_config = ModelConfig(model_path)
            full = model_config.hf_config.rope_parameters["full_attention"]
            self.assertEqual(full["rope_type"], "default")
            self.assertEqual(full["type"], "yarn")
            with self.assertRaisesRegex(ValueError, "full_attention.*'yarn'"):
                ModernBertModel(model_config.hf_config)

    def test_a_theta_only_override_on_a_yarn_checkpoint_is_refused(self):
        """A theta-only override cannot strip a checkpoint's YaRN type."""
        yarn = {
            "rope_type": "yarn",
            "factor": 2.0,
            "rope_theta": 160000.0,
            "original_max_position_embeddings": 64,
        }
        config = _config(
            rope_parameters={
                "full_attention": dict(yarn),
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            }
        )
        config.architectures = ["ModernBertForMaskedLM"]
        with tempfile.TemporaryDirectory() as model_path:
            config.save_pretrained(model_path)
            override = {"rope_parameters": {"full_attention": {"rope_theta": 200000}}}
            model_config = ModelConfig(
                model_path, model_override_args=json.dumps(override)
            )
            with self.assertRaisesRegex(ValueError, "full_attention.*rope_type"):
                ModernBertModel(model_config.hf_config)

    def test_a_type_switch_drops_the_previous_types_fields(self):
        """Naming a new rope_type drops the YaRN fields and the model builds."""
        yarn = {
            "rope_type": "yarn",
            "factor": 2.0,
            "rope_theta": 160000.0,
            "original_max_position_embeddings": 64,
        }
        config = _config(
            rope_parameters={
                "full_attention": dict(yarn),
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            }
        )
        config.architectures = ["ModernBertForMaskedLM"]
        with tempfile.TemporaryDirectory() as model_path:
            config.save_pretrained(model_path)
            override = {
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "default",
                        "rope_theta": 160000.0,
                    }
                }
            }
            model_config = ModelConfig(
                model_path, model_override_args=json.dumps(override)
            )
            self.assertEqual(
                model_config.hf_config.rope_parameters["full_attention"],
                {"rope_type": "default", "rope_theta": 160000.0},
            )
            model = ModernBertModel(model_config.hf_config)
            self.assertEqual(
                float(model.encoder.layers[0].attention.rotary_emb.base), 160000.0
            )


class TestModernBertContextLength(_LayerParityCase):
    """A longer resolved context reaches the layer's rope table."""

    def test_a_layer_runs_past_max_position_embeddings(self):
        """With context_len 96 the layer matches transformers at 96 tokens."""
        config = _config()
        config.architectures = ["ModernBertForMaskedLM"]
        with tempfile.TemporaryDirectory() as model_path:
            config.save_pretrained(model_path)
            # Only the variable may widen the context here: the CI switch that
            # also allows it is off, so this fails if the variable stops working.
            with (
                envs.SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN.override(True),
                envs.SGLANG_IS_IN_CI.override(False),
            ):
                model_config = ModelConfig(model_path, context_length=96)
            resolved = model_config.hf_config
            # A checkpoint carries no attention implementation; the mask
            # builder reads it to decide which mask to materialize.
            resolved._attn_implementation = "sdpa"
            self.assertEqual(resolved.context_len, 96)
            self.assertEqual(resolved.max_position_embeddings, 64)
            for layer_id in (0, LOCAL_LAYER):
                with self.subTest(layer_id=layer_id):
                    self._assert_layer_matches_hf(resolved, layer_id, 96)

    def test_a_direct_config_sizes_the_table_from_max_sequence_length(self):
        """A directly built config sizes both tables from max_sequence_length."""
        config = _config(max_sequence_length=96)
        self.assertFalse(hasattr(config, "context_len"))
        for layer_id in (0, LOCAL_LAYER):
            with self.subTest(layer_id=layer_id):
                self._assert_layer_matches_hf(config, layer_id, 96)


class TestModernBertBareEncoderCheckpoint(CustomTestCase):
    """A checkpoint saved from the bare encoder loads every encoder weight."""

    def setUp(self):
        _publish(tp_size=1)
        self.addCleanup(reset_context)
        _use_native_rope(self)

    def test_every_encoder_weight_lands(self):
        """`layers.N...` and `final_norm` are renamed, not skipped."""
        config = _config(pad_token_id=0)
        config.architectures = ["ModernBertModel"]
        checkpoint = {
            name: torch.full_like(tensor, 0.5)
            for name, tensor in HFModernBertModel(config).state_dict().items()
        }
        model = ModernBertModel(config)
        model.load_weights(list(checkpoint.items()))
        for name, param in model.encoder.named_parameters():
            with self.subTest(name=name):
                torch.testing.assert_close(param, torch.full_like(param, 0.5))


class TestModernBertGatedMlpShard(CustomTestCase):
    """The fused Wi loads unchanged at tp=1 and shards both halves at tp=2."""

    def setUp(self):
        torch.manual_seed(0)
        self.config = _config()
        self.weight = torch.randn(
            2 * self.config.intermediate_size, self.config.hidden_size
        )
        _use_native_rope(self)

    def tearDown(self):
        reset_context()

    def _loaded_local_weight(self, tp_size, tp_rank):
        _publish(tp_size=tp_size)
        with parallel_scope(tp_rank=tp_rank, attn_tp_rank=tp_rank):
            model = ModernBertModel(self.config)
            model.load_weights([("model.layers.1.mlp.Wi.weight", self.weight)])
            param = dict(model.named_parameters())[
                "encoder.layers.1.mlp.gate_up_proj.weight"
            ]
            return param.detach().clone()

    def test_single_rank_keeps_the_fused_layout(self):
        """At tp=1 the loaded weight equals the checkpoint's fused tensor."""
        torch.testing.assert_close(
            self._loaded_local_weight(tp_size=1, tp_rank=0), self.weight
        )

    def test_each_rank_holds_both_halves(self):
        """At tp=2 each rank holds its slice of the input half and of the gate half."""
        intermediate = self.config.intermediate_size
        shard = intermediate // 2
        for tp_rank in (0, 1):
            local = self._loaded_local_weight(tp_size=2, tp_rank=tp_rank)
            rows = slice(tp_rank * shard, (tp_rank + 1) * shard)
            input_half, gate_half = local.split(shard, dim=0)
            torch.testing.assert_close(input_half, self.weight[rows])
            torch.testing.assert_close(gate_half, self.weight[intermediate:][rows])


class TestModernBertDefaultFlags(CustomTestCase):
    def setUp(self):
        _publish(tp_size=1)
        self.addCleanup(reset_context)
        _use_native_rope(self)

    def test_default_flags_pass_the_hybrid_swa_split_check(self):
        """The default flags resolve to one KV pool that fits every built layer."""
        config = _config()
        config.architectures = ["ModernBertForMaskedLM"]
        with tempfile.TemporaryDirectory() as model_path:
            config.save_pretrained(model_path)
            server_args = ServerArgs(model_path=model_path, device="cpu")
            # The launcher's own resolution path, which is what applies the
            # per-model override declarations.
            server_args.resolve_once()
            model_config = ModelConfig.from_server_args(server_args)
            model = ModernBertModel(model_config.hf_config)
            # The guard model_runner._prepare_loaded_model runs. It only applies
            # while the config still asks for two KV pools.
            if model_config.is_layer_types_hybrid_swa:
                check_layer_types_hybrid_swa_split(
                    model=model, model_config=model_config
                )
            self.assertTrue(model_config.disable_hybrid_swa_memory)
            self.assertFalse(model_config.is_layer_types_hybrid_swa)
            # The override keeps every RadixAttention on the full pool; a real
            # window there would contradict the single-pool declaration.
            windows = [
                module.sliding_window_size
                for module in model.modules()
                if isinstance(module, RadixAttention)
            ]
            self.assertTrue(windows)
            self.assertEqual(set(windows), {-1})
            # A cached prefix and a prefill chunk both leave the in-model window
            # blind to the tokens outside the extend batch, so neither may
            # split the request: the embedding spec turns both off.
            resolved = resolving_view(server_args)
            self.assertTrue(resolved.disable_radix_cache)
            self.assertEqual(resolved.chunked_prefill_size, -1)
            # What the pool builder reads: a cache that holds nothing, so a
            # repeat request cannot hit a prefix (the pool itself needs a GPU).
            publish(server_args, role="scheduler")
            self.assertTrue(get_memory().disable_radix_cache)


class TestModernBertHierarchicalCache(CustomTestCase):
    def test_hierarchical_cache_is_refused_at_startup(self):
        """--enable-hierarchical-cache is refused while the launch resolves."""
        config = _config()
        config.architectures = ["ModernBertForMaskedLM"]
        with tempfile.TemporaryDirectory() as model_path:
            config.save_pretrained(model_path)
            refused = ServerArgs(
                model_path=model_path, device="cpu", enable_hierarchical_cache=True
            )
            with self.assertRaises(ValueError) as raised:
                refused.resolve_once()
            message = str(raised.exception)
            self.assertIn("ModernBERT", message)
            for flag in ("--enable-hierarchical-cache", "--disable-radix-cache"):
                self.assertIn(flag, message)


class TestModernBertAttentionDP(CustomTestCase):
    """Attention DP: the KV pool sizes by attn-TP while the model shards by TP."""

    def _checkpoint(self, model_path):
        config = _config()
        config.architectures = ["ModernBertForMaskedLM"]
        config.save_pretrained(model_path)
        return config

    def test_attn_dp_above_one_is_refused_at_startup(self):
        """--attn-dp-size 2 would give the pool 4 heads where a rank writes 2."""
        with tempfile.TemporaryDirectory() as model_path:
            self._checkpoint(model_path)
            refused = ServerArgs(
                model_path=model_path, device="cpu", tp_size=2, attn_dp_size=2
            )
            with self.assertRaises(ValueError) as raised:
                refused.resolve_once()
            message = str(raised.exception)
            self.assertIn("ModernBERT", message)
            self.assertIn("--attn-dp-size", message)

    def test_attn_cp_above_one_is_refused_at_startup(self):
        """--attn-cp-size 2 narrows the width the pool sizes by, not the model's."""
        with tempfile.TemporaryDirectory() as model_path:
            self._checkpoint(model_path)
            refused = ServerArgs(
                model_path=model_path, device="cpu", tp_size=4, attn_cp_size=2
            )
            with self.assertRaises(ValueError) as raised:
                refused.resolve_once()
            message = str(raised.exception)
            self.assertIn("--attn-cp-size", message)
            self.assertNotIn("--attn-dp-size", message)

    def test_dcp_above_one_is_refused_at_startup(self):
        """--dcp-size 2 shards the pool over the replicated KV groups only."""
        with tempfile.TemporaryDirectory() as model_path:
            self._checkpoint(model_path)
            refused = ServerArgs(
                model_path=model_path, device="cpu", tp_size=4, dcp_size=2
            )
            with self.assertRaises(ValueError) as raised:
                refused.resolve_once()
            message = str(raised.exception)
            self.assertIn("--dcp-size", message)
            self.assertNotIn("--attn-dp-size", message)

    def test_dwdp_is_named_as_the_cause_of_attention_dp(self):
        """--dwdp-size sets attention DP itself, so its advice must name it."""
        with tempfile.TemporaryDirectory() as model_path:
            self._checkpoint(model_path)
            refused = ServerArgs(
                model_path=model_path, device="cpu", tp_size=2, dwdp_size=2
            )
            with self.assertRaises(ValueError) as raised:
                refused.resolve_once()
            message = str(raised.exception)
            self.assertIn("--dwdp-size", message)
            self.assertNotIn("--attn-dp-size", message)

    def test_a_non_positive_attn_dp_keeps_the_generic_refusal(self):
        """A zero or negative width is not this guard's input: the launcher names it."""
        with tempfile.TemporaryDirectory() as model_path:
            self._checkpoint(model_path)
            for value in (0, -1):
                with self.subTest(value=value):
                    refused = ServerArgs(
                        model_path=model_path,
                        device="cpu",
                        tp_size=2,
                        attn_dp_size=value,
                    )
                    with self.assertRaises(ValueError) as raised:
                        refused.resolve_once()
                    message = str(raised.exception)
                    self.assertIn("--attn-dp-size must be positive", message)
                    self.assertNotIn("ModernBERT shards its heads", message)

    def test_a_zero_attn_cp_still_resolves(self):
        """--attn-cp-size 0 reached no refusal before this check and still does not."""
        with tempfile.TemporaryDirectory() as model_path:
            self._checkpoint(model_path)
            resolved = ServerArgs(
                model_path=model_path, device="cpu", tp_size=2, attn_cp_size=0
            )
            resolved.resolve_once()
            self.assertEqual(resolving_view(resolved).attn_cp_size, 0)

    def test_attn_dp_one_keeps_the_pool_and_the_model_in_step(self):
        """At attention DP 1 the pool's head count is the model's per-rank heads."""
        with tempfile.TemporaryDirectory() as model_path:
            config = self._checkpoint(model_path)
            resolved = ServerArgs(
                model_path=model_path, device="cpu", tp_size=2, attn_dp_size=1
            )
            resolved.resolve_once()
            self.assertEqual(resolving_view(resolved).attn_dp_size, 1)
            model_config = ModelConfig.from_server_args(resolved)
            per_rank = config.num_attention_heads // 2
            self.assertEqual(model_config.get_num_kv_heads(2, 1), per_rank)
            self.assertNotEqual(model_config.get_num_kv_heads(1, 1), per_rank)


class TestModernBertPrefillBudget(CustomTestCase):
    """Chunking is off, so the served context stops at the checkpoint's window."""

    def _checkpoint(self, model_path, **overrides):
        config = _config(**overrides)
        config.architectures = ["ModernBertForMaskedLM"]
        config.save_pretrained(model_path)
        return config

    def _limits(self, resolved):
        model_config = ModelConfig.from_server_args(resolved)
        return model_config, get_request_length_limits(
            model_config.context_len,
            240918,
            dllm_block_size=0,
            num_reserved_tokens=0,
        )

    def test_an_override_above_the_declared_context_is_capped(self):
        """--context-length 32768 on an 8192 checkpoint would admit 32762 whole."""
        with tempfile.TemporaryDirectory() as model_path:
            self._checkpoint(model_path, max_position_embeddings=8192)
            with envs.SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN.override(True):
                resolved = ServerArgs(
                    model_path=model_path, device="cpu", context_length=32768
                )
                resolved.resolve_once()
                model_config, (_, max_req_input_len) = self._limits(resolved)
            self.assertEqual(model_config.context_len, 8192)
            self.assertEqual(max_req_input_len, 8186)
            for length in (12288, 14336, 32700):
                with self.subTest(length=length):
                    self.assertIsNotNone(
                        get_input_length_error(
                            length, max_req_input_len, is_multimodal=False
                        )
                    )
            self.assertIsNone(
                get_input_length_error(8186, max_req_input_len, is_multimodal=False)
            )

    def test_a_checkpoint_above_the_budget_is_capped_at_the_budget(self):
        """A checkpoint declaring 32768 still may not exceed the prefill budget."""
        with tempfile.TemporaryDirectory() as model_path:
            self._checkpoint(model_path, max_position_embeddings=32768)
            resolved = ServerArgs(model_path=model_path, device="cpu")
            resolved.resolve_once()
            model_config, (_, max_req_input_len) = self._limits(resolved)
            self.assertEqual(model_config.context_len, 16384)
            self.assertEqual(max_req_input_len, 16378)
            self.assertIsNone(
                get_input_length_error(16378, max_req_input_len, is_multimodal=False)
            )

    def test_a_context_below_the_declared_window_is_never_raised(self):
        """--context-length 4096 on an 8192 checkpoint stays 4096, not the window."""
        with tempfile.TemporaryDirectory() as model_path:
            self._checkpoint(model_path, max_position_embeddings=8192)
            resolved = ServerArgs(
                model_path=model_path, device="cpu", context_length=4096
            )
            resolved.resolve_once()
            model_config, (_, max_req_input_len) = self._limits(resolved)
            self.assertEqual(model_config.context_len, 4096)
            self.assertEqual(max_req_input_len, 4090)

    def test_a_declared_zero_leaves_the_launch_as_it_was(self):
        """A checkpoint declaring 0 must not cap the launch to a 0-token context."""
        with tempfile.TemporaryDirectory() as model_path:
            self._checkpoint(model_path, max_position_embeddings=0)
            with envs.SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN.override(True):
                resolved = ServerArgs(
                    model_path=model_path, device="cpu", context_length=4096
                )
                resolved.resolve_once()
                model_config, (_, max_req_input_len) = self._limits(resolved)
            self.assertEqual(model_config.context_len, 4096)
            self.assertEqual(max_req_input_len, 4090)

    def test_a_checkpoint_inside_the_budget_keeps_its_context(self):
        """16000 declared is under the budget, and 8192 is what it always served."""
        for declared, served, admitted in ((16000, 16000, 15994), (8192, 8192, 8186)):
            with self.subTest(declared=declared):
                with tempfile.TemporaryDirectory() as model_path:
                    self._checkpoint(model_path, max_position_embeddings=declared)
                    resolved = ServerArgs(model_path=model_path, device="cpu")
                    resolved.resolve_once()
                    model_config, (_, max_req_input_len) = self._limits(resolved)
                    self.assertEqual(model_config.context_len, served)
                    self.assertEqual(max_req_input_len, admitted)
                    self.assertIsNone(
                        get_input_length_error(
                            admitted, max_req_input_len, is_multimodal=False
                        )
                    )


class TestModernBertLocalAttentionMask(CustomTestCase):
    """A local layer attends to the symmetric band |i - j| <= window."""

    def setUp(self):
        _publish(tp_size=1)
        self.addCleanup(reset_context)
        _use_native_rope(self)

    def _mask(self, cur_len, window):
        # The window is symmetric, so local_attention is its two-sided width.
        config = _config(local_attention=2 * window, max_position_embeddings=cur_len)
        attention = ModernBertEncoderLayer(config, layer_id=LOCAL_LAYER).attention
        self.assertEqual(attention.local_attention_window, window)
        q = torch.randn(cur_len, config.num_attention_heads * attention.head_dim)
        kv = torch.randn(cur_len, config.num_attention_heads * attention.head_dim)
        captured = []

        def record(q_seq, k_seq, v_seq, attn_mask=None, **_):
            captured.append(attn_mask)
            return torch.zeros_like(q_seq)

        with patch.object(F, "scaled_dot_product_attention", record):
            attention._forward_local_attention(
                q, kv, kv.clone(), SimpleNamespace(extend_seq_lens_cpu=[cur_len])
            )
        self.assertEqual(len(captured), 1)
        return captured[0]

    def test_the_mask_equals_the_position_difference(self):
        """The band mask is what the position difference used to build."""
        for cur_len, window in ((1, 4), (3, 8), (4, 4), (5, 4), (16, 3), (48, 16)):
            with self.subTest(cur_len=cur_len, window=window):
                positions = torch.arange(cur_len)
                expected = (positions[:, None] - positions[None, :]).abs() <= window
                mask = self._mask(cur_len, window)
                self.assertEqual(mask.dtype, torch.bool)
                self.assertEqual(tuple(mask.shape), (cur_len, cur_len))
                self.assertTrue(torch.equal(mask, expected))

    def test_the_window_edge_is_inclusive_and_one_past_it_is_not(self):
        """|i - j| == window is attended and |i - j| == window + 1 is not."""
        cur_len, window = 12, 3
        mask = self._mask(cur_len, window)
        for i in range(cur_len):
            for distance, allowed in ((window, True), (window + 1, False)):
                for j in (i - distance, i + distance):
                    if 0 <= j < cur_len:
                        with self.subTest(i=i, j=j, allowed=allowed):
                            self.assertEqual(bool(mask[i, j]), allowed)


if __name__ == "__main__":
    unittest.main()
