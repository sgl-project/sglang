"""Nemotron Shortcut's model setup on CPU: the hybrid layout and supported
settings read from the checkpoint's config, tensor-parallel GDP sharding, GDP
state snapshots for the radix cache, and the processor's image-token rows."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import PretrainedConfig

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.configs import all_configs  # noqa: E402,F401  registers the layout
from sglang.srt.configs.linear_attn_model_registry import (  # noqa: E402
    get_linear_attn_config,
    get_linear_attn_spec,
)
from sglang.srt.configs.mistral_large_5 import (  # noqa: E402
    MistralLarge5Config,
    mistral_large_5_config_dict,
    parse_hybrid_layer_pattern,
)
from sglang.srt.configs.nemotron_shortcut import (  # noqa: E402
    NemotronShortcutLayout,
    gdp_conv_dim,
    resolve_sdsa_indexer_dtype,
    sdsa_index_dtype,
    sdsa_index_head_dim,
)
from sglang.srt.layers.attention.linear.gdp_backend import (  # noqa: E402
    build_gdp_track_plan,
)
from sglang.srt.layers.moe import MoeRunnerBackend  # noqa: E402
from sglang.srt.layers.moe.fused_moe_triton.layer import (  # noqa: E402
    _fuses_routed_scaling_factor_in_topk,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend  # noqa: E402
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (  # noqa: E402
    NVFP4KVCacheMethod,
)
from sglang.srt.layers.quantization.mistral5_mx import (  # noqa: E402
    Mistral5Mxfp4MoEMethod,
)
from sglang.srt.mem_cache.sdsa_kv_pool import SdsaTokenToKVPool  # noqa: E402
from sglang.srt.models.mistral_large_5 import gdp_fused_weights  # noqa: E402
from sglang.srt.models.nemotron_shortcut import (  # noqa: E402
    NemotronShortcutForConditionalGeneration,
    NemotronShortcutGDPMixer,
    NemotronShortcutWideResidualConnection,
    _check_parallel_layout,
    _fp8_linear_scale_name,
    _load_kv_cache_scale,
    gdp_in_proj_blocks,
    route_mistral5,
    shard_gdp_rows,
)
from sglang.srt.models.nemotron_shortcut_mtp import (  # noqa: E402
    NemotronShortcutMTPLayer,
)
from sglang.srt.multimodal.processors.nemotron_shortcut import (  # noqa: E402
    NemotronShortcutMMProcessor,
)
from sglang.srt.runtime_context import get_flags  # noqa: E402

_MODEL = "sglang.srt.models.nemotron_shortcut"

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


# The checkpoint's normalized block vocabulary, one of each plus a repeat.
LAYER_TYPES = [
    "linear_attention",
    "mlp",
    "shortcut_moe_attn",
    "shortcut_moe_gdp",
    "shortcut_moe_attn",
    "linear_attention",
]


_ABSENT = object()


class _TextConfig(PretrainedConfig):
    """Stand-in for the checkpoint's remote-code text config."""

    model_type = "nemotron4_text"


class _Config(PretrainedConfig):
    model_type = "nemotron4"


def _text_config(**overrides) -> _TextConfig:
    fields = dict(
        layer_types=list(LAYER_TYPES),
        gdp_num_heads=8,
        gdp_num_groups=8,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        gdp_num_householder=3,
        gdp_conv_kernel=4,
        index_topk=2048,
        index_head_dim=128,
        activation_clamp_value=16.0,
        gdp_g_clamp_value=20.0,
        moe_shared_expert_intermediate_size=7168,
        moe_router_bias_space="logit",
        moe_shortcut_disable_mtp=True,
        moe_shortcut_post_norm=False,
        moe_use_norm_before_up_proj=True,
        residual_in_fp32=True,
        wide_residual_learned_retention=True,
    )
    fields.update(overrides)
    return _TextConfig(**{k: v for k, v in fields.items() if v is not _ABSENT})


def _config(text_config=None, arch="Nemotron4ForConditionalGeneration") -> _Config:
    config = _Config(architectures=[arch])
    config.text_config = text_config or _text_config()
    return config


class TestLayout(CustomTestCase):
    def test_layer_ids_follow_the_mixer_of_each_block(self):
        layout = NemotronShortcutLayout(_text_config())
        # Shortcut-MoE blocks carry state of their mixer; MLP blocks carry none.
        self.assertEqual(layout.linear_layer_ids, [0, 3, 5])
        self.assertEqual(layout.full_attention_layer_ids, [2, 4])

    def test_registry_wraps_only_this_model_type(self):
        spec, view = get_linear_attn_config(_config())
        self.assertIsInstance(view, NemotronShortcutLayout)
        self.assertIs(get_linear_attn_spec(_config()), spec)

        other = _Config(architectures=["SomeOtherModel"])
        other.text_config = PretrainedConfig(layer_types=list(LAYER_TYPES))
        result = get_linear_attn_config(other)
        self.assertFalse(
            result is not None and isinstance(result[1], NemotronShortcutLayout)
        )

    def test_registry_skips_configs_without_get_text_config(self):
        # Other models' tests pass plain namespaces for hf_config.
        fake = SimpleNamespace(architectures=["SomeOtherModel"])
        self.assertIsNone(get_linear_attn_spec(fake))

    def test_state_shape_shards_every_conv_block_by_head(self):
        config = _text_config()
        for tp in (1, 2, 4):
            parallel = SimpleNamespace(attn_tp_size=tp)
            with patch(
                "sglang.srt.runtime_context.get_parallel", return_value=parallel
            ):
                params = NemotronShortcutLayout(config).mamba2_cache_params
            # Conv window over [V0..V2, K0..K2, Q]: 3 * 512 + 4 * 1024 channels.
            self.assertEqual(gdp_conv_dim(config), 3 * 512 + 4 * 1024)
            self.assertEqual(params.shape.conv[0][0], gdp_conv_dim(config) // tp)
            self.assertEqual(params.shape.conv[0][1], config.gdp_conv_kernel - 1)
            # One FP32 [H, V, K] recurrent state per rank's heads.
            self.assertEqual(params.shape.temporal, (8 // tp, 64, 128))
            self.assertEqual(params.layers, [0, 3, 5])

    def test_unequal_gdp_groups_are_rejected(self):
        with self.assertRaises(ValueError):
            NemotronShortcutLayout(_text_config(gdp_num_groups=4))

    def test_other_checkpoint_variants_are_rejected(self):
        # Exports that omit or change these switches route, decay or stack the
        # residual differently; serving them would be silently wrong.
        for overrides in (
            dict(moe_router_bias_space=_ABSENT),
            dict(moe_router_bias_space="score"),
            dict(gdp_g_clamp_value=_ABSENT),
            dict(moe_shortcut_disable_mtp=_ABSENT),
            dict(residual_in_fp32=False),
            dict(index_topk=None),
            dict(layer_types=LAYER_TYPES + ["full_attention"]),
        ):
            with self.subTest(**{k: str(v) for k, v in overrides.items()}):
                with self.assertRaises(ValueError):
                    NemotronShortcutLayout(_text_config(**overrides))


class TestSdsaGating(CustomTestCase):
    def test_index_cache_only_for_this_model(self):
        self.assertEqual(sdsa_index_head_dim(_config()), 128)
        other = _Config(architectures=["SomeOtherModel"])
        other.text_config = PretrainedConfig(index_topk=2048, index_head_dim=128)
        self.assertIsNone(sdsa_index_head_dim(other))
        # The KV-pool builder asks for every hybrid model, some with fake configs.
        self.assertIsNone(sdsa_index_head_dim(SimpleNamespace()))

    def test_mtp_draft_has_no_index_cache(self):
        # The draft's attention is dense; its KV pool and memory budget must agree.
        draft = _config(arch="NemotronShortcutForCausalLMMTP")
        self.assertIsNone(sdsa_index_head_dim(draft))
        self.assertIsInstance(get_linear_attn_config(draft)[1], NemotronShortcutLayout)

    def test_index_keys_follow_the_indexer_projection(self):
        # NVFP4 index keys when the checkpoint quantizes the indexer.
        for quantized, dtype in ((True, "nvfp4"), (False, "bf16")):
            config = _config()
            self.assertEqual(
                resolve_sdsa_indexer_dtype(config.text_config, quantized), dtype
            )
            self.assertEqual(sdsa_index_dtype(config), dtype)
        explicit = _text_config(sdsa_indexer_dtype="bf16")
        self.assertEqual(resolve_sdsa_indexer_dtype(explicit, True), "bf16")
        with self.assertRaises(ValueError):
            resolve_sdsa_indexer_dtype(_text_config(sdsa_indexer_dtype="fp8"), True)
        # The pool must not be sized before the model has resolved it.
        with self.assertRaises(AttributeError):
            sdsa_index_dtype(_config())
        with self.assertRaises(RuntimeError):
            sdsa_index_dtype(_config(_text_config(sdsa_indexer_dtype="auto")))

    def test_index_key_bytes(self):
        # BF16: two bytes a value; NVFP4: half a byte plus an E4M3 scale per 16 values.
        for dtype, per_layer in (("bf16", 256), ("nvfp4", 72)):
            self.assertEqual(
                SdsaTokenToKVPool.sdsa_bytes_per_token(
                    index_head_dim=128, index_dtype=dtype, num_layers=3
                ),
                3 * per_layer,
            )


HEADS, HOUSEHOLDER = 4, 3
CONFIG = SimpleNamespace(
    gdp_num_heads=HEADS,
    gdp_num_groups=HEADS,
    gdp_head_dim=2,
    gdp_key_head_dim=3,
    gdp_num_householder=HOUSEHOLDER,
)


def _row_heads(blocks):
    """The GDP head each in_proj row belongs to: every householder slot of a
    block is head-major."""
    heads = []
    for rows, householder in blocks:
        per_slot = rows // householder
        heads += [
            i // (per_slot // HEADS)
            for _ in range(householder)
            for i in range(per_slot)
        ]
    return torch.tensor(heads)


class TestGDPHeadSharding(CustomTestCase):
    def test_each_rank_gets_its_heads_from_every_slot(self):
        blocks = gdp_in_proj_blocks(CONFIG)
        # [z, V0..V2, K0..K2, Q, b0..b2, a]
        self.assertEqual(
            [rows for rows, _ in blocks], [8, 3 * 8, 3 * 12, 12, 3 * HEADS, HEADS]
        )
        total = sum(rows for rows, _ in blocks)
        row_ids = torch.arange(total)
        heads = _row_heads(blocks)
        for tp in (1, 2, 4):
            seen = []
            for rank in range(tp):
                shard = shard_gdp_rows(row_ids, blocks, rank=rank, size=tp)
                self.assertEqual(shard.numel(), total // tp)
                owned = set(range(rank * HEADS // tp, (rank + 1) * HEADS // tp))
                self.assertTrue(set(heads[shard].tolist()) <= owned)
                seen += shard.tolist()
            self.assertEqual(sorted(seen), row_ids.tolist())

    def test_conv_rows_shard_like_their_in_proj_rows(self):
        # conv1d holds in_proj's [V0..V2, K0..K2, Q] rows in the same order.
        blocks = gdp_in_proj_blocks(CONFIG)
        conv_blocks = blocks[1:4]
        offset = blocks[0][0]
        conv_rows = sum(rows for rows, _ in conv_blocks)
        in_proj_rows = torch.arange(sum(rows for rows, _ in blocks))
        for rank in range(2):
            from_in_proj = shard_gdp_rows(in_proj_rows, blocks, rank=rank, size=2)
            in_conv = from_in_proj[
                (from_in_proj >= offset) & (from_in_proj < offset + conv_rows)
            ]
            from_conv = shard_gdp_rows(
                torch.arange(conv_rows) + offset, conv_blocks, rank=rank, size=2
            )
            self.assertEqual(in_conv.tolist(), from_conv.tolist())


def _parallel(**overrides):
    fields = dict(
        tp_size=4,
        attn_tp_size=4,
        attn_cp_size=1,
        attn_dcp_size=1,
        moe_dp_size=1,
        moe_ep_size=1,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestParallelLayout(CustomTestCase):
    """Every rank must run its experts on every token (gathered across
    attention-DP ranks): the routed partial sums are added by one all-reduce
    over the TP group."""

    def _check(self, parallel, a2a=MoeA2ABackend.NONE):
        with (
            patch(f"{_MODEL}.get_parallel", return_value=parallel),
            patch(f"{_MODEL}.get_moe_a2a_backend", return_value=a2a),
        ):
            _check_parallel_layout()

    def test_tensor_expert_and_attention_dp_are_accepted(self):
        self._check(_parallel())
        self._check(_parallel(moe_ep_size=4))
        self._check(_parallel(moe_ep_size=2))
        self._check(_parallel(attn_tp_size=2))
        self._check(_parallel(attn_tp_size=1, moe_ep_size=4))

    def test_other_layouts_are_rejected(self):
        for parallel, a2a in (
            (_parallel(attn_tp_size=2, attn_cp_size=2), MoeA2ABackend.NONE),
            (_parallel(attn_dcp_size=2), MoeA2ABackend.NONE),
            (_parallel(moe_dp_size=2), MoeA2ABackend.NONE),
            (_parallel(moe_ep_size=4), MoeA2ABackend.DEEPEP),
        ):
            with self.subTest(parallel=parallel, a2a=a2a):
                with self.assertRaises(NotImplementedError):
                    self._check(parallel, a2a)


class TestIdleRank(CustomTestCase):
    def test_wide_residual_takes_zero_rows(self):
        # An idle attention-DP rank runs the layers on zero tokens to join the
        # MoE gather; reshaping its streams must not infer a dimension.
        config = SimpleNamespace(
            wide_residual_num_streams=3, wide_residual_retention_max_forget=0.5
        )
        connection = NemotronShortcutWideResidualConnection(config)
        for param in connection.parameters():
            torch.nn.init.zeros_(param)
        streams = torch.zeros(0, 3 * 8)
        self.assertEqual(connection.read(streams).shape, (0, 8))
        update = torch.zeros(0, 8)
        self.assertEqual(connection.write(streams, update).shape, (0, 24))

    def test_draft_block_runs_on_zero_rows(self):
        # The idle rank's draft forward must reach the MoE gather the busy rank waits on.
        block_inputs = []

        def block(x, forward_batch):
            block_inputs.append(x)
            return x

        def eh_proj(_):
            raise AssertionError("an idle rank has nothing to project")

        layer = SimpleNamespace(
            eh_proj=eh_proj, block=block, final_layernorm=lambda x: x
        )
        out = NemotronShortcutMTPLayer.forward(
            layer,
            input_embeds=torch.zeros(0, 8),
            hidden_states=None,
            forward_batch=None,
        )
        self.assertEqual(len(block_inputs), 1)
        self.assertEqual(out.shape, (0, 8))


class TestDecayClamp(CustomTestCase):
    def test_log_decay_is_bounded_and_otherwise_unchanged(self):
        clamp = 20.0
        mixer = SimpleNamespace(
            g_clamp_value=clamp,
            A_log=torch.tensor([-2.0, 0.0, 1.0, 2.7]),
            dt_bias=torch.tensor([-3.0, 0.5, 0.0, 1.0]),
        )
        a = torch.linspace(-30, 30, 241).repeat(4, 1).T.contiguous()

        def log_decay(x):
            # The GDP kernels' g = -exp(A_log) * softplus(a + dt_bias).
            return -mixer.A_log.exp() * F.softplus(x.float() + mixer.dt_bias)

        clamped = torch.minimum(a, NemotronShortcutGDPMixer.decay_upper(mixer))
        g_before, g_after = log_decay(a), log_decay(clamped)
        self.assertTrue(bool((g_after >= -clamp - 1e-3).all()))
        inside = g_before >= -clamp
        torch.testing.assert_close(clamped[inside], a[inside])
        self.assertTrue(bool((~inside).any()))
        torch.testing.assert_close(
            g_after[~inside],
            torch.full_like(g_after[~inside], -clamp),
            atol=1e-3,
            rtol=0,
        )


class TestFp8LinearScaleName(CustomTestCase):
    def test_mxfp8_scale_loads_into_weight_scale_inv(self):
        params = {"qkv_proj.weight_scale_inv": 0, "o_proj.weight_scale": 0}
        self.assertEqual(
            _fp8_linear_scale_name(params, "qkv_proj.weight_scale"),
            "qkv_proj.weight_scale_inv",
        )
        # A parameter that really is called weight_scale (NVFP4) keeps its name.
        self.assertEqual(
            _fp8_linear_scale_name(params, "o_proj.weight_scale"),
            "o_proj.weight_scale",
        )
        self.assertEqual(
            _fp8_linear_scale_name(params, "o_proj.input_scale"), "o_proj.input_scale"
        )


def _list(t):
    return None if t is None else t.tolist()


class TestGDPTrackPlan(CustomTestCase):
    def test_rows_split_at_their_snapshot_point(self):
        # chunk 64. Row 0 snapshots inside its extend (T = 64 of 100), row 1 at
        # its end (T == len), row 2 before any extend token (T == 0), row 3 is
        # not tracked. track_seqlen carries the +1 that forces an h snapshot.
        plan = build_gdp_track_plan(
            track_rows=[0, 1, 2],
            track_seqlens=[65, 128, 130, -1],
            extend_lens=[100, 64, 10, 5],
            prefix_lens=[0, 64, 128, 0],
            chunk_size=64,
            cache_indices=torch.tensor([10, 11, 12, 13]),
            track_dst=torch.tensor([20, 21, 22, 23]),
        )
        self.assertEqual(_list(plan.conv_dst), [20, 21, 22])
        self.assertEqual((_list(plan.split_src), _list(plan.split_dst)), ([10], [20]))
        self.assertEqual((_list(plan.post_src), _list(plan.post_dst)), ([11], [21]))
        self.assertEqual((_list(plan.pre_src), _list(plan.pre_dst)), ([12], [22]))
        # First pass: the split row up to T, every other row whole.
        self.assertEqual(
            _list(plan.first_tokens),
            list(range(0, 64)) + list(range(100, 179)),
        )
        self.assertEqual(_list(plan.first_cu_seqlens), [0, 64, 128, 138, 143])
        # Second pass: only the split row's remaining tokens.
        self.assertEqual(_list(plan.second_tokens), list(range(64, 100)))
        self.assertEqual(_list(plan.second_cu_seqlens), [0, 36])

    def test_no_split_row_runs_one_pass(self):
        plan = build_gdp_track_plan(
            track_rows=[0],
            track_seqlens=[64],
            extend_lens=[64, 3],
            prefix_lens=[0, 0],
            chunk_size=64,
            cache_indices=torch.tensor([4, 5]),
            track_dst=torch.tensor([8, 9]),
        )
        self.assertIsNone(plan.first_tokens)
        self.assertIsNone(plan.pre_src)
        self.assertEqual((_list(plan.post_src), _list(plan.post_dst)), ([4], [8]))


# (width, height) -> rows of image tokens, as the checkpoint's own processor
# emits them (row breaks plus the end token) for a 1036 longest edge and
# 28-pixel merged patches.
CHECKPOINT_ROWS = {
    (640, 427): 16,
    (1, 1): 1,
    (27, 29): 2,
    (2000, 300): 6,
    (300, 2000): 37,
    (1036, 1036): 37,
    (1037, 1035): 37,
    (4096, 3072): 28,
    (55, 1100): 37,
}


def _attention_only_model(attention_layer_ids, num_layers):
    """The module path from the checkpoint's KV-scale names to each attention."""
    layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(num_layers))
    for layer_id in attention_layer_ids:
        attn = torch.nn.Module()
        attn.layer_id = layer_id
        layers[layer_id].self_attn = torch.nn.Module()
        layers[layer_id].self_attn.attn = attn
    language_model = torch.nn.Module()
    language_model.layers = layers
    # The real model nesting, over stubs of the text stack and the LM head.
    with (
        patch(f"{_MODEL}.NemotronShortcutTextModel", return_value=language_model),
        patch(f"{_MODEL}._check_parallel_layout"),
        patch(f"{_MODEL}.get_parallel"),
        patch(f"{_MODEL}.ParallelLMHead", return_value=torch.nn.Module()),
        patch(f"{_MODEL}.LogitsProcessor", return_value=torch.nn.Module()),
    ):
        return NemotronShortcutForConditionalGeneration(
            config=SimpleNamespace(
                get_text_config=lambda: SimpleNamespace(vocab_size=8, hidden_size=8),
                language_model_only=True,
            ),
        )


class TestKvCacheScales(CustomTestCase):
    def test_checkpoint_scales_reach_the_nvfp4_kv_cache(self):
        scales = {
            "model.language_model.layers.1.self_attn.k_proj.k_scale": 0.5,
            "model.language_model.layers.1.self_attn.v_proj.v_scale": 0.25,
            "model.language_model.layers.3.self_attn.k_proj.k_scale": 0.125,
            "model.language_model.layers.3.self_attn.v_proj.v_scale": 2.0,
        }
        platform = SimpleNamespace(is_sm100=False)
        for kv_cache_dtype, expected in (
            ("nvfp4", {1: (0.5, 0.25), 3: (0.125, 2.0)}),
            ("bf16", {1: (1.0, 1.0), 3: (1.0, 1.0)}),
        ):
            model = _attention_only_model([1, 3], num_layers=4)
            with (
                patch(
                    f"{_MODEL}.get_model",
                    return_value=SimpleNamespace(kv_cache_dtype=kv_cache_dtype),
                ),
                patch(
                    "sglang.srt.layers.quantization.fp4_kv_cache_quant_method"
                    ".get_platform",
                    return_value=platform,
                ),
                # The inner model hides its layers without the prefill graph.
                patch(f"{_MODEL}._prefill_graph_enabled", return_value=False),
            ):
                for name, value in scales.items():
                    _load_kv_cache_scale(model, name, torch.tensor(value))
                method = NVFP4KVCacheMethod(
                    num_layers=4, device="cpu", native_scale_layout=False
                )
                method.load_scales_from_model(SimpleNamespace(model=model))
            for layer_id, pair in expected.items():
                self.assertEqual(method.get_bmm_scales(layer_id), pair)


class TestImageRows(CustomTestCase):
    def test_rows_match_the_checkpoint_processor(self):
        processor = NemotronShortcutMMProcessor.__new__(NemotronShortcutMMProcessor)
        processor._merged_patch = 28
        processor._longest_edge = 1036
        images = [Image.new("RGB", size) for size in CHECKPOINT_ROWS]
        self.assertEqual(
            processor._get_image_nrows(images), list(CHECKPOINT_ROWS.values())
        )


def _mistral5_params(**overrides):
    params = copy.deepcopy(
        dict(
            dim=64,
            n_heads=2,
            n_kv_heads=1,
            head_dim=16,
            hidden_dim=32,
            norm_eps=1e-5,
            vocab_size=128,
            max_position_embeddings=4096,
            squared_relu_tanh_clamp_scale=16.0,
            hybrid_layer_pattern="M-ME*E-",
            gdp=dict(
                conv_kernel_size=4,
                decay=dict(activation="softplus", lower_bound=None),
                n_qk_heads=2,
                n_v_heads=2,
                num_householder=3,
                output_gate="mamba2",
                qk_head_dim=8,
                v_head_dim=4,
            ),
            dsa=dict(
                fp8_indexer=True,
                fp8_kv_cache=True,
                head_dim=128,
                n_heads=2,
                norm_eps=1e-6,
                sharing="off,off,off,off,full,off,off",
                topk=4,
            ),
            moe=dict(
                expert_hidden_dim=8,
                expert_latent_dim=16,
                num_experts=2,
                num_experts_per_tok=1,
                num_shared_experts=1,
                renorm_strategy="NORMALIZED_SIGMOID",
                routed_scale=3.16,
                router_bias_space="score",
            ),
            mtp=dict(depth=3, n_layers=1, shortcut_moe=True),
            residual=dict(
                wide_residual=dict(num_residuals=3, retention=dict(max_forget=0.1))
            ),
            tied_embeddings=False,
            unemb_logits_in_fp32=True,
        )
    )
    for key, value in overrides.items():
        section, _, field = key.partition("__")
        if field:
            params[section][field] = value
        else:
            params[section] = value
    return params


class TestMistralLarge5Contracts(CustomTestCase):
    def _text(self, **overrides):
        return MistralLarge5Config(
            **mistral_large_5_config_dict(_mistral5_params(**overrides), "")
        ).text_config

    def test_hybrid_layer_pattern_and_rejections(self):
        """Sublayer ``E`` folds into the preceding mixer without advancing checkpoint layer ids."""
        types, ids = parse_hybrid_layer_pattern("M-ME*E-")
        self.assertEqual(
            types,
            ["linear_attention", "mlp", "shortcut_moe_gdp", "shortcut_moe_attn", "mlp"],
        )
        self.assertEqual(ids, [0, 1, 2, 4, 6])
        for pattern in ("E-", "-E", "MEE", "MX"):
            with self.assertRaises(ValueError, msg=pattern):
                parse_hybrid_layer_pattern(pattern)
        with self.assertRaises(NotImplementedError):
            parse_hybrid_layer_pattern("M*-")

    def test_params_json_converts_nano_and_flash_variants(self):
        """params.json must map layer ids, decay clamp, routing bias space, FP32/FP8 flags, and MTP fields."""
        config = MistralLarge5Config(
            **mistral_large_5_config_dict(_mistral5_params(), "")
        )
        self.assertTrue(config.language_model_only)
        nano = config.text_config
        self.assertEqual(nano.model_type, "mistral_large_5_text")
        self.assertEqual(nano.checkpoint_layer_ids, [0, 1, 2, 4, 6])
        self.assertIsNone(nano.gdp_g_clamp_value)
        self.assertEqual(nano.moe_router_bias_space, "score")
        self.assertEqual(nano.moe_shared_expert_intermediate_size, 8)
        self.assertEqual(nano.num_nextn_predict_layers, 3)
        self.assertTrue(nano.mtp_shortcut_moe)
        self.assertTrue(nano.lm_head_in_fp32)
        self.assertTrue(nano.residual_in_fp32)
        self.assertTrue(nano.dsa_fp8_kv_cache)
        self.assertFalse(self._text(dsa__fp8_kv_cache=False).dsa_fp8_kv_cache)

        flash = self._text(
            gdp__decay=dict(lower_bound=-20.0),
            moe__router_bias_space="logit",
            mtp=dict(depth=3, n_layers=1),
        )
        self.assertEqual(flash.gdp_g_clamp_value, 20.0)
        self.assertEqual(flash.moe_router_bias_space, "logit")
        self.assertFalse(flash.mtp_shortcut_moe)
        self.assertEqual(self._text(mtp={}).num_nextn_predict_layers, 0)
        for bad in (
            dict(dsa__sharing="off,off,off,off,shared,off,off"),
            dict(dsa__fp8_indexer=False),
            dict(moe__renorm_strategy="SOFTMAX"),
            dict(gdp__n_v_heads=4),
        ):
            with self.assertRaises(NotImplementedError, msg=str(bad)):
                self._text(**bad)

    def test_gdp_slots_transpose_to_householder_major(self):
        """Head-major ``[H, n, d]`` GDP projections and conv channels must transpose to slot-major."""
        h_cnt, slots, dk, dv = 2, 3, 8, 4
        seq = lambda n: torch.arange(n, dtype=torch.float32).reshape(-1, 1)
        flip = lambda dim: (
            seq(h_cnt * slots * dim)
            .view(h_cnt, slots, dim)
            .transpose(0, 1)
            .reshape(-1, 1)
        )
        parts = dict(
            wo_gate=seq(h_cnt * dv) + 0.5,
            wv=seq(h_cnt * slots * dv),
            wk=seq(h_cnt * slots * dk),
            wq=seq(h_cnt * dk) + 0.25,
            w_beta=seq(h_cnt * slots),
            w_decay=seq(h_cnt) + 0.75,
            v_conv1d=seq(h_cnt * slots * dv),
            k_conv1d=seq(h_cnt * slots * dk),
            q_conv1d=seq(h_cnt * dk) + 0.25,
        )
        in_proj, conv = gdp_fused_weights(parts, self._text())
        expected = [
            parts["wo_gate"],
            flip(dv),
            flip(dk),
            parts["wq"],
            flip(1),
            parts["w_decay"],
        ]
        torch.testing.assert_close(in_proj, torch.cat(expected))
        torch.testing.assert_close(
            conv.squeeze(1), torch.cat([flip(dv), flip(dk), parts["q_conv1d"]])
        )

    def test_mistral5_routing_scale_and_w4a8_topk_fusion(self):
        """Router bias selects in logit or score space while weights sum to 3.16."""
        logits = torch.tensor([[4.0, 0.0, 3.5]])
        for space, expected in (("logit", [0, 2]), ("score", [0, 1])):
            weights, ids = route_mistral5(
                hidden_states=torch.zeros(1, 8),
                gating_output=logits,
                topk=2,
                renormalize=True,
                bias=torch.tensor([0.0, 0.6, 0.0]),
                bias_space=space,
                routed_scale=3.16,
            )
            self.assertEqual(sorted(ids[0].tolist()), expected)
            scores = logits.gather(1, ids.long()).sigmoid()
            torch.testing.assert_close(weights, scores / scores.sum() * 3.16)
            self.assertAlmostEqual(weights.sum().item(), 3.16, places=5)

    def test_mxfp4_runners_scale_before_the_expert_sum(self):
        """Both MXFP4 runners sum routes without a second output scale."""
        for backend in (MoeRunnerBackend.FLASHINFER_CUTEDSL, MoeRunnerBackend.MARLIN):
            with (
                self.subTest(backend=backend),
                published_topology(),
                get_flags().moe.override(runner_backend=backend),
            ):
                method = Mistral5Mxfp4MoEMethod("experts")
                self.assertTrue(_fuses_routed_scaling_factor_in_topk(method, backend))

    def test_mtp_draft_defaults_to_marlin_when_target_is_marlin(self):
        """Mistral 5 MTP defaults the draft MoE backend to marlin when the target uses marlin."""
        from sglang.srt.arg_groups.nemotron_shortcut_hook import _mtp_defaults

        text_config = SimpleNamespace(
            mtp_fp8_kv_cache=False, num_nextn_predict_layers=3
        )
        base_cfg = dict(
            model_path="/model",
            speculative_draft_model_path=None,
            speculative_draft_kv_cache_dtype=None,
            speculative_moe_runner_backend=None,
            speculative_num_steps=None,
            speculative_eagle_topk=None,
            speculative_num_draft_tokens=None,
        )
        for is_mistral, target_backend, expected in (
            (True, "marlin", "marlin"),
            (True, "flashinfer_cutedsl", "flashinfer_cutedsl"),
            (False, "marlin", "triton"),
        ):
            with self.subTest(is_mistral=is_mistral, target_backend=target_backend):
                defaults = _mtp_defaults(
                    SimpleNamespace(**base_cfg),
                    text_config,
                    is_mistral_large_5=is_mistral,
                    moe_runner_backend=target_backend,
                )
                self.assertEqual(defaults["speculative_moe_runner_backend"], expected)
        explicit = _mtp_defaults(
            SimpleNamespace(**{**base_cfg, "speculative_moe_runner_backend": "triton"}),
            text_config,
            is_mistral_large_5=True,
            moe_runner_backend="marlin",
        )
        self.assertNotIn("speculative_moe_runner_backend", explicit)


if __name__ == "__main__":
    unittest.main()
