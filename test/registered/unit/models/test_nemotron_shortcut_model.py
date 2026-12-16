"""Nemotron Shortcut's model setup on CPU: the hybrid layout and supported
settings read from the checkpoint's config, tensor-parallel GDP sharding, GDP
state snapshots for the radix cache, and the processor's image-token rows."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import PretrainedConfig

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs import all_configs  # noqa: E402,F401  registers the layout
from sglang.srt.configs.linear_attn_model_registry import (  # noqa: E402
    get_linear_attn_config,
    get_linear_attn_spec,
)
from sglang.srt.configs.nemotron_shortcut import (  # noqa: E402
    MTP_ARCH,
    NemotronShortcutLayout,
    gdp_conv_dim,
    sdsa_index_head_dim,
)
from sglang.srt.layers.attention.linear.gdp_backend import (  # noqa: E402
    build_gdp_track_plan,
)
from sglang.srt.arg_groups.boundary_reduction import (  # noqa: E402
    model_boundary_reduction,
)
from sglang.srt.layers.layer_boundary.exit import select_dp_return  # noqa: E402
from sglang.srt.layers.moe.utils import MoeA2ABackend  # noqa: E402
from sglang.srt.models.nemotron_shortcut import (  # noqa: E402
    NemotronShortcutGDPMixer,
    NemotronShortcutMoE,
    NemotronShortcutWideResidualConnection,
    _check_parallel_layout,
    _fp8_linear_scale_name,
    _return_dp_latent,
    gdp_in_proj_blocks,
    shard_gdp_rows,
)
from sglang.srt.models.nemotron_shortcut_mtp import (  # noqa: E402
    NemotronShortcutMTPLayer,
)
from sglang.srt.multimodal.processors.nemotron_shortcut import (  # noqa: E402
    NemotronShortcutMMProcessor,
)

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


_EXIT = "sglang.srt.layers.layer_boundary.exit"


class TestBoundaryReductionDefault(CustomTestCase):
    def test_auto_keeps_the_all_reduce_path(self):
        for arch in ("Nemotron4ForConditionalGeneration", MTP_ARCH):
            with self.subTest(arch=arch):
                config = SimpleNamespace(architectures=[arch])
                self.assertEqual(model_boundary_reduction(config), "ar")


class TestReturnDpLatent(CustomTestCase):
    """The combine is the reduce-scatter that --boundary-reduction selects for
    the batch (4 simulated attention-DP ranks, one attention rank each)."""

    def _combine(self, mode, max_len, rsv_allowed=True):
        batch = SimpleNamespace(
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: max_len)
        )
        with (
            patch(f"{_EXIT}.dp_gather_is_variable", lambda fb: not max_len),
            patch(f"{_EXIT}.can_use_dp_reduce_scatter", lambda: True),
            patch(f"{_EXIT}.dp_reduce_scatterv", "rsv"),
            patch(f"{_EXIT}.dp_reduce_scatter", "rs"),
        ):
            return select_dp_return(
                batch,
                may_reduce_scatter=mode in ("rs", "rs+rsv"),
                may_reduce_scatterv=mode in ("rsv", "rs+rsv"),
                reduce_scatterv=mode in ("rsv", "rs+rsv") and rsv_allowed,
            )

    def test_selection_per_flag_value(self):
        # uneven rows (SUM_LEN): only the variable split can scatter back
        self.assertEqual(self._combine("rs", False), None)
        self.assertEqual(self._combine("rsv", False), "rsv")
        self.assertEqual(self._combine("rs+rsv", False), "rsv")
        # equal padded slots (MAX_LEN): rs picks the equal split
        self.assertEqual(self._combine("rs", True), "rs")
        self.assertEqual(self._combine("rs+rsv", True, rsv_allowed=False), "rs")

    def _run(self, mode, fn_name):
        calls = []
        parallel = _parallel(
            attn_tp_size=1,
            attn_dp_size=4,
            tp_group=SimpleNamespace(all_reduce=lambda t: calls.append("ar") or t),
        )
        chosen = (
            None
            if fn_name is None
            else lambda local, partial, fb: calls.append(fn_name)
        )
        with (
            patch(f"{_MODEL}.get_parallel", return_value=parallel),
            patch(f"{_MODEL}.should_use_dp_reduce_scatterv", lambda: True),
            patch(f"{_MODEL}.select_dp_return", lambda fb, **kw: chosen),
            patch(f"{_MODEL}.dp_scatter", lambda **kw: calls.append("scatter")),
        ):
            _return_dp_latent(torch.zeros(0, 8), torch.zeros(0, 8), None, mode)
        return calls

    def test_selected_collective_runs_and_none_falls_back(self):
        self.assertEqual(self._run("rsv", "rsv"), ["rsv"])
        self.assertEqual(self._run("rs", "rs"), ["rs"])
        self.assertEqual(self._run("rs", None), ["ar", "scatter"])

    def test_flag_value_maps_to_selector_arguments(self):
        seen = {}

        def selector(fb, **kw):
            seen.update(kw)

        parallel = _parallel(
            attn_tp_size=1,
            attn_dp_size=4,
            tp_group=SimpleNamespace(all_reduce=lambda t: t),
        )
        for mode, rs, rsv in (
            ("rs", True, False),
            ("rsv", False, True),
            ("rs+rsv", True, True),
        ):
            with (
                self.subTest(mode=mode),
                patch(f"{_MODEL}.get_parallel", return_value=parallel),
                patch(f"{_MODEL}.should_use_dp_reduce_scatterv", lambda: True),
                patch(f"{_MODEL}.select_dp_return", selector),
                patch(f"{_MODEL}.dp_scatter", lambda **kw: None),
            ):
                _return_dp_latent(torch.zeros(0, 8), torch.zeros(0, 8), None, mode)
            self.assertEqual(
                (
                    seen["may_reduce_scatter"],
                    seen["may_reduce_scatterv"],
                    seen["reduce_scatterv"],
                ),
                (rs, rsv, rsv),
            )


class TestDpMoeReduceScatter(CustomTestCase):
    """One simulated rank: gather + reduce-scatter matches the plain path.
    Routing is not under test, so the routed latent skips the router."""

    HIDDEN, LATENT = 16, 8

    def _moe(self):
        def linear(rows, cols, seed):
            weight = torch.randn(
                rows, cols, generator=torch.Generator().manual_seed(seed)
            )
            return lambda x: (x @ weight.t(), None)

        moe = SimpleNamespace(
            fc1_latent_proj=linear(self.LATENT, self.HIDDEN, 1),
            experts=lambda latent, topk: latent * 2.0,
            fc2_norm=torch.nn.LayerNorm(self.LATENT, elementwise_affine=False),
            fc2_latent_proj=linear(self.HIDDEN, self.LATENT, 2),
            shared_experts=lambda x: x * 0.5,
            reduce_routed=False,
            boundary_reduction="rsv",
        )
        moe._routed_latent = lambda x: moe.experts(moe.fc1_latent_proj(x)[0], None)
        return moe

    def _run(self, rows):
        moe = self._moe()
        x = torch.randn(rows, self.HIDDEN)

        def reduce_scatter(local, partial, forward_batch, boundary_reduction):
            local[: partial.shape[0]].copy_(partial)

        with (
            patch(f"{_MODEL}._gather_dp_tokens", lambda t, fb: t),
            patch(
                f"{_MODEL}.get_local_dp_buffer",
                lambda g, hidden_size=None: torch.zeros(8, hidden_size),
            ),
            patch(f"{_MODEL}._return_dp_latent", reduce_scatter),
            patch(f"{_MODEL}.get_parallel", return_value=_parallel(tp_group=None)),
        ):
            got = NemotronShortcutMoE._forward_dp_reduce_scatter(moe, x, x, None)
        want = NemotronShortcutMoE._forward(moe, x, x) if rows else None
        return got, want

    def test_matches_plain_path(self):
        torch.manual_seed(0)
        got, want = self._run(5)
        torch.testing.assert_close(got, want)

    def test_idle_rank_returns_empty(self):
        got, _ = self._run(0)
        self.assertEqual(tuple(got.shape), (0, self.HIDDEN))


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

        clamped = NemotronShortcutGDPMixer._clamp_decay_input(mixer, a)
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


class TestImageRows(CustomTestCase):
    def test_rows_match_the_checkpoint_processor(self):
        processor = NemotronShortcutMMProcessor.__new__(NemotronShortcutMMProcessor)
        processor._merged_patch = 28
        processor._longest_edge = 1036
        images = [Image.new("RGB", size) for size in CHECKPOINT_ROWS]
        self.assertEqual(
            processor._get_image_nrows(images), list(CHECKPOINT_ROWS.values())
        )


if __name__ == "__main__":
    unittest.main()
