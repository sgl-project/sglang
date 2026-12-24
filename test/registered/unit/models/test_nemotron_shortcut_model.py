"""Nemotron Shortcut's model setup on CPU: the hybrid layout and supported
settings read from the checkpoint's config, tensor-parallel GDP sharding, GDP
state snapshots for the radix cache, and the processor's image-token rows."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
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
    NemotronShortcutLayout,
    gdp_conv_dim,
    sdsa_index_head_dim,
)
from sglang.srt.layers.attention.linear.gdp_backend import (  # noqa: E402
    build_gdp_track_plan,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend  # noqa: E402
from sglang.srt.managers.req_types import MultimodalDataItem  # noqa: E402
from sglang.srt.models.nemotron_shortcut import (  # noqa: E402
    NemotronShortcutGDPMixer,
    NemotronShortcutWideResidualConnection,
    _check_parallel_layout,
    _fp8_linear_scale_name,
    gdp_in_proj_blocks,
    shard_gdp_rows,
)
from sglang.srt.models.nemotron_shortcut_mtp import (  # noqa: E402
    NemotronShortcutMTPLayer,
)
from sglang.srt.models.nemotron_shortcut_vision import (  # noqa: E402
    evs_video_embeddings,
)
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.multimodal.processors.nemotron_shortcut import (  # noqa: E402
    NemotronShortcutMMProcessor,
    VideoLayout,
    VideoSampling,
    evs_video_prompt,
    sample_training_frames,
    splice_videos,
    video_prompt_ids,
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


class _Video:
    """Stand-in for the decoder: frame i is filled with the value i. Frames are
    already at the video side, so no resize (and no OpenCV) is needed."""

    def __init__(self, num_frames, fps, side):
        self.num_frames, self.avg_fps, self.side = num_frames, fps, side

    def __len__(self):
        return self.num_frames

    def get_frames_at(self, indices):
        return np.stack(
            [np.full((self.side, self.side, 3), i, np.uint8) for i in indices]
        )


class _Tokenizer:
    """One token per text segment, so spans are easy to count."""

    def encode(self, text, add_special_tokens=False):
        return [1000 + len(text)]


class TestVideo(CustomTestCase):
    def test_frames_follow_the_training_rule(self):
        # Values of the checkpoint's sample_video_frames.
        indices, times = sample_training_frames(
            num_frames=300, fps=30.0, sampling=VideoSampling()
        )
        self.assertEqual(len(indices), 20)
        self.assertEqual(indices[:3], [6, 20, 33])
        self.assertEqual([f"{t:.2f}" for t in times[:3]], ["0.22", "0.67", "1.12"])
        short, _ = sample_training_frames(
            num_frames=3, fps=30.0, sampling=VideoSampling()
        )
        self.assertEqual(len(short), 3)
        long, _ = sample_training_frames(
            num_frames=18000, fps=30.0, sampling=VideoSampling()
        )
        self.assertEqual(len(long), 64)
        # Under 1 s the training times are negative, so every index clamps to
        # frame 0 and the labels stay negative, as in the checkpoint's rule.
        sub_second, sub_second_times = sample_training_frames(
            num_frames=20, fps=30.0, sampling=VideoSampling()
        )
        self.assertEqual(sub_second, [0] * 8)
        self.assertEqual(
            [f"{t:.2f}" for t in sub_second_times[::7]], ["-0.02", "-0.31"]
        )

    def test_prompt_has_one_grid_per_frame(self):
        ids, rows = video_prompt_ids(
            encode=_Tokenizer().encode,
            times=[0.25, 0.75],
            grid_rows=2,
            grid_cols=3,
            image_token_id=18,
            break_token_id=20,
            end_token_id=19,
        )
        grid = [18, 18, 18, 20, 18, 18, 18, 19]
        header = 1000 + len("This is a video:\nFrame 1 sampled at 0.25 seconds: ")
        middle = 1000 + len("\nFrame 2 sampled at 0.75 seconds: ")
        self.assertEqual(ids, [header, *grid, middle, *grid, 1001])
        self.assertEqual(rows, [(1, 3), (5, 7), (10, 12), (14, 16)])

    def test_videos_are_spliced_and_images_move(self):
        layout = VideoLayout(
            video_token_id=30,
            image_token_id=18,
            break_token_id=20,
            end_token_id=19,
            side=56,
            grid=2,
            sampling=VideoSampling(),
            pruning_rate=0.0,
            rescale_factor=1 / 255,
            image_mean=(0.5,) * 3,
            image_std=(0.5,) * 3,
        )
        image = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(4, 5)])
        items = [image]
        # 3 frames at 30 fps: fewer than min_frames, so every frame is kept.
        out = splice_videos(
            input_ids=[1, 30, 2, 3, 18, 18, 4],
            videos=[_Video(3, 30.0, side=56)],
            mm_items=items,
            tokenizer=_Tokenizer(),
            layout=layout,
        )
        video = items[1]
        self.assertEqual(video.modality, Modality.VIDEO)
        self.assertEqual(tuple(video.feature.shape), (3, 3, 56, 56))
        self.assertEqual(len(video.offsets), 3 * 2)
        for start, end in video.offsets:
            self.assertEqual(out[start : end + 1], [18, 18])
        self.assertEqual(out[image.offsets[0][0] : image.offsets[0][1] + 1], [18, 18])
        self.assertEqual(out[:1], [1])
        self.assertEqual(out[-1], 4)
        self.assertEqual(sum(t == 18 for t in out), 3 * 4 + 2)

    def test_evs_splice_hands_the_model_one_span(self):
        layout = VideoLayout(
            video_token_id=30,
            image_token_id=18,
            break_token_id=20,
            end_token_id=19,
            side=56,
            grid=2,
            sampling=VideoSampling(),
            pruning_rate=0.5,
            rescale_factor=1 / 255,
            image_mean=(0.5,) * 3,
            image_std=(0.5,) * 3,
        )
        image = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(4, 5)])
        items = [image]
        out = splice_videos(
            input_ids=[1, 30, 2, 3, 18, 18, 4],
            videos=[_Video(3, 30.0, side=56)],
            mm_items=items,
            tokenizer=_Tokenizer(),
            layout=layout,
        )
        video = items[1]
        self.assertEqual(len(video.offsets), 1)
        start, end = video.offsets[0]
        self.assertEqual(out[start : end + 1], [18] * (end - start + 1))
        self.assertEqual(out[image.offsets[0][0] : image.offsets[0][1] + 1], [18, 18])

        data = video.model_specific_data
        features = torch.randn(3 * 2 * 2, 8)
        table = torch.randn(2000, 8)
        rows = evs_video_embeddings(
            features=features,
            grid=math.isqrt(features.shape[0] // len(data["image_sizes"])),
            pruning_rate=layout.pruning_rate,
            labels=data["evs_labels"],
            break_id=data["image_break_id"],
            end_id=data["image_end_id"],
            embed_tokens=lambda t: F.embedding(t, table),
        )
        self.assertEqual(rows.shape[0], end - start + 1)

    def test_evs_keeps_changed_tokens_and_rebuilds_rows(self):
        # 3 frames of a 2 x 2 grid at rate 0.5 keep 6 of 12 tokens: all of
        # frame 1, plus the one token that changes in each later frame.
        ids, rows = video_prompt_ids(
            encode=_Tokenizer().encode,
            times=[0.25, 0.75, 1.25],
            grid_rows=2,
            grid_cols=2,
            image_token_id=18,
            break_token_id=20,
            end_token_id=19,
        )
        prompt = evs_video_prompt(
            ids=ids, rows=rows, grid_rows=2, num_kept=6, image_token_id=18
        )
        start, end = prompt.span
        self.assertEqual(prompt.ids[:start], ids[:1])
        self.assertEqual(prompt.ids[end + 1 :], ids[-1:])
        self.assertEqual(prompt.ids[start : end + 1], [18] * (end - start + 1))
        label = 1000 + len("\nFrame 2 sampled at 0.75 seconds: ")
        self.assertEqual(prompt.labels, [[label], [label]])

        features = torch.randn(12, 8)
        features[4:8] = features[0:4]
        features[6] = torch.randn(8)
        features[8:12] = features[4:8]
        features[9] = torch.randn(8)
        table = torch.randn(2000, 8)
        out = evs_video_embeddings(
            features=features,
            grid=2,
            pruning_rate=0.5,
            labels=prompt.labels,
            break_id=20,
            end_id=19,
            embed_tokens=lambda t: F.embedding(t, table),
        )
        self.assertEqual(out.shape[0], end - start + 1)
        f, b, e, x = "f", 20, 19, label
        layout = [f, f, b, f, f, e, x, b, f, e, x, f, b, e]
        frames = iter([0, 1, 2, 3, 6, 9])
        for position, slot in enumerate(layout):
            expected = features[next(frames)] if slot == f else table[slot]
            torch.testing.assert_close(out[position], expected)


if __name__ == "__main__":
    unittest.main()
