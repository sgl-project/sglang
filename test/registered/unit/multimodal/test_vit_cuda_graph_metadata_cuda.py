import itertools
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.layers import linear
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.mm_utils import embed_mm_inputs
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.vit_cuda_graph_runner import ViTCudaGraphRunner
from sglang.srt.runtime_context import get_context, get_mm, get_parallel
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=11, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")


class _BoundaryBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = type(
            "AttentionConfig",
            (),
            {
                "num_attention_heads_per_partition": 1,
                "head_size": 1,
                "qkv_backend_name": "triton_attn",
            },
        )()

    def forward(
        self,
        x,
        *,
        cu_seqlens,
        position_embeddings,
        output_ws=None,
    ):
        boundary = cu_seqlens[0][1].to(x.dtype)
        position = position_embeddings[0][: x.shape[0], :1].unsqueeze(1)
        return x + boundary + position


class _Merger(nn.Module):
    def forward(self, x):
        return x.squeeze(1)


class _VisionTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_BoundaryBlock()])
        self.merger = _Merger()
        self.use_data_parallel = True
        self.deepstack_visual_indexes = []
        self.deepstack_merger_list = None
        self.max_position_embeddings = None
        self.register_buffer("anchor", torch.empty(0, device="cuda"))

    @property
    def device(self):
        return self.anchor.device

    @property
    def dtype(self):
        return torch.float32


def test_vit_graph_replays_current_attention_and_position_metadata():
    runner = ViTCudaGraphRunner(_VisionTower())

    def run(seq_len, boundaries, position):
        x = torch.zeros(seq_len, 1, device="cuda")
        cu_seqlens = torch.tensor(boundaries, dtype=torch.int32, device="cuda")
        positions = torch.full((seq_len, 1), position, device="cuda")
        output = runner.run(x, cu_seqlens, None, (positions, positions))
        torch.cuda.synchronize()
        return output.cpu()

    first = run(4, [0, 2, 4], 1)
    different_layout = run(4, [0, 1, 4], 1)
    run(8, [0, 8], 7)
    small_after_growth = run(4, [0, 2, 4], 5)

    torch.testing.assert_close(first, torch.full_like(first, 3))
    torch.testing.assert_close(different_layout, torch.full_like(different_layout, 2))
    torch.testing.assert_close(
        small_after_growth, torch.full_like(small_after_growth, 7)
    )


class _DoublingBlock(_BoundaryBlock):
    def forward(self, x, *, cu_seqlens, position_embeddings, output_ws=None):
        return x * 2


class _DoublingTower(_VisionTower):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_DoublingBlock()])


_HIDDEN = 8
_FRAME_TOKENS = 6


@pytest.fixture
def single_rank_embedding_path():
    override = get_context().override_server_args(tp_size=1)
    override.install()
    try:
        with get_parallel().override(attn_tp_rank=0, attn_tp_size=1, tp_size=1):
            yield
    finally:
        override.restore()


def _encoder(runner):
    """One attention segment per offset span, like Qwen3-VL's per-frame cu_seqlens:
    a (2, h, w) video has the graph key of two (1, h, w) images."""

    def encode(items):
        x = torch.cat([item.feature for item in items])
        if runner is None:
            return x * 2
        spans = [end - start + 1 for item in items for start, end in item.offsets]
        cu_seqlens = torch.tensor(
            [0, *itertools.accumulate(spans)], dtype=torch.int32, device="cuda"
        )
        positions = torch.zeros(x.shape[0], 1, device="cuda")
        return runner.run(x, cu_seqlens, None, (positions, positions))

    return encode


def _media(modality, seed, frames):
    """An item and its prompt: one text token, then one placeholder run per frame."""
    item = MultimodalDataItem(
        modality=modality,
        hash=seed,
        feature=torch.randn(
            frames * _FRAME_TOKENS,
            _HIDDEN,
            generator=torch.Generator().manual_seed(seed),
        ).cuda(),
    )
    item.set_pad_value()
    return item, frames


def _request(*media):
    tokens, items = [], []
    for item, frames in media:
        offsets = []
        for _ in range(frames):
            tokens.append(1)
            offsets.append((len(tokens), len(tokens) + _FRAME_TOKENS - 1))
            tokens.extend(item.padding_sequence(_FRAME_TOKENS))
        item.offsets = offsets
        items.append(item)
    return MultimodalInputs(mm_items=items), tokens


def _embed(requests, runner):
    mm_inputs = [mm_input for mm_input, _ in requests]
    input_ids = torch.tensor(
        [token for _, tokens in requests for token in tokens], device="cuda"
    )
    placeholders = input_ids != 1
    encode = _encoder(runner)
    embeds, _ = embed_mm_inputs(
        mm_inputs_list=mm_inputs,
        extend_prefix_lens=[0] * len(requests),
        extend_seq_lens=[len(tokens) for _, tokens in requests],
        input_ids=input_ids,
        input_embedding=nn.Embedding(4, _HIDDEN, device="cuda"),
        data_embedding_func_mapping={Modality.IMAGE: encode, Modality.VIDEO: encode},
    )
    return embeds[placeholders]


def _batches():
    image, video = Modality.IMAGE, Modality.VIDEO
    return {
        # Each multi-frame video takes the whole-request path: one encode each.
        "two_videos_of_one_grid": [
            _request(_media(video, 11, frames=2)),
            _request(_media(video, 12, frames=2)),
        ],
        # Images are encoded before videos and scattered after both.
        "image_and_one_frame_video": [
            _request(_media(image, 21, frames=1)),
            _request(_media(video, 22, frames=1)),
        ],
        # One-frame videos of two requests share one per-item encode.
        "two_one_frame_videos_and_a_two_frame_video": [
            _request(_media(video, 31, frames=1)),
            _request(_media(video, 32, frames=1)),
            _request(_media(video, 33, frames=2)),
        ],
    }


@pytest.mark.parametrize("cache_mb", [0, 100])
@pytest.mark.parametrize("case", list(_batches()))
def test_encoder_outputs_of_one_forward_survive_later_replays_of_their_graph(
    case, cache_mb, single_rank_embedding_path
):
    """A forward holds each encode result until it scatters them all, while a
    later request or modality may replay the same ViT graph."""
    mm_schedule.init_mm_embedding_cache(cache_mb << 20)
    expected = _embed(_batches()[case], runner=None)
    mm_schedule.init_mm_embedding_cache(cache_mb << 20)
    actual = _embed(_batches()[case], runner=ViTCudaGraphRunner(_DoublingTower()))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_a_cached_encoder_output_survives_a_later_replay_of_its_graph(
    single_rank_embedding_path,
):
    """An embedding cache entry must not change when its graph replays for
    another input."""
    mm_schedule.init_mm_embedding_cache(100 << 20)
    runner = ViTCudaGraphRunner(_DoublingTower())
    image = Modality.IMAGE
    first = _embed([_request(_media(image, 41, frames=1))], runner)
    _embed([_request(_media(image, 42, frames=1))], runner)
    again = _embed([_request(_media(image, 41, frames=1))], runner)
    torch.testing.assert_close(again, first, rtol=0, atol=0)


class _FrameGroupTower:
    """An encoder that declares frame groups, so a long video is split."""

    video_frame_group_temporal_patches = 1

    def __init__(self, runner):
        self.encode_items = _encoder(runner)

    def video_embedding_bytes_per_token(self):
        return _HIDDEN * 4

    def encode(self, items):
        return self.encode_items(items)


def _video_with_grid(seed, frames):
    item, frames = _media(Modality.VIDEO, seed, frames)
    # Each frame's patch rows map to its tokens one to one.
    item.model_specific_data["video_grid_thw"] = torch.tensor([[frames, 2, 3]])
    return item, frames


def _embed_chunk(requests, chunk_starts, chunk_lens, encode):
    """Embeds one chunk per request; returns the rows of their placeholders."""
    mm_inputs = [mm_input for mm_input, _ in requests]
    chunk_tokens = [
        tokens[start : start + length]
        for (_, tokens), start, length in zip(requests, chunk_starts, chunk_lens)
    ]
    input_ids = torch.tensor(
        [token for tokens in chunk_tokens for token in tokens], device="cuda"
    )
    placeholders = input_ids != 1
    embeds, _ = embed_mm_inputs(
        mm_inputs_list=mm_inputs,
        extend_prefix_lens=list(chunk_starts),
        extend_seq_lens=list(chunk_lens),
        input_ids=input_ids,
        input_embedding=nn.Embedding(4, _HIDDEN, device="cuda"),
        data_embedding_func_mapping={Modality.VIDEO: encode},
        owner_rids=[f"r{i}" for i in range(len(requests))],
    )
    return embeds[placeholders]


@pytest.mark.parametrize("graph", [False, True])
def test_frame_groups_of_a_chunk_survive_replays_for_other_requests(
    graph, single_rank_embedding_path
):
    """A long video's frame groups, packed four to a call with the graph on,
    share graph shapes with a one-frame video of another request in the batch."""
    mm_schedule.init_mm_embedding_cache(0)
    mm_schedule.drop_held_video_tails()
    runner = ViTCudaGraphRunner(_DoublingTower()) if graph else None
    tower = _FrameGroupTower(runner)
    long_video, one_frame = _video_with_grid(51, 6), _video_with_grid(52, 1)
    requests = [_request(long_video), _request(one_frame)]
    # Frame k takes tokens 7k (text) and 7k+1 to 7k+6; 30 cuts frame 4.
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        mm_schedule.envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(graph),
    ):
        first = _embed_chunk(requests, [0, 0], [30, 7], tower.encode)
        second = _embed_chunk(requests[:1], [30], [12], tower.encode)

    long_rows, one_frame_rows = long_video[0].feature * 2, one_frame[0].feature * 2
    torch.testing.assert_close(
        first, torch.cat([long_rows[:25], one_frame_rows]), rtol=0, atol=0
    )
    torch.testing.assert_close(second, long_rows[25:], rtol=0, atol=0)
    assert mm_schedule._held_video_tails == {}


def _qwen3_vl_vision_stub():
    from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel as Vision

    side, hidden = 48, 16
    cos, sin = torch.randn(2, 64, 4, device="cuda")
    vision = SimpleNamespace(
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        align_corners=False,
        num_grid_per_side=side,
        spatial_merge_size=2,
        pos_embed=nn.Embedding(side * side, hidden).to("cuda", torch.bfloat16),
        patch_embed=lambda x: x,
        rotary_pos_emb=SimpleNamespace(get_cos_sin=lambda n: (cos[:n], sin[:n])),
        graph_runners=SimpleNamespace(run=lambda **kwargs: kwargs),
    )
    for name in (
        "_prepare_graph_inputs",
        "_use_vectorized_pos_embed",
        "fast_pos_embed_interpolate_from_list",
        "fast_pos_embed_interpolate",
        "_get_interpolation_indices",
        "_calculate_indices_and_weights",
        "_get_position_embedding",
        "rot_pos_emb",
        "forward_with_cuda_graph",
    ):
        setattr(vision, name, MethodType(getattr(Vision, name), vision))
    return vision, hidden


def test_qwen3_vl_graph_inputs_do_not_wait_for_queued_work():
    """Preparing one frame-group pack's vision inputs must not wait for the
    previous pack's replay still queued on the stream."""
    vision, hidden = _qwen3_vl_vision_stub()
    grid = torch.tensor([[4, 16, 20]])
    inputs = [
        torch.zeros(4 * 16 * 20, hidden, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    ]
    vision.forward_with_cuda_graph(inputs[0], grid)
    torch.cuda.synchronize()

    torch.cuda._sleep(2_000_000_000)
    queued = torch.cuda.Event()
    queued.record()
    vision.forward_with_cuda_graph(inputs[1], grid)
    assert not queued.query()
    torch.cuda.synchronize()


def _tiny_vision(model_type):
    """A two-block Qwen3-VL or Qwen3-Omni tower with random weights and the
    aiter_attn backend."""
    from sglang.srt.configs.qwen3_omni import Qwen3OmniMoeVisionEncoderConfig
    from sglang.srt.configs.qwen3_vl import Qwen3VLVisionConfig
    from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeVisionEncoder
    from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel

    omni = model_type == "qwen3_omni"
    config = (Qwen3OmniMoeVisionEncoderConfig if omni else Qwen3VLVisionConfig)(
        depth=2,
        hidden_size=144,  # head size 72, as in Qwen3-VL
        intermediate_size=288,
        num_heads=2,
        out_hidden_size=144,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=256,
        deepstack_visual_indexes=[0],
    )
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):  # as the model loader builds it
            if omni:
                vision = Qwen3OmniMoeVisionEncoder(config)
            else:
                vision = Qwen3VLMoeVisionModel(config, use_data_parallel=True)
    finally:
        torch.set_default_dtype(dtype)
    torch.manual_seed(0)
    with torch.no_grad():
        for param in vision.parameters():
            param.normal_(0.0, 0.02)
    return vision.eval()


@pytest.mark.skipif(not is_hip(), reason="ViT graph with aiter_attn is ROCm only")
@pytest.mark.parametrize("model_type", ["qwen3_vl", "qwen3_omni"])
def test_rocm_vit_graph_image_embeddings_equal_eager(model_type):
    """Turning the ViT graph on must not change image embeddings on ROCm, for
    captured, replayed and over-capacity layouts and live deepstack weights."""
    group = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        is_first_rank=True,
        is_last_rank=True,
        ca_comm=None,
    )
    with (
        get_context().override_server_args(model_path="dummy", tp_size=1),
        get_parallel().override(
            tp_size=1,
            tp_rank=0,
            tp_group=group,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_tp_group=group,
            pp_size=1,
            pp_rank=0,
            pp_group=group,
        ),
        get_mm().override(mm_attention_backend="aiter_attn"),
        patch.object(linear, "_resolve_linear_group", return_value=group),
        envs.SGLANG_VIT_CUDA_GRAPH_CACHE_CAPACITY.override(2),
    ):
        vision = _tiny_vision(model_type)
        generator = torch.Generator("cuda").manual_seed(0)
        # (t, h, w) away from the native 16x16 grid, so interpolation matters:
        # two captures, a replay with new pixels and one layout past capacity
        for grid in (
            [[1, 8, 12]],
            [[1, 16, 16], [1, 6, 8]],
            [[1, 8, 12]],
            [[1, 12, 10]],
        ):
            grid = torch.tensor(grid)
            pixels = torch.randn(
                int(grid.prod(dim=1).sum()),
                3 * 2 * 16 * 16,
                dtype=torch.bfloat16,
                device="cuda",
                generator=generator,
            )
            with torch.no_grad():
                for param in vision.deepstack_merger_list.parameters():
                    param.add_(0.01)
                with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False):
                    eager = vision(pixels, grid)
                with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True):
                    graph = vision(pixels, grid)
            torch.testing.assert_close(graph, eager, rtol=0, atol=0)
        assert len(vision.graph_runners.block_graphs) == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
