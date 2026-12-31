"""CPU tests for DeepSeek V4.1 vision execution and query sharding on Ascend."""

from functools import partial
from itertools import pairwise
from types import SimpleNamespace as NS
from unittest.mock import DEFAULT, Mock, patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4 import vision, vision_tower
from sglang.srt.hardware_backend.npu.dsv4.vision_inputs import get_fixed_image_spans
from sglang.srt.hardware_backend.npu.graph_runner.dsv41_vit_graph import GraphAction
from sglang.srt.managers import mm_schedule as mm_utils
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


def _image(key, height, width):
    return NS(
        cache_key=bytes([key]) * 32,
        model_specific_data={"n_vit_h": height, "n_vit_w": width},
    )


def _vision_model():
    model = Mock(
        image_start=torch.empty(4, dtype=torch.bfloat16),
        config=NS(vision_dim=1024, vision_downsample_ratio=3),
        vision=Mock(pending_image_plans=[]),
    )
    model.vision.graph_runner.eager_inputs.return_value = ()
    model.vision.graph_runner.plan_shard.return_value = None
    return model


@pytest.fixture
def npu():
    """Simulate eager inference without requiring an NPU on the test worker."""
    with torch.no_grad(), patch.object(torch, "npu", create=True) as device:
        device.is_current_stream_capturing.return_value = False
        yield device


@pytest.fixture
def native_model(npu):
    model = _vision_model()
    model.vision.fused_blocks = None
    model.vision.can_shard_image.return_value = True
    return model


def _attention(**overrides):
    settings = {
        "q_size": 1024,
        "kv_size": 1024,
        "num_attention_heads_per_partition": 16,
        "_rl_on_policy_target": False,
    }
    return NS(**(settings | overrides))


@pytest.mark.parametrize(
    "attn,supported",
    [
        pytest.param(_attention(), True, id="supported"),
        pytest.param(_attention(q_size=2048, kv_size=2048), False, id="too-wide"),
        pytest.param(
            _attention(q_size=768, kv_size=768), False, id="non-power-of-two-width"
        ),
        pytest.param(_attention(kv_size=512), False, id="unequal-q-kv"),
        pytest.param(
            _attention(num_attention_heads_per_partition=12),
            False,
            id="non-power-of-two-heads",
        ),
        pytest.param(
            _attention(num_attention_heads_per_partition=512),
            False,
            id="short-rotary-head",
        ),
        pytest.param(_attention(_rl_on_policy_target=True), False, id="on-policy"),
    ],
)
def test_fused_vision_layout(attn, supported):
    assert vision._supports_fused_blocks(attn) == supported


def test_vision_options_require_supported_device_for_fusion():
    attn = _attention()
    blocks = Mock()
    with (
        patch.object(vision.npu_utils, "is_npu_arch35") as arch35,
        patch.object(vision.npu_utils, "is_npu_arch22", return_value=False) as arch22,
        patch.object(
            vision, "_load_fused_blocks", return_value=blocks.forward_vision_blocks
        ),
        envs.SGLANG_NPU_VIT_GRAPH_CAPACITY.override(2),
        envs.SGLANG_NPU_VIT_FUSION.override(True),
    ):
        arch35.return_value = False
        cache, fused = vision.vision_execution(attn)
        assert cache.capacity == 2
        assert cache.max_patches == 3072
        assert fused is None
        arch22.return_value = True
        cache, fused = vision.vision_execution(attn)
        assert cache.max_patches == 3072
        assert fused is blocks.forward_vision_blocks
        arch22.return_value = False
        arch35.return_value = True
        cache, fused = vision.vision_execution(attn)
        assert cache.max_patches == 4096
        assert fused is blocks.forward_vision_blocks
        with envs.SGLANG_NPU_VIT_FUSION.override(False):
            assert vision.vision_execution(attn)[1] is None


@pytest.mark.parametrize("error", [None, ValueError, RuntimeError])
def test_vision_falls_back_with_older_kernel_wheel(caplog, error):
    # Simulate an absent module or a wheel missing the second kernel.
    registry = NS(
        ImplementationNotFoundError=ValueError,
        UnsupportedGenerationError=RuntimeError,
        get_impl_by_name=Mock(side_effect=[Mock(), error]),
    )
    with (
        patch.object(vision.npu_utils, "is_npu_arch35", return_value=True),
        patch(
            "sglang.srt.layers.attention.vision.fused_infer_attention_score",
            create=True,
        ),
        # Loading the real registry queries ACL even on CPU test workers.
        patch.dict(
            "sys.modules",
            {
                "sgl_kernel_npu.operators.utils.registry": registry,
                "sgl_kernel_npu.operators.multimodal": NS() if error else None,
            },
        ),
        envs.SGLANG_NPU_VIT_FUSION.override(True),
    ):
        assert vision.vision_execution(_attention())[1] is None
        assert "Using native vision blocks" in caplog.text


@pytest.mark.parametrize("lengths", [(2, 3), (2, 3, 1, 2)])
def test_row_attention_reuses_buffers_in_token_order(lengths):
    rows = slice(2, 5)
    grid = torch.full((sum(lengths), 8), -1.0)
    keys = torch.arange(grid.numel(), dtype=grid.dtype).view(-1, 2, 4)
    values = -keys

    def gather(local, *, out):
        if len(lengths) == 2:
            expected = keys if torch.equal(local, keys[rows].flatten(1)) else values
        else:
            expected = torch.stack((keys, values), dim=1)
        assert torch.equal(local, expected[rows].flatten(1))
        out.copy_(expected.flatten(1))

    def attention(q, k, v, *, out, **kwargs):
        assert torch.equal(k, keys) and torch.equal(v, values)
        assert k.is_contiguous() and v.is_contiguous()
        assert kwargs["actual_seq_lengths"] == [len(q)]
        assert kwargs["actual_seq_lengths_kv"] == [len(grid)]
        context, lse = out
        assert lse.numel() == 0 and lse.dtype == torch.float32
        context.copy_(q)
        return out

    shard = NS(rows=rows, lengths=lengths, gather=gather)
    attend = vision_tower._RowAttention(shard, grid, heads=2)
    ops = NS(fused_infer_attention_score_out=attention)
    with patch.dict("sys.modules", {"sgl_kernel_npu.operators.attention": ops}):
        for _ in range(2):
            keys.add_(1)
            values.sub_(1)
            q = keys[rows]
            attend(NS(softmax_scale=None), q, q, values[rows], [len(q)], [len(grid)])
            assert torch.equal(grid[rows], q.flatten(1))
            assert torch.all(grid[: rows.start] == -1)
            assert torch.all(grid[rows.stop :] == -1)


def test_uneven_shards_choose_the_same_kv_exchange():
    # A 3-row local payload exceeds the average. All ranks must still
    # pack at the limit and switch to two gathers together above it.
    lengths = (3, 2, 2, 1)
    grid = torch.empty(sum(lengths), 8)
    average = 2 * grid.nbytes // len(lengths)
    for limit in (average, average - 1):
        with patch.object(vision_tower, "_MAX_PACKED_KV_BYTES_PER_RANK", limit):
            for rank in range(len(lengths)):
                shard = vision._QueryShard(NS(rank_in_group=rank), None, lengths, None)
                attend = vision_tower._RowAttention(shard, grid, heads=2)
                assert attend.pack_kv == (limit == average)


def test_query_shard_reuses_gather_destination():
    group = NS(device_group=object(), rank_in_group=1)
    shard = vision._QueryShard(group, None, (3, 2), None)
    local, full = torch.empty(2, 8), torch.empty(5, 8)
    gather = Mock()
    with patch.object(vision, "_uneven_gather", return_value=gather):
        assert shard.gather(local, out=full) is full
    gather.assert_called_once_with(
        full, local, [3, 2], group=group.device_group, async_op=True
    )
    gather.return_value.wait.assert_called_once_with()


def _slices_ending_at(*ends):
    return [slice(start, stop) for start, stop in pairwise((0, *ends))]


def test_fia_path_changes_above_short_aligned_boundary():
    grids = [(1, n) for n in (96, 128, 160, 192, 193)]
    assert list(vision.image_group_slices(grids, 1024)) == _slices_ending_at(2, 4, 5)


def test_group_budget_includes_tail_and_oversize():
    grids = [(1, n) for n in [12, 8, 28, 16, 8]]
    assert list(vision.image_group_slices([], 5)) == []
    assert list(vision.image_group_slices(grids, 0)) == [
        slice(i, i + 1) for i in range(len(grids))
    ]
    assert list(vision.image_group_slices(grids, 20)) == _slices_ending_at(2, 3, 4, 5)


def test_partial_tiles_can_share_an_attention_group():
    # Two 574 x 532 images each have 1558 rows. Their final RMSNorm
    # tiles are partial, but their FIA layout matches the 1540-row image.
    grids = [(38, 41), (41, 38), (28, 55)]
    budget = sum(h * w for h, w in grids)
    assert list(vision.image_group_slices(grids, budget)) == [slice(0, 3)]
    assert list(vision.image_group_slices(grids, budget - 1)) == _slices_ending_at(2, 3)


@torch.no_grad()
def test_pack_only_eligible_bf16_images_within_budget():
    grids = [(1, n) for n in (4096, 4096, 160, 8224, 160)]
    items = [NS(model_specific_data={"n_vit_h": h, "n_vit_w": w}) for h, w in grids]
    model = NS(
        config=NS(vision_dim=1024),
        vision=NS(can_pack_images=Mock(return_value=True), uses_ascend_attention=True),
        image_start=torch.empty(1, dtype=torch.bfloat16),
    )

    def groups():
        return [group for group, _ in vision.prepare_image_groups(model, items, Mock())]

    with (
        patch.object(vision.npu_utils, "is_npu_arch35", return_value=False),
        patch.object(vision.npu_utils, "is_npu_arch22", return_value=False) as arch22,
    ):
        assert groups() == [[grid] for grid in grids]
        arch22.return_value = True
        assert groups() == [grids[:2], *[[grid] for grid in grids[2:]]]
        with envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(4096):
            assert groups() == [[grid] for grid in grids]
        with envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(0):
            assert groups() == [grids[:2], *[[grid] for grid in grids[2:]]]
    with patch.object(vision.npu_utils, "is_npu_arch35", return_value=True):
        assert groups() == [grids[:2], *[[grid] for grid in grids[2:]]]
        with patch.object(model.vision, "uses_ascend_attention", False):
            assert groups() == [[grid] for grid in grids]
        model.image_start = model.image_start.float()
        assert groups() == [[grid] for grid in grids]
        model.image_start = model.image_start.bfloat16()
        model.vision.can_pack_images.return_value = False
        assert groups() == [[grid] for grid in grids]


def test_only_later_host_rgb_groups_use_the_upload_stream(npu):
    items = [_image(i, 1, n) for i, n in enumerate((160, 156, 164, 192))]
    for item in items[:-1]:
        item.model_specific_data[vision.GPU_PLAN_KEY] = {}
        item.feature = torch.empty(1, dtype=torch.uint8)

    model = _vision_model()
    prepare = Mock(side_effect=lambda _: Mock())
    with (
        patch.object(vision.npu_utils, "is_npu_arch35", return_value=True),
        patch.object(vision, "_image_stream", return_value=Mock()) as stream,
    ):
        groups = list(vision.prepare_image_groups(model, items, prepare))

    current = npu.current_stream.return_value
    upload = stream.return_value
    npu.stream.assert_called_once_with(upload)
    current.wait_stream.assert_called_once_with(upload)
    upload.wait_stream.assert_called_once_with(current)
    assert [call.args[0] for call in prepare.call_args_list] == items
    assert [len(patches) for _, patches in groups] == [1, 2, 1]
    for tensor in groups[1][1]:
        tensor.record_stream.assert_called_once_with(current)


def test_packed_images_keep_fia_alignment_and_order():
    # 128 is short even though it is a multiple of 32. Check both
    # transitions as well as an oversized image in the middle.
    sizes = [128, 156, 160, 192, 3456, 3672, 1540, 1536]
    grids = [(1, n) for n in sizes]
    groups = partial(vision.image_group_slices, grids)
    assert list(groups(8192)) == _slices_ending_at(2, 5, 7, 8)
    assert list(groups(2048)) == _slices_ending_at(2, 4, 5, 6, 7, 8)


def test_npu_vision_routing_uses_the_moe_row_domain():
    batch = NS(
        forward_mode=ForwardMode.EXTEND,
        global_forward_mode=ForwardMode.EXTEND,
        mm_input_embeds=None,
    )
    # A remote image is visible only when we gather before routing.
    assert not vision.needs_vision_topk(batch, gather_dp_rows=False)
    assert vision.needs_vision_topk(batch, gather_dp_rows=True)
    batch.forward_mode = ForwardMode.IDLE
    assert vision.needs_vision_topk(batch, gather_dp_rows=True)
    batch.mm_input_embeds = torch.empty(1, 4)
    batch.forward_mode = ForwardMode.EXTEND
    assert vision.needs_vision_topk(batch, gather_dp_rows=False)
    for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
        batch.forward_mode = batch.global_forward_mode = mode
        for gather in (False, True):
            assert not vision.needs_vision_topk(batch, gather_dp_rows=gather)


def _exchange_plan(agree=True, *, peer=0):
    """Copy the local plan to every peer and optionally simulate one mismatch."""

    def exchange(peers, local, group, async_op):
        peers.copy_(local)
        if not agree:
            peers[peer, 0] ^= 1
        return DEFAULT

    return patch("torch.distributed.all_to_all_single", side_effect=exchange)


@pytest.mark.parametrize("rank", [0, 1, 2])
@pytest.mark.parametrize(
    "world_size,grids,spans",
    [
        (3, [(3, 3), (3, 6)], [4, 5]),
        # Keep whole images when sharding is disabled.
        (4, [(88, 64), (96, 88)], [692, 994]),
    ],
)
def test_parallel_images_preserve_order_with_idle_rank(rank, world_size, grids, spans):
    images = [_image(i, *grid) for i, grid in enumerate(grids)]
    values = [torch.full((rows, 4), float(i)) for i, rows in enumerate(spans)]
    group = Mock(world_size=world_size, rank_in_group=rank)
    model = _vision_model()
    model.vision.fused_blocks = None
    model.config.vision_downsample_ratio = 3
    calls = []

    def broadcast(tensor, src):
        # The larger second image is assigned first.
        expected = values[1 - src]
        if src == rank:
            assert torch.equal(tensor, expected)
        else:
            tensor.copy_(expected)
        calls.append((src, tensor.shape[0]))

    group.broadcast.side_effect = broadcast
    encode = Mock(return_value=[values[1 - rank]] if rank < 2 else [])

    with _exchange_plan():
        result = vision.encode_images_parallel(group, model, encode, images, spans)
    if rank < 2:
        encode.assert_called_once_with([images[1 - rank]])
    else:
        encode.assert_not_called()
    assert calls == [(0, spans[1]), (1, spans[0])]
    assert all(torch.equal(a, b) for a, b in zip(result, values, strict=True))


@pytest.mark.parametrize(
    "limit", [vision.MAX_GRAPH_PATCHES_910C, vision.MAX_GRAPH_PATCHES_950]
)
def test_native_sharding_preserves_local_graphs(limit):
    tower = vision_tower.AscendViT(
        NS(
            vision_dim=64,
            vision_n_heads=1,
            vision_n_layers=0,
            vision_patch_size=14,
            vision_rope_theta=10000,
        )
    )
    tower._use_rotary_mul = True
    tower.graph_runner = NS(capacity=1, max_patches=limit)

    assert not tower.can_pack_images()
    assert not tower.can_shard_image(limit)
    assert tower.can_shard_image(limit + 1)
    with tower.register_forward_hook(lambda *args: None):
        assert not tower.can_shard_image(limit + 1)

    tower.graph_runner.capacity = 0
    assert tower.can_pack_images()
    assert tower.can_shard_image(limit)


@pytest.mark.parametrize(
    "tp,query_threshold,row_threshold",
    [(2, 52 * 52, 54 * 54), (4, 48 * 48, 60 * 60), (8, 52 * 52, 70 * 70)],
)
def test_native_sharding_thresholds(native_model, tp, query_threshold, row_threshold):
    layout = partial(vision._query_shard_layout, native_model, world_size=tp)
    with (
        patch.object(vision.npu_utils, "is_npu_arch22", return_value=True),
        patch.object(
            vision_tower, "supports_local_projections", return_value=False
        ) as projections,
    ):
        assert not layout([query_threshold - 1])
        # Query-only sharding keeps full projections even with a custom layer.
        assert layout([query_threshold])
        assert layout([row_threshold - 1])
        projections.assert_not_called()
        assert not layout([row_threshold])
        projections.return_value = True
        assert layout([row_threshold])


@pytest.mark.parametrize("agree", [True, False])
def test_native_attention_checks_the_shared_plan(native_model, agree):
    group = Mock(world_size=4, rank_in_group=0)
    tower = native_model.vision
    # Grid and span for the 2400 x 1700 JPEG with 3 x 3 patch merging.
    h, w = 78, 110
    span = vision.num_image_tokens(26, 37)
    image = _image(0, h, w)
    patches = torch.empty(0)
    tower.graph_runner.eager_inputs.return_value = ("cos", "sin", "metadata")
    encode = Mock()
    with patch.object(vision, "_exchange_image_plan", return_value=lambda: agree):
        vision.encode_images_parallel(group, native_model, encode, [image], [span])
        tower.can_shard_image.assert_called_once_with(h * w)
        shard = encode.call_args.kwargs["vision_forward"]
        shard(patches, h, w)
        tower.graph_runner.plan_shard.assert_not_called()
        if agree:
            tower._run_blocks.assert_called_once_with(
                patches, "cos", "sin", "metadata", shard=shard
            )
        else:
            tower.assert_called_once_with(patches, h, w)
            tower._run_blocks.assert_not_called()
        tower.can_shard_image.return_value = False
        assert not vision._query_shard_layout(native_model, [h * w], group.world_size)


@pytest.mark.parametrize(
    "sizes, targets",
    [
        ([34 * 46, 78 * 110, 46 * 34], [1]),
        ([78 * 110, 64 * 128], [0, 1]),
        ([70 * 70, 70 * 70], []),
        ([64 * 88, 88 * 64], [0, 1]),
        ([64 * 88, 34 * 46, 88 * 64], []),
        ([34 * 46, 64 * 88], [1]),
        ([34 * 46, 75 * 75], []),
        ([78 * 110, 34 * 46, 64 * 128], [0, 2]),
    ],
)
def test_native_multi_image_layout(native_model, sizes, targets):
    layout = partial(vision._query_shard_layout, native_model, sizes, 4)
    with (
        patch.object(vision.npu_utils, "is_npu_arch22", return_value=True) as arch22,
        patch.object(
            vision_tower, "supports_local_projections", return_value=True
        ) as projections,
    ):
        assert [i for i, _ in layout()] == targets
        projections.return_value = False
        assert not layout()
        projections.return_value = True
        arch22.return_value = False
        assert not layout()


def test_parallel_image_plan_only_waits_for_shardable_misses():
    group = Mock(world_size=2)
    model = _vision_model()
    plan = [(b"a" * 32, 3, 6), (b"b" * 32, 6, 3)]
    works = [Mock() for _ in range(5)]
    submitted = iter(works)

    def exchange(peers, local, group, async_op):
        assert async_op
        peers.copy_(local)
        return next(submitted)

    with patch("torch.distributed.all_to_all_single", side_effect=exchange):
        for local_plan in ([], plan[:1], [], []):
            assert vision._exchange_image_plan(group, model.vision, local_plan) is None
        works[0].wait.assert_called_once()
        matches = vision._exchange_image_plan(group, model.vision, plan)
        for work in works[1:]:
            work.wait.assert_not_called()
        assert matches()
        for work in works:
            work.wait.assert_called_once()
        assert not model.vision.pending_image_plans


@pytest.mark.parametrize(
    "actions, expected",
    [
        ([GraphAction.REPLAY, GraphAction.CAPTURE], GraphAction.CAPTURE),
        (
            [GraphAction.REPLAY, GraphAction.CAPTURE, GraphAction.EAGER],
            GraphAction.EAGER,
        ),
        ([GraphAction.REPLAY, GraphAction.REPLAY], GraphAction.REPLAY),
    ],
)
@pytest.mark.parametrize("different_image", [False, True])
def test_shard_graph_consensus(actions, expected, different_image):
    group = Mock(world_size=len(actions))
    model = _vision_model()

    def exchange(peers, local, group, async_op):
        peers.copy_(local)
        peers[:, -1] = torch.tensor(actions, dtype=peers.dtype)
        if different_image:
            peers[-1, 0] ^= 1
        return Mock()

    with patch("torch.distributed.all_to_all_single", side_effect=exchange):
        for action in actions:
            graph_plan = Mock(action=action)
            matches = vision._exchange_image_plan(
                group, model.vision, [(b"a", 6, 6)], (12,) * len(actions), graph_plan
            )
            assert matches() == (not different_image)
            assert graph_plan.action == (action if different_image else expected)


@pytest.mark.parametrize("arch22", [False, True])
def test_medium_image_plan_exchange(npu, arch22):
    # 64 x 96 patches produce 22 rows of 32 tokens plus newlines and bounds.
    image = _image(1, 64, 96)
    group = Mock(world_size=4, rank_in_group=0)
    model = _vision_model()
    encode = Mock()
    with (
        patch.object(vision.npu_utils, "is_npu_arch22", return_value=arch22),
        patch.object(vision, "_can_shard_vision", return_value=True),
        patch.object(vision, "_exchange_image_plan") as exchange,
    ):
        vision.encode_images_parallel(group, model, encode, [image], [728])
        if arch22:
            exchange.assert_called_once()
            assert encode.call_args.kwargs["vision_forward"].lengths == (1536,) * 4
            exchange.reset_mock()
        else:
            assert vision.encode_images_parallel(group, model, encode, [], [728]) == []
            exchange.assert_not_called()
            encode.assert_called_once_with([image])
        # Deduplicated spans already require a shared plan.
        vision.encode_images_parallel(group, model, encode, [image], [728, 728])
        exchange.assert_called_once()
        assert encode.call_args.kwargs["vision_forward"].lengths == (1536,) * 4


@pytest.mark.parametrize(
    "world_size,agree,split",
    [
        (2, True, True),
        (4, True, True),
        (4, False, False),
        (8, True, True),
        (8, False, False),
        (16, True, False),
    ],
)
def test_parallel_images_split_one_remaining_miss(npu, world_size, agree, split):
    # A 96 × 88 grid produces 32 rows of 30 tokens, row separators and two bounds.
    image = _image(2, 96, 88)
    group = Mock(world_size=world_size, rank_in_group=0)
    model = _vision_model()
    work = Mock()
    patches = torch.empty(0)

    def run(items, vision_forward=None):
        work.wait.assert_not_called()
        if vision_forward is not None:
            vision_forward(patches, 96, 88)

    encode = Mock(side_effect=run)

    def exchange(peers, local, group, async_op):
        def finish():
            model.vision.patch_embed.assert_called_once_with(patches)
            peers.copy_(local)
            if not agree:
                peers[-1, 0] ^= 1

        work.wait.side_effect = finish
        return work

    with patch("torch.distributed.all_to_all_single", side_effect=exchange) as sync:
        vision.encode_images_parallel(group, model, encode, [image], [4, 994])
    sync.assert_called_once()
    encode.assert_called_once()
    assert encode.call_args.args == ([image],)
    if world_size in (2, 4, 8):
        work.wait.assert_called_once()
        shard = model.vision.fused_blocks.call_args.kwargs["shard"]
        if split:
            assert shard.lengths == (96 * 88 // world_size,) * world_size
        else:
            assert shard is None
    else:
        assert not encode.call_args.kwargs
    group.broadcast.assert_not_called()


@pytest.mark.parametrize("world_size", [4, 8])
@pytest.mark.parametrize("agree", [False, True])
def test_large_pair_shares_one_plan_and_preserves_order(npu, world_size, agree):
    grids = [(88, 64), (96, 88)]
    images = [_image(i, *grid) for i, grid in enumerate(grids)]
    group = Mock(world_size=world_size, rank_in_group=0)
    model = _vision_model()

    def encode(items, vision_forward):
        index = images.index(items[0])
        h, w = grids[index]
        vision_forward(torch.empty(0), h, w)
        shard = model.vision.fused_blocks.call_args.kwargs["shard"]
        if agree:
            assert shard.lengths == (h * w // world_size,) * world_size
        else:
            assert shard is None
        return [index]

    with _exchange_plan(agree, peer=-1) as sync:
        spans = [692, 994]
        result = vision.encode_images_parallel(group, model, encode, images, spans)
    assert result == [0, 1]
    sync.assert_called_once()
    sync.return_value.wait.assert_called_once()
    group.broadcast.assert_not_called()


@pytest.mark.parametrize(
    "sizes,world_size,targets",
    [
        ([], 4, ()),
        ([5631], 2, ()),
        ([5632], 2, (0,)),
        ([5631], 4, ()),
        ([5632], 4, (0,)),
        ([5631], 8, ()),
        ([5632], 8, (0,)),
        ([1564, 8580, 1564], 8, (1,)),
        ([8580, 7200], 8, (0, 1)),
        ([8580] + [1024] * 8, 8, (0,)),
        ([8580] + [1024] * 9, 8, ()),
        ([8580, 3456], 2, ()),
        ([3456, 8580, 3672], 4, (1,)),
        ([7200, 1024], 4, ()),
        ([7799, 1024], 4, ()),
        ([7800, 3704], 4, ()),
        ([3456, 7800], 4, (1,)),
        ([7905, 3456, 3672], 4, (0,)),
        ([8192, 4096], 4, ()),
        ([8192, 3072], 4, (0,)),
        ([8580, 7200], 4, (0, 1)),
        ([7800, 5632], 2, ()),
        ([7799, 7799], 4, ()),
        ([7800, 5631], 4, ()),
        ([5632, 7800], 4, (0, 1)),
        ([7800, 7800, 1564], 4, ()),
        ([8580] + [1024] * 4, 4, (0,)),
        ([8580] + [1024] * 5, 4, ()),
    ],
)
def test_fused_950_query_shard_targets(sizes, world_size, targets):
    with patch.object(vision.npu_utils, "is_npu_arch22", return_value=False):
        assert (
            vision._query_shard_targets(NS(fused_blocks=True), sizes, world_size)
            == targets
        )


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_910c_multi_image_sharding_thresholds(world_size):
    with patch.object(vision.npu_utils, "is_npu_arch22", return_value=True):
        tower = NS(fused_blocks=True)

        def targets(*sizes):
            return vision._query_shard_targets(tower, list(sizes), world_size)

        pair = (0, 1) if world_size in (4, 8) else ()
        assert targets(70 * 70 - 1, 75 * 75) == ()
        assert targets(70 * 70, 75 * 75) == pair
        assert targets(75 * 75, 75 * 75) == pair
        assert targets(64 * 64, 72 * 54) == ()
        assert targets(1564, 75 * 75, 1564) == (1,)
        assert targets(1564, 8580, 1564) == (1,)
        assert targets(8580, 8192) == pair
        assert targets(8580, 1564, 8192) == ((0, 2) if pair else ())
        assert targets(1564, 8580, 8192) == ((1, 2) if pair else ())
        assert targets(8580, 8192, 1564, 2304) == pair
        assert targets(8580, 8192, 6400) == ()
        assert targets(1564, 1564) == ()


@pytest.mark.parametrize("arch22", [True, False])
def test_native_multi_image_sharding(arch22):
    with patch.object(vision.npu_utils, "is_npu_arch22", return_value=arch22):

        def targets(*sizes):
            return vision._query_shard_targets(NS(fused_blocks=None), list(sizes), 4)

        assert targets(4900, 5631) == ()
        assert targets(4900, 5632) == ((0, 1) if arch22 else ())
        assert targets(7799, 5632, 1564) == ()
        assert targets(7800, 5632, 1564) == ((0, 1) if arch22 else ())


def test_whole_images_keep_request_indices_around_two_shards():
    sizes = [1024, 8580, 1564, 8192]
    for rank in range(4):
        group = Mock(world_size=4, rank_in_group=rank)
        local, order, owners = vision._assign_whole_images(group, sizes, (1, 3))
        assert order == [2, 0]
        assert owners == [0, 3]
        assert local == {0: [2], 3: [0]}.get(rank, [])


@pytest.mark.parametrize("agree", [False, True])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("world_size", [4, 8])
def test_parallel_images_shard_middle_image_before_broadcast(
    npu, agree, graph, world_size
):
    sizes = [4, 994, 5]
    images = [_image(1, 3, 3), _image(2, 96, 88), _image(3, 3, 6)]
    values = [torch.full((n, 4), i, dtype=torch.bfloat16) for i, n in enumerate(sizes)]
    group = Mock(world_size=world_size, rank_in_group=world_size - 1)
    model = _vision_model()
    runner = model.vision.graph_runner
    if graph:
        runner.plan_shard.return_value = Mock(action=GraphAction.REPLAY)
    encoded = []

    def encode(items, vision_forward=None):
        if vision_forward is not None:
            assert items == [images[1]]
            side.wait_stream.assert_called_once_with(current)
            vision_forward(torch.empty(0), 96, 88)
        elif items == [images[2]]:
            current.wait_stream.assert_called_once_with(side)
        else:
            current.wait_stream.assert_not_called()
        encoded.extend(images.index(item) for item in items)
        return [values[images.index(item)] for item in items]

    def broadcast(rows, src):
        current.wait_stream.assert_called_once_with(side)
        record.assert_called_once_with(current)
        if src == 0:
            rows.copy_(values[2])

    group.broadcast.side_effect = broadcast
    with (
        patch.object(vision, "_image_stream") as stream,
        patch.object(values[1], "record_stream") as record,
        _exchange_plan(agree) as sync,
    ):
        current = npu.current_stream.return_value
        side = stream.return_value
        result = vision.encode_images_parallel(group, model, encode, images, sizes)
    sync.assert_called_once()
    sync.return_value.wait.assert_called_once()
    npu.stream.assert_called_once_with(side)
    current.wait_stream.assert_called_once_with(side)
    record.assert_called_once_with(current)
    if graph and agree:
        runner.plan_shard.return_value.run.assert_called_once()
    else:
        assert (
            model.vision.fused_blocks.call_args.kwargs["shard"] is not None
        ) == agree
    assert encoded == ([1, 0] if agree else [1, 0, 2])
    assert [call.kwargs["src"] for call in group.broadcast.call_args_list] == (
        [0, world_size - 1] if agree else []
    )
    torch.testing.assert_close(result, values)


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_small_image_sharding_respects_eager_and_replay_thresholds(npu, tp):
    model = _vision_model()
    tower = model.vision
    tower.graph_runner.capacity = 1
    tower.blocks = [NS(attn=_attention())]
    patches = 39 * 39

    with (
        patch.object(
            vision, "_head_exchange", return_value=None if tp == 2 else Mock()
        ) as exchange,
        patch.object(vision, "_uneven_gather") as gather,
        patch.object(vision.npu_utils, "is_npu_arch22", return_value=True),
        patch.object(vision_tower, "supports_local_projections", return_value=True),
    ):
        layout = partial(vision._query_shard_layout, model)
        assert layout([patches], tp)
        assert not layout([patches - 1], tp)
        assert not layout([patches, patches], tp)

        tower.graph_runner.capacity = 0
        minimum = 48 * 48
        assert not layout([minimum - 1], tp)
        assert layout([minimum], tp)

        tower.graph_runner.capacity = 1
        exchange.return_value = None
        assert bool(layout([patches], tp)) == (tp == 2)
        gather.return_value = None
        assert not layout([patches], tp)
        assert not layout([48 * 48], tp)
        # The large-grid path also supports the all-to-all fallback.
        assert not layout([52 * 52 - 1], tp)
        assert layout([52 * 52], tp)
        tower.fused_blocks = None
        assert not layout([patches], tp)
        tower.can_shard_image.return_value = True
        assert bool(layout([minimum], tp)) == (tp == 4)


def test_single_image_shard_graph_stays_on_caller_stream(npu):
    image = _image(1, 96, 88)
    group = Mock(world_size=4, rank_in_group=0)
    model = _vision_model()
    runner = model.vision.graph_runner
    expected = torch.arange(994 * 4).reshape(994, 4)
    runner.plan_shard.return_value = Mock(run=Mock(return_value=expected))

    def encode(items, *, vision_forward):
        return [vision_forward(torch.empty(0), 96, 88)]

    with patch.object(vision, "_exchange_image_plan"):
        result = vision.encode_images_parallel(group, model, encode, [image], [994])
    torch.testing.assert_close(result, [expected])
    npu.stream.assert_not_called()


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("width", [256, 512, 1024])
def test_query_lengths_preserve_attention_and_norm_alignment(world_size, width):
    for patches in range(vision._MIN_SHARD_GRAPH_PATCHES, 96 * 96 + 1):
        parts = vision._query_lengths(patches, width, world_size)
        # At width 256 each full tile spans 16 rows. An odd tile count
        # cannot give every rank an odd share when the group size is even.
        if width == 256 and patches % 32 == 16:
            assert parts is None
            continue
        assert len(parts) == world_size
        assert min(parts) > 128
        assert sum(parts) == patches
        for size in parts:
            if patches * width % 4096 == 0:
                assert size * width % 4096 == 0
            assert (size % 32 == 0) == (patches % 32 == 0)


@pytest.mark.parametrize("lengths", [(4, 8), (8, 8), (8, 8, 8, 4), (4,) * 4])
def test_query_shard_gathers_rows_in_order(lengths):
    rows = torch.arange(3 * sum(lengths)).reshape(-1, 3)
    parts = rows.split(lengths)
    world_size = len(lengths)
    for rank, local in enumerate(parts):
        group = Mock(rank_in_group=rank)
        shard = vision._QueryShard(group, None, lengths, lambda: True)
        with (
            patch.object(vision, "_uneven_gather", return_value=None),
            patch("torch.distributed.all_to_all_single") as exchange,
        ):
            work = Mock()

            def start(out, *args, work=work, **kwargs):
                out.copy_(rows)
                return work

            exchange.side_effect = start
            result = shard.gather(rows[shard.rows])
            work.wait.assert_called_once_with()
        exchange.assert_called_once()
        (out, sent), kwargs = exchange.call_args
        assert out is result
        assert kwargs["async_op"]
        assert kwargs["group"] is group.device_group
        assert kwargs["output_split_sizes"] == list(lengths)
        assert kwargs["input_split_sizes"] == [len(local)] * world_size
        for piece in sent.chunk(world_size):
            torch.testing.assert_close(piece, local)
        torch.testing.assert_close(result, rows)


def test_native_gather_sends_local_rows_once():
    group = Mock(rank_in_group=1)
    lengths = (8, 4)
    shard = vision._QueryShard(group, None, lengths, lambda: True)
    local = torch.randn(lengths[1], 3)
    gather = Mock()
    with patch.object(vision, "_uneven_gather", return_value=gather):
        result = shard.gather(local)
    assert result.shape == (sum(lengths), local.shape[1])
    gather.assert_called_once_with(
        result, local, list(lengths), group=group.device_group, async_op=True
    )
    gather.return_value.wait.assert_called_once_with()


@pytest.mark.parametrize("missing", ["gather", "head_exchange", "fusion"])
def test_mixed_collectives_disable_sharding(missing):
    group = Mock(world_size=4)
    plans = []

    def exchange(peers, local, group, async_op):
        plans.append((peers, local))
        return Mock()

    checks = []
    for rank in range(group.world_size):
        # All ranks must agree on the kind of payload and collective.
        available = rank != group.world_size - 1
        fused = Mock() if available or missing != "fusion" else None
        gather = Mock() if available or missing != "gather" else None
        heads = Mock() if available or missing != "head_exchange" else None
        with (
            patch.object(vision, "_uneven_gather", return_value=gather),
            patch.object(vision, "_head_exchange", return_value=heads),
            patch("torch.distributed.all_to_all_single", side_effect=exchange),
        ):
            checks.append(
                vision._exchange_image_plan(
                    group,
                    NS(pending_image_plans=[], fused_blocks=fused),
                    [(b"a", 6, 6)],
                    (9,) * group.world_size,
                )
            )
    for peers, _ in plans:
        for rank, (_, local) in enumerate(plans):
            peers[rank].copy_(local[rank])
    assert [check() for check in checks] == [False] * group.world_size


def test_parallel_images_divergent_cache_falls_back_on_every_rank():
    images = []
    for key, offsets in enumerate([(0, 3), (4, 8)], start=1):
        item = MultimodalDataItem(modality=Modality.IMAGE, offsets=[offsets])
        item.set_identity(bytes([key]) * 32)
        item.model_specific_data = {"n_vit_h": 3, "n_vit_w": 3}
        images.append(item)
    mm = MultimodalInputs(mm_items=images)
    group = Mock(world_size=2, rank_in_group=0)
    values = [torch.ones(4, 4), torch.zeros(5, 4)]
    by_key = {item.cache_key: rows for item, rows in zip(images, values, strict=True)}
    encoded = []

    def encode(items):
        encoded.extend(item.cache_key for item in items)
        return [by_key[item.cache_key] for item in items]

    model = _vision_model()
    model.config.vision_downsample_ratio = 3
    sharded = partial(vision.encode_images_parallel, group, model)

    def disagree(peers, local, group, async_op):
        def finish():
            assert len(encoded) == 1
            peers.copy_(local)
            peers[1][0] ^= 1

        return Mock(wait=finish)

    spans_for = partial(
        get_fixed_image_spans,
        encode,
        [mm],
        device=torch.device("cpu"),
        hidden_size=4,
        encode_misses=sharded,
    )
    with (
        patch.object(mm_utils, "embedding_cache", MultiModalStaticCache(1024)),
        patch("torch.distributed.all_to_all_single", side_effect=disagree) as exchange,
    ):
        for _ in range(2):
            spans = spans_for([0], [9])
            assert [start for start, _ in spans] == [0, 4]
            for (_, rows), expected in zip(spans, values, strict=True):
                torch.testing.assert_close(rows, expected)
        # Only one small image overlaps this chunk. Neither peer needs to communicate.
        spans_for([4], [3])
    assert sorted(encoded) == sorted(by_key)
    assert exchange.call_count == 2
    cold, warm = [call.args[1] for call in exchange.call_args_list]
    assert cold.ndim == 2 and cold.shape[0] == 2
    assert torch.equal(cold[0], cold[1])
    assert cold.shape == warm.shape and not torch.equal(cold, warm)
    group.broadcast.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
