# SPDX-License-Identifier: Apache-2.0
"""Ascend vision execution, image distribution and routing."""

from functools import cache

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import utils as npu_utils
from sglang.srt.hardware_backend.npu.graph_runner.dsv41_vit_graph import (
    MAX_GRAPH_PATCHES_910C,
    MAX_GRAPH_PATCHES_950,
    DSV41VisionGraphCache,
    GraphAction,
)
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    num_image_tokens,
)
from sglang.srt.utils.common import ceil_div


def get_vit_grid(item) -> tuple[int, int]:
    """Read the processor's grid directly, without two dynamic attribute lookups."""
    metadata = item.model_specific_data
    return int(metadata["n_vit_h"]), int(metadata["n_vit_w"])


# Keep query shards aligned when the full grid has complete norm tiles.
_QUERY_TILE_ELEMENTS = 4096
_FIA_ALIGNMENT = 32
_FIA_SHORT_SEQUENCE_LIMIT = 128

_QUERY_SHARD_TP_SIZES = (2, 4, 8)
_PAIR_SHARD_TP_SIZES = (4, 8)
_MAX_PENDING_PLAN_EXCHANGES = 3

# Below 52 x 52, gathering normalized rows once per block is cheaper
# in eager mode than gathering K and V after a local QKV projection.
MIN_LARGE_GRID_PATCHES_910C = 52 * 52

# Two TP passes compete with two concurrent whole images. At 64 x 64 they
# lose, while at 70 x 70 they win consistently on both TP4 and TP8.
_MIN_PAIR_GRID_PATCHES_910C = 70 * 70

# With fused blocks, gathering normalized rows once per block pays off
# from 48 x 48 on TP2/4/8. Smaller grids need replay to amortize launches.
_MIN_QUERY_PATCHES_910C = 48 * 48
_NATIVE_ROW_PATCHES_910C = {
    2: 54 * 54,
    4: 60 * 60,
    8: 70 * 70,
}

# At the 39 x 39 thumbnail grid, TP only pays off on replay.
_MIN_SHARD_GRAPH_PATCHES = 39 * 39
_DOMINANT_PATCH_MARGIN_910C = 3072
_MIN_QUERY_SHARD_PATCHES_950 = 5632
_DOMINANT_PATCH_MARGIN_950 = 4096
# The shared span estimate includes delimiters. On 950 require more work
# before exchanging a plan for a single span that may already be cached.
_MIN_SINGLE_SPAN_PATCH_BUDGET_950 = 7168

# Two TP passes compete with encoding both images concurrently. Keep the
# larger pair budgets even on devices that can split smaller single images.
_MIN_LARGE_GRID_PATCHES = 7800
_MIN_SECONDARY_PATCHES = _MIN_QUERY_SHARD_PATCHES_950

# Bound temporary packed activations to two 4096-patch grids.
_MAX_PACKED_PATCHES = 8192
_MAX_FUSED_WIDTH = 1024
_MIN_ROTARY_HEAD_DIM = 4


def use_fp32_vision_gate(forward_batch) -> bool:
    """Keep text routing stable when a neighbour adds an image to prefill."""
    if forward_batch is None:
        return False
    mode = forward_batch.global_forward_mode or forward_batch.forward_mode
    return mode.is_extend_without_speculative() and npu_utils.is_npu_arch35()


def needs_vision_topk(forward_batch, *, gather_dp_rows: bool) -> bool:
    """Decide from host metadata, without synchronizing the device token IDs."""
    if forward_batch is None:
        return True
    # A DP gather may include images from another rank even on a local idle
    # rank. Use the global mode in that case. A2A routes before dispatch.
    if gather_dp_rows:
        mode = forward_batch.global_forward_mode
        return mode is None or mode.is_extend_without_speculative()
    return (
        forward_batch.forward_mode.is_extend_without_speculative()
        and forward_batch.mm_input_embeds is not None
    )


def _can_shard_single_grid(tower, patches, world_size):
    if not npu_utils.is_npu_arch22():
        return patches >= _MIN_QUERY_SHARD_PATCHES_950

    # Large grids can use the all-to-all fallback. Smaller grids need
    # native AllGather for fusion or a query-only split at TP4.
    if patches >= MIN_LARGE_GRID_PATCHES_910C:
        return True
    eager = patches >= _MIN_QUERY_PATCHES_910C
    if tower.fused_blocks is None:
        # At TP2, query gathers cost more than local attention on a 48 x 48 grid.
        return eager and world_size == 4
    if patches < _MIN_SHARD_GRAPH_PATCHES or _uneven_gather() is None:
        return False
    if eager:
        return True

    # Only replay pays off below the eager threshold.
    if not tower.graph_runner.capacity:
        return False
    return world_size == 2 or (
        _head_exchange(world_size) is not None
        and tower.blocks[0].attn.num_attention_heads_per_partition % world_size == 0
    )


def _query_shard_targets(tower, sizes: list[int], world_size: int) -> tuple[int, ...]:
    """Pick one dominant grid or a pair large enough to amortize two TP passes."""
    if world_size not in _QUERY_SHARD_TP_SIZES or not 1 <= len(sizes) <= world_size + 1:
        return ()
    if len(sizes) == 1:
        return (0,) if _can_shard_single_grid(tower, sizes[0], world_size) else ()

    arch22 = npu_utils.is_npu_arch22()
    can_pair = world_size in _PAIR_SHARD_TP_SIZES
    if not arch22 and (tower.fused_blocks is None or not can_pair):
        return ()

    ordered = sorted(sizes, reverse=True)
    largest, second = ordered[:2]
    if tower.fused_blocks is None and largest < _MIN_SECONDARY_PATCHES:
        return ()

    if len(sizes) == 2:
        if can_pair and arch22 and second >= _MIN_PAIR_GRID_PATCHES_910C:
            return (0, 1)
        if second >= _MIN_SECONDARY_PATCHES:
            return (0, 1) if can_pair and largest >= _MIN_LARGE_GRID_PATCHES else ()
    elif (
        arch22
        and can_pair
        and second >= _MIN_SECONDARY_PATCHES
        and ordered[2] <= MAX_GRAPH_PATCHES_910C
    ):
        # Two TP passes compete with the remaining images on the local stream.
        if tower.fused_blocks is None and largest < _MIN_LARGE_GRID_PATCHES:
            return ()
        return tuple(i for i, n in enumerate(sizes) if n >= second)

    minimum = MIN_LARGE_GRID_PATCHES_910C if arch22 else _MIN_LARGE_GRID_PATCHES
    margin = _DOMINANT_PATCH_MARGIN_910C if arch22 else _DOMINANT_PATCH_MARGIN_950
    if largest < minimum or largest - second <= margin:
        return ()
    return (sizes.index(largest),)


def _query_shard_layout(model, sizes, world_size):
    """Return ordered (image index, query lengths) pairs or keep all images whole."""
    targets = _query_shard_targets(model.vision, sizes, world_size)
    if (
        not targets
        or not _can_shard_vision(model, sizes, targets, world_size)
        or torch.npu.is_current_stream_capturing()
    ):
        return ()

    layout = []
    for i in targets:
        lengths = _query_lengths(sizes[i], model.config.vision_dim, world_size)
        if lengths is None:
            return ()
        layout.append((i, lengths))
    return tuple(layout)


def _query_lengths(patches: int, width: int, world_size: int):
    """Split a large image without changing the FIA path of any query shard."""
    rows = _QUERY_TILE_ELEMENTS // width
    if patches % rows:
        rows = 1

    if _uses_aligned_fia(patches):
        tile = max(rows, _FIA_ALIGNMENT)
        count, extra = divmod(patches // tile, world_size)
        return tuple((count + (i < extra)) * tile for i in range(world_size))

    # A balanced split can accidentally put some queries on aligned FIA.
    # Try an adjacent tile and let the last rank absorb the remainder.
    target = patches // world_size // rows * rows
    for size in (target, target + rows, target - rows):
        tail = patches - size * (world_size - 1)
        if tail <= _FIA_SHORT_SEQUENCE_LIMIT:
            continue
        if not _uses_aligned_fia(size) and not _uses_aligned_fia(tail):
            return (size,) * (world_size - 1) + (tail,)
    return None


@cache
def _uneven_gather(*, for_graph: bool = False):
    # On 950DT, amortize the first native AllGather over repeated grids.
    # Keep short eager runs on the existing all-to-all path.
    if not (npu_utils.is_npu_arch22() or (for_graph and npu_utils.is_npu_arch35())):
        return None

    from torch_npu import distributed

    return getattr(distributed, "all_gather_into_tensor_uneven", None)


@cache
def _head_exchange(world_size):
    # Sending QKV and returning context moves four head slices per rank.
    # At TP2 this costs as much as gathering K and V, with extra transposes.
    if world_size <= 2 or _uneven_gather() is None:
        return None

    from torch_npu import distributed

    return getattr(distributed, "all_to_all_vc", None)


class _QueryShard:
    """Distribute the rows of a single image across the vision group."""

    def __init__(self, group, tower, lengths, plan_matches, graph_plan=None):
        self.group = group
        self.tower = tower
        self.lengths = lengths
        self.plan_matches = plan_matches
        self.graph_plan = graph_plan
        start = sum(lengths[: group.rank_in_group])
        self.rows = slice(start, start + lengths[group.rank_in_group])

    def __call__(self, patches, h, w):
        tower = self.tower
        grids = ((h, w),)
        runner = tower.graph_runner
        if tower.fused_blocks is None:
            if not self.plan_matches():
                return tower(patches, h, w)
            inputs = runner.eager_inputs(tower, grids, patches.device)
            return tower._run_blocks(patches, *inputs, shard=self)

        # Overlap the fused path's patch projection with the plan exchange.
        x = tower.patch_embed(patches)
        shard = self if self.plan_matches() else None
        if shard is not None and self.graph_plan is not None:
            return self.graph_plan.run(
                self,
                x,
                grids,
                shard_warmup=h * w >= _MIN_QUERY_PATCHES_910C,
            )
        inputs = runner.eager_inputs(tower, grids, patches.device)
        return tower.fused_blocks(tower, x, *inputs, shard=shard)

    @property
    def head_exchange(self):
        # Replay amortizes the host cost of launching two all-to-alls per block.
        if (
            self.graph_plan is not None
            and self.graph_plan.action == GraphAction.CAPTURE
        ):
            return _head_exchange(len(self.lengths))
        return None

    def gather_async(self, local, *, out=None):
        # Native AllGather reads the shard directly. The all-to-all fallback
        # needs a separate copy for each destination, even for uneven splits.
        if out is None:
            out = local.new_empty(sum(self.lengths), local.shape[1])
        group = self.group.device_group
        gather = _uneven_gather(for_graph=self.graph_plan is not None)
        if gather is not None:
            work = gather(out, local, list(self.lengths), group=group, async_op=True)
        else:
            world_size = len(self.lengths)
            work = torch.distributed.all_to_all_single(
                out,
                local.repeat(world_size, 1),
                output_split_sizes=list(self.lengths),
                input_split_sizes=[local.shape[0]] * world_size,
                group=group,
                async_op=True,
            )
        return out, work

    def gather(self, local, *, out=None):
        full, work = self.gather_async(local, out=out)
        work.wait()
        return full


def _exchange_image_plan(group, tower, plan, shard_layout=None, graph_plan=None):
    from sglang.srt.multimodal.cache.digest import structured_digest

    # Send the same size even if a peer has evicted a different set of images.
    # Peers with different torch_npu capabilities must agree on the collective.
    sharded = shard_layout is not None
    native = sharded and _uneven_gather(for_graph=graph_plan is not None) is not None
    heads = native and _head_exchange(group.world_size) is not None
    # Native and fused blocks use different collective sequences.
    fused = sharded and tower.fused_blocks is not None
    payload = bytearray(structured_digest((plan, shard_layout, native, heads, fused)))
    # Keep the graph action outside the digest. Ranks can agree on a less
    # aggressive action, but must never mix different collective layouts.
    payload.append(graph_plan.action if graph_plan is not None else GraphAction.EAGER)
    # Send one copy directly to each peer to avoid multiple ring hops for
    # this small, latency-sensitive Gloo exchange.
    outgoing = torch.frombuffer(payload * group.world_size, dtype=torch.uint8).view(
        group.world_size, -1
    )
    peers = torch.empty_like(outgoing)
    work = torch.distributed.all_to_all_single(
        peers, outgoing, group=group.cpu_group, async_op=True
    )
    # A local-only rank can splice cached spans while its peers check the
    # plan. Bound outstanding Gloo work and drain it before any device
    # collective, preserving the ordering across ranks.
    pending = tower.pending_image_plans
    # A cache hit can leave this rank with no device work. It must still send
    # its plan so peers can detect the mismatch and finish locally.
    if len(plan) < 2 and not sharded:
        pending.append(work)
        if len(pending) > _MAX_PENDING_PLAN_EXCHANGES:
            pending.pop(0).wait()
        return None

    def matches():
        for previous in pending:
            previous.wait()
        pending.clear()
        work.wait()
        if torch.equal(peers, outgoing):
            return True
        if not torch.equal(peers[:, :-1], outgoing[:, :-1]):
            return False
        # Stay eager while any rank warms up. Once ready, recapture together
        # if a peer lost its graph, even on ranks that could already replay.
        if graph_plan is not None:
            graph_plan.action = GraphAction(peers[:, -1].min().item())
        return True

    # Multiple images share one verdict across shards and broadcasts.
    return cache(matches) if sharded and len(plan) > 1 else matches


def _assign_whole_images(group, sizes, targets):
    from sglang.srt.multimodal.mm_utils import get_dp_encoder_lb_assignment

    if targets:
        remaining = [i for i in range(len(sizes)) if i not in targets]
        sizes = [sizes[i] for i in remaining]
    pinned = None
    if targets and len(sizes) > 1:
        # Pin the largest companions to opposite ends of the group. On 950
        # those ranks also have only one remote KV region to project.
        # Ownership must be independent of each rank's graph cache state.
        largest = sorted(range(len(sizes)), key=sizes.__getitem__, reverse=True)
        pinned = [None] * len(sizes)
        pinned[largest[0]], pinned[largest[1]] = 0, group.world_size - 1

    order, counts, _ = get_dp_encoder_lb_assignment(
        sizes, group.world_size, pinned_ranks=pinned
    )
    if targets:
        order = [remaining[i] for i in order]
    owners = [rank for rank, count in enumerate(counts) for _ in range(count)]
    rank = group.rank_in_group
    start = sum(counts[:rank])
    local = order[start : start + counts[rank]]
    return local, order, owners


def _plan_shards(group, model, sizes):
    """Propose a layout and graph action for the same cross-rank plan check."""
    layout = _query_shard_layout(model, sizes, group.world_size)
    # Two TP passes run eagerly in input order without competing for a graph slot.
    tower = model.vision
    if len(layout) != 1 or tower.fused_blocks is None:
        return layout, None

    index, lengths = layout[0]
    patches = sizes[index]
    graph_plan = tower.graph_runner.plan_shard(
        group,
        lengths,
        model.image_start.device,
        head_only=patches < MIN_LARGE_GRID_PATCHES_910C,
    )
    # The smallest grids only benefit from splitting when replay is available.
    if graph_plan is None and patches < _MIN_QUERY_PATCHES_910C:
        return (), None
    return layout, graph_plan


def _needs_plan_exchange(span_sizes, world_size, downsample_ratio):
    # Only shared span metadata can rule out communication. Ranks may
    # have evicted different images, even when one rank has no misses.
    if len(span_sizes) != 1:
        return True
    if world_size not in _QUERY_SHARD_TP_SIZES:
        return False
    minimum = (
        _MIN_SHARD_GRAPH_PATCHES
        if npu_utils.is_npu_arch22()
        else _MIN_SINGLE_SPAN_PATCH_BUDGET_950
    )
    return span_sizes[0] * downsample_ratio**2 >= minimum


def encode_images_parallel(group, model, encode, items, span_sizes):
    """Distribute whole images or split large grids across attention TP ranks."""
    ratio = model.config.vision_downsample_ratio
    if not _needs_plan_exchange(span_sizes, group.world_size, ratio):
        return encode(items) if items else []

    # Cache hits and deduplication can leave just one large image to encode
    # even when this chunk contains several image spans.
    plan = [(item.cache_key, *get_vit_grid(item)) for item in items]
    sizes = [h * w for _, h, w in plan]
    layout, graph_plan = _plan_shards(group, model, sizes)
    plan_matches = _exchange_image_plan(
        group, model.vision, plan, layout or None, graph_plan
    )
    if plan_matches is None:
        return encode(items) if items else []

    if layout and len(items) == 1:
        shard = _QueryShard(group, model.vision, layout[0][1], plan_matches, graph_plan)
        return encode(items, vision_forward=shard)

    outputs = {}
    shard_stream = None
    if layout:

        def encode_shards():
            for i, lengths in layout:
                shard = _QueryShard(
                    group, model.vision, lengths, plan_matches, graph_plan
                )
                outputs[i] = encode([items[i]], vision_forward=shard)[0]

        if len(layout) == len(items):
            encode_shards()
            return [outputs[i] for i in range(len(items))]

        # Keep local images on the caller stream. The two fences also protect
        # replay buffers shared with single-image requests.
        device = model.image_start.device
        current = torch.npu.current_stream(device)
        shard_stream = _image_stream(device)
        shard_stream.wait_stream(current)
        with torch.npu.stream(shard_stream):
            encode_shards()
        for output in outputs.values():
            output.record_stream(current)

    # Sharded outputs already occupy their request indices.
    local, order, owners = _assign_whole_images(group, sizes, outputs.keys())

    # The assigned images are local misses regardless of peer cache state.
    # If plans differ, finish the remaining misses locally without broadcasting.
    def encode_indices(indices):
        if indices:
            encoded = encode([items[i] for i in indices])
            outputs.update(zip(indices, encoded, strict=True))

    encode_indices(local)
    if shard_stream is not None:
        # Finish all shard collectives before broadcasting local images.
        current.wait_stream(shard_stream)
    if not plan_matches():
        encode_indices([i for i in range(len(items)) if i not in outputs])
        return [outputs[i] for i in range(len(items))]

    # Each image gets its own storage for the LRU. Broadcasting the exact
    # span avoids padding to the largest image on ranks without work.
    for i, owner in zip(order, owners, strict=True):
        if owner != group.rank_in_group:
            # Broadcast the full aligned grid, even for a partial prefill chunk.
            _, h, w = plan[i]
            rows = num_image_tokens(ceil_div(h, ratio), ceil_div(w, ratio))
            outputs[i] = model.image_start.new_empty(rows, model.image_start.numel())
        group.broadcast(outputs[i], src=owner)
    return [outputs[i] for i in range(len(items))]


def use_native_row_sharding(patches: int, world_size: int) -> bool:
    return patches >= _NATIVE_ROW_PATCHES_910C[world_size]


def _can_shard_vision(model, sizes, targets, world_size) -> bool:
    if model.image_start.dtype != torch.bfloat16 or torch.is_grad_enabled():
        return False
    arch22 = npu_utils.is_npu_arch22()
    if model.vision.fused_blocks is None:
        largest = max(sizes)
        if not model.vision.can_shard_image(min(sizes[i] for i in targets)):
            return False
        # Query-only splits keep full projections and need no GMM checks.
        if not use_native_row_sharding(largest, world_size):
            return True
    if not arch22:
        return True

    # Decide before exchanging query lengths. A rank with a custom projection
    # proposes no split, so peers cannot enter different HCCL collectives.
    from sglang.srt.hardware_backend.npu.dsv4.vision_tower import (
        supports_local_projections,
    )

    return supports_local_projections(model.vision.blocks)


def _uses_aligned_fia(patches: int) -> bool:
    # On 950 with CANN 9.3, packing a long, 32-aligned sequence with
    # an unaligned or short one changes its BF16 attention output. Keep
    # the same grouping as standalone FIA without padding image tokens.
    return patches > _FIA_SHORT_SEQUENCE_LIMIT and patches % _FIA_ALIGNMENT == 0


def image_group_slices(grids: list[tuple[int, int]], patch_limit: int):
    """Group consecutive images with compatible FIA layouts within the budget."""
    # A zero budget keeps each image in its own group.
    start = rows = 0
    aligned = None
    for i, (h, w) in enumerate(grids):
        size = h * w
        current = _uses_aligned_fia(size)
        if i > start and (rows + size > patch_limit or current != aligned):
            yield slice(start, i)
            start, rows = i, 0
        rows += size
        aligned = current
    if start < len(grids):
        yield slice(start, len(grids))


@cache
def _image_stream(device):
    return torch.npu.Stream(device=device)


def _is_host_rgb(item):
    # Device features and IPC proxies may depend on the caller stream.
    return (
        GPU_PLAN_KEY in item.model_specific_data
        and isinstance(item.feature, torch.Tensor)
        and item.feature.is_cpu
    )


def prepare_image_groups(model, items, prepare):
    """Pack compatible images and overlap later host RGB uploads on Ascend 950."""
    # TP shards also arrive as single images. Keep them on the caller stream.
    if len(items) < 2 or not model.vision.uses_ascend_attention:
        for item in items:
            yield [get_vit_grid(item)], [prepare(item)]
        return

    arch35 = npu_utils.is_npu_arch35()
    pack = (
        (arch35 or npu_utils.is_npu_arch22())
        and model.image_start.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
        and model.vision.can_pack_images()
    )
    grids = [get_vit_grid(item) for item in items]
    # Agree on all misses before applying the per-rank budget locally.
    patch_limit = 0
    if pack:
        from sglang.srt.managers.mm_schedule import _image_vit_max_patches_per_rank

        configured = _image_vit_max_patches_per_rank()
        patch_limit = min(configured or _MAX_PACKED_PATCHES, _MAX_PACKED_PATCHES)
    for span in image_group_slices(grids, patch_limit):
        batch = items[span]
        if not arch35 or span.start == 0 or not all(map(_is_host_rgb, batch)):
            yield grids[span], [prepare(item) for item in batch]
            continue

        device = model.image_start.device
        current = torch.npu.current_stream(device)
        upload = _image_stream(device)
        with torch.npu.stream(upload):
            patches = [prepare(item) for item in batch]
        current.wait_stream(upload)
        for tensor in patches:
            tensor.record_stream(current)
        # Fence the next upload before enqueuing this group's ViT work.
        # This keeps at most one group in flight ahead of the caller.
        upload.wait_stream(current)
        yield grids[span], patches


def warmup_vision_padding(tower):
    """Prepare padding, residual normalization and rotary kernels before serving."""
    if tower.fused_blocks is None:
        return

    import torch.nn.functional as F

    # The startup image can tile exactly. With fused blocks, the first partial
    # window would then pay for loading constant padding on the request stream.
    weight = tower.patch_embed.proj.weight
    grid = weight.new_zeros((1, 1, weight.shape[0]))
    F.pad(grid, (0, 0, 0, 1, 0, 1))
    if tower.graph_runner.capacity:
        _warmup_head_exchange(tower, weight)

    if npu_utils.is_npu_arch35():
        try:
            from sgl_kernel_npu.operators.multimodal.add_rmsnorm import (
                warmup_add_rmsnorm,
            )
        except ImportError:
            # Older wheels use the native FP32 mean on Ascend 950.
            return

        norm = tower.blocks[0].norm2
        warmup_add_rmsnorm(norm.weight, norm.variance_epsilon)


def _warmup_head_exchange(tower, weight):
    from sglang.srt.runtime_context import get_mm, get_parallel

    size = get_parallel().attn_tp_size
    if (
        not get_mm().mm_enable_dp_encoder
        or size not in _QUERY_SHARD_TP_SIZES
        or _head_exchange(size) is None
    ):
        return

    attn = tower.blocks[0].attn
    heads = attn.num_attention_heads_per_partition
    if heads % size:
        return

    from sglang.srt.hardware_backend.npu.dsv4.vision_blocks import (
        split_qkv_rope,
        transpose_vision_groups,
    )

    # Eager warmup uses all heads. Compile the graph's smaller head layout
    # with one row since the rotary kernel specializes on heads, not tokens.
    dim = attn.q_size // heads
    qkv = weight.new_zeros((1, 3 * (attn.q_size // size)), dtype=torch.bfloat16)
    table = weight.new_zeros((1, tower.rope_dim), dtype=torch.float32)
    outputs = tuple(qkv.new_empty(1, heads // size, dim) for _ in range(3))
    split_qkv_rope(qkv, table, table, out=outputs)

    if transpose_vision_groups is not None:
        # The shorter axis selects the group count. One more row than peers
        # compiles both directions without specializing on an image grid.
        rows = size + 1
        width = attn.q_size // size
        interleaved = qkv.new_zeros(rows, size, width)
        packed = qkv.new_empty(size, rows, width)
        transpose_vision_groups(interleaved, out=packed)
        transpose_vision_groups(packed, out=interleaved)


def _supports_fused_blocks(attn) -> bool:
    # The kernels tile whole power-of-two rows in UB. On-policy attention
    # casts its rotary tables to the activation dtype and needs the native path.
    width = attn.q_size
    heads = attn.num_attention_heads_per_partition
    return (
        not attn._rl_on_policy_target
        and width == attn.kv_size
        and 0 < _MIN_ROTARY_HEAD_DIM * heads <= width <= _MAX_FUSED_WIDTH
        and width & (width - 1) == 0
        and heads & (heads - 1) == 0
    )


def _load_fused_blocks():
    try:
        from sgl_kernel_npu.operators.utils.registry import (
            ImplementationNotFoundError,
            UnsupportedGenerationError,
        )
    except ModuleNotFoundError as exc:
        # Wheels predating the registry still support native ViT.
        if exc.name not in (
            "sgl_kernel_npu",
            "sgl_kernel_npu.operators",
            "sgl_kernel_npu.operators.utils",
            "sgl_kernel_npu.operators.utils.registry",
        ):
            raise
        return None

    try:
        from sglang.srt.hardware_backend.npu.dsv4.vision_blocks import (
            forward_vision_blocks,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "sgl_kernel_npu.operators.multimodal":
            raise
        return None
    except (ImplementationNotFoundError, UnsupportedGenerationError):
        # Older wheels may lack an operator or only support Ascend 950.
        return None
    return forward_vision_blocks


def vision_execution(attn):
    """Reuse grid inputs even when graph capture and block fusion are off."""
    arch35 = npu_utils.is_npu_arch35()
    graph_runner = DSV41VisionGraphCache(
        envs.SGLANG_NPU_VIT_GRAPH_CAPACITY.get(),
        max_patches=MAX_GRAPH_PATCHES_950 if arch35 else MAX_GRAPH_PATCHES_910C,
    )
    fused_blocks = None
    if (
        envs.SGLANG_NPU_VIT_FUSION.get()
        and (arch35 or npu_utils.is_npu_arch22())
        and _supports_fused_blocks(attn)
    ):
        fused_blocks = _load_fused_blocks()
        if fused_blocks is None:
            import logging

            logging.getLogger(__name__).warning(
                "SGLANG_NPU_VIT_FUSION needs sgl-kernel-npu with vision operators. "
                "Using native vision blocks."
            )
    return graph_runner, fused_blocks
