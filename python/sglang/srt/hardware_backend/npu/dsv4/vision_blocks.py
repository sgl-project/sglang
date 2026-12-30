# SPDX-License-Identifier: Apache-2.0
"""Run packed and query-sharded DeepSeek V4.1 vision blocks on Ascend."""

from inspect import signature
from itertools import pairwise

import sgl_kernel_npu.operators.multimodal  # noqa: F401 - register vision ops
import torch
import torch.nn.functional as F
from sgl_kernel_npu.operators.utils.registry import (
    ImplementationNotFoundError,
    UnsupportedGenerationError,
    get_impl_by_name,
)

from sglang.srt.hardware_backend.npu.dsv4.vision import MIN_LARGE_GRID_PATCHES_910C
from sglang.srt.hardware_backend.npu.dsv4.vision_tower import (
    _attend,
    _attention_output,
    _grouped_linear,
    _is_replicated_linear,
    _project_images,
    _RowAttention,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

# vision_execution checks the layout and device once for the whole tower.
# Bind the registered implementations outside the per-layer hot path.
split_qkv_rope = get_impl_by_name("multimodal.split_qkv_rope", "auto")
packed_silu_mul = get_impl_by_name("multimodal.packed_silu_mul", "auto")
add_residual_square = get_impl_by_name("multimodal.add_residual_square", "auto")
rmsnorm_from_mean_square = get_impl_by_name(
    "multimodal.rmsnorm_from_mean_square", "auto"
)


def _optional_impl(name):
    # Older wheels may lack one or both optional operators.
    try:
        return get_impl_by_name(f"multimodal.{name}", "auto")
    except (ImplementationNotFoundError, UnsupportedGenerationError):
        return None


try:
    from sgl_kernel_npu.operators.multimodal.add_rmsnorm import prepare_add_rmsnorm
except ImportError:
    prepare_add_rmsnorm = None

# Only arch22 can normalize arbitrary shards without the original image grid.
add_rmsnorm = _optional_impl("add_rmsnorm") if is_npu_arch22() else None
transpose_vision_groups = _optional_impl("transpose_vision_groups")


# Resolve optional wheel capabilities once, before capture.
_SILU_ACCEPTS_OUT = "out" in signature(packed_silu_mul).parameters
_ROPE_HEAD_FIRST = (
    is_npu_arch22() and "head_first" in signature(split_qkv_rope).parameters
)
# On A3 the FIA saving covers the context transpose on a 64 x 64 grid.
_MIN_HEAD_FIRST_PATCHES = 64 * 64

# On 910C with CANN 9.3, grouped and full-grid BF16 output projections
# agreed for every row count in this interval. Rounding differs on both
# sides, so keep the original projection outside the tested range.
_MIN_LOCAL_OUTPUT_ROWS = 8 * 1024
_MAX_LOCAL_OUTPUT_ROWS = 10 * 1024

# The 910C BF16 matmul tiling changes at different grid sizes for QKV
# and MLP down. Keep full projections below the first square grids where
# local grouped matmul matched every row in the CANN 9.3 sweep.
_MIN_LOCAL_QKV_ROWS = 49 * 49
_MIN_LOCAL_DOWN_ROWS = 51 * 51


def _transpose_groups(x, *, out):
    if transpose_vision_groups is None:
        return out.copy_(x.transpose(0, 1))
    return transpose_vision_groups(x, out=out)


def _select_residual_norm(x, images):
    if add_rmsnorm is not None or prepare_add_rmsnorm is None:
        return add_rmsnorm
    if len(images) == 1:
        return prepare_add_rmsnorm(x)

    # The packed row count can select a different FP32 reduction. Only
    # combine images when the kernel selected for each original grid agrees.
    kernel = prepare_add_rmsnorm(x[images[0]])
    for image in images[1:]:
        if kernel is None or prepare_add_rmsnorm(x[image]) is not kernel:
            return None
    return kernel


class ResidualNorm:
    """Reuse the residual and normalized rows within a single ViT forward.

    On Ascend 950 the original grid determines the FP32 reduction order.
    On 910C, the row-sharded path passes only the local rows.
    """

    def __init__(self, x, rows, images, *, normalized=None):
        local = x[rows]
        self.residual = torch.empty_like(local)
        self.normalized = torch.empty_like(local) if normalized is None else normalized
        self.outputs = (self.residual, self.normalized)
        self.fused = _select_residual_norm(x, images)
        if self.fused is not None:
            return

        squares = torch.empty_like(x, dtype=torch.float32)
        if len(local) != len(x):
            # Only the local slice will be written before the full-grid mean.
            squares.zero_()
        self.add_outputs = (self.residual, squares[rows])
        means = x.new_empty((len(x), 1), dtype=torch.float32)
        self.stats = means[rows]
        self.reductions = [(squares[image], means[image]) for image in images]

    def __call__(self, x, branch, norm):
        # After the first addition, x is the residual output buffer itself.
        if self.fused is not None:
            return self.fused(
                x, branch, norm.weight, norm.variance_epsilon, out=self.outputs
            )
        add_residual_square(x, branch, out=self.add_outputs)
        for squares, means in self.reductions:
            torch.mean(squares, dim=-1, keepdim=True, out=means)
        rmsnorm_from_mean_square(
            self.residual,
            self.stats,
            norm.weight,
            norm.variance_epsilon,
            out=self.normalized,
        )
        return self.outputs


def _packed_linear(layer, x, sizes):
    """Keep per-image BF16 matmul shapes and write directly into packed rows."""
    weight = layer.weight.t()
    output = x.new_empty(len(x), weight.shape[1])
    for src, dst in zip(x.split(sizes), output.split(sizes)):
        if layer.bias is None:
            torch.mm(src, weight, out=dst)
        else:
            torch.addmm(layer.bias, src, weight, out=dst)
    return output


def _project(layer, x, sizes=None):
    if not _is_replicated_linear(layer):
        return layer(x)[0]
    if sizes is not None:
        return _packed_linear(layer, x, sizes)
    return F.linear(x, layer.weight, layer.bias)


class VisionQKV:
    """Reuse rotary views and Q/K/V buffers for one forward on the current stream.

    FIA consumes the outputs before the next block overwrites them. A query
    shard owns only its local Q rows, but K and V always cover the full image.
    """

    def __init__(
        self, attn, x, cos, sin, shard, *, head_groups=1, projection_sizes=None
    ):
        self.projection_sizes = projection_sizes
        self.shard = shard
        self.cos = cos.view(-1, cos.shape[-1])
        self.sin = sin.view(-1, sin.shape[-1])
        heads = attn.num_attention_heads_per_partition
        shape = (heads // head_groups, attn.q_size // heads)
        tokens = len(x)
        queries = tokens if shard is None else shard.rows.stop - shard.rows.start
        q = x.new_empty(queries, *shape)
        k = x.new_empty(tokens, *shape)
        v = torch.empty_like(k)
        self.outputs = (q, k, v)
        self.head_ends = None
        if shard is None:
            return

        # The first block consumes the full normalized grid. Later blocks
        # gather into it while projecting their local rows from a separate buffer.
        self.grid = x
        rows = shard.rows
        self.local = (self.cos[rows], self.sin[rows], (q, k[rows], v[rows]))
        self.remote = [
            (region, self.cos[region], self.sin[region], (k[region], v[region]))
            for region in (slice(0, rows.start), slice(rows.stop, tokens))
            if region.start < region.stop
        ]

    def use_head_first(self):
        # Each head becomes one TND sequence. Reuse Q for the inverse
        # transpose once FIA has consumed all three buffers.
        tokens, heads, dim = self.outputs[0].shape
        self.head_ends = list(range(tokens, tokens * heads + 1, tokens))
        self.head_buffers = tuple(t.view(heads, tokens, dim) for t in self.outputs)
        self.head_inputs = tuple(t.view(-1, 1, dim) for t in self.outputs)

    def _split(self, qkv):
        if self.head_ends is None:
            return split_qkv_rope(qkv, self.cos, self.sin, out=self.outputs)
        split_qkv_rope(qkv, self.cos, self.sin, out=self.head_buffers, head_first=True)
        return self.head_inputs

    def context(self, attn, q, k, v, query_ends, ends):
        if self.head_ends is None:
            return _attend(attn, q, k, v, query_ends, ends)
        context = _attend(attn, q, k, v, self.head_ends, self.head_ends)
        _transpose_groups(context.view_as(self.head_buffers[0]), out=self.outputs[0])
        return self.outputs[0].flatten(1)

    def __call__(self, attn, x):
        projection = attn.qkv_proj
        if self.shard is None:
            qkv = _project(projection, x, self.projection_sizes)
            return self._split(qkv)

        # The first block sees all patches. Later blocks keep only local rows.
        local_only = len(x) != len(self.cos)
        if _is_replicated_linear(projection):
            return self._project_shard(projection, x, attn.q_size, local_only)

        # A custom projection must see the full input through its own forward.
        full = self.shard.gather(x, out=self.grid) if local_only else x
        qkv, _ = projection(full)
        _, k, v = self.outputs
        q = torch.empty_like(k)
        split_qkv_rope(qkv, self.cos, self.sin, out=(q, k, v))
        return q[self.shard.rows], k, v

    def _project_shard(self, projection, x, width, local_only):
        if local_only:
            full, work = self.shard.gather_async(x, out=self.grid)
            local = x
        else:
            full, work = x, None
            local = x[self.shard.rows]

        # Project local QKV while remote rows are in flight. Write remote KV
        # directly into sequence order without reprojecting the local rows.
        weight, bias = projection.weight, projection.bias
        qkv = F.linear(local, weight, bias)
        cos, sin, out = self.local
        split_qkv_rope(qkv, cos, sin, out=out)
        if work is not None:
            work.wait()
        kv_weight = weight[width:]
        kv_bias = bias[width:] if bias is not None else None
        for region, cos, sin, out in self.remote:
            kv = F.linear(full[region], kv_weight, kv_bias)
            split_qkv_rope(kv, cos, sin, out=out)
        return self.outputs


class _GatheredVisionQKV(VisionQKV):
    """Gather normalized rows once for the full-grid QKV projection on 910C."""

    def __init__(self, attn, grid, cos, sin, shard):
        super().__init__(attn, grid, cos, sin, None)
        self.shard = shard
        self.grid = grid
        self.out = _attention_output(
            grid[shard.rows], attn.num_attention_heads_per_partition
        )

    def __call__(self, attn, x):
        # The first layer already has all normalized patches. Later layers
        # restore the original row count to keep BF16 accumulation identical.
        if len(x) != len(self.grid):
            x = self.shard.gather(x, out=self.grid)
        qkv = _project(attn.qkv_proj, x)
        q, k, v = split_qkv_rope(qkv, self.cos, self.sin, out=self.outputs)
        return q[self.shard.rows], k, v

    def attend(self, attn, q, k, v, query_ends, ends):
        _attend(attn, q, k, v, query_ends, ends, out=self.out)


class _LocalVisionQKV(VisionQKV):
    """Rotate local rows before exchanging K and V in image order."""

    def __init__(self, attn, grid, cos, sin, shard):
        rows = shard.rows
        super().__init__(attn, grid[rows], cos[rows], sin[rows], None)
        self.shard = shard
        self.attend = _RowAttention(shard, grid, attn.num_attention_heads_per_partition)

    def __call__(self, attn, x):
        qkv = _grouped_linear(attn.qkv_proj, x)
        return split_qkv_rope(qkv, self.cos, self.sin, out=self.outputs)


class _HeadParallelQKV(VisionQKV):
    """Exchange local rows for full sequences of disjoint attention heads."""

    def __init__(self, attn, grid, cos, sin, shard, *, full_projection=False):
        self.size = len(shard.lengths)
        super().__init__(attn, grid, cos, sin, None, head_groups=self.size)
        self.qkv_grid = grid if full_projection else None
        self.shard = shard
        self.exchange = shard.head_exchange
        self.width = attn.q_size // self.size
        # Keep the same buffers and views for all blocks in this forward.
        local = grid[shard.rows]
        self.qkv_send = grid.new_empty(self.size, len(local), 3, self.width)
        self.qkv_send_rows = self.qkv_send.flatten(1, 2)
        self.qkv_recv = grid.new_empty(len(grid), 3 * self.width)
        self.context_recv = grid.new_empty(self.size, len(local), self.width)
        # QKV consumes the local input before attention writes back to the same rows.
        self.local_context = local.view(len(local), self.size, self.width)

        # HCCL counts elements by [source][destination]. Each sender owns
        # a different row count. Reverse the exchange for the context.
        self.qkv_counts = [[n * 3 * self.width] * self.size for n in shard.lengths]
        self.context_counts = [[n * self.width for n in shard.lengths]] * self.size

    def __call__(self, attn, x):
        qkv = (
            _grouped_linear(attn.qkv_proj, x)
            if self.qkv_grid is None
            else _project(attn.qkv_proj, self.qkv_grid)[self.shard.rows]
        )
        # [row, QKV, peer, channel] -> [peer, row, QKV, channel]
        # Treat each projection as one row so the same transpose restores context.
        _transpose_groups(qkv.view(-1, self.size, self.width), out=self.qkv_send_rows)
        self.exchange(
            self.qkv_recv,
            self.qkv_send,
            self.qkv_counts,
            group=self.shard.group.device_group,
        )
        return self._split(self.qkv_recv)

    def attend(self, attn, q, k, v, query_ends, ends):
        context = self.context(attn, q, k, v, query_ends, ends)
        # Reverse the exchange and restore all heads for each local row.
        self.exchange(
            self.context_recv,
            context,
            self.context_counts,
            group=self.shard.group.device_group,
        )
        _transpose_groups(self.context_recv, out=self.local_context)


def _attention(attn, x, project, query_ends, ends, context_grid, projection_sizes=None):
    q, k, v = project(attn, x)
    if context_grid is None:
        context = project.context(attn, q, k, v, query_ends, ends)
        return _project(attn.proj, context, projection_sizes)

    rows = project.shard.rows
    # Both layouts restore context to the rows just consumed by QKV.
    project.attend(attn, q, k, v, query_ends, ends)
    if _MIN_LOCAL_OUTPUT_ROWS <= len(context_grid) <= _MAX_LOCAL_OUTPUT_ROWS:
        return _grouped_linear(attn.proj, context_grid[rows])
    return _project(attn.proj, context_grid)[rows]


def _mlp(x, mlp):
    return mlp.w2(packed_silu_mul(mlp.w1(x)))


def _packed_mlp(mlp, x, sizes):
    # Keep module calls for custom projections. Packing already excludes hooks.
    if type(mlp.w1) is not torch.nn.Linear or type(mlp.w2) is not torch.nn.Linear:
        return _project_images(_mlp, x, sizes, mlp)
    # SiLU is pointwise, so only the two matrix products need the image splits.
    gate_up = _packed_linear(mlp.w1, x, sizes)
    return _packed_linear(mlp.w2, packed_silu_mul(gate_up), sizes)


def _sharded_mlp(mlp, x, down_grid, rows):
    gate_up = _grouped_linear(mlp.w1, x)
    if down_grid is None:
        return _grouped_linear(mlp.w2, packed_silu_mul(gate_up))

    # Preserve the full down-projection shape and each local row's offset.
    if _SILU_ACCEPTS_OUT:
        packed_silu_mul(gate_up, out=down_grid[rows])
    else:
        down_grid[rows].copy_(packed_silu_mul(gate_up))
    return mlp.w2(down_grid)[rows]


def forward_vision_blocks(
    tower, x, cos, sin, metadata, *, shard=None, projection_sizes=None
):
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

    blocks = tower.blocks
    local_kv = shard is not None and is_npu_arch22()
    ends = metadata.actual_seq_lengths_cpu
    # On 910C a single launch preserves each row's mean. FIA still uses
    # the per-image ends so no attention crosses an image boundary.
    images = (
        [slice(None)]
        if projection_sizes is not None
        else [slice(start, end) for start, end in pairwise([0, *ends])]
    )
    norm = blocks[0].norm1
    normed = norm(x) if len(images) == 1 else torch.cat([norm(x[i]) for i in images])
    rows = slice(None) if shard is None else shard.rows
    residual = x if shard is None else x[rows]
    attn = blocks[0].attn
    query_ends = ends if shard is None else [rows.stop - rows.start]
    context_grid = down_grid = None
    if local_kv:
        # Norm and attention use this full grid at disjoint times. After
        # QKV reads the local rows, context can overwrite them. The next
        # norm then writes its result in place for the following projection.
        context_grid = normed
        if len(x) < _MIN_LOCAL_DOWN_ROWS:
            down_grid = x.new_zeros((len(x), blocks[0].mlp.w2.in_features))

        if (
            shard.head_exchange is not None
            and attn.num_attention_heads_per_partition % len(shard.lengths) == 0
        ):
            project = _HeadParallelQKV(
                attn,
                context_grid,
                cos,
                sin,
                shard,
                full_projection=len(x) < _MIN_LOCAL_QKV_ROWS,
            )
            query_ends = ends
        elif len(x) < MIN_LARGE_GRID_PATCHES_910C:
            project = _GatheredVisionQKV(attn, context_grid, cos, sin, shard)
        else:
            project = _LocalVisionQKV(attn, context_grid, cos, sin, shard)

        # AllGather needs a separate source. The other paths can normalize
        # directly into their local slice of the context buffer.
        if isinstance(project, _GatheredVisionQKV):
            normalized = None
        else:
            normed = normalized = normed[rows]
        add_rms_norm = ResidualNorm(
            residual, slice(None), [slice(None)], normalized=normalized
        )
    else:
        project = VisionQKV(
            attn, normed, cos, sin, shard, projection_sizes=projection_sizes
        )
        add_rms_norm = ResidualNorm(x, rows, images)

    # A row shard has only part of each query sequence. Packed images
    # also need their original boundaries to prevent cross-image attention.
    if (
        _ROPE_HEAD_FIRST
        and len(ends) == 1
        and len(x) >= _MIN_HEAD_FIRST_PATCHES
        and (shard is None or isinstance(project, _HeadParallelQKV))
    ):
        project.use_head_first()

    for i, block in enumerate(blocks):
        branch = _attention(
            block.attn,
            normed,
            project,
            query_ends,
            ends,
            context_grid,
            projection_sizes,
        )
        residual, normed = add_rms_norm(residual, branch, block.norm2)
        if local_kv:
            branch = _sharded_mlp(block.mlp, normed, down_grid, rows)
        elif projection_sizes is not None:
            branch = _packed_mlp(block.mlp, normed, projection_sizes)
        else:
            branch = _mlp(normed, block.mlp)
        next_norm = blocks[i + 1].norm1 if i + 1 < len(blocks) else tower.norm
        residual, normed = add_rms_norm(residual, branch, next_norm)
    return shard.gather(normed) if shard is not None else normed
