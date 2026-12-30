# SPDX-License-Identifier: Apache-2.0
"""Ascend execution for the V4.1 vision tower. Keep the checkpoint module layout."""

from itertools import accumulate, pairwise

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.npu import utils as npu_utils
from sglang.srt.hardware_backend.npu.dsv4.vision import (
    use_native_row_sharding,
    vision_execution,
)
from sglang.srt.layers.attention import vision as vision_attention
from sglang.srt.layers.linear import QKVParallelLinear, RowParallelLinear
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.deepseek_v41_vit import (
    Aligner,
    ViT,
    get_vision_cos_sin,
)

# A single Q/K rotation saves launches until FP32 scratch copies dominate.
_MAX_STACKED_ROPE_PATCHES = 3072


def _has_forward_hooks(module):
    return bool(module._forward_hooks or module._forward_pre_hooks)


def _is_replicated_linear(layer):
    """Only bypass TP dispatch for ordinary, unhooked local projections."""
    return (
        type(layer) in (QKVParallelLinear, RowParallelLinear)
        and layer.parallel_group == "replicated"
        and type(layer.quant_method) is UnquantizedLinearMethod
        and not layer.skip_bias_add
        and not _has_forward_hooks(layer)
    )


# On 910C TP4, packing breaks even at 5.5 MiB per rank and loses by
# 6.875 MiB. Bound the average K/V payload using the full image size so
# uneven shards always choose the same number of collectives.
_MAX_PACKED_KV_BYTES_PER_RANK = 6 * 1024 * 1024


def _attention_output(local, heads):
    # FIA requires a second output even with softmax LSE disabled.
    return local.view(len(local), heads, -1), local.new_empty(0, dtype=torch.float32)


class _RowAttention:
    """Gather K/V and write local attention rows into the projection grid.

    One image uses the same row split in every block. The next block can
    reuse the buffers after FIA and the output projection consume them.
    """

    def __init__(self, shard, grid, heads):
        self.shard = shard
        local = grid[shard.rows]
        self.out = _attention_output(local, heads)
        self.kv = grid.new_empty(2, *grid.shape)
        self.keys, self.values = self.kv.view(2, len(grid), heads, -1).unbind(0)

        # With one peer, packing costs more than the extra collective.
        world = len(shard.lengths)
        self.pack_kv = (
            world > 2 and self.kv.nbytes <= world * _MAX_PACKED_KV_BYTES_PER_RANK
        )
        if not self.pack_kv:
            self.full_k, self.full_v = self.kv.unbind(0)
            return

        # HCCL gathers token-major pairs. FIA needs two contiguous TND inputs.
        self.pairs = grid.new_empty(len(local), 2, heads, grid.shape[1] // heads)
        self.send = self.pairs.flatten(1)
        self.recv = grid.new_empty(len(grid), 2 * grid.shape[1])
        self.received = self.recv.view(len(grid), 2, -1).transpose(0, 1)

    def __call__(self, attn, q, k, v, query_ends, ends):
        if not self.pack_kv:
            self.shard.gather(k.flatten(1), out=self.full_k)
            self.shard.gather(v.flatten(1), out=self.full_v)
        else:
            torch.stack((k, v), dim=1, out=self.pairs)
            self.shard.gather(self.send, out=self.recv)
            self.kv.copy_(self.received)
        _attend(attn, q, self.keys, self.values, query_ends, ends, out=self.out)


def _attend(attn, q, k, v, query_ends, ends, *, out=None):
    scale = attn.softmax_scale
    options = {
        "actual_seq_lengths": query_ends,
        "actual_seq_lengths_kv": ends,
        "scale": scale if scale is not None else q.shape[-1] ** -0.5,
        "num_heads": q.shape[1],
        "num_key_value_heads": k.shape[1],
        "sparse_mode": 0,
        "input_layout": "TND",
    }
    if out is not None:
        from sgl_kernel_npu.operators.attention import fused_infer_attention_score_out

        fused_infer_attention_score_out(q, k, v, out=out, **options)
        return

    context, _ = vision_attention.fused_infer_attention_score(q, k, v, **options)
    return context.flatten(1)


def _rotary_tables(cos, sin):
    # RotaryMul pairs the two halves of each head. Broadcast over Q/K and heads.
    return cos.repeat(1, 1, 2).unsqueeze(0), sin.repeat(1, 1, 2).unsqueeze(0)


def _split_rotary(qkv, heads, cos, sin):
    """Split a replicated projection into contiguous TND tensors for FIA."""
    tokens = qkv.shape[0]
    qkv = qkv.view(tokens, 3, heads, -1)
    rotate = torch.ops.npu.npu_rotary_mul
    if tokens <= _MAX_STACKED_ROPE_PATCHES:
        # One transpose replaces three slice copies and the Q/K stack.
        packed = qkv.transpose(0, 1).contiguous()
        q, k = rotate(packed[:2].float(), cos, sin).to(qkv.dtype).unbind(0)
        return q, k, packed[2]

    # Bound FP32 scratch space on large images.
    def apply(x):
        return rotate(x.float().unsqueeze(0), cos, sin).squeeze(0).to(x.dtype)

    q, k, v = (x.contiguous() for x in qkv.unbind(1))
    return apply(q), apply(k), v


def _has_local_attention_projections(attn):
    return _is_replicated_linear(attn.qkv_proj) and _is_replicated_linear(attn.proj)


def _can_inline_block(block):
    """Keep the original module calls and input ranks for hooks and custom projections."""
    attn = block.attn
    return (
        not _has_forward_hooks(block)
        and not _has_forward_hooks(attn)
        and _has_local_attention_projections(attn)
    )


def _vision_norm(layer, x, sizes):
    if sizes is None:
        return layer(x)
    # A single reduction over the packed grid can change FP32 rounding on
    # Ascend 950. Only the means need the original per-image launch shapes.
    fp = x.float()
    squares = fp.square().split(sizes)
    means = torch.cat([part.mean(-1, keepdim=True) for part in squares])
    scaled = fp * torch.rsqrt(means + layer.variance_epsilon)
    return (scaled * layer.weight).to(x.dtype)


def _project_images(projection, x, sizes, *args):
    """Keep the original row count for shape-sensitive BF16 projections."""
    if sizes is None:
        return projection(x, *args)
    return torch.cat([projection(part, *args) for part in x.split(sizes)])


# The rounding comparison with a full-grid BF16 linear covers these
# (hidden, intermediate) widths. Other towers distribute whole images.
_GROUPED_VISION_WIDTHS = (1024, 2816)


def supports_local_projections(blocks):
    """Only bypass unmodified dense layers validated for row sharding."""
    for block in blocks:
        if not _has_local_attention_projections(block.attn):
            return False
        mlp = block.mlp
        for layer in (mlp.w1, mlp.w2):
            if type(layer) is not torch.nn.Linear or _has_forward_hooks(layer):
                return False
        if (mlp.w1.in_features, mlp.w2.in_features) != _GROUPED_VISION_WIDTHS:
            return False
    return True


def _grouped_linear(layer, x):
    # A single GMM group retains the full-grid accumulation order for QKV
    # and the two MLP matrices even when a rank owns very few rows.
    # split_item=0 supplies a list of independent inputs and outputs.
    # group_type=-1 keeps the contraction dimension intact.
    bias = None if layer.bias is None else [layer.bias.float()]
    return torch.ops.npu.npu_grouped_matmul(
        [x], [layer.weight.t()], bias=bias, split_item=0, group_type=-1
    )[0]


def _native_attention(attn, x, cos, sin, ends, projection_sizes, shard=None):
    qkv = _project_images(
        F.linear, x, projection_sizes, attn.qkv_proj.weight, attn.qkv_proj.bias
    )
    q, k, v = _split_rotary(qkv, attn.num_attention_heads_per_partition, cos, sin)
    if shard is None:
        context = _attend(attn, q, k, v, ends, ends)
    else:
        # Each rank already has the complete K/V. Gather only the rows of
        # attention output so the BF16 projection keeps its original shape.
        local_q = q[shard.rows]
        context = shard.gather(_attend(attn, local_q, k, v, [len(local_q)], ends))
    return _project_images(
        F.linear, context, projection_sizes, attn.proj.weight, attn.proj.bias
    )


class AscendViT(ViT):
    """Encode independent grids with per-image rotary coordinates and attention."""

    def __init__(self, args):
        super().__init__(args)
        self.pending_image_plans: list[torch.distributed.Work] = []
        self.graph_runner = None
        self.fused_blocks = None
        self.uses_ascend_attention = (
            bool(self.blocks) and self.blocks[0].attn.qkv_backend_name == "ascend_attn"
        )
        self._use_rotary_mul = False
        if self.uses_ascend_attention:
            attn = self.blocks[0].attn
            self.graph_runner, self.fused_blocks = vision_execution(attn)
            # Fused QKV consumes compact tables. On-policy attention casts
            # tables to the activation dtype and must keep its own arithmetic.
            self._use_rotary_mul = (
                self.fused_blocks is None and not attn._rl_on_policy_target
            )

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        if patches.shape[0] != n_h * n_w:
            raise ValueError("Image patch count does not match its ViT grid")
        return self._encode(patches, ((n_h, n_w),))

    def can_pack_images(self):
        fused = self.fused_blocks is not None
        if fused and npu_utils.is_npu_arch35():
            return True
        return (
            (self._use_rotary_mul or fused)
            and not self.graph_runner.capacity
            and self._can_inline_blocks()
        )

    def can_shard_image(self, patches):
        # Only grids that fit a local graph benefit from staying whole.
        runner = self.graph_runner
        return (
            self._use_rotary_mul
            and not (runner.capacity and patches <= runner.max_patches)
            and self._can_inline_blocks()
        )

    def _can_inline_blocks(self):
        # Both packing and sharding bypass module calls with forward hooks.
        return all(
            _has_local_attention_projections(block.attn) for block in self.blocks
        ) and not any(map(_has_forward_hooks, self.modules()))

    def forward_packed(self, patches, grids):
        """Batch independent images for Ascend TND attention, without padding."""
        grids = tuple(grids)
        sizes = [h * w for h, w in grids]
        if sizes != [x.shape[0] for x in patches]:
            raise ValueError("Each image must contain exactly h * w patches")
        return self._encode(torch.cat(patches), grids).split(sizes)

    def _encode(self, patches, grids):
        if (
            self.graph_runner is not None
            and patches.device.type == "npu"
            and not torch.is_grad_enabled()
            and not torch.npu.is_current_stream_capturing()
        ):
            return self.graph_runner.run(self, patches, grids)
        return self._run_blocks(patches, *self.prepare_grids(grids, patches.device))

    def prepare_grids(self, grids, device):
        # Restart both coordinates for each image, even for transposed grids
        # with the same patch count. Avoid concatenating a single RoPE table.
        rope = [
            get_vision_cos_sin(h, w, self.rope_dim, self.rope_theta) for h, w in grids
        ]
        if len(rope) == 1:
            cos, sin = rope[0]
        else:
            cos, sin = (torch.cat(parts) for parts in zip(*rope))

        sizes = [h * w for h, w in grids]
        ends = list(accumulate(sizes))
        # Ascend FIA reads the cumulative ends from the host. Keep the length
        # tensors there too, avoiding a device copy and subtraction per grid.
        offsets = torch.tensor([0, *ends], dtype=torch.int32, device="cpu")
        metadata = vision_attention.prepare_vision_attention_metadata(
            offsets,
            offsets.device if self.uses_ascend_attention else device,
            max_seqlen=max(sizes),
            actual_seq_lengths_cpu=ends,
        )
        cos, sin = cos.to(device), sin.to(device)
        if self._use_rotary_mul:
            cos, sin = _rotary_tables(cos, sin)
        return cos, sin, metadata

    def _run_sharded_blocks(self, patches, cos, sin, metadata, *, shard):
        """Keep 910C residuals local and exchange only K/V between blocks."""
        rows = shard.rows
        embedded = self.patch_embed(patches)
        x = embedded[rows]
        cos, sin = cos[:, rows], sin[:, rows]
        query_ends = [len(x)]
        ends = metadata.actual_seq_lengths_cpu
        # The output projection needs the original row count for BF16
        # rounding. Rows are independent, so remote context can stay zero.
        context_grid = torch.zeros_like(embedded)
        attend = _RowAttention(
            shard, context_grid, self.blocks[0].attn.num_attention_heads_per_partition
        )
        for block in self.blocks:
            attn = block.attn
            qkv = _grouped_linear(attn.qkv_proj, block.norm1(x))
            q, k, v = _split_rotary(
                qkv, attn.num_attention_heads_per_partition, cos, sin
            )
            attend(attn, q, k, v, query_ends, ends)
            proj = attn.proj
            x = x + F.linear(context_grid, proj.weight, proj.bias)[rows]

            gate, up = _grouped_linear(block.mlp.w1, block.norm2(x)).chunk(2, dim=-1)
            x = x + _grouped_linear(block.mlp.w2, F.silu(gate) * up)
        return self.norm(shard.gather(x))

    def _run_blocks(self, patches, cos, sin, metadata, *, shard=None):
        if (
            shard is not None
            and npu_utils.is_npu_arch22()
            and use_native_row_sharding(len(patches), len(shard.lengths))
        ):
            return self._run_sharded_blocks(patches, cos, sin, metadata, shard=shard)

        norm_sizes = projection_sizes = None
        ends = metadata.actual_seq_lengths_cpu if self.uses_ascend_attention else ()
        if len(ends) > 1:
            # BF16 matmul rounding on 910C depends on the row count.
            # On 950 it is the FP32 reduction that needs the original shape.
            sizes = [end - start for start, end in pairwise([0, *ends])]
            if npu_utils.is_npu_arch22():
                projection_sizes = sizes
            else:
                norm_sizes = sizes
        x = _project_images(self.patch_embed, patches, projection_sizes)
        if (
            self._use_rotary_mul
            and not torch.is_grad_enabled()
            and all(map(_can_inline_block, self.blocks))
        ):
            for block in self.blocks:
                normed = _vision_norm(block.norm1, x, norm_sizes)
                x = x + _native_attention(
                    block.attn, normed, cos, sin, ends, projection_sizes, shard
                )
                normed = _vision_norm(block.norm2, x, norm_sizes)
                x = x + _project_images(block.mlp, normed, projection_sizes)
            return _vision_norm(self.norm, x, norm_sizes)

        if (
            self.fused_blocks is not None
            and x.dtype == torch.bfloat16
            and x.device.type == "npu"
            and not torch.is_grad_enabled()
        ):
            return self.fused_blocks(
                self, x, cos, sin, metadata, projection_sizes=projection_sizes
            )
        if self._use_rotary_mul:
            # The generic attention module takes one table per half-head.
            cos = cos[0, ..., : self.rope_dim]
            sin = sin[0, ..., : self.rope_dim]

        for block in self.blocks:
            x = block(x, cos, sin, metadata)
        return self.norm(x)


def _merge_vision_patches(x: torch.Tensor, h: int, w: int, r: int) -> torch.Tensor:
    """Group non-overlapping windows in the checkpoint's (channel, dy, dx) order."""
    channels = x.shape[-1]
    grid = x.view(h, w, channels)
    if h % r or w % r:
        grid = F.pad(grid, (0, 0, 0, -w % r, 0, -h % r))
    windows = grid.view(grid.shape[0] // r, r, grid.shape[1] // r, r, channels)
    # Match unfold(...).T strides too. A contiguous input selects a different
    # BF16 projection kernel on 910C and changes the resulting image embeddings.
    return windows.permute(4, 1, 3, 0, 2).reshape(channels * r * r, -1).T


class AscendAligner(Aligner):
    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        x = _merge_vision_patches(x, n_h, n_w, self.downsample_ratio)
        return self.w2(F.gelu(self.w1(x)))
