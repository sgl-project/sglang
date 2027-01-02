# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/).
"""Vidu S3 Pro (W4A8 mixture-of-experts) backbone for Avatar and Editing."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple, TypedDict

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from sglang.kernels.ops.attention.vidu_s3_rope import (
    RotaryPhases,
    apply_rotary,
    temporal_rotary,
    video_rotary,
)
from sglang.kernels.ops.diffusion import (
    VIDU_S3_FUSED_OPS,
    can_use_vidu_dense_residual_and_norm_npu,
    can_use_vidu_dense_rms_affine_npu,
    vidu_dense_residual_and_norm,
    vidu_dense_rms_affine,
)
from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.kernels.ops.moe.shuffle_weighted_sum import shuffle_weighted_sum
from sglang.kernels.ops.moe.vidu_s3_moe import ExpertRouting, dispatch
from sglang.multimodal_gen.runtime.distributed.communication_op import (
    gather_sequence,
    reduce_scatter_sequence,
    sequence_counts,
    split_sequence,
)
from sglang.multimodal_gen.runtime.layers.attention import LocalAttention
from sglang.multimodal_gen.runtime.loader.checkpoints.vidu_s3 import (
    load_weights,
    resolve_checkpoint,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import (
    gather_heads,
    heads_to_sequence,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from .layers import (
    AdaLN,
    CaptionEmbedding,
    GroupedW4A8Linear,
    TimestepEmbedding,
    ViduS3AvatarBackboneRequest,
    ViduS3BackboneBlock,
    ViduS3EditingBackboneRequest,
    W4A8Linear,
    renoise_avatar_head,
    validate_i0_renoise_t,
)

logger = init_logger(__name__)
# The 4096-wide norms keep ATen's mean, whose reduction can depend on the
# shape, so every shape is verified against the eager chain on first sight.
_MOE_RMSNORM = BitExactFusionGate("Vidu S3 MoE RMSNorm", per_signature=True)


class AvatarPositions(NamedTuple):
    video: RotaryPhases
    audio: RotaryPhases
    history_video: RotaryPhases
    history_audio: RotaryPhases
    references: RotaryPhases | None
    reference_ids: Tensor
    reference_sizes: tuple[int, ...]
    caption_tokens: int


AvatarCaptionKV = tuple[Tensor, Tensor]
AvatarReferenceKV = tuple[Tensor, Tensor]


class EditingPositions(NamedTuple):
    video: RotaryPhases
    window: RotaryPhases
    source_segment: RotaryPhases
    sink_frames: int


class EditingConditions(NamedTuple):
    reference_key: Tensor
    reference_value: Tensor
    caption_key: Tensor
    caption_value: Tensor


EditingKV = tuple[Tensor, Tensor]
EditingHistory = tuple[EditingKV, ...]


class EditingAttentionWorkspace(TypedDict, total=False):
    kv: EditingKV


def history_parts(
    history: EditingHistory, pos: EditingPositions
) -> tuple[list[Tensor], list[Tensor]]:
    keys = [key for key, _ in history[: pos.sink_frames]]
    values = [value for _, value in history[: pos.sink_frames]]
    if len(history) > pos.sink_frames:
        hk, hv = (torch.cat(parts) for parts in zip(*history[pos.sink_frames :]))
        keys.append(apply_rotary(hk, pos.window, fused=True))
        values.append(hv)
    return keys, values


class RMSNorm(nn.Module):
    def __init__(self, dim: int, *, affine: bool = True):
        super().__init__()
        self.weight = (
            nn.Parameter(torch.ones(dim, dtype=torch.bfloat16)) if affine else None
        )

    def forward(self, x: Tensor) -> Tensor:
        def eager():
            fp32 = x.float()
            normalized = (
                fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + 1e-6)
            ).to(x.dtype)
            return (
                normalized
                if self.weight is None
                else normalized * self.weight.to(x.dtype)
            )

        # The eager chain launches seven kernels; Pro runs it ~13k times per
        # Editing request on a launch-bound backbone.
        if (
            x.is_cuda
            and torch.version.hip is None
            and x.dtype == torch.bfloat16
            and x.ndim >= 2
            and x.numel() > 0
            and not torch.compiler.is_compiling()
            and not (torch.is_grad_enabled() and x.requires_grad)
        ):
            from sglang.kernels.ops.diffusion.norm.rmsnorm_cast_before_weight_bitexact import (
                rmsnorm_cast_before_weight_bitexact,
            )

            weight = self.weight
            if weight is None:
                # x * 1.0 rounds to x, so a unit weight matches the plain norm.
                weight = self.__dict__.get("_unit_weight")
                if weight is None or weight.device != x.device:
                    weight = torch.ones(x.shape[-1], dtype=x.dtype, device=x.device)
                    self.__dict__["_unit_weight"] = weight
            return _MOE_RMSNORM.run(
                lambda: rmsnorm_cast_before_weight_bitexact(x.contiguous(), weight),
                eager,
                sig=(x.device, tuple(x.shape)),
                logger=logger,
            )
        return eager()


class Router(nn.Module):
    def __init__(
        self, hidden: int, experts: int, top_k: int, tp_group=None, slices: int = 1
    ):
        super().__init__()
        self.tp_group = tp_group
        size = dist.get_world_size(tp_group) if tp_group is not None else 1
        self.proj = nn.Linear(hidden, hidden // size, bias=False, dtype=torch.bfloat16)
        self.gate = nn.Linear(hidden // size, experts, bias=False, dtype=torch.bfloat16)
        self.proj.tp_slices = self.gate.tp_slices = slices
        if tp_group is not None or slices > 1:
            self.proj.tp_partition, self.gate.tp_partition = "column", "row"
        self.register_buffer("expert_bias", torch.empty(experts, dtype=torch.float32))
        self.top_k = top_k

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        features = F.gelu(self.proj(x))
        logits = F.linear(features.float(), self.gate.weight.float())
        if self.tp_group is not None:
            dist.all_reduce(logits, group=self.tp_group)
        scores = logits.sigmoid()
        indices = (scores + self.expert_bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        return weights / weights.sum(dim=-1, keepdim=True), indices


class MoE(nn.Module):
    def __init__(
        self,
        hidden: int,
        experts: int,
        expert_hidden: int,
        top_k: int,
        tp_group=None,
        slices: int = 1,
    ):
        super().__init__()
        self.tp_group = tp_group
        self.router = Router(hidden, experts, top_k, tp_group, slices)
        if tp_group is not None or slices > 1:
            size = slices * (
                dist.get_world_size(tp_group) if tp_group is not None else 1
            )
            expert_hidden = (expert_hidden + size * 128 - 1) // (size * 128) * 128
        self.experts = GroupedMLP(experts, hidden, expert_hidden, slices)
        if tp_group is not None or slices > 1:
            self.experts.linear_fc1.tp_partition = "column"
            self.experts.linear_fc2.tp_partition = "row"

    def _run_experts(self, x: Tensor, weights: Tensor, indices: Tensor) -> Tensor:
        routing = dispatch(indices, self.router.gate.out_features)
        values = self.experts(x, routing)
        output = values.new_empty((x.shape[0], values.shape[1]))
        shuffle_weighted_sum(values, output, routing.reverse_indices, weights)
        return output

    def forward(self, x: Tensor, counts: tuple[int, ...] | None = None) -> Tensor:
        if counts is not None:
            x = gather_sequence(x, counts, self.tp_group)
        if len(x) == 0:
            return x
        weights, indices = self.router(x)
        partial = self._run_experts(x, weights, indices)
        if counts is not None:
            return reduce_scatter_sequence(partial, counts, self.tp_group)
        if self.tp_group is not None:
            dist.all_reduce(partial, group=self.tp_group)
        return partial

    def editing_targets(self, x: Tensor, counts: tuple[int, ...]) -> Tensor:
        # Preserve the router layout: each rank's target rows precede its zero-filled source slots.
        ranks, local, hidden = len(counts), len(x), x.shape[1]
        x = gather_sequence(x, counts, self.tp_group)
        paired_counts = tuple(2 * count for count in counts)
        equal_counts = min(counts) == max(counts)
        if equal_counts:
            paired = x.new_zeros((ranks, 2 * local, hidden))
            targets = paired[:, :local]
            targets.copy_(x.view(ranks, local, hidden))
            paired = paired.flatten(0, 1)
        else:
            paired = x.new_zeros((sum(paired_counts), hidden))
            target_slices = []
            start = 0
            for count in counts:
                target_slices.append(slice(start, start + count))
                start += 2 * count
            for span, rows in zip(target_slices, x.split(counts), strict=True):
                paired[span].copy_(rows)
        weights, indices = self.router(paired)
        if equal_counts:
            weights = weights.view(ranks, 2 * local, -1)[:, :local].reshape(len(x), -1)
            indices = indices.view(ranks, 2 * local, -1)[:, :local].reshape(len(x), -1)
        else:
            weights = torch.cat([weights[span] for span in target_slices])
            indices = torch.cat([indices[span] for span in target_slices])
        partial = self._run_experts(x, weights, indices)
        if equal_counts:
            targets.copy_(partial.view(ranks, local, hidden))
        else:
            for span, rows in zip(target_slices, partial.split(counts), strict=True):
                paired[span].copy_(rows)
        return reduce_scatter_sequence(paired, paired_counts, self.tp_group)[:local]


class GroupedMLP(nn.Module):
    def __init__(self, experts: int, hidden: int, ffn: int, slices: int = 1):
        super().__init__()
        # ffn is one export slice; column slices concatenate, row slices sum.
        linear = GroupedW4A8Linear
        self.linear_fc1 = linear(experts, hidden, slices * ffn)
        self.linear_fc2 = linear(experts, ffn, hidden, slices=slices)
        self.linear_fc1.tp_slices = self.linear_fc2.tp_slices = slices

    def forward(self, x: Tensor, routing: ExpertRouting) -> Tensor:
        hidden = self.linear_fc1(x, routing, gather=True)
        return self.linear_fc2(F.gelu(hidden), routing)


class MLP(nn.Module):
    def __init__(self, hidden: int, ffn: int, tp_group=None, slices: int = 1):
        super().__init__()
        self.tp_group = tp_group
        if tp_group is not None or slices > 1:
            size = slices * (
                dist.get_world_size(tp_group) if tp_group is not None else 1
            )
            ffn = (ffn + size * 128 - 1) // (size * 128) * 128
        linear = W4A8Linear
        self.linear_fc1 = linear(hidden, slices * ffn, bias=False, dtype=torch.bfloat16)
        self.linear_fc2 = linear(
            ffn, hidden, bias=False, dtype=torch.bfloat16, slices=slices
        )
        self.linear_fc1.tp_slices = self.linear_fc2.tp_slices = slices
        if tp_group is not None or slices > 1:
            self.linear_fc1.tp_partition, self.linear_fc2.tp_partition = "column", "row"

    def forward(self, x: Tensor, counts: tuple[int, ...] | None = None) -> Tensor:
        if counts is not None:
            x = gather_sequence(x, counts, self.tp_group)
        out = self.linear_fc2(self.linear_fc1(x), gelu=True)
        if self.tp_group is not None:
            if counts is not None:
                return reduce_scatter_sequence(out, counts, self.tp_group)
            if len(out):
                dist.all_reduce(out, group=self.tp_group)
        return out


class MoEAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        reference_embeddings: int,
        *,
        avatar: bool,
        last: bool,
        tp_group=None,
        slices: int = 1,
    ):
        super().__init__()
        self.tp_group = tp_group
        size = dist.get_world_size(tp_group) if tp_group is not None else 1
        self.heads, self.head_dim = heads // size, hidden // heads
        self.attn = LocalAttention(
            self.heads,
            self.head_dim,
            compute_dtype=torch.bfloat16,
            default_attention_backend=AttentionBackendEnum.TORCH_SDPA,
        )
        self.head_start = self.heads * (
            dist.get_rank(tp_group) if tp_group is not None else 0
        )
        linear = W4A8Linear
        self.x_qkv = linear(
            hidden, 3 * hidden // size, bias=False, dtype=torch.bfloat16
        )
        self.x_proj = linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.c_qkv = linear(
            hidden, 3 * hidden // size, bias=False, dtype=torch.bfloat16
        )
        self.c_proj = (
            None
            if last
            else linear(
                hidden // (size * slices) if avatar else hidden,
                hidden,
                bias=False,
                dtype=torch.bfloat16,
                slices=slices if avatar else 1,
            )
        )
        self.q_layernorm, self.k_layernorm = (
            RMSNorm(self.head_dim),
            RMSNorm(self.head_dim),
        )
        self.c_q_layernorm, self.c_k_layernorm = (
            RMSNorm(self.head_dim),
            RMSNorm(self.head_dim),
        )
        if avatar:
            self.a_qkv = linear(
                hidden, 3 * hidden // size, bias=False, dtype=torch.bfloat16
            )
            self.a_proj = linear(
                hidden // (size * slices),
                hidden,
                bias=False,
                dtype=torch.bfloat16,
                slices=slices,
            )
            self.a_q_layernorm, self.a_k_layernorm = (
                RMSNorm(self.head_dim),
                RMSNorm(self.head_dim),
            )
            self.r_embed = nn.Embedding(
                reference_embeddings, self.head_dim, dtype=torch.bfloat16
            )
        for layer in (
            self.x_qkv,
            self.c_qkv,
            self.c_proj,
            getattr(self, "a_qkv", None),
            getattr(self, "a_proj", None),
        ):
            if layer is not None:
                layer.tp_slices = slices
        if tp_group is not None or slices > 1:
            self.x_qkv.tp_partition = self.c_qkv.tp_partition = "column"
            if avatar:
                self.a_qkv.tp_partition, self.a_proj.tp_partition = "column", "row"
                if self.c_proj is not None:
                    self.c_proj.tp_partition = "row"

    def avatar(
        self,
        video,
        audio,
        refs,
        caption,
        pos: AvatarPositions,
        history,
        *,
        caption_kv: AvatarCaptionKV | None = None,
        caption_pending: list[AvatarCaptionKV] | None = None,
        reference_kv: AvatarReferenceKV | None = None,
        reference_pending: list[AvatarReferenceKV] | None = None,
    ):
        shape = (self.heads, 3, self.head_dim)
        video_counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        audio_counts = sequence_counts(pos.audio.cos.shape[0], self.tp_group)
        video = gather_sequence(video, video_counts, self.tp_group)
        audio = gather_sequence(audio, audio_counts, self.tp_group)
        if caption_kv is None:
            caption_counts = sequence_counts(pos.caption_tokens, self.tp_group)
            caption = gather_sequence(caption, caption_counts, self.tp_group)
        qkv = self.x_qkv(video)
        q, raw_k, v = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
        del qkv
        aq, raw_ak, av = (
            x.contiguous() for x in self.a_qkv(audio).unflatten(-1, shape).unbind(-2)
        )
        if caption_kv is None:
            cq, ck, cv = (
                x.contiguous()
                for x in self.c_qkv(caption).unflatten(-1, shape).unbind(-2)
            )
            cq, ck = self.c_q_layernorm(cq), self.c_k_layernorm(ck)
            if caption_pending is not None:
                caption_pending.append((ck, cv))
        else:
            ck, cv = caption_kv
        identity = self.r_embed.weight[0].to(q.dtype)
        q = apply_rotary(self.q_layernorm(q), pos.video) + identity
        k = apply_rotary(self.k_layernorm(raw_k), pos.video) + identity
        aq = apply_rotary(self.a_q_layernorm(aq), pos.audio)
        ak = apply_rotary(self.a_k_layernorm(raw_ak), pos.audio)
        video_keys, video_values, audio_keys, audio_values = [], [], [], []
        if history:
            hk, hv, hak, history_audio_value = (
                torch.cat(parts) for parts in zip(*history)
            )
            video_keys.append(
                apply_rotary(self.k_layernorm(hk), pos.history_video) + identity
            )
            video_values.append(hv)
            hak = apply_rotary(self.a_k_layernorm(hak), pos.history_audio)
            video_keys.append(hak)
            video_values.append(history_audio_value)
            audio_keys.append(hak)
            audio_values.append(history_audio_value)

        ref_out = None
        if reference_kv is not None:
            rk, rv = reference_kv
            video_keys.append(rk)
            video_values.append(rv)
        elif pos.references is not None:
            ref_counts = sequence_counts(sum(pos.reference_sizes), self.tp_group)
            refs = gather_sequence(refs, ref_counts, self.tp_group)
            rq, rk, rv = (
                x.contiguous() for x in self.x_qkv(refs).unflatten(-1, shape).unbind(-2)
            )
            identity = self.r_embed(pos.reference_ids).to(rk.dtype).unsqueeze(1)
            rk = apply_rotary(self.k_layernorm(rk), pos.references) + identity
            if reference_pending is not None:
                reference_pending.append((rk, rv))
            video_keys.append(rk)
            video_values.append(rv)
            if self.c_proj is not None:
                rq = apply_rotary(self.q_layernorm(rq), pos.references) + identity
                # Keep each image's Q quantization boundary, as in RIST2V.
                outputs = [
                    self.attn(query[None], rk[None], rv[None])[0]
                    for query in rq.split(pos.reference_sizes)
                ]
                ref_out = self.x_proj(
                    heads_to_sequence(
                        torch.cat(outputs), ref_counts, self.tp_group
                    ).flatten(1)
                )
        video_keys.extend((k, ak, ck))
        video_values.extend((v, av, cv))
        audio_keys.extend((ak, ck))
        audio_values.extend((av, cv))
        out = self.attn(
            q[None], torch.cat(video_keys)[None], torch.cat(video_values)[None]
        )
        video_out = self.x_proj(
            heads_to_sequence(out[0], video_counts, self.tp_group).flatten(1)
        )
        out = self.attn(
            aq[None], torch.cat(audio_keys)[None], torch.cat(audio_values)[None]
        )
        audio_out = reduce_scatter_sequence(
            self.a_proj(out[0].flatten(1)), audio_counts, self.tp_group
        )
        caption_out = None
        if self.c_proj is not None and caption_kv is None:
            out = self.attn(cq[None], ck[None], cv[None])
            caption_out = reduce_scatter_sequence(
                self.c_proj(out[0].flatten(1)), caption_counts, self.tp_group
            )
        return video_out, audio_out, ref_out, caption_out, (raw_k, v, raw_ak, av)

    def prefill_editing(self, refs, caption, reference_ropes, reference_segment):
        shape = (self.heads, 3, self.head_dim)
        cqkv = gather_heads(self.c_qkv(caption).unflatten(-1, shape), self.tp_group)
        cq, ck, cv = (x.contiguous() for x in cqkv.unbind(-2))
        cq, ck = self.c_q_layernorm(cq), self.c_k_layernorm(ck)
        ref_queries, ref_keys, ref_values = [], [], []
        offset = 0
        for rope in reference_ropes:
            size = rope.cos.shape[0]
            rqkv = gather_heads(
                self.x_qkv(refs[offset : offset + size]).unflatten(-1, shape),
                self.tp_group,
            )
            rq, rk, rv = (x.contiguous() for x in rqkv.unbind(-2))
            rq = apply_rotary(self.q_layernorm(rq), rope, fused=True)
            rk = apply_rotary(self.k_layernorm(rk), rope, fused=True)
            # Segment rotations intentionally happen in BF16 after spatial RoPE.
            ref_queries.append(apply_rotary(rq, reference_segment, low_precision=True))
            ref_keys.append(apply_rotary(rk, reference_segment, low_precision=True))
            ref_values.append(rv)
            offset += size
        ref_out = caption_out = None
        if ref_keys and self.c_proj is not None:
            rq, rk, rv = (
                torch.cat(ref_queries),
                torch.cat(ref_keys),
                torch.cat(ref_values),
            )
            out = self.attn(
                rq[None], torch.cat((rk, ck))[None], torch.cat((rv, cv))[None]
            )
            ref_out = self.x_proj(out[0].flatten(1))
        if self.c_proj is not None:
            out = self.attn(cq[None], ck[None], cv[None])
            caption_out = self.c_proj(out[0].flatten(1))
        rk = torch.cat(ref_keys) if ref_keys else ck[:0]
        rv = torch.cat(ref_values) if ref_values else cv[:0]
        band = slice(self.head_start, self.head_start + self.heads)
        return (
            ref_out,
            caption_out,
            EditingConditions(
                rk[:, band].contiguous(),
                rv[:, band].contiguous(),
                ck[:, band].contiguous(),
                cv[:, band].contiguous(),
            ),
        )

    def editing(
        self,
        video,
        source,
        conditions: EditingConditions,
        pos: EditingPositions,
        history: EditingHistory,
        cache_sink: bool,
        *,
        workspace: EditingAttentionWorkspace | None = None,
    ):
        shape = (self.heads, 3, self.head_dim)
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        qkv = self.x_qkv(gather_sequence(video, counts, self.tp_group))
        q, k, v = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
        del qkv
        normalized_k = self.k_layernorm(k)
        q = apply_rotary(self.q_layernorm(q), pos.video, fused=True)
        k = apply_rotary(normalized_k, pos.video, fused=True)
        if source is not None:
            qkv = self.x_qkv(gather_sequence(source, counts, self.tp_group))
            sq, sk, sv = (x.contiguous() for x in qkv.unflatten(-1, shape).unbind(-2))
            del qkv
            sq = apply_rotary(self.q_layernorm(sq), pos.video, fused=True)
            sk = apply_rotary(self.k_layernorm(sk), pos.video, fused=True)
            sq = apply_rotary(sq, pos.source_segment, low_precision=True)
            sk = apply_rotary(sk, pos.source_segment, low_precision=True)
        if source is None:
            # The first evaluation wrote the source slots; only replace target K/V.
            kv = workspace["kv"]
            start = sum(len(key) for key, _ in history)
            kv[0][start : start + len(k)].copy_(k)
            kv[1][start : start + len(v)].copy_(v)
        else:
            keys, values = history_parts(history, pos)
            keys.extend((k, sk, conditions.reference_key, conditions.caption_key))
            values.extend((v, sv, conditions.reference_value, conditions.caption_value))
            kv = torch.cat(keys), torch.cat(values)
            if workspace is not None:
                workspace["kv"] = kv
        out = self.attn(q[None], kv[0][None], kv[1][None])
        del kv
        video_out = self.x_proj(
            heads_to_sequence(out[0], counts, self.tp_group).flatten(1)
        )
        source_out = None
        if source is not None and self.c_proj is not None:
            out = self.attn(sq[None], sk[None], sv[None])
            source_out = self.x_proj(
                heads_to_sequence(out[0], counts, self.tp_group).flatten(1)
            )
        return video_out, source_out, (k if cache_sink else normalized_k, v)


class MoEBlock(ViduS3BackboneBlock):
    def __init__(
        self,
        hidden: int,
        heads: int,
        *,
        ffn: int,
        condition_ffn: int,
        num_experts: int,
        expert_hidden_size: int,
        top_k: int,
        reference_embeddings: int,
        avatar: bool,
        first: bool,
        last: bool,
        tp_group=None,
        slices: int = 1,
    ):
        super().__init__()
        self.last = last
        self.tp_group = tp_group
        self.x_adamod, self.c_adamod = (
            AdaLN(hidden, dtype=torch.bfloat16),
            AdaLN(hidden, dtype=torch.bfloat16),
        )
        self.norm = RMSNorm(hidden, affine=False)
        self.self_attention = MoEAttention(
            hidden,
            heads,
            reference_embeddings,
            avatar=avatar,
            last=last,
            tp_group=tp_group,
            slices=slices,
        )
        if first:
            self.x_mlp = (
                MLP(hidden, ffn, tp_group, slices) if avatar else MLP(hidden, ffn)
            )
        else:
            self.x_mlp = MoE(
                hidden,
                num_experts,
                expert_hidden_size,
                top_k,
                tp_group,
                slices,
            )
        self.c_mlp = None if last else MLP(hidden, condition_ffn, tp_group, slices)
        self.a_adamod = AdaLN(hidden, dtype=torch.bfloat16) if avatar else None
        if avatar:
            self.a_mlp = MLP(hidden, condition_ffn, tp_group, slices)
        VIDU_S3_FUSED_OPS.mark(self)

    def _fused(self, *tensors: Tensor | None) -> bool:
        # BF16-only kernels: Pro keeps its video residual in FP32, which they
        # would round, so every operand must be BF16.
        first = tensors[0]
        if first is None or not getattr(self, "_sgl_vidu_s3_fused_ops_enabled", False):
            return False
        if not (first.is_cuda or first.device.type == "npu"):
            return False
        return all(t is None or t.dtype == torch.bfloat16 for t in tensors)

    def _scaled(self, x: Tensor, scale: Tensor, residual: Tensor | None = None):
        """``[residual +] norm(x) * scale``; the lossless kernel when mounted."""
        if self._fused(x, scale, residual) and (
            x.is_cuda or can_use_vidu_dense_rms_affine_npu(x, scale, residual)
        ):
            return vidu_dense_rms_affine(x, scale, residual)
        out = self.norm(x) * scale
        return out if residual is None else residual + out

    def _residual_then_scaled(self, update, gate, residual, next_scale):
        """``r = residual + norm(update) * gate`` and ``norm(r) * next_scale``."""
        if self._fused(update, gate, residual, next_scale) and (
            update.is_cuda
            or can_use_vidu_dense_residual_and_norm_npu(
                update, gate, residual, next_scale
            )
        ):
            return vidu_dense_residual_and_norm(update, gate, residual, next_scale)
        residual = residual + self.norm(update) * gate
        return residual, self.norm(residual) * next_scale

    def precompute_adaln(self, times: tuple[Tensor, ...]) -> None:
        # Each GEMM keeps its single-timestep row shape; tables are runtime activations.
        self.register_buffer(
            "x_modulation",
            torch.stack([torch.cat(self.x_adamod(time), dim=0) for time in times]),
            persistent=False,
        )
        self.register_buffer(
            "c_modulation", torch.cat(self.c_adamod(times[0]), dim=0), persistent=False
        )
        if self.a_adamod is not None:
            self.register_buffer(
                "a_modulation",
                torch.cat(self.a_adamod(times[0]), dim=0),
                persistent=False,
            )
        self.x_adamod = self.c_adamod = self.a_adamod = None

    def avatar(
        self,
        video,
        audio,
        refs,
        caption,
        step: int,
        pos,
        history,
        *,
        caption_kv: AvatarCaptionKV | None = None,
        caption_pending: list[AvatarCaptionKV] | None = None,
        reference_kv: AvatarReferenceKV | None = None,
        reference_pending: list[AvatarReferenceKV] | None = None,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        ref_input = refs
        if pos.references is not None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            ref_input = self._scaled(refs, rs)
        vx, ax, rx, cx, current = self.self_attention.avatar(
            self._scaled(video, xs),
            self._scaled(audio, audio_attn_scale),
            ref_input,
            self._scaled(caption, cs) if caption_kv is None else None,
            pos,
            history,
            caption_kv=caption_kv,
            caption_pending=caption_pending,
            reference_kv=reference_kv,
            reference_pending=reference_pending,
        )
        if rx is not None:
            refs, ref_in = self._residual_then_scaled(rx, rg, refs, rms)
            counts = sequence_counts(sum(pos.reference_sizes), self.tp_group)
            refs = self._scaled(self.x_mlp(ref_in, counts), rmg, refs)
        video, video_in = self._residual_then_scaled(vx, xg, video, xms)
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        video = self._scaled(self.x_mlp(video_in, counts), xmg, video)
        audio, audio_in = self._residual_then_scaled(ax, ag, audio, ams)
        counts = sequence_counts(pos.audio.cos.shape[0], self.tp_group)
        audio = self._scaled(self.a_mlp(audio_in, counts), amg, audio)
        if not self.last and caption_kv is None:
            caption, caption_in = self._residual_then_scaled(cx, cg, caption, cms)
            counts = sequence_counts(pos.caption_tokens, self.tp_group)
            caption = self._scaled(self.c_mlp(caption_in, counts), cmg, caption)
        return video, audio, refs, caption, current

    def prefill_editing(self, refs, caption, reference_ropes, reference_segment):
        ss, sg, sms, smg = self.x_modulation[0].unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        rx, cx, conditions = self.self_attention.prefill_editing(
            self.norm(refs) * ss,
            self.norm(caption) * cs,
            reference_ropes,
            reference_segment,
        )
        if rx is not None:
            refs = refs + self.norm(rx) * sg
            # Editing reference attention keeps all reference rows on each TP rank.
            refs = refs + self.norm(self.x_mlp(self.norm(refs) * sms)) * smg
        if not self.last:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        return refs, caption, conditions

    def editing(
        self,
        video,
        source,
        step: int,
        conditions,
        pos,
        history,
        cache_sink,
        *,
        workspace: EditingAttentionWorkspace | None = None,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        if source is not None:
            ss, sg, sms, smg = self.x_modulation[0].unbind(0)
        vx, sx, current = self.self_attention.editing(
            self._scaled(video, xs),
            self._scaled(source, ss) if source is not None else None,
            conditions,
            pos,
            history,
            cache_sink,
            workspace=workspace,
        )
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        video, x_in = self._residual_then_scaled(vx, xg, video, xms)
        if self.last:
            video = self._scaled(self.x_mlp(x_in, counts), xmg, video)
        elif source is None:
            x_out = (
                self.x_mlp.editing_targets(x_in, counts)
                if isinstance(self.x_mlp, MoE)
                else self.x_mlp(x_in)
            )
            video = self._scaled(x_out, xmg, video)
        else:
            source, s_in = self._residual_then_scaled(sx, sg, source, sms)
            paired_counts = tuple(2 * count for count in counts)
            x_out, s_out = self.x_mlp(torch.cat((x_in, s_in)), paired_counts).split(
                (len(video), len(source))
            )
            video = self._scaled(x_out, xmg, video)
            source = self._scaled(s_out, smg, source)
        return video, source, current


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int):
        super().__init__()
        self.norm = RMSNorm(hidden, affine=False)
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, hidden, dtype=torch.bfloat16)
        )
        self.linear = nn.Linear(hidden, video_channels, dtype=torch.bfloat16)

    def precompute_adaln(self, times: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "scale",
            torch.cat([1 + self.adaln_modulation(time) for time in times]),
            persistent=False,
        )
        self.adaln_modulation = None

    def forward(self, x: Tensor, step: int) -> Tensor:
        return self.linear(self.norm(x) * self.scale[step])


class EditingWindow(NamedTuple):
    positions: EditingPositions
    history: tuple[EditingHistory, ...]
    layers: tuple[EditingAttentionWorkspace, ...]


PRO_EXPORT_TP = 4


class ViduS3MoEBackbone(nn.Module, LayerwiseOffloadableModuleMixin):
    """One causal Pro chunk per request; runtime cache sizes count latent frames."""

    layer_names = ["vidu_blocks"]

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        task: str = "avatar",
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        tp_group: dist.ProcessGroup | None = None,
        i0_renoise_t: float | None = 0.0,
        sink_clean: bool = True,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        self.i0_renoise_t = (
            validate_i0_renoise_t(i0_renoise_t) if task == "avatar" else 0.0
        )
        self.sink_clean = bool(sink_clean)
        if dtype != torch.bfloat16 and not (
            isinstance(dtype, str) and dtype.lower() == "bf16"
        ):
            raise ValueError("Pro requires BF16 activations")
        self.task, self.dtype = task, torch.bfloat16
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device or "cuda")
        )
        avatar = task == "avatar"
        if timesteps is None:
            timesteps = (0.0, 0.75, 0.953125, 1.0) if avatar else (0.0, 0.75, 1.0)
        self.timesteps = tuple(float(t) for t in timesteps)
        if (
            len(self.timesteps) < 2
            or self.timesteps[0] != 0
            or self.timesteps[-1] != 1
            or not all(s < t for s, t in zip(self.timesteps, self.timesteps[1:]))
        ):
            raise ValueError("Euler timesteps must strictly increase from 0 to 1")
        self.sink_frames = (
            (4 if avatar else 1) if sink_frame_num is None else sink_frame_num
        )
        self.cache_frames = (
            (19 if avatar else 7)
            if kv_cache_max_frames is None
            else kv_cache_max_frames
        )
        chunk_frames = 3 if avatar else 1
        if (
            not 1 <= self.sink_frames < self.cache_frames
            or (self.sink_frames - 1) % chunk_frames
            or (self.cache_frames - self.sink_frames) % chunk_frames
        ):
            raise ValueError(
                "KV cache must retain the head and whole chunks, with a nonempty rolling window"
            )

        if path is None:
            raise ValueError("MoE requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth = config["num_layers"]
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError(
                "The network needs positive depth and a head dimension divisible by 16"
            )
        self.num_heads = heads
        tp_size = dist.get_world_size(tp_group) if tp_group is not None else 1
        # The Pro export stores four tensor-parallel slices. With fewer devices,
        # each device holds several slices ("virtual" ranks of the export).
        if tp_size not in (1, 2, 4) or heads % tp_size:
            raise ValueError(
                "Pro runs on one, two or four devices with evenly divided attention heads"
            )
        slices = PRO_EXPORT_TP // tp_size
        self.tp_group = tp_group = tp_group if tp_size > 1 else None
        self.dac_channels = config["dac_channels"] if avatar else 0
        self.speech_channels = config["speech_channels"] if avatar else 0
        self.rope_interpolate_factor = (
            config["rope_interpolate_factor"] if avatar else 1.0
        )
        if (
            not math.isfinite(self.rope_interpolate_factor)
            or self.rope_interpolate_factor <= 0
        ):
            raise ValueError("rope_interpolate_factor must be positive and finite")
        if not 0 < config["top_k"] <= config["num_experts"]:
            raise ValueError("top_k must be between 1 and num_experts")
        if avatar and config["reference_embeddings"] < 4:
            raise ValueError(
                "Avatar requires an identity embedding and three reference embeddings"
            )
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(config["video_channels"], hidden, dtype=torch.bfloat16),
                RMSNorm(hidden),
            )
            self.a_embed = (
                nn.Sequential(
                    nn.Linear(
                        self.dac_channels + self.speech_channels,
                        hidden,
                        dtype=torch.bfloat16,
                    ),
                    RMSNorm(hidden),
                )
                if avatar
                else None
            )
            self.c_embed = CaptionEmbedding(
                config["text_dim"],
                hidden,
                config["caption_length"],
                dtype=torch.bfloat16,
                buffer_dtype=torch.float32,
            )
            self.timestep_embed = TimestepEmbedding(hidden, dtype=torch.bfloat16)
            self.vidu_blocks = nn.ModuleList(
                MoEBlock(
                    hidden,
                    heads,
                    ffn=config["ffn_hidden_size"],
                    condition_ffn=config["condition_ffn_hidden_size"],
                    num_experts=config["num_experts"],
                    expert_hidden_size=config["expert_hidden_size"],
                    top_k=config["top_k"],
                    reference_embeddings=(
                        config["reference_embeddings"] if avatar else 0
                    ),
                    avatar=avatar,
                    first=i == 0,
                    last=i == depth - 1,
                    tp_group=tp_group,
                    slices=slices,
                )
                for i in range(depth)
            )
            self.final_layer = FinalLayer(hidden, config["video_channels"])
        tp_rank = dist.get_rank(tp_group) if tp_group is not None else 0
        load_weights(self, self.path, tp_rank=tp_rank, tp_size=tp_size, slices=slices)
        # Load the unchanged checkpoint on CPU, then release its large modulation
        # matrices before moving the remaining weights and small tables to CUDA.
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            # The optional renoised portrait uses one extra timestep after the schedule.
            schedule = (
                (*self.timesteps, self.i0_renoise_t)
                if self.i0_renoise_t
                else self.timesteps
            )
            times = torch.tensor(schedule, dtype=torch.float32, device="cpu")
            self.timestep_indices = {
                time: index for index, time in enumerate(times.tolist())
            }
            embeddings = tuple(
                self.timestep_embed(time.reshape(1).to(self.dtype)) for time in times
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self.eval().requires_grad_(False)
        self.reset()

    def reset(self) -> None:
        self.history = tuple(() for _ in self.vidu_blocks)
        self.chunk_index = 0
        self.pending_i0_video_kv = None
        self.generator = self.grid = self.prompt = None
        self.caption_cache: list[AvatarCaptionKV] = []
        self.avatar_reference_inputs: tuple[Tensor, ...] | None = None
        self.avatar_reference_cache: list[AvatarReferenceKV] = []
        self.references = ()
        self.static_conditions = ()

    @torch.inference_mode()
    def infer(
        self,
        request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest,
        *,
        on_step: Callable[[], None] | None = None,
    ) -> Tensor:
        avatar = self.task == "avatar"
        prefill = request.mode == "prefill"
        if not prefill and self.generator is None:
            raise RuntimeError("Call prefill before decode")
        new_prompt = prefill or (avatar and request.prompt is not None)
        prompt = (
            self.prepare_caption(request.prompt, request.prompt_mask)
            if new_prompt
            else self.prompt
        )
        # All denoising steps share the current prompt's clean caption KV.
        caption_cache = ([] if new_prompt else self.caption_cache) if avatar else None
        reference_cache = None
        head = audio = source = None
        channels = self.patch_embed[0].in_features
        grid = self.grid
        if avatar:
            if prefill:
                head = request.cond_video_latent
                grid = tuple(size // 16 for size in request.resolution)
                if (
                    head is None
                    or head.shape != (1, channels, 1, *grid)
                    or min(grid) < 1
                ):
                    raise ValueError(
                        f"cond_video_latent must have shape [1,{channels},1,{grid[0]},{grid[1]}]"
                    )
                head = head.detach().to(self.device, torch.float32)
            audio = self.prepare_audio(request, prefill)
            refs = self.prepare_references(request.references, 3)
            if request.cache_references and refs:
                # R tokens only attend to R and use fixed modulation and rotary positions.
                reference_cache = (
                    self.avatar_reference_cache
                    if not prefill
                    and request.references is self.avatar_reference_inputs
                    else []
                )
        else:
            source = request.source_latent
            if (
                source.ndim != 5
                or source.shape[:2] != (1, channels)
                or min(source.shape[2:]) < 1
            ):
                raise ValueError(f"source_latent must have shape [1,{channels},T,h,w]")
            grid = tuple(source.shape[-2:])
            if prefill:
                refs = self.prepare_references(request.reference_latents, 2)
            else:
                if grid != self.grid:
                    raise ValueError(
                        "source_latent spatial size cannot change after prefill"
                    )
                refs = self.references
            index = 0 if prefill or source.shape[2] == 1 else self.chunk_index
            source = source[:, :, index].unsqueeze(2).to(self.device, torch.float32)

        if prefill:
            self.reset()
            self.generator = torch.Generator(device="cpu").manual_seed(request.seed)
            self.grid = grid
            if not avatar:
                self.references = refs
        if head is not None:
            self.forward_with_context(
                head,
                prompt,
                0.0,
                audio=audio,
                source=None,
                references=refs,
                commit=True,
                caption_cache=caption_cache,
            )
            if self.i0_renoise_t:
                noisy = renoise_avatar_head(
                    head.movedim(1, -1), self.i0_renoise_t, request.seed
                ).movedim(-1, 1)
                _, noisy_history = self.forward_step(
                    noisy,
                    prompt,
                    len(self.timesteps),
                    audio=audio,
                    source=None,
                    references=refs,
                    save_kv=True,
                    caption_kv=caption_cache,
                )
                self.pending_i0_video_kv = tuple(layer[-1] for layer in noisy_history)
            video = head
        else:
            frames = 3 if avatar else 1
            # Keep the clean portrait until the rolling window has filled once.
            if (
                self.pending_i0_video_kv is not None
                and self.chunk_index == 1 + (self.cache_frames - 1) // frames
            ):
                self.history = tuple(
                    (noisy, *history[1:])
                    for noisy, history in zip(
                        self.pending_i0_video_kv, self.history, strict=True
                    )
                )
                self.pending_i0_video_kv = None
            clean_sink = (
                avatar
                and self.sink_clean
                and self.chunk_index <= (self.sink_frames - 1) // frames
            )
            height, width = grid
            noise = torch.randn(
                (frames * height * width, channels),
                generator=self.generator,
                device="cpu",
                dtype=torch.float32,
            )
            video = (
                noise.to(self.device)
                .reshape(1, frames, height, width, channels)
                .permute(0, 4, 1, 2, 3)
            )
            # TP callers must agree on settings and geometry, as in eager execution.
            window = None
            if not avatar and len(self.timesteps) > 2:
                # Keep the starting history and phases for all evaluations.
                # The first evaluation populates each layer's workspace.
                history = self.history
                window = EditingWindow(
                    self.editing_positions(frames, height, width, len(history[0])),
                    history,
                    tuple({} for _ in history),
                )
            for evaluation, (t, next_t) in enumerate(
                zip(self.timesteps[:0:-1], self.timesteps[-2::-1])
            ):
                if on_step is not None and evaluation:
                    on_step()
                if window is None and caption_cache is None:
                    velocity = self(
                        video,
                        prompt,
                        t,
                        audio=audio,
                        source=source,
                        references=refs,
                        commit=next_t == 0.0,
                    )
                else:
                    step_source = (
                        None if window is not None and evaluation > 0 else source
                    )
                    velocity = self.forward_with_context(
                        video,
                        prompt,
                        t,
                        audio=audio,
                        source=step_source,
                        references=refs,
                        commit=next_t == 0.0 and not clean_sink,
                        editing_window=window,
                        caption_cache=caption_cache,
                        reference_cache=reference_cache,
                    )
                video = video + (next_t - t) * velocity
            if clean_sink:
                self.forward_with_context(
                    video,
                    prompt,
                    0.0,
                    audio=audio,
                    source=None,
                    references=refs,
                    commit=True,
                    caption_cache=caption_cache,
                    reference_cache=reference_cache,
                )
        result = video.contiguous()
        self.prompt = prompt
        if caption_cache is not None:
            self.caption_cache = caption_cache
        if reference_cache is not None:
            self.avatar_reference_inputs = request.references
            self.avatar_reference_cache = reference_cache
        elif self.avatar_reference_inputs is not None:
            self.avatar_reference_inputs = None
            self.avatar_reference_cache = []
        return result

    @torch.no_grad()
    def forward(
        self,
        video: Tensor,
        prompt: Tensor,
        timestep: float | Tensor,
        *,
        audio: Tensor | None = None,
        source: Tensor | None = None,
        references: tuple[Tensor, ...] = (),
        commit: bool = False,
    ) -> Tensor:
        """Predict at a configured timestep; a committed evaluation appends this chunk's KV."""
        return self.forward_with_context(
            video,
            prompt,
            timestep,
            audio=audio,
            source=source,
            references=references,
            commit=commit,
        )

    def forward_with_context(
        self,
        video: Tensor,
        prompt: Tensor,
        timestep: float | Tensor,
        *,
        audio: Tensor | None,
        source: Tensor | None,
        references: tuple[Tensor, ...],
        commit: bool,
        editing_window: EditingWindow | None = None,
        caption_cache: list[AvatarCaptionKV] | None = None,
        reference_cache: list[AvatarReferenceKV] | None = None,
    ) -> Tensor:
        time_key = torch.as_tensor(timestep, dtype=torch.float32, device="cpu").item()
        try:
            step = self.timestep_indices[time_key]
        except KeyError:
            raise ValueError(
                f"Timestep {time_key} is not in the precomputed schedule {self.timesteps}"
            ) from None
        velocity, pending = self.forward_step(
            video,
            prompt,
            step,
            audio=audio,
            source=source,
            references=references,
            save_kv=commit,
            editing_window=editing_window,
            caption_kv=caption_cache or None,
            caption_pending=caption_cache if not caption_cache else None,
            reference_kv=reference_cache or None,
            reference_pending=reference_cache if not reference_cache else None,
        )
        if commit:
            if self.task == "editing":
                self.commit_editing(pending)
            else:
                self.history = pending
                self.chunk_index += 1
        return velocity

    def forward_step(
        self,
        video: Tensor,
        prompt: Tensor | None,
        step: int,
        *,
        audio: Tensor | None,
        source: Tensor | None,
        references: tuple[Tensor, ...],
        save_kv: bool,
        editing_window: EditingWindow | None = None,
        caption_kv: list[AvatarCaptionKV] | None = None,
        caption_pending: list[AvatarCaptionKV] | None = None,
        reference_kv: list[AvatarReferenceKV] | None = None,
        reference_pending: list[AvatarReferenceKV] | None = None,
    ):
        frames, height, width = video.shape[2:]
        head_dim = self.patch_embed[0].out_features // self.num_heads
        reference_grids = (
            tuple(tuple(ref.shape[2:]) for ref in references)
            if reference_kv is None
            else ()
        )
        with torch.autocast(self.device.type, enabled=False):
            tokens = (
                video[0].permute(1, 2, 3, 0).flatten(0, 2).to(self.device, self.dtype)
            )
            x = self.patch_embed(split_sequence(tokens, self.tp_group))
            pending = []
            if self.task == "avatar":
                refs = x[:0]
                if reference_grids:
                    ref_tokens = torch.cat(
                        [ref[0].permute(1, 2, 3, 0).flatten(0, 2) for ref in references]
                    )
                    refs = self.patch_embed(
                        split_sequence(
                            ref_tokens.to(self.device, self.dtype), self.tp_group
                        )
                    )
                caption = (
                    self.c_embed(
                        split_sequence(
                            prompt.to(self.device, self.dtype), self.tp_group
                        )
                    )
                    if caption_kv is None
                    else None
                )
                cached = self.history[0]
                cached_frames = [
                    len(key) // (height * width) for key, _, _, _ in cached
                ]
                past_frames = sum(cached_frames)
                past_audio = sum(len(key) for _, _, key, _ in cached)
                audio_length = audio.shape[-1]
                audio = self.a_embed(
                    split_sequence(
                        audio[0].T.to(self.device, self.dtype), self.tp_group
                    )
                )
                pos = AvatarPositions(
                    video_rotary(
                        ((frames, height, width),),
                        past_frames,
                        head_dim,
                        self.device,
                        mode="exp",
                    ),
                    temporal_rotary(
                        past_audio,
                        audio_length,
                        head_dim // 4,
                        self.device,
                        mode="exp",
                        interpolation=self.rope_interpolate_factor,
                    ),
                    video_rotary(
                        ((past_frames, height, width),),
                        0,
                        head_dim,
                        self.device,
                        mode="exp",
                    ),
                    temporal_rotary(
                        0,
                        past_audio,
                        head_dim // 4,
                        self.device,
                        mode="exp",
                        interpolation=self.rope_interpolate_factor,
                    ),
                    (
                        video_rotary(
                            reference_grids,
                            0,
                            head_dim,
                            self.device,
                            mode="exp",
                            pinned=True,
                        )
                        if reference_grids
                        else None
                    ),
                    torch.tensor(
                        [
                            i
                            for i, shape in enumerate(reference_grids, 1)
                            for _ in range(math.prod(shape))
                        ],
                        device=self.device,
                        dtype=torch.long,
                    ),
                    tuple(math.prod(shape) for shape in reference_grids),
                    len(prompt),
                )
                for i, (block, history) in enumerate(
                    zip(self.vidu_blocks, self.history)
                ):
                    x, audio, refs, caption, current = block(
                        block.avatar,
                        x,
                        audio,
                        refs,
                        caption,
                        step,
                        pos,
                        history,
                        caption_kv=None if caption_kv is None else caption_kv[i],
                        caption_pending=caption_pending,
                        reference_kv=None if reference_kv is None else reference_kv[i],
                        reference_pending=reference_pending,
                    )
                    if save_kv:
                        pending.append((*history, current))
                if save_kv:
                    total, start, keep = past_frames + frames, 0, []
                    for i, count in enumerate((*cached_frames, frames)):
                        if total > self.cache_frames and start >= self.sink_frames:
                            total -= count
                        else:
                            keep.append(i)
                        start += count
                    pending = [tuple(history[i] for i in keep) for history in pending]
            else:
                if not self.static_conditions:
                    refs = x[:0]
                    if references:
                        ref_tokens = torch.cat(
                            [
                                ref[0].permute(1, 2, 3, 0).flatten(0, 2)
                                for ref in references
                            ]
                        )
                        refs = self.patch_embed(ref_tokens.to(self.device, self.dtype))
                    caption = self.c_embed(prompt.to(self.device, self.dtype))
                    reference_ropes = tuple(
                        video_rotary((shape,), 0, head_dim, self.device, mode="pow")
                        for shape in reference_grids
                    )
                    reference_segment = temporal_rotary(
                        2, 1, head_dim, self.device, mode="pow", dtype=self.dtype
                    )
                    conditions = []
                    for block in self.vidu_blocks:
                        refs, caption, condition = block(
                            block.prefill_editing,
                            refs,
                            caption,
                            reference_ropes,
                            reference_segment,
                        )
                        conditions.append(condition)
                    self.static_conditions = tuple(conditions)
                if source is not None:
                    tokens = (
                        source[0]
                        .permute(1, 2, 3, 0)
                        .flatten(0, 2)
                        .to(self.device, self.dtype)
                    )
                    source = self.patch_embed(split_sequence(tokens, self.tp_group))
                if editing_window is None:
                    histories = self.history
                    pos = self.editing_positions(
                        frames, height, width, len(histories[0])
                    )
                else:
                    histories, pos = editing_window.history, editing_window.positions
                cache_sink = self.chunk_index < self.sink_frames
                for i, block in enumerate(self.vidu_blocks):
                    history, condition = histories[i], self.static_conditions[i]
                    workspace = (
                        None if editing_window is None else editing_window.layers[i]
                    )

                    x, source, current = block(
                        block.editing,
                        x,
                        source,
                        step,
                        condition,
                        pos,
                        history,
                        cache_sink,
                        workspace=workspace,
                    )
                    if save_kv:
                        if workspace is not None:
                            workspace.clear()
                        pending.append(current)
            counts = sequence_counts(frames * height * width, self.tp_group)
            if self.task == "editing":
                x = gather_sequence(x, counts, self.tp_group)
            result = self.final_layer(x, step)
            if self.task == "avatar":
                result = gather_sequence(result, counts, self.tp_group)
        velocity = (
            result.float()
            .reshape(frames, height, width, -1)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .contiguous()
        )
        return velocity, tuple(pending)

    def commit_editing(self, current: tuple[EditingKV, ...]) -> None:
        pending = []
        for history, kv in zip(self.history, current, strict=True):
            updated = (*history, kv)
            if len(updated) > self.cache_frames:
                updated = (
                    updated[: self.sink_frames]
                    + updated[-(self.cache_frames - self.sink_frames) :]
                )
            pending.append(updated)
        self.history = tuple(pending)
        self.chunk_index += 1

    def editing_positions(
        self, frames: int, height: int, width: int, past_frames: int
    ) -> EditingPositions:
        head_dim = self.patch_embed[0].out_features // self.num_heads
        return EditingPositions(
            video_rotary(
                ((frames, height, width),),
                past_frames,
                head_dim,
                self.device,
                mode="pow",
            ),
            video_rotary(
                ((max(0, past_frames - self.sink_frames), height, width),),
                self.sink_frames,
                head_dim,
                self.device,
                mode="pow",
            ),
            temporal_rotary(1, 1, head_dim, self.device, mode="pow", dtype=self.dtype),
            self.sink_frames,
        )

    def prepare_caption(self, prompt: Tensor | None, mask: Tensor | None) -> Tensor:
        if prompt is None:
            raise ValueError("Prefill requires a prompt")
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        text_dim = self.c_embed.y_proj.in_features
        if prompt.ndim != 2 or prompt.shape[1] != text_dim:
            raise ValueError(
                f"prompt must have shape [L,{text_dim}] or [1,L,{text_dim}]"
            )
        if mask is not None:
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            prompt = prompt[mask.to(device=prompt.device, dtype=torch.bool)]
        if not len(prompt):
            raise ValueError("prompt must contain unmasked embeddings")
        return prompt.detach().to(self.device, self.dtype, copy=True)

    def prepare_references(
        self, refs: tuple[Tensor, ...], limit: int
    ) -> tuple[Tensor, ...]:
        minimum = 1 if self.task == "editing" else 0
        if not minimum <= len(refs) <= limit:
            raise ValueError(f"MoE {self.task} accepts {minimum} to {limit} references")
        channels = self.patch_embed[0].in_features
        for ref in refs:
            if (
                ref.ndim != 5
                or ref.shape[:3] != (1, channels, 1)
                or min(ref.shape[-2:]) < 1
            ):
                raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
        return tuple(
            ref.detach().to(self.device, torch.float32, copy=self.task == "editing")
            for ref in refs
        )

    def prepare_audio(
        self, request: ViduS3AvatarBackboneRequest, prefill: bool
    ) -> Tensor:
        features = []
        for value, channels in (
            (request.audio_ref, self.dac_channels),
            (request.speech_cond, self.speech_channels),
        ):
            if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                raise ValueError(
                    f"Avatar requires aligned DAC and Wav2Vec features shaped [1,{channels},T]"
                )
            features.append(value)
        tokens = features[0].shape[-1]
        if tokens != features[1].shape[-1]:
            raise ValueError("DAC and Wav2Vec features must have the same token length")
        count = 8 if prefill else 25
        start = 0
        if tokens != count:
            start = 0 if prefill else 8 + 25 * (self.chunk_index - 1)
            if tokens < 8 or (tokens - 8) % 25 or tokens < start + count:
                raise ValueError(
                    f"Avatar requires {count} audio tokens or a full 8+25N buffer covering this chunk"
                )
        return torch.cat(
            [
                value[..., start : start + count].to(self.device, torch.float32)
                for value in features
            ],
            dim=1,
        )
