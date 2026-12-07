# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/modules/moe.py).
"""MoE attention, routing and transformer blocks."""

from __future__ import annotations

from typing import NamedTuple, TypedDict

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from sglang.kernels.ops.attention.vidu_s3_rope import RotaryPhases, apply_rotary
from sglang.kernels.ops.diffusion import (
    VIDU_S3_FUSED_OPS,
    vidu_dense_residual_and_norm,
    vidu_dense_rms_affine,
)
from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.kernels.ops.moe.shuffle_weighted_sum import shuffle_weighted_sum
from sglang.kernels.ops.moe.vidu_s3_moe import (
    ExpertRouting,
    dispatch,
)
from sglang.multimodal_gen.runtime.distributed.vidu_s3 import (
    gather_heads,
    gather_sequence,
    heads_to_sequence,
    reduce_scatter_sequence,
    sequence_counts,
)
from sglang.multimodal_gen.runtime.layers.attention import LocalAttention
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from .layers import AdaLN, ViduS3BackboneBlock
from .quantized import GroupedW4A8Linear, W4A8Linear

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
        out = self.linear_fc2(F.gelu(self.linear_fc1(x)))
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
        use_fused = (
            self._sgl_vidu_s3_fused_ops_enabled
            and video.is_cuda
            and video.dtype == torch.bfloat16
        )
        ref_input = refs
        if pos.references is not None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            ref_input = (
                vidu_dense_rms_affine(refs, rs) if use_fused else self.norm(refs) * rs
            )
        if use_fused:
            vx, ax, rx, cx, current = self.self_attention.avatar(
                vidu_dense_rms_affine(video, xs),
                vidu_dense_rms_affine(audio, audio_attn_scale),
                ref_input,
                vidu_dense_rms_affine(caption, cs) if caption_kv is None else None,
                pos,
                history,
                caption_kv=caption_kv,
                caption_pending=caption_pending,
                reference_kv=reference_kv,
                reference_pending=reference_pending,
            )
            if rx is not None:
                refs, ref_in = vidu_dense_residual_and_norm(rx, rg, refs, rms)
                counts = sequence_counts(sum(pos.reference_sizes), self.tp_group)
                refs = vidu_dense_rms_affine(self.x_mlp(ref_in, counts), rmg, refs)
            video, video_in = vidu_dense_residual_and_norm(vx, xg, video, xms)
            counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
            video = vidu_dense_rms_affine(self.x_mlp(video_in, counts), xmg, video)
            audio, audio_in = vidu_dense_residual_and_norm(ax, ag, audio, ams)
            counts = sequence_counts(pos.audio.cos.shape[0], self.tp_group)
            audio = vidu_dense_rms_affine(self.a_mlp(audio_in, counts), amg, audio)
            if not self.last and caption_kv is None:
                caption, cap_in = vidu_dense_residual_and_norm(cx, cg, caption, cms)
                counts = sequence_counts(pos.caption_tokens, self.tp_group)
                caption = vidu_dense_rms_affine(
                    self.c_mlp(cap_in, counts), cmg, caption
                )
            return video, audio, refs, caption, current
        vx, ax, rx, cx, current = self.self_attention.avatar(
            self.norm(video) * xs,
            self.norm(audio) * audio_attn_scale,
            ref_input,
            self.norm(caption) * cs if caption_kv is None else None,
            pos,
            history,
            caption_kv=caption_kv,
            caption_pending=caption_pending,
            reference_kv=reference_kv,
            reference_pending=reference_pending,
        )
        if rx is not None:
            refs = refs + self.norm(rx) * rg
            counts = sequence_counts(sum(pos.reference_sizes), self.tp_group)
            refs = refs + self.norm(self.x_mlp(self.norm(refs) * rms, counts)) * rmg
        video = video + self.norm(vx) * xg
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        video = video + self.norm(self.x_mlp(self.norm(video) * xms, counts)) * xmg
        audio = audio + self.norm(ax) * ag
        counts = sequence_counts(pos.audio.cos.shape[0], self.tp_group)
        audio = audio + self.norm(self.a_mlp(self.norm(audio) * ams, counts)) * amg
        if not self.last and caption_kv is None:
            caption = caption + self.norm(cx) * cg
            counts = sequence_counts(pos.caption_tokens, self.tp_group)
            caption = (
                caption + self.norm(self.c_mlp(self.norm(caption) * cms, counts)) * cmg
            )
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
        if (
            self._sgl_vidu_s3_fused_ops_enabled
            and video.is_cuda
            and video.dtype == torch.bfloat16
        ):
            vx, sx, current = self.self_attention.editing(
                vidu_dense_rms_affine(video, xs),
                vidu_dense_rms_affine(source, ss) if source is not None else None,
                conditions,
                pos,
                history,
                cache_sink,
                workspace=workspace,
            )
            counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
            video, x_in = vidu_dense_residual_and_norm(vx, xg, video, xms)
            if self.last:
                video = vidu_dense_rms_affine(self.x_mlp(x_in, counts), xmg, video)
            elif source is None:
                x_out = (
                    self.x_mlp.editing_targets(x_in, counts)
                    if isinstance(self.x_mlp, MoE)
                    else self.x_mlp(x_in)
                )
                video = vidu_dense_rms_affine(x_out, xmg, video)
            else:
                source, s_in = vidu_dense_residual_and_norm(sx, sg, source, sms)
                paired_counts = tuple(2 * count for count in counts)
                x_out, s_out = self.x_mlp(torch.cat((x_in, s_in)), paired_counts).split(
                    (len(video), len(source))
                )
                video = vidu_dense_rms_affine(x_out, xmg, video)
                source = vidu_dense_rms_affine(s_out, smg, source)
            return video, source, current
        vx, sx, current = self.self_attention.editing(
            self.norm(video) * xs,
            self.norm(source) * ss if source is not None else None,
            conditions,
            pos,
            history,
            cache_sink,
            workspace=workspace,
        )
        counts = sequence_counts(pos.video.cos.shape[0], self.tp_group)
        video = video + self.norm(vx) * xg
        if self.last:
            video = video + self.norm(self.x_mlp(self.norm(video) * xms, counts)) * xmg
        elif source is None:
            x_in = self.norm(video) * xms
            x_out = (
                self.x_mlp.editing_targets(x_in, counts)
                if isinstance(self.x_mlp, MoE)
                else self.x_mlp(x_in)
            )
            video = video + self.norm(x_out) * xmg
        else:
            source = source + self.norm(sx) * sg
            x_in, s_in = self.norm(video) * xms, self.norm(source) * sms
            paired_counts = tuple(2 * count for count in counts)
            x_out, s_out = self.x_mlp(torch.cat((x_in, s_in)), paired_counts).split(
                (len(video), len(source))
            )
            video = video + self.norm(x_out) * xmg
            source = source + self.norm(s_out) * smg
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
