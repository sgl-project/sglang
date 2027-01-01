# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/).
"""Vidu S3 Mini (dense INT8) backbone for Avatar and Editing."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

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
    vidu_dense_norm_quantize,
    vidu_dense_residual_and_norm,
    vidu_dense_residual_norm_quantize,
    vidu_dense_rms_affine,
    vidu_qkv_qk_rmsnorm_rope,
)
from sglang.kernels.ops.diffusion.norm.qkv_head_rmsnorm_bitexact import (
    can_use_qkv_head_rmsnorm,
    qkv_head_rmsnorm_bitexact,
)
from sglang.kernels.ops.diffusion.norm.rms_norm_scale_bitexact import (
    can_use_rms_norm_scale,
    rms_norm_scale_bitexact,
)
from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.multimodal_gen.runtime.distributed.communication_op import (
    gather_sequence,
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
    heads_to_sequence,
    sequence_to_heads,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from .layers import (
    AdaLN,
    CaptionEmbedding,
    GatedMLP,
    Int8Linear,
    TimestepEmbedding,
    ViduS3AvatarBackboneRequest,
    ViduS3BackboneBlock,
    ViduS3EditingBackboneRequest,
    graph_runner,
    graphs_enabled,
    prepare_int8_weights,
    renoise_avatar_head,
    validate_i0_renoise_t,
)

logger = init_logger(__name__)
_NORM_SCALE = BitExactFusionGate("Vidu S3 RMSNorm + scale", per_signature=True)
_QKV_NORM = BitExactFusionGate("Vidu S3 QKV head RMSNorm", per_signature=True)


class KV(NamedTuple):
    key: Tensor
    value: Tensor


class ChunkKV(NamedTuple):
    video: list[KV]
    audio: list[KV]


class Conditions(NamedTuple):
    reference: KV | None
    audio: KV
    caption: KV


class EditingConditions(NamedTuple):
    reference: KV
    caption: KV


class EditingPositions(NamedTuple):
    video: RotaryPhases
    window_video: RotaryPhases
    source_segment: RotaryPhases
    sink_chunks: int


class StepKV(NamedTuple):
    """One chunk's attention KV; only rows ``start:end`` change between steps.

    History, references and conditions are the same at every Euler step of a
    chunk, so the buffer is built once and later steps write the current
    chunk's rows in place. The other rows keep their values, so attention
    reads exactly what a fresh concatenation would give.
    """

    key: Tensor
    value: Tensor
    start: int
    end: int


def fused_ops(module: nn.Module, *tensors: Tensor | None) -> bool:
    """The lossless VIDU_S3_FUSED_OPS kernels apply (mounted per request).

    They read and write BF16 only, so every operand must be BF16: an FP32
    residual or scale would otherwise be rounded where eager promotes.
    """
    return bool(
        getattr(module, "_sgl_vidu_s3_fused_ops_enabled", False)
        and tensors[0].is_cuda
        and all(t is None or t.dtype == torch.bfloat16 for t in tensors)
    )


def concat_kv(blocks: list[KV]) -> KV:
    return KV(
        torch.cat([kv.key for kv in blocks]), torch.cat([kv.value for kv in blocks])
    )


def rotated_history(history: list[KV], phases: RotaryPhases) -> KV:
    """The history chunks as one block, its keys rotated in a single launch.

    RoPE is per token, so one rotation over the concatenated chunks gives the
    same values as one per chunk.
    """
    history = concat_kv(history)
    return KV(apply_rotary(history.key, phases), history.value)


class RMSNorm(nn.Module):
    def __init__(
        self, width: int, *, affine: bool = True, dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=dtype)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        weight = self.weight.float() if self.weight is not None else None
        return F.rms_norm(x.float(), (x.shape[-1],), weight, eps=1e-6).to(x.dtype)

    def scaled(self, x: Tensor, scale: Tensor, residual: Tensor | None = None):
        """``self(x) * scale``, plus ``residual`` when given."""

        def eager():
            out = self(x) * scale
            return out if residual is None else residual + out

        if (
            self.weight is None
            and not torch.compiler.is_compiling()
            and not (torch.is_grad_enabled() and x.requires_grad)
            and can_use_rms_norm_scale(x, scale, residual)
        ):
            return _NORM_SCALE.run(
                lambda: rms_norm_scale_bitexact(x, scale, residual),
                eager,
                sig=(x.device, x.numel() // x.shape[-1], residual is not None),
                logger=logger,
            )
        return eager()


def split_qkv(qkv: Tensor, q_norm: RMSNorm, k_norm: RMSNorm):
    """Unbind [N, H, 3, D] into normed q, normed k and a contiguous v."""

    def eager():
        q, k, v = qkv.unbind(-2)
        return q_norm(q), k_norm(k), v.contiguous()

    weights = (q_norm.weight, k_norm.weight)
    if (
        not torch.compiler.is_compiling()
        and not (
            torch.is_grad_enabled()
            and (
                qkv.requires_grad
                or any(w.requires_grad for w in weights if w is not None)
            )
        )
        and can_use_qkv_head_rmsnorm(qkv, *weights)
    ):
        return _QKV_NORM.run(
            lambda: qkv_head_rmsnorm_bitexact(qkv, *weights),
            eager,
            sig=(qkv.device, qkv.shape[0], qkv.shape[1]),
            equal=lambda out, ref: all(map(torch.equal, out, ref)),
            logger=logger,
        )
    return eager()


class DenseAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        *,
        avatar: bool,
        last: bool,
        quantized: bool,
        dtype: torch.dtype,
        cp_group=None,
        reference_embeddings: int = 0,
    ):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.attn = LocalAttention(
            self.heads,
            self.head_dim,
            compute_dtype=torch.bfloat16,
            default_attention_backend=AttentionBackendEnum.TORCH_SDPA,
            capture_dense_attention="local",
        )
        self.cp_group = cp_group
        self.local_heads = heads // (
            dist.get_world_size(cp_group) if cp_group is not None else 1
        )
        self.head_start = self.local_heads * (
            dist.get_rank(cp_group) if cp_group is not None else 0
        )
        linear = Int8Linear if quantized else nn.Linear
        self.x_qkv = linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        if avatar:
            self.a_qkv = linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        self.c_qkv = nn.Linear(hidden, 3 * hidden, bias=False, dtype=dtype)
        self.q_layernorm, self.k_layernorm = (
            RMSNorm(self.head_dim, dtype=dtype),
            RMSNorm(self.head_dim, dtype=dtype),
        )
        if avatar:
            self.a_q_layernorm, self.a_k_layernorm = (
                RMSNorm(self.head_dim, dtype=dtype),
                RMSNorm(self.head_dim, dtype=dtype),
            )
        self.c_q_layernorm, self.c_k_layernorm = (
            RMSNorm(self.head_dim, dtype=dtype),
            RMSNorm(self.head_dim, dtype=dtype),
        )
        self.x_proj = linear(hidden, hidden, bias=False, dtype=dtype)
        if avatar:
            self.a_proj = linear(hidden, hidden, bias=False, dtype=dtype)
        self.c_proj = (
            None if last else nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        )
        self.r_embed = (
            nn.Embedding(reference_embeddings, self.head_dim, dtype=dtype)
            if reference_embeddings
            else None
        )
        VIDU_S3_FUSED_OPS.mark(self)

    def _fused_qkv(
        self, qkv, phases, step_kv: StepKV, *, identity=None, raw_k: bool
    ) -> tuple[Tensor, Tensor | None]:
        """Lossless: q/k RMSNorm + RoPE (+ identity), k and v written into step_kv.

        Returns q and, when ``raw_k``, the normalized key before rotation.
        """
        rows = slice(step_kv.start, step_kv.end)
        out = vidu_qkv_qk_rmsnorm_rope(
            qkv,
            self.q_layernorm.weight,
            self.k_layernorm.weight,
            phases.cos,
            phases.sin,
            phases.widths,
            round_norm_before_rope=True,
            identity=identity,
            out_k=step_kv.key[rows],
            out_v=step_kv.value[rows],
            return_raw_k=raw_k,
        )
        return out[0], (out[3] if raw_k else None)

    def prepare_conditions(
        self,
        caption,
        audio,
        reference,
        history,
        audio_rope,
        history_rope,
        ref_rope,
        reference_ids,
        caption_counts,
        *,
        cached_caption_kv: KV | None = None,
        cached_ref_kv: KV | None = None,
    ):
        shape = (self.heads, 3, self.head_dim)
        caption_out = None
        if cached_caption_kv is not None:
            ck, cv = cached_caption_kv
            caption_kv = cached_caption_kv
        else:
            cqkv = sequence_to_heads(
                self.c_qkv(caption).unflatten(-1, shape), caption_counts, self.cp_group
            )
            cq, ck, cv = split_qkv(cqkv, self.c_q_layernorm, self.c_k_layernorm)
            caption_kv = KV(ck, cv)
            if self.c_proj is not None:
                out = self.attn(cq[None], ck[None], cv[None])[0]
                caption_out = self.c_proj(
                    heads_to_sequence(out, caption_counts, self.cp_group).flatten(1)
                )

        audio_counts = sequence_counts(audio_rope.cos.shape[0], self.cp_group)
        aqkv = sequence_to_heads(
            self.a_qkv(audio).unflatten(-1, shape), audio_counts, self.cp_group
        )
        aq, ak, av = split_qkv(aqkv, self.a_q_layernorm, self.a_k_layernorm)
        raw_audio = KV(ak, av)
        aq, ak = apply_rotary(aq, audio_rope), apply_rotary(ak, audio_rope)
        audio_kv = KV(ak, av)
        keys, values = [ak, ck], [av, cv]
        if history:
            hk, hv = (torch.cat(parts) for parts in zip(*history))
            keys.insert(0, apply_rotary(hk, history_rope))
            values.insert(0, hv)
        out = self.attn(aq[None], torch.cat(keys)[None], torch.cat(values)[None])[0]
        audio_out = self.a_proj(
            heads_to_sequence(out, audio_counts, self.cp_group).flatten(1)
        )

        reference_out = None
        if cached_ref_kv is not None:
            ref_kv = cached_ref_kv
        elif reference is not None:
            ref_counts = sequence_counts(ref_rope.cos.shape[0], self.cp_group)
            rqkv = sequence_to_heads(
                self.x_qkv(reference).unflatten(-1, shape), ref_counts, self.cp_group
            )
            rq, rk, rv = split_qkv(rqkv, self.q_layernorm, self.k_layernorm)
            rq, rk = apply_rotary(rq, ref_rope), apply_rotary(rk, ref_rope)
            if self.r_embed is not None:
                identity = self.r_embed(reference_ids).unsqueeze(1)
                rq, rk = rq + identity, rk + identity
            ref_kv = KV(rk, rv)
            out = self.attn(rq[None], rk[None], rv[None])[0]
            reference_out = self.x_proj(
                heads_to_sequence(out, ref_counts, self.cp_group).flatten(1)
            )
        else:
            ref_kv = None
        return (
            caption_out,
            audio_out,
            reference_out,
            Conditions(ref_kv, audio_kv, caption_kv),
            raw_audio,
        )

    def _avatar_step_kv(
        self, conditions: Conditions, history, history_rope, current: KV, identity
    ) -> StepKV:
        blocks = [] if conditions.reference is None else [conditions.reference]
        history_start = sum(kv.key.shape[0] for kv in blocks)
        if history:
            blocks.append(rotated_history(history, history_rope))
        history_end = sum(kv.key.shape[0] for kv in blocks)
        key, value = concat_kv(blocks + [current, conditions.audio, conditions.caption])
        if identity is not None and history:
            key[history_start:history_end] += identity
        return StepKV(key, value, history_end, history_end + current.key.shape[0])

    def forward(
        self,
        video,
        conditions: Conditions,
        history: list[KV],
        video_rope,
        history_rope,
        *,
        step_kv: StepKV | None = None,
        return_kv: bool = True,
        video_q: tuple[Tensor, Tensor, tuple[int, ...]] | None = None,
    ):
        """Attend the current chunk; returns (output, raw current KV, step KV).

        Pass the returned ``step_kv`` back on the chunk's later steps to skip
        rebuilding the history and condition rows.
        """
        counts = sequence_counts(video_rope.cos.shape[0], self.cp_group)
        if video_q is not None and self.cp_group is None:
            v_q, v_s, v_shape = video_q
            proj = self.x_qkv.forward_quantized(v_q, v_s, v_shape)
        else:
            proj = self.x_qkv(video)
        qkv = sequence_to_heads(
            proj.unflatten(-1, (self.heads, 3, self.head_dim)),
            counts,
            self.cp_group,
        )
        identity = None if self.r_embed is None else self.r_embed.weight[0]
        if fused_ops(self, qkv):
            if step_kv is None:
                empty = qkv.new_empty(qkv.shape[:2] + qkv.shape[3:])
                step_kv = self._avatar_step_kv(
                    conditions, history, history_rope, KV(empty, empty), identity
                )
            q, raw_k = self._fused_qkv(
                qkv, video_rope, step_kv, identity=identity, raw_k=return_kv
            )
            rows = slice(step_kv.start, step_kv.end)
            current = KV(raw_k, step_kv.value[rows].clone()) if return_kv else None
        else:
            q, k, v = split_qkv(qkv, self.q_layernorm, self.k_layernorm)
            current = KV(k, v)
            q, k = apply_rotary(q, video_rope), apply_rotary(k, video_rope)
            if identity is not None:
                q, k = q + identity, k + identity
            if step_kv is None:
                step_kv = self._avatar_step_kv(
                    conditions, history, history_rope, KV(k, v), identity
                )
            else:
                step_kv.key[step_kv.start : step_kv.end].copy_(k)
                step_kv.value[step_kv.start : step_kv.end].copy_(v)
        out = self.attn(q[None], step_kv.key[None], step_kv.value[None])[0]
        return (
            self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1)),
            current,
            step_kv,
        )

    def prefill_editing(self, reference, caption, reference_rope, reference_segment):
        shape = (self.heads, 3, self.head_dim)
        rq, rk, rv = split_qkv(
            self.x_qkv(reference).unflatten(-1, shape),
            self.q_layernorm,
            self.k_layernorm,
        )
        rq = apply_rotary(rq, reference_rope)
        rk = apply_rotary(rk, reference_rope)
        rq = apply_rotary(rq, reference_segment, low_precision=True)
        rk = apply_rotary(rk, reference_segment, low_precision=True)
        cq, ck, cv = split_qkv(
            self.c_qkv(caption).unflatten(-1, shape),
            self.c_q_layernorm,
            self.c_k_layernorm,
        )
        out = self.attn(rq[None], torch.cat((rk, ck))[None], torch.cat((rv, cv))[None])[
            0
        ].flatten(1)
        reference_out = self.x_proj(out)
        caption_out = None
        if self.c_proj is not None:
            out = self.attn(cq[None], ck[None], cv[None])[0].flatten(1)
            caption_out = self.c_proj(out)
        # Static prefill runs replicated full-head attention; only the cache is sharded.
        band = slice(self.head_start, self.head_start + self.local_heads)
        return (
            reference_out,
            caption_out,
            EditingConditions(
                KV(rk[:, band].contiguous(), rv[:, band].contiguous()),
                KV(ck[:, band].contiguous(), cv[:, band].contiguous()),
            ),
        )

    def forward_editing(
        self,
        target,
        source,
        conditions: EditingConditions | None,
        history: list[KV],
        pos: EditingPositions,
        *,
        cache_sink: bool,
        source_kv: KV | None,
        step_kv: StepKV | None = None,
        return_kv: bool = True,
        target_q: tuple[Tensor, Tensor, tuple[int, ...]] | None = None,
        step_kv_buf: StepKV | None = None,
    ):
        """Returns (target out, source out, current video KV, source KV, step KV).

        Pass the returned ``step_kv`` back on the window's later steps: only the
        target rows (and the source rows when the source is recomputed) change.
        """
        shape = (self.heads, 3, self.head_dim)
        counts = sequence_counts(pos.video.cos.shape[0], self.cp_group)
        if target_q is not None and self.cp_group is None:
            t_q, t_s, t_shape = target_q
            t_proj = self.x_qkv.forward_quantized(t_q, t_s, t_shape)
        else:
            t_proj = self.x_qkv(target)
        xqkv = sequence_to_heads(t_proj.unflatten(-1, shape), counts, self.cp_group)
        fused = fused_ops(self, xqkv)

        if source_kv is None:
            nqkv = sequence_to_heads(
                self.x_qkv(source).unflatten(-1, shape), counts, self.cp_group
            )
            if fused:
                nq, nk, nv = vidu_qkv_qk_rmsnorm_rope(
                    nqkv,
                    self.q_layernorm.weight,
                    self.k_layernorm.weight,
                    pos.video.cos,
                    pos.video.sin,
                    pos.video.widths,
                    round_norm_before_rope=True,
                )
            else:
                nq, nk, nv = split_qkv(nqkv, self.q_layernorm, self.k_layernorm)
                nq, nk = apply_rotary(nq, pos.video), apply_rotary(nk, pos.video)
            # R1 uses a full-head segment rotation in the activation dtype.
            nq = apply_rotary(nq, pos.source_segment, low_precision=True)
            nk = apply_rotary(nk, pos.source_segment, low_precision=True)
            source_kv = KV(nk, nv)
            source_out = self.attn(nq[None], nk[None], nv[None])[0]
            source_out = self.x_proj(
                heads_to_sequence(source_out, counts, self.cp_group).flatten(1)
            )
        else:
            source_out = None

        def build(current: KV | None) -> StepKV:
            sink, window = history[: pos.sink_chunks], history[pos.sink_chunks :]
            blocks = (
                list(sink)
                + ([rotated_history(window, pos.window_video)] if window else [])
                + [conditions.reference, conditions.caption]
            )
            start = sum(kv.key.shape[0] for kv in blocks)
            cur_len = xqkv.shape[0] if current is None else current.key.shape[0]
            end = start + cur_len
            if step_kv_buf is not None:
                torch.cat([b.key for b in blocks], dim=0, out=step_kv_buf.key[:start])
                torch.cat(
                    [b.value for b in blocks], dim=0, out=step_kv_buf.value[:start]
                )
                if current is not None:
                    step_kv_buf.key[start:end].copy_(current.key)
                    step_kv_buf.value[start:end].copy_(current.value)
                step_kv_buf.key[end:].copy_(source_kv.key)
                step_kv_buf.value[end:].copy_(source_kv.value)
                return step_kv_buf
            if current is None:
                empty = xqkv.new_empty(xqkv.shape[:2] + xqkv.shape[3:])
                current = KV(empty, empty)
            key, value = concat_kv(blocks + [current, source_kv])
            return StepKV(key, value, start, end)

        if fused:
            if step_kv is None:
                step_kv = build(None)
            elif source_out is not None:
                step_kv.key[step_kv.end :].copy_(source_kv.key)
                step_kv.value[step_kv.end :].copy_(source_kv.value)
            raw = return_kv and not cache_sink
            xq, raw_k = self._fused_qkv(xqkv, pos.video, step_kv, raw_k=raw)
            rows = slice(step_kv.start, step_kv.end)
            if not return_kv:
                current_video = None
            elif cache_sink:
                current_video = KV(
                    step_kv.key[rows].clone(), step_kv.value[rows].clone()
                )
            else:
                current_video = KV(raw_k, step_kv.value[rows].clone())
        else:
            xq, xk, xv = split_qkv(xqkv, self.q_layernorm, self.k_layernorm)
            raw_video = KV(xk, xv)
            xq, xk = apply_rotary(xq, pos.video), apply_rotary(xk, pos.video)
            if step_kv is None:
                step_kv = build(KV(xk, xv))
            else:
                step_kv.key[step_kv.start : step_kv.end].copy_(xk)
                step_kv.value[step_kv.start : step_kv.end].copy_(xv)
                if source_out is not None:
                    step_kv.key[step_kv.end :].copy_(source_kv.key)
                    step_kv.value[step_kv.end :].copy_(source_kv.value)
            # Sink positions stay fixed; rolling keys are re-rotated after eviction.
            current_video = KV(xk, xv) if cache_sink else raw_video
        out = self.attn(xq[None], step_kv.key[None], step_kv.value[None])[0]
        target_out = self.x_proj(
            heads_to_sequence(out, counts, self.cp_group).flatten(1)
        )
        return target_out, source_out, current_video, source_kv, step_kv


class DenseBlock(ViduS3BackboneBlock):
    def __init__(
        self,
        hidden: int,
        heads: int,
        ffn: int,
        *,
        avatar: bool,
        last: bool,
        quantized: bool,
        dtype: torch.dtype,
        cp_group=None,
        tp_group=None,
        reference_embeddings: int = 0,
    ):
        super().__init__()
        self.avatar = avatar
        self.self_attention = DenseAttention(
            hidden,
            heads,
            avatar=avatar,
            last=last,
            quantized=quantized,
            dtype=dtype,
            cp_group=cp_group,
            reference_embeddings=reference_embeddings,
        )
        self.x_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        if avatar:
            self.a_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.c_adamod = AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
        self.x_mlp = GatedMLP(
            hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group
        )
        if avatar:
            self.a_mlp = GatedMLP(
                hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group
            )
        self.c_mlp = (
            None
            if last
            else GatedMLP(
                hidden, ffn, quantized=quantized, dtype=dtype, tp_group=tp_group
            )
        )
        self.norm = RMSNorm(hidden, affine=False)
        VIDU_S3_FUSED_OPS.mark(self)

    def _scaled(self, x: Tensor, scale: Tensor, residual: Tensor | None = None):
        """``[residual +] norm(x) * scale``; the lossless kernel when mounted."""
        if fused_ops(self, x, scale, residual):
            return vidu_dense_rms_affine(x, scale, residual)
        return self.norm.scaled(x, scale, residual)

    def _residual_then_scaled(self, update, gate, residual, next_scale):
        """``r = residual + norm(update) * gate`` and ``norm(r) * next_scale``."""
        if fused_ops(self, update, gate, residual, next_scale):
            return vidu_dense_residual_and_norm(update, gate, residual, next_scale)
        residual = self.norm.scaled(update, gate, residual)
        return residual, self.norm.scaled(residual, next_scale)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "x_modulation",
            torch.stack([torch.cat(self.x_adamod(time), dim=0) for time in embeddings]),
            persistent=False,
        )
        if self.avatar:
            self.register_buffer(
                "a_modulation",
                torch.cat(self.a_adamod(embeddings[0]), dim=0),
                persistent=False,
            )
            self.a_adamod = None
        self.register_buffer(
            "c_modulation",
            torch.cat(self.c_adamod(embeddings[0]), dim=0),
            persistent=False,
        )
        self.x_adamod = self.c_adamod = None

    def prepare_conditions(
        self,
        caption,
        audio,
        reference,
        history,
        audio_rope,
        history_rope,
        ref_rope,
        reference_ids,
        caption_counts,
        *,
        cached_caption_kv: KV | None = None,
        cached_ref_kv: KV | None = None,
    ):
        audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
        caption_input = None
        if cached_caption_kv is None:
            cs, cg, cms, cmg = self.c_modulation.unbind(0)
            caption_input = self.norm.scaled(caption, cs)
        reference_input = None
        if cached_ref_kv is None and reference is not None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            reference_input = self.norm.scaled(reference, rs)
        cx, ax, rx, conditions, raw_audio = self.self_attention.prepare_conditions(
            caption_input,
            self._scaled(audio, audio_attn_scale),
            reference_input,
            history,
            audio_rope,
            history_rope,
            ref_rope,
            reference_ids,
            caption_counts,
            cached_caption_kv=cached_caption_kv,
            cached_ref_kv=cached_ref_kv,
        )
        if cached_caption_kv is None and self.c_mlp is not None:
            caption = self.norm.scaled(cx, cg, caption)
            caption_out = self.c_mlp(self.norm.scaled(caption, cms))
            caption = self.norm.scaled(caption_out, cmg, caption)
        audio, audio_in = self._residual_then_scaled(ax, ag, audio, ams)
        audio = self._scaled(self.a_mlp(audio_in), amg, audio)
        if cached_ref_kv is None and reference is not None:
            reference = self.norm.scaled(rx, rg, reference)
            reference_out = self.x_mlp(self.norm.scaled(reference, rms))
            reference = self.norm.scaled(reference_out, rmg, reference)
        return caption, audio, reference, conditions, raw_audio

    def forward_avatar(
        self,
        video,
        step: int,
        conditions,
        history,
        video_rope,
        history_rope,
        *,
        step_kv: StepKV | None = None,
        return_kv: bool = True,
        video_q: tuple[Tensor, Tensor, tuple[int, ...]] | None = None,
        next_video_scale: Tensor | None = None,
        next_video_q_spec: tuple[int, bool, torch.dtype] | None = None,
    ):
        scale, gate, mlp_scale, mlp_gate = self.x_modulation[step].unbind(0)
        attended, kv, step_kv = self.self_attention(
            None if video_q is not None else self._scaled(video, scale),
            conditions,
            history,
            video_rope,
            history_rope,
            step_kv=step_kv,
            return_kv=return_kv,
            video_q=video_q,
        )
        if (
            fused_ops(self, attended, gate, video, mlp_scale)
            and self.x_mlp.can_accept_prequantized()
        ):
            fc1 = self.x_mlp.linear_fc1
            video, m_q, m_s = vidu_dense_residual_norm_quantize(
                attended,
                gate,
                video,
                mlp_scale,
                group_size=fc1.group_size,
                scales_by_group=fc1.scales_by_group,
                out_dtype=fc1.weight.dtype,
            )
            mlp_out = self.x_mlp.forward_quantized(
                m_q, m_s, video.shape, dtype=video.dtype
            )
        else:
            video, video_in = self._residual_then_scaled(
                attended, gate, video, mlp_scale
            )
            mlp_out = self.x_mlp(video_in)
        if next_video_scale is not None and fused_ops(
            self, mlp_out, mlp_gate, video, next_video_scale
        ):
            if next_video_q_spec is not None:
                gs, by_grp, q_dtype = next_video_q_spec
                video, n_q, n_s = vidu_dense_residual_norm_quantize(
                    mlp_out,
                    mlp_gate,
                    video,
                    next_video_scale,
                    group_size=gs,
                    scales_by_group=by_grp,
                    out_dtype=q_dtype,
                )
                return video, kv, step_kv, (n_q, n_s, video.shape)
            video, final_in = vidu_dense_residual_and_norm(
                mlp_out, mlp_gate, video, next_video_scale
            )
            return video, kv, step_kv, final_in
        video = self._scaled(mlp_out, mlp_gate, video)
        return video, kv, step_kv

    def prefill_editing(self, reference, caption, reference_rope, reference_segment):
        rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        rx, cx, conditions = self.self_attention.prefill_editing(
            self.norm.scaled(reference, rs),
            self.norm.scaled(caption, cs),
            reference_rope,
            reference_segment,
        )
        reference = self.norm.scaled(rx, rg, reference)
        reference_out = self.x_mlp(self.norm.scaled(reference, rms))
        reference = self.norm.scaled(reference_out, rmg, reference)
        if self.c_mlp is not None:
            caption = self.norm.scaled(cx, cg, caption)
            caption_out = self.c_mlp(self.norm.scaled(caption, cms))
            caption = self.norm.scaled(caption_out, cmg, caption)
        return reference, caption, conditions

    def forward_editing(
        self,
        target,
        source,
        step: int,
        conditions,
        history,
        pos,
        *,
        cache_sink: bool,
        source_kv: KV | None,
        step_kv: StepKV | None = None,
        return_kv: bool = True,
        target_q: tuple[Tensor, Tensor, tuple[int, ...]] | None = None,
        next_target_scale: Tensor | None = None,
        next_target_q_spec: tuple[int, bool, torch.dtype] | None = None,
        step_kv_buf: StepKV | None = None,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        ns, ng, nms, nmg = self.x_modulation[0].unbind(0)
        vx, nx, video_kv, source_kv, step_kv = self.self_attention.forward_editing(
            None if target_q is not None else self._scaled(target, xs),
            self._scaled(source, ns) if source is not None else None,
            conditions,
            history,
            pos,
            cache_sink=cache_sink,
            source_kv=source_kv,
            step_kv=step_kv,
            return_kv=return_kv,
            target_q=target_q,
            step_kv_buf=step_kv_buf,
        )
        if (
            source is None
            and fused_ops(self, vx, xg, target, xms)
            and self.x_mlp.can_accept_prequantized()
        ):
            fc1 = self.x_mlp.linear_fc1
            target, m_q, m_s = vidu_dense_residual_norm_quantize(
                vx,
                xg,
                target,
                xms,
                group_size=fc1.group_size,
                scales_by_group=fc1.scales_by_group,
                out_dtype=fc1.weight.dtype,
            )
            target_out = self.x_mlp.forward_quantized(
                m_q, m_s, target.shape, dtype=target.dtype
            )
        else:
            target, target_in = self._residual_then_scaled(vx, xg, target, xms)
            if source is None:
                target_out = self.x_mlp(target_in)
            else:
                source, source_in = self._residual_then_scaled(nx, ng, source, nms)
                target_out, source_out = self.x_mlp(
                    torch.cat((target_in, source_in))
                ).split((len(target), len(source)))
                source = self._scaled(source_out, nmg, source)
        if next_target_scale is not None and fused_ops(
            self, target_out, xmg, target, next_target_scale
        ):
            if next_target_q_spec is not None:
                gs, by_grp, q_dtype = next_target_q_spec
                target, n_q, n_s = vidu_dense_residual_norm_quantize(
                    target_out,
                    xmg,
                    target,
                    next_target_scale,
                    group_size=gs,
                    scales_by_group=by_grp,
                    out_dtype=q_dtype,
                )
                return (
                    target,
                    source,
                    video_kv,
                    source_kv,
                    step_kv,
                    (n_q, n_s, target.shape),
                )
            target, final_in = vidu_dense_residual_and_norm(
                target_out, xmg, target, next_target_scale
            )
            return target, source, video_kv, source_kv, step_kv, final_in
        target = self._scaled(target_out, xmg, target)
        return target, source, video_kv, source_kv, step_kv


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int, *, dtype: torch.dtype):
        super().__init__()
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, hidden, dtype=dtype)
        )
        self.linear = nn.Linear(hidden, video_channels, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "scale",
            torch.cat([1 + self.adaln_modulation(time) for time in embeddings]),
            persistent=False,
        )
        self.adaln_modulation = None

    def forward(self, video: Tensor, step: int) -> Tensor:
        return self.linear(self.norm.scaled(video, self.scale[step]))


HEAD_AUDIO, BODY_AUDIO, BODY_FRAMES = 8, 25, 3


class ViduS3DenseBackbone(nn.Module, LayerwiseOffloadableModuleMixin):
    """S2 Mini Avatar and Editing. Checkpoint dimensions and stream options stay separate."""

    ALLOWED_GEMM_BACKENDS = frozenset({"int8", "bf16"})
    DEFAULT_GEMM_BACKEND = "int8"

    layer_names = ["vidu_blocks"]

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        gemm_backend: str | None = None,
        task: str = "avatar",
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        cp_group: dist.ProcessGroup | None = None,
        tp_group=None,
        reuse_editing_source_kv: bool = False,
        i0_renoise_t: float | None = 0.0,
        sink_clean: bool = True,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        avatar = task == "avatar"
        self.i0_renoise_t = validate_i0_renoise_t(i0_renoise_t) if avatar else 0.0
        self.sink_clean = bool(sink_clean)
        gemm_backend = (
            self.DEFAULT_GEMM_BACKEND if gemm_backend is None else gemm_backend
        )
        if gemm_backend not in self.ALLOWED_GEMM_BACKENDS:
            raise ValueError(
                f"Mini gemm_backend must be 'int8' or 'bf16', got {gemm_backend!r}"
            )
        self.task, self.gemm_backend = task, gemm_backend
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device or "cuda")
        )
        if dtype != torch.bfloat16 and not (
            isinstance(dtype, str) and dtype.lower() == "bf16"
        ):
            raise ValueError("Mini requires BF16 activations")
        self.dtype = torch.bfloat16
        if timesteps is None:
            timesteps = (0.0, 0.75, 0.953125, 1.0) if avatar else (0.0, 0.75, 1.0)
        self.timesteps = tuple(float(t) for t in timesteps)
        self.reuse_editing_source_kv = (
            reuse_editing_source_kv
            and not avatar
            and gemm_backend == "int8"
            and len(self.timesteps) > 2
        )
        if (
            len(self.timesteps) < 2
            or self.timesteps[0] != 0
            or self.timesteps[-1] != 1
            or not all(s < t for s, t in zip(self.timesteps, self.timesteps[1:]))
        ):
            raise ValueError("Euler timesteps must strictly increase from 0 to 1")
        sink_frame_num = (
            (4 if avatar else 1) if sink_frame_num is None else sink_frame_num
        )
        kv_cache_max_frames = (
            (19 if avatar else 7)
            if kv_cache_max_frames is None
            else kv_cache_max_frames
        )
        chunk_frames = BODY_FRAMES if avatar else 1
        if (
            not 1 <= sink_frame_num < kv_cache_max_frames
            or (sink_frame_num - 1) % chunk_frames
            or (kv_cache_max_frames - sink_frame_num) % chunk_frames
        ):
            raise ValueError(
                "KV cache must retain the head plus whole chunks, with a nonempty rolling window"
            )
        self.sink_chunks = 1 + (sink_frame_num - 1) // chunk_frames
        self.window_chunks = (kv_cache_max_frames - sink_frame_num) // chunk_frames

        if path is None:
            raise ValueError("Mini requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth, ffn = config["num_layers"], config["ffn_hidden_size"]
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError(
                "The network needs positive depth and a head dimension divisible by 16"
            )
        self.num_heads = heads
        cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        if heads % cp_size:
            raise ValueError("Attention heads must be divisible by the CP group size")
        self.cp_group = cp_group = cp_group if cp_size > 1 else None
        reference_embeddings = 0
        if avatar:
            self.dac_channels = config["dac_channels"]
            self.speech_channels = config["speech_channels"]
            reference_embeddings = config.get("reference_embeddings", 0)
            if reference_embeddings and reference_embeddings < 4:
                raise ValueError(
                    "Avatar identity embeddings must cover the main video and three references"
                )
            self.rope_interpolate_factor = config["rope_interpolate_factor"]
            if (
                not math.isfinite(self.rope_interpolate_factor)
                or self.rope_interpolate_factor <= 0
            ):
                raise ValueError("rope_interpolate_factor must be positive and finite")
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(config["video_channels"], hidden, dtype=self.dtype),
                RMSNorm(hidden, dtype=self.dtype),
            )
            if avatar:
                self.a_embed = nn.Sequential(
                    nn.Linear(
                        self.dac_channels + self.speech_channels,
                        hidden,
                        dtype=self.dtype,
                    ),
                    RMSNorm(hidden, dtype=self.dtype),
                )
            self.c_embed = CaptionEmbedding(
                config["text_dim"],
                hidden,
                config["caption_length"],
                dtype=self.dtype,
                buffer_dtype=self.dtype,
            )
            self.timestep_embed = TimestepEmbedding(
                hidden, fp32_silu=avatar, dtype=self.dtype
            )
            self.vidu_blocks = nn.ModuleList(
                DenseBlock(
                    hidden,
                    heads,
                    ffn,
                    avatar=avatar,
                    last=i == depth - 1,
                    quantized=gemm_backend == "int8",
                    dtype=self.dtype,
                    cp_group=cp_group,
                    tp_group=tp_group,
                    reference_embeddings=reference_embeddings,
                )
                for i in range(depth)
            )
            self.final_layer = FinalLayer(
                hidden, config["video_channels"], dtype=self.dtype
            )
        unused_checkpoint_keys = set()
        if not avatar:
            # Some Mini Editing exports retain the dormant audio branch.
            audio_parameters = (
                "a_adamod.modulate_proj.bias",
                "a_adamod.modulate_proj.weight",
                "a_mlp.linear_fc1.weight",
                "a_mlp.linear_fc1.weight_scale",
                "a_mlp.linear_fc2.weight",
                "a_mlp.linear_fc2.weight_scale",
                "self_attention.a_qkv.weight",
                "self_attention.a_qkv.weight_scale",
                "self_attention.a_proj.weight",
                "self_attention.a_proj.weight_scale",
                "self_attention.a_q_layernorm.weight",
                "self_attention.a_k_layernorm.weight",
            )
            unused_checkpoint_keys.update(
                ("a_embed.0.bias", "a_embed.0.weight", "a_embed.1.weight")
            )
            unused_checkpoint_keys.update(
                f"vidu_blocks.{index}.{name}"
                for index in range(depth)
                for name in audio_parameters
            )
        load_weights(self, self.path, unused_checkpoint_keys=unused_checkpoint_keys)
        prepare_int8_weights(self, self.device)
        # The optional renoised portrait uses one extra timestep after the schedule.
        schedule = (
            (*self.timesteps, self.i0_renoise_t)
            if self.i0_renoise_t
            else self.timesteps
        )
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(
                self.timestep_embed(
                    torch.tensor([time], dtype=self.dtype, device="cpu")
                )
                for time in schedule
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        self.eval().requires_grad_(False)
        self.reset()

    @torch.inference_mode()
    @torch.autocast("cuda", enabled=False)
    def infer(
        self,
        request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest,
        *,
        on_step: Callable[[], None] | None = None,
    ) -> Tensor:
        if self.task == "editing":
            return self.infer_editing(request, on_step=on_step)
        prefill = request.mode == "prefill"
        channels = self.patch_embed[0].in_features
        head_dim = self.patch_embed[0].out_features // self.num_heads
        pending_i0 = None if prefill else self.pending_i0_video_kv
        if prefill:
            head = request.cond_video_latent
            grid = tuple(size // 16 for size in request.resolution)
            if head is None or head.shape != (1, channels, 1, *grid) or min(grid) < 1:
                raise ValueError(
                    f"cond_video_latent must have shape [1,{channels},1,{grid[0]},{grid[1]}]"
                )
            generator = torch.Generator(device="cpu").manual_seed(request.seed)
            chunk, frames, cache = 0, 1, ()
        else:
            grid, generator = self.grid, self.generator
            if generator is None:
                raise RuntimeError("Mini Avatar requires a prefill before decode")
            chunk, frames, cache = self.chunk_index, BODY_FRAMES, self.cache
            if (
                pending_i0 is not None
                and chunk == self.sink_chunks + self.window_chunks
            ):
                # Once the window is full, the portrait sink switches to its renoised KV.
                cache = (ChunkKV(pending_i0, cache[0].audio), *cache[1:])
                pending_i0 = None

        caption = self.prepare_caption(request, prefill)
        dac, audio = self.prepare_audio(request, chunk)
        if len(request.references) > 3:
            raise ValueError("Mini accepts at most three references")
        refs, ref_grids = [], []
        for ref in request.references:
            if ref.ndim != 5 or ref.shape[:3] != (1, channels, 1):
                raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
            ref_grids.append(tuple(ref.shape[2:]))
            refs.append(ref[0, :, 0].flatten(1).T.to(self.device, self.dtype))
        ref_rope = (
            video_rotary(ref_grids, 0, head_dim, self.device, mode="exp2", pinned=True)
            if refs
            else None
        )
        reference_ids = torch.tensor(
            [
                index
                for index, shape in enumerate(ref_grids, 1)
                for _ in range(math.prod(shape))
            ],
            device=self.device,
            dtype=torch.long,
        )

        height, width = grid
        history_frames = sum(len(part.video[0].key) for part in cache) // (
            height * width
        )
        history_audio = sum(len(part.audio[0].key) for part in cache)
        history_rope = video_rotary(
            [(history_frames, height, width)], 0, head_dim, self.device, mode="exp2"
        )
        video_rope = video_rotary(
            [(frames, height, width)],
            history_frames,
            head_dim,
            self.device,
            mode="exp2",
        )
        audio_rope = temporal_rotary(
            history_audio,
            len(dac),
            head_dim // 4,
            self.device,
            mode="exp2",
            interpolation=self.rope_interpolate_factor,
        )
        audio_history_rope = temporal_rotary(
            0,
            history_audio,
            head_dim // 4,
            self.device,
            mode="exp2",
            interpolation=self.rope_interpolate_factor,
        )

        reuse_caption = (
            not prefill and request.prompt is None and self.caption_kv_cache is not None
        )
        reuse_refs = bool(
            request.cache_references
            and refs
            and not prefill
            and request.references is self.avatar_reference_inputs
            and self.avatar_reference_cache is not None
        )
        caption_counts = sequence_counts(len(caption), self.cp_group)
        caption_tokens = (
            None
            if reuse_caption
            else self.c_embed(split_sequence(caption, self.cp_group))
        )
        audio_tokens = self.a_embed(split_sequence(audio, self.cp_group))
        reference_tokens = (
            None
            if (reuse_refs or not refs)
            else self.patch_embed(split_sequence(torch.cat(refs), self.cp_group))
        )
        conditions, new_audio = [], []
        for i, block in enumerate(self.vidu_blocks):
            caption_tokens, audio_tokens, reference_tokens, condition, raw_audio = (
                block(
                    block.prepare_conditions,
                    caption_tokens,
                    audio_tokens,
                    reference_tokens,
                    [part.audio[i] for part in cache],
                    audio_rope,
                    audio_history_rope,
                    ref_rope,
                    reference_ids,
                    caption_counts,
                    cached_caption_kv=(
                        self.caption_kv_cache[i] if reuse_caption else None
                    ),
                    cached_ref_kv=(
                        self.avatar_reference_cache[i] if reuse_refs else None
                    ),
                )
            )
            conditions.append(condition)
            new_audio.append(raw_audio)
        if not reuse_caption:
            self.caption_kv_cache = [c.caption for c in conditions]
        if request.cache_references and refs:
            if not reuse_refs:
                self.avatar_reference_cache = [c.reference for c in conditions]
                self.avatar_reference_inputs = request.references
        else:
            self.avatar_reference_cache = None
            self.avatar_reference_inputs = None

        # Sink KV is clean (t=0) unless sink_clean is off. Rolling KV comes from
        # the last noisy evaluation.
        if prefill:
            head_tokens = head[0, :, 0].flatten(1).T
            video = split_sequence(
                head_tokens.to(self.device, self.dtype), self.cp_group
            )
            _, new_video = self(
                video, 0, conditions, cache, video_rope, history_rope, write=True
            )
            if self.i0_renoise_t:
                noisy = renoise_avatar_head(
                    head_tokens.to(self.device, torch.float32),
                    self.i0_renoise_t,
                    request.seed,
                ).to(self.dtype)
                _, pending_i0 = self(
                    split_sequence(noisy, self.cp_group),
                    len(self.timesteps),
                    conditions,
                    cache,
                    video_rope,
                    history_rope,
                    write=True,
                )
        else:
            video = torch.randn(
                (frames * height * width, channels),
                generator=generator,
                device="cpu",
                dtype=torch.float32,
            )
            video = video.to(self.device, self.dtype).float()
            video = split_sequence(video, self.cp_group)
            in_sink = self.sink_clean and chunk < self.sink_chunks
            # History and condition KV are the same at every step of a chunk.
            step_kv: list[StepKV] = []
            for step in range(len(self.timesteps) - 1, 0, -1):
                if on_step is not None and step < len(self.timesteps) - 1:
                    on_step()
                s, t = self.timesteps[step - 1], self.timesteps[step]
                velocity, new_video = self(
                    video.to(self.dtype),
                    step,
                    conditions,
                    cache,
                    video_rope,
                    history_rope,
                    write=not in_sink and step == 1,
                    step_kv=step_kv,
                )
                video = video + velocity * (s - t)
            video = video.to(self.dtype)
            if in_sink:
                _, new_video = self(
                    video,
                    0,
                    conditions,
                    cache,
                    video_rope,
                    history_rope,
                    write=True,
                    step_kv=step_kv,
                )

        cache = (*cache, ChunkKV(new_video, new_audio))
        if len(cache) > self.sink_chunks + self.window_chunks:
            cache = cache[: self.sink_chunks] + cache[-self.window_chunks :]
        self.cache, self.chunk_index = cache, chunk + 1
        self.pending_i0_video_kv = pending_i0
        self.grid, self.prompt, self.generator = grid, caption, generator
        video = gather_sequence(
            video,
            sequence_counts(frames * height * width, self.cp_group),
            self.cp_group,
        )
        video = (
            video.reshape(frames, height, width, channels)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .contiguous()
        )
        return video

    def infer_editing(
        self,
        request: ViduS3EditingBackboneRequest,
        *,
        on_step: Callable[[], None] | None = None,
    ) -> Tensor:
        prefill = request.mode == "prefill"
        chunk = 0 if prefill else self.chunk_index
        if not prefill and self.generator is None:
            raise RuntimeError("Mini Editing requires a prefill before decode")

        channels = self.patch_embed[0].in_features
        source = request.source_latent
        if (
            source.ndim != 5
            or source.shape[:2] != (1, channels)
            or min(source.shape[2:]) < 1
        ):
            raise ValueError(f"source_latent must have shape [1,{channels},T,h,w]")
        source_frames, height, width = source.shape[2:]
        grid = (height, width)
        if not prefill and grid != self.grid:
            raise ValueError("source_latent spatial size cannot change without reset")
        index = 0 if source_frames == 1 else chunk
        source = source[0, :, index].flatten(1).T.to(self.device, self.dtype)

        head_dim = self.patch_embed[0].out_features // self.num_heads
        if prefill:
            references = request.reference_latents
            if not 1 <= len(references) <= 2:
                raise ValueError(
                    "Mini Editing requires one or two reference latents on prefill"
                )
            ref_grids = []
            for reference in references:
                if (
                    reference.ndim != 5
                    or reference.shape[:3] != (1, channels, 1)
                    or min(reference.shape[-2:]) < 1
                ):
                    raise ValueError(f"Reference must have shape [1,{channels},1,h,w]")
                ref_grids.append(tuple(reference.shape[2:]))
            caption = self.prepare_caption(request, prefill=True)
            # Each reference starts at T=0 with its own spatial grid. Both use segment 2.
            reference_rope = video_rotary(
                ref_grids,
                0,
                head_dim,
                self.device,
                mode="pow",
                pinned=len(references) > 1,
            )
            reference_segment = temporal_rotary(
                2, 1, head_dim, self.device, mode="pow", dtype=self.dtype
            )
            generator = torch.Generator(device="cpu").manual_seed(request.seed)
            self.reset()
            reference = references[0][0, :, 0].flatten(1).T.to(self.device, self.dtype)
            if len(references) == 2:
                reference = torch.cat(
                    (
                        reference,
                        references[1][0, :, 0].flatten(1).T.to(self.device, self.dtype),
                    )
                )
            reference = self.patch_embed(reference)
            caption = self.c_embed(caption)
            conditions = []
            for block in self.vidu_blocks:
                reference, caption, condition = block(
                    block.prefill_editing,
                    reference,
                    caption,
                    reference_rope,
                    reference_segment,
                )
                conditions.append(condition)
            self.static_conditions = tuple(conditions)
        else:
            # Publish the advanced RNG together with the successful chunk's KV.
            generator = self.generator.clone_state()

        cache = self.editing_cache
        sink_count = min(self.sink_chunks, len(cache))
        source_segment = temporal_rotary(
            1, 1, head_dim, self.device, mode="pow", dtype=self.dtype
        )
        pos = EditingPositions(
            video_rotary(
                [(1, height, width)], len(cache), head_dim, self.device, mode="pow"
            ),
            video_rotary(
                [(len(cache) - sink_count, height, width)],
                sink_count,
                head_dim,
                self.device,
                mode="pow",
            ),
            source_segment,
            sink_count,
        )

        video = torch.randn(
            (height * width, channels),
            generator=generator,
            device="cpu",
            dtype=torch.float32,
        ).to(self.device)
        video, current = self.editing_denoise(
            video,
            source,
            pos,
            cache,
            cache_sink=chunk < self.sink_chunks,
            on_step=on_step,
        )
        cache = (*cache, current)
        if len(cache) > self.sink_chunks + self.window_chunks:
            cache = cache[: self.sink_chunks] + cache[-self.window_chunks :]
        self.editing_cache, self.chunk_index = cache, chunk + 1
        self.grid, self.generator = grid, generator
        return video.T.reshape(1, channels, 1, height, width).contiguous()

    def _can_cross_block_quantize(self, tensor: Tensor) -> bool:
        first = self.vidu_blocks[0]
        return (
            self.cp_group is None
            and fused_ops(first, tensor)
            and isinstance(first.self_attention.x_qkv, Int8Linear)
            and first.self_attention.x_qkv.can_accept_prequantized()
        )

    def forward(
        self,
        video,
        step: int,
        conditions,
        cache,
        video_rope,
        history_rope,
        *,
        write: bool,
        step_kv: list[StepKV] | None = None,
    ):
        """One step; ``step_kv`` (empty on the chunk's first step) collects and
        then feeds each layer's StepKV."""
        video = self.patch_embed(video)
        saved = []
        reuse = bool(step_kv)
        blocks = self.vidu_blocks
        depth = len(blocks)
        if self._can_cross_block_quantize(video):
            qkv0 = blocks[0].self_attention.x_qkv
            v_q, v_s = vidu_dense_norm_quantize(
                video,
                blocks[0].x_modulation[step, 0],
                group_size=qkv0.group_size,
                scales_by_group=qkv0.scales_by_group,
                out_dtype=qkv0.weight.dtype,
            )
            video_q: tuple[Tensor, Tensor, tuple[int, ...]] | None = (
                v_q,
                v_s,
                video.shape,
            )
            final_in = None
            for i, (block, condition) in enumerate(zip(blocks, conditions)):
                if i + 1 < depth:
                    nxt = blocks[i + 1]
                    nxt_qkv = nxt.self_attention.x_qkv
                    if (
                        isinstance(nxt_qkv, Int8Linear)
                        and nxt_qkv.can_accept_prequantized()
                    ):
                        video, kv, layer_kv, video_q = block(
                            block.forward_avatar,
                            video,
                            step,
                            condition,
                            [part.video[i] for part in cache],
                            video_rope,
                            history_rope,
                            step_kv=step_kv[i] if reuse else None,
                            return_kv=write,
                            video_q=video_q,
                            next_video_scale=nxt.x_modulation[step, 0],
                            next_video_q_spec=(
                                nxt_qkv.group_size,
                                nxt_qkv.scales_by_group,
                                nxt_qkv.weight.dtype,
                            ),
                        )
                    else:
                        video, kv, layer_kv = block(
                            block.forward_avatar,
                            video,
                            step,
                            condition,
                            [part.video[i] for part in cache],
                            video_rope,
                            history_rope,
                            step_kv=step_kv[i] if reuse else None,
                            return_kv=write,
                            video_q=video_q,
                        )
                        video_q = None
                else:
                    video, kv, layer_kv, final_in = block(
                        block.forward_avatar,
                        video,
                        step,
                        condition,
                        [part.video[i] for part in cache],
                        video_rope,
                        history_rope,
                        step_kv=step_kv[i] if reuse else None,
                        return_kv=write,
                        video_q=video_q,
                        next_video_scale=self.final_layer.scale[step],
                    )
                if step_kv is not None and not reuse:
                    step_kv.append(layer_kv)
                if write:
                    saved.append(kv)
            return self.final_layer.linear(final_in), saved

        for i, (block, condition) in enumerate(zip(blocks, conditions)):
            video, kv, layer_kv = block(
                block.forward_avatar,
                video,
                step,
                condition,
                [part.video[i] for part in cache],
                video_rope,
                history_rope,
                step_kv=step_kv[i] if reuse else None,
                return_kv=write,
            )
            if step_kv is not None and not reuse:
                step_kv.append(layer_kv)
            if write:
                saved.append(kv)
        return self.final_layer(video, step), saved

    def editing_step(
        self,
        video,
        source,
        step,
        pos,
        cache,
        *,
        cache_sink,
        write,
        source_cache,
        step_kv: list[StepKV] | None = None,
        step_kv_bufs: list[StepKV] | None = None,
    ):
        video = self.patch_embed(split_sequence(video, self.cp_group))
        reuse_step_kv = bool(step_kv)
        reuse_source = bool(source_cache)
        source = (
            None
            if reuse_source
            else self.patch_embed(split_sequence(source, self.cp_group))
        )
        saved = []
        blocks = self.vidu_blocks
        depth = len(blocks)
        if self._can_cross_block_quantize(video):
            qkv0 = blocks[0].self_attention.x_qkv
            t_q, t_s = vidu_dense_norm_quantize(
                video,
                blocks[0].x_modulation[step, 0],
                group_size=qkv0.group_size,
                scales_by_group=qkv0.scales_by_group,
                out_dtype=qkv0.weight.dtype,
            )
            target_q: tuple[Tensor, Tensor, tuple[int, ...]] | None = (
                t_q,
                t_s,
                video.shape,
            )
            final_in = None
            for i, block in enumerate(blocks):
                conditions = None if reuse_step_kv else self.static_conditions[i]
                history = [] if reuse_step_kv else [part[i] for part in cache]
                buf_i = (
                    None if (reuse_step_kv or step_kv_bufs is None) else step_kv_bufs[i]
                )
                if i + 1 < depth:
                    nxt = blocks[i + 1]
                    nxt_qkv = nxt.self_attention.x_qkv
                    if (
                        isinstance(nxt_qkv, Int8Linear)
                        and nxt_qkv.can_accept_prequantized()
                    ):
                        video, source, video_kv, source_kv, layer_kv, target_q = block(
                            block.forward_editing,
                            video,
                            source,
                            step,
                            conditions,
                            history,
                            pos,
                            cache_sink=cache_sink,
                            source_kv=source_cache[i] if reuse_source else None,
                            step_kv=step_kv[i] if reuse_step_kv else None,
                            return_kv=write,
                            target_q=target_q,
                            next_target_scale=nxt.x_modulation[step, 0],
                            next_target_q_spec=(
                                nxt_qkv.group_size,
                                nxt_qkv.scales_by_group,
                                nxt_qkv.weight.dtype,
                            ),
                            step_kv_buf=buf_i,
                        )
                    else:
                        video, source, video_kv, source_kv, layer_kv = block(
                            block.forward_editing,
                            video,
                            source,
                            step,
                            conditions,
                            history,
                            pos,
                            cache_sink=cache_sink,
                            source_kv=source_cache[i] if reuse_source else None,
                            step_kv=step_kv[i] if reuse_step_kv else None,
                            return_kv=write,
                            target_q=target_q,
                            step_kv_buf=buf_i,
                        )
                        target_q = None
                else:
                    video, source, video_kv, source_kv, layer_kv, final_in = block(
                        block.forward_editing,
                        video,
                        source,
                        step,
                        conditions,
                        history,
                        pos,
                        cache_sink=cache_sink,
                        source_kv=source_cache[i] if reuse_source else None,
                        step_kv=step_kv[i] if reuse_step_kv else None,
                        return_kv=write,
                        target_q=target_q,
                        next_target_scale=self.final_layer.scale[step],
                        step_kv_buf=buf_i,
                    )
                if source_cache is not None and not reuse_source:
                    source_cache.append(source_kv)
                if step_kv is not None and not reuse_step_kv:
                    step_kv.append(layer_kv)
                if write:
                    saved.append(video_kv)
            return self.final_layer.linear(final_in).float(), saved

        for i, block in enumerate(blocks):
            conditions = None if reuse_step_kv else self.static_conditions[i]
            history = [] if reuse_step_kv else [part[i] for part in cache]
            buf_i = None if (reuse_step_kv or step_kv_bufs is None) else step_kv_bufs[i]
            video, source, video_kv, source_kv, layer_kv = block(
                block.forward_editing,
                video,
                source,
                step,
                conditions,
                history,
                pos,
                cache_sink=cache_sink,
                source_kv=source_cache[i] if reuse_source else None,
                step_kv=step_kv[i] if reuse_step_kv else None,
                return_kv=write,
                step_kv_buf=buf_i,
            )
            if source_cache is not None and not reuse_source:
                source_cache.append(source_kv)
            if step_kv is not None and not reuse_step_kv:
                step_kv.append(layer_kv)
            if write:
                saved.append(video_kv)
        video = gather_sequence(
            video, sequence_counts(pos.video.cos.shape[0], self.cp_group), self.cp_group
        )
        return self.final_layer(video, step).float(), saved

    def _get_editing_step_kv_bufs(
        self,
        *,
        total_len: int,
        start: int,
        end: int,
        heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[tuple, list[StepKV]]:
        bufs = self.__dict__.setdefault("_vidu_s3_editing_step_kv_bufs", {})
        key = (
            len(self.vidu_blocks),
            total_len,
            start,
            end,
            heads,
            head_dim,
            str(device),
            str(dtype),
        )
        entry = bufs.get(key)
        if entry is None:
            entry = [
                StepKV(
                    torch.empty(
                        (total_len, heads, head_dim), device=device, dtype=dtype
                    ),
                    torch.empty(
                        (total_len, heads, head_dim), device=device, dtype=dtype
                    ),
                    start,
                    end,
                )
                for _ in self.vidu_blocks
            ]
            bufs[key] = entry
        return key, entry

    def _editing_reused_step_graphed(
        self,
        *,
        video,
        video_cos,
        video_sin,
        video_widths,
        step,
        cache_sink,
        write,
        buf_key,
    ):
        """Graphed replay for editing steps that reuse a fixed-address StepKV buffer."""
        step_kv = self.__dict__["_vidu_s3_editing_step_kv_bufs"][buf_key]
        pos = EditingPositions(
            RotaryPhases(video_cos, video_sin, video_widths),
            RotaryPhases(video_cos, video_sin, video_widths),
            RotaryPhases(video_cos, video_sin, video_widths),
            0,
        )
        # Non-empty sentinel list tells editing_step source KV is already inside step_kv.
        source_sentinel = [KV(sk.key[sk.end :], sk.value[sk.end :]) for sk in step_kv]
        return self.editing_step(
            video,
            None,
            step,
            pos,
            (),
            cache_sink=cache_sink,
            write=write,
            source_cache=source_sentinel,
            step_kv=step_kv,
        )

    def editing_denoise(self, video, source, pos, cache, *, cache_sink, on_step=None):
        # Source frames attend only to themselves and use modulation at t=0.
        # Keep their per-layer keys and values for this single denoising window.
        source_cache: list[KV] | None = [] if self.reuse_editing_source_kv else None
        step_kv: list[StepKV] = []
        full_window = len(cache) == self.sink_chunks + self.window_chunks
        use_step_kv_graph = (
            graphs_enabled(video.device)
            and full_window
            and self.cp_group is None
            and self.reuse_editing_source_kv
            and len(self.timesteps) > 2
            and bool(self.static_conditions)
        )
        buf_key = None
        step_kv_bufs = None
        if use_step_kv_graph:
            cond0 = self.static_conditions[0]
            hist_len = sum(part[0].key.shape[0] for part in cache)
            start = hist_len + cond0.reference.key.shape[0] + cond0.caption.key.shape[0]
            cur_len = video.shape[0]
            end = start + cur_len
            total_len = end + source.shape[0]
            buf_key, step_kv_bufs = self._get_editing_step_kv_bufs(
                total_len=total_len,
                start=start,
                end=end,
                heads=cond0.reference.key.shape[1],
                head_dim=cond0.reference.key.shape[2],
                device=video.device,
                dtype=self.dtype,
            )
        for step in range(len(self.timesteps) - 1, 0, -1):
            if on_step is not None and step < len(self.timesteps) - 1:
                on_step()
            s, t = self.timesteps[step - 1], self.timesteps[step]
            if use_step_kv_graph and step_kv:
                runner = graph_runner(
                    self, "_bcg_editing_step", self._editing_reused_step_graphed
                )
                velocity, current = runner(
                    video=video.to(self.dtype),
                    video_cos=pos.video.cos,
                    video_sin=pos.video.sin,
                    video_widths=pos.video.widths,
                    step=step,
                    cache_sink=cache_sink,
                    write=step == 1,
                    buf_key=buf_key,
                )
            else:
                velocity, current = self.editing_step(
                    video.to(self.dtype),
                    source,
                    step,
                    pos,
                    cache,
                    cache_sink=cache_sink,
                    write=step == 1,
                    source_cache=source_cache,
                    step_kv=step_kv,
                    step_kv_bufs=step_kv_bufs if not step_kv else None,
                )
            video = video + velocity * (s - t)
        return video, current

    def reset(self) -> None:
        self.cache: tuple[ChunkKV, ...] = ()
        self.editing_cache: tuple[list[KV], ...] = ()
        self.static_conditions: tuple[EditingConditions, ...] = ()
        self.caption_kv_cache: list[KV] | None = None
        self.avatar_reference_cache: list[KV | None] | None = None
        self.avatar_reference_inputs = None
        self.chunk_index = 0
        self.pending_i0_video_kv: list[KV] | None = None
        self.grid = self.prompt = self.generator = None

    def prepare_caption(
        self,
        request: ViduS3AvatarBackboneRequest | ViduS3EditingBackboneRequest,
        prefill: bool,
    ) -> Tensor:
        prompt, mask = request.prompt, request.prompt_mask
        if prompt is None:
            if not prefill and mask is None:
                return self.prompt
            raise ValueError(
                "Mini requires a prompt on prefill and whenever a mask is supplied"
            )
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        text_dim = self.c_embed.y_proj.in_features
        if prompt.ndim != 2 or prompt.shape[1] != text_dim:
            raise ValueError(
                f"Mini prompt must have shape [1,T,{text_dim}] or [T,{text_dim}]"
            )
        if mask is not None:
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            prompt = prompt[mask.to(device=prompt.device, dtype=torch.bool)]
        if not 0 < len(prompt) <= len(self.c_embed.y_embedding):
            raise ValueError(
                "Prompt length is outside the checkpoint's caption capacity"
            )
        return prompt.to(self.device, self.dtype, copy=True)

    def prepare_audio(
        self, request: ViduS3AvatarBackboneRequest, chunk: int
    ) -> tuple[Tensor, Tensor]:
        features = []
        for value, channels in (
            (request.audio_ref, self.dac_channels),
            (request.speech_cond, self.speech_channels),
        ):
            if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                raise ValueError(
                    f"Mini requires aligned DAC and Wav2Vec features shaped [1,{channels},T]"
                )
            features.append(value[0].T)
        dac, speech = features
        if len(dac) != len(speech):
            raise ValueError("DAC and Wav2Vec must be aligned to the same token grid")
        count = HEAD_AUDIO if chunk == 0 else BODY_AUDIO
        if len(dac) != count:
            start = 0 if chunk == 0 else HEAD_AUDIO + (chunk - 1) * BODY_AUDIO
            if (len(dac) - HEAD_AUDIO) % BODY_AUDIO or len(dac) < start + count:
                raise ValueError(
                    f"Chunk {chunk} needs {count} audio tokens or an aligned 8+25N timeline"
                )
            dac, speech = dac[start : start + count], speech[start : start + count]
        dac = dac.to(self.device, self.dtype)
        return dac, torch.cat((dac, speech.to(self.device, self.dtype)), dim=-1)
