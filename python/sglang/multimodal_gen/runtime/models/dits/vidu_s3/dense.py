# SPDX-License-Identifier: Apache-2.0
# Adapted from Vidu S3 (transformer/modules/dense.py).
"""Shared Dense layers with explicit Avatar and Editing attention paths."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from sglang.kernels.ops.attention.vidu_s3_rope import RotaryPhases, apply_rotary
from sglang.kernels.ops.diffusion import (
    VIDU_S3_FUSED_OPS,
    vidu_dense_residual_and_norm,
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
from sglang.multimodal_gen.runtime.distributed.vidu_s3 import (
    heads_to_sequence,
    sequence_counts,
    sequence_to_heads,
)
from sglang.multimodal_gen.runtime.layers.attention import LocalAttention
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from .layers import AdaLN, GatedMLP, ViduS3BackboneBlock, fused_rmsnorm_scale
from .quantized import Int8Linear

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


def rotary_rows(phases: RotaryPhases, start: int, count: int) -> RotaryPhases:
    if phases.cos.shape[0] == 1:
        return phases
    end = start + count
    return RotaryPhases(phases.cos[start:end], phases.sin[start:end], phases.widths)


def concat_kv(blocks: list[tuple[KV, RotaryPhases | None]]) -> KV:
    """Concatenate KV blocks along tokens, rotating the keys that carry phases.

    Rotated keys are written straight into the result, which matches rotating
    them first and concatenating after, without the intermediate copies.
    """
    first = blocks[0][0].key
    total = sum(kv.key.shape[0] for kv, _ in blocks)
    key = first.new_empty((total, *first.shape[1:]))
    start = run_start = 0
    run = []
    for kv, phases in blocks:
        count = kv.key.shape[0]
        if phases is None:
            run.append(kv.key)
        else:
            if run:
                torch.cat(run, out=key[run_start:start])
                run = []
            apply_rotary(kv.key, phases, out=key[start : start + count])
            run_start = start + count
        start += count
    if run:
        torch.cat(run, out=key[run_start:start])
    return KV(key, torch.cat([kv.value for kv, _ in blocks]))


def rotated_history(
    history: list[KV], phases: RotaryPhases
) -> list[tuple[KV, RotaryPhases]]:
    """Pair each history chunk with its rows of a table built for all of them."""
    blocks, start = [], 0
    for kv in history:
        blocks.append((kv, rotary_rows(phases, start, kv.key.shape[0])))
        start += kv.key.shape[0]
    return blocks


def history_parts(
    history: list[KV], pos: EditingPositions
) -> tuple[list[Tensor], list[Tensor]]:
    keys = [kv.key for kv in history[: pos.sink_chunks]]
    values = [kv.value for kv in history[: pos.sink_chunks]]
    window = history[pos.sink_chunks :]
    if window:
        keys.append(
            apply_rotary(torch.cat([kv.key for kv in window]), pos.window_video)
        )
        values.append(torch.cat([kv.value for kv in window]))
    return keys, values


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

        if self.weight is None and scale.dtype == x.dtype and request_allows_lossless():
            out = fused_rmsnorm_scale(x, scale, residual, round_norm=True)
            if out is not None:
                return out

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
    ):
        shape = (self.heads, 3, self.head_dim)
        cqkv = sequence_to_heads(
            self.c_qkv(caption).unflatten(-1, shape), caption_counts, self.cp_group
        )
        cq, ck, cv = split_qkv(cqkv, self.c_q_layernorm, self.c_k_layernorm)
        caption_out = None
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

        reference_out, ref_kv = None, None
        if reference is not None:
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
        return (
            caption_out,
            audio_out,
            reference_out,
            Conditions(ref_kv, audio_kv, KV(ck, cv)),
            raw_audio,
        )

    def forward(
        self,
        video,
        conditions: Conditions,
        history: list[KV],
        video_rope,
        history_rope,
        *,
        step_kv: tuple[KV | None, KV] | tuple[Tensor, Tensor, int, int] | None = None,
        return_kv: bool = True,
    ):
        counts = sequence_counts(video_rope.cos.shape[0], self.cp_group)
        qkv = sequence_to_heads(
            self.x_qkv(video).unflatten(-1, (self.heads, 3, self.head_dim)),
            counts,
            self.cp_group,
        )
        identity = None if self.r_embed is None else self.r_embed.weight[0]
        if (
            self._sgl_vidu_s3_fused_ops_enabled
            and qkv.is_cuda
            and qkv.dtype == torch.bfloat16
        ):
            t_cur, h_local, _, dim = qkv.shape
            if step_kv is None or len(step_kv) != 4:
                prefix_keys, prefix_values = [], []
                if conditions.reference is not None:
                    prefix_keys.append(conditions.reference.key)
                    prefix_values.append(conditions.reference.value)
                if history:
                    hk, hv = (torch.cat(parts) for parts in zip(*history))
                    hk = apply_rotary(hk, history_rope)
                    if identity is not None:
                        hk = hk + identity
                    prefix_keys.append(hk)
                    prefix_values.append(hv)
                n_prefix = sum(t.shape[0] for t in prefix_keys)
                n_audio = conditions.audio.key.shape[0]
                n_cap = conditions.caption.key.shape[0]
                total_kv = n_prefix + t_cur + n_audio + n_cap
                all_k = torch.empty(
                    (total_kv, h_local, dim), device=qkv.device, dtype=torch.bfloat16
                )
                all_v = torch.empty_like(all_k)
                pos = 0
                for pk, pv in zip(prefix_keys, prefix_values):
                    sz = pk.shape[0]
                    all_k[pos : pos + sz].copy_(pk)
                    all_v[pos : pos + sz].copy_(pv)
                    pos += sz
                cur_start, cur_end = n_prefix, n_prefix + t_cur
                all_k[cur_end : cur_end + n_audio].copy_(conditions.audio.key)
                all_v[cur_end : cur_end + n_audio].copy_(conditions.audio.value)
                all_k[cur_end + n_audio :].copy_(conditions.caption.key)
                all_v[cur_end + n_audio :].copy_(conditions.caption.value)
                step_kv = (all_k, all_v, cur_start, cur_end)
            else:
                all_k, all_v, cur_start, cur_end = step_kv
            if return_kv:
                q, _, _, k_raw = vidu_qkv_qk_rmsnorm_rope(
                    qkv,
                    self.q_layernorm.weight,
                    self.k_layernorm.weight,
                    video_rope.cos,
                    video_rope.sin,
                    video_rope.widths,
                    round_norm_before_rope=True,
                    identity=identity,
                    out_k=all_k[cur_start:cur_end],
                    out_v=all_v[cur_start:cur_end],
                    return_raw_k=True,
                )
                current = KV(k_raw, all_v[cur_start:cur_end].clone())
            else:
                q, _, _ = vidu_qkv_qk_rmsnorm_rope(
                    qkv,
                    self.q_layernorm.weight,
                    self.k_layernorm.weight,
                    video_rope.cos,
                    video_rope.sin,
                    video_rope.widths,
                    round_norm_before_rope=True,
                    identity=identity,
                    out_k=all_k[cur_start:cur_end],
                    out_v=all_v[cur_start:cur_end],
                    return_raw_k=False,
                )
                current = None
            out = self.attn(q[None], all_k[None], all_v[None])[0]
            return (
                self.x_proj(heads_to_sequence(out, counts, self.cp_group).flatten(1)),
                current,
                step_kv,
            )

        q, k, v = split_qkv(qkv, self.q_layernorm, self.k_layernorm)
        current = KV(k, v)
        q, k = apply_rotary(q, video_rope), apply_rotary(k, video_rope)
        if identity is not None:
            q, k = q + identity, k + identity
        if step_kv is None:
            prefix_kv = conditions.reference
            if history:
                blocks = [(prefix_kv, None)] if prefix_kv is not None else []
                start = prefix_kv.key.shape[0] if prefix_kv is not None else 0
                blocks.extend(rotated_history(history, history_rope))
                prefix_kv = concat_kv(blocks)
                if identity is not None:
                    prefix_kv.key[start:].add_(identity)
            suffix_kv = KV(
                torch.cat((conditions.audio.key, conditions.caption.key)),
                torch.cat((conditions.audio.value, conditions.caption.value)),
            )
            step_kv = (prefix_kv, suffix_kv)
        prefix_kv, suffix_kv = step_kv
        if prefix_kv is not None:
            all_k = torch.cat((prefix_kv.key, k, suffix_kv.key))
            all_v = torch.cat((prefix_kv.value, v, suffix_kv.value))
        else:
            all_k = torch.cat((k, suffix_kv.key))
            all_v = torch.cat((v, suffix_kv.value))
        out = self.attn(q[None], all_k[None], all_v[None])[0]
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
        prefix_kv: KV | tuple[Tensor, Tensor, int, int] | None = None,
        return_kv: bool = True,
    ):
        shape = (self.heads, 3, self.head_dim)
        counts = sequence_counts(pos.video.cos.shape[0], self.cp_group)
        xqkv = sequence_to_heads(
            self.x_qkv(target).unflatten(-1, shape), counts, self.cp_group
        )
        if (
            self._sgl_vidu_s3_fused_ops_enabled
            and xqkv.is_cuda
            and xqkv.dtype == torch.bfloat16
        ):
            t_cur, h_local, _, dim = xqkv.shape
            if source_kv is None:
                nqkv = sequence_to_heads(
                    self.x_qkv(source).unflatten(-1, shape), counts, self.cp_group
                )
                nq, nk, nv = vidu_qkv_qk_rmsnorm_rope(
                    nqkv,
                    self.q_layernorm.weight,
                    self.k_layernorm.weight,
                    pos.video.cos,
                    pos.video.sin,
                    pos.video.widths,
                    round_norm_before_rope=True,
                )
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

            if prefix_kv is None or len(prefix_kv) != 4:
                keys, values = history_parts(history, pos)
                keys.extend((conditions.reference.key, conditions.caption.key))
                values.extend((conditions.reference.value, conditions.caption.value))
                n_prefix = sum(t.shape[0] for t in keys)
                n_src = source_kv.key.shape[0]
                all_k = torch.empty(
                    (n_prefix + t_cur + n_src, h_local, dim),
                    device=xqkv.device,
                    dtype=torch.bfloat16,
                )
                all_v = torch.empty_like(all_k)
                off = 0
                for pk, pv in zip(keys, values):
                    sz = pk.shape[0]
                    all_k[off : off + sz].copy_(pk)
                    all_v[off : off + sz].copy_(pv)
                    off += sz
                cur_start, cur_end = n_prefix, n_prefix + t_cur
                all_k[cur_end:].copy_(source_kv.key)
                all_v[cur_end:].copy_(source_kv.value)
                prefix_kv = (all_k, all_v, cur_start, cur_end)
            else:
                all_k, all_v, cur_start, cur_end = prefix_kv
                if source_out is not None:
                    all_k[cur_end:].copy_(source_kv.key)
                    all_v[cur_end:].copy_(source_kv.value)

            need_raw_k = return_kv and not cache_sink
            if need_raw_k:
                xq, _, _, xk_raw = vidu_qkv_qk_rmsnorm_rope(
                    xqkv,
                    self.q_layernorm.weight,
                    self.k_layernorm.weight,
                    pos.video.cos,
                    pos.video.sin,
                    pos.video.widths,
                    round_norm_before_rope=True,
                    out_k=all_k[cur_start:cur_end],
                    out_v=all_v[cur_start:cur_end],
                    return_raw_k=True,
                )
                current_video = KV(xk_raw, all_v[cur_start:cur_end].clone())
            else:
                xq, _, _ = vidu_qkv_qk_rmsnorm_rope(
                    xqkv,
                    self.q_layernorm.weight,
                    self.k_layernorm.weight,
                    pos.video.cos,
                    pos.video.sin,
                    pos.video.widths,
                    round_norm_before_rope=True,
                    out_k=all_k[cur_start:cur_end],
                    out_v=all_v[cur_start:cur_end],
                    return_raw_k=False,
                )
                current_video = (
                    KV(
                        all_k[cur_start:cur_end].clone(),
                        all_v[cur_start:cur_end].clone(),
                    )
                    if return_kv
                    else None
                )
            out = self.attn(xq[None], all_k[None], all_v[None])[0]
            target_out = self.x_proj(
                heads_to_sequence(out, counts, self.cp_group).flatten(1)
            )
            return target_out, source_out, current_video, source_kv, prefix_kv

        xq, xk, xv = split_qkv(xqkv, self.q_layernorm, self.k_layernorm)
        raw_video = KV(xk, xv)
        xq, xk = apply_rotary(xq, pos.video), apply_rotary(xk, pos.video)

        if source_kv is None:
            nqkv = sequence_to_heads(
                self.x_qkv(source).unflatten(-1, shape), counts, self.cp_group
            )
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

        if prefix_kv is None:
            sink, window = history[: pos.sink_chunks], history[pos.sink_chunks :]
            blocks = [(kv, None) for kv in sink]
            blocks.extend(rotated_history(window, pos.window_video))
            blocks.extend(((conditions.reference, None), (conditions.caption, None)))
            prefix_kv = concat_kv(blocks)
        out = self.attn(
            xq[None],
            torch.cat((prefix_kv.key, xk, source_kv.key))[None],
            torch.cat((prefix_kv.value, xv, source_kv.value))[None],
        )[0]
        target_out = self.x_proj(
            heads_to_sequence(out, counts, self.cp_group).flatten(1)
        )
        # Sink positions stay fixed; rolling keys are re-rotated after eviction.
        current_video = KV(xk, xv) if cache_sink else raw_video
        return target_out, source_out, current_video, source_kv, prefix_kv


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
    ):
        cs, cg, cms, cmg = self.c_modulation.unbind(0)
        audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
        reference_input = None
        if reference is not None:
            rs, rg, rms, rmg = self.x_modulation[0].unbind(0)
            reference_input = self.norm.scaled(reference, rs)
        cx, ax, rx, conditions, raw_audio = self.self_attention.prepare_conditions(
            self.norm.scaled(caption, cs),
            self.norm.scaled(audio, audio_attn_scale),
            reference_input,
            history,
            audio_rope,
            history_rope,
            ref_rope,
            reference_ids,
            caption_counts,
        )
        if self.c_mlp is not None:
            caption = self.norm.scaled(cx, cg, caption)
            caption = self.norm.scaled(
                self.c_mlp(self.norm.scaled(caption, cms)), cmg, caption
            )
        audio = self.norm.scaled(ax, ag, audio)
        audio = self.norm.scaled(self.a_mlp(self.norm.scaled(audio, ams)), amg, audio)
        if reference is not None:
            reference = self.norm.scaled(rx, rg, reference)
            reference = self.norm.scaled(
                self.x_mlp(self.norm.scaled(reference, rms)),
                rmg,
                reference,
            )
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
        step_kv=None,
        return_kv: bool = True,
    ):
        scale, gate, mlp_scale, mlp_gate = self.x_modulation[step].unbind(0)
        if (
            self._sgl_vidu_s3_fused_ops_enabled
            and video.is_cuda
            and video.dtype == torch.bfloat16
        ):
            attended, kv, step_kv = self.self_attention(
                vidu_dense_rms_affine(video, scale),
                conditions,
                history,
                video_rope,
                history_rope,
                step_kv=step_kv,
                return_kv=return_kv,
            )
            video, mlp_in = vidu_dense_residual_and_norm(
                attended, gate, video, mlp_scale
            )
            video = vidu_dense_rms_affine(self.x_mlp(mlp_in), mlp_gate, video)
            return video, kv, step_kv
        attended, kv, step_kv = self.self_attention(
            self.norm.scaled(video, scale),
            conditions,
            history,
            video_rope,
            history_rope,
            step_kv=step_kv,
            return_kv=return_kv,
        )
        video = self.norm.scaled(attended, gate, video)
        video = self.norm.scaled(
            self.x_mlp(self.norm.scaled(video, mlp_scale)),
            mlp_gate,
            video,
        )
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
        reference = self.norm.scaled(
            self.x_mlp(self.norm.scaled(reference, rms)), rmg, reference
        )
        if self.c_mlp is not None:
            caption = self.norm.scaled(cx, cg, caption)
            caption = self.norm.scaled(
                self.c_mlp(self.norm.scaled(caption, cms)), cmg, caption
            )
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
        prefix_kv: KV | tuple[Tensor, Tensor, int, int] | None = None,
        return_kv: bool = True,
    ):
        xs, xg, xms, xmg = self.x_modulation[step].unbind(0)
        ns, ng, nms, nmg = self.x_modulation[0].unbind(0)
        if (
            self._sgl_vidu_s3_fused_ops_enabled
            and target.is_cuda
            and target.dtype == torch.bfloat16
        ):
            vx, nx, video_kv, source_kv, prefix_kv = (
                self.self_attention.forward_editing(
                    vidu_dense_rms_affine(target, xs),
                    vidu_dense_rms_affine(source, ns) if source is not None else None,
                    conditions,
                    history,
                    pos,
                    cache_sink=cache_sink,
                    source_kv=source_kv,
                    prefix_kv=prefix_kv,
                    return_kv=return_kv,
                )
            )
            target, target_in = vidu_dense_residual_and_norm(vx, xg, target, xms)
            if source is None:
                target_out = self.x_mlp(target_in)
            else:
                source, source_in = vidu_dense_residual_and_norm(nx, ng, source, nms)
                target_out, source_out = self.x_mlp(
                    torch.cat((target_in, source_in))
                ).split((len(target), len(source)))
                source = vidu_dense_rms_affine(source_out, nmg, source)
            target = vidu_dense_rms_affine(target_out, xmg, target)
            return target, source, video_kv, source_kv, prefix_kv
        vx, nx, video_kv, source_kv, prefix_kv = self.self_attention.forward_editing(
            self.norm.scaled(target, xs),
            self.norm.scaled(source, ns) if source is not None else None,
            conditions,
            history,
            pos,
            cache_sink=cache_sink,
            source_kv=source_kv,
            prefix_kv=prefix_kv,
            return_kv=return_kv,
        )
        target = self.norm.scaled(vx, xg, target)
        target_in = self.norm.scaled(target, xms)
        if source is None:
            target_out = self.x_mlp(target_in)
        else:
            source = self.norm.scaled(nx, ng, source)
            source_in = self.norm.scaled(source, nms)
            target_out, source_out = self.x_mlp(
                torch.cat((target_in, source_in))
            ).split((len(target), len(source)))
            source = self.norm.scaled(source_out, nmg, source)
        target = self.norm.scaled(target_out, xmg, target)
        return target, source, video_kv, source_kv, prefix_kv


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int, *, dtype: torch.dtype):
        super().__init__()
        self.adaln_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, hidden, dtype=dtype)
        )
        self.linear = nn.Linear(hidden, video_channels, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False)
        VIDU_S3_FUSED_OPS.mark(self)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "scale",
            torch.cat([1 + self.adaln_modulation(time) for time in embeddings]),
            persistent=False,
        )
        self.adaln_modulation = None

    def forward(self, video: Tensor, step: int) -> Tensor:
        return self.linear(self.norm.scaled(video, self.scale[step]))
