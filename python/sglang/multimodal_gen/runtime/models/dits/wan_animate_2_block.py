# SPDX-License-Identifier: Apache-2.0
#
# Wan-Animate-2 DiT block: in-context self-attention over [gen tokens, then cached
# reference-video K/V], its RoPE / Ulysses helpers, and the per-clip _InContextLayout
# geometry.
# Names kept from the reference implementation: the forward_ref / forward_gen methods and the
# kv_cache_mode values "ref" / "gen"; there "ref" means the reference video (the motion source), not the reference image.
from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache, partial
from typing import Any, Literal

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from sglang.multimodal_gen.runtime.distributed import (
    get_sp_world_size,
)
from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
    _usp_input_all_to_all_qkv as _sp_gather_qkv,
)
from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
    _usp_output_all_to_all,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformerBlock
from sglang.multimodal_gen.runtime.platforms import current_platform

# Eager flex_attention materializes the full [Q, KV] scores over the padded [gen | reference-video]
# sequence (tens of GiB at video resolution); compiled, it is one fused kernel.
_flex_attention_compiled = torch.compile(
    flex_attention,
    dynamic=False,
    mode="max-autotune",
    fullgraph=True,
    backend="inductor",
)


def _apply_rope_interleaved(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Interleaved (GPT-J style) RoPE, identical to ``_apply_rotary_emb(is_neox_style=False)``;
    ``x`` is ``[B, S, H, D]``, ``cos`` / ``sin`` are ``[S, D//2]`` fp32."""
    cos = cos[None, :, None, :]  # [1, S, 1, D//2]
    sin = sin[None, :, None, :]
    x1 = x[..., 0::2].float()
    x2 = x[..., 1::2].float()
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    out = torch.stack([o1, o2], dim=-1).flatten(-2)
    return out.type_as(x)


def _apply_qk_rope_fast(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cos_sin_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply interleaved RoPE to Q and K [B, S, H, D], using FlashInfer when eligible."""
    if (
        query.is_cuda
        and key.is_cuda
        and query.shape == key.shape
        and query.dtype in (torch.bfloat16, torch.float16)
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
        and current_platform.is_cuda()
        and request_allows_lossless()
        and not torch.compiler.is_compiling()
    ):
        try:
            from flashinfer import apply_rope_with_cos_sin_cache_inplace
        except (ImportError, OSError):
            pass
        else:
            bs, seq_len, num_heads, head_dim = query.shape
            cache = (
                cos_sin_cache
                if cos_sin_cache is not None
                else torch.cat([cos, sin], dim=-1).contiguous()
            )
            q_flat = query.reshape(bs * seq_len, num_heads * head_dim).clone()
            k_flat = key.reshape(bs * seq_len, num_heads * head_dim).clone()
            pos = torch.arange(seq_len, device=query.device, dtype=torch.long)
            if bs > 1:
                pos = pos.repeat(bs)
            apply_rope_with_cos_sin_cache_inplace(
                pos, q_flat, k_flat, head_dim, cache, is_neox=False
            )
            return q_flat.view(bs, seq_len, num_heads, head_dim), k_flat.view(
                bs, seq_len, num_heads, head_dim
            )
    return (
        _apply_rope_interleaved(query, cos, sin),
        _apply_rope_interleaved(key, cos, sin),
    )


def _score_mod_impl(
    score: torch.Tensor,
    b_idx: torch.Tensor,
    h_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    hw: int,
    log_scale: float,
) -> torch.Tensor:
    # Biases the keys of generation frame 1, [hw, 2*hw) in the padded layout, exactly as the
    # official Wan-Animate-2 code does; non-zero only when the checkpoint config sets log_scale.
    condition = (kv_idx >= hw) & (kv_idx < 2 * hw)
    return torch.where(condition, score + log_scale, score)


@lru_cache(maxsize=None)
def _make_score_mod(hw: int, log_scale: float) -> Callable[..., torch.Tensor]:
    # Stable object identity per (hw, log_scale): compiled flex_attention guards on the
    # score_mod object, so a fresh closure per call would recompile every clip.
    return partial(_score_mod_impl, hw=hw, log_scale=log_scale)


def _sp_scatter_out(attn_output: torch.Tensor) -> torch.Tensor:
    """Ulysses output a2a: [B, S_full, N_local, C] -> [B, S_local, N_tp, C]."""
    return _usp_output_all_to_all(attn_output, head_dim=2)


def _reference_video_key_mask(
    *, batch_size: int, seq_len: int, num_valid: int, device: torch.device
) -> torch.Tensor:
    """``[B, S]`` bool key mask: True for the leading ``num_valid`` reference-video tokens."""
    key_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
    key_mask[:, :num_valid] = True
    return key_mask


def _pad_reference_video_kv(x: torch.Tensor, layout: _InContextLayout) -> torch.Tensor:
    """``[B, S_reference_video, H, D]`` -> this clip's reference frames in the zero-padded
    per-frame-slot layout ``[B, reference_video_f * max_tokens_per_frame, H, D]`` that
    _in_context_attention consumes, so the reference half of the flex K/V is one contiguous
    copy per call. Sized to this clip, not the full clip, so a short clip's cache stays small."""
    batch_size, _, num_heads, head_dim = x.shape
    f = layout.reference_video_f
    tokens_per_frame = layout.reference_video_tokens_per_frame
    slot = layout.max_tokens_per_frame
    out = x.new_zeros(batch_size, f * slot, num_heads, head_dim)
    out.view(batch_size, f, slot, num_heads, head_dim)[:, :, :tokens_per_frame] = x[
        :, : f * tokens_per_frame
    ].view(batch_size, f, tokens_per_frame, num_heads, head_dim)
    return out


def _quantize_fp8_per_token_head(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 e4m3 with one fp32 scale per (batch, token, head): ``x ~= q * scale``, ``scale``
    is ``[B, S, H, 1]``. All-zero rows (slot / SP padding) get scale 1 and stay exactly zero."""
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    x = x.float()
    amax = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / fp8_max, torch.ones_like(amax))
    q = (x / scale).clamp_(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q, scale


def _split_attention_is_exact(q: torch.Tensor, layout: _InContextLayout) -> bool:
    """Whether _split_in_context_attention reproduces the flex path exactly: generation and
    reference frames both fill the slot, so the only zero-padded keys flex attends are the
    missing frames of a short clip, which the split adds back as a softmax term. Grids that
    differ by a row keep the flex path."""
    return (
        q.is_cuda
        and q.shape[0] == 1
        and current_platform.is_hopper()
        and layout.generation_video_f >= 2
        and layout.generation_video_tokens_per_frame == layout.max_tokens_per_frame
        and layout.reference_video_tokens_per_frame == layout.max_tokens_per_frame
        and layout.reference_video_f == layout.generation_video_f - 1
    )


class WanAnimate2TransformerBlock(WanTransformerBlock):
    """Wan block with the Wan-Animate-2 in-context self-attention.

    No new parameters: forward_ref / forward_gen reuse the inherited modules and only
    route the self-attention differently.
    """

    def __init__(self, *args: Any, log_scale: float = 0.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.use_offline_qk_rotation:
            raise ValueError(
                "Wan-Animate-2 blocks do not apply the offline Q/K rotation that "
                "is required by this checkpoint."
            )
        # Additive score bias on the keys of generation frame 1 (_score_mod_impl); 0.0 skips it.
        self.log_scale = log_scale

    def _modulate(
        self, timestep_modulation: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """14B modulation split of ``timestep_modulation`` ``[B, 6, C]`` into six ``[B, 1, C]`` fp32 chunks; mirrors wanvideo.py."""
        assert timestep_modulation.dim() == 3, (
            "WanAnimate2TransformerBlock expects the 14B timestep modulation [B, 6, inner]; the ti2v "
            "seq-len modulation path is not used by Wan-Animate-2."
        )
        e = self.scale_shift_table + timestep_modulation.float()
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = e.chunk(
            6, dim=1
        )
        return shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa

    def forward(
        self, *, kv_cache_mode: Literal["ref", "gen"], **kwargs: Any
    ) -> torch.Tensor:
        """Dispatch to forward_ref / forward_gen through ``nn.Module.__call__`` so the
        layerwise-offload module hooks fire for both passes; keyword arguments only."""
        if kv_cache_mode == "ref":
            return self.forward_ref(**kwargs)
        if kv_cache_mode == "gen":
            return self.forward_gen(**kwargs)
        raise ValueError(
            f"WanAnimate2TransformerBlock: unknown kv_cache_mode {kv_cache_mode!r} "
            "(expected 'ref' or 'gen')."
        )

    def forward_ref(
        self,
        *,
        hidden_states: torch.Tensor,  # [B, S_reference_video, C] reference-video latent stream
        encoder_hidden_states: torch.Tensor,  # [B, 257 + L, C] reference-video context (CLIP tokens, then text)
        timestep_modulation: torch.Tensor,  # [B, 6, C], reference-video timestep forced to 1
        reference_video_rope_cos: torch.Tensor,  # reference-video RoPE cos [reference_video_num_tokens, D//2]
        reference_video_rope_sin: torch.Tensor,
        reference_video_num_tokens: int,  # reference_video_f * reference_video_h * reference_video_w (valid reference-video tokens)
        index: int,
        k_cache: dict[int, torch.Tensor],
        v_cache: dict[int, torch.Tensor],
        # [B, S_reference_video] key mask for the SP tail padding, built once per clip by the
        # caller; None when the gathered sequence has no padding.
        reference_video_key_mask: torch.Tensor | None = None,
        reference_video_rope_cos_sin: torch.Tensor | None = None,
        ffn_residual: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer_ffn_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Cache this block's rotated reference-video K and V, then run the reference-video self-attention
        (reference-video RoPE, pad keys masked) and return the updated reference-video stream."""
        orig_dtype = hidden_states.dtype
        shift, scale, gate, c_shift, c_scale, c_gate = self._modulate(
            timestep_modulation
        )

        if ffn_residual is None:
            norm_hidden_states = self.norm1(hidden_states, shift, scale)
        else:
            ff_output, ff_gate = ffn_residual
            norm_hidden_states, hidden_states = self.ffn_residual_norm1(
                hidden_states, ff_output, ff_gate, shift, scale
            )

        sp_size = get_sp_world_size()
        fuse_rope_in_qkv = (
            sp_size == 1
            and reference_video_rope_cos_sin is not None
            and norm_hidden_states.shape[1] == reference_video_num_tokens
        )
        if fuse_rope_in_qkv:
            query, key, value, roped = self._qkv_rope(
                norm_hidden_states, self.local_num_heads, reference_video_rope_cos_sin
            )
        else:
            query, key, value = self._qkv(norm_hidden_states, self.local_num_heads)
            roped = False

        # Ulysses SP: gather the full reference-video sequence / shard heads before caching, so the
        # cache matches forward_gen's post-a2a layout.
        if sp_size > 1:
            query, key, value = _sp_gather_qkv(query, key, value)

        # Reference-video self-attention. Under SP, S_reference_video is the gathered
        # (tail-padded) length: RoPE the valid slice and mask the pad keys. Without padding the
        # whole sequence is valid and no mask is passed: USPAttention serves a dense key mask
        # through SDPA instead of the configured backend.
        reference_video_seq_len = query.shape[1]
        if reference_video_seq_len == reference_video_num_tokens:
            if roped:
                q_roped, k_roped = query, key
            else:
                q_roped, k_roped = _apply_qk_rope_fast(
                    query,
                    key,
                    reference_video_rope_cos,
                    reference_video_rope_sin,
                    reference_video_rope_cos_sin,
                )
            key_mask = None
        else:
            q_roped = query.clone()
            k_roped = key.clone()
            q_valid, k_valid = _apply_qk_rope_fast(
                query[:, :reference_video_num_tokens],
                key[:, :reference_video_num_tokens],
                reference_video_rope_cos,
                reference_video_rope_sin,
                reference_video_rope_cos_sin,
            )
            q_roped[:, :reference_video_num_tokens] = q_valid
            k_roped[:, :reference_video_num_tokens] = k_valid
            key_mask = reference_video_key_mask
            if key_mask is None:
                key_mask = _reference_video_key_mask(
                    batch_size=hidden_states.shape[0],
                    seq_len=reference_video_seq_len,
                    num_valid=reference_video_num_tokens,
                    device=hidden_states.device,
                )
        # Reference positions are invariant within a clip. Keep the rotated key in the
        # original cache storage; SP's value can share the gathered QKV allocation.
        k_cache[index] = k_roped if k_roped is key else key.copy_(k_roped)
        v_cache[index] = value
        if sp_size > 1:
            # q/k/v are already gathered: skip USPAttention's own a2a, then scatter back.
            attn_output = self.attn1(
                q_roped,
                k_roped,
                value,
                attn_mask=key_mask,
                skip_sequence_parallel_override=True,
            )
            attn_output = _sp_scatter_out(attn_output)
        else:
            attn_output = self.attn1(q_roped, k_roped, value, attn_mask=key_mask)
        attn_output = attn_output.flatten(2)

        if defer_ffn_residual:
            return self._cross_and_ffn(
                hidden_states,
                attn_output,
                encoder_hidden_states,
                gate,
                c_shift,
                c_scale,
                c_gate,
                orig_dtype,
                defer_ffn_residual=True,
            )
        return self._cross_and_ffn(
            hidden_states,
            attn_output,
            encoder_hidden_states,
            gate,
            c_shift,
            c_scale,
            c_gate,
            orig_dtype,
        )

    def forward_gen(
        self,
        *,
        hidden_states: torch.Tensor,  # [B, seq_len, C] gen stream (padded)
        encoder_hidden_states: torch.Tensor,  # [B, 257 + L, C] gen context (CLIP tokens, then text)
        timestep_modulation: torch.Tensor,  # [B, 6, C]
        gen_cos: torch.Tensor,  # gen-RoPE cos [generation_video_num_tokens, D//2]
        gen_sin: torch.Tensor,
        block_mask: BlockMask
        | None,  # per full-length clip grid (None when split FA3 applies)
        layout: _InContextLayout,
        index: int,
        k_cache: dict[int, torch.Tensor],
        v_cache: dict[int, torch.Tensor],
        # Per-(token, head) fp32 scales when the reference K/V cache is stored in FP8.
        k_scale_cache: dict[int, torch.Tensor] | None = None,
        v_scale_cache: dict[int, torch.Tensor] | None = None,
        gen_rope_cos_sin: torch.Tensor | None = None,
        ffn_residual: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer_ffn_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """One generation block with in-context masked self-attention over
        [gen tokens, then cached reference-video]."""
        orig_dtype = hidden_states.dtype
        shift, scale, gate, c_shift, c_scale, c_gate = self._modulate(
            timestep_modulation
        )

        if ffn_residual is None:
            norm_hidden_states = self.norm1(hidden_states, shift, scale)
        else:
            ff_output, ff_gate = ffn_residual
            norm_hidden_states, hidden_states = self.ffn_residual_norm1(
                hidden_states, ff_output, ff_gate, shift, scale
            )

        sp_size = get_sp_world_size()
        num_generation_tokens = layout.generation_video_num_tokens
        fuse_rope_in_qkv = (
            sp_size == 1
            and gen_rope_cos_sin is not None
            and norm_hidden_states.shape[1] == num_generation_tokens
        )
        if fuse_rope_in_qkv:
            query, key, value, roped = self._qkv_rope(
                norm_hidden_states, self.local_num_heads, gen_rope_cos_sin
            )
        else:
            query, key, value = self._qkv(norm_hidden_states, self.local_num_heads)
            roped = False

        # Ulysses SP: gather the full gen sequence / shard heads. The cached reference-video K/V are
        # already in this layout.
        if sp_size > 1:
            query, key, value = _sp_gather_qkv(query, key, value)

        # gen-RoPE on the valid gen tokens only (padding kept unrotated).
        if roped and query.shape[1] == num_generation_tokens:
            q_roped, k_roped = query, key
        else:
            q_roped, k_roped = _apply_qk_rope_fast(
                query[:, :num_generation_tokens],
                key[:, :num_generation_tokens],
                gen_cos,
                gen_sin,
                gen_rope_cos_sin,
            )
            if query.shape[1] != num_generation_tokens:
                q_roped = torch.cat([q_roped, query[:, num_generation_tokens:]], dim=1)
                k_roped = torch.cat([k_roped, key[:, num_generation_tokens:]], dim=1)

        # Reference-video K is already rotated by forward_ref, including SP tail padding.
        reference_video_k = k_cache[index]
        reference_video_v = v_cache[index]

        attn_output = self._in_context_attention(
            q_roped,
            k_roped,
            value,
            reference_video_k,
            reference_video_v,
            block_mask,
            layout,
            k_scale_cache[index] if k_scale_cache is not None else None,
            v_scale_cache[index] if v_scale_cache is not None else None,
        )
        if sp_size > 1:
            # scatter the sequence back / gather heads.
            attn_output = _sp_scatter_out(attn_output)
        attn_output = attn_output.flatten(2)

        if defer_ffn_residual:
            return self._cross_and_ffn(
                hidden_states,
                attn_output,
                encoder_hidden_states,
                gate,
                c_shift,
                c_scale,
                c_gate,
                orig_dtype,
                defer_ffn_residual=True,
            )
        return self._cross_and_ffn(
            hidden_states,
            attn_output,
            encoder_hidden_states,
            gate,
            c_shift,
            c_scale,
            c_gate,
            orig_dtype,
        )

    def _in_context_attention(
        self,
        q: torch.Tensor,  # [B, seq_len, H, D] (gen-RoPE'd)
        k: torch.Tensor,  # [B, seq_len, H, D] (gen-RoPE'd)
        v: torch.Tensor,  # [B, seq_len, H, D]
        # [B, reference_video_f * max_tokens_per_frame, H, D] (reference-video RoPE'd), in the zero-padded
        # slot layout of _pad_reference_video_kv; FP8 when the scales are given.
        reference_video_k: torch.Tensor,
        reference_video_v: torch.Tensor,
        block_mask: BlockMask,
        layout: _InContextLayout,
        # [B, reference_video_f * max_tokens_per_frame, H, 1] fp32 when the reference K/V are FP8.
        reference_video_k_scale: torch.Tensor | None = None,
        reference_video_v_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build the padded [gen | reference-video] layout and run compiled flex_attention.

        The block-mask / score_mod are over sequence positions only, so TP composes
        trivially, and under Ulysses SP the callers hand in the full sequence with sharded
        heads, so the layout and mask are identical to sp=1."""
        batch_size, _, num_heads, head_dim = q.shape
        device, dtype = q.device, q.dtype
        padded_generation_video_len = layout.padded_generation_video_len
        padded_kv_len = layout.padded_kv_len

        q_padding = q[:, layout.generation_video_num_tokens :]
        if _split_attention_is_exact(q, layout):
            attn_output_valid = self._split_in_context_attention(
                q,
                k,
                v,
                reference_video_k,
                reference_video_v,
                layout,
                reference_video_k_scale,
                reference_video_v_scale,
            )
            if q_padding.shape[1] == 0:
                return attn_output_valid
            return torch.cat([attn_output_valid, q_padding], dim=1)

        q_padded = torch.zeros(
            batch_size,
            padded_generation_video_len,
            num_heads,
            head_dim,
            device=device,
            dtype=dtype,
        )
        # The reference half is overwritten whole below; only the generation half needs zeros.
        k_padded = torch.empty(
            batch_size, padded_kv_len, num_heads, head_dim, device=device, dtype=dtype
        )
        v_padded = torch.empty(
            batch_size, padded_kv_len, num_heads, head_dim, device=device, dtype=dtype
        )
        k_padded[:, :padded_generation_video_len].zero_()
        v_padded[:, :padded_generation_video_len].zero_()

        num_latent_frames = layout.generation_video_f
        latent_hw = layout.generation_video_tokens_per_frame
        q_valid = q[:, : layout.generation_video_num_tokens].view(
            batch_size, num_latent_frames, latent_hw, num_heads, head_dim
        )
        k_valid = k[:, : layout.generation_video_num_tokens].view(
            batch_size, num_latent_frames, latent_hw, num_heads, head_dim
        )
        v_valid = v[:, : layout.generation_video_num_tokens].view(
            batch_size, num_latent_frames, latent_hw, num_heads, head_dim
        )
        max_tokens_per_frame = layout.max_tokens_per_frame
        q_padded[:, : num_latent_frames * max_tokens_per_frame].view(
            batch_size, num_latent_frames, max_tokens_per_frame, num_heads, head_dim
        )[:, :, :latent_hw] = q_valid
        k_padded[:, : num_latent_frames * max_tokens_per_frame].view(
            batch_size, num_latent_frames, max_tokens_per_frame, num_heads, head_dim
        )[:, :, :latent_hw] = k_valid
        v_padded[:, : num_latent_frames * max_tokens_per_frame].view(
            batch_size, num_latent_frames, max_tokens_per_frame, num_heads, head_dim
        )[:, :, :latent_hw] = v_valid

        for padded, cached, cached_scale in (
            (k_padded, reference_video_k, reference_video_k_scale),
            (v_padded, reference_video_v, reference_video_v_scale),
        ):
            reference_end = padded_generation_video_len + cached.shape[1]
            reference_half = padded[:, padded_generation_video_len:reference_end]
            reference_half.copy_(cached)
            if cached_scale is not None:
                reference_half.mul_(cached_scale)
            padded[:, reference_end:].zero_()

        # At 0.0 the bias is an exact identity, so the kernel is not asked to apply it;
        # otherwise the cached partial keeps the identity compiled flex guards on (_make_score_mod).
        log_scale = float(self.log_scale)
        _score_mod = (
            None
            if log_scale == 0.0
            else _make_score_mod(max_tokens_per_frame, log_scale)
        )

        # flex_attention takes [B, H, L, D]; the default 1/sqrt(D) scale matches USPAttention.
        attn_output_padded = _flex_attention_compiled(
            q_padded.transpose(1, 2),
            k_padded.transpose(1, 2),
            v_padded.transpose(1, 2),
            block_mask=block_mask,
            score_mod=_score_mod,
        ).transpose(1, 2)  # -> [B, padded_generation_video_len, N, C]

        attn_output_valid = attn_output_padded[
            :, : num_latent_frames * max_tokens_per_frame
        ].view(
            batch_size, num_latent_frames, max_tokens_per_frame, num_heads, head_dim
        )[:, :, :latent_hw]
        attn_output_valid = attn_output_valid.reshape(
            batch_size, num_latent_frames * latent_hw, num_heads, head_dim
        )
        if q_padding.shape[1] == 0:
            return attn_output_valid
        return torch.cat([attn_output_valid, q_padding], dim=1)  # [B, seq_len, N, C]

    def _split_in_context_attention(
        self,
        q: torch.Tensor,  # [1, seq_len, H, D] (gen-RoPE'd)
        k: torch.Tensor,
        v: torch.Tensor,
        reference_video_k: torch.Tensor,  # [1, reference_video_f * max_tokens_per_frame, H, D]
        reference_video_v: torch.Tensor,
        layout: _InContextLayout,
        reference_video_k_scale: torch.Tensor | None,
        reference_video_v_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """The flex in-context attention as FA3 calls merged by log-sum-exp: dense over the
        generation keys, then generation frame j >= 1 over reference frame j - 1. Only valid
        when _split_attention_is_exact; returns ``[1, generation_video_num_tokens, H, D]``."""
        from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
        from sglang.srt.layers.attention.merge_state import merge_state

        num_generation_tokens = layout.generation_video_num_tokens
        num_reference_tokens = layout.reference_video_num_tokens
        tokens_per_frame = layout.max_tokens_per_frame
        q, k, v = (t[0, :num_generation_tokens] for t in (q, k, v))
        reference_k = reference_video_k[0, :num_reference_tokens]
        reference_v = reference_video_v[0, :num_reference_tokens]
        if reference_video_k_scale is not None:
            reference_k = reference_k.to(q.dtype).mul_(
                reference_video_k_scale[0, :num_reference_tokens]
            )
            reference_v = reference_v.to(q.dtype).mul_(
                reference_video_v_scale[0, :num_reference_tokens]
            )

        def attend(query, key, value, cu_seqlens_q, cu_seqlens_k, max_q, max_k):
            out, lse = flash_attn_varlen_func(
                query,
                key,
                value,
                cu_seqlens_q,
                cu_seqlens_k,
                max_q,
                max_k,
                return_softmax_lse=True,
                ver=3,
            )[:2]
            return out, lse.transpose(0, 1).contiguous()  # lse [H, N] -> [N, H]

        cu_cache = layout._cu_cache

        def whole(n: int) -> torch.Tensor:
            key_c = ("w", n, q.device)
            t = cu_cache.get(key_c)
            if t is None:
                t = torch.tensor([0, n], dtype=torch.int32, device=q.device)
                cu_cache[key_c] = t
            return t

        n = num_generation_tokens
        log_scale = float(self.log_scale)
        if log_scale == 0.0:
            out, lse = attend(q, k, v, whole(n), whole(n), n, n)
        else:
            # The score bias on generation frame 1's keys (_score_mod_impl) is a constant added to
            # every score of that key chunk, i.e. the same constant added to the chunk's LSE.
            frame_1 = slice(tokens_per_frame, 2 * tokens_per_frame)
            other_k = torch.cat([k[: frame_1.start], k[frame_1.stop :]])
            other_v = torch.cat([v[: frame_1.start], v[frame_1.stop :]])
            out, lse = attend(
                q,
                other_k,
                other_v,
                whole(n),
                whole(n - tokens_per_frame),
                n,
                n - tokens_per_frame,
            )
            out_1, lse_1 = attend(
                q,
                k[frame_1],
                v[frame_1],
                whole(n),
                whole(tokens_per_frame),
                n,
                tokens_per_frame,
            )
            out, lse = merge_state(out, lse, out_1, lse_1 + log_scale)

        # Generation frame j >= 1 also attends reference frame j - 1; frame 0 attends none.
        fs_key = ("fs", layout.reference_video_f, tokens_per_frame, q.device)
        frame_starts = cu_cache.get(fs_key)
        if frame_starts is None:
            frame_starts = (
                torch.arange(
                    layout.reference_video_f + 1, dtype=torch.int32, device=q.device
                )
                * tokens_per_frame
            )
            cu_cache[fs_key] = frame_starts
        reference_out, reference_lse = attend(
            q[tokens_per_frame:],
            reference_k,
            reference_v,
            frame_starts,
            frame_starts,
            tokens_per_frame,
            tokens_per_frame,
        )
        out[tokens_per_frame:], lse[tokens_per_frame:] = merge_state(
            out[tokens_per_frame:], lse[tokens_per_frame:], reference_out, reference_lse
        )
        # A short clip's missing generation frames are zero keys under the full-clip mask: score 0
        # and value 0, so they only add num_zero_keys to the softmax denominator.
        num_zero_keys = layout.max_generation_video_num_tokens - n
        if num_zero_keys:
            out = (out * torch.sigmoid(lse - math.log(num_zero_keys)).unsqueeze(-1)).to(
                q.dtype
            )
        return out.unsqueeze(0)


class _InContextLayout:
    """Token geometry of the padded [generation | reference-video] in-context layout.

    Three sets of sizes: this clip's token counts; those of a full-length clip, which every
    clip is padded up to; and the full-length sizes rounded up to 128 for flex_attention.
    The attention pads to the last set and the block mask is built from the same numbers,
    so one compiled mask serves every clip of a request.

    Both streams are laid into per-frame slots of one width, the larger of the two grids'
    tokens per frame: the reference image and the driving video are each fitted to the
    pixel budget at their own aspect ratio, so their 16-aligned grids can differ by a
    latent row or column in either direction."""

    def __init__(
        self,
        generation_video_grid: tuple[int, int, int],
        reference_video_grid: tuple[int, int, int],
        full_clip_grid: tuple[int, int, int],
    ) -> None:
        self._cu_cache: dict[tuple, torch.Tensor] = {}
        f, h, w = generation_video_grid
        reference_video_f, reference_video_h, reference_video_w = reference_video_grid
        full_clip_f, full_clip_h, full_clip_w = full_clip_grid
        self.generation_video_f, self.generation_video_h, self.generation_video_w = (
            f,
            h,
            w,
        )
        self.reference_video_f, self.reference_video_h, self.reference_video_w = (
            reference_video_f,
            reference_video_h,
            reference_video_w,
        )

        # This clip; shorter than full length only for the last clip of a video.
        self.generation_video_tokens_per_frame = h * w
        self.reference_video_tokens_per_frame = reference_video_h * reference_video_w
        self.generation_video_num_tokens = f * h * w
        self.reference_video_num_tokens = (
            reference_video_f * reference_video_h * reference_video_w
        )

        # A full-length clip. The generation video carries one extra reference-image frame,
        # the reference video does not. Each frame slot must hold a frame of either stream;
        # when the grids agree, or the reference video's is the smaller, this is the
        # generation grid's tokens per frame.
        self.max_tokens_per_frame = max(
            full_clip_h * full_clip_w, reference_video_h * reference_video_w
        )
        self.max_generation_video_num_tokens = full_clip_f * self.max_tokens_per_frame
        self.max_reference_video_num_tokens = (
            full_clip_f - 1
        ) * self.max_tokens_per_frame

        # Padded to flex_attention's 128-token blocks; keys are [generation | reference video].
        self.padded_generation_video_len = (
            math.ceil(self.max_generation_video_num_tokens / 128) * 128
        )
        self.padded_reference_video_len = (
            math.ceil(self.max_reference_video_num_tokens / 128) * 128
        )
        self.padded_kv_len = (
            self.padded_generation_video_len + self.padded_reference_video_len
        )

    def block_mask_fn(self) -> Callable[..., torch.Tensor]:
        """Returns the block mask function based on the [gen | reference-video] in-context layout.

        A valid gen query attends every valid gen key plus the reference-video keys of its own frame.

        keys:     [generation tokens | generation pad | reference tokens | reference pad]
                  0        padded_generation_video_len                      padded_kv_len
        queries:  [generation tokens | generation pad]
                  0        padded_generation_video_len
        """
        tokens_per_frame = self.max_tokens_per_frame
        num_generation_tokens = self.max_generation_video_num_tokens
        num_reference_tokens = self.max_reference_video_num_tokens
        reference_start = self.padded_generation_video_len

        def _mask_function(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ) -> torch.Tensor:
            # Pad positions are not tokens; pad queries attend nothing.
            q_is_generation_token = q_idx < num_generation_tokens
            # Generation frame of the query; frame 0 is the reference image.
            q_frame = q_idx // tokens_per_frame

            # Every generation token attends every generation token.
            kv_is_generation_token = kv_idx < num_generation_tokens

            # Reference-video tokens are attended only by the queries of their own frame.
            kv_reference_idx = kv_idx - reference_start
            kv_is_reference_token = (kv_idx >= reference_start) & (
                kv_reference_idx < num_reference_tokens
            )
            # +1: the reference video has no counterpart for the generation stream's
            # reference-image frame 0.
            kv_reference_frame = kv_reference_idx // tokens_per_frame + 1
            kv_is_same_frame_reference_token = kv_is_reference_token & (
                q_frame == kv_reference_frame
            )
            return q_is_generation_token & (
                kv_is_generation_token | kv_is_same_frame_reference_token
            )

        return _mask_function
