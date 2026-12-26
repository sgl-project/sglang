# SPDX-License-Identifier: Apache-2.0
"""Iris action-conditioned, window-relative variant of the causal Wan DiT."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from sglang.kernels.ops.diffusion import (
    IRIS_FUSED_OPS,
    iris_ca_res_ln_modulate,
    iris_gather_rope_kv,
    iris_ln_modulate,
    iris_qkv_rmsnorm_q_rope,
    iris_res_gate_ln_modulate,
    iris_res_gate_ln_modulate_final,
    iris_sa_res_gate_affine_ln,
)
from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
from sglang.multimodal_gen.runtime.models.dits.causal_wanvideo import (
    CausalWanTransformer3DModel,
    CausalWanTransformerBlock,
)
from sglang.multimodal_gen.runtime.models.dits.wanvideo import _WanGELUMLP

# Iris was trained with five 512px auxiliary reference slots. Even when all
# slots are masked, their zero tokens participate in the clean-prefix prefill.
REF_SLOTS = 5
REF_SIDE = 16
REF_TOKENS = REF_SLOTS * REF_SIDE**2


def _safe_tensor_version(tensor: torch.Tensor | None) -> int | None:
    if tensor is None or tensor.is_inference():
        return None
    return tensor._version


class ActionResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(x)))


class IrisActionAdapter(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(32 * 16**2, dim, 2, stride=2)
        self.residual_blocks = nn.Sequential(ActionResidualBlock(dim))

    def forward(self, keys, height, width):
        # Every pixel in a frame has the same eight keys. Construct the
        # pixel-unshuffled channels directly, once per held action.
        action = self.conv.weight.new_tensor([k in keys for k in "WASDIJKL"])
        action = action.repeat_interleave(4 * 16**2)[None, :, None, None]
        patches = self.conv(action.expand(1, -1, height, width).contiguous())
        return self.residual_blocks(patches).unsqueeze(2)


def _grid_phases(times, height, width, head_dim):
    bands = head_dim // 2
    spatial = bands // 3
    phases = []
    for axis, (positions, count) in enumerate(
        (
            (times, bands - 2 * spatial),
            (torch.arange(height, device=times.device), spatial),
            (torch.arange(width, device=times.device), spatial),
        )
    ):
        inv_freq = 10000 ** (
            -torch.arange(count, device=times.device, dtype=torch.float64) / count
        )
        shape = [1, 1, 1, count]
        shape[axis] = -1
        phases.append(
            (positions[:, None] * inv_freq)
            .view(shape)
            .expand(len(times), height, width, count)
        )
    return torch.cat(phases, dim=-1).flatten(0, 2)


def _grid_freqs(times, height, width, head_dim):
    phase = _grid_phases(times, height, width, head_dim)
    return torch.polar(torch.ones_like(phase), phase)[:, None]


def _rotate(x, freqs):
    pairs = torch.view_as_complex(x.double().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * freqs).flatten(-2).to(x.dtype)


@dataclass
class IrisLayerCache:
    keys: torch.Tensor | None = None
    values: torch.Tensor | None = None

    text_kv: tuple[torch.Tensor, torch.Tensor] | None = None

    def visible_kv(self, k, v, visible_tokens, commit):
        if self.keys is not None:
            # Preserve reference keys and rebase the video window after eviction.
            start = self.keys.shape[1] + k.shape[1] - visible_tokens + REF_TOKENS
            k = torch.cat((self.keys[:, :REF_TOKENS], self.keys[:, start:], k), dim=1)
            v = torch.cat(
                (self.values[:, :REF_TOKENS], self.values[:, start:], v), dim=1
            )
        if commit:
            self.keys, self.values = k, v
        return k, v


class IrisTransformerBlock(CausalWanTransformerBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for norm in (self.norm_q, self.norm_k, self.attn2.norm_q, self.attn2.norm_k):
            norm.cast_x_before_out_mul = True
        self.ffn = _WanGELUMLP(
            self.hidden_dim,
            self.ffn.fc_in.output_size,
            prefix=kwargs.get("prefix", ""),
            quant_config=kwargs.get("quant_config"),
        )
        self._packed_qkv_cache: tuple | None = None

    def _can_pack_qkv(self, x: torch.Tensor) -> bool:
        if (
            not x.is_cuda
            or x.dtype not in (torch.bfloat16, torch.float16)
            or torch.compiler.is_compiling()
        ):
            return False
        for lin in (self.to_q, self.to_k, self.to_v):
            if (
                type(lin) is not ReplicatedLinear
                or lin.quant_config is not None
                or lin.weight.dtype != x.dtype
                or lin.bias is None
                or lin.bias.dtype != x.dtype
            ):
                return False
        return True

    def _get_packed_qkv(self) -> tuple[torch.Tensor, torch.Tensor]:
        tensors = (
            self.to_q.weight,
            self.to_q.bias,
            self.to_k.weight,
            self.to_k.bias,
            self.to_v.weight,
            self.to_v.bias,
        )
        key = tuple((t.data_ptr(), _safe_tensor_version(t)) for t in tensors)
        cached = self._packed_qkv_cache
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        w_qkv = torch.cat(
            (self.to_q.weight, self.to_k.weight, self.to_v.weight), dim=0
        ).contiguous()
        b_qkv = torch.cat(
            (self.to_q.bias, self.to_k.bias, self.to_v.bias), dim=0
        ).contiguous()
        self._packed_qkv_cache = (key, w_qkv, b_qkv)
        return w_qkv, b_qkv

    def _project_qkv(self, normed: torch.Tensor, *, use_packed: bool) -> torch.Tensor:
        if use_packed and self._can_pack_qkv(normed):
            w_qkv, b_qkv = self._get_packed_qkv()
            return F.linear(normed, w_qkv, b_qkv)
        return torch.cat(
            (self.to_q(normed)[0], self.to_k(normed)[0], self.to_v(normed)[0]), dim=-1
        )

    def forward(self, x, context, modulation, cache, q_freqs, k_freqs, prefix, commit):
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            self.scale_shift_table + modulation
        ).chunk(6, dim=1)
        normed = F.layer_norm(x, (self.hidden_dim,), eps=self.norm1.eps)
        normed = normed * (1 + scale) + shift
        heads = (self.local_num_heads, self.dim_head)
        q = self.norm_q(self.to_q(normed)[0]).unflatten(-1, heads)
        k = self.norm_k(self.to_k(normed)[0]).unflatten(-1, heads)
        v = self.to_v(normed)[0].unflatten(-1, heads)
        k, v = cache.visible_kv(k, v, k_freqs.shape[0], commit)
        attention = self.attn1.attn(_rotate(q, q_freqs), _rotate(k, k_freqs), v)
        x = x + gate * self.to_out(attention.flatten(2))[0]
        norm = self.self_attn_residual_norm.norm
        video = x[:, prefix:]
        # Preserve Iris' bf16 residual/modulation rounding between the sublayers.
        normalized = F.layer_norm(
            video,
            (self.hidden_dim,),
            norm.weight.to(video.dtype),
            norm.bias.to(video.dtype),
            norm.eps,
        )
        if cache.text_kv is None:
            cache.text_kv = self.attn2.project_context_kv(context)
        video = video + self.attn2(
            normalized, context=context, context_lens=None, context_kv=cache.text_kv
        )
        x = torch.cat((x[:, :prefix], video), dim=1) if prefix else video
        normed = F.layer_norm(x, (self.hidden_dim,), eps=self.norm1.eps)
        return x + ff_gate * self.ffn(normed * (1 + ff_scale) + ff_shift)


class IrisTransformer3DModel(CausalWanTransformer3DModel):
    block_cls = IrisTransformerBlock

    def __init__(self, config, hf_config):
        super().__init__(config, hf_config)
        self.condition_embedder.time_embedder.freq_dtype = torch.float64
        self.act_control_adapter = IrisActionAdapter(self.hidden_size)
        self._rope_cos_sin_cache: dict[tuple, tuple[torch.Tensor, ...]] = {}
        self._k_rot_scratch: torch.Tensor | None = None
        self._v_scratch: torch.Tensor | None = None
        IRIS_FUSED_OPS.mark(self)

    def _get_rope_cos_sin(
        self,
        visible: int,
        height: int,
        width: int,
        prefill: bool,
        q_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (visible, height, width, prefill, q_len, device)
        cached = self._rope_cos_sin_cache.get(key)
        if cached is not None:
            return cached
        if len(self._rope_cos_sin_cache) >= 32:
            self._rope_cos_sin_cache.clear()
        video_phase = _grid_phases(
            torch.arange(visible, device=device), height, width, self.attention_head_dim
        )
        ref_phase = _grid_phases(
            torch.arange(-REF_SLOTS, 0, device=device) * 256,
            REF_SIDE,
            REF_SIDE,
            self.attention_head_dim,
        )
        k_phase = torch.cat((ref_phase, video_phase), dim=0)
        k_cos = torch.cos(k_phase).float().contiguous()
        k_sin = torch.sin(k_phase).float().contiguous()
        q_cos = k_cos if prefill else k_cos[-q_len:].contiguous()
        q_sin = k_sin if prefill else k_sin[-q_len:].contiguous()
        result = (q_cos, q_sin, k_cos, k_sin)
        self._rope_cos_sin_cache[key] = result
        return result

    def _get_kv_scratch(
        self,
        batch: int,
        total_k: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        need_v: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        needed = batch * total_k * num_heads * head_dim
        if (
            self._k_rot_scratch is None
            or self._k_rot_scratch.numel() < needed
            or self._k_rot_scratch.dtype != dtype
            or self._k_rot_scratch.device != device
        ):
            self._k_rot_scratch = torch.empty(needed, dtype=dtype, device=device)
        k_rot = self._k_rot_scratch[:needed].view(batch, total_k, num_heads, head_dim)
        if not need_v:
            return k_rot, None
        if (
            self._v_scratch is None
            or self._v_scratch.numel() < needed
            or self._v_scratch.dtype != dtype
            or self._v_scratch.device != device
        ):
            self._v_scratch = torch.empty(needed, dtype=dtype, device=device)
        v_buf = self._v_scratch[:needed].view(batch, total_k, num_heads, head_dim)
        return k_rot, v_buf

    def _can_use_fused_path(self, x: torch.Tensor) -> bool:
        if (
            not IRIS_FUSED_OPS.is_enabled(self)
            or not x.is_cuda
            or x.dtype not in (torch.bfloat16, torch.float16)
            or torch.compiler.is_compiling()
            or not self.blocks
        ):
            return False
        b0 = self.blocks[0]
        return (
            b0.norm_q.weight.numel() == self.hidden_size
            and b0.norm_k.weight.numel() == self.hidden_size
            and bool(b0.norm_q.cast_x_before_out_mul)
            and bool(b0.norm_k.cast_x_before_out_mul)
            and not b0.tp_rmsnorm
        )

    def _forward_fused(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        temb: torch.Tensor,
        modulation: torch.Tensor,
        cache: list[IrisLayerCache],
        *,
        visible: int,
        height: int,
        width: int,
        prefill: bool,
        prefix: int,
        commit: bool,
    ) -> torch.Tensor:
        batch, cur_len, _ = x.shape
        device = x.device
        q_cos, q_sin, k_cos, k_sin = self._get_rope_cos_sin(
            visible, height, width, prefill, cur_len, device
        )
        total_k = k_cos.shape[0]
        normed = iris_ln_modulate(
            x,
            self.blocks[0].scale_shift_table,
            modulation,
            eps=self.blocks[0].norm1.eps,
        )
        num_blocks = len(self.blocks)
        for idx, (block, layer_cache) in enumerate(
            zip(self.blocks, cache, strict=True)
        ):
            qkv = block._project_qkv(normed, use_packed=True)
            if layer_cache.keys is None:
                k_rot_buf, _ = self._get_kv_scratch(
                    batch,
                    total_k,
                    block.local_num_heads,
                    block.dim_head,
                    x.dtype,
                    device,
                    need_v=False,
                )
                q_rot, k_unrot, _, v_all = iris_qkv_rmsnorm_q_rope(
                    qkv,
                    block.norm_q.weight,
                    block.norm_k.weight,
                    q_cos,
                    q_sin,
                    num_heads=block.local_num_heads,
                    head_dim=block.dim_head,
                    eps=block.norm_q.variance_epsilon,
                    k_rot_buf=k_rot_buf,
                    k_rot_offset=0,
                    v_buf=None,
                    need_k_unrot=commit,
                )
                if commit:
                    layer_cache.keys, layer_cache.values = k_unrot, v_all
                k_rot_all = k_rot_buf
            else:
                start = layer_cache.keys.shape[1] + cur_len - total_k + REF_TOKENS
                prefix_len = total_k - cur_len
                if commit:
                    k_rot_buf, _ = self._get_kv_scratch(
                        batch,
                        total_k,
                        block.local_num_heads,
                        block.dim_head,
                        x.dtype,
                        device,
                        need_v=False,
                    )
                    v_target = torch.empty(
                        (batch, total_k, block.local_num_heads, block.dim_head),
                        dtype=x.dtype,
                        device=device,
                    )
                else:
                    k_rot_buf, v_target = self._get_kv_scratch(
                        batch,
                        total_k,
                        block.local_num_heads,
                        block.dim_head,
                        x.dtype,
                        device,
                        need_v=True,
                    )
                q_rot, k_unrot, _, _ = iris_qkv_rmsnorm_q_rope(
                    qkv,
                    block.norm_q.weight,
                    block.norm_k.weight,
                    q_cos,
                    q_sin,
                    num_heads=block.local_num_heads,
                    head_dim=block.dim_head,
                    eps=block.norm_q.variance_epsilon,
                    k_rot_buf=k_rot_buf,
                    k_rot_offset=prefix_len,
                    v_buf=v_target,
                    v_offset=prefix_len,
                    need_k_unrot=commit,
                )
                iris_gather_rope_kv(
                    layer_cache.keys,
                    layer_cache.values,
                    k_cos,
                    k_sin,
                    k_rot_buf,
                    v_target,
                    ref_tokens=REF_TOKENS,
                    start=start,
                    prefix_len=prefix_len,
                )
                if commit:
                    layer_cache.keys = torch.cat(
                        (
                            layer_cache.keys[:, :REF_TOKENS],
                            layer_cache.keys[:, start:],
                            k_unrot,
                        ),
                        dim=1,
                    )
                    layer_cache.values = v_target
                k_rot_all, v_all = k_rot_buf, v_target

            attention = block.attn1.attn(q_rot, k_rot_all, v_all)
            sa_out = block.to_out(attention.flatten(2))[0]
            norm = block.self_attn_residual_norm.norm
            x, normalized = iris_sa_res_gate_affine_ln(
                x,
                sa_out,
                block.scale_shift_table,
                modulation,
                norm.weight,
                norm.bias,
                eps=norm.eps,
                prefix=prefix,
            )
            if layer_cache.text_kv is None:
                layer_cache.text_kv = block.attn2.project_context_kv(context)
            ca_out = block.attn2(
                normalized,
                context=context,
                context_lens=None,
                context_kv=layer_cache.text_kv,
            )
            x, ffn_normed = iris_ca_res_ln_modulate(
                x,
                ca_out,
                block.scale_shift_table,
                modulation,
                eps=block.norm1.eps,
                prefix=prefix,
            )
            ffn_out = block.ffn(ffn_normed)
            if idx + 1 < num_blocks:
                x, normed = iris_res_gate_ln_modulate(
                    x,
                    ffn_out,
                    block.scale_shift_table,
                    modulation,
                    self.blocks[idx + 1].scale_shift_table,
                    eps=self.blocks[idx + 1].norm1.eps,
                )
            else:
                final_normed = iris_res_gate_ln_modulate_final(
                    x,
                    ffn_out,
                    block.scale_shift_table,
                    modulation,
                    self.scale_shift_table,
                    temb,
                    eps=self.config.eps,
                    prefix=prefix,
                )
        return self.proj_out(final_normed)

    def forward(self, latent, timestep, context, action, cache, *, commit=False):
        x = self.patch_embedding(latent) + action
        batch, _, frames, height, width = x.shape
        x = x.flatten(2).transpose(1, 2)
        prefill = cache[0].keys is None
        prefix = REF_TOKENS if prefill else 0
        if prefill:
            x = torch.cat((x.new_zeros(batch, prefix, self.hidden_size), x), dim=1)
        previous = (
            0 if prefill else (cache[0].keys.shape[1] - REF_TOKENS) // (height * width)
        )
        visible = min(previous + frames, self.local_attn_size)
        temb, modulation, context, _ = self.condition_embedder(timestep, context, None)
        modulation = modulation.reshape(batch, 6, self.hidden_size)
        if self._can_use_fused_path(x):
            x = self._forward_fused(
                x,
                context,
                temb,
                modulation,
                cache,
                visible=visible,
                height=height,
                width=width,
                prefill=prefill,
                prefix=prefix,
                commit=commit,
            )
        else:
            device = x.device
            video_freqs = _grid_freqs(
                torch.arange(visible, device=device),
                height,
                width,
                self.attention_head_dim,
            )
            ref_freqs = _grid_freqs(
                torch.arange(-REF_SLOTS, 0, device=device) * 256,
                REF_SIDE,
                REF_SIDE,
                self.attention_head_dim,
            )
            k_freqs = torch.cat((ref_freqs, video_freqs))
            q_freqs = k_freqs if prefill else video_freqs[-x.shape[1] :]
            for block, layer_cache in zip(self.blocks, cache, strict=True):
                x = block(
                    x,
                    context,
                    modulation,
                    layer_cache,
                    q_freqs,
                    k_freqs,
                    prefix,
                    commit,
                )
            x = x[:, prefix:]
            shift, scale = (self.scale_shift_table + temb[:, None]).chunk(2, dim=1)
            x = self.proj_out(
                F.layer_norm(x, (self.hidden_size,), eps=self.config.eps) * (1 + scale)
                + shift
            )
        x = x.reshape(batch, frames, height, width, 2, 2, self.out_channels)
        return x.permute(0, 6, 1, 2, 4, 3, 5).reshape(
            batch, self.out_channels, frames, height * 2, width * 2
        )


EntryClass = IrisTransformer3DModel
