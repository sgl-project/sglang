# SPDX-License-Identifier: Apache-2.0
"""Inference equations for the Robbyant LingBot-VLA-2.0 6B checkpoints.

Based on Robbyant/lingbot-vla-v2, modeling_lingbot_vla_v2.py and
qwen2_action_expert.py. Both releases use the same 36-layer sparse action expert.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLTextRMSNorm,
    Qwen3VLTextRotaryEmbedding,
    Qwen3VLVisionAttention,
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_vision,
)
from transformers.vision_utils import get_vision_position_ids

from sglang.multimodal_gen.runtime.distributed import get_tp_group
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)


@dataclass(frozen=True)
class ExpertConfig:
    width: int = 768
    action_dim: int = 55
    experts: int = 32
    top_k: int = 4
    expert_size: int = 512
    shared_size: int = 704
    route_scale: float = 4.0
    query_tokens: int = 8
    align_tokens: int = 256
    release_cuda_experts: bool = False
    release_cuda_norm: bool = False


class _ColumnProjection(ColumnParallelLinear):
    """Expose the rank's contiguous output features with nn.Linear semantics."""

    def __init__(self, fan_in, fan_out, bias, group):
        super().__init__(fan_in, fan_out, bias=bias, tp_group=group)
        self.weight.lingbot_tp_dim = 0
        if self.bias is not None:
            self.bias.lingbot_tp_dim = 0

    def forward(self, x):
        return super().forward(x)[0]


class _RowProjection(RowParallelLinear):
    """Add FP32 partial dot products across ranks before the release dtype cast."""

    def __init__(self, fan_in, fan_out, bias, group, *, reduce_results=True):
        super().__init__(
            fan_in,
            fan_out,
            bias=bias,
            tp_group=group,
            reduce_results=reduce_results,
        )
        self.weight.lingbot_tp_dim = 1

    def forward(self, x):
        if x.dtype == torch.bfloat16 and x.is_cuda:
            output = torch.mm(
                x.flatten(0, -2), self.weight.T, out_dtype=torch.float32
            ).view(*x.shape[:-1], self.output_size)
        else:
            output = F.linear(x.float(), self.weight.float())
        if not self.reduce_results:
            return output
        output = self.tp_group.all_reduce(output)
        if self.bias is not None:
            output = output + self.bias
        return output.to(x.dtype)


def resolve_tp_group(config, expert, tp_size):
    if tp_size == 1:
        return None
    text = config.text_config
    for name, size in (
        ("query heads", text.num_attention_heads),
        ("KV heads", text.num_key_value_heads),
        ("language intermediate size", text.intermediate_size),
        ("routed expert intermediate size", expert.expert_size),
        ("shared expert intermediate size", expert.shared_size),
    ):
        if tp_size < 1 or size % tp_size:
            raise ValueError(
                f"LingBot {name} ({size}) must be divisible by TP size {tp_size}"
            )
    group = get_tp_group()
    if group.world_size != tp_size:
        raise ValueError(
            f"LingBot TP group size {group.world_size} differs from requested {tp_size}"
        )
    return group


def _parallelize_projections(module, columns, row, group):
    for name in columns:
        linear = getattr(module, name)
        setattr(
            module,
            name,
            _ColumnProjection(
                linear.in_features, linear.out_features, linear.bias is not None, group
            ),
        )
    linear = getattr(module, row)
    setattr(
        module,
        row,
        _RowProjection(
            linear.in_features,
            linear.out_features,
            linear.bias is not None,
            group,
        ),
    )


def _attention(q, k, v, mask):
    """Grouped-query eager attention with the mask fill used during training."""
    groups = q.shape[2] // k.shape[2]
    k = k.repeat_interleave(groups, dim=2).transpose(1, 2)
    v = v.repeat_interleave(groups, dim=2).transpose(1, 2)
    scores = (q.transpose(1, 2) @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5
    probs = scores.masked_fill(~mask[:, None], -2.3819763e38).softmax(-1)
    return (probs @ v).transpose(1, 2).flatten(2)


class ReleaseVisionAttention(Qwen3VLVisionAttention):
    """The release casts only the CUDA vision attention kernel inputs to BF16."""

    def forward(
        self, hidden_states, cu_seqlens, position_embeddings, max_seqlen=None, **kwargs
    ):
        if not hidden_states.is_cuda:
            return super().forward(
                hidden_states,
                cu_seqlens,
                position_embeddings,
                max_seqlen=max_seqlen,
                **kwargs,
            )
        q, k, v = (
            self.qkv(hidden_states).view(-1, 3, self.num_heads, self.head_dim).unbind(1)
        )
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        q, k, v = (x.to(torch.bfloat16).contiguous() for x in (q, k, v))
        try:
            from flash_attn import flash_attn_varlen_func
        except (ImportError, OSError):
            # The wheels for SGLang also ship PyTorch FlashAttention on CUDA.
            from torch.nn.attention import SDPBackend, sdpa_kernel

            # The policy processor resizes and pads every RGB view to the same
            # patch grid. Keep views independent without reading CUDA offsets.
            views = cu_seqlens.numel() - 1
            queries, keys, values = (
                x.unflatten(0, (views, -1)).transpose(1, 2) for x in (q, k, v)
            )
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                attended = F.scaled_dot_product_attention(queries, keys, values)
            attended = attended.transpose(1, 2).flatten(0, 1)
        else:
            longest = int(cu_seqlens.diff().max()) if max_seqlen is None else max_seqlen
            attended = flash_attn_varlen_func(
                q, k, v, cu_seqlens, cu_seqlens, longest, longest
            )
        return self.proj(attended.flatten(1).to(hidden_states.dtype))


def _release_vision_positions(vision, grids):
    """Reproduce Qwen3-VL 4.57's interpolation and rotary rounding order."""
    # All configured cameras are square-resized to the same grid by the
    # processor. Upstream generates these interpolation axes on CPU.
    height, width = grids[0, 1:].tolist()
    side = vision.num_grid_per_side
    coords = get_vision_position_ids(grids, vision.spatial_merge_size)
    h, w = (
        torch.linspace(0, side - 1, n, device="cpu").to(grids.device)[idx]
        for n, idx in zip((height, width), coords.unbind(1), strict=True)
    )
    i, j = h.long(), w.long()
    dh, dw = h - i, w - j
    ii, jj = (i + 1).clamp_max(side - 1), (j + 1).clamp_max(side - 1)
    indices = torch.stack((i * side + j, i * side + jj, ii * side + j, ii * side + jj))
    weights = torch.stack(
        ((1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw)
    ).to(vision.pos_embed.weight.dtype)
    p0, p1, p2, p3 = (vision.pos_embed(indices) * weights[..., None]).unbind(0)
    freq = vision.rotary_pos_emb.inv_freq
    angles = (coords.to(freq.dtype)[..., None] * freq).flatten(1)
    angles = torch.cat((angles, angles), dim=-1)
    return p0 + p1 + p2 + p3, (angles.cos(), angles.sin())


class ReleaseTextNorm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight
        self.variance_epsilon = norm.variance_epsilon

    def forward(self, x):
        from sglang.kernels.ops.diffusion import lingbot_vla_rmsnorm

        return lingbot_vla_rmsnorm(x, self.weight, self.variance_epsilon)


class PrefixModel(nn.Module):
    def __init__(self, config, expert, group=None):
        super().__init__()
        self.qwen = Qwen3VLModel(config)
        for block in self.qwen.visual.blocks:
            block.attn = ReleaseVisionAttention(config.vision_config)
        # Vision returns the same patch embeddings on every rank; the language
        # layers keep contiguous local GQA heads all the way into the action KV.
        if group is not None:
            for layer in self.qwen.language_model.layers:
                _parallelize_projections(
                    layer.self_attn,
                    ("q_proj", "k_proj", "v_proj"),
                    "o_proj",
                    group,
                )
                _parallelize_projections(
                    layer.mlp, ("gate_proj", "up_proj"), "down_proj", group
                )
        if expert.release_cuda_norm:
            for layer in self.qwen.language_model.layers:
                layer.input_layernorm = ReleaseTextNorm(layer.input_layernorm)
                layer.post_attention_layernorm = ReleaseTextNorm(
                    layer.post_attention_layernorm
                )
                layer.self_attn.q_norm = ReleaseTextNorm(layer.self_attn.q_norm)
                layer.self_attn.k_norm = ReleaseTextNorm(layer.self_attn.k_norm)
        width = config.text_config.hidden_size
        self.query_tokens = expert.query_tokens
        for stream in ("depth", "current_video", "future_depth", "future_video"):
            self.register_parameter(
                f"{stream}_align_embs",
                nn.Parameter(torch.empty(expert.align_tokens, width)),
            )
        self.current_shared_task_proj = nn.Linear(2 * width, width)
        self.future_shared_task_proj = nn.Linear(2 * width, width)

    def _queries(self):
        def group(tokens):
            return tokens.reshape(self.query_tokens, -1, tokens.shape[-1]).mean(dim=1)

        current = self.current_shared_task_proj(
            torch.cat(
                (group(self.depth_align_embs), group(self.current_video_align_embs)),
                dim=-1,
            )
        )
        future = self.future_shared_task_proj(
            torch.cat(
                (
                    group(self.future_depth_align_embs),
                    group(self.future_video_align_embs),
                ),
                dim=-1,
            )
        )
        return torch.cat((current, future))[None]

    def forward(self, images, img_masks, lang_tokens, lang_masks, image_grid_thw):
        # All configured views, including masked ones, use the same grid.
        grids = image_grid_thw.reshape(-1, 3)
        vision = self.qwen.visual
        x = vision.patch_embed(images.reshape(-1, images.shape[-1]))
        pos, rope = _release_vision_positions(vision, grids)
        x = x + pos
        longest = images.shape[-2]
        cu_seqlens = (
            torch.arange(grids.shape[0] + 1, device=grids.device, dtype=torch.int32)
            * longest
        )
        deepstack = []
        for i, block in enumerate(vision.blocks):
            x = block(
                x, cu_seqlens=cu_seqlens, max_seqlen=longest, position_embeddings=rope
            )
            if i in vision.deepstack_visual_indexes:
                deepstack.append(vision.deepstack_merger_list[len(deepstack)](x))
        image = vision.merger(x)
        batch, cameras = img_masks.shape
        image = image.reshape(batch, cameras, -1, image.shape[-1])
        config = self.qwen.config
        lm = self.qwen.language_model
        boundary = torch.tensor(
            [config.vision_start_token_id, config.vision_end_token_id],
            device=lang_tokens.device,
        )
        start, end = (
            lm.embed_tokens(boundary)
            .reshape(2, 1, 1, 1, -1)
            .expand(-1, batch, cameras, -1, -1)
        )
        framed = torch.cat((start, image, end), dim=2).flatten(1, 2)
        image_ids = lang_tokens.new_full(
            (batch, cameras, image.shape[2] + 2), config.image_token_id
        )
        image_ids[:, :, 0], image_ids[:, :, -1] = boundary.unbind()
        image_ids = image_ids.flatten(1)
        image_mask = img_masks.repeat_interleave(image.shape[2] + 2, dim=1)
        queries = self._queries().expand(batch, -1, -1)
        query_ids = lang_tokens.new_full(
            (batch, queries.shape[1]), config.text_config.eos_token_id
        )
        ids = torch.cat((image_ids, lang_tokens, query_ids), dim=1)
        mask = torch.cat(
            (image_mask, lang_masks, torch.ones_like(query_ids, dtype=torch.bool)),
            dim=1,
        )
        # The instruction may contain the literal Qwen image-pad token.
        visual_positions = torch.zeros_like(mask)
        visual_positions[:, : image_ids.shape[1]] = (
            image_ids == config.image_token_id
        ) & image_mask
        position, _ = self.qwen.get_rope_index(
            input_ids=ids,
            mm_token_type_ids=visual_positions.int(),
            image_grid_thw=grids[img_masks.flatten()],
            attention_mask=mask.long(),
        )
        position = position.masked_fill(~mask[None], 1)
        hidden = torch.cat((framed, lm.embed_tokens(lang_tokens), queries), dim=1)
        cos, sin = lm.rotary_emb(position.new_empty((), dtype=torch.float32), position)
        causal = torch.ones(
            (hidden.shape[1], hidden.shape[1]), device=hidden.device, dtype=torch.bool
        ).tril()
        attention_mask = mask[:, None, :] & mask[:, :, None] & causal
        active_patches = img_masks.flatten().repeat_interleave(image.shape[2])
        kv = []
        for index, layer in enumerate(lm.layers):
            a = layer.self_attn
            x = layer.input_layernorm(hidden)
            shape = (*x.shape[:2], -1, a.head_dim)
            q = a.q_norm(a.q_proj(x).view(shape))
            k = a.k_norm(a.k_proj(x).view(shape))
            v = a.v_proj(x).view(shape)
            # The released decoder promotes Q/K/V before RoPE and eager attention.
            q, k = apply_rotary_pos_emb(q.float(), k.float(), cos, sin, unsqueeze_dim=2)
            v = v.float()
            kv.append((k, v))
            if index + 1 < len(lm.layers):
                hidden = hidden + a.o_proj(
                    _attention(q, k, v, attention_mask).to(hidden.dtype)
                )
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
                if index < len(deepstack):
                    hidden[visual_positions] += deepstack[index][active_patches]
        offset = position.masked_fill(~mask[None], 0).amax(dim=(0, 2)) + 1
        return kv, mask, offset


class AdaptiveNorm(nn.Module):
    def __init__(self, width, release_cuda_norm=False):
        super().__init__()
        self.release_cuda_norm = release_cuda_norm
        self.weight = nn.Parameter(torch.ones(width))
        self.gamma = nn.Linear(width, width)
        self.beta = nn.Linear(width, width)

    def forward(self, x, time):
        if self.release_cuda_norm:
            from sglang.kernels.ops.diffusion import lingbot_vla_rmsnorm

            return lingbot_vla_rmsnorm(
                x, self.weight, 1e-6, self.gamma(time), self.beta(time)
            )
        values = x.float()
        normed = self.weight * (
            values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
        )
        gamma = self.gamma(time).float()[:, None]
        beta = self.beta(time).float()[:, None]
        return ((1 + gamma) * normed + beta).to(x.dtype)


class RoutedMLP(nn.Module):
    def __init__(self, c, group=None):
        super().__init__()
        self.tp_group = group
        tp_size = group.world_size if group is not None else 1
        expert_width = c.expert_size // tp_size
        self.use_batched_experts = False
        self.release_cuda_experts = c.release_cuda_experts
        self.top_k = c.top_k
        self.scale = c.route_scale
        self.gate = nn.Linear(c.width, c.experts, bias=False)
        self.register_buffer("e_score_correction_bias", torch.zeros(c.experts))
        self.experts = nn.Module()
        self.shared_expert = nn.Module()
        for name in ("up_proj", "gate_proj", "down_proj"):
            fan_in, fan_out = (
                (expert_width, c.width)
                if name == "down_proj"
                else (c.width, expert_width)
            )
            bank = nn.Parameter(torch.empty(c.experts, fan_out, fan_in))
            if group is not None:
                bank.lingbot_tp_dim = 2 if name == "down_proj" else 1
            self.experts.register_parameter(name, bank)
            fan_in, fan_out = (
                (c.shared_size, c.width)
                if name == "down_proj"
                else (c.width, c.shared_size)
            )
            if group is None:
                projection = nn.Linear(fan_in, fan_out, bias=False)
            elif name == "down_proj":
                projection = _RowProjection(
                    fan_in, fan_out, False, group, reduce_results=False
                )
            else:
                projection = _ColumnProjection(fan_in, fan_out, False, group)
            setattr(self.shared_expert, name, projection)

    def forward(self, hidden):
        x = hidden.flatten(0, 1)
        scores = F.linear(x.float(), self.gate.weight.float()).sigmoid()
        choice = (
            (scores + self.e_score_correction_bias).topk(self.top_k, dim=-1).indices
        )
        weights = scores.gather(1, choice)
        if self.top_k == 4 and not self.use_batched_experts:
            # Torch 2.8 reduces four FP32 route weights in adjacent pairs.
            first, second, third, fourth = weights.unbind(-1)
            total = ((first + second) + (third + fourth)).unsqueeze(-1)
        else:
            total = weights.sum(dim=-1, keepdim=True)
        weights = (weights / (total + 1e-20) * self.scale).to(x.dtype)
        if self.release_cuda_experts:
            from sglang.kernels.ops.diffusion import lingbot_vla_routed_experts

            routed = lingbot_vla_routed_experts(
                x,
                weights,
                choice,
                self.experts.gate_proj,
                self.experts.up_proj,
                self.experts.down_proj,
            )
        elif self.use_batched_experts:
            routed = self._batched_experts(x, choice, weights)
        else:
            routed = self._selected_experts(x, choice, weights)
        shared = self.shared_expert
        shared_output = shared.down_proj(
            F.silu(shared.gate_proj(x)) * shared.up_proj(x)
        )
        if self.tp_group is not None:
            # Both paths round independently in the release. Pack their FP32
            # partials for one collective, then round before adding the paths.
            routed, shared_output = self.tp_group.all_reduce(
                torch.stack((routed, shared_output))
            ).unbind(0)
        return (routed.to(x.dtype) + shared_output.to(x.dtype)).view_as(hidden)

    def _batched_experts(self, x, choice, weights):
        # The release weights the SiLU product before the down projection.
        # Keep these short, fixed-size GEMMs in FP32 until each release cast.
        experts = self.experts
        tokens = torch.arange(x.size(0), device=x.device)[:, None]
        expanded = x.expand(self.gate.out_features, -1, -1)

        def project(inputs, bank):
            kwargs = {"out_dtype": torch.float32} if x.dtype == torch.bfloat16 else {}
            return torch.bmm(inputs, bank.transpose(1, 2), **kwargs)

        gate = project(expanded, experts.gate_proj)[choice, tokens]
        up = project(expanded, experts.up_proj)[choice, tokens]
        intermediate = x.new_zeros(
            self.gate.out_features, x.size(0), experts.down_proj.size(-1)
        )
        intermediate[choice, tokens] = (F.silu(gate) * up * weights[..., None]).to(
            x.dtype
        )
        return project(intermediate, experts.down_proj).sum(0)

    def _selected_experts(self, x, choice, weights):
        # Promote one active expert at a time and retain only the selected routes.
        partial = x.new_empty((*choice.shape, x.shape[-1]), dtype=torch.float32)
        for expert_id in range(self.gate.out_features):
            rows, slots = torch.where(choice == expert_id)
            if rows.numel() == 0:
                continue
            selected = x[rows].float()
            gate = F.linear(selected, self.experts.gate_proj[expert_id].float())
            up = F.linear(selected, self.experts.up_proj[expert_id].float())
            weighted = (gate * gate.sigmoid() * up * weights[rows, slots, None]).to(
                x.dtype
            )
            partial[rows, slots] = F.linear(
                weighted.float(), self.experts.down_proj[expert_id].float()
            )
        routed = partial[:, 0]
        for slot in range(1, self.top_k):
            routed = routed + partial[:, slot]
        return routed.to(x.dtype) if self.tp_group is None else routed


class ActionLayer(nn.Module):
    def __init__(self, text, c, group=None):
        super().__init__()
        self.input_layernorm = AdaptiveNorm(c.width, c.release_cuda_norm)
        self.post_attention_layernorm = AdaptiveNorm(c.width, c.release_cuda_norm)
        self.head_dim = text.head_dim
        q_width = text.num_attention_heads * text.head_dim
        kv_width = text.num_key_value_heads * text.head_dim
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(c.width, q_width)
        self.self_attn.k_proj = nn.Linear(c.width, kv_width)
        self.self_attn.v_proj = nn.Linear(c.width, kv_width)
        self.self_attn.o_proj = nn.Linear(q_width, c.width, bias=False)
        if group is not None:
            _parallelize_projections(
                self.self_attn,
                ("q_proj", "k_proj", "v_proj"),
                "o_proj",
                group,
            )
        self.mlp = RoutedMLP(c, group)

    def forward(self, hidden, time, kv, mask, cos, sin):
        x = self.input_layernorm(hidden, time)
        shape = (*x.shape[:2], -1, self.head_dim)
        a = self.self_attn
        q, k = apply_rotary_pos_emb(
            a.q_proj(x).view(shape).float(),
            a.k_proj(x).view(shape).float(),
            cos,
            sin,
            unsqueeze_dim=2,
        )
        keys = torch.cat((kv[0], k), dim=1)
        values = torch.cat((kv[1], a.v_proj(x).view(shape).float()), dim=1)
        hidden = hidden + a.o_proj(_attention(q, keys, values, mask).to(hidden.dtype))
        return hidden + self.mlp(self.post_attention_layernorm(hidden, time))


class ActionModel(nn.Module):
    def __init__(self, config, c, group=None):
        super().__init__()
        self.layers = nn.ModuleList(
            ActionLayer(config.text_config, c, group)
            for _ in range(config.text_config.num_hidden_layers)
        )
        self.norm = Qwen3VLTextRMSNorm(c.width, eps=1e-6)
        if c.release_cuda_norm:
            self.norm = ReleaseTextNorm(self.norm)
        self.rotary = Qwen3VLTextRotaryEmbedding(config.text_config)
        self.state_proj = nn.Linear(c.action_dim, c.width)
        self.action_in_proj = nn.Linear(c.action_dim, c.width)
        self.action_time_mlp_in = nn.Linear(2 * c.width, c.width)
        self.action_time_mlp_out = nn.Linear(c.width, c.width)
        self.action_out_proj = nn.Linear(c.width, c.action_dim)

    def forward(self, state, noise, prefix, num_steps):
        kv, valid, offset = prefix
        batch, horizon, _ = noise.shape
        n = horizon + 1
        mask = valid[:, None].expand(-1, n, -1)
        suffix_mask = torch.ones((batch, n, n), device=noise.device, dtype=torch.bool)
        suffix_mask[:, 0, 1:] = False
        mask = torch.cat((mask, suffix_mask), dim=-1)
        positions = (offset.view(-1, 1) + torch.arange(n, device=noise.device)).expand(
            3, batch, -1
        )
        cos, sin = self.rotary(positions.new_empty((), dtype=torch.float32), positions)
        fraction = torch.linspace(
            0,
            1,
            self.state_proj.out_features // 2,
            device=noise.device,
            dtype=torch.float32,
        )
        frequency = 1 / (0.004 * (4.0 / 0.004) ** fraction) * 2 * math.pi
        dt = torch.full((), -1.0 / num_steps, device=noise.device, dtype=noise.dtype)
        t = noise.new_ones(())
        state_embedding = self.state_proj(state)[:, None]
        for _ in range(num_steps):
            phase = t * frequency
            time = (
                torch.cat((phase.sin(), phase.cos()))
                .to(state.dtype)[None]
                .expand(batch, -1)
            )
            action = self.action_in_proj(noise)
            fused = torch.cat((action, time[:, None].expand(-1, horizon, -1)), dim=-1)
            action = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(fused)))
            hidden = torch.cat((state_embedding, action), dim=1)
            for layer, layer_kv in zip(self.layers, kv, strict=True):
                hidden = layer(hidden, time, layer_kv, mask, cos, sin)
            velocity = self.action_out_proj(self.norm(hidden)[:, 1:])
            noise = noise + dt * velocity
            t = t + dt
        return noise
