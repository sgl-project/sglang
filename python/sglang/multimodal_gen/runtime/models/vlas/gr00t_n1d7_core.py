# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 action head: VL refinement, embodiment projectors and the flow-matching DiT.

Parameter names mirror the ``action_head.*`` keys of the published checkpoint, so
``Gr00tActionHead.state_dict()`` loads from it without a key mapping. Reference:
Isaac-GR00T ``gr00t/model/gr00t_n1d7/gr00t_n1d7.py`` and ``gr00t/model/modules/``.

Only the layout the released checkpoints use is supported: AlternateVLDiT with
interleaved self-attention, AdaLayerNorm, and no positional embeddings in the blocks.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import get_timestep_embedding

from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n1d7 import (
    Gr00tN1d7PipelineConfig,
)
from sglang.multimodal_gen.runtime.layers.mlp import FeedForward

# Width of the sinusoidal timestep projection feeding the DiT's timestep MLP.
_TIMESTEP_PROJ_DIM = 256
_BLOCK_NORM_EPS = 1e-5


def sinusoidal_timestep_encoding(
    timesteps: torch.Tensor, embedding_dim: int
) -> torch.Tensor:
    """Encode ``timesteps`` [B, T] as [B, T, embedding_dim], sin half then cos half.

    Frequencies are ``exp(-i * ln(10000) / half_dim)`` for ``i`` in ``[0, half_dim)``.
    This is the action encoder's encoding; the DiT timestep encoder uses a
    different one (see ``Gr00tTimestepEncoder``).
    """
    half_dim = embedding_dim // 2
    exponent = -torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * (
        math.log(10000.0) / half_dim
    )
    freqs = timesteps.float().unsqueeze(-1) * exponent.exp()
    return torch.cat([freqs.sin(), freqs.cos()], dim=-1)


class Gr00tCategorySpecificLinear(nn.Module):
    """Linear layer with one weight matrix and bias per embodiment."""

    def __init__(self, *, num_categories: int, input_dim: int, output_dim: int):
        super().__init__()
        # W is [num_categories, input_dim, output_dim]: input-major, the
        # transpose of nn.Linear's layout.
        self.W = nn.Parameter(torch.empty(num_categories, input_dim, output_dim))
        self.b = nn.Parameter(torch.empty(num_categories, output_dim))

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        """Map ``x`` [B, T, input_dim] to [B, T, output_dim] with row ``cat_ids`` [B]."""
        return torch.bmm(x, self.W[cat_ids]) + self.b[cat_ids].unsqueeze(1)


class Gr00tCategorySpecificMLP(nn.Module):
    """Two category-specific linears with a ReLU between them."""

    def __init__(
        self, *, num_categories: int, input_dim: int, hidden_dim: int, output_dim: int
    ):
        super().__init__()
        self.layer1 = Gr00tCategorySpecificLinear(
            num_categories=num_categories, input_dim=input_dim, output_dim=hidden_dim
        )
        self.layer2 = Gr00tCategorySpecificLinear(
            num_categories=num_categories, input_dim=hidden_dim, output_dim=output_dim
        )

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.relu(self.layer1(x, cat_ids)), cat_ids)


class Gr00tActionEncoder(nn.Module):
    """Embeds a noisy action chunk together with its flow-matching timestep."""

    def __init__(self, *, action_dim: int, hidden_size: int, num_embodiments: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W1 = Gr00tCategorySpecificLinear(
            num_categories=num_embodiments, input_dim=action_dim, output_dim=hidden_size
        )
        self.W2 = Gr00tCategorySpecificLinear(
            num_categories=num_embodiments,
            input_dim=2 * hidden_size,
            output_dim=hidden_size,
        )
        self.W3 = Gr00tCategorySpecificLinear(
            num_categories=num_embodiments,
            input_dim=hidden_size,
            output_dim=hidden_size,
        )

    def forward(
        self, actions: torch.Tensor, timesteps: torch.Tensor, cat_ids: torch.Tensor
    ) -> torch.Tensor:
        """Encode ``actions`` [B, T, action_dim] at ``timesteps`` [B] to [B, T, hidden_size].

        W1 embeds the actions; the result is concatenated with the sinusoidal
        encoding of the timestep (repeated over T, cast to the action dtype),
        then ``W3(swish(W2(.)))``.
        """
        action_emb = self.W1(actions, cat_ids)
        time_emb = sinusoidal_timestep_encoding(
            timesteps.unsqueeze(1).expand(-1, actions.shape[1]), self.hidden_size
        ).to(dtype=action_emb.dtype)
        hidden = self.W2(torch.cat([action_emb, time_emb], dim=-1), cat_ids)
        return self.W3(F.silu(hidden), cat_ids)


class _TimestepMLP(nn.Module):
    def __init__(self, *, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)


class Gr00tTimestepEncoder(nn.Module):
    """Maps discretized flow-matching timesteps [B] to the DiT conditioning [B, dim]."""

    def __init__(self, *, embedding_dim: int):
        super().__init__()
        self.timestep_embedder = _TimestepMLP(
            in_channels=_TIMESTEP_PROJ_DIM, time_embed_dim=embedding_dim
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Sinusoidal projection to 256 channels, then linear_1, SiLU, linear_2."""
        mlp = self.timestep_embedder
        projection = get_timestep_embedding(
            timesteps,
            _TIMESTEP_PROJ_DIM,
            flip_sin_to_cos=True,
            downscale_freq_shift=1,
        ).to(dtype=mlp.linear_1.weight.dtype)
        return mlp.linear_2(F.silu(mlp.linear_1(projection)))


class Gr00tAdaLayerNorm(nn.Module):
    """LayerNorm whose scale and shift come from the timestep embedding."""

    def __init__(self, *, embedding_dim: int):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 2 * embedding_dim)
        self.norm = nn.LayerNorm(
            embedding_dim, eps=_BLOCK_NORM_EPS, elementwise_affine=False
        )

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        """``norm(x) * (1 + scale) + shift`` with ``scale, shift = linear(silu(temb))``.

        The chunk order here is (scale, shift); the DiT output layer uses
        (shift, scale).
        """
        scale, shift = self.linear(self.silu(temb)).chunk(2, dim=1)
        return self.norm(x) * (1 + scale[:, None]) + shift[:, None]


class Gr00tAttention(nn.Module):
    """Multi-head attention; cross-attention when ``cross_attention_dim`` is set."""

    def __init__(
        self,
        *,
        query_dim: int,
        num_heads: int,
        head_dim: int,
        cross_attention_dim: int | None = None,
    ):
        super().__init__()
        inner_dim = num_heads * head_dim
        key_dim = cross_attention_dim if cross_attention_dim is not None else query_dim
        self.num_heads = num_heads
        self.to_q = nn.Linear(query_dim, inner_dim)
        self.to_k = nn.Linear(key_dim, inner_dim)
        self.to_v = nn.Linear(key_dim, inner_dim)
        # A one-element list keeps the checkpoint's ``to_out.0`` key.
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, query_dim)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        encoder_hidden_states: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend from ``hidden_states`` [B, Q, query_dim] to the keys.

        Keys are ``encoder_hidden_states`` [B, K, key_dim], or ``hidden_states``
        itself when that is None. ``key_mask`` is [B, K] bool, True for keys
        that may be attended to; None attends to all keys.
        """
        keys = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        batch_size = hidden_states.shape[0]

        def split_heads(x: torch.Tensor) -> torch.Tensor:
            return x.view(batch_size, x.shape[1], self.num_heads, -1).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            split_heads(self.to_q(hidden_states)),
            split_heads(self.to_k(keys)),
            split_heads(self.to_v(keys)),
            attn_mask=None if key_mask is None else key_mask[:, None, None, :],
        )
        out = out.transpose(1, 2).reshape(batch_size, hidden_states.shape[1], -1)
        return self.to_out[0](out)


class Gr00tTransformerBlock(nn.Module):
    """Pre-norm attention and feed-forward block, each with a residual."""

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int,
        head_dim: int,
        cross_attention_dim: int | None,
        ada_norm: bool,
    ):
        super().__init__()
        self.ada_norm = ada_norm
        # Blocks conditioned on the timestep carry no affine norm weights; the
        # VL self-attention blocks do.
        self.norm1 = (
            Gr00tAdaLayerNorm(embedding_dim=dim)
            if ada_norm
            else nn.LayerNorm(dim, eps=_BLOCK_NORM_EPS)
        )
        self.attn1 = Gr00tAttention(
            query_dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
            cross_attention_dim=cross_attention_dim,
        )
        self.norm3 = nn.LayerNorm(
            dim, eps=_BLOCK_NORM_EPS, elementwise_affine=not ada_norm
        )
        self.ff = FeedForward(dim, activation_fn="gelu-approximate")

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        temb: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x += attn1(norm1(x))`` then ``x += ff(norm3(x))``.

        ``norm1`` takes ``temb`` only when ``self.ada_norm``.
        """
        normed = (
            self.norm1(hidden_states, temb)
            if self.ada_norm
            else self.norm1(hidden_states)
        )
        hidden_states = hidden_states + self.attn1(
            normed, encoder_hidden_states=encoder_hidden_states, key_mask=key_mask
        )
        return hidden_states + self.ff(self.norm3(hidden_states))


class Gr00tVLSelfAttention(nn.Module):
    """Self-attention stack refining the backbone's vision-language tokens."""

    def __init__(self, *, num_layers: int, num_heads: int, head_dim: int):
        super().__init__()
        self.transformer_blocks = nn.ModuleList(
            [
                Gr00tTransformerBlock(
                    dim=num_heads * head_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    cross_attention_dim=None,
                    ada_norm=False,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run every block over ``hidden_states`` [B, S, dim] with no mask.

        Released checkpoints leave strict_vl_padding_mask off, so left-padded
        VL tokens are attended to here, as in the reference.
        """
        for block in self.transformer_blocks:
            hidden_states = block(hidden_states)
        return hidden_states


class Gr00tAlternateVLDiT(nn.Module):
    """DiT whose cross-attention blocks alternate between text and image tokens."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        output_dim: int,
        cross_attention_dim: int,
        attend_text_every_n_blocks: int,
    ):
        super().__init__()
        inner_dim = num_heads * head_dim
        self.attend_text_every_n_blocks = attend_text_every_n_blocks
        self.timestep_encoder = Gr00tTimestepEncoder(embedding_dim=inner_dim)
        # Even blocks cross-attend to the VL tokens, odd blocks self-attend.
        self.transformer_blocks = nn.ModuleList(
            [
                Gr00tTransformerBlock(
                    dim=inner_dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    cross_attention_dim=cross_attention_dim if idx % 2 == 0 else None,
                    ada_norm=True,
                )
                for idx in range(num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(inner_dim, eps=1e-6, elementwise_affine=False)
        self.proj_out_1 = nn.Linear(inner_dim, 2 * inner_dim)
        self.proj_out_2 = nn.Linear(inner_dim, output_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        image_mask: torch.Tensor,
        backbone_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Denoise state-action tokens [B, T, inner_dim] to [B, T, output_dim].

        ``encoder_hidden_states`` is [B, S, cross_attention_dim]; ``image_mask``
        and ``backbone_attention_mask`` are [B, S] bool. Cross-attention block
        ``idx`` attends to valid non-image tokens when
        ``idx % (2 * attend_text_every_n_blocks) == 0`` and to valid image
        tokens otherwise; self-attention blocks see every state-action token.

        Output: ``shift, scale = proj_out_1(silu(temb))`` (shift first), then
        ``proj_out_2(norm_out(x) * (1 + scale) + shift)``.
        """
        temb = self.timestep_encoder(timestep)
        image_key_mask = image_mask & backbone_attention_mask
        text_key_mask = ~image_mask & backbone_attention_mask
        text_period = 2 * self.attend_text_every_n_blocks
        for idx, block in enumerate(self.transformer_blocks):
            if idx % 2 == 1:
                hidden_states = block(hidden_states, temb=temb)
            else:
                hidden_states = block(
                    hidden_states,
                    temb=temb,
                    encoder_hidden_states=encoder_hidden_states,
                    key_mask=text_key_mask
                    if idx % text_period == 0
                    else image_key_mask,
                )
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        hidden_states = (
            self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        )
        return self.proj_out_2(hidden_states)


class Gr00tActionHead(nn.Module):
    """Flow-matching action head conditioned on backbone VL features and robot state."""

    def __init__(self, config: Gr00tN1d7PipelineConfig):
        super().__init__()
        _check_supported_layout(config)
        self.action_horizon = config.action_horizon
        self.action_dim = config.action_dim
        self.num_timestep_buckets = config.num_timestep_buckets
        self.add_pos_embed = config.add_pos_embed

        self.state_encoder = Gr00tCategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.state_dim * config.state_history_length,
            hidden_dim=config.hidden_size,
            output_dim=config.input_embedding_dim,
        )
        self.action_encoder = Gr00tActionEncoder(
            action_dim=config.action_dim,
            hidden_size=config.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = Gr00tCategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.hidden_size,
            hidden_dim=config.hidden_size,
            output_dim=config.action_dim,
        )
        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim)
            if config.use_vlln
            else nn.Identity()
        )
        self.vl_self_attention = Gr00tVLSelfAttention(
            num_layers=config.vl_self_attention_num_layers,
            num_heads=config.vl_self_attention_num_attention_heads,
            head_dim=config.vl_self_attention_attention_head_dim,
        )
        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(
                config.max_seq_len, config.input_embedding_dim
            )
        self.model = Gr00tAlternateVLDiT(
            num_layers=config.dit_num_layers,
            num_heads=config.dit_num_attention_heads,
            head_dim=config.dit_attention_head_dim,
            output_dim=config.dit_output_dim,
            cross_attention_dim=config.backbone_embedding_dim,
            attend_text_every_n_blocks=config.attend_text_every_n_blocks,
        )

    def encode_vl(self, backbone_features: torch.Tensor) -> torch.Tensor:
        """``vl_self_attention(vlln(backbone_features))``, [B, S, backbone_embedding_dim]."""
        return self.vl_self_attention(self.vlln(backbone_features))

    def encode_state(
        self, state: torch.Tensor, embodiment_id: torch.Tensor
    ) -> torch.Tensor:
        """Embed ``state`` [B, state_history_length, state_dim] as one token [B, 1, input_embedding_dim].

        The history is flattened into a single vector before the state encoder.
        """
        return self.state_encoder(state.reshape(state.shape[0], 1, -1), embodiment_id)

    def denoise_step(
        self,
        actions: torch.Tensor,
        *,
        timestep: torch.Tensor,
        vl_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        image_mask: torch.Tensor,
        backbone_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the velocity [B, action_horizon, action_dim] of ``actions`` at ``timestep`` [B].

        Encode the actions, add ``position_embedding`` over the action tokens
        when ``self.add_pos_embed``, prepend the state token, run the DiT and the
        action decoder, and keep the last ``action_horizon`` tokens.
        """
        action_features = self.action_encoder(actions, timestep, embodiment_id)
        if self.add_pos_embed:
            positions = torch.arange(actions.shape[1], device=actions.device)
            action_features = action_features + self.position_embedding(positions)
        hidden_states = self.model(
            torch.cat((state_features, action_features), dim=1),
            encoder_hidden_states=vl_features,
            timestep=timestep,
            image_mask=image_mask,
            backbone_attention_mask=backbone_attention_mask,
        )
        velocity = self.action_decoder(hidden_states, embodiment_id)
        return velocity[:, -self.action_horizon :]

    @torch.no_grad()
    def sample_actions(
        self,
        *,
        noise: torch.Tensor,
        backbone_features: torch.Tensor,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
        image_mask: torch.Tensor,
        backbone_attention_mask: torch.Tensor,
        num_inference_steps: int,
    ) -> torch.Tensor:
        """Integrate ``noise`` [B, action_horizon, action_dim] to normalized actions.

        Euler steps of size ``1 / num_inference_steps`` from t=0. Step ``i``
        runs at the discretized timestep
        ``int(i / num_inference_steps * num_timestep_buckets)``, the same
        integer for every sample. ``backbone_features`` are the raw backbone
        outputs; the VL and state encodings do not depend on the step.
        """
        vl_features = self.encode_vl(backbone_features)
        state_features = self.encode_state(state, embodiment_id)
        actions = noise
        dt = 1.0 / num_inference_steps
        for step in range(num_inference_steps):
            timestep = torch.full(
                (actions.shape[0],),
                int(step / num_inference_steps * self.num_timestep_buckets),
                device=actions.device,
            )
            velocity = self.denoise_step(
                actions,
                timestep=timestep,
                vl_features=vl_features,
                state_features=state_features,
                embodiment_id=embodiment_id,
                image_mask=image_mask,
                backbone_attention_mask=backbone_attention_mask,
            )
            actions = actions + dt * velocity
        return actions


def _check_supported_layout(config: Gr00tN1d7PipelineConfig) -> None:
    unsupported = {
        "use_alternate_vl_dit=False": not config.use_alternate_vl_dit,
        "dit interleave_self_attention=False": not config.dit_interleave_self_attention,
        f"dit norm_type={config.dit_norm_type!r}": config.dit_norm_type != "ada_norm",
        "dit positional_embeddings": config.dit_positional_embeddings is not None,
        "vl_self_attention positional_embeddings": (
            config.vl_self_attention_positional_embeddings is not None
        ),
        "vl_self_attention num_layers=0": config.vl_self_attention_num_layers == 0,
        "strict_vl_padding_mask": config.strict_vl_padding_mask,
        "strict_action_padding_mask": config.strict_action_padding_mask,
    }
    found = [name for name, present in unsupported.items() if present]
    if found:
        raise NotImplementedError(
            f"GR00T N1.7 action head layout not supported: {', '.join(found)}"
        )
