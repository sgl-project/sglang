# SPDX-License-Identifier: Apache-2.0

from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    can_use_modulate_scale_shift_cuda,
    can_use_residual_gate_add_cuda,
    modulate_scale_shift_cuda,
    residual_gate_add,
)
from sglang.multimodal_gen.configs.models.dits.sana_wm import SanaWMConfig
from sglang.multimodal_gen.configs.models.fsdp import (
    is_blocks_or_transformer_blocks,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.models.dits.sana_blocks.attention import (
    BidirectionalGDNUCPESinglePathLiteLA,
    MultiHeadCrossAttention,
)
from sglang.multimodal_gen.runtime.models.dits.sana_blocks.cache import (
    _NUM_STREAM_CACHE_SLOTS,
    _SLOT_FFN_TCONV,
    _tensor_cache_key,
)
from sglang.multimodal_gen.runtime.models.dits.sana_blocks.camera import (
    _build_ucpe_apply_fns,
    process_camera_conditions_ucpe,
)
from sglang.multimodal_gen.runtime.models.dits.sana_blocks.layers import (
    CaptionEmbedder,
    GLUMBConvTemp,
    PatchEmbedMS3D,
    T2IFinalLayer,
    TimestepEmbedder,
    WanRotaryPosEmbed,
    _RMSNorm,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Bit-exact first-sight-verified fast paths for the per-block adaLN modulate
# (``x * (1 + scale) + shift``) and gated residual (``x + gate * update``).
_SANA_WM_MODULATE = BitExactFusionGate("SANA-WM fused modulate", per_signature=True)
_SANA_WM_GATED_RESIDUAL = BitExactFusionGate(
    "SANA-WM fused gated residual", per_signature=True
)


class SanaWMBlock(nn.Module):
    """One transformer block of SANA-WM."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        mlp_ratio: float,
        t_kernel_size: int,
        qk_norm: bool,
        cross_norm: bool,
        conv_kernel_size: int,
        k_conv_only: bool,
        softmax_main: bool,
        use_chunk_plucker_post_attn: bool,
        chunk_size: Optional[int] = None,
        chunk_split_strategy: str = "uniform",
        update_rule: str = "torch_chunk",
        cam_update_rule: str = "torch_chunk",
        chunk_gdn_chunk_size: int = 21,
        use_chunked_softmax_attention: bool = False,
        gdn_backend: str = "auto",
    ) -> None:
        super().__init__()
        self.softmax_main = softmax_main
        self.chunk_size = chunk_size
        self.chunk_split_strategy = chunk_split_strategy

        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.attn = BidirectionalGDNUCPESinglePathLiteLA(
            in_dim=hidden_size,
            heads=num_heads,
            head_dim=head_dim,
            qk_norm=qk_norm,
            conv_kernel_size=conv_kernel_size,
            k_conv_only=k_conv_only,
            softmax_main=softmax_main,
            update_rule=update_rule,
            cam_update_rule=cam_update_rule,
            chunk_gdn_chunk_size=chunk_gdn_chunk_size,
            use_chunked_softmax_attention=use_chunked_softmax_attention,
            gdn_backend=gdn_backend,
        )

        self.cross_attn = MultiHeadCrossAttention(
            d_model=hidden_size,
            num_heads=num_heads,
            qk_norm=cross_norm,
        )

        self.mlp = GLUMBConvTemp(
            in_features=hidden_size,
            hidden_features=int(hidden_size * mlp_ratio),
            t_kernel_size=t_kernel_size,
        )

        self.scale_shift_table = nn.Parameter(
            torch.randn(6, hidden_size) / hidden_size**0.5
        )

        if use_chunk_plucker_post_attn:
            self.plucker_proj = nn.Linear(hidden_size, hidden_size, bias=True)
            nn.init.zeros_(self.plucker_proj.weight)
            nn.init.zeros_(self.plucker_proj.bias)
        else:
            self.plucker_proj = None

    @staticmethod
    def _modulate(
        x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        if shift.ndim == 4:
            # Framewise AdaLN: (B, T, 1, C) broadcasts over patches within each frame.
            frames = x.unflatten(1, (shift.shape[1], -1))
            return (frames * (1 + scale) + shift).reshape_as(x)

        def reference():
            return x * (1 + scale) + shift

        if (
            x.dim() == 3
            and x.is_cuda
            and x.is_contiguous()
            and shift.shape == (x.shape[0], 1, x.shape[-1])
            and scale.shape == shift.shape
        ):
            # ``scale``/``shift`` are (B, 1, C) adaLN rows; the bit-exact fused
            # modulate takes the (B, C) rows and reproduces the eager rounding.
            scale_rows = scale.squeeze(1).contiguous()
            shift_rows = shift.squeeze(1).contiguous()
            if can_use_modulate_scale_shift_cuda(x, scale_rows, shift_rows):
                return _SANA_WM_MODULATE.run(
                    lambda: modulate_scale_shift_cuda(x, scale_rows, shift_rows),
                    reference,
                    sig=(x.shape[0], x.shape[1], x.shape[-1], x.dtype),
                    logger=logger,
                )
        return reference()

    @staticmethod
    def _gated_residual(
        x: torch.Tensor, gate: torch.Tensor, update: torch.Tensor
    ) -> torch.Tensor:
        if gate.ndim == 4:
            update = update.unflatten(1, (gate.shape[1], -1))
            return x + (gate * update).reshape_as(x)

        def reference():
            return x + gate * update

        if (
            x.dim() == 3
            and x.is_cuda
            and update.is_contiguous()
            and x.dtype in (torch.bfloat16, torch.float16)
            and gate.shape == (x.shape[0], 1, x.shape[-1])
            and x.shape == update.shape
        ):
            if can_use_residual_gate_add_cuda(x, update, gate):
                return _SANA_WM_GATED_RESIDUAL.run(
                    lambda: residual_gate_add(x, update, gate),
                    reference,
                    sig=(x.shape[0], x.shape[1], x.shape[-1], x.dtype),
                    logger=logger,
                )
        return reference()

    def forward(
        self,
        x: torch.Tensor,  # (B, N, D)
        y: torch.Tensor,  # (B, L, D) text embeds
        t: torch.Tensor,  # (B, 6*D) AdaLN-single
        HW: Tuple[int, int, int],
        rotary_emb: Optional[torch.Tensor],
        prope_fns: Optional[Tuple[Callable, Callable, Callable]],
        plucker_emb: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
        chunk_size: Optional[int] = None,
        chunk_split_strategy: Optional[str] = None,
        chunk_index: Optional[List[int]] = None,
    ) -> torch.Tensor:
        return self._forward(
            x,
            y,
            t,
            HW,
            rotary_emb,
            prope_fns,
            plucker_emb,
            mask,
            chunk_size=chunk_size,
            chunk_split_strategy=chunk_split_strategy,
            chunk_index=chunk_index,
        )

    def forward_long(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor,
        HW: Tuple[int, int, int],
        rotary_emb: Optional[torch.Tensor],
        prope_fns: Optional[Tuple[Callable, Callable, Callable]],
        plucker_emb: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
        *,
        kv_cache: list,
        save_kv_cache: bool,
    ) -> Tuple[torch.Tensor, list]:
        out = self._forward(
            x,
            y,
            t,
            HW,
            rotary_emb,
            prope_fns,
            plucker_emb,
            mask,
            kv_cache=kv_cache,
            save_kv_cache=save_kv_cache,
        )
        return out, kv_cache

    def _forward(
        self,
        x,
        y,
        t,
        HW,
        rotary_emb,
        prope_fns,
        plucker_emb,
        mask,
        *,
        chunk_size=None,
        chunk_split_strategy=None,
        chunk_index=None,
        kv_cache=None,
        save_kv_cache=False,
    ):
        B = x.shape[0]
        if t.ndim == 2:
            modulation = (self.scale_shift_table[None] + t.reshape(B, 6, -1)).chunk(
                6, dim=1
            )
        else:
            t = t.reshape(B, -1, 6, t.shape[-1] // 6)
            modulation = (self.scale_shift_table[None, None] + t).chunk(6, dim=2)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation

        x_in = self._modulate(self.norm1(x), shift_msa, scale_msa)
        if kv_cache is None:
            attn_out = self.attn(
                x_in,
                HW=HW,
                rotary_emb=rotary_emb,
                prope_fns=prope_fns,
                chunk_size=self.chunk_size if chunk_size is None else chunk_size,
                chunk_split_strategy=self.chunk_split_strategy
                if chunk_split_strategy is None
                else chunk_split_strategy,
                chunk_index=chunk_index,
            )
        else:
            attn_out, _ = self.attn.forward_long(
                x_in,
                HW=HW,
                rotary_emb=rotary_emb,
                prope_fns=prope_fns,
                kv_cache=kv_cache,
                save_kv_cache=save_kv_cache,
            )
        x = self._gated_residual(x, gate_msa, attn_out)
        if self.plucker_proj is not None and plucker_emb is not None:
            x = x + self.plucker_proj(plucker_emb)
        x = x + self.cross_attn(x, y, mask=mask)

        x_in = self._modulate(self.norm2(x), shift_mlp, scale_mlp)
        if kv_cache is None:
            mlp_out = self.mlp(x_in, HW=HW)
        else:
            mlp_out = self.mlp(
                x_in,
                HW=HW,
                ffn_tail=kv_cache[_SLOT_FFN_TCONV],
                save_ffn_tail=save_kv_cache,
            )
            # A read-only chunk can still consume a previously saved tail.
            if isinstance(mlp_out, tuple):
                mlp_out, tail = mlp_out
                if save_kv_cache:
                    kv_cache[_SLOT_FFN_TCONV] = tail
        return self._gated_residual(x, gate_mlp, mlp_out)


class SanaWMTransformer3DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    """SANA-WM 2.6B TI2V world model.

    Forward inputs:
        hidden_states:           (B, C, T, H, W)        128-ch LTX-2 latent
        encoder_hidden_states:   (B, L, 2304)           Gemma-2 embeddings
        timestep:                (B,)
        encoder_attention_mask:  (B, L) optional bool
        camera_conditions:       (B, T, 20)             latent-frame raymap:
                                                        16 c2w + (fx,fy,cx,cy)
        chunk_plucker:           (B, 48, T, H, W)       optional, computed
                                                        from camera_conditions
                                                        if absent.

    Returns: ``(B, C, T, H, W)`` predicted velocity / noise.
    """

    _fsdp_shard_conditions = [is_blocks_or_transformer_blocks]
    _compile_conditions = [is_blocks_or_transformer_blocks]
    param_names_mapping = SanaWMConfig().param_names_mapping
    reverse_param_names_mapping = SanaWMConfig().reverse_param_names_mapping
    lora_param_names_mapping: dict = {}

    def __init__(self, config: SanaWMConfig, hf_config=None, **kwargs) -> None:
        super().__init__(config, hf_config=hf_config or {}, **kwargs)
        arch = self.config

        self.patch_size = (arch.patch_size_t, arch.patch_size, arch.patch_size)
        self.inner_dim = arch.num_attention_heads * arch.attention_head_dim
        self.hidden_size = self.inner_dim
        self.num_attention_heads = arch.num_attention_heads
        self.attention_head_dim = arch.attention_head_dim
        self.out_channels = arch.out_channels
        self.num_channels_latents = arch.num_channels_latents
        self.vae_temporal_stride = arch.vae_temporal_stride
        self.timestep_norm_scale_factor = arch.timestep_norm_scale_factor

        # --- Embedders ---
        self.x_embedder = PatchEmbedMS3D(
            self.patch_size,
            arch.in_channels,
            self.inner_dim,
            bias=True,
        )

        self.t_embedder = TimestepEmbedder(self.inner_dim, frequency_embedding_size=256)
        self.t_block = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.inner_dim, 6 * self.inner_dim, bias=True),
        )

        self.y_embedder = CaptionEmbedder(
            in_channels=arch.caption_channels,
            hidden_size=self.inner_dim,
            token_num=arch.model_max_length,
        )
        self.y_norm = bool(arch.y_norm)
        self.attention_y_norm = _RMSNorm(
            self.inner_dim,
            scale_factor=arch.y_norm_scale_factor,
            eps=arch.y_norm_eps,
        )

        # 3-channel raymap embedder -- kept for state_dict compatibility but
        # only invoked when ``use_chunk_plucker_post_attn`` is False.
        # When ``True`` (the case for the released checkpoint) the absmap
        # path is skipped entirely.
        self.raymap_embedder = PatchEmbedMS3D(
            self.patch_size,
            3,
            self.inner_dim,
            bias=True,
        )
        # 48-channel plucker embedder (chunk-packed)
        if arch.use_chunk_plucker_post_attn or arch.use_chunk_plucker_input:
            self.plucker_embedder = PatchEmbedMS3D(
                self.patch_size,
                arch.chunk_plucker_channels,
                self.inner_dim,
                bias=True,
            )
            nn.init.zeros_(self.plucker_embedder.proj.weight)
            nn.init.zeros_(self.plucker_embedder.proj.bias)
        else:
            self.plucker_embedder = None
        self.use_chunk_plucker_post_attn = arch.use_chunk_plucker_post_attn
        self.use_chunk_plucker_input = arch.use_chunk_plucker_input
        self.chunk_size = arch.chunk_size
        self.chunk_split_strategy = arch.chunk_split_strategy

        # --- RoPE ---
        self.rope = WanRotaryPosEmbed(
            attention_head_dim=arch.linear_head_dim,
            patch_size=self.patch_size,
            max_seq_len=1024,
        )

        # --- Transformer blocks ---
        depth = arch.num_layers
        self.softmax_every_n = arch.softmax_every_n
        softmax_idx = set(
            i
            for i in range(depth)
            if arch.softmax_every_n > 0 and (i + 1) % arch.softmax_every_n == 0
        )

        self.blocks = nn.ModuleList(
            [
                SanaWMBlock(
                    hidden_size=self.inner_dim,
                    num_heads=arch.num_attention_heads,
                    head_dim=arch.linear_head_dim,
                    mlp_ratio=arch.mlp_ratio,
                    t_kernel_size=arch.t_kernel_size,
                    qk_norm=arch.qk_norm,
                    cross_norm=arch.cross_norm,
                    conv_kernel_size=arch.conv_kernel_size,
                    k_conv_only=arch.k_conv_only,
                    softmax_main=(i in softmax_idx),
                    use_chunk_plucker_post_attn=(
                        arch.use_chunk_plucker_post_attn
                        and (
                            arch.chunk_plucker_post_attn_blocks < 0
                            or i < arch.chunk_plucker_post_attn_blocks
                        )
                    ),
                    chunk_size=self.chunk_size,
                    chunk_split_strategy=self.chunk_split_strategy,
                    update_rule=arch.update_rule,
                    cam_update_rule=arch.cam_update_rule,
                    chunk_gdn_chunk_size=arch.chunk_gdn_chunk_size,
                    use_chunked_softmax_attention=arch.use_chunked_softmax_attention,
                    gdn_backend=arch.gdn_backend,
                )
                for i in range(depth)
            ]
        )

        self.final_layer = T2IFinalLayer(
            self.inner_dim, self.patch_size, self.out_channels
        )

        # Cache RoPE freqs per shape -- avoids recomputation across denoising
        # steps with constant latent shapes.
        self._freqs_cache: dict = {}
        self._ucpe_apply_fns_cache: Optional[
            Tuple[Tuple, torch.Tensor, Tuple[Callable, Callable, Callable]]
        ] = None
        self._plucker_emb_cache: Optional[Tuple[Tuple, torch.Tensor, torch.Tensor]] = (
            None
        )
        # forward_long's chunk-windowed (freqs, camera, plucker) and their sources
        self._chunk_inputs_cache: Optional[Tuple[Tuple, Tuple, Tuple]] = None

        # FSDP shard targets
        self.layer_names = ["blocks"]

    def post_load_weights(self) -> None:
        # FSDP loader initializes the model on meta and only materializes
        # tensors that appear in the checkpoint. WanRotaryPosEmbed._freqs is a
        # derived, non-persistent constant, so recompute it deterministically.
        for module in self.modules():
            if isinstance(module, WanRotaryPosEmbed):
                if module._freqs.is_meta:
                    module._init_freqs_buffer()

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def _get_freqs(self, T: int, H: int, W: int, device: torch.device) -> torch.Tensor:
        key = (T, H, W, str(device))
        if key not in self._freqs_cache:
            self._freqs_cache[key] = self.rope((T, H, W), device)
        return self._freqs_cache[key]

    def _get_freqs_window(
        self,
        start: int,
        end: int,
        H: int,
        W: int,
        device: torch.device,
        frame_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """RoPE freqs for a streaming chunk at GLOBAL frame positions.

        ``frame_index`` (per-token global positions) overrides ``(start, end)``;
        the count branch is cached, the tensor branch is computed fresh.
        """
        if frame_index is not None:
            return self.rope((end - start, H, W), device, frame_index=frame_index)
        key = ("win", int(start), int(end), H, W, str(device))
        if key not in self._freqs_cache:
            self._freqs_cache[key] = self.rope(((int(start), int(end)), H, W), device)
        return self._freqs_cache[key]

    def _camera_ray_matrices(
        self, camera_conditions: torch.Tensor, grid: tuple[int, int, int]
    ) -> torch.Tensor:
        raymats = process_camera_conditions_ucpe(
            camera_conditions, HW=grid, patch_size=self.patch_size
        )
        return raymats.reshape(camera_conditions.shape[0], -1, 4, 4)

    def _get_ucpe_apply_fns(
        self,
        camera_conditions: torch.Tensor,
        *,
        HW: Tuple[int, int, int],
        freqs: torch.Tensor,
    ) -> Tuple[Callable, Callable, Callable]:
        key = None
        if not torch.is_grad_enabled():
            key = (
                "ucpe",
                HW,
                self.patch_size,
                self.attention_head_dim,
                _tensor_cache_key(camera_conditions),
                _tensor_cache_key(freqs),
            )
            cached = self._ucpe_apply_fns_cache
            if cached is not None and cached[0] == key:
                return cached[2]

        raymats = self._camera_ray_matrices(camera_conditions, HW)
        prope_fns = _build_ucpe_apply_fns(self.attention_head_dim, raymats, freqs)
        if key is not None:
            self._ucpe_apply_fns_cache = (key, camera_conditions, prope_fns)
        return prope_fns

    def _get_plucker_emb(
        self,
        chunk_plucker: torch.Tensor,
        *,
        latent_token_count: int,
    ) -> torch.Tensor:
        if self.plucker_embedder is None:
            raise ValueError("SANA-WM plucker_embedder is not initialized.")

        weight = self.plucker_embedder.proj.weight
        bias = self.plucker_embedder.proj.bias
        key = (
            "plucker_emb",
            latent_token_count,
            self.patch_size,
            _tensor_cache_key(chunk_plucker),
            _tensor_cache_key(weight),
            None if bias is None else _tensor_cache_key(bias),
        )
        if not torch.is_grad_enabled():
            cached = self._plucker_emb_cache
            if cached is not None and cached[0] == key:
                return cached[2]

        plucker_emb = self.plucker_embedder(chunk_plucker.to(weight.dtype))
        if plucker_emb.shape[1] != latent_token_count:
            raise ValueError(
                f"plucker_emb token count {plucker_emb.shape[1]} != "
                f"latent token count {latent_token_count}; "
                "expected chunk_plucker shape (B, 48, T, H, W)."
            )

        if not torch.is_grad_enabled():
            self._plucker_emb_cache = (key, chunk_plucker, plucker_emb)
        return plucker_emb

    def prepare_graph_camera(
        self,
        latent_shape: tuple[int, int, int],
        camera_conditions: torch.Tensor,
        chunk_plucker: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Materialize the current request's camera inputs before graph capture/replay."""
        grid = tuple(
            size // patch for size, patch in zip(latent_shape, self.patch_size)
        )
        if camera_conditions.shape[1] != grid[0]:
            raise ValueError("Expected one camera condition per latent frame.")
        raymats = self._camera_ray_matrices(camera_conditions, grid)
        plucker = None
        if self.plucker_embedder is not None and (
            self.use_chunk_plucker_input or self.use_chunk_plucker_post_attn
        ):
            plucker = self._get_plucker_emb(
                chunk_plucker, latent_token_count=raymats.size(1)
            )
        return raymats, plucker

    def _embed_timestep(
        self, timestep: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.timestep_norm_scale_factor != 1.0:
            timestep = (timestep.float() / self.timestep_norm_scale_factor).float()
        else:
            timestep = timestep.long().float()

        # Preserve the leading axes for framewise conditioning, including the
        # clean first frame at timestep zero. A scheduler may also pass (B,).
        if timestep.ndim == 1:
            emb = self.t_embedder(timestep)
            return emb, self.t_block(emb)
        emb = self.t_embedder(timestep.flatten())
        return emb.unflatten(0, timestep.shape), self.t_block(emb).unflatten(
            0, timestep.shape
        )

    def _embed_text(self, y, mask, batch_size):
        if isinstance(mask, (list, tuple)):
            mask = mask[0]
        if y.dim() == 3:
            y = y.unsqueeze(1)
        y = self.y_embedder(y).squeeze(1)
        if y.shape[0] != batch_size:
            y = y.expand(batch_size, -1, -1).contiguous()
        if self.y_norm:
            y = self.attention_y_norm(y)
        if mask is not None and mask.shape[0] != batch_size:
            mask = mask.expand(batch_size, -1).contiguous()
        return y, mask

    def _apply_plucker(self, x, chunk_plucker, plucker_emb=None):
        if (
            chunk_plucker is not None
            and self.plucker_embedder is not None
            and (self.use_chunk_plucker_post_attn or self.use_chunk_plucker_input)
        ):
            plucker_emb = self._get_plucker_emb(
                chunk_plucker, latent_token_count=x.shape[1]
            )
        if self.use_chunk_plucker_input and plucker_emb is not None:
            x = x + plucker_emb
        return x, plucker_emb if self.use_chunk_plucker_post_attn else None

    def _unpatchify(self, x: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        B = x.shape[0]
        T, H, W = grid
        p_t, p_h, p_w = self.patch_size
        x = x.reshape(B, T, H, W, p_t, p_h, p_w, self.out_channels)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        return x.reshape(B, self.out_channels, T * p_t, H * p_h, W * p_w)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        camera_conditions: Optional[torch.Tensor] = None,
        chunk_plucker: Optional[torch.Tensor] = None,
        guidance: Optional[torch.Tensor] = None,  # kept for compat
        prepared_camera: tuple[torch.Tensor, torch.Tensor | None] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if encoder_hidden_states is None:
            raise ValueError("SANA-WM forward requires encoder_hidden_states.")
        if timestep is None:
            raise ValueError("SANA-WM forward requires timestep.")

        B, C, T_raw, H_raw, W_raw = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        T = T_raw // p_t
        H = H_raw // p_h
        W = W_raw // p_w
        chunk_size = kwargs.get("chunk_size", self.chunk_size)
        chunk_split_strategy = kwargs.get(
            "chunk_split_strategy", self.chunk_split_strategy
        )
        chunk_index = kwargs.get("chunk_index", None)

        # Patch embed: (B, C, T, H, W) -> (B, T*H*W, D)
        x = self.x_embedder(hidden_states.to(dtype=self.x_embedder.proj.weight.dtype))

        t_emb, t6 = self._embed_timestep(timestep)
        y, encoder_attention_mask = self._embed_text(
            encoder_hidden_states, encoder_attention_mask, B
        )

        freqs = self._get_freqs(T, H, W, x.device)

        # Camera conditioning: UCPE prope_fns + Plücker
        prope_fns = None
        plucker_emb = None
        if prepared_camera is not None:
            raymats, plucker_emb = prepared_camera
            prope_fns = _build_ucpe_apply_fns(self.attention_head_dim, raymats, freqs)
        elif camera_conditions is not None:
            if camera_conditions.shape[1] != T:
                raise ValueError(
                    "SANA-WM camera_conditions must be sampled at latent "
                    f"frames: got {camera_conditions.shape[1]} frames, "
                    f"expected T={T}."
                )
            prope_fns = self._get_ucpe_apply_fns(
                camera_conditions,
                HW=(T, H, W),
                freqs=freqs,
            )

        x, plucker_emb = self._apply_plucker(x, chunk_plucker, plucker_emb)

        HW = (T, H, W)
        for block in self.blocks:
            x = block(
                x,
                y=y,
                t=t6,
                HW=HW,
                rotary_emb=freqs,
                prope_fns=prope_fns,
                plucker_emb=plucker_emb,
                mask=encoder_attention_mask,
                chunk_size=chunk_size,
                chunk_split_strategy=chunk_split_strategy,
                chunk_index=chunk_index,
            )

        return self._unpatchify(self.final_layer(x, t_emb), HW)

    def forward_long(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        timestep: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        camera_conditions: Optional[torch.Tensor] = None,
        chunk_plucker: Optional[torch.Tensor] = None,
        *,
        kv_cache: Optional[list] = None,
        save_kv_cache: bool = True,
        start_f: Optional[int] = None,
        end_f: Optional[int] = None,
        frame_index: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, list]:
        """Streaming autoregressive forward over a chunk of latent frames.

        RoPE / camera / plücker are windowed to the chunk's GLOBAL frame range
        ``[start_f, end_f)``; a per-block 10-slot ``kv_cache`` carries recurrent
        state / concat-windows across chunks. Returns ``(out, new_cache)``.
        """
        if encoder_hidden_states is None:
            raise ValueError("SANA-WM forward_long requires encoder_hidden_states.")
        if timestep is None:
            raise ValueError("SANA-WM forward_long requires timestep.")

        if kv_cache is None:
            kv_cache = [[None] * _NUM_STREAM_CACHE_SLOTS for _ in self.blocks]

        B, C, T_raw, H_raw, W_raw = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        T = T_raw // p_t
        H = H_raw // p_h
        W = W_raw // p_w
        start = 0 if start_f is None else int(start_f)
        end = start + T if end_f is None else int(end_f)

        x = self.x_embedder(hidden_states.to(dtype=self.x_embedder.proj.weight.dtype))

        # Timestep AdaLN-single: force the framewise (B, 1, T) path so blocks
        # always apply per-frame modulation.
        if timestep.dim() == 1:
            timestep = timestep[:, None, None].expand(-1, 1, T)
        elif timestep.dim() == 2:
            timestep = timestep[:, None, :]
        t_emb, t6 = self._embed_timestep(timestep)
        y, encoder_attention_mask = self._embed_text(
            encoder_hidden_states, encoder_attention_mask, B
        )

        # window once per chunk so the RoPE, UCPE and plucker caches hit every step
        sources = (frame_index, camera_conditions, chunk_plucker)
        chunk_key = (start, end, T, H, W, B, x.device) + tuple(
            None if source is None else _tensor_cache_key(source) for source in sources
        )
        cached = None if torch.is_grad_enabled() else self._chunk_inputs_cache
        if cached is not None and cached[0] == chunk_key:
            freqs, camera_conditions, chunk_plucker = cached[2]
        else:
            # RoPE windowed to global frame positions [start, end)
            freqs = self._get_freqs_window(
                start, end, H, W, x.device, frame_index=frame_index
            )
            # Camera conditioning: slice to the chunk, co-windowed w/ freqs
            if camera_conditions is not None:
                if camera_conditions.shape[1] != T:
                    # .contiguous(): canonical layout regardless of how the caller
                    # built the full-length tensor, so batch and realtime windows are
                    # kernel-level identical (slice offset/stride changes the
                    # reduction order otherwise — measured 1e-7 seeds amplifying to
                    # %-level drift through the bf16 block stack).
                    camera_conditions = camera_conditions[:, start:end].contiguous()
                if camera_conditions.shape[0] != B:
                    camera_conditions = camera_conditions.repeat(
                        B // camera_conditions.shape[0], 1, 1
                    )
            # Plücker post-attn / input embedding, sliced to the chunk.
            if chunk_plucker is not None and chunk_plucker.shape[2] != T:
                chunk_plucker = chunk_plucker[
                    :, :, start:end
                ].contiguous()  # see camera note
            if chunk_plucker is not None and chunk_plucker.shape[0] != B:
                chunk_plucker = chunk_plucker.repeat(
                    B // chunk_plucker.shape[0], 1, 1, 1, 1
                )
            self._chunk_inputs_cache = (
                chunk_key,
                sources,
                (freqs, camera_conditions, chunk_plucker),
            )

        prope_fns = None
        if camera_conditions is not None:
            prope_fns = self._get_ucpe_apply_fns(
                camera_conditions, HW=(T, H, W), freqs=freqs
            )
        x, plucker_emb = self._apply_plucker(x, chunk_plucker)

        HW = (T, H, W)
        new_cache = []
        for i, block in enumerate(self.blocks):
            x, block_cache = block.forward_long(
                x,
                y,
                t6,
                HW,
                freqs,
                prope_fns,
                plucker_emb,
                encoder_attention_mask,
                kv_cache=kv_cache[i],
                save_kv_cache=save_kv_cache,
            )
            new_cache.append(block_cache)

        return self._unpatchify(self.final_layer(x, t_emb), HW), new_cache


EntryClass = SanaWMTransformer3DModel
