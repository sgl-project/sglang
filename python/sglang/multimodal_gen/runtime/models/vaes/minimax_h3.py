# SPDX-License-Identifier: Apache-2.0

import torch

from sglang.multimodal_gen.configs.models.vaes.minimax_h3_audio import (
    MiniMaxH3AudioVAEConfig,
)
from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import (
    MiniMaxH3VideoVAEConfig,
)
from sglang.multimodal_gen.runtime.cache.conditioning import cached_vae_call
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_audio_vae import (
    DacAudioVAE,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import (
    AutoencoderKLLegacy,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.fp8 import (
    inspect_fp8_scope,
    use_fp8_decoder,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae import (
    get_tile_parallel_state,
    tile_owners,
)
from sglang.multimodal_gen.runtime.platforms import current_platform


class MiniMaxH3VideoVAE(AutoencoderKLLegacy, LayerwiseOffloadableModuleMixin):
    layerwise_offload_dit_group_enabled = False
    # EncoderFCN3D indexes its down containers instead of calling them, so they
    # cannot host layerwise hooks. Keep the small encoder resident.
    layer_names = ["decoder.transformer_blocks"]

    def __init__(self, config: MiniMaxH3VideoVAEConfig) -> None:
        arch = config.arch_config
        parallel_decode_mode = config.resolved_parallel_decode_mode()
        use_tiled_decode = config.use_tiling and parallel_decode_mode == "tiled"
        super().__init__(
            in_channels=3,
            out_ch=3,
            ch=128,
            embed_dim=24,
            z_channels=24,
            use_3d_conv=True,
            zq_ch_encoder=None,
            zq_ch_decoder=None,
            num_res_blocks=2,
            num_res_blocks_decoder=None,
            ch_mult=[1, 2, 2, 4, 4, 8],
            space_down=[2, 2, 2, 2, 1, 1],
            space_up=[1, 2, 2, 2, 2, 1],
            time_down=[1, 2, 2, 1, 1, 1],
            time_up=None,
            padding_mode="reflect",
            padding_mode_t=None,
            use_t_isolated_gn=True,
            causal_encoder=True,
            causal_decoder=False,
            use_vit_decoder=True,
            vit_decoder_2d=arch.vit_decoder_2d,
            vit_decoder_kwargs=arch.vit_decoder_kwargs,
            load_encoder=config.load_encoder,
            shift_factor=0.0,
            scaling_factor=1.0,
            pixel_norm_type="imagenet",
            clip_length=arch.vae_clip_length,
            token_drop=arch.vae_token_drop,
            encoder_tiling=bool(arch.vae_encoder_tiling),
            decoder_tiling=use_tiled_decode,
            parallel_tiling=use_tiled_decode
            and config.use_parallel_decode
            and config.use_parallel_tiling
            and bool(arch.vae_parallel_tiling),
            decoder_tile_batch=config.decoder_tile_batch,
            window_batch=config.window_batch,
            tile_size=int(arch.vae_tile_size),
            tile_overlap_min=int(arch.vae_tile_overlap_min),
            encoder_parallel=False,
            decoder_parallel=False,
            chunk_dim=int(arch.vae_chunk_dim),
        )
        self.sglang_config = config
        self.use_parallel_decode = config.use_parallel_decode
        self.parallel_decode_mode = parallel_decode_mode
        # The tiled decode batches under this gate; the CUDA installer registers
        # it for use_vae_fast_path and adds its attention fusion, so other
        # platforms keep the one-tile-per-forward decode.
        self._sgl_gate = VaeFastPathGate()

    def prepare_decoder_autocast_weights(self, dtype) -> int:
        return self.decoder.prepare_autocast_linear_weights(dtype)

    def validate_decoder_fp8(self) -> int:
        return len(inspect_fp8_scope(self.decoder))

    def use_decoder_fp8(self, enabled: bool):
        return use_fp8_decoder(self.decoder, enabled)

    def validate_weight_update_source(self, *, weights_path: str | None) -> None:
        """Weight updates must not overlap a temporary FP8 decode."""
        del weights_path
        if self.decoder.fp8_installed:
            raise ValueError(
                "MiniMax-H3 video_vae has an active FP8 decode; "
                "retry the weight update after the request finishes"
            )


class MiniMaxH3ImageVAE(MiniMaxH3VideoVAE):
    """H3 CNN encoder with the 2D ViT image decoder (``vit_decoder_2d``)."""

    # encode() is only quant_conv(encoder(x)); tile assignment/gather and the
    # seeded posterior sample happen outside this shared cache boundary.
    conditioning_encode_is_rank_local = True

    def __init__(self, config: MiniMaxH3VideoVAEConfig) -> None:
        super().__init__(config)
        # Share the base VAE's gate so the CUDA installer's attention fusion
        # and this tiled image decode switch together.
        self.decode_fast_path_gate = self._sgl_gate
        register_vae_fast_path_gate(self, self.decode_fast_path_gate)

    def tiled_encode(self, x):
        encode = super().tiled_encode
        if x.ndim != 5 or x.shape[2] != 1:
            return encode(x)
        # Returning early on one tile rank would skip its all-gather.
        if self.parallel_tiling and get_tile_parallel_state()[1] > 1:
            return encode(x)
        # The request generator samples this posterior after tile assembly.
        # On a miss, unchanged tiles can still hit their own cache entries.
        return cached_vae_call(
            self, "tiled_image_moments", (x,), lambda: encode(x), nested=True
        )

    def _run_tile_tasks(
        self, tiles, tile_indices, forward_fn, cls_agg=None, *, tile_batch: int = 1
    ):
        # Reuse native overlapping-tile assembly and batched ViT attention.
        # Bound activation memory as the image canvas grows. Exact requests and
        # non-NPU encoding retain their original scheduling and numerical path.
        if (
            self._sgl_gate.enabled
            and not self.training
            and tile_indices
            and current_platform.tensor_on_device(tiles[0])
        ):
            if forward_fn == self.decode and (
                current_platform.is_cuda_alike() or current_platform.is_npu()
            ):
                tile_rank, tile_world_size = get_tile_parallel_state()
                parallel_decode = (
                    self.use_parallel_decode
                    and self.sglang_config.use_parallel_tiling
                    and not self.parallel_tiling
                    and 1 < tile_world_size <= len(tiles)
                    and tile_indices == list(range(len(tiles)))
                )
                if parallel_decode:
                    owners = tile_owners(len(tiles), tile_world_size)
                    tile_indices = self._local_tile_indices(owners, tile_rank)
                # The 4K image decoder fits in one pass on SM103. Keep the
                # smaller batches for memory mode and distributed decode.
                chunk_size = max(1, 128 // tiles[0].shape[0])
                if (
                    tile_world_size == 1
                    and self.decoder_tile_batch == 64
                    and len(tile_indices) == 441
                    and tiles[0].shape == (1, 24, 1, 16, 16)
                    and current_platform.is_cuda()
                    and torch.cuda.get_device_capability(tiles[0].device) == (10, 3)
                ):
                    chunk_size = len(tile_indices)
                outputs = super()._run_tile_tasks(
                    tiles, tile_indices, forward_fn, cls_agg, tile_batch=chunk_size
                )
                if parallel_decode:
                    return self._all_gather_tiled_results(outputs, owners)
                return outputs
            if forward_fn == self.encode and current_platform.is_npu():
                # VisualEncodingStage runs on the owner rank only, so never issue
                # collectives here; batch up to 16 encoder tiles per NPU forward to
                # amortize Conv2d/GroupNorm launch and cache-hash overhead.
                encode_tile_batch = max(1, 16 // tiles[0].shape[0])
                return super()._run_tile_tasks(
                    tiles,
                    tile_indices,
                    forward_fn,
                    cls_agg,
                    tile_batch=encode_tile_batch,
                )
        return super()._run_tile_tasks(
            tiles, tile_indices, forward_fn, cls_agg, tile_batch=tile_batch
        )

    def prepare_decoder_autocast_weights(self, dtype) -> int:
        # Cast every decoder-side parameter and floating buffer to ``dtype``,
        # as diffusers from_pretrained(torch_dtype=...) does.
        stale = sum(
            tensor.is_floating_point() and tensor.dtype != dtype
            for module in (self.post_quant_conv, self.decoder)
            for tensor in (*module.parameters(), *module.buffers())
        )
        if stale:
            self.post_quant_conv.to(dtype)
            self.decoder.to(dtype)
        return stale

    @torch.no_grad()
    def decode_image_raw(self, raw_latents: torch.Tensor) -> torch.Tensor:
        """Raw BC1HW latents to BCHW pixels: BF16 decoder under BF16 autocast."""
        self.prepare_decoder_autocast_weights(torch.bfloat16)
        with torch.autocast(device_type=raw_latents.device.type, dtype=torch.bfloat16):
            decoded = self.decode_base(raw_latents, process_image=True, frame_num=1)
        return self.processor.revert_tensor(decoded).squeeze(2)


class MiniMaxH3AudioVAE(DacAudioVAE, LayerwiseOffloadableModuleMixin):
    layerwise_offload_dit_group_enabled = False
    # BigVGAN stores each executable upsampler inside a one-element ModuleList.
    # The outer ``decoder.ups`` containers are indexed but never called, so hooks
    # must target the inner lists whose ConvTranspose1d modules run forward.
    layer_names = [
        "encoder.block",
        *(f"decoder.ups.{index}" for index in range(7)),
        "decoder.resblocks",
    ]

    def __init__(self, config: MiniMaxH3AudioVAEConfig) -> None:
        super().__init__(
            encoder_dim=64,
            encoder_rates=[2, 4, 4, 5, 5],
            latent_dim=2048,
            decoder_dim=1024,
            decoder_rates=[5, 5, 2, 2, 2, 2, 2],
            sample_rate=32000,
            vae_latent_channels=32,
            attn_proj=True,
            decoder_type="bigvgan",
        )
        self.config = config


EntryClass = [MiniMaxH3VideoVAE, MiniMaxH3ImageVAE, MiniMaxH3AudioVAE]

__all__ = ["MiniMaxH3AudioVAE", "MiniMaxH3ImageVAE", "MiniMaxH3VideoVAE"]
