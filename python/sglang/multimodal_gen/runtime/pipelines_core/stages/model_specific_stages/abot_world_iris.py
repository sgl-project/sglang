# SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from sglang.multimodal_gen.runtime.cache.conditioning import (
    cached_encoder_call,
    conditioning_weights_epoch,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
    set_forward_context,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.dits.abot_world_iris import IrisLayerCache
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.realtime import (
    RealtimeImageVAEEncodingStage,
    RealtimeInputValidationStage,
    RealtimeTextEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.realtime.text_encoding import (
    RealtimeTextState,
)
from sglang.multimodal_gen.runtime.realtime.states import (
    RealtimeCausalDiTState,
    get_realtime_causal_dit_state,
)
from sglang.multimodal_gen.runtime.utils.common import upload_without_sync


class IrisInputStage(RealtimeInputValidationStage):
    def preprocess_condition_image(
        self, batch, server_args, condition_image_width, condition_image_height
    ):
        image = batch.condition_image
        if isinstance(image, list):
            if len(image) != 1:
                raise ValueError("Iris requires a single initial image")
            image = image[0]
        image = ImageOps.fit(
            image.convert("RGB"),
            (batch.width, batch.height),
            method=Image.Resampling.BICUBIC,
        )
        batch.condition_image = torch.from_numpy(np.array(image)).permute(2, 0, 1)[
            None, :, None
        ]


class IrisTextQKVMethod(UnquantizedLinearMethod):
    """Keep the original Wan projection for offline requests."""

    def apply(self, layer, x, bias=None):
        context = get_forward_context_or_none()
        batch = context.forward_batch if context is not None else None
        if batch is None or batch.session is None:
            return super().apply(layer, x, bias)
        # The reference uses three bias-free GEMMs. A fused GEMM changes BF16
        # rounding for the short local caption, including its only valid token.
        return torch.cat([F.linear(x, w) for w in layer.weight.chunk(3)], dim=-1)


class IrisTextEncodingStage(RealtimeTextEncodingStage):
    @torch.no_grad()
    def forward(self, batch, server_args):
        if batch.session is None:
            return super().forward(batch, server_args)

        state = None
        if (
            not server_args.disable_conditioning_cache
            and server_args.conditioning_cache_max_size_mb
        ):
            state = batch.session.get_or_create_state(RealtimeTextState)
            key = self._make_cache_key(batch)
            if state.cache_key == key and state.prompt_embeds is not None:
                return self._restore_cached_outputs(batch, state)

        with set_forward_context(0, None, batch):
            self._encode_captions(batch, server_args.pipeline_config)
        if state is not None:
            self._store_outputs(batch, state)
            state.cache_key = key
        return batch

    def _encode_segment(self, texts, length, config):
        encoder = self.text_encoders[0]
        device = get_local_torch_device()
        inputs = config.tokenize_prompt(
            [config.preprocess_text_funcs[0](text) for text in texts],
            self.tokenizers[0],
            dict(config.text_encoder_configs[0].tokenizer_kwargs, max_length=length),
        )

        def encode():
            self._begin_text_encoder_use(0)
            tokens = upload_without_sync(inputs, device)
            mask = tokens["attention_mask"]
            hidden = encoder(
                input_ids=tokens["input_ids"], attention_mask=mask
            ).last_hidden_state
            return hidden.masked_fill(~mask.bool().unsqueeze(-1), 0), mask

        result = cached_encoder_call(
            encoder,
            (dict(inputs),),
            {"iris_realtime": True, "device": str(device)},
            encode,
            namespace=self,
            share_in_group=True,
        )
        self.finish_unused_declared_component(
            component_name="text_encoder", module=encoder
        )
        return result

    def _encode_captions(self, batch, config):
        # Iris encodes global and local captions independently. Keyboard-only
        # controls have an empty local caption, whose EOS still conditions the DiT.
        prompts = [batch.prompt] if isinstance(batch.prompt, str) else batch.prompt
        global_embeds, global_mask = self._encode_segment(prompts, 384, config)
        local_embeds, local_mask = self._encode_segment([""], 128, config)
        size = global_embeds.shape[0]
        mask = torch.cat((global_mask, local_mask.expand(size, -1)), dim=1)
        batch.prompt_embeds = [
            torch.cat((global_embeds, local_embeds.expand(size, -1, -1)), dim=1)
        ]
        batch.prompt_attention_mask = [mask]
        batch.prompt_embeds_mask = [mask.bool()]
        batch.prompt_seq_lens = [config.seq_lens_from_text_conditioning_mask(mask)]


class IrisFirstFrameStage(RealtimeImageVAEEncodingStage):
    def component_uses(self, server_args, stage_name=None):
        # Only the initial block needs the full Wan encoder.
        return [
            ComponentUse(
                self._component_stage_name(stage_name),
                "vae",
                start_at_stage_entry=False,
            )
        ]

    def _encode_condition_image(self, batch, server_args):
        if batch.condition_image is None:
            raise ValueError("Iris requires image_path")
        with self.use_declared_component(component_name="vae", module=self.vae) as vae:
            pixels = batch.condition_image.to(
                device=self.device, dtype=next(vae.parameters()).dtype
            )
            mean = vae.encode(pixels.mul(2 / 255).sub(1)).mode()
        scale, shift = server_args.pipeline_config.get_decode_scale_and_shift(
            mean.device, mean.dtype, vae
        )
        batch.image_latent = (mean - shift) * scale
        return batch


class IrisDenoisingStage(PipelineStage):
    def __init__(self, transformer, scheduler):
        super().__init__()
        self.transformer = transformer
        self.scheduler = scheduler

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    def component_uses(self, server_args, stage_name=None):
        return [
            ComponentUse(
                self._component_stage_name(stage_name),
                "transformer",
                memory_intensive=True,
            )
        ]

    def forward(self, batch, server_args):
        batch = server_args.pipeline_config.expand_conditioning_to_sample_batch(batch)
        with (
            self.use_declared_component(
                component_name="transformer", module=self.transformer
            ) as model,
            set_forward_context(0, None, batch, quality=batch.quality),
        ):
            batch.latents = self._generate(batch, model)
        return batch

    def _generate(self, batch, model):
        first = batch.image_latent
        context = batch.prompt_embeds[0]
        b = context.shape[0]
        first = first.expand(b, -1, -1, -1, -1)
        _, channels, _, h, w = first.shape
        state = (
            get_realtime_causal_dit_state(batch.session)
            if batch.session is not None
            else RealtimeCausalDiTState()
        )
        prefill = state.kv_cache is None
        text_kv_key = (conditioning_weights_epoch(), batch.prompt)
        if prefill:
            state.kv_cache = [IrisLayerCache() for _ in model.blocks]
        elif state.runtime_cache["text_kv_key"] != text_kv_key:
            # Reproject text after a prompt or LoRA change, keeping video history.
            for layer in state.kv_cache:
                layer.text_kv = None
        state.runtime_cache["text_kv_key"] = text_kv_key
        cache = state.kv_cache
        latents = [first] if prefill else []
        scheduler = self.scheduler
        if batch.flow_shift is not None:
            # Rebuild the shifted grid for this request without changing the default.
            scheduler = scheduler.from_config(scheduler.config, shift=batch.flow_shift)
        indices = [0, 250, 500, 750]
        steps = scheduler.timesteps[indices].to(first.device)
        sigmas = scheduler.sigmas[indices].to(first.device)
        clean_time = steps.new_zeros(b)
        generators = batch.generator

        def draw_noise():
            return torch.stack(
                [
                    torch.randn(
                        (3, channels, h, w),
                        generator=g,
                        dtype=first.dtype,
                        device=g.device,
                    ).to(first.device)
                    for g in generators
                ]
            )

        for index, keys in enumerate(batch.sampling_params.action_sequence):
            action = model.act_control_adapter(keys, h, w)
            if prefill and index == 0:
                model(first, clean_time, context, action, cache, commit=True)
            noisy = draw_noise()
            for i, step in enumerate(steps):
                self.check_cancelled(batch)
                flow = model(
                    noisy.transpose(1, 2), step.expand(b), context, action, cache
                ).transpose(1, 2)
                clean = (noisy.double() - sigmas[i].double() * flow.double()).to(
                    first.dtype
                )
                if i + 1 < len(steps):
                    noisy = scheduler.add_noise(
                        clean.flatten(0, 1),
                        draw_noise().flatten(0, 1),
                        steps[i + 1].expand(b * 3),
                    ).unflatten(0, (b, 3))
            block = clean.transpose(1, 2)
            latents.append(block)
            if batch.session is not None or index + 1 < len(
                batch.sampling_params.action_sequence
            ):
                model(block, clean_time, context, action, cache, commit=True)
        return torch.cat(latents, dim=2)
