# SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch
from PIL import Image, ImageOps

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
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
from sglang.multimodal_gen.runtime.realtime.states import (
    RealtimeCausalDiTState,
    get_realtime_causal_dit_state,
)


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


class IrisTextEncodingStage(RealtimeTextEncodingStage):
    def _encode_realtime_text(self, batch, server_args):
        def encode_segment(text, length):
            (embeds,), (mask,), _, _, (lengths,) = self.encode_text(
                text,
                server_args,
                max_length=length,
                padding="max_length",
                return_attention_mask=True,
                encoder_options={"separate_qkv": True},
            )
            # Wan postprocessing pads every encoder output back to 512.
            return embeds[:, :length], mask[:, :length], lengths

        # Iris encodes global and local captions independently. Keyboard-only
        # controls have an empty local caption, whose EOS still conditions the DiT.
        global_embeds, global_mask, global_lens = encode_segment(batch.prompt, 384)
        local_embeds, local_mask, local_lens = encode_segment("", 128)
        size = global_embeds.shape[0]
        mask = torch.cat((global_mask, local_mask.expand(size, -1)), dim=1)
        batch.prompt_embeds = [
            torch.cat((global_embeds, local_embeds.expand(size, -1, -1)), dim=1)
        ]
        batch.prompt_attention_mask = [mask]
        batch.prompt_embeds_mask = [mask.bool()]
        batch.prompt_seq_lens = [[n + local_lens[0] for n in global_lens]]
        return batch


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
        if prefill:
            state.kv_cache = [IrisLayerCache() for _ in model.blocks]
        elif state.runtime_cache["prompt"] != batch.prompt:
            # Only the text projections change. Keep the clean video history.
            for layer in state.kv_cache:
                layer.text_kv = None
        state.runtime_cache["prompt"] = batch.prompt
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
