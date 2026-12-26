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
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.image_encoding import (
    ImageVAEEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.input_validation import (
    InputValidationStage,
)


class IrisInputStage(InputValidationStage):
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


class IrisFirstFrameStage(ImageVAEEncodingStage):
    def forward(self, batch, server_args):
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
            if isinstance(model, torch.nn.Module):
                toggle_quality_fusions([model], batch.quality)
            batch.latents = self._generate(batch, model)
        return batch

    def _generate(self, batch, model):
        first = batch.image_latent
        context = batch.prompt_embeds[0]
        b = context.shape[0]
        first = first.expand(b, -1, -1, -1, -1)
        _, channels, _, h, w = first.shape
        cache = [IrisLayerCache() for _ in model.blocks]
        latents = [first]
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
            if index == 0:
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
            if index + 1 < len(batch.sampling_params.action_sequence):
                model(block, clean_time, context, action, cache, commit=True)
        return torch.cat(latents, dim=2)
