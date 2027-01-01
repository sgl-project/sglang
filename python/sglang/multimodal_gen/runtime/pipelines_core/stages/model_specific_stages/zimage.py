# SPDX-License-Identifier: Apache-2.0

import math

import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.utils.torch_utils import randn_tensor

from sglang.multimodal_gen.configs.task_type import ModelTaskType, get_request_task_type
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.diffusion_scheduler_utils import (
    clone_scheduler_runtime,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.image_encoding import (
    ImageVAEEncodingStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.precision import (
    autocast_context,
    autocast_enabled,
    resolve_precision,
    temporary_module_dtype,
)


class ZImageImg2ImgPreparationStage(PipelineStage):
    """Prepare the initial noisy latent and shortened flow-matching schedule."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        return [
            ComponentUse(
                self._component_stage_name(stage_name),
                "vae",
                target_dtype=resolve_precision(
                    server_args, "vae", precision_attr="vae_precision"
                ),
                # The text-to-image path never uses the VAE encoder.
                start_at_stage_entry=False,
                allow_prefetch=False,
            )
        ]

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        config = server_args.pipeline_config
        if get_request_task_type(batch, config) != ModelTaskType.I2I:
            return batch

        # Match ZImageImg2ImgPipeline in Diffusers. The scheduler belongs to this
        # request. Slice both arrays so that the common denoising stage can reset
        # the begin index to zero without stepping through the discarded sigmas.
        scheduler = clone_scheduler_runtime(batch.scheduler)
        num_steps = len(batch.timesteps)
        start_index = num_steps - math.ceil(num_steps * batch.strength)
        scheduler.timesteps = scheduler.timesteps[start_index:]
        scheduler.sigmas = scheduler.sigmas[start_index:]
        scheduler.set_begin_index(0)
        batch.scheduler = scheduler
        batch.timesteps = scheduler.timesteps
        batch.num_inference_steps = len(batch.timesteps)
        scheduler.num_inference_steps = batch.num_inference_steps
        # The disaggregated denoiser reconstructs the scheduler from raw sigmas.
        if batch.sigmas is not None:
            batch.sigmas = batch.sigmas[start_index:]

        if batch.latents is not None:
            return batch

        images = batch.condition_image
        if not isinstance(images, list):
            images = [images]
        if len(images) != 1 or images[0] is None:
            raise ValueError("Z-Image img2img requires exactly one input image")

        device = get_local_torch_device()
        vae_dtype = resolve_precision(
            server_args, "vae", precision_attr="vae_precision"
        )
        prompt_dtype = batch.prompt_embeds[0].dtype
        processor = VaeImageProcessor(
            vae_scale_factor=config.vae_config.get_vae_scale_factor()
            * config.PATCH_SIZE,
            do_convert_rgb=True,
        )
        image = processor.preprocess(
            images[0], height=batch.height, width=batch.width
        ).to(device=device)

        generator = batch.generator
        image_generator = generator[0] if isinstance(generator, list) else generator
        use_autocast = autocast_enabled(vae_dtype, server_args.disable_autocast)
        with self.use_declared_component(component_name="vae", module=self.vae) as vae:
            if config.vae_tiling:
                vae.enable_tiling()
            with (
                autocast_context(vae_dtype, server_args.disable_autocast),
                temporary_module_dtype(vae, vae_dtype, enabled=not use_autocast) as vae,
            ):
                posterior = vae.encode(image.to(dtype=vae_dtype)).latent_dist
                image_latents = posterior.sample(generator=image_generator)
            scale, shift = config.get_decode_scale_and_shift(
                image_latents.device, image_latents.dtype, vae
            )
            image_latents = ImageVAEEncodingStage.scale_and_shift_encode_latents(
                image_latents, scale, shift
            )

        # Match the reference img2img noise dtype, then use the native DiT's
        # singleton frame dimension and fp32 scheduler state.
        image_latents = image_latents.to(dtype=prompt_dtype).unsqueeze(2)
        image_latents = image_latents.expand(batch.batch_size, -1, -1, -1, -1)
        noise = randn_tensor(
            image_latents.shape, generator=generator, device=device, dtype=prompt_dtype
        )
        timestep = batch.timesteps[:1].expand(batch.batch_size)
        batch.latents = scheduler.scale_noise(image_latents, timestep, noise).to(
            dtype=config.get_latent_dtype(prompt_dtype)
        )
        return batch
