# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
from diffusers.image_processor import VaeImageProcessor

from sglang.multimodal_gen.configs.pipeline_configs.qwen_image import (
    QwenImageEditPlusPipelineConfig,
    QwenImagePipelineConfig,
    QwenImageTatamiPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.lora import (
    LoRAAdapterRequest,
    parse_lora_paths,
)
from sglang.multimodal_gen.configs.sample.qwenimage import (
    QwenImageEditPlusSamplingParams,
    QwenImageSamplingParams,
    QwenImageTatamiSamplingParams,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_image_to_image_velocity import (
    ImageToImageVelocityScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core import LoRAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.diffusion_scheduler_utils import (
    calculate_linear_shift,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.image_encoding import (
    ImageVAEEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.input_validation import (
    InputValidationStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.qwen_image_layered import (
    QwenImageLayeredBeforeDenoisingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.qwen_image_tatami import (
    CleanImageLatentPreparationStage,
    PrecomputedPromptEmbedsStage,
    RoutedDecoderDecodingStage,
    load_decoder_vaes,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.progressive_resolution.qwen_image import (
    QwenImageProgressiveDenoisingStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision_types import PRECISION_TO_TYPE

logger = init_logger(__name__)


def prepare_mu(batch: Req, server_args: ServerArgs):
    height = batch.height
    width = batch.width
    vae_scale_factor = server_args.pipeline_config.vae_config.vae_scale_factor
    image_seq_len = (int(height) // vae_scale_factor // 2) * (
        int(width) // vae_scale_factor // 2
    )
    return "mu", calculate_linear_shift(
        image_seq_len,
        max_seq_len=8192,
        max_shift=0.9,
    )


class QwenImagePipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "QwenImagePipeline"

    # Used when the checkpoint is a single safetensors file with no
    # model_index.json to derive these from.
    pipeline_config_cls = QwenImagePipelineConfig
    sampling_params_cls = QwenImageSamplingParams

    _required_config_modules = [
        "text_encoder",
        "tokenizer",
        "vae",
        "transformer",
        "scheduler",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_standard_t2i_stages(
            prepare_extra_timestep_kwargs=[prepare_mu],
            progressive_denoising_stage_cls=QwenImageProgressiveDenoisingStage,
        )


class QwenImageEditPipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "QwenImageEditPipeline"

    _required_config_modules = [
        "processor",
        "scheduler",
        "text_encoder",
        "tokenizer",
        "transformer",
        "vae",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        text_encoder = self.get_module("text_encoder")
        visual = getattr(getattr(text_encoder, "model", None), "visual", None)
        # An offloaded encoder is built on CPU; rebuild the vision frequency
        # table on the GPU so edits match the GPU-resident encoder. Edit-2509
        # keeps the table its consistency reference was generated with.
        if (
            visual is not None
            and type(server_args.pipeline_config) is not QwenImageEditPlusPipelineConfig
        ):
            visual.rotary_pos_emb.recompute_on_device_change = True
        vae_image_processor = VaeImageProcessor(
            vae_scale_factor=server_args.pipeline_config.vae_config.arch_config.vae_scale_factor
            * 2
        )

        self.add_standard_ti2i_stages(
            vae_image_processor=vae_image_processor,
            prompt_encoding="image_encoding",
            image_processor_key="processor",
            prompt_text_encoder_key="text_encoder",
            prepare_extra_timestep_kwargs=[prepare_mu],
        )


class QwenImageEditPlusPipeline(QwenImageEditPipeline):
    pipeline_name = "QwenImageEditPlusPipeline"

    # Used when the checkpoint is a single safetensors file with no
    # model_index.json to derive these from.
    pipeline_config_cls = QwenImageEditPlusPipelineConfig
    sampling_params_cls = QwenImageEditPlusSamplingParams


class QwenImageTatamiPipeline(LoRAPipeline, ComposedPipelineBase):
    """Texture image to PBR map in one step, for the Comfy Tatami LoRAs.

    Reference: ComfyUI's image_tatami_i2mat workflow,
    https://github.com/Comfy-Org/workflow_templates/blob/e52633be89a8079ed74e1bfe9b5226accfa2e00f/templates/image_tatami_i2mat.json
    """

    pipeline_name = "QwenImageTatamiPipeline"
    pipeline_config_cls = QwenImageTatamiPipelineConfig
    sampling_params_cls = QwenImageTatamiSamplingParams

    # The prompt embedding is precomputed, so no text encoder is loaded.
    _required_config_modules = ["transformer", "vae"]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.server_args.pipeline_config.preload_preset_loras:
            self._preload_preset_loras()

    def _preload_preset_loras(self) -> None:
        names = list(self.server_args.pipeline_config.presets)
        capacity = self.server_args.max_device_loras
        if len(names) > capacity:
            # preloading more would only evict the first ones again
            logger.warning(
                "%d presets and --max-device-loras is %d: preloading %s; the "
                "others load on their first request",
                len(names),
                capacity,
                names[:capacity],
            )
        for name in names[:capacity]:
            self.apply_request_lora((LoRAAdapterRequest(name=name),))
        self.apply_request_lora(None)

    def initialize_pipeline(self, server_args: ServerArgs):
        self.modules["scheduler"] = ImageToImageVelocityScheduler()

    def create_pipeline_stages(self, server_args: ServerArgs):
        config = server_args.pipeline_config
        presets = config.all_presets()
        if not presets:
            raise ValueError(
                f"{self.pipeline_name} needs prompt_embeds_path or presets in the "
                "pipeline config (--pipeline-config-path)"
            )
        unregistered = sorted(
            set(config.presets) - set(parse_lora_paths(server_args.lora_paths))
        )
        if unregistered:
            raise ValueError(
                f"Presets {unregistered} have no LoRA: register each with "
                "--lora-paths NAME=PATH"
            )
        self.add_stage(InputValidationStage())
        self.add_stage(
            PrecomputedPromptEmbedsStage(
                prompt_embeds_paths=[preset.prompt_embeds_path for preset in presets],
                dtype=PRECISION_TO_TYPE[config.dit_precision],
            )
        )
        self.add_stage(ImageVAEEncodingStage(vae=self.get_module("vae")))
        self.add_stage(
            CleanImageLatentPreparationStage(
                scheduler=self.get_module("scheduler"),
                transformer=self.get_module("transformer"),
            )
        )
        self.add_standard_timestep_preparation_stage()
        self.add_standard_denoising_stage()
        vae_weights_paths = [
            preset.vae_weights_path
            for preset in presets
            if preset.vae_weights_path is not None
        ]
        if vae_weights_paths:
            self.add_standard_decoding_stage(
                stage_cls=RoutedDecoderDecodingStage,
                stage_kwargs={
                    "vaes": load_decoder_vaes(
                        self.get_module("vae"), server_args, vae_weights_paths
                    )
                },
            )
        else:
            self.add_standard_decoding_stage()


def prepare_mu_layered(batch: Req, server_args: ServerArgs):
    base_seqlen = 256 * 256 / 16 / 16
    mu = (batch.image_latent.shape[1] / base_seqlen) ** 0.5
    return "mu", mu


class QwenImageLayeredPipeline(QwenImageEditPipeline):
    pipeline_name = "QwenImageLayeredPipeline"

    _required_config_modules = [
        "text_encoder",
        "vae",
        "tokenizer",
        "processor",
        "transformer",
        "scheduler",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        def create_before_denoising_stage():
            stage = QwenImageLayeredBeforeDenoisingStage(
                vae=self.get_module("vae"),
                text_encoder=self.get_module("text_encoder"),
                tokenizer=self.get_module("tokenizer"),
                processor=self.get_module("processor"),
                transformer=self.get_module("transformer"),
                scheduler=self.get_module("scheduler"),
                vae_dtype=PRECISION_TO_TYPE[server_args.pipeline_config.vae_precision],
                text_encoder_dtype=PRECISION_TO_TYPE[
                    server_args.pipeline_config.text_encoder_precisions[0]
                ],
            )
            return stage

        self.add_stage_factory(
            RoleType.ENCODER,
            create_before_denoising_stage,
            "QwenImageLayeredBeforeDenoisingStage",
        )

        self.add_standard_timestep_preparation_stage(
            prepare_extra_kwargs=[prepare_mu_layered]
        )
        self.add_standard_denoising_stage()
        self.add_standard_decoding_stage()


EntryClass = [
    QwenImagePipeline,
    QwenImageEditPipeline,
    QwenImageEditPlusPipeline,
    QwenImageTatamiPipeline,
    QwenImageLayeredPipeline,
]
