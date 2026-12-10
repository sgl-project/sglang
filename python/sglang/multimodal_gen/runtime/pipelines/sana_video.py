# SPDX-License-Identifier: Apache-2.0
"""SANA-Video text-to-video pipeline."""

from dataclasses import replace

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.sana_video import (
    pad_sana_video_prompt_to_default_width,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed.cfg_policy import CFGBranch, CFGPolicy
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency import (
    RESIDENT,
)
from sglang.multimodal_gen.runtime.models.dits.sana_video import (
    SanaVideoTransformer3DModel,
)
from sglang.multimodal_gen.runtime.pipelines_core import LoRAPipeline
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import (
    DenoisingStage,
    InputValidationStage,
    TextEncodingStage,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs

SANA_VIDEO_COMPLEX_HUMAN_INSTRUCTION = (
    "Given a user prompt, generate an 'Enhanced prompt' that provides detailed "
    "visual descriptions suitable for video generation. Evaluate the level of "
    "detail in the user prompt:\n"
    "- If the prompt is simple, focus on adding specifics about colors, shapes, "
    "sizes, textures, motion, and temporal relationships to create vivid and "
    "dynamic scenes.\n"
    "- If the prompt is already detailed, refine and enhance the existing details "
    "slightly without overcomplicating.\n"
    "Here are examples of how to transform or refine prompts:\n"
    "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat slowly "
    "settling into a curled position, peacefully falling asleep on a warm sunny "
    "windowsill, with gentle sunlight filtering through surrounding pots of "
    "blooming red flowers.\n"
    "- User Prompt: A busy city street -> Enhanced: A bustling city street scene "
    "at dusk, featuring glowing street lamps gradually lighting up, a diverse "
    "crowd of people in colorful clothing walking past, and a double-decker bus "
    "smoothly passing by towering glass skyscrapers.\n"
    "Please generate only the enhanced description for the prompt below and avoid "
    "including any additional commentary or evaluations:\n"
    "User Prompt: "
)

_DEFAULT_PROMPT_LENGTH = 300
_COMPACT_PROMPT_LENGTH = 64


def select_sana_video_prompt_window(
    tensor: torch.Tensor, max_sequence_length: int
) -> torch.Tensor:
    """Keep the BOS token and the final prompt window, matching Diffusers."""
    if tensor.shape[1] < max_sequence_length:
        raise ValueError(
            f"Encoded prompt has {tensor.shape[1]} tokens, expected at least "
            f"{max_sequence_length}"
        )
    if max_sequence_length == 1:
        return tensor[:, :1]
    return torch.cat([tensor[:, :1], tensor[:, -(max_sequence_length - 1) :]], dim=1)


def _compact_sana_video_text_outputs(outputs, max_sequence_length: int):
    """Compact default SANA outputs only when both masks mark the suffix empty."""
    if max_sequence_length != _DEFAULT_PROMPT_LENGTH:
        return outputs
    if not isinstance(outputs, (list, tuple)) or len(outputs) != 5:
        return outputs

    embedding_slot, attention_mask_slot, _, hidden_states_mask_slot, _ = outputs
    if not all(
        isinstance(slot, (list, tuple)) and len(slot) == 1
        for slot in (embedding_slot, attention_mask_slot, hidden_states_mask_slot)
    ):
        return outputs

    embeddings = embedding_slot[0]
    attention_mask = attention_mask_slot[0]
    hidden_states_mask = hidden_states_mask_slot[0]
    if (
        not torch.is_tensor(embeddings)
        or embeddings.ndim != 3
        or embeddings.shape[1] != _DEFAULT_PROMPT_LENGTH
        or not torch.is_tensor(attention_mask)
        or attention_mask.ndim != 2
        or not torch.is_tensor(hidden_states_mask)
        or hidden_states_mask.ndim != 2
        or attention_mask.shape != embeddings.shape[:2]
        or hidden_states_mask.shape != embeddings.shape[:2]
    ):
        return outputs

    suffix_is_masked = (attention_mask[:, _COMPACT_PROMPT_LENGTH:] == 0).all()
    suffix_is_masked &= (hidden_states_mask[:, _COMPACT_PROMPT_LENGTH:] == 0).all()
    if not bool(suffix_is_masked.item()):
        return outputs

    compacted = list(outputs)
    compacted[0] = type(embedding_slot)((embeddings[:, :_COMPACT_PROMPT_LENGTH],))
    compacted[1] = type(attention_mask_slot)(
        (attention_mask[:, :_COMPACT_PROMPT_LENGTH],)
    )
    compacted[3] = type(hidden_states_mask_slot)(
        (hidden_states_mask[:, :_COMPACT_PROMPT_LENGTH],)
    )
    return tuple(compacted) if isinstance(outputs, tuple) else compacted


class SanaVideoTextEncodingStage(TextEncodingStage):
    """Apply SANA-Video's asymmetric positive/negative prompt encoding."""

    @staticmethod
    def _normalize_text(text: str | list[str]) -> str | list[str]:
        if isinstance(text, str):
            return text.lower().strip()
        return [item.lower().strip() for item in text]

    def _encode_negative_text(self, batch, server_args, all_indices):
        outputs = self.encode_text(
            self._normalize_text(batch.negative_prompt),
            server_args,
            encoder_index=all_indices,
            return_attention_mask=True,
            max_length=batch.max_sequence_length or 300,
        )
        return outputs

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        assert batch.prompt is not None
        self.tokenizers[0].padding_side = "right"
        all_indices = list(range(len(self.text_encoders)))
        max_sequence_length = batch.max_sequence_length or 300
        prompt = self._normalize_text(batch.prompt)
        prompt_list = [prompt] if isinstance(prompt, str) else prompt
        enhanced_prompt = [
            SANA_VIDEO_COMPLEX_HUMAN_INSTRUCTION + item for item in prompt_list
        ]
        instruction_tokens = len(
            self.tokenizers[0].encode(SANA_VIDEO_COMPLEX_HUMAN_INSTRUCTION)
        )
        encoded_length = instruction_tokens + max_sequence_length - 2
        positive_outputs = list(
            self.encode_text(
                enhanced_prompt,
                server_args,
                encoder_index=all_indices,
                return_attention_mask=True,
                max_length=encoded_length,
            )
        )

        for output_index in (0, 1, 3):
            positive_outputs[output_index] = [
                select_sana_video_prompt_window(tensor, max_sequence_length)
                for tensor in positive_outputs[output_index]
            ]
        positive_outputs[4] = [
            [int(value) for value in mask.sum(dim=1).tolist()]
            for mask in positive_outputs[1]
        ]
        positive_outputs = _compact_sana_video_text_outputs(
            positive_outputs, max_sequence_length
        )

        self._append_positive_text_outputs(batch, *positive_outputs)
        if batch.do_classifier_free_guidance:
            negative_outputs = self._encode_negative_text(
                batch, server_args, all_indices
            )
            negative_outputs = _compact_sana_video_text_outputs(
                negative_outputs, max_sequence_length
            )
            self._append_negative_text_outputs(
                batch,
                positive_outputs[0],
                *negative_outputs,
            )
        return batch


class SanaVideoDenoisingStage(DenoisingStage):
    def _prepare_denoising_loop(self, batch: Req, server_args: ServerArgs):
        ctx = super()._prepare_denoising_loop(batch, server_args)

        if (
            not server_args.enable_breakable_cuda_graph
            or envs.SGLANG_DIFFUSION_BCG_MAX_ENTRIES != 1
        ):
            return ctx

        pos_cond_kwargs = pad_sana_video_prompt_to_default_width(
            ctx.pos_cond_kwargs
        )
        neg_cond_kwargs = (
            pad_sana_video_prompt_to_default_width(ctx.neg_cond_kwargs)
            if batch.do_classifier_free_guidance
            else ctx.neg_cond_kwargs
        )

        if (
            pos_cond_kwargs is ctx.pos_cond_kwargs
            and neg_cond_kwargs is ctx.neg_cond_kwargs
        ):
            return ctx

        ctx.pos_cond_kwargs = pos_cond_kwargs
        ctx.neg_cond_kwargs = neg_cond_kwargs
        ctx.cfg_policy = server_args.pipeline_config.cfg_policy.build(
            batch,
            ctx.image_kwargs,
            pos_cond_kwargs,
            neg_cond_kwargs,
        )
        return ctx

    def set_profile_stage_name(self, stage_name: str) -> None:
        # Keep legacy profiler labels alongside the registered denoising_stage name.
        if stage_name == type(self).__name__:
            stage_name = DenoisingStage.__name__
        super().set_profile_stage_name(stage_name)

    def _run_denoising_step(self, ctx, step, batch, server_args):
        policy = ctx.cfg_policy
        pipeline = self.pipeline() if self.pipeline is not None else None
        if (
            type(policy) is not CFGPolicy
            or len(policy.branches) != 2
            or any(type(branch) is not CFGBranch for branch in policy.branches)
            or not policy.branches[0].is_conditional
            or policy.branches[1].is_conditional
            or (ctx.extra.get("cfg_gate_state") or {}).get("active")
            or not ctx.latents.is_cuda
            or ctx.latents.shape[0] != 1
            or ctx.target_dtype != torch.bfloat16
            or type(step.current_model) is not SanaVideoTransformer3DModel
            or step.current_model.training
            or torch.is_grad_enabled()
            or batch.sampling_params.quality != "lossless"
            or batch.enable_teacache
            or batch.enable_spectrum
            or self._cache_dit_enabled
            or server_args.num_gpus != 1
            or server_args.enable_breakable_cuda_graph
            or server_args.enable_torch_compile
            or server_args.use_fsdp_inference
            or server_args.residency_mode("transformer") != RESIDENT
            or self._dit_streams_when_serving(step.current_model)
            or server_args.quantization
            or server_args.component_quantizations
            or pipeline is None
            or pipeline.is_lora_set()
        ):
            return super()._run_denoising_step(ctx, step, batch, server_args)
        # Both standard CFG branches receive the same tensors in the base step.
        # The first cross-attention is the first operation that reads text.
        prefix = []
        ctx.cfg_policy = replace(
            policy,
            branches=[
                replace(
                    branch, kwargs={**branch.kwargs, "first_block_cfg_prefix": prefix}
                )
                for branch in policy.branches
            ],
        )
        try:
            return super()._run_denoising_step(ctx, step, batch, server_args)
        finally:
            ctx.cfg_policy = policy
            prefix.clear()


class SanaVideoPipeline(LoRAPipeline, ComposedPipelineBase):
    pipeline_name = "SanaVideoPipeline"
    _required_config_modules = [
        "text_encoder",
        "tokenizer",
        "vae",
        "transformer",
        "scheduler",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_stage(InputValidationStage())
        self.add_stage(
            SanaVideoTextEncodingStage(
                text_encoders=[self.get_module("text_encoder")],
                tokenizers=[self.get_module("tokenizer")],
            ),
            "prompt_encoding_stage_primary",
        )
        self.add_standard_timestep_preparation_stage()
        self.add_standard_latent_preparation_stage()
        self.add_stage_factory(
            RoleType.DENOISER,
            lambda: SanaVideoDenoisingStage(
                self.get_module("transformer"),
                self.get_module("scheduler"),
                pipeline=self,
                vae=self.get_module("vae"),
            ),
            "denoising_stage",
        )
        self.add_standard_decoding_stage()


EntryClass = SanaVideoPipeline
