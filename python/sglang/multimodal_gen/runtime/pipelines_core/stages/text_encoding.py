# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
"""
Prompt encoding stages for diffusion pipelines.

This module contains implementations of prompt encoding stages for diffusion pipelines.
"""

import inspect

import torch

from sglang.multimodal_gen.configs.models.encoders import BaseEncoderOutput
from sglang.multimodal_gen.configs.pipeline_configs.base import (
    PipelineConfig,
    TextConditioningOutput,
)
from sglang.multimodal_gen.configs.pipeline_configs.kandinsky6 import (
    Kandinsky6TI2VAPipelineConfig,
)
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.cache.conditioning import (
    cached_encoder_call,
    prefer_conditioning_cache,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_encoder_data_parallel_group,
    get_local_torch_device,
    get_replica_group,
    get_tp_group,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.encoders.base import (
    TextEncoder,
    encoder_dp_worthwhile,
    group_has_measured_topology,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.condition_encoding import (
    ConditionEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    StageValidators as V,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.common import upload_without_sync
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import (
    resolve_component_precision_override,
)

logger = init_logger(__name__)


def _data_parallel_text_encode(forward_fn, forward_kwargs: dict, group):
    """Each encoder copy encodes a batch slice, then all-gathers the outputs.

    An encoder copy may itself be TP-sharded. Corresponding TP ranks use the
    same batch-DP rank, so every rank in that TP group receives the same slice;
    the orthogonal batch-DP groups then gather the replicated encoder outputs.
    The batch is padded to a multiple of the DP degree and padding rows are
    dropped after the gather. Requires a TextEncoder (BaseEncoderOutput).
    """
    world = group.world_size
    rank = group.rank_in_group
    input_ids = forward_kwargs["input_ids"]
    bs = input_ids.shape[0]
    # fail fast on a cross-rank batch-size desync instead of hanging in the gather
    bs_sum = int(
        group.all_reduce(
            torch.tensor([bs], device=input_ids.device, dtype=torch.int64)
        ).item()
    )
    assert bs_sum == bs * world, (
        f"data-parallel text-encode batch size desynced across ranks "
        f"(rank {rank} bs={bs}, group sum={bs_sum} != {bs * world})"
    )
    chunk = (bs + world - 1) // world
    pad = chunk * world - bs

    def _shard(t):
        if not torch.is_tensor(t) or t.shape[0] != bs:
            return t
        if pad:
            t = torch.cat([t, t[:1].expand(pad, *t.shape[1:])], dim=0)
        return t[rank * chunk : (rank + 1) * chunk]

    local_out: BaseEncoderOutput = forward_fn(
        {k: _shard(v) for k, v in forward_kwargs.items()}
    )

    def _gather(t):
        if t is None:
            return None
        return group.all_gather(t.contiguous(), dim=0)[:bs]

    def _gather_seq(seq):
        return tuple(_gather(t) for t in seq) if seq is not None else None

    return BaseEncoderOutput(
        last_hidden_state=_gather(local_out.last_hidden_state),
        pooler_output=_gather(local_out.pooler_output),
        hidden_states=_gather_seq(local_out.hidden_states),
        attentions=_gather_seq(local_out.attentions),
        attention_mask=_gather(local_out.attention_mask),
    )


def _text_encoder_max_length_is_fixed(
    pipeline_config: PipelineConfig, encoder_index: int
) -> bool:
    """True when ``encoder_index``'s tokenizer ``max_length`` is
    architecturally fixed and must never be overridden by a request's
    ``max_sequence_length``.

    Flux v1's encoder 0 and Kandinsky6 TI2VA's encoder 1 are both CLIP with
    a fixed 77-token pooled-embedding context; overriding it corrupts CLIP
    tokenization. Every other encoder (Flux v1's encoder 1 T5, Kandinsky6's
    encoder 0 Reason1/Qwen, and every other pipeline's encoders) is meant to
    take the request's override, so this returns False for them.
    """
    if pipeline_config.is_flux_v1():
        return encoder_index == 0
    if isinstance(pipeline_config, Kandinsky6TI2VAPipelineConfig):
        return encoder_index == 1
    return False


def stack_tensors(name: str, tensors: list[torch.Tensor]) -> torch.Tensor:
    base_shape = list(tensors[0].shape)
    for tensor in tensors[1:]:
        if list(tensor.shape) != base_shape:
            raise ValueError(
                f"Cannot stack {name} with differing shapes: {[list(t.shape) for t in tensors]}"
            )
    return torch.stack(tensors, dim=0)


class TextEncodingStage(ConditionEncodingStage):
    """
    Stage for encoding text prompts into embeddings for diffusion models.

    This stage handles the encoding of text prompts into the embedding space
    expected by the diffusion model.
    """

    deduplicated_output_fields = (
        "prompt_embeds",
        "negative_prompt_embeds",
        "prompt_attention_mask",
        "negative_attention_mask",
        "prompt_embeds_mask",
        "negative_prompt_embeds_mask",
        "prompt_seq_lens",
        "negative_prompt_seq_lens",
        "pooled_embeds",
        "neg_pooled_embeds",
        "clip_embedding_pos",
        "clip_embedding_neg",
        "is_prompt_processed",
    )

    def build_dedup_fingerprint(self, batch: Req, server_args: ServerArgs):
        return (
            self.freeze_for_dedup(batch.prompt),
            self.freeze_for_dedup(batch.negative_prompt),
            bool(batch.do_classifier_free_guidance),
            self.freeze_for_dedup(batch.prompt_template),
            batch.max_sequence_length,
        )

    @classmethod
    def copy_stage_output(cls, value):
        # embeddings stay shared; nested metadata containers belong to each request
        if isinstance(value, list):
            return [cls.copy_stage_output(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cls.copy_stage_output(item) for item in value)
        if isinstance(value, dict):
            return {key: cls.copy_stage_output(item) for key, item in value.items()}
        return value

    def __init__(self, text_encoders, tokenizers) -> None:
        """
        Initialize the prompt encoding stage.

        """
        super().__init__()
        self.tokenizers = tokenizers
        self.text_encoders = text_encoders
        self._dp_choice_logged = False

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        return [
            ComponentUse(
                stage_name=stage_name,
                component_name="text_encoder" if i == 0 else f"text_encoder_{i + 1}",
                preferred_ready_after_request=i == 0,
                start_at_stage_entry=False,
                target_dtype=resolve_component_precision_override(
                    server_args,
                    "text_encoder" if i == 0 else f"text_encoder_{i + 1}",
                ),
            )
            for i in range(len(self.text_encoders))
        ]

    def get_or_compute_negative_text_embedding(
        self, batch: Req, server_args: ServerArgs, all_indices: list[int]
    ):
        """Encode negative conditioning through the shared encoder cache."""
        quality = getattr(
            getattr(batch, "sampling_params", None), "quality", "lossless"
        )
        with prefer_conditioning_cache():
            return self.encode_text(
                batch.negative_prompt,
                server_args,
                encoder_index=all_indices,
                return_attention_mask=True,
                allow_lossless=quality_allows(quality, "lossless"),
            )

    def _append_positive_text_outputs(
        self,
        batch: Req,
        prompt_embeds_list,
        prompt_masks_list,
        pooler_embeds_list,
        prompt_embeds_masks_list,
        prompt_seq_lens_list,
    ) -> None:
        for pe in prompt_embeds_list:
            batch.prompt_embeds.append(pe)

        for pe in pooler_embeds_list:
            batch.pooled_embeds.append(pe)

        if batch.prompt_attention_mask is None:
            batch.prompt_attention_mask = []
            for am in prompt_masks_list:
                batch.prompt_attention_mask.append(am)

        batch.prompt_embeds_mask = []
        batch.prompt_seq_lens = []
        for mask in prompt_embeds_masks_list:
            batch.prompt_embeds_mask.append(mask)
        for seq_lens in prompt_seq_lens_list:
            batch.prompt_seq_lens.append(seq_lens)

    def _append_negative_text_outputs(
        self,
        batch: Req,
        prompt_embeds_list,
        neg_embeds_list,
        neg_masks_list,
        neg_pooler_embeds_list,
        neg_embeds_masks_list,
        neg_seq_lens_list,
    ) -> None:
        assert batch.negative_prompt_embeds is not None

        # a single negative prompt can be shared across positive prompts.
        # 2-D embeddings (seq × dim, e.g. Z-Image single-prompt) carry no explicit
        # batch dimension; treat them as batch=1.
        target_batch_sizes = [
            1 if pe.ndim == 2 else pe.shape[0] for pe in prompt_embeds_list
        ]

        def align_negative_batch_dim(
            tensor: torch.Tensor, target_batch: int, name: str
        ) -> torch.Tensor:
            # 2-D: seq × dim with no batch dim — implicitly batch=1.
            if tensor.ndim == 2:
                if target_batch > 1:
                    return tensor.unsqueeze(0).repeat(target_batch, 1, 1)
                return tensor
            if tensor.shape[0] == target_batch:
                return tensor
            if tensor.shape[0] == 1 and target_batch > 1:
                return tensor.expand(target_batch, *tensor.shape[1:])
            raise ValueError(
                f"{name} batch dimension mismatch: got {tensor.shape[0]}, expected 1 or {target_batch}"
            )

        def align_negative_seq_lens(
            seq_lens: list[int], target_batch: int, name: str
        ) -> list[int]:
            if len(seq_lens) == target_batch:
                return [int(x) for x in seq_lens]
            if len(seq_lens) == 1 and target_batch > 1:
                return [int(seq_lens[0])] * target_batch
            raise ValueError(
                f"{name} batch dimension mismatch: got {len(seq_lens)}, expected 1 or {target_batch}"
            )

        for idx, ne in enumerate(neg_embeds_list):
            target_batch = target_batch_sizes[min(idx, len(target_batch_sizes) - 1)]
            ne = align_negative_batch_dim(ne, target_batch, "negative_prompt_embeds")
            batch.negative_prompt_embeds.append(ne)

        for idx, pe in enumerate(neg_pooler_embeds_list):
            target_batch = target_batch_sizes[min(idx, len(target_batch_sizes) - 1)]
            pe = align_negative_batch_dim(pe, target_batch, "negative_pooled_embeds")
            batch.neg_pooled_embeds.append(pe)
        if batch.negative_attention_mask is None:
            batch.negative_attention_mask = []
            for idx, nm in enumerate(neg_masks_list):
                target_batch = target_batch_sizes[min(idx, len(target_batch_sizes) - 1)]
                nm = align_negative_batch_dim(
                    nm, target_batch, "negative_attention_mask"
                )
                batch.negative_attention_mask.append(nm)

        batch.negative_prompt_embeds_mask = []
        batch.negative_prompt_seq_lens = []
        for idx, nm in enumerate(neg_embeds_masks_list):
            target_batch = target_batch_sizes[min(idx, len(target_batch_sizes) - 1)]
            nm = align_negative_batch_dim(
                nm, target_batch, "negative_prompt_embeds_mask"
            )
            batch.negative_prompt_embeds_mask.append(nm)
        for idx, seq_lens in enumerate(neg_seq_lens_list):
            target_batch = target_batch_sizes[min(idx, len(target_batch_sizes) - 1)]
            batch.negative_prompt_seq_lens.append(
                align_negative_seq_lens(
                    seq_lens, target_batch, "negative_prompt_seq_lens"
                )
            )

    def _can_batch_cfg_prompts(self, batch: Req, server_args: ServerArgs) -> bool:
        quality = getattr(
            getattr(batch, "sampling_params", None), "quality", "lossless"
        )
        if (
            not quality_allows(quality, "lossless")
            or not batch.do_classifier_free_guidance
            or not isinstance(batch.negative_prompt, str)
            or batch.max_sequence_length is not None
            or not self.text_encoders
            or not getattr(server_args, "disable_conditioning_cache", False)
        ):
            return False
        if not all(
            getattr(enc, "supports_cfg_batch_encode", False)
            for enc in self.text_encoders
        ):
            return False
        pipeline_cfg = server_args.pipeline_config
        if not getattr(pipeline_cfg, "supports_batched_cfg_tokenization", False):
            return False
        return True

    @torch.no_grad()
    def forward(
        self,
        batch: Req,
        server_args: ServerArgs,
    ) -> Req:
        """
        Encode the prompt into text encoder hidden states.
        """
        assert len(self.tokenizers) == len(self.text_encoders)
        assert len(self.text_encoders) == len(
            server_args.pipeline_config.text_encoder_configs
        )

        # Encode positive prompt with all available encoders
        assert batch.prompt is not None
        prompt_text: str | list[str] = batch.prompt

        all_indices: list[int] = list(range(len(self.text_encoders)))

        max_seq_length = batch.max_sequence_length
        quality = getattr(
            getattr(batch, "sampling_params", None), "quality", "lossless"
        )
        allow_lossless = quality_allows(quality, "lossless")

        if self._can_batch_cfg_prompts(batch, server_args):
            pos_texts = (
                [prompt_text] if isinstance(prompt_text, str) else list(prompt_text)
            )
            n_pos = len(pos_texts)
            assert isinstance(batch.negative_prompt, str)
            (
                all_embeds_list,
                all_masks_list,
                all_pooler_list,
                all_embeds_masks_list,
                all_seq_lens_list,
            ) = self.encode_text(
                pos_texts + [batch.negative_prompt],
                server_args,
                encoder_index=all_indices,
                return_attention_mask=True,
                max_length=None,
                allow_lossless=allow_lossless,
            )
            prompt_embeds_list = [e[:n_pos] for e in all_embeds_list]
            neg_embeds_list = [e[n_pos:] for e in all_embeds_list]
            prompt_masks_list = [
                m[:n_pos] if m is not None else None for m in all_masks_list
            ]
            neg_masks_list = [
                m[n_pos:] if m is not None else None for m in all_masks_list
            ]
            pooler_embeds_list = [
                p[:n_pos] if p is not None else None for p in all_pooler_list
            ]
            neg_pooler_embeds_list = [
                p[n_pos:] if p is not None else None for p in all_pooler_list
            ]
            prompt_embeds_masks_list = [
                m[:n_pos] if m is not None else None for m in all_embeds_masks_list
            ]
            neg_embeds_masks_list = [
                m[n_pos:] if m is not None else None for m in all_embeds_masks_list
            ]
            prompt_seq_lens_list = [
                s[:n_pos] if s is not None else None for s in all_seq_lens_list
            ]
            neg_seq_lens_list = [
                s[n_pos:] if s is not None else None for s in all_seq_lens_list
            ]
        else:
            (
                prompt_embeds_list,
                prompt_masks_list,
                pooler_embeds_list,
                prompt_embeds_masks_list,
                prompt_seq_lens_list,
            ) = self.encode_text(
                prompt_text,
                server_args,
                encoder_index=all_indices,
                return_attention_mask=True,
                max_length=max_seq_length,
                allow_lossless=allow_lossless,
            )

            if batch.do_classifier_free_guidance:
                assert isinstance(batch.negative_prompt, str)
                (
                    neg_embeds_list,
                    neg_masks_list,
                    neg_pooler_embeds_list,
                    neg_embeds_masks_list,
                    neg_seq_lens_list,
                ) = self.get_or_compute_negative_text_embedding(
                    batch, server_args, all_indices
                )

        self._append_positive_text_outputs(
            batch,
            prompt_embeds_list,
            prompt_masks_list,
            pooler_embeds_list,
            prompt_embeds_masks_list,
            prompt_seq_lens_list,
        )

        # Encode negative prompt if CFG is enabled
        if batch.do_classifier_free_guidance:
            self._append_negative_text_outputs(
                batch,
                prompt_embeds_list,
                neg_embeds_list,
                neg_masks_list,
                neg_pooler_embeds_list,
                neg_embeds_masks_list,
                neg_seq_lens_list,
            )

        return batch

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        """Verify text encoding stage inputs."""
        result = VerificationResult()
        result.add_check("prompt", batch.prompt, V.string_or_list_strings)
        result.add_check(
            "negative_prompt",
            batch.negative_prompt,
            lambda x: not batch.do_classifier_free_guidance or isinstance(x, str),
        )
        result.add_check(
            "do_classifier_free_guidance",
            batch.do_classifier_free_guidance,
            V.bool_value,
        )
        result.add_check("prompt_embeds", batch.prompt_embeds, V.is_list)
        result.add_check(
            "negative_prompt_embeds", batch.negative_prompt_embeds, V.none_or_list
        )
        return result

    def prepare_tokenizer_kwargs(self, tokenizer_kwargs, **kwargs):
        tok_kwargs = tokenizer_kwargs | kwargs

        return tok_kwargs

    def _begin_text_encoder_use(self, encoder_index: int) -> None:
        component_name = (
            "text_encoder"
            if encoder_index == 0
            else f"text_encoder_{encoder_index + 1}"
        )
        self.begin_declared_component_use(
            component_name=component_name,
            module=self.text_encoders[encoder_index],
        )

    def _forward_text_encoder(self, text_encoder, encoder_forward_kwargs):
        if not getattr(text_encoder, "uses_sglang_forward_context", True):
            return text_encoder(**encoder_forward_kwargs)

        with set_forward_context(current_timestep=0, attn_metadata=None):
            return text_encoder(**encoder_forward_kwargs)

    def _text_encode_dp_group(
        self, server_args, encoder_config, batch_size, text_encoder
    ):
        """group to data-parallel a batched text-encode over, or None

        DP splits the request batch across encoder copies and all-gathers the
        outputs. A non-folded native encoder uses the DiT TP group, so this uses
        the orthogonal non-TP ranks inside the same pipeline replica. It never
        mixes requests across pipeline replicas and composes with DiT TP.
        """
        if server_args.encoder_parallel not in ("auto", "dp"):
            return None
        # A folded encoder has one TP copy spanning its folding group, so there
        # are no independent copies over which to split the batch.
        if encoder_config.parallel_folding_mode is not None:
            return None
        # the gather rebuilds a BaseEncoderOutput, which only a TextEncoder
        # forward produces -- a raw transformers encoder returns its own output
        # type (e.g. Qwen2_5_VLCausalLMOutputWithPast). isinstance first: the
        # loader can return such an encoder, which carries no dp attribute.
        if not isinstance(text_encoder, TextEncoder):
            return None
        if not text_encoder.supports_dp_encode:
            return None
        group = get_encoder_data_parallel_group()
        if group is None or group.world_size <= 1:
            return None
        # explicit dp trusts the operator on an unmeasured topology; auto does not
        measured = server_args.encoder_parallel == "dp" or group_has_measured_topology(
            group
        )
        if not encoder_dp_worthwhile(encoder_config, batch_size, measured):
            return None
        self._log_dp_choice(batch_size, group.world_size)
        return group

    def _log_dp_choice(self, batch_size: int, world_size: int) -> None:
        if self._dp_choice_logged:
            return
        self._dp_choice_logged = True
        logger.info(
            "encoder_parallel: data-parallel text encode over %d encoder copies "
            "(batch %d). Measured 1.9x on the encode stage at batch 2/4/8 "
            "(2xH100, T5-XXL width) with max_abs_diff=0 against the replicated "
            "forward.",
            world_size,
            batch_size,
        )

    @torch.no_grad()
    def encode_text(
        self,
        text: str | list[str],
        server_args: ServerArgs,
        encoder_index: int | list[int] | None = None,
        return_attention_mask: bool = False,
        return_type: str = "list",  # one of: "list", "dict", "stack"
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        max_length: int | None = None,
        truncation: bool | None = None,
        padding: bool | str | None = None,
        allow_lossless: bool = False,
    ):
        """
        Encode plain text using selected text encoder(s) and return embeddings.

        Args:
            text: A single string or a list of strings to encode.
            server_args: The inference arguments providing pipeline config,
                including tokenizer and encoder settings, preprocess and postprocess
                functions.
            encoder_index: Encoder selector by index. Accepts an int or list of ints.
            return_attention_mask: If True, also return attention masks for each
                selected encoder.
            return_type: "list" (default) returns a list aligned with selection;
                "dict" returns a dict keyed by encoder index as a string; "stack" stacks along a
                new first dimension (requires matching shapes).
            device: Optional device override for inputs; defaults to local torch device.
            dtype: Optional dtype to cast returned embeddings to.
            max_length: Optional per-call tokenizer override.
            truncation: Optional per-call tokenizer override.
            padding: Optional per-call tokenizer override.

        Returns:
            Depending on return_type and return_attention_mask:
            - list: (embeds, pooler_outputs) or
              (embeds, attention_masks, pooler_outputs, embeds_masks, seq_lens)
            - dict: Dict[str, Tensor] or (Dict[str, Tensor], Dict[str, Tensor])
            - stack: Tensor of shape [num_encoders, ...] or a tuple with stacked
              attention masks

            `embeds_masks` and `seq_lens` are aligned with postprocessed
            embeddings for variable-length text conditioning.
        """

        assert len(self.tokenizers) == len(self.text_encoders)
        assert len(self.text_encoders) == len(
            server_args.pipeline_config.text_encoder_configs
        )

        # Resolve selection into indices
        if encoder_index is None:
            indices: list[int] = [0]
        elif isinstance(encoder_index, int):
            indices = [encoder_index]
        else:
            indices = list(encoder_index)

        # Validate indices are within range
        num_encoders = len(self.text_encoders)
        for idx in indices:
            if idx < 0 or idx >= num_encoders:
                raise IndexError(
                    f"encoder index {idx} out of range [0, {num_encoders - 1}]"
                )

        # Normalize input to list[str]
        assert isinstance(text, str | list)
        if isinstance(text, str):
            texts: list[str] = [text]
        else:
            texts = text

        embeds_list: list[torch.Tensor] = []
        pooled_embeds_list: list[torch.Tensor] = []

        attn_masks_list: list[torch.Tensor | None] = []
        embeds_masks_list: list[torch.Tensor] = []
        seq_lens_list: list[list[int]] = []

        preprocess_funcs = server_args.pipeline_config.preprocess_text_funcs
        postprocess_funcs = server_args.pipeline_config.postprocess_text_funcs
        text_encoder_extra_args = server_args.pipeline_config.text_encoder_extra_args
        encoder_cfgs = server_args.pipeline_config.text_encoder_configs

        if return_type not in ("list", "dict", "stack"):
            raise ValueError(
                f"Invalid return_type '{return_type}'. Expected one of: 'list', 'dict', 'stack'"
            )

        target_device = device if device is not None else get_local_torch_device()

        for i in indices:
            tokenizer = self.tokenizers[i]
            text_encoder = self.text_encoders[i]
            encoder_config = encoder_cfgs[i]
            preprocess_func = preprocess_funcs[i]
            postprocess_func = postprocess_funcs[i]
            text_encoder_extra_arg = (
                text_encoder_extra_args[i]
                if i < len(text_encoder_extra_args) and text_encoder_extra_args[i]
                else {}
            )

            if preprocess_func is not None:
                processed_text_list: list[str] = [
                    preprocess_func(prompt_str) for prompt_str in texts
                ]
            else:
                processed_text_list = texts

            # Prepare tokenizer args
            tok_kwargs = self.prepare_tokenizer_kwargs(
                encoder_config.tokenizer_kwargs,
                **text_encoder_extra_arg,
            )
            # Pass max_length to tokenizer if specified in the request, except
            # for a text encoder whose context is architecturally fixed (see
            # _text_encoder_max_length_is_fixed).
            if max_length is not None and not _text_encoder_max_length_is_fixed(
                server_args.pipeline_config, i
            ):
                tok_kwargs["max_length"] = max_length
            if truncation is not None:
                tok_kwargs["truncation"] = truncation
            if padding is not None:
                tok_kwargs["padding"] = padding

            text_inputs: dict = server_args.pipeline_config.tokenize_prompt(
                processed_text_list, tokenizer, tok_kwargs
            )
            # match host tokens before preparing weights or uploading encoder inputs
            host_inputs = text_inputs
            cache_inputs = dict(host_inputs)
            dp_group = self._text_encode_dp_group(
                server_args,
                encoder_config,
                host_inputs["input_ids"].shape[0],
                text_encoder,
            )

            def encode_conditioning():
                text_inputs = upload_without_sync(host_inputs, target_device)

                input_ids = text_inputs["input_ids"]
                attention_mask = (
                    server_args.pipeline_config.get_text_encoder_attention_mask(
                        text_inputs, i
                    )
                )
                encoder_forward_kwargs = {
                    "input_ids": input_ids,
                    "output_hidden_states": True,
                }
                if attention_mask is not None:
                    encoder_forward_kwargs["attention_mask"] = attention_mask
                encoder_params = inspect.signature(text_encoder.forward).parameters
                if "use_cache" in encoder_params:
                    encoder_forward_kwargs["use_cache"] = False
                if allow_lossless:
                    if (
                        getattr(
                            postprocess_func, "_supports_compact_left_padding", False
                        )
                        and "compact_left_padding" in encoder_params
                    ):
                        encoder_forward_kwargs["compact_left_padding"] = True
                    if "allow_lossless" in encoder_params:
                        encoder_forward_kwargs["allow_lossless"] = True
                self._begin_text_encoder_use(i)
                postprocess_sig = inspect.signature(postprocess_func)

                postprocess_kwargs = {}
                if "pipeline_config" in postprocess_sig.parameters:
                    # required by models like LTX
                    postprocess_kwargs["pipeline_config"] = server_args.pipeline_config
                if "return_attention_mask" in postprocess_sig.parameters:
                    postprocess_kwargs["return_attention_mask"] = return_attention_mask

                if dp_group is not None:
                    outputs = _data_parallel_text_encode(
                        lambda kw: self._forward_text_encoder(text_encoder, kw),
                        encoder_forward_kwargs,
                        dp_group,
                    )
                else:
                    outputs = self._forward_text_encoder(
                        text_encoder, encoder_forward_kwargs
                    )
                postprocess_result = postprocess_func(
                    outputs, text_inputs, **postprocess_kwargs
                )
                pooled_output = (
                    server_args.pipeline_config.get_text_encoder_pooler_output(
                        outputs, i
                    )
                )
                prompt_embeds_mask = None
                prompt_seq_lens = None
                if isinstance(postprocess_result, TextConditioningOutput):
                    prompt_embeds = postprocess_result.prompt_embeds
                    prompt_embeds_mask = postprocess_result.prompt_embeds_mask
                    prompt_seq_lens = postprocess_result.prompt_seq_lens
                elif isinstance(postprocess_result, tuple):
                    if len(postprocess_result) != 2:
                        raise ValueError(
                            "Text postprocess tuple output must be (prompt_embeds, prompt_embeds_mask)"
                        )
                    prompt_embeds, prompt_embeds_mask = postprocess_result
                else:
                    prompt_embeds = postprocess_result

                if dtype is not None:
                    prompt_embeds = prompt_embeds.to(device=target_device, dtype=dtype)
                else:
                    prompt_embeds = prompt_embeds.to(device=target_device)

                if prompt_embeds_mask is not None:
                    prompt_embeds_mask = prompt_embeds_mask.to(
                        device=target_device, dtype=torch.bool
                    )

                if pooled_output is not None:
                    pooled_output = pooled_output.to(device=target_device)

                mask_to_store = embeds_mask = seq_lens = None
                if return_attention_mask:
                    if prompt_embeds_mask is not None:
                        mask_to_store = prompt_embeds_mask.to(
                            device=target_device,
                            dtype=(
                                attention_mask.dtype
                                if attention_mask is not None
                                else torch.long
                            ),
                        )
                    elif attention_mask is not None and list(
                        attention_mask.shape
                    ) == list(prompt_embeds.shape[:2]):
                        mask_to_store = attention_mask.to(device=target_device)
                    else:
                        mask_to_store = torch.ones(
                            prompt_embeds.shape[:2],
                            device=target_device,
                            dtype=(
                                attention_mask.dtype
                                if attention_mask is not None
                                else torch.long
                            ),
                        )

                    embeds_mask = prompt_embeds_mask
                    if embeds_mask is None:
                        embeds_mask = (
                            server_args.pipeline_config.build_text_conditioning_mask(
                                text_inputs,
                                attention_mask,
                                prompt_embeds,
                                i,
                            )
                        )
                    if prompt_seq_lens is not None:
                        seq_lens = [int(x) for x in prompt_seq_lens]
                    elif embeds_mask is not None:
                        seq_lens = server_args.pipeline_config.seq_lens_from_text_conditioning_mask(
                            embeds_mask
                        )
                    elif prompt_embeds.ndim == 2:
                        seq_lens = [int(prompt_embeds.shape[0])]
                    else:
                        seq_lens = [int(prompt_embeds.shape[1])] * int(
                            prompt_embeds.shape[0]
                        )
                return (
                    prompt_embeds,
                    mask_to_store,
                    pooled_output,
                    embeds_mask,
                    seq_lens,
                )

            native_encoder = isinstance(text_encoder, TextEncoder)
            cache_group = text_encoder._encoder_tp_group if native_encoder else None
            if model_parallel_is_initialized():
                if dp_group is not None:
                    # agree across encoder copies before skipping their gather
                    cache_group = get_replica_group()
                elif cache_group is None:
                    cache_group = get_tp_group()
            # library and batch-DP positives retain consumed outputs only within
            # the group; preferred negatives also use the bounded device cache
            conditioning = cached_encoder_call(
                text_encoder,
                (cache_inputs,),
                {
                    "encoder_index": i,
                    "return_attention_mask": return_attention_mask,
                    "device": str(target_device),
                    "dtype": dtype,
                },
                encode_conditioning,
                cache_group,
                namespace=self,
                nested=dp_group is not None,
                share_in_group=True,
                cross_request=native_encoder and dp_group is None,
            )
            # a hit can leave weights retained by warmup or the previous request
            self.finish_unused_declared_component(
                component_name="text_encoder" if i == 0 else f"text_encoder_{i + 1}",
                module=text_encoder,
            )
            prompt_embeds, mask, pooled_output, embeds_mask, seq_lens = conditioning
            embeds_list.append(prompt_embeds)
            if pooled_output is not None:
                pooled_embeds_list.append(pooled_output)
            if return_attention_mask:
                attn_masks_list.append(mask)
                embeds_masks_list.append(embeds_mask)
                seq_lens_list.append(seq_lens)

        # Shape results according to return_type
        if return_type == "list":
            if return_attention_mask:
                return (
                    embeds_list,
                    attn_masks_list,
                    pooled_embeds_list,
                    embeds_masks_list,
                    seq_lens_list,
                )
            return embeds_list, pooled_embeds_list

        if return_type == "dict":
            key_strs = [str(i) for i in indices]
            embeds_dict = {k: v for k, v in zip(key_strs, embeds_list, strict=False)}
            if return_attention_mask:
                attn_dict = {
                    k: v for k, v in zip(key_strs, attn_masks_list, strict=False)
                }
                return embeds_dict, attn_dict
            return embeds_dict

        # return_type == "stack"
        stacked_embeds = stack_tensors("embeddings", embeds_list)
        if return_attention_mask:
            stackable_masks = [
                (
                    mask
                    if mask is not None
                    else torch.ones(
                        embed.shape[:2], device=embed.device, dtype=torch.long
                    )
                )
                for embed, mask in zip(embeds_list, attn_masks_list, strict=True)
            ]
            stacked_masks = stack_tensors("attention masks", stackable_masks)
            return stacked_embeds, stacked_masks
        return stacked_embeds

    def verify_output(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        """Verify text encoding stage outputs."""
        result = VerificationResult()
        result.add_check(
            "prompt_embeds", batch.prompt_embeds, V.list_of_tensors_min_dims(2)
        )
        result.add_check(
            "negative_prompt_embeds",
            batch.negative_prompt_embeds,
            lambda x: (
                not batch.do_classifier_free_guidance
                or V.list_of_tensors_with_min_dims(x, 2)
            ),
        )
        return result
