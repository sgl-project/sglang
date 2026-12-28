# SPDX-License-Identifier: Apache-2.0
"""Admission checks for Ascend DFlash2 tree verification."""


def validate_tree_model(draft_config, selector, target_runner):
    import torch

    from sglang.srt.configs.hybrid_arch import mambaish_config

    if draft_config.resolve_block_size(default=16) != 16:
        raise ValueError("MegaTree requires a 16-row DFlash2 checkpoint")
    if selector is None or selector.top_k != 64:
        raise ValueError("MegaTree requires the DFlash2 selector with 64 candidates")
    for book in (
        selector.predecessor_codebook,
        selector.successor_codebook,
    ):
        if (
            book.ndim != 2
            or book.shape[1] != 256
            or book.dtype != torch.bfloat16
            or not book.is_contiguous()
            or book.device.type != "npu"
        ):
            raise ValueError(
                "MegaTree requires contiguous rank-256 BF16 codebooks on NPU"
            )
    target_config = target_runner.model_config
    if (
        target_runner.dtype != torch.bfloat16
        or not target_config.hf_config.model_type.startswith("qwen3")
        or mambaish_config(target_config) is None
    ):
        raise ValueError("MegaTree requires a BF16 Qwen3.x hybrid target")


def validate_tree_request(obj, sampling_params):
    """Reject unsupported sampling before the request enters a mixed batch."""
    from sglang.srt.sampling.sampling_params import TOP_K_ALL

    if (
        obj.return_logprob
        or obj.return_sampling_mask
        or obj.custom_logit_processor
        or sampling_params.logit_bias
        or sampling_params.min_new_tokens
        or sampling_params.frequency_penalty
        or sampling_params.presence_penalty
        or sampling_params.repetition_penalty != 1
        or sampling_params.json_schema
        or sampling_params.regex
        or sampling_params.ebnf
        or sampling_params.structural_tag
        or sampling_params.watermark
        or obj.max_thinking_tokens is not None
    ):
        raise ValueError(
            "MegaTree does not support logprobs, sampling masks or logits processors"
        )
    if sampling_params.top_k != 1 and (
        sampling_params.top_k != TOP_K_ALL
        or sampling_params.top_p != 1
        or sampling_params.min_p != 0
    ):
        raise ValueError(
            "MegaTree temperature sampling requires unrestricted top_k, "
            "top_p=1 and min_p=0"
        )


def validate_tree_sampling(sampling_info):
    if sampling_info.facts.edits_logits:
        raise ValueError(
            "DFlash MegaTree does not support grammar, watermark, penalties, "
            "logit bias or custom logit processors"
        )
    if sampling_info.sampling_mask_batch_indices is not None:
        raise ValueError("DFlash MegaTree does not support sampling mask capture")
