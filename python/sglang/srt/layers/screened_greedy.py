"""BS1 Qwen4 decode using the screen from https://github.com/bbopen/exact-lm-head."""

import logging
from dataclasses import replace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    should_apply_lm_head_quant_method,
)
from sglang.srt.runtime_context import get_exec, get_model, get_parallel

logger = logging.getLogger(__name__)


def prepare_screened_head(runner):
    """Pack once, after load and before capturing the extra body-only graph."""
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    model = runner.model
    if (
        type(model) is not Qwen4ExpForConditionalGeneration
        or get_parallel().tp_size != 1
        or get_parallel().pp_size != 1
        or runner.is_draft_worker
        or not runner.spec_algorithm.is_none()
        or runner.lora_manager is not None
        or runner.capture_tail_hooks
        or get_exec().features.enable_memory_saver
        or get_model().weight_cache_mode != "off"
        or torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    ):
        return None

    processor = model.logits_processor
    head = model.lm_head
    weight = getattr(head, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or torch.cuda.get_device_capability(weight.device) != (12, 1)
        or not any(
            name in torch.cuda.get_device_name(weight.device).upper()
            for name in ("GB10", "N1X")
        )
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.shape != (248320, 2048)
        or processor.vocab_size != weight.shape[0]
        or should_apply_lm_head_quant_method(head, getattr(head, "quant_method", None))
        or processor.use_fp32_lm_head
        or processor.use_fp32_lm_head_output
        or processor.rl_on_policy_target is not None
        or processor.logit_scale not in (None, 1)
        or processor.final_logit_softcapping
        or processor.keep_last_hidden_states
        or processor.return_full_logits
        or processor.beam_trie_output_head is not None
    ):
        return None

    from sglang.kernels.ops.gemm.screened_greedy_head import ScreenedGreedyHead

    try:
        return ScreenedGreedyHead.prepare(weight)
    except torch.OutOfMemoryError:
        logger.warning(
            "Insufficient memory to pack the Qwen4 head; using dense logits."
        )
        return None


def can_screen_decode(runner, batch):
    info = batch.sampling_info
    return (
        runner.screened_greedy_head is not None
        and batch.batch_size == 1
        and batch.forward_mode.is_decode()
        and not batch.is_prefill_only
        and batch.spec_info is None
        and batch.beam is None
        and not batch.return_logprob
        and not batch.return_hidden_states_before_norm
        and not (batch.capture_hidden_mode and batch.capture_hidden_mode.need_capture())
        and runner.sampling_observer is None
        and runner.forward_observer is None
        and runner.canary_manager is None
        and not envs.SGLANG_ENABLE_ASYNC_ASSERT.get()
        and not envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.get()
        and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and info is not None
        and info.is_all_greedy
        and info.grammars is None
        and info.logit_bias is None
        and not info.has_custom_logit_processor
        and not envs.SGLANG_SANITIZE_NAN_LOGITS.get()
        and info.sampling_seed is None
        and info.step_penalties is None
        and info.watermark is None
        and info.sampling_mask_batch_indices is None
        and info.sampling_support_logprobs_capture_indices is None
    )


def finish_screened_decode(runner, output, batch):
    hidden = output.deferred_head_input
    head = runner.screened_greedy_head
    token = (
        head.try_token(hidden)
        if head is not None and hidden.dtype == torch.bfloat16
        else None
    )
    if token is None:
        model = runner.model
        logits = model.logits_processor._get_logits(
            hidden, model.lm_head, LogitsMetadata.from_forward_batch(batch)
        )
        return replace(output, deferred_head_input=None, next_token_logits=logits)
    ids = torch.tensor([token], device=hidden.device, dtype=torch.int64)
    return replace(output, deferred_head_input=None, screened_token_ids=ids)
