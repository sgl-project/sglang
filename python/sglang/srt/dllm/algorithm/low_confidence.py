import torch

from sglang.srt.dllm.algorithm.base import (
    DeviceState,
    DeviceStepAlgorithm,
    while_masked,
)
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class LowConfidence(DeviceStepAlgorithm):
    """Each step unmasks positions whose predicted-token confidence exceeds a
    threshold (falling back to the highest-confidence masked position).
    """

    can_lookahead = staticmethod(while_masked)

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        self.threshold = config.algorithm_config.get("threshold", 0.95)

    def step_device(
        self, forward_batch: ForwardBatch, full_logits: torch.Tensor, state: DeviceState
    ) -> torch.Tensor:
        batch_size = forward_batch.batch_size
        vocab_size = full_logits.shape[-1]
        logits = full_logits.view(batch_size, self.block_size, vocab_size)
        input_ids = forward_batch.input_ids.view(batch_size, self.block_size)
        block_mask_index = input_ids == self.mask_id
        prompt_mask = forward_batch.dllm_prompt_mask
        if prompt_mask is not None:
            block_mask_index = torch.where(prompt_mask, False, block_mask_index)
        done = block_mask_index.sum(dim=1) == 0

        logits[..., self.mask_id] = -float("inf")
        x = torch.argmax(logits, dim=-1)
        probs = torch.nn.functional.softmax(logits, dim=-1)
        confidence = torch.gather(probs, dim=-1, index=x.unsqueeze(-1)).squeeze(-1)
        confidence = torch.where(block_mask_index, confidence, -float("inf"))

        transfer_index = confidence > self.threshold
        has_transfer = transfer_index.sum(dim=1) > 0
        top1_indices = torch.argmax(confidence, dim=1)
        top1_mask = torch.arange(self.block_size, device=confidence.device) == (
            top1_indices.unsqueeze(1)
        )
        transfer_index = torch.where(
            has_transfer.unsqueeze(-1), transfer_index, top1_mask
        )

        x = torch.where(block_mask_index, x, input_ids)
        new_input_ids = torch.where(transfer_index, x, input_ids)
        # In-place to preserve the input_ids tensor identity (CUDA graph safe).
        forward_batch.input_ids.copy_(new_input_ids.view(-1))

        return done


Algorithm = LowConfidence
