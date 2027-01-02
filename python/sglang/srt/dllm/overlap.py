"""One-step lookahead for fixed-width FDFO.

The CPU can queue N+1 before reading result N for rows that must run again.
The forward stream carries their tokens and state across batch reordering.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Callable, Optional

import msgspec
import torch

from sglang.srt.dllm import sdar_compact
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode

if TYPE_CHECKING:
    from sglang.srt.dllm.algorithm.base import (
        DeviceState,
        DllmAlgorithm,
    )
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


class DllmBlock(msgspec.Struct, eq=False):
    """Device views for one block. Its identity survives batch reordering."""

    can_lookahead: Optional[Callable[[Sequence[int], int], bool]] = None
    tokens: Optional[torch.Tensor] = None
    state: Optional[DeviceState] = None
    may_finish: bool = True
    done: bool = False

    def observe_input(self, req: Req, tokens: Sequence[int]) -> None:
        # Exclude immutable prompt and replayed output, including literal masks.
        start = req.seqlen - req.prefix_len
        assert self.can_lookahead is not None
        self.may_finish = not self.can_lookahead(
            tokens[start:], req.dllm_config.mask_id
        )

    def can_launch(self, req: Req) -> bool:
        return not self.done and (not req.inflight_steps or not self.may_finish)

    def consume(self, req: Req, tokens: list[int], done: bool) -> bool:
        """Return whether this result can commit the current block."""
        if req.finished() or req.dllm_block is not self or self.done:
            return False
        if not done:
            self.observe_input(req, tokens)
            return False
        if not self.may_finish:
            raise RuntimeError(
                "dLLM step finished despite guaranteeing another forward"
            )
        self.done = True
        self.tokens = None
        self.state = None
        return True


class _SDARBlock(DllmBlock):
    max_masks: int = sdar_compact.BLOCK_SIZE

    def observe_input(self, req: Req, tokens: Sequence[int]) -> None:
        # LowConfidence can retain a mask but cannot introduce a new one.
        start = req.seqlen - req.prefix_len
        self.max_masks = tokens[start:].count(req.dllm_config.mask_id)
        self.may_finish = self.max_masks == 0


def _compact_capacity(reqs: list[Req]) -> int | None:
    width = sdar_compact.BLOCK_SIZE
    bound = 0
    for req in reqs:
        block = req.dllm_block
        if block is None:
            bound += min(width, max(0, req.extend_end - req.seqlen))
        elif isinstance(block, _SDARBlock):
            bound += block.max_masks
        else:
            # A request that started alone has no row count on the host yet.
            bound += width
    k = (bound + width - 1) // width
    return k * width if 4 * k <= 3 * len(reqs) else None


def needs_batch_result(batch: ScheduleBatch) -> bool:
    """Wait before admission if a pending decision could split this batch."""
    if not batch.dllm_config.requires_separate_context_encoding:
        return False
    # A prompt-only block needs no denoising decision. Ignore retired rows.
    for req in batch.reqs:
        block = req.dllm_block
        if block is not None and not block.done and block.may_finish:
            return True
    return False


def admit_continuing_batch(result: GenerationBatchResult) -> bool:
    """Admit a continuing batch after just the stop bits arrive.

    If any row stops, keep the ordinary commit/refill path for the entire
    batch. Only this launch's blocks can be unblocked by its decision.
    """
    if result.dllm_decision_ready is None:
        return False
    result.dllm_decision_ready.synchronize()
    if any(result.dllm_block_done.tolist()):
        return False
    for block in result.dllm_blocks:
        block.may_finish = False
    return True


def resolve_dllm_inputs(batch: ScheduleBatch) -> None:
    """Assemble a fresh, writable input on the forward stream in batch order."""
    if (
        batch.dllm_config.requires_separate_context_encoding
        and batch.forward_mode.is_dllm_extend()
    ):
        # prepare_inputs writes every position from request-local canvas state.
        batch.prefill_input_ids_cpu = None
        batch.input_ids = torch.empty(
            len(batch.reqs) * batch.dllm_config.block_size,
            dtype=torch.int64,
            device=batch.device,
        )
        return
    blocks = [req.dllm_block for req in batch.reqs]
    fresh = None
    if not all(blocks):
        fresh = batch.prefill_input_ids_cpu.to(batch.device, non_blocking=True)
    batch.prefill_input_ids_cpu = None
    if not any(blocks):
        batch.input_ids = fresh
        return

    # The copy stream may still be reading the previous rows. Stack into
    # fresh storage even when the batch order is unchanged.
    if fresh is not None:
        fresh = fresh.view(len(blocks), -1)
    batch.input_ids = torch.stack(
        [
            block.tokens if block is not None else fresh[i]
            for i, block in enumerate(blocks)
        ]
    ).flatten()


def _run_sdar(algorithm, model_runner, forward_batch, batch, state):
    capacity = None
    if (
        not forward_batch.return_logprob
        and not forward_batch.return_pooled_hidden_states
        and not forward_batch.return_hidden_states_before_norm
        and forward_batch.capture_hidden_mode is CaptureHiddenMode.NULL
        and forward_batch.forward_mode.is_dllm_extend()
    ):
        capacity = _compact_capacity(batch.reqs)
    forward_batch.dllm_compact_capacity = capacity
    try:
        out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
    finally:
        forward_batch.dllm_compact_capacity = None
    result = out.logits_output
    if result.full_logits is not None:
        return out, algorithm.step_device(forward_batch, result.full_logits, state)

    hidden = result.hidden_states
    result.hidden_states = None
    if capacity == 0:
        # Fully committed blocks still needed the forward to populate KV.
        done = torch.ones(
            forward_batch.batch_size,
            dtype=torch.bool,
            device=forward_batch.input_ids.device,
        )
    else:
        done = sdar_compact.compact(
            forward_batch.input_ids,
            hidden,
            model_runner.model.lm_head.weight,
            capacity,
            forward_batch.dllm_prompt_mask,
            mask_id=algorithm.mask_id,
            threshold=algorithm.threshold,
        )
    return out, done


def run_overlap(
    algorithm: DllmAlgorithm,
    model_runner: ModelRunner,
    forward_batch: ForwardBatch,
    batch: ScheduleBatch,
) -> GenerationBatchResult:
    """Keep device rows on their blocks and record the launch order for the CPU."""
    from sglang.srt.managers.utils import GenerationBatchResult

    if algorithm.requires_separate_context_encoding:
        return algorithm.run_overlap(model_runner, forward_batch, batch)

    state = algorithm.gather_device_state(
        forward_batch,
        [req.dllm_block.state if req.dllm_block else None for req in batch.reqs],
    )
    block_type = DllmBlock
    if forward_batch.batch_size > 1 and sdar_compact.enabled(batch.dllm_config):
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )

        runner = model_runner.decode_cuda_graph_runner
        if isinstance(runner, DecodeCudaGraphRunner) and runner.uses_sdar_compact:
            block_type = _SDARBlock
    if block_type is DllmBlock:
        out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
        done = algorithm.step_device(
            forward_batch, out.logits_output.full_logits, state
        )
    else:
        out, done = _run_sdar(algorithm, model_runner, forward_batch, batch, state)
    tokens = forward_batch.input_ids.view(
        forward_batch.batch_size, algorithm.block_size
    )
    blocks = []
    state_rows = algorithm.split_device_state(state) if state else None
    for i, (req, row) in enumerate(zip(batch.reqs, tokens.unbind(), strict=True)):
        block = req.dllm_block
        if block is None:
            # A prompt-only row needs one forward, including after retraction.
            block = req.dllm_block = block_type(
                algorithm.can_lookahead, done=req.extend_end <= req.seqlen
            )
            if not block.done:
                # Keep the CPU row for admission. The GPU supplies the next input.
                req.dllm_incomplete_ids = req.get_extend_ids()
                block.observe_input(req, req.dllm_incomplete_ids)
        if not block.done:
            block.tokens = row
            if state_rows is not None:
                block.state = state_rows[i]
        blocks.append(block)
    return GenerationBatchResult(
        logits_output=out.logits_output,
        next_token_ids=tokens,
        dllm_blocks=tuple(blocks),
        dllm_block_done=done,
        can_run_cuda_graph=out.can_run_graph,
    )
