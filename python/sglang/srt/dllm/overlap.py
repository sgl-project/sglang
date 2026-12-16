"""One-step lookahead for fixed-width FDFO.

The CPU can queue N+1 before reading result N for rows that must run again.
The forward stream carries their tokens and state across batch reordering.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import torch

if TYPE_CHECKING:
    from sglang.srt.dllm.algorithm.base import DeviceState, DeviceStepAlgorithm
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


@dataclass(eq=False, slots=True)
class DllmBlock:
    """Device views for one block. Its identity survives batch reordering."""

    can_lookahead: Callable[[Sequence[int], int], bool]
    tokens: Optional[torch.Tensor] = None
    state: Optional[DeviceState] = None
    may_finish: bool = True
    done: bool = False

    def observe_input(self, req: Req, tokens: Sequence[int]) -> None:
        # Exclude immutable prompt and replayed output, including literal masks.
        start = req.seqlen - req.prefix_len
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


def resolve_dllm_inputs(batch: ScheduleBatch) -> None:
    """Assemble a fresh, writable input on the forward stream in batch order."""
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


def run_overlap(
    algorithm: DeviceStepAlgorithm,
    model_runner: ModelRunner,
    forward_batch: ForwardBatch,
    batch: ScheduleBatch,
) -> GenerationBatchResult:
    """Keep device rows on their blocks and record the launch order for the CPU."""
    from sglang.srt.managers.utils import GenerationBatchResult

    state = algorithm.gather_device_state(
        forward_batch,
        [req.dllm_block.state if req.dllm_block else None for req in batch.reqs],
    )
    out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
    done = algorithm.step_device(forward_batch, out.logits_output.full_logits, state)
    tokens = forward_batch.input_ids.view(
        forward_batch.batch_size, algorithm.block_size
    )
    blocks = []
    state_rows = algorithm.split_device_state(state) if state else None
    for i, (req, row) in enumerate(zip(batch.reqs, tokens.unbind(), strict=True)):
        block = req.dllm_block
        if block is None:
            # A prompt-only row needs one forward, including after retraction.
            block = req.dllm_block = DllmBlock(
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
