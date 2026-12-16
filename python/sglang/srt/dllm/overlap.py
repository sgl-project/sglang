"""One-step lookahead for fixed-width FDFO.

The CPU processes result N after submitting N+1. A row can participate in
both only when its input proves N cannot finish the block. Otherwise wait for
that row's device completion bit while continuing to schedule other rows.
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
    # A row of the latest launch, owned by this block, never by a pool index.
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
        """Only a valid, KV-ready device result can commit a generated block."""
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

    # stack makes a new allocation. Denoising it in place cannot race the
    # copy stream reading an earlier row, even for identical consecutive batches.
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
    """Launch, bind device rows to requests and snapshot identities before D2H."""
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
            # A pure prompt (including committed output after retraction) needs
            # just this forward. The scheduler can stage its successor at once.
            block = req.dllm_block = DllmBlock(
                algorithm.can_lookahead, done=req.extend_end <= req.seqlen
            )
            if not block.done:
                # Reserve the original CPU row for admission and KV reuse.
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
