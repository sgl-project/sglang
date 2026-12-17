from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, List, NamedTuple, Optional, Tuple, Union

import torch

from sglang.srt.dllm.algorithm import get_algorithm
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner, ModelRunnerOutput
from sglang.srt.sampling.penalties import uses_penalty
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_npu

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

_is_npu = is_npu()

DllmRunOutput = Tuple[
    Union[LogitsProcessorOutput, torch.Tensor],
    List,
    Optional[List[int]],
    Optional[List[Any]],
    bool,
]


class DllmAlgorithm:
    """dLLM algorithm: subclasses implement ``step``; the base owns the
    synchronous and FDFO (``--dllm-fdfo``) execution loops in ``run``.
    """

    supported_architectures: Tuple[str, ...] = ()
    requires_separate_context_encoding = False
    required_attention_backend: Optional[str] = None
    reuse_forward_metadata: bool = False
    supported_attention_backends: Tuple[str, ...] = ()
    capture_input_preparation: bool = False

    def __init__(self, config: DllmConfig):
        self.block_size = config.block_size
        self.mask_id = config.mask_id
        self.fdfo = config.first_done_first_out_mode

    @staticmethod
    def from_server_args(server_args: ServerArgs):
        config = DllmConfig.from_server_args(server_args)
        return get_algorithm(config)

    def init_step_state(self, forward_batch: ForwardBatch) -> List[Any]:
        return [None] * forward_batch.batch_size

    @classmethod
    def configure_server_args(cls, server_args: ServerArgs) -> None:
        """Apply launch-time constraints owned by an algorithm."""

    @classmethod
    def validate_request(cls, req: Req) -> Optional[str]:
        """Return an error for unsupported request features, if any."""
        # A dLLM step bypasses the sampler, which keeps the penalty history.
        if uses_penalty(req.sampling_params):
            return (
                "Diffusion LLMs do not support sampling penalties "
                "(frequency_penalty, presence_penalty, repetition_penalty, "
                "min_new_tokens)."
            )
        return None

    def prepare_inputs(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        states: List[Any],
    ) -> None:
        """Prepare algorithm-specific inputs immediately before a model forward."""
        pass

    def max_steps(self, block_size: int) -> int:
        return block_size + 1

    def step(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: List[Any],
    ) -> List[bool]:
        """Advance one denoise step in place and report which blocks may emit.

        Algorithms that retain generated-block KV must not report completion
        until a forward has persisted their final tokens. Algorithms with a
        separate context pass may emit immediately because that block KV is
        discarded and encoded causally in the next round.
        """
        raise NotImplementedError

    def run(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        algo_states: Optional[List[Any]] = None,
    ) -> DllmRunOutput:
        if self.fdfo:
            return self._run_fdfo(model_runner, forward_batch, algo_states)
        return self._run_sync(model_runner, forward_batch)

    def _block_start_list(self, forward_batch: ForwardBatch) -> List[int]:
        return self._prompt_mask(forward_batch).sum(dim=1).tolist()

    def _prompt_mask(self, forward_batch: ForwardBatch) -> torch.Tensor:
        prompt_mask = forward_batch.dllm_prompt_mask
        if prompt_mask is not None:
            return prompt_mask
        batch_size = forward_batch.batch_size
        input_ids = forward_batch.input_ids.view(batch_size, self.block_size)
        return input_ids != self.mask_id

    def _run_sync(
        self, model_runner: ModelRunner, forward_batch: ForwardBatch
    ) -> DllmRunOutput:
        batch_size = forward_batch.batch_size
        start_list = self._block_start_list(forward_batch)
        states = self.init_step_state(forward_batch)
        self.prepare_inputs(model_runner, forward_batch, states)

        out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
        # No mask to denoise: return empty so process_batch_result_dllm skips the
        # stream branch (matches the pre-refactor behavior).
        if all(start == self.block_size for start in start_list):
            return out.logits_output, [], None, None, out.can_run_graph

        # The first forward has planned the fixed canvas's attention metadata.
        if _is_npu or (self.reuse_forward_metadata and out.can_run_graph):
            forward_batch.mark_forward_metadata_ready(replan_equivalent=not _is_npu)
        for _ in range(self.max_steps(self.block_size)):
            done = self.step(forward_batch, out.logits_output.full_logits, states)
            if all(done):
                break
            self.prepare_inputs(model_runner, forward_batch, states)
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)

        next_token_ids = forward_batch.input_ids.view(batch_size, self.block_size)
        next_token_ids_list = [
            next_token_ids[i, start_list[i] :] for i in range(batch_size)
        ]
        return out.logits_output, next_token_ids_list, None, None, out.can_run_graph

    def _run_fdfo(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        algo_states: Optional[List[Any]],
    ) -> DllmRunOutput:
        batch_size = forward_batch.batch_size

        if algo_states is None:
            algo_states = [None] * batch_size
        fresh: Optional[List[Any]] = None
        states: List[Any] = []
        for i, carried in enumerate(algo_states):
            if carried is None:
                if fresh is None:
                    fresh = self.init_step_state(forward_batch)
                states.append(fresh[i])
            else:
                states.append(carried)

        self.prepare_inputs(model_runner, forward_batch, states)
        out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
        done = self.step(forward_batch, out.logits_output.full_logits, states)

        accept_length_per_req_cpu = [self.block_size if d else 0 for d in done]
        next_token_ids_list = forward_batch.input_ids.view(
            batch_size, self.block_size
        ).tolist()
        states_out = [None if done[i] else states[i] for i in range(batch_size)]

        return (
            out.logits_output,
            next_token_ids_list,
            accept_length_per_req_cpu,
            states_out,
            out.can_run_graph,
        )


def while_masked(tokens: Sequence[int], mask_id: int) -> bool:
    """A step with a mutable mask necessarily requires another forward."""
    return mask_id in tokens


DeviceState = dict[str, torch.Tensor]


class CanvasStepOutput(NamedTuple):
    forward: ModelRunnerOutput
    states: list[dict[str, Any]]
    may_finish: list[bool]
    done: torch.Tensor
    commit_ids: torch.Tensor
    output_ready: Optional[torch.cuda.Event]


class CanvasStepAlgorithm(DllmAlgorithm):
    """FDFO with causal context passes and a device-resident denoising canvas."""

    requires_separate_context_encoding = True

    def run_canvas(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        carried: list[Optional[dict[str, Any]]],
    ) -> CanvasStepOutput:
        """Prepare each input from its carried state and launch one device step.

        may_finish[i] can be false only if another step is guaranteed.
        output_ready, when supplied, fences all CPU-visible outputs. The next
        forward consumes the remaining state in forward-stream order.
        """
        raise NotImplementedError


class DeviceStepAlgorithm(DllmAlgorithm):
    """Share a tensor-only denoising step across sync and fixed-width FDFO.

    Each row uses only its block, logits and optional device state. State
    tensors have a leading batch dimension so they can follow reordered rows.
    Preserve committed tokens. A prompt-only block takes one forward.
    """

    @staticmethod
    def can_lookahead(tokens: Sequence[int], mask_id: int) -> bool:
        """Return True only if this input guarantees another forward."""
        return False

    def init_device_state(self, forward_batch: ForwardBatch) -> DeviceState:
        """Initialize each row independently. Only fresh rows use these values."""
        return {}

    def step_device(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        state: DeviceState,
    ) -> torch.Tensor:
        """Update tokens and state on device. Return a [batch] bool tensor of KV-ready rows."""
        raise NotImplementedError

    def gather_device_state(
        self, forward_batch: ForwardBatch, rows: list[Optional[DeviceState]]
    ) -> DeviceState:
        """Mix newly initialized and carried rows in the current batch order."""
        if all(row is None for row in rows):
            return self.init_device_state(forward_batch)
        fresh = self.init_device_state(forward_batch) if None in rows else None
        # A state field may alias a completion bit still being copied to the CPU.
        keys = fresh if fresh is not None else rows[0]
        return {
            name: torch.stack(
                [
                    row[name] if row is not None else fresh[name][i]
                    for i, row in enumerate(rows)
                ]
            )
            for name in keys
        }

    @staticmethod
    def split_device_state(state: DeviceState) -> list[DeviceState]:
        """Keep views of the batched tensors, one dictionary per request."""
        columns = [value.unbind() for value in state.values()]
        return [
            dict(zip(state, row, strict=True)) for row in zip(*columns, strict=True)
        ]

    def init_step_state(self, forward_batch: ForwardBatch) -> List[Any]:
        if self.fdfo:
            # Fresh slots are initialized lazily by gather_device_state.
            return super().init_step_state(forward_batch)
        # Sync never reorders rows. Keep one batched state across all steps.
        return [self.init_device_state(forward_batch)] * forward_batch.batch_size

    def step(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: List[Any],
    ) -> List[bool]:
        """Adapt the device step for synchronous and non-overlapped FDFO loops."""
        state = (
            self.gather_device_state(forward_batch, states) if self.fdfo else states[0]
        )
        done = self.step_device(forward_batch, full_logits, state)
        if self.fdfo and state:
            states[:] = self.split_device_state(state)
        return done.tolist()
