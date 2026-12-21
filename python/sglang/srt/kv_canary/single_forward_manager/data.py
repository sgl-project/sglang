from __future__ import annotations

import math
from dataclasses import dataclass, replace

import msgspec
import torch

from sglang.kernels.ops.kv_canary.verify import ForwardChecks
from sglang.kernels.ops.kv_canary.write import WritePlan
from sglang.srt.kv_canary.expected_inputs import ExpectedInputs
from sglang.srt.kv_canary.plan_input import PlanInput


class ForwardWorkspace(msgspec.Struct, frozen=True, kw_only=True):
    """The plans and inputs a forward's canary passes fill and read, one plan
    of each kind per band. A manager's forwards run one after another on one
    stream, eager or replayed, so they all share one workspace: allocating it
    per forward kept a copy in the graph pool beside the eager forwards' one."""

    verify_plans: tuple[ForwardChecks, ...]
    write_plans: tuple[WritePlan, ...]
    observations: torch.Tensor
    # Per band, the label row of each new token, as the plan resolves it before
    # the forward; the head and the tail both write these rows.
    write_rows: tuple[torch.Tensor, ...]
    # Per request, the row its last new token lands in, in the first full band:
    # canary info reads it at sampling instead of the request table.
    last_written_rows: torch.Tensor
    expected_inputs: ExpectedInputs
    plan_input: PlanInput

    @classmethod
    def allocate(
        cls,
        *,
        num_bands: int,
        verify_capacity: int,
        history: torch.Tensor | None = None,
        token_shifts: tuple[int, ...] | None = None,
        write_req_capacity: int,
        write_entry_capacity: int,
        device: torch.device,
    ) -> ForwardWorkspace:
        plan_input = PlanInput.allocate(bs_capacity=write_req_capacity, device=device)
        observations = torch.empty(
            (num_bands, write_req_capacity, 2), dtype=torch.int64, device=device
        )
        if history is None:
            history = torch.empty(0, dtype=torch.int64, device=device)
        return cls(
            verify_plans=tuple(
                ForwardChecks.allocate(
                    capacity=verify_capacity,
                    lanes=write_req_capacity,
                    history=history,
                    history_offsets=plan_input.history_offsets,
                    token_shift=token_shifts[i] if token_shifts else 0,
                )
                for i in range(num_bands)
            ),
            observations=observations,
            write_plans=tuple(
                replace(
                    WritePlan.allocate(
                        write_req_capacity=write_req_capacity, device=device
                    ),
                    observations=observations[i]
                    if not token_shifts or not token_shifts[i]
                    else None,
                    prefix_lens=plan_input.prefix_lens
                    if not token_shifts or not token_shifts[i]
                    else None,
                )
                for i in range(num_bands)
            ),
            write_rows=tuple(
                torch.empty(write_entry_capacity, dtype=torch.int64, device=device)
                for _ in range(num_bands)
            ),
            last_written_rows=torch.zeros(
                write_req_capacity, dtype=torch.int64, device=device
            ),
            expected_inputs=ExpectedInputs.allocate(
                capacity=write_entry_capacity, device=device
            ),
            plan_input=plan_input,
        )

    @staticmethod
    def request_bytes(
        *, num_bands: int, write_req_capacity: int, write_entry_capacity: int
    ) -> int:
        """What ``allocate`` takes beside the verify plans: the parts sized by
        the batch, not by the pool."""
        return (
            num_bands
            * (WritePlan.allocation_bytes(write_req_capacity) + 16 * write_req_capacity)
            + num_bands * write_entry_capacity * torch.int64.itemsize
            + write_req_capacity * torch.int64.itemsize
            + ExpectedInputs.allocation_bytes(write_entry_capacity)
            + PlanInput.allocation_bytes(write_req_capacity)
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PostOpsInsideGraphOutputBuffer:
    verify_plan_enable: torch.Tensor
    kernel_run_counters: torch.Tensor
    slot_run_counters: torch.Tensor
    violation_write_index: torch.Tensor
    swa_verify_total_count: torch.Tensor | None

    @classmethod
    def allocate(
        cls,
        *,
        num_kernel_tags: int,
        num_slot_tags: int,
        swa_verify_total_count_shape: tuple[int, ...] | None,
        device: torch.device,
    ) -> PostOpsInsideGraphOutputBuffer:
        return cls(
            verify_plan_enable=torch.zeros(1, dtype=torch.int32, device=device),
            kernel_run_counters=torch.zeros(
                num_kernel_tags, dtype=torch.int64, device=device
            ),
            slot_run_counters=torch.zeros(
                num_slot_tags, dtype=torch.int64, device=device
            ),
            violation_write_index=torch.zeros(1, dtype=torch.int32, device=device),
            swa_verify_total_count=(
                None
                if swa_verify_total_count_shape is None
                else torch.zeros(
                    swa_verify_total_count_shape, dtype=torch.int32, device=device
                )
            ),
        )

    @staticmethod
    def allocation_bytes(
        *,
        num_kernel_tags: int,
        num_slot_tags: int,
        swa_verify_total_count_shape: tuple[int, ...] | None,
    ) -> int:
        """The device bytes `allocate` takes for these sizes."""
        int32, int64 = torch.int32.itemsize, torch.int64.itemsize
        swa = (
            0
            if swa_verify_total_count_shape is None
            else math.prod(swa_verify_total_count_shape) * int32
        )
        return 2 * int32 + (num_kernel_tags + num_slot_tags) * int64 + swa

    def copy_from(
        self,
        *,
        verify_plan_enable: torch.Tensor,
        kernel_run_counters: torch.Tensor,
        slot_run_counters: torch.Tensor,
        violation_write_index: torch.Tensor,
        swa_verify_total_count: torch.Tensor | None,
    ) -> None:
        self.verify_plan_enable.copy_(verify_plan_enable)
        self.kernel_run_counters.copy_(kernel_run_counters)
        self.slot_run_counters.copy_(slot_run_counters)
        self.violation_write_index.copy_(violation_write_index)
        assert (self.swa_verify_total_count is not None) == (
            swa_verify_total_count is not None
        )
        if self.swa_verify_total_count is not None:
            self.swa_verify_total_count.copy_(swa_verify_total_count)
