from __future__ import annotations

from dataclasses import dataclass, replace

import msgspec
import torch

from sglang.kernels.ops.kv_canary.verify import ForwardChecks
from sglang.kernels.ops.kv_canary.write import WritePlan
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.srt.kv_canary.expected_inputs import ExpectedInputs


class ForwardWorkspace(msgspec.Struct, frozen=True, kw_only=True):
    """The plans and inputs a forward's canary passes fill and read, one plan
    of each kind per band. A manager's forwards run one after another on one
    stream, eager or replayed, so they all share one workspace: allocating it
    per forward kept a copy in the graph pool beside the eager forwards' one."""

    req_pool_indices: torch.Tensor
    prefix_lens: torch.Tensor
    extend_seq_lens: torch.Tensor
    saved_inputs: torch.Tensor
    history: torch.Tensor
    history_offsets: torch.Tensor
    # Per-band scratch is bound to live attention rows only after preparation.
    reference_limits: tuple[int, ...]
    token_shifts: tuple[int, ...]
    row_layout: torch.Tensor
    offsets: torch.Tensor
    verify_num_valid: torch.Tensor
    enable: torch.Tensor
    write_plans: tuple[WritePlan, ...]
    observations: torch.Tensor | None
    # Per band, the label row of each new token, as the plan resolves it before
    # the forward; the head and the tail both write these rows.
    write_rows: tuple[torch.Tensor, ...]
    # Per request, the row its last new token lands in, in the first full band:
    # canary info reads it at sampling instead of the request table.
    last_written_rows: torch.Tensor | None
    expected_inputs: ExpectedInputs | None

    def checks(self, band: int, rows: PhysicalRows, first_slot: int) -> ForwardChecks:
        """Bind this band's scratch to the IDs selected for this forward."""
        return ForwardChecks(
            rows=rows,
            first=first_slot,
            reference_limit=self.reference_limits[band],
            row_layout=self.row_layout[band],
            observations=self.write_plans[band].observations,
            offsets=self.offsets[band],
            verify_num_valid=self.verify_num_valid[band],
            enable=self.enable[band],
            token_shift=self.token_shifts[band],
            verify_expected_tokens=self.history,
            history_offsets=self.history_offsets,
        )

    @classmethod
    def allocate(
        cls,
        *,
        num_bands: int,
        verify_capacity: int | tuple[int, ...],
        history_capacity: int = 0,
        enable_write_input_assert: bool = False,
        enable_info: bool = False,
        observe_prefix: bool = True,
        token_shifts: tuple[int, ...] | None = None,
        write_req_capacity: int,
        write_entry_capacity: int,
        device: torch.device,
    ) -> ForwardWorkspace:
        limits = (
            (verify_capacity,) * num_bands
            if isinstance(verify_capacity, int)
            else verify_capacity
        )
        if len(limits) != num_bands or any(
            not 0 < limit <= 2**31 - 1 for limit in limits
        ):
            raise ValueError(f"kv-canary: invalid forward row capacities {limits}")
        shifts = token_shifts or (0,) * num_bands
        lanes = write_req_capacity
        prefix_lens = torch.zeros(lanes, dtype=torch.int64, device=device)
        observations = (
            torch.empty((num_bands, lanes, 2), dtype=torch.int64, device=device)
            if observe_prefix
            else None
        )
        return cls(
            req_pool_indices=torch.zeros_like(prefix_lens),
            prefix_lens=prefix_lens,
            extend_seq_lens=torch.zeros_like(prefix_lens),
            saved_inputs=torch.empty(
                (2, write_entry_capacity), device=device, dtype=torch.int64
            ),
            history=torch.empty(history_capacity, dtype=torch.int64, device=device),
            history_offsets=torch.zeros(lanes + 1, dtype=torch.int64, device=device),
            reference_limits=limits,
            token_shifts=shifts,
            row_layout=torch.empty(
                (num_bands, lanes, 5), dtype=torch.int64, device=device
            ),
            offsets=torch.zeros(
                (num_bands, lanes + 1), dtype=torch.int64, device=device
            ),
            verify_num_valid=torch.zeros(
                (num_bands, 1), dtype=torch.int32, device=device
            ),
            enable=torch.ones((num_bands, 1), dtype=torch.int32, device=device),
            observations=observations,
            write_plans=tuple(
                replace(
                    WritePlan.allocate(
                        write_req_capacity=write_req_capacity, device=device
                    ),
                    observations=(
                        observations[i]
                        if observations is not None and not shifts[i]
                        else None
                    ),
                    prefix_lens=(
                        prefix_lens
                        if observations is not None and not shifts[i]
                        else None
                    ),
                )
                for i in range(num_bands)
            ),
            write_rows=tuple(
                torch.empty(write_entry_capacity, dtype=torch.int64, device=device)
                for _ in range(num_bands)
            ),
            last_written_rows=torch.zeros_like(prefix_lens) if enable_info else None,
            expected_inputs=ExpectedInputs.allocate(
                capacity=write_entry_capacity, device=device
            )
            if enable_write_input_assert
            else None,
        )

    @staticmethod
    def allocation_bytes(
        *,
        num_bands: int,
        write_req_capacity: int,
        write_entry_capacity: int,
        history_capacity: int,
        enable_write_input_assert: bool,
        enable_info: bool,
        observe_prefix: bool = True,
    ) -> int:
        """Count each backing allocation once, including optional diagnostics."""
        lanes, entries = write_req_capacity, write_entry_capacity
        obs_per_band = 2 * lanes if observe_prefix else 0
        per_band = (
            ForwardChecks.allocation_bytes(lanes)
            + WritePlan.allocation_bytes(lanes)
            + (entries + obs_per_band) * torch.int64.itemsize
        )
        # Three request vectors, history offsets, saved inputs and optional state.
        shared = 3 * lanes + (lanes + 1) + 2 * entries + history_capacity
        if enable_info:
            shared += lanes
        oracle = (
            ExpectedInputs.allocation_bytes(entries) if enable_write_input_assert else 0
        )
        return num_bands * per_band + shared * torch.int64.itemsize + oracle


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
