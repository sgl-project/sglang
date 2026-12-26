from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from sglang.kernels.ops.kv_canary.consts import (
    RealKvHashMode,
)
from sglang.kernels.ops.kv_canary.verify import (
    CanaryLaunchTag,
    CanaryPass,
    ForwardChecks,
    RealKvSource,
    VerifyOrWriteContext,
    VerifyPlan,
    launch_canary_verify_kernel,
)
from sglang.kernels.ops.kv_canary.write import (
    WritePlan,
    launch_canary_write_kernel,
)
from sglang.srt.kv_canary.expected_inputs import ExpectedInputs
from sglang.srt.kv_canary.state import (
    CanaryDeviceState,
    ViolationLog,
)
from sglang.srt.kv_canary.storage.api import CanaryBand


@dataclass(frozen=True, slots=True, kw_only=True)
class CanaryEndpoint:
    """One pass over one band's label rows (``kernel_kind``)."""

    kernel_kind: CanaryLaunchTag
    canary_buf: torch.Tensor
    real_kv_sources: tuple[RealKvSource, ...]
    verify_slot_counter_view: torch.Tensor
    write_slot_counter_view: torch.Tensor
    kernel_run_counter_view: torch.Tensor
    enable_chain_position_assert: torch.Tensor

    def launch_per_forward(
        self,
        *,
        verify_plan: ForwardChecks,
        write_plan: WritePlan,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        write_rows: torch.Tensor,
        enable_verify_token_assert: bool,
        expected_inputs: ExpectedInputs | None,
        violation_log: ViolationLog,
        real_kv_hash_mode: RealKvHashMode,
        skip_unknown_stored_token: bool = False,
    ) -> None:
        """``skip_unknown_stored_token``: this forward's rows can hold its
        draft's own guesses, labelled unknown; only they skip the token check."""
        if is_sweep_tag(self.kernel_kind):
            raise NotImplementedError(
                f"kv-canary: launch_per_forward not supported on sweep endpoint {self.kernel_kind.name}"
            )

        verify_context = self._make_verify_or_write_context(
            violation_log=violation_log,
            real_kv_hash_mode=real_kv_hash_mode,
            slot_run_counter=self.verify_slot_counter_view,
        )
        launch_canary_verify_kernel(
            context=verify_context,
            plan=verify_plan,
            check_verify_expected_token=enable_verify_token_assert,
            check_fingerprint=self._seals,
            skip_unknown_stored_token=skip_unknown_stored_token,
        )
        write_context = self._make_verify_or_write_context(
            violation_log=violation_log,
            real_kv_hash_mode=real_kv_hash_mode,
            slot_run_counter=self.write_slot_counter_view,
        )
        self._launch_write(
            context=write_context,
            write_plan=write_plan,
            input_ids=input_ids,
            positions=positions,
            write_rows=write_rows,
            # HEAD alone checks the saved inputs against the optional oracle.
            expected_inputs=None if self._seals else expected_inputs,
        )

    def launch_write(
        self,
        *,
        write_plan: WritePlan,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        write_rows: torch.Tensor,
        violation_log: ViolationLog,
        real_kv_hash_mode: RealKvHashMode,
    ) -> None:
        """Writes the labels of ``write_rows``, the band's label rows of the
        entries ``write_plan`` names, verifying no prefix: the head stamps them,
        the tail seals them."""
        if is_sweep_tag(self.kernel_kind):
            raise NotImplementedError(
                f"kv-canary: launch_write not supported on sweep endpoint {self.kernel_kind.name}"
            )
        self._launch_write(
            context=self._make_verify_or_write_context(
                violation_log=violation_log,
                real_kv_hash_mode=real_kv_hash_mode,
                slot_run_counter=self.write_slot_counter_view,
            ),
            write_plan=write_plan,
            input_ids=input_ids,
            positions=positions,
            write_rows=write_rows,
            expected_inputs=None,
        )

    def _launch_write(
        self,
        *,
        context: VerifyOrWriteContext,
        write_plan: WritePlan,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        write_rows: torch.Tensor,
        expected_inputs: Optional[ExpectedInputs],
    ) -> None:
        launch_canary_write_kernel(
            context=context,
            plan=write_plan,
            input_ids=input_ids,
            positions=positions,
            out_cache_loc=write_rows,
            enable_write_input_assert=expected_inputs is not None,
            expected_input_tokens=(
                None if expected_inputs is None else expected_inputs.tokens
            ),
            expected_input_positions=(
                None if expected_inputs is None else expected_inputs.positions
            ),
            seal=self._seals,
        )

    def launch_sweep(
        self,
        *,
        verify_plan: VerifyPlan,
        violation_log: ViolationLog,
        real_kv_hash_mode: RealKvHashMode,
    ) -> None:
        if not is_sweep_tag(self.kernel_kind):
            raise NotImplementedError(
                f"kv-canary: launch_sweep not supported on non-sweep endpoint {self.kernel_kind.name}"
            )

        launch_canary_verify_kernel(
            context=self._make_verify_or_write_context(
                violation_log=violation_log,
                real_kv_hash_mode=real_kv_hash_mode,
                slot_run_counter=self.verify_slot_counter_view,
            ),
            plan=verify_plan,
            check_verify_expected_token=False,
            check_fingerprint=True,
        )

    @property
    def _seals(self) -> bool:
        return self.kernel_kind.canary_pass is CanaryPass.TAIL

    def _make_verify_or_write_context(
        self,
        *,
        violation_log: ViolationLog,
        real_kv_hash_mode: RealKvHashMode,
        slot_run_counter: torch.Tensor,
    ) -> VerifyOrWriteContext:
        return VerifyOrWriteContext(
            canary_buf=self.canary_buf,
            kernel_kind=self.kernel_kind,
            violation_ring=violation_log.violation_ring,
            violation_write_index=violation_log.violation_write_index,
            slot_run_counter=slot_run_counter,
            kernel_run_counter=self.kernel_run_counter_view,
            real_kv_sources=self.real_kv_sources,
            real_kv_hash_mode=real_kv_hash_mode,
            enable_chain_position_assert=self.enable_chain_position_assert,
        )


def is_sweep_tag(tag: CanaryLaunchTag) -> bool:
    return tag.canary_pass is CanaryPass.SWEEP


def launches_for(endpoint: CanaryEndpoint, band: CanaryBand) -> bool:
    tag = endpoint.kernel_kind
    return tag is CanaryLaunchTag.of(canary_pass=tag.canary_pass, band=band.kind)


def build_endpoints_from_group(
    *,
    group: CanaryBand,
    device_state: CanaryDeviceState,
) -> tuple[CanaryEndpoint, ...]:
    """The head, tail and sweep endpoints of one band; all three read and write
    the band's one set of label rows."""
    endpoints: list[CanaryEndpoint] = []
    for canary_pass in CanaryPass:
        tag = CanaryLaunchTag.of(canary_pass=canary_pass, band=group.kind)
        endpoints.append(
            CanaryEndpoint(
                kernel_kind=tag,
                canary_buf=group.labels,
                # The head stamps identity only; the tail seals the fingerprint.
                real_kv_sources=(
                    () if canary_pass is CanaryPass.HEAD else group.real_kv_sources
                ),
                verify_slot_counter_view=device_state.verify_slot_counters[
                    tag.value : tag.value + 1
                ],
                write_slot_counter_view=device_state.write_slot_counters[
                    tag.value : tag.value + 1
                ],
                kernel_run_counter_view=device_state.kernel_run_counters[
                    tag.value : tag.value + 1
                ],
                enable_chain_position_assert=device_state.enable_chain_position_assert,
            )
        )
    return tuple(endpoints)
