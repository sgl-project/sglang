from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.ops.kv_canary.label_rows import num_label_rows
from sglang.kernels.ops.kv_canary.verify import (
    CanaryLaunchTag,
    CanaryPass,
    ForwardChecks,
)
from sglang.kernels.ops.kv_canary.write import WritePlan
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.draft_guesses import label_tokens
from sglang.srt.kv_canary.endpoint import CanaryEndpoint
from sglang.srt.kv_canary.expected_inputs import ExpectedInputs
from sglang.srt.kv_canary.req_to_expected_token_ids_manager import (
    stage_history,
)
from sglang.srt.kv_canary.runner.enable_warner import CanaryEnableWarner
from sglang.srt.kv_canary.runner.kernel_launcher import (
    ForwardInputs,
    forward_inputs,
    invoke_plan,
    launch_endpoints_per_forward,
)
from sglang.srt.kv_canary.runner.swa_divergence import SwaDivergenceReporter
from sglang.srt.kv_canary.single_forward_manager.data import (
    ForwardWorkspace,
    PostOpsInsideGraphOutputBuffer,
)
from sglang.srt.kv_canary.state import CanaryDeviceState
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.kv_canary.token_oracle.oracle_manager import TokenOracleManager
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    has_forward_context,
)
from sglang.srt.runtime_context import get_spec
from sglang.srt.utils.phase_checker import SimplePhaseChecker

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class _SingleForwardPhase(IntEnum):
    IDLE = 0
    AFTER_PRE_OUT = 1
    AFTER_PRE_MAYBE_IN = 2
    AFTER_POST_MAYBE_IN = 3


def _torch_reduce_minimum(tensors: list[torch.Tensor]) -> torch.Tensor:
    out = tensors[0]
    for t in tensors[1:]:
        out = torch.minimum(out, t)
    return out


@dataclass(frozen=True, slots=True, kw_only=True)
class _PreOpsMaybeInsideGraphOutput:
    verify_plans: tuple[ForwardChecks, ...]
    write_plans: tuple[WritePlan, ...]
    # Per band, the label row of each new token as resolved before the forward.
    write_rows: tuple[torch.Tensor, ...]
    inputs: ForwardInputs
    expected_inputs: ExpectedInputs


class SingleForwardManager:
    """Owns the state of one inner ``model.forward`` invocation."""

    def __init__(
        self,
        *,
        config: CanaryConfig,
        device: torch.device,
        device_state: CanaryDeviceState,
        bands: tuple[CanaryBand, ...],
        endpoints: tuple[CanaryEndpoint, ...],
        req_to_token_pool: ReqToTokenPool,
        swa_window_size: int,
        binding_provider,
        workspace: ForwardWorkspace,
        d2h_stream: torch.Stream,
        token_oracle_manager: Optional[TokenOracleManager],
        swa_divergence_report: Optional[SwaDivergenceReporter],
        is_eagle_draft_decode: bool,
        fills_last_written_rows: bool = False,
    ) -> None:
        """``fills_last_written_rows``: fill the workspace's
        ``last_written_rows`` before each forward, for canary info."""
        self._config = config
        self._device = device
        self._device_state = device_state
        self._bands = bands
        self._endpoints = endpoints
        self._req_to_token_pool = req_to_token_pool
        self._swa_window_size = swa_window_size
        self._d2h_stream = d2h_stream
        self._token_oracle_manager: Optional[TokenOracleManager] = token_oracle_manager
        self._swa_divergence_report: Optional[SwaDivergenceReporter] = (
            swa_divergence_report
        )
        self._is_eagle_draft_decode: bool = is_eagle_draft_decode
        self._num_label_rows = tuple(num_label_rows(band.labels) for band in bands)
        # A draft step past the first (multi-layer EAGLE) writes some rows from
        # its own guesses; with the token check on, their labels say so.
        offsets = {band.kv_token_id_vs_position_offset for band in bands}
        self._guess_token_offset: Optional[int] = (
            offsets.pop()
            if config.enable_verify_token_assert
            and len(offsets) == 1
            and min(offsets) > 1
            else None
        )
        # Only this manager's labels can record a guess, so only its launches
        # skip a stored unknown token; everywhere else it is a mismatch.
        self._labels_guesses = self._guess_token_offset is not None
        # A draft extend's window holds this many rows per request; read only
        # where guesses are labelled.
        self._num_draft_tokens = (
            int(get_spec().speculative_num_draft_tokens or 0)
            if self._labels_guesses
            else 0
        )
        self._info_band_index = (
            next(i for i, band in enumerate(bands) if band.kind is PoolKind.FULL)
            if fills_last_written_rows
            else None
        )

        self._workspace = workspace
        self._binding_provider = binding_provider
        self._write_req_capacity = int(workspace.plan_input.req_pool_indices.shape[0])
        self._write_entry_capacity = int(workspace.expected_inputs.tokens.shape[0])

        self._enable_warner = CanaryEnableWarner(
            verify_capacity=workspace.verify_plans[0].reference_limit,
            d2h_stream=d2h_stream,
        )

        self._phase_checker = SimplePhaseChecker(
            initial_phase=_SingleForwardPhase.IDLE, device=device
        )

        self._output_buffer = PostOpsInsideGraphOutputBuffer.allocate(
            num_kernel_tags=int(device_state.kernel_run_counters.shape[0]),
            num_slot_tags=int(device_state.slot_run_counters.shape[0]),
            swa_verify_total_count_shape=(
                None
                if swa_divergence_report is None
                else tuple(swa_divergence_report.verify_total_count_device.shape)
            ),
            device=device,
        )

    @staticmethod
    def allocation_bytes(
        *, num_tags: int, swa_verify_total_count_shape: tuple[int, ...] | None
    ) -> int:
        """The device bytes a manager allocates beside the shared workspace and
        device state: its phase checker and its post-ops output buffer."""
        return SimplePhaseChecker.allocation_bytes() + (
            PostOpsInsideGraphOutputBuffer.allocation_bytes(
                num_kernel_tags=num_tags,
                num_slot_tags=num_tags,
                swa_verify_total_count_shape=swa_verify_total_count_shape,
            )
        )

    @property
    def phase_checker(self) -> SimplePhaseChecker:
        return self._phase_checker

    def pre_ops_outside_graph(
        self, *, maybe_inaccurate_forward_batch: ForwardBatch
    ) -> None:
        self._phase_checker.update(
            expect_phase=_SingleForwardPhase.IDLE,
            next_phase=_SingleForwardPhase.AFTER_PRE_OUT,
            caller_name="SingleForwardManager.pre_ops_outside_graph",
        )

        bs = int(maybe_inaccurate_forward_batch.batch_size)
        num_tokens = int(maybe_inaccurate_forward_batch.positions.shape[0])
        if bs > self._write_req_capacity:
            raise RuntimeError(
                f"kv-canary: forward_batch.batch_size={bs} exceeds pre-allocated "
                f"write_req_capacity={self._write_req_capacity}; raise --cuda-graph-max-bs-decode "
                f"or check CanaryLaunchCapacities.from_args"
            )
        if num_tokens > self._write_entry_capacity:
            raise RuntimeError(
                f"kv-canary: forward_batch token count={num_tokens} exceeds pre-allocated "
                f"write_entry_capacity={self._write_entry_capacity}; raise "
                f"--chunked-prefill-size / --max-prefill-tokens or check "
                f"CanaryLaunchCapacities.from_args"
            )

        if self._config.enable_verify_token_assert:
            stage_history(
                forward_batch=maybe_inaccurate_forward_batch,
                history=self._device_state.history,
                offsets=self._workspace.plan_input.history_offsets,
            )

    def pre_ops_maybe_inside_graph(
        self, forward_batch: ForwardBatch
    ) -> _PreOpsMaybeInsideGraphOutput:
        self._phase_checker.update(
            expect_phase=_SingleForwardPhase.AFTER_PRE_OUT,
            next_phase=_SingleForwardPhase.AFTER_PRE_MAYBE_IN,
            caller_name="SingleForwardManager.pre_ops_maybe_inside_graph",
        )

        verify_plans = []
        write_plans = self._workspace.write_plans
        expected_inputs = self._workspace.expected_inputs
        plan_input = self._workspace.plan_input

        enable_write_input_assert = self._should_enable_write_input_assert_for_launch(
            forward_batch
        )
        if enable_write_input_assert:
            manager = self._token_oracle_manager
            if manager is None:
                raise RuntimeError(
                    "kv-canary: enable_write_input_assert=True requires a TokenOracleManager; pass "
                    "token_oracle_manager=install_oracle_sampler(oracle=...) into "
                    "install_canary(...)"
                )
            manager.fill_expected_inputs(
                forward_batch=forward_batch,
                expected_inputs_out=expected_inputs,
            )

        plan_input.fill_from_forward_batch(forward_batch=forward_batch)
        inputs = forward_inputs(forward_batch)
        if self._guess_token_offset is not None:
            inputs = msgspec.structs.replace(
                inputs,
                input_ids=label_tokens(
                    inputs.input_ids,
                    inputs.positions,
                    forward_batch=forward_batch,
                    token_offset=self._guess_token_offset,
                    num_draft_tokens=self._num_draft_tokens,
                ),
            )
        backend = None
        if backend is None:
            backend = (
                get_attn_backend()
                if has_forward_context()
                else (
                    self._binding_provider()
                    if self._binding_provider is not None
                    else None
                )
            )
        if backend is None:
            raise ValueError("kv-canary: missing active attention backend")
        reader = backend.runner_ids
        write_rows = tuple(
            rows[: inputs.out_cache_loc.shape[0]] for rows in self._workspace.write_rows
        )

        violation_log = self._device_state.violation_log
        num_tokens = int(forward_batch.positions.shape[0])
        expected_inputs_slice = expected_inputs.slice(num_tokens)

        for group_idx, group in enumerate(self._bands):
            binding = backend.read_binding(
                forward_batch, window=group.kind is PoolKind.SWA
            )
            write_plan = write_plans[group_idx]
            verify_plan = invoke_plan(
                reader=reader,
                binding=binding,
                plan_input=plan_input,
                verify_plan=self._workspace.verify_plans[group_idx],
                write_plan=write_plan,
                write_rows=write_rows[group_idx],
                group=group,
                num_label_rows=self._num_label_rows[group_idx],
                req_to_token=self._req_to_token_pool.req_to_token,
                out_cache_loc=inputs.out_cache_loc,
                swa_window_size=self._swa_window_size,
            )
            verify_plans.append(verify_plan)
            if self._swa_divergence_report is not None:
                self._swa_divergence_report.observe_after_invoke_plan(
                    group=group,
                    verify_plan=verify_plan,
                )
            launch_endpoints_per_forward(
                endpoints=self._endpoints,
                group=group,
                tag_filter=_is_head_tag,
                verify_plan=verify_plan,
                write_plan=write_plan,
                write_rows=write_rows[group_idx],
                inputs=inputs,
                expected_inputs=expected_inputs_slice,
                violation_log=violation_log,
                real_kv_hash_mode=self._config.real_kv_hash_mode,
                enable_write_input_assert=enable_write_input_assert,
                enable_verify_token_assert=self._config.enable_verify_token_assert,
                skip_unknown_stored_token=self._labels_guesses,
            )
        self._snapshot_last_written_rows(
            write_plans=write_plans,
            write_rows=write_rows,
            batch_size=int(forward_batch.batch_size),
        )

        return _PreOpsMaybeInsideGraphOutput(
            verify_plans=tuple(verify_plans),
            write_plans=write_plans,
            write_rows=write_rows,
            inputs=inputs,
            expected_inputs=expected_inputs,
        )

    def _snapshot_last_written_rows(
        self,
        *,
        write_plans: tuple[WritePlan, ...],
        write_rows: tuple[torch.Tensor, ...],
        batch_size: int,
    ) -> None:
        if self._info_band_index is None:
            return
        band = self._info_band_index
        # Request r's entries end at write_offsets[r + 1]; a request without any
        # is padding, which nothing samples.
        last_entries = (write_plans[band].write_offsets[1 : batch_size + 1] - 1).clamp_(
            min=0
        )
        torch.index_select(
            write_rows[band],
            0,
            last_entries,
            out=self._workspace.last_written_rows[:batch_size],
        )

    def post_ops_maybe_inside_graph(
        self,
        forward_batch: ForwardBatch,
        pre_ops_output: _PreOpsMaybeInsideGraphOutput,
    ) -> None:
        self._phase_checker.update(
            expect_phase=_SingleForwardPhase.AFTER_PRE_MAYBE_IN,
            next_phase=_SingleForwardPhase.AFTER_POST_MAYBE_IN,
            caller_name="SingleForwardManager.post_ops_maybe_inside_graph",
        )

        violation_log = self._device_state.violation_log
        num_tokens = int(forward_batch.positions.shape[0])
        expected_inputs_slice = pre_ops_output.expected_inputs.slice(num_tokens)
        enable_write_input_assert = self._should_enable_write_input_assert_for_launch(
            forward_batch
        )
        for group_idx, group in enumerate(self._bands):
            launch_endpoints_per_forward(
                endpoints=self._endpoints,
                group=group,
                tag_filter=_is_tail_tag,
                verify_plan=pre_ops_output.verify_plans[group_idx],
                write_plan=pre_ops_output.write_plans[group_idx],
                write_rows=pre_ops_output.write_rows[group_idx],
                inputs=pre_ops_output.inputs,
                expected_inputs=expected_inputs_slice,
                violation_log=violation_log,
                real_kv_hash_mode=self._config.real_kv_hash_mode,
                enable_write_input_assert=enable_write_input_assert,
                enable_verify_token_assert=self._config.enable_verify_token_assert,
                skip_unknown_stored_token=self._labels_guesses,
            )

        verify_plan_enable_combined = _torch_reduce_minimum(
            [x.enable for x in pre_ops_output.verify_plans]
        )
        self._output_buffer.copy_from(
            verify_plan_enable=verify_plan_enable_combined,
            kernel_run_counters=self._device_state.kernel_run_counters,
            slot_run_counters=self._device_state.slot_run_counters,
            violation_write_index=self._device_state.violation_log.violation_write_index,
            swa_verify_total_count=(
                None
                if self._swa_divergence_report is None
                else self._swa_divergence_report.verify_total_count_device
            ),
        )

    def post_ops_outside_graph(self) -> None:
        self._phase_checker.update(
            expect_phase=_SingleForwardPhase.AFTER_POST_MAYBE_IN,
            next_phase=_SingleForwardPhase.IDLE,
            caller_name="SingleForwardManager.post_ops_outside_graph",
        )

        self._enable_warner.tick(self._output_buffer.verify_plan_enable)

    def _should_enable_write_input_assert_for_launch(
        self, forward_batch: ForwardBatch
    ) -> bool:
        if not self._config.enable_write_input_assert:
            return False
        forward_mode = forward_batch.forward_mode
        if (
            self._is_eagle_draft_decode
            and forward_mode is not None
            and forward_mode.is_decode()
        ):
            return False
        return True


def _is_head_tag(tag: CanaryLaunchTag) -> bool:
    return tag.canary_pass is CanaryPass.HEAD


def _is_tail_tag(tag: CanaryLaunchTag) -> bool:
    return tag.canary_pass is CanaryPass.TAIL
