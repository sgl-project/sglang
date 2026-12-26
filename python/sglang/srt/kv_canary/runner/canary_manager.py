from __future__ import annotations

import contextlib
import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, Mapping, Optional, Sequence

import torch

from sglang.kernels.ops.kv_canary.canary_info import launch_canary_info_kernel
from sglang.kernels.ops.kv_canary.consts import (
    CANARY_FIELD_PREV_HASH,
    TOKEN_TO_KV_SLOT_PADDING,
)
from sglang.kernels.ops.kv_canary.label_rows import (
    as_label_rows,
    needs_page_addressing,
)
from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag, CanaryPass
from sglang.kernels.ops.kv_canary.write import WritePlan
from sglang.srt.environ import envs
from sglang.srt.kv_canary.canary_info.aux_output import CanaryInfoDeviceOutput
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.endpoint import (
    CanaryEndpoint,
    build_endpoints_from_group,
    is_sweep_tag,
    launches_for,
)
from sglang.srt.kv_canary.gate import refuse_unsupported_at_serving
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.perturb.manager import PerturbManager
from sglang.srt.kv_canary.req_to_expected_token_ids_manager import stage_history
from sglang.srt.kv_canary.runner.future_tensor import DelayedHostInts
from sglang.srt.kv_canary.runner.health_checker import KernelRunCounterHealthChecker
from sglang.srt.kv_canary.runner.stats_logger import PeriodicCanaryStatsLogger
from sglang.srt.kv_canary.runner.swa_divergence import SwaDivergenceReporter
from sglang.srt.kv_canary.runner.sweep import SweepOrchestrator
from sglang.srt.kv_canary.runner.violation_manager import ViolationManager
from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
from sglang.srt.kv_canary.single_forward_manager.manager import (
    PreparedForward,
    SingleForwardManager,
)
from sglang.srt.kv_canary.state import CanaryDeviceState
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.kv_canary.token_oracle.oracle_manager import TokenOracleManager
from sglang.srt.managers.auxiliary_output import append_auxiliary_output
from sglang.srt.utils import create_device_stream

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


class CanaryManager:
    def __init__(
        self,
        *,
        config: CanaryConfig,
        perturb_config: PerturbConfig,
        bands: tuple[CanaryBand, ...],
        device: torch.device,
        req_to_token_pool: ReqToTokenPool,
        launch_capacities: CanaryLaunchCapacities,
        swa_window_size: int = 0,
        token_oracle_manager: Optional[TokenOracleManager] = None,
        swa_allocator: Optional[SWATokenToKVPoolAllocator] = None,
        speculative_num_steps: int = 1,
        is_eagle_draft_decode: bool = False,
        runner_label: str = "target",
        backend_provider=None,
    ) -> None:
        self.config = config
        self._req_to_token_pool = req_to_token_pool
        self._swa_window_size = swa_window_size
        self._swa_allocator: Optional[SWATokenToKVPoolAllocator] = swa_allocator
        self._outer_step_counter: int = 0
        self._candidate_width = 0
        self._failed: bool = False
        self._active_single_forward_manager_index: Optional[int] = None
        self._model_forward_bracket_depth: int = 0

        self._bands: tuple[CanaryBand, ...] = tuple(bands)
        self._launch_capacities = launch_capacities
        self._is_eagle_draft_decode = is_eagle_draft_decode
        # Canary info reads the first full band's labels.
        self._canary_info_band: Optional[int] = next(
            (i for i, band in enumerate(self._bands) if band.kind is PoolKind.FULL),
            None,
        )
        self._canary_info_buf: Optional[torch.Tensor] = (
            self._bands[self._canary_info_band].labels
            if config.enable_info
            and not is_eagle_draft_decode
            and self._canary_info_band is not None
            else None
        )
        if config.enable_info and not is_eagle_draft_decode:
            assert self._canary_info_buf is not None, (
                "KvCanaryInfo requires a FULL pool group"
            )
        assert self._canary_info_buf is None or self._canary_info_buf.is_contiguous()

        num_sfms = max(1, speculative_num_steps - 1) if is_eagle_draft_decode else 1
        # Slot 0 is the ring write index, followed by one enable flag for
        # each inner forward. All producers write these capture-stable views.
        step_status = torch.zeros(1 + num_sfms, dtype=torch.int32, device=device)
        self._delayed_status = DelayedHostInts(step_status)
        self._status_indices: tuple[int, ...] = ()
        self._device_state = CanaryDeviceState.allocate(
            config=config,
            device=device,
            num_tags=len(CanaryLaunchTag),
            violation_write_index=step_status[:1],
        )
        # Disable the chain-step position assert until warmup / cuda-graph capture finishes
        # (synthetic positions trip the +1 invariant). mark_init_finished() sets it to 1.
        self._device_state.enable_chain_position_assert.fill_(0)

        self._endpoints: tuple[CanaryEndpoint, ...] = tuple(
            endpoint
            for group in self._bands
            for endpoint in build_endpoints_from_group(
                group=group, device_state=self._device_state
            )
        )
        self._active_tags: tuple[CanaryLaunchTag, ...] = tuple(
            sorted(
                {endpoint.kernel_kind for endpoint in self._endpoints},
                key=lambda tag: tag.value,
            )
        )

        self._d2h_stream: torch.Stream = create_device_stream(device)

        swa_divergence_interval = (
            envs.SGLANG_KV_CANARY_SWA_DIVERGENCE_STATS_INTERVAL.get()
        )
        if swa_divergence_interval > 0:
            self._swa_divergence_report: Optional[SwaDivergenceReporter] = (
                SwaDivergenceReporter(
                    device=device,
                    d2h_stream=self._d2h_stream,
                    interval=swa_divergence_interval,
                    swa_allocator=self._swa_allocator,
                    req_to_token_pool=self._req_to_token_pool,
                )
            )
        else:
            self._swa_divergence_report = None

        self._violation_manager = ViolationManager(
            config=config,
            device_state=self._device_state,
            outer_step_counter_getter=self._get_outer_step_counter,
        )
        self._sweep_orchestrator = SweepOrchestrator(
            config=config,
            device_state=self._device_state,
            bands=self._bands,
            endpoints=self._endpoints,
            outer_step_counter_getter=self._get_outer_step_counter,
        )
        self._perturb_manager = PerturbManager(
            config=perturb_config,
            req_to_token_pool=req_to_token_pool,
            bands=self._bands,
            outer_step_counter_getter=self._get_outer_step_counter,
            swa_window_size=self._swa_window_size,
            sweep_interval=config.sweep_interval,
        )
        self._health_checker = KernelRunCounterHealthChecker(
            config=config,
            is_draft_runner=is_eagle_draft_decode,
            device_state=self._device_state,
            active_tags=self._active_tags,
            outer_step_counter_getter=self._get_outer_step_counter,
            d2h_stream=self._d2h_stream,
        )
        self._stats_logger = PeriodicCanaryStatsLogger(
            config=config,
            runner_label=runner_label,
            device_state=self._device_state,
            active_tags=self._active_tags,
            outer_step_counter_getter=self._get_outer_step_counter,
            sweep_orchestrator=self._sweep_orchestrator,
            d2h_stream=self._d2h_stream,
        )

        self._workspace = ForwardWorkspace.allocate(
            history_capacity=req_to_token_pool.req_to_token.numel()
            if config.enable_verify_token_assert
            else 0,
            enable_write_input_assert=config.enable_write_input_assert,
            enable_info=self._canary_info_buf is not None,
            observe_prefix=not is_eagle_draft_decode,
            token_shifts=tuple(b.kv_token_id_vs_position_offset for b in self._bands),
            num_bands=len(self._bands),
            verify_capacity=launch_capacities.per_forward_verify_capacity,
            write_req_capacity=launch_capacities.per_forward_write_req_capacity,
            write_entry_capacity=launch_capacities.per_forward_write_entry_capacity,
            device=device,
        )
        self._single_forward_managers: tuple[SingleForwardManager, ...] = tuple(
            SingleForwardManager(
                backend_provider=backend_provider,
                config=config,
                device=device,
                device_state=self._device_state,
                bands=self._bands,
                endpoints=self._endpoints,
                table_shape=req_to_token_pool.req_to_token.shape,
                swa_window_size=self._swa_window_size,
                workspace=self._workspace,
                verify_enabled=step_status[index + 1 : index + 2],
                token_oracle_manager=token_oracle_manager,
                swa_divergence_report=self._swa_divergence_report,
                is_eagle_draft_decode=is_eagle_draft_decode,
                # Canary info reads them at sampling, after the scheduler may
                # have rewritten the request table.
            )
            for index in range(num_sfms)
        )

    # Diagnostic reads only. Both properties synchronize with the device.
    # Serving uses the periodic logger's delayed copies instead.
    @property
    def verify_tokens(self) -> int:
        return int(self._device_state.verify_slot_counters.sum().item())

    @property
    def write_tokens(self) -> int:
        return int(self._device_state.write_slot_counters.sum().item())

    @property
    def num_prefix_bands(self) -> int:
        return len(self._bands)

    @property
    def prefix_generation(self) -> int:
        return self._outer_step_counter

    def prefix_result(self, before: int, lanes: int) -> torch.Tensor | None:
        if (
            getattr(self, "_failed", False)
            or self._workspace.observations is None
            or self.prefix_generation != before + 1
        ):
            return None
        observed = self._workspace.observations[:, :lanes]
        width = self._candidate_width
        if not width:
            return observed
        # Top-k 1 only. The label at p already holds H(p), and the last
        # sealed row supplied H(P + width). Save this short range now:
        # grammar and stop conditions can shorten acceptance on the host.
        # Never re-read req_to_token or rely on rejected KV surviving commit.
        output = observed.new_empty((len(self._bands), lanes, width + 2))
        output[:, :, 0] = observed[:, :, 0]
        output[:, :, -1] = observed[:, :, 1]
        for i, band in enumerate(self._bands):
            ids = self._workspace.write_rows[i][: lanes * width]
            label_rows = as_label_rows(band.labels)
            rows = label_rows.view(torch.int64)
            valid_ids = ids.clamp(0, rows.shape[0] * rows.shape[1] - 1)
            # A negative result status invalidates the entire range.
            if not needs_page_addressing(label_rows):
                hashes = (
                    rows[:, :, CANARY_FIELD_PREV_HASH]
                    .view(-1)
                    .index_select(0, valid_ids)
                )
            else:
                hashes = rows[
                    valid_ids // rows.shape[1],
                    valid_ids % rows.shape[1],
                    CANARY_FIELD_PREV_HASH,
                ]
            output[i, :, 1:-1].copy_(hashes.view(lanes, width))
        return output

    def per_forward_workspace_bytes(self) -> int:
        return self._launch_capacities.per_forward_workspace_bytes(
            num_bands=len(self._bands),
            history_capacity=self._workspace.history.numel(),
            enable_write_input_assert=self._workspace.expected_inputs is not None,
            enable_info=self._workspace.last_written_rows is not None,
            observe_prefix=self._workspace.observations is not None,
        )

    @contextlib.contextmanager
    def with_active_single_forward_manager(self, index: int) -> Iterator[None]:
        assert self._active_single_forward_manager_index is None, (
            "kv-canary: nested with_active_single_forward_manager is forbidden"
        )
        self._active_single_forward_manager_index = index
        try:
            yield
        finally:
            assert self._active_single_forward_manager_index == index, (
                f"kv-canary: with_active_single_forward_manager({index}) exited with "
                f"_active_single_forward_manager_index="
                f"{self._active_single_forward_manager_index}; nested or mismatched bracket"
            )
            self._active_single_forward_manager_index = None

    @contextlib.contextmanager
    def model_forward_bracket_scope(self) -> Iterator[bool]:
        """Return whether this is the outermost patched ``model.forward`` call.

        Some model implementations enter another patched forward from inside the
        top-level forward (for example, a vision-language model calling its inner
        language model). Kv-canary owns one pre/post bracket per active
        SingleForwardManager; nested brackets would run a second pre-op while the
        phase checker is already in the first bracket.
        """
        self._model_forward_bracket_depth += 1
        try:
            yield self._model_forward_bracket_depth == 1
        finally:
            self._model_forward_bracket_depth -= 1

    def resolve(self, forward_batch: ForwardBatch, backend=None) -> None:
        """Borrow final attention rows and save the current write destinations.

        The runner can publish read_done once all shared inputs are consumed.
        Both canary passes retain the same rows through the end of the forward.
        """
        self._active_single_forward_manager().resolve(forward_batch, backend)

    def capture_head_hook(self, graph_runner, forward_batch: ForwardBatch) -> None:
        # The graph's first nodes, ahead of the in-graph read-done marker.
        self._active_single_forward_manager().snapshot(forward_batch)

    @property
    def reads_shared_tables_after_forward(self) -> bool:
        """A post-forward diagnostic can still read the shared window table."""
        return (
            self._perturb_manager.reads_window_table_after_forward
            or self._sweep_orchestrator.due
        )

    @property
    def shared_reads_done(self) -> bool:
        """Whether the active forward has done every canary read of a
        scheduler-shared table, so its runner may publish its read-done event."""
        index = self._active_single_forward_manager_index
        return (
            not self._failed
            and index is not None
            and self._single_forward_managers[index].resolved
            and not self.reads_shared_tables_after_forward
        )

    def pre_ops_maybe_inside_graph(
        self, forward_batch: ForwardBatch
    ) -> PreparedForward:
        return self._active_single_forward_manager().pre_ops_maybe_inside_graph(
            forward_batch
        )

    def _active_single_forward_manager(self) -> SingleForwardManager:
        assert self._active_single_forward_manager_index is not None, (
            "kv-canary: forward ops called without active SingleForwardManager; "
            "caller must wrap in CanaryManager.with_active_single_forward_manager(i)"
        )
        return self._single_forward_managers[self._active_single_forward_manager_index]

    def post_ops_maybe_inside_graph(
        self,
        forward_batch: ForwardBatch,
        pre_ops_output: PreparedForward,
    ) -> None:
        assert self._active_single_forward_manager_index is not None, (
            "kv-canary: post_ops_maybe_inside_graph called without active SingleForwardManager; "
            "caller must wrap in CanaryManager.with_active_single_forward_manager(i)"
        )
        sfm = self._single_forward_managers[self._active_single_forward_manager_index]
        sfm.post_ops_maybe_inside_graph(forward_batch, pre_ops_output)

    @contextlib.contextmanager
    def with_ops_outside_graph(
        self,
        *,
        single_forward_indices: Sequence[int],
        maybe_inaccurate_forward_batch: ForwardBatch,
    ) -> Iterator[None]:
        if self._failed:
            raise RuntimeError(
                "kv-canary: manager failed closed after an aborted forward step"
            )
        step_before = self._outer_step_counter
        try:
            self._pre_ops_outside_graph(
                single_forward_indices=single_forward_indices,
                maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch,
            )
            yield
            self._post_ops_outside_graph(
                single_forward_indices=single_forward_indices,
                maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch,
            )
        except BaseException:
            self._failed = True
            self._outer_step_counter = step_before
            for idx in single_forward_indices:
                self._single_forward_managers[idx].abort_forward()
            raise

    def _pre_ops_outside_graph(
        self,
        *,
        single_forward_indices: Sequence[int],
        maybe_inaccurate_forward_batch: ForwardBatch,
    ) -> None:
        for idx in single_forward_indices:
            self._single_forward_managers[idx].pre_ops_outside_graph(
                maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch
            )
        # All inner forwards consume the same outer batch on this stream.
        # Stage the diagnostic once, including when replaying a captured graph.
        if single_forward_indices and self.config.enable_verify_token_assert:
            stage_history(
                forward_batch=maybe_inaccurate_forward_batch,
                history=self._workspace.history,
                offsets=self._workspace.history_offsets,
            )
        self._perturb_manager.perturb(
            maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch
        )
        # Sample the shared window table before the forward can release it.
        if self._swa_divergence_report is not None:
            self._swa_divergence_report.step(
                outer_step_counter=self._outer_step_counter,
                maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch,
            )

    def _post_ops_outside_graph(
        self,
        *,
        single_forward_indices: Sequence[int],
        maybe_inaccurate_forward_batch: ForwardBatch,
    ) -> None:
        for idx in single_forward_indices:
            self._single_forward_managers[idx].post_ops_outside_graph()
        self._perturb_manager.perturb_post_forward(
            maybe_inaccurate_forward_batch=maybe_inaccurate_forward_batch
        )
        self._sweep_orchestrator.maybe_run_sweep()
        self._candidate_width = (
            int(maybe_inaccurate_forward_batch.spec_info.draft_token_num)
            if maybe_inaccurate_forward_batch.forward_mode.is_target_verify()
            else 0
        )
        self._outer_step_counter += 1
        self._observe_status(self._delayed_status.step())
        self._status_indices = tuple(single_forward_indices)
        self._health_checker.step()
        self._stats_logger.step()

    def _observe_status(self, previous: list[int] | None) -> None:
        if previous is None:
            return
        for idx in self._status_indices:
            self._single_forward_managers[idx].observe_previous_enable(
                previous[idx + 1]
            )
        self._violation_manager.step(previous[0])

    def drain(self) -> None:
        """The last step has no following launch to report its violations."""
        self._observe_status(self._delayed_status.drain())

    @property
    def _canary_info_enabled(self) -> bool:
        return (
            self.config.enable_info
            and self._canary_info_buf is not None
            and not self._is_eagle_draft_decode
        )

    def _compute_canary_info(
        self,
        *,
        forward_batch: ForwardBatch,
        out_cache_loc: torch.Tensor,
        next_token_ids: torch.Tensor,
        accept_lens: Optional[torch.Tensor],
    ) -> CanaryInfoDeviceOutput:
        bs = int(out_cache_loc.shape[0])
        sampling_info = forward_batch.sampling_info
        out = torch.empty_like(out_cache_loc, dtype=torch.int64)
        launch_canary_info_kernel(
            canary_buf=self._canary_info_buf,
            out_cache_loc=out_cache_loc,
            next_token_ids=next_token_ids,
            accept_lens=accept_lens,
            temperatures=sampling_info.temperatures[:bs],
            top_ps=sampling_info.top_ps[:bs],
            top_ks=sampling_info.top_ks[:bs],
            min_ps=sampling_info.min_ps[:bs],
            out=out,
        )
        return CanaryInfoDeviceOutput(values=out)

    def on_sampled(
        self,
        *,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        next_token_ids: torch.Tensor,
    ) -> None:
        if not self._canary_info_enabled:
            return
        bs = int(next_token_ids.shape[0])
        logits_output.auxiliary_device_output = append_auxiliary_output(
            logits_output.auxiliary_device_output,
            self._compute_canary_info(
                forward_batch=forward_batch,
                out_cache_loc=self._workspace.last_written_rows[:bs].view(bs, 1),
                next_token_ids=next_token_ids.view(bs, 1),
                accept_lens=None,
            ),
        )

    def on_verify_accept(
        self,
        *,
        logits_output: LogitsProcessorOutput,
        verify_forward_batch: ForwardBatch,
        predict: torch.Tensor,
        accept_lens: torch.Tensor,
        num_draft_tokens: int,
    ) -> None:
        if not self._canary_info_enabled:
            return
        bs = accept_lens.numel()
        # The verify forward's new rows, as its plan resolved its out_cache_loc
        # before the forward, in the same order; no forward of this manager ran since.
        rows = self._workspace.write_rows[self._canary_info_band]
        logits_output.auxiliary_device_output = append_auxiliary_output(
            logits_output.auxiliary_device_output,
            self._compute_canary_info(
                forward_batch=verify_forward_batch,
                out_cache_loc=rows[: bs * num_draft_tokens].view(bs, num_draft_tokens),
                next_token_ids=predict.view(bs, num_draft_tokens),
                accept_lens=accept_lens,
            ),
        )

    def mark_init_finished(self) -> None:
        for single_forward_manager in self._single_forward_managers:
            single_forward_manager.phase_checker.enable_assert()
        self._device_state.enable_chain_position_assert.fill_(1)

    def attach_radix_cache(self, radix_cache: BasePrefixCache) -> None:
        refuse_unsupported_at_serving(
            tree_cache_type=type(radix_cache), sweep_interval=self.config.sweep_interval
        )
        self._sweep_orchestrator.attach_radix_cache(radix_cache)
        self._perturb_manager.attach_radix_cache(radix_cache)

    def stamp_prompt_rows(
        self,
        *,
        input_ids: Sequence[int],
        slots: torch.Tensor,
        committed_prefix: int,
        retained_from: Mapping[str, int],
    ) -> None:
        """Writes the labels a prefill forward writes for a prompt at positions
        ``0..len(input_ids)`` in ``slots``, for a PD decode request whose rows
        arrived without a transfer (a fake-transfer warmup): its next forward
        then checks them like any other. Returns once they are written.

        Each band stamps only the rows this handoff gave the decode: from the
        prefix committed to it (``committed_prefix``, rows the decode already
        held, which keep their own labels) or, for a window, from the cursor
        ``retained_from`` gives the band's sub-pool (``Req.kv.evicted_seqlens``),
        whichever is later; a band with nothing past that launches nothing. A
        row missing inside the interval is reported, as before. The positions
        before it get no row here, yet the first stamped row must carry the
        chain a prefill leaves there: the head runs the chain over them into
        the padding row 0, which no read resolves, and the stamped rows chain
        on from it. The tail never sees the padding row, whose one label could
        seal only the last of them."""
        device = slots.device
        num_tokens = len(input_ids)
        tokens = torch.tensor(input_ids, dtype=torch.int64, device=device)
        positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
        for band in self._bands:
            endpoints = [
                endpoint
                for endpoint in self._endpoints
                if not is_sweep_tag(endpoint.kernel_kind)
                and launches_for(endpoint, band)
            ]
            retained = retained_from.get(band.sub_pool, 0)
            start = min(max(committed_prefix, retained), num_tokens)
            if start == num_tokens:
                continue
            seed = -1
            if start > 0:
                self._stamp(
                    endpoints=[
                        endpoint
                        for endpoint in endpoints
                        if endpoint.kernel_kind.canary_pass is CanaryPass.HEAD
                    ],
                    tokens=tokens[:start],
                    positions=positions[:start],
                    rows=torch.full(
                        (start,),
                        TOKEN_TO_KV_SLOT_PADDING,
                        dtype=torch.int64,
                        device=device,
                    ),
                    seed=-1,
                )
                seed = TOKEN_TO_KV_SLOT_PADDING
            self._stamp(
                endpoints=endpoints,
                tokens=tokens[start:],
                positions=positions[start:],
                # This transfer has no attention metadata. Resolve its slots here.
                rows=band.resolve_rows(slots[start:num_tokens]),
                seed=seed,
            )
        # The scheduler stream wrote them; the request's forward runs on another.
        torch.get_device_module(device).current_stream(device).synchronize()

    def _stamp(
        self,
        *,
        endpoints: Sequence[CanaryEndpoint],
        tokens: torch.Tensor,
        positions: torch.Tensor,
        rows: torch.Tensor,
        seed: int,
    ) -> None:
        """One request's ``rows`` written by ``endpoints``, chaining from the
        label at row ``seed``, or from the anchor when it is -1."""
        device = tokens.device
        plan = WritePlan(
            write_offsets=torch.tensor(
                [0, tokens.shape[0]], dtype=torch.int64, device=device
            ),
            write_seed_slot_indices=torch.full(
                (1,), seed, dtype=torch.int64, device=device
            ),
            write_num_valid_reqs=torch.ones(1, dtype=torch.int32, device=device),
        )
        for endpoint in endpoints:
            endpoint.launch_write(
                write_plan=plan,
                input_ids=tokens,
                positions=positions,
                write_rows=rows,
                violation_log=self._device_state.violation_log,
                real_kv_hash_mode=self.config.real_kv_hash_mode,
            )

    def _get_outer_step_counter(self) -> int:
        return self._outer_step_counter


@contextmanager
def context_tuple(ctx_a, ctx_b):
    with ctx_a, ctx_b:
        yield
