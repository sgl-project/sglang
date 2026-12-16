from __future__ import annotations

import hashlib
import logging
import math
import os
from datetime import timedelta
from pathlib import Path
from typing import Optional, Union

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark.dspark_schedule import (
    ScheduleVerifyLensTopk,
    compute_sort_survival,
)
from sglang.srt.distributed.dsv41_shm_ipc import (
    get_or_create_shm_communicator,
    shm_collectives_enabled,
)
from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.layers.dp_attention import (
    is_dp_attention_enabled,
    require_mlp_tp_gather,
)
from sglang.srt.managers.overlap_utils import (
    CONFIDENCE_RELAY_RING_LAG,
    FutureMap,
    ResolvedConfidence,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_model,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dspark_components.dspark_sps import (
    SpsAdditiveCostTable,
    SpsCostTable,
    _interp_clamped,
    build_uninitialized_sps_table,
    is_uninitialized_sps_table,
    load_sps_table_from_path,
    sps_table_step_seconds,
)
from sglang.srt.speculative.dspark_components.dspark_sts import (
    load_sts_calibration_from_path,
)
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyLayout,
    RaggedVerifyMode,
    read_ragged_verify_mode,
    round_up_grid,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.utils.invariants import (
    Bucket,
    Invariant,
    IsTrue,
    expect,
    resolve_level,
)

logger = logging.getLogger(__name__)

# Scheduled verify lengths must not exceed the per-step token budget.
_VERIFY_LEN_BUDGET = Invariant("dspark.verify_len_budget", Bucket.GUARD, IsTrue())


class VerifyWindow(msgspec.Struct, frozen=True):
    positions_2d: torch.Tensor
    verify_cache_loc: torch.Tensor
    verify_cache_loc_2d: torch.Tensor
    # The iteration's plan of `verify_cache_loc`: the draft block, the verify
    # and the target-hidden KV writes all take their ids from it.
    iteration_ids: IterationIds


class VerifyTierResolution(msgspec.Struct, frozen=True):
    tier_num_reqs: int
    tier_num_tokens: Optional[int]
    graph_num_tokens_floor: int
    exceeds_captured_grid: bool
    # None when the floor is empty, no ragged capture grid exists, or the tier
    # exceeds the captured grid.
    graph_num_tokens: Optional[int]


class DSparkVerifyPlanner:
    _pd_eager_step = False
    _complex_dp_tier = False
    _validate_captured_tiers = False

    def __init__(
        self,
        *,
        draft_model,
        gamma: int,
        model_runner,
        device,
        tp_rank: int,
        verify_num_draft_tokens: int,
        tp_sync: SpecTpSync,
        online_confidence: bool = False,
    ) -> None:
        self.draft_model = draft_model
        self.gamma = gamma
        self.model_runner = model_runner
        self.device = device
        self.verify_num_draft_tokens = verify_num_draft_tokens
        self._tp_sync = tp_sync
        self._align_verify_tokens_to_graph_tier = (
            get_spec().speculative_dspark_align_verify_tokens_to_graph_tier
        )

        self._confidence_head = getattr(self.draft_model, "confidence_head", None)
        self._online_confidence = online_confidence

        sts_path = get_spec().speculative_dspark_confidence_sts_path
        if sts_path and self._confidence_head is not None:
            calibration = load_sts_calibration_from_path(sts_path)
            sts_temperatures = torch.tensor(
                calibration.temperatures, dtype=torch.float32, device=device
            )
            if envs.SGLANG_DSPARK_STS_COLLECT_PATH.get() and not bool(
                torch.all(sts_temperatures == 1.0)
            ):
                raise ValueError(
                    "DSpark STS data collection (SGLANG_DSPARK_STS_COLLECT_PATH) "
                    "requires identity temperatures, but a non-identity calibration "
                    f"was loaded from {sts_path}. Collect pre-calibration logits with "
                    "no table (omit --speculative-dspark-confidence-sts-path)."
                )
            if sts_temperatures.numel() != self.gamma:
                raise ValueError(
                    "DSpark STS calibration was fit for gamma="
                    f"{sts_temperatures.numel()} but the runtime gamma is "
                    f"{self.gamma}; refit the table for gamma={self.gamma} or omit "
                    "--speculative-dspark-confidence-sts-path."
                )
            self._confidence_head.sts_temperatures = sts_temperatures
            if tp_rank == 0:
                logger.info(
                    "DSpark STS calibration loaded from %s (gamma=%d); per-position "
                    "temperatures applied to confidence-head survival.",
                    sts_path,
                    self.gamma,
                )
        elif sts_path and self._confidence_head is None:
            if tp_rank == 0:
                logger.warning(
                    "DSpark STS calibration path given but no confidence head present "
                    "(static mode, or the online acceptance estimator, which "
                    "calibrates itself); ignoring %s.",
                    sts_path,
                )

        self._ragged_verify_mode = read_ragged_verify_mode()
        self._schedule_cfg = DSparkScheduleConfig(gamma=self.gamma)
        self._budget_planner: Optional[HostConfidenceBudgetPlanner] = None
        self._dynamic_graph_tier = False
        self._dp_tier_gather_enabled = False
        self._shm_tier_gather = False
        self._is_verify_all = True
        self._uniform_layout_cache: dict = {}
        if self._ragged_verify_mode is not RaggedVerifyMode.STATIC:
            if not self.carries_confidence:
                raise ValueError(
                    f"DSpark ragged-verify mode {self._ragged_verify_mode.value!r} "
                    f"schedules per-request verify lengths from draft confidences, but "
                    f"the draft has neither a confidence head nor the online "
                    f"acceptance estimator. Run SGLANG_RAGGED_VERIFY_MODE=static."
                )
            sps_table = build_sps_cost_table(
                verify_num_draft_tokens=self.verify_num_draft_tokens,
            )
            self._is_verify_all = (
                self._ragged_verify_mode is RaggedVerifyMode.COMPACT
                and is_uninitialized_sps_table(sps_table)
            )
            relay_lag_steps = (
                CONFIDENCE_RELAY_RING_LAG
                if get_schedule().launches_before_result
                else 0
            )
            self._budget_planner = HostConfidenceBudgetPlanner(
                sps_table=sps_table,
                cfg=self._schedule_cfg,
                model_runner=self.model_runner,
                relay_lag_steps=relay_lag_steps,
            )
            self._dynamic_graph_tier = not is_dp_attention_enabled()
            self._pd_compact = (
                self.is_compact_mode
                and get_disagg().disaggregation_mode == "decode"
                and is_dp_attention_enabled()
                and self.model_runner.spec_algorithm.is_dspark()
                and self.model_runner.model_config.hf_config.model_type
                == "deepseek_v41"
            )
            self._dp_tier_gather_enabled = (
                self._ragged_verify_mode is RaggedVerifyMode.COMPACT
                and is_dp_attention_enabled()
                and get_parallel().attn_tp_size == 1
                and get_parallel().attn_cp_size == 1
                and require_mlp_tp_gather()
                and get_schedule().launches_before_result
                and (
                    get_disagg().disaggregation_mode == "null"
                    or (self._pd_compact and envs.SGLANG_DSPARK_PD_DP_TIER_GATHER.get())
                )
                and get_parallel().pp_size == 1
                and not envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()
            )
            # Rank-local; validate_dp_tier_config checks it equal on every rank.
            self._shm_tier_gather = (
                self._dp_tier_gather_enabled
                and envs.SGLANG_OPT_DSV41_SHM_TIER_GATHER.get()
                and shm_collectives_enabled()
            )
            policy = envs.SGLANG_DSPARK_DP_TIER_POLICY.get()
            if policy not in ("max", "complex"):
                raise ValueError("SGLANG_DSPARK_DP_TIER_POLICY must be max or complex")
            self._complex_dp_tier = (
                self._dp_tier_gather_enabled
                and policy == "complex"
                and self.model_runner.spec_algorithm.is_dspark()
            )
            if tp_rank == 0:
                _, sps_table_source = resolve_sps_cost_table_path()
                logger.info(
                    "DSpark ragged-verify scheduler enabled (mode=%s, lag=%d, "
                    "relay_lag=%d, sps_table=%s, graph_tier=%s).",
                    self._ragged_verify_mode.value,
                    self._budget_planner.lag_steps,
                    relay_lag_steps,
                    sps_table_source,
                    (
                        "dynamic"
                        if self._dynamic_graph_tier
                        else (
                            "dp-gathered" if self._dp_tier_gather_enabled else "pinned"
                        )
                    ),
                )
                if isinstance(sps_table, SpsCostTable) and is_uninitialized_sps_table(
                    sps_table
                ):
                    logger.warning(
                        "DSpark SPS table is uninitialized (flat): the verify "
                        "budget degenerates to verify-all (zero scheduling gain). "
                        "Pass a profiled --speculative-dspark-sps-table-path."
                    )

    def validate_dp_tier_config(self) -> None:
        """Rendezvous before target capture, independent of forward collectives."""
        if self._budget_planner is None or not is_dp_attention_enabled():
            return
        is_pd_decode = get_disagg().disaggregation_mode == "decode"
        # Every gathering rank must agree on the gather's transport before the
        # first step; a rank alone on SHM would leave its peers in Gloo.
        if not is_pd_decode and not self._dp_tier_gather_enabled:
            return
        from sglang.srt.model_executor.cuda_graph_config import Backend
        from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
            get_batch_sizes_to_capture,
        )

        if is_pd_decode:
            from sglang.srt.configs.model_config import is_deepseek_v4

            if self.model_runner.model_config.hf_config.model_type != "deepseek_v41":
                # The new PD path only admits DeepSeek-V4.1.
                return
            draft_config = self.model_runner.spec_aux_config.draft_model_config
            if draft_config is None or not is_deepseek_v4(draft_config.hf_config):
                raise ValueError(
                    "DeepSeek-V4.1 DSpark PD ragged verify requires the V4 MoE draft"
                )
        decode_graph = get_exec().graph.cuda_graph_config.decode
        width = self.verify_num_draft_tokens
        sizes = []
        if decode_graph.backend != Backend.DISABLED:
            sizes, _ = get_batch_sizes_to_capture(self.model_runner, width)
        grid = [size * width for size in sizes]
        sig_payload = {
            "mode": self.mode_value,
            "pd_gather": envs.SGLANG_DSPARK_PD_DP_TIER_GATHER.get(),
            "effective_gather": self._dp_tier_gather_enabled,
            "shm_tier_gather": self._shm_tier_gather,
            "policy": envs.SGLANG_DSPARK_DP_TIER_POLICY.get(),
            "align_verify_tokens_to_graph_tier": self._align_verify_tokens_to_graph_tier,
            "width": width,
            "sps_sha256": hashlib.sha256(
                msgspec.json.encode(self._budget_planner.sps_table)
            ).hexdigest(),
            "capture_grid": grid,
        }
        signature = msgspec.json.encode(sig_payload)
        # Static ranks do not join a new collective. A missing participant
        # (e.g. one static process) times out here instead of wedging capture.
        group = get_parallel().tp_group.cpu_group
        store = torch.distributed.distributed_c10d._get_process_group_store(group)
        rank = torch.distributed.get_rank(group)
        epoch = store.add(f"dspark-tier/epoch/{rank}", 1)
        keys = [
            f"dspark-tier/{epoch}/{i}"
            for i in range(torch.distributed.get_world_size(group))
        ]
        store.set(keys[rank], signature)
        try:
            store.wait(keys, timedelta(seconds=600))
        except RuntimeError as exc:
            raise RuntimeError(
                "DSpark tier configuration rendezvous timed out before graph "
                "capture. Check ragged verify mode and tier settings on every DP rank."
            ) from exc
        signatures = store.multi_get(keys)
        if any(other != signature for other in signatures):
            raise ValueError(
                f"Inconsistent DSpark tier configuration by DP rank: {signatures}"
            )
        if self._complex_dp_tier and sizes:
            for bs in range(max(sizes) + 1):
                for tier in grid:
                    seconds = _complex_step_seconds(
                        self._budget_planner.sps_table, bs, tier
                    )
                    if not math.isfinite(seconds) or seconds <= 0:
                        raise ValueError(
                            "DSpark complex DP tier requires finite positive SPS step "
                            f"times, got {seconds} for bs={bs}, tier={tier}"
                        )
        self._validate_captured_tiers = is_pd_decode or self._complex_dp_tier

    @property
    def carries_confidence(self) -> bool:
        return self._confidence_head is not None or self._online_confidence

    @property
    def schedules_verify_budget(self) -> bool:
        return self._budget_planner is not None

    @property
    def is_compact_mode(self) -> bool:
        return self._ragged_verify_mode is RaggedVerifyMode.COMPACT

    @property
    def is_verify_all(self) -> bool:
        # A pinned budget (the SPS profiler's --fracs cells) is scheduled even
        # without a cost table; the scheduler refuses to pin one under an
        # SGLANG_SIMULATE_ACC_LEN that can run past the trimmed lengths.
        return self._is_verify_all and (
            self._budget_planner is None
            or self._budget_planner.forced_budget_frac is None
        )

    @property
    def mode_value(self) -> str:
        return self._ragged_verify_mode.value

    @property
    def lag_steps(self) -> Optional[int]:
        if self._budget_planner is None:
            return None
        return self._budget_planner.lag_steps

    def take_budget_decision(self) -> Optional[VerifyBudgetDecision]:
        if self._budget_planner is None:
            return None
        return self._budget_planner.take_last_decision()

    def should_run_compact(self, *, layout: Optional[RaggedVerifyLayout]) -> bool:
        return (
            self._ragged_verify_mode is RaggedVerifyMode.COMPACT and layout is not None
        )

    def prepare_verify_budget(
        self, batch: ScheduleBatch, future_map: FutureMap
    ) -> None:
        if self._budget_planner is None:
            return
        bs = batch.batch_size()
        if self._pd_compact:
            # The scheduler prepares and launches the same batch in order.
            # Eager DP padding needs real local widths, including zero on idle.
            runner = self.model_runner.decode_cuda_graph_runner
            self._pd_eager_step = not (
                batch.can_run_decode_cuda_graph
                and runner is not None
                and runner.ragged_verify_mode
                and runner.attn_backend.supports_ragged_verify_graph
            )
            if self._pd_eager_step:
                batch.can_run_decode_cuda_graph = False
        draft_input = batch.spec_info
        budget = None
        self._budget_planner.note_non_decode_step()
        if not bs or batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            vote = 0
        elif self.is_verify_all or not self.plans_verify_budget(num_reqs=bs):
            vote = bs * self.verify_num_draft_tokens
        else:
            if draft_input is not None:
                budget = self._budget_from_resolved(
                    resolved=future_map.resolve_confidence_cpu(batch),
                    req_pool_indices_cpu=batch.req_pool_indices_cpu,
                )
            vote = local_verify_tier_num_tokens(
                bs=bs,
                verify_token_budget=budget,
                verify_num_draft_tokens=self.verify_num_draft_tokens,
                min_verify_len=self._schedule_cfg.min_verify_len,
            )
        if draft_input is not None and not batch.forward_mode.is_extend():
            draft_input.verify_token_budget = budget
        batch.spec_verify_tier_num_tokens = vote
        self._maybe_gather_dp_verify_tier(batch=batch, local_tier_num_tokens=vote)

    def _maybe_gather_dp_verify_tier(
        self, *, batch: ScheduleBatch, local_tier_num_tokens: int
    ) -> None:
        batch.global_spec_verify_live_rows = None
        if not self._dp_tier_gather_enabled:
            return
        if batch.is_extend_in_batch:
            batch.global_spec_verify_tier_num_tokens = None
            return
        cpu_group = get_parallel().tp_group.cpu_group
        fields = [local_tier_num_tokens]
        if self._complex_dp_tier:
            grid = ragged_capture_num_tokens(model_runner=self.model_runner) or []
            bs = batch.batch_size()
            decision = self._budget_planner.last_decision
            curve = decision.expected_tokens if decision is not None else None
            fields.extend((bs, int(bs > 0 and curve is None)))
            # Row layout: vote, bs, bypass, then (expected tokens, seconds)
            # for every captured tier. Idle ranks contribute only step times.
            # An empty curve has no last entry for clamp_(0, -1) to land on.
            if curve is None or len(curve) == 0:
                expected = [0.0] * len(grid)
            else:
                budgets = (torch.tensor(grid, dtype=torch.int64) - bs).clamp_(
                    0, len(curve) - 1
                )
                expected = curve[budgets].tolist()
            for tier, tokens in zip(grid, expected):
                seconds = _complex_step_seconds(
                    self._budget_planner.sps_table, bs, tier
                )
                fields.extend((tokens, seconds))
        local_tensor = torch.tensor(
            fields, dtype=torch.float64 if self._complex_dp_tier else torch.int64
        )
        gathered = local_tensor.new_empty(
            torch.distributed.get_world_size(group=cpu_group) * len(fields)
        )
        _gather_tier_rows(
            gathered=gathered,
            local_tensor=local_tensor,
            group=cpu_group,
            use_shm=self._shm_tier_gather,
        )
        if self._pd_eager_step:
            batch.global_spec_verify_tier_num_tokens = None
            return
        if self._complex_dp_tier:
            rows = gathered.view(-1, len(fields)).tolist()
            votes = [int(row[0]) for row in rows]
        else:
            votes = gathered.tolist()
        batch.global_spec_verify_tier_num_tokens = votes
        if not self._align_verify_tokens_to_graph_tier:
            # A known vote bounds the unaligned top-k schedule. Replay treats
            # a missing budget (-1) as full width on that rank.
            batch.global_spec_verify_live_rows = list(votes)
        if not self._complex_dp_tier:
            return
        if (
            not grid
            or any(row[2] for row in rows)
            or dp_global_verify_tier_num_tokens(global_tier_num_tokens=votes) is None
        ):
            return
        max_bs = int(max(row[1] for row in rows))
        if max_bs > ragged_capture_max_slots(model_runner=self.model_runner):
            return
        tier = choose_complex_dp_tier(grid=grid, rows=rows, max_bs=max_bs)
        if tier is None:
            return
        # The worker consumes this common floor through the same interface
        # as max(votes). Raw rank-local votes remain on their own batches.
        batch.global_spec_verify_tier_num_tokens = [
            tier if row[1] else 0 for row in rows
        ]
        # The selected tier replaces each local budget, even with alignment on.
        batch.global_spec_verify_live_rows = [
            min(int(row[1]) * self.verify_num_draft_tokens, tier) for row in rows
        ]
        if bs and batch.spec_info is not None:
            decision.budget = min(bs * self.verify_num_draft_tokens, tier) - bs
            batch.spec_info.verify_token_budget = decision.budget
            # Observability only: the step runs at the slowest rank's time.
            decision.predicted_step_seconds = complex_dp_tier_step_seconds(
                grid=grid, rows=rows, tier=tier
            )
            decision.predicted_theta = None

    def note_non_decode_step(self) -> None:
        if self._budget_planner is not None:
            self._budget_planner.note_non_decode_step()

    def plans_verify_budget(self, *, num_reqs: int) -> bool:
        """Whether a verify budget can shrink a decode step of ``num_reqs``
        requests. It cannot when even the shortest plan replays the compact
        graph of the full block, as for a single request: the step then
        verifies every draft and prices no budget."""
        if (
            self._ragged_verify_mode is not RaggedVerifyMode.COMPACT
            or not self._dynamic_graph_tier
        ):
            return True
        full_tier = self._compact_graph_tier(num_reqs * self.verify_num_draft_tokens)
        floor_tier = self._compact_graph_tier(
            num_reqs * max(self._schedule_cfg.min_verify_len, 1)
        )
        return full_tier is None or floor_tier != full_tier

    def _plan_verifies_every_draft(
        self, *, num_reqs: int, budget: Optional[int]
    ) -> bool:
        """Whether the plan of ``budget`` replays the compact graph of the full
        block. Trimming it would only turn verified drafts into padding rows of
        the same graph, so the step verifies every draft."""
        if budget is None:
            return True
        if not self._dynamic_graph_tier:
            return False
        full_tier = self._compact_graph_tier(num_reqs * self.verify_num_draft_tokens)
        tier_num_tokens = local_verify_tier_num_tokens(
            bs=num_reqs,
            verify_token_budget=budget,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            min_verify_len=self._schedule_cfg.min_verify_len,
        )
        return full_tier is not None and (
            self._compact_graph_tier(tier_num_tokens) == full_tier
        )

    def _compact_graph_tier(self, num_tokens: int) -> Optional[int]:
        """The captured compact verify graph that holds ``num_tokens`` tokens,
        or None without one."""
        capture_num_tokens = ragged_capture_num_tokens(model_runner=self.model_runner)
        if capture_num_tokens is None or num_tokens > capture_num_tokens[-1]:
            return None
        return round_up_grid(num_tokens, capture_num_tokens)

    def set_forced_budget_frac(self, frac) -> None:
        if self._budget_planner is not None:
            self._budget_planner.forced_budget_frac = frac

    def compute_budget_sync(
        self,
        *,
        confidence: torch.Tensor,
        prefix_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> Optional[int]:
        del prefix_lens
        if self._budget_planner is None:
            return None
        req_pool_indices_cpu = req_pool_indices.to("cpu").to(torch.int64)
        generation = self.model_runner.req_to_token_pool.req_generation[
            req_pool_indices_cpu
        ].clone()
        resolved = ResolvedConfidence(
            confidence=confidence.to("cpu"),
            generation=generation,
        )
        return self._budget_from_resolved(
            resolved=resolved, req_pool_indices_cpu=req_pool_indices_cpu
        )

    def resolve_verify_token_budget(
        self,
        *,
        draft_input: DFlashDraftInputV2,
        confidence: Optional[torch.Tensor],
        prefix_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> Optional[int]:
        """Per-step verify-token budget: under overlap it was precomputed into
        the draft input by prepare_verify_budget; otherwise compute it now."""
        if not self.schedules_verify_budget or confidence is None:
            return None
        if get_schedule().launches_before_result:
            return draft_input.verify_token_budget
        if not self.plans_verify_budget(num_reqs=int(req_pool_indices.shape[0])):
            draft_input.verify_token_budget = None
            return None

        # No collective: the budget derives only from the broadcast draft tokens
        # (via confidence), replicated req_generation, and the static sps table.
        draft_input.verify_token_budget = self.compute_budget_sync(
            confidence=confidence,
            prefix_lens=prefix_lens,
            req_pool_indices=req_pool_indices,
        )
        return draft_input.verify_token_budget

    def confidence_budget_prepare(self):
        if not self.schedules_verify_budget:
            return None
        if self._validate_captured_tiers:
            # Scheduler binds this callback after target capture. Check what
            # every runner actually built before accepting the first request.
            runner = self.model_runner.decode_cuda_graph_runner
            captured = (
                None
                if runner is None
                else (
                    runner.capture_bs,
                    runner.capture_num_tokens,
                    runner.attn_backend.supports_ragged_verify_graph,
                )
            )
            group = get_parallel().tp_group.cpu_group
            grids = [None] * torch.distributed.get_world_size(group)
            torch.distributed.all_gather_object(grids, captured, group=group)
            if any(grid != captured for grid in grids):
                raise ValueError(
                    f"Inconsistent DSpark captured grids by DP rank: {grids}"
                )
        return self.prepare_verify_budget

    def _budget_from_resolved(
        self,
        *,
        resolved: Optional[ResolvedConfidence],
        req_pool_indices_cpu: torch.Tensor,
    ) -> Optional[int]:
        if resolved is None:
            self._budget_planner.note_non_decode_step()
            return None
        current_generation = self.model_runner.req_to_token_pool.req_generation[
            req_pool_indices_cpu.to(torch.int64)
        ]
        return int(
            self._budget_planner.compute_budget(
                confidence=resolved.confidence,
                generation=resolved.generation,
                current_generation=current_generation,
                req_pool_indices_cpu=req_pool_indices_cpu,
                keep_expected_tokens=self._complex_dp_tier,
            )
        )

    def schedule_layout(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        device: torch.device,
        confidence: Optional[torch.Tensor],
        budget: Optional[int],
        global_num_reqs: Optional[int] = None,
        dp_tier_num_tokens: Optional[int] = None,
    ) -> Optional[RaggedVerifyLayout]:
        if self._ragged_verify_mode is RaggedVerifyMode.STATIC or self._pd_eager_step:
            return None
        num_reqs = int(req_pool_indices.shape[0])
        if self._ragged_verify_mode is RaggedVerifyMode.COMPACT and (
            self.is_verify_all
            or (
                dp_tier_num_tokens is None
                and self._plan_verifies_every_draft(
                    num_reqs=num_reqs if global_num_reqs is None else global_num_reqs,
                    budget=budget,
                )
            )
        ):
            # Verify-all: the uniform layout (or None, past the captured grid)
            # is constant per (bs, tier); serve it from cache instead of paying
            # the per-step schedule and its host<->device round-trips.
            key = (num_reqs, global_num_reqs, dp_tier_num_tokens)
            if key not in self._uniform_layout_cache:
                self._uniform_layout_cache[key] = uniform_ragged_layout(
                    bs=key[0],
                    device=device,
                    verify_num_draft_tokens=self.verify_num_draft_tokens,
                    ragged_verify_mode=self._ragged_verify_mode,
                    model_runner=self.model_runner,
                    tier_num_reqs=global_num_reqs,
                    tier_num_tokens=dp_tier_num_tokens,
                )
            return self._uniform_layout_cache[key]
        verify_lens = self._schedule_verify_lens(
            req_pool_indices=req_pool_indices,
            prefix_lens=prefix_lens,
            device=device,
            confidence=confidence,
            budget=self._budget_aligned_to_graph_tier(
                req_pool_indices=req_pool_indices,
                budget=budget,
                global_num_reqs=global_num_reqs,
                dp_tier_num_tokens=dp_tier_num_tokens,
            ),
        )
        if verify_lens is None:
            assert dp_tier_num_tokens is None, (
                "dp tier agreement present but local verify lens are None; "
                "the gathered hint and the local budget diverged"
            )
            if self._ragged_verify_mode is RaggedVerifyMode.COMPACT:
                return uniform_ragged_layout(
                    bs=len(req_pool_indices),
                    device=device,
                    verify_num_draft_tokens=self.verify_num_draft_tokens,
                    ragged_verify_mode=self._ragged_verify_mode,
                    model_runner=self.model_runner,
                    tier_num_reqs=global_num_reqs,
                )
            return None
        bs = int(verify_lens.shape[0])
        tier = self._resolve_verify_tier(
            num_reqs=bs,
            global_num_reqs=global_num_reqs,
            dp_tier_num_tokens=dp_tier_num_tokens,
            budget=budget,
        )
        if tier.exceeds_captured_grid:
            return None
        graph_num_tokens_floor = tier.graph_num_tokens_floor
        if tier.graph_num_tokens is not None:
            return RaggedVerifyLayout.from_verify_lens_device(
                verify_lens=verify_lens, graph_num_tokens=tier.graph_num_tokens
            )
        verify_lens_cpu = verify_lens.to("cpu").tolist()
        grid = verify_layout_grid(
            verify_lens_cpu=verify_lens_cpu,
            ragged_verify_mode=self._ragged_verify_mode,
            model_runner=self.model_runner,
        )
        return RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=verify_lens_cpu,
            device=device,
            grid=grid,
            graph_num_tokens_floor=graph_num_tokens_floor,
        )

    def _budget_aligned_to_graph_tier(
        self,
        *,
        req_pool_indices: torch.Tensor,
        budget: Optional[int],
        global_num_reqs: Optional[int],
        dp_tier_num_tokens: Optional[int],
    ) -> Optional[int]:
        # Flag off (default): returns budget unchanged, so the schedule below is
        # byte-for-byte the original. On: ceils role 1's verify-token total up to the
        # padded graph tier graph_num_tokens = round_up(dp-max tier, captured token
        # bucket), which folds in the cuda-graph bucket round-up (H1) and the dp
        # cross-rank max (H2); role 2 (the single top-k) then admits that many real
        # draft tokens. graph_num_tokens is derived from the same (request count,
        # gathered dp tier, original budget) inputs the layout below uses, so the two
        # agree by construction -- this only feeds the larger budget into the top-k,
        # it does not touch the layout's own tier computation.
        if not self._align_verify_tokens_to_graph_tier or budget is None:
            return budget
        tier = self._resolve_verify_tier(
            num_reqs=int(req_pool_indices.shape[0]),
            global_num_reqs=global_num_reqs,
            dp_tier_num_tokens=dp_tier_num_tokens,
            budget=budget,
        )
        if tier.graph_num_tokens is None:
            return budget
        return graph_tier_fill_budget(
            graph_num_tokens=tier.graph_num_tokens,
            bs=int(req_pool_indices.shape[0]),
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            min_verify_len=self._schedule_cfg.min_verify_len,
        )

    def _resolve_verify_tier(
        self,
        *,
        num_reqs: int,
        global_num_reqs: Optional[int],
        dp_tier_num_tokens: Optional[int],
        budget: Optional[int],
    ) -> VerifyTierResolution:
        """Single source for the ragged verify graph tier. Token sources, in
        priority order: the DP-gathered cross-rank tier, the local
        budget-derived tier (dynamic), or the full-block floor (None)."""
        tier_num_reqs = num_reqs if global_num_reqs is None else global_num_reqs
        if dp_tier_num_tokens is not None:
            assert global_num_reqs is not None, (
                "dp tier agreement requires the dp-global request count; "
                "keying the tier off the local bs diverges across ranks"
            )
            tier_num_tokens = dp_tier_num_tokens
        elif self._dynamic_graph_tier and budget is not None:
            tier_num_tokens = local_verify_tier_num_tokens(
                bs=tier_num_reqs,
                verify_token_budget=budget,
                verify_num_draft_tokens=self.verify_num_draft_tokens,
                min_verify_len=self._schedule_cfg.min_verify_len,
            )
        else:
            tier_num_tokens = None
        graph_num_tokens_floor = verify_layout_graph_num_tokens_floor(
            num_reqs=tier_num_reqs,
            ragged_verify_mode=self._ragged_verify_mode,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            model_runner=self.model_runner,
            tier_num_tokens=tier_num_tokens,
        )
        if self._complex_dp_tier and dp_tier_num_tokens is not None:
            graph_num_tokens_floor = dp_tier_num_tokens
        exceeds_captured_grid = ragged_layout_exceeds_captured_grid(
            num_reqs=tier_num_reqs,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            model_runner=self.model_runner,
            tier_tokens_hint=tier_num_tokens,
        )
        capture_num_tokens = ragged_capture_num_tokens(model_runner=self.model_runner)
        graph_num_tokens = (
            round_up_grid(graph_num_tokens_floor, capture_num_tokens)
            if not exceeds_captured_grid
            and graph_num_tokens_floor > 0
            and capture_num_tokens is not None
            else None
        )
        return VerifyTierResolution(
            tier_num_reqs=tier_num_reqs,
            tier_num_tokens=tier_num_tokens,
            graph_num_tokens_floor=graph_num_tokens_floor,
            exceeds_captured_grid=exceeds_captured_grid,
            graph_num_tokens=graph_num_tokens,
        )

    def _schedule_verify_lens(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        device: torch.device,
        confidence: Optional[torch.Tensor],
        budget: Optional[int],
    ) -> Optional[torch.Tensor]:
        if self._budget_planner is None or confidence is None or budget is None:
            return None
        verify_lens = ScheduleVerifyLensTopk.execute(
            confidence=confidence,
            budget=budget,
            cfg=self._schedule_cfg,
        ).to(device=device, dtype=torch.int32)
        self._tp_sync.sync(SpecTpSyncSite.DSPARK_PLAN, verify_lens)

        if resolve_level() >= InvariantCheckLevel.WARN:
            verify_lens_64 = verify_lens.to(torch.int64)
            effective_floor = max(self._schedule_cfg.min_verify_len, 1)
            expect(
                _VERIFY_LEN_BUDGET,
                (verify_lens_64 - effective_floor).sum() <= budget,
                msg=f"budget={budget}",
            )

        if envs.SGLANG_DSPARK_DEBUG_CONFIDENCE_PREFIX_SCHEDULER.get():
            self._log_verify_lens_decision(
                req_pool_indices=req_pool_indices,
                prefix_lens=prefix_lens,
                budget=budget,
                sort_survival=compute_sort_survival(confidence),
                verify_lens=verify_lens,
            )

        return verify_lens

    def _log_verify_lens_decision(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        budget: int,
        sort_survival: torch.Tensor,
        verify_lens: torch.Tensor,
    ) -> None:
        cfg = self._schedule_cfg
        max_len = cfg.resolved_max_verify_len()
        req_ids = req_pool_indices.tolist()
        prefixes = prefix_lens.tolist()
        lens = verify_lens.tolist()
        sort_rows = sort_survival.to(torch.float32).tolist()
        logger.info(
            "[DSPARK-CPS] num_reqs=%d budget=%d gamma=%d verify_len_range=[%d,%d]",
            len(req_ids),
            budget,
            cfg.gamma,
            cfg.min_verify_len,
            max_len,
        )
        for row in range(len(req_ids)):
            survival_str = "[" + ", ".join(f"{p:.3f}" for p in sort_rows[row]) + "]"
            logger.info(
                "[DSPARK-CPS]   req=%d prefix=%d verify_len=%d sort_survival=%s",
                int(req_ids[row]),
                int(prefixes[row]),
                int(lens[row]),
                survival_str,
            )


def local_verify_tier_num_tokens(
    *,
    bs: int,
    verify_token_budget: Optional[int],
    verify_num_draft_tokens: int,
    min_verify_len: int,
) -> int:
    if verify_token_budget is None:
        return -1
    floor_tokens = bs * max(min_verify_len, 1)
    return min(floor_tokens + verify_token_budget, bs * verify_num_draft_tokens)


def graph_tier_fill_budget(
    *,
    graph_num_tokens: int,
    bs: int,
    verify_num_draft_tokens: int,
    min_verify_len: int,
) -> int:
    # top-k budget (tokens above the per-request floor) that makes the scheduled
    # total reach the padded graph tier, capped at bs * verify_num_draft_tokens
    # since a request cannot verify more than its proposed drafts. Inverse of
    # local_verify_tier_num_tokens: total = floor_tokens + budget.
    fill_total = min(graph_num_tokens, bs * verify_num_draft_tokens)
    floor_tokens = bs * max(min_verify_len, 1)
    return max(0, fill_total - floor_tokens)


def dp_global_verify_tier_num_tokens(
    *,
    global_tier_num_tokens: Optional[list[int]],
) -> Optional[int]:
    if global_tier_num_tokens is None:
        return None
    if any(tier_num_tokens < 0 for tier_num_tokens in global_tier_num_tokens):
        return None
    max_tier_num_tokens = max(global_tier_num_tokens, default=0)
    return max_tier_num_tokens if max_tier_num_tokens > 0 else None


def idle_ragged_layout(
    *,
    tier_num_reqs: int,
    dp_tier_num_tokens: Optional[int],
    device: torch.device,
    verify_num_draft_tokens: int,
    model_runner,
) -> Optional[RaggedVerifyLayout]:
    if ragged_capture_num_tokens(model_runner=model_runner) is None:
        if (
            get_disagg().disaggregation_mode == "decode"
            and model_runner.spec_algorithm.is_dspark()
            and model_runner.model_config.hf_config.model_type == "deepseek_v41"
        ):
            return None
        dp_tier_num_tokens = None
    if dp_tier_num_tokens is None:
        return uniform_ragged_layout(
            bs=tier_num_reqs,
            device=device,
            verify_num_draft_tokens=verify_num_draft_tokens,
            ragged_verify_mode=RaggedVerifyMode.COMPACT,
            model_runner=model_runner,
        )
    if ragged_layout_exceeds_captured_grid(
        num_reqs=tier_num_reqs,
        verify_num_draft_tokens=verify_num_draft_tokens,
        model_runner=model_runner,
        tier_tokens_hint=dp_tier_num_tokens,
    ):
        return None
    verify_lens_cpu = [1] * tier_num_reqs
    grid = verify_layout_grid(
        verify_lens_cpu=verify_lens_cpu,
        ragged_verify_mode=RaggedVerifyMode.COMPACT,
        model_runner=model_runner,
    )
    return RaggedVerifyLayout.from_verify_lens(
        verify_lens_cpu=verify_lens_cpu,
        device=device,
        grid=grid,
        graph_num_tokens_floor=dp_tier_num_tokens,
    )


def uniform_ragged_layout(
    *,
    bs: int,
    device: torch.device,
    verify_num_draft_tokens: int,
    ragged_verify_mode: RaggedVerifyMode,
    model_runner,
    tier_num_reqs: Optional[int] = None,
    tier_num_tokens: Optional[int] = None,
) -> Optional[RaggedVerifyLayout]:
    tier_num_reqs = bs if tier_num_reqs is None else tier_num_reqs
    if ragged_layout_exceeds_captured_grid(
        num_reqs=tier_num_reqs,
        verify_num_draft_tokens=verify_num_draft_tokens,
        model_runner=model_runner,
        tier_tokens_hint=tier_num_tokens,
    ):
        return None
    verify_lens_cpu = [verify_num_draft_tokens] * bs
    grid = verify_layout_grid(
        verify_lens_cpu=verify_lens_cpu,
        ragged_verify_mode=ragged_verify_mode,
        model_runner=model_runner,
    )
    graph_num_tokens_floor = verify_layout_graph_num_tokens_floor(
        num_reqs=tier_num_reqs,
        ragged_verify_mode=ragged_verify_mode,
        verify_num_draft_tokens=verify_num_draft_tokens,
        model_runner=model_runner,
        tier_num_tokens=tier_num_tokens,
    )
    return RaggedVerifyLayout.from_verify_lens(
        verify_lens_cpu=verify_lens_cpu,
        device=device,
        grid=grid,
        graph_num_tokens_floor=graph_num_tokens_floor,
    )


def verify_layout_grid(
    *,
    verify_lens_cpu: list[int],
    ragged_verify_mode: RaggedVerifyMode,
    model_runner,
) -> list[int]:
    total = sum(verify_lens_cpu)
    if ragged_verify_mode is not RaggedVerifyMode.COMPACT:
        return [total]
    capture_num_tokens = ragged_capture_num_tokens(model_runner=model_runner)
    if capture_num_tokens is None:
        return [total]
    return capture_num_tokens


def verify_layout_graph_num_tokens_floor(
    *,
    num_reqs: int,
    ragged_verify_mode: RaggedVerifyMode,
    verify_num_draft_tokens: int,
    model_runner,
    tier_num_tokens: Optional[int] = None,
) -> int:
    if (
        ragged_verify_mode is not RaggedVerifyMode.COMPACT
        or ragged_capture_num_tokens(model_runner=model_runner) is None
    ):
        return 0
    if tier_num_tokens is not None:
        return min(tier_num_tokens, num_reqs * verify_num_draft_tokens)
    return num_reqs * verify_num_draft_tokens


def ragged_capture_num_tokens(*, model_runner) -> Optional[list[int]]:
    runner = model_runner.decode_cuda_graph_runner
    if runner is None or not runner.ragged_verify_mode:
        return None
    return runner.capture_num_tokens


def ragged_capture_max_slots(*, model_runner) -> Optional[int]:
    runner = model_runner.decode_cuda_graph_runner
    if runner is None or not runner.ragged_verify_mode:
        return None
    return runner.max_bs


def ragged_layout_exceeds_captured_grid(
    *,
    num_reqs: int,
    verify_num_draft_tokens: int,
    model_runner,
    tier_tokens_hint: Optional[int] = None,
) -> bool:
    capture_num_tokens = ragged_capture_num_tokens(model_runner=model_runner)
    if capture_num_tokens is None:
        return False
    max_slots = ragged_capture_max_slots(model_runner=model_runner)
    if max_slots is not None and num_reqs > max_slots:
        return True
    tier_tokens = (
        tier_tokens_hint
        if tier_tokens_hint is not None
        else num_reqs * verify_num_draft_tokens
    )
    return tier_tokens > capture_num_tokens[-1]


def alloc_verify_window(
    *,
    batch: ScheduleBatch,
    bs: int,
    device: str,
    verify_num_draft_tokens: int,
    block_pos_offsets: torch.Tensor,
    model_runner,
    seq_lens_cpu: Optional[torch.Tensor],
    bonus: Optional[torch.Tensor] = None,
    anchor_ids: Optional[torch.Tensor] = None,
) -> VerifyWindow:
    """``seq_lens_cpu``: a host bound on ``batch.seq_lens``, which sizes the
    plan's read table. ``anchor_ids``, when given, gets ``bonus`` in column 0
    by the same launch (SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE)."""
    prefix_lens = batch.seq_lens
    verify_w = verify_num_draft_tokens
    positions_2d = None
    if anchor_ids is not None:
        positions_2d = torch.empty(
            (bs, verify_w), dtype=torch.int64, device=prefix_lens.device
        )
    plan = model_runner.runner_ids.plan_uniform_extend(
        req_pool_indices=batch.req_pool_indices,
        seq_lens=prefix_lens,
        seq_lens_cpu=seq_lens_cpu,
        width=verify_w,
        positions_out=positions_2d,
        anchor_src=bonus,
        anchor_out=anchor_ids,
    )
    if positions_2d is None:
        positions_2d = prefix_lens.unsqueeze(1) + block_pos_offsets
    verify_cache_loc = plan.write_virtual
    return VerifyWindow(
        positions_2d=positions_2d,
        verify_cache_loc=verify_cache_loc,
        verify_cache_loc_2d=verify_cache_loc.view(bs, verify_w),
        iteration_ids=plan,
    )


class DSparkScheduleConfig(msgspec.Struct):
    gamma: int
    min_verify_len: int = 1
    max_verify_len: int = 0
    survival_eps: float = 1e-6

    def resolved_max_verify_len(self) -> int:
        return self.max_verify_len or (self.gamma + 1)

    def validate(self) -> None:
        max_len = self.resolved_max_verify_len()
        if self.gamma < 1:
            raise ValueError(f"DSpark gamma must be >= 1, got {self.gamma}.")
        if not (0 <= self.min_verify_len <= max_len <= self.gamma + 1):
            raise ValueError(
                "DSpark verify-len config must satisfy 0 <= min <= max <= gamma+1, "
                f"got min={self.min_verify_len}, max={max_len}, gamma={self.gamma}."
            )
        if self.survival_eps < 0:
            raise ValueError(f"survival_eps must be >= 0, got {self.survival_eps}.")


class VerifyBudgetDecision(msgspec.Struct):
    budget: int
    predicted_step_seconds: Optional[float] = None
    predicted_theta: Optional[float] = None
    # CPU prefix sums indexed by extra-token budget, only for complex DP.
    expected_tokens: Optional[torch.Tensor] = None


def compute_verify_token_budget(
    *,
    history_survival_probs: torch.Tensor,
    sps_table: Union[SpsCostTable, SpsAdditiveCostTable],
    cfg: DSparkScheduleConfig,
    keep_expected_tokens: bool = False,
) -> VerifyBudgetDecision:
    num_requests = history_survival_probs.shape[0]
    max_len = cfg.resolved_max_verify_len()

    candidates = history_survival_probs[:, :max_len].flatten()
    candidates = candidates[candidates >= cfg.survival_eps].to(torch.float64)
    candidates_sorted = torch.sort(candidates, descending=True).values
    prefix_sum = torch.cumsum(candidates_sorted, dim=0)

    tau_star = num_requests + torch.cat(
        [torch.zeros(1, dtype=torch.float64), prefix_sum]
    )
    if isinstance(sps_table, SpsAdditiveCostTable):
        step_time = _additive_step_time_tensor(
            table=sps_table,
            num_requests=int(num_requests),
            num_budgets=int(tau_star.numel()),
        )
        theta = tau_star / step_time
        idx = int(torch.argmax(theta))
        predicted_step_seconds = float(step_time[idx])
    else:
        batch_tokens = num_requests + torch.arange(tau_star.numel(), dtype=torch.int64)
        sps = _lookup_sps_tensor(sps_table=sps_table, batch_tokens=batch_tokens)
        theta = tau_star * sps
        idx = int(torch.argmax(theta))
        sps_at_idx = float(sps[idx])
        predicted_step_seconds = 1.0 / sps_at_idx if sps_at_idx > 0 else None
    return VerifyBudgetDecision(
        budget=idx,
        predicted_step_seconds=predicted_step_seconds,
        predicted_theta=float(theta[idx]),
        expected_tokens=tau_star if keep_expected_tokens else None,
    )


def _complex_step_seconds(
    table: Union[SpsCostTable, SpsAdditiveCostTable], bs: int, tier: int
) -> float:
    return sps_table_step_seconds(table, bs, tier)


def choose_complex_dp_tier(
    *,
    grid: list[int],
    rows: list[list[float]],
    max_bs: int,
) -> Optional[int]:
    """Score eligible tiers in gather rank order, keeping the smallest on ties."""
    best_tier = None
    best_score = -math.inf
    for i, tier in enumerate(grid):
        if tier < max_bs:
            continue
        offset = 3 + 2 * i
        expected = 0.0
        slowest = 0.0
        for row in rows:
            seconds = row[offset + 1]
            if not math.isfinite(seconds) or seconds <= 0:
                return None
            expected += row[offset]
            slowest = max(slowest, seconds)
        score = expected / slowest
        if score > best_score:
            best_score, best_tier = score, tier
    return best_tier


def complex_dp_tier_step_seconds(
    *, grid: list[int], rows: list[list[float]], tier: int
) -> float:
    """The slowest rank's step time at ``tier``, a tier choose_complex_dp_tier
    returned (so every rank's time there is finite and positive)."""
    offset = 3 + 2 * grid.index(tier)
    return max(row[offset + 1] for row in rows)


def _gather_tier_rows(
    *,
    gathered: torch.Tensor,
    local_tensor: torch.Tensor,
    group: torch.distributed.ProcessGroup,
    use_shm: bool,
) -> None:
    """``all_gather_single`` of the tier rows. The /dev/shm channel memcpys int64
    words in group-rank order, so float64 rows cross it as their exact bits. Every
    rank takes the same path: ``validate_dp_tier_config`` checks ``use_shm`` equal on
    every rank, and the communicator comes from a group-wide vote (None everywhere
    or nowhere)."""
    if use_shm:
        comm = get_or_create_shm_communicator(group)
        if comm is not None:
            comm.all_gather_int64(
                local_tensor.contiguous().view(torch.int64),
                gathered.view(torch.int64),
            )
            return
    all_gather_single(gathered, local_tensor, group=group)


def _lookup_sps_tensor(
    *, sps_table: SpsCostTable, batch_tokens: torch.Tensor
) -> torch.Tensor:
    probes = torch.tensor(sps_table.sample_batch_tokens, dtype=torch.int64)
    sps = torch.tensor(sps_table.sample_steps_per_sec, dtype=torch.float64)
    idx = torch.bucketize(batch_tokens, probes, right=True) - 1
    idx = idx.clamp_(0, probes.numel() - 1)
    return sps[idx]


def _additive_step_time_tensor(
    *, table: SpsAdditiveCostTable, num_requests: int, num_budgets: int
) -> torch.Tensor:
    floor = table.bias_seconds + _interp_clamped(
        table.bs_probes, table.alpha_seconds, float(num_requests)
    )
    m_probes = torch.tensor(table.m_probes, dtype=torch.float64)
    theta_vals = torch.tensor(table.theta_seconds, dtype=torch.float64)
    m = (num_requests + torch.arange(num_budgets, dtype=torch.float64)).clamp_(
        min=float(table.m_probes[0]), max=float(table.m_probes[-1])
    )
    hi = torch.bucketize(m, m_probes, right=True).clamp_(1, m_probes.numel() - 1)
    lo = hi - 1
    span = (m_probes[hi] - m_probes[lo]).clamp_(min=1e-9)
    frac = (m - m_probes[lo]) / span
    theta_at_m = theta_vals[lo] + frac * (theta_vals[hi] - theta_vals[lo])
    return floor + theta_at_m


class HostConfidenceBudgetPlanner:
    def __init__(
        self,
        *,
        sps_table: SpsCostTable,
        cfg: DSparkScheduleConfig,
        model_runner,
        relay_lag_steps: int = 1,
    ) -> None:
        cfg.validate()
        self.sps_table = sps_table
        self.cfg = cfg
        self._model_runner = model_runner
        self.forced_budget_frac: Optional[float] = None
        self.last_decision: Optional[VerifyBudgetDecision] = None
        self.lag_steps = max(
            int(envs.SGLANG_DSPARK_CONFIDENCE_RELAY_LAG_STEPS.get()), 1
        )
        self.carry_steps = max(self.lag_steps - int(relay_lag_steps), 0)
        self._carry_confidence: Optional[torch.Tensor] = None
        self._carry_generation: Optional[torch.Tensor] = None
        self._carry_pos = 0

    def compute_budget(
        self,
        *,
        confidence: torch.Tensor,
        generation: torch.Tensor,
        current_generation: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
        keep_expected_tokens: bool = False,
    ) -> int:
        lagged_confidence, lagged_generation = self._shift_to_lag(
            confidence=confidence,
            generation=generation,
            req_pool_indices_cpu=req_pool_indices_cpu,
        )
        survival = self._two_steps_prior_survival(
            lagged_confidence=lagged_confidence,
            lagged_generation=lagged_generation,
            current_generation=current_generation,
        )
        forced_frac = self.forced_budget_frac
        if forced_frac is not None:
            full_budget = int(survival[:, : self.cfg.resolved_max_verify_len()].numel())
            forced_budget = max(0, int(float(forced_frac) * full_budget))
            self.last_decision = VerifyBudgetDecision(budget=forced_budget)
            return forced_budget
        decision = compute_verify_token_budget(
            history_survival_probs=survival,
            sps_table=self.sps_table,
            cfg=self.cfg,
            keep_expected_tokens=keep_expected_tokens,
        )
        self.last_decision = decision
        return decision.budget

    def take_last_decision(self) -> Optional[VerifyBudgetDecision]:
        decision = self.last_decision
        self.last_decision = None
        return decision

    def note_non_decode_step(self) -> None:
        self.last_decision = None

    def _shift_to_lag(
        self,
        *,
        confidence: torch.Tensor,
        generation: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.carry_steps == 0:
            return confidence, generation
        self._ensure_carry(gamma=confidence.shape[-1])
        slot = self._carry_pos % self.carry_steps
        rows = req_pool_indices_cpu.to(torch.int64)
        lagged_confidence = self._carry_confidence[slot, rows].clone()
        lagged_generation = self._carry_generation[slot, rows].clone()
        self._carry_confidence[slot, rows] = confidence.to(torch.float32)
        self._carry_generation[slot, rows] = generation.to(torch.int64)
        self._carry_pos += 1
        return lagged_confidence, lagged_generation

    def _two_steps_prior_survival(
        self,
        *,
        lagged_confidence: torch.Tensor,
        lagged_generation: torch.Tensor,
        current_generation: torch.Tensor,
    ) -> torch.Tensor:
        k_survival = torch.cumprod(lagged_confidence.to(torch.float32), dim=1)
        current_gen = current_generation.to(torch.int64)
        fresh = (
            (current_gen >= 1) & (lagged_generation.to(torch.int64) == current_gen)
        ).view(-1, 1)
        return torch.where(fresh, k_survival, torch.ones_like(k_survival))

    def _ensure_carry(self, *, gamma: int) -> None:
        if self._carry_confidence is not None:
            return
        req_pool_size = int(self._model_runner.req_to_token_pool.req_to_token.shape[0])
        self._carry_confidence = torch.zeros(
            (self.carry_steps, req_pool_size, gamma), dtype=torch.float32
        )
        self._carry_generation = torch.zeros(
            (self.carry_steps, req_pool_size),
            dtype=torch.int64,
        )


_BUILTIN_H20_SPS_DEVICES = ("NVIDIA H20", "NVIDIA H20-3e")
_BUILTIN_H20_SPS_TABLE = (
    Path(__file__).resolve().parent / "configs" / "h20_dspark_sps_compact_2d.json"
)
_BUILTIN_H20_SPS_TABLE_1214 = (
    Path(__file__).resolve().parent / "configs" / "h20_dspark_sps_compact_2d_1214.json"
)


def _is_dsv41_1214_model() -> bool:
    if os.environ.get("SGLANG_DSV41_PROMPT_ENCODING", "").strip() == "1214":
        return True
    try:
        mp = getattr(get_model(), "model_path", None) or ""
        return "1214" in str(mp)
    except Exception:
        return False


def _is_h20_sps_device() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_name() in _BUILTIN_H20_SPS_DEVICES
    except Exception:
        return False


def resolve_sps_cost_table_path() -> tuple[Optional[str], str]:
    """Return ``(path, source_label)`` for the DSpark SPS cost table.

    An explicit ``--speculative-dspark-sps-table-path`` always wins. When unset
    under ``SGLANG_OPT_DSV41_SM90=1`` PD decode DP compact mode on H20/H20-3e,
    fall back to the built-in calibrated 2D H20 table shipped in ``configs/``.
    """
    sps_table_path = get_spec().speculative_dspark_sps_table_path
    if sps_table_path:
        return sps_table_path, sps_table_path
    from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on

    if (
        dsv41_sm90_on("decode")
        and read_ragged_verify_mode() is RaggedVerifyMode.COMPACT
        and get_disagg().disaggregation_mode == "decode"
        and is_dp_attention_enabled()
        and _is_h20_sps_device()
    ):
        table_path = (
            _BUILTIN_H20_SPS_TABLE_1214
            if _is_dsv41_1214_model() and _BUILTIN_H20_SPS_TABLE_1214.is_file()
            else _BUILTIN_H20_SPS_TABLE
        )
        if not table_path.is_file():
            raise FileNotFoundError(
                "Built-in H20 DSpark 2D SPS table is missing from the sglang "
                f"installation: {table_path}. Pass "
                "--speculative-dspark-sps-table-path explicitly or rebuild the wheel."
            )
        return str(table_path), f"builtin:{table_path.name}"
    return None, "uninitialized"


def build_sps_cost_table(
    *,
    verify_num_draft_tokens: int,
) -> Union[SpsCostTable, SpsAdditiveCostTable]:
    sps_table_path, _ = resolve_sps_cost_table_path()
    if sps_table_path:
        return load_sps_table_from_path(sps_table_path)
    max_batch_tokens = max(
        1,
        int(get_schedule().max_running_requests or 1) * verify_num_draft_tokens,
    )
    return build_uninitialized_sps_table(max_batch_tokens=max_batch_tokens)
