from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Callable, List, Optional

import torch.cuda
import torch.distributed as dist
from torch import nn

from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
from sglang.srt.elastic_ep.errors import ElasticLayoutFatal
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    ModelConfigForExpertLocation,
    format_expert_location_layout,
    format_expert_location_layout_diff,
    get_global_expert_location_metadata,
)
from sglang.srt.eplb.expert_location_updater import ExpertLocationUpdater
from sglang.srt.eplb.locality_matcher import (
    match_expert_placement_min_movement,
    select_layers_for_rebalance,
    update_ewma_logical_count,
)
from sglang.srt.runtime_context import get_exec, get_model, get_parallel

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)


class ExpertLayoutDivergence(ElasticLayoutFatal):
    """A reshuffle stopped after a chunk installed, so cohort layouts may disagree."""


class EPLBManager:
    def __init__(
        self,
        *,
        model_config: ModelConfig,
        get_model: Callable[[], nn.Module],
        get_expert_location_updater: Callable[[], ExpertLocationUpdater],
        get_expert_backup_client: Callable[[], Any],
        get_weight_updater: Callable[[], Any],
    ):
        super().__init__()
        # These collaborators are set on ModelRunner AFTER EPLBManager is
        # constructed (model load, expert_backup_client, weight_updater), so
        # they are read through getters at rebalance time, not captured here.
        self._model_config = model_config
        self._get_model = get_model
        self._get_expert_location_updater = get_expert_location_updater
        self._get_expert_backup_client = get_expert_backup_client
        self._get_weight_updater = get_weight_updater
        self._rebalance_layers_per_chunk = (
            get_exec().moe.eplb_rebalance_layers_per_chunk
        )
        self._rebalance_num_iterations = get_exec().moe.eplb_rebalance_num_iterations
        self._rebalance_disabled_reason = None
        self._rebalance_disabled_logged = False
        self._ewma_logical_count: Optional[torch.Tensor] = None

        # Otherwise, the circular buffer will contain stale data. If the case is needed, it can be implemented.
        assert (
            get_exec().moe.eplb_rebalance_num_iterations
            >= get_exec().moe.expert_distribution_recorder_buffer_size
        ), (
            "eplb_rebalance_num_iterations must be greater than expert_distribution_recorder_buffer_size"
        )

        if not get_global_expert_distribution_recorder().recording:
            get_global_expert_distribution_recorder().start_record()

        logger.info(
            f"[EPLBManager] system started, will rebalance per {self._rebalance_num_iterations} iterations."
        )

        self._main_generator = self._entrypoint()

    def on_forward_pass_end(self):
        next(self._main_generator)

    def reset_generator(self):
        self._main_generator = self._entrypoint()

    def disable_rebalance(self, reason: str):
        self._rebalance_disabled_reason = reason
        self._rebalance_disabled_logged = False
        self.reset_generator()

    def enable_rebalance(self):
        self._rebalance_disabled_reason = None
        self._rebalance_disabled_logged = False
        self._ewma_logical_count: Optional[torch.Tensor] = None
        self.reset_generator()

    # can be more complex if needed
    def _entrypoint(self):
        while True:
            for _ in range(self._rebalance_num_iterations):
                yield

            yield from self.rebalance()

    def rebalance(self):
        if self._rebalance_disabled_reason is not None:
            if not self._rebalance_disabled_logged:
                logger.debug(
                    "[EPLBManager] rebalance disabled: %s",
                    self._rebalance_disabled_reason,
                )
                self._rebalance_disabled_logged = True
            return

        elastic_state = ElasticEPStateManager.instance()
        # dump_record's WORLD collectives would miss ranks arriving or leaving.
        if ElasticEPStateManager.is_scale_pending():
            return
        is_post_scale_rebalance = elastic_state is not None and elastic_state.has_scaled
        # A failed later scale leaves the previously committed world serving.
        if is_post_scale_rebalance and (
            elastic_state.pending_ep_size is not None
            or elastic_state.scale_phase
            not in ("serving_expanded", "serving_shrunk", "failed")
        ):
            return

        logger.info("[EPLBManager] rebalance start")

        enable_timing = self._rebalance_layers_per_chunk is None

        if enable_timing:
            torch.get_device_module().synchronize()
            time_start = time.time()

        dump_record_output = get_global_expert_distribution_recorder().dump_record(
            output_mode="object"
        )
        logical_count = dump_record_output["logical_count"]
        average_utilization_rate_over_window = dump_record_output[
            "average_utilization_rate_over_window"
        ]

        # Check whether rebalancing is needed
        if not self._check_rebalance_needed(average_utilization_rate_over_window):
            return

        ewma_decay = envs.SGLANG_EPLB_EWMA_DECAY.get()
        self._ewma_logical_count, effective_logical_count = update_ewma_logical_count(
            self._ewma_logical_count,
            logical_count,
            ewma_decay,
        )

        enable_locality_matching = envs.SGLANG_EPLB_LOCALITY_MATCHING.get()
        old_metadata = get_global_expert_location_metadata()

        expert_location_metadata = self._compute_expert_location_metadata(
            effective_logical_count,
            broadcast_over_world=is_post_scale_rebalance,
            previous_physical_to_logical_map=(
                old_metadata.physical_to_logical_map
                if old_metadata is not None
                else None
            ),
            enable_locality_matching=enable_locality_matching,
        )

        from sglang.srt.elastic_ep.elastic_ep import (
            cohort_vote_via_store,
            live_cohort_size,
        )
        from sglang.srt.model_executor.model_runner_components.moe_ep_setup import (
            init_lplb_solvers,
        )

        all_candidate_layer_ids = sorted(
            list(self._get_model().routed_experts_weights_of_layer.keys())
        )
        selected_layer_ids = self._select_rebalance_layer_ids(
            old_metadata=old_metadata,
            new_metadata=expert_location_metadata,
            logical_count=effective_logical_count,
            candidate_layer_ids=all_candidate_layer_ids,
            enable_locality_matching=enable_locality_matching,
            is_post_scale_rebalance=is_post_scale_rebalance,
        )
        if not selected_layer_ids:
            logger.info(
                "[EPLBManager] Skipped ep rebalancing: 0/%d layers selected by "
                "locality/hysteresis gate",
                len(all_candidate_layer_ids),
            )
            return

        update_layer_ids_chunks = self._compute_update_layer_ids_chunks(
            layer_ids=selected_layer_ids
        )
        all_update_layer_ids = [
            layer_id for chunk in update_layer_ids_chunks for layer_id in chunk
        ]
        self._log_rebalance_layout_before_update(
            expert_location_metadata,
            update_layer_ids=all_update_layer_ids,
        )
        # Deferred: raising mid-loop would skip the chunk barrier and strand the peers.
        failure = None
        for chunk_layer_ids in update_layer_ids_chunks:
            if len(update_layer_ids_chunks) > 1:
                yield
            if failure is None:
                try:
                    self._update_chunk(
                        expert_location_metadata,
                        chunk_layer_ids,
                        init_lplb_solvers,
                        flat=is_post_scale_rebalance,
                    )
                except Exception as exc:
                    logger.warning(
                        "[EPLBManager] rebalance update failed", exc_info=True
                    )
                    failure = exc
            if is_post_scale_rebalance:
                # P2P waits only synchronize participating peers. Ranks without
                # moves must also install this chunk before NIXL resumes. A store
                # rendezvous over live ranks: WORLD still counts exited retirees.
                cohort_vote_via_store(
                    True, live_cohort_size(), tag="eplb_rebalance_chunk"
                )

        if failure is not None:
            raise failure

        self._log_rebalance_layout_after_update(update_layer_ids=all_update_layer_ids)

        msg = f"[EPLBManager] rebalance end"
        if enable_timing:
            torch.get_device_module().synchronize()
            time_end = time.time()
            msg += f" time={time_end - time_start:.3f}s"
        logger.info(msg)

    def snapshot_logical_count(self):
        """Dump logical counts while the pre-scale map is installed: the recorder
        converts through the metadata a shrink rewrites in place."""
        try:
            return get_global_expert_distribution_recorder().dump_record(
                output_mode="object"
            )["logical_count"]
        except Exception:
            # Load-awareness is an optimization; the reshuffle re-dumps if this is None.
            logger.warning(
                "[EPLBManager] pre-scale count snapshot failed", exc_info=True
            )
            return None

    def reshuffle_for_scale(self, cohort_size: int, logical_count=None) -> bool:
        """Rebalance onto the post-scale cohort; ``logical_count`` should be the
        pre-truncation snapshot. Pre-checks abort by cohort vote: a per-rank bail
        strands peers in the P2P wait."""
        metadata = get_global_expert_location_metadata()
        if metadata is None:
            return False
        # num_local_physical_experts asserts unless ep_size divides the width, and an
        # offset joiner pins ep_size, so a shrink can leave one rank indivisible: vote.
        healthy = metadata.num_physical_experts % metadata.ep_size == 0
        if not healthy:
            logger.warning(
                "[EPLBManager] skip scale reshuffle: %d physical, ep_size=%d",
                metadata.num_physical_experts,
                metadata.ep_size,
            )
        if not self._cohort_accepts(healthy, cohort_size, "dims"):
            return False

        from sglang.srt.model_executor.model_runner_components.moe_ep_setup import (
            init_lplb_solvers,
        )

        if logical_count is None:
            logical_count = get_global_expert_distribution_recorder().dump_record(
                output_mode="object"
            )["logical_count"]

        # One owner proposes so process-local topology cannot skew the layout.
        is_owner = dist.get_rank() == 0
        current_p2l = metadata.physical_to_logical_map
        proposed = None
        if is_owner:
            try:
                proposed = self._scaled_p2l(metadata, logical_count)
            except Exception:
                logger.warning(
                    "[EPLBManager] scale reshuffle layout failed", exc_info=True
                )
        # Only the owner holds a verdict; peers abstain as yes so unanimity is its own.
        if not self._cohort_accepts(
            proposed is not None or not is_owner, cohort_size, "layout"
        ):
            return False

        p2l = proposed if is_owner else torch.empty_like(current_p2l)
        # A scale cohort is dense (top slots retire or fill), so ids are range(size).
        self._share_p2l(p2l, is_owner=is_owner, cohort_ranks=range(cohort_size))
        new_metadata = None
        try:
            new_metadata = ExpertLocationMetadata.init_by_mapping(
                self._model_config, p2l, moe_ep_rank=self._elastic_global_rank()
            )
        except Exception:
            logger.warning(
                "[EPLBManager] scale reshuffle metadata failed", exc_info=True
            )
        if not self._cohort_accepts(new_metadata is not None, cohort_size, "metadata"):
            return False

        for chunk_layer_ids in self._compute_update_layer_ids_chunks():
            failed = False
            try:
                self._update_chunk(
                    new_metadata, chunk_layer_ids, init_lplb_solvers, flat=True
                )
            except Exception:
                logger.warning(
                    "[EPLBManager] scale reshuffle update failed", exc_info=True
                )
                failed = True
            # Per chunk, before the next chunk's p2p ops go out to a rank that gave up;
            # also the rendezvous where ranks with no moves install the chunk.
            if not self._cohort_accepts(not failed, cohort_size, "chunk"):
                # Not a clean abort, even on chunk 0: passing ranks installed it.
                raise ExpertLayoutDivergence(
                    "scale reshuffle stopped on a failed chunk vote; layout may diverge"
                )
        return True

    def _update_chunk(self, metadata, layer_ids, init_lplb_solvers, *, flat: bool):
        update_expert_location_with_recovery(
            expert_location_updater=self._get_expert_location_updater(),
            model=self._get_model(),
            new_expert_location_metadata=metadata,
            update_layer_ids=layer_ids,
            tp_rank=self._elastic_global_rank() if flat else get_parallel().tp_rank,
            # Post-scale: rank // gpus_per_node mistracks a masked partial-node shrink.
            use_flat_topology=flat,
            expert_backup_client=self._get_expert_backup_client(),
            update_weights_from_disk_callable=self._get_weight_updater().update_weights_from_disk,
            ep_dispatch_algorithm=get_exec().moe.ep_dispatch_algorithm,
            init_lplb_solvers_callable=lambda: init_lplb_solvers(
                model_config=self._model_config
            ),
        )

    @staticmethod
    def _share_p2l(p2l: torch.Tensor, *, is_owner: bool, cohort_ranks=None) -> None:
        """Hand rank 0's layout to the live ranks; WORLD counts exited retirees."""
        from sglang.srt.elastic_ep.elastic_ep import (
            live_cohort_ranks,
            share_expert_map_via_store,
        )

        if not share_expert_map_via_store(
            p2l,
            is_src=is_owner,
            cohort_ranks=live_cohort_ranks() if cohort_ranks is None else cohort_ranks,
            group_rank=dist.get_rank(),
        ):
            dist.broadcast(p2l, src=0)

    @staticmethod
    def _cohort_accepts(ok: bool, cohort_size: int, tag: str) -> bool:
        """Make a local verdict cohort-wide so aborts stay collective."""
        from sglang.srt.elastic_ep.elastic_ep import cohort_vote_via_store

        try:
            if cohort_vote_via_store(ok, cohort_size, tag=f"reshuffle_{tag}"):
                return True
        except RuntimeError as exc:
            # A timed-out round raises on every rank, so this is still cohort-wide.
            logger.warning("[EPLBManager] scale reshuffle vote failed: %s", exc)
        logger.warning("[EPLBManager] scale reshuffle aborted cohort-wide (%s)", tag)
        return False

    def _scaled_p2l(self, metadata, logical_count) -> torch.Tensor:
        """Propose a layout sized from the installed metadata, not init_by_eplb, which
        can size to the pre-shrink launch cohort."""
        from sglang.srt.eplb import eplb_algorithms

        current_p2l = metadata.physical_to_logical_map
        num_groups = ModelConfigForExpertLocation.from_model_config(
            self._model_config
        ).num_groups
        algorithm = eplb_algorithms.compute_algorithm(
            raw_algorithm=get_exec().moe.eplb_algorithm,
            num_groups=num_groups,
            num_nodes=1,
        )
        p2l = eplb_algorithms.rebalance_experts(
            tokens_per_expert=logical_count.to(current_p2l.device),
            num_physical_experts=metadata.num_physical_experts,
            num_local_physical_experts=metadata.num_local_physical_experts,
            num_groups=num_groups,
            # An arbitrary survivor set need not divide by node.
            num_nodes=1,
            algorithm=algorithm,
        )[0].to(current_p2l.device)
        if p2l.shape != current_p2l.shape:
            raise ValueError(f"layout {tuple(p2l.shape)} != {tuple(current_p2l.shape)}")
        if envs.SGLANG_EPLB_LOCALITY_MATCHING.get():
            p2l = match_expert_placement_min_movement(
                current_p2l,
                p2l,
                num_gpus=metadata.ep_size,
                num_nodes=1,
                active_ranks=self._active_ranks_for_algorithm(
                    algorithm, num_gpus=metadata.ep_size
                ),
            )
        return p2l.contiguous()

    @staticmethod
    def _read_active_ranks_from_state(
        *, num_gpus: Optional[int] = None
    ) -> Optional[List[bool]]:
        state = ElasticEPStateManager.instance()
        ranks_tensor = None
        if state is not None:
            # Prefer CPU mirror to avoid an unnecessary GPU->CPU sync.
            ranks_tensor = getattr(state, "active_ranks_cpu", None)
            if ranks_tensor is None:
                ranks_tensor = state.active_ranks
        if ranks_tensor is None:
            ranks_tensor = ElasticEPStateManager.healthy_rank_state()
        if ranks_tensor is None:
            return None
        if num_gpus is not None:
            if len(ranks_tensor) < num_gpus:
                logger.warning(
                    "[EPLBManager] ignoring short active_ranks state (len=%d < num_gpus=%d)",
                    len(ranks_tensor),
                    num_gpus,
                )
                return None
            ranks_tensor = ranks_tensor[:num_gpus]
        return [
            bool(x)
            for x in (
                ranks_tensor.tolist()
                if hasattr(ranks_tensor, "tolist")
                else ranks_tensor
            )
        ]

    @staticmethod
    def _active_ranks_for_algorithm(
        algorithm, *, num_gpus: Optional[int] = None
    ) -> Optional[List[bool]]:
        from sglang.srt.eplb import eplb_algorithms

        if algorithm not in (
            eplb_algorithms.EplbAlgorithm.elasticity_aware,
            eplb_algorithms.EplbAlgorithm.elasticity_aware_hierarchical,
        ):
            return None
        return EPLBManager._read_active_ranks_from_state(num_gpus=num_gpus)

    def _compute_expert_location_metadata(
        self,
        logical_count,
        *,
        broadcast_over_world: bool,
        previous_physical_to_logical_map: Optional[torch.Tensor] = None,
        enable_locality_matching: bool = False,
    ) -> ExpertLocationMetadata:
        if not broadcast_over_world:
            return ExpertLocationMetadata.init_by_eplb(
                self._model_config,
                logical_count,
                previous_physical_to_logical_map=previous_physical_to_logical_map,
                enable_locality_matching=enable_locality_matching,
            )

        current_metadata = get_global_expert_location_metadata()
        assert current_metadata is not None
        # One owner prevents process-local launch topology from influencing
        # the mapping chosen for the expanded world.
        if dist.get_rank() == 0:
            try:
                physical_to_logical_map = self._scaled_p2l(
                    current_metadata, logical_count
                )
            except Exception:
                # Peers already await the broadcast; no-op with the installed map.
                logger.warning(
                    "[EPLBManager] post-scale layout failed; skipping", exc_info=True
                )
                physical_to_logical_map = (
                    current_metadata.physical_to_logical_map.contiguous()
                )
        else:
            physical_to_logical_map = torch.empty_like(
                current_metadata.physical_to_logical_map
            )

        self._share_p2l(physical_to_logical_map, is_owner=dist.get_rank() == 0)
        return ExpertLocationMetadata.init_by_mapping(
            self._model_config,
            physical_to_logical_map,
            moe_ep_rank=self._elastic_global_rank(),
        )

    def _elastic_global_rank(self) -> int:
        return get_parallel().tp_rank + get_parallel().ep_join_rank_offset

    def _check_rebalance_needed(self, average_utilization_rate_over_window):
        if average_utilization_rate_over_window is None:
            return True

        if (
            average_utilization_rate_over_window
            > get_exec().moe.eplb_min_rebalancing_utilization_threshold
        ):
            logger.info(
                f"[EPLBManager] Skipped ep rebalancing: current GPU utilization {average_utilization_rate_over_window:.2f} > minimum rebalance threshold {get_exec().moe.eplb_min_rebalancing_utilization_threshold:.2f}"
            )
            return False

        return True

    @classmethod
    def _select_rebalance_layer_ids(
        cls,
        *,
        old_metadata: Optional[ExpertLocationMetadata],
        new_metadata: ExpertLocationMetadata,
        logical_count: torch.Tensor,
        candidate_layer_ids: List[int],
        enable_locality_matching: bool,
        is_post_scale_rebalance: bool = False,
    ) -> List[int]:
        if is_post_scale_rebalance:
            return candidate_layer_ids
        min_gain = envs.SGLANG_EPLB_LAYER_MIN_GAIN.get()
        target_balancedness = envs.SGLANG_EPLB_LAYER_TARGET_BALANCEDNESS.get()
        if (
            old_metadata is None
            or old_metadata.physical_to_logical_map.shape
            != new_metadata.physical_to_logical_map.shape
            or (
                not enable_locality_matching
                and min_gain <= 0.0
                and target_balancedness >= 1.0
            )
        ):
            return candidate_layer_ids

        from sglang.srt.eplb import eplb_algorithms

        raw_algo = get_exec().moe.eplb_algorithm
        if raw_algo in ("elasticity_aware", "elasticity_aware_hierarchical"):
            active_ranks = cls._active_ranks_for_algorithm(
                eplb_algorithms.EplbAlgorithm[raw_algo],
                num_gpus=new_metadata.ep_size,
            )
        elif ElasticEPStateManager.instance() is not None:
            # Even when eplb_algorithm == "auto", consult live Elastic EP health
            # so fault-recovery layers are never skipped by balancedness hysteresis.
            active_ranks = cls._read_active_ranks_from_state(
                num_gpus=new_metadata.ep_size
            )
        else:
            active_ranks = None
        selection = select_layers_for_rebalance(
            old_metadata.physical_to_logical_map,
            new_metadata.physical_to_logical_map,
            logical_count,
            candidate_layer_ids=candidate_layer_ids,
            num_gpus=new_metadata.ep_size,
            min_gain=min_gain,
            target_balancedness=target_balancedness,
            active_ranks=active_ranks,
        )
        if selection.invalid_new_layer_ids:
            logger.warning(
                "[EPLBManager] Rejected %d/%d candidate layers whose proposed "
                "layout regressed active expert coverage or slot validity: %s",
                len(selection.invalid_new_layer_ids),
                len(candidate_layer_ids),
                list(selection.invalid_new_layer_ids),
            )
        if selection.recovery_layer_ids:
            logger.info(
                "[EPLBManager] Bypassed hysteresis for %d/%d fault-recovery layers: %s",
                len(selection.recovery_layer_ids),
                len(candidate_layer_ids),
                list(selection.recovery_layer_ids),
            )
        if selection.skipped_layer_ids:
            logger.info(
                "[EPLBManager] Per-layer hysteresis selected %d/%d layers "
                "(min_gain=%.4f, target_balancedness=%.4f)",
                len(selection.selected_layer_ids),
                len(candidate_layer_ids),
                min_gain,
                target_balancedness,
            )
        selected_ids = list(selection.selected_layer_ids)
        return cls._sync_selected_layer_ids(
            selected_ids,
            candidate_layer_ids,
            device=new_metadata.physical_to_logical_map.device,
        )

    @staticmethod
    def _sync_selected_layer_ids(
        selected_layer_ids: List[int],
        candidate_layer_ids: List[int],
        *,
        device: torch.device,
    ) -> List[int]:
        """Synchronize the selected layer mask across live EP/TP peers.

        Uses the Elastic EP TCPStore over ``live_cohort_ranks()`` when Elastic EP
        is active (because WORLD still includes exited retirees after a shrink),
        and otherwise broadcasts over ``get_parallel().tp_group`` so PP stages
        with different local layer counts never collide on global WORLD.
        """
        if (
            not candidate_layer_ids
            or not dist.is_available()
            or not dist.is_initialized()
            or dist.get_world_size() <= 1
        ):
            return selected_layer_ids
        selected_set = set(selected_layer_ids)
        mask = torch.tensor(
            [1 if lid in selected_set else 0 for lid in candidate_layer_ids],
            dtype=torch.int8,
            device=device,
        )

        # Elastic EP path: WORLD still counts exited retirees after shrink, so
        # coordinate exclusively across live_cohort_ranks() via TCPStore using
        # a dedicated inbox prefix (distinct from _EXPERT_MAP_INBOX_KEY so a
        # fast rank 0 cannot overwrite an unread expert-map inbox).
        if ElasticEPStateManager.instance() is not None:
            from sglang.srt.elastic_ep.elastic_ep import (
                _store_or_none,
                cohort_vote_via_store,
                live_cohort_ranks,
            )

            cohort_ranks = list(live_cohort_ranks())
            if len(cohort_ranks) <= 1:
                return selected_layer_ids
            store = _store_or_none("[EPLBManager][layer mask]")
            if store is not None:
                group_rank = dist.get_rank()
                src_rank = min(cohort_ranks)
                mask_cpu = mask.cpu()
                key_fmt = "sglang_eplb_layer_mask_{}"
                if group_rank == src_rank:
                    blob = mask_cpu.numpy().tobytes()
                    for peer in cohort_ranks:
                        if peer != group_rank:
                            store.set(key_fmt.format(peer), blob)
                else:
                    key = key_fmt.format(group_rank)
                    staged = torch.frombuffer(
                        bytearray(store.get(key)), dtype=mask_cpu.dtype
                    )
                    store.delete_key(key)
                    mask_cpu.copy_(staged.view(mask_cpu.shape))
                # Rendezvous so rank 0 cannot overwrite peer inboxes before they read.
                try:
                    cohort_vote_via_store(
                        True, len(cohort_ranks), tag="eplb_layer_mask_sync"
                    )
                except RuntimeError as exc:
                    logger.warning(
                        "[EPLBManager] layer-mask sync rendezvous warning: %s", exc
                    )
                return [
                    lid
                    for lid, keep in zip(candidate_layer_ids, mask_cpu.tolist())
                    if keep
                ]

        # Standard path: broadcast within this PP stage's TP/EP group so PP>1
        # stages with different candidate_layer_ids lengths never mismatch.
        tp_group = None
        try:
            tp_group = get_parallel().tp_group
        except Exception:
            tp_group = None

        if tp_group is not None:
            if getattr(tp_group, "world_size", 1) <= 1:
                return selected_layer_ids
            src_rank = tp_group.ranks[0] if getattr(tp_group, "ranks", None) else 0
            cpu_group = getattr(tp_group, "cpu_group", None)
            dev_group = getattr(tp_group, "device_group", None)
            if mask.device.type == "cpu" and cpu_group is not None:
                dist.broadcast(mask, src=src_rank, group=cpu_group)
            elif dev_group is not None:
                bcast_tensor = mask
                if mask.device.type == "cpu" and torch.cuda.is_available():
                    bcast_tensor = mask.to(device=torch.cuda.current_device())
                dist.broadcast(bcast_tensor, src=src_rank, group=dev_group)
                mask = bcast_tensor
            else:
                dist.broadcast(mask, src=src_rank)
        else:
            bcast_tensor = mask
            try:
                backend = dist.get_backend()
            except Exception:
                backend = None
            if (
                backend == "nccl"
                and mask.device.type == "cpu"
                and torch.cuda.is_available()
            ):
                bcast_tensor = mask.to(device=torch.cuda.current_device())
            dist.broadcast(bcast_tensor, src=0)
            mask = bcast_tensor

        return [lid for lid, keep in zip(candidate_layer_ids, mask.tolist()) if keep]

    def _compute_update_layer_ids_chunks(
        self, layer_ids: Optional[List[int]] = None
    ) -> List[List[int]]:
        all_layer_ids = (
            sorted(list(self._get_model().routed_experts_weights_of_layer.keys()))
            if layer_ids is None
            else list(layer_ids)
        )
        chunk_size = self._rebalance_layers_per_chunk or 1000000
        return list(_chunk_list(all_layer_ids, chunk_size=chunk_size))

    def _should_log_expert_location_metadata(self) -> bool:
        return (
            get_parallel().tp_rank == 0
            and envs.SGLANG_LOG_EXPERT_LOCATION_METADATA.get()
        )

    def _log_rebalance_layout_before_update(
        self,
        new_expert_location_metadata: ExpertLocationMetadata,
        update_layer_ids: List[int],
    ):
        if not self._should_log_expert_location_metadata():
            return

        old_expert_location_metadata = get_global_expert_location_metadata()
        logger.info(
            "[EPLBManager] rebalance layout before:\n%s",
            format_expert_location_layout(
                old_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )
        logger.info(
            "[EPLBManager] rebalance layout target:\n%s",
            format_expert_location_layout(
                new_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )
        logger.info(
            "[EPLBManager] rebalance layout diff:\n%s",
            format_expert_location_layout_diff(
                old_expert_location_metadata,
                new_expert_location_metadata,
                layer_ids=update_layer_ids,
            ),
        )

    def _log_rebalance_layout_after_update(self, update_layer_ids: List[int]):
        if not self._should_log_expert_location_metadata():
            return

        logger.info(
            "[EPLBManager] rebalance layout after:\n%s",
            format_expert_location_layout(
                get_global_expert_location_metadata(),
                layer_ids=update_layer_ids,
            ),
        )


def reload_missing_expert_weights(
    missing_logical_experts,
    *,
    model: nn.Module,
    expert_backup_client,
    update_weights_from_disk_callable,
) -> None:
    """Reload logicals whose slot does not hold them from backup or disk: the p2p
    transfer trusts the installed map and cannot source them from the cohort."""
    if len(missing_logical_experts) == 0:
        return
    if callable(getattr(model, "generate_weight_name_filter", None)):
        weight_name_filter = model.generate_weight_name_filter(missing_logical_experts)
    else:
        logger.info(
            "[Elastic EP] Model does not implement generate_weight_name_filter. "
            "Performing full weight reload."
        )
        weight_name_filter = None

    if expert_backup_client is not None and expert_backup_client.use_backup:
        expert_backup_client.update_weights(weight_name_filter)
    else:
        success, message = update_weights_from_disk_callable(
            get_model().model_path,
            get_model().load_format,
            weight_name_filter=weight_name_filter,
        )
        if not success:
            # Ignored, the slot would serve its old expert under the new map's label.
            raise RuntimeError(
                f"[Elastic EP] failed to reload {len(missing_logical_experts)} "
                f"missing expert(s) from disk: {message}"
            )


def update_expert_location_with_recovery(
    *,
    expert_location_updater: ExpertLocationUpdater,
    model: nn.Module,
    new_expert_location_metadata: ExpertLocationMetadata,
    update_layer_ids: List[int],
    tp_rank: int,
    use_flat_topology: bool = False,
    expert_backup_client,
    update_weights_from_disk_callable,
    ep_dispatch_algorithm: str,
    init_lplb_solvers_callable,
):
    p2p_missing_logical_experts = expert_location_updater.update(
        model.routed_experts_weights_of_layer,
        new_expert_location_metadata,
        update_layer_ids=update_layer_ids,
        nnodes=get_parallel().nnodes,
        rank=tp_rank,
        use_flat_topology=use_flat_topology,
    )

    reload_missing_expert_weights(
        p2p_missing_logical_experts,
        model=model,
        expert_backup_client=expert_backup_client,
        update_weights_from_disk_callable=update_weights_from_disk_callable,
    )

    # Re-init LPLB solvers after expert location update
    if ep_dispatch_algorithm == "lp":
        init_lplb_solvers_callable()


def _chunk_list(items: List, chunk_size):
    for start_index in range(0, len(items), chunk_size):
        yield items[start_index : start_index + chunk_size]
