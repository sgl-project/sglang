from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple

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
from sglang.srt.runtime_context import get_exec, get_model, get_parallel

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)

# In step, ranks reach a deferred vote within one forward of each other. A rank
# waiting longer is one a peer ran a forward without, which only the abort frees.
_DEFERRED_VOTE_TIMEOUT_S = 5.0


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
        self._deferred_scale_reshuffle_armed = False
        self._shrink_prestage_armed = False
        self._shrink_prestage_latched = False
        self._shrink_prestage_finished_at = float("-inf")
        self._shrink_prestage_progress_at = float("-inf")

    def on_forward_pass_end(self):
        self._maybe_arm_shrink_prestage()
        next(self._main_generator)

    def reset_generator(self):
        self._deferred_scale_reshuffle_armed = False
        self._shrink_prestage_armed = False
        self._shrink_prestage_latched = False
        self._main_generator = self._entrypoint()

    def disable_rebalance(self, reason: str):
        self._rebalance_disabled_reason = reason
        self._rebalance_disabled_logged = False
        # A scale request reaches each rank on its own schedule; dropping an armed
        # reshuffle here would leave peers waiting in its next vote. It stops itself
        # cohort-wide there instead, once this rank sees the pending scale.
        if not (self._deferred_scale_reshuffle_armed or self._shrink_prestage_armed):
            self.reset_generator()

    def shrink_prestage_settled(self, draining_since: float) -> bool:
        """Whether DRAIN, entered at ``draining_since`` (monotonic), may stop holding for
        the prestage: it finished since, never started, stalled, or used up its
        budget."""
        if not envs.SGLANG_ELASTIC_SHRINK_PRESTAGE.get():
            return True
        if self._shrink_prestage_finished_at >= draining_since:
            return True
        now = time.monotonic()
        waited = now - draining_since
        if waited > envs.SGLANG_ELASTIC_SHRINK_PRESTAGE_MAX_S.get():
            return True
        if self._shrink_prestage_progress_at < draining_since:
            return waited > envs.SGLANG_ELASTIC_SHRINK_PRESTAGE_ARM_S.get()
        last = self._shrink_prestage_progress_at
        return now - last > envs.SGLANG_ELASTIC_SHRINK_PRESTAGE_STALL_S.get()

    def _maybe_arm_shrink_prestage(self) -> None:
        from sglang.srt.elastic_ep.elastic_ep import shrink_drain_aligned

        if not shrink_drain_aligned():
            self._shrink_prestage_latched = False
            return
        if self._shrink_prestage_latched:
            return
        # One gather verdict per iteration, read by every rank at this forward's end.
        self._shrink_prestage_latched = True
        if not envs.SGLANG_ELASTIC_SHRINK_PRESTAGE.get():
            return
        self._shrink_prestage_progress_at = time.monotonic()
        # At a yield on every rank alike, so dropping it leaves complete layers.
        self._main_generator.close()
        self._main_generator = self._shrink_prestage_entrypoint()
        self._shrink_prestage_armed = True

    def _shrink_prestage_entrypoint(self):
        try:
            yield from self._shrink_prestage()
        except ExpertLayoutDivergence:
            raise
        except Exception as exc:
            logger.warning("[EPLBManager] shrink prestage failed: %s", exc)
        finally:
            self._shrink_prestage_armed = False
            self._shrink_prestage_finished_at = time.monotonic()
        yield from self._entrypoint()

    def _shrink_prestage(self):
        """Install, at the pre-shrink width, the survivor slots the shrink's repair would
        produce, sourcing each orphan from a retiree that still holds it."""
        from sglang.srt.elastic_ep.elastic_ep import live_cohort_size
        from sglang.srt.elastic_ep.expert_map_repair import prestaged_shrink_p2l

        metadata = get_global_expert_location_metadata()
        target_size = ElasticEPStateManager.get_pending_ep_size()
        if metadata is None or target_size is None:
            return
        # The truncation shrink_expert_metadata will apply, which divides by the live
        # width rather than metadata.ep_size.
        survivor_slots = (
            metadata.num_physical_experts
            // ElasticEPStateManager.get_effective_ep_size()
            * target_size
        )
        if survivor_slots >= metadata.num_physical_experts:
            return
        time_start = time.perf_counter()
        # Every rank holds the same map, so all of them skip, or none does.
        p2l, layer_ids = prestaged_shrink_p2l(
            metadata.physical_to_logical_map,
            survivor_slots=survivor_slots,
            num_logical=metadata.num_logical_experts,
        )
        routed = set(self._update_layer_ids())
        layer_ids = [layer_id for layer_id in layer_ids if layer_id in routed]
        if not layer_ids:
            return
        new_metadata = None
        try:
            new_metadata = ExpertLocationMetadata.init_by_mapping(
                self._model_config, p2l, moe_ep_rank=self._elastic_global_rank()
            )
        except Exception:
            logger.warning(
                "[EPLBManager] shrink prestage metadata failed", exc_info=True
            )
        cohort_size = live_cohort_size()
        accepted, round_key = self._cohort_prepare(
            new_metadata is not None,
            cohort_size,
            _DEFERRED_VOTE_TIMEOUT_S,
            tag="shrink_prestage",
            label="shrink prestage",
        )
        if not accepted:
            return
        # The forward this follows may still be inside its a2a on the device.
        torch.get_device_module().synchronize()
        moved = int((p2l != metadata.physical_to_logical_map).sum().item())
        chunk_size = max(1, envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.get())
        chunks = list(_chunk_list(layer_ids, chunk_size))

        def keep_going() -> bool:
            self._shrink_prestage_progress_at = time.monotonic()
            return ElasticEPStateManager.get_pending_ep_size() == target_size

        installed = yield from self._install_in_chunks(
            new_metadata,
            chunks,
            cohort_size,
            round_key,
            keep_going=keep_going,
            vote_timeout_s=_DEFERRED_VOTE_TIMEOUT_S,
            label="shrink prestage",
            sparse_gap_s=envs.SGLANG_ELASTIC_SHRINK_PRESTAGE_SPARSE_GAP_S.get(),
        )
        if installed and get_parallel().tp_rank == 0:
            logger.info(
                "[EPLBManager] shrink prestage done: chunks=%d moved_slots=%d "
                "total=%.3fs",
                len(chunks),
                moved,
                time.perf_counter() - time_start,
            )

    def enable_rebalance(self):
        self._rebalance_disabled_reason = None
        self._rebalance_disabled_logged = False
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

        expert_location_metadata = self._compute_expert_location_metadata(
            logical_count,
            broadcast_over_world=is_post_scale_rebalance,
        )

        from sglang.srt.elastic_ep.elastic_ep import (
            cohort_vote_via_store,
            live_cohort_size,
        )
        from sglang.srt.model_executor.model_runner_components.moe_ep_setup import (
            init_lplb_solvers,
        )

        update_layer_ids_chunks = self._compute_update_layer_ids_chunks()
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
        """Rebalance onto the post-scale cohort in place; ``logical_count`` should be
        the pre-truncation snapshot."""
        steps = self._scale_reshuffle(cohort_size, logical_count, deferred=False)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def defer_reshuffle_for_scale(self, cohort_size: int, logical_count=None) -> None:
        """Run the same rebalance from ``on_forward_pass_end``, one chunk of layers per
        forward pass, once the cohort serves. The repaired map is complete, so serving
        on it meanwhile only costs balance. Call after ``enable_rebalance``, which
        would otherwise discard it."""
        self._main_generator = self._deferred_entrypoint(cohort_size, logical_count)
        self._deferred_scale_reshuffle_armed = True

    def _deferred_entrypoint(self, cohort_size: int, logical_count):
        # The first forward on the new width runs before any reshuffle work.
        yield
        try:
            yield from self._scale_reshuffle(cohort_size, logical_count, deferred=True)
        except ExpertLayoutDivergence:
            raise
        except Exception as exc:
            logger.warning("[EPLBManager] deferred scale reshuffle failed: %s", exc)
        finally:
            self._deferred_scale_reshuffle_armed = False
        yield from self._entrypoint()

    def _scale_reshuffle(self, cohort_size: int, logical_count, *, deferred: bool):
        """Yields between chunks when ``deferred``; returns whether it installed. Aborts
        are cohort votes, since a per-rank bail strands peers in the P2P wait."""
        metadata = get_global_expert_location_metadata()
        if metadata is None:
            return False
        if deferred:
            # The forward this follows may still be inside its a2a on the device; P2P
            # issued alongside can starve those kernels until their receive timeout.
            torch.get_device_module().synchronize()
        time_start = time.perf_counter()
        # num_local_physical_experts asserts unless ep_size divides the width, and an
        # offset joiner pins ep_size, so a shrink can leave one rank indivisible.
        healthy = metadata.num_physical_experts % metadata.ep_size == 0
        if not healthy:
            logger.warning(
                "[EPLBManager] skip scale reshuffle: %d physical, ep_size=%d",
                metadata.num_physical_experts,
                metadata.ep_size,
            )
        # A later scale may have been requested while this one waited to run.
        healthy = healthy and not (
            deferred and ElasticEPStateManager.is_scale_pending()
        )

        if logical_count is None:
            logical_count = get_global_expert_distribution_recorder().dump_record(
                output_mode="object"
            )["logical_count"]

        # One owner proposes so process-local topology cannot skew the layout.
        is_owner = dist.get_rank() == 0
        current_p2l = metadata.physical_to_logical_map
        proposed = None
        if is_owner and healthy:
            try:
                proposed = self._scaled_p2l(metadata, logical_count)
            except Exception:
                logger.warning(
                    "[EPLBManager] scale reshuffle layout failed", exc_info=True
                )
        # Always share, the current map when there is no proposal: peers block on it.
        if is_owner:
            p2l = (proposed if proposed is not None else current_p2l).contiguous()
        else:
            p2l = torch.empty_like(current_p2l)
        # A scale cohort is dense (top slots retire or fill), so ids are range(size).
        self._share_p2l(p2l, is_owner=is_owner, cohort_ranks=range(cohort_size))
        new_metadata = None
        if healthy:
            try:
                new_metadata = ExpertLocationMetadata.init_by_mapping(
                    self._model_config, p2l, moe_ep_rank=self._elastic_global_rank()
                )
            except Exception:
                logger.warning(
                    "[EPLBManager] scale reshuffle metadata failed", exc_info=True
                )
        # One vote for every pre-check: nothing is installed before it.
        ready = new_metadata is not None and (proposed is not None or not is_owner)
        vote_timeout_s = _DEFERRED_VOTE_TIMEOUT_S if deferred else 60.0
        accepted, round_key = self._cohort_prepare(ready, cohort_size, vote_timeout_s)
        if not accepted:
            return False
        time_prepared = time.perf_counter()
        moved = int((p2l != current_p2l).sum().item())

        if deferred:
            chunk_size = max(
                1, envs.SGLANG_ELASTIC_SCALE_REBALANCE_LAYERS_PER_CHUNK.get()
            )
            chunks = list(_chunk_list(self._update_layer_ids(), chunk_size))
        else:
            chunks = self._compute_update_layer_ids_chunks()
        installed = yield from self._install_in_chunks(
            new_metadata,
            chunks,
            cohort_size,
            round_key,
            keep_going=(
                (lambda: not ElasticEPStateManager.is_scale_pending())
                if deferred
                else None
            ),
            vote_timeout_s=vote_timeout_s,
            label="scale reshuffle",
        )
        if not installed:
            return False
        if get_parallel().tp_rank == 0:
            logger.info(
                "[EPLBManager] scale reshuffle done: deferred=%s chunks=%d "
                "moved_slots=%d/%d prepare=%.3fs total=%.3fs",
                deferred,
                len(chunks),
                moved,
                p2l.numel(),
                time_prepared - time_start,
                time.perf_counter() - time_start,
            )
        return True

    def _install_in_chunks(
        self,
        metadata,
        chunks: List[List[int]],
        cohort_size: int,
        round_key: Optional[str],
        *,
        keep_going: Optional[Callable[[], bool]],
        vote_timeout_s: float,
        label: str,
        sparse_gap_s: Optional[float] = None,
    ):
        """Install ``metadata`` chunk by chunk; with ``keep_going``, one chunk per forward
        pass, voting it before each later chunk. With ``sparse_gap_s`` too, the rest go
        in together once every rank waited that long for a forward. Returns whether
        every chunk installed."""
        from sglang.srt.model_executor.model_runner_components.moe_ep_setup import (
            init_lplb_solvers,
        )

        rushing = False
        chunk_done_at = time.monotonic()
        for index, chunk_layer_ids in enumerate(chunks):
            if keep_going is not None and index > 0 and not rushing:
                yield
                torch.get_device_module().synchronize()
                waited = None
                if sparse_gap_s is not None and round_key is not None:
                    waited = time.monotonic() - chunk_done_at > sparse_gap_s
                # Clean stop between chunks: installed layers hold a complete map.
                # Whether to rush comes from the same verdict, so no store call sits
                # between the vote and the next chunk's p2p ops.
                accepted, rushing = self._cohort_verdict(
                    keep_going(),
                    cohort_size,
                    f"go{index}",
                    round_key=round_key,
                    timeout_s=vote_timeout_s,
                    label=label,
                    flag=waited,
                )
                if not accepted:
                    logger.info(
                        "[EPLBManager] %s stopped after %d/%d chunks",
                        label,
                        index,
                        len(chunks),
                    )
                    return False
            failed = False
            try:
                self._update_chunk(
                    metadata, chunk_layer_ids, init_lplb_solvers, flat=True
                )
            except Exception:
                logger.warning("[EPLBManager] %s update failed", label, exc_info=True)
                failed = True
            # Per chunk, before the next chunk's p2p ops go out to a rank that gave up;
            # also the rendezvous where ranks with no moves install the chunk.
            if not self._cohort_accepts(
                not failed,
                cohort_size,
                f"chunk{index}",
                round_key=round_key,
                label=label,
            ):
                # Not a clean abort, even on chunk 0: passing ranks installed it.
                raise ExpertLayoutDivergence(
                    f"{label} stopped on a failed chunk vote; layout may diverge"
                )
            chunk_done_at = time.monotonic()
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
    def _cohort_prepare(
        ok: bool,
        cohort_size: int,
        timeout_s: float,
        *,
        tag: str = "reshuffle_prepare",
        label: str = "scale reshuffle",
    ) -> Tuple[bool, Optional[str]]:
        """The opening vote, and its round key for naming the votes that follow."""
        from sglang.srt.elastic_ep.elastic_ep import cohort_vote_round_via_store

        try:
            accepted, round_key = cohort_vote_round_via_store(
                ok, cohort_size, tag=tag, timeout_s=timeout_s
            )
        except RuntimeError as exc:
            logger.warning("[EPLBManager] %s vote failed: %s", label, exc)
            accepted, round_key = False, None
        if not accepted:
            logger.warning("[EPLBManager] %s aborted cohort-wide (prepare)", label)
        return accepted, round_key

    @staticmethod
    def _cohort_accepts(
        ok: bool,
        cohort_size: int,
        tag: str,
        *,
        round_key: Optional[str] = None,
        timeout_s: float = 60.0,
        label: str = "scale reshuffle",
    ) -> bool:
        """Make a local verdict cohort-wide so aborts stay collective. Named after the
        prepare round, a vote a peer gave up on still reads as aborted to late ranks."""
        return EPLBManager._cohort_verdict(
            ok,
            cohort_size,
            tag,
            round_key=round_key,
            timeout_s=timeout_s,
            label=label,
        )[0]

    @staticmethod
    def _cohort_verdict(
        ok: bool,
        cohort_size: int,
        tag: str,
        *,
        round_key: Optional[str] = None,
        timeout_s: float = 60.0,
        label: str = "scale reshuffle",
        flag: Optional[bool] = None,
    ) -> Tuple[bool, bool]:
        """``_cohort_accepts``, plus whether every rank raised ``flag`` (a keyed round
        only). The second value is False whenever the first is."""
        from sglang.srt.elastic_ep.elastic_ep import (
            cohort_vote_keyed_flagged_via_store,
            cohort_vote_keyed_via_store,
            cohort_vote_via_store,
        )

        flagged = False
        try:
            if round_key is None:
                accepted = cohort_vote_via_store(
                    ok, cohort_size, tag=f"reshuffle_{tag}", timeout_s=timeout_s
                )
            else:
                key = f"{round_key}_{tag}"
                if flag is None:
                    accepted = cohort_vote_keyed_via_store(
                        ok, cohort_size, key=key, timeout_s=timeout_s
                    )
                else:
                    accepted, flagged = cohort_vote_keyed_flagged_via_store(
                        ok, flag, cohort_size, key=key, timeout_s=timeout_s
                    )
                if accepted is None:
                    logger.warning(
                        "[EPLBManager] %s vote %s: a rank waited %.0fs for the "
                        "cohort, which is not stepping forward passes together",
                        label,
                        tag,
                        timeout_s,
                    )
                    accepted = False
            if accepted:
                return True, flagged
        except RuntimeError as exc:
            # A timed-out round raises on every rank, so this is still cohort-wide.
            logger.warning("[EPLBManager] %s vote failed: %s", label, exc)
        logger.warning("[EPLBManager] %s aborted cohort-wide (%s)", label, tag)
        return False, False

    def _scaled_p2l(self, metadata, logical_count) -> torch.Tensor:
        """Propose a layout sized from the installed metadata, not init_by_eplb, which
        can size to the pre-shrink launch cohort."""
        from sglang.srt.eplb import eplb_algorithms
        from sglang.srt.eplb.eplb_algorithms.relabel import (
            relabel_to_current_placement,
        )

        current_p2l = metadata.physical_to_logical_map
        num_groups = ModelConfigForExpertLocation.from_model_config(
            self._model_config
        ).num_groups
        p2l = eplb_algorithms.rebalance_experts(
            tokens_per_expert=logical_count.to(current_p2l.device),
            num_physical_experts=metadata.num_physical_experts,
            num_local_physical_experts=metadata.num_local_physical_experts,
            num_groups=num_groups,
            # An arbitrary survivor set need not divide by node.
            num_nodes=1,
            algorithm=eplb_algorithms.compute_algorithm(
                raw_algorithm=get_exec().moe.eplb_algorithm,
                num_groups=num_groups,
                num_nodes=1,
            ),
        )[0].to(current_p2l.device)
        if p2l.shape != current_p2l.shape:
            raise ValueError(f"layout {tuple(p2l.shape)} != {tuple(current_p2l.shape)}")
        # The algorithm ignores where experts sit; same balance, far fewer transfers.
        num_ranks = metadata.num_physical_experts // metadata.num_local_physical_experts
        elastic_state = ElasticEPStateManager.instance()
        if elastic_state is not None and elastic_state.active_ranks_cpu is not None:
            active = elastic_state.active_ranks_cpu.tolist()[:num_ranks]
            movable = [rank for rank, alive in enumerate(active) if alive]
        else:
            movable = None
        p2l = relabel_to_current_placement(
            p2l,
            current_p2l,
            metadata.num_local_physical_experts,
            movable_ranks=movable,
        )
        return p2l.contiguous()

    def _compute_expert_location_metadata(
        self, logical_count, *, broadcast_over_world: bool
    ) -> ExpertLocationMetadata:
        if not broadcast_over_world:
            return ExpertLocationMetadata.init_by_eplb(
                self._model_config,
                logical_count,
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

    def _update_layer_ids(self) -> List[int]:
        return sorted(self._get_model().routed_experts_weights_of_layer.keys())

    def _compute_update_layer_ids_chunks(self) -> List[List[int]]:
        chunk_size = self._rebalance_layers_per_chunk or 1000000
        return list(_chunk_list(self._update_layer_ids(), chunk_size=chunk_size))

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
