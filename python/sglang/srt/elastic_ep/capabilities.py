"""Machine-readable Elastic EP scale mapping, slot classification, and capability contract.

Implements the orchestrator-facing capability and scale-mapping boundary proposed in
sgl-project/sglang#35376: external controllers (e.g., Kubernetes/Dynamo reconcilers) can
query exact logical-DP <-> physical-EP target constraints, supported scale directions,
explicit lifecycle capability flags, appendable vs. recoverable slot classes, and a
deterministic immutable configuration fingerprint without probing via failed resize calls.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import msgspec

CAPABILITIES_SCHEMA_VERSION = 1

ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL = "observed_physical"
ACTIVE_MASK_SOURCE_OBSERVED_DP = "observed_dp"
ACTIVE_MASK_SOURCE_INFERRED_SCALE = "inferred_scale"
ACTIVE_MASK_SOURCE_STALE = "stale"
ACTIVE_MASK_SOURCE_UNINITIALIZED = "uninitialized"

VALID_ACTIVE_MASK_SOURCES = frozenset(
    {
        ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL,
        ACTIVE_MASK_SOURCE_OBSERVED_DP,
        ACTIVE_MASK_SOURCE_INFERRED_SCALE,
        ACTIVE_MASK_SOURCE_STALE,
        ACTIVE_MASK_SOURCE_UNINITIALIZED,
    }
)
OBSERVED_ACTIVE_MASK_SOURCES = frozenset(
    {
        ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL,
        ACTIVE_MASK_SOURCE_OBSERVED_DP,
    }
)


class SlotClassification(msgspec.Struct, frozen=True):
    """Partition of pre-allocated EP rank slots ``[0, max_ep_size)`` by lifecycle class.

    Follows SGLang's launch-cohort admission boundary (``scheduler.py`` / ``parallel_hook.py``):
    - ``active_ranks``: slots inside ``[0, effective_ep_size)`` confirmed active by an
      observed, valid health mask (empty whenever ``mask_valid`` is False so external
      orchestrators never mistake unknown/stale/inferred ranks for verified healthy ones).
    - ``unknown_ranks``: slots inside ``[0, effective_ep_size)`` whose live health status
      has not yet been observed or is stale/inferred.
    - ``recoverable_inactive_ranks``: inactive slots inside ``[0, max(initial_ep_size, effective_ep_size))``
      (retired launch-cohort slots requiring ``--elastic-ep-join-mode recover``, or sparse faulted holes).
    - ``appendable_ranks``: inactive slots ``>= max(initial_ep_size, effective_ep_size)`` and
      ``< max_ep_size`` (eligible for ``--elastic-ep-join-mode scale``).
    """

    active_ranks: Tuple[int, ...]
    recoverable_inactive_ranks: Tuple[int, ...]
    appendable_ranks: Tuple[int, ...]
    unknown_ranks: Tuple[int, ...] = ()
    mask_valid: bool = False
    status_source: str = ACTIVE_MASK_SOURCE_UNINITIALIZED


class ElasticEPCapabilities(msgspec.Struct, frozen=True):
    """Machine-readable snapshot of an Elastic EP deployment's scale mapping and capabilities."""

    schema_version: int
    elastic_ep_backend: str
    moe_a2a_backend: str
    retiree_lifecycle: str
    effective_ep_size: int
    initial_ep_size: int
    max_ep_size: int
    min_ep_size: int
    attn_tp_size: int
    attn_cp_size: int
    replica_width: int
    target_granularity: int
    logical_dp_size: int
    max_logical_dp_size: int
    min_logical_dp_size: int
    supported_scale_directions: Tuple[str, ...]
    grow_blockers: Tuple[str, ...]
    shrink_blockers: Tuple[str, ...]
    # Lifecycle & membership capabilities explicitly tracked by RFC #35376.
    suffix_retirement: bool
    selected_retirement: bool
    survivor_reconfiguration: bool
    identity_remapping: bool
    fixed_slot_restoration: bool
    growth_with_inactive_slots: bool
    shrink_across_inactive_suffix: bool
    surge_replacement: bool
    external_retiree_lifecycle: bool
    cuda_graph_reuse: bool
    slots: SlotClassification
    config_fingerprint: str
    instance_id: Optional[str] = None
    mask_valid: bool = False
    status_source: str = ACTIVE_MASK_SOURCE_UNINITIALIZED
    status_version: int = 0
    status_updated_at: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a stable JSON-compatible payload for HTTP status endpoints."""
        return {
            "schema_version": self.schema_version,
            "instance_id": self.instance_id,
            "elastic_ep_backend": self.elastic_ep_backend,
            "moe_a2a_backend": self.moe_a2a_backend,
            "retiree_lifecycle": self.retiree_lifecycle,
            "effective_ep_size": self.effective_ep_size,
            "initial_ep_size": self.initial_ep_size,
            "max_ep_size": self.max_ep_size,
            "min_ep_size": self.min_ep_size,
            "attn_tp_size": self.attn_tp_size,
            "attn_cp_size": self.attn_cp_size,
            "replica_width": self.replica_width,
            "target_granularity": self.target_granularity,
            "logical_dp_size": self.logical_dp_size,
            "max_logical_dp_size": self.max_logical_dp_size,
            "min_logical_dp_size": self.min_logical_dp_size,
            "supported_scale_directions": list(self.supported_scale_directions),
            "grow_blockers": list(self.grow_blockers),
            "shrink_blockers": list(self.shrink_blockers),
            "capabilities": {
                "suffix_retirement": self.suffix_retirement,
                "selected_retirement": self.selected_retirement,
                "survivor_reconfiguration": self.survivor_reconfiguration,
                "identity_remapping": self.identity_remapping,
                "fixed_slot_restoration": self.fixed_slot_restoration,
                "growth_with_inactive_slots": self.growth_with_inactive_slots,
                "shrink_across_inactive_suffix": self.shrink_across_inactive_suffix,
                "surge_replacement": self.surge_replacement,
                "external_retiree_lifecycle": self.external_retiree_lifecycle,
                "cuda_graph_reuse": self.cuda_graph_reuse,
            },
            "active_ranks": list(self.slots.active_ranks),
            "unknown_ranks": list(self.slots.unknown_ranks),
            "recoverable_inactive_ranks": list(self.slots.recoverable_inactive_ranks),
            "appendable_ranks": list(self.slots.appendable_ranks),
            "mask_valid": self.mask_valid,
            "status_source": self.status_source,
            "status_version": self.status_version,
            "status_updated_at": self.status_updated_at,
            "config_fingerprint": self.config_fingerprint,
        }


def logical_dp_to_physical_ep(logical_dp_target: int, replica_width: int) -> int:
    """Convert a logical serving-replica count to a physical EP target."""
    if logical_dp_target <= 0:
        raise ValueError(
            f"logical_dp_target must be positive, got {logical_dp_target}."
        )
    if replica_width <= 0:
        raise ValueError(f"replica_width must be positive, got {replica_width}.")
    return logical_dp_target * replica_width


def physical_ep_to_logical_dp(physical_ep_target: int, replica_width: int) -> int:
    """Convert a physical EP size to its logical serving-replica count."""
    if replica_width <= 0:
        raise ValueError(f"replica_width must be positive, got {replica_width}.")
    if physical_ep_target <= 0 or physical_ep_target % replica_width != 0:
        raise ValueError(
            f"EP size {physical_ep_target} must be a positive multiple of "
            f"replica_width {replica_width}."
        )
    return physical_ep_target // replica_width


def validate_scale_target(
    *,
    target_ep_size: int,
    effective_ep_size: int,
    max_ep_size: int,
    replica_width: int,
    supported_scale_directions: Sequence[str],
    min_ep_size: int = 1,
) -> Tuple[bool, Optional[str]]:
    """Validate an orchestrator's requested physical EP target against runtime constraints."""
    if replica_width <= 0:
        return False, f"replica_width must be positive, got {replica_width}."
    if effective_ep_size <= 0 or max_ep_size <= 0:
        return (
            False,
            f"effective_ep_size ({effective_ep_size}) and max_ep_size ({max_ep_size}) must be positive.",
        )
    if target_ep_size <= 0:
        return False, f"target_ep_size must be positive, got {target_ep_size}."
    if target_ep_size < min_ep_size:
        return (
            False,
            f"target_ep_size ({target_ep_size}) is below min_ep_size ({min_ep_size}).",
        )
    if target_ep_size > max_ep_size:
        return (
            False,
            f"target_ep_size ({target_ep_size}) exceeds max_ep_size ({max_ep_size}).",
        )
    if target_ep_size % replica_width != 0:
        return (
            False,
            f"target_ep_size ({target_ep_size}) is not divisible by "
            f"target_granularity ({replica_width}).",
        )
    if target_ep_size == effective_ep_size:
        return True, None
    direction = "grow" if target_ep_size > effective_ep_size else "shrink"
    if direction not in supported_scale_directions:
        return (
            False,
            f"scale direction {direction!r} is not supported "
            f"(supported: {list(supported_scale_directions)}).",
        )
    return True, None


def classify_ep_slots(
    *,
    effective_ep_size: int,
    initial_ep_size: int,
    max_ep_size: int,
    active_mask: Optional[Sequence[int]] = None,
    mask_valid: Optional[bool] = None,
    status_source: Optional[str] = None,
) -> SlotClassification:
    """Classify all slots in ``[0, max_ep_size)`` as active, unknown, recoverable, or appendable.

    Matches SGLang's runtime admission boundary: slots ``< initial_ep_size`` that are inactive
    require ``--elastic-ep-join-mode recover``, sparse faulted slots inside
    ``[0, effective_ep_size)`` are also recoverable, and slots
    ``>= max(initial_ep_size, effective_ep_size)`` are appendable via
    ``--elastic-ep-join-mode scale``.

    Safety invariant: slots inside ``[0, effective_ep_size)`` are placed in ``active_ranks``
    ONLY when ``active_mask`` is present and ``mask_valid`` is True (observed physical or DP
    health). When ``active_mask`` is None or ``status_source`` is uninitialized/stale/inferred,
    unverified slots are placed in ``unknown_ranks`` so external orchestrators cannot mistake
    missing or stale health information for verified healthy ranks.
    """
    if max_ep_size <= 0:
        raise ValueError(f"max_ep_size must be positive, got {max_ep_size}.")
    if not (0 < effective_ep_size <= max_ep_size):
        raise ValueError(
            "Slot classification requires 0 < effective_ep_size <= max_ep_size "
            f"(got effective={effective_ep_size}, max={max_ep_size})."
        )
    if not (0 < initial_ep_size <= max_ep_size):
        raise ValueError(
            "Slot classification requires 0 < initial_ep_size <= max_ep_size "
            f"(got initial={initial_ep_size}, max={max_ep_size})."
        )

    if status_source is None:
        resolved_source = (
            ACTIVE_MASK_SOURCE_OBSERVED_PHYSICAL
            if active_mask is not None
            else ACTIVE_MASK_SOURCE_UNINITIALIZED
        )
    else:
        resolved_source = status_source

    if resolved_source not in VALID_ACTIVE_MASK_SOURCES:
        raise ValueError(
            f"Unsupported status_source {resolved_source!r}; expected one of "
            f"{sorted(VALID_ACTIVE_MASK_SOURCES)}."
        )

    if active_mask is None:
        if resolved_source in OBSERVED_ACTIVE_MASK_SOURCES:
            raise ValueError(
                f"status_source {resolved_source!r} requires a non-None active_mask."
            )
        if mask_valid is True:
            raise ValueError("mask_valid cannot be True when active_mask is None.")
        resolved_mask_valid = False
    else:
        if len(active_mask) < max_ep_size:
            raise ValueError(
                f"active_mask length ({len(active_mask)}) is smaller than "
                f"max_ep_size ({max_ep_size})."
            )
        if mask_valid is None:
            resolved_mask_valid = resolved_source in OBSERVED_ACTIVE_MASK_SOURCES
        else:
            resolved_mask_valid = bool(mask_valid)
        if resolved_mask_valid and resolved_source not in OBSERVED_ACTIVE_MASK_SOURCES:
            raise ValueError(
                f"mask_valid cannot be True for non-observed status_source "
                f"{resolved_source!r}."
            )

    recover_boundary = max(initial_ep_size, effective_ep_size)
    active: List[int] = []
    unknown: List[int] = []
    recoverable: List[int] = []
    appendable: List[int] = []

    for rank in range(max_ep_size):
        if rank >= recover_boundary:
            appendable.append(rank)
            continue
        if rank >= effective_ep_size:
            # Retired launch-cohort slot (< initial_ep_size, >= effective_ep_size).
            recoverable.append(rank)
            continue

        # Slot is inside the committed width [0, effective_ep_size).
        if resolved_mask_valid:
            assert active_mask is not None
            if bool(active_mask[rank]):
                active.append(rank)
            else:
                recoverable.append(rank)
        elif (
            resolved_source == ACTIVE_MASK_SOURCE_INFERRED_SCALE
            and active_mask is not None
        ):
            # Inferred post-scale mask: preserve known-inactive fault bits as
            # recoverable, but report inferred-active slots as unknown until
            # confirmed by a fresh ActiveRanksOutput heartbeat.
            if bool(active_mask[rank]):
                unknown.append(rank)
            else:
                recoverable.append(rank)
        else:
            # Uninitialized, stale, or explicitly invalidated mask: never report
            # unverified slots as healthy in active_ranks.
            unknown.append(rank)

    return SlotClassification(
        active_ranks=tuple(active),
        recoverable_inactive_ranks=tuple(recoverable),
        appendable_ranks=tuple(appendable),
        unknown_ranks=tuple(unknown),
        mask_valid=resolved_mask_valid,
        status_source=resolved_source,
    )


def evaluate_shrink_blockers(
    *,
    elastic_ep_backend: Optional[str],
    moe_a2a_backend: str,
    pp_size: int,
    disaggregation_mode: str,
    tokenizer_worker_num: int,
    load_balance_method: str,
    attn_dp_enabled: bool,
    attn_tp_size: int,
    scalable: bool,
    mooncake_ep_elastic_enabled: bool = False,
    mooncake_deactivate_ranks_available: bool = True,
) -> Tuple[str, ...]:
    """Return every reason this deployment cannot currently perform Elastic EP scale-down.

    Shared by ``assert_shrink_supported()`` and ``/elastic_ep_capabilities`` so runtime
    enforcement and capability advertisement stay strictly aligned.
    """
    blockers: List[str] = []
    if moe_a2a_backend == "mooncake" and mooncake_ep_elastic_enabled:
        blockers.append("Elastic Mooncake EP Buffer does not support scale-down.")

    for ok, requirement in (
        (
            pp_size == 1,
            f"--pp-size 1 (got {pp_size}); WORLD must not span PP stages",
        ),
        (
            disaggregation_mode == "null",
            f"no disaggregation (got {disaggregation_mode})",
        ),
        (
            tokenizer_worker_num == 1,
            f"--tokenizer-worker-num 1 (got {tokenizer_worker_num})",
        ),
        (
            load_balance_method == "round_robin",
            "--load-balance-method round_robin, so a retired slot stops being "
            f"handed work (got {load_balance_method})",
        ),
        (
            attn_dp_enabled,
            "--attn-dp-size > 1: the shrink retires EP ranks as DP slots",
        ),
        (
            attn_tp_size == 1,
            "attn_tp_size == 1 (got "
            f"attn_tp_size={attn_tp_size}): the shrink reports retired EP "
            "ranks as DP slots. Retiring whole logical replicas is not implemented yet",
        ),
        (
            scalable,
            "--max-ep-size larger than --tp-size. Without it this deployment "
            "was launched as fault-tolerance only, and the launch checks were relaxed "
            "on the understanding that it never retires a rank",
        ),
    ):
        if not ok:
            blockers.append(f"Elastic EP scale-down requires {requirement}.")

    if elastic_ep_backend != "mooncake":
        blockers.append(
            "Elastic EP scale-down requires --elastic-ep-backend mooncake "
            f"(got {elastic_ep_backend!r})."
        )
    elif not mooncake_deactivate_ranks_available:
        blockers.append(
            "Elastic EP scale-down requires a mooncake build providing "
            "mooncake.pg.deactivate_ranks; upgrade mooncake."
        )

    return tuple(blockers)


def evaluate_grow_blockers(
    *,
    elastic_ep_backend: Optional[str],
    pp_size: int,
    scalable: bool,
    tokenizer_worker_num: int = 1,
    load_balance_method: str = "round_robin",
) -> Tuple[str, ...]:
    """Return reasons this deployment cannot perform Elastic EP scale-up."""
    blockers: List[str] = []
    if elastic_ep_backend != "mooncake":
        blockers.append(
            "Elastic EP runtime scale-up requires --elastic-ep-backend mooncake "
            f"(got {elastic_ep_backend!r})."
        )
    if pp_size != 1:
        blockers.append(f"Elastic EP scale-up requires --pp-size 1 (got {pp_size}).")
    if tokenizer_worker_num != 1:
        blockers.append(
            "Elastic EP runtime scale-up requires --tokenizer-worker-num 1 "
            f"(got {tokenizer_worker_num})."
        )
    if load_balance_method != "round_robin":
        blockers.append(
            "Elastic EP scale-up requires --load-balance-method round_robin "
            f"(got {load_balance_method})."
        )
    if not scalable:
        blockers.append(
            "Elastic EP scale-up requires --max-ep-size larger than launch EP size."
        )
    return tuple(blockers)


def compute_config_fingerprint(
    *,
    elastic_ep_backend: str,
    moe_a2a_backend: str,
    initial_ep_size: int,
    max_ep_size: int,
    attn_tp_size: int,
    attn_cp_size: int,
    replica_width: int,
    retiree_lifecycle: str,
    reuse_cuda_graph: bool,
    pp_size: int,
    disaggregation_mode: str,
) -> str:
    """Deterministic SHA-256 fingerprint over immutable Elastic EP deployment geometry."""
    payload = {
        "schema_version": CAPABILITIES_SCHEMA_VERSION,
        "elastic_ep_backend": elastic_ep_backend,
        "moe_a2a_backend": moe_a2a_backend,
        "initial_ep_size": initial_ep_size,
        "max_ep_size": max_ep_size,
        "attn_tp_size": attn_tp_size,
        "attn_cp_size": attn_cp_size,
        "replica_width": replica_width,
        "retiree_lifecycle": retiree_lifecycle,
        "reuse_cuda_graph": bool(reuse_cuda_graph),
        "pp_size": pp_size,
        "disaggregation_mode": disaggregation_mode,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_elastic_ep_capabilities(
    *,
    elastic_ep_backend: str,
    moe_a2a_backend: str,
    effective_ep_size: int,
    initial_ep_size: int,
    max_ep_size: int,
    attn_tp_size: int = 1,
    attn_cp_size: int = 1,
    pp_size: int = 1,
    disaggregation_mode: str = "null",
    tokenizer_worker_num: int = 1,
    load_balance_method: str = "round_robin",
    attn_dp_enabled: bool = True,
    scalable: Optional[bool] = None,
    retiree_lifecycle: str = "exit",
    reuse_cuda_graph: bool = False,
    active_mask: Optional[Sequence[int]] = None,
    mask_valid: Optional[bool] = None,
    status_source: Optional[str] = None,
    status_version: int = 0,
    status_updated_at: Optional[float] = None,
    mooncake_ep_elastic_enabled: Optional[bool] = None,
    mooncake_deactivate_ranks_available: bool = True,
    instance_id: Optional[str] = None,
) -> ElasticEPCapabilities:
    """Assemble the full orchestrator-facing Elastic EP capability and scale-mapping view."""
    if attn_tp_size <= 0 or attn_cp_size <= 0:
        raise ValueError(
            f"attn_tp_size ({attn_tp_size}) and attn_cp_size ({attn_cp_size}) "
            "must be positive."
        )
    replica_width = attn_tp_size * attn_cp_size
    logical_dp_size = physical_ep_to_logical_dp(effective_ep_size, replica_width)
    max_logical_dp_size = physical_ep_to_logical_dp(max_ep_size, replica_width)

    if scalable is None:
        scalable = max_ep_size > initial_ep_size
    if mooncake_ep_elastic_enabled is None:
        mooncake_ep_elastic_enabled = (
            moe_a2a_backend == "mooncake" and max_ep_size > initial_ep_size
        )

    grow_blockers = evaluate_grow_blockers(
        elastic_ep_backend=elastic_ep_backend,
        pp_size=pp_size,
        scalable=scalable,
        tokenizer_worker_num=tokenizer_worker_num,
        load_balance_method=load_balance_method,
    )
    shrink_blockers = evaluate_shrink_blockers(
        elastic_ep_backend=elastic_ep_backend,
        moe_a2a_backend=moe_a2a_backend,
        pp_size=pp_size,
        disaggregation_mode=disaggregation_mode,
        tokenizer_worker_num=tokenizer_worker_num,
        load_balance_method=load_balance_method,
        attn_dp_enabled=attn_dp_enabled,
        attn_tp_size=attn_tp_size,
        scalable=scalable,
        mooncake_ep_elastic_enabled=mooncake_ep_elastic_enabled,
        mooncake_deactivate_ranks_available=mooncake_deactivate_ranks_available,
    )

    grow_supported = len(grow_blockers) == 0
    shrink_supported = len(shrink_blockers) == 0
    directions: List[str] = []
    if grow_supported:
        directions.append("grow")
    if shrink_supported:
        directions.append("shrink")

    min_ep_size = replica_width if shrink_supported else effective_ep_size
    min_logical_dp_size = physical_ep_to_logical_dp(min_ep_size, replica_width)

    slots = classify_ep_slots(
        effective_ep_size=effective_ep_size,
        initial_ep_size=initial_ep_size,
        max_ep_size=max_ep_size,
        active_mask=active_mask,
        mask_valid=mask_valid,
        status_source=status_source,
    )

    # Do not hash volatile instance_id into config_fingerprint so engine restarts with
    # identical immutable deployment geometry preserve the same fingerprint.
    fingerprint = compute_config_fingerprint(
        elastic_ep_backend=elastic_ep_backend,
        moe_a2a_backend=moe_a2a_backend,
        initial_ep_size=initial_ep_size,
        max_ep_size=max_ep_size,
        attn_tp_size=attn_tp_size,
        attn_cp_size=attn_cp_size,
        replica_width=replica_width,
        retiree_lifecycle=retiree_lifecycle,
        reuse_cuda_graph=reuse_cuda_graph,
        pp_size=pp_size,
        disaggregation_mode=disaggregation_mode,
    )

    # Fixed-slot restoration into retired slots requires the runtime recover-mode
    # prerequisites enforced by parallel_hook.py (elastic_ep_backend == "mooncake",
    # pp_size == 1, tokenizer_worker_num == 1, load_balance_method == "round_robin",
    # and scalable) and is blocked for scalable Mooncake EP buffers.
    fixed_slot_restoration = grow_supported and not (
        moe_a2a_backend == "mooncake" and mooncake_ep_elastic_enabled
    )

    return ElasticEPCapabilities(
        schema_version=CAPABILITIES_SCHEMA_VERSION,
        elastic_ep_backend=elastic_ep_backend,
        moe_a2a_backend=moe_a2a_backend,
        retiree_lifecycle=retiree_lifecycle,
        effective_ep_size=effective_ep_size,
        initial_ep_size=initial_ep_size,
        max_ep_size=max_ep_size,
        min_ep_size=min_ep_size,
        attn_tp_size=attn_tp_size,
        attn_cp_size=attn_cp_size,
        replica_width=replica_width,
        target_granularity=replica_width,
        logical_dp_size=logical_dp_size,
        max_logical_dp_size=max_logical_dp_size,
        min_logical_dp_size=min_logical_dp_size,
        supported_scale_directions=tuple(directions),
        grow_blockers=grow_blockers,
        shrink_blockers=shrink_blockers,
        suffix_retirement=shrink_supported,
        selected_retirement=False,
        survivor_reconfiguration=shrink_supported,
        identity_remapping=False,
        fixed_slot_restoration=fixed_slot_restoration,
        growth_with_inactive_slots=False,
        shrink_across_inactive_suffix=False,
        surge_replacement=False,
        external_retiree_lifecycle=(retiree_lifecycle == "external"),
        cuda_graph_reuse=bool(reuse_cuda_graph),
        slots=slots,
        config_fingerprint=fingerprint,
        instance_id=instance_id,
        mask_valid=slots.mask_valid,
        status_source=slots.status_source,
        status_version=status_version,
        status_updated_at=status_updated_at,
    )


def mooncake_deactivate_ranks_available() -> bool:
    """Return True if the installed mooncake build exports ``mooncake.pg.deactivate_ranks``."""
    try:
        from mooncake.pg import deactivate_ranks  # noqa: F401

        return True
    except ImportError:
        return False
