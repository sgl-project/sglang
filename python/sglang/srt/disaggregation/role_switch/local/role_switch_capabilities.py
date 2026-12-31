"""Current fixed-resource DSV4 layouts, advertised through /server_info.

This describes the validated adapter, not a second runtime topology owner.
ParallelContext remains authoritative for live ranks and groups.
"""

import msgspec

ROLE_SWITCH_WIRE_VERSION = "1"


class RoleLayout(msgspec.Struct, frozen=True):
    attn_cp_size: int
    attn_dp_size: int
    attn_tp_size: int
    pp_size: int
    ep_size: int
    enable_prefill_cp: bool
    cp_strategy: str | None


class RoleSwitchCapabilities(msgspec.Struct, frozen=True):
    prefill: RoleLayout
    decode: RoleLayout
    snapshot_ranks: tuple[int, ...]
    kv_movement: str = "in_place"
    fixed_resources: tuple[str, ...] = ("weights", "tp", "pp", "ep", "kv_pool")
    snapshot_transport: str = "per_tp_rank_push_tokenizer_ipc"
    snapshot_aggregation: str = "all_rank_epoch_freshness_and_lease_ack"
    pending_prefill_distribution: str = "replicated"
    wire_version: str = ROLE_SWITCH_WIRE_VERSION


def advertisement() -> dict:
    """Stable capabilities for `/server_info`; needs no live parallel context.

    Local role switch is a single-instance control plane, so there is no
    cross-instance handshake to negotiate. The version is still advertised so
    a router or operator can reject a mismatched build before sending control.
    """
    caps = fixed_dsv4_capabilities()
    return {
        "wire_version": caps.wire_version,
        "kv_movement": caps.kv_movement,
        "fixed_resources": list(caps.fixed_resources),
        "snapshot_transport": caps.snapshot_transport,
        "pending_prefill_distribution": caps.pending_prefill_distribution,
        "snapshot_ranks": list(caps.snapshot_ranks),
        "single_instance": True,
        "roles": profile_topology(),
    }


def fixed_dsv4_capabilities(*, tp_size=4, attn_tp_size=1, pp_size=1, ep_size=4):
    width = tp_size // attn_tp_size
    return RoleSwitchCapabilities(
        prefill=RoleLayout(
            width, 1, attn_tp_size, pp_size, ep_size, True, "interleave"
        ),
        decode=RoleLayout(1, width, attn_tp_size, pp_size, ep_size, False, None),
        snapshot_ranks=tuple(range(tp_size)),
    )


def runtime_capabilities():
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    return fixed_dsv4_capabilities(
        tp_size=parallel.tp_size,
        attn_tp_size=parallel.attn_tp_size,
        pp_size=parallel.pp_size,
        ep_size=parallel.moe_ep_size,
    )


def profile_topology():
    caps = fixed_dsv4_capabilities()
    fields = ("attn_cp_size", "attn_dp_size", "enable_prefill_cp", "cp_strategy")
    return {
        role: {name: getattr(getattr(caps, role), name) for name in fields}
        for role in ("prefill", "decode")
    }
