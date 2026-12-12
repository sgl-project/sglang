"""Opt-in configuration for local DSV4 PCP/DP time-sharing.

The new switch includes the legacy carry and distribution switches. It does
not replace --enable-pd-role-switch or the upstream disaggregation protocol.
"""

from sglang.srt.runtime_context import get_disagg


def local_role_switch_enabled() -> bool:
    # Unpublished/sentinel contexts have no disagg namespace. They must remain
    # feature-off; published runtime role overrides are read from the bag.
    try:
        return bool(getattr(get_disagg(), "pd_role_switch_local", False))
    except (AttributeError, ValueError):
        return False


def dsv4_role_switch_enabled() -> bool:
    return local_role_switch_enabled()


def local_carry_enabled() -> bool:
    return local_role_switch_enabled()


def fixed_deepep_reject_reason(cfg, *, is_dsv4: bool) -> str | None:
    """Validate the narrow fixed-EP exception, without constructing GPU state."""
    checks = (
        (not cfg.enable_pd_role_switch, "requires --enable-pd-role-switch"),
        (cfg.disaggregation_mode != "prefill", "must start in prefill role"),
        (not is_dsv4, "requires a DeepSeek-V4 model"),
        (cfg.device != "cuda", "requires CUDA"),
        (
            getattr(cfg, "disaggregation_transfer_backend", "mooncake")
            not in ("mooncake", "mooncake_tcp"),
            "requires the audited Mooncake transport registration contract",
        ),
        (
            getattr(cfg, "language_only", False),
            "does not support encoder disaggregation",
        ),
        (getattr(cfg, "disable_cuda_graph", False), "requires decode CUDA graphs"),
        *(
            (
                getattr(cfg, name, False),
                f"does not support {name} with retained local roles",
            )
            for name in (
                "enable_hierarchical_cache",
                "enable_lmcache",
                "enable_session_radix_cache",
                "disaggregation_decode_enable_radix_cache",
                "disaggregation_decode_enable_offload_kvcache",
                "enable_mixed_chunk",
            )
        ),
        (cfg.nnodes != 1 or cfg.dp_size != 1, "requires one node and one replica"),
        (cfg.tp_size != 4, "currently supports TP4/PCP4/DP4 only"),
        (cfg.ep_size != cfg.tp_size, "requires fixed EP size equal to TP size"),
        (cfg.moe_dp_size != 1, "requires --moe-dp-size 1"),
        (
            cfg.enable_dp_attention_local_control_broadcast,
            "does not support DP attention local control broadcast",
        ),
        (
            cfg.attn_cp_size != cfg.tp_size or cfg.attn_dp_size != 1,
            "requires full-width PCP and attention DP1 at startup",
        ),
        (
            not cfg.enable_prefill_cp or cfg.cp_strategy != "interleave",
            "requires --enable-prefill-cp --cp-strategy interleave",
        ),
        (
            cfg.moe_a2a_backend != "deepep",
            "requires the deepep backend (not deepep_v2)",
        ),
        (cfg.deepep_mode != "auto", "requires --deepep-mode auto"),
        (cfg.enable_kv_cache_sharding, "requires replicated DSV4 KV storage"),
        (cfg.pp_size != 1, "does not support pipeline parallelism"),
        (cfg.dcp_size != 1, "does not support decode context parallelism"),
        (
            cfg.speculative_algorithm not in (None, "DSPARK", "EAGLE"),
            "does not support speculative decoding other than DSPARK or EAGLE",
        ),
        (
            cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap,
            "does not yet support MoE batch overlap",
        ),
        (
            cfg.elastic_ep_backend is not None or cfg.enable_eplb,
            "does not support elastic EP or EPLB",
        ),
    )
    reason = next((reason for rejected, reason in checks if rejected), None)
    if reason is not None:
        return reason
    from sglang.srt.disaggregation.role_switch.local.role_switch_speculative import (
        config_reject_reason,
    )

    return config_reject_reason(cfg)
