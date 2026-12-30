from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from sglang.srt.arg_groups.arg_utils import record_fields
from sglang.srt.arg_groups.fields.disagg import DEFERRED_DECODE_ALLOCATION_POLICIES
from sglang.srt.arg_groups.model_override_base import (
    model_config_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.environ import envs
from sglang.srt.runtime_context import attn_dp_enabled_of, num_dp_ranks_of

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def handle_pd_disaggregation(server_args: ServerArgs) -> None:
    """Validate and normalize PD-disaggregation server args."""
    cfg = resolving_view(server_args)

    # "mooncake_tcp" is mooncake with the TCP transport forced: set MC_FORCE_TCP
    # so mooncake installs TcpTransport instead of RDMA, rewrite the backend to
    # mooncake, and skip RDMA HCA selection. Must run before backend-name checks.
    if cfg.disaggregation_transfer_backend == "mooncake_tcp":
        os.environ.setdefault("MC_FORCE_TCP", "1")
        declare_resolution(
            server_args,
            "handle_pd_disaggregation",
            disaggregation_transfer_backend="mooncake",
        )
        declare_resolution(
            server_args,
            "handle_pd_disaggregation",
            disaggregation_ib_device=None,
        )
        logger.info(
            "disaggregation transfer backend 'mooncake_tcp' -> mooncake "
            "with MC_FORCE_TCP=1 (TCP transport, no RDMA)"
        )

    if cfg.disaggregation_mode != "null" and cfg.allow_auto_truncate:
        raise ValueError(
            "--allow-auto-truncate is not supported with PD disaggregation: "
            "prefill and decode truncate to their own KV capacity and never "
            "cross-check the prompt length, so the decode KV would be wrong."
        )

    if (
        cfg.disaggregation_decode_allocation_policy
        in DEFERRED_DECODE_ALLOCATION_POLICIES
    ):
        _validate_deferred_decode_allocation(server_args)
        if (
            cfg.disaggregation_mode == "prefill"
            and cfg.optimistic_prefill_attempts == 0
        ):
            declare_resolution(
                server_args, "handle_pd_disaggregation", optimistic_prefill_attempts=1
            )

    # Resolved in every mode: a server can switch to decode at runtime.
    if cfg.disaggregation_decode_first_token_stream is None:
        declare_resolution(
            server_args,
            "handle_pd_disaggregation",
            disaggregation_decode_first_token_stream="first_decode",
        )

    if cfg.disaggregation_mode == "prefill" and cfg.dcp_size > 1:
        logger.warning(
            "DCP on a PD prefill server is supported when prefill and decode "
            "use the same DCP layout, but it usually adds communication "
            "overhead without improving prefill performance."
        )

    if not 0 <= cfg.disaggregation_decode_host_receive_threshold <= 1:
        raise ValueError(
            "--disaggregation-decode-host-receive-threshold must be between 0 and 1"
        )
    if cfg.disaggregation_decode_host_receive_threshold < 1:
        if cfg.enable_hisparse or cfg.enable_pd_role_switch:
            raise ValueError(
                "Decode host receive does not yet support HiSparse or role switching"
            )

        if cfg.disaggregation_decode_retraction_backup == "cpu_tensor":
            raise ValueError("Decode host KV buffering requires host_pool retraction")
        declare_resolution(
            server_args,
            "handle_pd_disaggregation",
            disaggregation_decode_retraction_backup="host_pool",
        )

    if cfg.disaggregation_mode == "decode" and cfg.dcp_size > 1:
        # Fake transfer moves no KV and is only used for synthetic decode
        # benchmarks, so it does not need the DCP relayout from Mooncake/NIXL.
        if cfg.disaggregation_transfer_backend not in (
            "mooncake",
            "nixl",
            "mori",
            "ascend",
            "fake",
        ):
            raise ValueError(
                "PD decode DCP requires --disaggregation-transfer-backend "
                "mooncake, nixl, mori, ascend, or fake for synthetic benchmarking, got "
                f"{cfg.disaggregation_transfer_backend!r}."
            )

    if cfg.disaggregation_decode_radix_cache_prompt_only and not (
        cfg.disaggregation_mode == "decode"
        and cfg.disaggregation_decode_enable_radix_cache
    ):
        raise ValueError(
            "--disaggregation-decode-radix-cache-prompt-only requires "
            "--disaggregation-mode decode and "
            "--disaggregation-decode-enable-radix-cache"
        )

    _validate_decode_admission_cap(server_args)

    if cfg.disaggregation_mode == "decode":
        if cfg.disaggregation_decode_enable_radix_cache:
            if cfg.enable_hisparse:
                raise ValueError(
                    "--disaggregation-decode-enable-radix-cache is incompatible "
                    "with --enable-hisparse"
                )
            if cfg.disaggregation_transfer_backend == "fake":
                raise ValueError(
                    "--disaggregation-decode-enable-radix-cache is incompatible "
                    "with --disaggregation-transfer-backend fake"
                )
            if attn_dp_enabled_of(resolved_view(server_args)):
                logger.warning(
                    "EXPERIMENTAL: Decode radix cache with DP attention. "
                    "Requires prefix-aware DP rank routing for optimal cache hits."
                )
            declare_resolution(
                server_args,
                "handle_pd_disaggregation",
                disable_radix_cache=False,
            )
            logger.warning("EXPERIMENTAL: Radix cache is enabled for decode server")
        else:
            declare_resolution(
                server_args,
                "handle_pd_disaggregation",
                disable_radix_cache=True,
            )
            logger.warning("Radix cache is disabled for decode server")

        # Default the number of *extra* decode req_to_token slots reserved for
        # in-transfer (being-received-from-prefill) requests, on top of the
        # max_running_requests-derived pool. Large batches get none; small
        # per-worker batches reserve 2x the batch as cheap overlap headroom.
        if cfg.disaggregation_decode_extra_slots is None:
            extra_slots = 0
            if cfg.max_running_requests is not None:
                per_worker = max(1, cfg.max_running_requests // num_dp_ranks_of(cfg))
                if per_worker <= 32:
                    extra_slots = per_worker * 2
            declare_resolution(
                server_args,
                "handle_pd_disaggregation",
                disaggregation_decode_extra_slots=extra_slots,
            )

    elif cfg.disaggregation_mode == "prefill":
        if cfg.disaggregation_transfer_backend == "fake":
            if cfg.enable_pd_role_switch:
                raise ValueError("Fake prefill does not support PD role switching.")
        elif envs.SGLANG_RUST_SERVER.get():
            _alias_bootstrap_port_to_api_port(server_args)

    if cfg.disaggregation_mode in ("prefill", "decode"):
        if (
            envs.SGLANG_DISAGG_STAGING_BUFFER.get()
            and cfg.disaggregation_transfer_backend not in ("mooncake", "nixl")
        ):
            raise ValueError(
                f"SGLANG_DISAGG_STAGING_BUFFER requires "
                f"disaggregation_transfer_backend='mooncake' or 'nixl', "
                f"got '{cfg.disaggregation_transfer_backend}'."
            )

        if cfg.disaggregation_enable_kv_checksum:
            from sglang.srt.configs.model_config import is_deepseek_v4

            if is_deepseek_v4(model_config_of(server_args).hf_config):
                raise ValueError(
                    "--disaggregation-enable-kv-checksum does not support "
                    "DeepSeek-V4 yet: the checksum has no per-request state "
                    "indices for its KV pool."
                )

        # Reject features whose role-specific state is not rebuilt on a flip.
        if cfg.enable_pd_role_switch:
            view = resolved_view(server_args)
            unsupported = []
            if view.ep_size > 1:
                unsupported.append(f"expert parallelism (--ep-size {view.ep_size})")
            if view.moe_a2a_backend != "none":
                unsupported.append(
                    f"MoE all-to-all (--moe-a2a-backend {view.moe_a2a_backend})"
                )
            if view.pp_size > 1:
                unsupported.append(f"pipeline parallelism (--pp-size {view.pp_size})")
            if (
                attn_dp_enabled_of(view)
                and view.enable_dp_attention_local_control_broadcast
            ):
                unsupported.append("DP attention local control broadcast")
            if view.dcp_size > 1:
                unsupported.append(
                    f"decode context parallelism (--dcp-size {view.dcp_size})"
                )
            if view.speculative_algorithm is not None:
                unsupported.append(
                    "speculative decoding "
                    f"(--speculative-algorithm {view.speculative_algorithm})"
                )
            if unsupported:
                raise ValueError(
                    "--enable-pd-role-switch does not rebuild role-specific "
                    "state for the following features: "
                    + ", ".join(unsupported)
                    + ". Remove these options or drop --enable-pd-role-switch."
                )


def _validate_decode_admission_cap(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    cap = cfg.disaggregation_decode_admission_cap
    max_wait_ms = cfg.disaggregation_decode_admission_max_wait_ms
    if cap < 0:
        raise ValueError(
            f"--disaggregation-decode-admission-cap must be >= 0, got {cap}"
        )
    if max_wait_ms is not None:
        if cap == 0:
            raise ValueError(
                "--disaggregation-decode-admission-max-wait-ms requires "
                "--disaggregation-decode-admission-cap > 0"
            )
        if max_wait_ms < 0:
            raise ValueError(
                "--disaggregation-decode-admission-max-wait-ms must be >= 0, "
                f"got {max_wait_ms}"
            )
    if cap == 0:
        return
    if cfg.disaggregation_mode != "decode" and not (
        cfg.disaggregation_mode == "prefill" and cfg.enable_pd_role_switch
    ):
        raise ValueError(
            "--disaggregation-decode-admission-cap requires --disaggregation-mode "
            "decode (or prefill with --enable-pd-role-switch)"
        )
    if cfg.pp_size > 1:
        raise ValueError(
            "--disaggregation-decode-admission-cap does not support pipeline "
            f"parallelism (--pp-size {cfg.pp_size})"
        )
    if cfg.disaggregation_decode_host_receive_threshold < 1:
        raise ValueError(
            "--disaggregation-decode-admission-cap does not support decode host "
            "receive (--disaggregation-decode-host-receive-threshold "
            f"{cfg.disaggregation_decode_host_receive_threshold})"
        )


def _validate_deferred_decode_allocation(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    policy = cfg.disaggregation_decode_allocation_policy
    unsupported = []
    if cfg.disaggregation_mode not in ("prefill", "decode"):
        unsupported.append("aggregated serving")
    if cfg.disaggregation_transfer_backend not in ("mooncake", "nixl"):
        unsupported.append("transfer backends other than Mooncake and NIXL")
    if cfg.attn_cp_size != 1:
        unsupported.append("attention context parallelism")
    if cfg.disaggregation_mode == "decode" and cfg.pp_size != 1:
        unsupported.append("decode pipeline parallelism")
    if cfg.disaggregation_transfer_backend == "nixl" and cfg.pp_size != 1:
        unsupported.append("pipeline parallelism with NIXL")
    if cfg.decoupled_spec_role != "null":
        unsupported.append("decoupled speculation")
    if cfg.enable_pd_role_switch:
        unsupported.append("runtime PD role switching")
    if cfg.encoder_only or cfg.language_only:
        unsupported.append("encoder disaggregation")
    if cfg.enable_hisparse:
        unsupported.append("HiSparse")
    if cfg.disaggregation_decode_host_receive_threshold < 1:
        unsupported.append("decode host KV buffering")
    if cfg.disaggregation_mode == "decode" and cfg.enable_hierarchical_cache:
        unsupported.append("decode HiCache")
    if (
        cfg.disaggregation_mode == "prefill"
        and cfg.enable_hierarchical_cache
        and (
            cfg.hicache_storage_backend is not None
            or cfg.hicache_write_policy != "write_back"
        )
    ):
        unsupported.append("prefill HiCache other than L2 write_back")
    if envs.SGLANG_DISAGG_STAGING_BUFFER.get():
        unsupported.append("staging buffers")
    if envs.SGLANG_RUST_SERVER.get():
        unsupported.append("the Rust bootstrap registry")
    if unsupported:
        raise ValueError(
            f"--disaggregation-decode-allocation-policy {policy} does not "
            "yet support " + ", ".join(unsupported)
        )


def _alias_bootstrap_port_to_api_port(server_args: ServerArgs) -> None:
    """Rust-server prefill serves the KV bootstrap registry on the api listener
    itself, so the resolved bootstrap port must BE the api port — every internal
    consumer (KVManager registration, PrefillBootstrapQueue) reads the resolved
    field and agrees automatically. Decode is untouched: there the field names
    the PREFILL side's bootstrap port and must stay as the operator set it.
    A transfer backend that brings its own bootstrap server keeps the port as
    configured: that server, not the Rust registry, listens there.
    """
    # Lazy: disagg_service pulls in the disaggregation package. Its helper calls
    # disagg_service.get_kv_class, which a transfer backend registered at
    # runtime may rebind.
    from sglang.srt.managers.disagg_service import rust_server_serves_kv_bootstrap

    cfg = resolving_view(server_args)
    if not rust_server_serves_kv_bootstrap(cfg.disaggregation_transfer_backend):
        logger.info(
            "SGLANG_RUST_SERVER: transfer backend %s runs its own KV bootstrap "
            "server; keeping disaggregation_bootstrap_port %d",
            cfg.disaggregation_transfer_backend,
            cfg.disaggregation_bootstrap_port,
        )
        return
    default_port = next(
        f.default
        for f in record_fields(type(server_args))
        if f.name == "disaggregation_bootstrap_port"
    )
    if cfg.disaggregation_bootstrap_port not in (
        default_port,
        cfg.port,
    ):
        raise ValueError(
            "SGLANG_RUST_SERVER serves the PD KV bootstrap registry on the api "
            "port itself; --disaggregation-bootstrap-port "
            f"{cfg.disaggregation_bootstrap_port} conflicts with --port "
            f"{cfg.port}. Drop --disaggregation-bootstrap-port (decode "
            "nodes and the PD router must then target the prefill api port)."
        )
    if cfg.disaggregation_bootstrap_port != cfg.port:
        logger.info(
            "SGLANG_RUST_SERVER: KV bootstrap registry is served on the api "
            "port; disaggregation_bootstrap_port %d -> %d",
            cfg.disaggregation_bootstrap_port,
            cfg.port,
        )
        declare_resolution(
            server_args,
            "_alias_bootstrap_port_to_api_port",
            disaggregation_bootstrap_port=cfg.port,
        )


def _can_encoder_mount_mm_gpu_hbm(
    cfg: Any, *, allow_auto_backend: bool = False
) -> bool:
    from sglang.srt.disaggregation.encoder.effective_mode import (
        is_encoder_pull_cache_enabled,
        is_epd_pull_cache_opt_in,
    )
    from sglang.srt.mem_cache.storage.mooncake_store.mm_cache_config import (
        is_zero_segment_spec,
        parse_mm_global_cache_extra_config,
    )

    if not bool(cfg.encoder_only):
        return False
    if allow_auto_backend and cfg.encoder_transfer_backend == "auto":
        pull_possible = (
            int(cfg.tp_size or 1) == 1
            and envs.SGLANG_ENCODER_MM_RECEIVER_MODE.get() == "http"
            and is_epd_pull_cache_opt_in()
        )
    else:
        pull_possible = is_encoder_pull_cache_enabled(
            encoder_only=True,
            encoder_transfer_backend=cfg.encoder_transfer_backend,
        )
    if not pull_possible:
        return False
    raw_extra = cfg.mm_global_cache_backend_extra_config
    if raw_extra is None or not str(raw_extra).strip():
        raw_extra = envs.SGLANG_MM_GLOBAL_CACHE_BACKEND_EXTRA_CONFIG.get()
    extra = parse_mm_global_cache_extra_config(raw_extra)
    if (extra.get("protocol") or "rdma").lower() != "rdma":
        return False
    return not is_zero_segment_spec(envs.MOONCAKE_GPU_SEGMENT_SIZE.get())


def handle_mm_global_cache(server_args: Any) -> None:
    from sglang.srt.disaggregation.encoder.effective_mode import (
        is_encoder_pull_cache_enabled,
        validate_active_pull_cache_encoder_mm_store,
    )
    from sglang.srt.mem_cache.storage.mooncake_store.mm_cache_config import (
        validate_mm_global_cache_args,
    )

    cfg = resolving_view(server_args)
    if is_encoder_pull_cache_enabled(
        encoder_only=bool(cfg.encoder_only),
        encoder_transfer_backend=cfg.encoder_transfer_backend,
    ):
        validate_active_pull_cache_encoder_mm_store(cfg)
    validate_mm_global_cache_args(
        server_args,
        can_mount_gpu_hbm=_can_encoder_mount_mm_gpu_hbm(cfg, allow_auto_backend=True),
    )


def handle_encoder_disaggregation(server_args: Any):
    from sglang.srt.arg_groups.model_hook import handle_language_model_only
    from sglang.srt.arg_groups.validation_hook import validate_ib_devices
    from sglang.srt.configs.inkling2 import INKLING2_ARCHS
    from sglang.srt.configs.model_config import is_encoderless_language_only_model
    from sglang.srt.disaggregation.encoder.effective_mode import (
        EPD_MODE_MOONCAKE_PULL,
        is_encoder_pull_cache_enabled,
        resolve_consumer_epd_effective_mode,
        validate_active_pull_cache_encoder_mm_store,
    )
    from sglang.srt.managers.multimodal_processor import (
        PROCESSOR_MAPPING,
        import_processors,
    )
    from sglang.srt.mem_cache.storage.mooncake_store.mm_cache_config import (
        validate_mm_global_cache_args,
    )
    from sglang.srt.server_args import resolve_encoder_transfer_backend

    cfg = resolving_view(server_args)
    handle_language_model_only(server_args)
    if cfg.enable_prefix_mm_cache and not cfg.encoder_only:
        raise ValueError(
            "--enable-prefix-mm-cache requires --encoder-only to be enabled"
        )
    if cfg.encoder_only and cfg.language_only:
        raise ValueError("Cannot set --encoder-only and --language-only together")
    if cfg.enable_token_space_processor and (cfg.encoder_only or cfg.language_only):
        raise ValueError(
            "--enable-token-space-processor does not support encoder "
            "disaggregation (--encoder-only / --language-only) yet"
        )
    if cfg.encoder_only and not cfg.disaggregation_mode == "null":
        raise ValueError(
            "Cannot set --encoder-only and --disaggregation-mode prefill/decode together"
        )

    if cfg.language_only and len(cfg.encoder_urls) == 0:
        logger.info(
            "--language-only is set without --encoder-urls. Encoders are "
            "expected to register dynamically via the "
            "EncoderBootstrapServer."
        )

    # Resolve model architecture and effective encoder_transfer_backend BEFORE
    # validating IB devices, active pull-cache MM store, and TP restrictions.
    hf_config = model_config_of(server_args).hf_config
    model_arch = hf_config.architectures[0]
    if cfg.encoder_transfer_backend == "auto":
        declare_resolution(
            server_args,
            "_handle_encoder_disaggregation",
            encoder_transfer_backend=resolve_encoder_transfer_backend(
                cfg.encoder_transfer_backend, model_arch, cfg.tp_size
            ),
        )
        if cfg.encoder_only or cfg.language_only:
            logger.info(
                "Encoder transfer backend auto-resolved to %s for %s at TP%d.",
                cfg.encoder_transfer_backend,
                model_arch,
                cfg.tp_size,
            )

    # Validate IB devices when mooncake backend is used
    if (
        cfg.disaggregation_transfer_backend == "mooncake"
        and cfg.disaggregation_mode in ("prefill", "decode")
    ) or cfg.encoder_transfer_backend == "mooncake":
        declare_resolution(
            server_args,
            "_handle_encoder_disaggregation",
            disaggregation_ib_device=validate_ib_devices(cfg.disaggregation_ib_device),
        )

    if is_encoder_pull_cache_enabled(
        encoder_only=bool(cfg.encoder_only),
        encoder_transfer_backend=cfg.encoder_transfer_backend,
    ):
        validate_active_pull_cache_encoder_mm_store(cfg)
        if cfg.tp_size != 1:
            raise ValueError(
                "Active Mooncake pull-cache encoder (--encoder-only with "
                "effective --encoder-transfer-backend mooncake and "
                "SGLANG_EPD_PULL_CACHE=1) only supports --tp-size 1; "
                f"got --tp-size {cfg.tp_size}. Use --dp-size > 1 for multi-GPU "
                "pull-cache encoders, or set SGLANG_EPD_PULL_CACHE=0 for TP>1 "
                "legacy push."
            )
    if bool(cfg.encoder_only):
        validate_mm_global_cache_args(
            server_args,
            can_mount_gpu_hbm=_can_encoder_mount_mm_gpu_hbm(
                cfg, allow_auto_backend=False
            ),
        )
    if bool(cfg.language_only) and cfg.encoder_transfer_backend == "mooncake":
        view = resolved_view(server_args)
        dp_attn_width = max(int(view.attn_dp_size or 1), 1)
        legacy_dp_attn = bool(getattr(cfg, "enable_dp_attention", False)) and (
            int(cfg.dp_size or 1) > 1
        )
        if attn_dp_enabled_of(view) or legacy_dp_attn:
            import_processors("sglang.srt.multimodal.processors")
            proc_cls = next(
                (
                    cls
                    for arch_cls, cls in PROCESSOR_MAPPING.items()
                    if arch_cls.__name__ in hf_config.architectures
                ),
                None,
            )
            eff_mode = resolve_consumer_epd_effective_mode(
                language_only=True,
                encoder_transfer_backend=cfg.encoder_transfer_backend,
                disaggregation_mode=cfg.disaggregation_mode,
                enable_pd_role_switch=bool(cfg.enable_pd_role_switch),
                processor_or_cls=proc_cls,
                hf_config_present=(proc_cls is not None),
            )
            if eff_mode == EPD_MODE_MOONCAKE_PULL:
                eff_dp = max(dp_attn_width, int(cfg.dp_size or 1))
                raise ValueError(
                    "Mooncake EPD pull-cache is not supported with "
                    f"enable_dp_attention (dp_size={eff_dp} > 1) on "
                    "prefill/non-decode servers."
                )
    if (cfg.encoder_only or cfg.language_only) and model_arch not in [
        "Qwen2VLForConditionalGeneration",
        "Qwen3VLForConditionalGeneration",
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "InternS2PreviewForConditionalGeneration",
        "Qwen3OmniMoeForConditionalGeneration",
        "Qwen2AudioForConditionalGeneration",
        "Qwen2_5OmniForConditionalGeneration",
        "Dots3NoteForCausalLM",
        "KimiVLForConditionalGeneration",
        "KimiK25ForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
        "MiMoV2ForCausalLM",
        "Glm5NextForConditionalGeneration",
        "MiniMaxM3SparseForConditionalGeneration",
        "MuseSparkForConditionalGeneration",
        *INKLING2_ARCHS,
    ]:
        raise ValueError(
            f"Model type {model_arch} is not supported for encoder disaggregation. "
            f"Supported architectures: Qwen2VL, Qwen3VL, Qwen3.5, InternS2, "
            f"Qwen2Audio, Qwen2.5Omni, Dots3-Note, Kimi, MiMoV2, GLM5Next, MiniMax-M3, MuseSpark, "
            f"Inkling2."
        )

    if (
        is_encoderless_language_only_model([model_arch])
        and cfg.language_only
        and cfg.enable_adaptive_dispatch_to_encoder
    ):
        raise ValueError(
            f"{model_arch} language-only servers do not load local encoders; "
            "--enable-adaptive-dispatch-to-encoder is not supported."
        )
