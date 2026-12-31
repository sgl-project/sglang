# SPDX-License-Identifier: Apache-2.0
"""Server-argument resolution for the model source paths."""

from __future__ import annotations

import importlib
import logging
import os
from typing import Any, Optional

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import (
    _gguf_quantization,
    declare_resolution,
    run_post_process_pass,
)
from sglang.srt.hf_transformers import check_gguf_file
from sglang.srt.hf_transformers.mistral_utils import is_mistral_native_checkpoint
from sglang.srt.utils.common import is_remote_url
from sglang.srt.utils.runai_utils import ObjectStorageModel, is_runai_obj_uri

logger = logging.getLogger(__name__)


def handle_model_source_paths(server_args: Any):
    """Prepare metadata for model paths backed by remote object stores."""
    cfg = resolving_view(server_args)
    resolve_hf_gguf_model_path(server_args)

    seen_paths = set()
    for model_path in (
        cfg.model_path,
        cfg.tokenizer_path,
        cfg.speculative_draft_model_path,
    ):
        if (
            model_path is not None
            and model_path not in seen_paths
            and is_runai_obj_uri(model_path)
        ):
            ObjectStorageModel.download_and_get_path(model_path)
            seen_paths.add(model_path)


def resolve_hf_gguf_model_path(server_args: Any):
    """Turn a Hub reference to a .gguf into a local file path."""
    cfg = resolving_view(server_args)
    from sglang.srt.hf_transformers import resolve_hf_gguf_reference

    resolved = resolve_hf_gguf_reference(cfg.model_path, revision=cfg.revision)
    if resolved is not None:
        logger.info("Resolved GGUF %s -> %s", cfg.model_path, resolved)
        if cfg.tokenizer_path == cfg.model_path:
            declare_resolution(
                server_args,
                "_resolve_hf_gguf_model_path",
                tokenizer_path=resolved,
            )
        declare_resolution(
            server_args,
            "_resolve_hf_gguf_model_path",
            model_path=resolved,
        )

    # A speculative draft can be a .gguf too, and it is loaded by path, so it
    # needs the same Hub-reference resolution as the target.
    if cfg.speculative_draft_model_path:
        resolved_draft = resolve_hf_gguf_reference(
            cfg.speculative_draft_model_path,
            revision=cfg.speculative_draft_model_revision,
        )
        if resolved_draft is not None:
            logger.info(
                "Resolved draft GGUF %s -> %s",
                cfg.speculative_draft_model_path,
                resolved_draft,
            )
            declare_resolution(
                server_args,
                "_resolve_hf_gguf_model_path",
                speculative_draft_model_path=resolved_draft,
            )


def handle_modelscope_paths(server_args: Any):
    """Resolve model / tokenizer / speculative-draft paths from the local
    ModelScope cache when possible, falling back to snapshot_download
    for any path that is not already present on disk.

    Note: speculative_token_map is intentionally NOT handled here
    because its value uses repo_id/filename semantics rather than a
    plain repo ID.  That resolution lives in
    :func:`sglang.srt.speculative.spec_utils.load_token_map`.
    """
    cfg = resolving_view(server_args)

    ms_root = None
    ms_snapshot_download = None

    def _resolve_or_download(
        path: Optional[str],
        ignore_patterns: Optional[list] = None,
        revision: Optional[str] = None,
    ) -> Optional[str]:
        nonlocal ms_root, ms_snapshot_download
        if path is None:
            return None
        if not path or os.path.exists(path):
            return path

        if ms_snapshot_download is None:
            from modelscope.hub.snapshot_download import (
                snapshot_download as _ms_snapshot_download,
            )
            from modelscope.utils.file_utils import get_model_cache_root

            ms_snapshot_download = _ms_snapshot_download
            ms_root = get_model_cache_root()

        # Check ModelScope default cache
        cached = os.path.join(ms_root, path)
        if os.path.exists(cached):
            return cached
        # Check user-specified download dir
        if cfg.download_dir:
            alt = os.path.join(cfg.download_dir, path)
            if os.path.exists(alt):
                return alt

        # Cache miss — download from ModelScope hub
        return ms_snapshot_download(
            path,
            cache_dir=cfg.download_dir,
            revision=revision,
            **({"ignore_patterns": ignore_patterns} if ignore_patterns else {}),
        )

    declare_resolution(
        server_args,
        "_handle_modelscope_paths",
        model_path=_resolve_or_download(cfg.model_path, revision=cfg.revision),
    )
    declare_resolution(
        server_args,
        "_handle_modelscope_paths",
        tokenizer_path=_resolve_or_download(
            cfg.tokenizer_path,
            ignore_patterns=["*.bin", "*.safetensors"],
            revision=cfg.revision,
        ),
    )
    if cfg.speculative_draft_model_path:
        declare_resolution(
            server_args,
            "_handle_modelscope_paths",
            speculative_draft_model_path=_resolve_or_download(
                cfg.speculative_draft_model_path,
                revision=cfg.speculative_draft_model_revision or "main",
            ),
        )


def load_format_forced_by_path(model_path: Any) -> Optional[str]:
    """The load format forced by ``model_path``, if any."""
    if model_path is None:
        return None
    if is_runai_obj_uri(model_path):
        return "runai_streamer"
    if is_remote_url(model_path):
        return "remote"
    return None


def handle_load_format(server_args: Any):
    # The quantization side of the gguf coupling moved to the pipeline
    # (arg_groups/overrides.py: _gguf_quantization); load_format itself is
    # genuine config (runtime user updates write it) and stays imperative.
    cfg = resolving_view(server_args)

    run_post_process_pass(server_args, _gguf_quantization)
    if (cfg.load_format == "auto" or cfg.load_format == "gguf") and check_gguf_file(
        cfg.model_path
    ):
        declare_resolution(
            server_args,
            "_handle_load_format",
            load_format="gguf",
        )

    if cfg.load_format == "auto" and is_mistral_native_format(server_args):
        declare_resolution(
            server_args,
            "_handle_load_format",
            load_format="mistral",
        )
        logger.info(
            "Detected Mistral native format checkpoint, setting load_format='mistral'"
        )

    forced = load_format_forced_by_path(cfg.model_path)
    if forced is not None:
        declare_resolution(
            server_args,
            "_handle_load_format",
            load_format=forced,
        )

    # The draft inherits the target's load format unless it has its own; an
    # HF-layout draft for a Mistral-native target must not look for consolidated files.
    if (
        cfg.speculative_draft_model_path is not None
        and cfg.speculative_draft_load_format is None
        and cfg.load_format == "mistral"
        and not is_runai_obj_uri(cfg.speculative_draft_model_path)
        and not is_mistral_native_checkpoint(
            cfg.speculative_draft_model_path, cfg.speculative_draft_model_revision
        )
    ):
        declare_resolution(
            server_args,
            "_handle_load_format",
            speculative_draft_load_format="auto",
        )

    if (
        cfg.speculative_draft_model_path is not None
        and is_runai_obj_uri(cfg.speculative_draft_model_path)
        and cfg.speculative_draft_load_format is None
    ):
        declare_resolution(
            server_args,
            "_handle_load_format",
            speculative_draft_load_format="runai_streamer",
        )

    if cfg.custom_weight_loader is None:
        declare_resolution(server_args, "_handle_load_format", custom_weight_loader=[])

    if cfg.load_format == "remote_instance":
        if cfg.remote_instance_weight_loader_backend != "modelexpress" and (
            cfg.remote_instance_weight_loader_seed_instance_ip is None
            or cfg.remote_instance_weight_loader_seed_instance_service_port is None
        ):
            logger.warning(
                "Fallback load_format to 'auto' due to incomplete remote instance weight loader settings."
            )
            declare_resolution(
                server_args,
                "_handle_load_format",
                load_format="auto",
            )
        elif (
            cfg.remote_instance_weight_loader_send_weights_group_ports is None
            and cfg.remote_instance_weight_loader_backend == "nccl"
        ):
            logger.warning(
                "Fallback load_format to 'auto' due to incomplete remote instance weight loader NCCL group ports settings."
            )
            declare_resolution(
                server_args,
                "_handle_load_format",
                load_format="auto",
            )
        elif (
            cfg.remote_instance_weight_loader_backend == "transfer_engine"
            and not validate_transfer_engine(server_args)
        ):
            logger.warning(
                "Fallback load_format to 'auto' due to 'transfer_engine' backend is not supported."
            )
            declare_resolution(
                server_args,
                "_handle_load_format",
                load_format="auto",
            )

    # Check whether TransferEngine can be used when users want to start seed service that supports TransferEngine backend.
    if cfg.remote_instance_weight_loader_start_seed_via_transfer_engine:
        declare_resolution(
            server_args,
            "_handle_load_format",
            remote_instance_weight_loader_start_seed_via_transfer_engine=validate_transfer_engine(
                server_args
            ),
        )

    if cfg.remote_instance_weight_loader_start_seed_via_nixl:
        _assert_nixl_seed_usable(cfg)

    if cfg.remote_instance_weight_loader_start_seed_via_mori:
        _assert_mori_seed_usable(cfg)

    # "ipc_cache" is an internal-only load format: ModelRunner sets it
    # automatically when the weight cache is enabled, and it is not a public
    # --load-format choice. Setting it directly is always wrong (no daemon is
    # launched, and fallback_load_format inherits a nonsensical format), so
    # reject it and point at the knob (defense-in-depth; the CLI already
    # rejects it via LOAD_FORMAT_CHOICES).
    if cfg.load_format == "ipc_cache":
        raise ValueError(
            "load_format='ipc_cache' is an internal-only format and must not "
            "be set directly. Enable the weight cache via --weight-cache-mode "
            "client (connect to an existing daemon) or daemon (launch one); "
            "that selects IPC loading automatically."
        )

    if cfg.weight_cache_mode != "off":
        from sglang.srt.weight_cache.protocol import weight_cache_incompatibility

        reason = weight_cache_incompatibility(
            speculative_algorithm=cfg.speculative_algorithm,
            elastic_ep_backend=cfg.elastic_ep_backend,
            enable_eplb=bool(cfg.enable_eplb),
        )
        if reason is not None:
            raise ValueError(reason)


def validate_transfer_engine(server_args: Any):
    cfg = resolving_view(server_args)
    try:
        mooncake_available = importlib.util.find_spec("mooncake.engine") is not None
    except (ModuleNotFoundError, ValueError):
        mooncake_available = False
    if not mooncake_available:
        logger.warning(
            "Failed to import mooncake.engine. Does not support using TransferEngine as remote instance weight loader backend."
        )
        return False
    elif cfg.enable_memory_saver:
        logger.warning(
            "Memory saver is enabled, which is not compatible with TransferEngine. Does not support using TransferEngine as remote instance weight loader backend."
        )
        return False
    else:
        return True


def _assert_mori_seed_usable(cfg: Any) -> None:
    flag = "--remote-instance-weight-loader-start-seed-via-mori"
    if (
        cfg.remote_instance_weight_loader_start_seed_via_transfer_engine
        or cfg.remote_instance_weight_loader_start_seed_via_nixl
    ):
        raise ValueError(
            f"{flag} publishes the weights for MoRI only; set one seed transport"
        )
    backend = cfg.remote_instance_weight_loader_backend
    if cfg.load_format == "remote_instance" and backend in (
        "transfer_engine",
        "modelexpress",
    ):
        # the loader registers and publishes the weights over its own transport
        raise ValueError(f"{flag} cannot seed weights loaded over {backend}")
    if importlib.util.find_spec("mori") is None:
        raise ValueError(f"{flag} needs the mori package")
    if cfg.enable_memory_saver:
        raise ValueError(
            f"{flag} cannot run with --enable-memory-saver: it releases the registered weights"
        )


def _assert_nixl_seed_usable(cfg: Any) -> None:
    if cfg.remote_instance_weight_loader_start_seed_via_transfer_engine:
        raise ValueError(
            "--remote-instance-weight-loader-start-seed-via-nixl and "
            "--remote-instance-weight-loader-start-seed-via-transfer-engine each publish the weights for one "
            "transport; set only one"
        )
    if importlib.util.find_spec("nixl") is None:
        raise ValueError(
            "--remote-instance-weight-loader-start-seed-via-nixl needs the nixl package"
        )
    if cfg.enable_memory_saver:
        raise ValueError(
            "--remote-instance-weight-loader-start-seed-via-nixl cannot run with --enable-memory-saver: "
            "the memory saver releases the weight memory NIXL registered"
        )


def is_mistral_native_format(server_args: Any) -> bool:
    cfg = resolving_view(server_args)
    return is_mistral_native_checkpoint(cfg.model_path, cfg.revision)
