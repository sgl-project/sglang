# SPDX-License-Identifier: Apache-2.0
"""Weight Cache Daemon — a persistent process that holds post-quantized,
TP-sharded model weights in GPU memory and serves them via pluggable transport backends.

Each GPU runs one daemon process for its TP rank. The daemon:
1. Loads model weights from disk (full pipeline: disk → TP shard → quantize)
2. Describes the loaded model for engines (weight_cache/load_diff.py): every
   tensor it holds as a view of a storage, every plain value that loading
   changed, and the expert map it placed its experts by; and exports the
   storages through the selected transport
   (--weight-cache-transport): CUDA IPC handles (torch_ipc), or CUDA VMM
   allocations shared as file descriptors (vmm_fd)
3. Serves the description and transport entries over a Unix socket to
   requesting engine processes
4. Validates the protocol version and serves only an engine whose LoadSpec
   equals its own

Usage:
    # Single-node: launch all TP rank daemons with a single command:
    python -m sglang.srt.weight_cache.daemon \
        --model-path /path/to/model --tp-size 4 \
        --load-format auto --dtype auto --quantization fp8

    # Multi-node: run on each node with --nnodes and --node-rank:
    # Node 0:
    python -m sglang.srt.weight_cache.daemon \
        --model-path /path/to/model --tp-size 16 \
        --nnodes 2 --node-rank 0 \
        --dist-init-method tcp://node0-ip:29500

    # Node 1:
    python -m sglang.srt.weight_cache.daemon \
        --model-path /path/to/model --tp-size 16 \
        --nnodes 2 --node-rank 1 \
        --dist-init-method tcp://node0-ip:29500

    # Or launch a single daemon for a specific rank:
    python -m sglang.srt.weight_cache.daemon \
        --model-path /path/to/model \
        --gpu-id 0 --tp-size 4 --tp-rank 0 \
        --dist-init-method tcp://127.0.0.1:29500
"""

import argparse
import contextlib
import dataclasses
import datetime
import gc
import logging
import multiprocessing
import os
import pickle
import selectors
import signal
import socket
import time
import uuid
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_exec,
    get_model,
    get_parallel,
    get_spec,
    publish,
    spawn_world_rank,
)

from .protocol import (
    PROTOCOL_VERSION,
    ProtocolVersionError,
    check_ipc_quant_support,
    check_protocol_version,
    cleanup_stale_daemon_files,
    compute_global_rank,
    compute_local_gpu_id,
    get_ready_path,
    get_socket_path,
    post_load_packings,
    recv_msg,
    resolve_cache_quantization,
    send_msg,
)
from .hotswap import IngestWorker
from .transport import (
    TORCH_IPC_BACKEND,
    VMM_FD_BACKEND,
    TorchIpcTransport,
    VmmAllocationPool,
    VmmFdTransport,
    create_daemon_transport_backend,
    resolve_daemon_transport,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.server_args import ServerArgs

# Per-connection timeout for the serial serve loop. A client exchange is tiny
# (a config dict + IPC handle metadata), so this generous bound never trips a
# healthy client, yet guarantees one hung/dead peer can't stall the other
# engine ranks indefinitely.
CLIENT_CONNECTION_TIMEOUT = 30.0

# Arbitrary bound on _collect_garbage()'s passes; GLM-5.3-Flash needs three,
# the last of which finds nothing.
_MAX_GC_PASSES = 8


def _collect_garbage() -> None:
    """Run the cycle collector until a pass finds nothing to free, at most
    _MAX_GC_PASSES times.

    One pass cannot free a parameter that a view in the same garbage still
    references: torch keeps such a parameter, and everything it refers to,
    alive for that pass. If one of those refers back to it, e.g. a
    weight_loader bound to its layer, only a later pass frees it, and that
    pass can leave another such parameter for the next one. GLM-5.3-Flash
    keeps such a view of every qkv_conv1d.weight.
    """
    for _ in range(_MAX_GC_PASSES):
        found = gc.collect()
        if not found:
            return
    logger.warning(
        "[weight_cache] %d garbage collections still found %d unreachable "
        "objects in the last one; more garbage may need another collection.",
        _MAX_GC_PASSES,
        found,
    )


# The formats that read the checkpoint itself. Others hold weights a writer
# already processed (presharded, sharded_state, remote, ...), under its own
# expert placement and packing, or none at all (dummy): no engine can check
# those against its own load.
_CHECKPOINT_LOAD_FORMATS = frozenset({"auto", "pt", "safetensors", "fastsafetensors"})


def check_daemon_load_format(load_format) -> None:
    """Refuse a --load-format whose weights the daemon cannot vouch for: one
    outside the formats that read the checkpoint, npcache (a cache of it that may
    be stale), or a loader that is not a built-in format at all."""
    if not isinstance(load_format, str):  # LoadFormat is a str enum
        raise ValueError(
            "The weight cache daemon serves only built-in load formats that read "
            f"the checkpoint, not {load_format!r}."
        )
    name = str(getattr(load_format, "value", load_format)).lower()
    if name not in _CHECKPOINT_LOAD_FORMATS:
        raise ValueError(
            f"The weight cache daemon does not serve --load-format {name}: it "
            "serves weights it loads from the checkpoint "
            f"({', '.join(sorted(_CHECKPOINT_LOAD_FORMATS))}), whose processing "
            "every engine reproduces."
        )


@dataclasses.dataclass
class WeightCacheDaemonArgs:
    """Daemon-private worker identity and standalone launcher controls.

    ``gpu_id``, ``tp_rank``, ``pp_rank``, and ``dist_init_method`` identify a
    worker after the shared server configuration has been resolved. ``timeout``
    and ``force`` apply only when this entrypoint launches and monitors a local
    daemon group. None has a corresponding ServerArgs field with these
    per-worker semantics.
    """

    gpu_id: Optional[int] = None
    tp_rank: Optional[int] = None
    pp_rank: int = 0
    dist_init_method: Optional[str] = None
    timeout: int = 1800
    force: bool = False

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--gpu-id",
            type=int,
            default=None,
            help="GPU device ID for a single daemon. If omitted, launches all local ranks.",
        )
        parser.add_argument(
            "--tp-rank",
            type=int,
            default=None,
            help="TP rank for a single daemon. If omitted, launches all local ranks.",
        )
        parser.add_argument("--pp-rank", type=int, default=0)
        parser.add_argument(
            "--dist-init-method",
            default=None,
            help="Daemon distributed init method (for example tcp://host:29500).",
        )
        parser.add_argument("--timeout", type=int, default=1800)
        parser.add_argument("--force", action="store_true")

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> "WeightCacheDaemonArgs":
        return cls(
            gpu_id=args.gpu_id,
            tp_rank=args.tp_rank,
            pp_rank=args.pp_rank,
            dist_init_method=args.dist_init_method,
            timeout=args.timeout,
            force=args.force,
        )


def _builds_host_ple_table(model_config: "ModelConfig") -> bool:
    """Whether the engine would build Qwen4-Exp's PLE table in host memory.

    The weight cache does not carry it. A config without PLE layers builds none.
    Only the class the model resolves to counts: one built on the native Qwen4-Exp
    implementation builds the table, under whatever name it is registered; an
    external class registered under the Qwen4-Exp name does not.
    """
    if not get_exec().offload.ple_offload_embedding or not getattr(
        model_config.hf_text_config, "ple_layer_ids", None
    ):
        return False
    from sglang.srt.model_loader.utils import get_model_architecture
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    model_cls, _ = get_model_architecture(model_config)
    return issubclass(model_cls, Qwen4ExpForConditionalGeneration)


class WeightCacheDaemon:
    """Persistent GPU weight cache for a single TP rank.

    Holds the complete post-quantization state_dict in GPU memory and
    serves it to engine processes over a Unix socket, through the selected
    transport: CUDA IPC handles (torch_ipc) or CUDA VMM allocations passed as
    file descriptors (vmm_fd).
    """

    def __init__(
        self,
        server_args: "ServerArgs",
        gpu_id: int,
        tp_rank: int,
        pp_rank: int,
        dist_init_method: Optional[str] = None,
    ):
        self.server_args = server_args
        cfg = resolving_view(server_args)
        self.model_path = cfg.model_path
        self._initial_model_realpath = os.path.realpath(cfg.model_path)
        self.gpu_id = gpu_id
        self.tp_size = cfg.tp_size
        self.tp_rank = tp_rank
        self.pp_size = cfg.pp_size
        self.pp_rank = pp_rank
        self.moe_a2a_backend = cfg.moe_a2a_backend
        self.deepep_mode = cfg.deepep_mode
        self.load_format = cfg.load_format
        self.model_loader_extra_config = cfg.model_loader_extra_config
        self.dist_init_method = dist_init_method
        self.transport_requested = cfg.weight_cache_transport
        self.transport_name = resolve_daemon_transport(cfg.weight_cache_transport)

        device_uuid = current_platform.get_device_uuid(gpu_id)
        self.device_uuid = device_uuid
        self.socket_path = get_socket_path(device_uuid)
        self.ready_path = get_ready_path(device_uuid)

        self.model = None
        self._models: list = []
        self.config: Optional[Dict[str, Any]] = None  # target LoadSpec, as a dict
        self._configs_by_role: Dict[str, Dict[str, Any]] = {}
        self.preloaded_weights_bytes = 0
        self._preloaded_bytes_by_tag: Dict[str, int] = {}
        self.transport_backend = None
        self._transport_backends: list = []
        # What this daemon published (snapshot loader's owner flow): its staged
        # manifests and the transports serving them, and how its kernels re-laid
        # weights out, which an engine compares with its own.
        self.registry = None
        self.packings: Dict[str, str] = {}
        self._packings_by_tag: Dict[str, Dict[str, str]] = {}
        self.allocation_pool: Optional[VmmAllocationPool] = None
        self.daemon_instance_id: str = uuid.uuid4().hex
        self._selector: Optional[selectors.BaseSelector] = None
        self._ingest_worker: Optional[IngestWorker] = None
        self._ingest_futures: Dict[str, Any] = {}
        self._reload_fn: Optional[Any] = None
        self._reload_ctx_by_role: Dict[str, Dict[str, Any]] = {}
        # Tier 1 cross-parallelism: tag -> (version, checkpoint_id, role,
        # composite_manifest_bytes, snapshot_manifest_bytes)
        self._composite_by_tag: Dict[str, Tuple[str, str, str, bytes, bytes]] = {}

    def _init_distributed(self, server_args, model_config):
        """Initialize the distributed backend required for model loading.

        Uses the same world_size/rank formula as the engine:
            world_size = tp_size * pp_size
            rank = tp_size * pp_rank + tp_rank
        """
        from sglang.srt.distributed.parallel_state import (
            init_distributed_environment,
            initialize_model_parallel,
            model_parallel_is_initialized,
        )

        if model_parallel_is_initialized():
            logger.info(
                f"[WeightCacheDaemon gpu={self.gpu_id}] "
                f"Distributed already initialized, skipping"
            )
            return

        # Initialize distributed environment
        import torch.distributed as dist

        if not dist.is_initialized():
            if self.dist_init_method is None:
                # Fallback: auto-assign a port. This only works for single-process.
                import socket as sock_mod

                with sock_mod.socket(sock_mod.AF_INET, sock_mod.SOCK_STREAM) as s:
                    s.bind(("127.0.0.1", 0))
                    free_port = s.getsockname()[1]
                self.dist_init_method = f"tcp://127.0.0.1:{free_port}"

            init_distributed_environment(
                world_size=self.tp_size * self.pp_size,
                rank=compute_global_rank(self.tp_size, self.pp_rank, self.tp_rank),
                distributed_init_method=self.dist_init_method,
                local_rank=self.gpu_id,
                backend=current_platform.get_torch_distributed_backend_str(),
                moe_a2a_backend=self.moe_a2a_backend,
            )

        initialize_model_parallel()

        # Initialize DP attention state (required by some models like Qwen3 MoE)
        from sglang.srt.layers.dp_attention import (
            init_dp_gathered_buffer,
            initialize_dp_attention,
        )

        initialize_dp_attention(server_args)
        init_dp_gathered_buffer(model_config)

        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
            f"Distributed backend initialized (tp_size={self.tp_size}, "
            f"pp_size={self.pp_size}, "
            f"world_size={self.tp_size * self.pp_size})"
        )

    def load(self):
        """Full loading pipeline: disk → TP shard → quantize → export IPC handles."""
        # Zero-copy IPC weight sharing requires a platform whose tensors can be
        # exported through multiprocessing reduction: CUDA-alike platforms
        # (CUDA / ROCm) via _share_cuda_, and NPU via native torch_npu reduction.
        # Fail loud here instead of dying deep inside the export with an opaque
        # error on anything else.
        if not current_platform.is_cuda_alike() and not current_platform.is_npu():
            raise RuntimeError(
                f"[WeightCacheDaemon] the weight cache daemon requires an "
                f"IPC-capable platform (CUDA, ROCm, or NPU/Ascend) for zero-copy "
                f"weight sharing, but the active platform device type is "
                f"{current_platform.device_type!r}. Disable the weight cache "
                f"(--weight-cache-mode off)."
            )
        # expandable_segments makes torch's caching allocator hand out memory
        # that cannot be exported via _share_cuda_, so the IPC export below would
        # die mid-way with an opaque CUDA error. Fail fast with an actionable
        # message before loading. vmm_fd copies the weights into
        # allocations of its own, so it works with either allocator setting.
        current_platform.set_device(current_platform.get_device(self.gpu_id))
        # Pick the transport before loading, so an unusable one fails fast.
        self.transport_name, self.transport_backend = create_daemon_transport_backend(
            self.transport_name, self.gpu_id, requested=self.transport_requested
        )
        self._transport_backends = (
            [self.transport_backend] if self.transport_backend is not None else []
        )
        if self.transport_name == TORCH_IPC_BACKEND:
            self._assert_ipc_compatible_allocator()

        # Reduce thread contention during multi-process loading
        torch.set_num_threads(1)

        # Lazy imports to avoid circular dependencies and speed up startup
        from sglang.srt.configs.device_config import DeviceConfig
        from sglang.srt.configs.model_config import ModelConfig

        server_args = self.server_args
        publish(
            server_args,
            role="weight_cache_daemon",
            ranks=SpawnRanks(
                world_rank=spawn_world_rank(
                    server_args, tp_rank=self.tp_rank, pp_rank=self.pp_rank
                ),
                gpu_id=self.gpu_id,
            ),
        )

        from sglang.srt.layers.moe import initialize_moe_config
        from sglang.srt.layers.moe.utils import has_moe_layers
        from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
        from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
        from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            prepare_model_config_for_construction,
            reserve_rope_cache_for_long_sequences,
        )

        from .config import build_load_spec, path_checkpoint_id
        from .draft import plan_draft

        # Validate speculative decoding setup before loading any weights.
        draft_plan = plan_draft(server_args)

        # Initialize distributed backend for model loading
        # (must be done after server_args and model_config are available)
        # Build model config first, then init distributed. Build it from the
        # same server args as the engine, so both hash the same HF config.
        model_config = ModelConfig.from_server_args(server_args)
        if current_platform.device_type == "cuda":
            # As ModelRunner.load_model does before the engine identifies the
            # model: below SM80 it serves FP16.
            from sglang.srt.model_executor.model_runner_components.load_model_utils import (
                maybe_downgrade_dtype_for_legacy_gpu,
            )

            maybe_downgrade_dtype_for_legacy_gpu(model_config=model_config)

        # Resolve the kernel backends as the engine's scheduler does: MoE flags
        # are initialized only when the target model has MoE layers, and GEMM
        # backends decide post-processing and LoadSpec.
        if has_moe_layers(model_config.hf_text_config):
            initialize_moe_config()
        initialize_fp8_gemm_config()
        initialize_fp4_gemm_config()
        initialize_bf16_gemm_config()

        quant_method, quant_config = resolve_cache_quantization(model_config)

        # Refuse unsupported quant methods before creating distributed groups
        # or touching model weights.
        check_ipc_quant_support(quant_method, quant_config, where="daemon")
        # Elastic EP moves an engine rank's expert shard when it recovers or
        # joins, and rearms EPLB rebalancing: this daemon holds one shard.
        if get_exec().moe.elastic_ep_backend is not None:
            raise ValueError(
                "The weight cache daemon does not support elastic EP "
                "(--elastic-ep-backend): a recovering or joining engine rank "
                "serves another expert shard than this daemon holds."
            )
        check_daemon_load_format(self.load_format)
        draft_load_format = get_spec().speculative_draft_load_format
        if draft_plan is not None and draft_load_format is not None:
            check_daemon_load_format(draft_load_format)

        # The initialized groups are the authority for rank identity. This
        # avoids maintaining a second copy of the model-parallel hierarchy.
        self._init_distributed(server_args, model_config)
        self._initialize_eplb_expert_location_metadata(model_config)
        # Write the launch settings into the HF config as the engine does, before
        # both identify the model.
        prepare_model_config_for_construction(
            model_config, is_draft_worker=False, device=current_platform.device_type
        )
        if _builds_host_ple_table(model_config):
            raise ValueError(
                "--ple-offload-embedding keeps the PLE table in host memory, "
                "which the weight cache does not carry"
            )
        # Describe the weights before loading them. Loading may mutate
        # hf_config.quantization_config (e.g. via process_weights_after_loading),
        # which would produce a different hash than what the engine computes
        # from the original config.
        device_config = DeviceConfig(current_platform.device_type, self.gpu_id)
        self.load_spec = build_load_spec(
            model_config,
            checkpoint_id=path_checkpoint_id(role="target"),
            device=device_config.device,
        )
        self.config = msgspec.to_builtins(self.load_spec)
        self._configs_by_role["target"] = self.config

        from .daemon_loader import CacheDaemonLoader, DaemonRegistry
        from .snapshot_loader import (
            pre_load_check,
            resolve_load_group,
            snapshot_settings,
            snapshot_support,
        )

        # A load the snapshot policy refuses cannot be served: fail before
        # reading the checkpoint.
        refusal = snapshot_support(
            self.load_spec, settings=snapshot_settings(model_config)
        )
        if refusal is not None:
            raise ValueError(f"[WeightCacheDaemon] Cannot serve this load: {refusal}")

        # Prepare and validate the draft model configuration up front too, so
        # an unsupported draft fails before reading the target checkpoint.
        draft_layout = None
        draft_model_config = None
        draft_load_spec = None
        if draft_plan is not None:
            draft_layout = draft_plan.layout(server_args, model_config)
            draft_fmt_ctx = (
                get_model().override(load_format=draft_load_format)
                if draft_load_format is not None
                else contextlib.nullcontext()
            )
            with draft_plan.scope(draft_layout), draft_fmt_ctx:
                draft_model_config = ModelConfig.from_server_args(
                    server_args,
                    model_path=get_spec().speculative_draft_model_path,
                    model_revision=get_spec().speculative_draft_model_revision,
                    is_draft_model=True,
                    context_length=model_config.context_len,
                )
                if current_platform.device_type == "cuda":
                    maybe_downgrade_dtype_for_legacy_gpu(
                        model_config=draft_model_config
                    )
                draft_qmethod, draft_qcfg = resolve_cache_quantization(
                    draft_model_config
                )
                check_ipc_quant_support(draft_qmethod, draft_qcfg, where="daemon")
                prepare_model_config_for_construction(
                    draft_model_config,
                    is_draft_worker=True,
                    device=current_platform.device_type,
                )
                draft_load_spec = build_load_spec(
                    draft_model_config,
                    checkpoint_id=path_checkpoint_id(role="draft"),
                    device=device_config.device,
                )
                draft_refusal = snapshot_support(
                    draft_load_spec,
                    settings=snapshot_settings(draft_model_config),
                )
                if draft_refusal is not None:
                    raise ValueError(
                        f"[WeightCacheDaemon] Cannot serve draft model: {draft_refusal}"
                    )
                self._configs_by_role["draft"] = msgspec.to_builtins(draft_load_spec)

        current_platform.empty_cache()
        memory_before_load = torch.cuda.memory_reserved(self.gpu_id)

        # The snapshot loader's owner flow: every daemon of the load votes, loads
        # from the checkpoint (recording the model as built), exports and attests
        # it, and publishes it through its transport; a version is visible only
        # once every rank published it.
        load_config = LoadConfig(
            load_format=self.load_format,
            fallback_load_format=self.load_format,
            download_dir=get_model().download_dir,
            model_loader_extra_config=self.model_loader_extra_config,
            tp_rank=self.tp_rank,
        )
        if self.transport_name == VMM_FD_BACKEND and self.allocation_pool is None:
            self.allocation_pool = VmmAllocationPool()
        self.registry = DaemonRegistry(
            on_stage=self._on_registry_stage,
            on_withdraw=self._on_registry_withdraw,
        )
        owner = CacheDaemonLoader(load_config, owner=True, registry=self.registry)
        group = resolve_load_group(load_config.load_group)

        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
            f"Loading model from disk: {self.model_path}"
        )
        tic = time.perf_counter()
        pre_load_check(
            loader=owner,
            model_config=model_config,
            checkpoint_id=path_checkpoint_id(role="target"),
            device_config=device_config,
            group=group,
        )
        self.model = owner.load_model(
            model_config=model_config, device_config=device_config
        )
        self._models = [self.model]
        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
            f"Model loaded from disk in {time.perf_counter() - tic:.2f}s"
        )

        # Every post-processing kernel retires before readers map the memory.
        current_platform.synchronize()
        current_platform.empty_cache()
        target_tag = (
            owner._prepared_spec.digest()
            if owner._prepared_spec is not None
            else self.load_spec.digest()
        )
        self.preloaded_weights_bytes = max(
            0, torch.cuda.memory_reserved(self.gpu_id) - memory_before_load
        )
        self._preloaded_bytes_by_tag[target_tag] = self.preloaded_weights_bytes
        self.packings = post_load_packings(self.model)
        self._packings_by_tag[target_tag] = self.packings
        owner.answer_fields_bytes = len(
            pickle.dumps(self._answer_fields(target_tag), pickle.HIGHEST_PROTOCOL)
        )
        exported = owner.export_snapshot(model=self.model)

        # Optional draft load: mirror the engine's post-target RoPE expansion so
        # shared rotary caches in _ROPE_DICT match what the engine's draft
        # skeleton sees when it constructs after the target.
        draft_owner = None
        draft_exported = None
        draft_tag = None
        draft_mem_delta = 0
        if draft_plan is not None:
            assert draft_model_config is not None and draft_load_spec is not None
            reserve_rope_cache_for_long_sequences(self.model, model_config)
            draft_fmt = draft_load_format or self.load_format
            draft_fmt_ctx = (
                get_model().override(load_format=draft_load_format)
                if draft_load_format is not None
                else contextlib.nullcontext()
            )
            current_platform.empty_cache()
            memory_before_draft = torch.cuda.memory_reserved(self.gpu_id)
            with draft_plan.scope(draft_layout), draft_fmt_ctx:
                draft_load_config = LoadConfig(
                    load_format=draft_fmt,
                    fallback_load_format=draft_fmt,
                    download_dir=get_model().download_dir,
                    model_loader_extra_config=self.model_loader_extra_config,
                    tp_rank=get_parallel().tp_rank,
                )
                draft_owner = CacheDaemonLoader(
                    draft_load_config, owner=True, registry=self.registry
                )
                logger.info(
                    f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
                    f"Loading draft model from disk: {draft_model_config.model_path}"
                )
                tic_draft = time.perf_counter()
                pre_load_check(
                    loader=draft_owner,
                    model_config=draft_model_config,
                    checkpoint_id=path_checkpoint_id(role="draft"),
                    device_config=device_config,
                    group=group,
                )
                draft_model = draft_owner.load_model(
                    model_config=draft_model_config, device_config=device_config
                )
                self._models.append(draft_model)
                logger.info(
                    f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
                    f"Draft model loaded from disk in {time.perf_counter() - tic_draft:.2f}s"
                )
                current_platform.synchronize()
                current_platform.empty_cache()
                draft_tag = (
                    draft_owner._prepared_spec.digest()
                    if draft_owner._prepared_spec is not None
                    else draft_load_spec.digest()
                )
                draft_mem_delta = max(
                    0, torch.cuda.memory_reserved(self.gpu_id) - memory_before_draft
                )
                self._preloaded_bytes_by_tag[draft_tag] = draft_mem_delta
                self._packings_by_tag[draft_tag] = post_load_packings(draft_model)
                draft_owner.answer_fields_bytes = len(
                    pickle.dumps(
                        self._answer_fields(draft_tag), pickle.HIGHEST_PROTOCOL
                    )
                )
                draft_exported = draft_owner.export_snapshot(model=draft_model)
                # Drop the local reference before _release_model() so vmm_fd
                # packing does not keep a second copy of the draft weights live.
                del draft_model

        routed_index = None
        target_composite = None
        draft_transport_backend = None
        if (
            exported.error is None
            and self.model is not None
            and owner._prepared_spec is not None
            and not owner._prepared_spec.quant_method
        ):
            target_composite = self._build_composite_manifest(
                model=self.model,
                storages=exported.storages,
                spec=owner._prepared_spec,
                source_id=target_tag,
            )
        if self.transport_name == VMM_FD_BACKEND:
            # Classify routed MoE expert storages BEFORE _release_model() so
            # plan_vmm_pack isolates "static" and "moe_routed" VMM allocations
            # for Phase 2 dynamic EPLB copy-on-write rebalancing.
            from .eplb_hotswap import classify_routed_expert_storages

            if exported.error is None and self.model is not None:
                routed_index = classify_routed_expert_storages(
                    self.model, exported.storages
                )
            # Packing consumes the exported storages: nothing else may keep
            # the originals alive next to their packed copies.
            self._release_model()
            if routed_index is not None:
                _roles = routed_index.storage_roles

                class _RoleIsolatedVmmTransport(VmmFdTransport):
                    def publish(self, *, storages, metas=None, **_kw):
                        return super().publish(
                            storages=storages,
                            metas=metas,
                            storage_roles=_roles,
                        )

                transport = _RoleIsolatedVmmTransport(backend=self.transport_backend)
            else:
                transport = VmmFdTransport(backend=self.transport_backend)
            if draft_owner is not None:
                _, draft_transport_backend = create_daemon_transport_backend(
                    self.transport_name, self.gpu_id, requested=self.transport_requested
                )
                self._transport_backends.append(draft_transport_backend)
                draft_transport = VmmFdTransport(backend=draft_transport_backend)
            else:
                draft_transport = None
        else:
            transport = TorchIpcTransport()
            draft_transport = TorchIpcTransport() if draft_owner is not None else None

        # Snapshot prepared specs & non-parameter constructor buffers (e.g. RoPE
        # cos_sin_cache) BEFORE publish_snapshot() consumes exported storages.
        target_spec = owner._prepared_spec
        draft_spec = draft_owner._prepared_spec if draft_owner is not None else None
        target_preserved_buffers = (
            self._snapshot_non_param_storages(exported)
            if self.transport_name == VMM_FD_BACKEND
            else {}
        )
        draft_preserved_buffers = (
            self._snapshot_non_param_storages(draft_exported)
            if (self.transport_name == VMM_FD_BACKEND and draft_exported is not None)
            else {}
        )

        manifest = owner.publish_snapshot(
            exported=exported, transport=transport, group=group
        )
        del exported
        if target_composite is not None and target_spec is not None:
            self._register_composite_manifest(
                tag=target_tag,
                spec=target_spec,
                manifest=manifest,
                composite=target_composite,
            )
        if draft_owner is not None and draft_exported is not None:
            assert draft_transport is not None and draft_tag is not None
            draft_manifest = draft_owner.publish_snapshot(
                exported=draft_exported, transport=draft_transport, group=group
            )
            del draft_exported
            if self.transport_name == VMM_FD_BACKEND:
                assert draft_transport_backend is not None
                current_platform.empty_cache()
                self._preloaded_bytes_by_tag[draft_tag] = (
                    draft_transport_backend.exported_bytes
                )
            logger.info(
                f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
                f"Published draft version {draft_manifest.version[:12]}: "
                f"{len(draft_manifest.storages)} storages "
                f"(transport={self.transport_name}, "
                f"preloaded_weights_bytes={self._preloaded_bytes_by_tag[draft_tag]})."
            )
        if self.registry is not None and target_spec is not None:
            from .cross_parallel import is_tier0_pure_replica_dp_eligible
            from .snapshot_loader import _group_tag, _shares_marker

            if is_tier0_pure_replica_dp_eligible(target_spec):
                self.registry.register_tier0_alias(
                    tier0_tag=target_spec.content_digest(include_rank=True),
                    tier0_group_tag=target_spec.content_digest(include_rank=False),
                    primary_tag=target_tag,
                    primary_group_tag=_group_tag(
                        target_spec, shared=_shares_marker(group)
                    ),
                )
        if self.transport_name == VMM_FD_BACKEND:
            # Wire production reload_from_path / streaming-ingest contexts for
            # both target and optional draft roles (handles were already
            # registered atomically in allocation_pool by _on_registry_stage
            # before registry.show() made them visible).
            self._reload_ctx_by_role = {
                "target": {
                    "model_config": model_config,
                    "load_config": load_config,
                    "device_config": device_config,
                    "group": group,
                    "spec": target_spec,
                    "tag": target_tag,
                    "expected_keys": self._discover_checkpoint_weight_keys(
                        getattr(model_config, "model_path", None),
                        revision=getattr(model_config, "revision", None),
                    ),
                    "routed_index": routed_index,
                    "template_manifest": manifest,
                    "preserved_buffer_storages": target_preserved_buffers,
                }
            }
            if draft_owner is not None and draft_spec is not None and draft_tag is not None:
                self._reload_ctx_by_role["draft"] = {
                    "model_config": draft_model_config,
                    "load_config": draft_load_config,
                    "device_config": device_config,
                    "group": group,
                    "spec": draft_spec,
                    "tag": draft_tag,
                    "expected_keys": self._discover_checkpoint_weight_keys(
                        getattr(draft_model_config, "model_path", None),
                        revision=getattr(draft_model_config, "revision", None),
                    ),
                    "template_manifest": draft_manifest,
                    "preserved_buffer_storages": draft_preserved_buffers,
                }
            self._reload_fn = self._reload_from_path_impl
            # The packed weights live in cuMemCreate allocations, which the
            # caching allocator does not count. Measure residual allocator
            # memory once both publications have consumed their raw storages.
            current_platform.empty_cache()
            self.preloaded_weights_bytes = (
                max(0, torch.cuda.memory_reserved(self.gpu_id) - memory_before_load)
                + self.transport_backend.exported_bytes
            )
            self._preloaded_bytes_by_tag[target_tag] = self.preloaded_weights_bytes
        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
            f"Published version {manifest.version[:12]}: {len(manifest.storages)} "
            f"storages (transport={self.transport_name}, "
            f"preloaded_weights_bytes={self.preloaded_weights_bytes})."
        )

    def _build_composite_manifest(
        self,
        *,
        model: Any,
        storages: Dict[str, torch.Tensor],
        spec: Any,
        source_id: str,
        packing_digest: str = "",
    ):
        """Export a Tier 1 global-namespace CompositeManifest while ``model``
        and ``storages`` are still live on this daemon rank."""
        try:
            from .cross_parallel import export_composite_manifest

            expert_rows = None
            try:
                from sglang.srt.eplb.expert_location import (
                    get_global_expert_location_metadata,
                )

                el_meta = get_global_expert_location_metadata()
                if el_meta is not None and getattr(
                    el_meta, "physical_to_logical_map", None
                ) is not None:
                    expert_rows = el_meta.physical_to_logical_map.tolist()
            except Exception:
                expert_rows = None
            return export_composite_manifest(
                source_id=source_id,
                model=model,
                storages=storages,
                spec=spec,
                packing_digest=packing_digest,
                expert_rows=expert_rows,
            )
        except Exception:
            logger.warning(
                "[WeightCacheDaemon gpu=%s] Tier 1 CompositeManifest export skipped",
                self.gpu_id,
                exc_info=True,
            )
            return None

    def _register_composite_manifest(
        self,
        *,
        tag: str,
        spec: Any,
        manifest: Any,
        composite: Any,
    ) -> None:
        try:
            stamped = msgspec.structs.replace(
                composite, snapshot_version=manifest.version
            )
            self._composite_by_tag[tag] = (
                manifest.version,
                spec.checkpoint_id,
                spec.role,
                msgspec.msgpack.encode(stamped),
                msgspec.msgpack.encode(manifest),
            )
        except Exception:
            logger.warning(
                "[WeightCacheDaemon gpu=%s] Tier 1 CompositeManifest registration skipped",
                self.gpu_id,
                exc_info=True,
            )

    def _release_model(self) -> None:
        """Drop the daemon's models and the process-wide caches holding their
        tensors. The daemon never runs the models."""
        self.model = None
        models = getattr(self, "_models", None)
        if models is not None:
            models.clear()
        from sglang.srt.layers.rotary_embedding.factory import _ROPE_DICT
        from sglang.srt.models.transformers import _TRANSFORMERS_MOE_LAYERS

        # This cache also owns the buffers of cached rotary modules, and the
        # Transformers backend registers every MoE layer: both would keep
        # original weights alive next to their packed copies.
        _ROPE_DICT.clear()
        _TRANSFORMERS_MOE_LAYERS.clear()
        _collect_garbage()

    def _answer_fields(self, tag: Optional[str] = None) -> Dict[str, Any]:
        """A lookup answer, the manifest aside."""
        from .daemon_loader import _pid_namespace

        packings_by_tag = getattr(self, "_packings_by_tag", None) or {}
        preloaded_by_tag = getattr(self, "_preloaded_bytes_by_tag", None) or {}
        packings = (
            packings_by_tag.get(tag, self.packings)
            if tag is not None
            else self.packings
        )
        preloaded = (
            preloaded_by_tag.get(tag, self.preloaded_weights_bytes)
            if tag is not None
            else self.preloaded_weights_bytes
        )
        return {
            "status": "found",
            "protocol_version": PROTOCOL_VERSION,
            "transport": self.transport_name,
            # PID so the engine can watch the daemon: with torch_ipc, mapped
            # weights dangle once this process exits. It names this process
            # only in this PID namespace.
            "pid": os.getpid(),
            "pid_namespace": _pid_namespace(),
            "packings": packings,
            "preloaded_weights_bytes": preloaded,
        }

    def _get_instance_id(self) -> str:
        iid = getattr(self, "daemon_instance_id", None)
        if not iid:
            iid = uuid.uuid4().hex
            self.daemon_instance_id = iid
        return iid

    def _lookup_answer(self, manifest) -> Dict[str, Any]:
        ans: Dict[str, Any] = {
            **self._answer_fields(manifest.spec_digest),
            "manifest": msgspec.msgpack.encode(manifest),
            "daemon_instance_id": self._get_instance_id(),
        }
        pool = getattr(self, "allocation_pool", None)
        if pool is not None:
            alloc_ids = pool.version_alloc_ids((manifest.spec_digest, manifest.version))
            if alloc_ids is not None:
                ans["alloc_ids"] = list(alloc_ids)
        return ans

    @staticmethod
    def _assert_ipc_compatible_allocator() -> None:
        """Reject allocator configs incompatible with CUDA IPC export.

        The expandable-segments allocator returns memory that cannot be shared
        through torch's _share_cuda_ handle, which would make the export fail
        partway with an opaque error. Detect it up front and fail loud.
        """
        for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
            conf = os.environ.get(var, "")
            for field in conf.split(","):
                key, _, value = field.partition(":")
                if (
                    key.strip() == "expandable_segments"
                    and value.strip().lower() == "true"
                ):
                    raise RuntimeError(
                        f"[WeightCacheDaemon] {var} sets expandable_segments:True, "
                        f"which is incompatible with CUDA IPC weight sharing: the "
                        f"expandable-segments allocator hands out memory that cannot "
                        f"be exported via _share_cuda_, so the IPC handle export "
                        f"would fail mid-way. Unset expandable_segments for the "
                        f"weight cache daemon process (it can stay enabled for the "
                        f"engine itself), or use --weight-cache-transport vmm_fd."
                    )

    def _initialize_eplb_expert_location_metadata(self, model_config) -> None:
        """Build the same initial physical expert layout as the engine
        (ModelRunner.maybe_init_expert_location_metadata), with or without EPLB:
        a static --init-expert-location map places the experts in both. The
        experts are loaded into it, and load_diff.export records it for the
        engines."""
        from sglang.srt.eplb.expert_location import (
            compute_initial_expert_location_metadata,
            set_global_expert_location_metadata,
        )

        expert_rank = get_parallel().moe_ep_rank + (
            get_parallel().ep_join_rank_offset
            if get_exec().moe.is_ep_scale_joiner
            else 0
        )
        set_global_expert_location_metadata(
            compute_initial_expert_location_metadata(
                model_config=model_config,
                moe_ep_rank=expert_rank,
            )
        )

    def _on_registry_stage(self, tag: str, manifest, transport) -> None:
        """Atomically register VMM handles in ``allocation_pool`` BEFORE
        ``registry.show()`` makes the version visible to clients."""
        if not isinstance(transport, VmmFdTransport):
            return
        pool = getattr(self, "allocation_pool", None)
        if pool is None:
            pool = VmmAllocationPool()
            self.allocation_pool = pool
        if pool.version_alloc_ids((tag, manifest.version)) is not None:
            return
        self._register_vmm_version_in_pool(
            tag, manifest.version, transport.backend, transport=transport
        )

    def _on_registry_withdraw(self, tag: str, version: str, transport) -> None:
        pool = getattr(self, "allocation_pool", None)
        if pool is not None and pool.version_alloc_ids((tag, version)) is not None:
            pool.unpin_version((tag, version))

    def _register_vmm_version_in_pool(
        self,
        tag: str,
        version: str,
        backend,
        *,
        transport=None,
        reuse_alloc_ids: Optional[Dict[int, int]] = None,
    ) -> Optional[tuple]:
        """Transfer ownership of ``backend``'s physical handles into ``self.allocation_pool``
        and unmap the daemon's temporary packing VA."""
        pool = getattr(self, "allocation_pool", None)
        if pool is None or backend is None or not backend._handles:
            return None
        reuse = reuse_alloc_ids or {}
        items = [
            (handle, size, reuse.get(idx))
            for idx, (handle, size) in enumerate(
                zip(backend._handles, backend._alloc_sizes)
            )
        ]
        alloc_ids = pool.register_version((tag, version), items)
        backend._handles_owned_by_pool = True
        backend.unmap_owner_va()
        if transport is not None and hasattr(transport, "set_alloc_ids"):
            transport.set_alloc_ids(
                alloc_ids, daemon_instance_id=self._get_instance_id()
            )
        return alloc_ids

    def _bind_worker_device(self, base_device_config):
        """Ensure the IngestWorker background thread targets this daemon's GPU."""
        import copy

        if getattr(base_device_config, "device", None) is not None and (
            base_device_config.device.type == "cuda"
        ):
            current_platform.set_device(self.gpu_id)
            dev_cfg = copy.copy(base_device_config)
            dev_cfg.device = torch.device("cuda", self.gpu_id)
            return dev_cfg
        return base_device_config

    def _coordinate_reload_start(
        self,
        *,
        group,
        op_id: Optional[str],
        role: str,
        tag: str,
        spec,
        parent_version: Optional[str],
    ) -> None:
        """All daemon ranks agree on ``(op_id, role, parent_version)`` and check
        that ``parent_version`` (if provided) matches the current visible version."""
        from .coordinator import Ballot, vote
        from .snapshot_loader import _group_tag, _shares_marker

        local_error: Optional[str] = None
        if parent_version is not None and self.registry is not None:
            group_tag = _group_tag(spec, shared=_shares_marker(group))
            # Compare against last logical committed version (which survives
            # Mode A Sleep+evict) rather than only currently resident versions.
            cur_ver = self.registry.last_committed_version(group_tag)
            if cur_ver != parent_version:
                local_error = (
                    f"parent_version mismatch for role={role}: "
                    f"requested={parent_version!r}, current={cur_ver!r}"
                )
        if group is not None and getattr(group, "world_size", 1) > 1:
            agree = msgspec.msgpack.encode((op_id or "", role, parent_version or ""))
            vote(group=group, ballot=Ballot(error=local_error, agree=agree))
        elif local_error is not None:
            raise RuntimeError(local_error)

    @staticmethod
    def _discover_checkpoint_weight_keys(
        model_path: Optional[str],
        *,
        revision: Optional[str] = None,
    ) -> Optional[list]:
        """Read independent checkpoint weight-key inventory from local directory
        or HF Hub cached snapshot safetensors index/headers so streaming ingest
        never relies solely on producer-reported EOS keys."""
        if not model_path:
            return None
        resolved_dir = model_path
        if not os.path.isdir(resolved_dir):
            from .protocol import resolve_hf_cached_snapshot

            snap_dir, _ = resolve_hf_cached_snapshot(model_path, revision=revision)
            if not snap_dir or not os.path.isdir(snap_dir):
                return None
            resolved_dir = snap_dir
        import glob
        import json

        index_file = os.path.join(resolved_dir, "model.safetensors.index.json")
        if os.path.isfile(index_file):
            try:
                with open(index_file, "r", encoding="utf-8") as f:
                    wmap = json.load(f).get("weight_map")
                if isinstance(wmap, dict) and wmap:
                    return sorted(wmap.keys())
            except Exception:
                logger.warning(
                    "Could not read weight_map from %s", index_file, exc_info=True
                )
        sf_files = sorted(glob.glob(os.path.join(resolved_dir, "*.safetensors")))
        if not sf_files:
            return None
        try:
            from safetensors import safe_open

            keys = []
            for path in sf_files:
                with safe_open(path, framework="pt", device="cpu") as f:
                    keys.extend(f.keys())
            return sorted(set(keys)) if keys else None
        except Exception:
            logger.warning(
                "Could not inspect safetensors keys in %s", resolved_dir, exc_info=True
            )
            return None

    def _pack_and_publish_exported(
        self,
        *,
        owner,
        exported,
        group,
        target_tag: str,
        op_id: Optional[str],
    ) -> Dict[str, Any]:
        """Pack an already-exported snapshot (after the caller released ``model``)
        against the pinned v0 VMM layout and publish atomically via Gloo vote."""
        from .snapshot_loader import Exported

        pinned = self.registry.pinned_layout(target_tag)
        if pinned is None and exported.error is None:
            exported = Exported(
                storages={},
                spec=exported.spec,
                error=f"[WeightCacheDaemon] no pinned VMM layout recorded for tag {target_tag!r}",
            )

        new_backend = None
        if exported.error is None:
            # Wrap backend probe/init inside the error-ballot boundary so a
            # single-rank cuMemCreate/export failure still reaches publish_snapshot's
            # Gloo vote instead of hanging peer daemon ranks.
            try:
                _, new_backend = create_daemon_transport_backend(
                    self.transport_name, self.gpu_id, requested=self.transport_requested
                )
                if new_backend is None:
                    raise RuntimeError(
                        "create_daemon_transport_backend returned None for vmm_fd reload"
                    )
            except BaseException as exc:
                # Immediately drop raw GPU storages so retry has full VRAM headroom.
                exported.storages.clear()
                exported = Exported(
                    storages={},
                    spec=exported.spec,
                    error=f"[WeightCacheDaemon] vmm_fd reload backend init failed: {exc}",
                )
                new_backend = None

        class _PinnedVmmTransport(VmmFdTransport):
            def publish(self, *, storages, metas=None, **_kw):
                return super().publish(
                    storages=storages,
                    metas=metas,
                    pinned=pinned,
                    release_owner_va=True,
                )

        new_transport = _PinnedVmmTransport(backend=new_backend)
        try:
            new_manifest = owner.publish_snapshot(
                exported=exported, transport=new_transport, group=group
            )
        except BaseException:
            try:
                new_transport.close()
            except Exception:
                logger.exception(
                    "[WeightCacheDaemon] failed to close transport after publish error"
                )
            raise

        if new_backend is not None:
            self._transport_backends.append(new_backend)
        current_platform.empty_cache()
        logger.info(
            "[WeightCacheDaemon gpu=%s tp_rank=%s] Reloaded version %s (op_id=%s)",
            self.gpu_id,
            self.tp_rank,
            new_manifest.version[:12],
            op_id,
        )
        return {"version": new_manifest.version, "op_id": op_id}

    def _reload_from_path_impl(
        self,
        *,
        model_path: Optional[str] = None,
        op_id: Optional[str] = None,
        parent_version: Optional[str] = None,
        role: str = "target",
    ) -> Dict[str, Any]:
        """Production reload handler: load a new checkpoint from disk once on the
        bound GPU, release the raw model before packing, pack into the pinned v0
        VMM layout, and atomically publish via Gloo vote."""
        import copy
        import weakref

        from sglang.srt.model_loader.loader import get_model_loader
        from sglang.srt.model_loader.utils import on_model_constructed
        from sglang.srt.weight_cache import load_diff, validator

        from .daemon_loader import CacheDaemonLoader
        from .snapshot_loader import Exported

        ctx_map = getattr(self, "_reload_ctx_by_role", None) or {}
        ctx = ctx_map.get(role)
        if not ctx:
            raise RuntimeError(
                f"daemon reload context for role={role!r} was not initialized by load()"
            )

        base_model_config = ctx["model_config"]
        load_config = ctx["load_config"]
        device_config = self._bind_worker_device(ctx["device_config"])
        group = ctx["group"]
        target_spec = ctx["spec"]
        target_tag = ctx["tag"]
        if target_spec is None:
            raise RuntimeError(f"daemon reload spec for role={role!r} is missing")

        self._coordinate_reload_start(
            group=group,
            op_id=op_id,
            role=role,
            tag=target_tag,
            spec=target_spec,
            parent_version=parent_version,
        )

        reload_model_config = copy.copy(base_model_config)
        if model_path:
            reload_model_config.model_path = model_path

        owner = CacheDaemonLoader(load_config, owner=True, registry=self.registry)
        owner._prepared_spec = target_spec
        owner._prepared_group = group

        records: Dict[int, Any] = {}

        def _record(m) -> None:
            records[id(m)] = (
                weakref.ref(m),
                (
                    load_diff.record_construction(m),
                    validator.record_construction(m),
                ),
            )

        exported = None
        reloaded_composite = None
        try:
            raw_loader = get_model_loader(load_config, reload_model_config)
            with on_model_constructed(_record):
                model = raw_loader.load_model(
                    model_config=reload_model_config,
                    device_config=device_config,
                ).eval()
            owner._constructed = records.get(id(model))
            if owner._constructed is None:
                raise RuntimeError(
                    "reload_from_path could not record model construction baseline"
                )
            self.model = model
            self._models = [model]
            current_platform.synchronize()
            current_platform.empty_cache()
            exported = owner.export_snapshot(model=model)
            if (
                exported.error is None
                and target_spec is not None
                and not target_spec.quant_method
            ):
                reloaded_composite = self._build_composite_manifest(
                    model=model,
                    storages=exported.storages,
                    spec=target_spec,
                    source_id=target_tag,
                )
            # Release the last strong reference to the raw model BEFORE packing
            # so peak GPU memory does not retain a full raw copy alongside VMM.
            del model
            records.clear()
            self._release_model()
        except BaseException as exc:
            records.clear()
            self._release_model()
            # Participate in publish_snapshot's Gloo vote with an error Exported
            # so peer daemon ranks never hang waiting on our ballot.
            exported = Exported(
                storages={},
                spec=target_spec,
                error=f"reload_from_path failed: {exc}",
            )

        res = self._pack_and_publish_exported(
            owner=owner,
            exported=exported,
            group=group,
            target_tag=target_tag,
            op_id=op_id,
        )
        same_ckpt_files = False
        cur_realpath = os.path.realpath(
            getattr(reload_model_config, "model_path", "")
        )
        init_realpath = getattr(
            self,
            "_initial_model_realpath",
            os.path.realpath(getattr(base_model_config, "model_path", "")),
        )
        if cur_realpath == init_realpath:
            try:
                from .config import build_load_spec

                fresh_spec = build_load_spec(
                    reload_model_config,
                    checkpoint_id=target_spec.checkpoint_id,
                    device=device_config.device,
                    draft_model_idx=load_config.draft_model_idx,
                )
                same_ckpt_files = fresh_spec.weight_files == target_spec.weight_files
            except Exception:
                same_ckpt_files = False
        if not same_ckpt_files:
            # Reloading an alternate checkpoint path (or a moved symlink with
            # different weight_files!) must NOT expose new weights under the
            # original checkpoint_id for partial Tier 1 reuse.
            comp_map = getattr(self, "_composite_by_tag", None)
            if comp_map is not None:
                comp_map.pop(target_tag, None)
        elif (
            reloaded_composite is not None
            and isinstance(res, dict)
            and isinstance(res.get("version"), str)
            and self.registry is not None
        ):
            new_m = self.registry.find(target_tag, None, version=res["version"])
            if new_m is not None:
                self._register_composite_manifest(
                    tag=target_tag,
                    spec=target_spec,
                    manifest=new_m,
                    composite=reloaded_composite,
                )
        return res

    @staticmethod
    def _snapshot_non_param_storages(exported_obj) -> Dict[str, bytes]:
        """Snapshot CPU bytes of every non-parameter storage (e.g. constructor-
        generated RoPE ``cos_sin_cache`` buffers) so direct-to-VMM ingest
        restores them faithfully before ``load_weights_and_postprocess()``."""
        if exported_obj is None or not getattr(exported_obj, "load_diff", None):
            return {}
        from .load_diff_format import decode_manifest

        m = decode_manifest(exported_obj.load_diff)
        param_sids = set()
        for reg in m.registered:
            for item in reg.entries:
                if item.kind == "p" and item.tid is not None:
                    param_sids.add(m.tensors[item.tid].sid)
        non_param_sids = set()
        for entry in m.tensors:
            if entry.sid not in param_sids:
                non_param_sids.add(entry.sid)
        for reg in m.registered:
            for item in reg.entries:
                if item.kind != "p" and item.tid is not None:
                    non_param_sids.add(m.tensors[item.tid].sid)
        out: Dict[str, bytes] = {}
        for sid in non_param_sids:
            s_name = str(sid)
            t = exported_obj.storages.get(s_name)
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                out[s_name] = t.detach().cpu().contiguous().numpy().tobytes()
        return out

    def _can_use_direct_vmm_ingest(
        self,
        *,
        ctx: Dict[str, Any],
        device_config,
        quant_config,
    ) -> tuple:
        """True when streaming RL weights can write directly into fresh target
        VMM physical pages on a meta-device skeleton (eliminating the full-model
        PyTorch caching-allocator copy and post-load VMM repack copy)."""
        from .load_diff_format import decode_manifest

        if self.transport_name != VMM_FD_BACKEND or device_config.device.type != "cuda":
            return False, None, None
        if quant_config is not None:
            # Quantized loaders may run post-load kernel repacking / scale creation.
            return False, None, None
        template_manifest = ctx.get("template_manifest")
        target_tag = ctx.get("tag")
        pinned = (
            self.registry.pinned_layout(target_tag)
            if (self.registry is not None and target_tag is not None)
            else None
        )
        if template_manifest is None or pinned is None or not template_manifest.load_diff:
            return False, None, None
        if "preserved_buffer_storages" not in ctx:
            return False, None, None
        decoded = decode_manifest(template_manifest.load_diff)
        if decoded.new_modules or decoded.removed_modules:
            return False, None, None
        # Verify every non-parameter storage has preserved constructor bytes
        preserved = ctx.get("preserved_buffer_storages") or {}
        param_sids = {
            decoded.tensors[item.tid].sid
            for reg in decoded.registered
            for item in reg.entries
            if item.kind == "p" and item.tid is not None
        }
        for sid, st_e in enumerate(decoded.storages):
            if st_e.nbytes > 0:
                if st_e.where != "model" or str(sid) not in pinned.entries:
                    return False, None, None
                if sid not in param_sids and str(sid) not in preserved:
                    return False, None, None
        return True, template_manifest, pinned

    def _ingest_from_stream_direct_vmm(
        self,
        receiver,
        *,
        ctx: Dict[str, Any],
        template_manifest,
        pinned,
        op_id: str,
        zero_copy_ipc: bool,
    ) -> Dict[str, Any]:
        """Direct-to-VMM streaming ingest: allocates final VMM physical pages
        FIRST, restores constructor-generated non-parameter buffers (e.g. RoPE),
        installs onto a 0-byte meta-device skeleton, runs native
        ``DefaultModelLoader.load_weights_and_postprocess()``, verifies ALL views,
        shapes, strides, registrations, places, and ops via ``check_install``,
        hashes in place, and publishes atomically via 2-round Gloo consensus."""
        import hashlib

        from sglang.srt.model_loader.loader import DefaultModelLoader
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.srt.weight_cache import load_diff

        from .coordinator import Ballot, vote
        from .hotswap import build_direct_vmm_manifest, snapshot_model_plain_scalars
        from .load_diff import _built_objects
        from .load_diff_format import decode_manifest
        from .snapshot_loader import _group_tag, _initialize_model, _shares_marker

        model_config = ctx["model_config"]
        load_config = ctx["load_config"]
        device_config = self._bind_worker_device(ctx["device_config"])
        group = ctx["group"]
        target_spec = ctx["spec"]
        target_tag = ctx["tag"]
        group_tag = _group_tag(target_spec, shared=_shares_marker(group))
        preserved_buffers = ctx.get("preserved_buffer_storages") or {}

        tic = time.perf_counter()
        ingest_error: Optional[str] = None
        direct_backend = None
        new_manifest = None
        new_transport = None
        new_version = ""
        model = None
        rw_storages: Dict[str, torch.Tensor] = {}
        try:
            _, direct_backend = create_daemon_transport_backend(
                self.transport_name, self.gpu_id, requested=self.transport_requested
            )
            rw_storages = direct_backend.begin_direct_vmm_stage(pinned)
            # Restore constructor-generated non-parameter buffers (e.g. RoPE cos_sin_cache)
            for s_name, raw_bytes in preserved_buffers.items():
                dst_t = rw_storages.get(s_name)
                if dst_t is not None and len(raw_bytes) == dst_t.numel():
                    src_cpu = torch.frombuffer(
                        bytearray(raw_bytes), dtype=torch.uint8
                    )
                    dst_t.copy_(src_cpu, non_blocking=False)

            with set_default_torch_dtype(model_config.dtype), torch.device("meta"):
                model = _initialize_model(model_config, load_config, None)
            old_m = decode_manifest(template_manifest.load_diff)
            built_objs = _built_objects(model, old_m)
            model = load_diff.install(
                skeleton=model,
                manifest=template_manifest,
                storages=rw_storages,
                include_expert_map=False,
                verify_digests=False,
            )
            pre_load_scalars = snapshot_model_plain_scalars(model)
            default_loader = DefaultModelLoader(load_config)
            default_loader.load_weights_and_postprocess(
                model, receiver, device_config.device
            )
            if hasattr(receiver, "flush_deferred_acks"):
                receiver.flush_deferred_acks()
            model = model.eval()
            current_platform.synchronize()
            if not getattr(receiver, "completed", False):
                raise RuntimeError(
                    "direct-VMM streaming ingest did not reach END_OF_STREAM"
                )
            # Build provisional manifest to compute per-rank BLAKE3 storage
            # digests; Vote 1 combines all ranks' local digests in rank order
            # to form a single group-wide content-addressed version ID.
            provisional = build_direct_vmm_manifest(
                template_manifest,
                rw_storages,
                model,
                new_version="provisional",
                built_objects=built_objs,
                pre_load_scalars=pre_load_scalars,
            )
            local_hasher = hashlib.sha256()
            local_hasher.update(template_manifest.version.encode())
            local_hasher.update(op_id.encode())
            for s_name in sorted(provisional.storages):
                local_hasher.update((provisional.storages[s_name].digest or "").encode())
            local_digest = local_hasher.digest()
            new_manifest = provisional
            # Release model AND clear process-wide caches (_ROPE_DICT, etc.)
            # BEFORE unmapping the temporary daemon RW VMM VA!
            self.model = model
            self._models = [model]
            del model
            model = None
            rw_storages.clear()
            self._release_model()
            entries = direct_backend.finalize_direct_vmm_stage(release_owner_va=True)
            new_transport = VmmFdTransport(backend=direct_backend)
            new_transport.attach_direct_vmm_stage(entries, pinned)
        except BaseException as exc:
            ingest_error = f"direct_vmm ingest_from_stream failed: {exc}"
            local_digest = b""
            if model is not None:
                self.model = model
                self._models = [model]
                del model
                model = None
            rw_storages.clear()
            self._release_model()
            if direct_backend is not None:
                try:
                    direct_backend.abort_direct_vmm_stage()
                except Exception:
                    pass

        # Vote 1: Gloo consensus across all TP/PP daemon ranks; combine every
        # rank's local_digest in rank order into one shared content-addressed version.
        if group is not None and getattr(group, "world_size", 1) > 1:
            agree_payload = msgspec.msgpack.encode((group_tag, op_id))
            try:
                v1_ballots = vote(
                    group=group,
                    ballot=Ballot(
                        error=ingest_error,
                        agree=agree_payload,
                        payload=local_digest,
                    ),
                )
            except BaseException:
                if direct_backend is not None:
                    try:
                        direct_backend.abort_direct_vmm_stage()
                    except Exception:
                        pass
                raise
            grp_hasher = hashlib.sha256()
            for b in v1_ballots:
                grp_hasher.update(b.payload or b"")
            new_version = grp_hasher.hexdigest()
        elif ingest_error is not None:
            raise RuntimeError(ingest_error)
        else:
            new_version = local_digest.hex()

        assert new_manifest is not None and new_transport is not None
        assert self.registry is not None
        new_manifest = msgspec.structs.replace(new_manifest, version=new_version)
        stage_error: Optional[str] = None
        staged_ok = False
        entered_stage = False
        try:
            if self.registry.has_version(target_tag, new_version):
                raise RuntimeError(
                    f"version {new_version[:12]} for op_id={op_id!r} already exists; "
                    "retry with a fresh op_id"
                )
            if (
                self.allocation_pool is not None
                and self.allocation_pool.version_alloc_ids((target_tag, new_version))
                is not None
            ):
                raise RuntimeError(
                    f"version {new_version[:12]} is already registered in VmmAllocationPool"
                )
            entered_stage = True
            self.registry.stage(target_tag, new_manifest, new_transport)
            staged_ok = True
        except BaseException as exc:
            stage_error = f"direct_vmm registry.stage failed: {exc}"
            if (
                entered_stage
                and self.allocation_pool is not None
                and self.allocation_pool.version_alloc_ids((target_tag, new_version))
                is not None
            ):
                try:
                    self.allocation_pool.unpin_version((target_tag, new_version))
                except Exception:
                    pass
            if direct_backend is not None:
                try:
                    direct_backend.abort_direct_vmm_stage()
                except Exception:
                    pass

        # Vote 2: ensure every rank staged cleanly before any rank shows version.
        if group is not None and getattr(group, "world_size", 1) > 1:
            try:
                vote(
                    group=group,
                    ballot=Ballot(
                        error=stage_error,
                        agree=msgspec.msgpack.encode((group_tag, new_version, "staged")),
                    ),
                )
            except BaseException:
                if staged_ok:
                    try:
                        self.registry.withdraw(target_tag, new_version)
                    except Exception:
                        pass
                raise
        elif stage_error is not None:
            raise RuntimeError(stage_error)

        self.registry.show(group_tag, new_version)
        self._transport_backends.append(direct_backend)
        current_platform.empty_cache()
        elapsed_s = time.perf_counter() - tic
        logger.info(
            "[WeightCacheDaemon gpu=%s tp_rank=%s] Direct-VMM ingested version %s "
            "in %.3fs (zero_copy_ipc=%s, op_id=%s)",
            self.gpu_id,
            self.tp_rank,
            new_version[:12],
            elapsed_s,
            zero_copy_ipc,
            op_id,
        )
        return {
            "version": new_version,
            "op_id": op_id,
            "direct_vmm": True,
            "zero_copy_ipc": zero_copy_ipc,
            "elapsed_s": round(elapsed_s, 4),
        }

    def ingest_from_stream(
        self,
        receiver,
        *,
        op_id: Optional[str] = None,
        parent_version: Optional[str] = None,
        role: str = "target",
        direct_vmm: bool = False,
        zero_copy_ipc: bool = False,
    ) -> Dict[str, Any]:
        """Single-pass streaming ingest into the pinned VMM layout.

        When ``direct_vmm=True`` and all ranks agree on eligibility (CUDA
        ``vmm_fd``, unquantized model with pinned layout & preserved constructor
        buffers), writes directly from the RL stream into fresh target VMM
        physical pages on a meta-device skeleton (1x HBM, 0 repack copies).
        Otherwise uses ``DefaultModelLoader.load_weights_and_postprocess``
        followed by pinned packing.
        """
        import weakref

        from sglang.srt.model_loader.loader import DefaultModelLoader
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.srt.weight_cache import load_diff, validator

        from .coordinator import Ballot, vote
        from .daemon_loader import CacheDaemonLoader
        from .snapshot_loader import Exported, _get_quantization_config, _initialize_model

        ctx_map = getattr(self, "_reload_ctx_by_role", None) or {}
        ctx = ctx_map.get(role)
        if not ctx:
            raise RuntimeError(
                f"daemon reload context for role={role!r} was not initialized by load()"
            )
        model_config = ctx["model_config"]
        load_config = ctx["load_config"]
        device_config = self._bind_worker_device(ctx["device_config"])
        group = ctx["group"]
        target_spec = ctx["spec"]
        target_tag = ctx["tag"]
        if target_spec is None:
            raise RuntimeError(f"daemon reload spec for role={role!r} is missing")

        world_size = getattr(group, "world_size", 1) if group is not None else 1
        if world_size > 1 and not op_id:
            raise RuntimeError(
                "ingest_from_stream requires an explicit shared op_id when world_size > 1"
            )
        resolved_op_id = op_id or uuid.uuid4().hex

        self._coordinate_reload_start(
            group=group,
            op_id=resolved_op_id,
            role=role,
            tag=target_tag,
            spec=target_spec,
            parent_version=parent_version,
        )

        quant_config = None
        can_direct = False
        template_manifest = None
        pinned = None
        precheck_error: Optional[str] = None
        try:
            quant_config = _get_quantization_config(model_config, load_config)
            if direct_vmm:
                can_direct, template_manifest, pinned = self._can_use_direct_vmm_ingest(
                    ctx=ctx, device_config=device_config, quant_config=quant_config
                )
        except BaseException as exc:
            precheck_error = f"ingest_from_stream precheck failed: {exc}"
            can_direct = False

        # On world_size > 1, ALL ranks ALWAYS participate in the path-selection
        # Gloo vote (even if one rank passed direct_vmm=False or hit a precheck
        # error) so every rank deterministically takes the exact same path!
        if world_size > 1:
            ballots = vote(
                group=group,
                ballot=Ballot(
                    error=precheck_error,
                    agree=msgspec.msgpack.encode((resolved_op_id, "path_check")),
                    payload=msgspec.msgpack.encode(bool(can_direct)),
                ),
            )
            can_direct = all(
                bool(msgspec.msgpack.decode(b.payload)) for b in ballots
            )
        elif precheck_error is not None:
            raise RuntimeError(precheck_error)
        if can_direct:
            return self._ingest_from_stream_direct_vmm(
                receiver,
                ctx=ctx,
                template_manifest=template_manifest,
                pinned=pinned,
                op_id=resolved_op_id,
                zero_copy_ipc=zero_copy_ipc,
            )

        owner = CacheDaemonLoader(load_config, owner=True, registry=self.registry)
        owner._prepared_spec = target_spec
        owner._prepared_group = group

        tic = time.perf_counter()
        exported = None
        try:
            with set_default_torch_dtype(model_config.dtype), torch.device(
                device_config.device
            ):
                model = _initialize_model(model_config, load_config, quant_config)
            owner._constructed = (
                weakref.ref(model),
                (
                    load_diff.record_construction(model),
                    validator.record_construction(model),
                ),
            )
            default_loader = DefaultModelLoader(load_config)
            default_loader.load_weights_and_postprocess(
                model, receiver, device_config.device
            )
            if hasattr(receiver, "flush_deferred_acks"):
                receiver.flush_deferred_acks()
            model = model.eval()
            self.model = model
            self._models = [model]
            current_platform.synchronize()
            current_platform.empty_cache()
            exported = owner.export_snapshot(model=model)
            del model
            self._release_model()
        except BaseException as exc:
            self._release_model()
            exported = Exported(
                storages={},
                spec=target_spec,
                error=f"ingest_from_stream failed: {exc}",
            )

        res = self._pack_and_publish_exported(
            owner=owner,
            exported=exported,
            group=group,
            target_tag=target_tag,
            op_id=op_id,
        )
        res["direct_vmm"] = False
        res["zero_copy_ipc"] = zero_copy_ipc
        res["elapsed_s"] = round(time.perf_counter() - tic, 4)
        return res

    def _rebalance_experts_impl(
        self,
        *,
        new_physical_to_logical_map,
        op_id: Optional[str] = None,
        parent_version: Optional[str] = None,
        role: str = "target",
        exchange_fn=None,
        read_storages_fn=None,
    ) -> Dict[str, Any]:
        """Phase 2 dynamic EPLB copy-on-write rebalance on the daemon.

        Maps ONLY the changed ``moe_routed`` VMM allocations read-only from the
        current version, exchanges routed expert rows across EP ranks, packs
        fresh physical handles ONLY for those changed allocations, and reuses
        every ``static`` and unchanged ``moe_routed`` allocation handle zero-copy
        in ``VmmAllocationPool``.
        """
        import hashlib

        from sglang.srt.utils.cuda_vmm_utils import VmmReservation, tensor_from_pointer

        from .coordinator import Ballot, vote
        from .eplb_hotswap import (
            build_rebalanced_manifest,
            compute_eplb_rebalance_plan,
            prepare_eplb_exchange_buffers,
            run_eplb_prepared_exchange,
        )
        from .load_diff_format import decode_manifest
        from .snapshot_loader import _group_tag, _shares_marker

        ctx_map = getattr(self, "_reload_ctx_by_role", None) or {}
        ctx = ctx_map.get(role)
        if not ctx:
            raise RuntimeError(
                f"daemon rebalance context for role={role!r} was not initialized"
            )
        routed_index = ctx.get("routed_index")
        if routed_index is None:
            raise RuntimeError(f"role={role!r} has no moe_routed VMM index")

        device_config = self._bind_worker_device(ctx["device_config"])
        group = ctx["group"]
        spec = ctx["spec"]
        tag = ctx["tag"]
        group_tag = _group_tag(spec, shared=_shares_marker(group))

        self._coordinate_reload_start(
            group=group,
            op_id=op_id,
            role=role,
            tag=tag,
            spec=spec,
            parent_version=parent_version,
        )

        pool = self.allocation_pool
        if pool is None:
            raise RuntimeError("rebalance_experts requires VmmAllocationPool")

        # Resolve current resident parent version & acquire an internal pool pin
        # BEFORE reading/reusing handles so concurrent evict cannot free them.
        parent_pin: Optional[tuple] = None
        tmp_res = None
        new_transport: Optional[VmmFdTransport] = None
        new_backend = None
        new_manifest: Optional[Any] = None
        new_version = ""
        changed_allocs: list = []
        changed_set: set = set()
        pinned = None
        plan = None
        cur_manifest = None
        parent_transport = None
        parent_ver = ""
        parent_alloc_ids = None
        old_m = None
        ep_size = 1
        ep_rank = int(getattr(spec, "moe_ep_rank", 0))
        src_storages: Dict[str, torch.Tensor] = {}
        dst_storages: Dict[str, torch.Tensor] = {}
        prepared_exchange = None
        warmup_tensor = None
        prep_error: Optional[str] = None
        new_map_digest = b""

        try:
            # -- Phase A: rank-local validation + pin + RO source map + dst alloc (BEFORE P2P!)
            try:
                cur_manifest = self.registry.find(tag, group_tag)
                if cur_manifest is None:
                    raise RuntimeError(
                        f"rebalance_experts requires a resident parent version for {tag!r}"
                    )
                parent_ver = cur_manifest.version
                parent_transport = self.registry.transport(tag, parent_ver)
                if (
                    not isinstance(parent_transport, VmmFdTransport)
                    or parent_transport.backend is None
                ):
                    raise RuntimeError(
                        "rebalance_experts requires an active vmm_fd transport"
                    )
                pinned = self.registry.pinned_layout(tag)
                if pinned is None:
                    raise RuntimeError(f"no pinned VMM layout for tag {tag!r}")

                parent_alloc_ids = pool.pin_internal((tag, parent_ver))
                parent_pin = parent_alloc_ids

                old_m = decode_manifest(cur_manifest.load_diff)
                if old_m.expert_map is None:
                    raise RuntimeError("parent manifest has no expert_map to rebalance")
                ep_size = old_m.expert_map.ep_size

                from .load_diff_format import expert_map_digest

                new_map_digest = expert_map_digest(new_physical_to_logical_map)
                layer_allocs = routed_index.layer_alloc_indices(pinned)
                plan = compute_eplb_rebalance_plan(
                    old_m.expert_map.rows,
                    new_physical_to_logical_map,
                    ep_size=ep_size,
                    ep_rank=ep_rank,
                    num_logical_experts=old_m.expert_map.num_logical_experts,
                    layer_to_alloc_indices=layer_allocs,
                )
                if (
                    routed_index.has_reduced_per_tensor_fp8_scale
                    and ep_size > 1
                    and (plan.send_ops or plan.recv_ops)
                ):
                    raise RuntimeError(
                        "rebalance_experts refused: static per-tensor FP8 MoE has "
                        "rank-local reduced w13_input_scale/w2_input_scale; cross-EP "
                        "row migration is unsafe without EP-uniform scale verification"
                    )

                changed_allocs = list(plan.changed_alloc_indices)
                changed_set = set(changed_allocs)
                for aidx in changed_allocs:
                    if pinned.alloc_roles[aidx] != "moe_routed":
                        raise RuntimeError(
                            f"rebalance_experts refused: allocation {aidx} has role "
                            f"{pinned.alloc_roles[aidx]!r}, expected 'moe_routed'"
                        )

                if plan.changed_layers:
                    src_read_allocs = list(plan.src_read_alloc_indices)
                    src_storage_names = routed_index.alloc_storage_names(
                        pinned, src_read_allocs
                    )
                    dst_storage_names = routed_index.alloc_storage_names(
                        pinned, changed_allocs
                    )
                    device = device_config.device
                    parent_backend = parent_transport.backend

                    if read_storages_fn is not None:
                        src_storages = (
                            read_storages_fn(src_storage_names)
                            if src_storage_names
                            else {}
                        )
                        dst_storages = {
                            name: src_storages[name].detach().clone()
                            for name in dst_storage_names
                        }
                    elif src_read_allocs:
                        # Map ONLY src_read_allocs read-only directly as src_storages
                        # (avoids allocating a redundant GPU clone of source blocks).
                        from .transport import _prefix_offsets

                        sel_sizes = [pinned.alloc_sizes[i] for i in src_read_allocs]
                        sel_offsets = _prefix_offsets(sel_sizes)
                        idx_to_pos = {
                            aidx: pos for pos, aidx in enumerate(src_read_allocs)
                        }
                        tmp_res = VmmReservation(
                            sum(sel_sizes),
                            parent_backend._prop,
                            device.index,
                            alignment=parent_backend._granularity,
                            read_only=True,
                        )
                        for pos, aidx in enumerate(src_read_allocs):
                            tmp_res.map_existing(
                                sel_offsets[pos],
                                sel_sizes[pos],
                                parent_backend._handles[aidx],
                            )
                        for name in src_storage_names:
                            entry = pinned.entries[name]
                            pos = idx_to_pos[entry["alloc_index"]]
                            ptr = tmp_res.base + sel_offsets[pos] + entry["offset"]
                            ro_t = tensor_from_pointer(
                                ptr, entry["storage_nbytes"], device_id=device.index
                            )
                            src_storages[name] = ro_t
                        for name in dst_storage_names:
                            dst_storages[name] = src_storages[name].clone()

                    # Perform local copies and pre-allocate ALL P2P send/recv
                    # buffers + warmup tensor BEFORE the Pre-P2P Gloo vote so
                    # any single-rank OOM fails Gloo cleanly instead of hanging
                    # EP peers in NCCL.
                    prepared_exchange = prepare_eplb_exchange_buffers(
                        plan=plan,
                        routed_index=routed_index,
                        src_storages=src_storages,
                        dst_storages=dst_storages,
                    )
                    if (
                        exchange_fn is None
                        and ep_size > 1
                        and not getattr(self, "_ep_p2p_warmed", False)
                    ):
                        warmup_tensor = torch.zeros(
                            1, dtype=torch.int32, device=device
                        )
                    # Wait for every GPU read from the temporary RO VMM VA to
                    # finish BEFORE unmapping tmp_res!
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    src_storages.clear()
                    if tmp_res is not None:
                        tmp_res.close(release_handles=False)
                        tmp_res = None
            except BaseException as exc:
                prep_error = f"rebalance_experts pre-P2P prep failed: {exc}"

            # -- Pre-P2P Gloo consensus vote: all ranks must agree on
            # (group_tag, parent_ver, new_map_digest, has_changes, op_id) and
            # have allocated all P2P send/recv buffers BEFORE entering NCCL P2P!
            has_changes = bool(plan is not None and plan.changed_layers)
            if group is not None and getattr(group, "world_size", 1) > 1:
                pre_agree = msgspec.msgpack.encode(
                    (group_tag, parent_ver, new_map_digest, has_changes, op_id or "")
                )
                vote(group=group, ballot=Ballot(error=prep_error, agree=pre_agree))
            elif prep_error is not None:
                raise RuntimeError(prep_error)

            assert pinned is not None and cur_manifest is not None
            assert parent_transport is not None and parent_alloc_ids is not None
            assert old_m is not None and plan is not None

            if not has_changes:
                return {
                    "version": parent_ver,
                    "op_id": op_id,
                    "changed_allocs": [],
                    "reused_allocs": list(range(len(pinned.alloc_sizes))),
                }

            # Build a deterministic shared new version id across all ranks
            ver_hasher = hashlib.sha256()
            ver_hasher.update(parent_ver.encode())
            ver_hasher.update((op_id or "").encode())
            ver_hasher.update(new_map_digest)
            new_version = ver_hasher.hexdigest()

            reuse_alloc_ids: Dict[int, int] = {
                i: parent_alloc_ids[i]
                for i in range(len(parent_alloc_ids))
                if i not in changed_set
            }
            parent_backend = parent_transport.backend
            assert parent_backend is not None

            local_error: Optional[str] = None
            try:
                # -- Phase B: EP row exchange (safe: all buffers pre-allocated!)
                ep_group = None
                ep_rank_to_global = None
                if exchange_fn is None and ep_size > 1:
                    from sglang.srt.distributed.parallel_state import get_moe_ep_group

                    ep_coord = get_moe_ep_group()
                    ep_group = ep_coord.device_group
                    ep_rank_to_global = {
                        r: int(g) for r, g in enumerate(ep_coord.ranks)
                    }
                    if warmup_tensor is not None:
                        dist.all_reduce(warmup_tensor, group=ep_group)
                        self._ep_p2p_warmed = True

                assert prepared_exchange is not None
                run_eplb_prepared_exchange(
                    prepared_exchange,
                    ep_group=ep_group,
                    ep_rank_to_global_rank=ep_rank_to_global,
                    exchange_fn=exchange_fn,
                )
                if device_config.device.type == "cuda":
                    torch.cuda.synchronize(device_config.device)
                prepared_exchange = None

                # Build updated ExpertLocationMetadata so new_manifest.attestation
                # passes cold-start validator.validate() for Warm Standby readers.
                new_emap_meta = None
                if cur_manifest.attestation:
                    from sglang.srt.eplb.expert_location import (
                        ExpertLocationMetadata,
                        _compute_logical_to_all_physical_map,
                        get_global_expert_location_metadata,
                    )

                    cur_meta = get_global_expert_location_metadata()
                    if cur_meta is not None:
                        p2l = torch.tensor(
                            new_physical_to_logical_map,
                            dtype=cur_meta.physical_to_logical_map.dtype,
                            device=cur_meta.physical_to_logical_map.device,
                        )
                        new_emap_meta = ExpertLocationMetadata._init_raw(
                            ep_size=ep_size,
                            physical_to_logical_map=p2l,
                            logical_to_all_physical_map=_compute_logical_to_all_physical_map(
                                physical_to_logical_map=p2l,
                                num_logical_experts=old_m.expert_map.num_logical_experts,
                                ep_size=ep_size,
                                moe_ep_rank=ep_rank,
                            ),
                            moe_ep_rank=ep_rank,
                        )

                new_manifest = build_rebalanced_manifest(
                    parent_manifest=cur_manifest,
                    new_version=new_version,
                    new_rows=new_physical_to_logical_map,
                    num_logical_experts=old_m.expert_map.num_logical_experts,
                    ep_size=ep_size,
                    updated_storages=dst_storages,
                    new_expert_map_metadata=new_emap_meta,
                )

                # Pack ONLY rank-local changed_allocs; if none changed on this
                # rank, reuse 100% of parent_backend._handles zero-copy!
                _, new_backend = create_daemon_transport_backend(
                    self.transport_name, self.gpu_id, requested=self.transport_requested
                )
                if new_backend is None:
                    raise RuntimeError("create_daemon_transport_backend returned None")

                new_transport = VmmFdTransport(backend=new_backend)
                new_transport.publish(
                    storages=dst_storages,
                    pinned=pinned,
                    changed_alloc_indices=changed_allocs,
                    reuse_handles=parent_backend._handles,
                    release_owner_va=True,
                )
                new_transport._host = dict(parent_transport._host)
                dst_storages.clear()

                self._register_vmm_version_in_pool(
                    tag,
                    new_version,
                    new_backend,
                    transport=new_transport,
                    reuse_alloc_ids=reuse_alloc_ids,
                )
            except BaseException as exc:
                local_error = f"rebalance_experts failed: {exc}"
                if new_transport is not None:
                    try:
                        new_transport.close()
                    except Exception:
                        pass
                    new_transport = None

            # -- Phase C: Final atomic Gloo commit vote across all daemon ranks
            try:
                if group is not None and getattr(group, "world_size", 1) > 1:
                    agree = msgspec.msgpack.encode((group_tag, new_version, op_id or ""))
                    vote(group=group, ballot=Ballot(error=local_error, agree=agree))
                elif local_error is not None:
                    raise RuntimeError(local_error)
            except BaseException:
                if pool.version_alloc_ids((tag, new_version)) is not None:
                    pool.unpin_version((tag, new_version))
                raise

            assert new_manifest is not None and new_transport is not None
            self.registry.stage(tag, new_manifest, new_transport)
            self.registry.show(group_tag, new_version)
            if new_backend is not None:
                self._transport_backends.append(new_backend)
            reused = [i for i in range(len(pinned.alloc_sizes)) if i not in changed_set]
            logger.info(
                "[WeightCacheDaemon gpu=%s tp_rank=%s] EPLB rebalanced -> version %s "
                "(changed_allocs=%s, reused_allocs=%d/%d)",
                self.gpu_id,
                self.tp_rank,
                new_version[:12],
                changed_allocs,
                len(reused),
                len(pinned.alloc_sizes),
            )
            return {
                "version": new_version,
                "op_id": op_id,
                "changed_allocs": changed_allocs,
                "reused_allocs": reused,
            }
        finally:
            src_storages.clear()
            dst_storages.clear()
            if tmp_res is not None:
                try:
                    if device_config.device.type == "cuda":
                        torch.cuda.synchronize(device_config.device)
                except Exception:
                    pass
                try:
                    tmp_res.close(release_handles=False)
                except Exception:
                    pass
            if parent_pin is not None:
                pool.unpin_internal(parent_pin)

    def _start_streaming_ingest_session(
        self,
        *,
        conn: socket.socket,
        op_id: str,
        parent_version: Optional[str],
        role: str,
        expected_keys: Optional[list],
        direct_vmm: bool = True,
        zero_copy_ipc: bool = False,
    ) -> None:
        """Accept a live trainer streaming-ingest connection without blocking the
        ``selectors`` event loop. Feeds buckets into ``StreamingWeightReceiver``
        and submits ``self.ingest_from_stream`` onto the ordered ``IngestWorker``."""
        import queue
        import threading

        from sglang.srt.utils import MultiprocessingSerializer
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        from .hotswap import StreamBucket, StreamingIngestError, StreamingWeightReceiver

        if not expected_keys:
            send_msg(
                conn,
                {
                    "status": "error",
                    "protocol_version": PROTOCOL_VERSION,
                    "op_id": op_id,
                    "message": (
                        "ingest_stream refused: daemon has no independent checkpoint "
                        "expected_keys inventory to verify stream completeness"
                    ),
                },
            )
            conn.close()
            return

        # Install torch CUDA reduction monkey-patch so CUDA IPC buckets serialized
        # by standard RL trainers deserialize cleanly in this daemon process.
        monkey_patch_torch_reductions()

        # When zero_copy_ipc=True, the producer streams all buckets without
        # waiting for per-bucket ACKs (all ACKs flush after load_weights + sync);
        # keep bucket_q unbounded so dict(weights) loaders never deadlock.
        bucket_q: "queue.Queue[Any]" = queue.Queue(maxsize=0 if zero_copy_ipc else 4)
        send_lock = threading.Lock()
        final_sent = threading.Event()
        _EOF = object()

        def _send_ack(bucket_id: int) -> None:
            with send_lock:
                if final_sent.is_set():
                    return
                send_msg(
                    conn,
                    {
                        "type": "bucket_ack",
                        "protocol_version": PROTOCOL_VERSION,
                        "bucket_id": int(bucket_id),
                    },
                )

        def _bucket_iter():
            while True:
                item = bucket_q.get()
                if item is _EOF:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item

        receiver = StreamingWeightReceiver(
            _bucket_iter(),
            ack_fn=_send_ack,
            clone_to_daemon=not zero_copy_ipc,
            defer_ack_until_eos=zero_copy_ipc,
            expected_keys=expected_keys,
        )
        worker = self._ensure_ingest_worker()
        futures = getattr(self, "_ingest_futures", None)
        if futures is None:
            futures = {}
            self._ingest_futures = futures
        import inspect

        ingest_fn = self.ingest_from_stream
        sig_params = inspect.signature(ingest_fn).parameters
        extra_kw: Dict[str, Any] = {}
        if "direct_vmm" in sig_params:
            extra_kw["direct_vmm"] = direct_vmm
        if "zero_copy_ipc" in sig_params:
            extra_kw["zero_copy_ipc"] = zero_copy_ipc
        fut = worker.submit(
            op_id=op_id,
            parent_version=parent_version,
            fn=lambda: ingest_fn(
                receiver,
                op_id=op_id,
                parent_version=parent_version,
                role=role,
                **extra_kw,
            ),
        )
        futures[op_id] = fut

        def _sync_bound_gpu_if_zero_copy() -> None:
            if zero_copy_ipc and torch.cuda.is_available():
                try:
                    torch.cuda.synchronize(self.gpu_id)
                except Exception:
                    pass

        def _on_worker_early_error(f) -> None:
            exc = f.exception()
            if exc is None or final_sent.is_set():
                return
            _sync_bound_gpu_if_zero_copy()
            with send_lock:
                if final_sent.is_set():
                    return
                final_sent.set()
                try:
                    send_msg(
                        conn,
                        {
                            "status": "error",
                            "protocol_version": PROTOCOL_VERSION,
                            "op_id": op_id,
                            "message": str(exc),
                        },
                    )
                except Exception:
                    pass
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        def _sanitize_completed_future(f) -> None:
            """Replace the raw Future in ``_ingest_futures`` with a lightweight
            completed Future whose exception has ``__traceback__ = None`` so
            traceback frames never retain CUDA IPC tensor buckets after failure."""
            import concurrent.futures as _cf

            clean = _cf.Future()
            exc = f.exception()
            if exc is not None:
                clean.set_exception(RuntimeError(str(exc)))
            else:
                clean.set_result(f.result())
            futures[op_id] = clean

        fut.add_done_callback(_sanitize_completed_future)
        fut.add_done_callback(_on_worker_early_error)

        def _pump_stream() -> None:
            try:
                if fut.done() and fut.exception() is not None:
                    return
                with send_lock:
                    if final_sent.is_set():
                        return
                    send_msg(
                        conn,
                        {
                            "status": "ready",
                            "protocol_version": PROTOCOL_VERSION,
                            "op_id": op_id,
                        },
                    )
                while not final_sent.is_set():
                    msg = recv_msg(conn)
                    mtype = msg.get("type")
                    if mtype == "bucket":
                        raw_weights = msg.get("weights", [])
                        decoded = []
                        for name, payload in raw_weights:
                            if isinstance(payload, torch.Tensor):
                                decoded.append((name, payload))
                            else:
                                decoded.append(
                                    (name, MultiprocessingSerializer.deserialize(payload))
                                )
                        bucket_q.put(
                            StreamBucket(
                                bucket_id=int(msg.get("bucket_id", 0)),
                                weights=decoded,
                            )
                        )
                    elif mtype == "end_of_stream":
                        bucket_q.put(
                            StreamBucket(
                                bucket_id=int(msg.get("bucket_id", 0)),
                                weights=[],
                                is_end=True,
                                expected_keys=msg.get("expected_keys"),
                            )
                        )
                        bucket_q.put(_EOF)
                        break
                    else:
                        raise StreamingIngestError(
                            f"unexpected stream frame type {mtype!r}"
                        )
                res = fut.result()
                with send_lock:
                    if not final_sent.is_set():
                        final_sent.set()
                        send_msg(
                            conn,
                            {
                                "status": "ok",
                                "protocol_version": PROTOCOL_VERSION,
                                "op_id": op_id,
                                "version": (
                                    res.get("version") if isinstance(res, dict) else None
                                ),
                                "result": res if isinstance(res, dict) else {},
                            },
                        )
            except BaseException as exc:
                # Unblock worker iterator if it is waiting for more buckets
                try:
                    bucket_q.put_nowait(
                        exc
                        if isinstance(exc, StreamingIngestError)
                        else StreamingIngestError(f"stream connection failed: {exc}")
                    )
                except queue.Full:
                    pass
                # Under zero_copy_ipc=True, wait for the worker to stop reading
                # previous CUDA IPC buckets and synchronize THIS daemon's bound
                # GPU BEFORE notifying the producer!
                try:
                    fut.result()
                except BaseException:
                    pass
                _sync_bound_gpu_if_zero_copy()
                with send_lock:
                    if not final_sent.is_set():
                        final_sent.set()
                        try:
                            send_msg(
                                conn,
                                {
                                    "status": "error",
                                    "protocol_version": PROTOCOL_VERSION,
                                    "op_id": op_id,
                                    "message": str(exc),
                                },
                            )
                        except Exception:
                            pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

        threading.Thread(
            target=_pump_stream,
            name=f"WeightCacheStream-{op_id[:8]}",
            daemon=True,
        ).start()

    def _ensure_ingest_worker(self) -> IngestWorker:
        worker = getattr(self, "_ingest_worker", None)
        if worker is None:
            worker = IngestWorker(name=f"WeightCacheIngest-gpu{getattr(self, 'gpu_id', 0)}")
            self._ingest_worker = worker
        return worker

    def _register_lease_fd(self, r_fd: int) -> None:
        sel = getattr(self, "_selector", None)
        if sel is not None:
            sel.register(r_fd, selectors.EVENT_READ, data=("lease", r_fd))

    def _unregister_lease_fd(self, r_fd: int) -> None:
        sel = getattr(self, "_selector", None)
        if sel is not None:
            try:
                sel.unregister(r_fd)
            except (KeyError, ValueError):
                pass

    def _reap_expired_leases(self) -> int:
        """Sweep expired lease pipes, always unregistering from selector BEFORE close."""
        pool = getattr(self, "allocation_pool", None)
        if pool is None:
            return 0
        return pool.poll_expired_leases(on_expired=self._unregister_lease_fd)

    def _send_fetch_with_optional_lease(
        self,
        conn: socket.socket,
        *,
        tag: str,
        version: str,
        transport,
        alloc_indices: Optional[list] = None,
        request_lease: bool = False,
    ) -> None:
        pool = getattr(self, "allocation_pool", None)
        use_lease = (
            bool(request_lease)
            and isinstance(transport, VmmFdTransport)
            and pool is not None
            and pool.version_alloc_ids((tag, version)) is not None
        )
        if not use_lease:
            send_msg(conn, {"status": "ok", "protocol_version": PROTOCOL_VERSION})
            if isinstance(transport, VmmFdTransport) and alloc_indices is not None:
                transport.send_payload(conn, alloc_indices=alloc_indices)
            else:
                transport.send_payload(conn)
            return

        # Strict lease ordering:
        # 1. Open pipe & register pending lease covering ALL blocks of (tag, version).
        # 2. Register read-end r_fd in selector INSIDE the rollback try block.
        # 3. Send status + layout + [w_fd, *alloc_fds] over SCM_RIGHTS.
        # 4. On any error, unregister r_fd & abort lease before closing w_fd.
        # 5. ALWAYS close daemon's copy of w_fd in finally AFTER send_fds.
        lease_id, r_fd, w_fd = pool.open_lease(
            (tag, version), owner_tag=f"{tag[:8]}:{version[:8]}"
        )
        try:
            self._register_lease_fd(r_fd)
            send_msg(conn, {"status": "ok", "protocol_version": PROTOCOL_VERSION})
            transport.send_payload(
                conn, alloc_indices=alloc_indices, lease_w_fd=w_fd
            )
        except BaseException:
            self._unregister_lease_fd(r_fd)
            pool.abort_lease(lease_id)
            raise
        finally:
            try:
                os.close(w_fd)
            except OSError:
                pass

    def serve(self):
        """Run the non-blocking selectors event loop for control RPCs and lease EOFs."""
        import threading

        # Do NOT unlink an existing socket here: stale-file cleanup is the launch
        # path's job (cleanup_stale_daemon_files refuses to remove a socket whose
        # .ready still points at a live PID). A leftover live socket makes bind()
        # fail loudly instead of silently stealing another daemon's socket.
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o177)
        try:
            sock.bind(self.socket_path)
        finally:
            os.umask(old_umask)
        sock.listen(16)
        sock.setblocking(False)

        # Write ready file
        with open(self.ready_path, "w") as f:
            f.write(f"pid={os.getpid()}\n")
            f.write(f"config={self.config}\n")

        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id}] Listening on {self.socket_path}"
        )

        self._running = True

        def _signal_handler(signum, frame):
            logger.info(
                f"[WeightCacheDaemon gpu={self.gpu_id}] Received signal {signum}, shutting down"
            )
            self._running = False

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, _signal_handler)
            signal.signal(signal.SIGINT, _signal_handler)

        sel = selectors.DefaultSelector()
        self._selector = sel
        sel.register(sock, selectors.EVENT_READ, data=("listen", None))

        try:
            while self._running:
                events = sel.select(timeout=0.5)
                for key, _ in events:
                    kind, payload = key.data
                    if kind == "listen":
                        try:
                            conn, _ = sock.accept()
                        except BlockingIOError:
                            continue
                        conn.settimeout(CLIENT_CONNECTION_TIMEOUT)
                        keep_open = False
                        try:
                            keep_open = bool(self._handle_connection(conn))
                        except Exception as e:
                            logger.error(
                                f"[WeightCacheDaemon gpu={self.gpu_id}] "
                                f"Error handling connection: {e}",
                                exc_info=True,
                            )
                        finally:
                            if not keep_open:
                                conn.close()
                    elif kind == "lease":
                        pool = getattr(self, "allocation_pool", None)
                        if pool is not None:
                            expired, released = pool.on_lease_fd_event(
                                payload, on_expired=self._unregister_lease_fd
                            )
                            if expired and released:
                                logger.info(
                                    "[WeightCacheDaemon gpu=%s] lease EOF released %d allocation(s)",
                                    self.gpu_id,
                                    released,
                                )
        finally:
            self._selector = None
            sel.close()
            worker = getattr(self, "_ingest_worker", None)
            if worker is not None:
                worker.close()
                self._ingest_worker = None
            pool = getattr(self, "allocation_pool", None)
            if pool is not None:
                pool.close_all()
            sock.close()
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)
            if os.path.exists(self.ready_path):
                os.unlink(self.ready_path)
            logger.info(f"[WeightCacheDaemon gpu={self.gpu_id}] Shutdown complete")

    def _handle_connection(self, conn: socket.socket):
        """Handle a single client connection."""
        req = recv_msg(conn)

        _HANDSHAKE_REQUIRED = (
            "lookup",
            "lookup_composite",
            "fetch",
            "fetch_delta",
            "evict",
            "reload_from_path",
            "ingest_stream",
            "rebalance_experts",
            "status",
        )
        try:
            handshake = req.get("type") == "handshake"
            if handshake:
                check_protocol_version(req.get("protocol_version"))
                send_msg(conn, {"status": "ok", "protocol_version": PROTOCOL_VERSION})
                req = recv_msg(conn)
            if req.get("type") in _HANDSHAKE_REQUIRED and not handshake:
                # A snapshot is described and served only after the versions
                # matched on this connection.
                raise ProtocolVersionError(
                    f"A {req.get('type')} request must follow the protocol handshake"
                )
        except ProtocolVersionError as e:
            send_msg(
                conn,
                {
                    "status": "protocol_mismatch",
                    "protocol_version": PROTOCOL_VERSION,
                    "message": str(e),
                },
            )
            return

        req_type = req.get("type")

        if req_type == "lookup":
            # The version published for the engine's LoadSpec (its digest is
            # the tag), or via Phase 3 Tier 0 content_digest alias for pure-
            # replica DP scaling (DP=1 <-> DP=2/4/8), or the daemon's own
            # LoadSpec so the engine can say which fields differ.
            tier0_hit_digest = None
            manifest = self.registry and self.registry.find(
                req.get("tag"), req.get("group_tag"), version=req.get("version")
            )
            if (
                manifest is None
                and self.registry is not None
                and isinstance(req.get("tier0_tag"), str)
                and isinstance(req.get("tier0_group_tag"), str)
            ):
                manifest = self.registry.find(
                    req["tier0_tag"],
                    req["tier0_group_tag"],
                    version=req.get("version"),
                )
                if manifest is not None:
                    tier0_hit_digest = req["tier0_tag"]
            if manifest is None:
                role = req.get("role")
                configs_by_role = getattr(self, "_configs_by_role", None) or {}
                cfg = (
                    configs_by_role.get(role, self.config)
                    if isinstance(role, str)
                    else self.config
                )
                send_msg(
                    conn,
                    {
                        "status": "mismatch",
                        "protocol_version": PROTOCOL_VERSION,
                        "config": cfg,
                    },
                )
            else:
                ans = self._lookup_answer(manifest)
                if tier0_hit_digest is not None:
                    ans["tier0_matched_tag"] = manifest.spec_digest
                    ans["tier0_content_digest"] = tier0_hit_digest
                send_msg(conn, ans)

        elif req_type == "lookup_composite":
            # Phase 3 Tier 1 cross-parallelism: return this daemon's published
            # CompositeManifest for the same checkpoint_id + role regardless of
            # parallelism topology (enabling PP/EP/TP resharding & P<->D switch).
            req_ckpt = req.get("checkpoint_id")
            req_role = req.get("role", "target")
            matched_entry = None
            if isinstance(req_ckpt, str) and isinstance(req_role, str):
                for tag_k, entry in self._composite_by_tag.items():
                    ver_k, ckpt_k, role_k, comp_b, snap_b = entry
                    if ckpt_k != req_ckpt or role_k != req_role:
                        continue
                    # Confirm the snapshot version is STILL the latest visible
                    # version in registry (never serve stale pre-EPLB/pre-RL v0).
                    if (
                        self.registry is not None
                        and self.registry.transport(tag_k, ver_k) is not None
                        and ver_k in self.registry.visible_versions().values()
                    ):
                        matched_entry = (tag_k, ver_k, comp_b, snap_b)
                        break
            if matched_entry is None:
                send_msg(
                    conn,
                    {
                        "status": "miss",
                        "protocol_version": PROTOCOL_VERSION,
                    },
                )
            else:
                tag_k, ver_k, comp_b, snap_b = matched_entry
                send_msg(
                    conn,
                    {
                        "status": "found",
                        "protocol_version": PROTOCOL_VERSION,
                        "tag": tag_k,
                        "version": ver_k,
                        "transport": self.transport_name,
                        "device_uuid": self.device_uuid,
                        "composite_manifest": comp_b,
                        "manifest": snap_b,
                    },
                )

        elif req_type in ("fetch", "fetch_delta"):
            tag = req.get("tag")
            version = req.get("version")
            transport = self.registry and self.registry.transport(tag, version)
            if transport is None:
                send_msg(
                    conn,
                    {
                        "status": "error",
                        "protocol_version": PROTOCOL_VERSION,
                        "message": f"no published version {version!r}",
                    },
                )
                return
            alloc_indices = None
            if req_type == "fetch_delta":
                alloc_indices = req.get("alloc_indices")
                if not isinstance(alloc_indices, list) or not all(
                    isinstance(i, int) and not isinstance(i, bool)
                    for i in alloc_indices
                ):
                    send_msg(
                        conn,
                        {
                            "status": "error",
                            "protocol_version": PROTOCOL_VERSION,
                            "message": f"invalid alloc_indices: {alloc_indices!r}",
                        },
                    )
                    return
            self._send_fetch_with_optional_lease(
                conn,
                tag=tag,
                version=version,
                transport=transport,
                alloc_indices=alloc_indices,
                request_lease=bool(req.get("lease", req_type == "fetch_delta")),
            )

        elif req_type == "evict":
            pool = getattr(self, "allocation_pool", None)
            self._reap_expired_leases()
            keep_vis = bool(req.get("keep_visible", False))
            skip_leased = bool(req.get("skip_leased", keep_vis))
            leased_keys = (
                pool.leased_version_keys()
                if (skip_leased and pool is not None and hasattr(pool, "leased_version_keys"))
                else set()
            )
            evicted = (
                self.registry.evict(
                    tag=req.get("tag"),
                    version=req.get("version"),
                    keep_visible=keep_vis,
                    exclude_keys=leased_keys,
                )
                if self.registry is not None
                else []
            )
            released_allocs = 0
            for t, v, transport in evicted:
                if pool is not None and pool.version_alloc_ids((t, v)) is not None:
                    released_allocs += pool.unpin_version((t, v))
                else:
                    try:
                        transport.close()
                    except Exception:
                        logger.exception("Error closing evicted transport %s:%s", t, v)
            send_msg(
                conn,
                {
                    "status": "ok",
                    "protocol_version": PROTOCOL_VERSION,
                    "evicted_count": len(evicted),
                    "released_allocs": released_allocs,
                    "live_bytes": pool.live_bytes if pool is not None else 0,
                    "active_leases": pool.active_lease_count if pool is not None else 0,
                },
            )

        elif req_type == "reload_from_path":
            reload_fn = getattr(self, "_reload_fn", None)
            if reload_fn is None:
                send_msg(
                    conn,
                    {
                        "status": "error",
                        "protocol_version": PROTOCOL_VERSION,
                        "message": "reload_from_path is not configured on this daemon",
                    },
                )
                return
            op_id = req.get("op_id") or uuid.uuid4().hex
            parent_version = req.get("parent_version")
            model_path = req.get("model_path")
            role = req.get("role")
            worker = self._ensure_ingest_worker()
            futures = getattr(self, "_ingest_futures", None)
            if futures is None:
                futures = {}
                self._ingest_futures = futures
            kwargs: Dict[str, Any] = {
                "model_path": model_path,
                "op_id": op_id,
                "parent_version": parent_version,
            }
            if role is not None:
                kwargs["role"] = role
            fut = worker.submit(
                op_id=op_id,
                parent_version=parent_version,
                fn=lambda kw=kwargs: reload_fn(**kw),
            )
            futures[op_id] = fut
            send_msg(
                conn,
                {
                    "status": "accepted",
                    "protocol_version": PROTOCOL_VERSION,
                    "op_id": op_id,
                },
            )

        elif req_type == "ingest_stream":
            role = req.get("role", "target")
            ctx_map = getattr(self, "_reload_ctx_by_role", None) or {}
            ctx = ctx_map.get(role)
            if not ctx:
                send_msg(
                    conn,
                    {
                        "status": "error",
                        "protocol_version": PROTOCOL_VERSION,
                        "message": f"ingest_stream is not configured for role={role!r}",
                    },
                )
                return False
            op_id = req.get("op_id")
            parent_version = req.get("parent_version")
            self._start_streaming_ingest_session(
                conn=conn,
                op_id=op_id or uuid.uuid4().hex,
                parent_version=parent_version,
                role=role,
                expected_keys=ctx.get("expected_keys"),
                direct_vmm=bool(req.get("direct_vmm", False)),
                zero_copy_ipc=bool(req.get("zero_copy_ipc", False)),
            )
            return True

        elif req_type == "rebalance_experts":
            role = req.get("role", "target")
            ctx_map = getattr(self, "_reload_ctx_by_role", None) or {}
            ctx = ctx_map.get(role)
            if not ctx or ctx.get("routed_index") is None:
                send_msg(
                    conn,
                    {
                        "status": "error",
                        "protocol_version": PROTOCOL_VERSION,
                        "message": f"rebalance_experts is not available for role={role!r} (no moe_routed VMM index)",
                    },
                )
                return False
            new_rows = req.get("new_physical_to_logical_map")
            if not isinstance(new_rows, list) or not new_rows:
                send_msg(
                    conn,
                    {
                        "status": "error",
                        "protocol_version": PROTOCOL_VERSION,
                        "message": "rebalance_experts requires non-empty new_physical_to_logical_map",
                    },
                )
                return False
            op_id = req.get("op_id") or uuid.uuid4().hex
            parent_version = req.get("parent_version")
            worker = self._ensure_ingest_worker()
            futures = getattr(self, "_ingest_futures", None)
            if futures is None:
                futures = {}
                self._ingest_futures = futures
            fut = worker.submit(
                op_id=op_id,
                parent_version=parent_version,
                fn=lambda nr=new_rows, oid=op_id, pv=parent_version, r=role: self._rebalance_experts_impl(
                    new_physical_to_logical_map=nr,
                    op_id=oid,
                    parent_version=pv,
                    role=r,
                ),
            )
            futures[op_id] = fut
            send_msg(
                conn,
                {
                    "status": "accepted",
                    "protocol_version": PROTOCOL_VERSION,
                    "op_id": op_id,
                },
            )

        elif req_type == "status":
            pool = getattr(self, "allocation_pool", None)
            self._reap_expired_leases()
            worker = getattr(self, "_ingest_worker", None)
            resp: Dict[str, Any] = {
                "status": "ok",
                "protocol_version": PROTOCOL_VERSION,
                "visible_versions": (
                    self.registry.visible_versions()
                    if self.registry is not None
                    else {}
                ),
                "pinned_versions": (
                    self.registry.pinned_versions()
                    if self.registry is not None
                    else []
                ),
                "active_leases": pool.active_lease_count if pool is not None else 0,
                "live_allocs": pool.live_alloc_count if pool is not None else 0,
                "live_bytes": pool.live_bytes if pool is not None else 0,
                "in_flight_op_id": worker.in_flight_op_id if worker is not None else None,
            }
            op_id = req.get("op_id")
            if op_id is not None:
                futures = getattr(self, "_ingest_futures", None) or {}
                fut = futures.get(op_id)
                if fut is None:
                    resp["op_status"] = "unknown"
                elif not fut.done():
                    resp["op_status"] = "pending"
                else:
                    exc = fut.exception()
                    if exc is not None:
                        resp["op_status"] = "failed"
                        resp["op_error"] = repr(exc)
                    else:
                        resp["op_status"] = "succeeded"
                        resp["op_result"] = fut.result()
            send_msg(conn, resp)

        elif req_type == "ping":
            send_msg(conn, {"status": "ok", "protocol_version": PROTOCOL_VERSION})

        else:
            send_msg(
                conn,
                {
                    "status": "error",
                    "protocol_version": PROTOCOL_VERSION,
                    "message": f"Unknown request type: {req_type}",
                },
            )

    def shutdown(self):
        """Release GPU memory and clean up."""
        if dist.is_initialized():
            dist.destroy_process_group()
        if self.model is not None:
            del self.model
            self.model = None
        models = getattr(self, "_models", None)
        if models is not None:
            models.clear()
        self.registry = None  # its transports hold the published storages
        backends = list(getattr(self, "_transport_backends", None) or ())
        if (
            self.transport_backend is not None
            and self.transport_backend not in backends
        ):
            backends.append(self.transport_backend)
        if hasattr(self, "_transport_backends"):
            self._transport_backends.clear()
        self.transport_backend = None
        for backend in backends:
            backend.close()
        current_platform.empty_cache()
        self._running = False


def run_weight_cache_daemon(
    server_args: "ServerArgs",
    gpu_id: int,
    tp_rank: int,
    pp_rank: int,
    dist_init_method: Optional[str] = None,
):
    """Entry point for running a weight cache daemon process."""
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [Daemon gpu={gpu_id} tp_rank={tp_rank}] %(levelname)s %(message)s",
    )

    # Die if our parent (the engine or the standalone launcher that spawned us)
    # dies, even on SIGKILL/OOM-kill. Without this an orphaned daemon keeps a
    # full weight copy pinned in GPU memory and its live-PID .ready file blocks
    # the next launch — the opposite of fast recovery.
    from sglang.srt.utils import kill_itself_when_parent_died

    kill_itself_when_parent_died()

    daemon = WeightCacheDaemon(
        server_args=server_args,
        gpu_id=gpu_id,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        dist_init_method=dist_init_method,
    )

    daemon.load()
    _await_cluster_ready_to_serve(
        timeout=resolving_view(server_args).weight_cache_timeout
    )
    daemon.serve()


def _await_cluster_ready_to_serve(timeout: int) -> None:
    if timeout <= 0:
        # Gloo reads timedelta(0) as its wait-forever sentinel.
        raise ValueError(f"--weight-cache-timeout must be positive, got {timeout}")

    try:
        # Gate publication on the full PP×TP daemon world.
        dist.monitored_barrier(
            group=get_parallel().world_group.cpu_group,
            timeout=datetime.timedelta(seconds=timeout),
            wait_all_ranks=True,
        )
    except RuntimeError:
        logger.exception(
            "[weight_cache] cluster readiness barrier failed; exiting without serving."
        )
        # Process-group teardown can block after a failed collective.
        os._exit(1)


def spawn_weight_cache_daemon(
    server_args: "ServerArgs",
    *,
    gpu_id: int,
    tp_rank: int,
    pp_rank: int,
    dist_init_method: str,
):
    """Start one daemon from the complete resolved server configuration."""
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=run_weight_cache_daemon,
        args=(server_args, gpu_id, tp_rank, pp_rank, dist_init_method),
    )
    proc.start()
    return proc


def launch_weight_cache_daemons(
    server_args: "ServerArgs",
    dist_init_method: Optional[str] = None,
    timeout: int = 1800,
    force: bool = False,
):
    """Launch weight cache daemon processes for this node's PP×TP ranks.

    For single-node (nnodes=1): spawns pp_size * tp_size daemons.
    For multi-node (nnodes>1): spawns this node's share of PP×TP daemons,
    mapping local gpu_id to the correct global (pp_rank, tp_rank).

    Uses ``multiprocessing`` with the ``spawn`` start method. The child starts
    in a clean interpreter and receives the complete resolved ``ServerArgs``
    through pickle, avoiding a second hand-maintained CLI configuration path.

    Usage (single-node):
        python -m sglang.srt.weight_cache.daemon \\
            --model-path /path/to/model --tp-size 4

    Usage (multi-node, run on each node):
        # Node 0:
        python -m sglang.srt.weight_cache.daemon \\
            --model-path /path/to/model --tp-size 16 \\
            --nnodes 2 --node-rank 0 \\
            --dist-init-method tcp://node0-ip:29500

        # Node 1:
        python -m sglang.srt.weight_cache.daemon \\
            --model-path /path/to/model --tp-size 16 \\
            --nnodes 2 --node-rank 1 \\
            --dist-init-method tcp://node0-ip:29500
    """
    cfg = resolving_view(server_args)
    import socket as sock_mod

    # Replicate _calculate_rank_ranges logic from engine.py
    pp_size_per_node = max(cfg.pp_size // cfg.nnodes, 1)
    nnodes_per_pp_rank = max(cfg.nnodes // cfg.pp_size, 1)
    pp_rank_range = range(
        pp_size_per_node * (cfg.node_rank // nnodes_per_pp_rank),
        pp_size_per_node * (cfg.node_rank // nnodes_per_pp_rank + 1),
    )
    nnodes_per_tp_group = nnodes_per_pp_rank
    tp_size_per_node = cfg.tp_size // nnodes_per_tp_group
    tp_rank_range = range(
        tp_size_per_node * (cfg.node_rank % nnodes_per_tp_group),
        tp_size_per_node * (cfg.node_rank % nnodes_per_tp_group + 1),
    )

    if cfg.nnodes > 1 and dist_init_method is None:
        raise ValueError(
            "dist_init_method is required for multi-node weight cache daemons. "
            "Use --dist-init-method tcp://<node0-ip>:<port> to specify the "
            "rendezvous address accessible from all nodes."
        )

    # Auto-allocate a free port for the distributed init method
    if dist_init_method is None:
        with sock_mod.socket(sock_mod.AF_INET, sock_mod.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            free_port = s.getsockname()[1]
        dist_init_method = f"tcp://127.0.0.1:{free_port}"

    # Validate and clean up stale .ready/.sock files from prior runs.
    for pp_rank in pp_rank_range:
        for tp_rank in tp_rank_range:
            gpu_id = compute_local_gpu_id(
                pp_rank,
                tp_rank,
                pp_size_per_node,
                tp_size_per_node,
                base_gpu_id=cfg.base_gpu_id,
                gpu_id_step=cfg.gpu_id_step,
            )
            cleanup_stale_daemon_files(
                current_platform.get_device_uuid(gpu_id), force=force
            )

    procs = []
    for pp_rank in pp_rank_range:
        for tp_rank in tp_rank_range:
            gpu_id = compute_local_gpu_id(
                pp_rank,
                tp_rank,
                pp_size_per_node,
                tp_size_per_node,
                base_gpu_id=cfg.base_gpu_id,
                gpu_id_step=cfg.gpu_id_step,
            )
            proc = spawn_weight_cache_daemon(
                server_args,
                gpu_id=gpu_id,
                tp_rank=tp_rank,
                pp_rank=pp_rank,
                dist_init_method=dist_init_method,
            )
            procs.append(proc)
            logger.info(
                f"Launched weight cache daemon gpu={gpu_id} "
                f"pp_rank={pp_rank} tp_rank={tp_rank} pid={proc.pid}"
            )

    # Wait for all daemons on this node to become ready
    num_daemons = len(procs)
    check_interval = 2
    start_time = time.time()
    for pp_rank in pp_rank_range:
        for tp_rank in tp_rank_range:
            gpu_id = compute_local_gpu_id(
                pp_rank,
                tp_rank,
                pp_size_per_node,
                tp_size_per_node,
                base_gpu_id=cfg.base_gpu_id,
                gpu_id_step=cfg.gpu_id_step,
            )
            ready_path = get_ready_path(current_platform.get_device_uuid(gpu_id))
            while not os.path.exists(ready_path):
                time.sleep(check_interval)
                if time.time() - start_time > timeout:
                    logger.error(
                        f"Weight cache daemon pp_rank={pp_rank} tp_rank={tp_rank} "
                        f"did not become ready within {timeout}s"
                    )
                    for p in procs:
                        p.terminate()
                    raise TimeoutError(
                        f"Weight cache daemon pp_rank={pp_rank} tp_rank={tp_rank} "
                        f"did not become ready within {timeout}s"
                    )
                # Check if any daemon exited prematurely
                for p in procs:
                    if not p.is_alive():
                        logger.error(
                            f"Weight cache daemon exited prematurely "
                            f"with code {p.exitcode}"
                        )
                        for other in procs:
                            if other.is_alive():
                                other.terminate()
                        raise RuntimeError(
                            f"Weight cache daemon exited prematurely "
                            f"with code {p.exitcode}"
                        )
            logger.info(
                f"Weight cache daemon pp_rank={pp_rank} tp_rank={tp_rank} is ready"
            )

    logger.info(
        f"All {num_daemons} weight cache daemons on node {cfg.node_rank} are ready "
        f"(pp_ranks={pp_rank_range.start}..{pp_rank_range.stop - 1}, "
        f"tp_ranks={tp_rank_range.start}..{tp_rank_range.stop - 1}, "
        f"dist_init_method={dist_init_method})"
    )

    # Monitor daemons and, the moment any one exits, terminate the rest and
    # raise. A serial proc.join() would not notice a
    # mid-list death (e.g. procs[1] dying while procs[0] is still alive) until
    # the earlier proc happened to exit, and it never surfaced the failure.
    exited = None
    try:
        while exited is None:
            for proc in procs:
                if not proc.is_alive():
                    exited = proc
                    break
            else:
                time.sleep(1)
                continue
    except KeyboardInterrupt:
        logger.info("Received KeyboardInterrupt, shutting down daemons")
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
        for proc in procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join()
        logger.info("All weight cache daemons have been terminated")

    if exited is not None:
        raise RuntimeError(
            f"Weight cache daemon (pid={exited.pid}) exited with code "
            f"{exited.exitcode}; terminated the remaining daemons."
        )


def _prepare_daemon_server_argv(server_argv: list[str]) -> list[str]:
    """Allow starting a standalone base-model daemon with bare ``--enable-lora``
    without requiring ``--lora-paths`` or ``--max-lora-rank`` /
    ``--lora-target-modules``.

    When ``--lora-paths`` is passed without ``--enable-lora``, ``build_load_spec``
    already resolves ``enable_lora`` from whether the parsed ``lora_paths`` list
    is non-empty, matching engine-side ``check_lora_server_args``.
    """
    argv = list(server_argv)
    has_enable_lora = any(
        a == "--enable-lora" or a.startswith("--enable-lora=") for a in argv
    )
    if not has_enable_lora:
        return argv
    has_paths = any(a == "--lora-paths" or a.startswith("--lora-paths=") for a in argv)
    has_rank = any(
        a == "--max-lora-rank" or a.startswith("--max-lora-rank=") for a in argv
    )
    has_targets = any(
        a == "--lora-target-modules" or a.startswith("--lora-target-modules=")
        for a in argv
    )
    if not has_paths:
        if not has_rank:
            argv += ["--max-lora-rank", "8"]
        if not has_targets:
            argv += ["--lora-target-modules", "all"]
    return argv


if __name__ == "__main__":
    worker_parser = argparse.ArgumentParser(add_help=False)
    WeightCacheDaemonArgs.add_cli_args(worker_parser)
    worker_ns, server_argv = worker_parser.parse_known_args()

    from sglang.srt.server_args import prepare_server_args

    server_args = prepare_server_args(_prepare_daemon_server_argv(server_argv))
    daemon_args = WeightCacheDaemonArgs.from_cli_args(worker_ns)
    if daemon_args.gpu_id is not None or daemon_args.tp_rank is not None:
        gpu_id = (
            daemon_args.gpu_id
            if daemon_args.gpu_id is not None
            else daemon_args.tp_rank
        )
        tp_rank = (
            daemon_args.tp_rank
            if daemon_args.tp_rank is not None
            else daemon_args.gpu_id
        )
        cleanup_stale_daemon_files(
            current_platform.get_device_uuid(gpu_id),
            force=daemon_args.force,
        )
        run_weight_cache_daemon(
            server_args,
            gpu_id=gpu_id,
            tp_rank=tp_rank,
            pp_rank=daemon_args.pp_rank,
            dist_init_method=daemon_args.dist_init_method,
        )
    else:
        launch_weight_cache_daemons(
            server_args,
            dist_init_method=daemon_args.dist_init_method,
            timeout=daemon_args.timeout,
            force=daemon_args.force,
        )
