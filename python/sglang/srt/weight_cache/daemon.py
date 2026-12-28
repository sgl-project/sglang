# SPDX-License-Identifier: Apache-2.0
"""Weight Cache Daemon — a persistent process that holds post-quantized,
TP-sharded model weights in GPU memory and serves them via pluggable transport backends.

Each GPU runs one daemon process for its TP rank. The daemon:
1. Loads model weights from disk (full pipeline: disk → TP shard → quantize)
2. Exports every parameter/buffer through the selected transport
   (--weight-cache-transport): CUDA IPC handles (torch_ipc), or CUDA VMM
   allocations shared as file descriptors (vmm_fd)
3. Serves transport entries over a Unix socket to requesting engine processes
4. Serves only an engine whose LoadSpec equals its own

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
import dataclasses
import datetime
import gc
import logging
import multiprocessing
import os
import signal
import socket
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_exec,
    get_parallel,
    get_spec,
    publish,
    spawn_world_rank,
)

from .coordinator import RankMessage, sync_ranks
from .protocol import (
    PROTOCOL_VERSION,
    ProtocolVersionError,
    check_ipc_quant_support,
    check_protocol_version,
    compute_global_rank,
    compute_local_gpu_id,
    get_ready_path,
    get_socket_path,
    load_spec_mismatches,
    recv_msg,
    resolve_cache_quantization,
    send_msg,
    weight_cache_incompatibility,
)
from .transport import (
    TORCH_IPC_BACKEND,
    VMM_FD_BACKEND,
    check_hip_vmm_support,
    create_daemon_transport_backend,
    resolve_daemon_transport,
)
from .utils import cleanup_stale_daemon_files, load_format_identity

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.server_args import ServerArgs

# Per-connection timeout for the serial serve loop. A client exchange is tiny
# (a config dict + IPC handle metadata), so this generous bound never trips a
# healthy client, yet guarantees one hung/dead peer can't stall the other
# engine ranks indefinitely.
CLIENT_CONNECTION_TIMEOUT = 30.0


def destroy_nccl_communicators() -> List[str]:
    """Destroy the NCCL communicators (PyNccl) of this process's groups.

    A group of more than one rank creates one when it is built and connects it
    with a warm-up all-reduce, for the collectives of a forward pass, which a
    daemon never runs. Loading registers no NCCL window on it (symmetric memory
    is for forward passes). PyNccl has no teardown of its own: dropping it, as
    GroupCoordinator.destroy() does, keeps the communicator and its buffers
    until the process exits.

    ncclCommDestroy can wait for the communicator's other ranks, so every rank
    must call this at the same point. The groups go in registration order,
    which model-parallel initialization makes the same on every rank. The
    groups keep everything else. Returns the names of the groups whose
    communicator was destroyed.
    """
    from sglang.srt.distributed import parallel_state

    destroyed = []
    for ref in list(parallel_state._groups.values()):
        group = ref()
        comm = group.get_available_pynccl_comm() if group is not None else None
        if comm is None:
            continue
        # From here on the group has no PyNccl, and a stale reference can
        # neither be enabled again nor reach the destroyed communicator.
        group.pynccl_comm = None
        handle, comm.comm = comm.comm, None
        comm.available, comm.disabled = False, True
        comm.nccl.ncclCommDestroy(handle)
        destroyed.append(group.unique_name)
    return destroyed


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

    publication_id: Optional[str] = None

    snapshot_publisher = None

    def __init__(
        self,
        server_args: "ServerArgs",
        gpu_id: int,
        tp_rank: int,
        pp_rank: int,
        dist_init_method: Optional[str] = None,
    ):
        self.server_args = server_args
        # Resolution can still change fields read below (e.g. dtype), and the
        # engine compares them via LoadSpec; a resolved record is kept as is.
        server_args.resolve_once()
        cfg = resolving_view(server_args)
        self.model_path = cfg.model_path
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
        self.transport_name = resolve_daemon_transport(cfg.weight_cache_transport)

        device_uuid = current_platform.get_device_uuid(gpu_id)
        self.socket_path = get_socket_path(device_uuid)
        self.ready_path = get_ready_path(device_uuid)

        self.model = None
        self.config: Optional[Dict[str, Any]] = None  # this rank's LoadSpec, as a dict
        # name -> transport-specific tensor entry metadata (shape/dtype/is_param + payload metadata)
        self.state_entries: Dict[str, Dict[str, Any]] = {}
        self.preloaded_weights_bytes = 0
        self.transport_backend = None

    def _init_distributed(self, server_args, model_config):
        """Initialize the distributed backend required for model loading.

        Uses the same world_size/rank formula as the engine:
            world_size = tp_size * pp_size
            rank = tp_size * pp_rank + tp_rank
        """
        from sglang.srt.distributed.bootstrap import _set_all_reduce_flags
        from sglang.srt.distributed.parallel_state import (
            init_distributed_environment,
            initialize_model_parallel,
            model_parallel_is_initialized,
        )
        from sglang.srt.utils import monkey_patch_p2p_access_check

        if model_parallel_is_initialized():
            logger.info(
                f"[WeightCacheDaemon gpu={self.gpu_id}] "
                f"Distributed already initialized, skipping"
            )
            return

        # Group construction must use the same collective backends as the client.
        if not get_parallel().enable_p2p_check:
            monkey_patch_p2p_access_check()
        _set_all_reduce_flags()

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
        from .config import check_export_placement

        # A raw loader can run its own collectives. Only the local export is
        # safe to catch and report to the other owners.
        spec, memory_before_load, snapshot_loader = self._load_weights()
        if snapshot_loader is not None:
            current_platform.synchronize()
            self._release_vmm_model()
            manifest = snapshot_loader.publish_snapshot()
            self.publication_id = manifest.version
            logger.info(
                "Published VMM snapshot %s (%d storages)",
                manifest.version,
                len(manifest.storages),
            )
            return
        try:
            check_export_placement(spec)
            self._export_weights(memory_before_load, spec.quant_method)
            message = RankMessage(
                agree=msgspec.msgpack.encode(
                    (spec.digest(include_rank=False), self.transport_backend.name)
                ),
                payload=os.urandom(16) if self.pp_rank == self.tp_rank == 0 else b"",
            )
        except Exception as exc:
            logger.exception("Weight cache export failed")
            message = RankMessage(error=repr(exc))
        # A fresh leader nonce distinguishes successive exports of one spec.
        self.publication_id = self._sync_publication(message)[0].payload.hex()

    def _load_weights(self):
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
        # message before touching the device. vmm_fd copies the weights into
        # allocations of its own, so it works with either allocator setting.
        if self.transport_name == TORCH_IPC_BACKEND:
            self._assert_ipc_compatible_allocator()
        current_platform.set_device(current_platform.get_device(self.gpu_id))

        # Reduce thread contention during multi-process loading
        torch.set_num_threads(1)

        # Lazy imports to avoid circular dependencies and speed up startup
        from sglang.srt.configs.device_config import DeviceConfig
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.model_loader.loader import get_model_loader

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
        from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
        from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
        from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            prepare_model_config_for_construction,
        )

        from .config import build_load_spec, path_checkpoint_id, supports_vmm_snapshot

        # Weight post-processing reads these process-wide kernel choices (such as
        # the AITER expert shuffle), so set them as the scheduler does before loading.
        initialize_moe_config()
        initialize_fp8_gemm_config()
        initialize_fp4_gemm_config()
        initialize_bf16_gemm_config()

        # Initialize distributed backend for model loading
        # (must be done after server_args and model_config are available)
        # Build model config first, then init distributed. Build it from the
        # same server args as the engine, so both hash the same HF config.
        model_config = ModelConfig.from_server_args(server_args)

        quant_method, quant_config = resolve_cache_quantization(model_config)

        # Refuse unsupported quant methods before creating distributed groups
        # or touching model weights.
        check_ipc_quant_support(
            quant_method,
            quant_config,
            where="daemon",
            model_config=model_config,
            device=current_platform.get_device(self.gpu_id),
        )
        check_hip_vmm_support(self.transport_name, quant_method)
        # Refuse incompatible launch modes before creating distributed groups.
        if reason := weight_cache_incompatibility(
            speculative_algorithm=get_spec().speculative_algorithm,
            elastic_ep_backend=get_exec().moe.elastic_ep_backend,
            enable_eplb=bool(get_exec().moe.enable_eplb),
        ):
            raise ValueError(reason)

        # The initialized groups are the authority for rank identity. This
        # avoids maintaining a second copy of the model-parallel hierarchy.
        self._init_distributed(server_args, model_config)
        self._initialize_eplb_expert_location_metadata(model_config)
        # Describe the weights before loading them. Loading may mutate
        # hf_config.quantization_config (e.g. via process_weights_after_loading),
        # which would produce a different hash than what the engine computes
        # from the original config.
        try:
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
            spec = build_load_spec(
                model_config,
                checkpoint_id=path_checkpoint_id(),
                device=torch.device(current_platform.device_type, self.gpu_id),
            )
            # Two formats can select the same files but use different collectives.
            use_snapshot = (
                self.transport_name == VMM_FD_BACKEND
                and supports_vmm_snapshot(spec, self.load_format)
            )
            # Probe the selected implementation before any rank loads weights.
            if use_snapshot:
                from .local_daemon import LocalDaemonPublisher

                self.snapshot_publisher = LocalDaemonPublisher.for_device(self.gpu_id)
            else:
                self.transport_backend = create_daemon_transport_backend(
                    self.transport_name, self.gpu_id
                )
            settings = (
                self.transport_name,
                use_snapshot,
                spec.digest(include_rank=False),
                load_format_identity(self.load_format),
            )
            message = RankMessage(agree=msgspec.msgpack.encode(settings))
        except Exception as exc:
            self._sync_publication(RankMessage(error=repr(exc)))
            raise
        self._sync_publication(message)
        self.config = msgspec.to_builtins(spec)

        current_platform.empty_cache()
        memory_before_load = torch.cuda.memory_reserved(self.gpu_id)

        # Build load config
        load_config = LoadConfig(
            load_format=self.load_format,
            model_loader_extra_config=self.model_loader_extra_config,
            tp_rank=self.tp_rank,
        )

        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
            f"Loading model from disk: {self.model_path}"
        )
        tic = time.perf_counter()

        # Load model using DefaultModelLoader (includes TP sharding + quant post-process)
        from sglang.srt.model_loader.loader import resolve_model_shared_experts
        from sglang.srt.runtime_context import get_model

        # No runner selects this model's values: bind its layout for the build.
        shared_experts = resolve_model_shared_experts(model_config, load_config)
        if use_snapshot:
            from .snapshot_loader import SnapshotLoader, SnapshotSelection

            loader = SnapshotLoader(
                dataclasses.replace(
                    load_config, fallback_load_format=load_config.load_format
                ),
                publisher=self.snapshot_publisher,
                selection=SnapshotSelection(spec, version=None),
            )
        else:
            loader = get_model_loader(
                load_config=load_config, model_config=model_config
            )
        with get_model().override(shared_experts=shared_experts):
            self.model = loader.load_model(
                model_config=model_config,
                device_config=DeviceConfig(current_platform.device_type, self.gpu_id),
            )

        elapsed = time.perf_counter() - tic
        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
            f"Model loaded from disk in {elapsed:.2f}s"
        )

        return spec, memory_before_load, loader if use_snapshot else None

    def _export_weights(self, memory_before_load: int, quant_method: str) -> None:
        # Ensure every post-processing kernel has retired before we export the
        # memory: clients map these tensors (and must treat them as read-only)
        # and would otherwise risk observing half-written weights.
        current_platform.synchronize()
        current_platform.empty_cache()
        self.preloaded_weights_bytes = max(
            0, torch.cuda.memory_reserved(self.gpu_id) - memory_before_load
        )

        # Export all parameters and buffers through the transport backend
        self._export_state(
            preserve_aiter_shuffle=(
                self.transport_name == VMM_FD_BACKEND
                and current_platform.is_rocm()
                and not quant_method
            )
        )
        if self.transport_name == VMM_FD_BACKEND:
            # The packed weights live in cuMemCreate allocations, which the
            # caching allocator does not count. Add them to what it still
            # holds (originals that something else kept alive, if any).
            current_platform.empty_cache()
            self.preloaded_weights_bytes = (
                max(0, torch.cuda.memory_reserved(self.gpu_id) - memory_before_load)
                + self.transport_backend.exported_bytes
            )

        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
            f"Exported {len(self.state_entries)} tensors "
            f"(transport={self.transport_name}, "
            f"preloaded_weights_bytes={self.preloaded_weights_bytes})."
        )

    def _sync_publication(self, message: RankMessage) -> list[RankMessage]:
        timeout = resolving_view(self.server_args).weight_cache_timeout
        if timeout <= 0:
            # Gloo reads timedelta(0) as its wait-forever sentinel.
            raise ValueError(f"--weight-cache-timeout must be positive, got {timeout}")
        group = get_parallel().world_group if dist.is_initialized() else None
        try:
            return sync_ranks(
                group=group,
                message=message,
                timeout=datetime.timedelta(seconds=timeout),
            )
        except RuntimeError:
            if group is None or group.world_size == 1:
                raise
            logger.exception(
                "Weight cache publication failed, exiting without serving."
            )
            # Process-group teardown can block after a failed collective.
            os._exit(1)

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

    def _release_vmm_model(self):
        # Packing consumes detached storage aliases. The daemon never runs
        # the model, so release its object graph before moving any bytes.
        if hasattr(self.model, "release_moe_layer_registry"):
            self.model.release_moe_layer_registry()
        self.model = None
        from sglang.srt.layers.rotary_embedding.factory import _ROPE_DICT

        # This process-wide cache also owns model buffers. The standalone
        # daemon loads one model and does not need to construct another.
        _ROPE_DICT.clear()
        gc.collect()

    def _export_state(self, *, preserve_aiter_shuffle=False):
        """Export model state entries through the selected transport backend."""
        self.state_entries.clear()

        # remove_duplicate=False so tied weights are recognized as parameters
        # under every name. state_dict() below emits both tied keys, and with the
        # deduped set the duplicate would be mis-registered as a buffer, not a
        # parameter, on the client.
        param_flags = {
            name: (
                preserve_aiter_shuffle
                and name.rsplit(".", 1)[-1] in ("w13_weight", "w2_weight")
                and getattr(param, "is_shuffled", False) is True
            )
            for name, param in self.model.named_parameters(remove_duplicate=False)
        }
        state_dict_names = set(self.model.state_dict().keys())

        # Comprehensions below leave no loop variable behind: with vmm_fd, a
        # leftover reference would keep its original alive while packing.

        # Export all items from state_dict (parameters + persistent buffers)
        state_tensors: Dict[str, Tuple[torch.Tensor, bool]] = {
            name: (tensor.data, name in param_flags)
            for name, tensor in self.model.state_dict().items()
        }

        # Also export non-persistent buffers (not in state_dict but needed
        # for inference, e.g. rotary embedding cos_sin_cache)
        state_tensors.update(
            (name, (buf.data, False))
            for name, buf in self.model.named_buffers()
            if name not in state_dict_names
        )
        non_persistent_count = len(state_tensors) - len(state_dict_names)

        if self.transport_name == VMM_FD_BACKEND:
            self._release_vmm_model()
        self.state_entries = self.transport_backend.prepare_export(state_tensors)
        if preserve_aiter_shuffle:
            for name, entry in self.state_entries.items():
                if param_flags.get(name):
                    entry["aiter_shuffled"] = True

        if self.transport_name == VMM_FD_BACKEND:
            # vmm_fd entries carry no handle blob: a client maps the packed
            # allocations, one fd each.
            exported = (
                f"{self.transport_backend.num_allocations} allocation(s), "
                f"{self.transport_backend.exported_bytes / (1 << 30):.2f} GiB"
            )
        else:
            # Approximate serialized metadata size (not payload-backed bytes).
            # Only the handle blob carries real weight, so measure it directly:
            # stringifying every entry would allocate a copy of all handles.
            total_bytes = sum(
                len(handle)
                for handle in (
                    entry.get("handle") for entry in self.state_entries.values()
                )
                if isinstance(handle, (str, bytes, bytearray))
            )
            exported = f"metadata size ~{total_bytes / 1024 / 1024:.1f} MB"
        logger.info(
            f"[WeightCacheDaemon gpu={self.gpu_id}] "
            f"Exported {len(self.state_entries)} tensors "
            f"({non_persistent_count} non-persistent buffers), "
            f"transport={self.transport_backend.name}, {exported}"
        )

    def _initialize_eplb_expert_location_metadata(self, model_config) -> None:
        """Build the same initial physical expert layout as the engine
        (ModelRunner.maybe_init_expert_location_metadata), with or without EPLB:
        a static --init-expert-location map places the experts in both."""
        from sglang.srt.eplb.expert_location import (
            compute_initial_expert_location_metadata,
            set_global_expert_location_metadata,
        )

        set_global_expert_location_metadata(
            compute_initial_expert_location_metadata(
                model_config=model_config,
                moe_ep_rank=get_parallel().moe_ep_rank,
            )
        )

    def release_nccl_communicators(self) -> None:
        """Destroy the NCCL communicators that only loading used
        (destroy_nccl_communicators); the exported weights stay as they are."""
        tic = time.perf_counter()
        destroyed = destroy_nccl_communicators()
        if destroyed:
            logger.info(
                f"[WeightCacheDaemon gpu={self.gpu_id} tp_rank={self.tp_rank}] "
                f"Destroyed the NCCL communicators of {destroyed}, which only "
                f"loading used, in {time.perf_counter() - tic:.2f}s"
            )

    def serve(self):
        """Block and serve IPC handles over Unix socket."""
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
        sock.listen(8)
        sock.settimeout(1.0)  # Allow periodic shutdown check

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

        signal.signal(signal.SIGTERM, _signal_handler)
        signal.signal(signal.SIGINT, _signal_handler)

        try:
            while self._running:
                try:
                    conn, _ = sock.accept()
                    # The listen-socket timeout above only bounds accept(); the
                    # accepted connection is blocking by default. Since we serve
                    # connections serially, a client that connects but never sends
                    # (or dies mid-send) would block recv_msg forever and stall
                    # every other engine rank. Bound each exchange instead.
                    conn.settimeout(CLIENT_CONNECTION_TIMEOUT)
                    try:
                        self._handle_connection(conn)
                    except Exception as e:
                        logger.error(
                            f"[WeightCacheDaemon gpu={self.gpu_id}] "
                            f"Error handling connection: {e}",
                            exc_info=True,
                        )
                    finally:
                        conn.close()
                except socket.timeout:
                    continue
        finally:
            sock.close()
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)
            if os.path.exists(self.ready_path):
                os.unlink(self.ready_path)
            logger.info(f"[WeightCacheDaemon gpu={self.gpu_id}] Shutdown complete")

    def _handle_connection(self, conn: socket.socket):
        """Handle a single client connection."""
        req = recv_msg(conn)
        publisher = self.snapshot_publisher

        try:
            if req.get("type") == "handshake":
                check_protocol_version(req.get("protocol_version"))
                send_msg(
                    conn,
                    {
                        "status": "ok",
                        "protocol_version": PROTOCOL_VERSION,
                        "transport_backend": (
                            publisher.backend_name
                            if publisher is not None
                            else self.transport_backend.name
                        ),
                        "publication_id": self.publication_id,
                    },
                )
                req = recv_msg(conn)

            if req.get("type") in ("fetch_state", "fetch_snapshot"):
                # Reject legacy clients before they reach config or IPC handling.
                check_protocol_version(req.get("protocol_version"))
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

        if req.get("type") == "query_config":
            # Configuration probes need no payload. A reader may opt into
            # receiving the manifest with this reply, before rank agreement.
            reply = {
                "status": "ok",
                "config": self.config,
                "publication_id": self.publication_id,
                "snapshot": publisher is not None,
            }
            if publisher is not None and req.get("accept_snapshot"):
                reply.update(manifest=publisher.encoded_manifest, pid=os.getpid())
            send_msg(conn, reply)

        elif req.get("type") == "fetch_snapshot":
            if (
                publisher is None
                or req.get("version") != self.publication_id
                or req.get("spec_digest") != publisher.spec_digest
            ):
                send_msg(conn, {"status": "error", "message": "Unknown VMM snapshot"})
                return
            send_msg(conn, {"status": "ok", "version": self.publication_id})
            publisher.transport.send(conn)

        elif req.get("type") == "fetch_state":
            # Client requests full state with IPC handles
            # (daemon, engine) value of every field that differs.
            mismatches = load_spec_mismatches(self.config, req["config"])
            if mismatches:
                logger.warning(
                    f"[WeightCacheDaemon gpu={self.gpu_id}] "
                    f"Config mismatch: {mismatches}"
                )
                send_msg(conn, {"status": "mismatch", "daemon_config": self.config})
                return

            if publisher is not None:
                if not req.get("accept_snapshot"):
                    send_msg(
                        conn,
                        {
                            "status": "error",
                            "message": "Upgrade the client to load VMM snapshots",
                        },
                    )
                    return
                send_msg(
                    conn,
                    {
                        "status": "ok",
                        "config": self.config,
                        "transport_backend": publisher.backend_name,
                        "manifest": publisher.encoded_manifest,
                        "pid": os.getpid(),
                        "publication_id": self.publication_id,
                    },
                )
                return

            logger.info(
                f"[WeightCacheDaemon gpu={self.gpu_id}] "
                f"Serving {len(self.state_entries)} tensors via "
                f"{self.transport_backend.name} transport"
            )
            self.transport_backend.send_fetch_state_response(
                conn,
                config=self.config,
                entries=self.state_entries,
                # PID so the client can watch daemon liveness: with
                # torch_ipc, if this process dies while clients hold IPC
                # mappings, their param.data (and any CUDA-graph-captured
                # addresses) dangle.
                pid=os.getpid(),
                preloaded_weights_bytes=self.preloaded_weights_bytes,
            )

        elif req.get("type") == "ping":
            send_msg(conn, {"status": "ok"})

        else:
            send_msg(
                conn,
                {
                    "status": "error",
                    "message": f"Unknown request type: {req.get('type')}",
                },
            )

    def shutdown(self):
        """Release GPU memory and clean up."""
        if dist.is_initialized():
            dist.destroy_process_group()
        if self.model is not None:
            del self.model
            self.model = None
        self.state_entries.clear()
        if self.snapshot_publisher is not None:
            self.snapshot_publisher.transport.close()
            self.snapshot_publisher = None
        if self.transport_backend is not None:
            # Release any model references before closing transport resources.
            self.transport_backend.close()
            self.transport_backend = None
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
    if dist.get_world_size() > 1:
        # Every rank is past loading: free what only loading used, before an
        # engine on this GPU sizes its KV cache, and publish once all have.
        # Destruction itself can wait for peers. Exit immediately on failure.
        daemon.release_nccl_communicators()
        daemon._sync_publication(RankMessage())
    daemon.serve()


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
    # Resolve here, as the engine does before it spawns its daemons: the rank
    # layout below and every child read the resolved record.
    server_args.resolve_once()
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


if __name__ == "__main__":
    worker_parser = argparse.ArgumentParser(add_help=False)
    WeightCacheDaemonArgs.add_cli_args(worker_parser)
    worker_ns, server_argv = worker_parser.parse_known_args()

    from sglang.srt.server_args import prepare_server_args

    server_args = prepare_server_args(server_argv)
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
