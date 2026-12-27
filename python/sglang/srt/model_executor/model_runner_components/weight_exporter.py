from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist

from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    ordered_weight_layout_digest,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import init_custom_process_group
from sglang.srt.utils.device import is_npu
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)

_MAX_PENDING_PREFLIGHTS = 64
_PENDING_PREFLIGHT_TTL_SECONDS = 300.0


@dataclass(slots=True, kw_only=True)
class WeightExporter:
    tp_rank: int
    tp_size: int
    gpu_id: int
    get_model_path: Callable[[], str]
    get_model: Callable[[], Any]
    _weights_send_group: dict = field(default_factory=dict)
    _weight_layout_preflights: dict[tuple[str, str, int, int, str, str], float] = field(
        default_factory=dict
    )

    def _weight_export_unsupported_reason(self) -> Optional[str]:
        for module in self.get_model().modules():
            reason = getattr(module, "_weight_export_error", None)
            if reason is not None:
                return reason
        return None

    def _check_weight_export_supported(self):
        # Save paths run under handle_rpc_request, which reports the raise as a
        # failed RpcReqOutput; direct control requests return their failure.
        reason = self._weight_export_unsupported_reason()
        if reason is not None:
            raise RuntimeError(reason)

    def check_remote_weight_layout(
        self,
        expected: list[str],
        *,
        master_address: str,
        ports: str,
        group_rank: int,
        world_size: int,
        group_name: str,
        backend: str,
    ) -> tuple[bool, str]:
        parallel = get_parallel()
        if parallel.num_dp_ranks != 1 or parallel.pp_size != 1:
            return (
                False,
                "NCCL weight layout preflight requires single DP and PP ranks.",
            )
        if len(expected) != self.tp_size:
            return False, "Seed and receiver have different tensor parallel sizes."
        if (
            len(ports.split(",")) != self.tp_size
            or not group_name
            or group_rank != 0
            or world_size != 2
            or backend not in ("nccl", "hccl")
        ):
            return False, "Invalid NCCL transfer group for weight layout preflight."
        key = (master_address, ports, group_rank, world_size, group_name, backend)
        self._weight_layout_preflights.pop(key, None)
        local_digest = ordered_weight_layout_digest(self.get_model())
        gathered = parallel.tp_group.all_gather_object((local_digest, time.monotonic()))
        actual = [digest for digest, _ in gathered]
        if actual != expected:
            return False, (
                "Seed and receiver have different ordered NCCL weight layouts. "
                "Start a seed with matching model weights and SGLang code."
            )
        # Use rank 0's monotonic timestamp so every TP rank prunes identically.
        now = gathered[0][1]
        pending = self._weight_layout_preflights
        expired = [
            pending_key
            for pending_key, created_at in pending.items()
            if now - created_at >= _PENDING_PREFLIGHT_TTL_SECONDS
        ]
        for pending_key in expired:
            del pending[pending_key]
        # Reject new preflights at capacity rather than evicting an already-
        # approved receiver that may be entering build_group().
        if len(pending) >= _MAX_PENDING_PREFLIGHTS:
            return (
                False,
                "Too many pending NCCL weight layout preflights; retry later.",
            )
        pending[key] = now
        return True, "NCCL weight layouts match."

    def init_weights_send_group_for_remote_instance(
        self,
        master_address,
        ports,
        group_rank,
        world_size,
        group_name,
        backend="nccl",
    ):
        model = self.get_model()
        if getattr(model, "optional_state_dict_keys", ()):
            key = (master_address, ports, group_rank, world_size, group_name, backend)
            if key not in self._weight_layout_preflights:
                message = (
                    "This NCCL transfer requires a matching weight layout preflight. "
                    "Upgrade the receiver or use TransferEngine for legacy peers."
                )
                logger.error(message)
                return False, message
            del self._weight_layout_preflights[key]
        if any(
            getattr(param, "_sglang_host_mapped", False) for param in model.parameters()
        ):
            return False, "Engram host_uva cannot seed a remote instance."
        reason = self._weight_export_unsupported_reason()
        if reason is not None:
            logger.error(reason)
            return False, reason
        assert torch.distributed.is_initialized(), (
            "Default torch process group must be initialized"
        )
        assert group_name != "", "Group name cannot be empty"

        ports_list = ports.split(",")
        assert len(ports_list) == self.tp_size, (
            f"Expected {self.tp_size} ports, but got {len(ports_list)} ports."
        )
        group_port = ports_list[self.tp_rank]
        group_name = f"{group_name}_{group_port}_{self.tp_rank}"
        backend = "hccl" if backend == "nccl" and is_npu() else backend
        device_type = "cuda" if not is_npu() else "npu"

        logger.info(
            f"init custom process group: tp_rank={self.tp_rank}, gpu_id={self.gpu_id}, master_address={master_address}, master_port={group_port}, "
            f"group_rank={group_rank}, world_size={world_size}, group_name={group_name}, backend={backend}"
        )

        current_platform.empty_cache()
        success = False
        message = ""
        try:
            na = NetworkAddress(master_address, group_port)
            self._weights_send_group[group_name] = init_custom_process_group(
                backend=backend,
                init_method=na.to_tcp(),
                world_size=world_size,
                rank=group_rank,
                group_name=group_name,
                device_id=torch.device(device_type, self.gpu_id),
            )
            dist.barrier(group=self._weights_send_group[group_name])
            success = True
            message = f"Succeeded to init group through {na.to_host_port_str()} group."
        except Exception as e:
            message = f"Failed to init group: {e}."
            logger.error(message)

        current_platform.empty_cache()
        return success, message

    def send_weights_to_remote_instance(
        self,
        master_address,
        ports,
        group_name,
    ):
        reason = self._weight_export_unsupported_reason()
        if reason is not None:
            logger.error(reason)
            return False, reason
        assert torch.distributed.is_initialized(), (
            "Default torch process group must be initialized"
        )
        assert group_name != "", "Group name cannot be empty"

        ports_list = ports.split(",")
        assert len(ports_list) == self.tp_size, (
            f"Expected {self.tp_size} ports, but got {len(ports_list)} ports."
        )
        group_port = ports_list[self.tp_rank]
        group_name = f"{group_name}_{group_port}_{self.tp_rank}"

        send_group = self._weights_send_group.get(group_name)
        if send_group is None:
            message = f"Group {group_name} not in _weights_send_group list. Please call `init_weights_send_group_for_remote_instance` first."
            logger.error(message)
            return False, message

        current_platform.empty_cache()
        success = False
        na = NetworkAddress(master_address, group_port)
        message = ""
        try:
            model = self.get_model()
            prepare_send = getattr(
                model, "prepare_remote_instance_nccl_send_tensor", None
            )
            for name, weights in model.named_parameters():
                send_tensor = (
                    prepare_send(name, weights) if prepare_send is not None else weights
                )
                torch.distributed.broadcast(
                    send_tensor,
                    src=0,
                    group=send_group,
                )
            success = True
            message = f"Succeeded to send weights through {na.to_host_port_str()} {group_name}."
        except Exception as e:
            message = f"Failed to send weights: {e}."
            logger.error(message)

        # destroy the process group after sending weights
        del self._weights_send_group[group_name]
        torch.distributed.distributed_c10d.destroy_process_group(send_group)
        current_platform.empty_cache()
        return success, message

    def save_remote_model(self: WeightExporter, url: str):
        self._check_weight_export_supported()
        from sglang.srt.model_loader.loader import RemoteModelLoader

        logger.info(f"Saving model to {url}")
        RemoteModelLoader.save_model(self.get_model(), self.get_model_path(), url)

    def save_sharded_model(
        self: WeightExporter,
        path: str,
        pattern: Optional[str] = None,
        max_size: Optional[int] = None,
    ):
        self._check_weight_export_supported()
        from sglang.srt.model_loader.loader import ShardedStateLoader

        logger.info(
            f"Save sharded model to {path} with pattern {pattern} and max_size {max_size}"
        )
        ShardedStateLoader.save_model(self.get_model(), path, pattern, max_size)

    def get_weights_by_name(
        self: WeightExporter, name: str, truncate_size: int = 100
    ) -> Optional[torch.Tensor]:
        """Get the weights of the parameter by its name. Similar to `get_parameter` in Hugging Face.

        Only used for unit test with an unoptimized performance.
        For optimized performance, please use torch.save and torch.load.
        """
        reason = self._weight_export_unsupported_reason()
        if reason is not None:
            logger.error(reason)
            return None
        # TODO: (chenyang) Add support for Qwen models.
        try:
            return self.get_model().get_weights_by_name(
                name, truncate_size, tp_size=self.tp_size
            )
        except Exception as e:
            logger.error(f"Error when getting parameter {name}: {e}")
            return None
