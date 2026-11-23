from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import init_custom_process_group
from sglang.srt.utils.device import is_npu, is_xpu
from sglang.srt.utils.network import NetworkAddress
from sglang.srt.utils.process_group import sync_new_process_group

logger = logging.getLogger(__name__)


@dataclass(slots=True, kw_only=True)
class WeightExporter:
    tp_rank: int
    tp_size: int
    gpu_id: int
    get_model_path: Callable[[], str]
    get_model: Callable[[], Any]
    _weights_send_group: dict = field(default_factory=dict)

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

    def _rank_group(
        self, ports: str, group_name: str
    ) -> tuple[str, str, Optional[str]]:
        # These fields come from a remote client: report a bad request back,
        # since an assert here would take down the seed's scheduler.
        if group_name == "":
            return "", "", "Group name cannot be empty"
        ports_list = ports.split(",")
        if len(ports_list) != self.tp_size:
            return (
                "",
                "",
                (
                    f"Expected {self.tp_size} ports, but got {len(ports_list)} ports; "
                    "the client's TP size must match the seed's."
                ),
            )
        group_port = ports_list[self.tp_rank]
        return group_port, f"{group_name}_{group_port}_{self.tp_rank}", None

    def init_weights_send_group_for_remote_instance(
        self,
        master_address,
        ports,
        group_rank,
        world_size,
        group_name,
        backend="nccl",
    ):
        try:
            pp_size = get_parallel().pp_size
        except ValueError:
            pp_size = 1
        if pp_size > 1:
            return (
                False,
                f"Pipeline parallelism ({pp_size=}) cannot seed a remote instance via NCCL.",
            )
        if any(
            getattr(param, "_sglang_host_mapped", False)
            for param in self.get_model().parameters()
        ):
            return False, "Engram host_uva cannot seed a remote instance."
        reason = self._weight_export_unsupported_reason()
        if reason is not None:
            logger.error(reason)
            return False, reason
        assert torch.distributed.is_initialized(), (
            "Default torch process group must be initialized"
        )
        group_port, group_name, error = self._rank_group(ports, group_name)
        if error is not None:
            logger.error(
                f"Rejecting init_weights_send_group_for_remote_instance: {error}"
            )
            return False, error
        backend = "hccl" if backend == "nccl" and is_npu() else backend
        device_type = "cuda" if not is_npu() else "npu"
        if is_xpu():
            # The client side picks xccl too; see RemoteInstanceConnector.build_group.
            backend = "xccl" if backend == "nccl" else backend
            device_type = "xpu"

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
            sync_new_process_group(
                self._weights_send_group[group_name],
                torch.device(device_type, self.gpu_id),
            )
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
        group_port, group_name, error = self._rank_group(ports, group_name)
        if error is not None:
            logger.error(f"Rejecting send_weights_to_remote_instance: {error}")
            return False, error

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
            # Workaround for oneCCL < 2022.3.0: sending memory saver's XPU weights,
            # Level Zero virtual-memory mappings, fails and aborts the seed. Drop once
            # torch's oneCCL is >= 2022.3.0 (torch 2.16 ships 2022.2.1, still broken).
            staged = is_xpu() and get_exec().features.enable_memory_saver
            for name, weights in model.named_parameters():
                send_tensor = (
                    prepare_send(name, weights) if prepare_send is not None else weights
                )
                if staged:
                    send_tensor = send_tensor.clone()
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
