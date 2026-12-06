from __future__ import annotations

import datetime
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist

from sglang.srt.platforms import current_platform
from sglang.srt.utils import init_custom_process_group
from sglang.srt.utils.device import is_npu
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)

# A send group whose fork never asked for the weights is given back after this
# long, at the next request to build one.
_SEND_GROUP_TTL_S = 900.0
# How long this engine's scheduler waits for the fork to join a send group it
# was asked to build: it serves nothing meanwhile.
_SEND_GROUP_JOIN_S = 300.0


@dataclass(slots=True, kw_only=True)
class WeightExporter:
    tp_rank: int
    tp_size: int
    gpu_id: int
    get_model_path: Callable[[], str]
    get_model: Callable[[], Any]
    pp_rank: int = 0
    pp_size: int = 1
    # What loaded the model: it holds the weight snapshot this rank publishes.
    get_loader: Optional[Callable[[], Any]] = None
    _weights_send_group: dict = field(default_factory=dict)
    _send_group_since: dict = field(default_factory=dict)  # name -> monotonic time

    @property
    def _shard_rank(self) -> int:
        return self.pp_rank * self.tp_size + self.tp_rank

    @property
    def _total_ranks(self) -> int:
        return self.tp_size * self.pp_size

    def _weight_export_unsupported_reason(self) -> Optional[str]:
        for module in self.get_model().modules():
            reason = getattr(module, "_weight_export_error", None)
            if reason is not None:
                return reason
        return None

    def _group_device(self) -> torch.device:
        """The device a send group of this rank sends from."""
        return torch.device("cuda" if not is_npu() else "npu", self.gpu_id)

    def _ports_of_this_rank(self, ports: str) -> tuple[Optional[str], str]:
        """This rank's port of a request's ``ports``, or None and why: a fork
        of another TP*PP size must be refused, not crash this engine."""
        ports_list = ports.split(",")
        if len(ports_list) != self._total_ranks:
            return None, (
                f"Expected {self._total_ranks} ports, one per (PP*TP) rank of "
                f"this engine, but got {len(ports_list)}: the fork must have "
                f"this engine's TP and PP size."
            )
        return ports_list[self._shard_rank], ""

    def _drop_send_group(self, name: str, why: str) -> None:
        group = self._weights_send_group.pop(name, None)
        self._send_group_since.pop(name, None)
        if group is None:
            return
        logger.info(f"Destroying send group {name}: {why}")
        try:
            torch.distributed.distributed_c10d.destroy_process_group(group)
        except Exception as e:
            logger.warning(f"Could not destroy send group {name}: {e}")

    def _check_weight_export_supported(self):
        # Save paths run under handle_rpc_request, which reports the raise as a
        # failed RpcReqOutput; direct control requests return their failure.
        reason = self._weight_export_unsupported_reason()
        if reason is not None:
            raise RuntimeError(reason)

    def init_weights_send_group_for_remote_instance(
        self,
        master_address,
        ports,
        group_rank,
        world_size,
        group_name,
        backend="nccl",
    ):
        reason = self._weight_export_unsupported_reason()
        if reason is None and group_rank != 0:
            # The broadcast below sends from rank 0 into every other rank's live
            # parameters: a sender at another rank would have its weights overwritten.
            reason = (
                f"A weight sender must be rank 0 of the send group, not {group_rank}."
            )
        if reason is not None:
            logger.error(reason)
            return False, reason
        assert torch.distributed.is_initialized(), (
            "Default torch process group must be initialized"
        )
        assert group_name != "", "Group name cannot be empty"

        group_port, reason = self._ports_of_this_rank(ports)
        if group_port is None:
            logger.error(reason)
            return False, reason
        group_name = f"{group_name}_{group_port}_{self._shard_rank}"
        backend = "hccl" if backend == "nccl" and is_npu() else backend
        # A group whose fork never asked for the weights (it died, or gave up),
        # and an earlier group of this name, are given back first: a fork that
        # retries gets a fresh one.
        now = time.monotonic()
        for name, since in list(self._send_group_since.items()):
            if now - since > _SEND_GROUP_TTL_S:
                self._drop_send_group(name, "its fork never asked for the weights")
        self._drop_send_group(group_name, "a fork asked for a group of this name again")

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
                timeout=datetime.timedelta(seconds=_SEND_GROUP_JOIN_S),
                world_size=world_size,
                rank=group_rank,
                group_name=group_name,
                device_id=self._group_device(),
            )
            self._send_group_since[group_name] = time.monotonic()
            dist.barrier(group=self._weights_send_group[group_name])
            success = True
            message = f"Succeeded to init group through {na.to_host_port_str()} group."
        except Exception as e:
            message = f"Failed to init group: {e}."
            logger.error(message)
            self._drop_send_group(group_name, "it could not be built")

        current_platform.empty_cache()
        return success, message

    def send_weights_to_remote_instance(
        self,
        master_address,
        ports,
        group_name,
        snapshot_version: Optional[str] = None,
    ):
        """Sends this rank's parameters, or, for a fork that asks for
        ``snapshot_version``, the storages of the weight snapshot this rank
        publishes under it: what the checkpoint load left, as exported."""
        # A snapshot is what was exported, whatever the model derived since.
        reason = (
            self._weight_export_unsupported_reason()
            if snapshot_version is None
            else None
        )
        if reason is not None:
            logger.error(reason)
            return False, reason
        assert torch.distributed.is_initialized(), (
            "Default torch process group must be initialized"
        )
        assert group_name != "", "Group name cannot be empty"

        group_port, reason = self._ports_of_this_rank(ports)
        if group_port is None:
            logger.error(reason)
            return False, reason
        group_name = f"{group_name}_{group_port}_{self._shard_rank}"

        send_group = self._weights_send_group.get(group_name)
        if send_group is None:
            message = f"Group {group_name} not in _weights_send_group list. Please call `init_weights_send_group_for_remote_instance` first."
            logger.error(message)
            return False, message

        # This rank's place in the send group, a group of its own: not its rank
        # in the engine's groups, which torch.distributed.get_rank would map.
        if send_group.rank() != 0:
            message = f"Group {group_name}: this engine is not its sender (rank 0)."
            logger.error(message)
            return False, message

        current_platform.empty_cache()
        success = False
        na = NetworkAddress(master_address, group_port)
        message = ""
        try:
            if snapshot_version is not None:
                from sglang.srt.weight_cache.peer import send_published

                send_published(
                    None if self.get_loader is None else self.get_loader(),
                    version=snapshot_version,
                    group=send_group,
                    device=self._group_device(),
                )
            else:
                for _, weights in self.get_model().named_parameters():
                    torch.distributed.broadcast(
                        weights,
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
        self._send_group_since.pop(group_name, None)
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
