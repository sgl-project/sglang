from __future__ import annotations

import base64
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

from sglang.srt.distributed.parallel_state import RankParallelismConfig
from sglang.srt.environ import envs
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    RemoteInstanceWeightLoaderBackend,
    describe_weight_locations,
    register_weight_memory,
    register_weight_memory_nixl,
)
from sglang.srt.runtime_context import (
    get_model,
    get_parallel,
    remote_instance_transfer_engine_enabled,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto

logger = logging.getLogger(__name__)


@dataclass(slots=True, kw_only=True)
class RemoteInstanceWeightTransporter:
    server_args: ServerArgs
    get_model: Callable[[], torch.nn.Module]
    # Registration may run after the runner's construction scope has exited.
    tp_rank: int = field(init=False, default_factory=lambda: get_parallel().tp_rank)
    gpu_id: int
    engine: Optional[Any] = None
    session_id: str = ""
    nixl_agent: Optional[Any] = None
    # name -> (address, numel, element size), once this runner registered with or loaded through a transfer engine
    weight_locations: Optional[dict[str, tuple[int, int, int]]] = None
    parallelism_config: Optional[RankParallelismConfig] = None
    _nixl_registration: Optional[Any] = None

    @property
    def model(self) -> torch.nn.Module:
        return self.get_model()

    def init_transports(self, load_format: Optional[str] = None) -> None:
        """Loading from a seed and publishing for peers each pick their own transport, so a runner may need both."""
        if remote_instance_transfer_engine_enabled(load_format=load_format):
            self._init_mooncake_engine()
        if get_model().remote_instance_weight_loader_start_seed_via_nixl:
            self._init_nixl_agent()

    def _init_nixl_agent(self) -> None:
        from nixl._api import nixl_agent, nixl_agent_config

        backend = envs.SGLANG_REMOTE_INSTANCE_NIXL_BACKEND.get()
        # target and draft runners of a rank each publish their own agent
        agent = nixl_agent(
            f"sglang-weights-tp{self.tp_rank}-{uuid.uuid4()}",
            nixl_agent_config(backends=[backend]),
        )
        if backend not in agent.get_plugin_list():
            raise ValueError(
                f"NIXL has no {backend} plugin (SGLANG_REMOTE_INSTANCE_NIXL_BACKEND); installed: {agent.get_plugin_list()}"
            )
        self.nixl_agent = agent

    def _init_mooncake_engine(self) -> None:
        try:
            from mooncake.engine import TransferEngine
        except ImportError:
            logger.warning(
                "Please install mooncake for using remote instance transfer engine: pip install mooncake-transfer-engine"
            )
            return
        self.engine = TransferEngine()
        local_ip = get_local_ip_auto()
        self.engine.initialize(
            local_ip,
            "P2PHANDSHAKE",
            envs.MOONCAKE_PROTOCOL.get(),
            envs.MOONCAKE_DEVICE.get(),
        )
        self.session_id = NetworkAddress(
            local_ip, self.engine.get_rpc_port()
        ).to_host_port_str()

    def maybe_init_parallelism_config(self) -> None:
        if self.server_args.publishes_rank_info():
            self.parallelism_config = RankParallelismConfig.from_parallel_state(
                self.tp_rank
            )

    def publish_rank_info(self, role: str) -> None:
        """Publishes this runner's rank info under `role` (``target``, or the draft role `weight_update_runners()`
        names): its parallelism config, which the P2P weight-update client needs to map training-side parameters
        onto this rank's shards, its weight locations, which peers write into, and, once its weights are registered
        with a transfer engine, the session to reach them."""
        transfer_engine_info = None
        if (
            (
                remote_instance_transfer_engine_enabled()
                or get_model().remote_instance_weight_loader_start_seed_via_nixl
            )
            # ModelExpress owns TransferEngine memory registration and metadata
            # publishing for backend=modelexpress. Re-registering here would
            # overlap the same weight buffers.
            and get_model().remote_instance_weight_loader_backend
            != RemoteInstanceWeightLoaderBackend.MODELEXPRESS
            and (self.engine is not None or self.nixl_agent is not None)
            and self.weight_locations is None
        ):
            transfer_engine_info = self._register_weights_for_peer_writes()
        if self.server_args.publishes_rank_info() and self.weight_locations is None:
            # a colocated peer copies into these addresses without a transfer engine
            self.weight_locations = describe_weight_locations(self.model)
        parallelism_config = (
            self.parallelism_config.to_dict()
            if self.server_args.publishes_rank_info()
            and self.parallelism_config is not None
            else None
        )
        if transfer_engine_info is None and parallelism_config is None:
            return
        self._put_rank_info(
            role,
            {
                "parallelism_config": parallelism_config,
                "weight_locations": self.weight_locations,
                "transfer_engine_info": transfer_engine_info,
            },
        )

    def _register_weights_for_peer_writes(self) -> dict:
        """Registers the weights with this runner's transport; returns what a peer needs to reach them."""
        if self.nixl_agent is not None:
            self._nixl_registration = register_weight_memory_nixl(
                self.model, self.nixl_agent, self.gpu_id
            )
            self.weight_locations = describe_weight_locations(self.model)
            return {
                "transport": "nixl",
                # taken after registration: it carries the registered memory's remote keys
                "agent_metadata": base64.b64encode(
                    self.nixl_agent.get_agent_metadata()
                ).decode("ascii"),
                "gpu_id": self.gpu_id,
            }
        register_weight_memory(self.model, self.engine)
        self.weight_locations = describe_weight_locations(self.model)
        return {
            "transport": "mooncake",
            "session_id": self.session_id,
        }

    def _bootstrap_url(self) -> str:
        if get_parallel().dist_init_addr:
            bootstrap_host = (
                NetworkAddress.parse(get_parallel().dist_init_addr).resolved().host
            )
        else:
            bootstrap_host = "127.0.0.1"
        bootstrap_port = get_model().engine_info_bootstrap_port
        return NetworkAddress(bootstrap_host, bootstrap_port).to_url()

    def _put_rank_info(self, role: str, rank_info: dict) -> None:
        """Register this rank's info with the EngineInfoBootstrapServer, which runs on node_rank==0."""
        import requests as http_requests

        url = f"{self._bootstrap_url()}/register_rank_info"
        payload = {"role": role, "tp_rank": self.tp_rank, "rank_info": rank_info}
        try:
            resp = http_requests.put(url, json=payload, timeout=5)
            if resp.status_code == 200:
                logger.info(
                    f"Registered rank info for role={role} tp_rank={self.tp_rank} with the bootstrap server at {url}"
                )
            else:
                logger.error(
                    f"Failed to register rank info for role={role} tp_rank={self.tp_rank}: "
                    f"{resp.status_code}, {resp.text}"
                )
        except Exception as e:
            logger.error(
                f"Failed to register rank info for role={role} tp_rank={self.tp_rank}: {e}"
            )
