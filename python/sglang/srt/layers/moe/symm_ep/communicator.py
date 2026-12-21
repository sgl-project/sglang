"""Symmetric-memory EP communicator over an isolated ``symm_workspace`` lane."""

from __future__ import annotations

from typing import Optional, Tuple

import msgspec
import torch
from torch.distributed import ProcessGroup

from sglang.kernels.ops.communication.all_reduce import Communicator
from sglang.kernels.ops.moe.symm_ep import (
    symm_ep_combine_bf16,
    symm_ep_combine_routes_bf16,
    symm_ep_dispatch_bf16,
    symm_ep_dispatch_fp8_b128,
    symm_ep_push_slot_bytes,
)
from sglang.srt.distributed.device_communicators.symm_workspace import (
    WorkspaceLease,
    WorkspaceRequest,
    request_symm_workspace,
)

DEFAULT_SYMM_EP_LANE = "symm_ep"
DRAFT_SYMM_EP_LANE = "symm_ep_draft"


class SymmEPConfig(msgspec.Struct, frozen=True, kw_only=True):
    """Static geometry and lane configuration for a :class:`SymmEPCommunicator`."""

    max_tokens_per_rank: int
    hidden_size: int
    top_k: int
    num_experts: int
    lane: str = DEFAULT_SYMM_EP_LANE
    allow_bf16_dispatch: bool = True
    allow_routes_combine: bool = False
    semaphores: int = 128


class SymmEPCommunicator:
    """Zero-host-sync NVLink P2P + NVLS communicator backed by a named symmetric lane.

    Each lane owns an independent double-buffered push plane, rank-local ``EpochCounter``,
    and per-CTA ``Semaphore`` array, preventing interference with ``CustomAllReduceV2``
    on the ``"default"`` lane or with draft/overlap lanes.

    Collective contract: every rank in ``group`` MUST pass the exact same token count
    ``M = x.shape[0]`` (either all ``M == 0``, which returns early without launching,
    or uniform ``1 <= M <= config.max_tokens_per_rank``) on each dispatch/combine call;
    mismatched ``M`` across ranks will deadlock the per-CTA symmetric barrier or read
    misaligned peer slots.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        config: SymmEPConfig,
    ) -> None:
        self.group = group
        self.device = device
        self.config = config
        self.rank = torch.distributed.get_rank(group=group)
        self.world_size = torch.distributed.get_world_size(group=group)
        if not (2 <= self.world_size <= 32):
            raise ValueError(
                f"SymmEP requires 2 <= EP world_size <= 32, got {self.world_size}."
            )
        if config.max_tokens_per_rank <= 0:
            raise ValueError(
                "SymmEP requires max_tokens_per_rank > 0, "
                f"got {config.max_tokens_per_rank}."
            )
        if config.num_experts % self.world_size != 0:
            raise ValueError(
                f"SymmEP requires num_experts ({config.num_experts}) to be divisible "
                f"by EP world_size ({self.world_size})."
            )
        if config.hidden_size <= 0 or config.hidden_size % 128 != 0:
            raise ValueError(
                f"SymmEP requires hidden_size ({config.hidden_size}) to be a positive multiple of 128."
            )
        if not (1 <= config.top_k <= 32):
            raise ValueError(
                f"SymmEP requires 1 <= top_k <= 32, got {config.top_k}."
            )

        slot_bytes = symm_ep_push_slot_bytes(
            max_tokens_per_rank=config.max_tokens_per_rank,
            hidden_size=config.hidden_size,
            top_k=config.top_k,
            world_size=self.world_size,
            allow_bf16_dispatch=config.allow_bf16_dispatch,
            allow_routes_combine=config.allow_routes_combine,
            semaphores=config.semaphores,
        )
        lease = request_symm_workspace(
            group,
            device,
            WorkspaceRequest(
                owner=f"symm_ep:{config.lane}",
                push_slot_bytes=slot_bytes,
                pull_bytes=0,
                semaphores=config.semaphores,
            ),
            lane=config.lane,
        )
        if lease is None:
            raise RuntimeError(
                f"Symmetric memory workspace is not supported on group "
                f"{group.group_name!r} for SymmEP lane {config.lane!r}."
            )
        self._lease: WorkspaceLease = lease
        self._comm: Optional[Communicator] = None

    @property
    def lane(self) -> str:
        return self.config.lane

    @property
    def has_multicast(self) -> bool:
        return self._lease.has_multicast

    @property
    def finalized(self) -> bool:
        return self._comm is not None

    def finalize(self) -> Communicator:
        """Finalize the symmetric workspace lane and cache its communicator handle."""
        if self._comm is None:
            self._lease.finalize()
            self._comm = self._lease.get_communicator()
        return self._comm

    def _get_comm(self) -> Communicator:
        if self._comm is None:
            return self.finalize()
        return self._comm

    def dispatch_bf16(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.shape[0] > self.config.max_tokens_per_rank:
            raise ValueError(
                f"SymmEP dispatch batch ({x.shape[0]}) exceeds lane capacity "
                f"max_tokens_per_rank={self.config.max_tokens_per_rank}."
            )
        return symm_ep_dispatch_bf16(
            self._get_comm(),
            x,
            topk_ids,
            topk_weights,
            self.config.num_experts,
        )

    def dispatch_fp8_b128(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.shape[0] > self.config.max_tokens_per_rank:
            raise ValueError(
                f"SymmEP dispatch batch ({x.shape[0]}) exceeds lane capacity "
                f"max_tokens_per_rank={self.config.max_tokens_per_rank}."
            )
        return symm_ep_dispatch_fp8_b128(
            self._get_comm(),
            x,
            topk_ids,
            topk_weights,
            self.config.num_experts,
        )

    def combine_bf16(
        self,
        local_out: torch.Tensor,
        orig_topk_ids: torch.Tensor,
        recv_active_mask: torch.Tensor,
        *,
        routed_scaling_factor: float = 1.0,
    ) -> torch.Tensor:
        if orig_topk_ids.shape[0] > self.config.max_tokens_per_rank:
            raise ValueError(
                f"SymmEP combine batch ({orig_topk_ids.shape[0]}) exceeds lane capacity "
                f"max_tokens_per_rank={self.config.max_tokens_per_rank}."
            )
        return symm_ep_combine_bf16(
            self._get_comm(),
            local_out,
            orig_topk_ids,
            recv_active_mask,
            self.config.num_experts,
            routed_scaling_factor=routed_scaling_factor,
        )

    def combine_routes_bf16(
        self,
        local_route_out: torch.Tensor,
        orig_topk_ids: torch.Tensor,
        orig_topk_weights: torch.Tensor,
        recv_topk_ids: torch.Tensor,
        *,
        routed_scaling_factor: float = 1.0,
    ) -> torch.Tensor:
        if not self.config.allow_routes_combine:
            raise RuntimeError(
                "SymmEPCommunicator was configured with allow_routes_combine=False."
            )
        if orig_topk_ids.shape[0] > self.config.max_tokens_per_rank:
            raise ValueError(
                f"SymmEP combine batch ({orig_topk_ids.shape[0]}) exceeds lane capacity "
                f"max_tokens_per_rank={self.config.max_tokens_per_rank}."
            )
        return symm_ep_combine_routes_bf16(
            self._get_comm(),
            local_route_out,
            orig_topk_ids,
            orig_topk_weights,
            recv_topk_ids,
            self.config.num_experts,
            routed_scaling_factor=routed_scaling_factor,
        )
