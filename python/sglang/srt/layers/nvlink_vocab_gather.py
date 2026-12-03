# SPDX-License-Identifier: Apache-2.0
"""NVLink subgroup vocab-parallel LM-head communication helpers.

Provides:
- ``NVLinkHiddenAllGather``: zero-NCCL 1 MB NVLink push all-gather for hidden
  states across an LM-head VP subgroup, with clean NCCL fallback.
- Module registry (``init_lm_head_vp_gather``, ``reset_lm_head_vp_gather``,
  ``vp_hidden_all_gather``) keyed by ``GroupCoordinator`` identity.
- ``vp_all_to_all_logits``: redistributes rank-stacked vocab-sharded logits
  into rank-local full-vocab logits.
- ``pack_and_gather_draft_meta`` / ``pack_and_gather_verify_meta``: 16B/32B-
  aligned metadata packing for NVLink push gather with Lamport ``0x80000000``
  sentinel stripping.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        WorkspaceLease,
    )
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

_HIDDEN_PUSH_SLOT_BYTES = 1024 * 1024
_LAMPORT_SIGN_MASK = 0x7FFFFFFF
_VERIFY_META_MAX_SLOTS = 6
_VERIFY_META_TEMP_COL = 6
_SUPPORTED_PUSH_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_UNSET = object()


def _request_hidden_push_lease(
    group: GroupCoordinator, push_slot_bytes: int
) -> Optional[WorkspaceLease]:
    try:
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            WorkspaceRequest,
            request_group_workspace,
        )

        lease = request_group_workspace(
            group,
            WorkspaceRequest(
                owner="lm_head_vp_hidden_push",
                push_slot_bytes=push_slot_bytes,
            ),
        )
    except Exception:
        logger.debug(
            "LM-head VP hidden NVLink push workspace unavailable; "
            "falling back to NCCL all_gather.",
            exc_info=True,
        )
        return None
    if lease is None:
        return None
    # nvlink_comm.all_gather_push uses st_multimem_16B for world_size >= 8.
    if group.world_size >= 8 and not lease.has_multicast:
        return None
    return lease


class NVLinkHiddenAllGather:
    """All-gather hidden states along dim 0 via 1 MB NVLink push or NCCL."""

    def __init__(
        self,
        group: GroupCoordinator,
        *,
        lease: Any = _UNSET,
        push_slot_bytes: int = _HIDDEN_PUSH_SLOT_BYTES,
    ) -> None:
        self.group = group
        self.world_size = int(group.world_size)
        self._lease = (
            _request_hidden_push_lease(group, push_slot_bytes)
            if lease is _UNSET
            else lease
        )
        self._comm = None

    @property
    def has_nvlink_push(self) -> bool:
        return self._lease is not None

    def _get_comm(self):
        if self._comm is None:
            from sglang.srt.distributed.device_communicators.configs import (
                custom_all_reduce_v2,
            )

            cfg = custom_all_reduce_v2.get_all_reduce_config(self.world_size)
            self._comm = self._lease.get_communicator(
                push_blocks=cfg.num_push_blocks,
                pull_blocks=cfg.num_pull_blocks,
            )
        return self._comm

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        if self.world_size == 1:
            return x_c
        if (
            self._lease is not None
            and x_c.ndim >= 2
            and x_c.shape[0] > 0
            and x_c.dtype in _SUPPORTED_PUSH_DTYPES
            and x_c.nbytes <= self._lease.request.push_slot_bytes
            and (x_c.numel() // x_c.shape[0]) * x_c.element_size() % 16 == 0
        ):
            from sglang.kernels.ops.communication import nvlink_comm

            comm = self._get_comm()
            out = torch.empty(
                (self.world_size * x_c.shape[0],) + x_c.shape[1:],
                dtype=x_c.dtype,
                device=x_c.device,
            )
            x_2d = x_c if x_c.ndim == 2 else x_c.view(x_c.shape[0], -1)
            out_2d = out if out.ndim == 2 else out.view(out.shape[0], -1)
            nvlink_comm.all_gather_push(comm, x_2d, out_2d)
            return out
        return self.group.all_gather(x_c, dim=0)


_HIDDEN_GATHERS: dict[int, NVLinkHiddenAllGather] = {}


def init_lm_head_vp_gather(group: GroupCoordinator) -> NVLinkHiddenAllGather:
    """Register an :class:`NVLinkHiddenAllGather` for ``group``."""
    gatherer = NVLinkHiddenAllGather(group)
    _HIDDEN_GATHERS[id(group)] = gatherer
    return gatherer


def reset_lm_head_vp_gather() -> None:
    """Clear all registered LM-head VP hidden all-gather helpers."""
    _HIDDEN_GATHERS.clear()


def vp_hidden_all_gather(
    group: GroupCoordinator, x: torch.Tensor
) -> torch.Tensor:
    """All-gather hidden states along dim 0 across ``group``."""
    gatherer = _HIDDEN_GATHERS.get(id(group))
    if gatherer is not None:
        return gatherer(x)
    return group.all_gather(x.contiguous(), dim=0)


def vp_all_to_all_logits(
    group: GroupCoordinator,
    local_logits: torch.Tensor,
    *,
    local_num_tokens: int,
    max_num_tokens: int,
    vocab_size: int,
) -> torch.Tensor:
    """Redistribute rank-stacked vocab-sharded logits into local full-vocab logits.

    ``local_logits`` has shape ``[vp_size * max_num_tokens, local_vocab_width]``,
    holding this rank's vocab shard across every VP peer's padded tokens.
    Returns ``[local_num_tokens, vocab_size]`` for this rank's own tokens.
    """
    if max_num_tokens == 0:
        return torch.empty(
            (0, vocab_size), dtype=local_logits.dtype, device=local_logits.device
        )
    vp_size = int(group.world_size)
    send = local_logits.contiguous()
    expected_rows = vp_size * max_num_tokens
    assert send.shape[0] == expected_rows, (
        f"vp_all_to_all_logits expected {expected_rows} rows, got {send.shape[0]}"
    )
    if vp_size == 1:
        return send[:local_num_tokens, :vocab_size]
    recv = torch.empty_like(send)
    group.all_to_all_single(recv.view(-1), send.view(-1))
    full = (
        recv.view(vp_size, max_num_tokens, -1)
        .permute(1, 0, 2)
        .reshape(max_num_tokens, -1)
    )
    return full[:local_num_tokens, :vocab_size]


def pack_and_gather_draft_meta(
    gather_stacked: Callable[[torch.Tensor], torch.Tensor],
    anchor: torch.Tensor,
    step_temperatures: torch.Tensor,
    bs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack draft anchors and step temperatures into a 16B-aligned ``[bs, 4]``
    int32 block, gather across the VP group, and strip the Lamport ``0x80000000``
    (+0 -> -0) sentinel."""
    meta = torch.empty((bs, 4), dtype=torch.int32, device=anchor.device)
    meta[:, 0].copy_(anchor[:bs].to(torch.int32))
    meta[:, 1].copy_(step_temperatures[:bs].contiguous().view(torch.int32))
    meta[:, 2:].zero_()
    gathered = gather_stacked(meta.view(torch.float32)).view(torch.int32)
    vp_anchors = (gathered[:, 0] & _LAMPORT_SIGN_MASK).to(torch.int64)
    vp_temps = gathered[:, 1].view(torch.float32).abs()
    return vp_anchors, vp_temps


def pack_and_gather_verify_meta(
    gather_stacked: Callable[[torch.Tensor], torch.Tensor],
    *,
    bsg: int,
    slots: int,
    device: torch.device,
    candidates: Optional[torch.Tensor] = None,
    temperatures: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack verify candidates and temperatures into a 32B-aligned ``[bsg, 8]``
    int32 block, gather across the VP group, and strip the Lamport ``0x80000000``
    (+0 -> -0) sentinel.

    Idle ranks pass ``candidates=None`` and ``temperatures=None`` to contribute
    zero-filled rows so active peers never deadlock.
    """
    assert slots <= _VERIFY_META_MAX_SLOTS, (
        f"pack_and_gather_verify_meta supports at most {_VERIFY_META_MAX_SLOTS} "
        f"verify slots, got {slots}"
    )
    assert (candidates is None) == (temperatures is None), (
        "candidates and temperatures must both be provided or both be None"
    )
    pack = torch.zeros((bsg, 8), dtype=torch.int32, device=device)
    if candidates is not None and temperatures is not None:
        bs = candidates.shape[0]
        assert bs <= bsg, f"candidates rows {bs} exceed graph bucket {bsg}"
        assert candidates.shape[1] == slots, (
            f"candidates width {candidates.shape[1]} != slots {slots}"
        )
        pack[:bs, :slots].copy_(candidates.to(torch.int32))
        pack[:bs, _VERIFY_META_TEMP_COL].copy_(
            temperatures[:bs].contiguous().view(torch.int32)
        )
    gathered = gather_stacked(pack.view(torch.float32)).view(torch.int32)
    vp_candidates = (
        (gathered[:, :slots] & _LAMPORT_SIGN_MASK).to(torch.int64).contiguous()
    )
    vp_temps = (
        gathered[:, _VERIFY_META_TEMP_COL].view(torch.float32).abs().contiguous()
    )
    return vp_candidates, vp_temps
