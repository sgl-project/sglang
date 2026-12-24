"""Sends the next PP stage a forward's proxy layout before the forward is launched."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import torch

from sglang.srt.distributed.parallel_state import P2PWork, TensorMetadata

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)


class PPProxyAnnouncer:
    """Lets the next stage launch while this one still does.

    Its forward then waits on the GPU for the proxy tensors. Without this it starts
    to launch once this stage's launch has returned, so a step that computes faster
    than it launches pays for every stage's launch in turn.

    Proxies of one stage's text prefills differ only in their rows, so each one sent
    in full describes the next.
    """

    def __init__(self, group: GroupCoordinator):
        self._group = group
        self._dst = group.rank_in_group + 1
        # By tensor name: dtype and all dimensions but the first.
        self._columns: Optional[Dict[str, Tuple[torch.dtype, torch.Size]]] = None
        self._announced: Optional[Dict[str, TensorMetadata]] = None
        self._work: List[P2PWork] = []

    @classmethod
    def create(cls, group: GroupCoordinator) -> Optional[PPProxyAnnouncer]:
        if group.pp_sdma is None or group.is_last_rank:
            return None
        return cls(group)

    def learn(self, proxy: Dict[str, Any], rows: int) -> None:
        """Take the layout from a proxy that was sent in full."""
        tensors = {k: v for k, v in proxy.items() if isinstance(v, torch.Tensor)}
        columns = None
        if tensors and all(
            v.shape[:1] == (rows,) and v.is_contiguous() for v in tensors.values()
        ):
            columns = {k: (v.dtype, v.shape[1:]) for k, v in tensors.items()}
        if columns is not None and columns != self._columns:
            logger.info(
                "PP stage %s sends its proxy layout before each launch: %s",
                self._group.rank_in_group,
                {k: tuple(shape) for k, (_, shape) in columns.items()},
            )
        self._columns = columns

    def announce(self, rows: int, metadata: Dict[str, Any]) -> bool:
        """Send ``metadata`` and the layout of a proxy of ``rows`` rows, if known."""
        if self._columns is None:
            return False
        layout = {
            name: TensorMetadata("cuda", dtype, torch.Size((rows, *columns)))
            for name, (dtype, columns) in self._columns.items()
        }
        work = self._group.announce_tensor_dict({**metadata, **layout}, self._dst)
        if work is None:
            return False
        self._announced, self._work = layout, work
        return True

    def send(self, proxy: Dict[str, Any], ready_event: torch.cuda.Event) -> tuple:
        """Send the announced tensors once ``ready_event``.

        Returns the host work to wait for and the copy, which a forward that reuses
        the tensors' memory must wait for.
        """
        layout, self._announced = self._announced, None
        work, self._work = self._work, []
        tensors = {k: v for k, v in proxy.items() if isinstance(v, torch.Tensor)}
        actual = {
            k: TensorMetadata(v.device.type, v.dtype, v.size())
            for k, v in tensors.items()
        }
        if actual != layout or not all(v.is_contiguous() for v in tensors.values()):
            # The next stage has launched on the announced layout.
            raise RuntimeError(f"PP proxy is {actual!r}, announced as {layout!r}")
        copy = self._group.send_announced_tensors(
            [tensors[k] for k in layout], self._dst, ready_event
        )
        return work, copy
