from __future__ import annotations

import logging
from enum import IntEnum
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import get_available_gpu_memory

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)


class SpecTpSyncSite(IntEnum):
    """Every place a speculative step broadcasts a decision from rank 0.

    Number and slug are the stable handles ``SGLANG_SPEC_TP_SYNC`` selects by.
    """

    # -- DSpark --
    DSPARK_MEM = 1  # gates the draft graph capture
    DSPARK_PLAN = 7
    DSPARK_ACCEPT_GREEDY = 8
    DSPARK_ACCEPT_SAMPLE = 9
    DSPARK_ACCEPT_GRAPH = 10
    DSPARK_TARGET = 11
    # A fresh number, so the retired 2-6 cannot silently select it.
    DSPARK_DRAFT = 17

    # -- DFlash --
    DFLASH_MEM = 12
    DFLASH_SELECTOR = 13
    DFLASH_ACCEPT_SAMPLE = 14
    DFLASH_ACCEPT_GREEDY = 15
    DFLASH_TARGET = 16

    DFLY_ACCEPT_GREEDY = 18
    DFLY_ACCEPT_SAMPLE = 19

    @property
    def slug(self) -> str:
        return self.name.lower().replace("_", "-")


_ALL = frozenset(SpecTpSyncSite)
_INIT = frozenset({SpecTpSyncSite.DSPARK_MEM, SpecTpSyncSite.DFLASH_MEM})
# Sites that draw from the RNG, so they can differ under identical logits; so did the
# renorm output the accept sites consume, before sampling_renorm.py made it
# bit-identical across ranks whenever tp_size > 1.
_RNG = frozenset(
    {
        SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
        SpecTpSyncSite.DSPARK_TARGET,
        SpecTpSyncSite.DFLASH_SELECTOR,
        SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE,
        SpecTpSyncSite.DFLASH_TARGET,
        SpecTpSyncSite.DFLY_ACCEPT_SAMPLE,
    }
)

_PRESETS = {
    "all": _ALL,
    "off": frozenset(),
    "none": frozenset(),
    # The one input measured to differ across ranks.
    "init": _INIT,
    "rng": _INIT | _RNG,
}

_BY_SLUG = {site.slug: site for site in SpecTpSyncSite}
_BY_NUMBER = {str(int(site)): site for site in SpecTpSyncSite}
# Retired handles of the per-path DSpark draft sites, merged into DSPARK_DRAFT.
_RETIRED = {
    token: SpecTpSyncSite.DSPARK_DRAFT
    for token in (
        "dspark-draft-greedy",
        "dspark-draft-sample",
        "dspark-draft-multinomial",
        "dspark-graph-sample",
        "dspark-graph-greedy",
        "2",
        "3",
        "4",
        "5",
        "6",
    )
}
assert not _RETIRED.keys() & (_BY_SLUG.keys() | _BY_NUMBER.keys())


def _resolve(name: str) -> frozenset[SpecTpSyncSite]:
    if name in _PRESETS:
        return _PRESETS[name]
    if name in _RETIRED:
        site = _RETIRED[name]
        logger.warning(
            "SGLANG_SPEC_TP_SYNC token %r is retired; it selects %r.",
            name,
            site.slug,
        )
        return frozenset({site})
    site = _BY_SLUG.get(name) or _BY_NUMBER.get(name)
    if site is None:
        raise ValueError(
            f"SGLANG_SPEC_TP_SYNC: unknown token {name!r}. "
            f"Presets: {sorted(_PRESETS)}. "
            f"Sites: {[(int(s), s.slug) for s in SpecTpSyncSite]}."
        )
    return frozenset({site})


def parse_spec_tp_sync(spec: str) -> frozenset[SpecTpSyncSite]:
    """Parse ``SGLANG_SPEC_TP_SYNC``; see its comment in environ.py for the syntax."""
    sites: frozenset[SpecTpSyncSite] = frozenset()
    for token in spec.replace(" ", "").replace("_", "-").lower().split(","):
        if not token:
            continue
        negate = token.startswith("-")
        value = _resolve(token[1:] if negate else token)
        sites = sites - value if negate else sites | value
    return sites


class SpecTpSync:
    """Broadcasts a speculative decision from rank 0 to its TP group."""

    def __init__(self, tp_group) -> None:
        self._tp_group = tp_group
        # Parsed even on a single rank so a typo fails on every deployment.
        sites = parse_spec_tp_sync(envs.SGLANG_SPEC_TP_SYNC.get())
        self._sites = sites if tp_group.world_size > 1 else frozenset()
        if (
            envs.SGLANG_SPEC_TP_SYNC.is_set()
            and tp_group.world_size > 1
            and tp_group.rank_in_group == 0
        ):
            logger.info(
                "Speculative TP sync broadcasts %s.",
                [f"{int(s)}:{s.slug}" for s in sorted(sites)] or "no site",
            )

    def require(self, *sites: SpecTpSyncSite) -> None:
        """Enable broadcasts required by the model's TP execution."""
        if self._tp_group.world_size > 1:
            self._sites = self._sites.union(sites)

    def enabled(self, site: SpecTpSyncSite) -> bool:
        return site in self._sites

    def sync(self, site: SpecTpSyncSite, values: torch.Tensor) -> torch.Tensor:
        if site in self._sites:
            self._tp_group.broadcast(values, src=0)
        return values

    def sync_sampled(
        self,
        site: SpecTpSyncSite,
        batch: ScheduleBatch,
        next_token_ids: torch.Tensor,
        logits_output: LogitsProcessorOutput,
    ) -> None:
        """Rank 0's sampled tokens, their logprobs and their sampling masks. A PP
        stage returns part of the rows from each TP rank, so every rank needs all
        of them. The scheduler keeps no sampled output of an unfinished prompt
        chunk, so a batch that holds only that chunk syncs just its token."""
        if not self.enabled(site):
            return
        self.sync(site, next_token_ids)
        if all(req is batch.chunked_req for req in batch.reqs):
            return
        if logits_output.next_token_logprobs is not None:
            self.sync(site, logits_output.next_token_logprobs)
        mask = logits_output.sampling_mask_output
        if mask is None:
            return
        # The sampler already reduced ``statuses`` over the group.
        self.sync(site, mask.selected_logprobs)
        if mask.support_logprobs is not None:
            self.sync(site, mask.token_ids)
            self.sync(site, mask.lengths)
            self.sync(site, mask.support_logprobs)

    def available_memory_gb(self, site: SpecTpSyncSite, device, gpu_id, *, group):
        """Free GPU memory, reduced to the group minimum when ``site`` is on."""
        distributed = self.enabled(site) and group.world_size > 1
        return get_available_gpu_memory(
            device,
            gpu_id,
            distributed=distributed,
            cpu_group=group.cpu_group if distributed else None,
        )

    def group_all(self, site: SpecTpSyncSite, flag: bool, *, group) -> bool:
        """``flag``, False when it is False on any rank of the group and ``site`` is on."""
        if not self.enabled(site) or group.world_size <= 1:
            return flag
        tensor = torch.tensor(int(flag), dtype=torch.int32)
        torch.distributed.all_reduce(
            tensor, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
        return bool(tensor.item())
