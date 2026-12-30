"""--speculative-adaptive for DSPARK: the draft block length by the load of the busiest attention-DP rank.

The adaptive config keeps its schema: integer-string keys are the smallest request count of a tier, and a tier's
``candidate_steps`` are the block lengths (drafts per verify, so ``speculative_num_draft_tokens = steps + 1``) it
allows. The count is that of the busiest attention-DP rank in the step. A tier that allows the current block keeps
it, so a tier with two blocks is the band in which no switch happens; a tier that does not allows the candidate
nearest to the current block. Acceptance does not move the block: ranks accept differently, while the request
counts of all ranks are known to every rank in every decode step (``batch.global_num_tokens``), so the choice
needs no exchange between ranks.

The launch block (--speculative-dspark-block-size) must be the longest candidate: KV pools, per-request
reservations and the logits buffer are sized for it.
"""

from __future__ import annotations

import bisect
import functools
import json
import logging
import time
from typing import TYPE_CHECKING, Optional

import msgspec

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    attn_dp_enabled_of,
    get_spec,
    max_speculative_num_draft_tokens,
)
from sglang.srt.utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

# Measured for DeepSeek-V4.1-Flash on H200 (decode TP4 / attention DP4, block 5 vs 3, code text);
# block 3 wins from 48 busiest-rank requests, 44-47 is the band, other loads set --speculative-adaptive-config.
DSPARK_DEFAULT_SHORT_BLOCK = 3
DSPARK_DEFAULT_TIER_STARTS = (1, 44, 48)

_SWITCH_LOG_INTERVAL_S = 1.0


def dspark_default_adaptive_config(launch_block: int) -> dict[str, dict]:
    """A launch block no longer than the short block gets a single-block table: it runs fixed."""
    short = min(DSPARK_DEFAULT_SHORT_BLOCK, launch_block)
    low, band, high = DSPARK_DEFAULT_TIER_STARTS
    return {
        str(low): {"candidate_steps": [launch_block]},
        str(band): {"candidate_steps": [short, launch_block]},
        str(high): {"candidate_steps": [short]},
    }


def dspark_default_table_fixed_reason(cfg) -> Optional[str]:
    """Why the built-in table runs the launch block fixed: no rank reaches the tier that leaves it.
    cfg: the resolving view once the running limit is resolved."""
    if cfg.speculative_adaptive_config is not None or cfg.cuda_graph_config is None:
        return None
    decode = cfg.cuda_graph_config.decode
    short_from = DSPARK_DEFAULT_TIER_STARTS[-1]
    if decode.backend == Backend.DISABLED or not decode.bs:
        limit = "decode graphs are off"
    else:
        largest_graph = max(decode.bs)
        if cfg.max_running_requests is not None:
            largest_graph = min(
                largest_graph, max(1, cfg.max_running_requests // cfg.attn_dp_size)
            )
        if largest_graph >= short_from:
            return None
        limit = (
            f"a rank runs at most {largest_graph} requests in a decode graph "
            "(graph sizes and --max-running-requests)"
        )
    return (
        f"{limit}, and the built-in table switches to a shorter block only from {short_from} "
        "requests in a decode graph; --speculative-adaptive-config sets other tiers"
    )


def dspark_adaptive_unsupported_reason(server_args: ServerArgs) -> Optional[str]:
    """Why the arguments rule out adaptive DSPARK; the worker checks the rest at start-up."""
    view = resolved_view(server_args)
    if not current_platform.is_cuda():
        return (
            "it needs NVIDIA GPUs (start-up warms the CUDA attention backend's kernels)"
        )
    if view.disaggregation_mode == "prefill":
        return "a prefill server runs no decode step"
    if not attn_dp_enabled_of(view) or view.attn_dp_size != view.tp_size:
        return (
            "DSPARK switches the block length only under attention DP with one GPU "
            "per attention rank (--attn-dp-size equal to --tp-size, --dp-size 1)"
        )
    if view.pp_size != 1:
        return "pipeline parallelism (every stage would need graphs of every block)"
    if envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get():
        return (
            "SGLANG_SCHEDULER_SKIP_ALL_GATHER=1 (every rank needs the request counts "
            "of all ranks to pick the block)"
        )
    if view.forward_hooks:
        return "--forward-hooks (the other blocks' graphs would capture the hooks)"
    if view.elastic_ep_backend is not None:
        return "--elastic-ep-backend (elastic EP recaptures only the active block's graphs)"
    return None


class DSparkBlockTiers(msgspec.Struct, frozen=True):
    """Tier i covers busiest-rank request counts from tier_starts[i] up to the next start."""

    tier_starts: tuple[int, ...]
    tier_blocks: tuple[tuple[int, ...], ...]  # ascending block lengths per tier

    @classmethod
    def from_config(cls, cfg: dict, *, launch_block: int) -> DSparkBlockTiers:
        tiers = []
        for key, entry in cfg.items():
            if not key.isdigit():
                raise ValueError(
                    f"DSPARK adaptive config: key {key!r} is not a request count; the "
                    "acceptance knobs of EAGLE do not apply to DSPARK"
                )
            if not isinstance(entry, dict) or set(entry) != {"candidate_steps"}:
                raise ValueError(
                    f"DSPARK adaptive config: tier {key} must hold only candidate_steps, "
                    f"got {entry!r}"
                )
            blocks = entry["candidate_steps"]
            if (
                not isinstance(blocks, list)
                or not blocks
                or not all(type(b) is int and b >= 1 for b in blocks)
            ):
                raise ValueError(
                    f"DSPARK adaptive config: tier {key} candidate_steps must be a list "
                    f"of positive block lengths, got {blocks!r}"
                )
            tiers.append((int(key), tuple(sorted(set(blocks)))))
        if not tiers:
            raise ValueError("DSPARK adaptive config has no tier")
        tiers.sort()
        longest = max(b for _, blocks in tiers for b in blocks)
        if longest != launch_block:
            raise ValueError(
                f"DSPARK adaptive config: the launch block {launch_block} "
                "(--speculative-dspark-block-size) must be the longest candidate, got "
                f"{longest}; KV pools and reservations are sized for the launch block"
            )
        return cls(
            tier_starts=tuple(start for start, _ in tiers),
            tier_blocks=tuple(blocks for _, blocks in tiers),
        )

    @property
    def candidate_blocks(self) -> list[int]:
        return sorted({b for blocks in self.tier_blocks for b in blocks})

    def choose(self, *, num_requests: int, current_block: int) -> int:
        """The block of a step whose busiest rank has num_requests requests."""
        tier = max(0, bisect.bisect_right(self.tier_starts, num_requests) - 1)
        blocks = self.tier_blocks[tier]
        if current_block in blocks:
            return current_block
        return min(blocks, key=lambda b: (abs(b - current_block), -b))

    def with_launch_block_from(self, start: int) -> DSparkBlockTiers:
        """The table up to start, then one last tier of only the launch block."""
        keep = [
            i for i, tier_start in enumerate(self.tier_starts) if tier_start < start
        ]
        return DSparkBlockTiers(
            tier_starts=(*(self.tier_starts[i] for i in keep), start),
            tier_blocks=(
                *(self.tier_blocks[i] for i in keep),
                (self.candidate_blocks[-1],),
            ),
        )

    def graph_bs(self, capture_bs: list[int], *, block: int) -> list[int]:
        """The decode graph sizes a step of this block can pad to: a graph of size s serves the busiest-rank
        counts above the next smaller graph, up to s. The launch block keeps every size: its capture runs
        the forwards a fixed-block server runs at start-up, so their shape-specialized kernels (MoE tiles
        of the largest graphs) are built before the server is ready, not at a later step past the graphs."""
        sizes = sorted(capture_bs)
        if block == self.candidate_blocks[-1]:
            return sizes
        ends = [start - 1 for start in self.tier_starts[1:]] + [max(sizes)]
        spans = [
            (1 if i == 0 else start, end)
            for i, (start, end) in enumerate(zip(self.tier_starts, ends))
            if block in self.tier_blocks[i]
        ]
        return [
            size
            for prev, size in zip([0, *sizes], sizes)
            if any(lo <= size and prev < hi for lo, hi in spans)
        ]


@functools.lru_cache(maxsize=8)
def load_dspark_block_tiers(
    *, cfg_path: Optional[str], launch_block: int
) -> DSparkBlockTiers:
    if cfg_path is None:
        cfg = dspark_default_adaptive_config(launch_block)
    else:
        with open(cfg_path) as f:
            cfg = json.load(f)
    return DSparkBlockTiers.from_config(cfg, launch_block=launch_block)


def dspark_adaptive_graph_bs(
    capture_bs: list[int], *, num_draft_tokens: Optional[int]
) -> list[int]:
    """The decode graph sizes a runner of this width captures; unchanged unless DSPARK is adaptive."""
    spec = get_spec()
    if not spec.speculative_adaptive or spec.speculative_algorithm != "DSPARK":
        return capture_bs
    tiers = load_dspark_block_tiers(
        cfg_path=spec.speculative_adaptive_config,
        launch_block=max_speculative_num_draft_tokens() - 1,
    )
    sizes = tiers.graph_bs(capture_bs, block=num_draft_tokens - 1)
    if not sizes:
        raise ValueError(
            f"DSPARK adaptive: block {num_draft_tokens - 1} is never chosen for the "
            f"decode graph sizes {capture_bs}; lower its tier start"
        )
    return sizes


class DSparkBlockPolicy:
    """AdaptiveSpecPolicy of DSPARK: batch_size is the request count of the busiest attention-DP rank."""

    def __init__(self, *, tiers: DSparkBlockTiers, launch_block: int) -> None:
        self._tiers = tiers  # the table the states and graphs are built for
        self._choice_tiers = tiers
        self._current_block = launch_block
        self.switch_ct = 0
        self._logged_at = 0.0

    @property
    def candidate_steps(self) -> list[int]:
        return self._tiers.candidate_blocks

    def set_cuda_graph_bs(self, cuda_graph_bs: Optional[list[int]]) -> None:
        """Unused: the graph runners prune their own sizes (dspark_adaptive_graph_bs)."""

    def keep_launch_block_past_graphs(
        self, *, largest_graph: int, max_requests: int
    ) -> None:
        """Past the largest verify graph a step runs eagerly, where a shorter block saves no step time."""
        if max_requests > largest_graph:
            self._choice_tiers = self._tiers.with_launch_block_from(largest_graph + 1)
            log_info_on_rank0(
                logger,
                f"DSPARK adaptive: the launch block from {largest_graph + 1} requests on the "
                f"busiest rank, past the largest decode graph (up to {max_requests} per rank)",
            )

    def get_steps_for_batch(self, batch_size: int) -> int:
        block = self._choice_tiers.choose(
            num_requests=batch_size, current_block=self._current_block
        )
        if block != self._current_block:
            self._current_block = block
            self.switch_ct += 1
            now = time.perf_counter()
            if now - self._logged_at > _SWITCH_LOG_INTERVAL_S:
                self._logged_at = now
                log_info_on_rank0(
                    logger,
                    f"DSPARK adaptive: block {block} from here, {batch_size} requests "
                    f"on the busiest rank, switch {self.switch_ct}",
                )
        return block

    def on_verify_complete(
        self, num_correct_drafts_per_req: list[int], batch_size: int
    ) -> None:
        return None

    def cuda_graph_bs_for_step(self, step: int) -> Optional[list[int]]:
        return None
