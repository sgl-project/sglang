from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sglang.srt.arg_groups.engram_config import EngramConfig, EngramPlacement
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.runtime_context import get_platform

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def resolve_hy4_flash_engram_config(server_args: ServerArgs) -> None:
    """Validate --engram-config for Hy4-flash and declare it. The tables are
    sharded by hash head over the TP group, so only 'placement' applies."""
    raw = resolving_view(server_args).engram_config
    if raw is None:
        return
    if not isinstance(raw, dict) or raw.keys() - {"placement"}:
        raise ValueError(
            "--engram-config: Hy4-flash supports only 'placement' (gpu or cpu)."
        )
    config = EngramConfig.from_dict(raw)
    if config.placement == EngramPlacement.CPU and not get_platform().is_cuda:
        raise ValueError("--engram-config: Hy4-flash placement 'cpu' requires CUDA.")
    declare_resolution(
        server_args, "resolve_hy4_flash_engram_config", engram_config=config
    )
    logger.info("Hy4-flash Engram tables: %s", config)
