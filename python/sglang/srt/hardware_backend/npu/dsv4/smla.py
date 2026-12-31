"""BF16 sparse MLA graph compatibility on Ascend A2/A3."""

import logging
from collections.abc import Callable
from copy import copy
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import ForwardMetadata

logger = logging.getLogger(__name__)


def can_capture_smla_metadata(
    *,
    metadata: "ForwardMetadata",
    window_size: int,
    build_schedules: Callable[["ForwardMetadata"], dict[str, torch.Tensor]],
) -> bool:
    # Keep the bucket's warmup lengths and dispatch tables intact.
    probe = copy(metadata)
    width = metadata.dsv4_max_input_capacity
    short = width + 1
    # Span multiple scheduling tiles and flip the C2 remainder.
    long = width + 8 * window_size
    try:
        probe.actual_seq_lengths_kv = torch.full_like(
            metadata.actual_seq_lengths_kv, long
        )
        long_schedules = build_schedules(probe)
        # Keep odd rows long to detect replay broadcasting the first KV length.
        even_rows = probe.actual_seq_lengths_kv[::2]
        even_rows.fill_(short)
        mixed_schedules = build_schedules(probe)

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(
            graph, stream=torch.npu.Stream(), auto_dispatch_capture=True
        ):
            captured = build_schedules(probe)

        # A frozen schedule can pass a single replay. Require each table to
        # match eager at both lengths and to change between them.
        checks = [
            (long_schedules[key] != mixed_schedules[key]).any() for key in captured
        ]
        for length, expected in ((long, long_schedules), (short, mixed_schedules)):
            even_rows.fill_(length)
            graph.replay()
            for key, output in captured.items():
                checks.append((output == expected[key]).all())
        if torch.stack(checks).all().item():
            logger.debug(
                "Capturing BF16 SMLA verify schedules for bs=%d",
                probe.actual_seq_lengths_kv.numel(),
            )
            return True
    except torch.OutOfMemoryError:
        raise
    except RuntimeError as exc:
        logger.warning("Keeping BF16 SMLA verify schedules outside NPUGraph: %s", exc)
        return False

    logger.warning("Could not verify dynamic BF16 SMLA replay. Using eager schedules.")
    return False
