"""ENG1 (AUDIT34 F2): one INFO line per rank and distinct tag, at the first call made under CUDA graph capture.

``<NAME>_ENGAGED rank=<r> ...`` is what engaged.py counts per arm: a q38_ab / boot key whose captured graph silently
took the old path otherwise reads as a clean result. Callers gate the call on their key, so served paths with the
key off pay nothing; with it on, eager calls pay one capture check until the first captured call has logged.
"""

import logging

import torch

logger = logging.getLogger(__name__)
_SEEN: set = set()


def log_captured(name: str, tag, fmt: str = "", *args) -> None:
    if (name, tag) in _SEEN or not torch.cuda.is_current_stream_capturing():
        return
    _SEEN.add((name, tag))
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    logger.info("%s_ENGAGED rank=%d " + fmt, name, rank, *args)
