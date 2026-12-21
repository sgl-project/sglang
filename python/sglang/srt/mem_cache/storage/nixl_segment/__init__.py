# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""Pre-allocated segment-ring local NVMe storage backend for SGLang HiCache."""

from .config import HiCacheNixlSegmentConfig
from .hicache_nixl_segment import HiCacheNixlSegment

__all__ = [
    "HiCacheNixlSegment",
    "HiCacheNixlSegmentConfig",
]
