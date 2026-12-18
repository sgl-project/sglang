# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate SGLang's virtual DCP token rows to rank-local SCALA rows."""

from __future__ import annotations

import msgspec
import numpy as np


class PagedStateLayout(msgspec.Struct, frozen=True):
    """Coordinate contract between the widened allocator and a local KV pool.

    SGLang allocates pages containing ``physical_page_size * dcp_size`` virtual
    rows. Rank ``r`` owns virtual row ``v`` when ``v % dcp_size == r`` and the
    corresponding row in its physical pool is ``v // dcp_size``. A widened
    virtual page and each rank's physical page keep the same numeric page ID.
    """

    allocator_page_size: int
    physical_page_size: int
    dcp_size: int = 1
    dcp_rank: int = 0

    def __post_init__(self) -> None:
        if self.physical_page_size <= 0 or self.dcp_size <= 0:
            raise ValueError("SCALA paged layout sizes must be positive")
        if not 0 <= self.dcp_rank < self.dcp_size:
            raise ValueError("SCALA DCP rank must be within the DCP group")
        expected = self.physical_page_size * self.dcp_size
        if self.allocator_page_size != expected:
            raise ValueError(
                "SCALA allocator page size must equal physical page size times "
                f"DCP size ({self.physical_page_size} * {self.dcp_size} = "
                f"{expected}); got {self.allocator_page_size}"
            )

    @classmethod
    def identity(cls, page_size: int) -> PagedStateLayout:
        return cls(
            allocator_page_size=page_size,
            physical_page_size=page_size,
        )

    def local_pages(self, pages: np.ndarray) -> np.ndarray:
        """Return rank-local page IDs (numerically identical by construction)."""
        return pages

    def local_rows(self, rows: np.ndarray) -> np.ndarray:
        """Owner-filter virtual rows and collapse them into the local pool."""
        if self.dcp_size == 1 or rows.size == 0:
            return rows
        owned = rows[rows % self.dcp_size == self.dcp_rank]
        return owned // self.dcp_size
