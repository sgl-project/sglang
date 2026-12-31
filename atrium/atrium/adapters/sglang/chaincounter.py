# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selected batch receipt storage; every layer-wait and QUIET operation remains main's implementation."""

from .layercounter import LayerCounter, _Batch


class Batch(_Batch):
    __slots__ = ("chain_landing", "chain_ordinary")


class Counter(LayerCounter):
    def update_producer(self, nreq=0):
        self.producer_index += 1
        b = self.batches[self.producer_index] = Batch(self.make_group(nreq) if nreq else self.make_group(), self.native)
        b.index = self.producer_index
        return self.producer_index
