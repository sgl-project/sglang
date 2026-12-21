# SPDX-License-Identifier: Apache-2.0
"""Fused FlyDSL Markov W2 GEMM + Philox4x32-10 Gumbel-max + TP4 IPC reduce (BS <= 12)."""

from .host import MarkovTP4Walker, markov_w2_gumbel_step
from .reference import R, V_SHARD, V_TOTAL, reference_step

__all__ = [
    "MarkovTP4Walker",
    "R",
    "V_SHARD",
    "V_TOTAL",
    "markov_w2_gumbel_step",
    "reference_step",
]
