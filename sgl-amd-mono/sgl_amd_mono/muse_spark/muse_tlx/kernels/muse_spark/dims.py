"""Muse Spark model dimensions of one rank of eight (TP8)."""

import triton.language as tl

WORLD = tl.constexpr(8)
HIDDEN = tl.constexpr(8192)
HEAD_DIM = tl.constexpr(64)
Q_HEADS = tl.constexpr(16)  # 128 / 8
KV_HEADS = tl.constexpr(2)  # 16 / 8
Q = tl.constexpr(1024)  # Q_HEADS * HEAD_DIM: the q, output gate and attention widths
KV = tl.constexpr(128)  # KV_HEADS * HEAD_DIM
# The fused projection's rows, in QKVOGateParallelLinear's order: q | k | v | gate.
K_ROW = tl.constexpr(1024)
V_ROW = tl.constexpr(1152)
GATE_ROW = tl.constexpr(1280)
QKVG = tl.constexpr(2304)
