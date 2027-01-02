# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA state arenas with SGLang's decode preallocation request pool."""

from sglang.srt.disaggregation.decode import HybridMambaDecodeReqToTokenPool
from sglang.srt.scala.hybrid_pool import ScalaHybridReqToTokenPool


class ScalaHybridMambaDecodeReqToTokenPool(
    ScalaHybridReqToTokenPool, HybridMambaDecodeReqToTokenPool
):
    """Reuse native decode capacity and SCALA recurrent-slot tracking.

    Native decode owns construction and preallocation capacity. SCALA's
    existing pool hooks supply canonical storage and record admitted slots.
    """
