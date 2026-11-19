"""ROCm part of the inkling override declarations: the gfx950/gfx942 and MegaMoE guards.
inkling calls it on HIP; it is pure Python and never imports aiter."""

import logging
from typing import Any

from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


def validate(cfg: Any) -> None:
    """The Inkling2 checks of ROCm."""
    platform = get_platform()
    # its kernels are sized and tuned for gfx950; gfx942 runs them with portable fallbacks
    if not (platform.is_gfx95 or platform.is_gfx942):
        raise ValueError(
            "Inkling2 on ROCm requires gfx950 (MI350X / MI355X) or gfx942 "
            "(MI300X / MI325X)"
        )
    if platform.is_gfx942:
        # gfx942 passes the Inkling2 unit suites, including the ROCm kernel tests
        # against float64/torch references, but the sizes and tuning are gfx950's,
        # so say so rather than claim parity.
        logger.warning(
            "Inkling2 on gfx942 (MI300X / MI325X): kernels pass their correctness "
            "tests here, but are sized and tuned for gfx950, and the gfx950-only "
            "fast paths (Gluon MFMA-order experts, the AITER Triton GEMM) fall "
            "back to portable kernels. Expect correct results, not gfx950 "
            "performance."
        )
    if "megamoe" in (cfg.moe_a2a_backend, cfg.moe_runner_backend):
        raise ValueError(
            "Inkling2's MegaMoE runs DeepGEMM kernels over CUDA symmetric "
            "memory; on ROCm its experts run their own kernels with an "
            "expert-parallel all-reduce. Drop --moe-a2a-backend / "
            "--moe-runner-backend megamoe."
        )
