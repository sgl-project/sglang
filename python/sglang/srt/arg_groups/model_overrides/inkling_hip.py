"""ROCm part of the inkling override declarations: the arch and MegaMoE guards.
inkling calls it on HIP; it is pure Python and never imports aiter."""

from typing import Any

from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import is_gfx942_supported


def validate(cfg: Any) -> None:
    """The Inkling2 checks of ROCm."""
    # Tuned for gfx950. gfx942 runs the software expert tiles (the gfx950-only
    # Gluon / v_cvt_scalef32 paths are gated off there), sized for its 64 KB LDS.
    if not (get_platform().is_gfx95 or is_gfx942_supported()):
        raise ValueError(
            "Inkling2 on ROCm requires gfx950 (MI350X / MI355X) or "
            "gfx942 (MI300X / MI325X)"
        )
    if "megamoe" in (cfg.moe_a2a_backend, cfg.moe_runner_backend):
        raise ValueError(
            "Inkling2's MegaMoE runs DeepGEMM kernels over CUDA symmetric "
            "memory; on ROCm its experts run their own kernels with an "
            "expert-parallel all-reduce. Drop --moe-a2a-backend / "
            "--moe-runner-backend megamoe."
        )
