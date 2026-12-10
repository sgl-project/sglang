"""ROCm part of the inkling override declarations: the arch and MegaMoE guards.
inkling calls it on HIP; it is pure Python and never imports aiter."""

from typing import Any

from sglang.kernels.jit.utils.compile.toolchain import _hip_gpu_arch_name
from sglang.srt.utils.device import local_worker_gpu_id


def validate(cfg: Any, *, gpu_id: int | None = None) -> None:
    """The Inkling2 checks of ROCm."""
    # Tuned for gfx950. gfx942 runs the software expert tiles (the gfx950-only
    # Gluon / v_cvt_scalef32 paths are gated off there), sized for its 64 KB LDS.
    nnodes = getattr(cfg, "nnodes", 1)
    pp_size = getattr(cfg, "pp_size", 1)
    tp_size = getattr(cfg, "tp_size", 1)
    pp_per_node = max(pp_size // nnodes, 1)
    tp_per_node = tp_size // max(nnodes // pp_size, 1)
    base = getattr(cfg, "base_gpu_id", 0)
    step = getattr(cfg, "gpu_id_step", 1)
    dp_stride = tp_size * pp_size * step
    if gpu_id is not None:
        # Ray placement determines this actor's process-local device ordinal.
        devices = {gpu_id}
    elif getattr(cfg, "use_ray", False):
        # The driver's visible GPUs need not contain any placement-group GPU.
        # SchedulerActor validates its own GPU after Ray assigns the actor.
        devices = set()
    elif getattr(cfg, "encoder_only", False):
        # Both MMEncoder's TP launcher and its DP launcher use consecutive
        # devices; gpu_id_step is only part of the scheduler's placement.
        devices = {
            base + rank for rank in range(max(tp_size, getattr(cfg, "dp_size", 1)))
        }
    else:
        devices = {
            local_worker_gpu_id(
                base,
                step,
                tp_per_node,
                tp,
                pp,
                pp_per_node,
                dp_gpu_offset=dp * dp_stride,
            )
            for dp in range(getattr(cfg, "dp_size", 1))
            for pp in range(pp_per_node)
            for tp in range(tp_per_node)
        }
    for device in sorted(devices):
        target = _hip_gpu_arch_name(device).split(":", 1)[0]
        if target != "gfx942" and not target.startswith("gfx95"):
            raise ValueError(
                "Inkling2 on ROCm requires gfx950 (MI350X / MI355X) or "
                f"gfx942 (MI300X / MI325X); assigned GPU {device} is {target}"
            )
    if "megamoe" in (cfg.moe_a2a_backend, cfg.moe_runner_backend):
        raise ValueError(
            "Inkling2's MegaMoE runs DeepGEMM kernels over CUDA symmetric "
            "memory; on ROCm its experts run their own kernels with an "
            "expert-parallel all-reduce. Drop --moe-a2a-backend / "
            "--moe-runner-backend megamoe."
        )
