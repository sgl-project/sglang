"""ROCm part of the inkling override declarations: the arch and MegaMoE guards.
inkling calls it on HIP; it is pure Python and never imports aiter."""

from typing import Any

import torch


def validate(cfg: Any) -> None:
    """The Inkling2 checks of ROCm."""
    # Tuned for gfx950. gfx942 runs the software expert tiles (the gfx950-only
    # Gluon / v_cvt_scalef32 paths are gated off there), sized for its 64 KB LDS.
    # Fails fast on a node with no supported GPU; each worker checks the GPU it is
    # actually given when it builds the model (Inkling2ForConditionalGeneration).
    ok = [
        any(
            gfx in torch.cuda.get_device_properties(i).gcnArchName
            for gfx in ("gfx95", "gfx942")
        )
        for i in range(torch.cuda.device_count())
    ]
    # Encoder ranks (and DP encoders) run on consecutive GPUs from base_gpu_id, and
    # the encoder reports SERVING before they build the model, so check them here.
    encoder_gpus = slice(
        cfg.base_gpu_id, cfg.base_gpu_id + max(cfg.tp_size, cfg.dp_size)
    )
    if not any(ok) or (cfg.encoder_only and not all(ok[encoder_gpus])):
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
