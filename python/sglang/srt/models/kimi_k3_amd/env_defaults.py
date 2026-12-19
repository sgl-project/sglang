"""AITER and SGLang env defaults Kimi-K3.1 is served with on gfx950."""

import logging
import os

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

K31_BF16_TUNED_GEMM = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "kimi_k31_bf16_tuned_gemm.csv"
)

# With the op, torch's cache starves HSA queue scratch at 128K
# (HSA_STATUS_ERROR_OUT_OF_RESOURCES). Cookbook cells set 6 or 10, which is
# not enough at the default mem-fraction.
_SDMA_RUNTIME_RESERVE_GB = 22.0


def apply_kimi_k31_rocm_env_defaults() -> None:
    """AITER and SGLang env defaults Kimi-K3.1 is served with on gfx950, unless the user set them."""
    # AITER's opus MoE stage 2 otherwise stores per-slot down outputs in fp8 before the
    # top-k sum: 11x the error of the bf16 partials the reference keeps.
    os.environ.setdefault("AITER_OPUS_STAGE2_FP8", "0")
    # the same experts as AITER's biased top-k, in under half its time
    os.environ.setdefault("SGLANG_K3_RADIX4_TOPK", "1")
    if envs.SGLANG_ROCM_K3_SDMA_MOE.get():
        if not envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.is_set():
            envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.set(_SDMA_RUNTIME_RESERVE_GB)
        else:
            current = envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.get()
            # 0 is an explicit opt-out; values below 22 are treated as too small
            if 0 < current < _SDMA_RUNTIME_RESERVE_GB:
                logger.warning(
                    "SGLANG_ROCM_K3_SDMA_MOE raises SGLANG_ROCM_RUNTIME_RESERVE_GB "
                    "from %s to %s (HSA queue scratch at 128K). Set 0 to reserve nothing.",
                    current,
                    int(_SDMA_RUNTIME_RESERVE_GB),
                )
                envs.SGLANG_ROCM_RUNTIME_RESERVE_GB.set(_SDMA_RUNTIME_RESERVE_GB)
    if "AITER_CONFIG_GEMM_BF16" not in os.environ:
        from sglang.srt.utils.aiter_tuned_tables import GEMM_BF16, install_intree_table

        # the K3.1 rows add shapes aiter does not tune; a shape it tunes keeps aiter's row
        install_intree_table(GEMM_BF16, (K31_BF16_TUNED_GEMM,))
