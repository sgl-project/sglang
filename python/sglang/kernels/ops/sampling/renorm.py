"""Top-k / top-p probability renormalization, resolved once per platform.

A name is ``None`` where the platform has no kernel for it.
"""

from sglang._lazy_import import LazyImport
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_platform

_platform = get_platform()

if _platform.has_flashinfer:
    # Resolved on first call: CUDA builds without FlashInfer must still import
    # this module.
    top_k_renorm_prob = LazyImport("flashinfer.sampling", "top_k_renorm_probs")
    top_p_renorm_prob = LazyImport("flashinfer.sampling", "top_p_renorm_probs")
elif _platform.is_mlu:
    from sglang.srt.hardware_backend.mlu.sampling.renorm import (
        top_k_renorm_prob,
        top_p_renorm_prob,
    )
elif _platform.is_npu:
    try:
        from sgl_kernel_npu.operators.sample import top_k_renorm_prob, top_p_renorm_prob
    except ImportError:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
elif _platform.is_musa or _platform.is_xpu:
    try:
        from sgl_kernel import top_k_renorm_prob, top_p_renorm_prob
    except Exception:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
elif current_platform.capabilities.supports_triton:
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_k_renorm_probs_triton as top_k_renorm_prob,
    )
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_p_renorm_probs_triton as top_p_renorm_prob,
    )
else:
    top_k_renorm_prob = None
    top_p_renorm_prob = None

__all__ = ["top_k_renorm_prob", "top_p_renorm_prob"]
