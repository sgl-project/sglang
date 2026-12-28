"""SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ=1: DSA indexer q path in one launch (H89 IQ kernel, h89_iq.cu) for M <= 16 tokens.

Replaces, in the H26 captured verify / draft-extend indexer: wq_b GEMV (FlashInfer) + side-stream head gate (Triton)
+ its event join + fused q path (Triton). 32 clusters of 4 CTAs (one per indexer head); the CTA's wq_b rows and its
weights_proj slice stream into SMEM before griddepcontrol.wait (PDL), so they load while the q_a norm runs.
Numerics: wq_b and head-gate sums are fp32 with a different (fixed) accumulation order (Q2); query is rounded to bf16
as the stock GEMV output; the q path (Hadamard, ue8m0 FP8 quant, gate product) is the stock op sequence."""

import logging
import os

import torch

logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ", "0").strip() not in ("", "0")
_PDL = os.environ.get("SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_PDL", "1").strip() not in ("", "0")
# SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_NORM=1 (with H89_IQ): the kernel reads the RAW q_a and applies q_a_layernorm itself, so the q path
# no longer waits for the q norm (which moves to alt_stream for q_b); forward_mla stashes (q_raw, w, eps, event).
_NORM = os.environ.get("SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_NORM", "0").strip() not in ("", "0")
# SGLANG_OPT_DSA_INDEXER_FUSED_K_GATE_GEMM=1: indexer wk and the k-pool compress gate as ONE low-M GEMM ([wk; gate], 256 x 4096) on the
# prelaunched k stream; key = k_norm(y[:, :128]) (strided view), score = y[:, 128:].
_KG = os.environ.get("SGLANG_OPT_DSA_INDEXER_FUSED_K_GATE_GEMM", "0").strip() not in ("", "0")
# SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_SMALL_M_ROWS=1: SMEM sized for 8 token rows when M <= 8 (146 KB instead of 182 KB; offsets only, same bits)
_MR = os.environ.get("SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_SMALL_M_ROWS", "0").strip() not in ("", "0")
MAX_M = 16
_EXT = None
_BROKEN = False


def enabled() -> bool:
    return _ENABLED and not _BROKEN


def norm_enabled() -> bool:
    return _NORM and enabled()


def kg_enabled() -> bool:
    return _KG


def _ext():
    global _EXT, _BROKEN
    if _EXT is not None or _BROKEN:
        return _EXT
    try:
        from torch.utils.cpp_extension import load

        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "h89_iq.cu")
        bdir = os.environ.get("SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_BUILD_DIR", "/tmp/sglang_h89_iq")
        os.makedirs(bdir, exist_ok=True)
        _EXT = load(
            name="h89_iq",
            sources=[src],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_103a,code=sm_103a"],
            build_directory=bdir,
            verbose=False,
        )
    except Exception as e:  # pragma: no cover
        logger.warning("H89 IQ kernel unavailable: %r", e)
        _BROKEN = True
        _EXT = None
    return _EXT


def usable(indexer, x: torch.Tensor, q_lora: torch.Tensor) -> bool:
    if not enabled() or x.dim() != 2 or q_lora.dim() != 2:
        return False
    m = x.shape[0]
    if m < 1 or m > MAX_M or q_lora.shape[0] != m:
        return False
    if indexer.n_heads != 32 or indexer.head_dim != 128 or q_lora.shape[1] != 1536 or x.shape[1] != 4096:
        return False
    w = indexer.wq_b.weight
    wp = indexer.weights_proj.weight
    if w.dtype != torch.bfloat16 or tuple(w.shape) != (4096, 1536) or not w.is_contiguous():
        return False
    if wp.dtype != torch.float32 or tuple(wp.shape) != (32, 4096) or not wp.is_contiguous():
        return False
    if q_lora.dtype != torch.bfloat16 or x.dtype != torch.bfloat16 or q_lora.stride(1) != 1 or x.stride(1) != 1:
        return False
    if (q_lora.stride(0) * 2) % 16 or (x.stride(0) * 2) % 8:
        return False
    return _ext() is not None


def iq(indexer, x: torch.Tensor, q_lora: torch.Tensor, qn_w=None, qn_eps: float = 1e-5):
    """Returns (q_fp8 [M,32,128] e4m3, q_scale [M,32,1] fp32, weights [M,32,1] fp32) as fused_indexer_qpath."""
    m = x.shape[0]
    dev = x.device
    q_fp8 = torch.empty((m, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
    q_scale = torch.empty((m, 32, 1), dtype=torch.float32, device=dev)
    weights = torch.empty((m, 32, 1), dtype=torch.float32, device=dev)
    _ext().iq(
        q_lora, x, indexer.wq_b.weight, indexer.weights_proj.weight, None, None, None,
        q_fp8.view(torch.uint8), q_scale, weights,
        128 ** -0.5, float(indexer.softmax_scale), float(indexer.n_heads ** -0.5),
        indexer.scale_fmt is not None, _PDL, None, qn_w, float(qn_eps), None, _MR,
    )
    return q_fp8, q_scale, weights
