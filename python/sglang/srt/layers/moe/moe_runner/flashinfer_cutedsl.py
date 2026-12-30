from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)
from sglang.srt.layers.moe.token_dispatcher.flashinfer import FlashinferCombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import TopKOutputChecker
from sglang.srt.layers.quantization.fp4_utils import fp4_quantize
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
from sglang.srt.runtime_context import (
    cutedsl_moe_max_num_tokens,
    get_exec,
    get_memory,
    get_parallel,
)
from sglang.srt.utils.device import get_device_capability
from sglang.srt.utils.log_utils import log_info_on_rank0, print_warning_once

if TYPE_CHECKING:
    from sglang.srt.batch_overlap.single_batch_overlap import DownGemmOverlapArgs
    from sglang.srt.layers.moe.token_dispatcher import (
        DeepEPLLCombineInput,
        DeepEPLLDispatchOutput,
        StandardCombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
        FlashinferDispatchOutput,
    )

logger = logging.getLogger(__name__)

_FP4_SF_VEC_SIZE = 16
_MXFP8_SF_VEC_SIZE = 32
_cutedsl_logged_scalarize: set = set()


# ---------------------------------------------------------------------------
# Weight / scale preparation utilities (called from modelopt_quant.py during
# process_weights_after_loading and lazy wrapper init)
# ---------------------------------------------------------------------------


def use_cutedsl_moe_swap_ab(device: torch.device) -> bool:
    """Select the same weight and execution layout on Blackwell SM100/SM103."""
    if device.type != "cuda":
        return False
    # Resolve the current device before caching so an unindexed "cuda" device
    # cannot reuse another GPU's result after torch.cuda.set_device().
    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return _use_cutedsl_moe_swap_ab(device_index)


@lru_cache(maxsize=None)
def _use_cutedsl_moe_swap_ab(device_index: int) -> bool:
    return get_device_capability(device_index) in ((10, 0), (10, 3))


@lru_cache(maxsize=1)
def _swap_ab_pdl_is_safe() -> bool:
    """FlashInfer < 0.7.7 lacks the memory clobber on swap-AB PDL waits
    (flashinfer#10049); guard direct wrapper and skip-version-check launches."""
    try:
        import flashinfer
        from packaging.version import Version

        return Version(flashinfer.__version__) >= Version("0.7.7")
    except (ImportError, AttributeError, ValueError):
        return False


@lru_cache(maxsize=None)
def _is_sm103_device(device_index: int) -> bool:
    return get_device_capability(device_index) == (10, 3)


@lru_cache(maxsize=None)
def _is_sm100_device(device_index: int) -> bool:
    return get_device_capability(device_index) == (10, 0)


# Pre-tuned B200 (SM100a) W4A8 ClampedRelu2 SwapAB tactics used strictly as a
# fallback when FlashInfer's AutoTuner has no cached entry for the token bucket
# (e.g. prefill buckets above decode autotune max_bs, or --disable-flashinfer-autotune).
# Key: (num_experts, top_k, hidden_size, intermediate_size_per_partition).
_SM100_W4A8_FALLBACK_TACTICS: dict[
    tuple[int, int, int, int], dict[int, tuple[Any, ...]]
] = {
    # Flash TP4 (512E top-10, H=1536, N_local=1792), 19 buckets (1..32768)
    (512, 10, 1536, 1792): {
        1: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 8), False),
        2: (16, ((128, 16), (1, 1), False), ((128, 16), (1, 1), False), (4, 8), True),
        4: (16, ((256, 16), (2, 1), False), ((256, 16), (2, 1), False), (4, 8), False),
        8: (16, ((256, 16), (2, 1), False), ((256, 16), (2, 1), False), (8, 8), False),
        16: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (4, 8), False),
        32: (16, ((512, 16), (2, 1), False), ((512, 16), (2, 1), False), (4, 8), True),
        64: (16, ((512, 16), (2, 1), False), ((512, 16), (2, 1), False), (4, 4), True),
        128: (16, ((512, 16), (2, 1), False), ((512, 16), (2, 1), False), (4, 4), True),
        256: (16, ((512, 16), (2, 1), False), ((512, 16), (2, 1), False), (4, 4), True),
        512: (16, ((512, 16), (2, 1), False), ((512, 16), (2, 1), False), (4, 4), True),
        768: (32, ((512, 32), (2, 1), False), ((512, 32), (2, 1), False), (4, 4), True),
        1024: (
            32,
            ((512, 32), (2, 1), False),
            ((512, 32), (2, 1), False),
            (4, 4),
            True,
        ),
        2048: (
            64,
            ((256, 64), (2, 1), False),
            ((512, 64), (2, 1), False),
            (8, 4),
            True,
        ),
        3072: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (4, 8),
            True,
        ),
        4096: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 8),
            False,
        ),
        7168: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (8, 8),
            False,
        ),
        8192: (
            256,
            ((256, 256), (2, 1), False),
            ((256, 256), (2, 1), False),
            (8, 4),
            True,
        ),
        16384: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            True,
        ),
        32768: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (8, 4),
            True,
        ),
    },
    # Nano TP1 (512E top-10, H=768, N_local=4096), 23 buckets (1..32768)
    (512, 10, 768, 4096): {
        1: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 4), False),
        2: (16, ((128, 16), (1, 1), False), ((256, 16), (2, 1), False), (4, 8), False),
        4: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 4), False),
        8: (16, ((512, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 8), False),
        16: (32, ((256, 32), (2, 1), False), ((128, 32), (1, 1), False), (8, 4), False),
        32: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (8, 4), False),
        64: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (8, 4), False),
        128: (
            16,
            ((512, 16), (2, 1), False),
            ((256, 16), (2, 1), False),
            (8, 4),
            False,
        ),
        256: (
            16,
            ((512, 16), (2, 1), False),
            ((256, 16), (2, 1), False),
            (4, 4),
            False,
        ),
        512: (
            16,
            ((512, 16), (2, 1), False),
            ((256, 16), (2, 1), False),
            (4, 4),
            False,
        ),
        768: (
            16,
            ((512, 16), (2, 1), False),
            ((256, 16), (2, 1), False),
            (4, 4),
            False,
        ),
        1024: (
            32,
            ((512, 32), (2, 1), False),
            ((256, 32), (2, 1), False),
            (4, 4),
            False,
        ),
        1280: (
            32,
            ((512, 32), (2, 1), False),
            ((256, 32), (2, 1), False),
            (4, 4),
            False,
        ),
        1536: (
            32,
            ((512, 32), (2, 1), False),
            ((256, 32), (2, 1), False),
            (4, 4),
            False,
        ),
        1792: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (8, 4),
            True,
        ),
        2048: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (8, 4),
            True,
        ),
        2560: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (8, 8),
            True,
        ),
        3072: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (8, 8),
            True,
        ),
        3584: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            True,
        ),
        4096: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            True,
        ),
        8192: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (8, 4),
            True,
        ),
        16384: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (8, 8),
            True,
        ),
        32768: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            True,
        ),
    },
}


def _w4a8_fallback_tactics_for_device(
    device_index: int,
) -> Optional[dict[tuple[int, int, int, int], dict[int, tuple[Any, ...]]]]:
    if _is_sm103_device(device_index):
        return _SM103_W4A8_FALLBACK_TACTICS
    if _is_sm100_device(device_index):
        return _SM100_W4A8_FALLBACK_TACTICS
    return None


# Pre-tuned GB300 (SM103a) W4A8 ClampedRelu2 SwapAB tactics used strictly as a
# fallback when FlashInfer's AutoTuner has no cached entry for the token bucket
# (e.g. prefill buckets above decode autotune max_bs when
# SGLANG_FLASHINFER_AUTOTUNE_EXTEND is off, or --disable-flashinfer-autotune).
# Key: (num_experts, top_k, hidden_size, intermediate_size_per_partition).
_SM103_W4A8_FALLBACK_TACTICS: dict[
    tuple[int, int, int, int], dict[int, tuple[Any, ...]]
] = {
    # Flash TP4 (512E top-10, H=1536, N_local=1792)
    (512, 10, 1536, 1792): {
        1: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 4), True),
        2: (16, ((128, 16), (1, 1), False), ((128, 16), (1, 1), False), (8, 8), True),
        4: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 8), False),
        8: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 4), False),
        16: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 8), True),
        32: (16, ((512, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 8), True),
        64: (16, ((512, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 8), True),
        128: (16, ((512, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 4), True),
        256: (16, ((512, 16), (2, 1), False), ((512, 16), (2, 1), False), (4, 4), True),
        512: (32, ((512, 32), (2, 1), False), ((512, 32), (2, 1), False), (4, 4), True),
        1024: (
            32,
            ((512, 32), (2, 1), False),
            ((512, 32), (2, 1), False),
            (4, 4),
            True,
        ),
        2048: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (4, 8),
            True,
        ),
        4096: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            False,
        ),
        8192: (
            256,
            ((256, 256), (2, 1), False),
            ((256, 256), (2, 1), False),
            (8, 4),
            True,
        ),
        16384: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            False,
        ),
        32768: (
            256,
            ((256, 256), (2, 1), False),
            ((256, 256), (2, 1), False),
            (8, 4),
            True,
        ),
    },
    # Flash TP8 (512E top-10, H=1536, N_local=896)
    (512, 10, 1536, 896): {
        1: (16, ((128, 16), (1, 1), False), ((256, 16), (2, 1), False), (8, 8), False),
        2: (16, ((256, 16), (2, 1), False), ((256, 16), (2, 1), False), (4, 4), False),
        4: (16, ((128, 16), (1, 1), False), ((256, 16), (2, 1), False), (8, 4), False),
        8: (16, ((256, 16), (2, 1), False), ((256, 16), (2, 1), False), (4, 4), False),
        16: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (4, 4), False),
        32: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (4, 4), False),
        64: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (4, 4), False),
        128: (
            16,
            ((128, 16), (1, 1), False),
            ((128, 16), (1, 1), False),
            (4, 4),
            False,
        ),
        256: (
            16,
            ((128, 16), (1, 1), False),
            ((256, 16), (2, 1), False),
            (8, 4),
            False,
        ),
        512: (
            16,
            ((128, 16), (1, 1), False),
            ((128, 16), (1, 1), False),
            (4, 4),
            False,
        ),
        1024: (
            32,
            ((128, 32), (1, 1), False),
            ((256, 32), (2, 1), False),
            (8, 4),
            False,
        ),
        2048: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (4, 4),
            False,
        ),
        4096: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            False,
        ),
        8192: (
            64,
            ((512, 64), (2, 1), False),
            ((512, 64), (2, 1), False),
            (4, 4),
            False,
        ),
        16384: (
            128,
            ((128, 128), (1, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            False,
        ),
        32768: (
            128,
            ((128, 128), (1, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            False,
        ),
    },
    # Nano TP4 (512E top-10, H=768, N_local=1024)
    (512, 10, 768, 1024): {
        1: (32, ((256, 32), (2, 1), False), ((128, 32), (1, 1), False), (8, 8), False),
        2: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 4), False),
        4: (16, ((128, 16), (1, 1), False), ((128, 16), (1, 1), False), (4, 8), False),
        8: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 4), False),
        16: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 8), False),
        32: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (8, 4), False),
        64: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (4, 4), False),
        128: (
            16,
            ((256, 16), (2, 1), False),
            ((256, 16), (2, 1), False),
            (8, 4),
            False,
        ),
        256: (
            16,
            ((256, 16), (2, 1), False),
            ((256, 16), (2, 1), False),
            (8, 4),
            False,
        ),
        512: (
            16,
            ((512, 16), (2, 1), False),
            ((256, 16), (2, 1), False),
            (8, 4),
            False,
        ),
        1024: (
            32,
            ((512, 32), (2, 1), False),
            ((128, 32), (1, 1), False),
            (4, 8),
            False,
        ),
        2048: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (8, 4),
            False,
        ),
        3584: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (4, 4),
            False,
        ),
        8192: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            False,
        ),
        16384: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            False,
        ),
    },
    # Nano TP2 (512E top-10, H=768, N_local=2048)
    (512, 10, 768, 2048): {
        1: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 4), True),
        2: (16, ((128, 16), (1, 1), False), ((128, 16), (1, 1), False), (4, 8), False),
        4: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 4), False),
        8: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 8), False),
        16: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (8, 8), False),
        32: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 8), False),
        64: (16, ((512, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 8), False),
        128: (
            16,
            ((512, 16), (2, 1), False),
            ((256, 16), (2, 1), False),
            (4, 8),
            False,
        ),
        256: (16, ((512, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 4), True),
        512: (32, ((512, 32), (2, 1), False), ((256, 32), (2, 1), False), (4, 4), True),
        1024: (
            32,
            ((512, 32), (2, 1), False),
            ((256, 32), (2, 1), False),
            (4, 4),
            True,
        ),
        2048: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (4, 4),
            True,
        ),
        4096: (
            128,
            ((128, 128), (1, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            True,
        ),
        8192: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (8, 4),
            True,
        ),
        16384: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            True,
        ),
        32768: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            True,
        ),
    },
    # Nano TP1 (512E top-10, H=768, N_local=4096)
    (512, 10, 768, 4096): {
        1: (16, ((256, 16), (2, 1), False), ((256, 16), (2, 1), False), (4, 8), False),
        2: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 8), False),
        4: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (8, 4), False),
        8: (16, ((256, 16), (2, 1), False), ((128, 16), (1, 1), False), (4, 4), False),
        16: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (4, 4), False),
        32: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (8, 4), False),
        64: (16, ((512, 16), (2, 1), False), ((256, 16), (2, 1), False), (8, 4), False),
        128: (
            16,
            ((512, 16), (2, 1), False),
            ((128, 16), (1, 1), False),
            (8, 4),
            False,
        ),
        256: (
            16,
            ((512, 16), (2, 1), False),
            ((256, 16), (2, 1), False),
            (8, 4),
            False,
        ),
        512: (
            16,
            ((512, 16), (2, 1), False),
            ((256, 16), (2, 1), False),
            (8, 4),
            False,
        ),
        1024: (
            32,
            ((512, 32), (2, 1), False),
            ((256, 32), (2, 1), False),
            (4, 4),
            False,
        ),
        1536: (
            32,
            ((512, 32), (2, 1), False),
            ((256, 32), (2, 1), False),
            (4, 8),
            False,
        ),
        2048: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (4, 8),
            True,
        ),
        3072: (
            64,
            ((512, 64), (2, 1), False),
            ((256, 64), (2, 1), False),
            (4, 8),
            True,
        ),
        4096: (
            128,
            ((128, 128), (1, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            False,
        ),
        8192: (
            128,
            ((256, 128), (2, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            False,
        ),
        16384: (
            128,
            ((128, 128), (1, 1), False),
            ((256, 128), (2, 1), False),
            (4, 4),
            False,
        ),
    },
}

# Pre-tuned SM103a (B300/GB300) non-SwapAB (activations on A, weights on B,
# fused finalize) W4A8 ClampedRelu2 tactics for large prefills (eager and
# breakable prefill CUDA graphs). Shares the exact same MXFP4 weight + MMA
# block-scale layout as SwapAB and caches one wrapper per shape across all
# layers, beating tuned SwapAB by +6% to +42% once tokens/expert fills the
# native M=128 MMA tile.
# Key: (num_experts, top_k, hidden_size, intermediate_size_per_partition)
# Value: (min_tokens, {token_bucket: tactic})
_SM103_W4A8_LARGE_M_NO_SWAP_AB_TACTICS: dict[
    tuple[int, int, int, int], tuple[int, dict[int, tuple[Any, ...]]]
] = {
    # Nano TP4 (512E top-10, H=768, N_local=1024): +14% @ 4K, +28% @ 8K, +42% @ 16K
    (512, 10, 768, 1024): (
        4096,
        {
            4096: (128, ((128, 128), (1, 1), False), ((128, 192), (1, 2), False)),
            8192: (128, ((128, 256), (1, 1), False), ((128, 192), (1, 2), False)),
            16384: (128, ((128, 256), (1, 1), False), ((128, 192), (1, 2), False)),
        },
    ),
    # Nano TP2 (512E top-10, H=768, N_local=2048): +12% @ 4K, +20% @ 8K, +28% @ 16K
    (512, 10, 768, 2048): (
        4096,
        {
            4096: (128, ((128, 256), (1, 1), False), ((128, 192), (1, 1), False)),
            8192: (128, ((128, 256), (1, 1), False), ((128, 192), (1, 1), False)),
            16384: (128, ((128, 256), (1, 1), False), ((128, 192), (1, 2), False)),
        },
    ),
    # Nano TP1 (512E top-10, H=768, N_local=4096): +11% @ 4K, +13% @ 8K, +18-24% @ 16K
    (512, 10, 768, 4096): (
        4096,
        {
            4096: (128, ((128, 256), (1, 1), False), ((128, 192), (1, 1), False)),
            8192: (128, ((128, 256), (1, 1), False), ((128, 192), (1, 1), False)),
            16384: (128, ((128, 256), (1, 1), False), ((128, 192), (1, 1), False)),
        },
    ),
    # Flash TP8 (512E top-10, H=1536, N_local=896): +6% @ 4K, +19% @ 8K, +17% @ 16K
    (512, 10, 1536, 896): (
        4096,
        {
            4096: (128, ((128, 128), (1, 1), False), ((128, 192), (1, 1), False)),
            8192: (128, ((128, 128), (1, 1), False), ((128, 192), (1, 2), False)),
            16384: (128, ((128, 128), (1, 1), False), ((128, 192), (1, 2), False)),
        },
    ),
    # Flash TP4 (512E top-10, H=1536, N_local=1792): +11% @ 8K, +7% @ 16K
    (512, 10, 1536, 1792): (
        8192,
        {
            8192: (128, ((128, 256), (1, 1), False), ((128, 192), (1, 1), False)),
            16384: (128, ((128, 256), (1, 1), False), ((128, 192), (1, 2), False)),
        },
    ),
}

_SM103_W4A8_LARGE_M_MIN_TOKENS = min(
    min_tokens for min_tokens, _ in _SM103_W4A8_LARGE_M_NO_SWAP_AB_TACTICS.values()
)
_SM103_W4A8_NOSWAP_WRAPPERS: dict[tuple[Any, ...], Optional[Any]] = {}


def _resolve_sm103_w4a8_large_m_noswap(
    wrapper: Any,
    probe_inputs: list[Any],
    seq_len: int,
    per_token_scale: Optional[torch.Tensor],
) -> Optional[tuple[Any, tuple[Any, ...]]]:
    """Return a cached (non-SwapAB wrapper, tactic) pair for large SM103a W4A8
    eager prefills, or None to stay on the default SwapAB wrapper."""
    if seq_len < _SM103_W4A8_LARGE_M_MIN_TOKENS or per_token_scale is not None:
        return None
    # Non-SwapAB tactics require the wrapper's opt-in BF16 atomic reduction.
    if not wrapper.use_fused_finalize:
        return None
    if getattr(wrapper, "quant_mode", None) != "w4a8" or not getattr(
        wrapper, "swap_ab", False
    ):
        return None
    if getattr(wrapper, "num_local_experts", None) != getattr(
        wrapper, "num_experts", None
    ):
        return None
    if getattr(wrapper, "output_dtype", None) != torch.bfloat16:
        return None
    act_type = getattr(wrapper, "activation_type", None)
    if getattr(act_type, "name", "") != "ClampedRelu2":
        return None
    clamp_val = getattr(wrapper, "_sm103_clamped_relu2_limit_val", None)
    if clamp_val is None:
        return None

    x = probe_inputs[0]
    if x.device.type != "cuda":
        return None
    dev_idx = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    if not _is_sm103_device(dev_idx):
        return None

    shape_key = (
        wrapper.num_experts,
        wrapper.top_k,
        wrapper.hidden_size,
        wrapper.intermediate_size,
    )
    spec = _SM103_W4A8_LARGE_M_NO_SWAP_AB_TACTICS.get(shape_key)
    if spec is None:
        return None
    min_tokens, table = spec
    if seq_len < min_tokens or seq_len > max(table):
        return None

    from flashinfer.autotuner import AutoTuner

    if AutoTuner.get().is_tuning_mode:
        return None

    is_capturing = torch.cuda.is_current_stream_capturing()
    enable_pdl = bool(getattr(wrapper, "enable_pdl", True))
    use_cg = bool(getattr(wrapper, "use_cuda_graph", False))
    cache_key = (dev_idx, *shape_key, clamp_val, enable_pdl, use_cg)
    if cache_key not in _SM103_W4A8_NOSWAP_WRAPPERS:
        # Never allocate tensors or compile kernels mid-capture; eager warmup
        # ahead of CUDA graph capture populates the cache cleanly.
        if is_capturing:
            return None
        try:
            from flashinfer import CuteDslMoEWrapper

            with torch.inference_mode(False):
                limit_tensor = torch.tensor(
                    [clamp_val], dtype=torch.float32, device=x.device
                )
                ns_wrapper = CuteDslMoEWrapper(
                    num_experts=wrapper.num_experts,
                    top_k=wrapper.top_k,
                    hidden_size=wrapper.hidden_size,
                    intermediate_size=wrapper.intermediate_size,
                    use_cuda_graph=use_cg,
                    max_num_tokens=max(table),
                    num_local_experts=wrapper.num_local_experts,
                    local_expert_offset=wrapper.local_expert_offset,
                    output_dtype=wrapper.output_dtype,
                    device=str(x.device),
                    use_fused_finalize=True,
                    activation_type=act_type,
                    quant_mode="w4a8",
                    swap_ab=False,
                    enable_pdl=enable_pdl,
                    clamped_relu2_limit=limit_tensor,
                )
                ns_wrapper._sm103_limit_tensor_ref = limit_tensor
                ns_wrapper._sm103_noswap_validated = {}
            _SM103_W4A8_NOSWAP_WRAPPERS[cache_key] = ns_wrapper
            log_info_on_rank0(
                logger,
                f"Enabled SM103a W4A8 non-SwapAB large-M CuteDSL MoE wrapper "
                f"(shape={shape_key}, min_tokens={min_tokens}, use_cuda_graph={use_cg}).",
            )
        except Exception:
            _SM103_W4A8_NOSWAP_WRAPPERS[cache_key] = None

    ns_wrapper = _SM103_W4A8_NOSWAP_WRAPPERS[cache_key]
    if ns_wrapper is None:
        return None

    bucket = min(b for b in table if b >= seq_len)
    candidate = table[bucket]
    validated = ns_wrapper._sm103_noswap_validated
    if bucket not in validated:
        if is_capturing:
            return None
        try:
            valid = ns_wrapper._runner.get_valid_tactics(probe_inputs, None)
            validated[bucket] = candidate if candidate in valid else None
        except Exception:
            validated[bucket] = candidate
    tactic = validated[bucket]
    if tactic is None:
        return None
    return ns_wrapper, tactic


def _resolve_w4a8_fallback_tactic(
    wrapper: Any,
    probe_inputs: list[Any],
    seq_len: int,
) -> Optional[tuple[Any, ...]]:
    """Return a pre-tuned Blackwell (SM100a / SM103a) W4A8 tactic only on an AutoTuner cache miss.

    Live autotuned winners always take priority; during tuning mode or on any
    cache hit, returns None so ``wrapper.run`` delegates to ``AutoTuner``.
    """
    if getattr(wrapper, "quant_mode", None) != "w4a8" or not getattr(
        wrapper, "swap_ab", False
    ):
        return None
    if getattr(wrapper, "num_local_experts", None) != getattr(
        wrapper, "num_experts", None
    ):
        return None
    x = probe_inputs[0]
    if x.device.type != "cuda":
        return None
    dev_idx = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    tables = _w4a8_fallback_tactics_for_device(dev_idx)
    if tables is None:
        return None
    shape_key = (
        wrapper.num_experts,
        wrapper.top_k,
        wrapper.hidden_size,
        wrapper.intermediate_size,
    )
    table = tables.get(shape_key)
    if table is None:
        return None

    from flashinfer.autotuner import AutoTuner

    tuner = AutoTuner.get()
    if tuner.is_tuning_mode:
        return None
    runner = getattr(wrapper, "_runner", None)
    if runner is None:
        return None

    act_type = getattr(wrapper, "activation_type", None)
    act_name = (
        "Situ"
        if getattr(wrapper, "situ_beta", None) is not None
        else getattr(act_type, "name", "")
    )
    op_name = f"CuteDslMoEWrapper::run::w4a8::{act_name}::SwapAB"
    input_shapes = tuple(tuner._get_input_sizes(probe_inputs))
    is_cache_hit, _, _, _ = tuner.search_cache(
        op_name,
        [runner],
        input_shapes,
        runner.tuning_config,
        inputs=probe_inputs,
    )
    if is_cache_hit:
        return None

    bucket = min((b for b in table if b >= seq_len), default=max(table))
    candidate = table[bucket]
    # Validate once per (wrapper, bucket) so an incompatible FlashInfer build
    # degrades cleanly to FlashInfer's built-in fallback instead of raising.
    validated = getattr(wrapper, "_sm103_fallback_validated", None)
    if validated is None:
        validated = {}
        wrapper._sm103_fallback_validated = validated
    if bucket not in validated:
        try:
            valid = runner.get_valid_tactics(probe_inputs, None)
            validated[bucket] = candidate if candidate in valid else None
        except Exception:
            validated[bucket] = candidate
    return validated[bucket]


def cutedsl_quant_scale_to_scalar(
    quant_scale: torch.Tensor,
    *,
    name: str,
) -> torch.Tensor:
    """Reduce per-expert quant-domain scale vector to a single scalar.

    The quant domain is the reciprocal of the raw checkpoint scale:
        quant_scale = 1 / raw_scale

    Returns min(quant_scale) = 1/max(raw_scale), which is the TRTLLM CuteDSL
    convention for global scalar activation scales (see TRTLLM quantization.py
    lines 2137-2141: fc2_input_scale = tmp_fc2_input_scale.max().reciprocal()).

    If quant_scale is already scalar (numel==1), returns it unchanged.
    """
    quant_scale = quant_scale.to(torch.float32)
    if quant_scale.numel() == 0:
        print_warning_once(
            f"CuteDSL got empty {name}; using 1.0 fallback.",
        )
        return torch.ones(1, device=quant_scale.device, dtype=torch.float32)
    if quant_scale.numel() == 1:
        return quant_scale.reshape(1)
    if name not in _cutedsl_logged_scalarize:
        log_info_on_rank0(
            logger,
            f"CuteDSL: reducing per-expert {name} to scalar via "
            "min(quant_scale) = 1/max(raw_scale), matching TRTLLM convention.",
        )
        _cutedsl_logged_scalarize.add(name)
    return quant_scale.min().reshape(1)


def resolve_cutedsl_standard_scales(
    layer: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve standard-path CuteDSL scales (baseline: scalar fc2/w13 input scales).

    Returns (w1_alpha, fc2_input_scale, w2_alpha, used_input_scale).
    used_input_scale is the scalarized w13 input scale for FP4 quantize and GEMM1.
    """

    def _to_fp32_tensor(x: torch.Tensor | float, ref: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, device=ref.device)
        return x.to(device=ref.device, dtype=torch.float32)

    def _align_scale_to_alpha(
        scale: torch.Tensor, alpha: torch.Tensor, scale_name: str
    ) -> torch.Tensor:
        scale = scale.to(device=alpha.device, dtype=torch.float32)
        alpha = alpha.to(torch.float32)
        if scale.ndim == 0:
            return scale
        # Gated weight scales may be (num_experts, 2) with gate/up columns.
        # CUTLASS and CuTe DSL weight prep fold w1 and w3 onto the larger of
        # the two (_share_w13_scale) and leave the columns as loaded.
        if scale.ndim == 2 and scale.shape[1] <= 2:
            scale = scale.amax(dim=1)
        if scale.numel() == alpha.numel():
            return scale
        if scale.numel() == 1:
            return scale.reshape(())

        # Some EP setups may carry global-per-expert scale vectors while alphas are
        # local-per-expert vectors. Slice to this rank's local expert range.
        num_local_experts = getattr(layer, "num_local_experts", None)
        num_experts = getattr(layer, "num_experts", None)
        moe_ep_rank = getattr(layer, "moe_ep_rank", 0)
        if (
            num_local_experts is not None
            and num_experts is not None
            and scale.numel() == num_experts
            and alpha.numel() == num_local_experts
        ):
            start = moe_ep_rank * num_local_experts
            end = start + num_local_experts
            return scale[start:end]

        raise ValueError(
            f"Unable to align {scale_name} shape={tuple(scale.shape)} "
            f"to alpha shape={tuple(alpha.shape)} for CuteDSL standard scale resolution."
        )

    def _resolve_w1_alpha_from_scalar_input_scale(
        used_input_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Resolve GEMM1 alpha consistent with scalarized activation quant scale.

        CuteDSL pre-quantizes x with a single scalar (used_input_scale), but
        g1_alphas was derived with per-expert activation scales:
            g1_alphas[e] = (1/w13_isq[e]) * w13_ws2[e]
        Correct alpha for scalar quantization:
            w1_alpha[e] = w13_ws2[e] / used_input_scale
                        = g1_alphas[e] * w13_isq[e] / used_input_scale
        When w13_isq is already scalar, this is a no-op (ratio = 1).
        """
        eps = 1e-12
        scalar = torch.clamp(used_input_scale.to(torch.float32).reshape(()), min=eps)

        if hasattr(layer, "w13_weight_scale_2"):
            w13_weight_scale_2 = _align_scale_to_alpha(
                layer.w13_weight_scale_2, layer.g1_alphas, "w13_weight_scale_2"
            )
            return w13_weight_scale_2.to(torch.float32) / scalar

        w13_isq = _align_scale_to_alpha(
            layer.w13_input_scale_quant, layer.g1_alphas, "w13_input_scale_quant"
        )
        w13_isq = torch.clamp(_to_fp32_tensor(w13_isq, layer.g1_alphas), min=eps)
        return (layer.g1_alphas.to(torch.float32) * w13_isq / scalar).to(torch.float32)

    def _resolve_w2_alpha_from_scalar_fc2_input_scale(
        fc2_input_scale: torch.Tensor,
    ) -> torch.Tensor:
        """Resolve GEMM2 alpha consistent with scalarized FC2 input scale.

        CuteDSL standard path uses a scalar global scale for GEMM1 FP4 output
        quantization (`fc2_input_scale`). GEMM2 alpha must use the same scalar
        convention: alpha2 = w2_weight_scale_2 / fc2_input_scale.
        """
        eps = 1e-12
        fc2_input_scale = fc2_input_scale.to(torch.float32)
        fc2_scalar = torch.clamp(fc2_input_scale.reshape(-1)[:1], min=eps).reshape(())

        if hasattr(layer, "w2_weight_scale_2"):
            w2_weight_scale_2 = _align_scale_to_alpha(
                layer.w2_weight_scale_2, layer.g2_alphas, "w2_weight_scale_2"
            )
            w2_weight_scale_2 = w2_weight_scale_2.to(torch.float32)
            return w2_weight_scale_2 / fc2_scalar

        w2_q_for_w2 = _align_scale_to_alpha(
            layer.w2_input_scale_quant, layer.g2_alphas, "w2_input_scale_quant"
        )
        w2_q_for_w2 = torch.clamp(
            _to_fp32_tensor(w2_q_for_w2, layer.g2_alphas), min=eps
        )
        w2_weight_scale_2 = layer.g2_alphas.to(torch.float32) * w2_q_for_w2
        return w2_weight_scale_2 / fc2_scalar

    fc2_input_scale = cutedsl_quant_scale_to_scalar(
        layer.w2_input_scale_quant,
        name="w2_input_scale_quant",
    )
    w2_alpha = _resolve_w2_alpha_from_scalar_fc2_input_scale(fc2_input_scale)
    used_input_scale = cutedsl_quant_scale_to_scalar(
        layer.w13_input_scale_quant,
        name="w13_input_scale_quant",
    )
    w1_alpha = _resolve_w1_alpha_from_scalar_input_scale(used_input_scale)
    return w1_alpha, fc2_input_scale, w2_alpha, used_input_scale


def _cutedsl_wrapper_activation_type(
    activation: str, activation_type_cls: Any, clamp_limit: Optional[float] = None
) -> Any:
    # FlashInfer selects SiTU as the gated Swiglu path plus situ_beta.
    if activation in ("silu", "situ"):
        return activation_type_cls.Swiglu
    if activation == "relu2":
        # relu(L * tanh(x / L))^2 when the layer carries a clamp limit.
        if clamp_limit is not None:
            return activation_type_cls.ClampedRelu2
        return activation_type_cls.Relu2
    raise ValueError(
        f"CuteDSL MoE wrapper supports 'silu'/'situ' (gated) or 'relu2' "
        f"(non-gated) activation, got {activation!r}."
    )


def _make_per_token_global_scale(input_tensor: torch.Tensor) -> torch.Tensor:
    from flashinfer.quantization.nvfp4_quantization_utils import (
        current_nvfp4_4over6_config,
        make_nvfp4_global_scale,
    )

    return make_nvfp4_global_scale(
        input_tensor,
        per_token_activation=True,
        nvfp4_4over6_config=current_nvfp4_4over6_config(),
    )


def refresh_cutedsl_standard_scales_for_weight_update(
    layer: torch.nn.Module,
) -> None:
    w1_alpha, fc2_input_scale, w2_alpha, used_input_scale = (
        resolve_cutedsl_standard_scales(layer)
    )
    if (
        layer.quant_config.use_per_token_activation
        and layer._cutedsl_wrapper.quant_mode == "w4a4"
    ):
        used_input_scale = _make_per_token_global_scale(used_input_scale)
        fc2_input_scale = _make_per_token_global_scale(fc2_input_scale)

    new_scales = (w1_alpha, fc2_input_scale, w2_alpha)
    current_scales = layer._cutedsl_scales
    current_input_scale = layer._cutedsl_input_scale

    # Decode CUDA graphs capture these tensor addresses, so reloads must update
    # their values without replacing the tensors.
    if (
        not isinstance(current_scales, tuple)
        or len(current_scales) != len(new_scales)
        or not isinstance(current_input_scale, torch.Tensor)
    ):
        raise RuntimeError(
            "CuTe DSL scale metadata changed during weight reload; "
            "CUDA graph recapture is required."
        )
    scale_pairs = (
        *zip(current_scales, new_scales),
        (current_input_scale, used_input_scale),
    )
    for current, new in scale_pairs:
        if (
            not isinstance(current, torch.Tensor)
            or current.shape != new.shape
            or current.dtype != new.dtype
            or current.device != new.device
        ):
            raise RuntimeError(
                "CuTe DSL scale metadata changed during weight reload; "
                "CUDA graph recapture is required."
            )

    with torch.no_grad():
        for current, new in scale_pairs:
            current.copy_(new)


def ensure_cutedsl_wrapper(
    layer: torch.nn.Module, quant_mode: Optional[str] = None
) -> None:
    """Lazily create CuteDslMoEWrapper and resolve scales on first forward.

    ``quant_mode`` defaults to the NVFP4 modes; ``"mxfp8"`` serves MXFP8
    experts (E4M3 weights with UE8M0 block-32 scales and MXFP8 activations) and
    ``"w4a8"`` MXFP4 experts with MXFP8 activations, whose block scales carry
    the whole dequantization, so no alphas apply.

    The wrapper is created lazily (not in __init__ / create_weights) because
    it depends on final weight shapes and EP configuration.  The wrapper's
    CUDA-graph buffers are allocated inside CuteDslMoEWrapper.__init__, which
    typically runs during the autotune dummy forward under inference_mode().
    We wrap the creation in inference_mode(False) so that those pre-allocated
    buffers are normal tensors -- inference tensors cannot be inplace-updated
    during later CUDA graph capture, which runs outside inference_mode. The
    resolved scale tensors share this scope because reload updates them in place.
    """
    if layer._cutedsl_wrapper is not None:
        return

    try:
        from flashinfer import ActivationType, CuteDslMoEWrapper
    except ImportError as e:
        raise ImportError(
            "flashinfer_cutedsl backend requires FlashInfer with CuteDSL support. "
            "Install with: pip install flashinfer"
        ) from e

    if quant_mode is None:
        quant_mode = (
            "w4a16" if envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get() else "w4a4"
        )

    assert layer.intermediate_size_per_partition > 0, (
        f"CuteDSL MoE: intermediate_size_per_partition must be > 0, "
        f"got {layer.intermediate_size_per_partition}. Check EP/TP configuration."
    )

    # CuteDSL wrapper preallocates CG buffers used by any captured graph
    # that routes through this MoE — decode and prefill alike.
    use_cuda_graph = not cuda_graph_fully_disabled()

    # Size the wrapper's CUDA-graph buffers for the largest number of tokens a
    # single forward can route through this layer.
    dispatcher = getattr(layer, "dispatcher", None)
    if hasattr(dispatcher, "max_num_tokens"):
        # A2A path: bounded by the dispatcher's own workspace limit.
        max_num_tokens = dispatcher.max_num_tokens * getattr(dispatcher, "ep_size", 1)
    else:
        # Standard allgather path: the MoE sees up to num_dp_ranks local forwards
        # gathered together, so scale the per-rank forward bound by num_dp_ranks.
        max_num_tokens = get_parallel().num_dp_ranks * cutedsl_moe_max_num_tokens()
    top_k = layer.top_k if layer.top_k is not None else layer.moe_runner_config.top_k
    swiglu_limit = layer.moe_runner_config.swiglu_limit
    # inference_mode(False) ensures the wrapper's pre-allocated CUDA-graph
    # buffers are normal tensors.  This call typically happens inside
    # _dummy_run which runs under inference_mode(); inference tensors cannot
    # be inplace-updated during later CUDA graph capture (which runs outside
    # inference_mode), so we must opt out here.
    situ_kwargs = {}
    relu2_clamp = (
        layer.moe_runner_config.gemm1_clamp_limit
        if layer.moe_runner_config.activation == "relu2"
        else None
    )
    if relu2_clamp is not None:
        # Kept on the layer: captured CUDA graphs read it by address.
        layer._cutedsl_clamped_relu2_limit = torch.tensor(
            [relu2_clamp], dtype=torch.float32, device=layer.w13_weight.device
        )
        situ_kwargs = dict(clamped_relu2_limit=layer._cutedsl_clamped_relu2_limit)
    if layer.moe_runner_config.activation == "situ":
        # SiTU's beta / linear beta, applied in the GEMM1 epilogue.
        situ_kwargs = dict(
            situ_beta=layer.moe_runner_config.gemm1_alpha,
            situ_linear_beta=layer.moe_runner_config.gemm1_clamp_limit,
        )
    swap_ab = use_cutedsl_moe_swap_ab(layer.w13_weight.device)
    with torch.inference_mode(False):
        layer._cutedsl_wrapper = CuteDslMoEWrapper(
            num_experts=layer.num_experts,
            top_k=top_k,
            hidden_size=layer.hidden_size,
            intermediate_size=layer.intermediate_size_per_partition,
            use_cuda_graph=use_cuda_graph,
            max_num_tokens=max_num_tokens,
            num_local_experts=layer.num_local_experts,
            local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
            output_dtype=layer.moe_runner_config.params_dtype,
            device=str(layer.w13_weight.device),
            use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get()
            and not get_exec().deterministic.enable_deterministic_inference
            and not (quant_mode == "w4a8" and get_memory().enable_hierarchical_cache),
            activation_type=_cutedsl_wrapper_activation_type(
                layer.moe_runner_config.activation, ActivationType, relu2_clamp
            ),
            quant_mode=quant_mode,
            swap_ab=swap_ab,
            enable_pdl=(not swap_ab or _swap_ab_pdl_is_safe()),
            **situ_kwargs,
            **(dict(swiglu_limit=swiglu_limit) if swiglu_limit is not None else {}),
        )
        if relu2_clamp is not None:
            layer._cutedsl_wrapper._sm103_clamped_relu2_limit_val = float(relu2_clamp)
        shape_key = (
            layer.num_experts,
            top_k,
            layer.hidden_size,
            layer.intermediate_size_per_partition,
        )
        dev = layer.w13_weight.device
        dev_idx = (
            dev.index
            if dev.index is not None
            else (torch.cuda.current_device() if dev.type == "cuda" else -1)
        )
        fallback_tables = (
            _w4a8_fallback_tactics_for_device(dev_idx) if dev.type == "cuda" else None
        )
        layer._cutedsl_wrapper._w4a8_tactic_eligible = (
            quant_mode == "w4a8"
            and swap_ab
            and layer.num_local_experts == layer.num_experts
            and dev.type == "cuda"
            and not get_exec().deterministic.enable_deterministic_inference
            and (
                (
                    _is_sm103_device(dev_idx)
                    and shape_key in _SM103_W4A8_LARGE_M_NO_SWAP_AB_TACTICS
                )
                or (fallback_tables is not None and shape_key in fallback_tables)
            )
        )

        if quant_mode in ("mxfp8", "w4a8"):
            ones = torch.ones(
                layer.num_local_experts,
                dtype=torch.float32,
                device=layer.w13_weight.device,
            )
            w1_alpha, fc2_input_scale, w2_alpha, used_input_scale = (
                ones,
                None,
                ones,
                None,
            )
        else:
            w1_alpha, fc2_input_scale, w2_alpha, used_input_scale = (
                resolve_cutedsl_standard_scales(layer)
            )
            if layer.quant_config.use_per_token_activation and quant_mode == "w4a4":
                used_input_scale = _make_per_token_global_scale(used_input_scale)
                fc2_input_scale = _make_per_token_global_scale(fc2_input_scale)
    layer._cutedsl_scales = (w1_alpha, fc2_input_scale, w2_alpha)
    layer._cutedsl_input_scale = used_input_scale


# ---------------------------------------------------------------------------
# Dataclass + fused function for moe_runner dispatch
# ---------------------------------------------------------------------------


@dataclass
class CuteDslFp4MoeQuantInfo(MoeQuantInfo):
    """Quantization payload for FlashInfer CuteDSL FP4 MoE kernels.

    Shared by the two CuteDSL runner entries:

    * "v2" standard path (a2a=none/flashinfer): consumed by the
      @register_fused_func("none", "flashinfer_cutedsl") entry, which
      drives CuteDslMoEWrapper.run. Weights are [Up, Gate]
      interleaved with MMA-layout blockscales. wrapper is set;
      w*_scale are scalarized.

    * "v1" DeepEP low-latency path (a2a=deepep): consumed by the
      @register_fused_func("deepep", "flashinfer_cutedsl") entry,
      which drives flashinfer_cutedsl_moe_masked. Weights are
      [Gate, Up] non-interleaved with swizzled blockscales.
      wrapper is None; w*_scale are per-expert.
    """

    # FP4 packed weights (uint8)
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor

    # Block-scale factors (MMA layout for v2, swizzled for v1)
    w13_weight_sf: torch.Tensor
    w2_weight_sf: torch.Tensor

    # Per-expert GEMM dequant alphas (scalarized for v2, per-expert for v1)
    w1_alpha: torch.Tensor
    w2_alpha: torch.Tensor

    # Activation quant scales (1 / raw_input_scale).
    #   - a1_scale: quantizes hidden_states before GEMM1
    #   - a2_scale: quantizes GEMM1 output before GEMM2 (a.k.a. fc2 input)
    a1_scale: torch.Tensor
    a2_scale: torch.Tensor

    # v2 only: lazily-created CuteDslMoEWrapper (None on the v1 path).
    wrapper: Optional[Any] = None

    # v1 only: True when DeepEP pre-quantizes activations to NVFP4.
    use_nvfp4_dispatch: bool = False

    # v2 only: quantize hidden states with per-token dynamic activation scales.
    use_per_token_activation: bool = False

    # v2 only: FlashInfer CuTe DSL activation/weight quantization mode.
    quant_mode: str = "w4a4"

    # v1 only: SBO down-GEMM overlap args.
    down_gemm_overlap_args: Optional[DownGemmOverlapArgs] = None

    # v1 per-token NVFP4 dispatch only: GEMM1 fuses SwiGLU, so W13 rows are
    # interleaved in 64-row up/gate blocks with the up projection first.
    # w1_alpha_up dequantizes the up rows and swiglu_params holds
    # (alpha, beta, limit) of gate * sigmoid(alpha * gate) * (up + beta).
    w1_alpha_up: Optional[torch.Tensor] = None
    swiglu_params: Optional[tuple[float, float, float]] = None


@register_fused_func("none", "flashinfer_cutedsl")
def fused_experts_none_to_flashinfer_cutedsl_fp4(
    dispatch_output: StandardDispatchOutput,
    quant_info: CuteDslFp4MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    assert runner_config.activation in (
        "silu",
        "situ",
        "relu2",
    ), (
        f"CuteDSL MoE supports 'silu'/'situ' (gated) or 'relu2' (non-gated), got {runner_config.activation!r}."
    )
    assert quant_info.wrapper is not None, "CuteDSL v2 path requires CuteDslMoEWrapper."

    hidden_states = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output
    assert TopKOutputChecker.format_is_standard(topk_output)

    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)

    if quant_info.use_per_token_activation:
        from flashinfer import SfLayout, nvfp4_quantize

        x_fp4, x_sf, per_token_scale = nvfp4_quantize(
            hidden_states,
            quant_info.a1_scale,
            sfLayout=SfLayout.layout_linear,
            per_token_activation=True,
            backend="cute-dsl",
        )
    elif quant_info.quant_mode == "w4a16":
        x_fp4 = hidden_states
        x_sf = None
        per_token_scale = None
    elif quant_info.quant_mode in ("mxfp8", "w4a8"):
        from flashinfer import mxfp8_quantize

        seq_len, hidden_size = hidden_states.shape
        x_fp4, x_sf = mxfp8_quantize(hidden_states, is_sf_swizzled_layout=False)
        x_sf = x_sf.view(torch.uint8).reshape(
            seq_len, hidden_size // _MXFP8_SF_VEC_SIZE
        )
        per_token_scale = None
    else:
        x_fp4, x_sf = fp4_quantize(
            hidden_states,
            quant_info.a1_scale,
            sf_vec_size=_FP4_SF_VEC_SIZE,
            is_sf_swizzled_layout=False,
        )
        per_token_scale = None

    if quant_info.quant_mode == "w4a4":
        seq_len, hidden_size = hidden_states.shape
        x_fp4 = x_fp4.reshape(seq_len, hidden_size // 2)
        x_sf = x_sf.view(torch.float8_e4m3fn).reshape(
            seq_len, hidden_size // _FP4_SF_VEC_SIZE
        )

    fc2_input_scale = None if quant_info.quant_mode == "w4a16" else quant_info.a2_scale
    run_wrapper = quant_info.wrapper
    tactic = None
    if getattr(run_wrapper, "_w4a8_tactic_eligible", False):
        probe_inputs = [
            x_fp4,
            x_sf,
            topk_ids,
            topk_weights,
            quant_info.w13_weight,
            quant_info.w13_weight_sf,
            quant_info.w1_alpha,
            fc2_input_scale,
            quant_info.w2_weight,
            quant_info.w2_weight_sf,
            quant_info.w2_alpha,
            hidden_states,
        ]
        noswap = _resolve_sm103_w4a8_large_m_noswap(
            run_wrapper,
            probe_inputs,
            hidden_states.shape[0],
            per_token_scale,
        )
        if noswap is not None:
            run_wrapper, tactic = noswap
        else:
            tactic = _resolve_w4a8_fallback_tactic(
                run_wrapper,
                probe_inputs,
                hidden_states.shape[0],
            )

    if tactic is not None:
        output = run_wrapper.run(
            x=x_fp4,
            x_sf=x_sf,
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights,
            w1_weight=quant_info.w13_weight,
            w1_weight_sf=quant_info.w13_weight_sf,
            w1_alpha=quant_info.w1_alpha,
            fc2_input_scale=fc2_input_scale,
            w2_weight=quant_info.w2_weight,
            w2_weight_sf=quant_info.w2_weight_sf,
            w2_alpha=quant_info.w2_alpha,
            per_token_scale=per_token_scale,
            tactic=tactic,
        )
    else:
        output = run_wrapper.run(
            x=x_fp4,
            x_sf=x_sf,
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights,
            w1_weight=quant_info.w13_weight,
            w1_weight_sf=quant_info.w13_weight_sf,
            w1_alpha=quant_info.w1_alpha,
            fc2_input_scale=fc2_input_scale,
            w2_weight=quant_info.w2_weight,
            w2_weight_sf=quant_info.w2_weight_sf,
            w2_alpha=quant_info.w2_alpha,
            per_token_scale=per_token_scale,
        )

    return StandardCombineInput(hidden_states=output)


@register_fused_func("flashinfer_nvlink_one_sided", "flashinfer_cutedsl")
def fused_experts_flashinfer_to_flashinfer_cutedsl_fp4(
    dispatch_output: FlashinferDispatchOutput | StandardDispatchOutput,
    quant_info: CuteDslFp4MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> FlashinferCombineInput | StandardCombineInput:
    """CuteDSL fused func for flashinfer alltoall dispatcher.

    Two cases depending on whether the dispatcher did FP4 quantization:
    - bf16 input (SGLANG_MOE_NVFP4_DISPATCH=0): quantize with cutedsl's scale
    - FP4 input (SGLANG_MOE_NVFP4_DISPATCH=1): pass through (same fp4_quantize params)
    """
    # Eager prefill uses all-gather, including idle ranks in a prefill batch.
    # Preserve the standard combine format so the dispatcher reduce-scatters it.
    if isinstance(dispatch_output, StandardDispatchOutput):
        return fused_experts_none_to_flashinfer_cutedsl_fp4(
            dispatch_output, quant_info, runner_config
        )

    assert runner_config.activation in (
        "silu",
        "situ",
        "relu2",
    ), (
        f"CuteDSL MoE supports 'silu'/'situ' (gated) or 'relu2' (non-gated), got {runner_config.activation!r}."
    )
    assert quant_info.wrapper is not None, "CuteDSL v2 path requires CuteDslMoEWrapper."

    hidden_states = dispatch_output.hidden_states
    x_sf = dispatch_output.hidden_states_scale
    topk_output = dispatch_output.topk_output
    assert TopKOutputChecker.format_is_standard(topk_output)

    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)

    if x_sf is not None:
        if quant_info.use_per_token_activation:
            raise ValueError(
                "flashinfer_cutedsl per-token activation requires BF16 dispatch "
                "so the runner can forward per_token_scale to FlashInfer."
            )
        # NVFP4 dispatch, inputs are already quantized.
        x_fp4 = hidden_states
        per_token_scale = None
    elif quant_info.quant_mode == "w4a16":
        x_fp4 = hidden_states
        per_token_scale = None
    else:
        if quant_info.use_per_token_activation:
            from flashinfer import SfLayout, nvfp4_quantize

            x_fp4, x_sf, per_token_scale = nvfp4_quantize(
                hidden_states,
                quant_info.a1_scale,
                sfLayout=SfLayout.layout_linear,
                per_token_activation=True,
                backend="cute-dsl",
            )
        else:
            x_fp4, x_sf = fp4_quantize(
                hidden_states,
                quant_info.a1_scale,
                sf_vec_size=_FP4_SF_VEC_SIZE,
                is_sf_swizzled_layout=False,
            )
            per_token_scale = None

        seq_len, hidden_size = hidden_states.shape
        x_fp4 = x_fp4.reshape(seq_len, hidden_size // 2)
        x_sf = x_sf.view(torch.float8_e4m3fn).reshape(
            seq_len, hidden_size // _FP4_SF_VEC_SIZE
        )

    output = quant_info.wrapper.run(
        x=x_fp4,
        x_sf=x_sf,
        token_selected_experts=topk_ids,
        token_final_scales=topk_weights,
        w1_weight=quant_info.w13_weight,
        w1_weight_sf=quant_info.w13_weight_sf,
        w1_alpha=quant_info.w1_alpha,
        fc2_input_scale=(
            None if quant_info.quant_mode == "w4a16" else quant_info.a2_scale
        ),
        w2_weight=quant_info.w2_weight,
        w2_weight_sf=quant_info.w2_weight_sf,
        w2_alpha=quant_info.w2_alpha,
        per_token_scale=per_token_scale,
    )

    # Note: output contains routed expert results; shared_expert is handled separately

    # Write into pre-allocated workspace buffer if available
    if dispatch_output.moe_output is not None:
        dispatch_output.moe_output.copy_(output)
        output = dispatch_output.moe_output

    return FlashinferCombineInput(hidden_states=output)


@register_fused_func("deepep", "flashinfer_cutedsl")
def fused_experts_deepep_to_flashinfer_cutedsl_fp4(
    dispatch_output: DeepEPLLDispatchOutput,
    quant_info: CuteDslFp4MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> DeepEPLLCombineInput:
    from sglang.srt.layers.moe.flashinfer_cutedsl_moe import (
        flashinfer_cutedsl_moe_masked,
    )
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPLLCombineInput

    assert runner_config.activation in (
        "silu",
        "relu2",
    ), (
        f"CuteDSL masked MoE supports 'silu' or 'relu2', got {runner_config.activation!r}."
    )
    assert not runner_config.apply_router_weight_on_input, (
        "apply_router_weight_on_input is not supported for Flashinfer"
    )
    assert runner_config.swiglu_limit is None, (
        f"CuteDSL masked MoE does not support swiglu_limit, got {runner_config.swiglu_limit}."
    )
    if dispatch_output.per_token_scale is None:
        assert (
            runner_config.gemm1_clamp_limit is None
            and runner_config.gemm1_alpha is None
            and runner_config.gemm1_beta is None
        ), (
            "CuteDSL masked MoE only supports gemm1_clamp_limit/gemm1_alpha/gemm1_beta "
            "with per-token NVFP4 dispatch, got "
            f"gemm1_clamp_limit={runner_config.gemm1_clamp_limit}, "
            f"gemm1_alpha={runner_config.gemm1_alpha}, "
            f"gemm1_beta={runner_config.gemm1_beta}."
        )

    hidden_states = dispatch_output.hidden_states
    hidden_states_scale = dispatch_output.hidden_states_scale
    masked_m = dispatch_output.masked_m

    # flashinfer_cutedsl_moe_masked reinterprets scales as float8_e4m3fn.
    # Same-dtype .view is a no-op; only wider dtypes (e.g. int32-packed
    # UE8M0) need stride(-1)==1.
    if (
        quant_info.use_nvfp4_dispatch
        and hidden_states_scale is not None
        and hidden_states_scale.element_size() != 1
        and hidden_states_scale.stride(-1) != 1
    ):
        raise AssertionError(
            f"NVFP4 dispatch scale has stride(-1)={hidden_states_scale.stride(-1)}, "
            f"dtype={hidden_states_scale.dtype}; .view(float8_e4m3fn) requires stride(-1)==1. "
            "Try SGLANG_MOE_NVFP4_DISPATCH=0 or check DeepEP version."
        )

    overlap = quant_info.down_gemm_overlap_args
    output = flashinfer_cutedsl_moe_masked(
        hidden_states=(hidden_states, hidden_states_scale),
        input_global_scale=(
            None if quant_info.use_nvfp4_dispatch else quant_info.a1_scale
        ),
        w1=quant_info.w13_weight,
        w1_blockscale=quant_info.w13_weight_sf,
        w1_alpha=quant_info.w1_alpha,
        w2=quant_info.w2_weight,
        a2_global_scale=quant_info.a2_scale,
        w2_blockscale=quant_info.w2_weight_sf,
        w2_alpha=quant_info.w2_alpha,
        masked_m=masked_m,
        activation=runner_config.activation,
        per_token_scale=dispatch_output.per_token_scale,
        w1_alpha_up=quant_info.w1_alpha_up,
        swiglu_params=quant_info.swiglu_params,
        **(
            dict(
                down_sm_count=overlap.num_sms,
                down_signals=overlap.signal,
                down_start_event=overlap.start_event,
            )
            if overlap is not None
            else {}
        ),
    )

    return DeepEPLLCombineInput(
        hidden_states=output,
        topk_ids=dispatch_output.topk_ids,
        topk_weights=dispatch_output.topk_weights,
    )
