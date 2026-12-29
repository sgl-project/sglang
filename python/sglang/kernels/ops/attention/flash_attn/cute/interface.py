# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
# [2025-07-04] Version in Cute-DSL, for Hopper and Blackwell. You'll need install nvidia-cutlass-dsl==4.2.0.

import contextvars
import os
import math
import operator
import warnings
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING, Callable, Literal, NamedTuple, Optional, Tuple

import torch

if TYPE_CHECKING:
    from sglang.kernels.ops.attention.fa4_compact_wide import CompactWide



import cutlass
import cutlass.cute as cute
from cutlass import Int32, Float32
from quack.compile_utils import make_fake_tensor as fake_tensor
# Compiled kernels go to SGLang's persistent JIT cache
# (SGLANG_CUTE_AOT_CACHE_DIR), not to upstream's cache_utils.
from sglang.kernels.jit.cute_aot_cache import get_jit_cache as _sglang_get_jit_cache
from sglang.kernels.jit.utils import is_arch_support_pdl


def get_jit_cache(name: str):
    return _sglang_get_jit_cache(
        name, source_paths=(os.path.dirname(os.path.abspath(__file__)),), enable_tvm_ffi=True
    )


_get_jit_cache = get_jit_cache
from sglang.kernels.ops.attention.flash_attn.cute.testing import is_fake_mode
from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import is_batch_invariant
from sglang.kernels.ops.attention.flash_attn.cute.config import (
    BwdConfig,
    BwdHeuristicInputs,
    FwdConfig,
    FwdHeuristicInputs,
    MlaFwdConfig,
    MlaFwdHeuristicInputs,
    PvNormalizer,
    bwd_q_subtile_factor,
    bwd_selection_reads_num_sms,
    config_kv_subtile_factor,
    select_bwd_config,
    select_fwd_config,
    select_mla_fwd_config,
    sparse_mla_qhead_tile,
    SWAPAB,
    needs_split_metadata,
    validate_bwd_config,
    validate_fwd_config,
    validate_mla_fwd_config,
)


if os.environ.get("CUTE_DSL_PTXAS_PATH", None) is not None:
    from sglang.kernels.ops.attention.flash_attn.cute import cute_dsl_ptxas  # noqa: F401

    # Patch to dump ptx and then use system ptxas to compile to cubin
    cute_dsl_ptxas.patch()


from sglang.kernels.ops.attention.flash_attn.cute import utils
from sglang.kernels.ops.attention.flash_attn.cute import fa_logging
from sglang.kernels.ops.attention.flash_attn.cute.cute_dsl_utils import (
    get_aux_tensor_metadata,
    get_broadcast_dims,
    get_num_sms_for_selection,
    maybe_contiguous,
    to_cute_aux_tensor,
    to_cute_tensor,
    validate_output_layout,
)
from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd import FlashAttentionForwardSm80
from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_sm90 import FlashAttentionForwardSm90
from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_sm100 import FlashAttentionForwardSm100, DescaleTensors
from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_sm120 import FlashAttentionForwardSm120
from sglang.kernels.ops.attention.flash_attn.cute.flash_bwd_preprocess import FlashAttentionBackwardPreprocess, PackGQA
from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_combine import FlashAttentionForwardCombine
from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_mla_sm100 import FlashAttentionMLAForwardSm100
from sglang.kernels.ops.attention.flash_attn.cute.prepare_scheduler import FlashPrepareScheduler, SchedulerMetadataTensorsTorch
from sglang.kernels.ops.attention.flash_attn.cute.tile_scheduler import DynamicPersistentVarlenScheduler
from sglang.kernels.ops.attention.flash_attn.cute.cu_blocks_kernel import CuSeqlensToBlocksKernel, CuBlocksToBatchKernel
from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_mla_1cta_sm100 import FlashAttentionMLAForward1CtaSm100
from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_mla_1cta_kb64_sm100 import FlashAttentionMLAForward1CtaKb64Sm100


# SGLang is forward-only, so the backward kernels are not vendored.
# Their names resolve on first use; flash_bwd_preprocess stays for the PackGQA enum.
class _LazyBackward:
    def __init__(self, module, name):
        self._module, self._name = module, name

    def _resolve(self):
        import importlib

        return getattr(importlib.import_module(f"{__package__}.{self._module}"), self._name)

    def __call__(self, *args, **kwargs):
        return self._resolve()(*args, **kwargs)

    def __getattr__(self, attr):
        return getattr(self._resolve(), attr)


FlashAttentionBackwardSm80 = _LazyBackward("flash_bwd", "FlashAttentionBackwardSm80")
FlashAttentionBackwardSm90 = _LazyBackward("flash_bwd_sm90", "FlashAttentionBackwardSm90")
FlashAttentionBackwardSm100 = _LazyBackward("flash_bwd_sm100", "FlashAttentionBackwardSm100")
FlashAttentionBackwardSm120 = _LazyBackward("flash_bwd_sm120", "FlashAttentionBackwardSm120")
FlashAttentionBackwardPostprocess = _LazyBackward("flash_bwd_postprocess", "FlashAttentionBackwardPostprocess")
LearnableSinkBwdTensors = _LazyBackward("flash_bwd_postprocess", "LearnableSinkBwdTensors")
DSinkReduceKernel = _LazyBackward("flash_bwd_postprocess", "DSinkReduceKernel")
FlashAttentionSparseMLABackwardSm100 = _LazyBackward("flash_bwd_mla_sm100", "FlashAttentionSparseMLABackwardSm100")
dQdQvGemmKernel = _LazyBackward("flash_bwd_mla_dq_dqv_sm100", "dQdQvGemmKernel")
dQdQvGemmKernelH64 = _LazyBackward("flash_bwd_mla_dq_dqv_sm100_h64", "dQdQvGemmKernelH64")
dKGemmKernel = _LazyBackward("flash_bwd_mla_dk_sm100", "dKGemmKernel")


from sglang.kernels.ops.attention.flash_attn.cute.utils import AuxData
from sglang.kernels.ops.attention.flash_attn.cute.block_sparsity import (
    BlockSparseTensorsTorch,
    get_sparse_q_block_size,
    to_cute_block_sparse_tensors,
    normalize_block_sparse_config,
    normalize_block_sparse_config_bwd,
)

BIN_BATCH_SEARCH_THRESH = 256  # above this batch size SingleTileVarlenScheduler gets a batch-lookup aid
# Where the cu hint applies, use an O(1) flat-block -> batch lookup instead of the binary search.
USE_BLOCKS_TO_BATCH: bool = True

def _parse_arch_str(arch_str):
    """Parse arch string (e.g. 'sm_80', 'sm_90a', '80', '100') to int (e.g. 80, 90, 100)."""
    import re
    match = re.match(r"^(?:sm_?|SM_?)?(\d+)(\d)([af]?)$", arch_str)
    if not match:
        raise ValueError(f"Invalid arch format: {arch_str}")
    major, minor, _ = match.groups()
    return int(major) * 10 + int(minor)


@lru_cache(maxsize=None)
def _get_device_arch():
    """Cached device arch check.

    Override with FLASH_ATTENTION_ARCH (e.g. 'sm_80' or '80') to select which
    kernel path to use (SM80/SM90/SM100/SM120) independently of the compilation
    target (CUTE_DSL_ARCH).

    For CPU-only compilation (no GPU), set:
      FLASH_ATTENTION_ARCH=sm_80  (kernel selection)
      CUTE_DSL_ARCH=sm_80         (compilation target)
      FLASH_ATTENTION_NUM_SMS=132 (target-SKU selector metadata)
    """
    arch_override = os.environ.get("FLASH_ATTENTION_ARCH", None)
    if arch_override is not None:
        return _parse_arch_str(arch_override)
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + int(minor)


@lru_cache(maxsize=None)
def _validate_head_dims(head_dim: int, head_dim_v: int, compute_capability: int, alignment: int) -> None:
    """Validate head dimension constraints based on compute capability."""
    is_deepseek_shape = head_dim == 192 and head_dim_v == 128
    is_deepseek_mla_absorbed_shape = (head_dim == 64 or head_dim == head_dim_v) and head_dim_v == 512
    is_hdim256_shape = head_dim == 256 and head_dim_v == 256
    is_standard_range = 8 <= head_dim <= 128 and 8 <= head_dim_v <= 128

    # SM90 also serves head_dim == head_dim_v == 512.
    is_sm90_range = (8 <= head_dim <= 256 and 8 <= head_dim_v <= 256) or (
        head_dim == head_dim_v == 512
    )
    if compute_capability == 9:
        assert is_sm90_range and head_dim % alignment == 0 and head_dim_v % alignment == 0, (
            f"(head_dim, head_dim_v)=({head_dim}, {head_dim_v}) is not supported on SM90. "
            f"head_dim and head_dim_v must be between 8 and 256 and divisible by {alignment}, "
            "or both equal to 512."
        )
    elif compute_capability in [10, 11]:
        assert (is_standard_range or is_deepseek_shape or is_deepseek_mla_absorbed_shape or is_hdim256_shape) and head_dim % alignment == 0 and head_dim_v % alignment == 0, (
            f"(head_dim, head_dim_v)=({head_dim}, {head_dim_v}) is not supported on SM100/SM110. "
            f"head_dim and head_dim_v must be between 8 and 128 and divisible by {alignment}, or (192, 128) for DeepSeek, or (256, 256) for hd256."
        )


def _validate_tensor(t, name, expected_shape, expected_dtype, expected_device):
    assert t.shape == expected_shape, f"{name} shape {t.shape} != expected {expected_shape}"
    assert t.dtype == expected_dtype, f"{name} dtype {t.dtype} != expected {expected_dtype}"
    assert t.device == expected_device, f"{name} device {t.device} != expected {expected_device}"
    assert t.is_cuda, f"{name} must be on CUDA"

torch2cute_dtype_map = {
    torch.float16: cutlass.Float16,
    torch.bfloat16: cutlass.BFloat16,
    torch.float32: cutlass.Float32,
    torch.float8_e4m3fn: cutlass.Float8E4M3FN,
    torch.float8_e5m2: cutlass.Float8E5M2,
}

_LEARNABLE_SINK_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _compile_options(ptxas_options: str = "") -> str:
    """cute.compile options; ptxas_options is a kernel class's `ptxas_options` attribute."""
    return "--enable-tvm-ffi" + (f" --ptxas-options '{ptxas_options}'" if ptxas_options else "")


def _get_fwd_inputs(
    *, dtype: torch.dtype, num_splits: int, tile_mn: tuple[int, int] | None = None,
    read_sm100_backend: bool = True, **fields,
) -> FwdHeuristicInputs:
    """Build FwdHeuristicInputs; shared by _get_fwd_config and get_scheduler_metadata.

    Derived here: the dtype string, the tile_mn / num_splits requests (num_splits < 1 means
    automatic), and the 2CTA / S ping-pong / SM100 backend environment knobs. MLA has no SwapAB
    kernel, so it passes read_sm100_backend=False and never parses FLASH_ATTENTION_SM100_BACKEND.
    Callers pass every other FwdHeuristicInputs field in **fields as host values: device_arch,
    num_sms, head dims and counts, batch and token totals, host sequence bounds, and feature bits.
    """
    return FwdHeuristicInputs(
        **fields,
        dtype=str(dtype),
        requested_tile_m=None if tile_mn is None else tile_mn[0],
        requested_tile_n=None if tile_mn is None else tile_mn[1],
        requested_num_splits=None if num_splits < 1 else num_splits,
        # Batch-invariant mode keeps one kernel for every query count: hd256 decode otherwise
        # moves from 2CTA to 1CTA past one wave of SMs, with different exp2 emulation.
        disable_2cta=is_batch_invariant() or utils._get_disable_2cta_default(is_fwd=True),
        disable_s_ping_pong=utils._get_disable_s_ping_pong_default(),
        # The SwapAB decode kernel rounds differently from the standard kernel.
        requested_use_swapab=False if is_batch_invariant() else (
            utils._get_sm100_backend_override() if read_sm100_backend else None
        ),
    )


def _get_fwd_config(
    *, config: FwdConfig | MlaFwdConfig | None, pack_gqa: bool | None, arch: int,
    dtype: torch.dtype, num_splits: int, seqlen_q: int | None,
    cu_seqlens_q: torch.Tensor | None, cu_seqlens_k: torch.Tensor | None,
    seqused_q: torch.Tensor | None, seqused_k: torch.Tensor | None,
    scheduler_metadata: SchedulerMetadataTensorsTorch | None,
    block_sparse_tensors: BlockSparseTensorsTorch | None,
    mla: dict[str, bool] | None = None,
    **fields: int | bool | tuple[int, int] | None,
) -> tuple[FwdConfig | MlaFwdConfig, FwdHeuristicInputs | MlaFwdHeuristicInputs]:
    """Select a FwdConfig or MlaFwdConfig, or validate an explicit one; return it with its inputs.

    Derived here from the metadata: the varlen, scheduler-metadata, and block-sparsity bits. The
    caller passes host facts in **fields: num_sms, head dims and counts, batch_size, total_q/total_k,
    host max_seqlen_q/k bounds (never device tensors), causal/local and windows, feature bits, and
    the tile/MMA requests; _get_fwd_inputs adds the env knobs. mla holds the qv-only facts and
    selects the MLA policy.
    """
    sparse_head_dim = 0 if block_sparse_tensors is not None and block_sparse_tensors.cu_total_m_blocks is not None else 1
    inputs = _get_fwd_inputs(
        **fields, device_arch=arch, dtype=dtype, num_splits=num_splits, pack_gqa=pack_gqa,
        read_sm100_backend=mla is None,
        has_cu_seqlens_q=cu_seqlens_q is not None,
        has_cu_seqlens_k=cu_seqlens_k is not None,
        has_seqused_q=seqused_q is not None,
        has_seqused_k=seqused_k is not None,
        has_caller_scheduler_metadata=scheduler_metadata is not None,
        has_tile_count_semaphore=(
            scheduler_metadata is not None and scheduler_metadata.tile_count_semaphore is not None
        ),
        use_block_sparsity=block_sparse_tensors is not None,
        sparse_mask_per_head=(
            block_sparse_tensors is not None
            and any(t is not None and t.shape[sparse_head_dim] != 1 for t in block_sparse_tensors[:4])
        ),
        sparse_q_block_size=get_sparse_q_block_size(block_sparse_tensors, seqlen_q),
        sparse_kv_block_size=(
            block_sparse_tensors.block_size[1]
            if block_sparse_tensors is not None and block_sparse_tensors.block_size else None
        ),
    )
    if mla is not None:
        # Read per call so tests can set it; any value other than "1" means never.
        override = os.environ.get("FLASH_ATTENTION_MLA_1CTA")
        fwd_inputs = inputs
        inputs = MlaFwdHeuristicInputs(
            fwd_inputs, **mla, mla_1cta_override=None if override is None else override == "1"
        )
        # Batch-invariant mode keeps MLA on the 2CTA kernel (1CTA rounds differently); fp8,
        # descales and an explicit split exist only on 1CTA and are left alone.
        if override is None and is_batch_invariant() and not inputs.needs_1cta:
            inputs = MlaFwdHeuristicInputs(fwd_inputs, **mla, mla_1cta_override=False)
        select, validate, config_type = select_mla_fwd_config, validate_mla_fwd_config, MlaFwdConfig
    else:
        select, validate, config_type = select_fwd_config, validate_fwd_config, FwdConfig
    if config is None:
        return select(inputs), inputs
    if not isinstance(config, config_type):
        raise ValueError(
            f"config must be a {config_type.__name__} {'with' if mla else 'without'} qv, "
            f"got {type(config).__name__}"
        )
    if scheduler_metadata is not None:
        # Caller metadata assumes the default tile, stage, split, and scheduler choices.
        raise ValueError("An explicit config cannot reuse caller-built scheduler_metadata")
    validate(config, inputs)
    return config, inputs


@lru_cache(maxsize=1024)
def fwd_codegen_config(config: FwdConfig | MlaFwdConfig) -> FwdConfig | MlaFwdConfig:
    """The config a forward main kernel specializes on: SplitKV on or off, not the split count.

    The MLA kernels take neither tile_m nor q_stage; they size only the 1CTA split choice.
    """
    num_splits = min(config.num_splits, 2)
    if isinstance(config, MlaFwdConfig):
        return replace(config, num_splits=num_splits, tile_m=0, q_stage=0)
    return replace(config, num_splits=num_splits, use_dynamic_varlen=False)


def _resolve_causal_local_window(causal, window_size_left, window_size_right, mask_mod=None):
    """Resolve causal/local/window settings into canonical form.

    Returns (causal, local, window_size_left, window_size_right).
    """
    if mask_mod is not None:
        return False, False, window_size_left, window_size_right
    if window_size_left is not None and window_size_left < 0:
        window_size_left = None
    if window_size_right is not None and window_size_right < 0:
        window_size_right = None
    if causal:
        window_size_right = 0
    if window_size_left is not None or window_size_right is not None:
        if window_size_left is None and window_size_right == 0:
            causal, local = True, False
            window_size_right = None
        else:
            causal, local = False, True
    else:
        local = False
    return causal, local, window_size_left, window_size_right


def _clamp_local_window(local, window_size_left, window_size_right, max_seqlen_q, max_seqlen_k):
    """Clamp each local window side to the longest sequence it can see.

    A left side of at least seqlen_k - 1, or a right side of at least seqlen_q - 1, masks nothing,
    so clamping keeps the result. The kernels add the sides to positions in 32 bits
    (block_info.py, mask.py), so an unclamped huge side such as 2**31 - 1 would wrap.
    """
    if local:
        if window_size_left is not None:
            window_size_left = min(window_size_left, max_seqlen_k)
        if window_size_right is not None:
            window_size_right = min(window_size_right, max_seqlen_q)
    return window_size_left, window_size_right


# Set by the autotuner's fake-tensor probe to collect the kernels a call would compile.
_compile_misses: contextvars.ContextVar[set | None] = contextvars.ContextVar(
    "_compile_misses", default=None
)


def _needs_compile(cache, key) -> bool:
    """Whether key misses cache in memory and on disk; under a probe, record the miss instead."""
    if key in cache:
        return False
    misses = _compile_misses.get()
    if misses is None:
        return True
    # Fake-tensor calls never launch, so skipping the compile only records the kernel.
    misses.add((id(cache), key))
    return False


def _compute_tile_cumsum(
    *,
    num_m_blocks: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    num_splits_dynamic: Optional[torch.Tensor] = None,
    virtual_batch_idx: Optional[torch.Tensor] = None,
    tile_size: int = 1,
    q_stage: int = 1,
    cluster_shape_m: int = 1,
    qhead_per_kvhead: int = 1,
    pack_gqa: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(cu_total_m_blocks, cu_total_splits_m_blocks), int32, (num_batch + 1,).

    cu_total_splits_m_blocks is None when num_splits_dynamic is None.
    """
    assert num_m_blocks is not None or cu_seqlens is not None or seqused is not None, (
        "_compute_tile_cumsum requires num_m_blocks, cu_seqlens, or seqused"
    )
    if num_m_blocks is not None:
        # num_m_blocks is already in tile_size units; feed it through the seqused slot.
        seqused = num_m_blocks
        tile = q_stage * cluster_shape_m
        seqlen_q_multiplier = 1
    else:
        tile = tile_size * q_stage * cluster_shape_m
        seqlen_q_multiplier = qhead_per_kvhead if pack_gqa and qhead_per_kvhead > 1 else 1
    batch_size = seqused.shape[0] if seqused is not None else cu_seqlens.shape[0] - 1
    device = seqused.device if seqused is not None else cu_seqlens.device
    cu_total_m_blocks = torch.empty(batch_size + 1, dtype=torch.int32, device=device)
    cu_total_splits_m_blocks = (
        torch.empty(batch_size + 1, dtype=torch.int32, device=device)
        if num_splits_dynamic is not None
        else None
    )
    compile_key = (
        tile,
        seqlen_q_multiplier,
        cu_seqlens is not None,
        seqused is not None,
        num_splits_dynamic is not None,
        virtual_batch_idx is not None,
    )
    if _needs_compile(_compute_tile_cumsum.compile_cache, compile_key):
        cute_tensors = [
            to_cute_tensor(t, assumed_align=4, leading_dim=0) if t is not None else None
            for t in (
                cu_total_m_blocks,
                cu_total_splits_m_blocks,
                cu_seqlens,
                seqused,
                num_splits_dynamic,
                virtual_batch_idx,
            )
        ]
        _compute_tile_cumsum.compile_cache[compile_key] = cute.compile(
            CuSeqlensToBlocksKernel(tile=tile, seqlen_q_multiplier=seqlen_q_multiplier),
            *cute_tensors,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    if not is_fake_mode():
        _compute_tile_cumsum.compile_cache[compile_key](
            cu_total_m_blocks,
            cu_total_splits_m_blocks,
            cu_seqlens,
            seqused,
            num_splits_dynamic,
            virtual_batch_idx,
        )
    return cu_total_m_blocks, cu_total_splits_m_blocks


_compute_tile_cumsum.compile_cache = get_jit_cache("tile_cumsum")


def _blocks_to_batch_size(total_q, num_batch, tile_m, qhead_per_kvhead, pack_gqa):
    """Upper bound on number of m_blocks in a given varlen invocation"""
    seqlen_mult = qhead_per_kvhead if pack_gqa and qhead_per_kvhead > 1 else 1
    return (total_q * seqlen_mult + num_batch * (tile_m - 1)) // tile_m + 1


def _compute_blocks_to_batch(cu_total_blocks, num_blocks, device):
    """Inverted index of _compute_tile_cumsum: flat scheduler block -> batch, int32, (num_blocks,).

    Blocks past the last batch's range map to batch_size (invalid).
    """
    blocks_to_batch = torch.empty(num_blocks, dtype=torch.int32, device=device)
    compile_key = ()
    if _needs_compile(_compute_blocks_to_batch.compile_cache, compile_key):
        cu_total_blocks_tensor, blocks_to_batch_tensor = [
            to_cute_tensor(t, assumed_align=4, leading_dim=0)
            for t in (cu_total_blocks, blocks_to_batch)
        ]
        _compute_blocks_to_batch.compile_cache[compile_key] = cute.compile(
            CuBlocksToBatchKernel(),
            cu_total_blocks_tensor,
            blocks_to_batch_tensor,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    if not is_fake_mode():
        _compute_blocks_to_batch.compile_cache[compile_key](cu_total_blocks, blocks_to_batch)
    return blocks_to_batch


_compute_blocks_to_batch.compile_cache = get_jit_cache("blocks_to_batch")


class TensorwiseScales(NamedTuple):
    """FP8 dequantization scales: one fp32 value per (batch, kv_head) for each of Q, K and V.

    A missing member is 1. With MLA (qv), Q @ K^T and Qv @ V^T share one accumulator, so K and V
    take one descale: pass the same tensor as k and v (only v when there is no q / k rope part).
    Passing one tensor as both k and v (head_dim 512) also means one descale: k and v must then be
    the same tensor or both None.
    """

    q: torch.Tensor | None = None
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None


class BlockScales(NamedTuple):
    """Contiguous interleave_sf buffers of MXFP8 UE8M0 scales.

    q/k: E4M3 Q/K, scaled in 32-element head_dim blocks.
    v: optional E4M3 V scales for native PV, in 32-key blocks
       (MN=head_dim_v, K=seqlen_k). Without v, V is BF16.
    v_bf16: the original BF16 V (same shape as V), required exactly for causal native PV.
       A V scale is shared by 32 keys, so KV blocks on a query tile's diagonal use BF16 P
       and v_bf16 instead of the quantized V to keep future keys out of earlier rows.
    pv_normalizer: the sum that normalizes native PV's O (requires v).
      - "rounded_p" (default): the sum of the rounded P consumed by PV.
      - "fp32": the FP32 sum before rounding P. It skips the rounded-P row sum but can
        differ from the sum of P consumed by PV.
    Both bias P by 2^8 and update the running row max at every step. LSE always uses the
    FP32 sum. Causal diagonal blocks use BF16 P and v_bf16; other native PV blocks use E4M3 P
    and MXFP8 V.
    """

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor | None = None
    v_bf16: torch.Tensor | None = None
    pv_normalizer: Literal["rounded_p", "fp32"] = "rounded_p"


def _check_shared_kv_scales(scales) -> None:
    """Reject distinct K / V descales when one tensor is both K and V.

    The shared head_dim-512 K / V call runs as no-rope MLA, whose kernel folds the single latent
    descale into the scores as well as the output, so scales.k and scales.v must agree.
    """
    if isinstance(scales, TensorwiseScales):
        assert scales.k is scales.v, (
            "k is v: scales.k and scales.v must be the same tensor (or both None), since one "
            "tensor has one descale"
        )


def _validate_tensorwise_scales(
    scales: TensorwiseScales,
    q: torch.Tensor | None,
    v: torch.Tensor,
    qv: torch.Tensor | None,
    *,
    batch_size: int,
    num_head_kv: int,
) -> TensorwiseScales:
    """Check FP8 descales against the inputs; return them in a kernel-compatible layout.

    maybe_contiguous keeps ABI-valid strided or broadcast tensors as they are. All-unset scales
    pass through.
    """
    if all(t is None for t in scales):
        return scales
    assert v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2), (
        "TensorwiseScales are only supported for FP8 inputs"
    )
    for t, name in zip(scales, ("scales.q", "scales.k", "scales.v")):
        if t is not None:
            _validate_tensor(t, name, (batch_size, num_head_kv), torch.float32, v.device)
    if qv is not None and scales.k is not scales.v:
        # one tensor, not equal values: comparing values would sync the device
        assert q is None, (
            "MLA absorbed requires scales.k and scales.v to be the same tensor: Q@K^T and "
            "Qv@V^T share one accumulator, so one descale must fold into the softmax scale"
        )
        assert scales.k is None, (
            "MLA without q / k (no rope part) reads the latent cache as v: pass its descale as "
            "scales.v (scales.k, if given, must be the same tensor)"
        )
    return TensorwiseScales(*(maybe_contiguous(t, align_bytes=4) for t in scales))


def _validate_block_scales(
    scales: BlockScales,
    q: torch.Tensor | None,
    k: torch.Tensor | None,
    v: torch.Tensor,
    qv: torch.Tensor | None,
    *,
    requires_grad: bool,
    causal: bool,
    window_size_left: int | None,
    window_size_right: int | None,
    num_splits: int,
    softcap: float | None,
    softmax_scale: float | None,
    gather_kv_indices: torch.Tensor | None,
    layout_inputs: tuple,
    pv_unsupported: tuple,
) -> BlockScales:
    """Validate MXFP8 modes and return flattened scale buffers.

    layout_inputs groups unsupported varlen, paged, and block-sparse inputs.
    pv_unsupported groups sinks, modifiers, and auxiliary data rejected by native PV.
    Causal native PV requires scales.v_bf16; scales.pv_normalizer applies to native PV only.
    """
    pv = scales.v is not None
    v_bf16 = scales.v_bf16
    if scales.pv_normalizer not in ("rounded_p", "fp32"):
        raise ValueError(
            f'BlockScales.pv_normalizer must be "rounded_p" or "fp32", got {scales.pv_normalizer!r}'
        )
    if scales.pv_normalizer != "rounded_p" and not pv:
        raise ValueError("pv_normalizer requires native MXFP8 PV (scales.v)")
    if v_bf16 is not None and not pv:
        raise ValueError("v_bf16 requires native MXFP8 PV (scales.v)")
    mode = "Native MXFP8 PV" if pv else "QK MXFP8"
    if softmax_scale is not None and not softmax_scale > 0:
        # Masked scores are -inf; a zero or negative scale turns them into NaN or +inf.
        raise ValueError(f"{mode} requires softmax_scale > 0, got {softmax_scale}")
    if scales.q is None or scales.k is None:
        raise ValueError(f"{mode} requires both scales.q and scales.k")
    if qv is not None or q is None or k is None:
        raise NotImplementedError(f"{mode} does not support MLA")
    if pv:
        pv_causal, pv_local, _, _ = _resolve_causal_local_window(
            causal, window_size_left, window_size_right
        )
        if pv_local:
            raise NotImplementedError("Native MXFP8 PV does not support local attention")
        if pv_causal:
            if v_bf16 is None:
                raise ValueError("Causal native MXFP8 PV requires original v_bf16")
        elif v_bf16 is not None:
            raise ValueError("v_bf16 is only used by causal native MXFP8 PV")
        if v_bf16 is not None and (
            v_bf16.dtype != torch.bfloat16 or v_bf16.shape != v.shape or v_bf16.device != v.device
        ):
            raise ValueError("v_bf16 must be BF16 with the same shape and device as V")
        layout_inputs += (gather_kv_indices,)
    if any(t is not None for t in layout_inputs) or num_splits != 1:
        raise NotImplementedError(f"{mode} supports only dense, unsplit attention")
    if pv and (any(t is not None for t in pv_unsupported) or softcap not in (None, 0.0)):
        raise NotImplementedError(
            "Native MXFP8 PV does not support sinks, softcap, modifiers, or auxiliary data"
        )
    if any(t.ndim != 4 for t in (q, k, v)):
        raise ValueError(f"{mode} requires Q/K/V in (batch, seqlen, heads, dim) layout")
    v_dtype = torch.float8_e4m3fn if pv else torch.bfloat16
    if q.dtype != torch.float8_e4m3fn or k.dtype != q.dtype or v.dtype != v_dtype:
        raise ValueError("Native MXFP8 PV requires e4m3 Q/K/V" if pv
                         else "QK MXFP8 requires e4m3 Q/K and bf16 V")
    if q.shape[-1] not in (64, 128) or v.shape[-1] not in (64, 128):
        raise NotImplementedError(f"{mode} supports head dimensions 64 and 128")
    if requires_grad or (v_bf16 is not None and v_bf16.requires_grad):
        raise NotImplementedError(f"{mode} is forward-only")
    # (scales, operand, name, MN extent, K extent); K is the scaled (reduction) axis.
    sf_layouts = [
        (scales.q, q, "scales.q", q.shape[1], q.shape[3]),
        (scales.k, k, "scales.k", k.shape[1], k.shape[3]),
    ]
    if pv:  # V is scaled along keys
        sf_layouts.append((scales.v, v, "scales.v", v.shape[3], v.shape[1]))
    for sf, x, name, mn, k_extent in sf_layouts:
        # interleave_sf stores 512 scales per (batch, head, 128 MN x 128 K tile).
        num_tiles = math.ceil(mn / 128) * math.ceil(k_extent / 128)
        expected = x.shape[0] * x.shape[2] * num_tiles * 512
        if sf.dtype != torch.float8_e8m0fnu or sf.device != x.device:
            raise ValueError(f"{name} must be UE8M0 on the same device as its operand")
        if not sf.is_contiguous() or sf.numel() != expected:
            raise ValueError(
                f"{name} must be the contiguous interleave_sf buffer with MN={mn}, "
                f"K={k_extent} ({expected} elements)"
            )
    # Flatten physical chunks; the kernel constructs their logical operand views.
    sfq, sfk, sfv = (t if t is None else maybe_contiguous(t.reshape(-1)) for t in scales[:3])
    return scales._replace(q=sfq, k=sfk, v=sfv, v_bf16=maybe_contiguous(v_bf16))


def _check_fp8_kv_dequant_args(*, k, v, qv, page_table, block_sparse_tensors, mma_pv_is_rs) -> None:
    """Reject what the SM90 FP8-KV dequant path (fp16/bf16 Q, fp8 e4m3 K/V) does not cover."""
    unsupported = {
        "K/V other than fp8 e4m3": (
            k is None or v.dtype != torch.float8_e4m3fn or k.dtype != v.dtype
        ),
        f"head_dim (k {None if k is None else k.shape[-1]}, v {v.shape[-1]}) other than 256 or 512": (
            k is None or k.shape[-1] != v.shape[-1] or k.shape[-1] not in (256, 512)
        ),
        "a non-paged KV cache": page_table is None,
        "qv": qv is not None,
        "block sparsity": block_sparse_tensors is not None,
        # The fp8 staging tile only fits in smem when P stays in registers.
        "mma_pv_is_rs=False": mma_pv_is_rs is False,
    }
    for feature, present in unsupported.items():
        if present:
            raise NotImplementedError(
                "FA4 SM90 FP8 KV cache (fp16/bf16 Q, fp8 e4m3 K/V cast in-kernel) "
                f"does not support {feature}."
            )


def _flash_attn_fwd(
    q: Optional[torch.Tensor],
    k: Optional[torch.Tensor],
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: Optional[float] = None,
    window_size_left: Optional[int] = None,
    window_size_right: Optional[int] = None,
    learnable_sink: Optional[torch.Tensor] = None,
    tile_mn: Optional[Tuple[int, int]] = None,
    mma_pv_is_rs: Optional[bool] = None,
    intra_wg_overlap: Optional[bool] = None,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    _arch: Optional[int] = None,
    score_mod: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    aux_tensors: Optional[list[torch.Tensor]] = None,
    aux_scalars: Optional[tuple] = None,
    scales: TensorwiseScales | BlockScales | None = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    scheduler_metadata: Optional[SchedulerMetadataTensorsTorch] = None,
    seqlen_k_per_split: Optional[int] = None,
    disable_scheduler_metadata: bool = False,
    gather_bwd_recompute_p: bool = False,
    compact_plan: Optional["CompactWide"] = None,
    *,
    config: FwdConfig | MlaFwdConfig | None = None,
) -> Tuple[
    torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]
]:
    """Forward pass for FlashAttention.

    Args:
        ...
        score_mod: A callable that takes the attention scores and applies a modification.
        mask_mod: A callable that takes token position information and selectively masks
        block_sparse_tensors: A tuple of tensors used for block sparsity.
        return_lse: Whether to return the log softmax of the attention scores. If set to True will always calculate
            The returned LSE supports taking gradient.
        out: Optional pre-allocated output tensor. If None, will be allocated internally.
        lse: Optional pre-allocated log-sum-exp tensor. If None, will be allocated when needed.
        aux_tensors: Some score_mods will want to read from global aux_tensors. This is how we thread them through to the inner kernel.
        aux_scalars: Runtime scalar captures used by score_mod or mask_mod.
        scales: Dequantization scales of low-precision Q/K/V (see TensorwiseScales and
            BlockScales). BlockScales give BF16 output and support only dense, unsplit,
            forward-only attention. BlockScales.v selects native MXFP8 PV with e4m3 V, which
            is also nonlocal and unmodified; causal native PV also needs BlockScales.v_bf16.
        config: Fully resolved forward config, or None for the default: an MlaFwdConfig with qv,
            else a FwdConfig.
    """
    aux_scalars = tuple(aux_scalars) if aux_scalars else None
    requires_grad = any(
        t is not None and t.requires_grad for t in (q, k, v, qv, learnable_sink)
    )
    fake_mode = is_fake_mode()
    q, k, v, qv = [maybe_contiguous(t) for t in (q, k, v, qv)]
    assert q is not None or qv is not None
    assert v is not None
    page_table = maybe_contiguous(page_table, align_bytes=4)
    learnable_sink = maybe_contiguous(learnable_sink, align_bytes=4)
    gather_kv_indices = maybe_contiguous(gather_kv_indices, align_bytes=16)
    q_shape = q.shape if q is not None else qv.shape
    num_head, head_dim = q_shape[-2:]
    if cu_seqlens_q is None:
        batch_size, seqlen_q = q_shape[:2]
        total_q = batch_size * seqlen_q
    else:
        batch_size = cu_seqlens_q.shape[0] - 1
        seqlen_q = None
        total_q = q_shape[0]
    if page_table is not None:
        assert cu_seqlens_k is None, "page_table is not supported with cu_seqlens_k"
        assert page_table.dtype == torch.int32, "page_table must be int32"
        assert page_table.stride(-1) == 1, "page_table must be contiguous in the last dimension"
        max_num_pages_per_seq = page_table.shape[1]
        assert page_table.shape == (batch_size, max_num_pages_per_seq)
        num_pages, page_size = v.shape[:2]
        seqlen_k = num_pages * page_size
    else:
        num_pages, page_size = None, None
        seqlen_k = v.shape[-3]
    num_head_kv = v.shape[-2]
    head_dim_v = v.shape[-1]
    # The scale format is the type of scales, not the dtype of its tensors: each format is one
    # type with one validator. Other formats (other block-scale formats, lookup-table or codebook
    # dequantization) slot in as a new type and a new case.
    descales = TensorwiseScales()
    block_scales = None
    match scales:
        case None:
            pass
        case TensorwiseScales():
            descales = _validate_tensorwise_scales(
                scales, q, v, qv, batch_size=batch_size, num_head_kv=num_head_kv
            )
        case BlockScales():
            block_scales = _validate_block_scales(
                scales, q, k, v, qv, requires_grad=requires_grad, causal=causal,
                window_size_left=window_size_left, window_size_right=window_size_right,
                num_splits=num_splits, softcap=softcap, softmax_scale=softmax_scale,
                gather_kv_indices=gather_kv_indices,
                layout_inputs=(cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, page_table,
                               block_sparse_tensors),
                pv_unsupported=(learnable_sink, score_mod, mask_mod, aux_tensors, aux_scalars),
            )
        case _:
            raise TypeError(
                f"scales must be TensorwiseScales, BlockScales or None, got {type(scales).__name__}"
            )
    has_descale = any(t is not None for t in descales)
    qk_blockscaled = block_scales is not None
    pv_blockscaled = qk_blockscaled and block_scales.v is not None
    sf_operands = (
        (block_scales.q, block_scales.k, block_scales.v) if qk_blockscaled else (None, None, None)
    )
    v_bf16 = block_scales.v_bf16 if qk_blockscaled else None
    pv_normalizer = block_scales.pv_normalizer if qk_blockscaled else "rounded_p"
    if cu_seqlens_k is None:
        if page_table is None:
            assert k is None or k.shape == (batch_size, seqlen_k, num_head_kv, head_dim)
            assert v.shape == (batch_size, seqlen_k, num_head_kv, head_dim_v)
        else:
            assert k is None or k.shape == (num_pages, page_size, num_head_kv, head_dim)
            assert v.shape == (num_pages, page_size, num_head_kv, head_dim_v)
    else:
        assert k is None or k.shape == (seqlen_k, num_head_kv, head_dim)
        assert v.shape == (seqlen_k, num_head_kv, head_dim_v)
        assert cu_seqlens_k.shape == (batch_size + 1,), (
            "cu_seqlens_k must have shape (batch_size + 1,)"
        )

    if cu_seqlens_q is not None:
        assert cu_seqlens_q.shape == (batch_size + 1,), (
            "cu_seqlens_q must have shape (batch_size + 1,)"
        )
    assert seqused_q is None or seqused_q.shape == (batch_size,), (
        "seqused_q must have shape (batch_size,)"
    )
    assert seqused_k is None or seqused_k.shape == (batch_size,), (
        "seqused_k must have shape (batch_size,)"
    )
    assert v.dtype in [torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2], (
        "inputs must be float16, bfloat16, fp8 e4m3fn, or fp8 e5m2"
    )
    
    arch = _get_device_arch() if _arch is None else _arch
    # SM90 has no FP8 MMA path: an fp8 KV cache is cast to fp16 in-kernel, and bf16 Q is
    # narrowed to fp16, so |q| above 65504 overflows to inf.
    fp8_kv_dequant = (
        arch // 10 == 9
        and q is not None
        and q.dtype in (torch.float16, torch.bfloat16)
        and v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        and not qk_blockscaled
    )
    if fp8_kv_dequant:
        _check_fp8_kv_dequant_args(
            k=k, v=v, qv=qv, page_table=page_table,
            block_sparse_tensors=block_sparse_tensors, mma_pv_is_rs=mma_pv_is_rs,
        )
        assert k.dtype == v.dtype, "k and v must have the same dtype"
    elif not qk_blockscaled:
        assert all(t is None or t.dtype == v.dtype for t in (q, k, qv)), (
            "q, k, v, and qv must have the same dtype"
        )

    q_dtype = q.dtype if q is not None else qv.dtype

    for t in [cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k]:
        if t is not None:
            assert t.dtype == torch.int32, (
                "cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k must be int32"
            )
            assert t.stride(0) == 1, (
                "cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k must be contiguous"
            )
    if learnable_sink is not None:
        assert learnable_sink.shape == (num_head,)
        assert learnable_sink.dtype in _LEARNABLE_SINK_DTYPES, (
            "learnable_sink must be float16, bfloat16, or float32"
        )

    if not fake_mode:
        assert all(
            t is None or t.is_cuda
            for t in (
                q,
                k,
                v,
                qv,
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_q,
                seqused_k,
                page_table,
                learnable_sink,
            )
        ), "inputs must be on CUDA device"
    assert arch // 10 in [8, 9, 10, 11, 12], "Unsupported compute capability. Supported: 8.x, 9.x, 10.x, 11.x, 12.x"
    if arch // 10 == 12 and page_table is not None and score_mod is not None and aux_tensors:
        raise NotImplementedError("SM12x paged KV does not support custom score_mod with aux_tensors")
    assert num_head % num_head_kv == 0, "num_head must be divisible by num_head_kv"
    alignment = 16 // v.element_size()
    if arch // 10 not in [8, 12]:
        _validate_head_dims(head_dim, head_dim_v, arch // 10, alignment)
    if softmax_scale is None:
        softmax_scale = (
            1.0 / math.sqrt(head_dim) if qv is None or q is None
            else 1.0 / math.sqrt(head_dim + head_dim_v)
        )
    if softcap == 0.0:
        softcap = None
    qhead_per_kvhead = num_head // num_head_kv
    if qk_blockscaled:
        if arch // 10 != 10:
            raise NotImplementedError("QK MXFP8 requires SM100-family hardware")

    is_fp8 = v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and not fp8_kv_dequant
    if (is_fp8 or fp8_kv_dequant) and requires_grad:
        raise NotImplementedError("FA4 CuTe FP8 backward is not supported yet (forward-only).")
    out_torch_dtype = torch.bfloat16 if is_fp8 or qk_blockscaled else q_dtype
    device = v.device
    q_batch_seqlen_shape = (batch_size, seqlen_q) if cu_seqlens_q is None else (total_q,)

    if qv is None:
        lse_shape = (batch_size, num_head, seqlen_q) if cu_seqlens_q is None else (num_head, total_q)
    else:
        # num_head contiguous better for MQA in MLA absorbed
        lse_shape = (batch_size, seqlen_q, num_head) if cu_seqlens_q is None else (total_q, num_head)

    if out is None:
        out = torch.empty(
            *q_batch_seqlen_shape, num_head, head_dim_v, dtype=out_torch_dtype, device=device
        )
    else:
        _validate_tensor(
            out,
            "out",
            (*q_batch_seqlen_shape, num_head, head_dim_v),
            out_torch_dtype,
            device,
        )
        out_align_bytes = 32 if head_dim_v == 512 else 16
        validate_output_layout(out, "out", align_bytes=out_align_bytes)

    if lse is None:
        lse = (
            torch.empty(lse_shape, dtype=torch.float32, device=device)
            if requires_grad or return_lse
            else None
        )
    elif lse is not None:
        _validate_tensor(lse, "lse", lse_shape, torch.float32, device)
        validate_output_layout(lse, "lse", align_bytes=4)

    # A paged sequence is bounded by its page-table row, not the shared KV pool, so there is no
    # key if either the pool (seqlen_k) or the page-table row (k_capacity) is empty.
    k_capacity = page_table.shape[1] * page_size if page_table is not None else seqlen_k
    if seqlen_k == 0 or k_capacity == 0 or total_q == 0:
        out.zero_()
        if lse is not None:
            if learnable_sink is None:
                lse.fill_(float("-inf"))
            else:
                # Empty rows have lse == sink (see softmax.apply_learnable_sink). Heads are the
                # last dim for the qv layout (lse_shape above) and second-to-last otherwise.
                lse.copy_(learnable_sink if qv is not None else learnable_sink[:, None])
        return out, lse, None, None, None

    # fp8 -> fp16 is a single cvt on SM90, so FP8-KV computes in fp16 for any Q dtype.
    dtype = torch2cute_dtype_map[torch.float16 if fp8_kv_dequant else q_dtype]
    if is_fp8:
        assert arch // 10 == 10, "FP8 is only supported on SM100 (compute capability 10.x) for FA4 CuTe."
    use_block_sparsity = block_sparse_tensors is not None

    causal, local, window_size_left, window_size_right = _resolve_causal_local_window(
        causal, window_size_left, window_size_right, mask_mod
    )
    q_capacity = seqlen_q if cu_seqlens_q is None else total_q
    # The kernels get the clamped sides. Config selection keeps the window as given, as
    # get_scheduler_metadata sees it, so caller-built metadata matches the forward's split count.
    kernel_window_left, kernel_window_right = _clamp_local_window(
        local, window_size_left, window_size_right, q_capacity, k_capacity
    )
    if page_table is not None:
        # The kernels count a paged sequence's keys, page_table.shape[1] * page_size, in 32 bits,
        # and local attention adds window_size_right to that count (block_info.py).
        page_keys = page_table.shape[1] * page_size
        window_right = (
            max(kernel_window_right, 0) if local and kernel_window_right is not None else 0
        )
        assert page_keys + window_right < 2**31, (
            "page_table.shape[1] * page_size (+ window_size_right with local attention) must be "
            f"below 2**31, got {page_table.shape[1]} * {page_size} + {window_right}"
        )

    # Tensor hints cannot drive host selection or count as a caller-provided Q bound.
    has_max_seqlen_q_hint = max_seqlen_q is not None and not torch.is_tensor(max_seqlen_q)
    total_k = math.prod(v.shape[:-2])  # K/V tokens stored: dense b*s, varlen total, paged pool
    if max_seqlen_q is None:
        max_seqlen_q = q_capacity
    if max_seqlen_k is None:
        max_seqlen_k = k_capacity
    host_max_seqlen_q = q_capacity if torch.is_tensor(max_seqlen_q) else max_seqlen_q
    host_max_seqlen_k = k_capacity if torch.is_tensor(max_seqlen_k) else max_seqlen_k
    # Scheduler bounds stay on host; actual lengths stay on device.
    if cu_seqlens_q is not None or seqused_q is not None:
        max_seqlen_q = host_max_seqlen_q
    if cu_seqlens_k is not None or seqused_k is not None or page_table is not None:
        max_seqlen_k = host_max_seqlen_k
    if cu_seqlens_k is None and seqused_k is None:
        min_seqlen_k = seqlen_k
    if qv is not None:
        assert arch // 10 in [10, 11], "only support Blackwell arch with qv"
    num_sms = get_num_sms_for_selection(device.index, arch)
    # The automatic split count grows with the keys per SM, so it changes with the batch
    # size, and a row combined from another number of splits has other bits. Batch-invariant
    # mode takes one split where the caller leaves the count open. MLA (qv) keeps its own
    # rule in _get_fwd_config.
    if num_splits < 1 and config is None and qv is None and is_batch_invariant():
        num_splits = 1
    compact_tasks = compact_total = compact_token_splits = compact_token_cu = None
    if compact_plan is not None:
        assert arch // 10 == 9, "SM90 CompactWide requires compute capability 9.x"
        assert causal and not local, "CompactWide requires causal non-local attention"
        assert (
            not use_block_sparsity
            and not fp8_kv_dequant
            and not qk_blockscaled
            and not requires_grad
            and not is_batch_invariant()
        ), "CompactWide supports forward-only non-sparse BF16 attention outside batch-invariant mode"
        assert (
            qv is None
            and q is not None
            and k is not None
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and head_dim == 128
            and head_dim_v == 128
            and page_size == 1
        ), "CompactWide requires BF16 head_dim=128 with page_size=1"
        assert (
            cu_seqlens_q is not None
            and seqused_q is None
            and cu_seqlens_k is None
            and seqused_k is not None
            and score_mod is None
            and mask_mod is None
            and softcap is None
            and aux_tensors is None
            and aux_scalars is None
            and learnable_sink is None
            and not has_descale
            and lse is None
            and scheduler_metadata is None
            and seqlen_k_per_split is None
            and config is None
            and pack_gqa is not False
        ), "CompactWide requires varlen Q + seqused_k without modifiers, sinks, LSE, or custom config"
        cw_cfg = compact_plan.config
        assert cw_cfg.supported, f"Unsupported CompactWide config: {cw_cfg}"
        assert (
            cw_cfg.num_q_heads == num_head
            and cw_cfg.num_kv_heads == num_head_kv
            and host_max_seqlen_q <= cw_cfg.max_q_len
            and compact_plan.cu is cu_seqlens_q
            and compact_plan.lengths is seqused_k
            and 1 <= q.shape[0] <= cw_cfg.max_q_len * batch_size
        ), "CompactWide buffers or head geometry do not match the forward inputs"
        compact_tasks, compact_total, _, compact_token_splits, compact_token_cu = (
            compact_plan.buffers
        )
        pack_gqa = True
        tile_mn = (cw_cfg.tile_m, cw_cfg.tile_n)
        num_splits = cw_cfg.split_capacity
    auto_splits = config is None and num_splits < 1
    config, inputs = _get_fwd_config(
        config=config, pack_gqa=pack_gqa, arch=arch, num_sms=num_sms, dtype=q_dtype,
        head_dim=head_dim, head_dim_v=head_dim_v, num_heads=num_head, num_heads_kv=num_head_kv,
        batch_size=batch_size, total_q=total_q, total_k=total_k, seqlen_q=seqlen_q,
        max_seqlen_q=host_max_seqlen_q, max_seqlen_k=host_max_seqlen_k,
        has_max_seqlen_q_hint=has_max_seqlen_q_hint,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q, seqused_k=seqused_k,
        scheduler_metadata=scheduler_metadata if not disable_scheduler_metadata else None,
        page_size=page_size, block_sparse_tensors=block_sparse_tensors,
        causal=causal, local=local,
        window_size_left=window_size_left, window_size_right=window_size_right,
        has_score_mod=score_mod is not None or softcap is not None,
        has_mask_mod=mask_mod is not None,
        has_learnable_sink=learnable_sink is not None, has_lse=lse is not None,
        tile_mn=tile_mn, num_splits=num_splits, seqlen_k_per_split=seqlen_k_per_split,
        # FP8-KV needs RS PV (an explicit False was rejected above).
        requested_mma_pv_is_rs=True if fp8_kv_dequant else mma_pv_is_rs,
        requested_intra_wg_overlap=intra_wg_overlap,
        disable_scheduler_metadata=disable_scheduler_metadata,
        seqlen_k_capacity=k_capacity,
        requires_grad=requires_grad or any(t.requires_grad for t in aux_tensors or ()),
        has_aux_scalars=aux_scalars is not None,
        mxfp8_path="pv" if pv_blockscaled else "qk" if qk_blockscaled else None,
        pv_normalizer=PvNormalizer(pv_normalizer),
        mla=None if qv is None else dict(
            is_topk_gather=gather_kv_indices is not None,
            gather_bwd_recompute_p=gather_bwd_recompute_p,
            has_descale=has_descale,
        ),
    )
    # The config is chosen; from here on the window only reaches the kernels, so use the clamped sides.
    window_size_left, window_size_right = kernel_window_left, kernel_window_right
    if fp8_kv_dequant and not config.mma_pv_is_rs:
        # An explicit config bypasses the request above.
        _check_fp8_kv_dequant_args(
            k=k, v=v, qv=qv, page_table=page_table,
            block_sparse_tensors=block_sparse_tensors, mma_pv_is_rs=False,
        )
    num_splits = config.num_splits
    mla_kernel = config.kernel if isinstance(config, MlaFwdConfig) else None
    mla_1cta = mla_kernel in ("1cta", "1cta_kb64")
    mla_1cta_kb64 = mla_kernel == "1cta_kb64"
    use_swapab = mla_kernel is None and config.use_swapab
    prepare_split_metadata = mla_kernel is None and needs_split_metadata(config, inputs)
    use_dynamic_varlen = (
        mla_kernel is None and config.use_dynamic_varlen and scheduler_metadata is None
    )

    is_split_kv = num_splits > 1
    if is_split_kv:
        out_partial = torch.empty(num_splits, *q_batch_seqlen_shape, num_head, head_dim_v, dtype=torch.float32, device=device)
        # Combine needs LSE partials seqlen-contiguous, (..., h, s); the MLA kernels take
        # (..., s, h) modes, so they get a transposed view (their LSE writes are scatters).
        lse_partial_shape = (
            lse_shape
            if qv is None
            else ((batch_size, num_head, seqlen_q) if cu_seqlens_q is None else (num_head, total_q))
        )
        lse_partial = torch.empty(num_splits, *lse_partial_shape, dtype=torch.float32, device=device)
        lse_partial_kernel = lse_partial if qv is None else lse_partial.transpose(-1, -2)

    if softcap is not None:
        assert score_mod is None, "softcap and score_mod cannot be used together"
        score_mod = utils.create_softcap_scoremod(softcap)
    elif score_mod is not None:
        if arch // 10 == 8:
            raise NotImplementedError("Custom user-provided score_mod is not supported on SM8x architectures.")
        
    # hash score and mask mods for compile cache
    score_mod_hash = utils.hash_callable(score_mod) if score_mod is not None else False
    mask_mod_hash = utils.hash_callable(mask_mod) if mask_mod is not None else False

    if use_block_sparsity:
        assert qv is None, "block sparsity is not supported with qv"
        if cu_seqlens_q is not None:
            assert block_sparse_tensors.cu_total_m_blocks is not None, (
                "Varlen block sparsity requires block_sparse_tensors.cu_total_m_blocks."
            )
            if (
                block_sparse_tensors.cu_block_idx_offsets is None
                and (cu_seqlens_k is not None or seqused_k is not None)
            ):
                raise ValueError(
                    "Varlen block sparsity with cu_seqlens_k or seqused_k requires "
                    "block_sparse_tensors.cu_block_idx_offsets."
                )

    # See get_broadcast_dims for why this is needed in compile key
    block_sparse_broadcast_pattern = None
    normalized_block_sparse_tensors = None
    q_subtile_factor = 1
    kv_subtile_factor = 1
    if block_sparse_tensors is not None:
        block_sparse_config = normalize_block_sparse_config(
            block_sparse_tensors,
            batch_size=batch_size,
            num_head=num_head,
            seqlen_q=seqlen_q,
            seqlen_k=k_capacity,
            block_size=(config.tile_m, config.tile_n),
            q_stage=config.q_stage,
            allow_kv_subtile=config.supports_sparse_kv_subtiles,
        )
        normalized_block_sparse_tensors = block_sparse_config.tensors
        block_sparse_broadcast_pattern = block_sparse_config.broadcast_pattern
        q_subtile_factor = block_sparse_config.q_subtile_factor
        kv_subtile_factor = block_sparse_config.kv_subtile_factor
    if aux_tensors is not None:
        aux_tensor_metadata = get_aux_tensor_metadata(aux_tensors)
    else:
        aux_tensor_metadata = None
    aux_scalar_metadata = tuple(type(s) for s in aux_scalars) if aux_scalars is not None else None

    if qv is not None:
        assert q is None or qv.shape[:-1] == q.shape[:-1]
        assert qv.shape[-1] == head_dim_v
        assert head_dim_v == 512
        assert q is None or head_dim == 64
        assert not local, "local not yet supported with qv"
        # validate_mla_fwd_config keeps descales, fp8 and split kv on the 1CTA kernel.
        assert softcap is None
        assert score_mod is None
        assert mask_mod is None

        if page_table is not None:
            assert gather_kv_indices is None, "paged KV + topk sparsity not yet supported together"
        
        qv = maybe_contiguous(qv)

        gather_kv_length = 2048  # dummy value
        sparse_kv = gather_kv_indices is not None
        # always use kv bitmask by default (handles -1 sentinel)
        disable_sparse_kv_bitmask = False
        if sparse_kv:
            assert gather_kv_indices.shape[:-1] == qv.shape[:-2]
            gather_kv_length = gather_kv_indices.shape[-1]
            assert gather_kv_length % 128 == 0
            # if min_seqlen_k is None or causal:
            #     disable_sparse_kv_bitmask = False
            # else:
            #     # seqlen_k_boundary = min_seqlen_k - max_seqlen_q + 1 if causal else min_seqlen_k
            #     seqlen_k_boundary = min_seqlen_k
            #     disable_sparse_kv_bitmask = seqlen_k_boundary >= gather_kv_length
        
        # With gather_bwd_recompute_p the backward reconstructs P from
        # (q, qv, k, v, lse) in-kernel, so the forward skips saving p/row_max
        # entirely (it then compiles/reuses the inference specialization).
        if requires_grad and sparse_kv and not gather_bwd_recompute_p:
            if cu_seqlens_q is None:
                p = torch.empty(batch_size, seqlen_q, num_head, gather_kv_length, dtype=q_dtype, device=device)
                row_max = torch.empty(batch_size, seqlen_q, gather_kv_length//128, num_head, dtype=torch.float32, device=device)
            else:
                p = torch.empty(total_q, num_head, gather_kv_length, dtype=q_dtype, device=device)
                row_max = torch.empty(total_q, gather_kv_length//128, num_head, dtype=torch.float32, device=device)
        else:
            p = row_max = None
        # Rounding residual fp32(O) - bf16(O), saved so the backward forms dpsum from a
        # near-fp32 O. See AI/SPARSE_MLA_DPSUM_PRECISION.md.
        o_lo = torch.empty_like(out) if requires_grad and sparse_kv else None
    else:
        assert gather_kv_indices is None, "gather_kv_indices is only supported with qv"
        gather_kv_length = None
        sparse_kv = None
        disable_sparse_kv_bitmask = None
        p = row_max = o_lo = None


    is_varlen_q = cu_seqlens_q is not None or seqused_q is not None
    cluster_shape_m = 2 if qv is None and config.use_2cta_instrs else 1
    if qv is not None:
        # the MLA kernels write all num_splits partials (no per-batch dynamic split counts)
        assert scheduler_metadata is None, "scheduler_metadata is not supported with qv"
    if use_dynamic_varlen:
        # The dynamic scheduler computes tile counts on device and resets its semaphore at exit:
        # no prepare kernel is needed. Allocate a zeroed semaphore per call; callers can reuse
        # their own via scheduler_metadata to avoid the fill launch.
        scheduler_metadata = SchedulerMetadataTensorsTorch(
            tile_count_semaphore=torch.zeros(1, dtype=torch.int32, device=device)
        )
    if prepare_split_metadata:
        scheduler_metadata = _get_scheduler_metadata(
            num_batch=batch_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            nheads=num_head,
            nheads_kv=num_head_kv,
            headdim=head_dim,
            num_splits=num_splits,
            tile_m=config.tile_m,
            tile_n=config.tile_n,
            headdim_v=head_dim_v,
            pack_gqa=config.pack_gqa,
            # SwapAB's single query needs no causal L2 head swizzle.
            causal=causal and not use_swapab,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            seqlen_k_per_split=seqlen_k_per_split,
            q_stage=config.q_stage,
            cluster_shape_m=cluster_shape_m,
            total_q=total_q if cu_seqlens_q is not None else None,
            use_clc_scheduler=config.use_clc_scheduler,
            decode_window_left=SWAPAB.short_window_left(inputs) if use_swapab and auto_splits else None,
            **(SWAPAB.split_policy(head_dim) if use_swapab else {}),
        )

    has_scheduler_metadata = scheduler_metadata is not None and not disable_scheduler_metadata
    if has_scheduler_metadata:
        num_m_blocks = scheduler_metadata.num_m_blocks_ptr
        num_splits_dynamic = scheduler_metadata.num_splits_dynamic_ptr
        virtual_batch_idx = scheduler_metadata.virtual_batch_idx_ptr
        num_nheads_in_l2 = scheduler_metadata.num_nheads_in_l2_ptr
        tile_count_semaphore = scheduler_metadata.tile_count_semaphore
        assert all(
            t is None or t.is_cuda
            for t in scheduler_metadata
        ), "scheduler metadata must be on CUDA device"
        assert all(
            t is None or t.shape == (batch_size,)
            for t in (
                num_m_blocks,
                num_splits_dynamic,
                virtual_batch_idx,
                num_nheads_in_l2,
            )
        ), "these scheduler metadata tensors must have shape (batch_size,)"
        if tile_count_semaphore is not None:
            assert tile_count_semaphore.shape == (1,), "semaphore must have size 1"
            assert tile_count_semaphore.dtype == torch.int32, "semaphore must be int32"
            assert tile_count_semaphore.device == q.device, "semaphore must be on q's device"
        if tile_count_semaphore is not None and arch // 10 in [10, 11] and is_varlen_q:
            max_tiles = DynamicPersistentVarlenScheduler.max_claimable_tiles(
                total_q, batch_size, config.q_stage * config.tile_m, num_head, num_head_kv,
                config.pack_gqa, num_splits,
            )
            assert max_tiles < DynamicPersistentVarlenScheduler.MAX_TILES, (
                "dynamic varlen scheduler supports "
                f"< {DynamicPersistentVarlenScheduler.MAX_TILES} tiles, got up to {max_tiles}"
            )
    else:
        num_m_blocks = None
        num_splits_dynamic = None
        virtual_batch_idx = None
        num_nheads_in_l2 = None
        tile_count_semaphore = None
    if use_swapab:
        # SwapAB's tile scheduler and the combine take only the split counts.
        num_m_blocks = virtual_batch_idx = num_nheads_in_l2 = tile_count_semaphore = None

    # use binary batch search in SingleTileVarlenScheduler to avoid
    # O(N^2) lookup; observed to be faster only for batch_size > BIN_BATCH_SEARCH_THRESH; this is tunable
    cu_total_m_blocks = None
    cu_total_splits_m_blocks = None
    blocks_to_batch_idx = None
    use_single_tile_varlen_scheduler = tile_count_semaphore is None
    use_cu_hint = (
        is_varlen_q
        and not use_swapab
        and use_single_tile_varlen_scheduler
        and batch_size > BIN_BATCH_SEARCH_THRESH
        and qv is None
        and compact_plan is None
    )
    if (
        use_cu_hint
        and has_scheduler_metadata
        and scheduler_metadata.cu_total_m_blocks is not None
    ):
        cu_total_m_blocks = scheduler_metadata.cu_total_m_blocks
        cu_total_splits_m_blocks = scheduler_metadata.cu_total_splits_m_blocks
        blocks_to_batch_idx = scheduler_metadata.blocks_to_batch_idx
    elif use_cu_hint:
        cu_total_m_blocks, cu_total_splits_m_blocks = _compute_tile_cumsum(
            num_m_blocks=num_m_blocks,
            cu_seqlens=cu_seqlens_q,
            seqused=seqused_q,
            num_splits_dynamic=num_splits_dynamic,
            virtual_batch_idx=virtual_batch_idx,
            tile_size=config.tile_m,
            q_stage=config.q_stage,
            cluster_shape_m=cluster_shape_m,
            qhead_per_kvhead=qhead_per_kvhead,
            pack_gqa=config.pack_gqa,
        )
    if blocks_to_batch_idx is None and USE_BLOCKS_TO_BATCH and cu_total_m_blocks is not None:
        blocks_to_batch_idx = _compute_blocks_to_batch(
            cu_total_m_blocks,
            _blocks_to_batch_size(
                total_q, batch_size, config.tile_m, qhead_per_kvhead, config.pack_gqa
            ),
            cu_total_m_blocks.device,
        )

    # CuTe keeps stride-zero modes static when marking layouts dynamic.
    tensor_broadcast_patterns = tuple(
        get_broadcast_dims(tensor) if tensor is not None else None
        for tensor in (
            q,
            k,
            v,
            qv,
            page_table,
            *descales,
            gather_kv_indices,
        )
    )

    # Sparse-MLA training uses the exact running max: the lazy rescale (threshold 8) leaves a
    # coherent bf16 gain error on peaked rows. See AI/SPARSE_MLA_EXACT_SOFTMAX_MAX.md.
    mla_fwd_rescale_threshold = 0.0 if (requires_grad and sparse_kv) else 8.0

    paged_kv_tma = (
        None if page_table is None
        else page_size % 64 == 0 if mla_1cta_kb64
        else page_size == config.tile_n
    )

    # SM90 / SM100 bound the V TMA loads of varlen / seqused_k calls by rewriting a per-CTA copy
    # of the V descriptor on device (see FlashAttentionForwardSm100 / Sm90 / Sm100SwapAB). One 128-byte slot
    # per CTA, sized by an upper bound on the grid.
    tensormap_workspace = None
    if (
        arch // 10 in [9, 10, 11]
        and qv is None
        and page_table is None
        and (cu_seqlens_k is not None or seqused_k is not None)
    ):
        q_mult = qhead_per_kvhead if config.pack_gqa and qhead_per_kvhead > 1 else 1
        if cu_seqlens_q is not None:
            n_batch, n_q_rows = cu_seqlens_q.shape[0] - 1, q.shape[0] * q_mult
        else:
            n_batch, n_q_rows = q.shape[0], q.shape[0] * q.shape[1] * q_mult
        # The varlen schedulers pad every batch by up to one (cluster, Q-stage) tile:
        # grid_x = (rows + batch * (c * T - 1)) // T <= rows // tile_m + 2 * batch for c <= 2,
        # T >= tile_m. Persistent grids are at most a cluster-rounded SM count.
        m_blocks_bound = n_q_rows // config.tile_m + 2 * n_batch + 1
        n_heads_sched = num_head_kv if q_mult > 1 else num_head
        n_ctas = max(m_blocks_bound * n_heads_sched * num_splits, 2 * num_sms) + 8
        tensormap_workspace = torch.empty((n_ctas, 16), dtype=torch.int64, device=q.device)

    compile_key = (
        # use_dynamic_varlen only decides who allocates the semaphore, whose presence is keyed
        # below: a routed call and one passing its own semaphore share a kernel when their
        # configs otherwise match (the route keeps the unrouted exp2 emulation, so SM100 hd256
        # can differ).
        fwd_codegen_config(config),
        dtype,
        head_dim,
        head_dim_v,
        qhead_per_kvhead,  # the real count; MLA head padding follows from the key
        num_head_kv if qv is not None else None,  # MLA kernels specialize on nheads_kv
        causal,
        score_mod_hash,
        mask_mod_hash,
        use_block_sparsity,
        block_sparse_broadcast_pattern,
        tensor_broadcast_patterns,
        aux_tensor_metadata,
        aux_scalar_metadata,
        lse is None,
        cu_seqlens_q is None,
        cu_seqlens_k is None,
        seqused_q is None,
        seqused_k is None,
        page_table is not None,
        window_size_left is not None,
        window_size_right is not None,
        (
            torch2cute_dtype_map[learnable_sink.dtype]
            if learnable_sink is not None
            else None
        ),
        *(t is not None for t in descales),
        block_sparse_tensors is None or block_sparse_tensors.cu_total_m_blocks is None,
        block_sparse_tensors is None or block_sparse_tensors.cu_block_idx_offsets is None,
        arch,
        paged_kv_tma,
        q_subtile_factor,
        kv_subtile_factor,
        num_splits_dynamic is not None,
        mla_fwd_rescale_threshold,
        o_lo is not None,
        virtual_batch_idx is not None,
        num_nheads_in_l2 is not None,
        tile_count_semaphore is not None,
        cu_total_m_blocks is not None,
        cu_total_splits_m_blocks is not None,
        blocks_to_batch_idx is not None,
        seqlen_k_per_split,
        q is not None,
        qv is not None,
        p is not None,
        row_max is not None,
        gather_kv_length,
        sparse_kv,
        disable_sparse_kv_bitmask,
        fa_logging.get_fa_log_level(),
        tensormap_workspace is not None,
    )

    batch_invariant = is_batch_invariant()
    if batch_invariant:
        compile_key += ("batch_invariant",)

    if fp8_kv_dequant:
        # dtype is the MMA dtype; FP8-KV also varies the Q/O and K/V tensor dtypes.
        compile_key += ("fp8_kv_dequant", q_dtype, v.dtype)

    if qk_blockscaled:
        compile_key += ("mxfp8_qk", v.dtype, pv_blockscaled,
                        get_broadcast_dims(v_bf16) if v_bf16 is not None else None, pv_normalizer)

    if compact_plan is not None:
        compile_key += ("compact_wide",)

    if _needs_compile(_flash_attn_fwd.compile_cache, compile_key):
        current_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        (
            cu_seqlens_q_tensor,
            cu_seqlens_k_tensor,
            seqused_q_tensor,
            seqused_k_tensor,
            learnable_sink_tensor,
        ) = [
            to_cute_tensor(t, assumed_align=4, leading_dim=0)
            if t is not None
            else None
            for t in (cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, learnable_sink)
        ]
        page_table_tensor = (
            to_cute_tensor(page_table, assumed_align=4, leading_dim=1)
            if page_table is not None
            else None
        )
        tensormap_workspace_tensor = (
            to_cute_tensor(tensormap_workspace, assumed_align=128, leading_dim=1)
            if tensormap_workspace is not None
            else None
        )
        q_tensor, k_tensor, v_tensor = [to_cute_tensor(t) for t in (q, k, v)]
        o_align = 32 if head_dim_v == 512 else 16
        o_tensor = to_cute_tensor(out if not is_split_kv else out_partial, assumed_align=o_align)
        if is_split_kv:
            # MLA: the transposed lse_partial view, whose seqlen mode is the contiguous one
            lse_tensor = (
                to_cute_tensor(lse_partial, assumed_align=4)
                if qv is None
                else to_cute_tensor(
                    lse_partial_kernel, assumed_align=4,
                    leading_dim=lse_partial_kernel.ndim - 2,
                )
            )
        else:
            lse_tensor = to_cute_tensor(lse, assumed_align=4)

        descale_tensors_tensor = (
            DescaleTensors(*(to_cute_tensor(t, assumed_align=4, leading_dim=1) for t in descales))
            if has_descale
            else None
        )

        sparse_tensors = None
        if normalized_block_sparse_tensors is not None:
            sparse_tensors = to_cute_block_sparse_tensors(normalized_block_sparse_tensors)

        cute_aux_tensors = None
        aux_tensor_metadata = None
        if compact_plan is not None:
            cute_aux_tensors = [
                to_cute_aux_tensor(compact_tasks),
                to_cute_aux_tensor(compact_total),
            ]
        elif aux_tensors is not None:
            cute_aux_tensors = [to_cute_aux_tensor(buf) for buf in aux_tensors]

        (
            num_splits_dynamic_tensor,
            tile_count_semaphore_tensor,
            virtual_batch_idx_tensor,
            num_nheads_in_l2_tensor,
            cu_total_m_blocks_tensor,
            cu_total_splits_m_blocks_tensor,
            blocks_to_batch_idx_tensor,
        ) = [
            to_cute_tensor(t, assumed_align=4, leading_dim=0)
            for t in (
                num_splits_dynamic,
                tile_count_semaphore,
                virtual_batch_idx,
                num_nheads_in_l2,
                cu_total_m_blocks,
                cu_total_splits_m_blocks,
                blocks_to_batch_idx,
            )
        ]

        qv_tensor = to_cute_tensor(qv)
        gather_kv_indices_tensor = to_cute_tensor(gather_kv_indices)
        p_tensor = to_cute_tensor(p)
        row_max_tensor = to_cute_tensor(row_max)
        o_lo_tensor = to_cute_tensor(o_lo, assumed_align=o_align)

        if arch // 10 == 8:
            fa_fwd = FlashAttentionForwardSm80(
                dtype,
                head_dim,
                head_dim_v,
                qhead_per_kvhead,
                is_causal=causal,
                is_local=local,
                pack_gqa=config.pack_gqa,
                tile_m=config.tile_m,
                tile_n=config.tile_n,
                num_stages=1,
                num_threads=128,
                Q_in_regs=False,
                score_mod=score_mod,
                mask_mod=mask_mod,
                has_aux_tensors=aux_tensors is not None,
                q_subtile_factor=q_subtile_factor,
                kv_subtile_factor=kv_subtile_factor,
            )
        elif arch // 10 == 9:
            fa_fwd = FlashAttentionForwardSm90(
                dtype,
                head_dim,
                head_dim_v,
                qhead_per_kvhead,
                is_causal=causal,
                is_local=local,
                pack_gqa=config.pack_gqa,
                tile_m=config.tile_m,
                tile_n=config.tile_n,
                # One K/V stage at hdim 512 (shared memory).
                # FP8-KV casts into slot 0 of sK/sV behind one fp8 staging slot.
                num_stages=1 if max(head_dim, head_dim_v) > 256 or fp8_kv_dequant else 2,
                Q_in_regs=False,
                intra_wg_overlap=config.intra_wg_overlap,
                mma_pv_is_rs=config.mma_pv_is_rs,
                mask_mod=mask_mod,
                score_mod=score_mod,
                has_aux_tensors=aux_tensors is not None,
                q_subtile_factor=q_subtile_factor,
                paged_kv_non_tma=page_size not in [None, config.tile_n],
                is_split_kv=is_split_kv,
                registers=config.registers,
                fp8_kv_dequant=fp8_kv_dequant,
                compact_wide=compact_plan is not None,
            )
        elif arch // 10 in [10, 11]:
            if qv is not None:
                has_qk = q is not None
                if mla_1cta:
                    # 1CTA (tcgen05.mma.ws) MLA kernel; support and routing: config.mla_1cta_route
                    for feat, name in [
                        (p is not None, "P emission"),
                        (row_max is not None, "row_max emission"),
                        (local, "local attention"),
                    ]:
                        assert not feat, f"1CTA MLA kernel does not support {name}"
                    if sparse_kv:
                        assert gather_kv_indices.dtype == torch.int32, (
                            "gather_kv_indices must be int32"
                        )
                    if mla_1cta_kb64:
                        fa_fwd = FlashAttentionMLAForward1CtaKb64Sm100(
                            is_causal=causal,
                            qhead_per_kvhead=qhead_per_kvhead,
                            nheads_kv=num_head_kv,
                            hdim=head_dim,
                            hdimv=head_dim_v,
                            use_clc_scheduler=config.use_clc_scheduler,
                            has_qk=has_qk,
                            has_seqused_q=seqused_q is not None,
                            has_cu_seqlens_q=cu_seqlens_q is not None,
                            topk_length=gather_kv_length if sparse_kv else 0,
                            rescale_threshold=mla_fwd_rescale_threshold,
                            is_topk_gather=bool(sparse_kv),
                            is_split_kv=is_split_kv,
                            paged_kv_tma=paged_kv_tma,
                        )
                    else:
                        fa_fwd = FlashAttentionMLAForward1CtaSm100(
                            is_causal=causal,
                            # the REAL head count: sparse pads to the 64-row tile in-kernel
                            qhead_per_kvhead=qhead_per_kvhead,
                            nheads_kv=num_head_kv,
                            hdim=head_dim,
                            hdimv=head_dim_v,
                            use_clc_scheduler=config.use_clc_scheduler,
                            has_qk=has_qk,
                            pack_gqa=config.pack_gqa,
                            has_seqused_q=seqused_q is not None,
                            has_cu_seqlens_q=cu_seqlens_q is not None,
                            # picks the KV loader (TMA, or cp.async for partial-block pages)
                            page_size=page_size if page_table is not None else None,
                            is_split_kv=is_split_kv,
                            is_fp8=is_fp8,
                            is_topk_gather=sparse_kv,
                            topk_length=gather_kv_length if sparse_kv else 0,
                            rescale_threshold=mla_fwd_rescale_threshold,
                            s_ahead=config.s_ahead,
                        )
                else:
                    fa_fwd = FlashAttentionMLAForwardSm100(
                        is_causal=causal,
                        use_cpasync_load_KV=sparse_kv or (
                            page_table is not None and page_size != config.tile_n
                        ),
                        topk_length=gather_kv_length,
                        is_topk_gather=sparse_kv,
                        pack_gqa=config.pack_gqa,
                        qhead_per_kvhead=qhead_per_kvhead,
                        nheads_kv=num_head_kv,
                        has_seqused_q=seqused_q is not None,
                        has_cu_seqlens_q=cu_seqlens_q is not None,
                        disable_bitmask=disable_sparse_kv_bitmask,
                        has_qk=has_qk,
                        rescale_threshold=mla_fwd_rescale_threshold,
                        use_clc_scheduler=config.use_clc_scheduler,
                    )
            else:
                fwd_cls = FlashAttentionForwardSm100
                # SwapAB never runs block scales (config.SWAPAB.rejection).
                mxfp8_kwargs = (
                    dict(
                        qk_blockscaled=True, pv_blockscaled=pv_blockscaled,
                        pv_normalizer=pv_normalizer,
                    )
                    if qk_blockscaled
                    else {}
                )
                if use_swapab:
                    from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_decode_sm100 import FlashAttentionForwardSm100SwapAB
                    fwd_cls = FlashAttentionForwardSm100SwapAB
                elif batch_invariant:
                    mxfp8_kwargs = dict(mxfp8_kwargs, batch_invariant=True)
                fa_fwd = fwd_cls(
                    head_dim,
                    head_dim_v,
                    config=config,
                    qhead_per_kvhead=qhead_per_kvhead,
                    is_causal=causal,
                    is_local=local,
                    score_mod=score_mod,
                    mask_mod=mask_mod,
                    has_aux_tensors=aux_tensors is not None,
                    paged_kv_non_tma=not use_swapab and page_size not in [None, config.tile_n],
                    is_varlen_q=cu_seqlens_q is not None or seqused_q is not None,
                    q_subtile_factor=q_subtile_factor,
                    kv_subtile_factor=kv_subtile_factor,
                    seqlen_k_per_split=seqlen_k_per_split,
                    has_tile_count_semaphore=tile_count_semaphore is not None,
                    **mxfp8_kwargs,
                )
        elif arch // 10 == 12:
            # SM120 (Blackwell GeForce / DGX Spark): uses SM80 MMA with SM120 SMEM capacity
            fa_fwd = FlashAttentionForwardSm120(
                dtype,
                head_dim,
                head_dim_v,
                qhead_per_kvhead,
                is_causal=causal,
                is_local=local,
                pack_gqa=config.pack_gqa,
                tile_m=config.tile_m,
                tile_n=config.tile_n,
                num_stages=1,
                num_threads=128,
                Q_in_regs=False,
                score_mod=score_mod,
                mask_mod=mask_mod,
                has_aux_tensors=aux_tensors is not None,
                q_subtile_factor=q_subtile_factor,
                kv_subtile_factor=kv_subtile_factor,
            )
        else:
            raise ValueError(
                f"Unsupported compute capability: {arch}. Supported: 8.x, 9.x, 10.x, 11.x, 12.x"
            )
        # TODO: check @can_implement
        if qv is not None:
            _flash_attn_fwd.compile_cache[compile_key] = cute.compile(
                fa_fwd,
                q_tensor,
                qv_tensor,
                k_tensor,
                v_tensor,
                o_tensor,
                lse_tensor,
                softmax_scale,
                p_tensor,
                row_max_tensor,
                cu_seqlens_q_tensor,
                cu_seqlens_k_tensor,
                seqused_q_tensor,
                seqused_k_tensor,
                gather_kv_indices_tensor,
                page_table_tensor,
                descale_tensors_tensor,
                window_size_left,
                window_size_right,
                learnable_sink=learnable_sink_tensor,
                mOlo=o_lo_tensor,
                # Only the 2CTA kernel has mValue.
                **({} if mla_1cta else {"mValue": None}),
                stream=current_stream,
                options=_compile_options(fa_fwd.ptxas_options),
            )
        else:
            compile_args = [
                fa_fwd,
                q_tensor,
                k_tensor,
                v_tensor,
                o_tensor,
                lse_tensor,
                softmax_scale,
                cu_seqlens_q_tensor,
                cu_seqlens_k_tensor,
                seqused_q_tensor,
                seqused_k_tensor,
                page_table_tensor,
                window_size_left,
                window_size_right,
                learnable_sink_tensor,
            ]
            if arch // 10 in [9, 10, 11]:
                compile_args.append(descale_tensors_tensor)
            compile_args.extend([
                sparse_tensors,
                AuxData(cute_aux_tensors, aux_scalars),
            ])
            if arch // 10 in [10, 11]:
                compile_args.extend([
                    num_splits_dynamic_tensor,
                    tile_count_semaphore_tensor,
                    virtual_batch_idx_tensor,
                    num_nheads_in_l2_tensor,
                    cu_total_m_blocks_tensor,
                    cu_total_splits_m_blocks_tensor,
                    blocks_to_batch_idx_tensor,
                    max_seqlen_q,
                    tensormap_workspace_tensor,
                ])
                # The SwapAB kernel takes no block-scale operands; without MXFP8 they are None.
                if not use_swapab:
                    sf_tensors = [to_cute_tensor(t.view(torch.uint8)) if t is not None else None
                                  for t in sf_operands]
                    for t in sf_tensors:
                        if t is not None:
                            t.element_type = cutlass.Float8E8M0FNU
                    compile_args.extend(sf_tensors)
                    compile_args.append(to_cute_tensor(v_bf16) if v_bf16 is not None else None)
            elif arch // 10 in [8, 9, 12]:
                compile_args.extend([
                    cu_total_m_blocks_tensor,
                    cu_total_splits_m_blocks_tensor,
                ])
                if arch // 10 == 9:
                    compile_args.append(tensormap_workspace_tensor)
            compile_args.append(current_stream)
            _flash_attn_fwd.compile_cache[compile_key] = cute.compile(*compile_args, options="--enable-tvm-ffi")

    if not fake_mode:
        q_call, k_call, v_call, qv_call = [
            t.detach() if t is not None and t.requires_grad else t
            for t in (q, k, v, qv)
        ]
        if qk_blockscaled:
            q_call, k_call = q_call.view(torch.uint8), k_call.view(torch.uint8)
        if is_fp8:
            # need uint8 workaround until we pin torch >= 2.11.0 where fp8 export is supported
            q_call, k_call, v_call, qv_call = [
                t.view(torch.uint8) if t is not None else None
                for t in (q_call, k_call, v_call, qv_call)
            ]
        elif fp8_kv_dequant:
            k_call, v_call = k_call.view(torch.uint8), v_call.view(torch.uint8)
        descale_tensors = DescaleTensors(*descales) if has_descale else None
        if qv is not None:
            _flash_attn_fwd.compile_cache[compile_key](
                q_call,
                qv_call,
                k_call,
                v_call,
                (out.detach() if out.requires_grad else out) if not is_split_kv else out_partial,
                lse_partial_kernel if is_split_kv else lse,
                softmax_scale,
                p,
                row_max,
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_q,
                seqused_k,
                gather_kv_indices,
                page_table,
                descale_tensors,
                window_size_left,
                window_size_right,
                learnable_sink,
                o_lo,
                # Only the 2CTA kernel has mValue; a kernel loaded from the persistent JIT cache
                # takes every parameter, so the default cannot be left out there.
                *(() if mla_1cta else (None,)),
            )
        else:
            call_args = [
                q_call,
                k_call,
                v_call,
                (out.detach() if out.requires_grad else out) if not is_split_kv else out_partial,
                lse_partial if is_split_kv else lse,
                softmax_scale,
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_q,
                seqused_k,
                page_table,
                window_size_left,
                window_size_right,
                learnable_sink,
            ]
            if arch // 10 in [9, 10, 11]:
                call_args.append(descale_tensors)
            call_args.extend([
                (
                    normalized_block_sparse_tensors.mask_block_cnt,
                    normalized_block_sparse_tensors.mask_block_idx,
                    normalized_block_sparse_tensors.full_block_cnt,
                    normalized_block_sparse_tensors.full_block_idx,
                    normalized_block_sparse_tensors.cu_total_m_blocks,
                    normalized_block_sparse_tensors.cu_block_idx_offsets,
                    normalized_block_sparse_tensors.dq_write_order,
                    normalized_block_sparse_tensors.dq_write_order_full,
                )
                if normalized_block_sparse_tensors is not None
                else None,
                AuxData(
                    [compact_tasks, compact_total]
                    if compact_plan is not None
                    else aux_tensors,
                    aux_scalars,
                ),
            ])
            if arch // 10 in [10, 11]:
                call_args.extend([
                    num_splits_dynamic,
                    tile_count_semaphore,
                    virtual_batch_idx,
                    num_nheads_in_l2,
                    cu_total_m_blocks,
                    cu_total_splits_m_blocks,
                    blocks_to_batch_idx,
                    max_seqlen_q,
                    tensormap_workspace,
                ])
                if not use_swapab:
                    call_args.extend(t.view(torch.uint8) if t is not None else None for t in sf_operands)
                    call_args.append(v_bf16)
            elif arch // 10 in [8, 9, 12]:
                call_args.extend([
                    cu_total_m_blocks,
                    cu_total_splits_m_blocks,
                ])
                if arch // 10 == 9:
                    call_args.append(tensormap_workspace)
            _flash_attn_fwd.compile_cache[compile_key](*call_args)
    if is_split_kv:
        # Combine writes a seqlen-contiguous LSE. The MLA LSE is (..., s, h) contiguous, so
        # it goes through a seqlen-major staging buffer, copied back below (b*s*h floats).
        lse_combine = None
        if lse is not None:
            if qv is None:
                lse_combine = lse.transpose(-1, -2)
            else:
                lse_combine = torch.empty(
                    lse.transpose(-1, -2).shape, dtype=lse.dtype, device=lse.device
                ).transpose(-1, -2)
        _flash_attn_fwd_combine(
            out_partial,
            lse_partial.transpose(-1, -2),
            out,
            lse_combine,
            compact_token_cu[: q.shape[0] + 1]
            if compact_plan is not None
            else cu_seqlens_q,
            seqused_q,
            num_splits_dynamic_ptr=compact_token_splits[: q.shape[0]]
            if compact_plan is not None
            else num_splits_dynamic,
            virtual_batch_idx=virtual_batch_idx
            if (has_scheduler_metadata and compact_plan is None)
            else None,
            _arch=arch,
            per_token=compact_plan is not None,
        )
        if lse is not None and qv is not None:
            lse.copy_(lse_combine)
    return out, lse, p, row_max, o_lo


_flash_attn_fwd.compile_cache = get_jit_cache("fwd")


def make_fake_bwd_tensors(dtype, has_gqa, varlen_q, varlen_k, nheads_major=False):
    sym = cute.sym_int
    # divisibility in elements: assumed_align_bytes = divisibility * dtype.width // 8
    # For 16-byte align: fp16/bf16 → divisibility=8, float32 → divisibility=4
    div = 128 // dtype.width  # 8 for fp16/bf16
    # Shared sym_ints for dimensions that must match across tensors
    b, seqlen_q, seqlen_k, h_q, d, d_v = sym(), sym(), sym(), sym(), sym(), sym()
    topk = sym()
    h_kv = h_q if not has_gqa else sym()
    seqlen_q_rounded, seqlen_k_rounded = sym(), sym()
    seqlen_q_d_rounded, seqlen_k_d_rounded, seqlen_k_dv_rounded = sym(), sym(), sym()
    total_q, total_k, total_q_rounded, total_k_rounded = sym(), sym(), sym(), sym()
    total_q_d_rounded, total_k_d_rounded, total_k_dv_rounded = sym(), sym(), sym()
    b_seqlenq = (b, seqlen_q) if not varlen_q else (total_q,)
    b_seqlenk = (b, seqlen_k) if not varlen_k else (total_k,)
    mQ = fake_tensor(dtype, (*b_seqlenq, h_q, d), divisibility=div)
    mO = fake_tensor(dtype, (*b_seqlenq, h_q, d_v), divisibility=div)
    mdO = fake_tensor(dtype, (*b_seqlenq, h_q, d_v), divisibility=div)
    mK = fake_tensor(dtype, (*b_seqlenk, h_kv, d), divisibility=div)
    mV = fake_tensor(dtype, (*b_seqlenk, h_kv, d_v), divisibility=div)
    mdQ = fake_tensor(dtype, (*b_seqlenq, h_q, d), divisibility=div)
    mdK = fake_tensor(dtype, (*b_seqlenk, h_kv, d), divisibility=div)
    mdV = fake_tensor(dtype, (*b_seqlenk, h_kv, d_v), divisibility=div)

    sq    = seqlen_q         if not varlen_q else total_q
    sq_r  = seqlen_q_rounded if not varlen_q else total_q_rounded
    sq_dr = seqlen_q_d_rounded if not varlen_q else total_q_d_rounded

    def shape(*dims):
        batch = (b,) if not varlen_q else ()
        return (*batch, h_q, *dims) if not nheads_major else (*batch, *dims, h_q)

    mLSE     = fake_tensor(Float32, shape(sq),       divisibility=1)
    mLSElog2 = fake_tensor(Float32, shape(sq_r),     divisibility=4)
    mPdPsum  = fake_tensor(Float32, shape(sq_r),     divisibility=4)
    dQaccum  = fake_tensor(Float32, shape(sq_dr),    divisibility=4)
    mScaleP  = fake_tensor(Float32, shape(sq, topk), divisibility=4)

    if not has_gqa:
        mdKaccum, mdVaccum = None, None
    else:
        if not varlen_k:
            mdKaccum = fake_tensor(Float32, (b, h_kv, seqlen_k_rounded), divisibility=4)
            mdVaccum = fake_tensor(Float32, (b, h_kv, seqlen_k_dv_rounded), divisibility=4)
        else:
            mdKaccum = fake_tensor(Float32, (h_kv, total_k_rounded), divisibility=4)
            mdVaccum = fake_tensor(Float32, (h_kv, total_k_dv_rounded), divisibility=4)
    return mQ, mK, mV, mO, mdO, mdQ, mdK, mdV, mLSE, mLSElog2, mPdPsum, dQaccum, mdKaccum, mdVaccum, mScaleP


def _compile_bwd_preprocess(
    dtype,
    head_dim,
    head_dim_v,
    m_block_size,
    has_cuseqlens_q,
    has_seqused_q,
    has_dlse,
    has_dq_accum,
    has_scaleP,
    has_lse_log2,
    use_padded_offsets,
    nheads_major,
    pack_gqa,
    qhead_per_kvhead,
    nheads_kv,
    has_cu_total_m_blocks,
    hdim_multiple_of,
    has_o_lo=False,
):
    """Compile bwd preprocess kernel using cute fake tensors (no real GPU tensors needed)."""
    mQ, mK, mV, mO, mdO, mdQ, mdK, mdV, mLSE, mLSElog2, mPdPsum, mdQaccum, mdKaccum, mdVaccum, mScaleP = make_fake_bwd_tensors(
        dtype, has_gqa=True, varlen_q=has_cuseqlens_q, varlen_k=False, nheads_major=nheads_major,
    )
    batch = mQ.shape[0] if not has_cuseqlens_q else cute.sym_int()
    batchp1 = cute.sym_int()
    mCuSeqlensQ = fake_tensor(Int32, (batchp1,), divisibility=1) if has_cuseqlens_q else None
    mSequsedQ = fake_tensor(Int32, (batch,), divisibility=1) if has_seqused_q else None
    mdLSE = fake_tensor(Float32, mLSE.shape, divisibility=1) if has_dlse else None
    mLSElog2 = mLSElog2 if has_lse_log2 else None
    if pack_gqa == PackGQA.PACKED_ROW_OUTPUTS:
        # dPsum / LSElog2 are per KV head in packed row order: their own head and row symbols
        batch_dims = (mO.shape[0],) if not has_cuseqlens_q else ()
        mPdPsum = fake_tensor(Float32, (*batch_dims, cute.sym_int(), cute.sym_int()), divisibility=4)
        if has_lse_log2:
            mLSElog2 = fake_tensor(
                Float32, (*batch_dims, cute.sym_int(), cute.sym_int()), divisibility=4
            )
        mdQaccum = fake_tensor(Float32, (*batch_dims, cute.sym_int(), cute.sym_int()), divisibility=4)
    mdQaccum = mdQaccum if has_dq_accum else None
    mRowMax = fake_tensor(Float32, mScaleP.shape, divisibility=1) if has_scaleP else None
    mScaleP = fake_tensor(Float32, mScaleP.shape, divisibility=1) if has_scaleP else None
    softmax_scale = Float32(1.0)
    mCuTotalMBlocks = fake_tensor(Int32, (batchp1,), divisibility=1) if has_cu_total_m_blocks else None
    mOlo = fake_tensor(dtype, mO.shape, divisibility=128 // dtype.width) if has_o_lo else None
    fa_bwd_pre = FlashAttentionBackwardPreprocess(
        dtype, head_dim, head_dim_v, m_block_size,
        use_padded_offsets=use_padded_offsets,
        nheads_major=nheads_major,
        pack_gqa=pack_gqa,
        qhead_per_kvhead=qhead_per_kvhead,
        nheads_kv=nheads_kv,
        hdim_multiple_of=hdim_multiple_of,
    )
    return cute.compile(
        fa_bwd_pre, mO, mdO, mPdPsum, mLSE, mLSElog2, mdQaccum, mCuSeqlensQ, mSequsedQ, mdLSE,
        mRowMax, mScaleP, softmax_scale, mCuTotalMBlocks, mOlo,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _bwd_preprocess(
    out, dout, dpsum, lse, lse_log2, dq_accum,
    cu_seqlens_q, seqused_q, dlse,
    dtype, head_dim, head_dim_v, m_block_size,
    row_max=None,
    scale_p=None,
    use_padded_offsets=True,
    nheads_major=False,
    pack_gqa=PackGQA.OFF,
    qhead_per_kvhead=1,  # only used with pack_gqa
    nheads_kv=1,         # only used with pack_gqa
    softmax_scale=1.0,   # only used with scale_p
    cu_total_m_blocks=None,
    hdim_multiple_of=32,
    o_lo=None,
    *,
    fake_mode,
):
    """Backward preprocess: compute (o * dout).sum(dim=-1) - dLSE, lse * log2_e, and zero out dq_accum.

    If o_lo (the bf16 rounding residual of out) is given, dpsum is formed from out + o_lo.
    """
    if row_max is not None:
        assert scale_p is not None
        # scale_p (load-p) mode and lse_log2 (recompute-P) mode are mutually
        # exclusive kernel outputs; both presences are in the compile key.
        assert lse_log2 is None
    else:
        assert scale_p is None
    # SingleTileVarlenScheduler only with cu_seqlens_q; seqused_q alone keeps the dense
    # SingleTileScheduler, which ignores the batch-lookup table.
    if cu_seqlens_q is None:
        cu_total_m_blocks = None
    elif cu_total_m_blocks is None and cu_seqlens_q.shape[0] - 1 > BIN_BATCH_SEARCH_THRESH:
        cu_total_m_blocks, _ = _compute_tile_cumsum(
            cu_seqlens=cu_seqlens_q,
            seqused=seqused_q,
            tile_size=m_block_size,
            qhead_per_kvhead=qhead_per_kvhead,
            pack_gqa=pack_gqa != PackGQA.OFF,
        )
    compile_key = (
        dtype, head_dim, head_dim_v, m_block_size,
        cu_seqlens_q is not None,
        seqused_q is not None,
        dlse is not None,
        dq_accum is not None,
        row_max is not None,
        lse_log2 is not None,
        use_padded_offsets,
        nheads_major,
        pack_gqa,
        qhead_per_kvhead,
        nheads_kv,
        cu_total_m_blocks is not None,
        hdim_multiple_of,
        o_lo is not None,
    )
    if compile_key not in _bwd_preprocess.compile_cache:
        _bwd_preprocess.compile_cache[compile_key] = _compile_bwd_preprocess(*compile_key)
    if not fake_mode:
        _bwd_preprocess.compile_cache[compile_key](
            out, dout, dpsum, lse, lse_log2, dq_accum, cu_seqlens_q, seqused_q, dlse,
            row_max, scale_p, softmax_scale, cu_total_m_blocks, o_lo,
        )


_bwd_preprocess.compile_cache = get_jit_cache("bwd_pre")


def _compile_bwd_postprocess(
    dtype, hdim, block_size, num_threads, atom_layout, swap_ab,
    has_cuseqlens_q, has_seqused_q,
    use_2cta_instrs, cluster_size, arch,
    has_cu_total_m_blocks,
    learnable_sink_dtype,
    hdim_multiple_of,
    accum_order=None,
    pack_factor=1,
):
    """Compile bwd postprocess kernel using cute fake tensors."""
    mQ, mK, mV, mO, mdO, mdQ, mdK, mdV, mLSE, mLSElog2, mPdPsum, mdQaccum, mdKaccum, mdVaccum, mScaleP = make_fake_bwd_tensors(
        dtype, has_gqa=True, varlen_q=has_cuseqlens_q, varlen_k=False
    )
    batch = mQ.shape[0] if not has_cuseqlens_q else cute.sym_int()
    batchp1 = cute.sym_int()
    mCuSeqlensQ = fake_tensor(Int32, (batchp1,), divisibility=1) if has_cuseqlens_q else None
    mSeqUsedQ = fake_tensor(Int32, (batch,), divisibility=1) if has_seqused_q else None
    mCuTotalMBlocks = fake_tensor(Int32, (batchp1,), divisibility=1) if has_cu_total_m_blocks else None
    if pack_factor > 1:
        # dQaccum is per KV head (its own head symbol): (b, h_kv, rows*hd) dense, (h_kv, rows*hd)
        # varlen; dQ keeps its own shape
        accum_shape = (
            (mdQ.shape[0], cute.sym_int(), cute.sym_int())
            if not has_cuseqlens_q
            else (cute.sym_int(), cute.sym_int())
        )
        mdQaccum = fake_tensor(Float32, accum_shape, divisibility=4)
    sink_tensors = (
        LearnableSinkBwdTensors(
            mPdPsum,
            mLSE,
            fake_tensor(learnable_sink_dtype, (mQ.shape[-2],), divisibility=1),
            fake_tensor(learnable_sink_dtype, (mQ.shape[-2],), divisibility=1),
        )
        if learnable_sink_dtype is not None
        else None
    )
    fa_bwd_post = FlashAttentionBackwardPostprocess(
        dtype, hdim, arch, block_size, num_threads, atom_layout, swap_ab,
        use_2cta_instrs=use_2cta_instrs,
        cluster_size=cluster_size,
        hdim_multiple_of=hdim_multiple_of,
        accum_order=accum_order,
        pack_factor=pack_factor,
    )
    return cute.compile(
        fa_bwd_post, mdQaccum, mdQ, Float32(0.0), mCuSeqlensQ, mSeqUsedQ,
        sink_tensors,
        mCuTotalMBlocks,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _bwd_postprocess_convert(
    accum, output, scale,
    cu_seqlens, seqused,
    arch, dtype, hdim, block_size, num_threads,
    atom_layout, swap_ab,
    use_2cta_instrs=False, cluster_size=1,
    cu_total_m_blocks=None,
    sink_tensors=None,
    hdim_multiple_of=32,
    accum_order=None,
    pack_factor=1,
    *,
    fake_mode,
):
    """Backward postprocess: convert float32 accumulator to bf16/fp16 output."""
    # SingleTileVarlenScheduler only with cu_seqlens; seqused alone keeps the dense
    # SingleTileScheduler, which ignores the batch-lookup table.
    if cu_seqlens is None:
        cu_total_m_blocks = None
    elif cu_total_m_blocks is None and cu_seqlens.shape[0] - 1 > BIN_BATCH_SEARCH_THRESH:
        cu_total_m_blocks, _ = _compute_tile_cumsum(
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            tile_size=block_size,
        )
    compile_key = (
        dtype, hdim, block_size, num_threads, atom_layout, swap_ab,
        cu_seqlens is not None, seqused is not None,
        use_2cta_instrs, cluster_size, arch,
        cu_total_m_blocks is not None,
        (
            torch2cute_dtype_map[sink_tensors.sink.dtype]
            if sink_tensors is not None
            else None
        ),
        hdim_multiple_of,
        accum_order,
        pack_factor,
    )
    if compile_key not in _bwd_postprocess_convert.compile_cache:
        _bwd_postprocess_convert.compile_cache[compile_key] = _compile_bwd_postprocess(*compile_key)
    if not fake_mode:
        _bwd_postprocess_convert.compile_cache[compile_key](
            accum, output, scale, cu_seqlens, seqused,
            sink_tensors,
            cu_total_m_blocks,
        )


_bwd_postprocess_convert.compile_cache = get_jit_cache("bwd_post")


def _get_bwd_inputs(
    *,
    arch: int,
    device_index: int | None,
    block_sparse_tensors: BlockSparseTensorsTorch | None,
    V_in_regs: bool,
    **fields: int | bool | str,
) -> BwdHeuristicInputs:
    """Host facts and env knobs for select_bwd_config; never reads tensor data.

    The caller passes the dtype, head dims and counts, batch_size, token totals, host
    sequence bounds, and feature bits in **fields; block_sparse_tensors contributes its block
    sizes and spt.
    """
    block_size = block_sparse_tensors.block_size if block_sparse_tensors is not None else None
    inputs = BwdHeuristicInputs(
        **fields,
        device_arch=arch,
        use_block_sparsity=block_sparse_tensors is not None,
        sparse_block_size_q=block_size[0] if block_size is not None else None,
        sparse_block_size_kv=block_size[1] if block_size is not None else None,
        sparse_spt=block_sparse_tensors.spt if block_sparse_tensors is not None else None,
        requested_V_in_regs=V_in_regs,
        requested_tile_n=utils._get_bwd_tile_n_override(),
        requested_pack_gqa=utils._get_bwd_pack_gqa_override(),
        requested_head_loop=utils._get_bwd_head_loop_override(),
        disable_2cta=utils._get_disable_2cta_default(),
    )
    if bwd_selection_reads_num_sms(inputs):
        inputs = inputs._replace(num_sms=get_num_sms_for_selection(device_index, arch))
    return inputs


def _flash_attn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: float = 0.0,
    window_size_left: Optional[int] = None,
    window_size_right: Optional[int] = None,
    m_block_size: int = 64,
    n_block_size: int = 128,
    num_threads: int = 256,
    pack_gqa: bool = False,
    num_stages_Q: int = 2,
    num_stages_dO: int = 2,
    SdP_swapAB: bool = False,
    dKV_swapAB: bool = False,
    dQ_swapAB: bool = False,
    AtomLayoutMSdP: int = 2,
    AtomLayoutNdKV: int = 2,
    AtomLayoutMdQ: int = 2,
    V_in_regs: bool = False,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    deterministic: bool = False,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list[torch.Tensor]] = None,
    aux_scalars: Optional[tuple] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    dlse: Optional[torch.Tensor] = None,
    learnable_sink: Optional[torch.Tensor] = None,
    *,
    config: BwdConfig | None = None,
) -> Tuple[torch.Tensor, ...]:
    """Attention backward. ``config`` replaces the selected BwdConfig and is validated.

    The legacy tile, stage, MMA-layout, thread-count, and pack_gqa arguments are ignored:
    BwdConfig owns them. V_in_regs is the only one still read, as the SM90 request.
    """
    aux_scalars = tuple(aux_scalars) if aux_scalars else None
    fake_mode = is_fake_mode()
    arch = _get_device_arch()
    assert arch // 10 in [9, 10, 11, 12], "Unsupported compute capability. Supported: 9.x, 10.x, 11.x, 12.x"
    if block_sparse_tensors is not None:
        assert (
            cu_seqlens_q is None
            and cu_seqlens_k is None
            and seqused_q is None
            and seqused_k is None
        ), "Varlen backward with block sparsity is not yet supported"
    if learnable_sink is not None:
        assert arch // 10 in [9, 10, 11], "Learnable sink backward is supported on SM90 and SM100/SM110"
        assert lse is not None, "learnable_sink backward requires LSE"
    if q.numel() == 0 or k.numel() == 0:
        dq = torch.zeros_like(q) if dq is None else dq.zero_()
        dk = torch.zeros_like(k) if dk is None else dk.zero_()
        dv = torch.zeros_like(v) if dv is None else dv.zero_()
        if learnable_sink is None:
            return dq, dk, dv
        dsink = (
            dlse.sum(dim=(0, 2) if dlse.ndim == 3 else 1).to(learnable_sink.dtype)
            if dlse is not None
            else torch.zeros_like(learnable_sink)
        )
        return dq, dk, dv, dsink
    num_head, head_dim = q.shape[-2:]
    num_head_kv = k.shape[-2]
    head_dim_v = v.shape[-1]

    window_size = [window_size_left, window_size_right]
    causal, local, window_size_left, window_size_right = _resolve_causal_local_window(
        causal, window_size_left, window_size_right
    )

    if arch // 10 == 12:
        assert not (block_sparse_tensors is not None), "Block sparsity backward not supported on SM 12.0"
        assert score_mod is None and score_mod_bwd is None, "score_mod backward not supported on SM 12.0"
        assert mask_mod is None, "mask_mod backward not supported on SM 12.0"
        assert deterministic is False, "deterministic backward not supported on SM 12.0"
    if cu_seqlens_q is None:
        batch_size, seqlen_q = q.shape[:2]
        total_q = batch_size * seqlen_q
    else:
        batch_size = cu_seqlens_q.shape[0] - 1
        total_q = q.shape[0]
        seqlen_q = max_seqlen_q if max_seqlen_q is not None else total_q

    if cu_seqlens_k is None:
        batch_size, seqlen_k = k.shape[:2]
        total_k = batch_size * seqlen_k
    else:
        batch_size = cu_seqlens_k.shape[0] - 1
        total_k = k.shape[0]
        seqlen_k = max_seqlen_k if max_seqlen_k is not None else total_k
    window_size_left, window_size_right = _clamp_local_window(
        local, window_size_left, window_size_right,
        seqlen_q if cu_seqlens_q is None else total_q,
        seqlen_k if cu_seqlens_k is None else total_k,
    )

    def heuristic_seqlen(seqlen, total, has_host_bound):
        # The fold chooser wants the longest sequence. A bound given as a device tensor falls
        # back to the token total; a varlen call without max_seqlen only knows the total,
        # which as an upper bound refuses every causal fold, so it sees the mean.
        if torch.is_tensor(seqlen):
            return total
        if not has_host_bound:
            return max(1, math.ceil(total / max(batch_size, 1)))
        return seqlen

    inputs = _get_bwd_inputs(
        arch=arch, device_index=q.device.index, causal=causal, local=local,
        deterministic=deterministic, dtype=str(q.dtype), head_dim=head_dim,
        head_dim_v=head_dim_v, num_heads=num_head, num_heads_kv=num_head_kv, batch_size=batch_size,
        total_q=total_q, total_k=total_k,
        max_seqlen_q=heuristic_seqlen(
            seqlen_q, total_q, cu_seqlens_q is None or max_seqlen_q is not None
        ),
        max_seqlen_k=heuristic_seqlen(
            seqlen_k, total_k, cu_seqlens_k is None or max_seqlen_k is not None
        ),
        has_cu_seqlens=cu_seqlens_q is not None or cu_seqlens_k is not None,
        block_sparse_tensors=block_sparse_tensors, V_in_regs=V_in_regs,
        # The user's score_mod: softcap becomes a score_mod only below and still packs.
        has_score_mod=score_mod is not None, has_score_mod_bwd=score_mod_bwd is not None,
        has_softcap=softcap != 0.0, zero_softmax_scale=softmax_scale == 0.0,
        has_mask_mod=mask_mod is not None,
        has_learnable_sink=learnable_sink is not None,
    )
    if config is None:
        config = select_bwd_config(inputs)
    else:
        validate_bwd_config(config, inputs)
    tile_m, tile_n = config.tile_m, config.tile_n
    cluster_size = config.cluster_size
    q_subtile_factor = bwd_q_subtile_factor(config, inputs)
    kv_subtile_factor = config_kv_subtile_factor(config, inputs)
    # Storage order of the fp32 dQ and (GQA) dK / dV accumulate tiles: the kernel's choice
    # for this configuration, compiled into the postprocess that reads them.
    dQaccum_order, dKVaccum_order = (
        FlashAttentionBackwardSm100.accum_tile_orders(config.use_2cta_instrs, tile_n)
        if arch // 10 in [10, 11]
        else (None, None)
    )

    if arch // 10 in [10, 11]:
        # The SM100 kernel never reads the maxima; a device tensor here would only leak into
        # the host-side seqlen arithmetic (dQ semaphore sizing), so drop it.
        if cu_seqlens_q is not None and torch.is_tensor(max_seqlen_q):
            max_seqlen_q = None
            seqlen_q = total_q
        if cu_seqlens_k is not None and torch.is_tensor(max_seqlen_k):
            max_seqlen_k = None
            seqlen_k = total_k
    q, k, v, out, dout, lse, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, learnable_sink = [
        maybe_contiguous(t)
        for t in (
            q,
            k,
            v,
            out,
            dout,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            learnable_sink,
        )
    ]

    use_block_sparsity = block_sparse_tensors is not None
    seqlen_q_rounded = (seqlen_q + tile_m - 1) // tile_m * tile_m
    seqlen_k_rounded = (seqlen_k + tile_n - 1) // tile_n * tile_n
    num_n_blocks = seqlen_k_rounded // tile_n
    if cluster_size == 2 and num_n_blocks % cluster_size != 0:
        seqlen_k_rounded = seqlen_k_rounded + tile_n

    # The single-block specialization below only guards against TVM stride poisoning,
    # which is a host-side branch predicate that selects a kernel variant. When
    # max_seqlen is passed as a tensor (e.g. HF/TE varlen), seqlen_*_rounded are tensors,
    # so `seqlen_*_rounded // block == 1` would leak a tensor into the compile key. Its
    # pickle hash differs every call, forcing a recompile per step. Only specialize when
    # the seqlen is already a host scalar; tensor callers fall back to the multi-block
    # default, keeping the key stable with no device sync.
    single_q_block = (not torch.is_tensor(seqlen_q_rounded)) and (seqlen_q_rounded // tile_m == 1)
    single_k_block = (not torch.is_tensor(seqlen_k_rounded)) and (seqlen_k_rounded // tile_n == 1)

    if cu_seqlens_k is None:
        assert k.shape == (batch_size, seqlen_k, num_head_kv, head_dim)
        assert v.shape == (batch_size, seqlen_k, num_head_kv, head_dim_v)
    else:
        assert k.shape == (total_k, num_head_kv, head_dim)
        assert v.shape == (total_k, num_head_kv, head_dim_v)
        assert cu_seqlens_k.shape == (batch_size + 1,), (
            "cu_seqlens_k must have shape (batch_size + 1,)"
        )

    if cu_seqlens_q is not None:
        assert cu_seqlens_q.shape == (batch_size + 1,), (
            "cu_seqlens_q must have shape (batch_size + 1,)"
        )

        assert out.shape == (total_q, num_head, head_dim_v)
        assert dout.shape == (total_q, num_head, head_dim_v)
        assert lse.shape == (num_head, total_q), "lse must have shape (num_head, total_q)"
    else:
        assert out.shape == (batch_size, seqlen_q, num_head, head_dim_v)
        assert dout.shape == (batch_size, seqlen_q, num_head, head_dim_v)
        assert lse.shape == (batch_size, num_head, seqlen_q), (
            "lse must have shape (batch_size, num_head, seqlen_q)"
        )

    assert q.dtype in [torch.float16, torch.bfloat16], "inputs must be float16 or bfloat16"
    assert q.dtype == k.dtype == v.dtype == out.dtype == dout.dtype, (
        "inputs must have the same dtype"
    )
    for t in [cu_seqlens_q, cu_seqlens_k]:
        if t is not None:
            assert t.dtype == torch.int32, "cu_seqlens_q, cu_seqlens_k must be int32"
    assert lse.dtype == torch.float32, "lse must be float32"
    if dlse is not None:
        dlse = maybe_contiguous(dlse)
    if learnable_sink is not None:
        assert learnable_sink.shape == (num_head,)
        assert learnable_sink.dtype in _LEARNABLE_SINK_DTYPES, (
            "learnable_sink must be float16, bfloat16, or float32"
        )
    if not fake_mode:
        assert all(
            t is None or t.is_cuda
            for t in (q, k, v, out, dout, lse, cu_seqlens_q, cu_seqlens_k, learnable_sink)
        ), "inputs must be on CUDA device"
    assert num_head % num_head_kv == 0, "num_head must be divisible by num_head_kv"
    alignment = 16 // q.element_size()
    if arch // 10 != 12:
        _validate_head_dims(head_dim, head_dim_v, arch // 10, alignment)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    qhead_per_kvhead = num_head // num_head_kv
    # NOTE [bwd pack_gqa] (pack_gqa.py): BwdConfig.pack_factor query heads of a KV head share
    # the Q tile rows and, with BwdConfig.head_loop (hdim 256), one tile per KV head loops over
    # the remaining sub-groups in the CTA; the legacy pack_gqa argument stays ignored.
    bwd_pack_factor, bwd_head_loop = config.pack_factor, config.head_loop
    bwd_pack_gqa = bwd_pack_factor > 1
    
    if softcap != 0.0:
        assert score_mod is None and score_mod_bwd is None, (
            "softcap and score_mod/score_mod_bwd cannot be used together"
        )
        score_mod = utils.create_softcap_scoremod(softcap)
        score_mod_bwd = utils.create_softcap_scoremod_bwd(softcap)
    if score_mod is not None:
        assert score_mod_bwd is not None, "score_mod_bwd is required when score_mod is provided"
        if arch // 10 == 8:
            raise NotImplementedError("Custom user-provided score_mod is not supported on SM8x architectures.")

    device = q.device
    out_torch_dtype = q.dtype

    if dq is None:
        dq = torch.empty_like(q)
    else:
        _validate_tensor(dq, "dq", q.shape, out_torch_dtype, device)

    if dk is None:
        dk = torch.empty_like(k)
    else:
        _validate_tensor(dk, "dk", k.shape, out_torch_dtype, device)

    if dv is None:
        dv = torch.empty_like(v)
    else:
        _validate_tensor(dv, "dv", v.shape, out_torch_dtype, device)

    hdim_multiple_of = config.hdim_multiple_of
    head_dim_rounded = (head_dim + hdim_multiple_of - 1) // hdim_multiple_of * hdim_multiple_of

    # Per-head scratch (dq_accum, dpsum, lse_log2, dQ_semaphore): a pack stores it per scratch
    # head (num_head / pack_factor) with pack_factor rows per token (NOTE [bwd pack_gqa]).
    # dq_accum is the fp32 dQ accumulator of every architecture and head dim: 4 bytes per Q row
    # (rounded up to tile_m, plus one tile of slack per sequence when packed) per head per padded
    # head-dim element, 2 GiB for 32k tokens of 64 heads at hdim 256; the postprocess converts
    # it to dq.
    scratch_heads = num_head // bwd_pack_factor
    rows_per_token = bwd_pack_factor
    seqlen_q_rows_rounded = (
        (seqlen_q * rows_per_token + tile_m - 1) // tile_m * tile_m
    )
    if cu_seqlens_q is None:
        scratch_shape = (batch_size, scratch_heads, seqlen_q_rows_rounded)
    else:
        # one tile of slack per sequence (padded per-sequence offsets)
        total_q_rows_rounded_padded = (
            (total_q * rows_per_token + cu_seqlens_q.shape[0] * tile_m - 1)
            // tile_m * tile_m
        )
        scratch_shape = (scratch_heads, total_q_rows_rounded_padded)
    dq_accum = torch.empty(
        *scratch_shape[:-1], scratch_shape[-1] * head_dim_rounded,
        dtype=torch.float32, device=device,
    )
    dpsum = torch.empty(*scratch_shape, dtype=torch.float32, device=device)
    lse_log2 = torch.empty(*scratch_shape, dtype=torch.float32, device=device)

    # GQA (qhead_per_kvhead > 1) needs dK/dV accum+postprocess since multiple Q heads
    # accumulate into the same dK/dV. SM90 varlen_k with qhead_per_kvhead==1 now uses
    # ragged TMA tensors for direct store, so no longer needs accum+postprocess.
    dKV_postprocess = qhead_per_kvhead // bwd_pack_factor > 1 and not bwd_head_loop
    if dKV_postprocess:
        # Same rounding as the kernel's tile_hdimv and the postprocess (64 with dKV_swapAB on
        # SM90): the GQA epilogue reduces tile_n * tile_hdimv fp32 values per block.
        head_dim_v_rounded = (
            (head_dim_v + hdim_multiple_of - 1) // hdim_multiple_of * hdim_multiple_of
        )
        if cu_seqlens_k is None:
            dk_accum = torch.zeros(
                batch_size,
                num_head_kv,
                seqlen_k_rounded * head_dim_rounded,
                dtype=torch.float32,
                device=device,
            )
            dv_accum = torch.zeros(
                batch_size,
                num_head_kv,
                seqlen_k_rounded * head_dim_v_rounded,
                dtype=torch.float32,
                device=device,
            )
        else:
            cluster_tile_n = cluster_size * tile_n
            total_k_rounded_padded = (
                (total_k + cu_seqlens_k.shape[0] * cluster_tile_n - 1) // cluster_tile_n * cluster_tile_n
            )
            dk_accum = torch.zeros(
                num_head_kv,
                total_k_rounded_padded * head_dim_rounded,
                dtype=torch.float32,
                device=device,
            )
            dv_accum = torch.zeros(
                num_head_kv,
                total_k_rounded_padded * head_dim_v_rounded,
                dtype=torch.float32,
                device=device,
            )

    dtype = torch2cute_dtype_map[q.dtype]

    if deterministic:
        # one slot per (scratch head, m block of scratch rows)
        dQ_semaphore = torch.zeros(
            batch_size, scratch_heads, seqlen_q_rows_rounded // tile_m, cluster_size,
            dtype=torch.int32, device=device,
        )
    else:
        dQ_semaphore = None

    if deterministic and dKV_postprocess:
        dK_semaphore = torch.zeros(batch_size, num_head_kv, seqlen_k_rounded // tile_n, 2, dtype=torch.int32, device=device)
        dV_semaphore = torch.zeros(batch_size, num_head_kv, seqlen_k_rounded // tile_n, 2, dtype=torch.int32, device=device)
    else:
        dK_semaphore = None
        dV_semaphore = None

    # SingleTileVarlenScheduler batch-lookup aid, above BIN_BATCH_SEARCH_THRESH. The Q table
    # serves the preprocess and the dQ postprocess, which schedule by cu_seqlens_q only
    # (seqused_q alone keeps their dense scheduler, which ignores the table); the K table
    # serves the main kernel, which on SM100 schedules by cu_seqlens_k or seqused_k.
    cu_total_m_blocks_q = None
    cu_total_m_blocks_k = None
    if batch_size > BIN_BATCH_SEARCH_THRESH:
        if cu_seqlens_q is not None:
            cu_total_m_blocks_q, _ = _compute_tile_cumsum(
                cu_seqlens=cu_seqlens_q,
                seqused=seqused_q,
                tile_size=tile_m,
                qhead_per_kvhead=bwd_pack_factor,
                pack_gqa=bwd_pack_gqa,
            )
        if cu_seqlens_k is not None or seqused_k is not None:
            cu_total_m_blocks_k, _ = _compute_tile_cumsum(
                cu_seqlens=cu_seqlens_k,
                seqused=seqused_k,
                tile_size=tile_n,
                cluster_shape_m=cluster_size,
            )

    dsink = torch.empty_like(learnable_sink) if learnable_sink is not None else None

    # Preprocess kernel: compute (o * dout).sum(dim=-1) - dLSE, lse * log2_e, and zero out dq_accum.
    _bwd_preprocess(
        out, dout, dpsum, lse, lse_log2, dq_accum,
        cu_seqlens_q, seqused_q, dlse,
        dtype, head_dim, head_dim_v, tile_m,
        # NOTE [bwd pack_gqa]: packed views of the per-head O / dO / LSE; dPsum / LSElog2 /
        # dQaccum are per KV head in packed row order
        pack_gqa=PackGQA.PACKED_ROW_OUTPUTS if bwd_pack_gqa else PackGQA.OFF,
        qhead_per_kvhead=bwd_pack_factor,
        nheads_kv=num_head // bwd_pack_factor if bwd_pack_gqa else 1,
        cu_total_m_blocks=cu_total_m_blocks_q,
        fake_mode=fake_mode,
        hdim_multiple_of=hdim_multiple_of,
    )
    # Backward kernel: compute dk, dv, dq_accum.
    score_mod_hash = utils.hash_callable(score_mod) if score_mod else False
    score_mod_bwd_hash = utils.hash_callable(score_mod_bwd) if score_mod_bwd else False
    mask_mod_hash = utils.hash_callable(mask_mod) if mask_mod else False
    num_aux_tensors = len(aux_tensors) if aux_tensors else 0
    aux_tensor_metadata = get_aux_tensor_metadata(aux_tensors) if aux_tensors is not None else None
    aux_scalar_metadata = tuple(type(s) for s in aux_scalars) if aux_scalars is not None else None

    block_sparse_broadcast_pattern = None
    normalized_block_sparse_tensors = None
    if use_block_sparsity:
        (
            normalized_block_sparse_tensors,
            block_sparse_broadcast_pattern,
        ) = normalize_block_sparse_config_bwd(
            block_sparse_tensors,
            batch_size=batch_size,
            num_head=num_head,
            seqlen_q=seqlen_q,
            seqlen_k=seqlen_k,
            block_size=(tile_m, tile_n),
            q_subtile_factor=q_subtile_factor,
            kv_subtile_factor=kv_subtile_factor,
        )
        if deterministic:
            if normalized_block_sparse_tensors.dq_write_order is None:
                raise ValueError(
                    "deterministic block-sparse backward requires dq_write_order in block_sparse_tensors"
                )
            if (
                normalized_block_sparse_tensors.full_block_cnt is not None
                and normalized_block_sparse_tensors.dq_write_order_full is None
            ):
                raise ValueError(
                    "deterministic block-sparse backward requires dq_write_order_full when full blocks are present"
                )
            if normalized_block_sparse_tensors.spt is None:
                raise ValueError(
                    "deterministic block-sparse backward requires block_sparse_tensors.spt "
                    "to match dq_write_order direction"
                )
    # Everything that selects codegen comes from the config or the problem facts below.
    compile_key = (
        arch,
        dtype,
        head_dim,
        head_dim_v,
        qhead_per_kvhead,
        causal,
        window_size_left is not None,
        window_size_right is not None,
        config,
        q_subtile_factor,
        kv_subtile_factor,
        deterministic,
        score_mod_hash,
        score_mod_bwd_hash,
        mask_mod_hash,
        num_aux_tensors,
        aux_tensor_metadata,
        aux_scalar_metadata,
        use_block_sparsity,
        block_sparse_broadcast_pattern,
        cu_seqlens_q is None,
        cu_seqlens_k is None,
        seqused_q is None,
        seqused_k is None,
        get_broadcast_dims(q),
        get_broadcast_dims(k),
        get_broadcast_dims(v),
        get_broadcast_dims(dout),
        # Prevent TVM stride poisoning when only one block is present.
        single_q_block,
        single_k_block,
        cu_total_m_blocks_k is not None,
    )

    # Bound ragged TMA loads with per-CTA descriptors: K/V on SM90 and SM100, and Q/dO
    # on SM100. Each descriptor needs one 128-byte slot per CTA.
    bwd_tensormap_workspace = None
    if (
        arch // 10 in [9, 10, 11]
        and (
            cu_seqlens_k is not None
            or seqused_k is not None
            or (arch // 10 in [10, 11] and (cu_seqlens_q is not None or seqused_q is not None))
        )
    ):
        # The schedulers pad every batch by up to one (cluster) tile: grid_x = (rows + batch *
        # (c * tile_n - 1)) // tile_n <= rows // tile_n + 2 * batch for c <= 2; the 2-CTA kernels
        # launch two CTAs per tile.
        n_blocks_bound = total_k // tile_n + 2 * batch_size + 1
        n_ctas = (
            max(n_blocks_bound * num_head * 2, 2 * get_num_sms_for_selection(device.index, arch)) + 8
        )
        n_desc = 2 if arch // 10 == 9 else (
            (3 if cu_seqlens_k is not None or seqused_k is not None else 0)
            + (4 if cu_seqlens_q is not None or seqused_q is not None else 0)
        )
        bwd_tensormap_workspace = torch.empty((n_ctas, n_desc, 16), dtype=torch.int64, device=device)
    compile_key = compile_key + (bwd_tensormap_workspace is not None,)
    compiled_bwd = _flash_attn_bwd.compile_cache.get(compile_key)
    if compiled_bwd is None:
        current_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        cute_aux_tensors = (
            [to_cute_aux_tensor(buf) for buf in aux_tensors]
            if aux_tensors is not None
            else None
        )
        q_tensor, k_tensor, v_tensor, do_tensor, dk_tensor, dv_tensor = [
            to_cute_tensor(t) for t in (q, k, v, dout, dk, dv)
        ]
        lse_log2_tensor, dpsum_tensor, dq_accum_tensor = [
            to_cute_tensor(t) for t in (lse_log2, dpsum, dq_accum)
        ]
        if dKV_postprocess:
            dk_accum_tensor, dv_accum_tensor = [
                to_cute_tensor(t) for t in (dk_accum, dv_accum)
            ]
        cu_seqlens_q_tensor, cu_seqlens_k_tensor, seqused_q_tensor, seqused_k_tensor, cu_total_m_blocks_k_tensor = [
            to_cute_tensor(t, assumed_align=4) if t is not None else None
            for t in (cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cu_total_m_blocks_k)
        ]
        dQ_semaphore_tensor, dK_semaphore_tensor, dV_semaphore_tensor = [
            utils.convert_from_dlpack_leading_static(t.detach(), leading_dim=3, alignment=4, stride_order=t.dim_order())
            if t is not None else None
            for t in (dQ_semaphore, dK_semaphore, dV_semaphore)
        ]
        if arch // 10 in [8, 12]:
            flash_bwd_obj_cls = FlashAttentionBackwardSm120 if arch // 10 == 12 else FlashAttentionBackwardSm80
            fa_bwd_obj = flash_bwd_obj_cls(
                dtype,
                head_dim,
                head_dim_v,
                qhead_per_kvhead,
                tile_m,
                tile_n,
                config.num_stages_Q,
                config.num_stages_dO,
                config.num_threads,
                config.pack_gqa,
                causal,
                local,
                config.SdP_swapAB,
                config.dKV_swapAB,
                config.dQ_swapAB,
                config.AtomLayoutMSdP,
                config.AtomLayoutNdKV,
                config.AtomLayoutMdQ,
                V_in_regs=config.V_in_regs,
                score_mod=score_mod,
                score_mod_bwd=score_mod_bwd,
            )
        elif arch // 10 == 9:
            fa_bwd_obj = FlashAttentionBackwardSm90(
                dtype,
                head_dim,
                head_dim_v,
                qhead_per_kvhead,
                causal,
                is_local=local,
                deterministic=deterministic,
                tile_m=tile_m,
                tile_n=tile_n,
                Q_stage=config.num_stages_Q,
                dO_stage=config.num_stages_dO,
                PdS_stage=config.num_stages_PdS,
                SdP_swapAB=config.SdP_swapAB,
                dKV_swapAB=config.dKV_swapAB,
                hdim_multiple_of=hdim_multiple_of,
                dQ_swapAB=config.dQ_swapAB,
                AtomLayoutMSdP=config.AtomLayoutMSdP,
                AtomLayoutNdKV=config.AtomLayoutNdKV,
                AtomLayoutMdQ=config.AtomLayoutMdQ,
                num_threads=config.num_threads,
                V_in_regs=config.V_in_regs,
                score_mod=score_mod,
                score_mod_bwd=score_mod_bwd,
                mask_mod=mask_mod,
                has_aux_tensors=aux_tensors is not None,
                q_subtile_factor=q_subtile_factor,
                dQ_single_wg=config.dQ_single_wg,
                spt=config.spt,
                registers=config.registers,
            )
        else:
            fa_bwd_obj = FlashAttentionBackwardSm100(
                head_dim,
                head_dim_v,
                is_causal=causal,
                is_local=local,
                qhead_per_kvhead=qhead_per_kvhead,
                tile_m=tile_m,
                tile_n=tile_n,
                cluster_size=cluster_size,
                use_2cta_instrs=config.use_2cta_instrs,
                deterministic=deterministic,
                spt=config.spt,
                score_mod=score_mod,
                score_mod_bwd=score_mod_bwd,
                mask_mod=mask_mod,
                has_aux_tensors=aux_tensors is not None,
                q_subtile_factor=q_subtile_factor,
                kv_subtile_factor=kv_subtile_factor,
                pack_factor=config.pack_factor,
                head_loop=config.head_loop,
                registers=config.registers,
                Q_stage=config.num_stages_Q,
                dO_stage=config.num_stages_dO,
                fold_LSE_dPsum=config.fold_LSE_dPsum,
            )

        # Block sparse tensors for backward use Q-direction indexing (transposed from forward).
        sparse_tensors_compile = None
        if normalized_block_sparse_tensors is not None:
            sparse_tensors_compile = to_cute_block_sparse_tensors(normalized_block_sparse_tensors)

        compile_args = [
            fa_bwd_obj,
            q_tensor,
            k_tensor,
            v_tensor,
            do_tensor,
            lse_log2_tensor,
            dpsum_tensor,
            dq_accum_tensor,
            dk_tensor if not dKV_postprocess else dk_accum_tensor,
            dv_tensor if not dKV_postprocess else dv_accum_tensor,
            softmax_scale,
            cu_seqlens_q_tensor,
            cu_seqlens_k_tensor,
            seqused_q_tensor,
            seqused_k_tensor,
            window_size_left,
            window_size_right,
            dQ_semaphore_tensor,
            dK_semaphore_tensor,
            dV_semaphore_tensor,
            AuxData(cute_aux_tensors, aux_scalars),
            sparse_tensors_compile,
            cu_total_m_blocks_k_tensor,
        ]
        if arch // 10 in [9, 10, 11]:
            compile_args.append(
                to_cute_tensor(bwd_tensormap_workspace, assumed_align=128, leading_dim=2)
                if bwd_tensormap_workspace is not None
                else None
            )
        compile_args.append(current_stream)

        # TODO: check @can_implement
        compiled_bwd = cute.compile(*compile_args, options="--enable-tvm-ffi")
        _flash_attn_bwd.compile_cache[compile_key] = compiled_bwd
    if not fake_mode:
        call_args = [
            q.detach(),
            k.detach(),
            v.detach(),
            dout,
            lse_log2,
            dpsum,
            dq_accum,
            dk if not dKV_postprocess else dk_accum,
            dv if not dKV_postprocess else dv_accum,
            softmax_scale,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            window_size_left,
            window_size_right,
            dQ_semaphore,
            dK_semaphore,
            dV_semaphore,
            AuxData(aux_tensors, aux_scalars),
            (
                normalized_block_sparse_tensors.mask_block_cnt,
                normalized_block_sparse_tensors.mask_block_idx,
                normalized_block_sparse_tensors.full_block_cnt,
                normalized_block_sparse_tensors.full_block_idx,
                normalized_block_sparse_tensors.cu_total_m_blocks,
                normalized_block_sparse_tensors.cu_block_idx_offsets,
                normalized_block_sparse_tensors.dq_write_order,
                normalized_block_sparse_tensors.dq_write_order_full,
            )
            if normalized_block_sparse_tensors is not None
            else None,
            cu_total_m_blocks_k,
        ]
        if arch // 10 in [9, 10, 11]:
            call_args.append(bwd_tensormap_workspace)
        compiled_bwd(*call_args)
    # Postprocess: convert dq_accum from float32 to dq in bf16/fp16
    if arch // 10 == 9:
        # dQ postprocess: match main kernel's MMA WG count, unless dQ_single_wg
        num_threads_post_dQ = 128 if config.dQ_single_wg else config.num_wg * 128
        num_threads_post_dKV = config.num_wg * 128
    else:
        num_threads_post_dQ = 128
        num_threads_post_dKV = 128

    _bwd_postprocess_convert(
        dq_accum, dq, softmax_scale,
        cu_seqlens_q, seqused_q,
        arch, dtype, head_dim, tile_m, num_threads_post_dQ,
        config.AtomLayoutMdQ, config.dQ_swapAB,
        use_2cta_instrs=config.use_2cta_instrs, cluster_size=1,
        accum_order=dQaccum_order,
        cu_total_m_blocks=cu_total_m_blocks_q,
        sink_tensors=(
            LearnableSinkBwdTensors(dpsum, lse, learnable_sink, dsink)
            if learnable_sink is not None
            else None
        ),
        fake_mode=fake_mode,
        hdim_multiple_of=hdim_multiple_of,
        pack_factor=bwd_pack_factor,
    )

    if dKV_postprocess:
        # Postprocess: convert dk_accum from float32 to dk in bf16/fp16
        _bwd_postprocess_convert(
            dk_accum, dk, softmax_scale,
            cu_seqlens_k, seqused_k,
            arch, dtype, head_dim, tile_n, num_threads_post_dKV,
            config.AtomLayoutNdKV, config.dKV_swapAB,
            cluster_size=cluster_size,
            cu_total_m_blocks=cu_total_m_blocks_k if cluster_size == 1 else None,
            fake_mode=fake_mode,
            hdim_multiple_of=hdim_multiple_of,
            accum_order=dKVaccum_order,
        )
        # Postprocess: convert dv_accum from float32 to dv in bf16/fp16
        _bwd_postprocess_convert(
            dv_accum, dv, 1.0,
            cu_seqlens_k, seqused_k,
            arch, dtype, head_dim_v, tile_n, num_threads_post_dKV,
            config.AtomLayoutNdKV, config.dKV_swapAB,
            cluster_size=cluster_size,
            cu_total_m_blocks=cu_total_m_blocks_k if cluster_size == 1 else None,
            fake_mode=fake_mode,
            hdim_multiple_of=hdim_multiple_of,
            accum_order=dKVaccum_order,
        )

    return (dq, dk, dv) if learnable_sink is None else (dq, dk, dv, dsink)


_flash_attn_bwd.compile_cache = get_jit_cache("bwd")


def _bwd_dsink_reduce(
    dpsum: torch.Tensor, lse: torch.Tensor, learnable_sink: torch.Tensor
) -> torch.Tensor:
    """dsink for backward passes with head-minor (…, nheads) dpsum/lse and no postprocess kernel."""
    nheads = learnable_sink.shape[0]
    dpsum, lse = dpsum.reshape(-1, nheads), lse.reshape(-1, nheads)
    dsink = torch.empty_like(learnable_sink)
    compile_key = torch2cute_dtype_map[learnable_sink.dtype]
    if compile_key not in _bwd_dsink_reduce.compile_cache:
        sink_tensor, dsink_tensor = [
            to_cute_tensor(t, assumed_align=4, leading_dim=0) for t in (learnable_sink, dsink)
        ]
        _bwd_dsink_reduce.compile_cache[compile_key] = cute.compile(
            DSinkReduceKernel(),
            to_cute_tensor(dpsum),
            to_cute_tensor(lse),
            sink_tensor,
            dsink_tensor,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    if not is_fake_mode():
        _bwd_dsink_reduce.compile_cache[compile_key](dpsum, lse, learnable_sink, dsink)
    return dsink


_bwd_dsink_reduce.compile_cache = get_jit_cache("bwd_dsink")


def _flash_attn_bwd_sparse_mla(
    q: Optional[torch.Tensor],
    k: Optional[torch.Tensor],
    v: torch.Tensor,
    qv: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    p: Optional[torch.Tensor],
    row_max: Optional[torch.Tensor],
    gather_kv_indices: torch.Tensor,
    learnable_sink: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    m_block_size: int = 128,
    n_block_size: int = 64,
    num_threads: int = 256,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    deterministic: bool = False,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
    dqv: Optional[torch.Tensor] = None,
    recompute_p: bool = False,
    token_chunk: Optional[int] = None,
    o_lo: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    fake_mode = is_fake_mode()
    arch = _get_device_arch()
    assert arch // 10 in [10, 11], "Unsupported compute capability. Supported: 10.x, 11.x"
    assert gather_kv_indices is not None, "require gather kv indices for backward"
    if recompute_p:
        assert p is None and row_max is None, (
            "recompute_p mode reconstructs P in-kernel; p/row_max must not be passed"
        )
    else:
        assert p is not None and row_max is not None

    q_shape = q.shape if q is not None else qv.shape
    nheads, head_dim = q_shape[-2:]
    nheads_kv, head_dim_v = v.shape[-2:]
    qhead_per_kvhead = nheads // nheads_kv
    gather_kv_length = gather_kv_indices.shape[-1]
    assert nheads_kv == 1, "sparse MLA bwd: MQA only"
    # Backward head padding: see pack_gqa.qheads_first_tma_view. The kernel takes the real
    # count; the interface needs the tile width for the dPsum/scaleP buffers.
    qhead_tile = sparse_mla_qhead_tile(qhead_per_kvhead, min_tile=64)
    pad_qheads = qhead_tile != qhead_per_kvhead
    # 64-row recompute-P tiles (1..64 heads): the main kernel also computes and scatters dK_rope
    # (AI/SPARSE_MLA_64H.md).
    fuse_dk_rope = recompute_p and q is not None and k is not None and qhead_tile == 64
    assert gather_kv_length % 128 == 0, f"sparse MLA bwd: {gather_kv_length=} must be divisible by 128"
    assert deterministic is False, "sparse MLA bwd: deterministic mode not yet supported"
    assert seqused_q is None and seqused_k is None, "sparse MLA bwd: seqused_q,k not yet supported"

    if softmax_scale is None:
        softmax_scale = (
            1.0 / math.sqrt(head_dim) if qv is None or q is None
            else 1.0 / math.sqrt(head_dim + head_dim_v)
        )

    q, k, v, qv, out, dout, lse, p, row_max, o_lo = [
        maybe_contiguous(t)
        for t in (q, k, v, qv, out, dout, lse, p, row_max, o_lo)
    ]
    if o_lo is not None:
        _validate_tensor(o_lo, "o_lo", out.shape, out.dtype, v.device)
    gather_kv_indices, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, learnable_sink = [
        maybe_contiguous(t)
        for t in (gather_kv_indices, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, learnable_sink)
    ]
    device = v.device

    varlen_q = cu_seqlens_q is not None or seqused_q is not None
    if cu_seqlens_q is None:
        batch_size, seqlen_q = q_shape[:2]
        total_q = batch_size * seqlen_q
        p_shape = (batch_size, seqlen_q, nheads, gather_kv_length)
    else:
        batch_size = cu_seqlens_q.shape[0] - 1
        total_q = q_shape[0]
        seqlen_q = max_seqlen_q if max_seqlen_q is not None else total_q
        p_shape = (total_q, nheads, gather_kv_length)

    varlen_k = cu_seqlens_k is not None or seqused_k is not None
    if cu_seqlens_k is None:
        batch_size, seqlen_k = v.shape[:2]
        total_k = batch_size * seqlen_k
    else:
        batch_size = cu_seqlens_k.shape[0] - 1
        total_k = v.shape[0]
        seqlen_k = max_seqlen_k if max_seqlen_k is not None else total_k
    if not varlen_k:
        min_seqlen_k = seqlen_k 

    assert varlen_q == varlen_k, "sparse MLA bwd: either q and k are both varlen or not"

    # always use kv bitmask by default (handles -1 sentinel)
    disable_sparse_kv_bitmask = False
    # if min_seqlen_k is None or causal:
    #     disable_sparse_kv_bitmask = False
    # else:
    #     disable_sparse_kv_bitmask = min_seqlen_k >= gather_kv_length

    prealloc_dq = dq is not None
    prealloc_dk = dk is not None
    prealloc_dqv = dqv is not None
    prealloc_dv = dv is not None
    if not prealloc_dq and q is not None:
        dq = torch.empty_like(q)
    if not prealloc_dk and k is not None:
        dk = torch.zeros_like(k, dtype=torch.float32)
    if not prealloc_dv:
        dv = torch.zeros_like(v, dtype=torch.float32)
    if not prealloc_dqv:
        dqv = torch.empty_like(qv)
    bwd_chunk = token_chunk if token_chunk is not None else 0
    n_tokens = total_q if varlen_q else seqlen_q
    # Chunking slices the token axis; non-varlen slices stay contiguous only for batch 1.
    can_chunk = (
        bwd_chunk > 0
        and (varlen_q or batch_size == 1)
        and n_tokens > bwd_chunk
    )
    if bwd_chunk > 0 and not can_chunk and n_tokens > bwd_chunk:
        warnings.warn(
            "gather_bwd_token_chunk requires varlen or batch_size == 1; "
            "running the sparse MLA backward unchunked (full-size dS).",
            stacklevel=2,
        )
    # ds is a backward-local transient (in recompute_p mode no saved p exists
    # at all); when chunking it is sized to one token chunk and reused.
    ds_tokens = bwd_chunk if can_chunk else n_tokens
    if cu_seqlens_q is None:
        ds = torch.empty(
            batch_size, ds_tokens, nheads, gather_kv_length,
            dtype=dout.dtype, device=device,
        )
    else:
        ds = torch.empty(
            ds_tokens, nheads, gather_kv_length, dtype=dout.dtype, device=device,
        )

    device = v.device
    dtype = v.dtype
    # The dK kernel is bf16-only (flash_bwd_mla_dk_sm100.ab_dtype); fail before launching
    # the preprocess and main backward instead of mid-way through.
    assert k is None or dtype == torch.bfloat16, "sparse MLA dK requires bfloat16"
    if q is not None:
        _validate_tensor(dq, "dq", q.shape, dtype, device)
    if k is not None:
        _validate_tensor(dk, "dk", k.shape, torch.float32, device)
    _validate_tensor(dv, "dv", v.shape, torch.float32, device)
    _validate_tensor(dqv, "dqv", qv.shape, dtype, device)
    if p is not None:
        _validate_tensor(p, "p", p_shape, dtype, device)

    # Finite tile-width padding: see pack_gqa.qheads_first_tma_view.
    heads_shape = (batch_size, seqlen_q) if cu_seqlens_q is None else (total_q,)
    alloc = torch.zeros if pad_qheads else torch.empty
    dpsum = alloc(*heads_shape, qhead_tile, dtype=torch.float32, device=device)
    if recompute_p:
        scale_p = None
        # lse in log2 units (from the preprocess) to recompute P = exp2(scale_log2*S - lse_log2).
        # Padded head columns hold +inf: S = 0 there, so P = 0 exactly (garbage could be NaN).
        lse_log2 = torch.full_like(dpsum, float("inf")) if pad_qheads else torch.empty_like(dpsum)
    else:
        scale_p = alloc(*row_max.shape[:-1], qhead_tile, dtype=torch.float32, device=device)
        lse_log2 = None

    dtype = torch2cute_dtype_map[dout.dtype]

    # The main bwd kernel only consumes q/k/lse_log2 when recomputing P.
    q_kernel = q if recompute_p else None
    k_kernel = k if recompute_p else None

    # Preprocess kernel: compute (o * dout).sum(dim=-1), and scale_p (default
    # mode) or lse_log2 (recompute_p mode).
    # Padded counts use trivial packing: not all head counts divide the 128-row tile.
    # Non-power-of-two tiles (e.g. 48 rows for 24 heads) produced incorrect dpsum.
    _bwd_preprocess(
        out, dout, dpsum[..., :nheads], lse,
        lse_log2[..., :nheads] if lse_log2 is not None else None, None,
        cu_seqlens_q, seqused_q, None,
        dtype, head_dim, head_dim_v, m_block_size,
        row_max=row_max,
        scale_p=scale_p[..., :nheads] if scale_p is not None else None,
        use_padded_offsets=False,
        nheads_major=True,
        pack_gqa=PackGQA.PER_QHEAD_OUTPUTS,
        qhead_per_kvhead=1 if pad_qheads else qhead_per_kvhead,
        nheads_kv=nheads if pad_qheads else nheads_kv,
        softmax_scale=softmax_scale,
        o_lo=o_lo,
        fake_mode=fake_mode,
    )

    compile_key = (
        dtype,
        head_dim,
        head_dim_v,
        qhead_per_kvhead,
        causal,
        cu_seqlens_q is None,
        cu_seqlens_k is None,
        seqused_q is None,
        seqused_k is None,
        q is not None,
        gather_kv_length,
        disable_sparse_kv_bitmask,
        recompute_p,
    )

    if compile_key not in _flash_attn_bwd_sparse_mla.compile_cache:
        current_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        (
            cu_seqlens_q_tensor,
            cu_seqlens_k_tensor,
            seqused_q_tensor,
            seqused_k_tensor,
        ) = [
            to_cute_tensor(t, assumed_align=4, leading_dim=0)
            for t in (cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k)
        ]
        (
            v_tensor,
            qv_tensor,
            do_tensor,
            p_tensor,
            scale_p_tensor,
            dpsum_tensor,
            ds_tensor,
            dv_tensor,
            gather_kv_indices_tensor,
            q_tensor,
            k_tensor,
            lse_log2_tensor,
            dk_tensor,
         ) = [
            to_cute_tensor(t)
            for t in (v, qv, dout, p, scale_p, dpsum, ds, dv, gather_kv_indices, q_kernel, k_kernel, lse_log2,
                      dk if fuse_dk_rope else None)
        ]

        fa_bwd_obj = FlashAttentionSparseMLABackwardSm100(
            is_causal=causal,
            topk_length=gather_kv_length,
            qhead_per_kvhead=qhead_per_kvhead,
            nheads_kv=nheads_kv,
            has_seqused_q=seqused_q is not None,
            disable_bitmask=disable_sparse_kv_bitmask,
            recompute_P=recompute_p,
        )
        fa_bwd_kernel = cute.compile(
            fa_bwd_obj,
            do_tensor,
            v_tensor,
            qv_tensor,
            p_tensor,
            dv_tensor,
            ds_tensor,
            gather_kv_indices_tensor,
            softmax_scale,
            scale_p_tensor,
            dpsum_tensor,
            q_tensor,
            k_tensor,
            lse_log2_tensor,
            dk_tensor,
            cu_seqlens_q_tensor,
            cu_seqlens_k_tensor,
            seqused_q_tensor,
            seqused_k_tensor,
            current_stream,
            options=_compile_options(FlashAttentionSparseMLABackwardSm100.ptxas_options),
        )
        _flash_attn_bwd_sparse_mla.compile_cache[compile_key] = fa_bwd_kernel

    main_bwd_kernel = _flash_attn_bwd_sparse_mla.compile_cache[compile_key]
    v_sq = v.squeeze(-2)
    k_sq = k.squeeze(-2) if k is not None else None
    dk_sq = dk.squeeze(-2) if k is not None else None

    if can_chunk:
        token_ranges = [(i, min(i + bwd_chunk, n_tokens)) for i in range(0, n_tokens, bwd_chunk)]
    else:
        token_ranges = [(0, n_tokens)]

    for tok0, tok1 in token_ranges:
        if can_chunk:
            sl = (slice(tok0, tok1),) if varlen_q else (slice(None), slice(tok0, tok1))
            dout_c, qv_c, dpsum_c, idx_c = dout[sl], qv[sl], dpsum[sl], gather_kv_indices[sl]
            q_c = q[sl] if q is not None else None
            dq_c = dq[sl] if dq is not None else None
            dqv_c = dqv[sl]
            ds_c = ds[: tok1 - tok0] if varlen_q else ds[:, : tok1 - tok0]
            p_c = p[sl] if p is not None else None
            scale_p_c = scale_p[sl] if scale_p is not None else None
            lse_log2_c = lse_log2[sl] if lse_log2 is not None else None
            # chunk-local query offsets; keys/values keep the original cu_seqlens_k
            cu_seqlens_q_c = (
                (cu_seqlens_q - tok0).clamp_(0, tok1 - tok0)
                if cu_seqlens_q is not None else None
            )
        else:
            dout_c, qv_c, dpsum_c, idx_c = dout, qv, dpsum, gather_kv_indices
            q_c, dq_c, dqv_c, ds_c = q, dq, dqv, ds
            p_c, scale_p_c, lse_log2_c = p, scale_p, lse_log2
            cu_seqlens_q_c = cu_seqlens_q

        # Main-kernel K/V view. With causal masking the kernel's per-row valid-key
        # limit is m_local + 1 + seqlen_k - seqlen_q; with chunk-local m_local and
        # seqlen_q that limit relaxes for non-final chunks, so shrink the K extent
        # to (seqlen_k - seqlen_q + tok1) to reproduce the forward's absolute
        # limits exactly. This matters in recompute_p mode, where a relaxed limit
        # would unmask entries the forward masked (in load-p mode those entries
        # carry p = 0 and the relaxation is harmless).
        v_mk, dv_mk, k_mk = v, dv, k_kernel
        dk_mk = dk if fuse_dk_rope else None
        cu_seqlens_k_mk = cu_seqlens_k
        skip_main = False
        if can_chunk and causal:
            if not varlen_q:
                k_end = min(seqlen_k, seqlen_k - seqlen_q + tok1)
                if k_end <= 0:
                    # Every row of this chunk was fully masked in the forward
                    # (lse = -inf); its dS — and its gradients — are exactly zero.
                    skip_main = True
                else:
                    v_mk = v[:, :k_end]
                    dv_mk = dv[:, :k_end]
                    k_mk = k_kernel[:, :k_end] if k_kernel is not None else None
                    dk_mk = dk[:, :k_end] if fuse_dk_rope else None
            else:
                # Per doc, keep only the keys the forward's causal limit could
                # reach from queries before tok1 (bottom-right alignment). Only
                # the end offset of the doc containing tok1 actually shrinks;
                # later docs have no queries in this chunk.
                len_q_doc = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
                len_k_doc = cu_seqlens_k[1:] - cu_seqlens_k[:-1]
                q1_doc = torch.minimum((tok1 - cu_seqlens_q[:-1]).clamp_(min=0), len_q_doc)
                len_k_eff = (len_k_doc - len_q_doc + q1_doc).clamp_(min=0)
                # Invariant this array relies on: entry i+1 is doc i's true
                # start + len_k_eff[i], so a doc's START in this array (the
                # previous entry) is only its true cu_seqlens_k start if every
                # earlier doc kept its full K length. Docs fully before tok1
                # do (q1_doc == len_q_doc => len_k_eff == len_k_doc); the doc
                # straddling tok1 shrinks only its END; docs after tok1 get a
                # bogus start but have no query rows in this chunk, so the
                # kernel never dereferences their K range. Monotonicity holds
                # because len_k_eff <= len_k_doc.
                cu_seqlens_k_mk = torch.cat([cu_seqlens_k[:1], cu_seqlens_k[:-1] + len_k_eff])

        if skip_main:
            # Every row of this chunk was fully masked in the forward
            # (lse = -inf): dS is exactly zero, so dq/dqv are zero and dk/dv
            # receive no contribution — skip all three kernels instead of
            # zeroing the chunk-sized ds and grinding gather-GEMMs over it.
            if dq_c is not None:
                dq_c.zero_()
            dqv_c.zero_()
            continue

        if not fake_mode:
            main_bwd_kernel(
                dout_c,
                v_mk,
                qv_c,
                p_c,
                dv_mk,
                ds_c,
                idx_c,
                softmax_scale,
                scale_p_c,
                dpsum_c,
                q_c if recompute_p else None,
                k_mk,
                lse_log2_c,
                dk_mk,
                cu_seqlens_q_c,
                cu_seqlens_k_mk,
                seqused_q,
                seqused_k,
            )

        _sparse_mla_dq_dqv(
            ds_c, k_sq, v_sq, dq_c, dqv_c, idx_c, cu_seqlens_q_c, cu_seqlens_k,
        )

        if k is not None and not fuse_dk_rope:
            _sparse_mla_dk(ds_c, idx_c, q_c, dk_sq, cu_seqlens_q_c, cu_seqlens_k)

    # return dk, dv in float32: all-reduce across sequence-parallel ranks must happen
    # before downcasting to avoid rounding error during inter-rank grad accumulation
    # dpsum is tile-width when heads are padded; the reducer pairs it with the real-head lse.
    dsink = (
        _bwd_dsink_reduce(dpsum[..., :nheads], lse, learnable_sink)
        if learnable_sink is not None
        else None
    )
    return dq, dk, dv, dqv, dsink

_flash_attn_bwd_sparse_mla.compile_cache = get_jit_cache("bwd_dsa")


def _compile_sparse_mla_dq_dqv(
    kernel_cls, dtype, nheads, head_dim, head_dim_v, top_k, varlen_q, varlen_k, compute_dq,
):
    sym = cute.sym_int 
    b, b_plus_1, seqlen_q, seqlen_k = sym(), sym(), sym(), sym()
    total_q, total_k = sym(), sym()
    b_seqlenq = (b, seqlen_q) if not varlen_q else (total_q,)
    b_seqlenk = (b, seqlen_k) if not varlen_k else (total_k,)
    
    div = 128 // dtype.width  # 8 for fp16/bf16
    
    mdS = fake_tensor(dtype, (*b_seqlenq, nheads, top_k), divisibility=div)
    mK = fake_tensor(dtype, (*b_seqlenk, head_dim), divisibility=div)
    mV = fake_tensor(dtype, (*b_seqlenk, head_dim_v), divisibility=div)
    mdQ = fake_tensor(dtype, (*b_seqlenq, nheads, head_dim), divisibility=div)
    mdQv = fake_tensor(dtype, (*b_seqlenq, nheads, head_dim_v), divisibility=div)
    mIdxTopK = fake_tensor(Int32, (*b_seqlenq, top_k), divisibility=div)
    
    mCuSeqlensQ = fake_tensor(Int32, (b_plus_1,), divisibility=1) if varlen_q else None 
    mCuSeqlensK = fake_tensor(Int32, (b_plus_1,), divisibility=1) if varlen_k else None 
    
    dq_dqv_gemm = kernel_cls(
        acc_dtype=Float32,
        nheads=nheads,
        head_dim_k=head_dim,
        head_dim_v=head_dim_v,
        top_k=top_k,
    )
    
    return cute.compile(
        dq_dqv_gemm,
        mdS,
        mK if compute_dq else None,
        mV,
        mdQ if compute_dq else None,
        mdQv,
        mIdxTopK,
        mCuSeqlensQ,
        mCuSeqlensK,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=_compile_options(kernel_cls.ptxas_options),
    )


def _sparse_mla_dq_dqv(
    ds, k, v, dq, dqv, gather_kv_indices, cu_seqlens_q, cu_seqlens_k,
):
    """Compute dQ = dS @ K and dQv = dS @ V"""
    *_, nheads, gather_kv_length = ds.shape
    
    head_dim_v = v.shape[-1]
    head_dim = k.shape[-1] if k is not None else 0
    
    dtype = ds.dtype
    dtype_cute = torch2cute_dtype_map[dtype]
    
    varlen_q = cu_seqlens_q is not None
    varlen_k = cu_seqlens_k is not None
    
    # Up to 64 Q heads: the 1-CTA 64-row kernel with a whole-row gather (AI/SPARSE_MLA_64H.md);
    # fewer heads pad the tile (TMA zero-fills dS rows past nheads and drops those dQ / dQv rows).
    # The class name is keyed so a swapped class (tests compare the 64-row and generic kernels)
    # never reuses the other's binary.
    dq_dqv_cls = dQdQvGemmKernelH64 if nheads <= 64 else dQdQvGemmKernel
    compile_key = (
        dtype_cute, nheads, head_dim, head_dim_v, gather_kv_length, varlen_q, varlen_k, k is not None,
        dq_dqv_cls.__name__,
    )
    if compile_key not in _sparse_mla_dq_dqv.compile_cache:
        _sparse_mla_dq_dqv.compile_cache[compile_key] = _compile_sparse_mla_dq_dqv(
            dq_dqv_cls, dtype_cute, nheads, head_dim, head_dim_v, gather_kv_length,
            varlen_q, varlen_k, k is not None,
        )
    if not is_fake_mode():
        _sparse_mla_dq_dqv.compile_cache[compile_key](
            ds, k, v, dq, dqv, gather_kv_indices, cu_seqlens_q, cu_seqlens_k
        )

_sparse_mla_dq_dqv.compile_cache = get_jit_cache("dq_dqv_gemm")


def _compile_sparse_mla_dk(
    dtype,
    dtype_acc,
    nheads: int,
    head_dim: int,
    topk: int,
    varlen: bool,
):
    kernel = dKGemmKernel(
        topk,
        nheads,
        head_dim,
        varlen,
    )
    # Check if configuration can be implemented
    kernel.check_can_implement()

    div = 128 // dtype.width

    sym = cute.sym_int
    batch_fake = sym()
    batchp1_fake = sym()
    seqlen_q_fake = sym()
    seqlen_k_fake = sym()
    total_q_fake = (batch_fake, seqlen_q_fake) if not varlen else (sym(),)
    total_k_fake = (batch_fake, seqlen_k_fake) if not varlen else (sym(),)

    mdS = fake_tensor(dtype, (*total_q_fake, nheads, topk), divisibility=div)
    mI = fake_tensor(Int32, (*total_q_fake, topk), divisibility=div)
    mQ = fake_tensor(dtype, (*total_q_fake, nheads, head_dim), divisibility=div)
    mdK = fake_tensor(dtype_acc, (*total_k_fake, head_dim), divisibility=div)
    mCuSeqlensQ = fake_tensor(Int32, (batchp1_fake,), divisibility=1) if varlen else None
    mCuSeqlensK = fake_tensor(Int32, (batchp1_fake,), divisibility=1) if varlen else None
    
    return cute.compile(
        kernel,
        mdS,
        mI,
        mQ,
        mdK,
        mCuSeqlensQ,
        mCuSeqlensK,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=_compile_options(dKGemmKernel.ptxas_options),
    )


def _sparse_mla_dk(
    dS: torch.Tensor,
    index_topk: torch.Tensor,
    q: torch.Tensor,
    dk: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
):
    """Compute dKaccum = scatter(dS'^T @ Q, I).

    Args:
      dS:          (*total_q, heads, topk), bf16
      index_topk:  (*total_q, topk), int32
      Q:           (*total_q, heads, dim), bf16
      dK:          (*total_q, dim), fp32
      cuSeqlensQ:  (batch + 1,), int32, omit for non-varlen
      cuSeqlensK:  (batch + 1,), int32, omit for non-varlen

    Accumulates in place on top of dK.

    For varlen, total_q and total_k are 1-dimensional, and the seqlen indices per batch are
    determined using the cuSeqlensQ and cuSeqlensK tensors.
    For non-varlen, total_q and total_k are (batch, seqlen_q) and (batch, seqlen_k).
    """
    dtype = dS.dtype
    dtype_cute = torch2cute_dtype_map[dtype]
    dtype_acc = dk.dtype
    dtype_acc_cute = torch2cute_dtype_map[dtype_acc]

    varlen = cu_seqlens_q is not None
    nheads, topk = dS.shape[-2], dS.shape[-1]
    head_dim = q.shape[-1] if q is not None else 0

    compile_key = (
        dtype_cute, dtype_acc_cute, nheads, head_dim, topk, varlen,
    )

    if compile_key not in _sparse_mla_dk.compile_cache:
        _sparse_mla_dk.compile_cache[compile_key] = _compile_sparse_mla_dk(*compile_key)

    if not is_fake_mode():
        _sparse_mla_dk.compile_cache[compile_key](dS, index_topk, q, dk, cu_seqlens_q, cu_seqlens_k)
    
_sparse_mla_dk.compile_cache = get_jit_cache("dk_gemm")


def _check_sparse_backward(use_block_sparsity):
    if use_block_sparsity and _get_device_arch() // 10 in (8, 12):
        raise NotImplementedError("SM8x/SM12x block sparsity supports forward only")


class FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        qv: Optional[torch.Tensor] = None,
        gather_kv_indices: Optional[torch.Tensor] = None,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        window_size: Tuple[Optional[int], Optional[int]] = (None, None),
        learnable_sink: Optional[torch.Tensor] = None,
        softcap: float = 0.0,
        num_splits: int = 1,
        pack_gqa: Optional[bool] = None,
        deterministic: bool = False,
        score_mod: Optional[Callable] = None,
        score_mod_bwd: Optional[Callable] = None,
        mask_mod: Optional[Callable] = None,
        aux_tensors: Optional[list] = None,
        aux_scalars: Optional[tuple] = None,
        block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
        block_sparse_tensors_bwd: Optional[BlockSparseTensorsTorch] = None,
        return_lse: bool = False,
        gather_bwd_recompute_p: bool = False,
        gather_bwd_token_chunk: Optional[int] = None,
        config: FwdConfig | MlaFwdConfig | None = None,
        scales: TensorwiseScales | BlockScales | None = None,
    ):
        aux_scalars = tuple(aux_scalars) if aux_scalars else None
        shared_kv = k is v
        if shared_kv and v.shape[-1] == 512:
            _check_shared_kv_scales(scales)
            # specialize MLA attention formula
            # O = softmax(Q @ K.T + Qv @ V.T) @ V
            # by setting q, k to None
            qv = q if qv is None else qv
            q = k = None
        out, lse, p, row_max, o_lo = _flash_attn_fwd(
            q,
            k,
            v,
            qv=qv,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            learnable_sink=learnable_sink,
            softcap=softcap,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            score_mod=score_mod,
            mask_mod=mask_mod,
            aux_tensors=aux_tensors,
            aux_scalars=aux_scalars,
            block_sparse_tensors=block_sparse_tensors,
            return_lse=return_lse,
            gather_kv_indices=gather_kv_indices,
            gather_bwd_recompute_p=gather_bwd_recompute_p,
            config=config,
            scales=scales,
        )
        ctx.save_for_backward(q, k, v, qv, out, lse, p, row_max, o_lo, gather_kv_indices, learnable_sink, *(aux_tensors or ()))
        ctx.gather_bwd_recompute_p = gather_bwd_recompute_p
        ctx.shared_kv = shared_kv
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.return_lse = return_lse
        ctx.score_mod = score_mod 
        ctx.score_mod_bwd = score_mod_bwd 
        ctx.use_block_sparsity = block_sparse_tensors is not None
        ctx.mask_mod = mask_mod
        ctx.aux_scalars = aux_scalars
        ctx.block_sparse_tensors_bwd = block_sparse_tensors_bwd
        ctx.gather_bwd_token_chunk = gather_bwd_token_chunk
        ctx.set_materialize_grads(False)
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse):
        _check_sparse_backward(ctx.use_block_sparsity)
        q, k, v, qv, out, lse, p, row_max, o_lo, gather_kv_indices, learnable_sink, *aux = ctx.saved_tensors
        aux_tensors = aux if aux else None
        if not ctx.return_lse:
            dlse = None
        if dout is None:
            dout = torch.zeros_like(out)
        if qv is not None:
            dq, dk, dv, dqv, dsink = _flash_attn_bwd_sparse_mla(
                q,
                k,
                v,
                qv,
                out,
                dout,
                lse,
                p,
                row_max,
                gather_kv_indices,
                learnable_sink=learnable_sink,
                softmax_scale=ctx.softmax_scale,
                causal=ctx.causal,
                recompute_p=ctx.gather_bwd_recompute_p,
                token_chunk=ctx.gather_bwd_token_chunk,
                o_lo=o_lo,
            )
            if ctx.shared_kv:
                return dqv, dv, None, None, None, None, None, None, dsink, *((None,) * 16)
            else:
                return dq, dk, dv, dqv, None, None, None, None, dsink, *((None,) * 16)
        else:
            bwd_result = _flash_attn_bwd(
                q,
                k,
                v,
                out,
                dout,
                lse,
                ctx.softmax_scale,
                ctx.causal,
                ctx.softcap,
                window_size_left=ctx.window_size[0],
                window_size_right=ctx.window_size[1],
                deterministic=ctx.deterministic,
                score_mod=ctx.score_mod,
                score_mod_bwd=ctx.score_mod_bwd,
                mask_mod=ctx.mask_mod,
                aux_tensors=aux_tensors,
                aux_scalars=ctx.aux_scalars,
                block_sparse_tensors=ctx.block_sparse_tensors_bwd,
                dlse=dlse,
                learnable_sink=learnable_sink,
            )
            if learnable_sink is None:
                dq, dk, dv = bwd_result
                dsink = None
            else:
                dq, dk, dv, dsink = bwd_result
            return dq, dk, dv, None, None, None, None, None, dsink, *((None,) * 16)


class FlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: Optional[torch.Tensor],
        k: Optional[torch.Tensor],
        v: torch.Tensor,
        qv: Optional[torch.Tensor] = None,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_k: Optional[torch.Tensor] = None,
        seqused_q: Optional[torch.Tensor] = None,
        seqused_k: Optional[torch.Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_k: Optional[int] = None,
        min_seqlen_k: Optional[int] = None,
        gather_kv_indices: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        softmax_scale: Optional[float] = None,
        causal: bool = False,
        window_size: Tuple[Optional[int], Optional[int]] = (None, None),
        learnable_sink: Optional[torch.Tensor] = None,
        softcap: float = 0.0,
        num_splits: int = 1,
        pack_gqa: Optional[bool] = None,
        deterministic: bool = False,
        score_mod: Optional[Callable] = None,
        score_mod_bwd: Optional[Callable] = None,
        mask_mod: Optional[Callable] = None,
        block_sparse_tensors: Optional[list] = None,
        aux_tensors: Optional[list] = None,
        aux_scalars: Optional[tuple] = None,
        return_lse: bool = False,
        scheduler_metadata: Optional["SchedulerMetadataTensorsTorch"] = None,
        seqlen_k_per_split: Optional[int] = None,
        disable_scheduler_metadata: bool = False,
        gather_bwd_recompute_p: bool = False,
        gather_bwd_token_chunk: Optional[int] = None,
        config: FwdConfig | MlaFwdConfig | None = None,
        scales: TensorwiseScales | None = None,
    ):
        aux_scalars = tuple(aux_scalars) if aux_scalars else None
        shared_kv = k is v
        if shared_kv and v.shape[-1] == 512:
            _check_shared_kv_scales(scales)
            # specialize MLA attention formula
            # O = softmax(Q @ K.T + Qv @ V.T) @ V
            # by setting q, k to None
            qv = q if qv is None else qv
            q = k = None
        out, lse, p, row_max, o_lo = _flash_attn_fwd(
            q,
            k,
            v,
            qv=qv,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            min_seqlen_k=min_seqlen_k,
            page_table=page_table,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            learnable_sink=learnable_sink,
            softcap=softcap,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            score_mod=score_mod,
            mask_mod=mask_mod,
            block_sparse_tensors=block_sparse_tensors,
            aux_tensors=aux_tensors,
            aux_scalars=aux_scalars,
            return_lse=return_lse,
            gather_kv_indices=gather_kv_indices,
            scheduler_metadata=scheduler_metadata,
            seqlen_k_per_split=seqlen_k_per_split,
            disable_scheduler_metadata=disable_scheduler_metadata,
            gather_bwd_recompute_p=gather_bwd_recompute_p,
            config=config,
            scales=scales,
        )
        ctx.save_for_backward(
            q,
            k,
            v,
            qv,
            out,
            lse,
            p,
            row_max,
            o_lo,
            gather_kv_indices,
            learnable_sink,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            *(aux_tensors or ()),
        )
        ctx.paged_kv = page_table is not None
        ctx.gather_bwd_recompute_p = gather_bwd_recompute_p
        ctx.shared_kv = shared_kv
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.deterministic = deterministic
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.min_seqlen_k = min_seqlen_k
        ctx.return_lse = return_lse
        ctx.score_mod = score_mod
        ctx.score_mod_bwd = score_mod_bwd
        ctx.use_block_sparsity = block_sparse_tensors is not None
        ctx.mask_mod = mask_mod
        ctx.aux_scalars = aux_scalars
        ctx.gather_bwd_token_chunk = gather_bwd_token_chunk
        ctx.set_materialize_grads(False)
        return out, lse

    @staticmethod
    def backward(ctx, dout, dlse):
        _check_sparse_backward(ctx.use_block_sparsity)
        if ctx.paged_kv:
            raise NotImplementedError("Paged KV backward is not supported")
        q, k, v, qv, out, lse, p, row_max, o_lo, gather_kv_indices, learnable_sink, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, *aux = ctx.saved_tensors
        aux_tensors = aux if aux else None
        if not ctx.return_lse:
            dlse = None
        if dout is None:
            dout = torch.zeros_like(out)
        if qv is not None:
            dq, dk, dv, dqv, dsink = _flash_attn_bwd_sparse_mla(
                q,
                k,
                v,
                qv,
                out,
                dout,
                lse,
                p,
                row_max,
                gather_kv_indices,
                learnable_sink=learnable_sink,
                softmax_scale=ctx.softmax_scale,
                causal=ctx.causal,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                seqused_q=seqused_q,
                seqused_k=seqused_k,
                max_seqlen_q=ctx.max_seqlen_q,
                max_seqlen_k=ctx.max_seqlen_k,
                min_seqlen_k=ctx.min_seqlen_k,
                recompute_p=ctx.gather_bwd_recompute_p,
                token_chunk=ctx.gather_bwd_token_chunk,
                o_lo=o_lo,
            )
            if ctx.shared_kv:
                return dqv, dv, None, None, *((None,) * 12), dsink, *((None,) * 18)
            else:
                return dq, dk, dv, dqv, *((None,) * 12), dsink, *((None,) * 18)
        else:
            bwd_result = _flash_attn_bwd(
                q,
                k,
                v,
                out,
                dout,
                lse,
                ctx.softmax_scale,
                ctx.causal,
                ctx.softcap,
                window_size_left=ctx.window_size[0],
                window_size_right=ctx.window_size[1],
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                seqused_q=seqused_q,
                seqused_k=seqused_k,
                max_seqlen_q=ctx.max_seqlen_q,
                max_seqlen_k=ctx.max_seqlen_k,
                deterministic=ctx.deterministic,
                score_mod=ctx.score_mod,
                score_mod_bwd=ctx.score_mod_bwd,
                aux_tensors=aux_tensors,
                aux_scalars=ctx.aux_scalars,
                mask_mod=ctx.mask_mod,
                dlse=dlse,
                learnable_sink=learnable_sink,
            )
            if learnable_sink is None:
                dq, dk, dv = bwd_result
                dsink = None
            else:
                dq, dk, dv, dsink = bwd_result
            return dq, dk, dv, None, *((None,) * 12), dsink, *((None,) * 18)


def _validate_gather_bwd_kwargs(
    gather_kv_indices, gather_bwd_recompute_p, gather_bwd_token_chunk
):
    """Validate the sparse-MLA backward kwargs at the public entry point, so
    misuse fails loudly at the user's call site instead of being silently
    ignored (dense path) or silently disabling chunking (bad chunk value).
    Returns gather_bwd_token_chunk normalized to a plain int (or None):
    integer-like values (np.int64, ...) are accepted, bool/float are not."""
    if gather_kv_indices is None:
        if gather_bwd_recompute_p or gather_bwd_token_chunk is not None:
            raise ValueError(
                "gather_bwd_recompute_p / gather_bwd_token_chunk only apply to "
                "sparse top-k MLA attention (gather_kv_indices is not set on "
                "this call, so they would be silently ignored)"
            )
        return None
    if gather_bwd_token_chunk is not None:
        if isinstance(gather_bwd_token_chunk, bool):
            raise ValueError(
                "gather_bwd_token_chunk must be a positive int or None, got "
                f"{gather_bwd_token_chunk!r}"
            )
        try:
            gather_bwd_token_chunk = operator.index(gather_bwd_token_chunk)
        except TypeError:
            raise ValueError(
                "gather_bwd_token_chunk must be a positive int or None, got "
                f"{gather_bwd_token_chunk!r}"
            ) from None
        if gather_bwd_token_chunk <= 0:
            raise ValueError(
                "gather_bwd_token_chunk must be a positive int or None, got "
                f"{gather_bwd_token_chunk!r}"
            )
    return gather_bwd_token_chunk


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    deterministic: bool = False,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    block_sparse_tensors_bwd: Optional[BlockSparseTensorsTorch] = None,
    return_lse: bool = False,
    gather_bwd_recompute_p: bool = False,
    gather_bwd_token_chunk: Optional[int] = None,
    config: FwdConfig | MlaFwdConfig | None = None,
    scales: TensorwiseScales | BlockScales | None = None,
):
    """Compute attention.

    learnable_sink: one extra softmax logit per query head; forward-only on SM8x/SM12x.

    num_splits: KV splits. 1 (default) is unsplit; above 1 is supported on SM90 and SM100/SM110.
        Below 1 picks the count automatically on SM100/SM110 and stays unsplit elsewhere. An
        automatic count depends on the batch and the SM count, so output bits can change with
        batch composition; pass 1 to avoid split-count-dependent output.

    scales: dequantization scales of low-precision Q/K/V, forward-only; None for unscaled inputs
        (FP8 then uses descale 1).
        - TensorwiseScales: FP8 Q/K/V.
        - BlockScales(q, k): MXFP8 Q/K with BF16 V.
        - BlockScales(q, k, v): native MXFP8 PV with e4m3 V. v is the contiguous UE8M0 buffer
          from quantize_v_to_fp8_with_sf (MN=V channels, K=key positions, groups of 32 keys).
        - BlockScales(q, k, v, v_bf16): causal native MXFP8 PV; v_bf16 is the original BF16 V
          (see BlockScales).
        - BlockScales(..., pv_normalizer="fp32"): native PV normalized by the FP32 sum of P
          (see BlockScales).
        Native MXFP8 PV does not support local or modified attention.
        BlockScales return BF16 output and optional FP32 LSE, and support only dense, unsplit
        attention.
    """
    gather_bwd_token_chunk = _validate_gather_bwd_kwargs(
        gather_kv_indices, gather_bwd_recompute_p, gather_bwd_token_chunk
    )
    if (
        gather_bwd_token_chunk is not None
        and q.dim() == 4
        and q.shape[0] > 1
        and q.shape[1] > gather_bwd_token_chunk
        # inference-only forwards never allocate the dS transient
        and torch.is_grad_enabled()
        and any(t is not None and t.requires_grad for t in (q, k, v, qv))
    ):
        warnings.warn(
            "gather_bwd_token_chunk requires varlen or batch_size == 1; "
            "the backward will run unchunked (full-size dS transient).",
            stacklevel=2,
        )
    return FlashAttnFunc.apply(
        q,
        k,
        v,
        qv,
        gather_kv_indices,
        softmax_scale,
        causal,
        window_size,
        learnable_sink,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        score_mod,
        score_mod_bwd,
        mask_mod,
        aux_tensors,
        aux_scalars,
        block_sparse_tensors,
        block_sparse_tensors_bwd,
        return_lse,
        gather_bwd_recompute_p,
        gather_bwd_token_chunk,
        config,
        scales,
    )


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    gather_kv_indices: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    deterministic: bool = False,
    score_mod: Optional[Callable] = None,
    score_mod_bwd: Optional[Callable] = None,
    mask_mod: Optional[Callable] = None,
    block_sparse_tensors: Optional[BlockSparseTensorsTorch] = None,
    aux_tensors: Optional[list] = None,
    aux_scalars: Optional[tuple] = None,
    return_lse: bool = False,
    scheduler_metadata: Optional[SchedulerMetadataTensorsTorch] = None,
    seqlen_k_per_split: Optional[int] = None,
    disable_scheduler_metadata: bool = False,
    gather_bwd_recompute_p: bool = False,
    gather_bwd_token_chunk: Optional[int] = None,
    config: FwdConfig | MlaFwdConfig | None = None,
    scales: TensorwiseScales | None = None,
):
    """
    Tensor arguments:
        learnable_sink: one extra softmax logit per query head; forward-only on SM8x/SM12x.
        q:  (total_q, nheads,   hdim)   or (batch, seqlen_q, nheads,   hdim)
        k:  (total_k, nheads_k, hdim)   or (batch, seqlen_k, nheads_k, hdim)
        v:  (total_k, nheads_k, hdim_v) or (batch, seqlen_k, nheads_k, hdim_v)
        qv: (total_q, nheads,   hdim_v) or (batch, seqlen_q, nheads,   hdim_v)
        cu_seqlens_q: (batch + 1)       or seqused_q: (batch)
        cu_seqlens_k: (batch + 1)       or seqused_k: (batch)
        gather_kv_indices: (total_q, gather_kv_length) or
                           (batch, seqlen_q, gather_kv_length)
        block_sparse_tensors: for flattened SM8x/SM12x metadata, automatic tile selection
            supports 64- or 128-row Q blocks. For other supported sizes, pass a config
            with tile_m equal to the declared Q block size.
        page_table: (batch, max_num_pages_per_seq)
    
    num_splits: KV splits. 1 (default) is unsplit; above 1 is supported on SM90 and SM100/SM110.
        Below 1 picks the count automatically on SM100/SM110 and stays unsplit elsewhere. An
        automatic count depends on the batch and the SM count, so output bits can change with
        batch composition; pass 1 to avoid split-count-dependent output.

    Return:
       out: (total_q, nheads, hdim) or (batch, seqlen_q, nheads, hdim)
       lse: (nheads, total_q)       or (batch, nheads, seqlen_q) if not has_qv (standard)
            (total_q, nheads)       or (batch, seqlen_q, nheads) if has_qv

    Explanation of some optional arguments & decisions:

    qv: we write the MLA weight absorbed formula as
        O = softmax(scale * (Q @ K.T + Qv @ V.T)) @ V
        where Q = q_pe, Qv = q_nope, K = pe_cache, V = kv_cache.

    lse return shape: with Qv, MQA with nheads at least divisible by 4 is typical,
        so we arrange for nheads as the contiguous mode for better vectorization.

    gather_kv_indices: used for topk sparsity with MLA absorption kernel.

    page_table: paged KV. When pages load by TMA (a page holds whole key tiles), a tile loads
        every row of its block, including rows past seqused_k in a sequence's last, partially
        used page. Their scores are masked, but P = 0 times a NaN V row is still NaN, so those
        rows must be finite (their values do not matter). Pages a sequence does not use may hold
        anything, including NaN, also for a sequence with seqused_k = 0.

    max_seqlen_q/k: optional scalar length bounds. With Blackwell cumulative
        lengths, tensor hints are not read on the host. A Python integer also
        enters host-side choices (single-block grids, the SM100 backward fold),
        so it may select a different specialization than the omitted / tensor
        fallback, with the same results. Integer bounds must cover every CUDA
        graph replay.

    min_seqlen_k: for varlen, specifies the minimum kv sequence length for any batch.
        Used with gather_kv_indices to determine if we need oob masking.

    scheduler_metadata: optional tensors used by certain tile schedulers, for optimization
        and functionality. computed in get_scheduler_metadata. On SM100, eligible padded varlen
        calls may route to DynamicPersistentVarlenScheduler, which allocates a zeroed semaphore
        per call. Eager loops can avoid that fill by passing
        SchedulerMetadataTensorsTorch(tile_count_semaphore=sem), with one initially zeroed
        int32[1] semaphore per stream. The kernel resets it at exit; concurrent launches must
        not share it. On SM100 hd256 that call may select a different exp2 emulation than the
        routed one, so outputs need not be bitwise equal.

    seqlen_k_per_split: when using dynamic (per-batch) num_splits, can set a fixed seqlen_k to be
        covered per split for bitwise reproducibility.

    disable_scheduler_metadata: if True, ignores scheduler_metadata if it is passed and skips
        computing metadata fresh.

    gather_bwd_recompute_p: (sparse MLA, 1..128 Q heads) do not save p/row_max in the forward at all
        (~520 KiB per token at 128 heads, gather width 2048, held from forward to backward);
        the backward main kernel recomputes P = exp2(scale*S - lse*log2e) from (q, qv, k, v,
        lse) in-kernel. The train forward also gets faster (no p store). Grads are not
        bitwise-identical to the default path (one fewer rounding in P) but at least as
        accurate vs an fp32 reference. retain_graph is safe in this mode.

    gather_bwd_token_chunk: (sparse MLA backward only) run the backward kernels in token
        chunks of this size, capping the dS scratch at chunk size instead of the full
        sequence (~520 KiB per token at 128 heads, gather width 2048). Composes with
        gather_bwd_recompute_p, making the whole backward transient bounded by the chunk.
        Must be a positive int (anything else raises); requires varlen or batch 1 (warns
        and runs unchunked otherwise). Small launch-overhead cost. None disables.

    config: explicit forward config (FwdConfig, or MlaFwdConfig with qv), as _flash_attn_fwd
        takes it; e.g. MlaFwdConfig.kernel picks the 2CTA or 1CTA MLA kernel. Validated against
        the call (raises if it cannot run it), then used as given: it decides the kernel, tiles
        and split count in place of num_splits and FLASH_ATTENTION_MLA_1CTA. None (default)
        selects one. The backward is unaffected.
    scales: dequantization scales of low-precision Q/K/V; TensorwiseScales for FP8, which is
        forward-only. None for unscaled inputs (FP8 then uses descale 1). MXFP8 BlockScales
        support only dense attention, through flash_attn_func.
    """
    if isinstance(scales, BlockScales):
        raise NotImplementedError(
            "MXFP8 BlockScales support only dense attention: use flash_attn_func"
        )
    gather_bwd_token_chunk = _validate_gather_bwd_kwargs(
        gather_kv_indices, gather_bwd_recompute_p, gather_bwd_token_chunk
    )
    return FlashAttnVarlenFunc.apply(
        q,
        k,
        v,
        qv,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        min_seqlen_k,
        gather_kv_indices,
        page_table,
        softmax_scale,
        causal,
        window_size,
        learnable_sink,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        score_mod,
        score_mod_bwd,
        mask_mod,
        block_sparse_tensors,
        aux_tensors,
        aux_scalars,
        return_lse,
        scheduler_metadata,
        seqlen_k_per_split,
        disable_scheduler_metadata,
        gather_bwd_recompute_p,
        gather_bwd_token_chunk,
        config,
        scales,
    )


def _compile_fwd_combine(
    _arch, dtype, dtype_partial, head_dim, num_head, tile_m, k_block_size, log_max_splits,
    has_cu_seqlens, has_seqused, has_lse, has_virtual_batch_idx,
    has_num_splits_dynamic, has_semaphore_to_reset, per_token=False, use_pdl=False,
):
    """Compile fwd combine kernel using cute fake tensors (no real GPU tensors needed)."""
    if per_token:
        assert (
            head_dim == 128
            and tile_m == 8
            and k_block_size == 128
            and has_cu_seqlens
            and not has_seqused
            and not has_lse
            and not has_virtual_batch_idx
            and has_num_splits_dynamic
            and not has_semaphore_to_reset
        ), (
            "per_token combine requires varlen head_dim=128 with num_splits_dynamic_ptr "
            "and without lse, seqused, virtual_batch_idx, or semaphore_to_reset"
        )
    sym = cute.sym_int
    div = 128 // dtype_partial.width  # 16-byte alignment in elements

    fa_combine = FlashAttentionForwardCombine(
        dtype=dtype,
        dtype_partial=dtype_partial,
        head_dim=head_dim,
        num_head=num_head,
        tile_m=tile_m,
        k_block_size=k_block_size,
        log_max_splits=log_max_splits,
        use_pdl=use_pdl,
        per_token=per_token,
    )
    if not fa_combine.can_implement(
        dtype, dtype_partial, head_dim, tile_m, k_block_size, log_max_splits,
        num_threads=256,
    ):
        raise RuntimeError(
            "FlashAttention combine kernel cannot be implemented with given parameters"
        )

    if has_cu_seqlens:
        # Varlen: (num_splits, total_q, nheads, headdim)
        num_splits, total_q, nheads = sym(), sym(), sym()
        mO_partial = fake_tensor(dtype_partial, (num_splits, total_q, nheads, head_dim), divisibility=div)
        mLSE_partial = fake_tensor(Float32, (num_splits, total_q, nheads), divisibility=1, leading_dim=1)
        mO = fake_tensor(dtype, (total_q, nheads, head_dim), divisibility=div)
        mLSE = fake_tensor(Float32, (total_q, nheads), divisibility=1, leading_dim=0) if has_lse else None
    else:
        # Batched: (num_splits, batch, seqlen, nheads, headdim)
        num_splits, batch, seqlen, nheads = sym(), sym(), sym(), sym()
        mO_partial = fake_tensor(dtype_partial, (num_splits, batch, seqlen, nheads, head_dim), divisibility=div)
        mLSE_partial = fake_tensor(Float32, (num_splits, batch, seqlen, nheads), divisibility=1, leading_dim=2)
        mO = fake_tensor(dtype, (batch, seqlen, nheads, head_dim), divisibility=div)
        mLSE = fake_tensor(Float32, (batch, seqlen, nheads), divisibility=1, leading_dim=1) if has_lse else None
        batch = mO_partial.shape[1]

    batch_for_1d = batch if not has_cu_seqlens else sym()
    batchp1 = sym()
    mCuSeqlens = fake_tensor(Int32, (batchp1,), divisibility=1) if has_cu_seqlens else None
    mSeqused = fake_tensor(Int32, (batch_for_1d,), divisibility=1) if has_seqused else None
    mNumSplitsDynamic = fake_tensor(Int32, (batch_for_1d,), divisibility=1) if has_num_splits_dynamic else None
    mVirtualBatchIdx = fake_tensor(Int32, (batch_for_1d,), divisibility=1) if has_virtual_batch_idx else None
    mSemaphore = fake_tensor(Int32, (1,), divisibility=1) if has_semaphore_to_reset else None

    return cute.compile(
        fa_combine,
        mO_partial, mLSE_partial, mO, mLSE,
        mCuSeqlens, mSeqused, mNumSplitsDynamic, mVirtualBatchIdx, mSemaphore,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def combine_kernel_geometry(
    head_dim: int, num_splits: int, partial_width: int = 32
) -> Tuple[int, int, int]:
    """Return the combine kernel's (tile_m, k_block_size, log_max_splits) codegen key.

    partial_width is the bit width of the out_partial dtype (32 for fp32, 16 for fp16 / bf16).
    """
    # If hdim is 96 or 192, it's faster to round them to 128 or 256 respectively
    # so that kBlockM is smaller and we have more parallelism.
    k_block_size = 64 if head_dim <= 64 else 128
    # We want kBlockM to be as small as possible to maximize parallelism.
    # E.g., if hdim is 64, we want kBlockM to be 16 so that we can use 256 threads, each reading 4 elements (floats).
    # Each thread loads 128 bits of O_partial per row, so the 256 threads cover twice as many rows
    # of 16-bit partials: kBlockM is 32 (hdim <= 64) or 16.
    tile_m = (16 if k_block_size == 64 else 8) * (32 // partial_width)
    # If kBlockM == 8 then the minimum number of splits is 32.
    # TODO: we can deal w this by using 128 threads instead
    log_max_splits = max(math.ceil(math.log2(num_splits)), 5 if tile_m == 8 else 4)
    return tile_m, k_block_size, log_max_splits


def _flash_attn_fwd_combine(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: torch.Tensor,
    lse: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    num_splits_dynamic_ptr: Optional[torch.Tensor] = None,
    virtual_batch_idx: Optional[torch.Tensor] = None,
    semaphore_to_reset: Optional[torch.Tensor] = None,
    *,
    _arch: Optional[int] = None,
    per_token: bool = False,
) -> None:
    """Forward combine kernel for split attention computation.

    Combines partial outputs and log-sum-exp values from multiple splits
    of attention computation into final outputs.

    Args:
        out_partial: Partial outputs tensor (num_splits, batch, seqlen, nheads, headdim) or
                                            (num_splits, total_q, nheads, headdim) if there's cu_seqlens
        lse_partial: Partial LSE tensor (num_splits, batch, seqlen, nheads) or
                                       (num_splits, total_q, nheads) if there's cu_seqlens
        out: Output tensor (batch, seqlen, nheads, headdim) or (total_q, nheads, headdim) if there's cu_seqlens
        lse: Output LSE tensor (batch, seqlen, nheads) or (total_q, nheads) if there's cu_seqlens.
        cu_seqlens: Cumulative sequence lengths for variable length sequences
        seqused: Used sequence lengths for each batch
        num_splits_dynamic_ptr: Dynamic number of splits per batch
        semaphore_to_reset: Semaphore for synchronization
        k_block_size: Block size for head dimension

    Returns:
        None
    """
    fake_mode = is_fake_mode()
    assert out_partial.dtype in [torch.float16, torch.bfloat16, torch.float32], (
        "out_partial must be fp16, bf16, or fp32"
    )
    if not fake_mode:
        assert out_partial.is_cuda and lse_partial.is_cuda, "tensors must be on CUDA device"
    for tensor, name in (
        (cu_seqlens, "cu_seqlens"),
        (seqused, "seqused"),
        (num_splits_dynamic_ptr, "num_splits_dynamic_ptr"),
        (virtual_batch_idx, "virtual_batch_idx"),
        (semaphore_to_reset, "semaphore_to_reset"),
    ):
        if tensor is not None:
            if not fake_mode:
                assert tensor.is_cuda, f"{name} must be on CUDA device"
            assert tensor.is_contiguous(), f"{name} must be contiguous"
    head_dim = out_partial.shape[-1]
    num_head = out_partial.shape[-2]
    num_splits = out_partial.shape[0]
    assert num_splits <= 256
    # Create combine kernel configuration
    dtype = torch2cute_dtype_map[out.dtype]
    dtype_partial = torch2cute_dtype_map[out_partial.dtype]
    tile_m, k_block_size, log_max_splits = combine_kernel_geometry(
        head_dim, num_splits, dtype_partial.width
    )
    compile_key = (
        _get_device_arch() if _arch is None else _arch,
        dtype,
        dtype_partial,
        head_dim,
        num_head,
        tile_m,
        k_block_size,
        log_max_splits,
        cu_seqlens is not None,
        seqused is not None,
        lse is not None,
        virtual_batch_idx is not None,
        num_splits_dynamic_ptr is not None,
        semaphore_to_reset is not None,
    )
    if per_token:
        assert num_splits_dynamic_ptr is not None
        compile_key += (True,)
    if _needs_compile(_flash_attn_fwd_combine.compile_cache, compile_key):
        # PDL only where the device implements it. The device is fixed
        # for the life of the process and its JIT cache, so PDL is not part of the compile key.
        _flash_attn_fwd_combine.compile_cache[compile_key] = _compile_fwd_combine(
            *compile_key, use_pdl=is_arch_support_pdl()
        )
    if not fake_mode:
        _flash_attn_fwd_combine.compile_cache[compile_key](
            out_partial, lse_partial, out, lse,
            cu_seqlens, seqused, num_splits_dynamic_ptr, virtual_batch_idx,
            semaphore_to_reset,
        )


_flash_attn_fwd_combine.compile_cache = get_jit_cache("fwd_combine")


def flash_attn_combine(
    out_partial: torch.Tensor,
    lse_partial: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    virtual_batch_idx: Optional[torch.Tensor] = None,
    return_lse: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Flash Attention combine function for split attention computation.

    Combines partial outputs and log-sum-exp values from multiple splits
    of attention computation into final outputs. This is the main user-facing
    interface for the combine kernel.

    Args:
        out_partial: Partial outputs tensor with shape:
            - (num_splits, batch_size, seqlen, num_heads, head_size) for regular batched input
            - (num_splits, total_q, num_heads, head_size) for variable length input
        lse_partial: Partial LSE tensor with shape:
            - (num_splits, batch_size, seqlen, num_heads) for regular batched input
            - (num_splits, total_q, num_heads) for variable length input
        out: Optional output tensor. If None, will be created automatically.
        out_dtype: Optional output dtype. If None, will use fp16/bf16 based on input.
        cu_seqlens: Cumulative sequence lengths for variable length sequences
        seqused: Used sequence lengths for each batch
        virtual_batch_idx: Optional mapping from virtual batch index to real batch index
            (int32 tensor of shape (batch_size,)). Used by persistent tile schedulers
            that reorder batch processing for load balancing.
        return_lse: Whether to return the combined LSE tensor. Default is True.

    Returns:
        Tuple of (out, lse) where:
        - out: Combined output tensor with shape (batch_size, seqlen, num_heads, head_size)
              or (total_q, num_heads, head_size) for varlen
        - lse: Combined log-sum-exp tensor with shape (batch_size, seqlen, num_heads)
              or (total_q, num_heads) for varlen. None if return_lse=False

    Note:
        This function expects the input tensors to be in the format produced by
        split attention computation, where the first dimension is num_splits.
        The permuting from user format to kernel format is now done inside the kernel.
    """
    # Input validation
    assert out_partial.dim() in [4, 5], "out_partial must have 4 or 5 dimensions"
    # Determine if this is variable length based on dimensions
    is_varlen = out_partial.dim() == 4
    if is_varlen:
        # Variable length: (num_splits, total_q, num_heads, head_size)
        num_splits, total_q, num_heads, head_size = out_partial.shape
        batch_size = 1  # Treat as single batch for varlen
        seqlen = total_q
    else:
        # Regular batched: (num_splits, batch_size, seqlen, num_heads, head_size)
        num_splits, batch_size, seqlen, num_heads, head_size = out_partial.shape
    # Determine output dtype
    if out_dtype is None:
        out_dtype = out_partial.dtype
    # Create output if not provided
    device = out_partial.device
    if out is None:
        if is_varlen:
            out = torch.empty(total_q, num_heads, head_size, dtype=out_dtype, device=device)
        else:
            out = torch.empty(
                batch_size, seqlen, num_heads, head_size, dtype=out_dtype, device=device
            )
    # Create lse output only if requested
    if return_lse:
        if is_varlen:
            lse = torch.empty(num_heads, total_q, dtype=torch.float32, device=device)
        else:
            lse = torch.empty(batch_size, num_heads, seqlen, dtype=torch.float32, device=device)
        lse = lse.transpose(-1, -2)
    else:
        lse = None
    _flash_attn_fwd_combine(
        out_partial,
        lse_partial,
        out,
        lse,
        cu_seqlens,
        seqused,
        virtual_batch_idx=virtual_batch_idx,
    )
    return out, lse


def _get_scheduler_metadata(
    num_batch: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    nheads: int,
    nheads_kv: int,
    headdim: int,
    num_splits: int,
    tile_m: int,
    tile_n: int,
    headdim_v: Optional[int] = None,
    pack_gqa: Optional[bool] = False,
    q_stage: int = 1,
    cluster_shape_m: int = 1,
    causal: bool = False,
    enable_pdl: bool = False,
    sort: bool = False,
    seqlen_k_new: int = 0,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    leftpad_k: Optional[torch.Tensor] = None,
    seqlen_k_per_split: Optional[int] = None,
    zfill_padded_output: bool = True,
    total_q: Optional[int] = None,
    use_clc_scheduler: bool = False,
    ctas_per_sm: int = 1,
    min_blocks_floor: Optional[Tuple[int, int]] = None,
    decode_window_left: Optional[int] = None,
) -> SchedulerMetadataTensorsTorch:
    device = None
    for t in [cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k]:
        if t is not None:
            device = t.device
            break
    if device is None:
        raise ValueError(
            "At least one of cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k must be provided on device"
        )
    if headdim_v is None:
        headdim_v = headdim

    # Override enable_pdl (not supported yet)
    enable_pdl = False

    assert not sort, "LPT batch sort not yet implemented"

    if seqlen_k_per_split is not None:
        assert seqlen_k_per_split % tile_n == 0, "seqlen per split must be divisible by tile_n"
        n_blocks_per_split = seqlen_k_per_split // tile_n
        n_blocks_total = (max_seqlen_k + seqlen_k_new + tile_n - 1) // tile_n
        splits_needed = (n_blocks_total + n_blocks_per_split - 1) // n_blocks_per_split
        assert num_splits >= splits_needed, (
            f"seqlen_k_per_split={seqlen_k_per_split} needs num_splits>={splits_needed}, "
            f"got {num_splits}"
        )
    else:
        n_blocks_per_split = None

    is_split_kv = num_splits > 1
    needs_prepare_kernel = is_split_kv or causal or sort

    if needs_prepare_kernel:
        num_m_blocks = torch.empty(num_batch, dtype=torch.int32, device=device)
        num_splits_dynamic = torch.empty(num_batch, dtype=torch.int32, device=device)
        virtual_batch_idx = (
            torch.empty(num_batch, dtype=torch.int32, device=device) if sort else None
        )
        num_nheads_in_l2 = (
            torch.empty(num_batch, dtype=torch.int32, device=device) if causal else None
        )
        tile_count_semaphore = (
            torch.empty(1, dtype=torch.int32, device=device) if not use_clc_scheduler else None
        )

        num_warps = min((num_batch + 30) // 31, 32)
        num_warps = 1 << (num_warps - 1).bit_length()

        cache_key = (
            num_warps,
            tile_m,
            tile_n,
            nheads,
            nheads_kv,
            headdim,
            headdim_v,
            causal,
            pack_gqa,
            enable_pdl,
            sort,
            cu_seqlens_q is not None,
            cu_seqlens_k is not None,
            cu_seqlens_k_new is not None,
            seqused_q is not None,
            seqused_k is not None,
            leftpad_k is not None,
            num_m_blocks is not None,
            num_splits_dynamic is not None,
            virtual_batch_idx is not None,
            num_nheads_in_l2 is not None,
            tile_count_semaphore is not None,
            n_blocks_per_split is not None,
            decode_window_left is not None,
            zfill_padded_output,
            ctas_per_sm,
            min_blocks_floor,
        )

        if _needs_compile(_get_scheduler_metadata.compile_cache, cache_key):
            (
                num_m_blocks_cute,
                num_splits_dynamic_cute,
                virtual_batch_idx_cute,
                num_nheads_in_l2_cute,
                tile_count_semaphore_cute,
                cu_seqlens_q_cute,
                cu_seqlens_k_cute,
                cu_seqlens_k_new_cute,
                seqused_q_cute,
                seqused_k_cute,
                leftpad_k_cute,
            ) = [
                to_cute_tensor(t, assumed_align=4) if t is not None else None
                for t in (
                    num_m_blocks,
                    num_splits_dynamic,
                    virtual_batch_idx,
                    num_nheads_in_l2,
                    tile_count_semaphore,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    cu_seqlens_k_new,
                    seqused_q,
                    seqused_k,
                    leftpad_k,
                )
            ]
            scheduler = FlashPrepareScheduler(
                num_warps,
                tile_m,
                tile_n,
                nheads,
                nheads_kv,
                headdim,
                headdim_v,
                causal,
                packgqa=pack_gqa,
                sort=sort,
                zfill_padded_output=zfill_padded_output,
                ctas_per_sm=ctas_per_sm,
                min_blocks_floor=min_blocks_floor,
            )
            _get_scheduler_metadata.compile_cache[cache_key] = cute.compile(
                scheduler,
                max_seqlen_q,
                max_seqlen_k,
                seqlen_k_new,
                cu_seqlens_q_cute,
                cu_seqlens_k_cute,
                cu_seqlens_k_new_cute,
                seqused_q_cute,
                seqused_k_cute,
                leftpad_k_cute,
                num_batch,
                num_splits,
                tile_count_semaphore_cute,
                num_m_blocks_cute,
                num_splits_dynamic_cute,
                virtual_batch_idx_cute,
                num_nheads_in_l2_cute,
                n_blocks_per_split,
                decode_window_left,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        if not is_fake_mode():
            _get_scheduler_metadata.compile_cache[cache_key](
                max_seqlen_q,
                max_seqlen_k,
                seqlen_k_new,
                cu_seqlens_q,
                cu_seqlens_k,
                cu_seqlens_k_new,
                seqused_q,
                seqused_k,
                leftpad_k,
                num_batch,
                num_splits,
                tile_count_semaphore,
                num_m_blocks,
                num_splits_dynamic,
                virtual_batch_idx,
                num_nheads_in_l2,
                n_blocks_per_split,
                decode_window_left,
            )
    else:
        num_m_blocks = None
        num_splits_dynamic = None
        virtual_batch_idx = None
        num_nheads_in_l2 = None
        tile_count_semaphore = None

    qhead_per_kvhead = nheads // nheads_kv
    # binary-search hint; only consumed by the single-tile scheduler above this batch
    has_varlen_info = (
        cu_seqlens_q is not None or seqused_q is not None
    )
    needs_compute_tile_cumsum = (
        has_varlen_info
        and num_batch > BIN_BATCH_SEARCH_THRESH
        and tile_count_semaphore is None
    )
    if needs_compute_tile_cumsum:
        cu_total_m_blocks, cu_total_splits_m_blocks = _compute_tile_cumsum(
            num_m_blocks=num_m_blocks,
            cu_seqlens=cu_seqlens_q,
            seqused=seqused_q,
            num_splits_dynamic=num_splits_dynamic,
            virtual_batch_idx=virtual_batch_idx,
            tile_size=tile_m,
            q_stage=q_stage,
            cluster_shape_m=cluster_shape_m,
            qhead_per_kvhead=qhead_per_kvhead,
            pack_gqa=bool(pack_gqa),
        )
    else:
        cu_total_m_blocks, cu_total_splits_m_blocks = None, None

    blocks_to_batch_idx = None
    if USE_BLOCKS_TO_BATCH and cu_total_m_blocks is not None:
        blocks_to_batch_idx = _compute_blocks_to_batch(
            cu_total_m_blocks,
            _blocks_to_batch_size(
                total_q if total_q is not None else num_batch * max_seqlen_q,
                num_batch, tile_m, qhead_per_kvhead, pack_gqa,
            ),
            cu_total_m_blocks.device,
        )

    return SchedulerMetadataTensorsTorch(
        num_m_blocks_ptr=num_m_blocks,
        num_splits_dynamic_ptr=num_splits_dynamic,
        virtual_batch_idx_ptr=virtual_batch_idx,
        num_nheads_in_l2_ptr=num_nheads_in_l2,
        tile_count_semaphore=tile_count_semaphore,
        cu_total_m_blocks=cu_total_m_blocks,
        cu_total_splits_m_blocks=cu_total_splits_m_blocks,
        blocks_to_batch_idx=blocks_to_batch_idx,
    )


_get_scheduler_metadata.compile_cache = get_jit_cache("scheduler_metadata")


def get_scheduler_metadata(
    max_seqlen_q: int,
    max_seqlen_k: int,
    nheads: int,
    nheads_kv: int,
    headdim: int,
    num_splits: int,
    headdim_v: Optional[int] = None,
    pack_gqa: Optional[int] = None,
    causal: bool = False,
    window_size_left: Optional[int] = None,
    window_size_right: Optional[int] = None,
    seqlen_k_new: int = 0,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    leftpad_k: Optional[torch.Tensor] = None,
    seqlen_k_per_split: Optional[int] = None,
    _arch: Optional[int] = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> SchedulerMetadataTensorsTorch:
    """Prepares metadata tensors used by varlen tile schedulers (SingleTileVarlenScheduler
    and DynamicPersistentVarlenScheduler)

    Explanation of selected args:
        num_splits: maximum number of splits per batch entry that the prepare kernel can emit
        dtype: attention input dtype for config selection.
        seqlen_k_per_split: for bitwise reproducibility between forward and backward, can fix
            an exact seqlen_k per split; num_splits is calculated accordingly.

    Returns
        SchedulerMetadataTensorsTorch, a named tuple including:
        - num_splits_dynamic_ptr: per-batch num_splits
        - num_nheads_in_l2_ptr: used for head swizzle to avoid l2 cache thrashing
        - tile_count_semaphore: the global semaphore used by DynamicPersistentVarlenScheduler atomic
            incrementation. The kernel resets it at exit, so metadata can be reused across launches
            ordered on one stream, but not by launches that may run concurrently.
        - cu_total_m_blocks: cumsum tensor counting total m_blocks, used for binary batch search with large batch_size
        - cu_total_splits_m_blocks: complementary cumsum tensor used for binary batch search and to
            extract dynamic num splits in the absense of num_splits_dynamic_ptr
    """
    arch = _get_device_arch() if _arch is None else _arch
    if headdim_v is None:
        headdim_v = headdim

    batch_sizes = {}
    if cu_seqlens_q is not None:
        batch_sizes["cu_seqlens_q"] = cu_seqlens_q.shape[0] - 1
    if cu_seqlens_k is not None:
        batch_sizes["cu_seqlens_k"] = cu_seqlens_k.shape[0] - 1
    if seqused_q is not None:
        batch_sizes["seqused_q"] = seqused_q.shape[0]
    if seqused_k is not None:
        batch_sizes["seqused_k"] = seqused_k.shape[0]
    assert batch_sizes, (
        "get_scheduler_metadata requires at least one of "
        "cu_seqlens_q/cu_seqlens_k/seqused_q/seqused_k"
    )
    num_batch = next(iter(batch_sizes.values()))
    assert all(b == num_batch for b in batch_sizes.values()), (
        f"inconsistent batch size across inputs: {batch_sizes}"
    )
    device = next(
        t.device for t in (cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k) if t is not None
    )

    causal, local, window_size_left, window_size_right = _resolve_causal_local_window(
        causal, window_size_left, window_size_right
    )

    # Caller-built metadata serves the standard kernel; SwapAB builds its own.
    config = select_fwd_config(
        _get_fwd_inputs(
            device_arch=arch, num_sms=get_num_sms_for_selection(device.index, arch),
            dtype=dtype,
            head_dim=headdim, head_dim_v=headdim_v,
            num_heads=nheads, num_heads_kv=nheads_kv,
            batch_size=num_batch,
            total_q=num_batch * max_seqlen_q, total_k=num_batch * max_seqlen_k,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
            seqlen_k_per_split=seqlen_k_per_split,
            causal=causal, local=local,
            window_size_left=window_size_left, window_size_right=window_size_right,
            has_cu_seqlens_q=cu_seqlens_q is not None,
            has_cu_seqlens_k=cu_seqlens_k is not None,
            has_seqused_q=seqused_q is not None,
            has_seqused_k=seqused_k is not None,
            has_caller_scheduler_metadata=True,
            pack_gqa=pack_gqa, num_splits=num_splits,
        )._replace(requested_use_swapab=False)
    )

    return _get_scheduler_metadata(
        num_batch,
        max_seqlen_q,
        max_seqlen_k,
        nheads,
        nheads_kv,
        headdim,
        config.num_splits,
        config.tile_m,
        config.tile_n,
        headdim_v=headdim_v,
        pack_gqa=config.pack_gqa,
        q_stage=config.q_stage,
        causal=causal,
        enable_pdl=False,  # pdl not yet enabled
        sort=False,  # LPT batch sort not yet enabled
        seqlen_k_new=seqlen_k_new,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        cu_seqlens_k_new=cu_seqlens_k_new,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        leftpad_k=leftpad_k,
        seqlen_k_per_split=seqlen_k_per_split,
        zfill_padded_output=True,
        use_clc_scheduler=config.use_clc_scheduler,
    )
