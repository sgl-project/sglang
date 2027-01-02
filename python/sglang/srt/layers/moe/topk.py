# Copyright 2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from __future__ import annotations

import contextlib
import contextvars
import functools
import logging
import math
from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import (
    TYPE_CHECKING,
    Callable,
    NamedTuple,
    Optional,
    Protocol,
    Tuple,
    TypeGuard,
    Union,
    runtime_checkable,
)

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.ops.moe.dsv4 import mask_topk_ids
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb import expert_location_dispatch
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location_dispatch import (
    ExpertLocationDispatchInfo,
    solve_lplb_prob,
    topk_ids_logical_to_physical,
    topk_ids_logical_to_physical_and_record,
)
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.layers.moe import (
    get_moe_a2a_backend,
    is_moe_input_scattered_across_dp_ranks,
)
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackendLike,
    RoutingMethodType,
    current_shared_experts,
    has_per_rank_fused_shared_slots,
    is_draft_moe_model,
)
from sglang.srt.live_update.lifecycle import Stage, mark_stage
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_forward,
    get_lora,
    get_parallel,
    get_server_args,
    process_model_config,
)
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils import (
    cpu_has_amx_support,
    get_bool_env_var,
    get_compiler_backend,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_gfx942_supported,
    is_gfx1250_supported,
    is_hip,
    is_mlu,
    is_musa,
    is_npu,
    is_sail,
    is_xpu,
)
from sglang.srt.utils.aiter import use_aiter

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()

if TYPE_CHECKING:
    from sglang.srt.layers.quantization import QuantizationConfig


logger = logging.getLogger(__name__)
_is_cuda = is_cuda()
_is_hip = is_hip()
_is_gfx95 = is_gfx95_supported()
_is_gfx942 = is_gfx942_supported()
_is_gfx1250 = is_gfx1250_supported()
_is_cpu = is_cpu()
_is_cpu_amx_available = cpu_has_amx_support()
_is_xpu = is_xpu()
_is_npu = is_npu()
_is_mlu = is_mlu()
_use_aiter = use_aiter()
_is_musa = is_musa()
_is_sail = is_sail()

if _is_mlu:
    import torch_mlu_ops

    from sglang.kernels.ops.moe import round_robin_mlu


def _compile_unless_batch_invariant(**compile_kwargs):
    """torch.compile a routing function, but run it eagerly in batch-invariant mode.

    Inductor tunes the generated kernels (block sizes, reduction splits) by timing
    on first use, so the summation order of the routing scores, and with it the
    selected experts, can differ between server starts and with the batch.
    Deterministic inference needs the eager kernels, whose order is fixed.
    """

    def decorator(fn):
        compiled = torch.compile(fn, **compile_kwargs)
        # Also kept out of an outer trace (--enable-torch-compile compiles the whole
        # forward), which would otherwise inline the eager function and generate kernels.
        eager = torch.compiler.disable(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if is_batch_invariant_mode_enabled():
                return wrapper.eager(*args, **kwargs)
            return wrapper.compiled(*args, **kwargs)

        wrapper.compiled = compiled
        wrapper.eager = eager
        return wrapper

    return decorator


# Epsilon added to the top-k weight sum before renormalization, matching the
# DeepSeek reference gate (modeling_deepseek.py: `topk_weight.sum(...) + 1e-20`)
# and flashinfer's trtllm routing kernels (mSumEpsilon). With sigmoid scoring
# plus a selection bias, a token whose selected experts all have deeply negative
# router logits can have every gathered sigmoid weight underflow to exactly
# zero; a bare division then yields 0/0 = NaN and poisons the token's output
# row. For healthy tokens the sum is >= sigmoid(logit_max) >> 1e-20, so results
# are unchanged. The renormalization is performed in float32 (the reference gate
# computes the whole gate in fp32); the epsilon underflows to zero in float16.
_RENORMALIZE_SUM_EPSILON = 1e-20

# Experimental: skip the HIP padded-token routing-weight masking entirely.
# Padded (CUDA-graph) rows are discarded downstream and the MoE combine is
# per-token, so zeroing their weights is in principle unnecessary. Gated off by
# default because it is a numerics-affecting change that must be validated with
# an accuracy run before becoming the default.
_skip_hip_pad_mask = get_bool_env_var("SGLANG_MORI_NO_PAD_MASK", "False")


def _use_rocm_triton_softmax_topk(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    correction_bias: Optional[torch.Tensor],
    num_shared_topk_slots: int,
    packed_out: Optional[torch.Tensor],
) -> bool:
    """Use the lower-latency Triton router for Qwen3.5 and Qwen3-Next
    decode-sized rows."""
    return (
        _use_aiter
        and _is_gfx95
        and hidden_states.shape[1] in (2048, 4096)
        and hidden_states.dtype == torch.bfloat16
        and gating_output.shape[0] <= 128
        and gating_output.shape[1] == 512
        and gating_output.dtype == torch.bfloat16
        and topk == 10
        and correction_bias is None
        and num_shared_topk_slots == 0
        and packed_out is None
    )


# Above this, topk_gating is slower than fused_topk on GPU time. On gfx942 aiter's
# shared-memory kernel (used above 1024 rows) already loses: 17.0 vs 13.5 us at 4096
# rows, while the E=512 kernel wins at 1024 (6.5 vs 10.8 us).
_AITER_TOPK_GATING_MAX_ROWS = 4096
_AITER_TOPK_GATING_MAX_ROWS_GFX942 = 1024


def _use_aiter_topk_gating_softmax(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    correction_bias: Optional[torch.Tensor],
    num_fused_shared_experts: int,
    packed_out: Optional[torch.Tensor],
) -> bool:
    # fused_topk has no ASM router for (512, 10); topk_gating has an E=512
    # kernel since aiter#5334. Hidden sizes 8192 (Qwen3.8), 2560
    # (Qwen3.8-Flash-Next) and 4096 (Qwen3.5-397B-A17B) limit this to those models.
    max_rows = (
        _AITER_TOPK_GATING_MAX_ROWS if _is_gfx95 else _AITER_TOPK_GATING_MAX_ROWS_GFX942
    )
    return (
        _use_aiter
        and _aiter_topk_gating is not None
        and (_is_gfx95 or _is_gfx942)
        and hidden_states.shape[1] in (2560, 4096, 8192)
        and hidden_states.dtype == torch.bfloat16
        and gating_output.shape[1] == 512
        and gating_output.dtype == torch.bfloat16
        and topk == 10
        and gating_output.is_contiguous()
        and gating_output.shape[0] <= max_rows
        and correction_bias is None
        and num_fused_shared_experts == 0
        and packed_out is None
    )


if _is_cuda:
    try:
        from flashinfer.fused_moe import fused_topk_deepseek as _fused_topk_deepseek

        from sglang.srt.utils.custom_op import register_custom_op

        @register_custom_op(
            op_name="fused_topk_deepseek",
            mutates_args=["topk_weights", "topk_ids"],
        )
        def fused_topk_deepseek(
            gating_output: torch.Tensor,
            correction_bias: torch.Tensor,
            num_expert_group: int,
            topk_group: int,
            topk: int,
            scaling_factor: float,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            launch_with_pdl: bool,
        ) -> None:
            _fused_topk_deepseek(
                gating_output,
                correction_bias,
                num_expert_group,
                topk_group,
                topk,
                scaling_factor,
                topk_weights,
                topk_ids,
                launch_with_pdl,
            )

    except ImportError:
        fused_topk_deepseek = None

if _is_cuda or _is_hip or _is_xpu:
    if _is_xpu:
        # XPU has no tvm_ffi; use the AOT symbols from sgl_kernel directly.
        # topk_sigmoid was aligned with the post-#28715 CUDA signature in
        # sgl-kernel-xpu#285.
        from sgl_kernel import topk_sigmoid, topk_softmax
    else:
        from sglang.kernels.ops.moe import topk_softmax
_aiter_topk_gating = None
if _use_aiter:
    try:
        import aiter
        from aiter import biased_grouped_topk as aiter_biased_grouped_topk
        from aiter.fused_moe import fused_topk as aiter_fused_topk
    except ImportError:
        raise ImportError("aiter is required when SGLANG_USE_AITER is set to True")
    _aiter_topk_gating = getattr(aiter, "topk_gating", None)
    from sglang.kernels.ops.gemm.router_gemv_hip import rocm_router_reduce_partials
    from sglang.kernels.ops.moe.rocm_dsv4_tp_router import (
        RouterSortInput,
        router_gate_quant,
    )
    from sglang.kernels.ops.moe.rocm_router_gate import (
        rocm_router_gate,
        rocm_router_gate_supports,
    )
if _is_musa:
    try:
        from mate import moe_fused_gate
    except ImportError:
        raise ImportError("mate is required for the biased grouped topk.")

    from sglang.srt.hardware_backend.musa.kernels.topk import topk_sigmoid, topk_softmax

# -------------------------------- TopKConfig ---------------------------------------


@dataclass
class TopKConfig:
    top_k: int  # Ordinary output width: routed experts plus shared TopK slots.
    use_grouped_topk: bool = False
    topk_group: Optional[int] = None
    num_expert_group: Optional[int] = None
    renormalize: bool = True
    shared_experts: SharedExpertsConfig = SharedExpertsConfig()
    custom_routing_function: Optional[Callable] = None
    correction_bias: Optional[torch.Tensor] = None
    torch_native: bool = False
    routed_scaling_factor: Optional[float] = None
    apply_routed_scaling_factor_on_output: bool = False
    # Absolute appended weight for global AITER slots; a multiplier on the
    # router's shared weights on the other standard path.
    fused_shared_experts_scaling_factor: Optional[float] = None
    output_format: Optional[TopKOutputFormat] = None
    runner_backend: Optional[MoeRunnerBackendLike] = None
    routing_method_type: Optional[RoutingMethodType] = None
    scoring_func: str = "softmax"
    # sqrtsoftplus through log1p with NaNs ranked first (DeepSeek-V4.1 routing).
    sqrtsoftplus_log1p: bool = False
    # Let the fused router also emit FlashInfer routed-MoE packed ids.
    fused_gate_packed_ids: bool = False
    # Draft-side MoE blocks set this False so they never write the target's
    # process-global routed-experts capture buffer.
    allow_routed_experts_capture: bool = True
    # Lazy materialization still needs the producer's solver and capture slot.
    layer_id: Optional[int] = None
    # Routed-expert width before appending shared-expert slots.
    routed_top_k: Optional[int] = None
    # Test-time norm calibration ("Watch Your Norms", Eq. 4 token_alpha).
    norm_calibration: str = "none"
    k_train: Optional[int] = None
    is_draft: bool = False
    _correction_bias_dtype_cache: Optional[torch.Tensor] = field(
        default=None, init=False, repr=False, compare=False
    )
    _correction_bias_cache_key: Optional[Tuple] = field(
        default=None, init=False, repr=False, compare=False
    )
    _sigmoid_pad_mask_eligible: bool = field(
        default=False, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self._sigmoid_pad_mask_eligible = (
            _is_cuda
            and not _use_aiter
            and self.scoring_func == "sigmoid"
            and _is_ergo_model()
        )

    def __post_init__(self) -> None:
        if self.routed_top_k is None:
            self.routed_top_k = self.top_k - self.num_shared_topk_slots

    @property
    def num_shared_topk_slots(self) -> int:
        return self.shared_experts.num_shared_topk_slots

    @mark_stage(Stage.WEIGHTS)
    def correction_bias_for_dtype(self, dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Return correction bias in ``dtype``, reusing a per-TopK lazy copy."""
        correction_bias = self.correction_bias
        if correction_bias is None or correction_bias.dtype == dtype:
            return correction_bias

        # Weight loaders update parameters in place. Including the version in
        # the key prevents an early access from retaining pre-load contents.
        cache_key = (
            correction_bias.data_ptr(),
            correction_bias._version,
            correction_bias.device,
            correction_bias.dtype,
            dtype,
        )
        if self._correction_bias_cache_key != cache_key:
            self._correction_bias_dtype_cache = correction_bias.to(dtype=dtype)
            self._correction_bias_cache_key = cache_key
        return self._correction_bias_dtype_cache


# -------------------------------- TopKOutput ---------------------------------------


class TopKOutputChecker:
    @staticmethod
    def format_is_standard(
        topk_output: TopKOutput,
    ) -> TypeGuard[Union[StandardTopKOutput, StandardTopKOutputPacked]]:
        return isinstance(topk_output, (StandardTopKOutput, StandardTopKOutputPacked))

    @staticmethod
    def format_is_bypassed(topk_output: TopKOutput) -> TypeGuard[BypassedTopKOutput]:
        return isinstance(topk_output, BypassedTopKOutput)

    @staticmethod
    def format_is_packed(topk_output: TopKOutput) -> TypeGuard[PackedTopKOutput]:
        return isinstance(topk_output, PackedTopKOutput)


class TopKOutputFormat(IntEnum):
    STANDARD = auto()
    BYPASSED = auto()
    PACKED = auto()


@runtime_checkable
class TopKOutput(Protocol):
    """Protocol for top-k outputs in different formats."""

    @property
    def format(self) -> TopKOutputFormat:
        """The format of the output."""
        ...


class StandardTopKOutput(NamedTuple):
    """Standard top-k output format."""

    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    router_logits: torch.Tensor

    @property
    def format(self) -> TopKOutputFormat:
        return TopKOutputFormat.STANDARD


# Standard top-k output plus the FlashInfer routed-MoE packed ids that
# ``moe_fused_gate`` writes; a separate type keeps the 3-tuple unpack valid.
class StandardTopKOutputPacked(NamedTuple):
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    router_logits: torch.Tensor
    packed_topk_ids: torch.Tensor

    @property
    def format(self) -> TopKOutputFormat:
        return TopKOutputFormat.STANDARD


class BypassedTopKOutput(NamedTuple):
    """Lazy routing that can be materialized or consumed by an in-kernel router."""

    hidden_states: torch.Tensor
    raw_router_logits: torch.Tensor
    topk_config: TopKConfig
    num_token_non_padded: Optional[torch.Tensor] = None
    expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None

    @property
    def format(self) -> TopKOutputFormat:
        return TopKOutputFormat.BYPASSED

    @property
    def router_logits(self) -> torch.Tensor:
        if self.expert_location_dispatch_info is not None:
            raise NotImplementedError(
                "Expert placement remapping requires materialized TopK routing; "
                "this MoE kernel routes directly from logits."
            )
        return self.raw_router_logits

    @property
    def needs_select_experts(self) -> bool:
        """Whether routing straight from logits would skip select_experts work: the
        placement remap, routed-expert capture, distribution recording or simulation."""
        return (
            self.expert_location_dispatch_info is not None
            or select_experts_hooks_enabled(self.topk_config)
        )

    def to_standard(self, layer_id: Optional[int] = None) -> StandardTopKOutput:
        """Materialize routing tensors. Used by MoE kernels that need explicit
        topk_ids / topk_weights rather than doing routing internally."""
        return select_experts(
            hidden_states=self.hidden_states,
            router_logits=self.raw_router_logits,
            topk_config=self.topk_config,
            layer_id=self.topk_config.layer_id if layer_id is None else layer_id,
            num_token_non_padded=self.num_token_non_padded,
            expert_location_dispatch_info=self.expert_location_dispatch_info,
        )


class PackedTopKOutput(NamedTuple):
    """Packed top-k output format used by FlashInfer TRT-LLM routed MoE.

    ``packed_topk_ids`` is an int32 tensor of shape (num_tokens, top_k) where each
    element encodes the expert id in the upper 16 bits and the bf16 routing
    weight bits in the lower 16 bits, matching FlashInfer's packed layout.
    """

    packed_topk_ids: torch.Tensor
    router_logits: torch.Tensor

    @property
    def format(self) -> TopKOutputFormat:
        return TopKOutputFormat.PACKED


@triton.jit
def _simulate_balanced_routing_kernel(
    topk_ids_ptr,
    topk_weights_ptr,
    num_experts,
    step,
    num_ranks,
    experts_per_rank,
    deal_offset,
    inv_k,
    seed,
    token_shard_rank,
    num_token_shards,
    stride_im,
    stride_ik,
    stride_wm,
    stride_wk,
    num_non_padded_ptr,
    to_physical_map_ptr,
    logical_count_ptr,
    num_duplicates,
    ep_rank,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    RANDOM: tl.constexpr,
    HAS_NON_PADDED: tl.constexpr = False,
    HAS_PHYSICAL_MAP: tl.constexpr = False,
):
    """One program per token: overwrite its top-k row with a balanced expert
    assignment and uniform ``1/k`` weights, in a single launch — so the
    benchmark override barely perturbs routing/MoE timing vs. the non-simulated
    path (instead of the ~5-7 small elementwise ops it replaces).

    Shapes:
    - ``topk_ids_ptr``: ``[num_tokens, K]`` (row-major; strides passed in),
      overwritten in place
    - ``topk_weights_ptr``: ``[num_tokens, K]`` (row-major; strides passed in),
      overwritten in place

    ``RANDOM=False`` is the deterministic round-robin: slot ``d = t * K + j +
    deal_offset`` goes to EP rank ``d % num_ranks`` and to expert ``(d //
    num_ranks) % experts_per_rank`` within that rank, so consecutive slots land
    on consecutive ranks. ``deal_offset`` folds in the layer offset and the
    per-shard rotation computed by the wrapper. ``RANDOM=True`` is a random
    per-token base (uniform, balanced in expectation; ``seed`` is a kernel arg,
    so it is baked at CUDA-graph capture and replays stay balanced) spread by
    ``step``; it is the only path that reads ``token_shard_rank`` /
    ``num_token_shards``, to seed scattered DP shards differently. Both emit
    global logical expert ids; ``HAS_PHYSICAL_MAP`` then maps them to physical
    slots with the replica pick of DeepGEMM's MegaGate (``(ep_rank + t * 23333)
    % logical_count``), otherwise the remap happens later in
    ``_post_process_topk_ids``."""
    t = tl.program_id(0)
    j = tl.arange(0, BLOCK_K)
    mask = j < K
    if RANDOM:
        global_t = t * num_token_shards + token_shard_rank
        base = (tl.rand(seed, global_t) * num_experts).to(tl.int32)
        gid = (base + j * step) % num_experts
    else:
        deal = t * K + j + deal_offset
        gid = (deal % num_ranks) * experts_per_rank + (
            deal // num_ranks
        ) % experts_per_rank
    w = tl.full((BLOCK_K,), inv_k, tl.float32)
    if HAS_PHYSICAL_MAP:
        count = tl.load(logical_count_ptr + gid, mask=mask, other=1)
        dup = (ep_rank + t.to(tl.int64) * 23333) % count
        gid = tl.load(
            to_physical_map_ptr + gid.to(tl.int64) * num_duplicates + dup,
            mask=mask,
            other=0,
        )
    if HAS_NON_PADDED:
        is_pad = t >= tl.load(num_non_padded_ptr)
        gid = tl.where(is_pad, -1, gid)
        w = tl.where(is_pad, 0.0, w)
    tl.store(topk_ids_ptr + t * stride_im + j * stride_ik, gid, mask=mask)
    tl.store(topk_weights_ptr + t * stride_wm + j * stride_wk, w, mask=mask)


# Per-launch seed for the uniform (RANDOM=True) path: varies across eager calls so
# the random base differs, while being baked at CUDA-graph capture (graph-safe).
_simulate_uniform_seed = 0


def _simulate_balanced_routing(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    *,
    random: bool,
    num_ranks: int = 1,
    layer_id: Optional[int] = None,
    token_shard_rank: int = 0,
    num_token_shards: int = 1,
    seed: Optional[int] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    weight_scale: float = 1.0,
    to_physical_map: Optional[torch.Tensor] = None,
    logical_count: Optional[torch.Tensor] = None,
    ep_rank: int = 0,
    round_robin_kernel: Optional[Callable] = None,
) -> None:
    """Benchmark-only fused override (in place): replace ``topk_ids`` with a
    balanced expert assignment and ``topk_weights`` with ``1/k`` using a single
    Triton kernel. ``random=False`` is round-robin; ``random=True`` is uniform.

    Shapes:
    - ``topk_ids``: ``[num_tokens, k]``, overwritten in place
    - ``topk_weights``: ``[num_tokens, k]``, overwritten in place

    ``token_shard_rank`` / ``num_token_shards`` identify this call's slice of
    the global token batch (scattered DP, and attention-TP slices under
    sequence sharding); the defaults describe one gathered buffer.

    Round-robin deals each shard's slots ``t * k + j`` over the ``num_ranks``
    EP ranks in order, with shard ``r`` starting at rank ``r`` (spread evenly
    when there are fewer shards than ranks) and at a rotated local expert
    within every rank (widened when ``num_experts`` exceeds the span covered
    by unit expert stepping plus ``rank_rotation``). Nothing cross-shard is
    read, so the result is the same under eager,
    CUDA-graph replay and two-batch overlap. Per-EP-rank load: a shard's own
    load differs by at most one slot across ranks, and is exact when its
    ``tokens * k`` is a multiple of ``num_ranks``; the total over shards is
    exact when every shard is, or when all shards hold equal counts and the
    shard count is a multiple of ``num_ranks``, and otherwise differs by at
    most one slot per shard whose ``tokens * k`` leaves a remainder. Balance is
    over logical expert blocks ``num_experts // num_ranks``: a non-trivial
    expert placement (EPLB, redundant experts) remaps it afterwards, or here
    when ``to_physical_map`` (``[num_experts, dup]`` int32) and
    ``logical_count`` (``[num_experts]`` int32) are given.

    ``seed`` is exposed for deterministic tests; production calls use a
    per-launch seed.
    """
    global _simulate_uniform_seed
    num_tokens, k = topk_ids.shape
    if num_tokens == 0 or k == 0:
        return
    assert 0 <= token_shard_rank < num_token_shards
    assert num_ranks >= 1 and num_experts % num_ranks == 0, (num_experts, num_ranks)
    experts_per_rank = num_experts // num_ranks
    # Rank rotation keeps different shards' partial tail blocks off the same
    # ranks; the expert rotation (a multiple of num_ranks, so it leaves the
    # rank untouched) keeps small batches from piling every shard's slots onto
    # the same one or two experts of each rank.
    rank_rotation = (
        token_shard_rank * max(num_ranks, num_token_shards)
    ) // num_token_shards
    # Unit expert stepping combined with rank_rotation already spans
    # num_token_shards * num_ranks + max(num_ranks, num_token_shards) slots;
    # only widen beyond that span, snapping below the uniform slot target so
    # rank_rotation's starting rank (mod num_ranks) is preserved.
    unit_span = num_token_shards * num_ranks + max(num_ranks, num_token_shards)
    if num_experts > unit_span:
        target = (token_shard_rank * num_experts) // num_token_shards
        expert_rotation = ((target - rank_rotation) // num_ranks) * num_ranks
    else:
        expert_rotation = token_shard_rank * num_ranks
    deal_offset = (
        (0 if layer_id is None else layer_id) + rank_rotation + expert_rotation
    )
    if round_robin_kernel is not None:
        return round_robin_kernel(
            topk_ids,
            topk_weights,
            num_ranks=num_ranks,
            experts_per_rank=experts_per_rank,
            deal_offset=deal_offset,
            weight=weight_scale / k,
        )
    if random and seed is None:
        seed = _simulate_uniform_seed
        _simulate_uniform_seed += 1
    elif seed is None:
        seed = 0
    _simulate_balanced_routing_kernel[(num_tokens,)](
        topk_ids,
        topk_weights,
        num_experts,
        max(num_experts // k, 1),
        num_ranks,
        experts_per_rank,
        deal_offset,
        weight_scale / k,
        seed,
        token_shard_rank,
        num_token_shards,
        topk_ids.stride(0),
        topk_ids.stride(1),
        topk_weights.stride(0),
        topk_weights.stride(1),
        num_token_non_padded if num_token_non_padded is not None else topk_ids,
        to_physical_map if to_physical_map is not None else topk_ids,
        logical_count if logical_count is not None else topk_ids,
        to_physical_map.shape[1] if to_physical_map is not None else 1,
        ep_rank,
        K=k,
        BLOCK_K=triton.next_power_of_2(k),
        RANDOM=random,
        HAS_NON_PADDED=num_token_non_padded is not None,
        HAS_PHYSICAL_MAP=to_physical_map is not None,
    )


def _is_norm_calibration_active(config: TopKConfig) -> bool:
    routed_top_k = config.routed_top_k
    return (
        config.norm_calibration == "token_alpha"
        and config.k_train is not None
        and config.k_train > 0
        and routed_top_k is not None
        and routed_top_k > 0
        and routed_top_k != config.k_train
        and config.renormalize
        and config.scoring_func == "softmax"
        and not config.use_grouped_topk
        and not config.is_draft
    )


def _should_apply_norm_calibration(
    config: TopKConfig,
    router_logits: torch.Tensor,
    topk_output: TopKOutput,
) -> bool:
    if not _is_norm_calibration_active(config):
        return False
    if not TopKOutputChecker.format_is_standard(topk_output):
        return False
    num_experts = router_logits.shape[-1]
    routed_top_k = config.routed_top_k
    assert routed_top_k is not None and config.k_train is not None
    if config.k_train > num_experts or routed_top_k > num_experts:
        return False
    if topk_output.topk_weights.shape[0] == 0:
        return False
    if topk_output.topk_weights.shape[1] < routed_top_k:
        return False
    return True


@triton.jit
def _topk_norm_calibration_kernel(
    logits_ptr,
    weights_ptr,
    stride_logits_m,
    stride_weights_m,
    E: tl.constexpr,
    BLOCK_E: tl.constexpr,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
    K_TRAIN: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < E
    z = tl.load(
        logits_ptr + pid * stride_logits_m + offs_e,
        mask=mask_e,
        other=-float("inf"),
    ).to(tl.float32)
    z_max = tl.max(z, axis=0)
    exp_z = tl.where(mask_e, tl.exp(z - z_max), 0.0)
    probs = exp_z / tl.sum(exp_z, axis=0)

    sorted_probs = tl.sort(probs, descending=True)
    mass_r = tl.sum(tl.where(offs_e < R, sorted_probs, 0.0), axis=0)
    mass_train = tl.sum(tl.where(offs_e < K_TRAIN, sorted_probs, 0.0), axis=0)
    alpha = mass_r / tl.maximum(mass_train, 1e-8)

    offs_r = tl.arange(0, BLOCK_R)
    mask_r = offs_r < R
    w_ptrs = weights_ptr + pid * stride_weights_m + offs_r
    w = tl.load(w_ptrs, mask=mask_r, other=0.0)
    w_scaled = (w.to(tl.float32) * alpha).to(w.dtype)
    tl.store(w_ptrs, w_scaled, mask=mask_r)


def _apply_topk_norm_calibration(
    router_logits: torch.Tensor,
    topk_weights: torch.Tensor,
    r: int,
    k_train: int,
) -> None:
    """Apply Eq. 4 token_alpha norm calibration in-place to routed top-r weights.

    Preserves any appended shared-expert columns ``topk_weights[:, r:]``.
    Zero CPU-GPU sync, CUDA-graph capture/replay safe.
    """
    num_tokens, num_experts = router_logits.shape[0], router_logits.shape[-1]
    if (
        _is_cuda
        and router_logits.is_cuda
        and topk_weights.is_cuda
        and router_logits.ndim == 2
        and topk_weights.ndim == 2
        and router_logits.stride(-1) == 1
        and topk_weights.stride(-1) == 1
        and num_experts <= 2048
        and not torch.compiler.is_compiling()
    ):
        _topk_norm_calibration_kernel[(num_tokens,)](
            router_logits,
            topk_weights,
            router_logits.stride(0),
            topk_weights.stride(0),
            E=num_experts,
            BLOCK_E=triton.next_power_of_2(num_experts),
            R=r,
            BLOCK_R=triton.next_power_of_2(r),
            K_TRAIN=k_train,
        )
        return

    probs = torch.softmax(router_logits.float(), dim=-1)
    top_vals = probs.topk(max(r, k_train), dim=-1, sorted=True).values
    mass_r = top_vals[:, :r].sum(dim=-1, keepdim=True)
    mass_train = top_vals[:, :k_train].sum(dim=-1, keepdim=True)
    alpha = (mass_r / mass_train.clamp_min(1e-8)).to(topk_weights.dtype)
    topk_weights[:, :r].mul_(alpha)


def _resolve_topk_norm_calibration_defaults(
    norm_calibration: Optional[str],
    k_train: Optional[int],
) -> Tuple[str, Optional[int]]:
    ctx = get_context()
    exec_published = ctx.is_config_namespace_published("exec")
    if norm_calibration is None:
        norm_calibration = (
            get_exec().moe.moe_topk_norm_calibration if exec_published else "none"
        )
    if norm_calibration not in ("none", "token_alpha"):
        raise ValueError(
            "norm_calibration must be 'none' or 'token_alpha', "
            f"got {norm_calibration!r}."
        )
    if k_train is None and exec_published:
        k_train = get_exec().moe.moe_k_train
    if k_train is None and norm_calibration == "token_alpha":
        server_args = getattr(ctx, "_server_args", None)
        if server_args is not None:
            cached_mc = getattr(server_args, "_model_config", None)
            if cached_mc is not None:
                k_train = cached_mc.k_train
            elif str(getattr(server_args, "model_path", "")).lower() not in (
                "",
                "none",
                "dummy",
            ):
                try:
                    k_train = process_model_config().k_train
                except Exception:
                    pass
    if k_train is not None and (isinstance(k_train, bool) or k_train < 1):
        raise ValueError(f"k_train must be an integer >= 1, got {k_train!r}.")
    return norm_calibration, k_train


def _can_bypass_trtllm_routing(config: TopKConfig) -> bool:
    """Match the native selector to the materialized router's policy."""
    method = config.routing_method_type
    if (
        method is None
        or method == RoutingMethodType.Unspecified
        or config.sqrtsoftplus_log1p
        or config.num_shared_topk_slots != 0
        or _is_norm_calibration_active(config)
    ):
        return False
    plain = not config.use_grouped_topk and config.correction_bias is None
    if method == RoutingMethodType.Llama4:
        return (
            plain
            and config.top_k == 1
            and not config.renormalize
            and config.custom_routing_function is not None
        )
    if config.custom_routing_function is not None:
        return False
    if method == RoutingMethodType.DeepSeekV3:
        # The biased grouped router uses sigmoid regardless of scoring_func.
        return (
            config.use_grouped_topk
            and config.correction_bias is not None
            and config.renormalize
        )
    if not plain:
        return False
    if method in (RoutingMethodType.Renormalize, RoutingMethodType.RenormalizeNaive):
        return config.scoring_func == "softmax" and config.renormalize
    if method == RoutingMethodType.Default:
        return config.scoring_func == "softmax" and not config.renormalize
    if method == RoutingMethodType.SigmoidRenorm:
        return config.scoring_func == "sigmoid" and config.renormalize
    if method == RoutingMethodType.Sigmoid:
        return config.scoring_func == "sigmoid" and not config.renormalize
    return False


# -------------------------------- TopK ---------------------------------------


def resolve_routing_inputs(
    *,
    layer_id: int,
    is_draft: bool,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
):
    if num_token_non_padded is None and has_forward_context():
        get_bound = get_forward_context().moe_num_token_non_padded
        if get_bound is not None:
            num_token_non_padded = get_bound()
    if is_draft:
        expert_location_dispatch_info = None
    elif expert_location_dispatch_info is None:
        expert_location_dispatch_info = ExpertLocationDispatchInfo.init_new(layer_id)
    return num_token_non_padded, expert_location_dispatch_info


class TopK(BaseFusedOp):
    """
    Parameters:
    --top_k: the number of routed experts selected per token. When the model being built
      fuses shared experts (``get_num_fused_shared_experts``), their columns follow: written
      by the router (``TopKConfig.num_shared_topk_slots``), or appended by Waterfill.
    --layer_id: global index of the owning layer. Required: routed-experts capture and
      per-layer EPLB state are keyed by it.
    --shared_experts: the layout of the layer that owns this router; defaults to the
      model's (``current_shared_experts``). A layer passes the view it read
      (``SharedExpertsConfig.for_layer``).
    --routed_scaling_factor: the scaling factor for routed experts in topk_weights.
    --fused_shared_experts_scaling_factor: absolute appended weight on the global AITER
      path; otherwise multiplies the router's existing shared weight under standard EP.
      Models include 1/ep_size when the per-rank shared-expert outputs are all-reduced.
    """

    def __init__(
        self,
        top_k: int,
        *,
        layer_id: int,
        is_draft: Optional[bool] = None,
        use_grouped_topk: bool = False,
        topk_group: Optional[int] = None,
        num_expert_group: Optional[int] = None,
        renormalize: bool = True,
        custom_routing_function: Optional[Callable] = None,
        scoring_func: str = "softmax",
        correction_bias: Optional[torch.Tensor] = None,
        quant_config: Optional[QuantizationConfig] = None,
        routed_scaling_factor: Optional[float] = None,
        apply_routed_scaling_factor_on_output: Optional[bool] = False,
        output_format: Optional[TopKOutputFormat] = None,
        fused_shared_experts_scaling_factor: Optional[float] = None,
        is_fp4_experts: bool = False,
        allow_routed_experts_capture: bool = True,
        sqrtsoftplus_log1p: bool = False,
        fused_gate_packed_ids: bool = False,
        shared_experts: Optional[SharedExpertsConfig] = None,
        norm_calibration: Optional[str] = None,
        k_train: Optional[int] = None,
    ):
        # NOTE: scoring_func is not used for now, but we keep it for future use
        # see https://github.com/sgl-project/sglang/pull/4505 for more details
        super().__init__()

        if use_grouped_topk:
            assert num_expert_group is not None and topk_group is not None
        # The biased grouped route (biased_grouped_topk) always scores with sigmoid.
        if use_grouped_topk and scoring_func == "softmax_noaux":
            raise NotImplementedError("softmax_noaux routing is not grouped")

        self.layer_id = layer_id
        self.is_draft = is_draft_moe_model() if is_draft is None else is_draft
        self._runner_backend_bound = False

        if shared_experts is None:
            shared_experts = current_shared_experts()
        self.enable_waterfill = shared_experts.use_waterfill
        self.waterfill_balancer = None
        num_shared_slots = shared_experts.num_shared_topk_slots

        resolved_norm_calibration, resolved_k_train = (
            _resolve_topk_norm_calibration_defaults(norm_calibration, k_train)
        )

        # Under the flashinfer_mxfp4 backend, fp4-expert ckpts take STANDARD
        # (consumes topk_ids/weights); otherwise BYPASSED. No-op on other backends.
        self.is_fp4_experts = is_fp4_experts
        self.topk_config = TopKConfig(
            top_k=top_k + num_shared_slots,
            routed_top_k=top_k,
            layer_id=layer_id,
            use_grouped_topk=use_grouped_topk,
            renormalize=renormalize,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            shared_experts=shared_experts,
            custom_routing_function=custom_routing_function,
            correction_bias=correction_bias,
            routed_scaling_factor=routed_scaling_factor,
            apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
            fused_shared_experts_scaling_factor=fused_shared_experts_scaling_factor,
            # Waterfill expands a standard top-k output.
            output_format=(
                TopKOutputFormat.STANDARD if self.enable_waterfill else output_format
            ),
            scoring_func=scoring_func,
            sqrtsoftplus_log1p=sqrtsoftplus_log1p,
            fused_gate_packed_ids=fused_gate_packed_ids,
            allow_routed_experts_capture=allow_routed_experts_capture
            and not self.is_draft,
            norm_calibration=resolved_norm_calibration,
            k_train=resolved_k_train,
            is_draft=self.is_draft,
        )
        if (
            self.topk_config.output_format == TopKOutputFormat.BYPASSED
            and _is_norm_calibration_active(self.topk_config)
        ):
            self.topk_config.output_format = TopKOutputFormat.STANDARD

    def routing_inputs(self):
        return resolve_routing_inputs(layer_id=self.layer_id, is_draft=self.is_draft)

    def _resolve_routing_inputs(
        self, num_token_non_padded, expert_location_dispatch_info
    ):
        return resolve_routing_inputs(
            layer_id=self.layer_id,
            is_draft=self.is_draft,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
        )

    def bind_runner_backend(
        self,
        runner_backend: Optional[MoeRunnerBackendLike],
        *,
        routing_method_type: Optional[RoutingMethodType] = None,
    ) -> None:
        """Associate the owning experts once; repeating the same association is safe."""
        if self._runner_backend_bound:
            if (
                runner_backend != self.topk_config.runner_backend
                or routing_method_type != self.topk_config.routing_method_type
            ):
                raise RuntimeError("TopK cannot bind a different MoE runner backend.")
            return
        self._runner_backend_bound = True
        self.topk_config.runner_backend = runner_backend
        self.topk_config.routing_method_type = routing_method_type
        self.topk_config.fused_gate_packed_ids &= (
            runner_backend is not None and runner_backend.is_flashinfer_mxfp4()
        )
        if self.topk_config.output_format is not None:
            return
        if get_moe_a2a_backend().is_megamoe() or _is_norm_calibration_active(
            self.topk_config
        ):
            output_format = TopKOutputFormat.STANDARD
        elif runner_backend is not None and (
            runner_backend.is_flashinfer_trtllm()
            and _can_bypass_trtllm_routing(self.topk_config)
            or runner_backend.is_flashinfer_mxfp4()
            and not self.is_fp4_experts
        ):
            output_format = (
                TopKOutputFormat.STANDARD
                if runner_backend.is_experimental_sgl_trtllm()
                and get_lora().enable_lora
                else TopKOutputFormat.BYPASSED
            )
        else:
            output_format = TopKOutputFormat.STANDARD
        self.topk_config.output_format = output_format

    def _apply_waterfill(self, topk_output: TopKOutput, num_tokens: int) -> TopKOutput:
        if self.enable_waterfill and self.waterfill_balancer is None:
            raise RuntimeError(
                "Waterfill TopK must be prepared by ModelRunner before forward."
            )
        if self.waterfill_balancer is None:
            return topk_output
        assert TopKOutputChecker.format_is_standard(topk_output)
        return self.waterfill_balancer.expand_topk(topk_output, num_tokens)

    def forward_musa(self, *args, **kwargs) -> TopKOutput:
        # MUSA follows the CUDA path explicitly: select_experts branches on
        # _is_musa internally (hardware_backend.musa topk kernels), so the
        # native path would bypass them.
        return self.forward_cuda(*args, **kwargs)

    def _torch_compile_forward(self, num_tokens: int) -> Optional[Callable]:
        # torch.compile of the native TopK only pays off at bs=1; for larger
        # batches keep the current optimized dispatch (see MultiPlatformOp
        # history: the compiled path regressed bs > 1).
        return self.forward_native if num_tokens == 1 else None

    def _finalize_topk_output(
        self,
        router_logits: torch.Tensor,
        topk_output: TopKOutput,
        num_tokens: int,
    ) -> TopKOutput:
        logits = (
            topk_output.router_logits
            if TopKOutputChecker.format_is_standard(topk_output)
            and topk_output.router_logits is not None
            else router_logits
        )
        if _should_apply_norm_calibration(self.topk_config, logits, topk_output):
            assert TopKOutputChecker.format_is_standard(topk_output)
            assert (
                self.topk_config.routed_top_k is not None
                and self.topk_config.k_train is not None
            )
            _apply_topk_norm_calibration(
                logits,
                topk_output.topk_weights,
                self.topk_config.routed_top_k,
                self.topk_config.k_train,
            )
        return self._apply_waterfill(topk_output, num_tokens)

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        num_token_non_padded: Optional[torch.Tensor] = None,
        expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
        dynamic_expert_bias: Optional[torch.Tensor] = None,
        router_logits_partials: Optional[torch.Tensor] = None,
    ) -> TopKOutput:
        num_token_non_padded, expert_location_dispatch_info = (
            self._resolve_routing_inputs(
                num_token_non_padded, expert_location_dispatch_info
            )
        )
        if router_logits_partials is not None:
            _reduce_router_partials(router_logits_partials, router_logits)
        self.topk_config.torch_native = True
        topk_output = select_experts(
            hidden_states=hidden_states,
            layer_id=self.layer_id,
            router_logits=router_logits,
            topk_config=self.topk_config,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
            dynamic_expert_bias=dynamic_expert_bias,
        )
        return self._finalize_topk_output(
            router_logits, topk_output, hidden_states.shape[0]
        )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        num_token_non_padded: Optional[torch.Tensor] = None,
        expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
        dynamic_expert_bias: Optional[torch.Tensor] = None,
        router_logits_partials: Optional[torch.Tensor] = None,
    ) -> TopKOutput:
        """router_logits_partials (ROCm decode router): fp32 split-K partials whose
        fixed-order sum is the logits; router_logits is then a buffer the fused gate
        fills, and any other reader first reduces the partials into it."""
        explicit_dispatch_info = expert_location_dispatch_info is not None
        num_token_non_padded, expert_location_dispatch_info = (
            self._resolve_routing_inputs(
                num_token_non_padded, expert_location_dispatch_info
            )
        )
        if dynamic_expert_bias is not None:
            output_format = TopKOutputFormat.STANDARD
        elif self.topk_config.output_format is not None:
            output_format = self.topk_config.output_format
        else:
            raise RuntimeError(
                "TopK requires the owning experts' runner backend or an explicit output format."
            )

        requires_remapping = expert_location_dispatch_info is not None and (
            explicit_dispatch_info
            or is_expert_remapping_enabled()
            or expert_location_dispatch_info.ep_dispatch_algorithm in ("fake", "lp")
        )
        if (
            router_logits_partials is not None
            and output_format != TopKOutputFormat.STANDARD
        ):
            _reduce_router_partials(router_logits_partials, router_logits)
            router_logits_partials = None

        if output_format == TopKOutputFormat.BYPASSED:
            return BypassedTopKOutput(
                hidden_states=hidden_states,
                raw_router_logits=router_logits,
                topk_config=self.topk_config,
                num_token_non_padded=num_token_non_padded,
                expert_location_dispatch_info=(
                    expert_location_dispatch_info if requires_remapping else None
                ),
            )
        else:
            self.topk_config.torch_native = False
            with use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            ):
                topk_output = select_experts(
                    hidden_states=hidden_states,
                    layer_id=self.layer_id,
                    router_logits=router_logits,
                    topk_config=self.topk_config,
                    num_token_non_padded=num_token_non_padded,
                    expert_location_dispatch_info=expert_location_dispatch_info,
                    dynamic_expert_bias=dynamic_expert_bias,
                    router_logits_partials=router_logits_partials,
                )
        return self._finalize_topk_output(
            router_logits, topk_output, hidden_states.shape[0]
        )

    def forward_cpu(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        num_token_non_padded: Optional[torch.Tensor] = None,
        expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
        dynamic_expert_bias: Optional[torch.Tensor] = None,
    ) -> TopKOutput:
        num_token_non_padded, expert_location_dispatch_info = (
            self._resolve_routing_inputs(
                num_token_non_padded, expert_location_dispatch_info
            )
        )
        topk_output = select_experts(
            hidden_states=hidden_states,
            layer_id=self.layer_id,
            router_logits=router_logits,
            topk_config=self.topk_config,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
            dynamic_expert_bias=dynamic_expert_bias,
        )
        return self._finalize_topk_output(
            router_logits, topk_output, hidden_states.shape[0]
        )

    def forward_npu(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        num_token_non_padded: Optional[torch.Tensor] = None,
        expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
        dynamic_expert_bias: Optional[torch.Tensor] = None,
    ) -> TopKOutput:
        # Built-in NPU gates and select_experts keep valid, distinct expert ids on
        # every row (padded rows only get zero weights); custom routers may not.
        get_forward().set(
            "npu_moe_valid_topk_ids",
            self.topk_config.custom_routing_function is None,
        )
        num_token_non_padded, expert_location_dispatch_info = (
            self._resolve_routing_inputs(
                num_token_non_padded, expert_location_dispatch_info
            )
        )
        if dynamic_expert_bias is not None:
            self.topk_config.torch_native = False
            return select_experts(
                hidden_states=hidden_states,
                layer_id=self.layer_id,
                router_logits=router_logits,
                topk_config=self.topk_config,
                num_token_non_padded=num_token_non_padded,
                expert_location_dispatch_info=expert_location_dispatch_info,
                dynamic_expert_bias=dynamic_expert_bias,
            )

        from sglang.srt.hardware_backend.npu.moe.topk import fused_topk_npu

        return fused_topk_npu(
            hidden_states=hidden_states,
            router_logits=router_logits,
            topk_config=self.topk_config,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
            layer_id=self.layer_id,
        )

    def empty_topk_output(
        self, device: torch.device, *, layer_id: Optional[int] = None
    ) -> TopKOutput:
        """Return an empty topk output for a rank with zero tokens this forward.

        Target layers call their owning ``LPLBSolver.solve(empty)`` so this
        rank participates in the EP all-reduce even without tokens. Draft
        layers skip the target solver. The optional ``layer_id`` is retained
        for caller compatibility; the router's owning layer determines the solver.
        """
        if not self.is_draft:
            layer_id = self.layer_id
            # Skip the full ExpertLocationDispatchInfo allocation — we only
            # need the per-layer solver to participate in the EP all-reduce.
            from sglang.srt.eplb.lplb_solver import get_global_lplb_solver

            lplb_solver = get_global_lplb_solver(layer_id)
            if lplb_solver is not None:
                lplb_solver.solve(
                    torch.empty(
                        (0, self.topk_config.top_k),
                        dtype=torch.int32,
                        device=device,
                    )
                )
        topk = self.topk_config.top_k - self.topk_config.num_shared_topk_slots
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            topk_weights = torch.empty((0, topk), dtype=torch.float32, device=device)
            topk_ids = torch.full((0, topk), -1, dtype=torch.int32, device=device)
        # FIXME: router_logits should be of size (0, num_experts)
        router_logits = torch.empty((0, topk), dtype=torch.float32, device=device)
        topk_output = StandardTopKOutput(topk_weights, topk_ids, router_logits)
        if has_per_rank_fused_shared_slots(self.topk_config.num_shared_topk_slots):
            n = self.topk_config.num_shared_topk_slots
            topk_output = topk_output._replace(
                topk_ids=topk_output.topk_ids.new_empty(
                    (0, topk_output.topk_ids.shape[-1] + n)
                ),
                topk_weights=topk_output.topk_weights.new_empty(
                    (0, topk_output.topk_weights.shape[-1] + n)
                ),
            )
        return self._apply_waterfill(topk_output, 0)

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        *,
        num_token_non_padded: Optional[torch.Tensor] = None,
        expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
        dynamic_expert_bias: Optional[torch.Tensor] = None,
    ) -> TopKOutput:
        num_token_non_padded, expert_location_dispatch_info = (
            self._resolve_routing_inputs(
                num_token_non_padded, expert_location_dispatch_info
            )
        )
        # [NOTE] XPU device support for topk kernels
        #   - support 'topk_softmax' and 'topk_sigmoid'
        #   - support up to 8 top-k and 256 experts
        self.topk_config.torch_native = not (
            self.topk_config.top_k <= 8 and router_logits.shape[1] <= 256
        )

        return select_experts(
            hidden_states=hidden_states,
            layer_id=self.layer_id,
            router_logits=router_logits,
            topk_config=self.topk_config,
            num_token_non_padded=num_token_non_padded,
            expert_location_dispatch_info=expert_location_dispatch_info,
            dynamic_expert_bias=dynamic_expert_bias,
        )


# ------------------------------- TopK implementation -------------------------------------


def fused_topk_torch_native(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    correction_bias: torch.Tensor = None,
    scoring_func: str = "softmax",
):
    def scoring_func_impl(gating_output: torch.Tensor) -> torch.Tensor:
        # softmax_noaux differs from softmax only in where the bias applies,
        # which the correction_bias branch below already models.
        if scoring_func in ("softmax", "softmax_noaux"):
            return gating_output.softmax(dim=-1)
        elif scoring_func == "sigmoid":
            return gating_output.sigmoid()
        elif scoring_func == "sqrtsoftplus":
            return F.softplus(gating_output).sqrt()
        else:
            raise ValueError(f"Invalid scoring function: {scoring_func}")

    if correction_bias is not None:
        n_routed_experts = gating_output.shape[-1]
        scores = scoring_func_impl(gating_output)
        scores_for_choice = scores.view(
            -1, n_routed_experts
        ) + correction_bias.unsqueeze(0)
        topk_ids = torch.topk(scores_for_choice, k=topk, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_ids)
    else:
        assert hidden_states.shape[0] == gating_output.shape[0], (
            f"Number of tokens mismatch, {hidden_states.shape=} vs {gating_output.shape=}"
        )
        M, _ = hidden_states.shape
        topk_weights = torch.empty(
            M, topk, dtype=torch.float32, device=hidden_states.device
        )
        topk_ids = torch.empty(M, topk, dtype=torch.int32, device=hidden_states.device)
        topk_weights = scoring_func_impl(gating_output.float())
        topk_weights, topk_ids = torch.topk(topk_weights, topk, dim=-1)

    if renormalize:
        # fp32 like the reference gate (the epsilon is not representable in
        # fp16); the sum dtype and the division's type promotion upcast inside
        # the existing kernels, so no extra cast launch is needed
        topk_weights = topk_weights / (
            topk_weights.sum(dim=-1, keepdim=True, dtype=torch.float32)
            + _RENORMALIZE_SUM_EPSILON
        )
    return topk_weights, topk_ids


def fused_topk_softmax_torch_raw_logits(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
):
    assert hidden_states.shape[0] == gating_output.shape[0], (
        f"Number of tokens mismatch, {hidden_states.shape=} vs {gating_output.shape=}"
    )

    _, topk_ids = torch.topk(gating_output, k=topk, dim=-1, sorted=False)
    logits = gating_output.float()
    topk_weights = logits.gather(1, topk_ids)
    if renormalize:
        topk_weights = F.softmax(topk_weights, dim=-1, dtype=torch.float32)

    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


def fused_topk_cpu(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    correction_bias: torch.Tensor = None,
    scoring_func: str = "softmax",
    routed_scaling_factor: Optional[float] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
    num_fused_shared_experts: int = 0,
    packed_out: Optional[torch.Tensor] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
):
    if num_fused_shared_experts != 0:
        raise ValueError(
            f"num_fused_shared_experts must be 0 for CPU fused topk, got: {num_fused_shared_experts}"
        )
    if apply_routed_scaling_factor_on_output:
        raise ValueError(
            "apply_routed_scaling_factor_on_output is not supported for CPU fused topk"
        )
    if packed_out is not None:
        raise ValueError("packed_out is not supported for CPU fused topk")
    if num_token_non_padded is not None:
        raise ValueError("num_token_non_padded is not supported for CPU fused topk")
    if correction_bias is not None and correction_bias.dtype != torch.float32:
        correction_bias = correction_bias.to(torch.float32)

    if scoring_func == "softmax":
        topk_weights, topk_ids = torch.ops.sgl_kernel.topk_softmax_cpu(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=topk,
            renormalize=renormalize,
            correction_bias=correction_bias,
        )
    elif scoring_func == "sigmoid":
        topk_weights, topk_ids = torch.ops.sgl_kernel.topk_sigmoid_cpu(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=topk,
            renormalize=renormalize,
            correction_bias=correction_bias,
        )
    elif scoring_func == "sqrtsoftplus":
        topk_weights, topk_ids = torch.ops.sgl_kernel.topk_sqrtsoftplus_cpu(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=topk,
            renormalize=renormalize,
            correction_bias=correction_bias,
        )
    else:
        # Fall back to the torch-native impl for the rest
        return fused_topk_torch_native(
            hidden_states,
            gating_output,
            topk,
            renormalize,
            correction_bias=correction_bias,
            scoring_func=scoring_func,
        )

    return topk_weights, topk_ids


def apply_topk_weights_cpu(need_apply, topk_weights, inputs):
    if not need_apply:
        return inputs, topk_weights

    # TODO: fuse below processing in fused_experts_cpu kernel
    inputs = inputs * topk_weights.to(inputs.dtype)
    topk_weights = torch.ones_like(
        topk_weights, dtype=torch.float32
    )  # clear topk_weights as already applied

    return inputs, topk_weights


def fused_topk(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    correction_bias: Optional[torch.Tensor] = None,
    scoring_func: str = "softmax",
    routed_scaling_factor: Optional[float] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
    num_fused_shared_experts: int = 0,
    packed_out: Optional[torch.Tensor] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
):
    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"

    M, _ = hidden_states.shape

    topk_weights = torch.empty(
        M, topk, dtype=torch.float32, device=hidden_states.device
    )
    topk_ids = torch.empty(M, topk, dtype=torch.int32, device=hidden_states.device)

    if scoring_func == "softmax":
        use_rocm_triton = _use_rocm_triton_softmax_topk(
            hidden_states,
            gating_output,
            topk,
            correction_bias,
            num_fused_shared_experts,
            packed_out,
        )
        if _use_aiter and not use_rocm_triton:
            if _use_aiter_topk_gating_softmax(
                hidden_states,
                gating_output,
                topk,
                correction_bias,
                num_fused_shared_experts,
                packed_out,
            ):
                _aiter_topk_gating(
                    topk_weights,
                    topk_ids,
                    gating_output,
                    correction_bias=None,
                    need_renorm=renormalize,
                    routed_scaling_factor=1.0,
                    score_func="softmax",
                )
            else:
                # Use fused_topk instead of topk_softmax to auto dispatch to the correct kernel
                topk_weights, topk_ids = aiter_fused_topk(
                    hidden_states,
                    gating_output,
                    topk,
                    renormalize,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                )
        # ===== TO BE REFACTORED ====
        elif packed_out is not None:
            # Fused gating + routed pack (SGLANG_OPT_LORA_FUSED_TOPK_PACK): the router
            # also writes the FlashInfer packed topk in the same launch.
            from sglang.kernels.ops.moe.moe_fused_gate import (
                moe_fused_gate as _jit_moe_fused_gate,
            )

            topk_weights, topk_ids = _jit_moe_fused_gate(
                gating_output,
                None,
                topk,
                scoring_func="softmax",
                renormalize=renormalize,
                num_token_non_padded=num_token_non_padded,
                packed_out=packed_out,
            )
        # ===== END TO BE REFACTORED ====
        elif _is_cuda or use_rocm_triton:
            # Unified Triton router (subsumes the AOT topk_softmax CUDA kernel).
            from sglang.kernels.ops.moe.moe_fused_gate import (
                moe_fused_gate as _jit_moe_fused_gate,
            )

            topk_weights, topk_ids = _jit_moe_fused_gate(
                gating_output,
                None,
                topk,
                scoring_func="softmax",
                renormalize=renormalize,
            )
        else:
            topk_softmax(
                topk_weights,
                topk_ids,
                gating_output,
                renormalize,
            )
    elif scoring_func == "sigmoid":
        if _use_aiter and correction_bias is not None:
            aiter_biased_grouped_topk(
                gating_output,
                correction_bias.to(dtype=gating_output.dtype),
                topk_weights,
                topk_ids,
                num_expert_group=1,
                topk_group=1,
                need_renorm=renormalize,
            )
            if apply_routed_scaling_factor_on_output:
                topk_weights *= (
                    routed_scaling_factor if routed_scaling_factor is not None else 1.0
                )
        elif _is_cuda or _is_hip:
            # Unified Triton router (subsumes the AOT topk_sigmoid CUDA kernel).
            from sglang.kernels.ops.moe.moe_fused_gate import (
                moe_fused_gate as _jit_moe_fused_gate,
            )

            bias_fp32 = (
                correction_bias.to(torch.float32)
                if correction_bias is not None
                else torch.zeros(
                    gating_output.shape[1],
                    dtype=torch.float32,
                    device=gating_output.device,
                )
            )
            topk_weights, topk_ids = _jit_moe_fused_gate(
                gating_output,
                bias_fp32,
                topk,
                scoring_func="sigmoid",
                renormalize=renormalize,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
            )
        else:
            if num_fused_shared_experts > 1:
                raise ValueError(
                    "sigmoid topk supports at most one fused shared expert"
                )
            scale = (
                routed_scaling_factor
                if (
                    apply_routed_scaling_factor_on_output
                    and routed_scaling_factor is not None
                )
                else 1.0
            )
            topk_sigmoid(
                topk_weights,
                topk_ids,
                gating_output,
                renormalize,
                correction_bias,
                scale,
                num_fused_shared_experts,
            )
    else:
        raise ValueError(f"Invalid scoring function: {scoring_func}")

    return topk_weights, topk_ids


# This is used by the Deepseek V2/V3/R1 series models
@_compile_unless_batch_invariant(
    dynamic=True, backend=get_compiler_backend(), disable=_is_npu
)
def grouped_topk_gpu(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: Optional[int] = None,
    topk_group: Optional[int] = None,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: Optional[float] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
    scoring_func: str = "softmax",
):
    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"

    if scoring_func == "softmax":
        scores = torch.softmax(gating_output, dim=-1)
    elif scoring_func == "sigmoid":
        scores = gating_output.sigmoid()
    else:
        raise ValueError(f"Unsupported scoring function: {scoring_func}")

    num_token = scores.shape[0]
    num_experts = scores.shape[1]
    group_scores = (
        scores.view(num_token, num_expert_group, -1).max(dim=-1).values
    )  # [n, n_group]
    group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[
        1
    ]  # [n, top_k_group]
    group_mask = torch.zeros_like(group_scores)  # [n, n_group]
    group_mask.scatter_(1, group_idx, 1)  # [n, n_group]
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_token, num_expert_group, scores.shape[-1] // num_expert_group)
        .reshape(num_token, -1)
    )  # [n, e]
    tmp_scores = scores.masked_fill(~score_mask.bool(), 0.0)  # [n, e]
    topk_weights, topk_ids = torch.topk(
        tmp_scores,
        k=topk,
        dim=-1,
        sorted=(True if num_fused_shared_experts > 0 else False),
    )
    if num_fused_shared_experts:
        topk_ids[:, -1] = torch.randint(
            low=num_experts,
            high=num_experts + num_fused_shared_experts,
            size=(topk_ids.size(0),),
            dtype=topk_ids.dtype,
            device=topk_ids.device,
        )
        if routed_scaling_factor is not None:
            topk_weights[:, -1] = (
                topk_weights[:, :-1].sum(dim=-1) if renormalize else 1.0
            ) / routed_scaling_factor

    if renormalize:
        # fp32 like the reference gate (the epsilon is not representable in
        # fp16); the sum dtype and the division's type promotion upcast inside
        # the existing kernels, so no extra cast launch is needed
        topk_weights_sum = (
            topk_weights.sum(dim=-1, keepdim=True, dtype=torch.float32)
            if num_fused_shared_experts == 0
            else topk_weights[:, :-1].sum(dim=-1, keepdim=True, dtype=torch.float32)
        )
        topk_weights = topk_weights / (topk_weights_sum + _RENORMALIZE_SUM_EPSILON)
    if apply_routed_scaling_factor_on_output:
        topk_weights *= routed_scaling_factor

    topk_weights, topk_ids = topk_weights.to(torch.float32), topk_ids.to(torch.int32)

    return topk_weights, topk_ids


def grouped_topk_cpu(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: Optional[int] = None,
    topk_group: Optional[int] = None,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: Optional[float] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
    scoring_func: str = "softmax",
):
    assert not apply_routed_scaling_factor_on_output
    if scoring_func != "softmax":
        raise ValueError(f"Unsupported scoring function: {scoring_func}")

    return torch.ops.sgl_kernel.grouped_topk_cpu(
        hidden_states,
        gating_output,
        topk,
        renormalize,
        num_expert_group,
        topk_group,
        num_fused_shared_experts,
        routed_scaling_factor,
        # num_token_non_padded must be None since it is not supported in kernel
        num_token_non_padded=None,
    )


def grouped_topk_xpu(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: Optional[int] = None,
    topk_group: Optional[int] = None,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: Optional[float] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
    scoring_func: str = "softmax",
):
    num_experts = gating_output.shape[1]
    experts_per_group = (
        num_experts // num_expert_group if num_expert_group else num_experts
    )

    # moe_fused_gate kernel ensures that num_experts/num_expert_group does not exceed MAX_VPT=32 now.
    if experts_per_group <= 32 and is_power_of_two(num_experts):
        from sgl_kernel import moe_fused_gate

        return moe_fused_gate(
            gating_output.to(torch.float32),
            None,  # without bias
            num_expert_group,
            topk_group,
            topk,
            renormalize=renormalize,
            scoring_func=scoring_func,
            num_fused_shared_experts=num_fused_shared_experts,
            routed_scaling_factor=(
                routed_scaling_factor if routed_scaling_factor is not None else 1.0
            ),
            apply_routed_scaling_factor_on_output=bool(
                apply_routed_scaling_factor_on_output
            ),
        )

    # use default implementation
    return grouped_topk_gpu(
        hidden_states,
        gating_output,
        topk,
        renormalize,
        num_expert_group,
        topk_group,
        num_fused_shared_experts,
        routed_scaling_factor,
        apply_routed_scaling_factor_on_output,
        scoring_func,
    )


def _add_correction_bias(
    scores: torch.Tensor, correction_bias: torch.Tensor
) -> torch.Tensor:
    """Add a shared [E] or per-token [T, E] bias to routing scores."""
    bias = (
        correction_bias.unsqueeze(0) if correction_bias.ndim == 1 else correction_bias
    )
    return scores + bias


@_compile_unless_batch_invariant(
    dynamic=True, backend=get_compiler_backend(), disable=_is_npu
)
def biased_topk_impl(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    scoring_func: str = "sigmoid",
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: Optional[float] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
):
    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"

    if scoring_func == "sigmoid":
        scores = gating_output.sigmoid()
    elif scoring_func == "sqrtsoftplus":
        scores = torch.nn.functional.softplus(gating_output).sqrt()

    num_experts = scores.shape[1]

    scores_for_choice = _add_correction_bias(scores, correction_bias)
    _, topk_ids = torch.topk(
        scores_for_choice,
        k=topk,
        dim=-1,
        sorted=(True if num_fused_shared_experts > 0 else False),
    )
    topk_weights = scores.gather(1, topk_ids)

    if num_fused_shared_experts:
        topk_ids[:, -1] = torch.randint(
            low=num_experts,
            high=num_experts + num_fused_shared_experts,
            size=(topk_ids.size(0),),
            dtype=topk_ids.dtype,
            device=topk_ids.device,
        )
        if routed_scaling_factor is not None:
            topk_weights[:, -1] = (
                topk_weights[:, :-1].sum(dim=-1) if renormalize else 1.0
            ) / routed_scaling_factor

    if renormalize:
        # fp32 like the reference gate (the epsilon is not representable in
        # fp16); the sum dtype and the division's type promotion upcast inside
        # the existing kernels, so no extra cast launch is needed
        topk_weights_sum = (
            topk_weights.sum(dim=-1, keepdim=True, dtype=torch.float32)
            if num_fused_shared_experts == 0
            else topk_weights[:, :-1].sum(dim=-1, keepdim=True, dtype=torch.float32)
        )
        topk_weights = topk_weights / (topk_weights_sum + _RENORMALIZE_SUM_EPSILON)
    if apply_routed_scaling_factor_on_output:
        topk_weights *= routed_scaling_factor

    topk_weights, topk_ids = topk_weights.to(torch.float32), topk_ids.to(torch.int32)
    return topk_weights, topk_ids


def _reduce_router_partials(
    router_logits_partials, router_logits: torch.Tensor
) -> None:
    """Fill router_logits from the ROCm split-K partials for a reader other than the fused
    gate; a RouterSortInput carries no partials (its logits are complete)."""
    if not isinstance(router_logits_partials, RouterSortInput):
        rocm_router_reduce_partials(router_logits_partials, router_logits)


def biased_topk_jit_kernel_impl(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    scoring_func: str = "sigmoid",
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: Optional[float] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
    packed_out: Optional[torch.Tensor] = None,
    sqrtsoftplus_log1p: bool = False,
    router_logits_partials: Optional[torch.Tensor] = None,
    num_shared_append: int = 0,
    dp_real_rows: Optional[torch.Tensor] = None,
    padded_id: Optional[int] = None,
    mask_padded_rows: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """num_shared_append is only workable when router_logits_partials is not None
    and it is only used by rocm_router_gate. padded_id also takes the aiter gate to
    rocm_router_gate, which writes it, with weight 0, into the rows from
    num_token_non_padded on"""
    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"
    assert num_shared_append == 0 or router_logits_partials is not None

    if _use_aiter and scoring_func == "sqrtsoftplus" and num_fused_shared_experts == 0:
        assert packed_out is None, "aiter topk_gating cannot emit packed ids"
        if isinstance(router_logits_partials, RouterSortInput):
            # DeepSeek-V4 TP router: the gate also emits the stage1 quant its sort takes
            routed = router_gate_quant(
                gating_output,
                correction_bias,
                topk,
                renormalize,
                routed_scaling_factor,
                sort_input=router_logits_partials,
                num_shared=num_shared_append,
                num_token_non_padded=num_token_non_padded,
            )
            if routed is not None:
                return routed
            # the same routes, shared slots included, without the quant
            return rocm_router_gate(
                gating_output,
                correction_bias,
                topk,
                renormalize,
                routed_scaling_factor,
                num_shared=num_shared_append,
            )
        if router_logits_partials is not None or padded_id is not None:
            # ROCm decode router: split-K reduce + gate in one launch
            return rocm_router_gate(
                gating_output,
                correction_bias,
                topk,
                renormalize,
                routed_scaling_factor,
                partials=router_logits_partials,
                num_shared=num_shared_append,
                num_token_non_padded=(
                    num_token_non_padded if padded_id is not None else None
                ),
                padded_id=0 if padded_id is None else padded_id,
            )

        from aiter import topk_gating

        num_tokens = gating_output.shape[0]
        topk_weights = torch.empty(
            (num_tokens, topk), dtype=torch.float32, device=gating_output.device
        )
        topk_ids = torch.empty(
            (num_tokens, topk), dtype=torch.int32, device=gating_output.device
        )

        topk_gating(
            topk_weights,
            topk_ids,
            gating_output,
            correction_bias,
            renormalize,
            routed_scaling_factor,
            score_func="sqrtsoftplus",
        )

        return topk_weights, topk_ids

    else:
        assert router_logits_partials is None
        from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

        # DeepSeek-V4 stores e_score_correction_bias in bf16 (for the aiter
        # sqrtsoftplus topk path). moe_fused_gate upcasts the bias to fp32
        # in-register, so pass it through directly rather than allocating a fresh
        # fp32 copy of this static routing bias on every MoE invocation.
        topk_weights, topk_ids = moe_fused_gate(
            gating_output,
            correction_bias,
            topk=topk,
            scoring_func=scoring_func,
            num_fused_shared_experts=num_fused_shared_experts,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
            num_token_non_padded=(
                num_token_non_padded
                if (
                    _fused_gate_masks_padded_rows(scoring_func)
                    if mask_padded_rows is None
                    else mask_padded_rows
                )
                else None
            ),
            # Optional FlashInfer routed-MoE packed ids, written in the same launch.
            packed_out=packed_out,
            sqrtsoftplus_log1p=sqrtsoftplus_log1p,
            dp_real_rows=dp_real_rows,
        )
        topk_weights, topk_ids = (
            topk_weights.to(torch.float32),
            topk_ids.to(torch.int32),
        )
        return topk_weights, topk_ids


def biased_topk_xpu(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    scoring_func: str = "sigmoid",
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: Optional[float] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"

    num_rows, _ = gating_output.shape
    device = gating_output.device

    output = torch.empty(num_rows, topk, dtype=torch.float32, device=device)
    indices = torch.empty(num_rows, topk, dtype=torch.int32, device=device)

    from sgl_kernel import biased_topk

    biased_topk(
        gating_output,
        correction_bias,
        output,
        indices,
        topk,
        scoring_func,
        num_fused_shared_experts,
        renormalize,
        routed_scaling_factor=(routed_scaling_factor if routed_scaling_factor else 1.0),
        apply_routed_scaling_factor_on_output=bool(
            apply_routed_scaling_factor_on_output
        ),
    )

    return output, indices


@_compile_unless_batch_invariant(
    dynamic=True, backend=get_compiler_backend(), disable=_is_npu
)
def biased_grouped_topk_impl(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: Optional[int] = None,
    topk_group: Optional[int] = None,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: Optional[float] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
):
    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"

    scores = gating_output.sigmoid()
    num_token = scores.shape[0]
    num_experts = scores.shape[1]
    scores_for_choice = _add_correction_bias(scores, correction_bias)
    group_scores = (
        scores_for_choice.view(num_token, num_expert_group, -1)
        .topk(2, dim=-1)[0]
        .sum(dim=-1)
    )  # [n, n_group]
    group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[
        1
    ]  # [n, top_k_group]
    group_mask = torch.zeros_like(group_scores)  # [n, n_group]
    group_mask.scatter_(1, group_idx, 1)  # [n, n_group]
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_token, num_expert_group, scores.shape[-1] // num_expert_group)
        .reshape(num_token, -1)
    )  # [n, e]
    tmp_scores = scores_for_choice.masked_fill(
        ~score_mask.bool(), float("-inf")
    )  # [n, e]
    _, topk_ids = torch.topk(
        tmp_scores,
        k=topk,
        dim=-1,
        sorted=(True if num_fused_shared_experts > 0 else False),
    )
    topk_weights = scores.gather(1, topk_ids)

    if num_fused_shared_experts:
        topk_ids[:, -1] = torch.randint(
            low=num_experts,
            high=num_experts + num_fused_shared_experts,
            size=(topk_ids.size(0),),
            dtype=topk_ids.dtype,
            device=topk_ids.device,
        )

    if renormalize:
        # fp32 like the reference gate (the epsilon is not representable in
        # fp16); the sum dtype and the division's type promotion upcast inside
        # the existing kernels, so no extra cast launch is needed
        topk_weights_sum = (
            topk_weights.sum(dim=-1, keepdim=True, dtype=torch.float32)
            if num_fused_shared_experts == 0
            else topk_weights[:, :-1].sum(dim=-1, keepdim=True, dtype=torch.float32)
        )
        topk_weights = topk_weights / (topk_weights_sum + _RENORMALIZE_SUM_EPSILON)
    if apply_routed_scaling_factor_on_output:
        topk_weights *= routed_scaling_factor

    if num_fused_shared_experts:
        topk_weights[:, -1] = fused_shared_expert_weight(
            routed_scaling_factor=routed_scaling_factor,
            fused_in_topk=bool(apply_routed_scaling_factor_on_output),
        )

    topk_weights, topk_ids = topk_weights.to(torch.float32), topk_ids.to(torch.int32)

    return topk_weights, topk_ids


from sglang.kernels.ops.moe.fill_padded_rows import (
    _can_fuse_padded_region,
    _fill_dp_pad_rows,
    _fill_padded_rows,
)


def is_power_of_two(n):
    return n > 0 and math.log2(n).is_integer()


def is_expert_remapping_enabled() -> bool:
    # A real logical->physical mapping only exists when EPLB is enabled, the
    # initial expert placement is non-trivial, or there are redundant physical
    # experts. Otherwise the map is identity and the remap must be skipped (it is
    # both unnecessary and not well-defined over the padded region of topk_ids).

    try:
        get_server_args()  # probes that a config is published
    except ValueError:
        # Global server args are not initialized outside the server runtime
        # (e.g. in unit tests that call select_experts directly). In that case
        # there is no EPLB mapping, so the remap must be skipped.
        return False
    return (
        get_exec().moe.enable_eplb
        or get_exec().moe.init_expert_location != "trivial"
        or get_exec().moe.ep_num_redundant_experts > 0
    )


# Routers whose correction bias ranks the experts while the weights stay bias-free.
_BIASED_SCORING_FUNCS = ("sqrtsoftplus", "sigmoid", "softmax_noaux")

# A context variable, so the mark stays with the call that set it: another thread
# or task routing a fused-MoE layer meanwhile does not see it.
_megamoe_routing_active = contextvars.ContextVar(
    "megamoe_routing_active", default=False
)


@contextlib.contextmanager
def megamoe_routing():
    """Marks the routing of a call that aiter MegaMoE dispatches. Under the megamoe
    backend a layer can still fall back to the fused MoE (rows past the MTPR, layers
    without MegaMoE weights), which must keep in-range ids with zeroed weights."""
    token = _megamoe_routing_active.set(True)
    try:
        yield
    finally:
        _megamoe_routing_active.reset(token)


def megamoe_topk_masks_padded_rows(topk_config: TopKConfig) -> bool:
    """Whether select_experts gives the padded rows of an aiter MegaMoE layer the
    out-of-range expert id its dispatch drops, weight and all. In-range ids and
    zeroed weights are only needed by a remap table, the distribution recorder,
    the fused shared experts, a call outside megamoe_routing() or
    MegaMoEGfx1250, whose dispatch has no dropped id."""
    return (
        _is_hip
        and not _is_gfx1250
        and _megamoe_routing_active.get()
        and topk_config.shared_experts.num_fused_shared_experts == 0
        and get_moe_a2a_backend().is_megamoe()
        and not is_expert_remapping_enabled()
        and get_exec().moe.expert_distribution_recorder_mode is None
    )


def _fused_gate_masks_padded_rows(scoring_func: str) -> bool:
    # Sigmoid is excluded: a padding count bypasses moe_fused_gate's radix fast
    # path, and HIP fills padded ids with 0, not -1.
    return (
        _is_cuda
        and not _use_aiter
        and scoring_func in ("sqrtsoftplus", "softmax_noaux")
    )


def _is_ergo_model() -> bool:
    try:
        config = process_model_config()
    except Exception:
        return False
    return getattr(getattr(config, "hf_config", None), "model_type", None) == "ergo"


def _sigmoid_gate_masks_padded_rows(
    topk_config: TopKConfig,
    gating_output: torch.Tensor,
    topk: int,
    num_fused_shared_experts: int,
    num_token_non_padded: Optional[torch.Tensor],
) -> bool:
    if (
        not topk_config._sigmoid_pad_mask_eligible
        or topk_config.scoring_func != "sigmoid"
    ):
        return False
    if (
        num_token_non_padded is None
        or not num_token_non_padded.is_cuda
        or num_token_non_padded.dtype != torch.int32
        or num_token_non_padded.numel() != 1
    ):
        return False
    from sglang.kernels.ops.moe import moe_route_warp

    return (
        gating_output.is_cuda
        and gating_output.dim() == 2
        and moe_route_warp.covered(
            gating_output.dtype,
            gating_output.shape[1],
            topk,
            topk_config.scoring_func,
            num_fused_shared_experts,
            1,
            1,
        )
    )


def _fused_gate_emits_packed_ids(
    scoring_func: str,
    num_shared_topk_slots: int,
    expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo],
    routing_overridden: bool,
    enabled: bool,
) -> bool:
    # The pack is taken from the router's final values, so every condition past
    # the caller's opt-in rules out a later rewrite of ids or weights.
    return (
        enabled
        and _fused_gate_masks_padded_rows(scoring_func)
        and expert_location_dispatch_info is None
        and num_shared_topk_slots == 0
        and not routing_overridden
    )


def _padded_row_mask(
    x: torch.Tensor, num_token_non_padded: torch.Tensor
) -> torch.Tensor:
    rows = torch.arange(
        x.shape[0],
        dtype=num_token_non_padded.dtype,
        device=x.device,
    )
    return rows >= num_token_non_padded


def _mask_topk_ids_padded_region(
    topk_ids: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor] = None,
    fill_value: int = -1,
) -> None:
    if num_token_non_padded is None:
        return
    if topk_ids.shape[0] == 0:
        return
    if not topk_ids.is_cuda:
        if _is_npu:
            return
        topk_ids.masked_fill_(
            _padded_row_mask(topk_ids, num_token_non_padded)[:, None], fill_value
        )
        return
    # TODO: let the kernel support other dtypes
    if _is_cuda and topk_ids.dtype == torch.int32 and fill_value == -1:
        # Shared columns can widen the row beyond MaskKernel's single warp.
        if topk_ids.shape[1] <= 32:
            mask_topk_ids(topk_ids, num_token_non_padded)
        elif not num_token_non_padded.is_cuda:
            topk_ids[int(num_token_non_padded) :].fill_(fill_value)
        elif _can_fuse_padded_region(topk_ids):
            _fill_padded_rows(topk_ids, num_token_non_padded, fill_value)
        else:
            topk_ids[_padded_row_mask(topk_ids, num_token_non_padded), :] = fill_value
    elif _is_npu:
        return
    elif _can_fuse_padded_region(topk_ids):
        _fill_padded_rows(topk_ids, num_token_non_padded, fill_value)
    else:
        topk_ids[_padded_row_mask(topk_ids, num_token_non_padded), :] = fill_value


def _resolve_dp_real_rows() -> Optional[torch.Tensor]:
    """Real rows per DP rank when the MoE input is a MAX_LEN DP gather."""
    if not has_forward_context():
        return None
    get_rows = get_forward_context().moe_dp_real_rows
    return get_rows() if get_rows is not None else None


@dataclass
class _DpPadRows:
    """The padding rows of a MAX_LEN DP gather, to route to no expert.

    ``masked`` is set once a router call has done it, so select_experts skips its
    own mask launch.
    """

    real_rows: torch.Tensor
    masked: bool = False


def _dp_pad_rows_gate_kwargs(dp_pad_rows: Optional[_DpPadRows]) -> dict:
    """Hand the DP padding rows to a moe_fused_gate call, which masks them."""
    if dp_pad_rows is None:
        return {}
    dp_pad_rows.masked = True
    return {"dp_real_rows": dp_pad_rows.real_rows}


def _mask_topk_ids_dp_pad_rows(
    topk_ids: torch.Tensor, dp_real_rows: torch.Tensor
) -> None:
    """Route the padding rows of a MAX_LEN DP-gathered MoE input to no expert.

    The gather hands every DP rank's padded slot to the router. The fused MoE
    skips -1 ids, so padding rows load no expert weights and contribute zeros.
    """
    if topk_ids.shape[0] == 0:
        return
    if _can_fuse_padded_region(topk_ids):
        _fill_dp_pad_rows(topk_ids, dp_real_rows, -1)
        return
    num_rows = topk_ids.shape[0]
    num_ranks = dp_real_rows.numel()
    if num_ranks == 0 or num_rows % num_ranks != 0:
        raise ValueError(
            f"{num_rows} rows do not split into {num_ranks} equal DP slots"
        )
    rows = torch.arange(num_rows, device=topk_ids.device)
    rows_per_rank = num_rows // num_ranks
    live = rows % rows_per_rank < dp_real_rows[rows // rows_per_rank]
    topk_ids.masked_fill_(~live[:, None], -1)


def _zero_topk_weights_padded_region(
    topk_weights: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor] = None,
):
    if num_token_non_padded is None:
        return
    if not topk_weights.is_cuda:
        topk_weights.masked_fill_(
            _padded_row_mask(topk_weights, num_token_non_padded)[:, None], 0.0
        )
        return
    if _can_fuse_padded_region(topk_weights):
        _fill_padded_rows(topk_weights, num_token_non_padded, 0.0)
        return
    topk_weights[_padded_row_mask(topk_weights, num_token_non_padded), :] = 0.0


def _sail_topk_ids_need_int64_masking(topk_ids: torch.Tensor) -> bool:
    """Whether SAIL's DeepEP-family dispatch left int32 ids to widen and mask.

    Only call this on SAIL: it imports the platform package.
    """
    from sglang.srt.hardware_backend.sail.moe.topk_ids import need_int64_masking

    return need_int64_masking(topk_ids)


def _mask_topk_ids_padded_region_to_int64(
    topk_ids: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return masked int64 IDs; int32 inputs on SAIL use the fused kernel."""
    if num_token_non_padded is not None and _is_sail:
        from sglang.srt.hardware_backend.sail.moe.topk_ids import (
            mask_padded_region_to_int64,
        )

        masked = mask_padded_region_to_int64(topk_ids, num_token_non_padded)
        if masked is not None:
            return masked
    topk_ids = topk_ids.to(torch.int64)
    _mask_topk_ids_padded_region(topk_ids, num_token_non_padded)
    return topk_ids


@_compile_unless_batch_invariant(dynamic=True, backend=get_compiler_backend())
def _biased_grouped_topk_postprocess(
    topk_ids, expert_location_dispatch_info, num_token_non_padded, cast_to_int64=False
):
    topk_ids = topk_ids_logical_to_physical(topk_ids, expert_location_dispatch_info)
    if cast_to_int64:
        return _mask_topk_ids_padded_region_to_int64(topk_ids, num_token_non_padded)
    _mask_topk_ids_padded_region(topk_ids, num_token_non_padded)
    return topk_ids


def biased_grouped_topk_gpu(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: Optional[int] = None,
    topk_group: Optional[int] = None,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: Optional[float] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
    dp_pad_rows: Optional[_DpPadRows] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_tokens = gating_output.shape[0]
    num_experts = gating_output.shape[1]
    experts_per_group = (
        num_experts // num_expert_group if num_expert_group else num_experts
    )
    dynamic_bias = correction_bias.ndim == 2

    # topk for routed experts only (shared experts are appended separately below)
    topk_routed = topk - num_fused_shared_experts
    # The JIT router accepts one shared bias vector, not per-token bias rows.
    if (
        not dynamic_bias
        and (
            (_is_cuda and num_expert_group and num_expert_group > 1)
            # ROCm also admits single-group routing; CUDA's condition is unchanged.
            or (_is_hip and num_expert_group)
        )
    ) and envs.SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK.get():
        # Opt-in: unified Triton router for DeepSeek-V3 grouped routing. Bit-exact
        # with the flashinfer/AOT paths on DeepSeek-V3.2 e2e (validated); handles any
        # experts-per-group (no <=32 cap). Off by default — see the env-var comment.
        from sglang.kernels.ops.moe.moe_fused_gate import (
            moe_fused_gate as jit_grouped_gate,
        )

        # The kernel wants the total width; off aiter, topk already counts the
        # num_fused_shared_experts slots it writes.
        #
        # AITER folds this route even when no shared slots are requested.
        return jit_grouped_gate(
            gating_output,
            correction_bias.to(dtype=torch.float32),
            topk + num_fused_shared_experts if _use_aiter else topk,
            scoring_func="sigmoid",
            num_fused_shared_experts=num_fused_shared_experts,
            renormalize=renormalize,
            routed_scaling_factor=(
                routed_scaling_factor if routed_scaling_factor is not None else 1.0
            ),
            apply_routed_scaling_factor_on_output=(
                _use_aiter or bool(apply_routed_scaling_factor_on_output)
            ),
            num_expert_group=num_expert_group,
            topk_group=topk_group,
        )
    if _is_cuda and not dynamic_bias and num_expert_group and num_expert_group > 1:
        # One-warp-per-token CUDA router (same selection as flashinfer's
        # fused_topk_deepseek, ties to the lowest id); shared columns carry
        # fused_shared_expert_weight like the branch below.
        from sglang.kernels.ops.moe import moe_route_warp

        if moe_route_warp.covered(
            gating_output.dtype,
            gating_output.shape[1],
            topk,
            "sigmoid",
            num_fused_shared_experts,
            num_expert_group,
            topk_group,
        ) and moe_route_warp.bias_layout_ok(correction_bias):
            return moe_route_warp.moe_route_warp(
                gating_output,
                correction_bias,
                topk,
                scoring_func="sigmoid",
                num_fused_shared_experts=num_fused_shared_experts,
                renormalize=renormalize,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=bool(
                    apply_routed_scaling_factor_on_output
                ),
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                **_dp_pad_rows_gate_kwargs(dp_pad_rows),
            )
    if (
        _is_cuda
        and fused_topk_deepseek is not None
        # flashinfer always renormalizes the selected weights
        and renormalize
        and is_power_of_two(num_experts)
        # SAIL's torch backend reports as CUDA, but flashinfer topk asserts
        # sm >= 89, which SAIL Zhenwu 810E devices do not satisfy.
        and not _is_sail
        # flashinfer constraints (applied to routed experts only)
        and topk_routed <= 8
        and topk_group <= num_expert_group
        and topk_group * num_expert_group >= topk_routed
        and (
            (experts_per_group <= 32 and experts_per_group * topk_group <= 128)
            if num_expert_group > 1
            else num_experts <= 384
        )
        and not dynamic_bias
    ):
        # Pre-allocate output tensors (flashinfer mutates them in-place)
        topk_weights = torch.empty(
            (num_tokens, topk_routed), dtype=torch.float32, device=gating_output.device
        )
        topk_ids = torch.empty(
            (num_tokens, topk_routed), dtype=torch.int32, device=gating_output.device
        )

        # flashinfer always applies the scaling_factor internally
        scaling_factor = 1.0
        if routed_scaling_factor is not None and apply_routed_scaling_factor_on_output:
            scaling_factor = routed_scaling_factor

        # flashinfer's fused_topk_deepseek
        fused_topk_deepseek(
            gating_output.to(dtype=torch.float32),
            correction_bias,
            num_expert_group,
            topk_group,
            topk_routed,
            scaling_factor,
            topk_weights,
            topk_ids,
            launch_with_pdl=True,
        )

        if num_fused_shared_experts > 0:
            # Append the global shared columns: ID = num_experts (first shared slot).
            # On CUDA the routed weights carry the factor exactly when asked to.
            topk_ids = F.pad(topk_ids, (0, num_fused_shared_experts), value=num_experts)
            topk_weights = F.pad(
                topk_weights,
                (0, num_fused_shared_experts),
                value=fused_shared_expert_weight(
                    routed_scaling_factor=routed_scaling_factor,
                    fused_in_topk=bool(apply_routed_scaling_factor_on_output),
                ),
            )

        return topk_weights, topk_ids

    elif _is_cuda and num_expert_group > 1 and not dynamic_bias:
        # CUDA grouped fallback (flashinfer unavailable / constraints unmet): the
        # unified Triton router replaces the retired AOT moe_fused_gate kernel. It
        # handles any experts-per-group (no MAX_VPT=32 cap) and any num_experts.
        from sglang.kernels.ops.moe.moe_fused_gate import (
            moe_fused_gate as jit_grouped_gate,
        )

        return jit_grouped_gate(
            gating_output.to(dtype=torch.float32),
            correction_bias.to(dtype=torch.float32),
            topk,
            scoring_func="sigmoid",
            num_fused_shared_experts=num_fused_shared_experts,
            renormalize=renormalize,
            routed_scaling_factor=(
                routed_scaling_factor if routed_scaling_factor is not None else 1.0
            ),
            apply_routed_scaling_factor_on_output=bool(
                apply_routed_scaling_factor_on_output
            ),
            num_expert_group=num_expert_group,
            topk_group=topk_group,
        )

    elif _use_aiter:
        token = gating_output.shape[0]
        device = gating_output.device
        assert hidden_states.shape[0] == gating_output.shape[0], (
            f"Number of tokens mismatch: hidden_states.shape[0] = {hidden_states.shape[0]}, gating_output.shape[0] = {gating_output.shape[0]}"
        )
        scaling = routed_scaling_factor if routed_scaling_factor is not None else 1.0
        # Preserve fp32 bias precision on both routers; dispatch must not change
        # a token's routing when its batch crosses the radix4 size limit.
        if correction_bias.dtype == torch.float32:
            route_logits = gating_output.to(torch.float32)
            route_bias = correction_bias
        else:
            route_logits = gating_output
            route_bias = correction_bias.to(dtype=gating_output.dtype)

        if envs.SGLANG_K3_RADIX4_TOPK.get():
            from sglang.kernels.ops.moe import moe_route_radix4

            # Gated on the routing shape. Kimi-K3 (896 experts, top-16,
            # ungrouped) is the only config covered for now; anything else
            # falls back to aiter.
            if moe_route_radix4.available() and moe_route_radix4.covered(
                route_logits, route_bias, topk, num_expert_group, topk_group
            ):
                return moe_route_radix4.route_radix4(
                    route_logits, route_bias, topk, renormalize, scaling
                )

        topk_weights = torch.empty((token, topk), dtype=torch.float32, device=device)
        topk_ids = torch.empty((token, topk), dtype=torch.int32, device=device)
        aiter_biased_grouped_topk(
            route_logits,
            route_bias,
            topk_weights,
            topk_ids,
            num_expert_group,
            topk_group,
            renormalize,
            scaling,
        )
        return topk_weights, topk_ids
    elif _is_musa and (
        gating_output.shape[1] // num_expert_group <= 32
        or (num_expert_group == 1 and gating_output.shape[1] in {160, 256, 384})
    ):
        topk_weights, topk_ids = moe_fused_gate(
            gating_output.to(dtype=torch.float32),
            correction_bias,
            num_expert_group,
            topk_group,
            topk,
            num_fused_shared_experts,
            routed_scaling_factor if routed_scaling_factor is not None else 1.0,
            True,
            apply_routed_scaling_factor_on_output,
        )
        return topk_weights, topk_ids
    elif _is_mlu and not dynamic_bias:
        return torch_mlu_ops.moe_sigmoid_topk(
            input=gating_output,
            topk=topk,
            normalize=renormalize,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            route_scale=(
                routed_scaling_factor
                if apply_routed_scaling_factor_on_output
                and routed_scaling_factor is not None
                else 1.0
            ),
            score_bias=correction_bias,
        )
    else:
        num_experts = gating_output.shape[1]
        # The JIT triton router (single fused kernel: scoring + bias + topk +
        # renorm) handles the ungrouped case with arbitrary num_experts/topk.
        # Original user: Kimi K2 (384 experts). Also dispatch shapes the other
        # fused kernels cannot cover, e.g. Kimi K3 (896 experts, top-16):
        # fused_topk_deepseek needs pow2 experts + topk<=8, jit_grouped_topk
        # needs experts<=512 + topk<=8.
        _jit_gate_ok = (
            _is_cuda
            and not dynamic_bias
            and num_expert_group == 1
            and (topk_group is None or topk_group == 1)
            and (
                num_experts == 384
                or (num_experts <= 1024 and (num_experts > 512 or topk > 8))
            )
        )
        if _jit_gate_ok:
            from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate as jit_gate

            # Pass BF16 logits through untouched for the automatic radix-select
            # fast path. BF16 -> FP32 is exact, and unsupported shapes fall back
            # inside moe_fused_gate.
            _gating = (
                gating_output
                if gating_output.dtype == torch.bfloat16
                else gating_output.to(dtype=torch.float32)
            )
            # K3 staged fusion: when the model layer staged the routed
            # activations (route_quant_handoff), the radix route, the trtllm id
            # pack and the mxfp8 quant run as one launch. Bit-identical
            # (weights, ids); a miss falls through to the unfused router.
            from sglang.srt.layers.moe import route_quant_handoff

            fused = None
            if dp_pad_rows is None:
                fused = route_quant_handoff.try_route_quant_fused(
                    _gating,
                    correction_bias.to(dtype=torch.float32),
                    topk,
                    num_fused_shared_experts=num_fused_shared_experts,
                    renormalize=renormalize,
                    routed_scaling_factor=routed_scaling_factor,
                    apply_routed_scaling_factor_on_output=bool(
                        apply_routed_scaling_factor_on_output
                    ),
                )
            if fused is not None:
                return fused
            return jit_gate(
                _gating,
                correction_bias.to(dtype=torch.float32),
                topk=topk,
                scoring_func="sigmoid",
                num_fused_shared_experts=num_fused_shared_experts,
                renormalize=renormalize,
                routed_scaling_factor=(
                    routed_scaling_factor if routed_scaling_factor is not None else 1.0
                ),
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
                **_dp_pad_rows_gate_kwargs(dp_pad_rows),
            )
        elif (
            _is_cuda
            and num_expert_group == 1
            and topk_group == 1
            and num_fused_shared_experts == 0
            and num_experts <= 512
            and topk <= 32
        ):
            # Ungrouped sigmoid (num_expert_group == 1): use the unified Triton
            # router, which subsumes the jit grouped_topk.cuh kernel here.
            from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate as jit_gate

            return jit_gate(
                gating_output,
                correction_bias.to(torch.float32),
                topk,
                scoring_func="sigmoid",
                renormalize=renormalize,
                routed_scaling_factor=(
                    routed_scaling_factor if routed_scaling_factor is not None else 1.0
                ),
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
                **_dp_pad_rows_gate_kwargs(dp_pad_rows),
            )
        elif (
            _is_xpu
            and num_expert_group == 1
            and topk_group == 1
            and num_fused_shared_experts == 0
            and num_experts <= 256
            and topk <= 8
        ):
            scale = (
                routed_scaling_factor
                if (
                    apply_routed_scaling_factor_on_output
                    and routed_scaling_factor is not None
                )
                else 1.0
            )

            num_tokens = gating_output.shape[0]

            topk_values = torch.empty(
                (num_tokens, topk), dtype=torch.float32, device=gating_output.device
            )
            topk_indices = torch.empty(
                (num_tokens, topk), dtype=torch.int32, device=gating_output.device
            )

            if num_tokens == 0:
                return topk_values, topk_indices

            topk_sigmoid(
                topk_values,
                topk_indices,
                gating_output,
                renormalize,
                # The XPU topk_sigmoid AOT kernel requires an fp32 correction bias.
                correction_bias.to(torch.float32),
                scale,
            )

            return topk_values, topk_indices
        elif (
            _is_xpu
            # moe_fused_gate kernel ensures that num_experts/num_expert_group does not exceed MAX_VPT=32 now.
            and experts_per_group <= 32
            and is_power_of_two(num_experts)
        ):
            # aliased: a plain `import moe_fused_gate` here makes the name local
            # to the whole function, and the MUSA branch above, which reads the
            # module-level mate import, raised UnboundLocalError (ruff F823)
            from sgl_kernel import moe_fused_gate as _sgl_kernel_moe_fused_gate

            return _sgl_kernel_moe_fused_gate(
                gating_output.to(torch.float32),
                correction_bias.to(torch.float32),
                num_expert_group,
                topk_group,
                topk,
                renormalize=renormalize,
                scoring_func="sigmoid",
                num_fused_shared_experts=num_fused_shared_experts,
                routed_scaling_factor=(
                    routed_scaling_factor if routed_scaling_factor is not None else 1.0
                ),
                apply_routed_scaling_factor_on_output=bool(
                    apply_routed_scaling_factor_on_output
                ),
            )

        else:
            return biased_grouped_topk_impl(
                hidden_states,
                gating_output,
                correction_bias,
                topk,
                renormalize,
                num_expert_group,
                topk_group,
                num_fused_shared_experts=num_fused_shared_experts,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
            )


def biased_grouped_topk_cpu(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: Optional[int] = None,
    topk_group: Optional[int] = None,
    num_fused_shared_experts: int = 0,
    routed_scaling_factor: Optional[float] = None,
    apply_routed_scaling_factor_on_output: Optional[bool] = False,
):
    return torch.ops.sgl_kernel.biased_grouped_topk_cpu(
        hidden_states,
        gating_output,
        correction_bias,
        topk,
        renormalize,
        num_expert_group,
        topk_group,
        num_fused_shared_experts,
        routed_scaling_factor if apply_routed_scaling_factor_on_output else None,
        # num_token_non_padded must be None since it is not supported in kernel
        num_token_non_padded=None,
        shared_expert_weight=fused_shared_expert_weight(
            routed_scaling_factor=routed_scaling_factor,
            fused_in_topk=bool(apply_routed_scaling_factor_on_output),
        ),
    )


if _is_cpu and _is_cpu_amx_available:
    biased_grouped_topk = biased_grouped_topk_cpu
    grouped_topk = grouped_topk_cpu
    fused_topk_native = fused_topk_cpu
    fused_topk = fused_topk_cpu
else:
    biased_grouped_topk = biased_grouped_topk_gpu
    grouped_topk = grouped_topk_xpu if _is_xpu else grouped_topk_gpu
    fused_topk_native = fused_topk_torch_native


def routing_simulation_enabled() -> bool:
    return (
        envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
        or envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
    )


def select_experts_hooks_enabled(topk_config: TopKConfig) -> bool:
    """Whether select_experts' capture, recording or simulation hooks must run."""
    return (
        (
            topk_config.allow_routed_experts_capture
            and get_global_experts_capturer() is not None
        )
        or get_exec().moe.expert_distribution_recorder_mode is not None
        or routing_simulation_enabled()
    )


def apply_routing_simulation(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    *,
    num_routed_topk: int,
    top_k: int,
    layer_id: Optional[int],
    num_token_non_padded: Optional[torch.Tensor] = None,
    weight_scale: float = 1.0,
    to_physical_map: Optional[torch.Tensor] = None,
    logical_count: Optional[torch.Tensor] = None,
) -> None:
    simulate_uniform_experts = envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
    # Benchmark-only: override gating with a balanced expert assignment (so
    # dummy/random benchmark tokens don't skew MoE load) via a single fused
    # Triton kernel — one launch instead of the ~5-7 small elementwise ops it
    # replaces, to minimize timing perturbation. Do NOT use in production.
    parallel = get_parallel()
    if is_moe_input_scattered_across_dp_ranks():
        token_shard_rank = parallel.attn_dp_rank
        num_token_shards = parallel.attn_dp_size
        forward = get_forward()
        if forward.attn_tp_sequence_sharded or forward.attn_input_scattered:
            # This forward routes attention-TP-local rows (sequence-sharded
            # attention TP, or the layer-boundary attention input scatter):
            # each attention-TP rank holds its own slice of the DP shard, so
            # it is a shard of its own rather than a replica of its peers.
            token_shard_rank = (
                token_shard_rank * parallel.attn_tp_size + parallel.attn_tp_rank
            )
            num_token_shards *= parallel.attn_tp_size
    else:
        # Gathered MoE presents one global token buffer to every rank, so
        # its routing must remain identical across those replicas.
        token_shard_rank, num_token_shards = 0, 1

    override_topk_ids, override_topk_weights = topk_ids, topk_weights
    if num_routed_topk < top_k:
        # Only the routed columns are simulated; a fused shared-expert
        # column keeps the id and weight the router gave it.
        override_topk_ids = topk_ids[:, :num_routed_topk]
        override_topk_weights = topk_weights[:, :num_routed_topk]

    round_robin_kernel = None
    if (
        _is_mlu
        and not simulate_uniform_experts
        and round_robin_mlu.is_supported(
            override_topk_ids,
            override_topk_weights,
            num_token_non_padded=num_token_non_padded,
            to_physical_map=to_physical_map,
        )
    ):
        round_robin_kernel = round_robin_mlu.simulate_round_robin_routing

    _simulate_balanced_routing(
        override_topk_ids,
        override_topk_weights,
        num_experts,
        round_robin_kernel=round_robin_kernel,
        random=simulate_uniform_experts,
        num_ranks=parallel.moe_ep_size,
        layer_id=layer_id,
        token_shard_rank=token_shard_rank,
        num_token_shards=num_token_shards,
        num_token_non_padded=num_token_non_padded,
        weight_scale=weight_scale,
        to_physical_map=to_physical_map,
        logical_count=logical_count,
        ep_rank=parallel.moe_ep_rank if to_physical_map is not None else 0,
    )


def is_routed_scaling_factor_fused_in_topk(topk_config: TopKConfig) -> bool:
    """Whether routing already applied the scale that the MoE epilogue must skip."""
    if topk_config.apply_routed_scaling_factor_on_output:
        return True
    if not _use_aiter:
        return False
    # AITER always folds biased grouped and ungrouped sqrtsoftplus routing.
    if topk_config.use_grouped_topk:
        return topk_config.correction_bias is not None
    return (
        topk_config.scoring_func == "sqrtsoftplus"
        and topk_config.custom_routing_function is None
    )


def fused_shared_expert_weight(
    *, routed_scaling_factor: Optional[float], fused_in_topk: bool
) -> float:
    """Shared-slot weight that cancels any later routed-output scaling."""
    if fused_in_topk or not routed_scaling_factor:
        return 1.0
    # The routed output, shared column included, is scaled by the factor later.
    return 1.0 / routed_scaling_factor


def remap_topk_for_per_rank_shared_slots(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_fused_shared_experts: int,
    num_physical_routed_experts: int,
    topk_config: TopKConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append shared columns to routed-only inputs in rank-major expert blocks."""
    ep_size = get_parallel().moe_ep_size
    ep_rank = get_parallel().moe_ep_rank
    # Static EPLB may add redundant physical experts. At this point routed
    # topk_ids have already been remapped from logical to physical ids, so the
    # per-rank shared-slot layout must use the physical routed count.
    num_local_routed = num_physical_routed_experts // ep_size
    num_local_experts = num_local_routed + num_fused_shared_experts
    num_tokens = topk_ids.shape[0]

    # Remap routed IDs: insert gaps for shared expert slots (single fused op).
    # Each rank r == e // num_local_routed is preceded by r shared-slot blocks of
    # width num_fused_shared_experts, so shift by (e // num_local_routed) * S --
    # a single-slot shift (S == 1) would let routed ids collide with an earlier
    # rank's shared slots once S > 1.
    routed_ids = topk_ids + (topk_ids // num_local_routed) * num_fused_shared_experts

    # Shared expert IDs route to the home rank.
    shared_ids = (
        ep_rank * num_local_experts
        + num_local_routed
        + torch.arange(
            num_fused_shared_experts, dtype=topk_ids.dtype, device=topk_ids.device
        )
    ).expand(num_tokens, -1)
    shared_weights = topk_weights.new_full(
        (num_tokens, num_fused_shared_experts),
        fused_shared_expert_weight(
            routed_scaling_factor=topk_config.routed_scaling_factor,
            fused_in_topk=is_routed_scaling_factor_fused_in_topk(topk_config),
        ),
    )

    return (
        torch.cat([routed_ids, shared_ids], dim=-1),
        torch.cat([topk_weights, shared_weights], dim=-1),
    )


def capture_routed_experts_if_allowed(
    topk_config: TopKConfig,
    layer_id: Optional[int],
    topk_ids: torch.Tensor,
) -> None:
    """Single capture site for every backend, gated by the per-config opt-out.

    Routing all backends through here keeps the draft-side opt-out from being
    bypassed by an inlined capturer call.
    """
    if not topk_config.allow_routed_experts_capture:
        return
    if (cap := get_global_experts_capturer()) is not None:
        cap.capture(
            layer_id=layer_id,
            topk_indices=topk_ids,
        )


def _post_process_topk_ids(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_config: TopKConfig,
    router_logits: torch.Tensor,
    layer_id: int,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
    padded_rows_masked: bool = False,
    dp_real_rows: Optional[torch.Tensor] = None,
    dp_rows_masked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_shared_topk_slots = topk_config.num_shared_topk_slots
    use_per_rank_shared_slots = has_per_rank_fused_shared_slots(num_shared_topk_slots)
    fused_shared_experts_scaling_factor = (
        topk_config.fused_shared_experts_scaling_factor
    )
    # False when select_experts asked the router for routed experts only.
    router_wrote_shared_cols = (
        num_shared_topk_slots > 0 and topk_ids.shape[-1] == topk_config.top_k
    )
    # The router already wrote the aiter shared columns (see _aiter_append below).
    _gate_appended = (
        router_wrote_shared_cols and _use_aiter and not use_per_rank_shared_slots
    )
    routed_topk_ids = (
        topk_ids[:, :-num_shared_topk_slots] if _gate_appended else topk_ids
    )
    capture_routed_experts_if_allowed(topk_config, layer_id, routed_topk_ids)
    recorder_topk_ids = None
    _aiter_append = (
        num_shared_topk_slots > 0
        and _use_aiter
        and topk_ids.shape[-1] < topk_config.top_k
    )
    _fold_pad_into_append = False
    recorder_was_fused = False
    _fold_pad_weights_into_append = False
    _megamoe_pad_mask = False
    if _is_cuda:
        # LP path: solve LP outside torch.compile (the solver contains an
        # EP all-reduce that can't run inside compiled regions).
        log2phy_prob = None
        if (
            expert_location_dispatch_info is not None
            and expert_location_dispatch_info.ep_dispatch_algorithm == "lp"
        ):
            lp_routed_ids = (
                topk_ids[:, :-num_shared_topk_slots]
                if router_wrote_shared_cols
                else topk_ids
            )
            log2phy_prob = solve_lplb_prob(
                lp_routed_ids, expert_location_dispatch_info, layer_id
            )

        if log2phy_prob is not None:
            if router_wrote_shared_cols:
                shared_cols = topk_ids[:, -num_shared_topk_slots:]
                routed_cols = topk_ids_logical_to_physical(
                    topk_ids[:, :-num_shared_topk_slots],
                    expert_location_dispatch_info,
                    log2phy_prob,
                )
                topk_ids = torch.cat([routed_cols, shared_cols], dim=-1)
                recorder_topk_ids = topk_ids[:, :-num_shared_topk_slots]
            else:
                topk_ids = topk_ids_logical_to_physical(
                    topk_ids, expert_location_dispatch_info, log2phy_prob
                )
            _mask_topk_ids_padded_region(topk_ids, num_token_non_padded)
        elif router_wrote_shared_cols:
            # Shared IDs are outside EPLB's routed-expert table for both global
            # and per-rank layouts, so remap only routed columns.
            shared_cols = topk_ids[:, -num_shared_topk_slots:]
            routed_cols = topk_ids[:, :-num_shared_topk_slots]
            routed_cols = _biased_grouped_topk_postprocess(
                routed_cols, expert_location_dispatch_info, num_token_non_padded=None
            )
            topk_ids = torch.cat([routed_cols, shared_cols], dim=-1)
            _mask_topk_ids_padded_region(topk_ids, num_token_non_padded)
            # ExpertDistributionRecorder tracks only EPLB physical routed experts.
            routed_cols = topk_ids[:, :-num_shared_topk_slots]
            recorder_topk_ids = routed_cols
        else:
            cast_to_int64 = _is_sail and _sail_topk_ids_need_int64_masking(topk_ids)
            fused_topk_ids = None
            recorder = get_global_expert_distribution_recorder()
            load_buffer = recorder.get_current_pass_count_buffer()
            if load_buffer is not None and dp_real_rows is None:
                fused_topk_ids = topk_ids_logical_to_physical_and_record(
                    topk_ids,
                    expert_location_dispatch_info,
                    load_buffer,
                    num_token_non_padded,
                )
            if fused_topk_ids is not None:
                topk_ids = fused_topk_ids
                if cast_to_int64:
                    topk_ids = _mask_topk_ids_padded_region_to_int64(
                        topk_ids, num_token_non_padded
                    )
                else:
                    _mask_topk_ids_padded_region(topk_ids, num_token_non_padded)
                recorder_was_fused = True
            elif cast_to_int64:
                # Same padded-row rule as the shared branch below; SAIL also
                # widens the ids to int64.
                topk_ids = _biased_grouped_topk_postprocess(
                    topk_ids,
                    expert_location_dispatch_info,
                    (
                        None
                        if padded_rows_masked and expert_location_dispatch_info is None
                        else num_token_non_padded
                    ),
                    cast_to_int64=True,
                )
            else:
                # A remap table indexed by -1 aliases its last entry, so only the
                # identity-remap branch may drop the padded-row mask.
                topk_ids = _biased_grouped_topk_postprocess(
                    topk_ids,
                    expert_location_dispatch_info,
                    (
                        None
                        if padded_rows_masked and expert_location_dispatch_info is None
                        else num_token_non_padded
                    ),
                )
    elif _is_hip:
        # On AMD HIP the aiter MoE kernels do not handle topk_ids=-1 safely
        # (negative indices cause illegal memory access). Always fill the padded
        # region with 0 so every kernel sees a valid in-range expert id.
        # Routing weights for padded tokens are zeroed below so their
        # contribution to the hidden state is still zero regardless of the id.
        # Regression: skipping this mask when EPLB is disabled caused garbage
        # MoE routing for models like DeepSeek-R1-MXFP4 (accuracy ~0.09 vs 0.94+).
        #
        # Let append kernels materialize padded ids when remapping is disabled.
        eplb_remap_enabled = is_expert_remapping_enabled()
        _fold_pad_into_append = (
            _aiter_append
            and not eplb_remap_enabled
            and (use_per_rank_shared_slots or not _skip_hip_pad_mask)
        )
        _fold_pad_weights_into_append = (
            _fold_pad_into_append and not use_per_rank_shared_slots
        )
        _megamoe_pad_mask = megamoe_topk_masks_padded_rows(topk_config)
        if _megamoe_pad_mask:
            if not padded_rows_masked:
                _mask_topk_ids_padded_region(
                    topk_ids, num_token_non_padded, fill_value=router_logits.shape[1]
                )
        elif not _fold_pad_into_append:
            _mask_topk_ids_padded_region(topk_ids, num_token_non_padded, fill_value=0)
        if (
            envs.SGLANG_AITER_MEGA_EPLB_PREFILL_ONLY.get()
            and envs.SGLANG_AITER_MEGA_EPLB_FUSED_MAP_RECORD.get()
            and envs.SGLANG_AITER_MEGA_RANK_SYNC.get()
        ):
            if get_moe_a2a_backend().is_megamoe():
                recorder = get_global_expert_distribution_recorder()
                load_buffer = recorder.get_current_pass_count_buffer()
                if load_buffer is not None:
                    fused_topk_ids = topk_ids_logical_to_physical_and_record(
                        topk_ids,
                        expert_location_dispatch_info,
                        load_buffer,
                        num_token_non_padded,
                    )
                    if fused_topk_ids is not None:
                        topk_ids = fused_topk_ids
                        recorder_was_fused = True
        # The logical->physical remap is only meaningful when a real
        # expert-location mapping exists. With a trivial placement and EPLB off
        # the map is identity so the remap can be skipped safely.
        if not recorder_was_fused and eplb_remap_enabled:
            topk_ids = topk_ids_logical_to_physical(
                topk_ids, expert_location_dispatch_info
            )
        # NOTE (HIP): padded-token routing-weight zeroing is deferred to the
        # single pass at the end of this function (gated by SGLANG_MORI_NO_PAD_MASK).
        # That final pass re-zeros after any shared-expert append/remap, so a
        # second zeroing here would be redundant (zeroing is idempotent).

    else:
        # Non-CUDA/HIP backends (Ascend NPU, CPU, XPU, ...). LP dispatch still
        # needs the solver run here, and every platform shares the same
        # logical->physical remap.
        log2phy_prob = None
        if (
            expert_location_dispatch_info is not None
            and expert_location_dispatch_info.ep_dispatch_algorithm == "lp"
        ):
            lp_routed_ids = (
                topk_ids[:, :-num_shared_topk_slots]
                if router_wrote_shared_cols
                else topk_ids
            )
            log2phy_prob = solve_lplb_prob(
                lp_routed_ids, expert_location_dispatch_info, layer_id
            )
        if num_shared_topk_slots > 0:
            shared_cols = topk_ids[:, -num_shared_topk_slots:]
            routed_cols = topk_ids_logical_to_physical(
                topk_ids[:, :-num_shared_topk_slots],
                expert_location_dispatch_info,
                log2phy_prob,
            )
            _mask_topk_ids_padded_region(routed_cols, num_token_non_padded)
            topk_ids = torch.cat([routed_cols, shared_cols], dim=-1)
            recorder_topk_ids = routed_cols
        else:
            topk_ids = topk_ids_logical_to_physical(
                topk_ids, expert_location_dispatch_info, log2phy_prob
            )
        _mask_topk_ids_padded_region(topk_ids, num_token_non_padded)

    if recorder_topk_ids is None and not recorder_was_fused:
        recorder_topk_ids = (
            topk_ids[:, :-num_shared_topk_slots] if _gate_appended else topk_ids
        )

    if _aiter_append and use_per_rank_shared_slots:
        # Fused path: append shared experts AND apply the per-rank shared-slot
        # remap in a single Triton kernel. This replaces the original
        # fused_append_shared_experts() + eager per-rank shared-slot remap pair,
        # collapsing ~6 launch-bound elementwise kernels/layer (div_floor / add /
        # arange / fill / copy) into the one append kernel that already runs.
        num_physical_routed_experts = (
            expert_location_dispatch_info.num_physical_experts
            if expert_location_dispatch_info is not None
            else router_logits.shape[1]
        )
        ep_size = get_parallel().moe_ep_size
        ep_rank = get_parallel().moe_ep_rank
        num_local_routed = num_physical_routed_experts // ep_size
        num_local_experts = num_local_routed + num_shared_topk_slots
        shared_id_base = ep_rank * num_local_experts + num_local_routed

        # Lazy import to avoid circular-import issues
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
            fused_append_remap_shared_experts_deepep,
        )

        topk_ids, topk_weights = fused_append_remap_shared_experts_deepep(
            topk_ids,
            topk_weights,
            num_shared_topk_slots,
            fused_shared_expert_weight(
                routed_scaling_factor=topk_config.routed_scaling_factor,
                fused_in_topk=is_routed_scaling_factor_fused_in_topk(topk_config),
            ),
            shared_id_base,
            num_local_routed,
            num_token_non_padded=(
                num_token_non_padded if _fold_pad_into_append else None
            ),
        )
    elif _aiter_append:
        N = router_logits.shape[1]
        scale_factor = (
            1.0
            if fused_shared_experts_scaling_factor is None
            else fused_shared_experts_scaling_factor
        )

        # Lazy import to avoid circular-import issues
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
            fused_append_shared_experts,
        )

        topk_ids, topk_weights = fused_append_shared_experts(
            topk_ids,
            topk_weights,
            num_shared_topk_slots,
            scale_factor,
            N,  # base id for shared experts
            num_token_non_padded=(
                num_token_non_padded if _fold_pad_weights_into_append else None
            ),
        )

    elif use_per_rank_shared_slots:
        # DeepEP/MegaMOE: remap to per-rank shared-slot layout where each
        # rank's shared expert has a unique ID for dispatch routing.
        num_physical_routed_experts = (
            expert_location_dispatch_info.num_physical_experts
            if expert_location_dispatch_info is not None
            else router_logits.shape[1]
        )
        if router_wrote_shared_cols:
            # Placeholders; the remap appends the real shared columns.
            topk_ids = topk_ids[:, :-num_shared_topk_slots]
            topk_weights = topk_weights[:, :-num_shared_topk_slots]
        topk_ids, topk_weights = remap_topk_for_per_rank_shared_slots(
            topk_ids,
            topk_weights,
            num_shared_topk_slots,
            num_physical_routed_experts,
            topk_config,
        )
        if _is_cuda:
            # The remap shifts a padded row's -1 and gives it a live shared slot.
            _mask_topk_ids_padded_region(topk_ids, num_token_non_padded)
    elif num_shared_topk_slots > 0 and fused_shared_experts_scaling_factor is not None:
        # Standard EP all-reduces the per-rank shared-expert outputs; without the
        # supplied 1/ep_size factor the shared contribution is summed ep_size times.
        topk_weights[:, -num_shared_topk_slots:] *= fused_shared_experts_scaling_factor

    if _is_npu:
        _zero_topk_weights_padded_region(topk_weights, num_token_non_padded)
        if recorder_topk_ids is not None and num_token_non_padded is not None:
            recorder_topk_ids = recorder_topk_ids.masked_fill(
                _padded_row_mask(topk_ids, num_token_non_padded)[:, None], -1
            )

    if (
        _is_hip
        and not _skip_hip_pad_mask
        and not _fold_pad_weights_into_append
        and not _megamoe_pad_mask
    ):
        # Shared-expert append/remap can introduce non-zero weights after the
        # initial HIP padding mask above. Ensure padded tokens leave this helper
        # with all expert weights zeroed.
        _zero_topk_weights_padded_region(topk_weights, num_token_non_padded)

    # Rows the router already sent to -1 stay -1 through the identity remap and
    # the shared-column concat; an EPLB remap or the per-rank shared-slot remap
    # would rewrite them.
    if dp_real_rows is not None and not (
        dp_rows_masked
        and expert_location_dispatch_info is None
        and not use_per_rank_shared_slots
    ):
        _mask_topk_ids_dp_pad_rows(topk_ids, dp_real_rows)
        if recorder_topk_ids is not None and recorder_topk_ids is not topk_ids:
            _mask_topk_ids_dp_pad_rows(recorder_topk_ids, dp_real_rows)

    return topk_ids, topk_weights, recorder_topk_ids


def select_experts(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    topk_config: TopKConfig,
    *,
    layer_id: Optional[int] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
    dynamic_expert_bias: Optional[torch.Tensor] = None,
    router_logits_partials: Optional[torch.Tensor] = None,
) -> StandardTopKOutput:
    top_k = topk_config.top_k
    use_grouped_topk = topk_config.use_grouped_topk
    topk_group = topk_config.topk_group
    num_expert_group = topk_config.num_expert_group
    renormalize = topk_config.renormalize
    num_shared_topk_slots = topk_config.num_shared_topk_slots
    custom_routing_function = topk_config.custom_routing_function
    correction_bias = (
        topk_config.correction_bias
        if dynamic_expert_bias is None
        else dynamic_expert_bias
    )
    torch_native = topk_config.torch_native
    routed_scaling_factor = topk_config.routed_scaling_factor
    apply_routed_scaling_factor_on_output = (
        topk_config.apply_routed_scaling_factor_on_output
    )

    scoring_func = topk_config.scoring_func

    # Set by the fused-gating+pack branches below; None everywhere else.
    packed_topk = None
    # True when the router itself masked rows >= num_token_non_padded.
    padded_rows_masked = False
    # The padding rows of a MAX_LEN DP gather (CUDA), routed to no expert by the
    # router where it can and by one mask launch after post-processing otherwise.
    dp_real_rows = _resolve_dp_real_rows() if _is_cuda else None
    dp_pad_rows = _DpPadRows(dp_real_rows) if dp_real_rows is not None else None

    simulate_uniform_experts = envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
    simulate_round_robin_experts = envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
    if simulate_uniform_experts and simulate_round_robin_experts:
        raise ValueError(
            "SGLANG_SIMULATE_UNIFORM_EXPERTS and "
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS are mutually exclusive"
        )
    routing_overridden = simulate_uniform_experts or simulate_round_robin_experts

    if router_logits_partials is not None and not (
        _use_aiter
        and scoring_func == "sqrtsoftplus"
        and custom_routing_function is None
        and not use_grouped_topk
        and not torch_native
        and expert_location_dispatch_info is None
        and (
            num_shared_topk_slots == 0
            or has_per_rank_fused_shared_slots(num_shared_topk_slots)
            or not is_expert_remapping_enabled()
        )
    ):
        # only the aiter sqrtsoftplus gate takes the partials; every other route reads router_logits
        _reduce_router_partials(router_logits_partials, router_logits)
        router_logits_partials = None

    (
        router_logits,
        correction_bias,
    ) = expert_location_dispatch.transform_select_experts_inputs(
        router_logits=router_logits,
        correction_bias=correction_bias,
        info=expert_location_dispatch_info,
    )

    # Only aiter_biased_grouped_topk wants the bias in the gating dtype. The JIT
    # router returns before it in biased_grouped_topk_gpu and upcasts the bias
    # in-register, so downcasting here would only buy it a per-call cast back.
    # An fp32 bias stays fp32: biased_grouped_topk_gpu then routes in fp32.
    if (
        _use_aiter
        and use_grouped_topk
        and correction_bias is not None
        and correction_bias.dtype != torch.float32
        and not envs.SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK.get()
        and dynamic_expert_bias is None
    ):
        correction_bias = topk_config.correction_bias_for_dtype(router_logits.dtype)

    fold_scale_after_routing = False
    num_routed_topk = top_k - num_shared_topk_slots
    # On aiter and on the per-rank shared-slot path, _post_process_topk_ids appends
    # the shared columns, so the router selects and renormalizes routed experts only.
    if _use_aiter or has_per_rank_fused_shared_slots(num_shared_topk_slots):
        top_k_for_gate = num_routed_topk
        num_shared_topk_slots_for_gate = 0
    else:
        top_k_for_gate = top_k
        num_shared_topk_slots_for_gate = num_shared_topk_slots
    if dynamic_expert_bias is not None:
        if scoring_func != "sigmoid":
            raise ValueError(
                "Per-token expert bias is only supported with sigmoid routing"
            )
        topk_weights, topk_ids = biased_grouped_topk_impl(
            hidden_states=hidden_states,
            gating_output=router_logits,
            correction_bias=correction_bias,
            topk=top_k,
            renormalize=renormalize,
            num_expert_group=num_expert_group or 1,
            topk_group=topk_group or 1,
            num_fused_shared_experts=num_shared_topk_slots,
            routed_scaling_factor=routed_scaling_factor,
            # Per-token bias bypasses AITER but must retain its folding policy.
            apply_routed_scaling_factor_on_output=is_routed_scaling_factor_fused_in_topk(
                topk_config
            ),
        )
    elif use_grouped_topk:
        assert topk_group is not None
        assert num_expert_group is not None
        if correction_bias is None:
            topk_weights, topk_ids = grouped_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=top_k_for_gate,
                renormalize=renormalize,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                num_fused_shared_experts=num_shared_topk_slots_for_gate,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
                scoring_func=scoring_func,
            )
        else:
            from sglang.srt.layers.moe import route_quant_handoff

            route_quant_handoff.bind_select_experts(
                num_token_non_padded,
                fused_routing_ok=(
                    expert_location_dispatch_info is None
                    and not routing_overridden
                    and num_shared_topk_slots == 0
                ),
            )
            topk_weights, topk_ids = biased_grouped_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                correction_bias=correction_bias,
                topk=top_k_for_gate,
                renormalize=renormalize,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                num_fused_shared_experts=num_shared_topk_slots_for_gate,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
                **({"dp_pad_rows": dp_pad_rows} if dp_pad_rows is not None else {}),
            )
            padded_rows_masked = route_quant_handoff.take_padded_rows_masked()
    elif torch_native and custom_routing_function is None:
        fold_scale_after_routing = True
        topk_weights, topk_ids = fused_topk_native(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=top_k_for_gate,
            renormalize=renormalize,
            correction_bias=correction_bias,
            scoring_func=scoring_func,
        )
    elif custom_routing_function is None:
        # The JIT route depends on GPU-only topk_sigmoid/topk_softmax imports
        _can_use_jit_kernel = not _is_cpu
        fold_scale_after_routing = not (
            _can_use_jit_kernel and scoring_func in _BIASED_SCORING_FUNCS
        )

        if _can_use_jit_kernel and scoring_func in _BIASED_SCORING_FUNCS:
            _biased_topk = biased_topk_xpu if _is_xpu else biased_topk_jit_kernel_impl
            _packed_kwargs = {}
            if _fused_gate_emits_packed_ids(
                scoring_func,
                num_shared_topk_slots,
                expert_location_dispatch_info,
                routing_overridden,
                topk_config.fused_gate_packed_ids,
            ):
                packed_topk = torch.empty(
                    (hidden_states.shape[0], top_k),
                    dtype=torch.int32,
                    device=hidden_states.device,
                )
                _packed_kwargs = dict(packed_out=packed_topk)
            if topk_config.sqrtsoftplus_log1p:
                _packed_kwargs["sqrtsoftplus_log1p"] = True
            if _biased_topk is biased_topk_jit_kernel_impl:
                _packed_kwargs.update(_dp_pad_rows_gate_kwargs(dp_pad_rows))
            if router_logits_partials is not None:
                _packed_kwargs["router_logits_partials"] = router_logits_partials
                if (
                    _use_aiter
                    and num_shared_topk_slots > 0
                    and not has_per_rank_fused_shared_slots(num_shared_topk_slots)
                ):
                    # the ROCm decode gate writes the aiter shared columns itself
                    _packed_kwargs["num_shared_append"] = num_shared_topk_slots
            if (
                num_token_non_padded is not None
                and not routing_overridden
                and _use_aiter
                and scoring_func == "sqrtsoftplus"
                and rocm_router_gate_supports(
                    num_experts=router_logits.shape[1], topk=top_k_for_gate
                )
                and router_logits.stride(1) == 1
                and megamoe_topk_masks_padded_rows(topk_config)
            ):
                _packed_kwargs["padded_id"] = router_logits.shape[1]
            mask_padded_rows = _fused_gate_masks_padded_rows(scoring_func) or (
                _biased_topk is biased_topk_jit_kernel_impl
                and _sigmoid_gate_masks_padded_rows(
                    topk_config,
                    router_logits,
                    top_k_for_gate,
                    num_shared_topk_slots_for_gate,
                    num_token_non_padded,
                )
            )
            if _biased_topk is biased_topk_jit_kernel_impl:
                _packed_kwargs["mask_padded_rows"] = mask_padded_rows
            topk_weights, topk_ids = _biased_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                correction_bias=correction_bias,
                topk=top_k_for_gate,
                renormalize=renormalize,
                scoring_func=scoring_func,
                num_fused_shared_experts=num_shared_topk_slots_for_gate,
                routed_scaling_factor=routed_scaling_factor,
                num_token_non_padded=num_token_non_padded,
                expert_location_dispatch_info=expert_location_dispatch_info,
                apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
                **_packed_kwargs,
            )
            padded_rows_masked = mask_padded_rows or "padded_id" in _packed_kwargs
        elif (
            topk_config.runner_backend is not None
            and topk_config.runner_backend.is_flashinfer_trtllm_routed()
            and scoring_func == "softmax"
            and correction_bias is None
        ):
            # flashinfer_trtllm_routed uses raw-logits topk
            topk_weights, topk_ids = fused_topk_softmax_torch_raw_logits(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=top_k_for_gate,
                renormalize=renormalize,
            )
        else:
            # Fused gating + routed pack (SGLANG_OPT_LORA_FUSED_TOPK_PACK): only on the plain
            # CUDA softmax path with no EPLB remap / shared experts / bias / routing overrides.
            _fused_topk_pack = False
            if _SGLANG_EXPERIMENTAL_LORA_OPTI:
                from sglang.srt.lora.trtllm_lora_temp.environ import lora_envs

                _fused_topk_pack = lora_envs.SGLANG_OPT_LORA_FUSED_TOPK_PACK.get()
            if (
                _fused_topk_pack
                and _is_cuda
                and not _use_aiter
                and scoring_func == "softmax"
                and correction_bias is None
                and expert_location_dispatch_info is None
                and num_shared_topk_slots == 0
                and not routing_overridden
                and not (
                    apply_routed_scaling_factor_on_output
                    and routed_scaling_factor not in (None, 1.0)
                )
            ):
                num_experts = router_logits.shape[-1]
                if num_experts & (num_experts - 1) == 0 and num_experts <= 512:
                    packed_topk = torch.empty(
                        (hidden_states.shape[0], top_k),
                        dtype=torch.int32,
                        device=hidden_states.device,
                    )

            # Qwen3MOE uses fused_topk
            _fused_topk_kwargs = {}
            # ===== TO BE REFACTORED ====
            # Only the experimental fused topk+pack passes packed_out/num_token_non_padded;
            # the default call keeps the upstream signature (fused_topk_cpu lacks these).
            if packed_topk is not None:
                _fused_topk_kwargs = dict(
                    packed_out=packed_topk,
                    num_token_non_padded=num_token_non_padded,
                )
            # ===== END TO BE REFACTORED ====
            topk_weights, topk_ids = fused_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=top_k_for_gate,
                renormalize=renormalize,
                correction_bias=correction_bias,
                scoring_func=scoring_func,
                num_fused_shared_experts=num_shared_topk_slots_for_gate,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=(
                    apply_routed_scaling_factor_on_output
                    and not fold_scale_after_routing
                ),
                **_fused_topk_kwargs,
            )
    else:
        # custom_routing_function itself is padding-unaware; its output on
        # padded rows is garbage. That is fine because _post_process_topk_ids
        # below masks rows >= num_token_non_padded (-1 on CUDA, 0 + zeroed
        # weights on HIP) after the logical->physical remap.
        fold_scale_after_routing = True
        topk_weights, topk_ids = custom_routing_function(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=top_k_for_gate,
            renormalize=renormalize,
        )

    if (
        fold_scale_after_routing
        and apply_routed_scaling_factor_on_output
        and routed_scaling_factor is not None
    ):
        # Shared columns keep their own weight; only routed experts take this scale.
        num_routed_for_gate = top_k_for_gate - num_shared_topk_slots_for_gate
        topk_weights[:, :num_routed_for_gate] *= routed_scaling_factor

    if routing_overridden:
        apply_routing_simulation(
            topk_ids,
            topk_weights,
            router_logits.shape[1],
            num_routed_topk=num_routed_topk,
            top_k=top_k,
            layer_id=layer_id,
        )
        # The override rewrote every row, including the router-masked ones.
        padded_rows_masked = False
        if dp_pad_rows is not None:
            dp_pad_rows.masked = False

    topk_ids, topk_weights, recorder_topk_ids = _post_process_topk_ids(
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        topk_config=topk_config,
        router_logits=router_logits,
        num_token_non_padded=num_token_non_padded,
        layer_id=layer_id,
        expert_location_dispatch_info=expert_location_dispatch_info,
        padded_rows_masked=padded_rows_masked,
        dp_real_rows=dp_real_rows,
        dp_rows_masked=dp_pad_rows is not None and dp_pad_rows.masked,
    )

    if recorder_topk_ids is not None:
        get_global_expert_distribution_recorder().on_select_experts(
            topk_ids=recorder_topk_ids
        )

    if packed_topk is not None:
        return StandardTopKOutputPacked(
            topk_weights, topk_ids, router_logits, packed_topk
        )
    return StandardTopKOutput(topk_weights, topk_ids, router_logits)


def can_postprocess_precomputed_topk(topk_config: TopKConfig) -> bool:
    """Whether post-processing needs only the fused router's weights and IDs.

    Placement and padding use the ordinary post-processing below. Shared slots
    and routing simulation also need the full logits, which the merged front
    does not return.
    """
    return (
        _is_cuda
        and topk_config.num_shared_topk_slots == 0
        and not envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
        and not envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
    )


def build_precomputed_topk_output(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_config: TopKConfig,
    layer_id: int,
    *,
    num_token_non_padded: Optional[torch.Tensor] = None,
    expert_location_dispatch_info: Optional[ExpertLocationDispatchInfo] = None,
) -> StandardTopKOutput:
    """Finish precomputed logical routes through select_experts' post-processing.

    The caller must supply already-scaled weights and exclude shared slots and
    routing simulation. Fake dispatch changes logits *before* top-k selection,
    so it must use the ordinary router rather than this entry point.
    """
    if num_token_non_padded is None and expert_location_dispatch_info is None:
        capture_routed_experts_if_allowed(topk_config, layer_id, topk_ids)
        get_global_expert_distribution_recorder().on_select_experts(topk_ids=topk_ids)
        return StandardTopKOutput(topk_weights, topk_ids, None)
    topk_ids, topk_weights, recorder_topk_ids = _post_process_topk_ids(
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        topk_config=topk_config,
        router_logits=None,
        layer_id=layer_id,
        num_token_non_padded=num_token_non_padded,
        expert_location_dispatch_info=expert_location_dispatch_info,
    )
    if recorder_topk_ids is not None:
        get_global_expert_distribution_recorder().on_select_experts(
            topk_ids=recorder_topk_ids
        )
    # router_logits is only read by the BYPASSED formats and by the
    # shared-expert append (excluded above); STANDARD consumers take ids/weights.
    return StandardTopKOutput(topk_weights, topk_ids, None)


# NOTE: the AOT sgl_kernel::moe_fused_gate and sgl_kernel::kimi_k2_moe_fused_gate
# ops (and their torch.compile fake impls) were retired here — both CUDA gate
# paths now route through the unified Triton router (kernels/ops/moe/moe_fused_gate.py),
# whose Python impl is traceable directly, so no register_fake shim is needed.
