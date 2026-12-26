# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0

import functools
import math
from collections import OrderedDict
from contextlib import nullcontext
from typing import Any

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    from torch.nn.attention.varlen import varlen_attn as torch_varlen_attn
except ImportError:
    torch_varlen_attn = None

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.sampling_params import (
    QUALITY_LEVELS,
    quality_allows,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
    get_current_replay_token,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (  # FlashAttentionMetadata,
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.layers.attention.vision_utils import (
    attend_packed_segments_batched,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)

logger = init_logger(__name__)

# Ordered by preference, which only takes effect with ``set_priority=True``;
# without it this is the set PyTorch already picks from, so the flag was inert.
_PYTORCH_DEFAULT_CUDA_SDP_BACKENDS = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]

_MPS_VARLEN_QUERY_CHUNK_SIZE = 128

# Mirrors ATen's flash_api.cpp (num_splits_heuristic, set_params_splitkv); checked
# against torch 2.14.1. The query block and SM factor are those of its split kernel.
_FLASH_QUERY_BLOCK = 64
_FLASH_SM_FACTOR = 2
_FLASH_UNSPLIT_OCCUPANCY = 0.8
_FLASH_SPLIT_EFFICIENCY_RATIO = 0.85
_FLASH_MAX_SPLITS = 128
# Arbitrary bound; one entry per distinct attention shape an impl has seen. The
# shared split-count cache uses it too, since a plan needs at most two counts.
_MAX_SPLIT_PADDING_PLANS = 256
# Tiers that rule out "lossless" fast paths, i.e. the requests that pad.
_EXACT_QUALITY_LEVELS = frozenset(
    level for level in QUALITY_LEVELS if not quality_allows(level, "lossless")
)


@functools.cache
def _multi_processor_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


# Every layer plans the same shapes, so only the first layer runs the search.
@functools.lru_cache(maxsize=2 * _MAX_SPLIT_PADDING_PLANS)
def _flash_num_splits(
    query_blocks: int, key_len: int, head_dim: int, num_sms: int
) -> int:
    """Key splits flash picks; ``query_blocks`` is batch * heads * query blocks."""
    capacity = num_sms * _FLASH_SM_FACTOR
    if query_blocks >= _FLASH_UNSPLIT_OCCUPANCY * capacity:
        return 1
    key_block = 256 if head_dim <= 64 else 128 if head_dim <= 128 else 64
    key_blocks = math.ceil(key_len / key_block)
    efficiency = {}
    for splits in range(1, min(_FLASH_MAX_SPLITS, capacity, key_blocks) + 1):
        # A count that leaves the blocks per split unchanged is not a new split.
        if splits > 1 and math.ceil(key_blocks / splits) == math.ceil(
            key_blocks / (splits - 1)
        ):
            continue
        waves = query_blocks * splits / capacity
        efficiency[splits] = waves / math.ceil(waves)
    best = max(efficiency.values())
    return next(
        splits
        for splits, value in efficiency.items()
        if value >= _FLASH_SPLIT_EFFICIENCY_RATIO * best
    )


def _request_quality_is_exact() -> bool:
    # Split versus unsplit flash only moves rounding, which "lossless" allows;
    # the slower unsplit kernel is reserved for "exact" requests.
    context = get_forward_context_or_none()
    if context is None:
        return False
    # Many stages pass forward_batch without quality=; the request's own tier wins.
    batch = context.forward_batch
    quality = (
        batch.sampling_params.quality
        if batch is not None and batch.sampling_params is not None
        else context.quality
    )
    return quality in _EXACT_QUALITY_LEVELS


def torch_default_sdpa_backends():
    """Reference SDPA with a stable cuDNN-first preference and fallback set.

    The CUDA platform disables cuDNN SDPA process-wide (diffusers#9704). Modules
    opt back in locally. Priority must be explicit: restoring another SDPA
    context can move disabled backends to the end of the ambient priority list,
    otherwise changing reference outputs after the first DiT forward.
    """
    return sdpa_kernel(_PYTORCH_DEFAULT_CUDA_SDP_BACKENDS, set_priority=True)


class SDPABackend(AttentionBackend):
    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [32, 64, 96, 128, 160, 192, 224, 256]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.TORCH_SDPA

    @staticmethod
    def get_impl_cls() -> type["SDPAImpl"]:
        return SDPAImpl


class SDPAImpl(AttentionImpl):
    # cuDNN SDPA does not depend on the head count; only flash needs padding.
    _pad_flash_split_queries = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.dropout = extra_impl_args.get("dropout_p", 0.0)
        self.allow_cudnn_sdp = bool(extra_impl_args.get("allow_cudnn_sdp", False))
        # Heads of the unsharded layer; set when TP or Ulysses shards them.
        self.global_num_heads = extra_impl_args.get("global_num_heads")
        # The per-impl half of _unsplit_query_len's eligibility, resolved once.
        # ROCm SDPA does not use the CUDA flash split heuristic modeled here.
        self._may_pad_split_queries = (
            self._pad_flash_split_queries
            and not self.allow_cudnn_sdp
            and self.global_num_heads is not None
            and not self.dropout
            and torch.version.hip is None
        )
        # (query shape, key length, dtype, device) -> _split_padding_len.
        self._split_padding_plans: dict[tuple, int] = {}

    def _unsplit_query_len(self, query: torch.Tensor, key_len: int) -> int:
        """Query length that keeps sharded heads on the full layer's kernel.

        Fewer local heads can push a short sequence onto PyTorch's split-KV
        flash kernel while the unsharded layer is not split, which reorders
        the softmax sums. Query rows attend independently, so padding them
        past the split threshold restores the unsharded kernel exactly.
        Applies to "exact" quality requests only.
        ``query`` is [B, H, S, D]; ``key_len`` is the key sequence length.
        """
        query_shape = query.shape
        if not self._may_pad_split_queries:
            return query_shape[2]
        return self._padded_query_len(query, query_shape, key_len) or query_shape[2]

    def _padded_query_len(
        self, query: torch.Tensor, query_shape: torch.Size, key_len: int
    ) -> int:
        """Padded length for this call, or 0 when it runs unpadded."""
        # All heads present: this call already runs the full layer's kernel.
        if query_shape[1] >= self.global_num_heads:
            return 0
        if torch.compiler.is_compiling():
            padded_len = self._split_padding_len(query, query_shape, key_len)
        else:
            plan_key = (query_shape, key_len, query.dtype, query.device)
            padded_len = self._split_padding_plans.get(plan_key)
            if padded_len is None:
                padded_len = self._split_padding_len(query, query_shape, key_len)
                if len(self._split_padding_plans) >= _MAX_SPLIT_PADDING_PLANS:
                    self._split_padding_plans.clear()
                self._split_padding_plans[plan_key] = padded_len
        # The request lookup comes last: only calls that would pad pay for it.
        if padded_len and _request_quality_is_exact():
            return padded_len
        return 0

    def _split_padding_len(
        self, query: torch.Tensor, query_shape: torch.Size, key_len: int
    ) -> int:
        """Length that moves the shard off the split kernel, or 0 if it need not move."""
        batch, heads, query_len, head_dim = query_shape
        if (
            not query.is_cuda
            or query.dtype not in (torch.float16, torch.bfloat16)
            or head_dim > 256
        ):
            return 0
        num_sms = _multi_processor_count(query.device.index)
        blocks = math.ceil(query_len / _FLASH_QUERY_BLOCK)

        def num_splits(num_heads: int) -> int:
            return _flash_num_splits(
                batch * num_heads * blocks, key_len, head_dim, num_sms
            )

        if num_splits(heads) == 1 or num_splits(self.global_num_heads) > 1:
            return 0
        unsplit_blocks = _FLASH_UNSPLIT_OCCUPANCY * _FLASH_SM_FACTOR * num_sms
        return math.ceil(unsplit_blocks / (batch * heads)) * _FLASH_QUERY_BLOCK

    def _sdpa_context(self, query: torch.Tensor):
        if self.allow_cudnn_sdp and query.device.type == "cuda":
            return sdpa_kernel(_PYTORCH_DEFAULT_CUDA_SDP_BACKENDS, set_priority=True)
        return nullcontext()

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        # transpose to bs, heads, seq_len, head_dim
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        query_shape, key_shape = query.shape, key.shape
        attn_mask = None
        is_causal = self.causal
        if self.causal and query_shape[-2] != key_shape[-2]:
            is_causal = False
            if query_shape[-2] > 1:
                query_length = query_shape[-2]
                key_length = key_shape[-2]
                attn_mask = torch.ones(
                    query_length,
                    key_length,
                    dtype=torch.bool,
                    device=query.device,
                ).tril(diagonal=key_length - query_length)

        attn_kwargs = {
            "attn_mask": attn_mask,
            "dropout_p": self.dropout,
            "is_causal": is_causal,
            "scale": self.softmax_scale,
        }
        if query_shape[1] != key_shape[1]:
            attn_kwargs["enable_gqa"] = True
        padded_len = 0
        if self._may_pad_split_queries and attn_mask is None and not is_causal:
            padded_len = self._padded_query_len(query, query_shape, key_shape[2])
        if padded_len:
            # Pad in the caller's [B, S, H, D] layout: flash allocates its output
            # with the query's strides, and callers view the result as [B, S, H * D].
            batch, heads, query_len, head_dim = query_shape
            padding = query.new_zeros(batch, padded_len - query_len, heads, head_dim)
            query = torch.cat([query.transpose(1, 2), padding], dim=1).transpose(1, 2)
        with self._sdpa_context(query):
            output = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, **attn_kwargs
            )
        if padded_len:
            return output[:, :, :query_len].transpose(1, 2).contiguous()
        return output.transpose(1, 2)

    def _attend_into(self, q, k, v, out) -> None:
        # same call as forward, written in place instead of copied
        if not self.forward_into(q, k, v, out, None):
            out.copy_(self.forward(q, k, v, None))

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if (
            type(self) is SDPAImpl
            and torch_varlen_attn is not None
            and not torch.compiler.is_compiling()
            and not torch.is_grad_enabled()
            and query.is_cuda
            and torch.version.hip is None
            and query.ndim == 3
            and query.shape == key.shape == value.shape
            and query.dtype in (torch.float16, torch.bfloat16)
            and query.dtype == key.dtype == value.dtype
            and query.device == key.device == value.device == cu_seqlens.device
            and query.stride(-1) == key.stride(-1) == value.stride(-1) == 1
            and query.numel() > 0
            and query.shape[-1] <= 256
            and query.shape[-1] % 8 == 0
            and cu_seqlens.dtype == torch.int32
            and cu_seqlens.ndim == 1
            and cu_seqlens.is_contiguous()
            and cu_seqlens.numel() > 2
            and max_seqlen > 0
            and self.dropout == 0.0
            and not self.allow_cudnn_sdp
            and torch.backends.cuda.flash_sdp_enabled()
            and not torch.backends.cuda.cudnn_sdp_enabled()
            and torch.cuda.get_device_capability(query.device)[0] == 9
        ):
            # Keep the existing Flash SDPA arithmetic while consuming all
            # packed windows in one call, including ragged and empty windows.
            # Call the Flash op directly: from torch 2.14, varlen_attn silently
            # routes sm90/sm100 to cuDNN, which changes outputs versus the Flash path.
            output, *_ = torch.ops.aten._flash_attention_forward(
                query,
                key,
                value,
                cu_seqlens,
                cu_seqlens,
                max_seqlen,
                max_seqlen,
                0.0,
                self.causal,
                return_debug_mask=False,
                scale=self.softmax_scale,
                window_size_left=-1,
                window_size_right=0 if self.causal else -1,
            )
            return output
        bounds = (
            cu_seqlens_host
            if cu_seqlens_host is not None
            else tuple(int(item) for item in cu_seqlens.tolist())
        )
        if type(self) is not SDPAImpl:
            lengths = {stop - start for start, stop in zip(bounds[:-1], bounds[1:])}
            if (
                query.device.type != "mps"
                and bounds[0] == 0
                and bounds[-1] == query.shape[0]
                and len(lengths) == 1
                and 0 not in lengths
            ):
                # Subclasses (cuDNN SDPA) never take the native varlen op above, so
                # equal segments (e.g. packed CFG pairs) run as one batch instead.
                segments = len(bounds) - 1
                output = self.forward(
                    query.unflatten(0, (segments, -1)),
                    key.unflatten(0, (segments, -1)),
                    value.unflatten(0, (segments, -1)),
                    None,
                )
                return output.reshape(query.shape)
        elif (
            len(bounds) > 3
            and not self.allow_cudnn_sdp
            and not self.dropout
            and query.is_cuda
        ):
            # cuDNN subclasses and allow_cudnn_sdp may pick a kernel whose
            # arithmetic depends on the batch shape, so only plain SDPA batches
            output = attend_packed_segments_batched(
                query, key, value, bounds, self._attend_into
            )
            if output is not None:
                return output
        output = torch.empty_like(query)
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if start == stop:
                continue
            if query.device.type != "mps":
                q_seg, k_seg, v_seg = (
                    t[start:stop].unsqueeze(0) for t in (query, key, value)
                )
                # same call as forward, written in place instead of copied
                if not self.forward_into(
                    q_seg, k_seg, v_seg, output[start:stop].unsqueeze(0), None
                ):
                    output[start:stop].copy_(self.forward(q_seg, k_seg, v_seg, None)[0])
                continue

            # mps SDPA materializes a quadratic temporary for a varlen segment
            # chunking query rows keeps every row's complete K/V context intact
            keys = key[start:stop].unsqueeze(0)
            values = value[start:stop].unsqueeze(0)
            for query_start in range(start, stop, _MPS_VARLEN_QUERY_CHUNK_SIZE):
                query_stop = min(query_start + _MPS_VARLEN_QUERY_CHUNK_SIZE, stop)
                segment = self.forward(
                    query[query_start:query_stop].unsqueeze(0),
                    keys,
                    values,
                    None,
                )
                output[query_start:query_stop].copy_(segment[0])
                torch.mps.synchronize()
                torch.mps.empty_cache()
        return output


class CudnnSDPABackend(SDPABackend):
    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.TORCH_CUDNN_SDPA

    @staticmethod
    def get_impl_cls() -> type["CudnnSDPAImpl"]:
        return CudnnSDPAImpl


class CudnnSDPAImpl(SDPAImpl):
    _pad_flash_split_queries = False

    def _sdpa_context(self, query: torch.Tensor):
        if query.device.type == "cuda":
            return sdpa_kernel(SDPBackend.CUDNN_ATTENTION)
        return nullcontext()


# B300/sm_103 self-attention at head_dim 128 from this many tokens runs faster on
# FA4 (hardware exp2) than on cuDNN under a sustained, power-capped load: 1.5-2%
# from 16K to 75.6K tokens; at 8K and below the two are even
_SM103_FA4_MIN_SELF_ATTN_TOKENS = 16384

# Bounded per-layer cache of plan keys where FlashInfer cute-dsl failed
# deterministically, so one unsupported shape falls back without turning off
# FlashInfer for unrelated shapes or growing unboundedly over server lifetime.
_MAX_FAILED_FLASHINFER_PLANS = 64


def _prefers_fa4_on_sm103_shape(sq: int, skv: int, head_dim: int) -> bool:
    return head_dim == 128 and sq == skv and sq >= _SM103_FA4_MIN_SELF_ATTN_TOKENS


def _prefers_fa4_on_sm103(query: torch.Tensor, key: torch.Tensor) -> bool:
    return _prefers_fa4_on_sm103_shape(query.shape[1], key.shape[1], query.shape[-1])


def _flashinfer_plan_key(
    *,
    batch: int,
    sq: int,
    skv: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    value_head_dim: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
) -> tuple[Any, ...]:
    return (
        batch,
        sq,
        skv,
        num_heads,
        num_kv_heads,
        head_dim,
        value_head_dim,
        q_dtype,
        kv_dtype,
    )


def _is_transient_allocation_error(exc: BaseException) -> bool:
    """True for transient OOM / allocator failures that must not disable a plan."""
    oom_types = tuple(
        t
        for t in (
            MemoryError,
            getattr(torch, "OutOfMemoryError", None),
            getattr(torch.cuda, "OutOfMemoryError", None),
        )
        if isinstance(t, type)
    )
    if oom_types and isinstance(exc, oom_types):
        return True
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "out of memory",
            "cudaerrormemoryallocation",
            "bad_alloc",
            "alloc_failed",
            "cannot allocate memory",
            "failed to allocate",
            "memory allocation failed",
        )
    )


def _use_cudnn_sdpa_for_shape(
    impl: Any,
    *,
    batch: int,
    sq: int,
    skv: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device_type: str,
    check_cudnn_failed: bool = True,
) -> bool:
    if impl.causal or (check_cudnn_failed and impl._cudnn_failed):
        return False
    if device_type != "cuda":
        return False
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    # sm_10x keeps GQA on cuDNN; CudnnSDPAImpl passes enable_gqa.
    if num_heads != num_kv_heads and (not impl._is_sm100 or num_heads % num_kv_heads):
        return False
    if impl._is_sm103 and _prefers_fa4_on_sm103_shape(sq, skv, head_dim):
        return False
    if impl._is_sm100:
        # B200/sm_100: cuDNN SDPA measured 1.25-1.5x faster than FA4 CuTe
        # for dense non-causal diffusion attention, both self-attn
        # (Sq == Skv, up to S=506K) and cross-attn (Skv = text len).
        # FA4's faster sub-tile kernel pays off inside a graph: captured
        # segments and the eager breaks of a replay. In plain eager its host
        # dispatch loses to cuDNN.
        # Keep exact requests on the reference route: cuDNN and FA4 differ
        # in rounding. The BCG scope includes warmup, priming FA4 for capture.
        if not is_in_breakable_cuda_graph() and get_current_replay_token() is None:
            context = get_forward_context_or_none()
            if context is not None and quality_allows(context.quality, "lossless"):
                return True
        short_side, long_side = sorted((sq, skv))
        return short_side >= 128 or long_side < 128
    if impl._is_sm120:
        # SM12.x: cuDNN's sm120 SDPA kernel beats PyTorch's FA2 kernel on
        # dense non-causal diffusion attention, self- and cross-attn (a
        # MiniMax-H3 DiT step on 2x RTX PRO 6000 TP2 is 4.3% faster end to
        # end). Like sm_100's tile-sized shapes, this does not depend on the
        # request quality: there is no sub-tile kernel to keep apart here.
        return True
    if sq != skv:
        return False
    return head_dim == 64 and sq == 1024 and batch >= 4


def _quality_allows_lossless() -> bool:
    """Whether the current forward pass allows lossless fast paths (rejects exact).

    Reads ``forward_batch.sampling_params.quality`` when present (MiniMax-H3
    sets ``forward_batch`` without passing ``quality=`` to ``set_forward_context``),
    falling back to ``context.quality`` otherwise.
    """
    context = get_forward_context_or_none()
    if context is None:
        return False
    sampling_params = getattr(context.forward_batch, "sampling_params", None)
    req_quality = getattr(sampling_params, "quality", None)
    if req_quality is not None:
        return quality_allows(req_quality, "lossless")
    return quality_allows(context.quality, "lossless")


def _build_sm100_flashinfer_cute_dsl_impl(
    *,
    num_heads: int,
    head_size: int,
    causal: bool,
    softmax_scale: float,
    num_kv_heads: int | None,
    prefix: str,
    extra_impl_args: dict,
):
    """Lazily instantiate FlashInferCuteDSLImpl on SM100 (B200) if flashinfer is installed."""
    if causal or head_size != 128:
        return None
    try:
        from flashinfer.prefill import (  # noqa: F401
            BatchPrefillWithRaggedKVCacheWrapper,
        )

        from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
            FlashInferCuteDSLImpl,
        )
    except ImportError:
        return None
    return FlashInferCuteDSLImpl(
        num_heads=num_heads,
        head_size=head_size,
        causal=causal,
        softmax_scale=softmax_scale,
        num_kv_heads=num_kv_heads,
        prefix=f"{prefix}.flashinfer_cute_dsl",
        enforce_sm100_guards=False,
        check_cuda_graph_capture=False,
        **extra_impl_args,
    )


def _build_sm120_flashinfer_cudnn_impl(
    *,
    num_heads: int,
    head_size: int,
    causal: bool,
    softmax_scale: float,
    num_kv_heads: int | None,
    prefix: str,
    extra_impl_args: dict,
):
    """Lazily instantiate FlashInferCudnnSM120Impl on SM120 if flashinfer supports it."""
    if causal or head_size != 128:
        return None
    from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cudnn_sm120 import (
        FlashInferCudnnSM120Impl,
        is_flashinfer_cudnn_sm120_available,
    )

    if not is_flashinfer_cudnn_sm120_available():
        return None
    return FlashInferCudnnSM120Impl(
        num_heads=num_heads,
        head_size=head_size,
        causal=causal,
        softmax_scale=softmax_scale,
        num_kv_heads=num_kv_heads,
        prefix=f"{prefix}.flashinfer_cudnn_sm120",
        **extra_impl_args,
    )


class DynamicCudnnSDPABackend(SDPABackend):
    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.DYNAMIC_CUDNN_SDPA

    @staticmethod
    def get_impl_cls() -> type["DynamicCudnnSDPAImpl"]:
        return DynamicCudnnSDPAImpl


class DynamicCudnnSDPAImpl(SDPAImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn import (
            FlashAttentionImpl,
            set_fa_ver,
        )

        self.causal = causal
        self.head_size = head_size
        self.packed_trailing_padding = bool(
            extra_impl_args.get("packed_trailing_padding", False)
        )
        capability = (
            torch.cuda.get_device_capability() if torch.cuda.is_available() else None
        )
        self._is_sm100 = capability is not None and capability[0] == 10
        self._is_sm100_b200 = capability == (10, 0)
        self._is_sm103 = capability == (10, 3)
        self._is_sm120 = capability is not None and capability[0] == 12
        # Set once cuDNN SDPA raised for this layer; permanently pins the
        # fail-safe path so we do not retry every step. FlashInfer cute-dsl
        # deterministic failures are instead scoped per plan key in a bounded
        # cache so one failing shape never disables unrelated shapes.
        self._cudnn_failed = False
        self._flashinfer_failed_plans: OrderedDict[tuple[Any, ...], None] = (
            OrderedDict()
        )
        self.flashinfer_cute_dsl_impl = (
            _build_sm100_flashinfer_cute_dsl_impl(
                num_heads=num_heads,
                head_size=head_size,
                causal=causal,
                softmax_scale=softmax_scale,
                num_kv_heads=num_kv_heads,
                prefix=prefix,
                extra_impl_args=extra_impl_args,
            )
            if self._is_sm100_b200
            else None
        )
        self.flashinfer_cudnn_sm120_impl = (
            _build_sm120_flashinfer_cudnn_impl(
                num_heads=num_heads,
                head_size=head_size,
                causal=causal,
                softmax_scale=softmax_scale,
                num_kv_heads=num_kv_heads,
                prefix=prefix,
                extra_impl_args=extra_impl_args,
            )
            if self._is_sm120
            else None
        )
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
            set_fa_ver(4)
        self.cudnn_impl = CudnnSDPAImpl(
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            softmax_scale=softmax_scale,
            num_kv_heads=num_kv_heads,
            prefix=f"{prefix}.cudnn",
            **extra_impl_args,
        )
        # SM12.x falls back to Torch SDPA (PyTorch's FA2 kernel), its previous
        # default: the FA4 CuTe kernels run slower than both there.
        fallback_cls = SDPAImpl if self._is_sm120 else FlashAttentionImpl
        self.fa_impl = fallback_cls(
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            softmax_scale=softmax_scale,
            num_kv_heads=num_kv_heads,
            prefix=f"{prefix}.fa",
            **extra_impl_args,
        )

    def _record_flashinfer_failed_plan(self, plan_key: tuple[Any, ...]) -> None:
        self._flashinfer_failed_plans[plan_key] = None
        self._flashinfer_failed_plans.move_to_end(plan_key)
        while len(self._flashinfer_failed_plans) > _MAX_FAILED_FLASHINFER_PLANS:
            self._flashinfer_failed_plans.popitem(last=False)

    def _use_cudnn_sdpa(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> bool:
        del value
        return _use_cudnn_sdpa_for_shape(
            self,
            batch=query.shape[0],
            sq=query.shape[1],
            skv=key.shape[1],
            num_heads=query.shape[2],
            num_kv_heads=key.shape[2],
            head_dim=query.shape[-1],
            dtype=query.dtype,
            device_type=query.device.type,
        )

    def _use_flashinfer_cute_dsl_for_shape(
        self,
        *,
        batch: int,
        sq: int,
        skv: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        value_head_dim: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        device_type: str,
        use_routing_override: bool = True,
        check_failed_plans: bool = True,
    ) -> bool:
        if (
            not self._is_sm100_b200
            or self.flashinfer_cute_dsl_impl is None
            or not envs.SGLANG_DIFFUSION_SM100_FLASHINFER_CUTE_DSL
        ):
            return False
        if not _quality_allows_lossless():
            return False
        from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
            effective_routing_heads,
            is_cuda_graph_capture_active,
            prefers_flashinfer_cute_dsl_on_sm100,
        )

        if is_cuda_graph_capture_active():
            return False
        if check_failed_plans and self._flashinfer_failed_plans:
            plan_key = _flashinfer_plan_key(
                batch=batch,
                sq=sq,
                skv=skv,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                value_head_dim=value_head_dim,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
            )
            if plan_key in self._flashinfer_failed_plans:
                return False
        eff_heads, eff_kv_heads = (
            effective_routing_heads(num_heads, num_kv_heads)
            if use_routing_override
            else (num_heads, num_kv_heads)
        )
        return prefers_flashinfer_cute_dsl_on_sm100(
            sq=sq,
            skv=skv,
            num_heads=eff_heads,
            num_kv_heads=eff_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            dtype=q_dtype,
            device_type=device_type,
            causal=self.causal,
        )

    def _use_flashinfer_cute_dsl(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> bool:
        return self._use_flashinfer_cute_dsl_for_shape(
            batch=query.shape[0],
            sq=query.shape[1],
            skv=key.shape[1],
            num_heads=query.shape[2],
            num_kv_heads=key.shape[2],
            head_dim=query.shape[3],
            value_head_dim=value.shape[3],
            q_dtype=query.dtype,
            kv_dtype=key.dtype,
            device_type=query.device.type,
        )

    def _use_flashinfer_cudnn_sm120_for_shape(
        self,
        *,
        batch: int,
        sq: int,
        skv: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        value_head_dim: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        v_dtype: torch.dtype | None = None,
        device_type: str,
        use_routing_override: bool = True,
        check_failed_plans: bool = True,
    ) -> bool:
        if not self._is_sm120 or self.flashinfer_cudnn_sm120_impl is None:
            return False
        if q_dtype != kv_dtype or (v_dtype is not None and v_dtype != q_dtype):
            return False
        if not _quality_allows_lossless():
            return False
        if check_failed_plans and self._flashinfer_failed_plans:
            plan_key = _flashinfer_plan_key(
                batch=batch,
                sq=sq,
                skv=skv,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                value_head_dim=value_head_dim,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
            )
            if plan_key in self._flashinfer_failed_plans:
                return False
        from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cudnn_sm120 import (
            prefers_flashinfer_cudnn_sm120,
        )
        from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
            effective_routing_heads,
        )

        eff_heads, eff_kv_heads = (
            effective_routing_heads(num_heads, num_kv_heads)
            if use_routing_override
            else (num_heads, num_kv_heads)
        )
        return prefers_flashinfer_cudnn_sm120(
            sq=sq,
            skv=skv,
            num_heads=eff_heads,
            num_kv_heads=eff_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            dtype=q_dtype,
            device_type=device_type,
            causal=self.causal,
        )

    def _use_flashinfer_cudnn_sm120(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> bool:
        return self._use_flashinfer_cudnn_sm120_for_shape(
            batch=query.shape[0],
            sq=query.shape[1],
            skv=key.shape[1],
            num_heads=query.shape[2],
            num_kv_heads=key.shape[2],
            head_dim=query.shape[3],
            value_head_dim=value.shape[3],
            q_dtype=query.dtype,
            kv_dtype=key.dtype,
            v_dtype=value.dtype,
            device_type=query.device.type,
        )

    def _use_flashinfer_cudnn_sm120_varlen(
        self,
        *,
        seg_lens: tuple[int, ...],
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        value_head_dim: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        v_dtype: torch.dtype,
        device_type: str,
    ) -> bool:
        if not self._is_sm120 or self.flashinfer_cudnn_sm120_impl is None:
            return False
        if q_dtype != kv_dtype or v_dtype != q_dtype:
            return False
        if not _quality_allows_lossless():
            return False
        if self._flashinfer_failed_plans:
            min_seg = min(seg_lens)
            plan_key = _flashinfer_plan_key(
                batch=len(seg_lens),
                sq=min_seg,
                skv=min_seg,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                value_head_dim=value_head_dim,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
            )
            if plan_key in self._flashinfer_failed_plans:
                return False
        from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cudnn_sm120 import (
            prefers_flashinfer_cudnn_sm120_varlen,
        )

        return prefers_flashinfer_cudnn_sm120_varlen(
            seg_lens=seg_lens,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            dtype=q_dtype,
            device_type=device_type,
            causal=self.causal,
        )

    def pipeline_routing_decision(
        self,
        *,
        batch: int,
        sq: int,
        skv: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        value_head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> str:
        """Return rank-consistent effective kernel route for Ulysses pipelining.

        Never consults rank-local failure state (``_flashinfer_failed_plans`` or
        ``_cudnn_failed``) so every Ulysses rank always enters the same
        collective sequence and verification key.
        """
        if self._use_flashinfer_cute_dsl_for_shape(
            batch=batch,
            sq=sq,
            skv=skv,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            q_dtype=dtype,
            kv_dtype=dtype,
            device_type=device.type,
            use_routing_override=False,
            check_failed_plans=False,
        ):
            return "flashinfer_cute_dsl"
        if self._use_flashinfer_cudnn_sm120_for_shape(
            batch=batch,
            sq=sq,
            skv=skv,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            q_dtype=dtype,
            kv_dtype=dtype,
            device_type=device.type,
            use_routing_override=False,
            check_failed_plans=False,
        ):
            return "flashinfer_cudnn_sm120"
        if _use_cudnn_sdpa_for_shape(
            self,
            batch=batch,
            sq=sq,
            skv=skv,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device_type=device.type,
            check_cudnn_failed=False,
        ):
            return "cudnn"
        return f"fa:{type(self.fa_impl).__name__}"

    @property
    def supports_asymmetric_varlen(self) -> bool:
        return self.fa_impl.supports_asymmetric_varlen

    def prefers_dense_qkv(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> bool:
        """Whether 3D ``[T, H, D]`` Q/K/V will route to FlashInfer Blackwell FMHA."""
        q4, k4, v4 = query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0)
        return self._use_flashinfer_cute_dsl(
            q4, k4, v4
        ) or self._use_flashinfer_cudnn_sm120(q4, k4, v4)

    def _handle_flashinfer_error_for_plan(
        self,
        *,
        plan_key: tuple[Any, ...],
        shape_desc: str,
        exc: RuntimeError,
    ) -> None:
        if _is_transient_allocation_error(exc):
            from sglang.multimodal_gen.runtime.layers.attention.backends.flashinfer_cute_dsl import (
                mark_transient_fallback,
            )

            mark_transient_fallback()
            logger.warning_once(
                "FlashInfer cute-dsl attention hit a transient allocation "
                "error for %s (%s); falling back to cuDNN SDPA for this "
                "call without disabling FlashInfer.",
                shape_desc,
                exc,
            )
        else:
            logger.warning_once(
                "FlashInfer cute-dsl attention failed for %s (%s); "
                "falling back to cuDNN SDPA for this plan key in %s.",
                shape_desc,
                exc,
                type(self).__name__,
            )
            self._record_flashinfer_failed_plan(plan_key)

    def _handle_flashinfer_error(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        exc: RuntimeError,
    ) -> None:
        plan_key = _flashinfer_plan_key(
            batch=query.shape[0],
            sq=query.shape[1],
            skv=key.shape[1],
            num_heads=query.shape[2],
            num_kv_heads=key.shape[2],
            head_dim=query.shape[3],
            value_head_dim=value.shape[3],
            q_dtype=query.dtype,
            kv_dtype=key.dtype,
        )
        shape_desc = (
            f"B={query.shape[0]}, Sq={query.shape[1]}, Skv={key.shape[1]}, "
            f"H={query.shape[2]}, Hkv={key.shape[2]}, "
            f"D={query.shape[3]}/{value.shape[3]}, dtype={query.dtype}"
        )
        self._handle_flashinfer_error_for_plan(
            plan_key=plan_key,
            shape_desc=shape_desc,
            exc=exc,
        )

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_k: int | None = None,
        cu_seqlens_k_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if cu_seqlens_k is not None:
            return self.fa_impl.forward_varlen(
                query,
                key,
                value,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_k=max_seqlen_k,
                cu_seqlens_k_host=cu_seqlens_k_host,
            )
        if self.packed_trailing_padding and cu_seqlens_host is not None:
            used = trailing_padding_used_len(
                total_tokens=query.shape[0],
                max_seqlen=max_seqlen,
                bounds=tuple(cu_seqlens_host),
            )
            if used is not None:
                q_live = query[:used].unsqueeze(0)
                k_live = key[:used].unsqueeze(0)
                v_live = value[:used].unsqueeze(0)
                flashinfer_impl = None
                if self._use_flashinfer_cute_dsl(q_live, k_live, v_live):
                    flashinfer_impl = self.flashinfer_cute_dsl_impl
                elif self._use_flashinfer_cudnn_sm120(q_live, k_live, v_live):
                    flashinfer_impl = self.flashinfer_cudnn_sm120_impl
                if flashinfer_impl is not None:
                    output = query.new_empty(
                        query.shape[0], query.shape[1], value.shape[2]
                    )
                    output[used:].zero_()
                    dst = output[:used].unsqueeze(0)
                    written = False
                    try:
                        written = flashinfer_impl.forward_into(
                            q_live, k_live, v_live, dst, None
                        )
                    except RuntimeError as e:
                        self._handle_flashinfer_error(q_live, k_live, v_live, e)
                    if not written:
                        dst.copy_(self.forward(q_live, k_live, v_live, None))
                    return output
        bounds: tuple[int, ...] | None = (
            tuple(cu_seqlens_host) if cu_seqlens_host is not None else None
        )
        if (
            self._is_sm100_b200
            and self.flashinfer_cute_dsl_impl is not None
            and query.ndim == 3
            and query.shape[0] > 0
            and query.shape[0] == key.shape[0] == value.shape[0]
        ):
            if bounds is None:
                bounds = tuple(int(item) for item in cu_seqlens.tolist())
            if len(bounds) > 2 and bounds[0] == 0 and bounds[-1] == query.shape[0]:
                seg_lens = [
                    stop - start for start, stop in zip(bounds[:-1], bounds[1:])
                ]
                min_seg = min(seg_lens)
                if (
                    min_seg > 0
                    and len(set(seg_lens)) > 1
                    and self._use_flashinfer_cute_dsl_for_shape(
                        batch=len(seg_lens),
                        sq=min_seg,
                        skv=min_seg,
                        num_heads=query.shape[1],
                        num_kv_heads=key.shape[1],
                        head_dim=query.shape[2],
                        value_head_dim=value.shape[2],
                        q_dtype=query.dtype,
                        kv_dtype=key.dtype,
                        device_type=query.device.type,
                    )
                ):
                    try:
                        return self.flashinfer_cute_dsl_impl.forward_varlen(
                            query,
                            key,
                            value,
                            cu_seqlens=cu_seqlens,
                            max_seqlen=max_seqlen,
                            cu_seqlens_host=bounds,
                        )
                    except RuntimeError as e:
                        plan_key = _flashinfer_plan_key(
                            batch=len(seg_lens),
                            sq=min_seg,
                            skv=min_seg,
                            num_heads=query.shape[1],
                            num_kv_heads=key.shape[1],
                            head_dim=query.shape[2],
                            value_head_dim=value.shape[2],
                            q_dtype=query.dtype,
                            kv_dtype=key.dtype,
                        )
                        shape_desc = (
                            f"varlen B={len(seg_lens)}, min_S={min_seg}, "
                            f"max_S={max_seqlen}, H={query.shape[1]}, "
                            f"Hkv={key.shape[1]}, D={query.shape[2]}/{value.shape[2]}, "
                            f"dtype={query.dtype}"
                        )
                        self._handle_flashinfer_error_for_plan(
                            plan_key=plan_key,
                            shape_desc=shape_desc,
                            exc=e,
                        )
                        if _use_cudnn_sdpa_for_shape(
                            self,
                            batch=1,
                            sq=min_seg,
                            skv=min_seg,
                            num_heads=query.shape[1],
                            num_kv_heads=key.shape[1],
                            head_dim=query.shape[2],
                            dtype=query.dtype,
                            device_type=query.device.type,
                        ):
                            try:
                                return self.cudnn_impl.forward_varlen(
                                    query,
                                    key,
                                    value,
                                    cu_seqlens=cu_seqlens,
                                    max_seqlen=max_seqlen,
                                    cu_seqlens_host=bounds,
                                )
                            except RuntimeError as cudnn_err:
                                logger.warning_once(
                                    "cuDNN SDPA varlen failed (%s); falling back to %s for %s.",
                                    cudnn_err,
                                    type(self.fa_impl).__name__,
                                    type(self).__name__,
                                )
                                self._cudnn_failed = True
                        return self.fa_impl.forward_varlen(
                            query,
                            key,
                            value,
                            cu_seqlens=cu_seqlens,
                            max_seqlen=max_seqlen,
                            cu_seqlens_host=bounds,
                        )
        if (
            self._is_sm120
            and self.flashinfer_cudnn_sm120_impl is not None
            and query.ndim == 3
            and query.shape[0] > 0
            and query.shape[0] == key.shape[0] == value.shape[0]
        ):
            if bounds is None:
                bounds = tuple(int(item) for item in cu_seqlens.tolist())
            if len(bounds) > 2 and bounds[0] == 0 and bounds[-1] == query.shape[0]:
                seg_lens = tuple(
                    stop - start for start, stop in zip(bounds[:-1], bounds[1:])
                )
                if self._use_flashinfer_cudnn_sm120_varlen(
                    seg_lens=seg_lens,
                    num_heads=query.shape[1],
                    num_kv_heads=key.shape[1],
                    head_dim=query.shape[2],
                    value_head_dim=value.shape[2],
                    q_dtype=query.dtype,
                    kv_dtype=key.dtype,
                    v_dtype=value.dtype,
                    device_type=query.device.type,
                ):
                    try:
                        return self.flashinfer_cudnn_sm120_impl.forward_varlen(
                            query,
                            key,
                            value,
                            cu_seqlens=cu_seqlens,
                            max_seqlen=max_seqlen,
                            cu_seqlens_host=bounds,
                        )
                    except RuntimeError as e:
                        min_seg = min(seg_lens)
                        plan_key = _flashinfer_plan_key(
                            batch=len(seg_lens),
                            sq=min_seg,
                            skv=min_seg,
                            num_heads=query.shape[1],
                            num_kv_heads=key.shape[1],
                            head_dim=query.shape[2],
                            value_head_dim=value.shape[2],
                            q_dtype=query.dtype,
                            kv_dtype=key.dtype,
                        )
                        shape_desc = (
                            f"sm120 varlen B={len(seg_lens)}, min_S={min_seg}, "
                            f"max_S={max_seqlen}, H={query.shape[1]}, "
                            f"Hkv={key.shape[1]}, D={query.shape[2]}/{value.shape[2]}, "
                            f"dtype={query.dtype}"
                        )
                        self._handle_flashinfer_error_for_plan(
                            plan_key=plan_key,
                            shape_desc=shape_desc,
                            exc=e,
                        )
        return super().forward_varlen(
            query,
            key,
            value,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=bounds,
        )

    def forward_into(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        out: torch.Tensor | None,
        attn_metadata: AttentionMetadata,
    ) -> bool:
        if out is not None and self._use_flashinfer_cute_dsl(query, key, value):
            try:
                return self.flashinfer_cute_dsl_impl.forward_into(
                    query, key, value, out, attn_metadata
                )
            except RuntimeError as e:
                self._handle_flashinfer_error(query, key, value, e)
                return False
        if out is not None and self._use_flashinfer_cudnn_sm120(query, key, value):
            try:
                return self.flashinfer_cudnn_sm120_impl.forward_into(
                    query, key, value, out, attn_metadata
                )
            except RuntimeError as e:
                self._handle_flashinfer_error(query, key, value, e)
                return False
        if (
            self._use_cudnn_sdpa(query, key, value)
            or self._use_flashinfer_cute_dsl(query, key, value)
            or self._use_flashinfer_cudnn_sm120(query, key, value)
        ):
            return False
        return self.fa_impl.forward_into(query, key, value, out, attn_metadata)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> torch.Tensor:
        # LSE is only produced by the FA impl (e.g. ring attention).
        if not kwargs.get("return_softmax_lse") and self._use_flashinfer_cute_dsl(
            query, key, value
        ):
            try:
                return self.flashinfer_cute_dsl_impl.forward(
                    query, key, value, attn_metadata
                )
            except RuntimeError as e:
                self._handle_flashinfer_error(query, key, value, e)
        if not kwargs.get("return_softmax_lse") and self._use_flashinfer_cudnn_sm120(
            query, key, value
        ):
            try:
                return self.flashinfer_cudnn_sm120_impl.forward(
                    query, key, value, attn_metadata
                )
            except RuntimeError as e:
                self._handle_flashinfer_error(query, key, value, e)
        if not kwargs.get("return_softmax_lse") and self._use_cudnn_sdpa(
            query, key, value
        ):
            try:
                return self.cudnn_impl.forward(query, key, value, attn_metadata)
            except RuntimeError as e:
                # cuDNN raises "No available kernel" for some shapes; pin the
                # fail-safe path for this layer and keep going.
                logger.warning_once(
                    "cuDNN SDPA failed (%s); falling back to %s for %s.",
                    e,
                    type(self.fa_impl).__name__,
                    type(self).__name__,
                )
                self._cudnn_failed = True
        if self._is_sm120:
            # SDPAImpl takes no FA-only keywords, as when Torch SDPA was the default
            return self.fa_impl.forward(query, key, value, attn_metadata)
        return self.fa_impl.forward(query, key, value, attn_metadata, **kwargs)
