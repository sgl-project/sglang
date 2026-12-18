"""Decode Attention TP context (CP axis and DP axis).

When context parallelism (or DP-attention) leaves the attention linears
**replicated** (``attn_tp_size == 1``), decode can partition them along the
other axis so each rank computes its slice -- equivalent to a normal TP-layout
GEMM, but without rebuilding the modules or touching process groups.

Two axes share one implementation:

* ``AXIS_CP`` -- slices across ``attn_cp_rank`` / ``attn_cp_size`` (driven by
  ``--enable-cp-decode-attn-tp``).
* ``AXIS_DP`` -- slices across ``attn_dp_rank`` / ``attn_dp_size`` under
  DP-attention (driven by ``SGLANG_DP_DECODE_ATTN_TP`` + the runtime switch
  :func:`set_dp_decode_attn_tp`). **Correctness requires every rank in the
  group to run the same batch**, which the scheduler side must guarantee.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.utils import dsa_use_prefill_cp
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.runtime_context import get_device, get_exec, get_lora, get_parallel

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

AXIS_CP = "cp"
AXIS_DP = "dp"

# Runtime switch of the DP axis. Only the scheduler's switch protocol drives it.
_dp_decode_attn_tp_requested = False
_dp_decode_attn_tp_generation = 0


def set_dp_decode_attn_tp(requested: bool) -> None:
    """Request / cancel the DP-axis attention-TP view.

    Callers must guarantee that every rank in the group runs the same batch,
    otherwise the o_proj all-reduce combines heads of different tokens.
    """
    global _dp_decode_attn_tp_requested, _dp_decode_attn_tp_generation
    requested = bool(requested)
    if requested != _dp_decode_attn_tp_requested:
        _dp_decode_attn_tp_generation += 1
    _dp_decode_attn_tp_requested = requested


def dp_decode_attn_tp_requested() -> bool:
    return _dp_decode_attn_tp_requested


def dp_decode_attn_tp_generation() -> int:
    """Monotonic transition id for the DP-axis view (advances on each flip)."""
    return _dp_decode_attn_tp_generation


def dp_decode_attn_tp_active() -> bool:
    """True when the DP-axis head-sliced view is on, including the test hook."""
    if _dp_decode_attn_tp_requested:
        return True
    return bool(envs.SGLANG_DP_DECODE_ATTN_TP_FORCE.get())


def dp_decode_attn_tp_mode_ok(forward_mode) -> bool:
    """Whether ``forward_mode`` may use the DP-axis sliced view.

    TARGET_VERIFY is the speculative decode batch: in the TP view every rank
    holds the same replicated verify batch, so it slices exactly like DECODE.
    """
    if forward_mode.is_decode() or forward_mode.is_target_verify():
        return True
    return bool(envs.SGLANG_DP_TP_EXTEND.get() and forward_mode.is_extend())


def switch_dp_decode_attn_tp(requested: bool, recapture_cuda_graph=None) -> None:
    """Flip the DP-axis attention-TP view; optionally recapture decode graphs.

    Not recapturing is still correct: ``pick_decode_graph_runner`` only picks
    the pre-captured alt (sliced) graph when it can serve the batch, otherwise
    it falls back to eager (never to the semantically mismatched normal graph).

    Must be called at a quiesce point: no forward in flight, all ranks in sync.
    """
    set_dp_decode_attn_tp(requested)
    if recapture_cuda_graph is not None:
        recapture_cuda_graph()


# HF architectures whose attention linears are replicated with tp_size=1 under
# context parallelism, so slicing them to the local CP partition during decode is
# equivalent to a normal TP-layout GEMM. Any model not on this list must not use
# CP decode attention TP. Single arch-string source of truth for the whitelist.
CP_DECODE_ATTN_TP_SUPPORTED_ARCHS: Tuple[str, ...] = (
    # DeepSeek-V4
    "DeepseekV4ForCausalLM",
    "DeepseekV4ForCausalLMNextN",
    "DeepseekV4ForCausalLMDSpark",
    # GLM-5.x (inherits DeepseekV2 attention; DSA path)
    "GlmMoeDsaForCausalLM",
    "GlmMoeDsaForCausalLMNextN",
)

_global_cp_decode_attn_tp_ctx: CpDecodeAttnTpContext | None = None


def can_defer_cp_decode_attn_tp() -> bool:
    """Whether a DSA layer may leave its decode sum to its stage boundary.

    This is a construction-time choice, shared by the weight dispatch and the
    boundary declaration. Only the full-TP CP topology is supported for now;
    the other configurations retain the inline reduction.
    """
    parallel = get_parallel()
    return (
        parallel.enable_cp_decode_attn_tp
        and parallel.enable_prefill_cp
        and parallel.attn_cp_size == parallel.tp_size
        and parallel.attn_cp_size > 1
        and parallel.attn_tp_size == 1
        and parallel.attn_dp_size == 1
        and not parallel.enable_layernorm_sp
        and get_device().device == "cuda"
        and not get_lora().enable_lora
        and not get_exec().overlap.enable_two_batch_overlap
        and not get_exec().comm.enable_quant_communications
    )


def get_cp_decode_attn_tp_ctx() -> CpDecodeAttnTpContext:
    """Return the global CpDecodeAttnTpContext singleton."""
    global _global_cp_decode_attn_tp_ctx
    if _global_cp_decode_attn_tp_ctx is None:
        _global_cp_decode_attn_tp_ctx = CpDecodeAttnTpContext()
    return _global_cp_decode_attn_tp_ctx


def configure_cp_decode_attn_tp(linear, *, defer_all_reduce: bool = False) -> None:
    """Validate the output projection before serving and guard its derived cache.

    Clearing the Python shard cache on a weight update is insufficient: captured
    CUDA graphs still reference the old copies. Until updates refresh those
    buffers in place, use the existing model-owned update rejection protocol.
    This is set at construction, not when a rank first populates its cache.
    """
    if defer_all_reduce and linear.reduce_results:
        raise ValueError(
            "CP decode attention TP deferral requires reduce_results=False"
        )
    if get_parallel().enable_cp_decode_attn_tp and get_parallel().attn_cp_size > 1:
        linear._derived_weight_cache_error = (
            "Online weight updates are not supported with CP decode attention TP: "
            "cached weight/scale shards and captured CUDA graphs would retain old "
            "weights. Restart without --enable-cp-decode-attn-tp to update weights."
        )


class CpDecodeAttnTpContext:
    """Slices replicated attention weights across CP/DP ranks during decode."""

    def __init__(self):
        self.axis: Optional[str] = None

        # DP axis first: when attn_dp_size > 1 the attention heads are sliced
        # across the DP group (attn_tp_size == 1 => weights are replicated).
        if (
            envs.SGLANG_DP_DECODE_ATTN_TP.get()
            and get_parallel().attn_dp_size > 1
        ):
            parallel = get_parallel()
            if (
                parallel.attn_dp_size != parallel.tp_size
                or parallel.attn_cp_size != 1
            ):
                raise ValueError(
                    "SGLANG_DP_DECODE_ATTN_TP requires attn_dp_size == tp_size and "
                    f"attn_cp_size == 1 (got dp={parallel.attn_dp_size}, "
                    f"tp={parallel.tp_size}, cp={parallel.attn_cp_size}). The sliced "
                    "view reduces attention heads over tp_group and gathers postmix "
                    "heads over tp_group, so all tp ranks must be the DP peers "
                    "sharing one batch."
                )
            self.axis = AXIS_DP
            self.decode_tp_rank = get_parallel().attn_dp_rank
            self.decode_tp_size = get_parallel().attn_dp_size
            logger.info(
                "Enable DP decode attention TP (dp_size=%d, dp_rank=%d)",
                self.decode_tp_size,
                self.decode_tp_rank,
            )
        elif (
            get_parallel().enable_cp_decode_attn_tp
            and get_parallel().attn_cp_size > 1
        ):
            self.axis = AXIS_CP
            self.decode_tp_rank = get_parallel().attn_cp_rank
            self.decode_tp_size = get_parallel().attn_cp_size
            logger.info("Enable CP decode attention TP")
        else:
            self.decode_tp_rank = None
            self.decode_tp_size = None

        self.use_decode_attn_tp = False
        self._slice_cache: Dict = {}
        # (obj, attr_name, dim, kind) per cache key, for refresh_slices().
        self._slice_meta: Dict = {}

    @property
    def is_enabled(self) -> bool:
        return self.decode_tp_size is not None and self.decode_tp_size > 1

    def set_decode_attn_tp(self, forward_batch: ForwardBatch):
        prev = self.use_decode_attn_tp
        self._apply_decode_attn_tp(forward_batch)
        if self.use_decode_attn_tp != prev:
            logger.info(
                "[decode_attn_tp] use_decode_attn_tp %s -> %s (axis=%s rank=%s size=%s mode=%s)",
                prev,
                self.use_decode_attn_tp,
                self.axis,
                self.decode_tp_rank,
                self.decode_tp_size,
                forward_batch.forward_mode,
            )

    def _apply_decode_attn_tp(self, forward_batch: ForwardBatch):
        if not self.is_enabled:
            self.use_decode_attn_tp = False
            return
        if self.axis == AXIS_DP:
            # Runtime switch decides.  Decode and TARGET_VERIFY are safe in the
            # replicated TP view; plain EXTEND still needs the explicit flag so
            # collective shapes match the normal path.
            requested = _dp_decode_attn_tp_requested or (
                envs.SGLANG_DP_DECODE_ATTN_TP_FORCE.get()
            )
            self.use_decode_attn_tp = requested and dp_decode_attn_tp_mode_ok(
                forward_batch.forward_mode
            )
            return
        # Skip during prefill context parallel (needs all heads); apply on every
        # other forward, which includes decode.
        self.use_decode_attn_tp = not is_cp_active(
            forward_batch
        ) and not dsa_use_prefill_cp(forward_batch)

    def _slice(
        self, tensor: torch.Tensor, dim: int, *, is_scale: bool = False
    ) -> torch.Tensor:
        if dim not in (0, 1) or tensor.ndim <= dim:
            raise ValueError(
                f"CP decode attn TP: cannot slice {tensor.shape=} at {dim=}"
            )
        if tensor.shape[dim] % self.decode_tp_size:
            raise ValueError(
                f"CP decode attn TP: shape[{dim}]={tensor.shape[dim]} "
                f"not divisible by decode_tp_size={self.decode_tp_size}"
            )
        chunk = tensor.shape[dim] // self.decode_tp_size
        sliced = tensor.narrow(dim, self.decode_tp_rank * chunk, chunk)
        if is_scale and tensor.dtype == torch.int32 and tensor.ndim == 2:
            # DeepGEMM packs four UE8M0 scales per int32 in MN-major order.
            # An N slice retains the full matrix's column stride, while making
            # a K slice contiguous changes it to row-major. Re-layout the shard
            # without unpacking/requantizing; _activate caches this allocation.
            from deep_gemm.utils import get_tma_aligned_size

            aligned_mn = get_tma_aligned_size(sliced.shape[0], sliced.element_size())
            packed = torch.empty_strided(
                (aligned_mn, sliced.shape[1]),
                (1, aligned_mn),
                dtype=sliced.dtype,
                device=sliced.device,
            )[: sliced.shape[0]]
            packed.copy_(sliced)
            return packed
        return sliced if dim == 0 else sliced.contiguous()

    @staticmethod
    def _merged_output_groups(obj) -> Optional[List[int]]:
        from sglang.srt.layers.linear import MergedColumnParallelLinear

        if isinstance(obj, MergedColumnParallelLinear):
            return list(obj.output_sizes)
        return None

    def _merged_row_groups(
        self, raw: torch.Tensor, output_sizes: List[int]
    ) -> Optional[List[int]]:
        """Map the logical output shards onto rows of ``raw`` (weight or scale)."""
        total_rows = sum(output_sizes)
        if raw.ndim == 0 or raw.shape[0] <= 0:
            return None
        if raw.shape[0] == total_rows:
            return output_sizes
        if total_rows % raw.shape[0]:
            return None
        block = total_rows // raw.shape[0]
        if any(size % block for size in output_sizes):
            return None
        return [size // block for size in output_sizes]

    def _slice_merged(
        self, raw: torch.Tensor, output_sizes: List[int], *, is_scale: bool
    ) -> torch.Tensor:
        """Slice a merged [shard0 | shard1 | ...] column-parallel output.

        Each output shard is split independently and the local pieces are
        concatenated in shard order, so a MergedColumnParallelLinear keeps one
        contiguous slice per shard (e.g. [q_up | gate]) instead of taking a
        prefix of the whole concatenation.
        """
        groups = self._merged_row_groups(raw, output_sizes)
        if groups is None:
            raise ValueError(
                f"CP decode attn TP: cannot map merged output sizes {output_sizes} "
                f"onto tensor rows {raw.shape}"
            )
        pieces = []
        offset = 0
        for group in groups:
            if group % self.decode_tp_size:
                raise ValueError(
                    f"CP decode attn TP: merged shard {group} not divisible by "
                    f"decode_tp_size={self.decode_tp_size}"
                )
            local = group // self.decode_tp_size
            start = offset + self.decode_tp_rank * local
            pieces.append(raw.narrow(0, start, local))
            offset += group
        merged = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
        if is_scale and raw.dtype == torch.int32 and raw.ndim == 2:
            from deep_gemm.utils import get_tma_aligned_size

            aligned_mn = get_tma_aligned_size(merged.shape[0], merged.element_size())
            packed = torch.empty_strided(
                (aligned_mn, merged.shape[1]),
                (1, aligned_mn),
                dtype=merged.dtype,
                device=merged.device,
            )[: merged.shape[0]]
            packed.copy_(merged)
            return packed
        return merged.contiguous()

    def _slice_for(self, raw, obj, attr_name: str, dim: int, kind: str) -> torch.Tensor:
        is_scale = attr_name in ("weight_scale_inv", "weight_scale")
        if (
            attr_name == "weight"
            and dim == 1
            and getattr(obj, "aiter_bpreshuffled", False)
        ):
            return self._slice_aiter_bpreshuffled_weight(raw)
        groups = self._merged_output_groups(obj)
        if (
            groups is not None
            and dim == 0
            and self._merged_row_groups(raw, groups) is not None
        ):
            return self._slice_merged(raw, groups, is_scale=is_scale)
        return self._slice(raw, dim, is_scale=is_scale)

    def _slice_aiter_bpreshuffled_weight(self, tensor: torch.Tensor) -> torch.Tensor:
        """Slice an AITER B-preshuffled weight along logical K."""
        from aiter.ops.shuffle import shuffle_weight

        from sglang.srt.layers.quantization.fp8_utils import (
            unshuffle_aiter_fp8_weight,
        )

        logical = unshuffle_aiter_fp8_weight(tensor)
        return shuffle_weight(self._slice(logical, 1), layout=(16, 16))

    # ==================== Unified activate/restore ====================

    def _activate(self, obj, attr_name: str, dim: int, kind: str = "weight"):
        """Replace obj.attr_name with its TP-sliced version. No-op if attr is None."""
        tensor = getattr(obj, attr_name, None)
        if tensor is None:
            return
        if kind == "derived_scale":
            # Depends on the plain scale, which by now holds this rank's slice.
            # Written in place (.data) so Parameters keep their identity.
            is_param = isinstance(tensor, torch.nn.Parameter)
            raw = tensor.data if is_param else tensor
            cache_key = (id(obj), attr_name)
            cache = self._slice_cache.get(cache_key)
            if cache is None:
                cache = (raw, self._rebuild_derived_scale(obj, attr_name), is_param)
                self._slice_cache[cache_key] = cache
                self._slice_meta[cache_key] = (obj, attr_name, dim, kind)
            if is_param:
                tensor.data = cache[1]
            else:
                setattr(obj, attr_name, cache[1])
            return
        is_param = isinstance(tensor, torch.nn.Parameter)
        raw = tensor.data if is_param else tensor
        if not isinstance(raw, torch.Tensor) or raw.dim() <= dim:
            raise ValueError(
                f"CP decode attn TP: {type(obj).__name__}.{attr_name} "
                f"is not sliceable along dimension {dim}"
            )

        cache_key = (id(obj), attr_name)
        cache = self._slice_cache.get(cache_key)
        if cache is None:
            sliced = self._slice_for(raw, obj, attr_name, dim, kind)
            # Cache shards to avoid recomputation and keep CUDA graph pointers stable.
            cache = (raw, sliced, is_param)
            self._slice_cache[cache_key] = cache
            self._slice_meta[cache_key] = (obj, attr_name, dim, kind)

        if cache[2]:
            tensor.data = cache[1]
        else:
            setattr(obj, attr_name, cache[1])

    def _restore(self, obj, attr_name: str):
        cache = self._slice_cache.get((id(obj), attr_name))
        if cache is None:
            return
        orig, _, is_param = cache
        if is_param:
            getattr(obj, attr_name).data = orig
        else:
            setattr(obj, attr_name, orig)

    def refresh_slices(self) -> int:
        """Recompute every cached slice from the current weights, in place.

        Call after a weight update. Sliced weights are copies and derived scales
        are rebuilt tensors, so without this the TP view keeps serving the
        weights of the first switch. Values are copied into the cached storage
        so the pre-captured alt CUDA graph pointers stay valid. Must run outside
        a forward (the attributes hold the originals). Returns the number of
        refreshed tensors.
        """
        refreshed = 0
        derived = []
        for key, (obj, attr_name, dim, kind) in list(self._slice_meta.items()):
            if kind == "derived_scale":
                derived.append(key)
                continue
            refreshed += self._refresh_one(
                key,
                lambda _raw, _obj, _attr, _dim, _kind: self._slice_for(
                    _raw, _obj, _attr, _dim, _kind
                ),
            )
        # Derived scales are rebuilt from the sliced plain scale, so the plain
        # scales above must be fresh first and temporarily installed.
        for key in derived:
            obj, attr_name, _, _ = self._slice_meta[key]
            plain = self._slice_meta.get((id(obj), "weight_scale_inv"))
            if plain is not None:
                self._activate(obj, "weight_scale_inv", plain[2], plain[3])
            try:
                refreshed += self._refresh_one(
                    key,
                    lambda _raw, _obj, _attr, _dim, _kind, o=obj, a=attr_name: (
                        self._rebuild_derived_scale(o, a)
                    ),
                )
            finally:
                self._restore(obj, "weight_scale_inv")
        return refreshed

    def _refresh_one(self, key, make) -> int:
        obj, attr_name, dim, kind = self._slice_meta[key]
        _, sliced, is_param = self._slice_cache[key]
        cur = getattr(obj, attr_name, None)
        if cur is None:
            return 0
        raw = cur.data if isinstance(cur, torch.nn.Parameter) else cur
        new = make(raw, obj, attr_name, dim, kind)
        if new.shape != sliced.shape or new.dtype != sliced.dtype:
            raise RuntimeError(
                f"decode attention TP: {type(obj).__name__}.{attr_name} changed "
                f"from {tuple(sliced.shape)}/{sliced.dtype} to "
                f"{tuple(new.shape)}/{new.dtype} after a weight update; the "
                "captured alt graphs cannot follow a layout change"
            )
        sliced.copy_(new)
        # The loader may have rebound the attribute: restore() must put back the
        # current original, not the one seen at the first switch.
        self._slice_cache[key] = (raw, sliced, is_param)
        return 1

    # ==================== Linear helpers ====================

    def _get_linear_attrs(self, linear_instance) -> List[Tuple]:
        """Return (obj, attr_name, dim, kind) list for a linear layer."""
        from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear

        if isinstance(linear_instance, RowParallelLinear):
            dim = 1
        elif isinstance(linear_instance, ColumnParallelLinear):
            dim = 0
        else:
            return []

        attrs = [(linear_instance, "weight", dim, "weight")]
        for scale_name in ("weight_scale_inv", "weight_scale"):
            scale = getattr(linear_instance, scale_name, None)
            if scale is not None:
                if dim == 1 and scale.dtype == torch.int32 and scale.ndim == 2:
                    # DeepGEMM UE8M0 packs four 128-element K-block scales per
                    # int32. Checking the padded scale shape alone misses a
                    # logical K boundary inside one of these packed groups.
                    if linear_instance.weight.shape[1] % (self.decode_tp_size * 512):
                        raise ValueError(
                            "CP decode attn TP: each packed UE8M0 K shard must "
                            "contain a multiple of 512 weight columns"
                        )
                attrs.append((linear_instance, scale_name, dim, "scale"))
        # Low-latency dense GEMM operands next to the layer weight: same N/K
        # axes, a sliced view must shrink them too. Absent unless enabled.
        for ll_name in ("_ll_persist_weight_g32", "_ll_persist_sfb_g32"):
            if getattr(linear_instance, ll_name, None) is not None:
                attrs.append(
                    (
                        linear_instance,
                        ll_name,
                        dim,
                        "weight" if ll_name.endswith("weight_g32") else "scale",
                    )
                )
        # MXFP8 backends keep a derived copy of the scale in their own layout.
        # Those layouts are permutations that do not commute with a slice, so
        # they are rebuilt from the already-sliced plain weight_scale_inv.
        for derived in (
            "weight_scale_inv_swizzled",
            "weight_scale_inv_shuffled",
            "weight_scale_inv_deepgemm",
        ):
            if getattr(linear_instance, derived, None) is not None:
                attrs.append((linear_instance, derived, dim, "derived_scale"))
        return attrs

    def _rebuild_derived_scale(self, obj, attr_name: str):
        """Rebuild a backend scale view from the already-sliced plain scale."""
        plain = getattr(obj, "weight_scale_inv", None)
        if plain is None:
            raise RuntimeError(
                f"decode attention TP: {attr_name} exists without weight_scale_inv "
                f"on {type(obj).__name__}; cannot rebuild the sliced scale"
            )
        s = plain.data if isinstance(plain, torch.nn.Parameter) else plain
        if attr_name == "weight_scale_inv_swizzled":
            from flashinfer import block_scale_interleave

            u8 = s if s.dtype == torch.uint8 else s.to(torch.uint8)
            out = block_scale_interleave(u8.contiguous())
            # halops' prepare_linear stores the interleave viewed as (n, k // 32)
            w = getattr(obj, "weight", None)
            if (
                getattr(obj, "halops_mxfp8", False)
                and w is not None
                and out.numel() == u8.numel() == w.shape[0] * (w.shape[1] // 32)
            ):
                out = out.view(w.shape[0], w.shape[1] // 32)
            return out.contiguous()
        raise NotImplementedError(
            f"decode attention TP cannot rebuild {attr_name} for "
            f"{type(obj).__name__}: only the FlashInfer/HALOps 128x4 swizzle is "
            "supported. Run the DP->TP switch with a backend that keeps the "
            "plain weight_scale_inv (blockwise fp8) or add the layout here."
        )

    # ==================== Context manager ====================

    @contextmanager
    def maybe_use_decode_attn_tp(
        self,
        forward_batch: ForwardBatch,
        modules: list,
        tensor_attrs: List[Tuple] = None,
        radix_attn: Optional[RadixAttention] = None,
        defer_all_reduce: bool = False,
    ):
        """Activate decode attention TP for the duration of the block.

        Args:
            modules: Linear layers (ColumnParallel/RowParallel) to slice.
            tensor_attrs: (obj, attr_name, dim[, kind]) tuples for absorbed weights.
            radix_attn: RadixAttention instance whose tp_q_head_num should be
                overridden to match the sliced head count during decode TP.
            defer_all_reduce: The caller's boundary declares and completes the
                CP-rank sum. Otherwise keep the existing inline row reduction.
        """
        self.set_decode_attn_tp(forward_batch)
        if not self.use_decode_attn_tp:
            yield
            return

        all_attrs = []  # (obj, attr_name) pairs to restore
        size_overrides = []  # (linear, size_attr, orig_size)
        row_parallel_decode_flags = []  # (RowParallelLinear, orig_flag) to restore
        orig_tp_q_head_num = None
        try:
            for linear in modules:
                for obj, attr_name, dim, kind in self._get_linear_attrs(linear):
                    self._activate(obj, attr_name, dim, kind)
                    all_attrs.append((obj, attr_name))
                from sglang.srt.layers.linear import RowParallelLinear

                size_attr = (
                    "input_size_per_partition"
                    if isinstance(linear, RowParallelLinear)
                    else "output_size_per_partition"
                )
                orig_size = getattr(linear, size_attr)
                setattr(linear, size_attr, orig_size // self.decode_tp_size)
                size_overrides.append((linear, size_attr, orig_size))

                # Set the decode attn TP flag on RowParallelLinear instances
                if isinstance(linear, RowParallelLinear):
                    row_parallel_decode_flags.append(
                        (linear, linear.use_decode_attn_tp)
                    )
                    if defer_all_reduce and linear.reduce_results:
                        raise ValueError(
                            "CP decode attention TP deferral requires reduce_results=False"
                        )
                    # This flag requests the *inline* row sum; deferred sums
                    # are owned by the boundary even though weights are sliced.
                    linear.use_decode_attn_tp = not defer_all_reduce

            if tensor_attrs:
                for item in tensor_attrs:
                    obj, attr_name, dim = item[:3]
                    kind = item[3] if len(item) > 3 else "weight"
                    self._activate(obj, attr_name, dim, kind)
                    all_attrs.append((obj, attr_name))

            if radix_attn is not None:
                orig_tp_q_head_num = radix_attn.tp_q_head_num
                radix_attn.tp_q_head_num = orig_tp_q_head_num // self.decode_tp_size
            yield
        finally:
            if radix_attn is not None and orig_tp_q_head_num is not None:
                radix_attn.tp_q_head_num = orig_tp_q_head_num
            for linear, orig_flag in reversed(row_parallel_decode_flags):
                linear.use_decode_attn_tp = orig_flag
            for linear, size_attr, orig_size in reversed(size_overrides):
                setattr(linear, size_attr, orig_size)
            for obj, attr_name in reversed(all_attrs):
                self._restore(obj, attr_name)
