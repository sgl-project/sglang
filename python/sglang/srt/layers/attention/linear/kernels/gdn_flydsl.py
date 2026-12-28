"""AITER FlyDSL prefill kernels for GDN linear attention."""

import importlib
from collections.abc import Sequence

import torch

from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.utils.log_utils import rank0_log


def _load_aiter_flydsl_gdn():
    try:
        from aiter.ops.flydsl.linear_attention_prefill_kernels import (
            chunk_gated_delta_rule_fwd_h_flydsl_opt,
            gdn_prepare_flydsl_supported,
            gdn_prepare_fwd_flydsl,
        )
        from aiter.ops.prefill_batch_metadata import (
            build_gated_delta_rule_prefill_metadata,
        )
        from aiter.ops.triton._triton_kernels.gated_delta_net.prefill.chunk_o import (
            chunk_fwd_o_opt_vk,
        )
        from aiter.ops.triton._triton_kernels.gated_delta_net.utils import (
            l2norm_fwd,
        )
    except ImportError as exc:
        raise ImportError(
            "The FlyDSL GDN prefill backend requires the AITER version shipped "
            "with the SGLang ROCm image."
        ) from exc

    # The stages of AITER's chunk_gated_delta_rule_opt_vk, which discards the
    # per-chunk states `h` that radix-cache Mamba state tracking reads.
    def prefill(
        q, k, v, g, beta, *, o, ssm_states, cache_indices, cu_seqlens, prefill_metadata
    ):
        q, _ = l2norm_fwd(q)
        k, _ = l2norm_fwd(k)
        w, u, g_cumsum = gdn_prepare_fwd_flydsl(
            k=k,
            v=v,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            use_exp2=True,
            prefill_metadata=prefill_metadata,
        )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h_flydsl_opt(
            k=k,
            w=w,
            u=u,
            g=g_cumsum,
            initial_state=ssm_states,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            state_dtype=ssm_states.dtype,
            use_exp2=True,
            g_head_major=True,
            prefill_metadata=prefill_metadata,
            snapshot_dtype=torch.bfloat16,
            initial_state_indices=cache_indices,
            inplace_final_state=True,
        )
        if o is None:
            o = v.new_empty(v.shape)
        o = chunk_fwd_o_opt_vk(
            q=q,
            k=k,
            v=v_new,
            o=o,
            h=h,
            g=g_cumsum,
            scale=k.shape[-1] ** -0.5,
            cu_seqlens=cu_seqlens,
            use_exp2=True,
            prefill_metadata=prefill_metadata,
        )
        return o, h

    return (
        prefill,
        gdn_prepare_flydsl_supported,
        build_gated_delta_rule_prefill_metadata,
    )


class FlyDSLGDNKernel(TritonGDNKernel):
    """GDN prefill via AITER FlyDSL. Decode and verify stay on Triton."""

    supports_direct_pool_track_state: bool = False
    _logged_triton_fallback = False
    _indices_batch = None

    def __init__(self):
        super().__init__()
        (
            self._prefill_fn,
            self._prepare_supported,
            self._metadata_builder,
        ) = _load_aiter_flydsl_gdn()
        # FlyDSL returns per-chunk states; do not inherit Triton's packed
        # checkpoint advertisement or the backend will remap track indices.
        self._uses_state_checkpoints_override = False

    def build_prefill_metadata(
        self,
        seq_lens_cpu: Sequence[int],
        *,
        cu_seqlens: torch.Tensor,
    ):
        return self._metadata_builder(
            seq_lens_cpu,
            cu_seqlens=cu_seqlens,
            chunk_size=64,
        )

    def _supports_inputs(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ssm_states: torch.Tensor,
    ) -> bool:
        # The prepare check also covers bf16 K/V with head dim 128.
        return (
            q.dtype == torch.bfloat16
            and ssm_states.dtype in (torch.bfloat16, torch.float32)
            and self._prepare_supported(k, v)
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        inplace_update: bool = True,
        **kwargs,
    ) -> tuple:
        prefill_metadata = kwargs.get("prefill_metadata")
        if (
            prefill_metadata is None
            or not inplace_update
            or not self._supports_inputs(q, k, v, ssm_states)
        ):
            if not self._logged_triton_fallback:
                self._logged_triton_fallback = True
                rank0_log(
                    "FlyDSL GDN prefill fell back to Triton "
                    f"(schedule={prefill_metadata is not None}, "
                    f"inplace={inplace_update})."
                )
            return super().extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                inplace_update=inplace_update,
                **kwargs,
            )

        # DP-attention MLP-sync rows use -1 as a padding marker. AITER's
        # indexed K5 path expects an in-bounds slot, so send those ignored rows
        # to row 0, the padding sink of both the pool and its staged copy.
        # The indices are fixed within a batch, so remap once per batch rather
        # than once per layer.
        if self._indices_batch is not prefill_metadata:
            self._indices_batch = prefill_metadata
            self._ssm_cache_indices = torch.where(
                cache_indices >= 0, cache_indices, 0
            ).to(torch.int32)
        output, h = self._prefill_fn(
            q,
            k,
            v,
            g,
            beta,
            o=kwargs.get("output"),
            ssm_states=ssm_states,
            cache_indices=self._ssm_cache_indices,
            cu_seqlens=query_start_loc,
            prefill_metadata=prefill_metadata,
        )
        # Every backend caller reads the snapshot instead of h once it passes one.
        if kwargs.get("track_state") is not None:
            _fill_track_state_from_h(
                h,
                kwargs["track_state"],
                kwargs["track_chunk_idx"],
                query_start_loc,
                kwargs.get("track_state_indices"),
            )
        return output, None, h


def _load_aiter_fused_gdn(entry: str):
    """The fused kernel and its support check, or None on an AITER without them."""
    try:
        module = importlib.import_module(f"aiter.ops.flydsl.{entry}")
    except ImportError:
        return None
    return getattr(module, f"{entry}_fwd"), getattr(module, f"{entry}_supported")


def _fill_track_state_from_h(
    h: torch.Tensor,
    track_state: torch.Tensor,
    track_chunk_idx: torch.Tensor,
    query_start_loc: torch.Tensor,
    track_state_indices: torch.Tensor | None = None,
) -> None:
    """Copy each sequence's tracked chunk-start state out of the per-chunk ``h``,
    to row n of ``track_state`` or, if it is the state pool, to the given slot.

    ``h`` is [1, total_chunks, H, V, K] with each sequence's 64-token chunks
    contiguous. Rows with ``track_chunk_idx < 0`` receive an arbitrary chunk and
    are never read; in the pool, that is the reserved slot 0.
    Index math stays on the device so the copy does not sync the stream.
    """
    seq_lens = query_start_loc[1:] - query_start_loc[:-1]
    num_chunks = (seq_lens + 63) // 64
    first_chunk = torch.cumsum(num_chunks, 0) - num_chunks
    src = (first_chunk + track_chunk_idx.clamp(min=0)).clamp(max=h.shape[1] - 1)
    rows = h[0].index_select(0, src.long())
    if track_state_indices is None:
        track_state.copy_(rows)
    else:
        slots = torch.where(track_chunk_idx >= 0, track_state_indices, 0)
        track_state.index_copy_(0, slots.long(), rows.to(track_state.dtype))


class FlyDSLFusedGDNKernel(FlyDSLGDNKernel):
    """GDN prefill in one of AITER's fused FlyDSL kernels: the chunk loop keeps the
    state on chip, and q/k l2norm and the radix track snapshot run in-kernel.
    Batches it declines take the staged FlyDSL path."""

    supports_track_state_snapshot = True
    _logged_staged_fallback = False
    _max_seqlen_batch = None

    def __init__(self, fused_fn, fused_supported, *, two_pass: bool = False):
        super().__init__()
        # Only gdn_two_pass_prefill writes snapshots straight into pool slots.
        self.supports_direct_pool_track_state = two_pass
        self._fused_fn = fused_fn
        self._fused_supported = fused_supported

    def _batch_max_seqlen(self, prefill_metadata) -> int | None:
        # AITER's speed heuristics: gdn_fused_prefill declines long sequences with few
        # heads, where the staged path is faster; gdn_two_pass_prefill picks the width
        # of its chunk loop. Cached once per batch.
        if prefill_metadata is None:
            return None
        if self._max_seqlen_batch is not prefill_metadata:
            self._max_seqlen_batch = prefill_metadata
            self._max_seqlen = max(prefill_metadata.layout.seq_lens_cpu)
        return self._max_seqlen

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        inplace_update: bool = True,
        **kwargs,
    ) -> tuple:
        track_state = kwargs.get("track_state")
        track_chunk_idx = kwargs.get("track_chunk_idx")
        prefill_metadata = kwargs.get("prefill_metadata")
        max_seqlen = self._batch_max_seqlen(prefill_metadata)
        # The fused kernel returns no h, so tracking without a snapshot buffer
        # (batch-invariant mode off) needs the staged path.
        needs_h = track_state is None and kwargs.get("needs_track_state", False)
        gate_args, fused_args = {"max_seqlen": max_seqlen}, {}
        if self.supports_direct_pool_track_state:
            gate_args, fused_args = {}, gate_args
            fused_args["track_state_indices"] = kwargs.get("track_state_indices")
        # Mixed prefill/decode batches (--enable-mixed-chunk) carry no prefill
        # metadata; the staged path sends them to Triton.
        if (
            prefill_metadata is not None
            and inplace_update
            and not needs_h
            and self._fused_supported(q, k, v, g, beta, ssm_states, **gate_args)
        ):
            # The kernel skips negative (padded) cache indices itself.
            output = self._fused_fn(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                cu_seqlens=query_start_loc,
                track_state=track_state,
                track_chunk_idx=track_chunk_idx,
                **fused_args,
            )
            return output, None, None

        if not self._logged_staged_fallback:
            self._logged_staged_fallback = True
            rank0_log(
                "Fused FlyDSL GDN prefill declined a batch; running the staged "
                f"FlyDSL path (inplace={inplace_update}, needs_h={needs_h}, "
                f"max_seqlen={max_seqlen})."
            )
        return super().extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            inplace_update=inplace_update,
            **kwargs,
        )


def create_flydsl_gdn_kernel(ssm_state_dtype: torch.dtype | None) -> FlyDSLGDNKernel:
    """The first of AITER's fused kernels that is installed and takes the state pool's
    dtype, else the staged kernels."""
    entries = {
        torch.bfloat16: ("gdn_two_pass_prefill", "gdn_fused_prefill"),
        torch.float32: ("gdn_two_pass_prefill",),
    }.get(ssm_state_dtype, ())
    for entry in entries:
        fused = _load_aiter_fused_gdn(entry)
        if fused is not None:
            rank0_log(f"FlyDSL GDN prefill: using the fused kernel ({entry}).")
            return FlyDSLFusedGDNKernel(
                *fused, two_pass=entry == "gdn_two_pass_prefill"
            )
    rank0_log(
        "FlyDSL GDN prefill: using the staged kernels; the installed AITER has no "
        f"fused one for a {ssm_state_dtype} SSM state."
    )
    return FlyDSLGDNKernel()
