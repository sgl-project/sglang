# SPDX-License-Identifier: Apache-2.0
"""FlashInfer experimental b12x KDA prefill kernel wrapper for SM120/SM121."""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.runtime_context import get_resources

logger = logging.getLogger(__name__)

_B12X_MIN_TOKENS = 64
_B12X_MAX_TOKENS = 16384
_B12X_MAX_SEQS = 16
_B12X_HEAD_DIM = 128
_B12X_DEFAULT_SCRATCH_BYTES = 80 << 20


def _load_b12x_kda_prefill():
    import b12x.preparation as b12x_prep
    from flashinfer.experimental.b12x.sequence import kda_prefill as b12x_kda

    return b12x_prep, b12x_kda


def _has_interior_track_snapshot(
    *,
    track_ssm_h_src: Optional[torch.Tensor],
    state_checkpoint_indices: Optional[torch.Tensor],
    num_state_checkpoints: int,
    kwargs: dict[str, Any],
) -> bool:
    if track_ssm_h_src is not None and track_ssm_h_src.numel() > 0:
        return True
    if state_checkpoint_indices is not None and state_checkpoint_indices.numel() > 0:
        return True
    if int(num_state_checkpoints or 0) > 0:
        return True
    return any(
        kwargs.get(key) is not None
        for key in (
            "track_state",
            "track_chunk_idx",
            "checkpoint_state_indices",
            "checkpoint_offsets",
            "checkpoint_counts",
        )
    )


class FlashInferB12xKDAPrefillKernel(LinearAttnKernelBase):
    """Execute KDA prefill on SM120/SM121 via ``flashinfer.experimental.b12x``.

    Untracked eager prefills within the b12x sequence kernel envelope run on
    FlashInfer's SM120/SM121 ``kda_prefill`` pipeline; batches requiring
    interior radix-cache state snapshots, speculative rollback, envelope-strided
    unified-memory state pools, or shapes outside the b12x contract delegate
    transparently to :class:`TritonKDAKernel`.
    """

    uses_state_checkpoints = False
    wants_int64_query_start_loc = False
    supports_track_state_snapshot = True
    supports_safe_gate = True
    prefill_graph_wrapper_cls = None

    def __init__(
        self,
        triton_fallback: Optional[TritonKDAKernel] = None,
        *,
        device_capability: Optional[tuple[int, int]] = None,
    ) -> None:
        cap = device_capability
        if cap is None and torch.cuda.is_available():
            cap = torch.cuda.get_device_capability()
        if cap is not None and cap[0] != 12:
            raise ValueError(
                "FlashInfer b12x KDA prefill requires NVIDIA SM120/SM121; "
                f"got capability {cap}."
            )
        self._triton = triton_fallback or TritonKDAKernel()
        self._plans: dict[tuple[Any, ...], tuple[Any, int]] = {}
        self._warned_fallback = False

    def decode(self, *args, **kwargs):
        raise NotImplementedError("FlashInferB12xKDAPrefillKernel is prefill-only")

    def _triton_extend(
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
        return_intermediate_states: bool,
        kwargs: dict[str, Any],
    ):
        return self._triton.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            return_intermediate_states=return_intermediate_states,
            **kwargs,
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
        return_intermediate_states: bool = False,
        track_ssm_h_src: Optional[torch.Tensor] = None,
        state_checkpoint_indices: Optional[torch.Tensor] = None,
        num_state_checkpoints: int = 0,
        **kwargs,
    ):
        has_unaligned_track = _has_interior_track_snapshot(
            track_ssm_h_src=track_ssm_h_src,
            state_checkpoint_indices=state_checkpoint_indices,
            num_state_checkpoints=num_state_checkpoints,
            kwargs=kwargs,
        )
        is_spec = bool(kwargs.get("is_spec_decode"))
        beta_is_raw = bool(kwargs.get("beta_is_raw", False))
        lower_bound = kwargs.get("lower_bound")
        A_log = kwargs.get("A_log")
        dt_bias = kwargs.get("dt_bias")

        num_tokens = int(q.shape[1]) if q.ndim == 4 else -1
        num_seqs = int(query_start_loc.numel()) - 1
        heads = int(q.shape[2]) if q.ndim == 4 else -1
        hdim = int(q.shape[3]) if q.ndim == 4 else -1

        eligible = (
            not has_unaligned_track
            and not is_spec
            and beta_is_raw
            and lower_bound is not None
            and -5.0 <= float(lower_bound) < 0.0
            and A_log is not None
            and dt_bias is not None
            and q.ndim == 4
            and k.ndim == 4
            and v.ndim == 4
            and q.shape[0] == 1
            and k.shape == q.shape
            and v.shape == q.shape
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and ssm_states.ndim == 4
            and ssm_states.dtype == torch.float32
            and ssm_states.is_contiguous()
            and heads > 0
            and hdim == _B12X_HEAD_DIM
            and ssm_states.shape[1:] == (heads, hdim, hdim)
            and _B12X_MIN_TOKENS <= num_tokens <= _B12X_MAX_TOKENS
            and 1 <= num_seqs <= _B12X_MAX_SEQS
            and cache_indices.numel() >= num_seqs
            and not (q.is_cuda and torch.cuda.is_current_stream_capturing())
        )
        if not eligible:
            return self._triton_extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=return_intermediate_states,
                kwargs={
                    **kwargs,
                    "track_ssm_h_src": track_ssm_h_src,
                    "state_checkpoint_indices": state_checkpoint_indices,
                    "num_state_checkpoints": num_state_checkpoints,
                },
            )

        bound = None
        out3 = None
        b12x_kda = None
        try:
            b12x_prep, b12x_kda = _load_b12x_kda_prefill()
            dev = q.device
            stream_id = torch.cuda.current_stream(dev).cuda_stream if q.is_cuda else 0
            max_slots = int(ssm_states.shape[0])
            plan_key = (dev, max_slots, heads, hdim)
            entry = self._plans.get(plan_key)
            a_log_1d = A_log.detach().reshape(heads).float().contiguous()
            dt_bias_2d = dt_bias.detach().reshape(heads, hdim).float().contiguous()
            idx_i32 = cache_indices[:num_seqs].to(torch.int32).contiguous()

            if entry is None:
                caps = b12x_kda.Caps(
                    device=dev,
                    max_tokens=_B12X_MAX_TOKENS,
                    max_seqs=_B12X_MAX_SEQS,
                    max_state_slots=max_slots,
                    heads=heads,
                    head_dim=hdim,
                )
                inv = b12x_kda.invocation_from_tensors(
                    A_log=a_log_1d,
                    dt_bias=dt_bias_2d,
                    initial_state_indices=idx_i32,
                )
                plan_obj = b12x_kda.plan(caps, invocation=inv)
                req = plan_obj.request(
                    name="kda_prefill",
                    prepare_call=lambda _state: b12x_prep.PreparedCall(
                        run=lambda: None
                    ),
                )
                b12x_prep.prepare_default(req)
                specs = plan_obj.scratch_specs()
                need_bytes = (
                    int(specs[0].nbytes) if specs else _B12X_DEFAULT_SCRATCH_BYTES
                )
                entry = (plan_obj, need_bytes)
                self._plans[plan_key] = entry

            plan_obj, need_scratch = entry
            buffers = get_resources().buffers
            scr_key = f"kda_b12x_prefill_scratch:{dev}:{stream_id}"
            scratch = buffers.get(scr_key)
            if scratch is None or scratch.numel() < need_scratch:
                with torch.inference_mode(False):
                    scratch = torch.empty(need_scratch, dtype=torch.uint8, device=dev)
                buffers[scr_key] = scratch

            meta_key = f"kda_b12x_prefill_meta:{dev}:{stream_id}"
            meta_buf = buffers.get(meta_key)
            if meta_buf is None:
                with torch.inference_mode(False):
                    meta_buf = (
                        torch.zeros((_B12X_MAX_SEQS,), dtype=torch.int32, device=dev),
                        torch.empty((2,), dtype=torch.int32, device=dev),
                    )
                buffers[meta_key] = meta_buf
            ck_off_full, counts_2 = meta_buf
            counts_2.copy_(
                torch.tensor([num_seqs, num_tokens], dtype=torch.int32),
                non_blocking=q.is_cuda,
            )

            q3 = q.squeeze(0).contiguous()
            k3 = k.squeeze(0).contiguous()
            v3 = v.squeeze(0).contiguous()
            g3 = (
                g[:, :num_tokens]
                .reshape(num_tokens, heads, hdim)
                .to(torch.bfloat16)
                .contiguous()
            )
            b2 = (
                beta[:, :num_tokens]
                .reshape(num_tokens, heads)
                .to(torch.bfloat16)
                .contiguous()
            )
            cu_i32 = query_start_loc[: num_seqs + 1].to(torch.int32).contiguous()
            out3 = torch.empty_like(q3)

            bound = b12x_kda.bind(
                plan_obj,
                scratch=scratch,
                q=q3,
                k=k3,
                v=v3,
                raw_g=g3,
                raw_beta=b2,
                A_log=a_log_1d,
                dt_bias=dt_bias_2d,
                recurrent_state=ssm_states,
                cu_seqlens=cu_i32,
                initial_state_indices=idx_i32,
                final_state_indices=idx_i32,
                checkpoint_state_indices=idx_i32,
                checkpoint_offsets=ck_off_full[:num_seqs],
                num_seqs=counts_2[0:1],
                num_tokens=counts_2[1:2],
                output=out3,
            )
        except Exception as exc:
            bound = None
            if not self._warned_fallback:
                self._warned_fallback = True
                logger.warning(
                    "FlashInfer b12x KDA prefill plan/bind fell back to Triton: %s: %s",
                    type(exc).__name__,
                    exc,
                )

        if bound is None:
            return self._triton_extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                return_intermediate_states=return_intermediate_states,
                kwargs={
                    **kwargs,
                    "track_ssm_h_src": track_ssm_h_src,
                    "state_checkpoint_indices": state_checkpoint_indices,
                    "num_state_checkpoints": num_state_checkpoints,
                },
            )

        # Execute outside the plan/bind try-except so ssm_states is never mutated twice.
        assert b12x_kda is not None and out3 is not None
        b12x_kda.run(
            bound,
            lower_bound=float(lower_bound),
            max_live_tokens=num_tokens,
            max_live_seqs=num_seqs,
        )
        out4 = out3.unsqueeze(0)
        if return_intermediate_states:
            h_empty = q.new_empty(
                (1, 0) + tuple(ssm_states.shape[1:]), dtype=torch.float32
            )
            return out4, h_empty
        return out4
