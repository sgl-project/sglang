"""FlashInfer KDA decode/verify wrapper.

Wraps ``flashinfer.recurrent_kda`` (SM100+). KDA prefill uses a separate
SM100/SM103/SM107 adapter in ``kda_flashinfer_prefill``.

Contract with the Triton KDA reference:
  - raw per-K gate ``a`` is activated in-kernel as
    ``-exp(A_log) * softplus(a + dt_bias)``;
  - beta ``b`` is a logit, so this wrapper passes ``sigmoid(b)``;
  - q/k are L2-normalized in-kernel;
  - state layout is ``[N, HV, V, K]`` for committed and speculative state.
"""

import logging
import math
import os
from typing import Optional, Union

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import is_cuda

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy import for the FlashInfer KDA kernel
# ---------------------------------------------------------------------------
_flashinfer_kda_available: Optional[bool] = None
_flashinfer_recurrent_kda = None


def _get_flashinfer_kda_kernel():
    """Lazy import for FlashInfer ``recurrent_kda`` (decode + MTP).

    Returns (available, recurrent_kda_fn).
    """
    global _flashinfer_kda_available, _flashinfer_recurrent_kda
    if _flashinfer_kda_available is None:
        try:
            os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

            from flashinfer import recurrent_kda

            _flashinfer_recurrent_kda = recurrent_kda
            # SM100/SM103 get frozen fast paths; the generic CuTe DSL path
            # also runs on SM120.
            _flashinfer_kda_available = (
                is_cuda() and torch.cuda.get_device_capability()[0] >= 10
            )
            if _flashinfer_kda_available:
                logger.info("FlashInfer KDA kernel (recurrent_kda) loaded successfully")
        except (ImportError, RuntimeError) as e:
            logger.warning(f"FlashInfer KDA kernel not available: {e}")
            _flashinfer_kda_available = False
            _flashinfer_recurrent_kda = None
    return _flashinfer_kda_available, _flashinfer_recurrent_kda


def scratch_pitch(scratch: torch.Tensor) -> int:
    """The distance between two scratch rows' step 0, in steps.

    Verify scratch is ``[rows, steps, HV, V, K]`` with whole steps packed in
    each row; its rows sit one row (a contiguous buffer) or one request entry
    (unified storage) apart, a whole number of steps either way.
    """
    step = scratch.stride(1)
    if (
        scratch.stride(0) % step
        or step != math.prod(scratch.shape[2:])
        or not scratch[0, 0].is_contiguous()
    ):
        raise RuntimeError(
            f"KDA verify scratch strides {tuple(scratch.stride())} do not hold "
            "whole contiguous steps a whole number of steps apart"
        )
    return scratch.stride(0) // step


def scratch_state_pool(scratch: torch.Tensor, pitch: int) -> torch.Tensor:
    """The scratch as recurrent_kda's flat ``[N, HV, V, K]`` state pool: one
    slot per step, row ``r``'s step ``t`` at slot ``r * pitch + t``. It spans
    the last row's steps, not a whole pitch past it."""
    rows, steps = scratch.shape[:2]
    return scratch.as_strided(
        ((rows - 1) * pitch + steps, *scratch.shape[2:]),
        (scratch.stride(1), *scratch.stride()[2:]),
    )


def flat_verify_indices(
    scratch_rows: torch.Tensor, scratch_pitch: int, draft_token_num: int
) -> torch.Tensor:
    """The ``[N, T]`` slots of each row's draft steps in the flat pool
    :func:`scratch_state_pool` builds."""
    step = torch.arange(draft_token_num, device=scratch_rows.device, dtype=torch.int32)
    return (
        scratch_rows.to(torch.int32)[:, None] * scratch_pitch + step[None, :]
    ).contiguous()


def build_fused_accept_indices(
    *,
    scratch_rows: torch.Tensor,
    slots: torch.Tensor,
    scratch_pitch: int,
    draft_token_num: int,
    accept_count: torch.Tensor,
    padding_row: Union[int, torch.Tensor] = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scratch-row-indexed verify indices + accept lengths for fused-accept mode.

    Row n of the returned ``[N, T]`` index tensor addresses the scratch row
    ``scratch_rows[n]`` (a request unit or request-table row, stable for the
    request's lifetime); mamba slot ids are sized separately and can exceed
    the scratch rows.

    A padded entry (scratch row ``<= padding_row`` -- row 0 on a static pool,
    or the request sub-pool's padding unit under unified memory -- or
    ``slot < 0`` under cuda graph) yields ONLY negative indices
    (``-scratch_pitch + step`` with ``step < draft_token_num <= scratch_pitch``),
    which recurrent_kda treats as inactive -- the padding contract must survive
    any refactor of this arithmetic. Inactive rows gather ``accept_count`` from
    ``padding_row`` rather than unit 0 so unified pools never read other
    sub-pools' sink rows. ``accept_count`` is zero-based (the accepted drafts
    of the last verify); the kernel seeds from step ``nat - 1``, so
    ``nat = accept_count + 1`` is clamped to ``[1, draft_token_num]``. All ops
    are device-side and capture-safe.
    """
    pad = (
        padding_row.to(device=scratch_rows.device, dtype=torch.int64).reshape(())
        if isinstance(padding_row, torch.Tensor)
        else padding_row
    )
    valid = (scratch_rows > pad) & (slots >= 0)
    rows = torch.where(valid, scratch_rows.to(torch.int32), -1)
    ssm_state_indices = flat_verify_indices(rows, scratch_pitch, draft_token_num)
    accept_rows = torch.where(valid, scratch_rows.to(torch.int64), pad)
    num_accepted_tokens = (
        accept_count.index_select(0, accept_rows)
        .clamp(0, draft_token_num - 1)
        .add_(1)
        .to(torch.int32)
    )
    return ssm_state_indices, num_accepted_tokens


class FlashInferKDAKernel(LinearAttnKernelBase):
    """FlashInfer KDA kernel: decode + MTP (target_verify), topk=1."""

    supports_request_scratch = True

    def __init__(self):
        available, self._recurrent_kda = _get_flashinfer_kda_kernel()
        if not available or self._recurrent_kda is None:
            raise RuntimeError(
                "FlashInfer KDA kernel (recurrent_kda) is not available. "
                "Requires SM100+ and a FlashInfer build with KDA support."
            )
        # Cache the per-layer constant gate-param prep (A_log/dt_bias reshape+cast),
        # keyed by tensor identity. Layer params are persistent weights so id() is
        # stable; this removes the per-call reshape/float/contiguous work.
        self._gate_cache: dict = {}
        # State pools whose stride layout has been validated against the
        # recurrent_kda contract (per-layer views are pool-stable, so id() is
        # a stable key — same lifetime argument as _gate_cache).
        self._state_contract_ok: set = set()
        logger.info("Using FlashInfer KDA kernel")

    def _check_state_stride_contract(self, ssm_states: torch.Tensor) -> None:
        """One-time (per pool view) check that ``ssm_states`` matches the
        layout ``recurrent_kda`` was compiled for.

        The kernel's state argument is a CuTe fake tensor of shape
        ``[N, HV, V, K]`` with stride ``(sym_int64(divisibility=16), V*K, K, 1)``
        and ``assumed_align=32`` (flashinfer ``kda_kernels/recurrent_kda.py``):
        the slot stride is free — which is what lets the envelope-strided pools
        (unified memory / page-major layout, slot stride = per-slot envelope
        pitch) be passed in and updated IN PLACE on the cu_seqlens path — but
        the inner strides are compiled-in constants and the divisibility /
        alignment are hard assumptions. A pool violating them would mis-address
        state in-kernel without any error; fail loudly here instead.
        """
        key = id(ssm_states)
        if key in self._state_contract_ok:
            return
        if ssm_states.dim() != 4:
            raise ValueError(
                f"recurrent_kda needs a [N, HV, V, K] state pool; got "
                f"shape {tuple(ssm_states.shape)}"
            )
        _, hv, v, k = ssm_states.shape
        if ssm_states.stride()[1:] != (v * k, k, 1):
            raise ValueError(
                "recurrent_kda state inner strides must be compact "
                f"(V*K, K, 1)=({v * k}, {k}, 1); got {ssm_states.stride()[1:]} "
                "(only the slot stride may be non-compact)"
            )
        base_bytes = ssm_states.storage_offset() * ssm_states.element_size()
        if ssm_states.stride(0) % 16 != 0 or base_bytes % 32 != 0:
            raise ValueError(
                "recurrent_kda state pool breaks the compiled stride contract: "
                f"slot stride {ssm_states.stride(0)} elements must be a multiple "
                f"of 16 and the base byte offset {base_bytes} a multiple of 32 "
                "(sym_int64(divisibility=16) / assumed_align=32)"
            )
        self._state_contract_ok.add(key)

    # ---- gate / beta normalization (shared by decode + verify) ----

    def _prep_gate_params(self, A_log: torch.Tensor, dt_bias: torch.Tensor):
        # A_log: [1, 1, H, 1] -> [H] fp32; dt_bias: [H*K] (1D) -> fp32. Cached per
        # layer (constant weights) so this is a dict lookup on the hot path.
        key = (id(A_log), id(dt_bias))
        cached = self._gate_cache.get(key)
        if cached is not None:
            return cached
        A_log_fi = A_log.reshape(-1).float().contiguous()
        dt_bias_fi = (
            dt_bias.reshape(-1).float().contiguous() if dt_bias is not None else None
        )
        self._gate_cache[key] = (A_log_fi, dt_bias_fi)
        return A_log_fi, dt_bias_fi

    @staticmethod
    def _beta_logit_to_prob(b: torch.Tensor) -> torch.Tensor:
        # Triton KDA does beta = sigmoid(b); recurrent_kda wants beta pre-sigmoided.
        # torch.sigmoid computes in fp32 internally, so a single sigmoid on the bf16
        # logit is enough (avoids an explicit fp32 upcast + downcast = 2 extra kernels).
        return torch.sigmoid(b).to(torch.bfloat16)

    # ---- decode ----

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        lower_bound: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        batch_size = cache_indices.shape[0]
        num_heads = q.shape[2]
        head_k_dim = q.shape[3]
        num_v_heads = v.shape[2]
        head_v_dim = v.shape[3]

        # The committed pool goes into the kernel as-is (in-place update); under
        # unified memory / page-major it is an envelope-strided view, which the
        # cu_seqlens path supports — verify the compiled contract once per pool.
        self._check_state_stride_contract(ssm_states)

        # Pack each request as a length-1 sequence ([1, B, ...] + cu_seqlens) so
        # recurrent_kda indexes the committed pool IN-KERNEL via ssm_state_indices.
        # The plain [B, 1, ...] path (no cu_seqlens) instead python-gathers
        # initial_state[indices] and scatters it back with index_put around the
        # kernel (~141us at B=64 in ncu); the cu_seqlens path skips both. q/k/v
        # already arrive as [1, B, H, D] from forward_decode, so the reshape is a
        # no-op view. recurrent_kda's cp.async + shared-mem staging are hardwired to
        # bf16 (2-byte elements) for q/k/v/g/beta and the state, so every input is
        # cast to bf16 -- a no-op for the common bf16 KDA model, a correct downcast
        # otherwise (float16 bits would be reinterpreted as bf16 without the cast).
        query_fi = q.reshape(1, batch_size, num_heads, head_k_dim).to(torch.bfloat16)
        key_fi = k.reshape(1, batch_size, num_heads, head_k_dim).to(torch.bfloat16)
        value_fi = v.reshape(1, batch_size, num_v_heads, head_v_dim).to(torch.bfloat16)
        g_fi = a.reshape(1, batch_size, num_v_heads, head_k_dim).to(torch.bfloat16)
        beta_fi = self._beta_logit_to_prob(b).reshape(1, batch_size, num_v_heads)

        A_log_fi, dt_bias_fi = self._prep_gate_params(A_log, dt_bias)

        # Gate contract matches the Triton decode path (safe gate when
        # lower_bound set); in-place state update, no rollback for decode.
        output_fi, _ = self._recurrent_kda(
            q=query_fi,
            k=key_fi,
            v=value_fi,
            g=g_fi,
            beta=beta_fi,
            A_log=A_log_fi,
            dt_bias=dt_bias_fi,
            scale=None,
            initial_state=ssm_states,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            lower_bound=lower_bound,
            cu_seqlens=query_start_loc.to(torch.int32),
            ssm_state_indices=cache_indices.to(torch.int32),
        )

        return output_fi.view(1, batch_size, num_v_heads, head_v_dim)

    # ---- target_verify (MTP, topk=1) ----

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: torch.Tensor,
        lower_bound: Optional[float] = None,
        fused_accept_state_indices: Optional[torch.Tensor] = None,
        fused_accept_num_accepted: Optional[torch.Tensor] = None,
        verify_state_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if retrieve_parent_token is not None:
            raise RuntimeError(
                "FlashInfer KDA verify kernel only supports topk=1 "
                "(retrieve_parent_token must be None)."
            )

        seq_len = q.shape[1]
        batch_size = query_start_loc.shape[0] - 1
        draft_token_num = cache_steps  # T = 1 + num_spec_tokens
        num_spec_tokens = draft_token_num - 1
        num_heads = q.shape[2]
        head_k_dim = q.shape[3]
        num_v_heads = v.shape[2]
        head_v_dim = v.shape[3]

        # Packed [1, N*T, ...] inputs, cu_seqlens = query_start_loc (draft stride).
        # recurrent_kda is bf16-only (see decode), so cast every input to bf16.
        # q/k/v are strided views of the packed qkv projection; the kernel
        # reads them as contiguous
        q_fi = (
            q.reshape(1, seq_len, num_heads, head_k_dim).to(torch.bfloat16).contiguous()
        )
        k_fi = (
            k.reshape(1, seq_len, num_heads, head_k_dim).to(torch.bfloat16).contiguous()
        )
        v_fi = (
            v.reshape(1, seq_len, num_v_heads, head_v_dim)
            .to(torch.bfloat16)
            .contiguous()
        )
        g_fi = a.reshape(1, seq_len, num_v_heads, head_k_dim).to(torch.bfloat16)
        beta_fi = self._beta_logit_to_prob(b).reshape(1, seq_len, num_v_heads)

        A_log_fi, dt_bias_fi = self._prep_gate_params(A_log, dt_bias)

        # recurrent_kda indexes a flat state pool. Map each request/step to the
        # matching slot in SGLang's [scratch_row, allocated_step, HV, V, K]
        # scratch, whose rows may sit a request entry apart.
        scratch = intermediate_states_buffer  # [N_scratch, T, HV, V, K]
        scratch_steps = scratch.shape[1]
        if draft_token_num > scratch_steps:
            raise RuntimeError(
                f"KDA verify needs {draft_token_num} scratch steps, "
                f"but intermediate_ssm only has {scratch_steps}."
            )
        pitch = scratch_pitch(scratch)

        if fused_accept_state_indices is not None:
            # Fused-accept mode: rows are the requests' scratch rows (request
            # units or request-table rows, stable for the request lifetime,
            # unlike batch positions), so last round's checkpoints are
            # addressable this round. The kernel seeds each row from
            # step[nat - 1] (nat = last round's accepted-draft count + 1;
            # fresh requests were staged with a count of 0 at extend) and
            # overwrites all T steps in place — no committed-pool seed copy
            # here and no SSM commit scatter after verify. Padded rows get only
            # negative indices, which recurrent_kda treats as inactive. Both
            # tensors are built once per forward by the backend (see
            # KDAAttnBackend), so the KDA layers of a step share one build.
            ssm_state_indices = fused_accept_state_indices
            num_accepted_tokens = fused_accept_num_accepted
        else:
            num_accepted_tokens = None
            rows = intermediate_state_indices[:batch_size].to(torch.int64)
            # The backend builds these once per forward; built here otherwise.
            ssm_state_indices = (
                verify_state_indices
                if verify_state_indices is not None
                else flat_verify_indices(rows, pitch, draft_token_num)
            )  # [N, T]

            # Seed step 0 of each request's scratch row from committed state,
            # then recurrent_kda overwrites it with token-0 post-state. Padded
            # graph rows clamp to slot 0; their output is ignored.
            base_state = ssm_states.index_select(
                0, cache_indices[:batch_size].clamp(min=0).to(torch.int64)
            )
            scratch[:, 0].index_copy_(0, rows, base_state)

        state_pool = scratch_state_pool(scratch, pitch)

        output_fi, _ = self._recurrent_kda(
            q=q_fi,
            k=k_fi,
            v=v_fi,
            g=g_fi,
            beta=beta_fi,
            A_log=A_log_fi,
            dt_bias=dt_bias_fi,
            scale=None,
            initial_state=state_pool,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            lower_bound=lower_bound,
            cu_seqlens=query_start_loc.to(torch.int32),
            ssm_state_indices=ssm_state_indices,
            num_spec_tokens=num_spec_tokens,
            num_accepted_tokens=num_accepted_tokens,
        )

        return output_fi.view(1, seq_len, num_v_heads, head_v_dim)

    # ---- extend (prefill): not provided by FlashInfer ----

    def extend(self, *args, **kwargs):
        raise NotImplementedError(
            "FlashInferKDAKernel is decode/verify-only; use "
            "FlashInferKDAPrefillKernel for prefill."
        )
