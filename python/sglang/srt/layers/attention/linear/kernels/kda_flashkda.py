from typing import Optional

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)

# FlashKDA chunk size. Sequences shorter than this fall back to Triton.
_FLASHKDA_CHUNK_SIZE = 64

# FlashKDA's max sequence length, Batches whose longest sequence exceeds this
# fall back to Triton for the whole batch.
_FLASHKDA_MAX_SEQ_LEN = 2048

# Softplus has operator evidence through 8192; the wrapper tests exercise the
# same boundary, including non-aligned cross-call handoff, before enabling it.
_FLASHKDA_SOFTPLUS_MAX_SEQ_LEN = 8192
_FLASHKDA_SOFTPLUS_COMMIT = "8ce7af171c8f9b7703146d98949012e7a56e14d4"


def _load_flash_kda():
    """Import the optional ``flash_kda`` CUTLASS module."""
    try:
        import flash_kda
    except ImportError as e:
        raise ImportError(
            "The 'flashkda' KDA prefill backend requires the flash_kda module. "
            "For bounded-gate KDA, install MoonshotAI/FlashKDA. For Kimi Linear "
            "softplus, install the compatible vllm-project/FlashKDA revision:\n"
            "    pip install git+https://github.com/vllm-project/FlashKDA.git@"
            f"{_FLASHKDA_SOFTPLUS_COMMIT}"
        ) from e
    return flash_kda


def _supports_softplus_schema() -> bool:
    try:
        schema = str(torch.ops.flash_kda.fwd.default._schema)
    except (AttributeError, RuntimeError):
        return False
    return "float? lower_bound" in schema


def _triton_fallback(
    q,
    k,
    v,
    g,
    beta,
    ssm_states,
    cache_indices,
    query_start_loc,
    A_log=None,
    dt_bias=None,
    lower_bound=None,
    beta_is_raw=False,
    return_intermediate_states=False,
    track_state=None,
    track_chunk_idx=None,
    chunk_indices=None,
    chunk_offsets=None,
):
    """Fall back to the Triton chunk_kda kernel (handles all preprocessing).

    `g` is the RAW gate; chunk_kda applies the gate activation internally when
    A_log is provided, so A_log/dt_bias/lower_bound must be threaded through too
    -- otherwise the fallback silently skips activation. chunk_kda updates the
    ssm state in-place via cache_indices and returns only the output tensor
    (or (output, h) when return_intermediate_states is set).
    """
    from sglang.kernels.ops.attention.fla.kda import chunk_kda

    return chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=ssm_states,
        initial_state_indices=cache_indices,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=query_start_loc,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        beta_is_raw=beta_is_raw,
        output_intermediate_states=return_intermediate_states,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )


class FlashKDAKernel(LinearAttnKernelBase):
    """FlashKDA fully-fused CUTLASS KDA prefill backend.

    Bounded-gate KDA supports the legacy MoonshotAI package and the stable
    vllm-project ABI. Kimi Linear softplus uses the latter when available and
    falls back to Triton for a legacy ABI. The fused softplus path is limited to
    single-sequence SM90 H=16, K=V=128, BF16 inputs with an FP32 state pool.
    Speculative, tracked, graph-capture, and ineligible shapes use Triton.
    """

    # Tracked batches always take the Triton fallback, which forwards the
    # fp32 snapshot arguments (see _triton_fallback).
    supports_track_state_snapshot: bool = True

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
        **kwargs,
    ) -> torch.Tensor:
        raise NotImplementedError("FlashKDAKernel only supports prefill (extend)")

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
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
        extend_seq_lens_cpu: Optional[list] = None,
        is_spec_decode: bool = False,
        beta_is_raw: bool = False,
        return_intermediate_states: bool = False,
        query_start_loc_i64: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        # The fused kernel cannot expose per-chunk states (h), which the mamba
        # radix extra_buffer track path needs; route tracked batches through
        # the Triton chunk_kda fallback instead of silently skipping the
        # snapshot (that would corrupt prefix-cache restores).
        if return_intermediate_states or self._should_fall_back(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            beta_is_raw=beta_is_raw,
            is_spec_decode=is_spec_decode,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
        ):
            return _triton_fallback(
                q,
                k,
                v,
                g,
                beta,
                ssm_states,
                cache_indices,
                query_start_loc,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                beta_is_raw=beta_is_raw,
                return_intermediate_states=return_intermediate_states,
                track_state=kwargs.get("track_state"),
                track_chunk_idx=kwargs.get("track_chunk_idx"),
                chunk_indices=kwargs.get("chunk_indices"),
                chunk_offsets=kwargs.get("chunk_offsets"),
            )

        # return_intermediate_states is False here, so the contract is just
        # the output tensor; kda_nvidia and kda_ptx return the same.
        return self._flashkda_extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            query_start_loc_i64=query_start_loc_i64,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            beta_is_raw=beta_is_raw,
        )

    @staticmethod
    def _softplus_eligible(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log: Optional[torch.Tensor],
        dt_bias: Optional[torch.Tensor],
        beta_is_raw: bool,
    ) -> bool:
        if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (9, 0):
            return False
        if (
            not beta_is_raw
            or query_start_loc.numel() != 2
            or cache_indices.numel() != 1
        ):
            return False
        if q.ndim != 4 or q.shape[0] != 1 or q.shape[2:] != (16, 128):
            return False
        if q.shape[1] % _FLASHKDA_CHUNK_SIZE != 0:
            return False
        if any(t.shape != q.shape for t in (k, v, g)):
            return False
        if beta.shape != q.shape[:-1] or ssm_states.shape[1:] != (16, 128, 128):
            return False
        if A_log is None or A_log.numel() != 16:
            return False
        if dt_bias is None or dt_bias.numel() != 16 * 128:
            return False
        if any(t.dtype != torch.bfloat16 for t in (q, k, v, g, beta)):
            return False
        return ssm_states.dtype == torch.float32

    @classmethod
    def _should_fall_back(
        cls,
        *,
        lower_bound: Optional[float],
        is_spec_decode: bool,
        query_start_loc: torch.Tensor,
        extend_seq_lens_cpu: Optional[list],
        beta_is_raw: bool = False,
        **kwargs,
    ) -> bool:
        """Apply semantic eligibility separately from sequence-length policy."""
        if is_spec_decode:
            return True
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return True
        if extend_seq_lens_cpu is None:
            return True
        softplus = lower_bound is None
        if softplus and not cls._softplus_eligible(
            query_start_loc=query_start_loc,
            beta_is_raw=beta_is_raw,
            **kwargs,
        ):
            return True
        if torch.is_tensor(extend_seq_lens_cpu):
            if extend_seq_lens_cpu.is_cuda:
                return True
            lo = int(extend_seq_lens_cpu.min())
            hi = int(extend_seq_lens_cpu.max())
        else:
            lo = min(extend_seq_lens_cpu)
            hi = max(extend_seq_lens_cpu)
        if lo < _FLASHKDA_CHUNK_SIZE:
            return True
        max_seq_len = (
            _FLASHKDA_SOFTPLUS_MAX_SEQ_LEN if softplus else _FLASHKDA_MAX_SEQ_LEN
        )
        return hi > max_seq_len

    def _supports_stable_abi(self) -> bool:
        _load_flash_kda()
        return _supports_softplus_schema()

    def _flashkda_extend(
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
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
        beta_is_raw: bool = False,
        query_start_loc_i64: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        softplus = lower_bound is None
        try:
            stable_abi = self._supports_stable_abi()
        except ImportError:
            if not softplus:
                raise
            stable_abi = False
        if softplus and not stable_abi:
            return _triton_fallback(
                q,
                k,
                v,
                g,
                beta,
                ssm_states,
                cache_indices,
                query_start_loc,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                beta_is_raw=beta_is_raw,
            )

        # Input shapes (varlen, B == 1, matching chunk_kda's contract):
        #   q, k = [1, packed_seq, H, K]   v = [1, packed_seq, HV, V]
        #   g    = [1, packed_seq, HV, K]  beta = [1, packed_seq, H]
        # flash_kda wants these 4D tensors directly and RAW (it fuses l2norm /
        # beta sigmoid / gate activation in-kernel).
        num_heads = q.shape[2]
        head_dim = q.shape[3]
        scale = head_dim**-0.5

        # FlashKDA applies sigmoid internally; invert only the already-activated
        # Kimi beta path.
        if not beta_is_raw:
            beta = torch.logit(beta.float().clamp_(1e-7, 1.0 - 1e-7))
        beta = beta.to(torch.bfloat16)

        # flash_kda wants A_log [H] fp32 and dt_bias [H, K] fp32. The model
        # stores A_log as [1, 1, H, 1] and dt_bias as 1D [H*K], so reshape both.
        A_log = A_log.reshape(-1).float()
        if dt_bias is not None:
            dt_bias = dt_bias.reshape(num_heads, -1).float()

        # The stable ABI uses int32 offsets; legacy MoonshotAI uses int64 and
        # can reuse the offsets precomputed by the caller.
        if stable_abi:
            cu_seqlens = query_start_loc.to(torch.int32)
        else:
            cu_seqlens = (
                query_start_loc.to(torch.int64)
                if query_start_loc_i64 is None
                else query_start_loc_i64
            )

        # flash_kda varlen state is [N, H, V, K] -- the SAME layout as sglang's
        # KDA pool, so no transpose is needed. Advanced indexing copies, so the
        # final state is written back in-place below (matching chunk_kda).
        initial_state = ssm_states[cache_indices]

        # Keep write buffers contiguous even when inputs are dense strided views.
        out_buf = torch.empty_like(v, memory_format=torch.contiguous_format)
        final_state = torch.empty_like(
            initial_state, memory_format=torch.contiguous_format
        )

        self._launch_fused(
            q,
            k,
            v,
            g,
            beta,
            out_buf,
            A_log,
            dt_bias,
            scale,
            lower_bound,
            initial_state,
            final_state,
            cu_seqlens,
        )

        ssm_states[cache_indices] = final_state

        # out_buf is already [1, packed_seq, HV, V].
        return out_buf

    def _launch_fused(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        out_buf: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: Optional[torch.Tensor],
        scale: float,
        lower_bound: Optional[float],
        initial_state: torch.Tensor,
        final_state: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> None:
        """Run the fused extend kernel into ``out_buf``/``final_state``."""
        # External FlashKDA requires contiguous inputs. Other kernels may
        # consume strided views directly.
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        g = g.contiguous()
        beta = beta.contiguous()
        A_log = A_log.contiguous()
        if dt_bias is not None:
            dt_bias = dt_bias.contiguous()
        initial_state = initial_state.contiguous()

        flash_kda = _load_flash_kda()
        flash_kda.fwd(
            q,
            k,
            v,
            g,
            beta,
            scale,
            out_buf,
            A_log,
            dt_bias,
            lower_bound,
            initial_state=initial_state,
            final_state=final_state,
            cu_seqlens=cu_seqlens,
        )
