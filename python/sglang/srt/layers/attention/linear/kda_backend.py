import importlib.util
from functools import cached_property
from typing import Optional, Tuple, Union

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention import kda_fused_decode
from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
from sglang.kernels.ops.attention.fla.kda import _compiled_chunk_index_capacity
from sglang.kernels.ops.attention.linear.kda_verify_gfx950_flydsl import (
    kda_verify_gfx950_supported,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    CAUSAL_CONV1D_FWD_BLOCK_M,
    causal_conv1d_fn,
    causal_conv1d_update,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear.kda_prefill_graph import (
    KDAPrefillGraphMetadata,
    KDAPrefillTrackRows,
    build_track_rows,
    kda_extend_in_graph,
)
from sglang.srt.layers.attention.linear.kernels.kda_flashinfer import (
    FlashInferKDAKernel,
    build_fused_accept_indices,
    flat_verify_indices,
    scratch_pitch,
)
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
    bound_linear_attn_backends,
    build_verify_intermediate_state_indices,
    kda_replayssm_verify_commits_in_place,
    select_verify_intermediate_state_indices,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.utils import is_cpu, is_cuda, is_hip, is_npu
from sglang.srt.utils.device import is_gfx95_supported
from sglang.srt.utils.log_utils import rank0_log

# KDA uses the triton causal_conv1d_fn on GPU (no CUDA override).
# CPU overrides both causal_conv1d_fn and causal_conv1d_update; NPU overrides decode.
if is_npu():
    from sgl_kernel_npu.operators.mamba import causal_conv1d_update
elif is_cpu():
    from sgl_kernel.mamba import causal_conv1d_fn_cpu, causal_conv1d_update_cpu

    causal_conv1d_fn = causal_conv1d_fn_cpu
    causal_conv1d_update = causal_conv1d_update_cpu

from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_platform,
    get_spec,
    mamba_cache_chunk_size,
)


def _validate_flashinfer_kda_prefill(
    *,
    chunk_size: int,
    enable_two_batch_overlap: bool,
    prefill_cuda_graph_backend: CudaGraphBackend,
) -> None:
    if chunk_size <= 0 or chunk_size % 32:
        raise ValueError(
            "FlashInfer KDA checkpoint interval must be positive and divisible by 32"
        )
    if enable_two_batch_overlap:
        raise ValueError("FlashInfer KDA prefill does not support two-batch overlap")
    if prefill_cuda_graph_backend == CudaGraphBackend.FULL:
        raise ValueError(
            "FlashInfer KDA prefill requires eager linear attention; use disabled or breakable prefill CUDA graphs"
        )


def _validate_flashinfer_kda_state_offsets(
    mamba_cache: MambaPool.State, *, decode: bool, verify: bool
) -> None:
    """FlashInfer recurrent_kda addresses the state it reads and writes with
    32-bit element offsets (``slot * stride(0)``), so each per-layer view must
    span fewer than 2**31 elements. Under unified memory the slot stride of the
    state pool is the whole multi-layer entry, so a large pool exceeds that."""
    views = []
    if decode:
        views.append(("state pool", mamba_cache.temporal))
    if (
        verify
        and isinstance(mamba_cache, MambaPool.SpeculativeState)
        and mamba_cache.intermediate_ssm is not None
    ):
        views.append(("speculative state scratch", mamba_cache.intermediate_ssm))
    for name, layers in views:
        # A pipeline stage that holds no KDA layer has an empty layer axis.
        if len(layers) == 0:
            continue
        view = layers[0]
        span = 1 + sum((n - 1) * s for n, s in zip(view.shape, view.stride()))
        if span >= 2**31:
            raise ValueError(
                "The FlashInfer KDA kernel addresses state with 32-bit offsets, "
                f"but the per-layer KDA {name} spans {span} elements "
                f"(shape {tuple(view.shape)}, strides {view.stride()}), "
                "reaching 2**31. Choose another KDA kernel with "
                "--linear-attn-backend (or --linear-attn-decode-backend / "
                "--linear-attn-verify-backend), or use a smaller pool."
            )


def _trim_kda_token_padding(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    logical_num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    physical_num_tokens = mixed_qkv.shape[0]
    compiling = torch.compiler.is_compiling()
    if compiling:
        torch._check_is_size(logical_num_tokens)
        torch._check(logical_num_tokens <= physical_num_tokens)
    elif logical_num_tokens >= physical_num_tokens:
        return mixed_qkv, a, b
    return (
        mixed_qkv[:logical_num_tokens],
        a[:, :logical_num_tokens],
        b[:, :logical_num_tokens],
    )


def _compiled_conv_block_table(
    query_start_loc: torch.Tensor, num_tokens: int
) -> Optional[torch.Tensor]:
    if is_cpu() or not torch.compiler.is_compiling():
        return None
    return prepare_chunk_indices(
        query_start_loc,
        CAUSAL_CONV1D_FWD_BLOCK_M,
        _compiled_chunk_index_capacity(
            num_tokens, query_start_loc, CAUSAL_CONV1D_FWD_BLOCK_M
        ),
    )


def _mask_kda_padding_rows(
    core_attn_out: torch.Tensor, query_start_loc: torch.Tensor
) -> torch.Tensor:
    token_ids = torch.arange(
        core_attn_out.shape[1],
        dtype=query_start_loc.dtype,
        device=core_attn_out.device,
    )
    valid = (token_ids < query_start_loc[-1]).view(
        1, -1, *([1] * (core_attn_out.dim() - 2))
    )
    return torch.where(valid, core_attn_out, 0)


def _restore_kda_token_padding(
    core_attn_out: torch.Tensor,
    logical_num_tokens: int,
    physical_num_tokens: int,
) -> torch.Tensor:
    compiling = torch.compiler.is_compiling()
    if compiling:
        torch._check_is_size(logical_num_tokens)
        torch._check(logical_num_tokens <= physical_num_tokens)
    elif logical_num_tokens >= physical_num_tokens:
        return core_attn_out
    padding_num_tokens = physical_num_tokens - logical_num_tokens
    if compiling:
        torch._check_is_size(padding_num_tokens)
    pad = core_attn_out.new_zeros(
        (1, padding_num_tokens) + tuple(core_attn_out.shape[2:])
    )
    return torch.cat((core_attn_out, pad), dim=1)


class KDAKernelDispatcher:
    """Dispatches KDA kernel calls to the appropriate backend per mode."""

    def __init__(
        self,
        decode_backend: LinearAttnKernelBackend,
        prefill_backend: LinearAttnKernelBackend,
        verify_backend: LinearAttnKernelBackend,
    ):
        self.verify_backend = verify_backend
        self.prefill_backend = prefill_backend
        triton_kernel = TritonKDAKernel()
        self.triton_kernel = triton_kernel
        helion_kernel = None
        if (
            decode_backend.is_helion()
            or prefill_backend.is_helion()
            or verify_backend.is_helion()
        ):
            if not is_cuda():
                raise ValueError("KDA Helion backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_helion import (
                HelionKDAKernel,
            )

            helion_kernel = HelionKDAKernel(
                triton_fallback=triton_kernel,
                enable_decode=decode_backend.is_helion(),
                enable_prefill=prefill_backend.is_helion(),
            )

        if decode_backend.is_triton():
            self.decode_kernel = triton_kernel
        elif decode_backend.is_helion():
            assert helion_kernel is not None
            self.decode_kernel = helion_kernel
        elif decode_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("KDA CuTe DSL backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_cutedsl import (
                CuteDSLKDAKernel,
            )

            self.decode_kernel = CuteDSLKDAKernel()
        elif decode_backend.is_flashinfer():
            # FlashInfer recurrent_kda: SM100 decode + MTP (target_verify).
            if not is_cuda():
                raise ValueError("KDA FlashInfer backend requires CUDA")
            self.decode_kernel = FlashInferKDAKernel()
        else:
            raise ValueError(
                f"Unsupported KDA decode backend: {decode_backend}. "
                "KDA supports 'triton', 'helion', 'cutedsl', or 'flashinfer'."
            )

        # target_verify kernel, selected via --linear-attn-verify-backend (defaults
        # to follow decode: flashinfer -> recurrent_kda, else triton).
        #   triton: fused chain + tree (retrieve_parent_token) verify; the reference
        #     the KDA correctness tests assert against.
        #   flashinfer: recurrent_kda (SM100, chain only); reuses the decode kernel
        #     when decode is also flashinfer.
        #   helion: recurrent chain + tree verify with per-candidate snapshots.
        #   nv_cutedsl: fused Kimi-K3/DSpARK dense verify.
        if verify_backend.is_triton():
            self.verify_kernel = triton_kernel
        elif verify_backend.is_helion():
            assert helion_kernel is not None
            self.verify_kernel = helion_kernel
        elif verify_backend.is_flashinfer():
            if decode_backend.is_flashinfer():
                self.verify_kernel = self.decode_kernel
            else:
                if not is_cuda():
                    raise ValueError("KDA FlashInfer verify backend requires CUDA")
                self.verify_kernel = FlashInferKDAKernel()
        elif verify_backend.is_nv_cutedsl():
            self.verify_kernel = triton_kernel
        elif verify_backend.is_custom():
            # Future custom KDA verify kernel plugs in here.
            raise NotImplementedError(
                "--linear-attn-verify-backend custom: no custom KDA verify kernel "
                "is registered yet."
            )
        else:
            raise ValueError(
                f"Unsupported KDA verify backend: {verify_backend}. "
                "KDA verify supports 'triton', 'helion', 'nv_cutedsl', or 'flashinfer'."
            )

        if prefill_backend.is_triton():
            self.extend_kernel = triton_kernel
        elif prefill_backend.is_helion():
            assert helion_kernel is not None
            self.extend_kernel = helion_kernel
        elif prefill_backend.is_flashkda():
            from sglang.srt.layers.attention.linear.kernels.kda_flashkda import (
                FlashKDAKernel,
            )

            self.extend_kernel = FlashKDAKernel()
        elif prefill_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("KDA FlashInfer prefill backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_flashinfer_prefill import (
                FlashInferKDAPrefillKernel,
            )

            self.extend_kernel = FlashInferKDAPrefillKernel()
        elif prefill_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("KDA CuTe DSL backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_cutedsl import (
                CuteDSLKDAKernel,
            )

            cutedsl_kernel = CuteDSLKDAKernel()
            if cutedsl_kernel.supports_prefill:
                # SM100 chunk prefill pipeline.
                self.extend_kernel = cutedsl_kernel
            else:
                # CuTe DSL prefill kernels need SM10x (tcgen05); elsewhere
                # fall back to the Triton chunk kernel.
                self.extend_kernel = triton_kernel
                rank0_log(
                    "KDA cutedsl prefill needs SM100; falling back to Triton extend."
                )
        elif prefill_backend.is_ptx_kda():
            if not is_cuda():
                raise ValueError("PTX KDA prefill backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_ptx import PtxKDAKernel

            ptx_kda_kernel = PtxKDAKernel()
            if ptx_kda_kernel.supports_prefill:
                self.extend_kernel = ptx_kda_kernel
            else:
                self.extend_kernel = triton_kernel
                rank0_log(
                    "PTX KDA prefill needs SM100 or SM103; falling back to Triton "
                    "extend."
                )
        elif prefill_backend.is_nvidia_kda():
            if not is_cuda():
                raise ValueError("NVIDIA KDA prefill backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.kda_nvidia import (
                NvidiaKDAKernel,
            )

            nvidia_kda_kernel = NvidiaKDAKernel()
            if nvidia_kda_kernel.supports_prefill:
                self.extend_kernel = nvidia_kda_kernel
            else:
                self.extend_kernel = triton_kernel
                rank0_log(
                    "NVIDIA KDA prefill needs SM100; falling back to Triton extend."
                )
        else:
            raise ValueError(
                f"Unsupported KDA prefill backend: {prefill_backend}. "
                "KDA supports 'triton', 'helion', 'flashinfer', 'flashkda', 'cutedsl', "
                "'nvidia_kda', or 'ptx_kda' (cutedsl/nvidia_kda prefill need "
                "SM100, ptx_kda SM100 or SM103)."
            )

        self.supports_packed_decode = getattr(
            self.decode_kernel, "supports_packed_decode", False
        )
        self.supports_packed_decode_safe_gate = getattr(
            self.decode_kernel, "supports_packed_decode_safe_gate", False
        )

        rank0_log(
            f"KDA kernel dispatcher: decode={self.decode_kernel.__class__.__name__}, "
            f"verify={self.verify_kernel.__class__.__name__}, "
            f"extend={self.extend_kernel.__class__.__name__} "
            f"packed_decode={self.supports_packed_decode}"
        )

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        """Attempt packed decode. Returns output tensor or None if the decode
        kernel does not support packed decode."""
        if not self.supports_packed_decode:
            return None
        return self.decode_kernel.packed_decode(
            mixed_qkv,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            **kwargs,
        )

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
        if lower_bound is not None and not isinstance(
            self.decode_kernel, TritonKDAKernel
        ):
            raise NotImplementedError(
                f"lower_bound (safe gate) is only supported by TritonKDAKernel; "
                f"got {self.decode_kernel.__class__.__name__}."
            )
        return self.decode_kernel.decode(
            q,
            k,
            v,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            lower_bound=lower_bound,
            **kwargs,
        )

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
        retrieve_parent_token: Optional[torch.Tensor],
        lower_bound: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        """MTP verification routed to the explicitly selected verify backend."""
        if (
            lower_bound is not None
            and not isinstance(self.verify_kernel, TritonKDAKernel)
            and not getattr(self.verify_kernel, "supports_safe_gate_verify", False)
        ):
            raise NotImplementedError(
                "lower_bound (safe gate) target verify is not supported by "
                f"{self.verify_kernel.__class__.__name__}."
            )
        return self.verify_kernel.target_verify(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
            lower_bound=lower_bound,
            # Forward extras (e.g. the fused ring-write cache_ring/replayssm_*).
            **kwargs,
        )

    def effective_extend_kernel(
        self, lower_bound: Optional[float], num_tokens: int, num_seqs: int = 1
    ):
        """The packed FlashInfer prefill kernel requires more than one token per
        sequence. A batch where every sequence extends exactly one token (e.g.
        retracted requests re-entering with a fully cached prefix) would fall to
        FlashInfer's grouped recurrent kernel, which only accepts a bf16 state
        pool; the KDA pool is fp32, so route those batches to Triton."""
        kernel = self.extend_kernel
        if self.prefill_backend.is_flashinfer() and num_tokens <= max(num_seqs, 1):
            return self.triton_kernel
        if lower_bound is not None and not getattr(kernel, "supports_safe_gate", True):
            kernel = self.triton_kernel
        return kernel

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
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        kernel = self.effective_extend_kernel(
            kwargs.get("lower_bound"), q.shape[1], query_start_loc.numel() - 1
        )
        return kernel.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )


def ragged_verify_dense_scatter_indices(
    *,
    query_start_loc: torch.Tensor,
    seq_len: int,
    draft_token_num: int,
) -> torch.Tensor:
    """Dense [bs, draft_token_num] slot index per packed ragged-verify token.

    Rows never exceed draft_token_num under either layout variant (cap for
    graph replay, planner construction for eager -- see
    RaggedVerifyLayout.padded_to_bucket), so in-row offsets stay in-row;
    tokens past the layout's coverage collapse into one ghost row at index
    bs * draft_token_num.
    """
    batch_size = query_start_loc.shape[0] - 1
    token_pos = torch.arange(seq_len, device=query_start_loc.device, dtype=torch.int32)
    token_slots = torch.searchsorted(query_start_loc[1:], token_pos, right=True)
    return (
        token_slots * draft_token_num
        + (token_pos - query_start_loc[token_slots]).to(torch.int64)
    ).clamp_(max=batch_size * draft_token_num)


class KDAAttnBackend(MambaAttnBackendBase):
    """Attention backend for KDA (Kimi Delta Attention) linear attention."""

    supports_request_scratch: bool = True

    @staticmethod
    def fused_decode_supported_heads():
        from sglang.kernels.ops.attention.kda_fused_decode import SUPPORTED_HEADS

        return SUPPORTED_HEADS

    @staticmethod
    def prepare_fused_decode_weights(layer) -> None:
        """Shared static inputs are prepared by the model; no extra buffer needed."""

    @staticmethod
    def commit_replayssm_after_verify(
        spec_state,
        state_batch_indices,
        accept_lens,
        last_correct_step_indices,
        mamba_track_indices=None,
        mamba_steps_to_track=None,
        src_indices_raw=None,
        null_block_id=-1,
        ring_indices=None,
        ssm_committed_in_verify: bool = False,
        conv_raw_indices: bool = False,
    ) -> None:
        from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
            commit_kda_replayssm_after_verify,
        )

        commit_kda_replayssm_after_verify(
            spec_state=spec_state,
            state_batch_indices=state_batch_indices,
            accept_lens=accept_lens,
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            src_indices_raw=src_indices_raw,
            null_block_id=null_block_id,
            ring_indices=ring_indices,
            ssm_committed_in_verify=ssm_committed_in_verify,
            conv_raw_indices=conv_raw_indices,
        )

    def request_scratch_verify_kernels(self) -> dict:
        return {"verify": self.kernel_dispatcher.verify_kernel}

    # The verify kernel is varlen and the conv path scatters ragged tokens
    # to its dense layout, so ragged verify graphs are supported.
    supports_ragged_verify_graph: bool = True

    # KDA gets graph padding explicitly and never uses ReplaySSM's host-seqlen
    # force-flush path.
    needs_cpu_seq_lens: bool = False

    # Set while a breakable prefill CUDA graph captures or replays a bucket:
    # forward_extend then runs the graph-safe chain on these static tables.
    prefill_graph_metadata: Optional[KDAPrefillGraphMetadata] = None

    # gfx950's one-kernel chain verify (kda_backend_hip), set in __init__.
    _hip_chain_verify_fn = None

    @staticmethod
    def _effective_backends(backends: LinearAttnBackends) -> LinearAttnBackends:
        """The kernel choice the dispatcher binds; every backend-keyed check reads it."""
        return backends

    def _create_kernel_dispatcher(self, backends):
        return KDAKernelDispatcher(backends.decode, backends.prefill, backends.verify)

    def _needs_intermediate_states(self, track_ssm: bool) -> bool:
        """Keep the default tracking schedule; platforms may specialize it."""
        return track_ssm

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        self.prefill_graph_max_seqs = envs.SGLANG_KDA_PREFILL_GRAPH_MAX_SEQS.get()
        # Needed by the extra_buffer track path: _init_track_conv_indices reads
        # conv_states_shape[-1] as the conv window length (kernel_size - 1).
        # The KDA pool stores conv states as [kernel-1, dim] — transposed vs
        # Mamba2/GDN's [dim, kernel-1] — so expose the transposed shape here.
        self.conv_states_shape = (
            self.state_pool.mamba_cache.conv[0].transpose(-1, -2).shape
        )
        backends = self._effective_backends(bound_linear_attn_backends())
        decode_backend = backends.decode
        prefill_backend = backends.prefill
        verify_backend = backends.verify
        # KDA FlashInfer target_verify (recurrent_kda) is chain-only (no tree-ancestor
        # traversal). Reject EAGLE tree verify (topk > 1) early at setup, keyed on the
        # verify backend (not decode). The kernel keeps a per-call
        # retrieve_parent_token backstop that also covers ngram tree.
        speculative_topk = get_spec().speculative_eagle_topk or 1
        if verify_backend.is_flashinfer() and speculative_topk > 1:
            raise ValueError(
                "KDA FlashInfer speculative decoding only supports topk=1 "
                "(EAGLE tree verify / retrieve_parent_token is unsupported)."
            )
        self.kernel_dispatcher = self._create_kernel_dispatcher(backends)
        _validate_flashinfer_kda_state_offsets(
            self.state_pool.mamba_cache,
            decode=decode_backend.is_flashinfer(),
            verify=verify_backend.is_flashinfer(),
        )
        if prefill_backend.is_flashinfer():
            _validate_flashinfer_kda_prefill(
                chunk_size=self.mamba_chunk_size,
                enable_two_batch_overlap=get_exec().overlap.enable_two_batch_overlap,
                prefill_cuda_graph_backend=get_exec().graph.cuda_graph_config.prefill.backend,
            )
        # One-shot; emitted at the first fused-decode interception below.
        self._fused_override_notice = (
            "K3 fused KDA decode engaged: --linear-attn-decode-backend "
            f"{decode_backend} only picks the fallback kernel for shapes "
            "the fused kernel does not cover."
        )
        self._fused_chain_verify_fn = None
        if (
            (
                envs.SGLANG_OPT_FUSED_KDA_VERIFY.get()
                or (is_hip() and is_gfx95_supported())
            )
            and verify_backend.is_triton()
            and self.kernel_dispatcher.verify_kernel.supports_fused_chain_verify
            # The one-kernel chains keep batch-position scratch.
            and not self.state_pool.verify_scratch_by_request_unit
        ):
            from sglang.kernels.ops.attention.linear.fused_kda_conv_recurrent_verify import (
                fused_kda_conv_gating_verify,
            )

            self._fused_chain_verify_fn = fused_kda_conv_gating_verify
            rank0_log("KDA fused chain-verify kernel enabled (topk==1 path).")
        if (
            is_gfx95_supported()
            and verify_backend.is_triton()
            and not self.state_pool.verify_scratch_by_request_unit
        ):
            from sglang.srt.layers.attention.linear.kda_backend_hip import (
                kda_chain_verify_gfx950,
            )

            self._hip_chain_verify_fn = kda_chain_verify_gfx950
        if is_gfx95_supported():
            from sglang.kernels.ops.attention.linear import kda_gfx950_prefill

            # Breakable prefill graphs capture the HIP extend; load it before capture.
            kda_gfx950_prefill.preload()
        # Per-request row index into the speculative `intermediate_ssm` scratch,
        # used by the MTP / target_verify path (mirrors GDNAttnBackend). Sized
        # past the pool for attn_tp-padded warmup/MLP-sync batches (see helper).
        self.verify_intermediate_state_indices = (
            build_verify_intermediate_state_indices(
                self.req_to_token_pool.size,
                model_runner.device,
            )
        )
        # Fused-accept spec path (flashinfer recurrent_kda): the next verify
        # seeds itself in-kernel from the accepted checkpoint slot
        # (num_accepted_tokens), so the per-round SSM commit scatter is skipped.
        # accept_count holds last round's zero-based accepted-draft count, keyed
        # as the scratch is: by request unit where the pool keeps verify scratch
        # in request entries, by request-table row otherwise. Extend stages
        # fresh requests with 0 (read step 0). Its presence is the signal that
        # switches the post-verify commit to conv-only.
        if self._can_fuse_accept_state(verify_backend):
            if self.state_pool.verify_scratch_by_request_unit:
                self.accept_count = self.state_pool.accept_count
                assert self.accept_count is not None
            else:
                self.accept_count = torch.zeros(
                    self.req_to_token_pool.size + 1,
                    dtype=torch.int32,
                    device=model_runner.device,
                )

    @staticmethod
    def _can_fuse_accept_state(verify_backend) -> bool:
        """Whether the verify kernel can seed itself from the accepted checkpoint.

        The seed comes from recurrent_kda's ``num_accepted_tokens``, which makes
        the previous round's accepted state addressable in-kernel so the SSM
        state never has to round-trip through the committed pool (`temporal`).
        Hence the keying on the verify backend -- the one that selects the
        target_verify kernel -- and not on decode, which is set separately.

        `temporal` then goes stale between verifies, which is what the remaining
        conditions rule out: each is a reader of the committed state that the
        skipped scatter would starve. Falling short of the contract falls back to
        the commit scatter rather than raising -- this is a capability, not a
        mode. Every condition reads its namespace bag rather than the record:
        these are fields resolution decides, so the record would answer with
        what the operator typed instead of what was decided.
        """
        if not verify_backend.is_flashinfer():
            return False  # only recurrent_kda takes num_accepted_tokens
        if get_spec().speculative_algorithm is None:
            return False  # no verify round, and no intermediate scratch
        if not get_memory().disable_radix_cache:
            return False  # mamba radix tracking snapshots `temporal`
        if get_exec().mamba.enable_linear_replayssm_spec:
            return False  # the ring already owns the verify-round commitment
        if get_disagg().disaggregation_mode != "null":
            return False  # the PD hand-off transfers `temporal`
        return True

    def _fused_accept_indices(
        self,
        *,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_state_cache: torch.Tensor,
        draft_token_num: int,
    ):
        """Scratch-row-indexed verify rows + accept lengths for this forward.

        Every KDA layer of a forward verifies the same requests over the same
        draft window, so the build is hoisted onto the shared forward metadata:
        layer 0 builds, the rest reuse. Under cuda graph the capture then holds
        a single build reading the static buffers, instead of one per layer.
        """
        metadata = self.forward_metadata
        if metadata.fused_accept_state_indices is None:
            batch_size = query_start_loc.shape[0] - 1
            scratch_rows = self._fused_accept_rows(metadata)
            (
                metadata.fused_accept_state_indices,
                metadata.fused_accept_num_accepted,
            ) = build_fused_accept_indices(
                scratch_rows=scratch_rows[:batch_size],
                slots=cache_indices[:batch_size],
                scratch_pitch=scratch_pitch(intermediate_state_cache),
                draft_token_num=draft_token_num,
                accept_count=self.accept_count,
            )
        return (
            metadata.fused_accept_state_indices,
            metadata.fused_accept_num_accepted,
        )

    @cached_property
    def _prefill_graph_min_engine_seqs(self):
        from sglang.srt.layers.attention.linear.kernels.kda_flashinfer_prefill import (
            flashinfer_kda_min_engine_seqs,
        )

        if (
            getattr(
                self.kernel_dispatcher.extend_kernel, "prefill_graph_wrapper_cls", None
            )
            is None
        ):
            return None
        return flashinfer_kda_min_engine_seqs(
            self.state_pool.mamba_cache.temporal.shape[-3], self.device
        )

    def prefill_graph_replay_matches_eager(self, batch_size, num_tokens, bucket_tokens):
        boundary = self._prefill_graph_min_engine_seqs
        if boundary is None or num_tokens == 0:
            return True
        # One token per sequence uses Triton eagerly; otherwise match FlashInfer's reduction.
        return (batch_size is None or num_tokens > batch_size) and not (
            num_tokens < boundary <= bucket_tokens
        )

    def _verify_state_indices(
        self,
        *,
        scratch_rows: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_state_cache: torch.Tensor,
        draft_token_num: int,
    ) -> torch.Tensor:
        """FlashInfer verify's flat scratch slots without fused accept, built
        once per forward like :meth:`_fused_accept_indices`."""
        metadata = self.forward_metadata
        if metadata.verify_state_indices is None:
            batch_size = query_start_loc.shape[0] - 1
            metadata.verify_state_indices = flat_verify_indices(
                scratch_rows[:batch_size],
                scratch_pitch(intermediate_state_cache),
                draft_token_num,
            )
        return metadata.verify_state_indices

    def _flashinfer_verify_kwargs(
        self,
        *,
        cache_indices: torch.Tensor,
        scratch_rows: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_state_cache: torch.Tensor,
        draft_token_num: int,
    ) -> dict:
        """The per-forward indices FlashInfer verify takes from the backend."""
        if self.accept_count is not None:
            state_indices, num_accepted = self._fused_accept_indices(
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                intermediate_state_cache=intermediate_state_cache,
                draft_token_num=draft_token_num,
            )
            return {
                "fused_accept_state_indices": state_indices,
                "fused_accept_num_accepted": num_accepted,
            }
        if isinstance(self.kernel_dispatcher.verify_kernel, FlashInferKDAKernel):
            return {
                "verify_state_indices": self._verify_state_indices(
                    scratch_rows=scratch_rows,
                    query_start_loc=query_start_loc,
                    intermediate_state_cache=intermediate_state_cache,
                    draft_token_num=draft_token_num,
                )
            }
        return {}

    def _fused_accept_rows(self, metadata) -> torch.Tensor:
        """The scratch rows fused accept keys on: request units (padding at
        the sink unit 0) where the pool keeps verify scratch per request unit,
        request-table rows (padding at row 0) otherwise."""
        if self.state_pool.verify_scratch_by_request_unit:
            assert metadata.verify_scratch_rows is not None, (
                "fused-accept needs verify scratch rows"
            )
            return metadata.verify_scratch_rows
        assert metadata.request_rows is not None, "fused-accept needs request rows"
        return metadata.request_rows

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        # warmup and capture share one metadata object; drop the previous run's
        # build so the capture records its own rather than tensors freed after
        # warmup
        super().init_forward_metadata_in_graph(forward_batch)
        metadata = self.forward_metadata
        if metadata is not None:
            metadata.fused_accept_state_indices = None
            metadata.fused_accept_num_accepted = None
            metadata.verify_state_indices = None

    def _stage_fused_accept(
        self,
        *,
        scratch_rows: torch.Tensor,
        cache_indices: torch.Tensor,
        ssm_states: torch.Tensor,
        intermediate_ssm: torch.Tensor,
    ):
        """Copy each request's freshly written state into step 0 of its
        scratch row and reset its accepted-draft count to 0, so the first
        verify reads step 0. Padded entries land on row 0, which no request
        holds."""
        rows = torch.where(cache_indices >= 0, scratch_rows.to(torch.int64), 0)
        slots = cache_indices.to(torch.int64)
        intermediate_ssm[rows, 0] = ssm_states[slots].to(intermediate_ssm.dtype)
        self.accept_count[rows] = 0

    def supports_prefill_graph_extend(self) -> bool:
        return (
            not envs.SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND.get()
            and (
                isinstance(self.kernel_dispatcher.extend_kernel, TritonKDAKernel)
                or getattr(
                    self.kernel_dispatcher.extend_kernel,
                    "prefill_graph_wrapper_cls",
                    None,
                )
                is not None
            )
            # Fused-accept staging (flashinfer verify) writes per extend.
            and self.accept_count is None
        )

    def prefill_graph_extend_active(self) -> bool:
        return self.prefill_graph_metadata is not None

    def init_prefill_graph_metadata(
        self, forward_batch: ForwardBatch
    ) -> KDAPrefillGraphMetadata:
        cache_indices = self._prefill_graph_cache_indices(forward_batch)
        meta = KDAPrefillGraphMetadata.allocate(
            # KDA sees global sequence order, even when CP positions are local.
            num_tokens=forward_batch.extend_num_tokens,
            max_seqs_cap=self.prefill_graph_max_seqs,
            # Any replay of this bucket may carry prefix-cache snapshots (the
            # extra buffer is only on with the radix cache).
            track=get_exec().mamba.enable_mamba_extra_buffer,
            cache_index_dtype=cache_indices.dtype,
            device=self.device,
            flashinfer_wrapper_cls=getattr(
                self.kernel_dispatcher.extend_kernel, "prefill_graph_wrapper_cls", None
            ),
            flashinfer_num_heads=self.state_pool.mamba_cache.temporal.shape[-3],
        )
        self._fill_prefill_graph_metadata(
            meta=meta, forward_batch=forward_batch, cache_indices=cache_indices
        )
        return meta

    def refresh_prefill_graph_metadata(
        self, meta: KDAPrefillGraphMetadata, forward_batch: ForwardBatch
    ) -> None:
        self._fill_prefill_graph_metadata(
            meta=meta,
            forward_batch=forward_batch,
            cache_indices=self._prefill_graph_cache_indices(forward_batch),
        )

    def _prefill_graph_cache_indices(self, forward_batch: ForwardBatch):
        # Same slot resolution as MambaAttnBackendBase._forward_metadata.
        cache_indices = self._translate_mamba_indices(
            self.req_to_token_pool.get_mamba_indices(forward_batch.req_pool_indices)
        )
        real_bs = forward_batch._original_batch_size
        if real_bs is not None and real_bs < cache_indices.shape[0]:
            cache_indices = cache_indices.clone()
            cache_indices[real_bs:] = -1
        return cache_indices

    def _fill_prefill_graph_metadata(
        self,
        *,
        meta: KDAPrefillGraphMetadata,
        forward_batch: ForwardBatch,
        cache_indices: torch.Tensor,
    ) -> None:
        if forward_batch.mamba_track_indices is not None:
            # Same one-time in-place translation as the eager metadata path.
            forward_batch.mamba_track_indices = self._translate_mamba_indices(
                forward_batch.mamba_track_indices
            )
        track_rows = None
        if forward_batch.mamba_track_mask is not None:
            assert meta.track, (
                "prefix-cache track batch replayed on a bucket captured without "
                "track tables"
            )
            track_rows = self._prefill_graph_track_rows(forward_batch)
        meta.fill(
            extend_seq_lens=list(forward_batch.extend_seq_lens_cpu),
            cache_indices=cache_indices,
            extend_prefix_lens=forward_batch.extend_prefix_lens,
            track_rows=track_rows,
        )
        if track_rows is None and forward_batch.mamba_track_indices is not None:
            meta.track_dst[: forward_batch.batch_size].copy_(
                forward_batch.mamba_track_indices
            )
        self.prefill_graph_metadata = meta
        self.forward_metadata = ForwardMetadata(
            query_start_loc=meta.cu_seqlens,
            mamba_cache_indices=meta.cache_indices,
            mamba_track_indices=None
            if forward_batch.mamba_track_indices is None
            else meta.track_dst[: forward_batch.batch_size],
        )

    def _prefill_graph_track_rows(
        self, forward_batch: ForwardBatch
    ) -> Optional[KDAPrefillTrackRows]:
        bs = forward_batch.batch_size
        if self._has_cpu_prefill_track_metadata(forward_batch):
            track_mask = list(forward_batch.mamba_prefill_track_mask_cpu)
            track_seq_lens = list(forward_batch.mamba_track_seqlens_cpu)
            extend_prefix_lens = list(forward_batch.extend_prefix_lens_cpu)
        else:
            # The same host copies the eager path takes without CPU metadata.
            track_mask = forward_batch.mamba_track_mask[:bs].tolist()
            track_seq_lens = forward_batch.mamba_track_seqlens[:bs].tolist()
            extend_prefix_lens = forward_batch.extend_prefix_lens[:bs].tolist()
        return build_track_rows(
            track_mask=track_mask,
            track_seq_lens=track_seq_lens,
            extend_seq_lens=list(forward_batch.extend_seq_lens_cpu),
            extend_prefix_lens=extend_prefix_lens,
            state_chunk_size=self.mamba_chunk_size,
            cache_chunk_size=mamba_cache_chunk_size(),
            conv_len=self.conv_states_shape[-1],
            dst=forward_batch.mamba_track_indices,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        # An eager forward never runs on a graph bucket's tables.
        self.prefill_graph_metadata = None
        super().init_forward_metadata(forward_batch)
        if (
            self.kernel_dispatcher.extend_kernel.wants_int64_query_start_loc
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            self.forward_metadata.query_start_loc_i64 = (
                self.forward_metadata.query_start_loc.to(torch.int64)
            )
        if self.forward_metadata.has_mamba_track_mask:
            if self.forward_metadata.mamba_track_mask_indices is None:
                self.forward_metadata.mamba_track_mask_indices = (
                    forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
                )
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[
                    self.forward_metadata.mamba_track_mask_indices
                ]
            )
            if (
                self.kernel_dispatcher.extend_kernel.uses_state_checkpoints
                and forward_batch.forward_mode.is_extend_without_speculative()
                and self.forward_metadata.track_ssm_h_src is not None
                and self.forward_metadata.track_ssm_h_src.numel() > 0
            ):
                from sglang.srt.layers.attention.linear.kernels.kda_flashinfer_prefill import (
                    build_flashinfer_kda_checkpoint_plan,
                )

                assert self._has_cpu_prefill_track_metadata(forward_batch), (
                    "FlashInfer KDA checkpoints require host prefill tracking metadata"
                )
                build_flashinfer_kda_checkpoint_plan(
                    forward_batch,
                    self.forward_metadata,
                    self.device,
                    self.mamba_chunk_size,
                )

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices

        # ReplaySSM is mostly a GDN bandwidth optimization. It remains wired for
        # KDA correctness paths, but packed decode is faster for KDA today.
        replayssm_write_pos = getattr(
            self.forward_metadata, "replayssm_write_pos", None
        )
        replayssm_force_flush = getattr(
            self.forward_metadata, "replayssm_force_flush", None
        )
        replayssm_d = layer_cache.replayssm_d
        replayssm_k = layer_cache.replayssm_k
        replayssm_g = layer_cache.replayssm_g

        deferred_f_b = bool(getattr(layer, "_k3_deferred_f_b", False))
        if replayssm_d is None and deferred_f_b and is_gfx95_supported():
            fused_static = getattr(layer, "_k3_hip_fused_decode_args", None)
            fused_backend = getattr(layer, "_k3_hip_fused_decode_backend", "")
            fused_ops = getattr(layer, "_k3_hip_fused_decode_ops", None)
            onorm_gate = getattr(layer, "_k3_onorm_gate", None)
            if fused_static is not None and onorm_gate is not None:
                f_b_weight, norm_weight, norm_eps, a_log = fused_static
                conv_state_view = conv_states.transpose(-1, -2)
                output_gate = onorm_gate.view(
                    onorm_gate.shape[0], layer.num_v_heads, layer.head_v_dim
                )
                out = mixed_qkv.new_empty(
                    (1, mixed_qkv.shape[0], layer.num_v_heads, layer.head_v_dim)
                )
                if fused_ops is not None and fused_ops.covered(
                    a,
                    f_b_weight,
                    mixed_qkv,
                    b,
                    conv_state_view,
                    ssm_states,
                    cache_indices,
                    output_gate,
                    norm_weight,
                ):
                    core_attn_out = fused_ops.run(
                        f_a=a,
                        f_b_weight=f_b_weight,
                        mixed_qkv=mixed_qkv,
                        conv_weight=layer.conv_weights,
                        conv_state=conv_state_view,
                        raw_beta=b,
                        A_log=a_log,
                        dt_bias=layer.dt_bias,
                        lower_bound=float(layer.lower_bound),
                        state=ssm_states,
                        state_indices=cache_indices,
                        output_gate=output_gate,
                        norm_weight=norm_weight,
                        norm_eps=norm_eps,
                        out=out,
                    )
                else:
                    core_attn_out = None
                    if not getattr(KDAAttnBackend, "_hip_fused_reject_logged", False):
                        KDAAttnBackend._hip_fused_reject_logged = True
                        rank0_log(
                            "K3 HIP fused KDA rejected: "
                            f"backend={fused_backend}, "
                            f"f_a={tuple(a.shape)}/{a.dtype}/{a.stride()}, "
                            f"mixed={tuple(mixed_qkv.shape)}/{mixed_qkv.dtype}/"
                            f"{mixed_qkv.stride()}, beta={tuple(b.shape)}/{b.dtype}/"
                            f"{b.stride()}, conv={tuple(conv_state_view.shape)}/"
                            f"{conv_state_view.dtype}/{conv_state_view.stride()}, "
                            f"state={tuple(ssm_states.shape)}/{ssm_states.dtype}/"
                            f"{ssm_states.stride()}, indices={cache_indices.dtype}/"
                            f"{cache_indices.stride()}, gate={tuple(output_gate.shape)}/"
                            f"{output_gate.dtype}/{output_gate.stride()}, "
                            f"norm={norm_weight.dtype}/{norm_weight.stride()}"
                        )

                if core_attn_out is not None:
                    layer._k3_onorm_consumed = True
                    self.track_mamba_state_decode(
                        forward_batch,
                        conv_states,
                        ssm_states,
                        cache_indices,
                        layer.layer_id,
                    )
                    return core_attn_out

            # The model deferred f_b only after publishing static fallback
            # weights. Materialize the original gate before entering the
            # unchanged conv + packed-KDA fallback chain.
            from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm

            if fused_static is None:
                raise RuntimeError("K3 deferred f_b is missing fallback weights")
            a = kimi_k3_tiny_gemm(
                a,
                fused_static[0].view(
                    layer.num_v_heads * layer.head_v_dim, layer.head_v_dim
                ),
            )

        # Fully fused decode step: conv1d update + delta-rule recurrence +
        # gated RMSNorm in one kernel. Engages only when the model handed off
        # the output-norm gate for this forward (attempt-and-verify stash,
        # see kimi_k3.py) and the shapes are covered; the model applies the
        # norm itself whenever the stash is left unconsumed.
        if replayssm_d is None:
            fused_static = getattr(layer, "_k3_fused_decode_args", None)
            onorm_gate = getattr(layer, "_k3_onorm_gate", None)
            if (
                fused_static is not None
                and onorm_gate is not None
                and mixed_qkv.shape[0] == cache_indices.shape[0]
                and b.ndim == 3
                and self._fused_decode_covered(
                    mixed_qkv,
                    a,
                    b[0],
                    conv_states,
                    ssm_states,
                    cache_indices,
                    onorm_gate,
                )
            ):
                if self._fused_override_notice is not None:
                    rank0_log(self._fused_override_notice)
                    self._fused_override_notice = None
                core_attn_out = self._run_fused_decode(
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b[0],
                    conv_states=conv_states,
                    fused_static=fused_static,
                    layer=layer,
                    forward_batch=forward_batch,
                    onorm_gate=onorm_gate,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                )
                layer._k3_onorm_consumed = True
                self.track_mamba_state_decode(
                    forward_batch,
                    conv_states,
                    ssm_states,
                    cache_indices,
                    layer.layer_id,
                )
                return core_attn_out
            elif fused_static is not None and onorm_gate is not None:
                # One-shot diagnostics: the model offered the handoff but the
                # runtime shapes were rejected (decode stays on the unfused
                # chain, which is correct but slower).
                if not getattr(KDAAttnBackend, "_fused_reject_logged", False):
                    KDAAttnBackend._fused_reject_logged = True
                    rank0_log(
                        "KDA fused decode rejected by covered(): "
                        f"mixed_qkv {tuple(mixed_qkv.shape)}/{mixed_qkv.dtype} "
                        f"stride {mixed_qkv.stride()}, "
                        f"conv_states {tuple(conv_states.shape)} "
                        f"stride {conv_states.stride()}, "
                        f"ssm_states {tuple(ssm_states.shape)}/{ssm_states.dtype}, "
                        f"b {tuple(b.shape)}, indices {cache_indices.dtype}"
                    )

        qkv = causal_conv1d_update(
            mixed_qkv,
            conv_states.transpose(-1, -2),
            layer.conv_weights,
            layer.bias,
            activation="silu",
            conv_state_indices=cache_indices,
        )

        # The packed kernel assumes one token per request.
        if self.kernel_dispatcher.supports_packed_decode and (
            getattr(layer, "lower_bound", None) is None
            or self.kernel_dispatcher.supports_packed_decode_safe_gate
        ):
            assert qkv.shape[0] == cache_indices.shape[0], (
                "KDA packed decode requires one token per sequence (T=1): "
                f"got {qkv.shape[0]} tokens for {cache_indices.shape[0]} requests."
            )
            core_attn_out = self.kernel_dispatcher.packed_decode(
                mixed_qkv=qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
                lower_bound=layer.lower_bound,
                replayssm_d=replayssm_d,
                replayssm_k=replayssm_k,
                replayssm_g=replayssm_g,
                replayssm_write_pos=replayssm_write_pos,
                replayssm_force_flush=replayssm_force_flush,
            )
            self.track_mamba_state_decode(
                forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
            )
            return core_attn_out

        q, k, v = qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)  # n (h d) -> 1 n h d
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)  # n (h d) -> 1 n h d
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)  # n (h d) -> 1 n h d

        core_attn_out = self.kernel_dispatcher.decode(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            lower_bound=layer.lower_bound,
        )

        self.track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
        )

        return core_attn_out

    def _fused_decode_covered(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        onorm_gate: torch.Tensor,
    ) -> bool:
        """Whether the fused decode kernel covers this decode batch."""
        return kda_fused_decode.covered(
            mixed_qkv, a, b, conv_states, ssm_states, cache_indices, onorm_gate
        )

    def _run_fused_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        conv_states: torch.Tensor,
        fused_static: tuple,
        layer: RadixLinearAttention,
        forward_batch,
        onorm_gate: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Fused decode step: conv update, recurrence and gated RMSNorm."""
        w_q_t, w_k_t, w_v_t, conv_bias, a_log, onorm_w, onorm_eps = fused_static
        return kda_fused_decode.kda_fused_decode(
            mixed_qkv,
            a,
            b,
            conv_states,
            w_q_t,
            w_k_t,
            w_v_t,
            conv_bias,
            a_log,
            layer.dt_bias,
            onorm_gate,
            onorm_w,
            ssm_states,
            cache_indices,
            scale=layer.head_k_dim**-0.5,
            onorm_eps=onorm_eps,
            lower_bound=layer.lower_bound,
        )

    def _convolve_prefill(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
        cache_indices: torch.Tensor,
        block_table: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return Q/K/V, using contiguous planes for equal-width FlashInfer prefill."""
        graph_kwargs = {} if block_table is None else {"block_table": block_table}
        # Depthwise conv is channel-independent, so one packed call over the
        # full qkv width matches the decode path and saves two kernel launches.
        split_size = (
            layer.q_dim
            if self.kernel_dispatcher.prefill_backend.is_flashinfer()
            and layer.q_dim == layer.k_dim == layer.v_dim
            else 0
        )
        conv_output = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            layer.conv_weights,
            layer.bias,
            activation="silu",
            conv_states=conv_states,
            has_initial_state=forward_batch.extend_prefix_lens > 0,
            cache_indices=cache_indices,
            query_start_loc=self.forward_metadata.query_start_loc,
            seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            output_split_size=split_size,
            **graph_kwargs,
        )
        if split_size:
            return conv_output.unbind(0)
        return conv_output.transpose(0, 1).split(
            [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1
        )

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        # MTP / speculative-decode verify is a multi-token-per-seq path with
        # per-step state checkpointing + central rollback; handled separately.
        if forward_batch.forward_mode.is_target_verify():
            physical_num_tokens = mixed_qkv.shape[0]
            logical_num_tokens = physical_num_tokens
            if forward_batch.ragged_verify_layout is None:
                # MoE may append token padding that is not a complete verify
                # sequence. Keep it out of convolution and state updates.
                logical_num_tokens = (
                    self.forward_metadata.query_start_loc.shape[0] - 1
                ) * forward_batch.spec_info.draft_token_num
            mixed_qkv, a, b = _trim_kda_token_padding(
                mixed_qkv, a, b, logical_num_tokens
            )
            core_attn_out = self._forward_target_verify(
                layer, forward_batch, mixed_qkv, a, b
            )
            return _restore_kda_token_padding(
                core_attn_out, logical_num_tokens, physical_num_tokens
            )

        if self.prefill_graph_metadata is not None:
            # Breakable prefill CUDA graph bucket: host-free chain on static
            # tables refreshed before each replay.
            from sglang.srt.model_executor.runner_backend_utils.hicache_graph_events import (
                capture_layer_wait,
            )

            capture_layer_wait(layer.layer_id)
            layer_cache = self.state_layer_cache(layer.layer_id)
            return kda_extend_in_graph(
                layer=layer,
                meta=self.prefill_graph_metadata,
                conv_pool=layer_cache.conv[0],
                ssm_states=layer_cache.temporal,
                kernel_dispatcher=self.kernel_dispatcher,
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
            )

        from sglang.srt.layers.cp.kda_kcp import use_zigzag_kcp

        if use_zigzag_kcp(forward_batch):
            return self._forward_extend_zigzag_kcp(
                layer, forward_batch, mixed_qkv, a, b, **kwargs
            )

        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices

        mamba_cache_params = self.state_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0].transpose(-1, -2)

        ssm_states = mamba_cache_params.temporal

        # Normal extend path
        if forward_batch.extend_prefix_lens is None:
            raise RuntimeError(
                "extend_prefix_lens cannot be None in non-TARGET_VERIFY mode."
            )

        physical_num_tokens = mixed_qkv.shape[0]
        compiling = torch.compiler.is_compiling()
        if compiling:
            # Graph inputs carry no host token count: run on every row and mask
            # the rows after query_start_loc[-1] at the end.
            logical_num_tokens = physical_num_tokens
        else:
            logical_num_tokens = self.forward_metadata.logical_num_tokens
            if logical_num_tokens is None:
                logical_num_tokens = int(query_start_loc[-1])
        mixed_qkv, a, b = _trim_kda_token_padding(mixed_qkv, a, b, logical_num_tokens)

        if self.forward_metadata.has_mamba_track_mask:
            # The KDA pool stores conv states as [kernel-1, dim], the layout
            # track_conv_states_extend expects, so the raw pre-conv inputs index in.
            self.track_conv_states_extend(
                forward_batch, mixed_qkv, mamba_cache_params.conv[0]
            )

        q, k, v = self._convolve_prefill(
            layer,
            forward_batch,
            mixed_qkv,
            conv_states,
            cache_indices,
            _compiled_conv_block_table(query_start_loc, physical_num_tokens),
        )

        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)  # n (h d) -> 1 n h d
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)  # n (h d) -> 1 n h d
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)  # n (h d) -> 1 n h d

        if a.ndim == 3:
            a = a.unflatten(-1, (-1, layer.head_k_dim))

        track_ssm = self.forward_metadata.has_mamba_track_mask
        track_chunk_idx = self.forward_metadata.track_chunk_idx
        h_track_buf = None
        if (
            track_ssm
            and track_chunk_idx is not None
            # Same rows as track_ssm_h_batch_src, but known without a GPU sync.
            and self.forward_metadata.track_ssm_h_src.numel() > 0
        ):
            # fp32 scratch the kernel snapshots the tracked chunk-boundary
            # states into (rows follow the batch; untracked rows stay unread).
            # A kernel that does not declare support would leave the buffer
            # unwritten and corrupt prefix-cache restores — fail loudly here.
            # Check the kernel the dispatcher will actually run (safe-gate
            # reroute included), not just the configured one.
            extend_kernel = self.kernel_dispatcher.effective_extend_kernel(
                layer.lower_bound, q.shape[1], query_start_loc.numel() - 1
            )
            assert extend_kernel.supports_track_state_snapshot, (
                f"{type(extend_kernel).__name__} cannot write the fp32 track "
                f"snapshot required by the mamba track path; use "
                f"--linear-attn-prefill-backend triton or "
                f"--mamba-radix-cache-strategy no_buffer"
            )
            h_track_buf = torch.empty(
                (track_chunk_idx.shape[0], *ssm_states.shape[1:]),
                dtype=torch.float32,
                device=ssm_states.device,
            )
        need_intermediate_states = self._needs_intermediate_states(track_ssm)
        result = self.kernel_dispatcher.extend(
            q=q,
            k=k,
            v=v,
            g=a,
            beta=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            query_start_loc_i64=self.forward_metadata.query_start_loc_i64,
            forward_metadata=self.forward_metadata,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            lower_bound=layer.lower_bound,
            beta_is_raw=True,
            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            extend_prefix_lens=forward_batch.extend_prefix_lens,
            layer_id=layer.layer_id,
            # draft_extend_v2 must stay rollback-able, so kernels that commit state
            # in place (e.g. FlashKDA) must not run for it.
            is_spec_decode=forward_batch.forward_mode.is_draft_extend_v2(),
            return_intermediate_states=need_intermediate_states,
            # Which global chunk rows of h the track snapshot will read; lets
            # kernels that cannot materialize per-chunk states (NVIDIA KDA) take the
            # fast path when the snapshot only needs the final state.
            track_ssm_h_src=(
                self.forward_metadata.track_ssm_h_src if track_ssm else None
            ),
            track_state=h_track_buf,
            track_chunk_idx=(track_chunk_idx if h_track_buf is not None else None),
            state_checkpoint_cu_starts=self.forward_metadata.state_checkpoint_cu_starts,
            num_state_checkpoints=self.forward_metadata.num_state_checkpoints,
            state_checkpoint_every_n_tokens=(
                self.forward_metadata.state_checkpoint_every_n_tokens
            ),
            state_checkpoint_indices=self.forward_metadata.state_checkpoint_indices,
            track_ssm_h_batch_src=self.forward_metadata.track_ssm_h_batch_src,
        )
        # Kernels that emit per-chunk states return (out, h); the rest return a
        # bare output tensor.
        core_attn_out, h = result if isinstance(result, tuple) else (result, None)
        if track_ssm:
            # Snapshot the SSM state at the last track-aligned chunk boundary
            # from the kernel's per-chunk states (h) / final states into the
            # ping-pong track slots (see _init_track_ssm_indices).
            self._track_mamba_state_extend(
                forward_batch,
                h if need_intermediate_states else None,
                ssm_states,
                self.forward_metadata,
                h_track_buf=h_track_buf,
            )

        if compiling:
            core_attn_out = _mask_kda_padding_rows(core_attn_out, query_start_loc)
        else:
            core_attn_out = _restore_kda_token_padding(
                core_attn_out, logical_num_tokens, physical_num_tokens
            )

        if (
            self.accept_count is not None
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            self._stage_fused_accept(
                scratch_rows=self._fused_accept_rows(self.forward_metadata),
                cache_indices=cache_indices,
                ssm_states=ssm_states,
                intermediate_ssm=mamba_cache_params.intermediate_ssm,
            )

        return core_attn_out

    def _forward_extend_zigzag_kcp(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        """Zigzag KCP prefill: per-segment conv → summary → AG → merge → scan.

        Driven by ``HybridPCPLayout`` / ``KcpPlan`` (bs>=1). Short-conv halo
        follows vLLM #59304 / Sheriff align: AG tails → windows (from prefix
        conv cache when ``extend_prefix_lens>0``) → causal conv; merge seeds
        from replicated recurrent cache (``s_base``) then writes final state
        back to every CP rank's live slot.

        Mamba radix track: aligned ends copy live final conv/SSM into track;
        unaligned ends snapshot mid-chunk ``h`` (and raw conv window) at the
        last mamba chunk boundary — same contract as non-KCP ``h_track_buf``.
        """
        from sglang.srt.layers.cp.kda_kcp import (
            _kcp_step_prep,
            conv_halo_size,
            flash_state_to_merge,
            plan_for_forward_batch,
            run_local_kcp_conv,
            run_zigzag_kcp_from_plan,
        )

        cache_indices = self.forward_metadata.mamba_cache_indices
        mamba_cache_params = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        # Layout expected by causal_conv1d_fn: [slots, C, halo].
        conv_states = mamba_cache_params.conv[0].transpose(-1, -2)
        ssm_states = mamba_cache_params.temporal

        halo = conv_halo_size(layer.conv_weights)
        plan = plan_for_forward_batch(forward_batch, halo, device=mixed_qkv.device)
        layout = plan.layout
        local_tokens = layout.num_prefill_tokens
        if mixed_qkv.shape[0] < local_tokens:
            raise RuntimeError(
                f"KCP local rows {mixed_qkv.shape[0]} < plan tokens {local_tokens}"
            )
        physical_num_tokens = mixed_qkv.shape[0]
        mixed_qkv = mixed_qkv[:local_tokens]
        a = a[:, :local_tokens] if a.ndim >= 2 else a[:local_tokens]
        b = b[:, :local_tokens] if b.ndim >= 2 else b[:local_tokens]

        fm = self.forward_metadata
        track_aligned_lens = None
        needs_mid_h = bool(
            fm.has_mamba_track_mask
            and fm.track_ssm_h_src is not None
            and fm.track_ssm_h_src.numel() > 0
        )
        needs_recompute = bool(
            fm.has_mamba_track_mask
            and fm.track_ssm_recompute_dst is not None
            and fm.track_ssm_recompute_dst.numel() > 0
        )
        if needs_recompute:
            raise NotImplementedError(
                "zigzag KCP mamba track does not support Mamba2-style "
                "recompute mid-h (track_ssm_recompute_dst); KDA extra_buffer "
                "should use the h_track_buf path only."
            )
        if needs_mid_h:
            # Hoisted per step: 20 layers share one compute + one .tolist()
            # GPU sync instead of each layer repeating both.
            aligned = getattr(forward_batch, "_kcp_track_aligned_lens", None)
            if aligned is None:
                aligned = forward_batch.mamba_track_aligned_lens()
                if aligned is None:
                    raise RuntimeError(
                        "KCP mid-track requires mamba_track_aligned_lens on the batch"
                    )
                forward_batch._kcp_track_aligned_lens = aligned
            track_aligned_lens = [int(x) for x in aligned.tolist()]

        # Track conv windows ride the same tails all-gather as the main conv
        # (no extra collective): per-rank appended rows + owner reassembly,
        # built once per step.
        track_meta = None
        if (
            needs_mid_h
            and fm.track_ssm_h_dst is not None
            and fm.track_ssm_h_dst.numel() > 0
        ):
            from sglang.srt.layers.cp.kda_kcp import build_track_conv_meta

            track_meta = getattr(forward_batch, "_kcp_track_conv_meta", None)
            if track_meta is None:
                batch_src = [int(x) for x in fm.track_ssm_h_batch_src.tolist()]
                track_meta = build_track_conv_meta(
                    plan,
                    track_aligned_lens,
                    batch_src,
                    mamba_cache_params.conv[0],
                    fm.track_ssm_h_dst,
                    cache_indices,
                    mixed_qkv.device,
                )
                forward_batch._kcp_track_conv_meta = track_meta

        # Triton pack/AG tails + windows + one batched causal_conv1d.
        # ``conv_windows`` reads prefix halo from ``conv_states[slots]`` when
        # ``layout.prefill_has_initial_state`` is set, then writes finals back.
        qkv = run_local_kcp_conv(
            plan,
            mixed_qkv,
            layer.conv_weights,
            layer.bias,
            conv_states,
            cache_indices,
            track_meta=track_meta,
        )
        slots = cache_indices.reshape(-1)[: layout.num_prefill_reqs]

        q, k, v = qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)

        if a.ndim == 3:
            a = a.unflatten(-1, (-1, layer.head_k_dim))
        if a.ndim == 2:
            a = a.unsqueeze(0)
        if b.ndim == 2:
            b = b.unsqueeze(0)

        scale = layer.head_k_dim**-0.5
        g = a
        lb = getattr(layer, "lower_bound", None)
        if lb is not None and not isinstance(lb, float):
            lb = float(lb)

        # Seed merge from live recurrent cache for radix/prefix hits.
        # Pool temporal is Flash layout [H, V, K]; merge API wants [H, K, V].
        s_base = None
        has_init = layout.prefill_has_initial_state
        if _kcp_step_prep(plan, None, mixed_qkv.device).has_init_any:
            s_flash = ssm_states[slots].to(dtype=torch.float32)
            mask = has_init.reshape(-1, *([1] * (s_flash.ndim - 1)))
            s_flash = torch.where(mask, s_flash, torch.zeros_like(s_flash))
            s_base = flash_state_to_merge(s_flash)

        core, final_states, mid_states = run_zigzag_kcp_from_plan(
            q,
            k,
            v,
            g,
            b,
            plan,
            scale=scale,
            s_base=s_base,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            lower_bound=lb if lb is not None else -5.0,
            track_aligned_lens=track_aligned_lens,
        )
        # Commit per-request final states into the recurrent cache (replicated
        # across CP ranks: each rank writes the same logical final).
        if final_states is not None:
            ssm_states[slots] = final_states.to(ssm_states.dtype)

        if fm.has_mamba_track_mask:
            conv0 = mamba_cache_params.conv[0]
            # Aligned: live final conv window is the track boundary.
            if (
                fm.track_ssm_final_src is not None
                and fm.track_ssm_final_src.numel() > 0
            ):
                conv0[fm.track_ssm_final_dst] = conv0[fm.track_ssm_final_src]

            h_track_buf = None
            if needs_mid_h:
                if mid_states is None:
                    raise RuntimeError("KCP mid-track requested but mid_states is None")
                # Non-KCP contract: h_track_buf rows follow the batch; dst uses
                # track_ssm_h_batch_src integer index. The raw conv windows at
                # the same boundaries were already written into conv0[dst] by
                # run_local_kcp_conv's track pass (riding the main tails AG).
                h_track_buf = mid_states.to(dtype=torch.float32)

            self._track_mamba_state_extend(
                forward_batch,
                None,
                ssm_states,
                fm,
                h_track_buf=h_track_buf,
            )

        if local_tokens < physical_num_tokens:
            # Mirror the non-KCP extend path: the model feeds CP-padded rows
            # and expects the same row count back (see forward_extend's pad).
            pad = core.new_zeros(
                (1, physical_num_tokens - local_tokens) + tuple(core.shape[2:])
            )
            core = torch.cat((core, pad), dim=1)

        return core

    def _forward_target_verify(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ):
        """MTP / speculative-decode verify (topk=1), mirroring the GDN backend.

        Conv1d runs per draft token with intermediate-window checkpointing; the
        SSM verify kernel writes each draft token's post-state into the
        speculative `intermediate_ssm` scratch so the central post-verify rollback
        (update_mamba_state_after_mtp_verify) can commit the accepted-length state.
        """
        if mixed_qkv.shape[0] == 0:
            return mixed_qkv.new_empty((1, 0, layer.num_v_heads, layer.head_v_dim))
        fm = self.forward_metadata
        seq_len = mixed_qkv.shape[0]
        query_start_loc = fm.query_start_loc
        cache_indices = fm.mamba_cache_indices
        retrieve_next_token = fm.retrieve_next_token
        retrieve_next_sibling = fm.retrieve_next_sibling
        retrieve_parent_token = fm.retrieve_parent_token

        mamba_cache_params = self.state_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal
        intermediate_state_cache = getattr(mamba_cache_params, "intermediate_ssm", None)
        # ReplaySSM: intermediate_ssm is intentionally None (the ring + commit-time
        # fold replace the per-step snapshots). Pass None to the verify kernel so it
        # skips the write (CACHE_INTERMEDIATE_STATES=False); the output is unaffected.
        replayssm_rawv = getattr(mamba_cache_params, "replayssm_rawv", None)
        replayssm_on = replayssm_rawv is not None
        if intermediate_state_cache is None and not replayssm_on:
            raise RuntimeError(
                "KDA target_verify requires a speculative mamba cache "
                "(MambaPool.SpeculativeState); none found."
            )
        # ReplaySSM: the verify kernel writes the ring (CACHE_RING) and skips
        # per-step snapshots; commit folds the ring. Under a ragged layout, row i
        # writes ring steps [0, verify_lens[i]) and commit folds at most commit_lens.
        replayssm_rawk = replayssm_g = replayssm_beta = None
        ring_kwargs = {}
        if replayssm_on:
            replayssm_rawk = mamba_cache_params.replayssm_rawk
            replayssm_g = mamba_cache_params.replayssm_g
            replayssm_beta = mamba_cache_params.replayssm_beta
            ring_kwargs = dict(
                cache_ring=True,
                replayssm_rawv=replayssm_rawv,
                replayssm_rawk=replayssm_rawk,
                replayssm_g=replayssm_g,
                replayssm_beta=replayssm_beta,
            )
            # A request-scoped ring (unified memory, or host-only checkpoints)
            # has rows of its own, resolved with the forward's metadata; a slot
            # ring keeps writing at h0_indices.
            if self.state_pool is not None and self.state_pool.replayssm_request_ring:
                ring_indices = fm.request_units
                assert ring_indices is not None, "request-scoped ring without rows"
                ring_kwargs["ring_indices"] = ring_indices
        intermediate_conv_window_cache = mamba_cache_params.intermediate_conv_window[0]
        intermediate_state_indices = select_verify_intermediate_state_indices(
            self.verify_intermediate_state_indices,
            forward_batch.req_pool_indices,
            lambda: cache_indices[: query_start_loc.shape[0] - 1] >= 0,
            self.req_to_token_pool.size,
            fm.verify_scratch_rows,
        )

        draft_token_num = forward_batch.spec_info.draft_token_num
        ragged_layout = forward_batch.ragged_verify_layout
        step0_inplace = (
            replayssm_on
            and getattr(self.state_pool, "replayssm_spec_fold", False)
            and kda_replayssm_verify_commits_in_place(draft_token_num)
        )
        if step0_inplace:
            # The commit skips the fold on the same predicate; a ragged layout
            # would need the ring.
            assert ragged_layout is None
            assert isinstance(self.kernel_dispatcher.verify_kernel, TritonKDAKernel)
            ring_kwargs = {"inplace_single_step": True}
        if not step0_inplace and self._can_run_dspark_cutedsl_mtp(
            layer=layer,
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            draft_token_num=draft_token_num,
            ragged_layout=ragged_layout,
            conv_states=conv_states,
            ssm_states=ssm_states,
            intermediate_state_cache=intermediate_state_cache,
            intermediate_conv_window_cache=intermediate_conv_window_cache,
            retrieve_parent_token=retrieve_parent_token,
            replayssm_rawv=replayssm_rawv,
        ):
            return self._run_dspark_cutedsl_mtp(
                layer=layer,
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                conv_states=conv_states,
                ssm_states=ssm_states,
                intermediate_state_cache=intermediate_state_cache,
                intermediate_conv_window_cache=intermediate_conv_window_cache,
                intermediate_state_indices=intermediate_state_indices,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                replayssm_rawv=replayssm_rawv,
                replayssm_rawk=mamba_cache_params.replayssm_rawk,
                replayssm_g=mamba_cache_params.replayssm_g,
                replayssm_beta=mamba_cache_params.replayssm_beta,
                replayssm_ring_indices=ring_kwargs.get("ring_indices"),
            )
        if ragged_layout is None:
            batch_size = seq_len // draft_token_num
            conv_state_indices = cache_indices[:batch_size]
            # Fused chain-verify fast path: one kernel replaces the transpose-copy +
            # conv1d + transpose-copy + recurrence sequence. Chain (topk==1) only --
            # retrieve_* are None there; the tree path and any unsupported shape keep
            # the reference kernels.
            fused_ok = not step0_inplace and self._can_run_fused_chain_verify(
                layer=layer,
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                draft_token_num=draft_token_num,
                conv_states=conv_states,
                ssm_states=ssm_states,
                intermediate_state_cache=intermediate_state_cache,
                intermediate_conv_window_cache=intermediate_conv_window_cache,
                cache_indices=conv_state_indices,
                intermediate_state_indices=intermediate_state_indices[:batch_size],
                retrieve_next_token=retrieve_next_token,
                retrieve_next_sibling=retrieve_next_sibling,
                retrieve_parent_token=retrieve_parent_token,
                replayssm_rawv=replayssm_rawv,
                replayssm_rawk=replayssm_rawk,
                replayssm_g=replayssm_g,
                replayssm_beta=replayssm_beta,
            )
            # GLM-5.3-Flash TP4's ring verify (16 heads, 6 tokens) takes the FlyDSL
            # kernel in the fused path below; MI355X, us per call vs the HIP kernel:
            # B6 7.2 vs 8.6, B16 9.6 vs 13.6, B64 28.2 vs 38.9, tied up to B4.
            flydsl_first = (
                fused_ok
                and layer.num_v_heads == 16
                and draft_token_num == 6
                and self._flydsl_ring_verify_ok(
                    layer=layer,
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    draft_token_num=draft_token_num,
                    conv_states=conv_states,
                    ssm_states=ssm_states,
                    intermediate_state_cache=intermediate_state_cache,
                    intermediate_conv_window_cache=intermediate_conv_window_cache,
                    replayssm_on=replayssm_rawv is not None,
                )
            )
            if (
                self._hip_chain_verify_fn is not None
                and not step0_inplace
                and not flydsl_first
            ):
                core_attn_out = self._hip_chain_verify_fn(
                    layer,
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    draft_token_num=draft_token_num,
                    conv_states=conv_states,
                    conv_state_indices=conv_state_indices,
                    ssm_states=ssm_states,
                    intermediate_state_cache=intermediate_state_cache,
                    intermediate_conv_window_cache=intermediate_conv_window_cache,
                    intermediate_state_indices=intermediate_state_indices[:batch_size],
                    retrieve_next_token=retrieve_next_token,
                    retrieve_next_sibling=retrieve_next_sibling,
                    retrieve_parent_token=retrieve_parent_token,
                    ring_kwargs=ring_kwargs,
                )
                if core_attn_out is not None:
                    return core_attn_out
            if fused_ok:
                return self._fused_chain_verify_fn(
                    mixed_qkv=mixed_qkv,
                    conv_weight=layer.conv_weights,
                    conv_bias=layer.bias,
                    # Same [.., dim, width] view the reference causal_conv1d_update
                    # call below takes: upstream stores the persistent conv state
                    # width-major, and the kernel asserts the dim axis is
                    # contiguous. (intermediate_conv_window is transposed on both
                    # the fork and upstream, so it needs no extra adjustment.)
                    conv_state=conv_states.transpose(-1, -2),
                    conv_state_indices=conv_state_indices,
                    intermediate_conv_window=(
                        intermediate_conv_window_cache.transpose(-1, -2)
                    ),
                    intermediate_state_indices=intermediate_state_indices[:batch_size],
                    a=a,
                    b=b,
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                    ssm_states=ssm_states,
                    cache_indices=conv_state_indices,
                    intermediate_states_buffer=intermediate_state_cache,
                    scale=layer.head_k_dim**-0.5,
                    T=draft_token_num,
                    num_q_heads=layer.num_q_heads,
                    num_v_heads=layer.num_v_heads,
                    head_k_dim=layer.head_k_dim,
                    head_v_dim=layer.head_v_dim,
                    lower_bound=layer.lower_bound,
                    **ring_kwargs,
                )
            dense_token_indices = None
            mixed_qkv_dense = mixed_qkv.view(batch_size, draft_token_num, -1)
        else:
            # Conv update and its per-step scratch want the dense
            # [bs, draft_token_num] layout: scatter ragged tokens to their
            # step slots, gather back after (pad steps are never committed).
            # Uncovered tier-leftover tokens land in the ghost row (see
            # ragged_verify_dense_scatter_indices); their values are pad
            # garbage, discarded downstream (ghost collisions are
            # value-irrelevant).
            batch_size = query_start_loc.shape[0] - 1
            num_dense_tokens = batch_size * draft_token_num
            dense_token_indices = ragged_verify_dense_scatter_indices(
                query_start_loc=query_start_loc,
                seq_len=seq_len,
                draft_token_num=draft_token_num,
            )
            dense = mixed_qkv.new_zeros(num_dense_tokens + 1, mixed_qkv.shape[-1])
            dense.index_copy_(0, dense_token_indices, mixed_qkv)
            mixed_qkv_dense = dense[:num_dense_tokens].view(
                batch_size, draft_token_num, -1
            )

        # causal_conv1d_update expects [.., dim, width]. KDA keeps dense conv-window
        # scratch because the deduplicated overlapping layout cannot be transposed.
        mixed_qkv_reshaped = mixed_qkv_dense.transpose(1, 2)
        mixed_qkv_processed = causal_conv1d_update(
            mixed_qkv_reshaped,
            conv_states.transpose(-1, -2),
            layer.conv_weights,
            layer.bias,
            activation="silu",
            conv_state_indices=cache_indices[:batch_size],
            intermediate_conv_window=intermediate_conv_window_cache.transpose(-1, -2),
            intermediate_state_indices=intermediate_state_indices[:batch_size],
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_parent_token=retrieve_parent_token,
        )
        mixed_qkv_flat = mixed_qkv_processed.transpose(1, 2).reshape(
            batch_size * draft_token_num, -1
        )
        if dense_token_indices is None:
            mixed_qkv = mixed_qkv_flat
        else:
            # Ghost row (zeros) so uncovered tail tokens gather finite values.
            padded_flat = mixed_qkv_flat.new_zeros(
                batch_size * draft_token_num + 1, mixed_qkv_flat.shape[-1]
            )
            padded_flat[: batch_size * draft_token_num] = mixed_qkv_flat
            mixed_qkv = padded_flat[dense_token_indices]

        # One token per request, state updated in place: the plain-decode kernel,
        # with no ring kwargs so it skips the ring write.
        if (
            step0_inplace
            and self.kernel_dispatcher.supports_packed_decode
            and (
                layer.lower_bound is None
                or self.kernel_dispatcher.supports_packed_decode_safe_gate
            )
        ):
            return self.kernel_dispatcher.packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states,
                cache_indices=cache_indices[:batch_size],
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
                lower_bound=layer.lower_bound,
            )

        q, k, v = mixed_qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)  # n (h d) -> 1 n h d
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)

        core_attn_out = self.kernel_dispatcher.target_verify(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            intermediate_states_buffer=intermediate_state_cache,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=draft_token_num,
            retrieve_parent_token=retrieve_parent_token,
            lower_bound=layer.lower_bound,
            **ring_kwargs,
            **self._flashinfer_verify_kwargs(
                cache_indices=cache_indices,
                scratch_rows=intermediate_state_indices,
                query_start_loc=query_start_loc,
                intermediate_state_cache=intermediate_state_cache,
                draft_token_num=draft_token_num,
            ),
        )
        if dense_token_indices is not None:
            # Kernel output is empty-allocated and the capped qsl skips the
            # uncovered tail rows; zero them so discarded pad hidden states
            # stay finite. Uncovered == clamped-to-ghost.
            covered = dense_token_indices < (batch_size * draft_token_num)
            core_attn_out = torch.where(covered.view(1, -1, 1, 1), core_attn_out, 0.0)
        return core_attn_out

    def _can_run_fused_chain_verify(
        self,
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        draft_token_num: int,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        intermediate_state_cache: Optional[torch.Tensor],
        intermediate_conv_window_cache: torch.Tensor,
        cache_indices: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        retrieve_next_token: Optional[torch.Tensor],
        retrieve_next_sibling: Optional[torch.Tensor],
        retrieve_parent_token: Optional[torch.Tensor],
        replayssm_rawv: Optional[torch.Tensor],
        replayssm_rawk: Optional[torch.Tensor],
        replayssm_g: Optional[torch.Tensor],
        replayssm_beta: Optional[torch.Tensor],
    ) -> bool:
        if self._fused_chain_verify_fn is None or not mixed_qkv.is_cuda:
            return False
        if any(
            value is not None
            for value in (
                retrieve_next_token,
                retrieve_next_sibling,
                retrieve_parent_token,
            )
        ):
            return False
        replayssm_on = replayssm_rawv is not None
        if draft_token_num < 3 or mixed_qkv.shape[0] % draft_token_num != 0:
            return False
        if (
            not isinstance(layer.conv_weights, torch.Tensor)
            or layer.conv_weights.ndim != 2
            or layer.conv_weights.shape[1] != 4
            or layer.conv_weights.stride(1) != 1
        ):
            return False
        if (
            layer.num_q_heads != layer.num_k_heads
            or layer.head_q_dim != layer.head_k_dim
            or layer.head_k_dim & (layer.head_k_dim - 1)
        ):
            return False

        seq_len, dim = mixed_qkv.shape
        batch_size = seq_len // draft_token_num
        # gfx950 ring path, T=6 GLM-5.3-Flash TP4, us vs the pair: the FlyDSL kernel
        # (kda_verify_gfx950_flydsl) B6 7.4 vs 18.3, B16 12.3 vs 27.2, B64 31.9 vs 64.9.
        gfx950_ring = self._flydsl_ring_verify_ok(
            layer=layer,
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            draft_token_num=draft_token_num,
            conv_states=conv_states,
            ssm_states=ssm_states,
            intermediate_state_cache=intermediate_state_cache,
            intermediate_conv_window_cache=intermediate_conv_window_cache,
            replayssm_on=replayssm_on,
        )
        if is_hip() and not gfx950_ring and not envs.SGLANG_OPT_FUSED_KDA_VERIFY.get():
            # On ROCm the fused path is on by default only for calls the FlyDSL kernel
            # takes; everything else keeps main's dispatch.
            return False
        if (
            replayssm_on
            and not gfx950_ring
            and (
                batch_size != 1
                or not (get_platform().is_sm90 or get_platform().is_sm100)
            )
        ):
            # The runtime still uses BV=4, not the benchmark's best-BV sweep:
            # fused+ring wins at B=1 but regresses from B=4 (B=2 at T=8) on
            # both enabled architectures. Keep the ring path conservative until
            # other batch/architecture combinations are measured. The snapshot
            # path and the separate CuTe path are unchanged.
            return False
        if is_hip() and not (
            is_gfx95_supported()
            and (1 <= batch_size <= 16 or gfx950_ring)
            and draft_token_num in (6, 8)
            and mixed_qkv.dtype == torch.bfloat16
            and layer.conv_weights.dtype == torch.float32
        ):
            # measured gfx950 wins only: larger batches lose the launch saving to
            # duplicated convolution work
            return False
        expected_dim = (
            2 * layer.num_q_heads * layer.head_k_dim
            + layer.num_v_heads * layer.head_v_dim
        )
        if dim != expected_dim or layer.conv_weights.shape[0] != dim:
            return False
        if layer.bias is not None and (
            not isinstance(layer.bias, torch.Tensor)
            or layer.bias.ndim != 1
            or layer.bias.shape[0] != dim
        ):
            return False
        if not isinstance(layer.A_log, torch.Tensor) or not isinstance(
            layer.dt_bias, torch.Tensor
        ):
            return False
        if (
            a.ndim == 0
            or b.ndim == 0
            or mixed_qkv.dtype not in (torch.bfloat16, torch.float16)
            or a.dtype != mixed_qkv.dtype
            or b.dtype != mixed_qkv.dtype
            or conv_states.dtype != mixed_qkv.dtype
            or intermediate_conv_window_cache.dtype != mixed_qkv.dtype
            or layer.conv_weights.dtype
            not in (torch.bfloat16, torch.float16, torch.float32)
            or (layer.bias is not None and layer.bias.dtype != layer.conv_weights.dtype)
        ):
            return False
        # The ring path only reads the state; the FlyDSL kernel widens a bf16 pool on
        # load.
        state_dtypes = (
            (torch.float32, torch.bfloat16) if gfx950_ring else (torch.float32,)
        )
        if (
            layer.A_log.dtype != torch.float32
            or layer.dt_bias.dtype != torch.float32
            or ssm_states.dtype not in state_dtypes
        ):
            return False
        if replayssm_on:
            if not self._replayssm_ring_ok(
                layer=layer,
                draft_token_num=draft_token_num,
                mixed_qkv=mixed_qkv,
                replayssm_rawv=replayssm_rawv,
                replayssm_rawk=replayssm_rawk,
                replayssm_g=replayssm_g,
                replayssm_beta=replayssm_beta,
            ):
                return False
        elif (
            intermediate_state_cache is None
            or intermediate_state_cache.dtype != torch.float32
        ):
            return False
        if (
            mixed_qkv.stride(-1) != 1
            or a.stride(-1) != 1
            or b.stride(-1) != 1
            or not conv_states.is_contiguous()
            or not ssm_states.is_contiguous()
            or (not replayssm_on and not intermediate_state_cache.is_contiguous())
        ):
            return False
        if (
            a.numel() != seq_len * layer.num_v_heads * layer.head_k_dim
            or b.numel() != seq_len * layer.num_v_heads
            or layer.A_log.numel() != layer.num_v_heads
            or layer.dt_bias.numel() != layer.num_v_heads * layer.head_k_dim
        ):
            return False
        if (
            conv_states.ndim != 3
            or tuple(conv_states.shape[-2:]) != (3, dim)
            or intermediate_conv_window_cache.ndim != 4
            or tuple(intermediate_conv_window_cache.shape[-2:]) != (3, dim)
            or ssm_states.ndim != 4
            or tuple(ssm_states.shape[-3:])
            != (layer.num_v_heads, layer.head_v_dim, layer.head_k_dim)
            or (
                not replayssm_on
                and (
                    intermediate_state_cache.ndim != 5
                    or intermediate_state_cache.shape[1] < draft_token_num
                    or tuple(intermediate_state_cache.shape[-3:])
                    != (layer.num_v_heads, layer.head_v_dim, layer.head_k_dim)
                )
            )
        ):
            return False
        if (
            cache_indices.ndim != 1
            or intermediate_state_indices.ndim != 1
            or cache_indices.numel() != batch_size
            or intermediate_state_indices.numel() != batch_size
            or cache_indices.dtype != torch.int32
            or intermediate_state_indices.dtype != torch.int32
        ):
            return False
        tensors = (
            layer.conv_weights,
            layer.A_log,
            layer.dt_bias,
            a,
            b,
            conv_states,
            ssm_states,
            intermediate_conv_window_cache,
            cache_indices,
            intermediate_state_indices,
        )
        if layer.bias is not None:
            tensors += (layer.bias,)
        # Ring devices are validated in _replayssm_ring_ok.
        if not replayssm_on:
            tensors += (intermediate_state_cache,)
        return all(tensor.device == mixed_qkv.device for tensor in tensors)

    @staticmethod
    def _flydsl_ring_verify_ok(
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        draft_token_num: int,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        intermediate_state_cache: Optional[torch.Tensor],
        intermediate_conv_window_cache: torch.Tensor,
        replayssm_on: bool,
    ) -> bool:
        # The check fused_kda_conv_gating_verify makes before it hands the call to the
        # gfx950 FlyDSL kernel; anything it rejects there runs the Triton fused kernel.
        return (
            replayssm_on
            and intermediate_state_cache is None
            and is_hip()
            and is_gfx95_supported()
            and isinstance(layer.conv_weights, torch.Tensor)
            and isinstance(layer.A_log, torch.Tensor)
            and isinstance(layer.dt_bias, torch.Tensor)
            and kda_verify_gfx950_supported(
                mixed_qkv=mixed_qkv,
                conv_weight=layer.conv_weights,
                conv_bias=layer.bias,
                conv_state=conv_states.transpose(-1, -2),
                intermediate_conv_window=intermediate_conv_window_cache.transpose(
                    -1, -2
                ),
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                ssm_states=ssm_states,
                T=draft_token_num,
                num_q_heads=layer.num_q_heads,
                num_v_heads=layer.num_v_heads,
                head_k_dim=layer.head_k_dim,
                head_v_dim=layer.head_v_dim,
                lower_bound=layer.lower_bound,
                use_qk_l2norm_in_kernel=True,
            )
        )

    @staticmethod
    def _replayssm_ring_ok(
        *,
        layer: RadixLinearAttention,
        draft_token_num: int,
        mixed_qkv: torch.Tensor,
        replayssm_rawv: torch.Tensor,
        replayssm_rawk: Optional[torch.Tensor],
        replayssm_g: Optional[torch.Tensor],
        replayssm_beta: Optional[torch.Tensor],
    ) -> bool:
        """Whether the per-layer ReplaySSM rings fit the fused ring-write.

        Layouts follow memory_pool.py's KDA spec rings: rawv [slots, HV, L, V]
        and rawk [slots, H, L, K] in the activation dtype, g [slots, HV, L, K]
        fp32 (per-K KDA gate), beta [slots, HV, L] fp32. The kernel uses
        stride(0) as the slot pitch and assumes packed inner dims; anything
        else falls back to the unfused path, which handles it.
        """
        if replayssm_rawk is None or replayssm_g is None or replayssm_beta is None:
            return False
        if (
            replayssm_rawv.ndim != 4
            or replayssm_rawk.ndim != 4
            or replayssm_g.ndim != 4
            or replayssm_beta.ndim != 3
        ):
            return False
        H, HV = layer.num_q_heads, layer.num_v_heads
        K, V = layer.head_k_dim, layer.head_v_dim
        ring_len = replayssm_rawv.shape[-2]
        if ring_len < draft_token_num:
            return False
        if (
            tuple(replayssm_rawv.shape[1:]) != (HV, ring_len, V)
            or tuple(replayssm_rawk.shape[1:]) != (H, ring_len, K)
            or tuple(replayssm_g.shape[1:]) != (HV, ring_len, K)
            or tuple(replayssm_beta.shape[1:]) != (HV, ring_len)
        ):
            return False
        if (
            replayssm_rawv.dtype != mixed_qkv.dtype
            or replayssm_rawk.dtype != mixed_qkv.dtype
            or replayssm_g.dtype != torch.float32
            or replayssm_beta.dtype != torch.float32
        ):
            return False
        if (
            replayssm_rawv.stride()[1:] != (ring_len * V, V, 1)
            or replayssm_rawk.stride()[1:] != (ring_len * K, K, 1)
            or replayssm_g.stride()[1:] != (ring_len * K, K, 1)
            or replayssm_beta.stride()[1:] != (ring_len, 1)
        ):
            return False
        return all(
            ring.device == mixed_qkv.device
            for ring in (replayssm_rawv, replayssm_rawk, replayssm_g, replayssm_beta)
        )

    def _can_run_dspark_cutedsl_mtp(
        self,
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        draft_token_num: int,
        ragged_layout,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        intermediate_state_cache: torch.Tensor,
        intermediate_conv_window_cache: torch.Tensor,
        retrieve_parent_token: Optional[torch.Tensor],
        replayssm_rawv: Optional[torch.Tensor],
    ) -> bool:
        """Return whether the fixed Kimi-K3/DSpARK CuTe contract is satisfied."""
        if not self.kernel_dispatcher.verify_backend.is_nv_cutedsl() or not is_cuda():
            return False
        cuda_arch = current_arch().cuda
        if cuda_arch is None or cuda_arch.major not in (9, 10):
            return False
        # SM90 runs it only in CUDA graphs: an eager verify is bound by the
        # launcher's host time, and Triton's kernels launch faster.
        if cuda_arch.major == 9 and not get_is_capture_mode():
            return False
        if importlib.util.find_spec("cutlass") is None:
            return False
        if ragged_layout is not None or retrieve_parent_token is not None:
            return False
        # draft_token_num = 1 bonus + dspark block size; the CuTe kernel is
        # specialized per block size and capped at 8 by shared-memory growth.
        if not 2 <= draft_token_num <= 8:
            return False
        if layer.bias is not None or layer.lower_bound is None:
            return False
        if (
            layer.head_q_dim != 128
            or layer.head_k_dim != 128
            or layer.head_v_dim != 128
        ):
            return False
        if (
            layer.num_q_heads != layer.num_k_heads
            or layer.num_k_heads != layer.num_v_heads
        ):
            return False
        if (
            mixed_qkv.dtype != torch.bfloat16
            or a.dtype != torch.bfloat16
            or b.dtype != torch.bfloat16
        ):
            return False
        if layer.conv_weights is None or tuple(layer.conv_weights.shape) != (
            layer.q_dim + layer.k_dim + layer.v_dim,
            4,
        ):
            return False
        if layer.conv_weights.dtype != torch.float32:
            return False
        # fp32 or bf16 state (bf16 load/store, fp32 recurrence in-kernel).
        if ssm_states.dtype == torch.float32:
            state_align = 4
        elif ssm_states.dtype == torch.bfloat16:
            state_align = 8
        else:
            return False
        # 16-byte cp.async of the state: slot pitch / offset in whole vectors.
        if (
            tuple(ssm_states.shape[-3:])
            != (layer.num_v_heads, layer.head_v_dim, layer.head_k_dim)
            or tuple(ssm_states.stride()[-3:])
            != (
                layer.head_v_dim * layer.head_k_dim,
                layer.head_k_dim,
                1,
            )
            or ssm_states.stride(0) % state_align != 0
            or ssm_states.storage_offset() % state_align != 0
        ):
            return False
        if conv_states.shape[-2] != 3 or intermediate_conv_window_cache.shape[-2] != 3:
            return False
        if intermediate_state_cache is None:
            # ReplaySSM: the ring replaces the per-step snapshots. The kernel
            # wrapper validates ring layout/dtypes and raises loudly (there is
            # no recurrent fallback without intermediate_ssm).
            return replayssm_rawv is not None
        if intermediate_state_cache.shape[1] < draft_token_num:
            return False
        if intermediate_state_cache.dtype != ssm_states.dtype:
            return False
        if tuple(intermediate_state_cache.shape[-3:]) != (
            layer.num_v_heads,
            layer.head_v_dim,
            layer.head_k_dim,
        ):
            return False
        return True

    @staticmethod
    def _run_dspark_cutedsl_mtp(
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        intermediate_state_cache: torch.Tensor,
        intermediate_conv_window_cache: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        replayssm_rawv: Optional[torch.Tensor] = None,
        replayssm_rawk: Optional[torch.Tensor] = None,
        replayssm_g: Optional[torch.Tensor] = None,
        replayssm_beta: Optional[torch.Tensor] = None,
        replayssm_ring_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.kda_decode_mtp import (
            fused_kda_decode_mtp_dspark,
        )

        seq_len = mixed_qkv.shape[0]
        h = layer.num_v_heads
        x_q, x_k, x_v = mixed_qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        x_q = x_q.reshape(1, seq_len, h, layer.head_q_dim)
        x_k = x_k.reshape(1, seq_len, h, layer.head_k_dim)
        x_v = x_v.reshape(1, seq_len, h, layer.head_v_dim)
        w_q, w_k, w_v = layer.conv_weights.split(
            [layer.q_dim, layer.k_dim, layer.v_dim], dim=0
        )
        cs_q, cs_k, cs_v = conv_states.split(
            [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1
        )
        cs_q = cs_q.transpose(-1, -2)
        cs_k = cs_k.transpose(-1, -2)
        cs_v = cs_v.transpose(-1, -2)
        intermediate_conv_window_cache = intermediate_conv_window_cache.transpose(
            -1, -2
        )
        ic_q, ic_k, ic_v = intermediate_conv_window_cache.split(
            [layer.q_dim, layer.k_dim, layer.v_dim], dim=-2
        )
        # The kernel owns all 128 output channels and can fold gated RMSNorm
        # into the recurrence.
        onorm_gate = getattr(layer, "_k3_onorm_gate", None)
        fused_static = getattr(layer, "_k3_fused_decode_args", None)
        apply_onorm = onorm_gate is not None and fused_static is not None
        if apply_onorm:
            onorm_weight = fused_static[5]
            onorm_eps = fused_static[6]
            onorm_gate = onorm_gate.reshape(1, seq_len, h, layer.head_v_dim)
        else:
            onorm_weight = None
            onorm_eps = None
            onorm_gate = None

        a = a.reshape(1, seq_len, h, layer.head_k_dim)
        out = fused_kda_decode_mtp_dspark(
            x_q=x_q,
            x_k=x_k,
            x_v=x_v,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=cs_q,
            cs_k=cs_k,
            cs_v=cs_v,
            g=a,
            beta=b,
            A_log=layer.A_log.reshape(-1),
            dt_bias=layer.dt_bias.reshape(-1),
            recurrent_state=ssm_states,
            intermediate_ssm=intermediate_state_cache,
            intermediate_state_indices=intermediate_state_indices,
            intermediate_conv_q=ic_q,
            intermediate_conv_k=ic_k,
            intermediate_conv_v=ic_v,
            ssm_state_indices=cache_indices.to(torch.int32),
            cu_seqlens=query_start_loc.to(torch.int32),
            lower_bound=float(layer.lower_bound),
            scale=layer.head_q_dim**-0.5,
            replayssm_rawv=replayssm_rawv,
            replayssm_rawk=replayssm_rawk,
            replayssm_g=replayssm_g,
            replayssm_beta=replayssm_beta,
            replayssm_ring_indices=replayssm_ring_indices,
            onorm_gate=onorm_gate,
            onorm_weight=onorm_weight,
            onorm_eps=onorm_eps,
        )
        if apply_onorm:
            layer._k3_onorm_consumed = True
        return out
