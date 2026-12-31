import time
from typing import NamedTuple, Optional, Tuple, Union

import msgspec
import torch

from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
    GDNReplaySSMDispatcher,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    CAUSAL_CONV1D_FWD_BLOCK_M,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    causal_conv1d_fn as causal_conv1d_fn_triton,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    causal_conv1d_update,
)
from sglang.kernels.ops.mamba.gdn_prefill_track import (
    gdn_track_conv_window,
    gdn_track_ssm_state,
)
from sglang.kernels.ops.mamba.kda_prefill_track import kda_track_ssm_state
from sglang.kernels.ops.mamba.mamba_state_indices_triton import (
    unified_decode_state_indices,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
    MambaAttnBackendBase,
    _validate_mamba_replay_state_indices,
)
from sglang.srt.layers.attention.linear.gdn_prefill_graph import (
    GDNPrefillGraphMetadata,
    buckets_keep_chunk_o_block_size,
)
from sglang.srt.layers.attention.linear.kda_prefill_graph import (
    KDAPrefillTrackRows,
    build_track_rows,
)
from sglang.srt.layers.attention.linear.kernels.gdn_flydsl import (
    create_flydsl_gdn_kernel,
)
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.layers.attention.linear.kernels.state_pool_io import (
    ArenaVerifyIndices,
    PoolStaging,
    arena_verify_indices,
    stage_pool_states,
    unstage_pool_states,
)
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
    bound_linear_attn_backends,
    build_verify_intermediate_state_indices,
    pp_spec_stable_rows_enabled,
    select_verify_intermediate_state_indices,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.layers.dp_attention import require_mlp_sync
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.mem_cache.kv.layout.parts import ADDRESS_GRANULE_BYTES
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import (
    get_exec,
    get_memory,
    get_schedule,
    get_serving,
    mamba_cache_chunk_size,
)
from sglang.srt.speculative.ragged_verify import ragged_verify_compact_enabled
from sglang.srt.utils import is_cpu, is_cuda, is_hip, is_npu, is_xpu
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.device import (
    is_gfx95_supported,
    is_gfx1250_supported,
    is_pin_memory_available,
    is_sm100_supported,
)
from sglang.srt.utils.log_utils import rank0_log

_is_hip = is_hip()
# Up to this many requests the Triton ReplaySSM verify is faster than the CUDA one (GB300).
_REPLAYSSM_VERIFY_TRITON_MAX_BATCH = 8
_use_aiter = use_aiter()

if not is_cpu():
    from sglang.kernels.ops.attention.fla.chunk_delta_h import (
        CHUNK_SIZE as FLA_CHUNK_SIZE,
    )

if is_cuda() or is_hip() or is_xpu():
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        can_use_fused_qkvzba_causal_conv1d_update_contiguous,
        fused_gdn_prefill_prepare,
        fused_qkv_gating_gdn_prefill,
        fused_qkv_split_gdn_prefill,
        fused_qkvzba_causal_conv1d_update_contiguous,
        fused_qkvzba_causal_conv1d_update_contiguous_op,
        fused_qkvzba_split_reshape_cat_contiguous,
    )

MAX_FUSED_QKV_SPLIT_DIM = 8192


def _use_fused_prefill_prepare(
    layer, extend_kernel, *, own_prefill_gates: bool, strided_target_verify_qkv: bool
) -> bool:
    # HIP-only: Triton folds Q/K norm and gating into the split; CUDA prepares
    # QKV inside the FlashInfer backend. A backend with its own _prefill_gates
    # keeps its gate formula, so it must not take the fused path. The gfx950
    # Gluon prefill (packed state checkpoints) normalizes Q/K itself and only
    # runs with the in-kernel norm on.
    return (
        isinstance(extend_kernel, TritonGDNKernel)
        and not extend_kernel.uses_state_checkpoints
        and not own_prefill_gates
        and not strided_target_verify_qkv
        and layer.q_dim + layer.k_dim + layer.v_dim <= MAX_FUSED_QKV_SPLIT_DIM
        and layer.num_q_heads == layer.num_k_heads
        and layer.head_q_dim == layer.head_k_dim
    )


_fused_decode_proj_conv_logged = False
_fused_decode_proj_conv_fallback_logged = False
_fused_decode_proj_conv_layers_logged: set[int] = set()
_fused_decode_real_tensor_verified_layers: set[int] = set()
_fused_decode_log_layer_hits = envs.SGLANG_GDN_DECODE_FUSION_LOG_LAYER_HITS.get()
_fused_decode_verify_real_tensors = (
    envs.SGLANG_GDN_DECODE_FUSION_VERIFY_REAL_TENSORS.get()
)


class GDNMISBatchTensors(msgspec.Struct, frozen=True):
    """Batch-owned slot maps and masks reused by every GDN layer."""

    query_cache_indices: torch.Tensor
    item_ssm_indices: torch.Tensor
    item_conv_indices: torch.Tensor
    query_has_initial_states: torch.Tensor
    item_has_initial_states: torch.Tensor


class GDNMISMetadata(msgspec.Struct, frozen=True):
    query_token_indices: torch.Tensor
    query_cu_seqlens: torch.Tensor
    query_seq_lens_cpu: list[int]
    query_request_indices: torch.Tensor
    item_token_indices: torch.Tensor
    item_cu_seqlens: torch.Tensor
    item_seq_lens_cpu: list[int]
    item_request_indices: torch.Tensor
    batch_tensors: Optional[GDNMISBatchTensors] = None


def _build_gdn_mis_batch_tensors(
    *,
    cache_indices: torch.Tensor,
    query_requests: torch.Tensor,
    item_requests: torch.Tensor,
    num_requests: int,
    device: torch.device,
) -> GDNMISBatchTensors:
    if (
        cache_indices.ndim != 1
        or cache_indices.numel() != num_requests
        or cache_indices.device != device
        or cache_indices.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("GDN MIS requires device cache_indices for every request")
    return GDNMISBatchTensors(
        query_cache_indices=cache_indices[query_requests],
        item_ssm_indices=cache_indices[item_requests],
        item_conv_indices=torch.arange(
            item_requests.numel(), dtype=cache_indices.dtype, device=device
        ),
        query_has_initial_states=torch.zeros(
            query_requests.numel(), dtype=torch.bool, device=device
        ),
        item_has_initial_states=torch.ones(
            item_requests.numel(), dtype=torch.bool, device=device
        ),
    )


def build_gdn_mis_metadata(
    forward_batch: ForwardBatch,
    *,
    cache_indices: Optional[torch.Tensor] = None,
) -> GDNMISMetadata:
    """Build item-only segments, retaining delimiter readouts for empty items."""
    if not forward_batch.is_prefill_only:
        raise ValueError("GDN MIS is only supported for prefill-only requests")

    prefix_lens = forward_batch.extend_prefix_lens_cpu
    if isinstance(prefix_lens, torch.Tensor):
        prefix_lens = prefix_lens.tolist()
    if any(int(prefix_len) != 0 for prefix_len in prefix_lens):
        raise ValueError("GDN MIS does not support cached prefixes")

    seq_lens = forward_batch.extend_seq_lens_cpu
    if isinstance(seq_lens, torch.Tensor):
        seq_lens = seq_lens.tolist()
    seq_lens = [int(seq_len) for seq_len in seq_lens]
    delimiter_indices = forward_batch.multi_item_delimiter_indices
    if delimiter_indices is None or len(delimiter_indices) != len(seq_lens):
        raise ValueError("GDN MIS requires delimiter indices for every request")
    if sum(seq_lens) > forward_batch.input_ids.numel():
        raise ValueError("GDN MIS sequence lengths exceed the input tokens")

    query_token_indices: list[int] = []
    query_seq_lens_cpu: list[int] = []
    query_request_indices: list[int] = []
    item_token_indices: list[int] = []
    item_seq_lens_cpu: list[int] = []
    item_request_indices: list[int] = []

    request_start = 0
    for request_idx, (seq_len, request_delimiters) in enumerate(
        zip(seq_lens, delimiter_indices)
    ):
        delimiters = [int(index) for index in request_delimiters.tolist()]
        if len(delimiters) < 2:
            raise ValueError("GDN MIS requires at least two delimiters per request")
        if any(
            current >= following
            for current, following in zip(delimiters, delimiters[1:])
        ):
            raise ValueError("GDN MIS delimiter indices must be strictly increasing")
        if delimiters[0] < 0 or delimiters[-1] >= seq_len:
            raise ValueError("GDN MIS delimiter index is outside the request")
        if delimiters[-1] != seq_len - 1:
            raise ValueError("GDN MIS final delimiter must be the last request token")

        query_len = delimiters[0]
        if query_len > 0:
            query_token_indices.extend(range(request_start, request_start + query_len))
            query_seq_lens_cpu.append(query_len)
            query_request_indices.append(request_idx)

        for branch_start, branch_end in zip(delimiters, delimiters[1:]):
            item_start = branch_start + 1
            if item_start == branch_end:
                # Preserve the existing delimiter readout for an empty item.
                item_start = branch_start
            branch_len = branch_end - item_start
            item_token_indices.extend(
                range(request_start + item_start, request_start + branch_end)
            )
            item_seq_lens_cpu.append(branch_len)
            item_request_indices.append(request_idx)

        request_start += seq_len

    device = forward_batch.input_ids.device

    def _indices(values: list[int], dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(values, dtype=dtype, device=device)

    def _cu_seqlens(lengths: list[int]) -> torch.Tensor:
        result = torch.zeros(len(lengths) + 1, dtype=torch.int32, device=device)
        if lengths:
            result[1:] = torch.tensor(lengths, dtype=torch.int32, device=device).cumsum(
                dim=0
            )
        return result

    query_requests = _indices(query_request_indices, torch.int64)
    item_requests = _indices(item_request_indices, torch.int64)
    batch_tensors = None
    if cache_indices is not None:
        batch_tensors = _build_gdn_mis_batch_tensors(
            cache_indices=cache_indices,
            query_requests=query_requests,
            item_requests=item_requests,
            num_requests=len(seq_lens),
            device=device,
        )
    return GDNMISMetadata(
        query_token_indices=_indices(query_token_indices, torch.int64),
        query_cu_seqlens=_cu_seqlens(query_seq_lens_cpu),
        query_seq_lens_cpu=query_seq_lens_cpu,
        query_request_indices=query_requests,
        item_token_indices=_indices(item_token_indices, torch.int64),
        item_cu_seqlens=_cu_seqlens(item_seq_lens_cpu),
        item_seq_lens_cpu=item_seq_lens_cpu,
        item_request_indices=item_requests,
        batch_tensors=batch_tensors,
    )


def validate_gdn_mis_backend(prefill_backend: LinearAttnKernelBackend) -> None:
    if not get_exec().features.enable_mis:
        return
    if not prefill_backend.is_triton():
        raise ValueError(
            "GDN multi-item scoring requires the Triton linear-attention prefill "
            "backend. Set --linear-attn-prefill-backend triton."
        )
    if get_memory().enable_page_major_kv_layout:
        raise ValueError("GDN multi-item scoring does not support page-major layout")


if is_cuda():
    from sglang.srt.layers.attention.mamba.causal_conv1d import (
        causal_conv1d_fn as causal_conv1d_fn_cuda,
    )

    causal_conv1d_fn = causal_conv1d_fn_cuda
elif is_npu():
    from sgl_kernel_npu.operators.attention.gdn import fused_gdn_gating
    from sgl_kernel_npu.operators.mamba import causal_conv1d_fn, causal_conv1d_update
elif is_cpu():
    from sgl_kernel.mamba import causal_conv1d_fn_cpu, causal_conv1d_update_cpu

    causal_conv1d_fn = causal_conv1d_fn_cpu
    causal_conv1d_update = causal_conv1d_update_cpu
    fused_gdn_gating = torch.ops.sgl_kernel.fused_gdn_gating_cpu
elif is_xpu():
    from sgl_kernel.mamba import causal_conv1d_fn_xpu

    from sglang.srt.layers.attention.linear.kernels.gdn_xpu import (
        causal_conv1d_update_xpu_dispatch,
    )

    causal_conv1d_fn = causal_conv1d_fn_xpu
    causal_conv1d_update = causal_conv1d_update_xpu_dispatch


def _validate_gdn_linear_attn_backends(
    backends: LinearAttnBackends,
    *,
    ssm_state_dtype: Optional[torch.dtype] = None,
) -> None:
    if (
        get_exec().deterministic.enable_deterministic_inference
        and backends.prefill.is_flashinfer()
    ):
        raise ValueError(
            "FlashInfer GDN prefill is not supported with "
            "--enable-deterministic-inference. Use "
            "--linear-attn-prefill-backend triton."
        )
    if (
        get_exec().deterministic.enable_deterministic_inference
        and backends.prefill.is_flydsl()
    ):
        raise ValueError(
            "FlyDSL GDN prefill is not supported with "
            "--enable-deterministic-inference. Use "
            "--linear-attn-prefill-backend triton."
        )
    # CuTe DSL GDN prefill emits per-chunk entering states `h` in activation
    # dtype (bf16), so caching `h` into a float32 Mamba pool drops the low
    # mantissa bits kept by uninterrupted recurrence and breaks prefix-hit
    # determinism under --enable-deterministic-inference
    if (
        get_exec().deterministic.enable_deterministic_inference
        and backends.prefill.is_cutedsl()
        and get_exec().mamba.enable_mamba_extra_buffer
        and ssm_state_dtype == torch.float32
    ):
        raise ValueError(
            "CuTe DSL GDN prefill with --enable-deterministic-inference and "
            "Mamba radix-cache tracking does not support float32 SSM state "
            "because CuTe DSL emits bf16 chunk-boundary states. Use "
            "--linear-attn-prefill-backend triton, --mamba-ssm-dtype bfloat16, "
            "--mamba-radix-cache-strategy no_buffer, or --disable-radix-cache."
        )


def _validate_gdn_target_verify_layout(model_runner: ModelRunner) -> None:
    """Compact verify packs per-request verify lengths into one token list,
    but GDN target verify views a dense [batch, draft tokens] window from the
    conv on. Cap-accept verifies the dense window and only trims acceptance."""
    if model_runner.is_draft_worker:
        return
    if not model_runner.spec_algorithm.supports_ragged_verify():
        return
    if ragged_verify_compact_enabled():
        raise ValueError(
            "SGLANG_RAGGED_VERIFY_MODE=compact is not supported on GDN models: "
            "GDN target verify views a dense [batch, draft tokens] window. Use "
            "SGLANG_RAGGED_VERIFY_MODE=static or cap-accept."
        )


def use_track_state_snapshot(kernel: LinearAttnKernelBase) -> bool:
    """Take prefix-cache checkpoints from the kernel's fp32 snapshot. It costs an fp32
    buffer per tracked request in every GDN layer, so only batch-invariant mode uses it:
    checkpoints rounded to bf16 change the results after a prefix-cache hit."""
    return kernel.supports_track_state_snapshot and is_batch_invariant_mode_enabled()


class GDNKernelDispatcher:
    """Dispatches GDN kernel calls to the appropriate backend per mode."""

    def __init__(
        self,
        decode_backend: LinearAttnKernelBackend,
        prefill_backend: LinearAttnKernelBackend,
        verify_backend: LinearAttnKernelBackend,
        *,
        round_beta_to_input_dtype: bool = False,
        ssm_state_dtype: Optional[torch.dtype] = None,
    ):
        """Build the resolved kernels, rejecting one this device cannot run."""
        triton_kernel = TritonGDNKernel(
            round_beta_to_input_dtype=round_beta_to_input_dtype
        )
        self.tree_verify_kernel = triton_kernel
        xpu_kernel = None
        if any(
            backend.is_intel_xpu()
            for backend in (decode_backend, prefill_backend, verify_backend)
        ):
            if not is_xpu():
                raise ValueError("--linear-attn-backend intel_xpu requires Intel XPU")
            from sglang.srt.layers.attention.linear.kernels.gdn_xpu import XpuGDNKernel

            xpu_kernel = XpuGDNKernel()

        cpu_kernel = None
        if any(
            backend.is_intel_amx()
            for backend in (decode_backend, prefill_backend, verify_backend)
        ):
            if not is_cpu():
                raise ValueError("--linear-attn-backend intel_amx requires CPU")
            from sglang.srt.layers.attention.linear.kernels.gdn_cpu import CpuGDNKernel

            cpu_kernel = CpuGDNKernel()

        cutedsl_kernel = None
        flashinfer_kernel = None
        if decode_backend.is_triton():
            self.decode_kernel = triton_kernel
        elif decode_backend.is_intel_xpu():
            self.decode_kernel = xpu_kernel
        elif decode_backend.is_intel_amx():
            self.decode_kernel = cpu_kernel
        elif decode_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("GDN CuTe DSL backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
                CuteDSLGDNKernel,
            )

            cutedsl_kernel = CuteDSLGDNKernel()
            self.decode_kernel = cutedsl_kernel
        elif decode_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                FlashInferGDNKernel,
            )

            flashinfer_kernel = FlashInferGDNKernel()
            self.decode_kernel = flashinfer_kernel
        elif decode_backend.is_helion():
            raise ValueError(
                "The Helion linear-attention backend supports KDA only, not GDN."
            )
        else:
            raise ValueError(f"Unsupported GDN decode backend: {decode_backend}")

        if prefill_backend.is_triton():
            self.extend_kernel = triton_kernel
            # The fused gfx1250 chain's Gluon kernels need the tensor-data-mover API of
            # recent Triton (async_load_fused); older builds keep the Triton extend.
            has_tdm = False
            if is_gfx1250_supported():
                try:
                    from triton.experimental.gluon import language as gl

                    has_tdm = hasattr(gl.amd.gfx1250.tdm, "async_load_fused")
                except (ImportError, AttributeError):
                    pass
            if has_tdm:
                from sglang.srt.layers.attention.linear.kernels.gdn_gfx1250 import (
                    Gfx1250GDNKernel,
                )

                self.extend_kernel = Gfx1250GDNKernel(
                    round_beta_to_input_dtype=round_beta_to_input_dtype
                )
        elif prefill_backend.is_intel_xpu():
            self.extend_kernel = xpu_kernel
        elif prefill_backend.is_intel_amx():
            self.extend_kernel = cpu_kernel
        elif prefill_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("GDN CuTe DSL backend requires CUDA")
            # Reuse the CuteDSL kernel if already created for decode
            if cutedsl_kernel is None:
                from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
                    CuteDSLGDNKernel,
                )

                cutedsl_kernel = CuteDSLGDNKernel()
            if not cutedsl_kernel.supports_prefill:
                raise ValueError(
                    "CuTe DSL GDN prefill requires SM10x; the resolved prefill "
                    "backend should have been triton on this GPU."
                )
            self.extend_kernel = cutedsl_kernel
        elif prefill_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            # Reuse the FlashInfer kernel if already created for decode
            if flashinfer_kernel is None:
                from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                    FlashInferGDNKernel,
                )

                flashinfer_kernel = FlashInferGDNKernel()
            self.extend_kernel = flashinfer_kernel
        elif prefill_backend.is_flydsl():
            if not _use_aiter or not is_gfx95_supported():
                raise ValueError(
                    "The FlyDSL GDN prefill backend requires AMD gfx95 and "
                    "SGLANG_USE_AITER=1"
                )
            self.extend_kernel = create_flydsl_gdn_kernel(ssm_state_dtype)
        elif prefill_backend.is_helion():
            raise ValueError(
                "The Helion linear-attention backend supports KDA only, not GDN."
            )
        else:
            raise ValueError(f"Unsupported GDN prefill backend: {prefill_backend}")

        self.verify_kernel_is_aiter = False
        self.verify_conv_update = causal_conv1d_update
        if verify_backend.is_triton():
            self.verify_kernel = triton_kernel
            self.verify_kernel_is_flashinfer = False
        elif verify_backend.is_intel_xpu():
            self.verify_kernel = xpu_kernel
            self.tree_verify_kernel = xpu_kernel
            self.verify_kernel_is_flashinfer = False
        elif verify_backend.is_intel_amx():
            self.verify_kernel = cpu_kernel
            self.tree_verify_kernel = cpu_kernel
            self.verify_kernel_is_flashinfer = False
        elif verify_backend.is_aiter():
            if not use_aiter():
                raise ValueError(
                    "--linear-attn-verify-backend aiter requires ROCm with "
                    "SGLANG_USE_AITER=1"
                )
            from aiter.ops.flydsl.causal_conv1d_update_kernels import (
                causal_conv1d_update_sglang_flydsl,
            )

            from sglang.srt.layers.attention.linear.kernels.gdn_aiter import (
                AiterGDNKernel,
            )

            self.verify_kernel = AiterGDNKernel()
            self.verify_kernel_is_flashinfer = False
            self.verify_kernel_is_aiter = True
            self.verify_conv_update = causal_conv1d_update_sglang_flydsl
        elif verify_backend.is_flashinfer():
            # Verify reuses the decode or prefill FlashInfer kernel.
            if (
                flashinfer_kernel is None
                or not flashinfer_kernel.supports_target_verify
            ):
                raise ValueError(
                    "FlashInfer GDN verify needs a FlashInfer GDN decode or "
                    "prefill kernel on SM90 or SM100; the resolved verify "
                    "backend should have been triton here."
                )
            self.verify_kernel = flashinfer_kernel
            self.verify_kernel_is_flashinfer = True
        else:
            raise ValueError(f"Unsupported GDN verify backend: {verify_backend}")

        self.supports_packed_decode = getattr(
            self.decode_kernel, "supports_packed_decode", False
        )

        rank0_log(
            f"GDN kernel dispatcher: decode={self.decode_kernel.__class__.__name__}, "
            f"extend={self.extend_kernel.__class__.__name__}, "
            f"verify={self.verify_kernel.__class__.__name__} "
            f"packed_decode={self.supports_packed_decode}"
        )

    @property
    def extend_uses_state_checkpoints(self) -> bool:
        return self.extend_kernel.uses_state_checkpoints

    @property
    def extend_honors_slot_pitch(self) -> bool:
        return self.extend_kernel.extend_honors_slot_pitch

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
        """Attempt packed decode. Returns output tensor or None if
        the decode kernel does not support packed decode."""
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
        **kwargs,
    ) -> torch.Tensor:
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
        **kwargs,
    ) -> tuple:
        return self.extend_kernel.extend(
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
        **kwargs,
    ) -> torch.Tensor:
        verify_kernel = self._get_target_verify_kernel(
            kwargs.get("retrieve_parent_token")
        )
        return verify_kernel.target_verify(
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
            **kwargs,
        )

    def target_verify_supports_strided_qkv(
        self, retrieve_parent_token: Optional[torch.Tensor]
    ) -> bool:
        verify_kernel = self._get_target_verify_kernel(retrieve_parent_token)
        return (
            getattr(verify_kernel, "supports_strided_target_verify_qkv", False) is True
        )

    def _get_target_verify_kernel(self, retrieve_parent_token: Optional[torch.Tensor]):
        # Tree drafts use Triton even when linear MTP verification uses FlashInfer.
        return (
            self.tree_verify_kernel
            if retrieve_parent_token is not None
            else self.verify_kernel
        )


class GDNAttnBackend(MambaAttnBackendBase):
    """Attention backend for GDN (Gated Delta Network) linear attention."""

    supports_request_scratch: bool = True
    supports_retained_recurrent_state: bool = True
    # TritonGDNKernel binds the XPU kernels on XPU.
    request_scratch_refused_on_xpu: bool = True

    def _arena_verify_indices(
        self,
        layer_id: int,
        cache_indices: torch.Tensor,
        scratch_rows: torch.Tensor,
        draft_token_num: int,
    ) -> Optional[ArenaVerifyIndices]:
        """This layer's slots for FlashInfer verify through the arena view, from
        one build per forward that every layer shares (None off that path)."""
        if not (
            self.kernel_dispatcher.verify_kernel_is_flashinfer
            and self.state_pool.verify_scratch_by_request_unit
        ):
            return None
        metadata = self.forward_metadata
        state = self.state_layer(layer_id)
        if metadata.arena_verify_indices is None:
            cache = state.view.mamba_cache
            batch_size = metadata.query_start_loc.shape[0] - 1
            metadata.arena_verify_indices = arena_verify_indices(
                cache.temporal,
                cache.intermediate_ssm,
                cache_indices[:batch_size],
                scratch_rows[:batch_size],
                draft_token_num,
                ADDRESS_GRANULE_BYTES,
            )
        return metadata.arena_verify_indices.layer(state.view_layer_id)

    def _capture_decode_state(self, forward_batch: ForwardBatch) -> bool:
        return (
            forward_batch.forward_mode.is_decode()
            and forward_batch.spec_info is None
            and self._fused_state_indices_ok
            and self._state_ids.read_v2p is not None
            and self.replayssm_write_pos_list is None
            and not self.request_rows_list
            and not self.request_units_list
            and not _validate_mamba_replay_state_indices
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        # Warmup and capture share one metadata object: drop the previous run's
        # build so the capture records its own.
        super().init_forward_metadata_in_graph(forward_batch)
        if self._capture_decode_state(forward_batch):
            metadata = self.forward_metadata
            unified_decode_state_indices(
                req_pool_indices=forward_batch.req_pool_indices,
                mamba_index_mapping=self.req_to_token_pool.req_index_to_mamba_index_mapping,
                v2p=self._state_ids.read_v2p,
                track_indices=forward_batch.mamba_track_indices,
                out_state_indices=metadata.mamba_cache_indices,
                out_track_indices=metadata.mamba_track_indices,
                query_start_loc=metadata.query_start_loc,
            )
        if self.forward_metadata is not None:
            self.forward_metadata.arena_verify_indices = None

    def request_scratch_verify_kernels(self) -> dict:
        dispatcher = self.kernel_dispatcher
        return {
            "verify": dispatcher.verify_kernel,
            "tree verify": dispatcher.tree_verify_kernel,
        }

    needs_cpu_seq_lens: bool = False
    supports_mis: bool = True
    requires_contiguous_prefill_state: bool = True
    kernel_prefill_metadata = None
    _kernel_dispatcher_cls = GDNKernelDispatcher
    replayssm_dispatcher = GDNReplaySSMDispatcher
    _replayssm_verify_cuda: bool = False

    # Set while a breakable prefill CUDA graph captures or replays a bucket:
    # forward_extend then runs the graph-safe chain on these static tables.
    prefill_graph_metadata: Optional[GDNPrefillGraphMetadata] = None

    def _create_kernel_dispatcher(self, backends):
        self._round_beta_to_input_dtype = (
            not is_cpu()
            and not is_npu()
            and backends.decode.is_triton()
            and getattr(
                self._model_runner.model_config.hf_config,
                "gdn_round_beta_to_input_dtype",
                False,
            )
        )
        return self._kernel_dispatcher_cls(
            backends.decode,
            backends.prefill,
            backends.verify,
            round_beta_to_input_dtype=self._round_beta_to_input_dtype,
            ssm_state_dtype=self.state_pool.mamba_cache.temporal.dtype,
        )

    def __init__(self, model_runner: ModelRunner):
        backends = bound_linear_attn_backends()
        _validate_gdn_target_verify_layout(model_runner)
        super().__init__(model_runner)
        _validate_gdn_linear_attn_backends(
            backends, ssm_state_dtype=self.state_pool.mamba_cache.temporal.dtype
        )
        self.enable_mis = get_exec().features.enable_mis
        self.mis_metadata: Optional[GDNMISMetadata] = None
        self.conv_states_shape = self.state_pool.mamba_cache.conv[0].shape
        if not is_cpu() and not is_npu():
            assert self.conv_states_shape[-1] < FLA_CHUNK_SIZE, (
                f"{self.conv_states_shape[-1]=} should be less than {FLA_CHUNK_SIZE}"
            )

        self._replayssm_verify_num_stages = (
            envs.SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES.get()
        )
        validate_gdn_mis_backend(backends.prefill)
        self.linear_attn_backends = backends
        self.kernel_dispatcher = self._create_kernel_dispatcher(backends)
        # Sized past the pool for attn_tp-padded warmup/MLP-sync batches (see helper).
        self.verify_intermediate_state_indices = (
            build_verify_intermediate_state_indices(
                self.req_to_token_pool.size,
                model_runner.device,
            )
        )
        self._use_strided_target_verify_qkv = False
        # Checked once at the first lossless verify (see
        # _assert_lossless_verify_kernel).
        self._lossless_kernel_checked = False
        # The kernel's KernelSpec admits SM100 and SM103 only; other GPUs keep Triton.
        self._replayssm_verify_cuda = (
            envs.SGLANG_ENABLE_GDN_REPLAYSSM_VERIFY_CUDA.get()
            and is_sm100_supported()
            and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
        )
        if self._replayssm_verify_cuda:
            from sglang.kernels.ops.attention.linear.gdn_replayssm_verify_cuda import (
                prewarm_gdn_replayssm_verify_cuda,
            )

            prewarm_gdn_replayssm_verify_cuda()
        # A prefill batch never holds more requests than the pool.
        self.prefill_graph_max_seqs = min(
            self.req_to_token_pool.size, envs.SGLANG_GDN_PREFILL_GRAPH_MAX_SEQS.get()
        )

    def _assert_lossless_verify_kernel(self):
        """Only the Triton verify kernel writes the (u, k, g) tuple ring.

        The pool allocates the ring only when the verify backend resolves to
        Triton (see KVCacheConfigurator._linear_lossless_verify_enabled). Any
        other verify kernel, e.g. FlashInfer's, takes ``**kwargs`` and would
        silently DROP the three tuple buffers: the ring stays zero, the replay
        commits a wrong state, and nothing fails. Fail here instead.

        Runs exactly once: this sits in forward_extend, i.e. once per GDN layer
        per verify step, so the isinstance must not stay on the hot path.
        """
        kernel = self.kernel_dispatcher.verify_kernel
        if not isinstance(kernel, TritonGDNKernel):
            raise RuntimeError(
                "The lossless GDN tuple verify requires the Triton GDN verify "
                f"kernel, but the dispatcher selected {type(kernel).__name__}."
            )
        self._lossless_kernel_checked = True

    def prewarm_flashinfer_extend(self, model: torch.nn.Module) -> None:
        """Compile every FlashInfer prefill variant serving can reach, for the
        model's linear-attention head geometry, before the first batch needs it."""
        from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
            FlashInferGDNKernel,
        )

        kernel = self.kernel_dispatcher.extend_kernel
        if not isinstance(kernel, FlashInferGDNKernel):
            return
        geometries = {
            (layer.num_q_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim)
            for layer in model.modules()
            if isinstance(layer, RadixLinearAttention)
        }
        # Only prefix-cache tracking asks the extend for state checkpoints.
        checkpoint_every_n_tokens = (
            mamba_cache_chunk_size()
            if get_exec().mamba.enable_mamba_extra_buffer
            else 0
        )
        tic = time.perf_counter()
        num_runs = sum(
            kernel.prewarm_extend(
                num_qk_heads=num_qk_heads,
                num_v_heads=num_v_heads,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                io_dtype=self._model_runner.dtype,
                pool_state_dtype=self.state_pool.mamba_cache.temporal.dtype,
                checkpoint_every_n_tokens=checkpoint_every_n_tokens,
                device=torch.device(self.device),
            )
            for num_qk_heads, num_v_heads, head_k_dim, head_v_dim in geometries
        )
        if num_runs:
            rank0_log(
                f"Prewarmed FlashInfer GDN prefill with {num_runs} runs in "
                f"{time.perf_counter() - tic:.1f} s."
            )

    def supports_prefill_graph_extend(self) -> bool:
        # Read here, not in __init__: the support check reads model_config.
        enabled = envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND
        return (
            (
                enabled.get()
                or (
                    not enabled.is_set()
                    and self.kernel_dispatcher.extend_kernel.prefers_prefill_graph
                )
            )
            # drafts keep their eager GDN extend; only the target's is captured
            and not self.is_draft_worker
            and self._prefill_graph_extend_supported()
        )

    def _prefill_graph_extend_supported(self) -> bool:
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            external_prefill_body,
            get_prefill_num_tokens_to_capture,
        )

        mamba_cache = self.state_pool.mamba_cache
        capture_tokens = get_exec().graph.cuda_graph_config.prefill.bs or []
        supported = (
            (is_cuda() or _is_hip)
            and not self.enable_mis
            # The track plan's h rows assume the delta-rule chunk size.
            and self.mamba_chunk_size == FLA_CHUNK_SIZE
            and all(conv.is_contiguous() for conv in mamba_cache.conv)
            and mamba_cache.temporal.is_contiguous()
        )
        if isinstance(self.kernel_dispatcher.extend_kernel, TritonGDNKernel):
            supported = supported and buckets_keep_chunk_o_block_size(
                get_prefill_num_tokens_to_capture(capture_tokens)
            )
        elif supported:
            # Another extend kernel is captured only inside an external body.
            body = external_prefill_body(self._model_runner.model)
            max_seqs = None if body is None else body.linear_prefill_graph_seqs(self)
            supported = max_seqs is not None
            if supported:
                self.prefill_graph_max_seqs = min(self.req_to_token_pool.size, max_seqs)
        rank0_log(
            "GDN prefill extend inside breakable prefill CUDA graphs: "
            + ("on" if supported else "unsupported here, layers keep breaking")
        )
        return supported

    def prefill_graph_extend_active(self) -> bool:
        return self.prefill_graph_metadata is not None

    def init_prefill_graph_metadata(
        self, forward_batch: ForwardBatch
    ) -> GDNPrefillGraphMetadata:
        cache_indices = self._prefill_graph_cache_indices(forward_batch)
        meta = GDNPrefillGraphMetadata.allocate(
            num_tokens=forward_batch.positions.shape[0],
            max_seqs_cap=self.prefill_graph_max_seqs,
            # Any replay of this bucket may carry prefix-cache snapshots (the
            # extra buffer is only on with the radix cache).
            track=get_exec().mamba.enable_mamba_extra_buffer,
            cache_index_dtype=cache_indices.dtype,
            device=self.device,
        )
        self._fill_prefill_graph_metadata(
            meta=meta, forward_batch=forward_batch, cache_indices=cache_indices
        )
        return meta

    def refresh_prefill_graph_metadata(
        self, meta: GDNPrefillGraphMetadata, forward_batch: ForwardBatch
    ) -> None:
        # A replay does not repeat the layers' own waits for a host load-back.
        self.token_to_kv_pool.layer_router.wait_for_part(STATE_PART)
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
        meta: GDNPrefillGraphMetadata,
        forward_batch: ForwardBatch,
        cache_indices: torch.Tensor,
    ) -> None:
        self._fold_pending_spec_ring(forward_batch)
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
            retained_recurrent_state=getattr(
                forward_batch, "retained_recurrent_state", None
            ),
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
        self._fold_decode_ring_before_extend(forward_batch)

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

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        # Graph replay must not reuse an eager batch's schedule.
        self.kernel_prefill_metadata = None
        if not in_capture:
            # A full prefill graph replays a mixed batch through this entry.
            self._fold_pending_spec_ring(forward_batch)
        if self._capture_decode_state(forward_batch):
            # Bind the same buffers at capture and replay. The in-graph node
            # refreshes their contents before any recurrent layer reads them.
            bs = forward_batch.batch_size
            self.forward_metadata = ForwardMetadata(
                query_start_loc=self.query_start_loc_list[bs - 1],
                mamba_cache_indices=self.state_indices_list[bs - 1],
                mamba_track_indices=self.mamba_track_indices_buf[:bs]
                if forward_batch.mamba_track_indices is not None
                else None,
            )
        else:
            super().init_forward_metadata_out_graph(
                forward_batch, in_capture=in_capture
            )
        if not in_capture:
            self._fold_decode_ring_before_extend(forward_batch)
        self._init_target_verify_qkv_routing(forward_batch)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        # An eager forward never runs on a graph bucket's tables.
        self.prefill_graph_metadata = None
        self._fold_pending_spec_ring(forward_batch)
        super().init_forward_metadata(forward_batch)
        self._fold_decode_ring_before_extend(forward_batch)
        self._init_target_verify_qkv_routing(forward_batch)
        self.mis_metadata = None
        self.kernel_prefill_metadata = None
        extend_kernel = self.kernel_dispatcher.extend_kernel
        # DP-attention padding can label a decode batch as extend; the linear
        # layers dispatch on the logical mode, so build no schedule for it.
        if (
            forward_batch.logical_forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
            and not forward_batch.forward_mode.is_mixed()
            and not forward_batch.eager_mixed_as_extend
            and forward_batch.extend_seq_lens_cpu is not None
        ):
            self.kernel_prefill_metadata = extend_kernel.build_prefill_metadata(
                forward_batch.extend_seq_lens_cpu,
                cu_seqlens=self.forward_metadata.query_start_loc,
            )
        if forward_batch.multi_item_delimiter_indices is not None:
            if not self.enable_mis:
                raise ValueError("GDN MIS metadata requires --enable-mis")
            self.mis_metadata = build_gdn_mis_metadata(
                forward_batch,
                cache_indices=self.forward_metadata.mamba_cache_indices,
            )
        if self.forward_metadata.has_mamba_track_mask:
            if getattr(self.forward_metadata, "mamba_track_mask_indices", None) is None:
                self.forward_metadata.mamba_track_mask_indices = (
                    forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
                )
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[
                    self.forward_metadata.mamba_track_mask_indices
                ]
            )
            # Pin GDN head dims before advertising packed checkpoints so
            # unsupported geometries keep FLA's per-chunk plan. Kernel unit
            # tests build this backend with __new__ or on a mock runner that
            # has no model; leave the dims unpinned so the test's checkpoint
            # override decides.
            extend_kernel = self.kernel_dispatcher.extend_kernel
            model = getattr(getattr(self, "_model_runner", None), "model", None)
            if (
                model is not None
                and isinstance(extend_kernel, TritonGDNKernel)
                and getattr(extend_kernel, "_opt_gdn_head_k", None) is None
            ):
                from sglang.srt.layers.radix_linear_attention import (
                    RadixLinearAttention,
                )

                for module in model.modules():
                    if isinstance(module, RadixLinearAttention):
                        extend_kernel._opt_gdn_head_k = int(module.head_k_dim)
                        extend_kernel._opt_gdn_head_v = int(module.head_v_dim)
                        break
            if self.kernel_dispatcher.extend_uses_state_checkpoints:
                from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                    maybe_build_flashinfer_checkpoint_plan,
                )

                maybe_build_flashinfer_checkpoint_plan(
                    forward_batch,
                    self.forward_metadata,
                    self.device,
                    use_host_metadata=self._has_cpu_prefill_track_metadata(
                        forward_batch
                    ),
                )
        self._init_prefill_conv_block_table(forward_batch)

    def _fold_pending_spec_ring(self, forward_batch: ForwardBatch) -> None:
        """Fold the batch rows' committed spec-ring history into `temporal` before
        an extend, which reads `temporal` alone: a lazy verify commit leaves the
        accepted tokens of a mixed step's decode tails, or of a streaming session's
        last turn, in the ring. A mixed batch can carry the EXTEND label here, so
        every row is folded; rows without history, such as new prefills, are left
        unchanged."""
        mode = forward_batch.forward_mode
        if not mode.is_extend() or mode.is_target_verify():
            return
        pool = self.state_pool
        if (
            pool is None
            or pool.replayssm_cache_base is None
            or pool.replayssm_spec_fold
            or pool.replayssm_is_kda
            # The cursors exist under the spec-ring flag even without spec decoding.
            or not isinstance(pool.mamba_cache, MambaPool.SpeculativeState)
        ):
            return
        # DFlash and DSpark fold every commit.
        if self.is_draft_worker or self._model_runner.spec_algorithm.is_dflash_family():
            return
        # Only mixed chunking and streaming sessions bring a row with ring history
        # into an extend. Without them, and without MLP-sync padding relabeling
        # batches across ranks, every extend row is a fresh prefill. A feature
        # that reuses decoded rows in an extend must be added here.
        if (
            not get_schedule().enable_mixed_chunk
            and not get_serving().enable_streaming_session
            and not require_mlp_sync()
        ):
            return
        from sglang.srt.speculative.spec_utils import gdn_ring_commit_leaves_history

        spec_state = pool.get_speculative_mamba2_params_all_layers()
        if not gdn_ring_commit_leaves_history(spec_state):
            return
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
            fold_gdn_replayssm_pending,
        )

        rows = forward_batch.req_pool_indices
        # Padding rows carry the reserved row 0, which never holds ring history.
        real_bs = forward_batch._original_batch_size
        if real_bs is not None:
            rows = rows[:real_bs]
        # An idle DP rank presents a padded extend with no real rows.
        if rows.numel() == 0:
            return
        fold_gdn_replayssm_pending(
            spec_state=spec_state,
            write_pos=pool.replayssm_spec_write_pos,
            cache_base=pool.replayssm_cache_base,
            is_flush=pool.replayssm_is_flush,
            state_batch_indices=self._translate_mamba_indices(
                self.req_to_token_pool.get_mamba_indices(rows)
            ),
            replay_indices=self._request_ids.ids(rows).to(torch.int32),
            commit_circular=self.replayssm_dispatcher.commit_circular,
        )

    def _fold_decode_ring_before_extend(self, forward_batch: ForwardBatch) -> None:
        # Decode and verify graph replay views lack logical_forward_mode.
        if forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
            return
        if not self._replayssm_enabled():
            return
        pool = self.state_pool
        if pool.replayssm_is_kda or pool.linear_replayssm_cache_len == 1:
            return
        # Eager relabels MIXED as EXTEND. A DP-padded decode still runs the
        # decode kernel and has already advanced its cursor.
        mode = forward_batch.logical_forward_mode
        if not (
            mode.is_mixed()
            or (mode == ForwardMode.EXTEND and forward_batch.eager_mixed_as_extend)
        ):
            return

        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold import (
            commit_gdn_replayssm_fold_all_layers,
        )

        # Extend consumes temporal alone. Snapshot the pending counts once
        # for all layers, using the translated physical slots, before it runs.
        cache = pool.mamba_cache
        slots = self.forward_metadata.mamba_cache_indices[: forward_batch.batch_size]
        tail = (forward_batch.extend_seq_lens == 1) & (
            forward_batch.extend_prefix_lens > 0
        )
        slots = torch.where(tail, slots, 0)
        commit_gdn_replayssm_fold_all_layers(
            checkpoint_state=cache.temporal,
            rawv_cache=cache.replayssm_d,
            rawk_cache=cache.replayssm_k,
            g_cache=cache.replayssm_g,
            beta_cache=None,
            ssm_state_indices=slots,
            accept_lens=pool.replayssm_write_pos[slots.clamp_min(0)],
            max_cache_len=pool.linear_replayssm_cache_len,
            num_k_heads=cache.replayssm_k.shape[2],
            null_block_id=0,
            decode_write_pos=pool.replayssm_write_pos,
        )

    def _init_prefill_conv_block_table(self, forward_batch: ForwardBatch) -> None:
        metadata = self.forward_metadata
        metadata.conv_block_table = None
        if (
            not is_cuda()
            or forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED)
            or self.mis_metadata is not None
            or forward_batch.tbo_parent_token_range is not None
        ):
            return
        seq_lens = forward_batch.extend_seq_lens_cpu
        if seq_lens is None or len(seq_lens) != metadata.query_start_loc.numel() - 1:
            return
        block_counts = [
            (length + CAUSAL_CONV1D_FWD_BLOCK_M - 1) // CAUSAL_CONV1D_FWD_BLOCK_M
            for length in seq_lens
        ]
        # Amortize table construction only when most of the rectangular grid
        # would be empty: a 4x ratio means over 75% of its blocks do no work.
        # This conservative crossover avoids charging mildly ragged batches
        # for the host table and H2D copy, measured at ~280 us per forward.
        if not block_counts or len(block_counts) * max(block_counts) <= 4 * sum(
            block_counts
        ):
            return

        # Build once per forward for all GDN layers. A rectangular launch on a
        # mixed batch otherwise schedules every decode row for the longest prefill.
        pairs = [
            (seq, block)
            for seq, count in enumerate(block_counts)
            for block in range(count)
        ]
        metadata.conv_block_table = torch.tensor(
            pairs, dtype=torch.int32, device="cpu", pin_memory=is_pin_memory_available()
        ).to(self.device, non_blocking=True)

    def _init_target_verify_qkv_routing(self, forward_batch: ForwardBatch) -> None:
        # CUDA-graph metadata leaves mode and draft count at their defaults.
        if not forward_batch.forward_mode.is_target_verify():
            self._use_strided_target_verify_qkv = False
            return

        metadata = self.forward_metadata
        mamba_pool = self.state_pool
        mamba_cache = mamba_pool.mamba_cache
        is_gdn_replayssm = not mamba_pool.replayssm_is_kda
        use_replayssm_fold = (
            mamba_cache.replayssm_rawv is not None
            and mamba_pool.replayssm_spec_fold
            and is_gdn_replayssm
        )
        use_replayssm_spec = (
            mamba_cache.replayssm_d is not None
            and mamba_pool.replayssm_cache_base is not None
            and is_gdn_replayssm
        )
        self._use_strided_target_verify_qkv = self._target_verify_supports_strided_qkv(
            retrieve_parent_token=metadata.retrieve_parent_token,
            use_replayssm_fold=use_replayssm_fold,
            use_replayssm_spec=use_replayssm_spec,
            ssm_dtype=mamba_cache.temporal.dtype,
            draft_token_num=forward_batch.spec_info.draft_token_num,
        )

    def _replayssm_fold_uses_cutedsl(
        self, ssm_dtype: torch.dtype, draft_token_num: int
    ) -> bool:
        return (
            self.kernel_dispatcher.verify_kernel_is_flashinfer
            and ssm_dtype == torch.bfloat16
            and draft_token_num >= 3
        )

    def _target_verify_supports_strided_qkv(
        self,
        *,
        retrieve_parent_token: Optional[torch.Tensor],
        use_replayssm_fold: bool,
        use_replayssm_spec: bool,
        ssm_dtype: torch.dtype,
        draft_token_num: int,
    ) -> bool:
        # ReplaySSM Triton routes accept strides; the CuTeDSL fold does not.
        if use_replayssm_fold:
            return not self._replayssm_fold_uses_cutedsl(ssm_dtype, draft_token_num)
        if use_replayssm_spec:
            return True
        return self.kernel_dispatcher.target_verify_supports_strided_qkv(
            retrieve_parent_token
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
        global _fused_decode_proj_conv_fallback_logged
        global _fused_decode_proj_conv_logged
        global _fused_decode_proj_conv_layers_logged
        global _fused_decode_real_tensor_verified_layers

        if _is_hip and isinstance(mixed_qkv, torch.Tensor) and mixed_qkv.shape[0] == 0:
            return mixed_qkv.new_zeros((1, 0, layer.num_v_heads, layer.head_v_dim))

        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices
        # GDN ReplaySSM (slice 1a): per-layer ring slices + the once-per-forward
        # per-row write cursor. All None unless --enable-linear-replayssm, so the
        # legacy dispatch below is byte-identical when the flag is off.
        replayssm_write_pos = self.forward_metadata.replayssm_write_pos
        # GDN ReplaySSM (slice 2b): per-row force-flush at radix track
        # boundaries (None unless --enable-linear-replayssm). When present the
        # kernel folds the ring into temporal[slot] on the snapshot steps.
        replayssm_force_flush = self.forward_metadata.replayssm_force_flush
        replayssm_d = layer_cache.replayssm_d
        replayssm_k = layer_cache.replayssm_k
        replayssm_g = layer_cache.replayssm_g

        return_z = False
        conv_already_applied = False
        if isinstance(mixed_qkv, tuple):
            if len(mixed_qkv) != 2:
                raise ValueError(
                    "Fused GDN decode projection input must be "
                    "(projected_qkvz, projected_ba)"
                )
            projected_qkvz, projected_ba = mixed_qkv
            eligible, eligibility_reason = (
                can_use_fused_qkvzba_causal_conv1d_update_contiguous(
                    projected_qkvz,
                    projected_ba,
                    conv_states,
                    layer.conv_weights,
                    layer.bias,
                    activation=layer.activation,
                )
            )
            if eligible:
                qkv_dim = layer.q_dim + layer.k_dim + layer.v_dim
                fused_backend = "triton_direct_oracle_exact"
                if not _fused_decode_proj_conv_logged:
                    rank0_log("Using fused GDN decode QKVZ/BA unpack + indexed Conv1D.")
                    _fused_decode_proj_conv_logged = True
                if (
                    _fused_decode_log_layer_hits or _fused_decode_verify_real_tensors
                ) and layer.layer_id not in _fused_decode_proj_conv_layers_logged:
                    rank0_log(
                        "GDN_FUSED_DECODE_BACKEND "
                        f"layer_id={layer.layer_id} backend={fused_backend} "
                        f"batch={projected_qkvz.shape[0]} "
                        f"qkv_dim={qkv_dim} state_shape={tuple(conv_states.shape)} "
                        f"state_indices_dtype={cache_indices.dtype}"
                    )
                    _fused_decode_proj_conv_layers_logged.add(layer.layer_id)

                # Compare real activations against the direct-Triton update on a
                # compact state copy, leaving the live cache to the candidate.
                verify_real_tensors = (
                    _fused_decode_verify_real_tensors
                    and layer.layer_id not in _fused_decode_real_tensor_verified_layers
                )
                if verify_real_tensors:
                    if bool(torch.any(cache_indices < 0).item()):
                        raise AssertionError(
                            "Real-tensor GDN fusion verification requires "
                            "non-padding cache indices"
                        )
                    ref_indices = torch.arange(
                        cache_indices.numel(),
                        device=cache_indices.device,
                        dtype=torch.int32,
                    )
                    ref_state = torch.index_select(
                        conv_states, 0, cache_indices.to(torch.int64)
                    )
                    ref_mixed_qkv, ref_z, ref_b, ref_a = (
                        fused_qkvzba_split_reshape_cat_contiguous(
                            projected_qkvz,
                            projected_ba,
                            layer.num_q_heads,
                            layer.num_v_heads,
                            layer.head_q_dim,
                            layer.head_v_dim,
                        )
                    )
                    ref_mixed_qkv = causal_conv1d_update(
                        ref_mixed_qkv,
                        ref_state,
                        layer.conv_weights,
                        layer.bias,
                        layer.activation,
                        conv_state_indices=ref_indices,
                    )

                fused_update = (
                    fused_qkvzba_causal_conv1d_update_contiguous_op
                    if torch.compiler.is_compiling()
                    else fused_qkvzba_causal_conv1d_update_contiguous
                )
                mixed_qkv, z, b, a = fused_update(
                    projected_qkvz,
                    projected_ba,
                    conv_states,
                    layer.conv_weights,
                    layer.bias,
                    cache_indices,
                    qkv_dim=qkv_dim,
                    v_dim=layer.v_dim,
                    num_v_heads=layer.num_v_heads,
                    head_v_dim=layer.head_v_dim,
                    activation=layer.activation,
                )
                if verify_real_tensors:
                    candidate_state = torch.index_select(
                        conv_states, 0, cache_indices.to(torch.int64)
                    )
                    named_pairs = (
                        ("qkv", mixed_qkv, ref_mixed_qkv),
                        ("z", z, ref_z),
                        ("b", b, ref_b),
                        ("a", a, ref_a),
                        ("state", candidate_state, ref_state),
                    )
                    report = []
                    mismatch = False
                    for tensor_name, candidate, reference in named_pairs:
                        diff = (candidate.float() - reference.float()).abs()
                        nonzero = int(torch.count_nonzero(diff).item())
                        mismatch |= nonzero != 0
                        report.append(
                            f"{tensor_name}_nonzero={nonzero}/"
                            f"{diff.numel()} {tensor_name}_max="
                            f"{diff.max().item()}"
                        )
                    rank0_log(
                        "GDN_FUSED_REAL_TENSOR_PARITY "
                        f"layer_id={layer.layer_id} backend={fused_backend} "
                        + " ".join(report)
                    )
                    _fused_decode_real_tensor_verified_layers.add(layer.layer_id)
                    if mismatch:
                        raise AssertionError(
                            "GDN fused real-tensor parity failed at "
                            f"layer_id={layer.layer_id}; " + " ".join(report)
                        )
                conv_already_applied = True
            else:
                if not _fused_decode_proj_conv_fallback_logged:
                    rank0_log(
                        "Falling back from fused GDN decode projection/Conv1D: "
                        f"{eligibility_reason}"
                    )
                    _fused_decode_proj_conv_fallback_logged = True
                mixed_qkv, z, b, a = fused_qkvzba_split_reshape_cat_contiguous(
                    projected_qkvz,
                    projected_ba,
                    layer.num_q_heads,
                    layer.num_v_heads,
                    layer.head_q_dim,
                    layer.head_v_dim,
                )
            return_z = True
        else:
            assert isinstance(mixed_qkv, torch.Tensor)

        if not conv_already_applied:
            mixed_qkv = causal_conv1d_update(
                mixed_qkv,
                conv_states,
                layer.conv_weights,
                layer.bias,
                layer.activation,
                conv_state_indices=cache_indices,
            )

        # Skip split + reshape + separate gating kernel by consuming
        # the packed mixed_qkv directly in a single fused Triton kernel.
        if self.kernel_dispatcher.supports_packed_decode:
            core_attn_out = self.kernel_dispatcher.packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
                replayssm_d=replayssm_d,
                replayssm_k=replayssm_k,
                replayssm_g=replayssm_g,
                replayssm_write_pos=replayssm_write_pos,
                replayssm_force_flush=replayssm_force_flush,
            )
            self.track_mamba_state_decode(
                forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
            )
            return (core_attn_out, z) if return_z else core_attn_out

        query, key, value = torch.split(
            mixed_qkv,
            [layer.q_dim, layer.k_dim, layer.v_dim],
            dim=-1,
        )
        # Reshape from [bs, h*d] to [1, bs, h, d]
        bs = forward_batch.batch_size
        query = query.view(1, bs, layer.num_q_heads, layer.head_q_dim)
        key = key.view(1, bs, layer.num_k_heads, layer.head_k_dim)
        value = value.view(1, bs, layer.num_v_heads, layer.head_v_dim)

        core_attn_out = self.kernel_dispatcher.decode(
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
        )

        self.track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
        )

        return (core_attn_out, z) if return_z else core_attn_out

    def _prefill_kernels_follow_slot_pitch(self, ssm_states: torch.Tensor) -> bool:
        # The Triton conv takes any conv-state strides; the extend kernel declares
        # whether it steps slots by the pool's stride, given packed slot contents.
        return (
            (is_cuda() or _is_hip)
            and self.kernel_dispatcher.extend_honors_slot_pitch
            and ssm_states[0].is_contiguous()
        )

    def _prefill_state_staging(self) -> PoolStaging:
        metadata = self.forward_metadata
        if metadata.prefill_state_staging is None:
            metadata.prefill_state_staging = PoolStaging.from_indices(
                metadata.mamba_cache_indices
            )
        return metadata.prefill_state_staging

    def _convolve_prefill(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
        cache_indices: torch.Tensor,
    ) -> torch.Tensor:
        block_table = self.forward_metadata.conv_block_table
        conv_kwargs = {"block_table": block_table} if block_table is not None else {}
        # The compiled CUDA conv assumes packed slots; Triton follows the strides.
        conv_fn = (
            causal_conv1d_fn_triton
            if not conv_states.is_contiguous() and not is_cpu()
            else causal_conv1d_fn
        )
        has_initial_state = forward_batch.extend_prefix_lens > 0
        retained = getattr(forward_batch, "retained_recurrent_state", None)
        if retained is not None:
            has_initial_state = has_initial_state | retained
        return conv_fn(
            mixed_qkv.transpose(0, 1),
            layer.conv_weights,
            layer.bias,
            activation=layer.activation,
            conv_states=conv_states,
            has_initial_state=has_initial_state,
            cache_indices=cache_indices,
            query_start_loc=self.forward_metadata.query_start_loc,
            seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            **conv_kwargs,
        ).transpose(0, 1)[: mixed_qkv.shape[0]]

    @staticmethod
    def _prefill_gates(
        layer: RadixLinearAttention, a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)

    @staticmethod
    def _split_prefill_qkv(
        layer: RadixLinearAttention, mixed_qkv: torch.Tensor, use_fused: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """CUDA graph prefill always allows the fused split for supported widths."""
        if (
            use_fused
            and layer.q_dim + layer.k_dim + layer.v_dim <= MAX_FUSED_QKV_SPLIT_DIM
        ):
            return fused_qkv_split_gdn_prefill(
                mixed_qkv,
                layer.num_q_heads,
                layer.num_k_heads,
                layer.num_v_heads,
                layer.head_q_dim,
                layer.head_k_dim,
                layer.head_v_dim,
            )
        seq_len = mixed_qkv.shape[0]
        query, key, value = torch.split(
            mixed_qkv, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1
        )
        return (
            query.view(1, seq_len, layer.num_q_heads, layer.head_q_dim),
            key.view(1, seq_len, layer.num_k_heads, layer.head_k_dim),
            value.view(1, seq_len, layer.num_v_heads, layer.head_v_dim),
        )

    def _fused_prefill_prepare(
        self,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        strided_target_verify_qkv: bool,
    ) -> Optional[tuple[torch.Tensor, ...]]:
        """HIP only: (normalized q, normalized k, v, g, beta) from one launch, or None where
        the separate kernels run. Captured and eager extend must both take it: its Q/K
        norm sums in another order than l2norm_fwd, so mixing them changes the output."""
        if not _use_fused_prefill_prepare(
            layer,
            self.kernel_dispatcher.extend_kernel,
            own_prefill_gates=(
                type(self)._prefill_gates is not GDNAttnBackend._prefill_gates
            ),
            strided_target_verify_qkv=strided_target_verify_qkv,
        ):
            return None
        return fused_gdn_prefill_prepare(
            mixed_qkv,
            layer.A_log,
            a,
            b,
            layer.dt_bias,
            layer.num_k_heads,
            layer.num_v_heads,
            layer.head_k_dim,
            layer.head_v_dim,
        )

    def _forward_extend_in_graph(
        self,
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        output: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """forward_extend's plain-extend chain on a captured bucket's static
        tables, so every launch grid depends only on the bucket. Rows past the
        batch belong to no sequence; the extend leaves them zero. ``output``: where
        an extend that can write there puts its result."""
        if not isinstance(self.kernel_dispatcher.extend_kernel, TritonGDNKernel):
            raise RuntimeError("only an external prefill body captures this extend")
        meta = self.prefill_graph_metadata
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        if meta.track:
            # Snapshot the conv windows before the conv kernel updates the cache.
            gdn_track_conv_window(
                conv_pool=conv_states,
                x=mixed_qkv,
                track_mode=meta.track_mode,
                track_conv_start=meta.track_conv_start,
                track_dst=meta.track_dst,
                num_tokens=meta.num_logical_tokens,
            )
        mixed_qkv = causal_conv1d_fn_triton(
            mixed_qkv.transpose(0, 1),
            layer.conv_weights,
            layer.bias,
            conv_states=conv_states,
            query_start_loc=meta.cu_seqlens,
            seq_lens_cpu=None,
            cache_indices=meta.cache_indices,
            has_initial_state=meta.has_initial_state,
            activation=layer.activation,
            block_table=meta.conv_block_table,
        ).transpose(0, 1)
        prepared = None
        if is_hip() and not self.kernel_dispatcher.extend_kernel.defers_prefill_gates:
            prepared = self._fused_prefill_prepare(
                layer, mixed_qkv, a, b, strided_target_verify_qkv=False
            )
        if prepared is not None:
            query, key, value, g, beta = prepared
        else:
            query, key, value = self._split_prefill_qkv(layer, mixed_qkv)
            g = beta = None
            if not self.kernel_dispatcher.extend_kernel.defers_prefill_gates:
                g, beta = self._prefill_gates(layer, a, b)
        # As in eager forward_extend: a snapshot-capable kernel writes each tracked
        # row's FP32 chunk-boundary state, not the per-chunk states h.
        h_track = None
        if meta.track and use_track_state_snapshot(
            self.kernel_dispatcher.extend_kernel
        ):
            h_track = torch.empty(
                (meta.max_seqs, *ssm_states.shape[1:]),
                dtype=torch.float32,
                device=ssm_states.device,
            )
        core_attn_out, _, h = self.kernel_dispatcher.extend(
            q=query,
            k=key,
            v=value,
            g=g,
            beta=beta,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            output=output,
            ssm_states=ssm_states,
            cache_indices=meta.cache_indices,
            query_start_loc=meta.cu_seqlens,
            chunk_indices=meta.chunk_indices,
            chunk_offsets=meta.chunk_offsets,
            use_qk_l2norm_in_kernel=prepared is None,
            cu_seqlens_by_count=(meta.cu_single, meta.cu_several),
            track_state=h_track,
            needs_track_state=meta.track and h_track is None,
            track_chunk_idx=meta.track_chunk_idx if h_track is not None else None,
        )
        if h_track is not None:
            kda_track_ssm_state(
                ssm_pool=ssm_states,
                h_track=h_track,
                track_mode=meta.track_mode,
                track_dst=meta.track_dst,
                cache_indices=meta.cache_indices,
            )
        elif meta.track:
            gdn_track_ssm_state(
                ssm_pool=ssm_states,
                h=h,
                track_mode=meta.track_mode,
                track_h_row=meta.track_h_row,
                track_dst=meta.track_dst,
                cache_indices=meta.cache_indices,
            )
        return core_attn_out

    def _split_eager_qkv(self, layer, mixed_qkv):
        return self._split_prefill_qkv(
            layer,
            mixed_qkv,
            use_fused=(is_cuda() or is_hip() or is_xpu())
            and not self._use_strided_target_verify_qkv,
        )

    def _forward_prefill(
        self,
        layer,
        forward_batch,
        mixed_qkv,
        a,
        b,
        ssm_states,
        cache_indices,
        query_start_loc,
        **kwargs,
    ):
        """Run non-verify prefill; platform subclasses may override this path."""
        forward_metadata = self.forward_metadata
        prepared = None
        if is_hip() and not self.kernel_dispatcher.extend_kernel.defers_prefill_gates:
            prepared = self._fused_prefill_prepare(
                layer,
                mixed_qkv,
                a,
                b,
                strided_target_verify_qkv=self._use_strided_target_verify_qkv,
            )
        if prepared is not None:
            query, key, value, g, beta = prepared
        else:
            query, key, value = self._split_eager_qkv(layer, mixed_qkv)
            if self.kernel_dispatcher.extend_kernel.defers_prefill_gates:
                g = beta = None
            else:
                g, beta = self._prefill_gates(layer, a, b)
        needs_track_state = (
            forward_metadata.has_mamba_track_mask
            and forward_metadata.track_ssm_h_src is not None
            and forward_metadata.track_ssm_h_src.numel() > 0
        )
        h_track_buf = None
        if needs_track_state and use_track_state_snapshot(
            self.kernel_dispatcher.extend_kernel
        ):
            assert forward_metadata.track_chunk_idx is not None
            h_track_buf = torch.empty(
                (len(cache_indices), *ssm_states.shape[1:]),
                dtype=torch.float32,
                device=ssm_states.device,
            )
        result = self.kernel_dispatcher.extend(
            q=query,
            k=key,
            v=value,
            g=g,
            beta=beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            state_checkpoint_cu_starts=forward_metadata.state_checkpoint_cu_starts,
            num_state_checkpoints=forward_metadata.num_state_checkpoints,
            state_checkpoint_every_n_tokens=forward_metadata.state_checkpoint_every_n_tokens,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            output=kwargs.get("linear_attn_output"),
            use_qk_l2norm_in_kernel=prepared is None,
            prefill_metadata=self.kernel_prefill_metadata,
            layer_id=layer.layer_id,
            extend_prefix_lens=forward_batch.extend_prefix_lens,
            track_state=h_track_buf,
            needs_track_state=bool(needs_track_state),
            track_chunk_idx=forward_metadata.track_chunk_idx
            if h_track_buf is not None
            else None,
        )
        return (*result, h_track_buf)

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        assert isinstance(mixed_qkv, torch.Tensor)
        seq_len = mixed_qkv.shape[0]

        if _is_hip and seq_len == 0:
            return mixed_qkv.new_zeros((1, 0, layer.num_v_heads, layer.head_v_dim))

        is_target_verify = forward_batch.forward_mode.is_target_verify()
        if self.prefill_graph_metadata is not None and not is_target_verify:
            return self._forward_extend_in_graph(
                layer=layer,
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                output=kwargs.get("linear_attn_output"),
            )
        forward_metadata = self.forward_metadata

        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices
        retrieve_next_token = forward_metadata.retrieve_next_token
        retrieve_next_sibling = forward_metadata.retrieve_next_sibling
        retrieve_parent_token = forward_metadata.retrieve_parent_token

        mamba_cache_params = self.state_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal
        if self.mis_metadata is not None:
            if is_target_verify:
                raise ValueError("GDN MIS does not support target verify")
            return self._forward_extend_mis(
                layer=layer,
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                conv_states=conv_states,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
            )
        if is_target_verify:
            assert isinstance(mamba_cache_params, MambaPool.SpeculativeState)
            intermediate_state_cache = mamba_cache_params.intermediate_ssm
            intermediate_conv_window_cache = (
                mamba_cache_params.intermediate_conv_window[0]
            )
            intermediate_state_indices = select_verify_intermediate_state_indices(
                self.verify_intermediate_state_indices,
                forward_batch.req_pool_indices,
                lambda: cache_indices[: query_start_loc.shape[0] - 1] >= 0,
                self.req_to_token_pool.size,
                forward_metadata.verify_scratch_rows,
            )
            # Lossless verify writes (u, k, g) tuples instead of the full
            # [HV, V, K] state cache (None unless the pool allocated the tuples).
            u_tuple_cache = mamba_cache_params.intermediate_ssm_u
            k_tuple_cache = mamba_cache_params.intermediate_ssm_k
            g_tuple_cache = mamba_cache_params.intermediate_ssm_g
            mamba_pool = self.state_pool
            use_replayssm_fold = (
                mamba_cache_params.replayssm_rawv is not None
                and mamba_pool.replayssm_spec_fold
                and not mamba_pool.replayssm_is_kda
            )
            use_replayssm_spec = (
                mamba_cache_params.replayssm_d is not None
                and mamba_pool.replayssm_cache_base is not None
                and not mamba_pool.replayssm_is_kda
            )

        # A strided state pool (unified memory) is read and written in place when
        # the prefill kernels address slots by its stride, else through packed
        # copies; CPU kernels index any pool directly.
        needs_state_gather = (
            self.requires_contiguous_prefill_state
            and (not is_target_verify)
            and (not is_cpu())
            and (not conv_states.is_contiguous() or not ssm_states.is_contiguous())
            and not self._prefill_kernels_follow_slot_pitch(ssm_states)
        )
        if needs_state_gather:
            staging = self._prefill_state_staging()
            conv_states_contig, ssm_states_contig = stage_pool_states(
                (conv_states, ssm_states), staging
            )
            state_cache_indices = staging.kernel_rows
        else:
            conv_states_contig = conv_states
            ssm_states_contig = ssm_states
            state_cache_indices = cache_indices

        if is_target_verify:
            batch_size = seq_len // forward_batch.spec_info.draft_token_num
            draft_token_num = forward_batch.spec_info.draft_token_num
            verify_conv = None
            if use_replayssm_spec and retrieve_next_token is None:
                verify_conv = self._replayssm_verify_conv(
                    layer=layer,
                    mixed_qkv=mixed_qkv,
                    layer_cache=mamba_cache_params,
                    cache_indices=cache_indices[:batch_size],
                    window_indices=intermediate_state_indices[:batch_size],
                    query_start_loc=query_start_loc,
                    draft_token_num=draft_token_num,
                )
            if verify_conv is None:
                mixed_qkv_reshaped = mixed_qkv.view(
                    batch_size, draft_token_num, -1
                ).transpose(1, 2)
                mixed_qkv_processed = self.kernel_dispatcher.verify_conv_update(
                    mixed_qkv_reshaped,
                    conv_states,
                    layer.conv_weights,
                    layer.bias,
                    layer.activation,
                    conv_state_indices=cache_indices[:batch_size],
                    intermediate_conv_window=intermediate_conv_window_cache,
                    intermediate_state_indices=intermediate_state_indices[:batch_size],
                    retrieve_next_token=retrieve_next_token,
                    retrieve_next_sibling=retrieve_next_sibling,
                    retrieve_parent_token=retrieve_parent_token,
                )
                mixed_qkv = mixed_qkv_processed.transpose(1, 2).view(seq_len, -1)
        else:
            if forward_metadata.has_mamba_track_mask:
                mixed_qkv_to_track = mixed_qkv[
                    forward_metadata.track_conv_indices
                ].transpose(1, 2)
                # Conv states use SGLANG_MAMBA_CONV_DTYPE, which can differ from the
                # activation dtype (e.g. --dtype float16), and index_put rejects a mismatch.
                conv_states[forward_metadata.conv_states_mask_indices] = (
                    mixed_qkv_to_track.to(conv_states.dtype)
                )

            mixed_qkv = self._convolve_prefill(
                layer,
                forward_batch,
                mixed_qkv,
                conv_states_contig,
                state_cache_indices,
            )

        if is_target_verify:
            if verify_conv is None:
                query, key, value = self._split_eager_qkv(layer, mixed_qkv)
            else:
                query, key, value = self._split_prefill_qkv(
                    layer, mixed_qkv, use_fused=False
                )
            # ReplaySSM verify protocols: fold-every-commit (ring-write during
            # verify, fold on commit), circular ring, or the snapshotting
            # fallback when neither ring is allocated.
            if use_replayssm_fold:
                core_attn_out = self._replayssm_fold_target_verify(
                    layer=layer,
                    query=query,
                    key=key,
                    value=value,
                    a=a,
                    b=b,
                    layer_cache=mamba_cache_params,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    retrieve_parent_token=retrieve_parent_token,
                )
            elif use_replayssm_spec:
                core_attn_out = self._replayssm_target_verify(
                    layer=layer,
                    query=query,
                    key=key,
                    value=value,
                    a=a,
                    b=b,
                    mamba_pool=mamba_pool,
                    layer_cache=mamba_cache_params,
                    cache_indices=cache_indices,
                    replay_indices=self.forward_metadata.request_units,
                    query_start_loc=query_start_loc,
                    draft_token_num=forward_batch.spec_info.draft_token_num,
                    conv=verify_conv,
                )
            else:
                # Under the lossless tuple verify the pool swaps the
                # per-draft full-state snapshots for the (u, k, g) tuple ring,
                # so the full-state buffer is None and the tuples are written.
                _lossless = u_tuple_cache is not None
                if _lossless:
                    if not self._lossless_kernel_checked:
                        self._assert_lossless_verify_kernel()
                    # Runtime half of the topk == 1 gate: the replay follows
                    # one linear chain and cannot honour tree parents.
                    assert retrieve_parent_token is None, (
                        "The lossless GDN tuple verify got an EAGLE tree verify "
                        "batch; it supports --speculative-eagle-topk 1 only."
                    )
                # The recurrent fallback needs the per-draft snapshots (or the
                # lossless tuples), which the pool gates OFF under
                # --enable-linear-replayssm-spec (the same flag that makes
                # `use_replayssm_spec` true above), so this branch is
                # unreachable with a None buffer by construction -- keep it
                # loud rather than silently frozen.
                assert _lossless or intermediate_state_cache is not None, (
                    "recurrent target_verify fallback requires intermediate_ssm, "
                    "which is not allocated under --enable-linear-replayssm-spec"
                )
                core_attn_out = self.kernel_dispatcher.target_verify(
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                    q=query,
                    k=key,
                    v=value,
                    a=a,
                    b=b,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    intermediate_states_buffer=intermediate_state_cache,
                    intermediate_state_indices=intermediate_state_indices,
                    cache_steps=forward_batch.spec_info.draft_token_num,
                    retrieve_parent_token=retrieve_parent_token,
                    stable_rows=pp_spec_stable_rows_enabled(),
                    # Scratch in request entries shares the arena with the
                    # committed states; FlashInfer reaches both in place.
                    arena_scratch_rows=mamba_pool.verify_scratch_by_request_unit,
                    arena_indices=self._arena_verify_indices(
                        layer.layer_id,
                        cache_indices,
                        intermediate_state_indices,
                        forward_batch.spec_info.draft_token_num,
                    ),
                    u_states_buffer=u_tuple_cache,
                    k_states_buffer=k_tuple_cache,
                    g_states_buffer=g_tuple_cache,
                )
        else:
            core_attn_out, last_recurrent_state, h, h_track_buf = self._forward_prefill(
                layer,
                forward_batch,
                mixed_qkv,
                a,
                b,
                ssm_states_contig,
                state_cache_indices,
                query_start_loc,
                **kwargs,
            )

            if is_npu() and last_recurrent_state is not None:
                last_recurrent_state = last_recurrent_state.to(
                    ssm_states.dtype, copy=False
                )
                ssm_states[cache_indices] = last_recurrent_state

            if needs_state_gather:
                # Scatter the in-place-updated contiguous copies back to the
                # strided envelope pool (advanced indexing handles the strides).
                unstage_pool_states(
                    (conv_states, ssm_states),
                    (conv_states_contig, ssm_states_contig),
                    staging,
                )

            if forward_metadata.has_mamba_track_mask:
                self._track_mamba_state_extend(
                    forward_batch,
                    h,
                    ssm_states,
                    forward_metadata,
                    h_track_buf=h_track_buf,
                )

        return core_attn_out

    def _forward_extend_mis(
        self,
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
    ) -> torch.Tensor:
        metadata = self.mis_metadata
        assert metadata is not None
        batch_tensors = metadata.batch_tensors
        if batch_tensors is None:
            raise ValueError("GDN MIS batch tensors must be prepared before execution")

        reset_indices = cache_indices.to(torch.int64)
        conv_states.index_fill_(0, reset_indices, 0)
        ssm_states.index_fill_(0, reset_indices, 0)
        output = mixed_qkv.new_zeros(
            1, mixed_qkv.shape[0], layer.num_v_heads, layer.head_v_dim
        )

        if metadata.query_token_indices.numel() > 0:
            self._forward_mis_segments(
                layer=layer,
                mixed_qkv=mixed_qkv[metadata.query_token_indices],
                a=a,
                b=b,
                conv_states=conv_states,
                conv_cache_indices=batch_tensors.query_cache_indices,
                has_initial_states=batch_tensors.query_has_initial_states,
                query_start_loc=metadata.query_cu_seqlens,
                seq_lens_cpu=metadata.query_seq_lens_cpu,
                ssm_states=ssm_states,
                ssm_cache_indices=batch_tensors.query_cache_indices,
                inplace_update=True,
                out=output,
                output_indices=metadata.query_token_indices,
            )

        item_conv_states = conv_states[batch_tensors.item_ssm_indices]
        self._forward_mis_segments(
            layer=layer,
            mixed_qkv=mixed_qkv[metadata.item_token_indices],
            a=a,
            b=b,
            conv_states=item_conv_states,
            conv_cache_indices=batch_tensors.item_conv_indices,
            has_initial_states=batch_tensors.item_has_initial_states,
            query_start_loc=metadata.item_cu_seqlens,
            seq_lens_cpu=metadata.item_seq_lens_cpu,
            ssm_states=ssm_states,
            ssm_cache_indices=batch_tensors.item_ssm_indices,
            inplace_update=False,
            out=output,
            output_indices=metadata.item_token_indices,
        )
        return output

    def _forward_mis_segments(
        self,
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        conv_states: torch.Tensor,
        conv_cache_indices: torch.Tensor,
        has_initial_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens_cpu: list[int],
        ssm_states: torch.Tensor,
        ssm_cache_indices: torch.Tensor,
        inplace_update: bool,
        out: Optional[torch.Tensor] = None,
        output_indices: torch.Tensor,
    ) -> torch.Tensor:
        mixed_qkv = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            layer.conv_weights,
            layer.bias,
            activation=layer.activation,
            conv_states=conv_states,
            has_initial_state=has_initial_states,
            cache_indices=conv_cache_indices,
            query_start_loc=query_start_loc,
            seq_lens_cpu=seq_lens_cpu,
        ).transpose(0, 1)

        qkv_dim = layer.q_dim + layer.k_dim + layer.v_dim
        qk_normalized = False
        if (is_cuda() or is_hip()) and qkv_dim <= MAX_FUSED_QKV_SPLIT_DIM:
            query, key, value, g, beta = fused_qkv_gating_gdn_prefill(
                mixed_qkv,
                layer.num_q_heads,
                layer.num_k_heads,
                layer.num_v_heads,
                layer.head_q_dim,
                layer.head_k_dim,
                layer.head_v_dim,
                A_log=layer.A_log,
                a=a,
                b=b,
                dt_bias=layer.dt_bias,
                token_indices=output_indices,
            )
            qk_normalized = True
        else:
            query, key, value = torch.split(
                mixed_qkv, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1
            )
            num_tokens = mixed_qkv.shape[0]
            query = query.view(1, num_tokens, layer.num_q_heads, layer.head_q_dim)
            key = key.view(1, num_tokens, layer.num_k_heads, layer.head_k_dim)
            value = value.view(1, num_tokens, layer.num_v_heads, layer.head_v_dim)
            a = a[output_indices]
            b = b[output_indices]
            g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)

        output, _, _ = self.kernel_dispatcher.extend(
            q=query,
            k=key,
            v=value,
            g=g,
            beta=beta,
            ssm_states=ssm_states,
            cache_indices=ssm_cache_indices,
            query_start_loc=query_start_loc,
            inplace_update=inplace_update,
            out=out,
            output_indices=output_indices,
            use_qk_l2norm_in_kernel=not qk_normalized,
        )
        return output

    def _replayssm_fold_target_verify(
        self,
        *,
        layer: RadixLinearAttention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        layer_cache: "MambaPool.SpeculativeState",
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        retrieve_parent_token: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Ring-writing verify; the commit fold replays the accepted prefix
        into ``temporal``. Uses the vendored CuTe DSL MTP kernel when the
        dispatcher selected the FlashInfer bf16-state verify, else the Triton
        recurrent kernel (both store the same raw window)."""
        from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update,
        )

        assert retrieve_parent_token is None, (
            "ReplaySSM fold-every-commit supports a linear draft chain only "
            "(topk <= 1); EAGLE tree verify must use the recurrent verify."
        )
        seq_len = query.shape[1]
        batch_size = query_start_loc.shape[0] - 1
        draft_token_num = seq_len // batch_size
        if self._replayssm_fold_uses_cutedsl(ssm_states.dtype, draft_token_num):
            from sglang.kernels.ops.attention.cutedsl_gdn_mtp_ring import (
                gated_delta_rule_mtp,
            )

            num_v_heads = value.shape[2]
            head_v_dim = value.shape[3]
            out = gated_delta_rule_mtp(
                A_log=layer.A_log.detach(),
                a=a.view(batch_size, draft_token_num, num_v_heads),
                dt_bias=layer.dt_bias.detach(),
                q=query.view(batch_size, draft_token_num, *query.shape[2:]),
                k=key.view(batch_size, draft_token_num, *key.shape[2:]),
                v=value.view(batch_size, draft_token_num, num_v_heads, head_v_dim),
                b=b.view(batch_size, draft_token_num, num_v_heads),
                initial_state_source=ssm_states,
                initial_state_indices=cache_indices,
                use_qk_l2norm_in_kernel=True,
                disable_state_update=True,
                cache_ring=True,
                replayssm_rawv=layer_cache.replayssm_rawv,
                replayssm_rawk=layer_cache.replayssm_rawk,
                replayssm_g=layer_cache.replayssm_g,
                replayssm_beta=layer_cache.replayssm_beta,
            )
            return out.view(1, seq_len, num_v_heads, head_v_dim)
        return fused_sigmoid_gating_delta_rule_update(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            disable_state_update=True,
            cache_ring=True,
            round_beta_to_input_dtype=self._round_beta_to_input_dtype,
            replayssm_rawv=layer_cache.replayssm_rawv,
            replayssm_rawk=layer_cache.replayssm_rawk,
            replayssm_g=layer_cache.replayssm_g,
            replayssm_beta=layer_cache.replayssm_beta,
        )

    def _replayssm_target_verify_cuda(
        self,
        *,
        layer: RadixLinearAttention,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        mamba_pool: MambaPool,
        layer_cache: "MambaPool.SpeculativeState",
        cache_indices: torch.Tensor,
        replay_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        draft_token_num: int,
    ) -> bool:
        """Runs the SM100 CUDA verify into ``out``; returns False for other layouts and
        for batches small enough that the Triton verify is faster."""
        if cache_indices.shape[0] <= _REPLAYSSM_VERIFY_TRITON_MAX_BATCH:
            return False
        from sglang.kernels.ops.attention.linear.gdn_replayssm_verify_cuda import (
            gdn_replayssm_verify_cuda,
            gdn_replayssm_verify_cuda_supported,
        )

        verify_args = dict(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=layer.A_log.detach(),
            dt_bias=layer.dt_bias.detach(),
            checkpoint_state=layer_cache.temporal,
            d_cache=layer_cache.replayssm_d,
            k_cache=layer_cache.replayssm_k,
            g_cache=layer_cache.replayssm_g,
            d_residual_cache=layer_cache.replayssm_rawv,
            k_residual_cache=layer_cache.replayssm_rawk,
            query_start_loc=query_start_loc,
            ssm_state_indices=cache_indices,
            replay_indices=replay_indices,
            write_pos=mamba_pool.replayssm_spec_write_pos,
            cache_base=mamba_pool.replayssm_cache_base,
        )
        is_flush = mamba_pool.replayssm_is_flush
        if not gdn_replayssm_verify_cuda_supported(
            **verify_args,
            is_flush=is_flush,
            beta_cache=layer_cache.replayssm_beta,
            max_spec_len=draft_token_num,
        ):
            return False
        gdn_replayssm_verify_cuda(
            **verify_args,
            out=out,
            is_flush=is_flush,
            scale=layer.head_k_dim**-0.5,
        )
        return True

    @staticmethod
    def _replayssm_verify_conv(
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        layer_cache: "MambaPool.SpeculativeState",
        cache_indices: torch.Tensor,
        window_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        draft_token_num: int,
    ) -> Optional[NamedTuple]:
        """What the verify needs to run the convolution itself; None where it cannot."""
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
            gdn_replayssm_verify_conv,
        )

        return gdn_replayssm_verify_conv(
            mixed_qkv=mixed_qkv,
            num_k_heads=layer.num_k_heads,
            num_v_heads=layer.num_v_heads,
            weight=layer.conv_weights,
            bias=layer.bias,
            activation=layer.activation,
            conv_states=layer_cache.conv[0],
            state_indices=cache_indices,
            window=layer_cache.intermediate_conv_window[0],
            window_indices=window_indices,
            query_start_loc=query_start_loc,
            checkpoint_state=layer_cache.temporal,
            d_cache=layer_cache.replayssm_d,
            k_cache=layer_cache.replayssm_k,
            rawv_cache=layer_cache.replayssm_rawv,
            rawk_cache=layer_cache.replayssm_rawk,
            beta_cache=layer_cache.replayssm_beta,
            max_spec_len=draft_token_num,
        )

    def _replayssm_target_verify(
        self,
        *,
        layer: RadixLinearAttention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        mamba_pool: MambaPool,
        layer_cache: "MambaPool.SpeculativeState",
        cache_indices: torch.Tensor,
        replay_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        draft_token_num: int,
        conv: Optional[NamedTuple] = None,
    ) -> torch.Tensor:
        """ReplaySSM GDN spec-verify (Part B of #28511).

        Reconstructs the verify output for the whole draft window from the frozen
        checkpoint (``temporal``) + the per-slot circular ``(d, k, g)`` ring, and
        appends this window's drafts to the compact ``(d, k, g)`` rings. BF16
        checkpoints also keep low parts for compensated materialization. The rings
        are per-layer (sliced via ``mamba2_layer_cache``), while the cursors
        (write_pos, cache_base, is_flush) are request-slot pool attributes shared
        by all GDN layers of the step. The cursors advance once per accepted step;
        here we only read them and write this step's ring entries. GDN has K == V,
        so ``temporal``
        ([slots, HV, K, V]) is consumed directly as the kernel's [slots, HV, V, K]
        checkpoint.
        """
        H, K = layer.num_k_heads, layer.head_k_dim
        HV, V = layer.num_v_heads, layer.head_v_dim
        # q/k/v may be [1, seq, *] (fallback split) or [seq, *] (fused split);
        # derive the packed token count from numel so both layouts flatten.
        seq_len = query.numel() // (H * K)
        q = query.reshape(seq_len, H, K)
        k = key.reshape(seq_len, H, K)
        v = value.reshape(seq_len, HV, V)
        a = a.reshape(seq_len, HV)
        b = b.reshape(seq_len, HV)
        d_cache = layer_cache.replayssm_d  # [slots, HV, L, V]
        max_cache_len = d_cache.shape[-2]  # ring length L
        out = q.new_empty(seq_len, HV, V)
        if self._replayssm_verify_cuda and (
            self._replayssm_target_verify_cuda(
                layer=layer,
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                out=out,
                mamba_pool=mamba_pool,
                layer_cache=layer_cache,
                cache_indices=cache_indices,
                replay_indices=replay_indices,
                query_start_loc=query_start_loc,
                draft_token_num=draft_token_num,
            )
        ):
            return out.reshape(value.shape)
        self.replayssm_dispatcher.verify(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            checkpoint_state=layer_cache.temporal,
            d_cache=d_cache,
            k_cache=layer_cache.replayssm_k,
            g_cache=layer_cache.replayssm_g,
            # BF16 compact D/K low parts; None for fp32 checkpoints.
            rawv_cache=layer_cache.replayssm_rawv,
            rawk_cache=layer_cache.replayssm_rawk,
            beta_cache=layer_cache.replayssm_beta,
            out=out,
            query_start_loc=query_start_loc,
            ssm_state_indices=cache_indices,
            replay_indices=replay_indices,
            # Request-slot cursors live on the pool (shared across all GDN layers)
            # and advance only after acceptance, so the decode-path
            # forward_metadata.replayssm_write_pos snapshot is not used here.
            write_pos=mamba_pool.replayssm_spec_write_pos,
            cache_base=mamba_pool.replayssm_cache_base,
            is_flush=mamba_pool.replayssm_is_flush,
            max_cache_len=max_cache_len,
            max_spec_len=draft_token_num,
            scale=K**-0.5,
            use_qk_l2norm_in_kernel=True,
            # SGLang marks invalid/padding requests with a negative mamba slot
            # index (valid slots start at 0), so the kernel's "null block"
            # sentinel is -1, not the vLLM default of 0.
            null_block_id=-1,
            # Capacity folds are committed once across every GDN layer after
            # acceptance; the active path is therefore a single launch/layer.
            launch_mode="verify",
            num_stages=self._replayssm_verify_num_stages,
            conv=conv,
        )
        # Match the recurrent target_verify output shape (== value.shape).
        return out.reshape(value.shape)


def prewarm_gdn_prefill_kernels(
    *, attn_backend: AttentionBackend, model: torch.nn.Module
) -> None:
    """Prewarm the GDN extend kernel behind a runner's attention backend."""
    from sglang.srt.layers.attention.tbo_backend import TboAttnBackend

    if isinstance(attn_backend, TboAttnBackend):
        attn_backend = attn_backend.primary
    if isinstance(attn_backend, HybridLinearAttnBackend) and isinstance(
        attn_backend.linear_attn_backend, GDNAttnBackend
    ):
        attn_backend.linear_attn_backend.prewarm_flashinfer_extend(model)


def prewarm_gdn_verify_commit(
    *,
    attn_backend: AttentionBackend,
    max_rows: int,
    max_spec_len: Optional[int],
    has_track: bool,
) -> None:
    """Build the kernels that commit a target verify's states behind a runner's attention
    backend; verified on gfx1250 only."""
    from sglang.srt.layers.attention.tbo_backend import TboAttnBackend

    if isinstance(attn_backend, TboAttnBackend):
        attn_backend = attn_backend.primary
    if not (
        is_gfx1250_supported()
        and max_spec_len is not None
        and isinstance(attn_backend, HybridLinearAttnBackend)
        and isinstance(attn_backend.linear_attn_backend, GDNAttnBackend)
    ):
        return
    pool = attn_backend.linear_attn_backend.state_pool
    if not isinstance(pool.mamba_cache, MambaPool.SpeculativeState):
        return
    if pool.replayssm_cache_base is not None:
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
            prewarm_gdn_replayssm_commit,
        )

        prewarm_gdn_replayssm_commit(
            spec_state=pool.mamba_cache,
            write_pos=pool.replayssm_spec_write_pos,
            cache_base=pool.replayssm_cache_base,
            is_flush=pool.replayssm_is_flush,
            max_rows=max_rows,
            max_spec_len=max_spec_len,
            has_track=has_track,
            fold_every_commit=pool.mamba_cache.temporal.dtype != torch.float32,
        )
    else:
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            scatter_mamba_states_after_mtp_verify,
        )

        # Rows without a slot: the kernels skip them.
        slots = torch.full((2,), -1, dtype=torch.int32, device=pool.device)
        steps = torch.full((2,), -1, dtype=torch.int64, device=pool.device)
        scatter_mamba_states_after_mtp_verify(
            pool.mamba_cache,
            slots,
            steps,
            steps if has_track else None,
            steps if has_track else None,
            skip_ssm=pool.mamba_cache.intermediate_ssm is None,
            conv_raw_indices=attn_backend.conv_scatter_raw_indices,
        )
