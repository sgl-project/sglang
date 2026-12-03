from __future__ import annotations

from enum import Enum
from typing import Optional

import msgspec

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils.log_utils import rank0_log


def pp_spec_stable_rows_enabled() -> bool:
    return envs.SGLANG_ENABLE_PP_SPEC.get()


class LinearAttnKernelBackend(Enum):
    TRITON = "triton"
    CUTEDSL = "cutedsl"
    NV_CUTEDSL = "nv_cutedsl"
    FLASHINFER = "flashinfer"
    FLASHKDA = "flashkda"
    FLYDSL = "flydsl"
    NVIDIA_KDA = "nvidia_kda"
    PTX_KDA = "ptx_kda"
    HELION = "helion"
    INTEL_XPU = "intel_xpu"
    AITER = "aiter"
    CUSTOM = "custom"

    @classmethod
    def _missing_(cls, value):
        return cls.CUSTOM

    def is_triton(self):
        return self == LinearAttnKernelBackend.TRITON

    def is_cutedsl(self):
        return self == LinearAttnKernelBackend.CUTEDSL

    def is_nv_cutedsl(self):
        return self == LinearAttnKernelBackend.NV_CUTEDSL

    def is_flashinfer(self):
        return self == LinearAttnKernelBackend.FLASHINFER

    def is_flashkda(self):
        return self == LinearAttnKernelBackend.FLASHKDA

    def is_flydsl(self):
        return self == LinearAttnKernelBackend.FLYDSL

    def is_nvidia_kda(self):
        return self == LinearAttnKernelBackend.NVIDIA_KDA

    def is_ptx_kda(self):
        return self == LinearAttnKernelBackend.PTX_KDA

    def is_helion(self):
        return self == LinearAttnKernelBackend.HELION

    def is_intel_xpu(self):
        return self == LinearAttnKernelBackend.INTEL_XPU

    def is_aiter(self):
        return self == LinearAttnKernelBackend.AITER

    def is_custom(self):
        return self == LinearAttnKernelBackend.CUSTOM


class LinearAttnBackends(msgspec.Struct, frozen=True):
    """One runner's linear-attn kernel choice, per phase.

    Per runner, not per process: a target and its draft coexist and can want
    different kernels (only eligible GDN/KDA runners get the
    FlashInfer prefill default, and an explicit flag applies to whichever runner
    was launched with it).
    """

    decode: LinearAttnKernelBackend
    prefill: LinearAttnKernelBackend
    verify: LinearAttnKernelBackend


def resolve_linear_attn_verify_backend() -> LinearAttnKernelBackend:
    """The configured verify kernel; unset follows decode for backends with
    their own verify kernel (flashinfer, Intel XPU), else triton. The pool
    sizes its verify scratch from it before any runner resolves its backends."""
    mamba = get_exec().mamba
    verify = mamba.linear_attn_verify_backend
    if verify is None:
        decode = LinearAttnKernelBackend(
            mamba.linear_attn_decode_backend or mamba.linear_attn_backend
        )
        verify = (
            decode.value
            if decode.is_flashinfer() or decode.is_intel_xpu()
            else "triton"
        )
    return LinearAttnKernelBackend(verify)


def resolve_linear_attn_backends(
    prefill_default: Optional[str] = None,
) -> LinearAttnBackends:
    """This runner's kernel choice from the published leaves.

    ``prefill_default`` is the caller's own auto-default;
    an explicitly configured ``--linear-attn-prefill-backend`` wins.
    """
    mamba = get_exec().mamba
    base = mamba.linear_attn_backend
    decode = LinearAttnKernelBackend(mamba.linear_attn_decode_backend or base)
    prefill = LinearAttnKernelBackend(
        mamba.linear_attn_prefill_backend or prefill_default or base
    )

    backends = LinearAttnBackends(
        decode=decode, prefill=prefill, verify=resolve_linear_attn_verify_backend()
    )
    rank0_log(
        f"Linear attention kernel backend: decode={backends.decode.value}, "
        f"prefill={backends.prefill.value}, verify={backends.verify.value}"
    )
    return backends


def select_verify_intermediate_state_indices(
    default_indices, req_pool_indices, valid, pool_size: int
):
    if not pp_spec_stable_rows_enabled():
        return default_indices

    import torch

    # A callable `valid` is evaluated only here, so per-layer callers launch no
    # mask kernel when stable rows are off.
    if callable(valid):
        valid = valid()
    req_rows = req_pool_indices[: valid.shape[0]]
    return torch.where(valid, req_rows, torch.full_like(req_rows, pool_size)).to(
        torch.int32
    )


def max_verify_batch_size(pool_size: int) -> int:
    from sglang.srt.layers.dp_attention import (
        get_cuda_graph_max_batch_size,
        get_eager_max_batch_size,
    )

    return max(
        pool_size,
        get_eager_max_batch_size(pool_size),
        get_cuda_graph_max_batch_size(pool_size),
    )


def build_verify_intermediate_state_indices(pool_size: int, device):
    """Per-request row index into the speculative intermediate scratch
    (`intermediate_ssm` / `intermediate_conv_window`) for the MTP /
    target_verify path: request slot i owns scratch row i.

    The scratch is allocated with one extra padding row (the `+1` in
    MambaPool.SpeculativeState, index `pool_size`). Eager warmup, MLP-sync,
    and CUDA graph batches can be padded past the pool capacity. Graph CP
    alignment applies even when the model skips MLP-sync, so the graph
    maximum can exceed the eager maximum. Verify kernels index this table
    positionally up to the padded batch size. Cover both maxima and clamp
    every out-of-pool row onto the padding row: pad rows race onto one
    discard row, which is value-irrelevant (same convention as the
    ragged-verify ghost row).
    """
    import torch

    padded_bs = max_verify_batch_size(pool_size)
    indices = torch.arange(pool_size, dtype=torch.int32, device=device)
    if padded_bs > pool_size:
        indices = torch.cat(
            [
                indices,
                torch.full(
                    (padded_bs - pool_size,),
                    pool_size,
                    dtype=torch.int32,
                    device=device,
                ),
            ]
        )
    return indices


def ragged_verify_dense_scatter_indices(
    *,
    query_start_loc,
    seq_len: int,
    draft_token_num: int,
):
    """Dense [bs, draft_token_num] slot index per packed ragged-verify token.

    Rows never exceed draft_token_num under either layout variant (cap for
    graph replay, planner construction for eager -- see
    RaggedVerifyLayout.padded_to_bucket), so in-row offsets stay in-row;
    tokens past the layout's coverage collapse into one ghost row at index
    bs * draft_token_num.
    """
    import torch

    batch_size = query_start_loc.shape[0] - 1
    token_pos = torch.arange(seq_len, device=query_start_loc.device, dtype=torch.int32)
    token_slots = torch.searchsorted(query_start_loc[1:], token_pos, right=True)
    return (
        token_slots * draft_token_num
        + (token_pos - query_start_loc[token_slots]).to(torch.int64)
    ).clamp_(max=batch_size * draft_token_num)
