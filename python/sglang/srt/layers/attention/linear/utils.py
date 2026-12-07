from __future__ import annotations

from enum import Enum

import msgspec

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_model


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
    """One model's linear-attention kernel choice, per phase."""

    decode: LinearAttnKernelBackend
    prefill: LinearAttnKernelBackend
    verify: LinearAttnKernelBackend
    # Verify is a fallback for the requested kernel, not the launch's choice.
    verify_substituted: bool = False


def bound_linear_attn_backends() -> LinearAttnBackends:
    """The kernel choice of the model whose scope is current.

    Linear-attention backends read it once, at construction.
    """
    backends = get_model().linear_attn_backends
    if backends is None:
        raise RuntimeError(
            "No linear-attention kernel choice is bound: build linear-attention "
            "backends inside the runner's model_context(), after the process "
            "installed its model execution configs."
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
    # Padded entries still write a scratch row. Request tables hand out rows
    # 1..pool_size, so the last row may be a request's; row 0 is never handed
    # out.
    return torch.where(valid, req_rows, torch.zeros_like(req_rows)).to(torch.int32)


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
