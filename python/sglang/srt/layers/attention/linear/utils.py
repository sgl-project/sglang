from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Optional

import msgspec

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_model, get_spec

if TYPE_CHECKING:
    import torch

    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots


def pp_spec_stable_rows_enabled() -> bool:
    return envs.SGLANG_ENABLE_PP_SPEC.get()


def kda_replayssm_verify_commits_in_place(draft_token_num: int) -> bool:
    """Whether the verify updates `temporal` in place instead of writing the ring.

    A one-token chain verify always accepts its token, so it runs as a decode
    step and the commit can skip the fold. DSPARK and DFLASH commit through
    ``update_mamba_state_after_mtp_verify``, which always folds, so the in-place
    path is limited to EAGLE-family workers. NGRAM, UNO and STANDALONE also
    commit through ``commit_mamba_states_after_verify``, but this predicate
    keeps them on the fold path. Elastic EP also keeps the ring: a rank-fault
    rebalance re-runs the forward, and the replay would read the `temporal` the
    first pass already advanced, applying the root token twice. The KDA backend
    and the commit must both call this.
    """
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    return (
        draft_token_num == 1
        and get_exec().moe.elastic_ep_backend is None
        and SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        ).is_eagle()
    )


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
    INTEL_AMX = "intel_amx"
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

    def is_intel_amx(self):
        return self == LinearAttnKernelBackend.INTEL_AMX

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
    default_indices,
    req_pool_indices,
    valid,
    pool_size: int,
    request_scratch_rows=None,
):
    """The verify scratch row each request's writer addresses.

    ``request_scratch_rows`` is the forward's ``verify_scratch_rows``: set only
    on a unified pool, which keeps verify scratch per request unit, and then the
    rows every writer and commit use. A static pool's scratch: stable request
    rows under PP spec, else ``default_indices`` (batch positions)."""
    if request_scratch_rows is not None:
        return request_scratch_rows
    if not pp_spec_stable_rows_enabled():
        return default_indices

    import torch

    # A callable `valid` is evaluated only here, so per-layer callers launch no
    # mask kernel when stable rows are off.
    if callable(valid):
        valid = valid()
    req_rows = req_pool_indices[: valid.shape[0]]
    # padded entries still write a scratch row; row 0 is the one no request holds
    return torch.where(valid, req_rows, torch.zeros_like(req_rows)).to(torch.int32)


def request_scratch_rows(units, request_ids, out=None):
    """Each request unit's verify scratch row: the unit itself, and for a padded
    request (unit -1) the request sub-pool's padding unit, which request row 0
    names. Never the sink's unit 0, whose bytes other sub-pools' padded rows
    read. Recordable: one gather through the request table."""
    import torch

    row0 = torch.zeros(1, dtype=torch.int64, device=units.device)
    padding = request_ids.ids(row0).to(units.dtype)
    return torch.where(units < 0, padding, units, out=out)


def verify_scratch_source_rows(
    *,
    by_request_unit: bool,
    state_slots: Optional[ForwardStateSlots],
    request_rows: Optional[torch.Tensor],
    num_requests: int,
    request_ids=None,
) -> Optional[torch.Tensor]:
    """The verify scratch row each committed request reads; None: its batch position.

    Request-unit scratch: the units ``state_slots`` carries, padding on the
    request sub-pool's padding unit (`request_scratch_rows`, through
    ``request_ids``), since the conv-window scatter does not skip a negative
    source row. A static pool's scratch: stable request rows under PP spec, else
    batch positions."""
    if by_request_unit:
        assert state_slots is not None and state_slots.request_units is not None, (
            "request-unit verify scratch needs the request units its verify resolved"
        )
        assert request_ids is not None, (
            "request-unit verify scratch pads on the request sub-pool's padding unit"
        )
        return request_scratch_rows(
            state_slots.request_units[:num_requests], request_ids
        )
    if pp_spec_stable_rows_enabled() and request_rows is not None:
        return request_rows[:num_requests]
    return None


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
