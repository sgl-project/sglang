"""Which verify writers may address request-unit verify scratch.

When the state pool keeps verify scratch in request entries, every writer of a
target verify must address it at the forward's ``verify_scratch_rows``, with
rows a whole request entry apart. A writer that kept batch positions would
write scratch its commit never reads, or past the request entries it owns.
Linear-attention backends and their verify kernels declare
``supports_request_scratch``; at boot, after the attention backends are built,
anything undeclared fails boot. There is no fallback kernel. A kernel marked
``request_scratch_out_of_scope`` is left as it is: neither refused nor checked.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator, List

from sglang.srt.utils import is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        MambaAttnBackendBase,
    )


def linear_attn_backends(attn_backend) -> Iterator[MambaAttnBackendBase]:
    """Every linear-attention backend reachable from ``attn_backend``: through
    two-batch-overlap children, hybrid wrappers and their sub-backends."""
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        MambaAttnBackendBase,
    )

    seen = set()
    pending = [attn_backend]
    while pending:
        backend = pending.pop()
        if backend is None or id(backend) in seen:
            continue
        seen.add(id(backend))
        if isinstance(backend, MambaAttnBackendBase):
            yield backend
        pending.append(getattr(backend, "primary", None))
        pending.extend(getattr(backend, "children", None) or ())
        pending.append(getattr(backend, "linear_attn_backend", None))
        pending.extend(getattr(backend, "attn_backend_list", None) or ())


def serves_target_verify(model_runner) -> bool:
    """Whether this runner verifies drafts against request-unit verify scratch.

    A draft runner never verifies, and neither does a prefill server that cannot
    switch to decode, though it allocates the scratch."""
    from sglang.srt.runtime_context import get_disagg

    if model_runner.is_draft_worker or model_runner.spec_algorithm.is_none():
        return False
    disagg = get_disagg()
    if disagg.disaggregation_mode == "prefill" and not disagg.enable_pd_role_switch:
        return False
    return any(
        backend.state_pool is not None
        and backend.state_pool.verify_scratch_by_request_unit
        for backend in linear_attn_backends(model_runner.attn_backend)
    )


def undeclared_verify_writers(attn_backend) -> List[str]:
    """The linear backends and verify kernels of ``attn_backend`` that do not
    declare request-scratch support."""
    undeclared = []
    for backend in linear_attn_backends(attn_backend):
        owner = type(backend).__name__
        if not type(backend).supports_request_scratch:
            undeclared.append(owner)
        if is_xpu() and backend.request_scratch_refused_on_xpu:
            undeclared.append(f"{owner} on XPU")
        for role, kernel in backend.request_scratch_verify_kernels().items():
            if getattr(kernel, "request_scratch_out_of_scope", False):
                continue
            if not getattr(kernel, "supports_request_scratch", False):
                undeclared.append(f"{owner} {role} kernel {type(kernel).__name__}")
    return undeclared


def check_verify_scratch_writers(model_runner) -> None:
    """Refuse to boot a verifier whose writers cannot address request scratch.

    A no-op unless this runner verifies against request-unit verify scratch."""
    if not serves_target_verify(model_runner):
        return
    undeclared = undeclared_verify_writers(model_runner.attn_backend)
    if undeclared:
        raise ValueError(
            "--enable-unified-memory keeps linear-attention verify scratch per "
            "request, which these verify writers cannot address: "
            f"{', '.join(undeclared)}. Choose a supported "
            "--linear-attn-verify-backend (triton, or flashinfer where "
            "available), or run speculative decoding without "
            "--enable-unified-memory."
        )
