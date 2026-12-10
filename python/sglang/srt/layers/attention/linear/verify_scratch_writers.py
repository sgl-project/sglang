"""Which verify writers may address per-request verify scratch.

When the state pool keeps verify scratch per request unit, every writer of a
target verify must address it at the forward's ``verify_scratch_rows``, with
rows a whole request entry apart. A writer that kept batch positions would
write scratch its commit never reads, or past the request entries it owns. At
boot, after the attention backends are built, each linear-attention backend
and its verify kernels are checked against their declarations; an undeclared
kernel is swapped for the backend's Triton one where it has one, and anything
still undeclared fails boot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

import msgspec

from sglang.srt.utils import is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        MambaAttnBackendBase,
    )


class VerifyWriter(msgspec.Struct, frozen=True):
    """One writer of verify scratch and whether it may address request scratch."""

    role: str
    owner: str
    supported: bool
    reason: str = ""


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


def verify_scratch_writers(attn_backend) -> list[VerifyWriter]:
    """Every verify scratch writer of ``attn_backend``'s linear backends."""
    writers = []
    for backend in linear_attn_backends(attn_backend):
        owner = type(backend).__name__
        writers.append(
            VerifyWriter(
                role="backend",
                owner=owner,
                supported=type(backend).supports_request_scratch,
            )
        )
        if is_xpu() and backend.request_scratch_refused_on_xpu:
            writers.append(
                VerifyWriter(
                    role="platform",
                    owner=owner,
                    supported=False,
                    reason="its XPU kernels keep batch-position scratch",
                )
            )
        for role, kernel in backend.request_scratch_verify_kernels().items():
            supported = getattr(kernel, "supports_request_scratch", False)
            name = getattr(kernel, "__name__", type(kernel).__name__)
            writers.append(
                VerifyWriter(role=role, owner=f"{owner}.{name}", supported=supported)
            )
    return writers


def _ple_holds_verify_scratch(model_runner) -> bool:
    from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART

    router = getattr(model_runner.token_to_kv_pool, "layer_router", None)
    if router is None:
        return False
    short_conv = router.part_view(SHORT_CONV_PART)
    ngram = router.part_view(NGRAM_PART)
    return (
        short_conv is not None
        and getattr(short_conv, "intermediate_conv_state", None) is not None
    ) or (
        ngram is not None and getattr(ngram, "intermediate_context", None) is not None
    )


def check_verify_scratch_writers(model_runner) -> None:
    """Fall back or refuse until every verify writer addresses request scratch.

    A no-op unless this runner verifies against request-unit verify scratch."""
    if not serves_target_verify(model_runner):
        return
    if _ple_holds_verify_scratch(model_runner):
        raise ValueError(
            "Per-layer-embedding side states keep fixed verify scratch, which "
            "request-unit verify scratch replaces; speculative decoding with them "
            "is not supported under --enable-unified-memory."
        )
    for backend in linear_attn_backends(model_runner.attn_backend):
        backend.fall_back_to_request_scratch_kernels()
    refused = [
        w for w in verify_scratch_writers(model_runner.attn_backend) if not w.supported
    ]
    if refused:
        names = ", ".join(
            f"{w.owner} ({w.role}{': ' + w.reason if w.reason else ''})"
            for w in refused
        )
        raise ValueError(
            "Speculative decoding under --enable-unified-memory keeps verify "
            "scratch per request, and these verify writers cannot address it: "
            f"{names}. Use the Triton linear-attention backends, or run without "
            "--enable-unified-memory."
        )
