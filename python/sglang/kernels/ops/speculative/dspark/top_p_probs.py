"""Top-p target probabilities of a verify step, from logits, in one kernel call.

``softmax(logits / T)`` followed by the deterministic top-p renorm, as one host call
that launches every device kernel of the chain. The softmax gives equal logits equal
bits (see ``softmax_ties``, the reference implementation of the same arithmetic), and
the threshold is FlashInfer's deterministic AIR top-p, run unchanged.

``plain_radix`` (SGLANG_DSPARK_TOP_P_ONE_CALL_PLAIN_RADIX when left at None, and then only
where ``renorm_deterministic()`` is false, as the stock renorm decides): AIR's plain
search in place of its deterministic one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "dspark_top_p_probs",
        cuda_files=["speculative/dspark_top_p_probs.cuh"],
        cuda_wrappers=[
            ("run", "DSparkTopPProbsKernel::run"),
            ("workspace_bytes", "DSparkTopPProbsKernel::workspace_bytes"),
        ],
        extra_dependencies=["flashinfer"],
    )


# The chain's scratch memory per (device, rows, vocab). One buffer serves every call:
# the kernels of a call run in order on the caller's stream and nothing outlives them.
_WORKSPACES: dict[tuple[torch.device, int, int], torch.Tensor] = {}


def can_top_p_probs(logits: torch.Tensor) -> bool:
    return (
        logits.is_cuda
        and logits.dtype == torch.float32
        and logits.ndim == 2
        and logits.stride(1) == 1
    )


@cache_once
def _plain_radix_default() -> bool:
    if not envs.SGLANG_DSPARK_TOP_P_ONE_CALL_PLAIN_RADIX.get():
        return False
    from sglang.srt.layers.sampling_renorm import renorm_deterministic

    return not renorm_deterministic()


def _run(
    logits,
    temperatures,
    top_ps,
    rows_per_request,
    masked_logits=None,
    logit_thresholds=None,
    plain_radix=None,
) -> torch.Tensor:
    if plain_radix is None:
        plain_radix = _plain_radix_default()
    rows, vocab = logits.shape
    module = _jit_module()
    key = (logits.device, rows, vocab)
    workspace = _WORKSPACES.get(key)
    if workspace is None:
        workspace = torch.empty(
            module.workspace_bytes(rows, vocab),
            dtype=torch.uint8,
            device=logits.device,
        )
        _WORKSPACES[key] = workspace
    probs = torch.empty(rows, vocab, dtype=torch.float32, device=logits.device)
    module.run(
        logits,
        temperatures.view(-1),
        None if top_ps is None else top_ps.view(-1),
        probs,
        workspace,
        rows_per_request,
        masked_logits,
        logit_thresholds,
        int(bool(plain_radix)),
    )
    return probs


def top_p_probs(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    rows_per_request: int,
    logit_thresholds: torch.Tensor | None = None,
    plain_radix: bool | None = None,
) -> torch.Tensor:
    """FP32 ``[rows, vocab]``: ``softmax(logits / T)`` cut at top-p and renormalized.
    ``temperatures`` and ``top_ps`` hold one value per request, a request being
    ``rows_per_request`` consecutive rows.

    ``logit_thresholds`` (FP32 ``[rows]``), if given, receives each row's smallest kept
    logit: the kept set is ``logits >= threshold``, in the logits' own values."""
    return _run(
        logits,
        temperatures,
        top_ps,
        rows_per_request,
        None,
        logit_thresholds,
        plain_radix,
    )


def top_p_probs_softmax(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rows_per_request: int,
) -> torch.Tensor:
    """The probabilities `top_p_probs` takes its threshold on, for tests."""
    return _run(logits, temperatures, None, rows_per_request, plain_radix=False)


def top_p_mask_logits(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    rows_per_request: int,
    out: torch.Tensor | None = None,
    logit_thresholds: torch.Tensor | None = None,
    plain_radix: bool | None = None,
) -> torch.Tensor:
    """The same cut as `top_p_probs`, left on the logits: FP32 ``[rows, vocab]`` holding
    the logit of every kept token and ``-inf`` elsewhere. ``out`` may be ``logits``. For
    a consumer that takes its own softmax (a fused accept kernel) and only needs top-p
    to have been applied."""
    if out is None:
        out = torch.empty_like(logits)
    _run(
        logits,
        temperatures,
        top_ps,
        rows_per_request,
        out,
        logit_thresholds,
        plain_radix,
    )
    return out
