"""Top-p target probabilities of a verify step, from logits, in one kernel call.

``softmax(logits / T)`` followed by the top-p renorm, as one host call that launches
every device kernel of the chain. The softmax gives equal logits equal bits (see
``softmax_ties``, the reference implementation of the same arithmetic), and the
threshold is FlashInfer's AIR top-p, run unchanged.

DSpark's sampling accept takes it on NVIDIA GPUs for batches whose rows truncate with
top-p only, on row-contiguous FP32 logits (``dspark_accept.top_p_one_call`` and
``can_top_p_probs``); every other batch keeps the separate softmax and renorm.

The threshold search follows the stock renorm's rule: AIR's deterministic search where
``renorm_deterministic()`` is true (more than one rank samples a batch, or deterministic
inference), its plain float-histogram search elsewhere. ``plain_radix`` overrides that.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.device import is_cuda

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


def prewarm_top_p_probs() -> None:
    """Build or load the kernel module now. Without this the first call does it, and
    with an empty JIT cache that call waits for the compile."""
    _jit_module()


# The chain's scratch memory, one grow-only buffer per device. One buffer serves every
# call: the kernels of a call run in order on the caller's stream and nothing outlives
# them. Top-p runs eagerly, never inside a CUDA graph, so nothing captured holds the old
# buffer when it is replaced and it can go straight back to the caching allocator.
_WORKSPACES: dict[torch.device, torch.Tensor] = {}


def _workspace(device: torch.device, nbytes: int) -> torch.Tensor:
    """A buffer of at least ``nbytes`` on ``device``. It grows to at least twice its
    size when it is too small, so a batch size climbing one step at a time reallocates
    O(log) times, and it never shrinks."""
    workspace = _WORKSPACES.get(device)
    if workspace is None or workspace.numel() < nbytes:
        grown = nbytes if workspace is None else max(nbytes, 2 * workspace.numel())
        # Drop the old buffer first so the allocator may reuse it for the new one.
        _WORKSPACES.pop(device, None)
        del workspace
        workspace = torch.empty(grown, dtype=torch.uint8, device=device)
        _WORKSPACES[device] = workspace
    return workspace


def can_top_p_probs(logits: torch.Tensor) -> bool:
    # The kernel is built against FlashInfer's CUDA sources: NVIDIA only, not ROCm.
    return (
        is_cuda()
        and logits.is_cuda
        and logits.dtype == torch.float32
        and logits.ndim == 2
        and logits.stride(1) == 1
    )


@cache
def _plain_radix_default() -> bool:
    """The plain search exactly where the stock renorm is not the deterministic one:
    each rank samples only its own requests, so no two ranks must agree on the bits.
    There the kept set is still whole tie groups, but where the mass crossing top-p is
    within float rounding the cut may land a few tail tokens (or one tie group) higher or
    lower from call to call. Resolved once per process."""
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
    # The kernel takes any buffer of at least the bytes it asks for, aligned at its start.
    workspace = _workspace(logits.device, module.workspace_bytes(rows, vocab))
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
