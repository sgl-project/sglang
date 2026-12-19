"""Host binding for the Kimi K3.1 megakernel's DFlash runtime.

A megakernel target build that runs the DFLASH decode round itself names its runtime
class by "module:attribute" (``spec.SupportsDFlashRuntime``). The DFLASH worker hands
that class three whole phases (``DFlashRuntime``) and keeps everything else.

The class declares two things, each checked against a table in
``sglang.srt.kernel_plugins.nvidia.dflash_binding``:

* ``bindings``, the worker state it reads, from ``BINDINGS``. It reads them on demand
  through ``DFlashBinding.pull``, and each round through its round methods.
* ``guards``, the value it expects for each setup key it depends on, from ``GUARDS``.
  ``DFlashGuard.unmet`` reads the actual values on every TP rank.

A name or key missing from a table raises at startup: the runtime and SGLang no
longer match. A guard value that differs declines the runtime instead (one warning
naming each key), and the worker runs its own round.
"""

from __future__ import annotations

import logging
import pkgutil
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Protocol

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import SupportsDFlashRuntime
from sglang.srt.kernel_plugins.nvidia.binding import (
    built_megakernel,
    megakernel_agree,
    megakernel_enabled,
)
from sglang.srt.kernel_plugins.nvidia.dflash_binding import (
    BINDINGS,
    CORRECTOR_BINDINGS,
    GUARDS,
    DFlashBinding,
    DFlashGuard,
    RoundAccept,
    RoundSampling,
    RoundVerify,
    SamplingParams,
    WorkerMember,
)
from sglang.srt.kernel_plugins.nvidia.settings import FLAG
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

__all__ = [
    "BINDINGS",
    "CORRECTOR_BINDINGS",
    "GUARDS",
    "DFlashBinding",
    "DFlashGuard",
    "DFlashRuntime",
    "RoundAccept",
    "RoundSampling",
    "RoundVerify",
    "SamplingParams",
    "WorkerMember",
    "bind_dflash_runtime",
]

logger = logging.getLogger(__name__)


class DFlashRuntime(Protocol):
    """The class a megakernel build names; the worker calls the three phases."""

    bindings: ClassVar[frozenset[str]]
    guards: ClassVar[Mapping[str, Any]]
    draft_graph_tail_hook: Optional[Callable[..., None]]

    def __init__(self, binding: DFlashBinding, built: Any) -> None:
        """End of the worker's ``__init__``, before the KV pools are sized."""

    def draft_sampler(self, lm_head: Any) -> Optional[Any]:
        """Before the draft graph captures; None keeps SGLang's sampler."""

    def decode_round(
        self,
        batch: ScheduleBatch,
        *,
        on_publish: Optional[Callable[..., None]],
    ) -> Optional[GenerationBatchResult]:
        """The decode branch of ``forward_batch_generation``. None, decided alike on
        every TP rank before any launch, runs SGLang's round. A runtime that binds
        ``join_aux`` lets SGLang's aux append run on its side stream: it joins the
        pending append before its draft forward, and returns ``aux_done`` as the
        result's ``side_stream_done`` after appending there itself. A round that
        applies the grammar mask or custom logit processors passes
        ``target_worker.sampling_barrier`` to ``VerifyStep.adjust``."""


def bind_dflash_runtime(
    worker: DFlashWorkerV2, target_model: torch.nn.Module
) -> Optional[DFlashRuntime]:
    """The runtime the target's build names, bound to ``worker``, or None for SGLang's
    round (flag off, no build, a build naming none, or a guard value that differs).
    Collective."""
    if not megakernel_enabled():
        return None
    built = built_megakernel(target_model)
    offers = isinstance(built, SupportsDFlashRuntime)
    path = built.dflash_runtime if offers else ""
    megakernel_agree(path, what="DFLASH runtime")
    tp0 = get_parallel().tp_rank == 0
    if built is not None and not offers and tp0:
        logger.warning(
            "%s: the megakernel offers no DFlash runtime; DFlash phases run stock",
            FLAG,
        )
    if not path:
        return None

    runtime_cls = pkgutil.resolve_name(path)
    binding = DFlashBinding(worker, frozenset(runtime_cls.bindings))
    # A runtime that does not bind the corrector's state never fills its window, so
    # it serves no corrector draft.
    defaults = {}
    if not CORRECTOR_BINDINGS <= binding.names:
        defaults["corrector"] = False
    unmet = DFlashGuard({**defaults, **runtime_cls.guards}).unmet(worker)
    if unmet:
        if tp0:
            logger.warning(
                "%s: %s does not serve this DFLASH setup (%s); DFlash phases run stock",
                FLAG,
                path,
                "; ".join(unmet),
            )
        return None
    return runtime_cls(binding, built)
