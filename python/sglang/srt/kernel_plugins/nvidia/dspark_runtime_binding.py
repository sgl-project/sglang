"""Host binding for a megakernel's DSpark runtime.

A megakernel target build that runs the DSPARK decode round itself names its runtime
class by "module:attribute" (``spec.SupportsDSparkRuntime``). The DSPARK worker hands
that class three whole phases (``DSparkRuntime``) and keeps everything else.

The class declares ``bindings``, the worker state it reads, from ``BINDINGS``, and
reads them on demand through ``DSparkBinding.pull``. A name missing from the table
raises at startup: the runtime and SGLang no longer match.

The runtime's graphs are its own ``DecodeCudaGraphRunner`` subclasses
(``target_graph_runner``, ``draft_graph_runner``), which the worker installs on the
two model runners before either graph captures.
"""

from __future__ import annotations

import logging
import pkgutil
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Protocol

import msgspec
import torch

from sglang.kernels.plugin_kernels.megakernel.spec import SupportsDSparkRuntime
from sglang.srt.kernel_plugins.megakernel import model_forward_enabled
from sglang.srt.kernel_plugins.nvidia.binding import (
    active_flag,
    built_megakernel,
    megakernel_agree,
    megakernel_enabled,
)
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

logger = logging.getLogger(__name__)


class DSparkRuntime(Protocol):
    """The class a megakernel build names; the worker calls the three phases."""

    bindings: ClassVar[frozenset[str]]
    # The DecodeCudaGraphRunner subclasses that capture the target verify graphs and
    # the draft graphs; None keeps SGLang's runner.
    target_graph_runner: Optional[type]
    draft_graph_runner: Optional[type]

    def __init__(self, binding: DSparkBinding, built: Any) -> None:
        """End of the worker's ``__init__``, before the KV pools are sized and either
        graph captures."""

    def decode_round(
        self,
        batch: ScheduleBatch,
        *,
        on_publish: Optional[Callable[..., None]],
    ) -> Optional[GenerationBatchResult]:
        """The decode branch of ``forward_batch_generation``. None, decided alike on
        every TP rank before any launch, runs SGLang's round."""

    def reset_cache(self) -> None:
        """The worker's ``clear_cache_pool``: the KV slots were just freed."""


# ---- Binding: the worker state a runtime may read.


class WorkerMember(msgspec.Struct, frozen=True):
    attr: str  # the DSparkWorkerV2 attribute or method
    type: Any  # what pull checks the value against


BINDINGS: dict[str, WorkerMember] = {
    # set in __init__
    "device": WorkerMember("device", (str, torch.device)),  # "cuda": the server arg
    "gamma": WorkerMember("gamma", int),
    "verify_num_draft_tokens": WorkerMember("verify_num_draft_tokens", int),
    "target_worker": WorkerMember("target_worker", object),
    "target_model_runner": WorkerMember("model_runner", object),
    "draft_model_runner": WorkerMember("draft_model_runner", object),
    "draft_model": WorkerMember("draft_model", torch.nn.Module),
    "kv_injector": WorkerMember("_kv_injector", object),
    "tp_sync": WorkerMember("_tp_sync", object),
    "verify_planner": WorkerMember("_verify_planner", object),
    "observers": WorkerMember("_observers", object),
    "simulated_correct_len": WorkerMember(
        "_simulated_num_correct_drafts", (torch.Tensor, type(None))
    ),
    "simulated_acc_len_rng": WorkerMember(
        "_simulated_acc_len_rng", (torch.Generator, type(None))
    ),
    # the stock round's phases, for a runtime that composes its round from both
    "proposer": WorkerMember("_proposer", object),
    "draft_sampler": WorkerMember("_draft_sampler", object),  # set by init_cuda_graphs
    "greedy_draft": WorkerMember("_greedy_draft", bool),
    "sharded_accept": WorkerMember("_sharded_accept", bool),
    "set_draft_sampler_buffers": WorkerMember("set_draft_sampler_buffers", Callable),
    "draft_context": WorkerMember("_draft_context", Callable),
    "observe_acceptance": WorkerMember("_observe_acceptance", Callable),
    # the stock round's verify-window inputs (alloc_verify_window)
    "block_pos_offsets": WorkerMember("_block_pos_offsets", torch.Tensor),
    "prepare_inputs_once": WorkerMember("_prepare_inputs_once", bool),
    "commit_target_mamba_states": WorkerMember(
        "_commit_target_mamba_states_after_verify", Callable
    ),
}


class DSparkBinding:
    """A runtime's view of its worker: the bindings it declared, read by name."""

    __slots__ = ("_worker", "_names")

    def __init__(self, worker: DSparkWorkerV2, names: frozenset[str]) -> None:
        if unknown := sorted(names - BINDINGS.keys()):
            raise RuntimeError(
                f"{active_flag()}: the DSPARK binding has no name {unknown}"
            )
        self._worker = worker
        self._names = names

    def pull(self, name: str) -> Any:
        if name not in self._names:
            raise KeyError(f"the DSPARK runtime pulls {name!r} without declaring it")
        member = BINDINGS[name]
        # Not through the worker's __getattr__, which falls back to the target worker.
        value = object.__getattribute__(self._worker, member.attr)
        if not isinstance(value, member.type):
            raise TypeError(
                f"DSPARK binding {name!r} is {type(value).__name__}, not {member.type}"
            )
        return value


def bind_dspark_runtime(
    worker: DSparkWorkerV2, target_model: torch.nn.Module
) -> Optional[DSparkRuntime]:
    """The runtime the target's build names, bound to ``worker``, or None for SGLang's
    round (flag off, no build, a build naming none, or attention DP, whose ranks hold
    different batches). Collective. Under --enable-amd-monokernel the AMD build may
    name a runtime too."""
    if model_forward_enabled() or megakernel_enabled():
        built = built_megakernel(target_model)
    else:
        from sglang.srt.kernel_plugins.amd.binding import (
            amd_monokernel_enabled,
            built_monokernel,
        )

        if not amd_monokernel_enabled():
            return None
        built = built_monokernel(target_model)
    offers = isinstance(built, SupportsDSparkRuntime)
    path = built.dspark_runtime if offers else ""
    attn_dp = get_parallel().attn_dp_enabled
    megakernel_agree((path, attn_dp), what="DSPARK runtime")
    if built is not None and not offers and get_parallel().tp_rank == 0:
        logger.info(
            "%s: the megakernel offers no DSpark runtime; DSpark phases run stock",
            active_flag(),
        )
    if path and attn_dp and get_parallel().tp_rank == 0:
        logger.info(
            "%s: DSpark phases run stock under attention DP, whose ranks hold "
            "different batches",
            active_flag(),
        )
    if not path or attn_dp:
        return None

    runtime_cls = pkgutil.resolve_name(path)
    runtime = runtime_cls(DSparkBinding(worker, frozenset(runtime_cls.bindings)), built)
    megakernel_agree(
        (runtime.target_graph_runner is None, runtime.draft_graph_runner is None),
        what="DSPARK graph runners",
    )
    return runtime
