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

Each round it reads the batch's sampling through ``DSparkBinding.round_sampling``,
not SGLang's sampling modules: a change there updates it, and this file's tests, in
the same PR.
"""

from __future__ import annotations

import logging
import pkgutil
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Protocol

import msgspec
import torch

from sglang.kernels.plugin_kernels.nvidia.spec import FLAG, SupportsDSparkRuntime
from sglang.srt.kernel_plugins.nvidia.binding import (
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
    "verify_executor": WorkerMember("_verify_executor", object),
    "draft_sampler": WorkerMember("_draft_sampler", object),  # set by init_cuda_graphs
    "draft_context": WorkerMember("_draft_context", Callable),
    "observe_acceptance": WorkerMember("_observe_acceptance", Callable),
    "commit_target_mamba_states": WorkerMember(
        "_commit_target_mamba_states_after_verify", Callable
    ),
}


# ---- Round: what a runtime reads of one decode round.


class RoundSampling(msgspec.Struct, frozen=True):
    """What a decode round's requests ask of sampling."""

    sampled: bool  # some row samples
    greedy: bool  # some row is greedy
    grammar: bool  # some request has a grammar
    logprobs: bool  # the batch returns logprobs
    # A stage edits the verify logits (grammar, penalties, logit bias, custom logit
    # processors, watermark, NaN sanitizing), or a sampling mask applies.
    edits_logits: bool
    truncates: bool  # some row truncates with top-k, top-p or min-p
    seeded: bool  # some request carries its own seed


class DSparkBinding:
    """A runtime's view of its worker: the bindings it declared, read by name, and
    the round methods."""

    __slots__ = ("_worker", "_names")

    def __init__(self, worker: DSparkWorkerV2, names: frozenset[str]) -> None:
        if unknown := sorted(names - BINDINGS.keys()):
            raise RuntimeError(f"{FLAG}: the DSPARK binding has no name {unknown}")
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

    # The round methods.

    @staticmethod
    def round_sampling(batch: ScheduleBatch) -> RoundSampling:
        info = batch.sampling_info
        facts = info.facts
        return RoundSampling(
            sampled=not facts.all_greedy,
            greedy=facts.any_greedy,
            grammar=batch.has_grammar,
            logprobs=batch.return_logprob,
            edits_logits=facts.edits_logits
            or info.sampling_mask_batch_indices is not None,
            truncates=facts.truncates,
            seeded=facts.seeded,
        )


def bind_dspark_runtime(
    worker: DSparkWorkerV2, target_model: torch.nn.Module
) -> Optional[DSparkRuntime]:
    """The runtime the target's build names, bound to ``worker``, or None for SGLang's
    round (flag off, no build, a build naming none, or attention DP, whose ranks hold
    different batches). Collective."""
    if not megakernel_enabled():
        return None
    built = built_megakernel(target_model)
    offers = isinstance(built, SupportsDSparkRuntime)
    path = built.dspark_runtime if offers else ""
    attn_dp = get_parallel().attn_dp_enabled
    megakernel_agree((path, attn_dp), what="DSPARK runtime")
    if built is not None and not offers and get_parallel().tp_rank == 0:
        logger.warning(
            "%s: the megakernel offers no DSpark runtime; DSpark phases run stock",
            FLAG,
        )
    if not path or attn_dp:
        return None

    runtime_cls = pkgutil.resolve_name(path)
    runtime = runtime_cls(
        DSparkBinding(worker, frozenset(runtime_cls.bindings)), built
    )
    megakernel_agree(
        (runtime.target_graph_runner is None, runtime.draft_graph_runner is None),
        what="DSPARK graph runners",
    )
    return runtime
