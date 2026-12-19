"""Host binding for the Kimi K3.1 megakernel's DFlash runtime.

A megakernel target build that runs the DFLASH decode round itself names its runtime
class by "module:attribute" (``spec.SupportsDFlashRuntime``). The DFLASH worker hands
that class three whole phases (``DFlashRuntime``) and keeps everything else.

The class declares two things, each checked against a table here:

* ``bindings``, the worker state it reads, from ``BINDINGS``. It reads them on demand
  through ``DFlashBinding.pull``.
* ``guards``, the value it expects for each setup key it depends on, from ``GUARDS``.
  ``DFlashGuard.unmet`` reads the actual values on every TP rank.

Each round it reads the batch's sampling, adjusts the verify logits and accepts through
``DFlashBinding``'s round methods, not SGLang's sampling or speculative modules: a
change there updates them, and this file's tests, in the same PR.

A name or key missing from a table raises at startup: the runtime and SGLang no
longer match. A guard value that differs declines the runtime instead (one warning
naming each key), and the worker runs its own round.
"""

from __future__ import annotations

import logging
import pkgutil
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Optional, Protocol

import msgspec
import torch

from sglang.kernels.plugin_kernels.megakernel.spec import SupportsDFlashRuntime
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import (
    built_megakernel,
    megakernel_agree,
    megakernel_enabled,
)
from sglang.srt.kernel_plugins.nvidia.settings import FLAG
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    get_exec,
    get_lora,
    get_memory,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
from sglang.srt.speculative.dflash_utils import (
    apply_dflash_simulated_acceptance,
    block_accept_tokens,
)
from sglang.srt.speculative.domino_corrector import (
    CorrectorContext,
    CorrectorDraftSampler,
    TransformerCorrector,
)
from sglang.srt.speculative.dspark_components.dspark_observability import (
    resolve_enabled_components,
)
from sglang.srt.speculative.ragged_verify import read_ragged_verify_mode
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_LEN,
    SIMULATE_ACC_METHOD,
    SIMULATE_ACC_TOKEN_MODE,
)
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.sampling_pipeline import VerifyStep
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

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

    # True: the runtime fills the target verify graph's inputs while the draft graph
    # replays, so the draft runner keeps its graph inputs private.
    plans_verify_beside_draft: bool

    def build_aux_store(self, **layout: Any) -> tuple[Optional[Any], Optional[str]]:
        """One kernel for a split aux store graph, ``(store, None)`` with ``launch`` and
        ``describe``, or ``(None, reason)`` to keep SGLang's writers."""


def runtime_plans_verify_beside_draft(runtime: Optional[DFlashRuntime]) -> bool:
    """Whether a bound runtime fills the target verify graph's inputs while the draft
    graph replays; read before the draft graph captures."""
    return runtime is not None and runtime.plans_verify_beside_draft


# ---- Binding: the worker state a runtime may read.


class WorkerMember(msgspec.Struct, frozen=True):
    attr: str  # the DFlashWorkerV2 attribute or method
    type: Any  # what pull checks the value against


BINDINGS: dict[str, WorkerMember] = {
    # set in __init__
    "block_size": WorkerMember("block_size", int),
    "device": WorkerMember("device", (str, torch.device)),  # "cuda": the server arg
    "mask_token_id": WorkerMember("_mask_token_id", int),
    "noise_embed_scale": WorkerMember("_noise_embed_scale", float),
    "batched_small_copy": WorkerMember("_batched_small_copy", bool),
    "draft_model": WorkerMember("draft_model", torch.nn.Module),
    "draft_model_runner": WorkerMember("draft_model_runner", object),
    "draft_parallel_layout": WorkerMember("draft_parallel_layout", object),
    "draft_block_spec_info": WorkerMember("_draft_block_spec_info", object),
    "target_worker": WorkerMember("target_worker", object),
    "target_logits_processor": WorkerMember(
        "_target_logits_processor", (LogitsProcessor, type(None))
    ),
    "sim_acc_rng": WorkerMember(
        "_simulated_acc_len_rng", (torch.Generator, type(None))
    ),
    # the corrector head, and its per-request window (set by alloc_memory_pool)
    "corrector": WorkerMember("corrector", (TransformerCorrector, type(None))),
    "corrector_context": WorkerMember(
        "corrector_context", (CorrectorContext, type(None))
    ),
    # the corrector's draft sampler (set by init_cuda_graphs before the runtime's
    # draft_sampler): a runtime may give it another implementation of its scores
    "corrector_sampler": WorkerMember(
        "_corrector_sampler", (CorrectorDraftSampler, type(None))
    ),
    # set by init_attention_backends
    "need_mamba_verify_commit": WorkerMember("_need_mamba_verify_commit", bool),
    # the stock round's helpers
    "compute_compact_draft_seq_lens": WorkerMember(
        "_compute_compact_draft_seq_lens", Callable
    ),
    "fill_compact_seq_lens_cpu_bound": WorkerMember(
        "_fill_compact_seq_lens_cpu_bound", Callable
    ),
    "rebuild_compact_draft_cache": WorkerMember(
        "_rebuild_compact_draft_cache", Callable
    ),
    "accept_block": WorkerMember("_accept_block", Callable),
    # the stock round's phases, for a runtime that composes its round from both
    "draft_sampler": WorkerMember(
        "_unwrapped_draft_sampler", object
    ),  # set by init_cuda_graphs
    "append_target_hidden_decode": WorkerMember(
        "_append_target_hidden_decode", Callable
    ),
    "aux_overlap": WorkerMember("_aux_overlap", bool),
    "join_aux": WorkerMember("_join_aux", Callable),
    "aux_done": WorkerMember("_aux_done", (torch.cuda.Event, type(None))),
    "selector_sampling_accept": WorkerMember("_selector_sampling_accept", Callable),
    "update_target_mamba_state_after_verify": WorkerMember(
        "_update_target_mamba_state_after_verify", Callable
    ),
    # the draft KV ring (set by alloc_memory_pool): a round that binds it writes the
    # draft forward's and the aux's block rows at its block_locs
    "draft_kv_ring": WorkerMember("draft_kv_ring", (DFlashDraftKVRing, type(None))),
    # the aux append split around the accept: the projection on the aux side stream
    # (False: not served, append in one piece), then the committed rows' store after
    # the accept (aux_done as for the one-piece append)
    "aux_project": WorkerMember("_aux_project_decode", Callable),
    "aux_store": WorkerMember("_aux_store_decode", Callable),
}
# The corrector's state; a runtime that binds both serves corrector drafts.
CORRECTOR_BINDINGS = frozenset({"corrector", "corrector_context"})


# ---- Round: what a runtime reads of one decode round.


class RoundSampling(msgspec.Struct, frozen=True):
    """What a decode round's requests ask of sampling."""

    sampled: bool  # some row samples (not every row is greedy)
    grammar: bool  # some request has a grammar
    logprobs: bool  # the batch returns logprobs
    # A stage edits the verify logits (grammar, penalties, logit bias, custom logit
    # processors, watermark, NaN sanitizing), or a sampling mask applies.
    edits_logits: bool
    truncates: bool  # some row truncates with top-k, top-p or min-p


class SamplingParams(msgspec.Struct, frozen=True):
    """A sampled round's per-request parameters, [bs] each."""

    temperatures: torch.Tensor
    greedy_mask: torch.Tensor  # bool: the request is greedy (top_k 1)


class RoundAccept(NamedTuple):
    """A round's accept, per request [bs]: the first ``num_correct_drafts`` drafts
    match the target and ``bonus_tokens`` follows them; the first ``commit_lens``
    (``num_correct_drafts + 1``) of ``tokens`` [bs, block] commit."""

    num_correct_drafts: torch.Tensor
    commit_lens: torch.Tensor
    bonus_tokens: torch.Tensor
    tokens: torch.Tensor
    new_seq_lens: torch.Tensor  # prefix_lens + commit_lens (or the simulated lengths)


class RoundVerify:
    """SGLang's sampling stages over one round's verify logits."""

    __slots__ = ("_step",)

    def __init__(self, step: VerifyStep) -> None:
        self._step = step

    def adjust(
        self, logits_output: LogitsProcessorOutput
    ) -> tuple[torch.Tensor, SamplingBatchInfo]:
        """The logits and sampling info for the accept: the stages' output when a
        stage edits the logits, else the model's logits and the batch's info. A round
        a runtime serves has no grammar or custom logit processor (``RoundSampling``),
        so it needs no host tree or grammar barrier."""
        return self._step.adjust(logits_output, host_tree=None, barrier=None)


class DFlashBinding:
    """A runtime's view of its worker: the bindings it declared, read by name, and
    the round methods."""

    __slots__ = ("_worker", "_names")

    def __init__(self, worker: DFlashWorkerV2, names: frozenset[str]) -> None:
        if unknown := sorted(names - BINDINGS.keys()):
            raise RuntimeError(f"{FLAG}: the DFLASH binding has no name {unknown}")
        self._worker = worker
        self._names = names

    @property
    def names(self) -> frozenset[str]:
        return self._names

    def pull(self, name: str) -> Any:
        if name not in self._names:
            raise KeyError(f"the DFLASH runtime pulls {name!r} without declaring it")
        member = BINDINGS[name]
        # Not through the worker's __getattr__, which falls back to the target worker.
        value = object.__getattribute__(self._worker, member.attr)
        if not isinstance(value, member.type):
            raise TypeError(
                f"DFLASH binding {name!r} is {type(value).__name__}, not {member.type}"
            )
        return value

    # The round methods.

    @staticmethod
    def round_sampling(batch: ScheduleBatch) -> RoundSampling:
        info = batch.sampling_info
        if info is None:
            return RoundSampling(
                sampled=False,
                grammar=batch.has_grammar,
                logprobs=batch.return_logprob,
                edits_logits=False,
                truncates=False,
            )
        facts = info.facts
        return RoundSampling(
            sampled=not facts.all_greedy,
            grammar=batch.has_grammar,
            logprobs=batch.return_logprob,
            edits_logits=facts.edits_logits
            or info.sampling_mask_batch_indices is not None,
            truncates=facts.truncates,
        )

    @staticmethod
    def sampling_params(
        sampling_info: Optional[SamplingBatchInfo], bs: int
    ) -> Optional[SamplingParams]:
        """The first ``bs`` requests' parameters, or None when every row is greedy."""
        if sampling_info is None or sampling_info.facts.all_greedy:
            return None
        return SamplingParams(
            temperatures=sampling_info.temperatures.view(-1)[:bs],
            greedy_mask=(sampling_info.top_ks <= 1).view(-1)[:bs],
        )

    def finish_deferred_gather(
        self, logits_output: LogitsProcessorOutput
    ) -> Optional[torch.Tensor]:
        lp = self._worker._target_logits_processor
        layout = logits_output.next_token_logits_layout
        if lp is not None and layout is not None and layout.kind == "vocab":
            return lp.materialize_deferred_logits(logits_output)
        return logits_output.next_token_logits

    def bind_verify(
        self, batch: ScheduleBatch, draft_tokens: torch.Tensor, positions: torch.Tensor
    ) -> Optional[RoundVerify]:
        """The verify's sampling stages over the block ``draft_tokens`` [bs, block] at
        ``positions`` (same shape); None for a batch without sampling info. Bind
        before the target verify launches."""
        if batch.sampling_info is None:
            return None
        pipeline = self._worker.target_worker.model_runner.sampling_pipeline
        return RoundVerify(
            pipeline.bind_verify(
                batch, VerifyRows.block(draft_tokens, positions=positions)
            )
        )

    def greedy_accept(
        self,
        *,
        candidates: torch.Tensor,
        target_predict: torch.Tensor,
        next_token_logits: Optional[torch.Tensor],
        sampling_info: Optional[SamplingBatchInfo],
        draft_input: Any,
        prefix_lens: torch.Tensor,
    ) -> RoundAccept:
        """The worker's accept of ``candidates`` [bs, block] against the target's
        argmax ``target_predict``; ``next_token_logits`` feeds only the simulated
        acceptance (None when the round kept a vocab shard)."""
        accept = self._worker._accept_block(
            candidates=candidates,
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            draft_input=draft_input,
            prefix_lens=prefix_lens,
            bs=candidates.shape[0],
            target_predict=target_predict,
        )
        return RoundAccept(
            num_correct_drafts=accept.num_correct_drafts,
            commit_lens=accept.accept_lens,
            bonus_tokens=accept.bonus_tokens,
            tokens=accept.tokens,
            new_seq_lens=accept.new_seq_lens,
        )

    def commit_block(
        self,
        *,
        candidates: torch.Tensor,
        num_correct_drafts: torch.Tensor,
        bonus_tokens: torch.Tensor,
        prefix_lens: torch.Tensor,
        target_predict: Optional[torch.Tensor],
        next_token_logits: Optional[torch.Tensor],
    ) -> RoundAccept:
        """The committed tokens of an accept a runtime decided itself (e.g. a sampled
        accept), as the worker's accept commits them, with its simulated acceptance."""
        tokens, commit_lens = block_accept_tokens(
            candidates, num_correct_drafts, bonus_tokens
        )
        new_seq_lens = None
        if SIMULATE_ACC_LEN > 0:
            new_seq_lens = apply_dflash_simulated_acceptance(
                candidates=candidates,
                target_predict=target_predict,
                num_correct_drafts=num_correct_drafts,
                accept_lens=commit_lens,
                bonus_tokens=bonus_tokens,
                accept_tokens=tokens,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_method=SIMULATE_ACC_METHOD,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                next_token_logits=next_token_logits,
                generator=self._worker._simulated_acc_len_rng,
                prefix_lens=prefix_lens,
                new_seq_lens=None,
            )
        if new_seq_lens is None:
            new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
        return RoundAccept(
            num_correct_drafts=num_correct_drafts,
            commit_lens=commit_lens,
            bonus_tokens=bonus_tokens,
            tokens=tokens,
            new_seq_lens=new_seq_lens,
        )


# ---- Guard: the setup values a runtime may depend on, read at the end of __init__.

GUARDS: dict[str, Callable[[DFlashWorkerV2], Any]] = {
    # parallelism and model
    "platform": lambda w: "cuda" if is_cuda() else "other",
    "tp_size": lambda w: get_parallel().tp_size,
    "pp_size": lambda w: get_parallel().pp_size,
    "attn_dp": lambda w: get_parallel().attn_dp_enabled,
    "dtype": lambda w: str(w.model_runner.model_config.dtype),
    "page_size": lambda w: get_schedule().page_size,
    "recurrent_target": lambda w: (
        mambaish_config(w.model_runner.model_config) is not None
    ),
    # the draft and its worker
    "draft_architectures": lambda w: tuple(
        w.draft_model_runner.model_config.hf_config.architectures
    ),
    "draft_kv_cache_dtype": lambda w: get_spec().speculative_draft_kv_cache_dtype,
    "block_size": lambda w: int(w.block_size),
    "compact_draft_cache": lambda w: w.use_compact_draft_cache,
    "draft_kv_ring": lambda w: w.draft_kv_ring is not None,
    "selector_draft": lambda w: w.selector is not None,
    "selector_sampling": lambda w: w._selector_sampling_enabled,
    "lilicorr": lambda w: w.lilicorr is not None,
    "domino": lambda w: w._is_domino,
    "corrector": lambda w: w.corrector is not None,
    "block_verification": lambda w: w._block_verification,
    "replicated_embed": lambda w: w._full_embed_gpu is not None,
    "aux_graph": lambda w: w._use_aux_graph,
    # graphs, verify and envs
    "decode_cuda_graph_bs": lambda w: (
        None
        if (decode := get_exec().graph.cuda_graph_config.decode).backend
        == Backend.DISABLED
        else tuple(sorted(decode.bs))
    ),
    "ragged_verify_mode": lambda w: read_ragged_verify_mode().value,
    "eager_draft_sampler": lambda w: envs.SGLANG_DFLASH_EAGER_DRAFT_SAMPLER.get(),
    "defer_plain_gather_refused": lambda w: (
        envs.SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER.is_set()
        and not envs.SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER.get()
    ),
    "info_dump": lambda w: bool(resolve_enabled_components()),
    # cache features
    "hierarchical_cache": lambda w: get_memory().enable_hierarchical_cache,
    "hisparse": lambda w: get_memory().enable_hisparse,
    "lora": lambda w: bool(get_lora().enable_lora),
}


class DFlashGuard:
    """The setup values a runtime expects, checked against the running setup."""

    __slots__ = ("_expected",)

    def __init__(self, expected: Mapping[str, Any]) -> None:
        if unknown := sorted(expected.keys() - GUARDS.keys()):
            raise RuntimeError(f"{FLAG}: the DFLASH guard has no key {unknown}")
        self._expected = dict(sorted(expected.items()))

    def unmet(self, worker: DFlashWorkerV2) -> list[str]:
        """Each key whose value differs; collective, so every rank agrees."""
        actual = {key: GUARDS[key](worker) for key in self._expected}
        megakernel_agree(list(actual.items()), what="DFLASH guard values")
        return [
            f"{key} is {actual[key]!r}, expected {expected!r}"
            for key, expected in self._expected.items()
            if actual[key] != expected
        ]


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
