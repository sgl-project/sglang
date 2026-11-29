# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The DFlash runtime of the Kimi K3.1 target (``BuiltK31Verify.dflash_runtime``).

SGLang's DFlash worker binds it through
``sglang.srt.kernel_plugins.nvidia.kimi_k31_dflash_binding`` and hands it three whole
phases:

* ``__init__(binding, built)``: the end of the worker's ``__init__``, before the KV pools
  are sized, so the sampled accept's and the rank-0 broadcast's builds come out of the
  KV budget. Collective.
* ``draft_sampler(lm_head)``: before the draft cuda graph captures. It picks each phase
  of the round, logs them once on TP rank 0, and returns the megakernel head that
  proposes inside the draft graph when the draft chain's head serves every captured
  graph (else None: the worker folds its own sampler in). Collective.
* ``decode_round(batch, ...)``: the whole decode round, on every target TP rank, each
  phase on the megakernel where the build and the setup serve it, else SGLang's own
  (read through the binding, called, not copied):

      draft graph replay (MK chain + head, or SGLang's draft with its sampler: the
      selector's, or the transformer corrector's, which reads its context window) ->
      target verify graph (MK) -> accept: SGLang's greedy accept on the target's argmax;
      a sampled batch on the MK sampled accept, or SGLang's sampled accept (top-k/top-p,
      block verification, a corrector's candidate pool) and the MK rank-0 broadcast of
      its decision -> simulated acceptance -> recurrent-state commit (MK KDA commit, or
      SGLang's) -> publish -> aux append (MK aux graph on the main stream, or SGLang's
      aux graph, which also writes the corrector's window and the draft KV ring's or the
      draft window ring's rows)

  It returns None, launching nothing, for a round no phase serves (``_unserved`` names
  the reason, logged once per reason on TP rank 0); SGLang then runs its own round.
  Every condition is the same on every rank.

It reads the worker only through the names it binds (``bindings``). It declares no
setup guards: what it serves is what the megakernel build and SGLang's bound phases
offer. The target build refuses setups its kernels do not support (``SPEC``) and names
this runtime whenever it is built; the draft chain's offers (rows, head requests,
widths) decide where the megakernel draft and aux run. Binding SGLang's corrector and
its window (sglang#52165) is what lets SGLang bind it for a corrector draft; binding
the draft KV ring is what lets it run with one, and binding the draft window ring (a
sliding-window MLA draft that attends rank-local under DCP) what lets SGLang bind it for
such a draft: the round fills each new request slot's window and writes the draft
block's and the aux's rows at the ring's locations, as SGLang's round does.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import torch
from sglang.kernels.ops.memory.small_copy import try_small_copy
from sglang.kernels.ops.speculative.dflash import (
    _prepare_dflash_draft_block_unchecked,
)
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import (
    built_megakernel,
    megakernel_agree,
)
from sglang.srt.kernel_plugins.nvidia.kimi_k31_dflash_binding import BINDINGS
from sglang.srt.layers.dp_attention import require_mlp_sync
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    enable_num_token_non_padded,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.sampling.sampling_batch_info import adjusts_logits
from sglang.srt.speculative.dflash_info import DFlashVerifyInput

try:  # an SGLang with the one-launch draft block prep (L2; SGLANG_OPTIONAL_READS)
    from sglang.kernels.ops.speculative.dflash_block_prep import (
        prepare_dflash_draft_block_embed,
    )
except ImportError:  # pragma: no cover
    prepare_dflash_draft_block_embed = None
from sglang.srt.speculative.dflash_utils import apply_dflash_simulated_acceptance
from sglang.srt.speculative.dflash_worker_v2 import (
    _commit_accept,
    _is_all_greedy,
    _resolve_dflash_embedding_module,
)
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_LEN,
    SIMULATE_ACC_METHOD,
    SIMULATE_ACC_TOKEN_MODE,
    draft_tp_context,
)
from sglang.srt.speculative.target_verify import adjust_verify_logits

from .aux_graphs import AuxGraphs
from .commit import KdaCommit
from .corrector import MegakernelCorrectorDraftSampler, build_corrector_sampler
from .protocol import DRAFT_CHAINS, NO_DRAFT_CHAIN, offered
from .sampler import MegakernelSelectorDraftSampler
from .topp_accept import TopPAcceptPhase

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

# The SGLang names this module reads, by file under the sglang package; test/unit/test_contract.py pins them.
SGLANG_READS = {
    "kernels/ops/memory/small_copy.py": ("try_small_copy",),
    "kernels/ops/speculative/dflash.py": ("_prepare_dflash_draft_block_unchecked",),
    "srt/kernel_plugins/nvidia/binding.py": ("built_megakernel", "megakernel_agree"),
    "srt/kernel_plugins/nvidia/kimi_k31_dflash_binding.py": ("BINDINGS",),
    "srt/layers/dp_attention.py": ("require_mlp_sync",),
    "srt/lora/layers.py": ("unwrap_lora_layer",),
    "srt/managers/utils.py": ("GenerationBatchResult",),
    "srt/mem_cache/kv/alloc/id_space.py": ("IdSpaceKind", "SLIDING_WINDOW"),
    "srt/mem_cache/kv/alloc/iteration_ids.py": ("write_ids", "reads_from", "bind"),
    "srt/mem_cache/kv/alloc/runner_ids.py": ("plan", "space"),
    "srt/model_executor/forward_batch_info.py": (
        "ForwardBatch",
        "enable_num_token_non_padded",
        "mark_forward_metadata_ready",
    ),
    "srt/model_executor/forward_mode.py": ("CaptureHiddenMode", "ForwardMode"),
    # R4-D: the draft forward planned ahead (as prepare_for_verify plans the verify)
    "srt/model_executor/model_runner.py": (
        "capture_head_hooks",
        "decode_cuda_graph_runner",
        "token_to_kv_pool_allocator",
    ),
    "srt/model_executor/runner/decode_cuda_graph_runner.py": (
        "can_run_graph",
        "load_batch",
    ),
    "srt/runtime_context.py": (
        "get_disagg",
        "get_exec",
        "get_parallel",
        "get_schedule",
        "get_spec",
    ),
    # the start-up pre-warm: its rank sync (_ranks_in_step) and the tree page (_tree_page)
    "srt/arg_groups/fields/parallel.py": ("tp_group", "dcp_enabled"),
    "srt/distributed/parallel_state.py": ("world_size", "device_group"),
    "srt/mem_cache/allocator/base.py": ("page_size",),
    "srt/arg_groups/fields/disagg.py": ("disaggregation_mode",),
    "srt/mem_cache/memory_pool.py": ("req_generation",),
    "srt/speculative/domino_corrector.py": (
        "verify_locs",
        "start_windows",
        "sampling_enabled",
    ),
    "srt/speculative/dflash_draft_ring.py": ("block_locs",),
    "srt/environ.py": ("envs", "SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER"),
    "srt/arg_groups/fields/*.py": (
        "speculative_draft_window_size",
        "speculative_dflash_draft_kv_ring",
        "speculative_use_block_verification",
    ),
    "srt/speculative/dflash_info.py": ("DFlashVerifyInput", "prepare_for_verify"),
    "srt/speculative/dflash_utils.py": (
        "apply_dflash_simulated_acceptance",
        "is_domino",
    ),
    "srt/speculative/dflash_worker_v2.py": (
        "_commit_accept",
        "_is_all_greedy",
        "_resolve_dflash_embedding_module",
    ),
    "srt/speculative/target_verify.py": ("adjust_verify_logits",),
    "srt/speculative/draft_worker_common.py": ("make_draft_input_v2",),
    "srt/speculative/spec_info.py": ("SpeculativeAlgorithm",),
    "srt/speculative/spec_utils.py": (
        "SIMULATE_ACC_LEN",
        "SIMULATE_ACC_METHOD",
        "SIMULATE_ACC_TOKEN_MODE",
        "draft_tp_context",
    ),
    "srt/layers/logits_processor.py": (
        "vocab_size",
        "final_logit_softcapping",
        "defer_plain_gather",
        "is_deferred_shard",
        "deferred_argmax",
        "finish_deferred_gather",
    ),
    "srt/layers/vocab_parallel_embedding.py": ("num_embeddings_per_partition",),
    "srt/models/dflash.py": ("candidate_selector", "draft_config", "top_k"),
    "srt/managers/schedule_batch.py": (
        "ScheduleBatch",
        "has_grammar",
        "return_logprob",
        "can_run_decode_cuda_graph",
        "out_cache_loc",
        "reqs",
        "kv_allocated_len",
    ),
    "srt/sampling/sampling_batch_info.py": (
        "adjusts_logits",
        "temperatures",
        "need_top_k_sampling",
        "need_top_p_sampling",
        "sampling_mask_batch_indices",
        "has_custom_logit_processor",
    ),
}
# SGLang's rank-local draft window ring, bound only where SGLang has it
# (DFLASH_WINDOW_RING_BINDINGS); test/unit/test_contract.py pins it where present.
# R4-D: an SGLang that keeps a draft runner's graph inputs private where the runtime
# plans the verify beside the draft graph marks the runner (its process-wide input
# pool shares them with the target's same-width verify inputs otherwise).
# L2: the draft block's inputs, an unpaged ring's locs and its noise embedding in one launch, where SGLang has
# the op and the peer-gather embedding table (_fused_block_prep falls back to the separate ops otherwise).
SGLANG_OPTIONAL_READS = {
    "kernels/ops/speculative/dflash_block_prep.py": ("prepare_dflash_draft_block_embed",),
    "srt/layers/peer_embedding.py": ("_peer_gather",),
    "srt/speculative/dflash_draft_ring.py": ("paged", "rows_per_req", "dcp_size"),
    "srt/speculative/dflash_draft_window_ring.py": ("fill_new_requests", "block_locs"),
    "srt/model_executor/runner/decode_cuda_graph_runner*.py": (
        '"private_graph_inputs"',
    ),
}
# SGLang code moved here (test/unit/test_contract.py): while SGLang still defines it,
# its digest must match. _plain_deferral_refused, _arm_plain_deferral and
# _prepare_megakernel_sampled_accept are copies; the head attach, the aux offer and the
# sampled-accept gate are draft_sampler, __init__ and _unserved.
SGLANG_MOVED = {
    "srt/speculative/dflash_worker_v2.py:DFlashWorkerV2._prepare_megakernel_sampled_accept": "f1c3d06541d47fdf",
    "srt/speculative/dflash_worker_v2.py:DFlashWorkerV2._plain_deferral_refused": "a926ed410dfdf354",
    "srt/speculative/dflash_worker_v2.py:DFlashWorkerV2._arm_plain_deferral": "a4940f4de693d0f9",
    "srt/speculative/dflash_worker_v2.py:DFlashWorkerV2._maybe_attach_megakernel_head": "7a08ff6f804278e0",
    "srt/speculative/dflash_worker_v2.py:DFlashWorkerV2._maybe_megakernel_aux": "092aaae84c5d6358",
    "srt/speculative/dflash_worker_v2.py:DFlashWorkerV2._can_megakernel_sample": "b4b2f0926f05c18f",
}
# What this runtime pulls from SGLang's DFlash worker (kimi_k31_dflash_binding.BINDINGS)
# and the guard values it serves (kimi_k31_dflash_binding.GUARDS);
# test/unit/test_contract.py pins both against SGLang's binding.
DFLASH_BINDINGS = frozenset(
    {
        "block_size",
        "device",
        "mask_token_id",
        "noise_embed_scale",
        "batched_small_copy",
        "draft_model",
        "draft_model_runner",
        "draft_parallel_layout",
        "draft_block_spec_info",
        "target_worker",
        "target_logits_processor",
        "sim_acc_rng",
        "need_mamba_verify_commit",
        "compute_compact_draft_seq_lens",
        "fill_compact_seq_lens_cpu_bound",
        "rebuild_compact_draft_cache",
        "accept_block",
    }
)
# SGLang's own phases, which the round runs where the megakernel does not serve one
# (an SGLang without them binds none: test/unit/test_contract.py pins all or none).
DFLASH_STOCK_BINDINGS = frozenset(
    {
        "draft_sampler",
        "append_target_hidden_decode",
        "aux_overlap",
        "join_aux",
        "aux_done",
        "selector_sampling_accept",
        "update_target_mamba_state_after_verify",
    }
)
# SGLang's transformer corrector and its per-request context window (sglang#52165):
# a corrector draft proposes on SGLang's corrector sampler, which reads the window,
# and the round's aux writes it. Binding both is what lets SGLang bind this runtime
# for such a draft; an SGLang without them binds none (test/unit/test_contract.py
# pins all or none).
DFLASH_CORRECTOR_BINDINGS = frozenset({"corrector", "corrector_context"})
# SGLang's corrector sampler, built for the megakernel rollout's sampler to run on: an
# SGLang without it keeps its own sampler for a corrector draft.
DFLASH_CORRECTOR_SAMPLER_BINDINGS = frozenset({"corrector_sampler"})
# SGLang's draft KV ring: the draft forward and SGLang's aux write its block locations.
DFLASH_RING_BINDINGS = frozenset({"draft_kv_ring"})
# SGLang's rank-local draft window ring: a new request slot's first round fills its
# window (a DCP collective), and the draft forward and SGLang's aux write the block's
# rows at its locations (the aux beside the draft pool's). SGLang binds this runtime
# for a draft that attends rank-local over it only where it binds the ring.
DFLASH_WINDOW_RING_BINDINGS = frozenset({"draft_window_ring"})
# SGLang's aux append split around the accept: the projection launched on the aux side
# stream right after the verify, the committed rows' write after the accept (R4-C).
DFLASH_SPLIT_AUX_BINDINGS = frozenset({"aux_project", "aux_store"})
# No setup guards: the build offers what the runtime runs on (see the module docstring).
DFLASH_GUARDS: dict = {}

logger = logging.getLogger(__name__)

# A/B switches of the round-4 round levers, read once per runtime (every rank reads the
# same launch environment): "0" turns one off. Development switches for the matched
# A/B; they go before the PR merges.
#   R4C: SGLang's aux append split around the accept (projection beside the accept).
#   R4D: the verify's (and the draft's) forward metadata planned on a plan stream
#        beside the round's earlier phases, instead of eagerly between them.
#   L4:  the split aux's projection launched right after the accept's sampling kernel
#        instead of right after the verify (see _round).
ROUND_LEVERS = ("R4C", "R4D", "L4")
# R5-B (round 5): "store" (SGLang's fused aux store kernel, dflash_fused_aux_store.py)
# and "early" (this runtime: the split aux store launched right after the accept,
# beside the KDA commit, instead of after it). "1" = both, "0" = v11mk's round; one
# switch for SGLang's and this runtime's parts.
R5B_PARTS = ("store", "early")


def _r5b_parts() -> frozenset:
    value = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_R5B", "1").strip().lower()
    if value in ("0", "false", "off", "no", ""):
        return frozenset()
    if value in ("1", "true", "on", "yes"):
        return frozenset(R5B_PARTS)
    return frozenset(p.strip() for p in value.replace("+", ",").split(",") if p.strip())


def _lever(name: str) -> bool:
    value = os.environ.get(f"SGLANG_NVIDIA_MEGAKERNEL_{name}", "1").strip().lower()
    return value not in ("0", "false", "off", "no")


def _plan_mode() -> frozenset:
    """R4D's parts (bisect switch): "draft" plans the draft forward, "verify" the
    verify beside the draft graph, "verify_early" the verify before the draft graph;
    "1" is draft + verify."""
    value = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_R4D", "1").strip().lower()
    if value in ("0", "false", "off", "no"):
        return frozenset()
    if value in ("1", "true", "on", "yes"):
        return frozenset({"draft", "verify"})
    return frozenset(value.replace("+", ",").split(","))


class _DraftBlock(NamedTuple):
    """One round's draft block, written by the draft and read by the verify and aux."""

    prefix_lens: torch.Tensor  # [bs], the committed lengths (batch.seq_lens)
    req_pool_indices: torch.Tensor  # [bs]
    block_ids: torch.Tensor  # [bs, block]: the bonus token, then mask ids
    positions: torch.Tensor  # [bs * block]
    verify_out_cache_loc: torch.Tensor  # [bs * block], the verify's KV slots
    verify_out_cache_loc_2d: torch.Tensor  # [bs, block], the same slots
    draft_tokens: torch.Tensor  # [bs, block], filled by _draft
    iteration_ids: Any  # the target runner's plan of this round's slots
    ring_locs: Optional[torch.Tensor]  # [bs * block], the draft KV ring's, or None
    # [bs * block], the draft window ring's, or None: the draft writes there, the aux
    # there and at the draft pool's slots
    window_ring_locs: Optional[torch.Tensor]
    forward_batch: ForwardBatch  # the draft forward's
    draft_input: Any  # batch.spec_info at the round's start; the verify replaces it


class _PrewarmVerifyOutput:
    """The verify output a start-up round's phases read (``prewarm``); the accept
    replaces the logits with the gathered ones, as with the verify's."""

    __slots__ = ("next_token_logits", "hidden_states")

    def __init__(self, *, next_token_logits, hidden_states) -> None:
        self.next_token_logits = next_token_logits
        self.hidden_states = hidden_states


class K31DFlashRuntime:
    """One per DFlash worker, over the target's ``BuiltK31Verify``."""

    # SGLang raises on a name it does not bind: declare its phases only where it has them.
    bindings = DFLASH_BINDINGS | (
        (
            DFLASH_STOCK_BINDINGS
            | DFLASH_CORRECTOR_BINDINGS
            | DFLASH_CORRECTOR_SAMPLER_BINDINGS
            | DFLASH_RING_BINDINGS
            | DFLASH_WINDOW_RING_BINDINGS
            | DFLASH_SPLIT_AUX_BINDINGS
        )
        & BINDINGS.keys()
    )
    guards = DFLASH_GUARDS

    def __init__(self, binding: Any, built: Any) -> None:
        pull = binding.pull
        self._target = built
        self._target_tp_rank = get_parallel().tp_rank
        self.device = pull("device")
        self.block_size = pull("block_size")
        self.draft_model = pull("draft_model")
        # None for a draft without a selector head (Domino projector, corrector).
        self.selector = self.draft_model.candidate_selector
        self._target_worker = pull("target_worker")
        self._target_model = self._target_worker.model_runner.model
        self._target_logits_processor = pull("target_logits_processor")
        self._mask_token_id = pull("mask_token_id")
        self._noise_embed_scale = pull("noise_embed_scale")
        self._batched_small_copy = pull("batched_small_copy")
        self._draft_parallel_layout = pull("draft_parallel_layout")
        self._draft_block_spec_info = pull("draft_block_spec_info")
        self._simulated_acc_len_rng = pull("sim_acc_rng")
        self._compute_compact_draft_seq_lens = pull("compute_compact_draft_seq_lens")
        self._fill_compact_seq_lens_cpu_bound = pull("fill_compact_seq_lens_cpu_bound")
        self._rebuild_compact_draft_cache = pull("rebuild_compact_draft_cache")
        self._accept_block = pull("accept_block")
        self._binding = binding
        spec = get_spec()
        # The worker's own sources for these (dflash_worker_v2.py __init__).
        self._compact_draft_cache = spec.speculative_draft_window_size is not None
        self._draft_kv_ring = spec.speculative_dflash_draft_kv_ring
        self._block_verification = spec.speculative_use_block_verification
        self._is_domino = self.draft_model.draft_config.is_domino
        # SGLang binds its own phases (DFLASH_STOCK_BINDINGS); without them every phase
        # must run on the megakernel.
        self._stock = DFLASH_STOCK_BINDINGS <= self.bindings
        # SGLang's transformer corrector, or None (no corrector, or an SGLang that binds
        # none, which then binds this runtime for no corrector draft). Its window and
        # the draft KV ring are set after __init__ (alloc_memory_pool): draft_sampler.
        self._corrector = (
            pull("corrector") if DFLASH_CORRECTOR_BINDINGS <= self.bindings else None
        )
        self._corrector_context = None
        self._ring = None
        self._window_ring = None
        # A PD decode server receives no window: it starts at a request's first decode
        # position (as SGLang's round).
        self._corrector_cold_start = (
            self._corrector is not None and get_disagg().disaggregation_mode == "decode"
        )
        # Whether the draft proposes the q a sampled accept reads: a selector head and a
        # corrector do (where their sampling is on, draft_sampler); a Domino projector
        # proposes greedily, so SGLang's round verifies its sampled batch against the
        # target alone.
        self._draft_q = not self._is_domino or self._corrector is not None
        # set by draft_sampler, before the draft graph captures
        self._sampler = None
        self._draft_runner = None
        self._aux = None
        self._kda = None
        self._recurrent_commit = False
        # Whether the recurrent-state commit is the megakernel's (set by draft_sampler).
        self._kda_on_megakernel = False
        self._round_bs = frozenset()
        self._aux_rows = frozenset()
        self._stock_aux = None
        self._aux_overlap = False
        self._join_aux = lambda: None
        self._stock_sampled_accept = None
        self._commit_state = None
        # Round levers (set by draft_sampler where their bindings and switches allow).
        self._levers = {name: _lever(name) for name in ROUND_LEVERS}
        self._aux_project = None
        self._aux_store = None
        self._plan_stream = None
        self._planned_prev = None
        self._plan_parts = _plan_mode()
        self._r5b = _r5b_parts()
        # Why no round runs here; draft_sampler clears it once it picks the phases.
        self._stock_reason = (
            "no draft cuda graph (the worker asks for the draft sampler only when it "
            "captures one for a selector draft)"
        )
        self._declined = set()
        # SGLang sets a batch's decode-graph flag only under MLP sync.
        self._mlp_sync = require_mlp_sync()
        self._embed_module = None
        # (the peer table or None,) once _fused_block_prep decided; None before
        self._block_prep = None
        self._block_bufs = None
        draft_built = built_megakernel(self.draft_model)
        # A layer chain that serves the draft graph's forward but offers no head or aux
        # (the Domino draft's, draft/domino.py): the phase line names it.
        self._draft_layers = getattr(draft_built, "draft_layers_on_chain", None)
        self._draft_chain = NO_DRAFT_CHAIN
        if any(chain is draft_built for chain in DRAFT_CHAINS):
            self._draft_chain = draft_built
        draft = self._draft_chain
        # Ranks that differ would wait in different collectives below.
        megakernel_agree(
            (draft.draft_aux_rows, draft.draft_head_requests),
            what="DFlash draft chain offers",
        )
        self._aux_chain = offered(draft, draft.draft_aux_rows)
        # None: sampled rounds take SGLang's accept, or without it run SGLang's round
        # (_unserved). It accepts per token, so a block-verification setup never runs it;
        # without SGLang's phases, a chain without the aux or the head serves no round.
        # It reads a selector's top-k candidate rows: a draft without a selector (Domino,
        # corrector, whose q spans a block-shared pool) has none to give it.
        # Nothing is built where it cannot run (rank-uniform: the offers agree above).
        serves = self.selector is not None and (
            self._stock
            or (self._aux_chain is not None and bool(draft.draft_head_requests))
        )
        self._megakernel_sampled = (
            self._prepare_megakernel_sampled_accept()
            if serves and not self._block_verification
            else None
        )
        # Rank 0's decision of SGLang's sampled accept on every rank in one multicast
        # hop, instead of SGLANG_SPEC_TP_SYNC's three NCCL broadcasts (none at TP 1).
        self._broadcast = (
            built.rank0_broadcast
            if self._stock and built.prepare_rank0_broadcast()
            else None
        )
        # SGLang's sampled accept (top-p, block verification, a corrector's pool) on the megakernel's top-p
        # kernel where it serves (topp_accept.py), built here; None: SGLang's.
        target_lp = self._target_logits_processor
        self._topp_accept = (
            TopPAcceptPhase.build(
                device=self.device,
                vocab=int(target_lp.vocab_size),
                block_size=int(self.block_size),
                max_bs=lambda: max(get_exec().graph.cuda_graph_config.decode.bs),
                block_verification=self._block_verification,
                seed=int(torch.initial_seed()),
                tp_rank=self._target_tp_rank,
            )
            if self._stock and target_lp is not None
            else None
        )

    # ---- init phases

    def _prepare_megakernel_sampled_accept(self):
        target_lp = self._target_logits_processor
        built = self._target
        # Declined before the build: it is collective.
        if (
            built is None
            or target_lp is None
            or self._plain_deferral_refused("sampled accept")
        ):
            return None
        lm_head = unwrap_lora_layer(self._target_model.lm_head)
        if not built.prepare_sampled_accept(
            vocab_size=int(target_lp.vocab_size),
            softcap=target_lp.final_logit_softcapping or None,
            shard_width=int(lm_head.num_embeddings_per_partition),
            seed=int(torch.initial_seed()),
            topk=int(self.selector.top_k),
        ):
            return None
        self._arm_plain_deferral("sampled accept")
        return built

    def _plain_deferral_refused(self, consumer: str) -> bool:
        target_lp = self._target_logits_processor
        plain = envs.SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER
        refused = (
            target_lp is not None
            and not target_lp.final_logit_softcapping
            and plain.is_set()
            and not plain.get()
        )
        if refused and self._target_tp_rank == 0:
            logger.info(
                "DFLASH %s off: SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER=0 keeps the full "
                "verify gather",
                consumer,
            )
        return refused

    def _arm_plain_deferral(self, consumer: str) -> None:
        """Must run before the graphs capture."""
        target_lp = self._target_logits_processor
        if (
            target_lp is None
            or target_lp.final_logit_softcapping
            or target_lp.defer_plain_gather
        ):
            return
        target_lp.defer_plain_gather = True
        if self._target_tp_rank == 0:
            logger.info(
                "DFLASH plain verify deferral on (the %s reads the shard)", consumer
            )

    def draft_sampler(
        self, lm_head: Any
    ) -> Optional[MegakernelSelectorDraftSampler | MegakernelCorrectorDraftSampler]:
        """Picks the round's phases and returns the megakernel head, which proposes
        inside the draft forward, or None for SGLang's sampler; before the draft graph
        captures (after the worker's attention backends). Collective; every input is
        the same on every rank."""
        pull = self._binding.pull
        self._draft_runner = pull("draft_model_runner")
        self._recurrent_commit = pull("need_mamba_verify_commit")
        if self._corrector is not None:
            self._corrector_context = pull("corrector_context")
            _require(
                self._corrector_context is not None,
                "a corrector draft without its context window",
            )
        if self._draft_kv_ring and DFLASH_RING_BINDINGS <= self.bindings:
            self._ring = pull("draft_kv_ring")
        # Set where SGLang runs the draft's attention rank-local over it (its guard binds
        # this runtime for such a draft only where it binds the ring).
        if DFLASH_WINDOW_RING_BINDINGS <= self.bindings:
            self._window_ring = pull("draft_window_ring")
        self._embed_module = unwrap_lora_layer(
            _resolve_dflash_embedding_module(self.draft_model, self._target_model)
        )
        self._aux = AuxGraphs(
            megakernel_aux=self._aux_chain,
            draft_model=self.draft_model,
            draft_kv_pool=self._draft_runner.token_to_kv_pool,
        )
        self._kda = KdaCommit(
            megakernel_kda=self._target,
            target_attn_backend=self._target_worker.model_runner.attn_backend,
            device=self.device,
        )
        chain = self._draft_chain
        head = offered(chain, chain.draft_head_requests)
        graph_bs = set(get_exec().graph.cuda_graph_config.decode.bs)
        block_size = int(self.block_size)
        # The head is folded into every captured draft graph, after the chain's forward:
        # it serves only if the chain runs each graph's rows (B1 x 8 today).
        draft_mk = (
            head is not None
            and head.draft_head_sampling
            and graph_bs <= set(head.draft_head_requests)
            and {bs * block_size for bs in graph_bs} <= set(chain.widths)
        )
        # The aux writes the per-slot draft table and holds no sliding-window locations,
        # no ring locations (draft KV ring or window ring) and no corrector window.
        sliding = (
            self._draft_runner.runner_ids.space(IdSpaceKind.SLIDING_WINDOW) is not None
        )
        aux_mk = (
            self._aux_chain is not None
            and not self._draft_kv_ring
            and self._window_ring is None
            and not sliding
            and self._corrector is None
        )
        kda_mk = self._recurrent_commit and self._kda.serves()
        reason = self._round_reason(
            graph_bs=graph_bs, draft_mk=draft_mk, aux_mk=aux_mk, kda_mk=kda_mk
        )
        # A corrector draft's rollout on the megakernel, inside SGLang's draft graph.
        corrector_mk, corrector_why, head_why = None, [], []
        if (
            reason is None
            and self._corrector is not None
            and DFLASH_CORRECTOR_SAMPLER_BINDINGS <= self.bindings
        ):
            corrector_mk, corrector_why, head_why = build_corrector_sampler(
                pull("corrector_sampler"), graph_bs=graph_bs
            )
            if corrector_mk is not None:
                # Stages the rollout's layer-independent inputs beside the draft layers.
                self._draft_runner.capture_head_hooks.append(
                    corrector_mk.capture_head_hook
                )
        if draft_mk:
            # The draft graph runs only its captured sizes: the head serves each.
            self._round_bs = frozenset(graph_bs)
        else:
            # SGLang's draft graph runner pads a batch to the next captured size.
            self._round_bs = frozenset(range(1, max(graph_bs) + 1))
        if aux_mk:
            self._aux_rows = frozenset(chain.draft_aux_rows)
        if not self._stock:
            # Every round's aux on the megakernel.
            rows = self._aux_rows
            self._round_bs = frozenset(
                bs for bs in self._round_bs if bs * block_size in rows
            )
        else:
            self._stock_aux = pull("append_target_hidden_decode")
            self._aux_overlap = pull("aux_overlap")
            self._join_aux = pull("join_aux")
            self._stock_sampled_accept = pull("selector_sampling_accept")
            # The split needs SGLang's aux on its side stream and writes no
            # sliding-window sub-pool; each half declines a round it does not serve
            # (SGLang's _aux_split_available).
            if (
                self._levers["R4C"]
                and self._aux_overlap
                and not sliding
                and DFLASH_SPLIT_AUX_BINDINGS <= self.bindings
            ):
                self._aux_project = pull("aux_project")
                self._aux_store = pull("aux_store")
        # The plan stream orders the planned work against the round's CUDA streams. Its
        # ~40 small prep kernels run beside the draft graph's: the highest priority
        # lets them start between the graph's CTAs instead of behind them.
        if (
            self._levers["R4D"]
            and self._plan_parts
            and torch.device(self.device).type == "cuda"
        ):
            self._plan_stream = torch.cuda.Stream(device=self.device, priority=-128)
        self._kda_on_megakernel = bool(kda_mk or not self._stock)
        self._commit_state = (
            self._commit_on_megakernel
            if self._kda_on_megakernel
            else pull("update_target_mamba_state_after_verify")
        )
        self._stock_reason = reason
        if reason is not None:
            self._decline_all(reason)
        elif self._target_tp_rank == 0:
            served = sorted(self._round_bs)
            aux_bs = [bs for bs in served if bs * block_size in self._aux_rows]
            aux = "mk" if aux_bs == served else "sglang"
            if aux_bs and aux_bs != served:
                aux = f"mk at batch sizes {aux_bs}, else sglang"
            commit = "mk" if kda_mk else "sglang" if self._recurrent_commit else "-"
            draft = "mk" if draft_mk else "sglang"
            if not draft_mk and self._draft_layers is not None:
                draft = f"mk layers ({self._draft_layers})"
            if self._corrector is not None:
                if corrector_mk is None:
                    draft += " (transformer corrector)"
                else:
                    head_on = "mk" if corrector_mk._head is not None else "sglang"
                    rollout = "mk"
                    if corrector_mk.rollout_max_bs < max(served):
                        rollout = f"mk up to batch {corrector_mk.rollout_max_bs}, else sglang"
                    b16 = getattr(corrector_mk._rollout, "batches16", None)
                    if b16 is not None:  # the cluster kernel's selective 16-CTA dispatch
                        rollout += f" (16-CTA at batch sizes {sorted(b16)})" if b16 else " (16-CTA off)"
                    draft += f" (transformer corrector, rollout={rollout}, pool head={head_on})"
            if self._ring is not None:
                draft += " (draft KV ring)"
            if self._window_ring is not None:
                draft += " (draft window ring)"
            logger.info(
                "DFLASH round phases: draft=%s verify=mk aux=%s accept=%s broadcast=%s "
                "kda_commit=%s (batch sizes %s)",
                draft,
                aux,
                "mk" if self._megakernel_sampled is not None else "sglang",
                (
                    "mk"
                    if self._broadcast is not None
                    and (self._topp_accept is None or self._topp_accept.broadcast)
                    else "none after the top-p accept (rank-invariant), else mk"
                    if self._broadcast is not None
                    else "-"
                ),
                commit,
                served,
            )
            logger.info(
                "DFLASH round levers: R4C aux split around the accept=%s, R4D plan "
                "stream=%s (switches %s); R5B %s",
                self._aux_project is not None,
                sorted(self._plan_parts) if self._plan_stream is not None else False,
                " ".join(f"{k}={int(v)}" for k, v in self._levers.items()),
                sorted(self._r5b) if self._r5b else "off",
            )
        if corrector_why and self._target_tp_rank == 0:
            logger.info(
                "DFLASH corrector rollout on SGLang: the megakernel rollout does not "
                "serve %s",
                "; ".join(corrector_why),
            )
        if head_why and self._target_tp_rank == 0:
            logger.info(
                "DFLASH corrector candidate pool on SGLang's head: the one-hop pool head "
                "does not serve %s",
                "; ".join(head_why),
            )
        if corrector_mk is not None:
            self._sampler = corrector_mk
            return corrector_mk
        if not draft_mk:
            return None
        tokens, candidates, q = head.attach_draft_head(
            lm_head=lm_head,
            selector=self.draft_model.candidate_selector,
            draft_config=self.draft_model.draft_config,
        )
        if self._target_tp_rank == 0:
            logger.info(
                "DFLASH selector decode on the NVIDIA megakernel head (%s).",
                "greedy and sampling requests",
            )
        self._sampler = MegakernelSelectorDraftSampler(
            head=head,
            out=tokens,
            candidate_out=candidates,
            q_out=q,
            sampling_enabled=True,
        )
        return self._sampler

    def _round_reason(self, *, graph_bs, draft_mk, aux_mk, kda_mk) -> Optional[str]:
        """Why no round can run here: a phase neither the megakernel nor SGLang's bound
        phases serve."""
        # Both the draft forward and the aux write the ring's block locations: SGLang's
        # draft and aux where SGLang binds the ring; the chain reads none.
        if self._draft_kv_ring and not self._stock:
            return "the draft KV ring (the megakernel draft and aux write none)"
        if self._draft_kv_ring and self._ring is None:
            return (
                "the draft KV ring (this SGLang binds none; its round writes the "
                "block locations inline)"
            )
        # The ring's fill and its block rows are SGLang's draft's and aux's.
        if self._window_ring is not None and not self._stock:
            return "the draft window ring (the megakernel aux writes none of its rows)"
        if self._stock:
            return None
        if not draft_mk:
            chain = self._draft_chain
            return (
                f"no megakernel draft head for decode graphs {sorted(graph_bs)} "
                f"x block {int(self.block_size)} (the chain runs rows "
                f"{list(chain.widths)}, its head batch sizes "
                f"{list(chain.draft_head_requests)})"
            )
        if self._aux_chain is None:
            return "no megakernel aux on the draft chain (see the draft MK build log)"
        if not aux_mk:
            return "a sliding-window draft KV sub-pool (the megakernel aux writes none)"
        if self._recurrent_commit and not kda_mk:
            return "a recurrent state the megakernel KDA commit is not laid out for"
        return None

    def _decline_all(self, reason: str) -> None:
        self._stock_reason = reason
        self._round_bs = frozenset()
        self._declined.add(reason)
        if self._target_tp_rank == 0:
            logger.warning(
                "K3.1 DFlash runtime: every round runs SGLang's round: %s", reason
            )

    # ---- the round

    def decode_round(
        self, batch: ScheduleBatch, *, on_publish, grammar_barrier
    ) -> Optional[GenerationBatchResult]:
        """The whole decode round, or None (nothing launched) for SGLang's."""
        sampling_info = batch.sampling_info
        bs = len(batch.seq_lens)
        sampled = not _is_all_greedy(sampling_info)
        unserved = self._unserved(batch, sampling_info, bs=bs, sampled=sampled)
        if unserved is not None:
            if unserved not in self._declined:
                self._declined.add(unserved)
                if self._target_tp_rank == 0:
                    logger.warning(
                        "K3.1 DFlash runtime: a round with %s runs SGLang's round "
                        "(logged once per reason)",
                        unserved,
                    )
            return None
        return self._round(
            batch, sampling_info, bs=bs, sampled=sampled, on_publish=on_publish
        )

    def _unserved(self, batch, sampling_info, *, bs: int, sampled: bool):
        """Why the round runs SGLang's way, or None; rank-uniform, before any launch."""
        if self._stock_reason is not None:
            return self._stock_reason
        # Past these, SGLang's draft runs eager (its inline branches, no bound member).
        if bs not in self._round_bs:
            return f"batch size {bs}: the draft graphs serve {sorted(self._round_bs)}"
        # Without MLP sync the draft graph runs whenever bs is captured.
        if self._mlp_sync and not batch.can_run_decode_cuda_graph:
            return "no decode cuda graph under MLP sync"
        # These need SGLang's round's inline verify steps (the grammar tree before the
        # verify, the grammar mask and barrier, the sampling-mask capture, the full
        # logits kept for the logprobs), which no bound member offers.
        if batch.has_grammar:
            return "a grammar"
        if batch.return_logprob:
            return "logprobs"
        if sampling_info is None:
            return None
        # Nor penalties, logit bias, custom processors, watermarks or sampling masks
        # (as SGLang's round's _can_skip_verify_logits; the grammar is handed back above).
        if (
            adjusts_logits(sampling_info, has_grammar=False)
            or sampling_info.sampling_mask_batch_indices is not None
        ):
            return "adjusted logits"
        # SGLang's round verifies such a batch against the target alone, on its gathered
        # logits; both accepts here read the draft's q.
        if sampled and not self._proposes_q():
            return "a sampled batch on a draft that proposes greedily"
        # SGLang's sampled accept serves what the megakernel's does not.
        if not sampled or self._stock_sampled_accept is not None:
            return None
        if sampling_info.need_top_k_sampling or sampling_info.need_top_p_sampling:
            return "top-k/top-p"
        # The megakernel sampled accept accepts per token.
        if self._block_verification:
            return "block verification of a sampled batch"
        if self._megakernel_sampled is None:
            return "no megakernel sampled accept for this target (see its build log)"
        if not self._megakernel_sampled.sampled_accept_fits(bs):
            return "a sampled accept that does not fit"
        return None

    def _draft_sampler(self):
        """The sampler that proposes inside the draft graph: the megakernel head, or
        SGLang's (pulled once: the worker sets it after draft_sampler returns None)."""
        if self._sampler is None:
            self._sampler = self._binding.pull("draft_sampler")
        return self._sampler

    def _proposes_q(self) -> bool:
        """Whether the draft graph proposes the q of a sampled batch (rank-uniform)."""
        return self._draft_q and bool(self._draft_sampler().sampling_enabled)

    def _round(self, batch, sampling_info, *, bs, sampled, on_publish):
        """Every step launches on the current stream, in this order, on every rank."""
        # `seq_lens` is carried over from the previous overlap iteration and may have been
        # produced on another stream.
        batch.seq_lens.record_stream(
            torch.get_device_module(self.device).current_stream()
        )
        block = self._prepare_block(batch, bs=bs)
        if self._corrector_cold_start:
            self._corrector_context.start_windows(
                batch.reqs,
                self._target_worker.model_runner.req_to_token_pool.req_generation,
            )
        draft_ready, planned_verify = None, None
        if self._plan_stream is not None:
            draft_ready, planned_verify = self._plan_round(batch, block)
        selector_sample = self._draft(
            block, sampling_info, bs=bs, sampled=sampled, draft_ready=draft_ready
        )
        target_out, seq_lens_pre_verify = self._verify(batch, block, planned_verify)
        logits_output = target_out.logits_output
        # The aux's projection on its side stream, beside the accept and the commit.
        # L4: launched once the accept's sampling kernel is queued, so the side stream
        # starts it when that kernel ends: its context GEMM (77 MB, one cuBLAS split-K
        # kernel whose CTAs take a whole SM's registers) no longer shares the GPU with
        # the top-p kernel (95 us beside it at K5 b1, 20 us alone), and the chain ends
        # before the commit. Same graph, same inputs: the same bits.
        projected = []
        launch_aux = lambda: projected.append(
            self._project_aux(block, logits_output, bs=bs)
        )
        if not self._levers["L4"]:
            launch_aux()
        _, commit_lens, bonus, out_tokens, new_seq_lens = self._accept(
            batch,
            block,
            logits_output,
            sampling_info,
            selector_sample,
            bs=bs,
            after_sample=None if projected else launch_aux,
        )
        if not projected:
            launch_aux()
        aux_split = projected[0]
        aux_done = None
        early = aux_split and "early" in self._r5b
        if early:
            # R5-B: the split aux's store needs only the accept's commit lengths; on
            # the aux stream from here it runs beside the KDA commit, and the next
            # round's draft no longer waits behind it.
            aux_done = self._append_aux(
                block, logits_output, commit_lens, bs=bs, split=True
            )
        new_seq_lens = self._commit(
            batch, block, seq_lens_pre_verify, commit_lens, new_seq_lens
        )
        # Before the aux: the next round's host reads the lengths without waiting on it.
        if on_publish is not None:
            on_publish(new_seq_lens)
        if not early:
            aux_done = self._append_aux(
                block, logits_output, commit_lens, bs=bs, split=aux_split
            )
        return self._result(
            target_out, out_tokens, commit_lens, bonus, new_seq_lens, aux_done
        )

    def _block_buffers(self, bs: int) -> tuple:
        bufs = self._block_bufs
        if bufs is None or bufs[0].shape[0] < bs:
            cap = max(bs, 0 if bufs is None else 2 * bufs[0].shape[0])
            block, device = int(self.block_size), self.device
            bufs = self._block_bufs = (
                torch.empty((cap, block), dtype=torch.long, device=device),
                torch.empty((cap, block), dtype=torch.int64, device=device),
                torch.empty((cap, block), dtype=torch.int64, device=device),
                torch.empty((cap, block), dtype=torch.long, device=device),
                torch.empty((cap,), dtype=torch.int32, device="cpu"),
            )
        return tuple(buf[:bs] for buf in bufs)

    def _prepare_block(self, batch, *, bs) -> _DraftBlock:
        """The draft block's ids, positions, verify slots and embeddings, the draft's
        compact KV table, and the draft forward's batch."""
        device = self.device
        draft_input = batch.spec_info
        target_runner = self._target_worker.model_runner
        block_size = int(self.block_size)
        block_ids, positions_2d, verify_out_cache_loc_2d, draft_tokens, seq_lens_cpu = (
            self._block_buffers(bs)
        )
        prefix_lens = batch.seq_lens
        fused_ring = None
        peer = self._fused_block_prep()
        if peer is not None:
            # L2: ids, positions, verify slots, an unpaged ring's locs and the noise embedding (each row from
            # its owner rank: no all-reduce) in one launch; the same values as the ops below.
            ring = self._ring
            input_embeds, fused_ring = prepare_dflash_draft_block_embed(
                bonus_tokens=draft_input.bonus_tokens.view(-1),
                prefix_lens=prefix_lens.view(-1),
                req_pool_indices=batch.req_pool_indices.view(-1),
                req_to_token=target_runner.req_to_token_pool.req_to_token,
                block_ids_out=block_ids,
                positions_out=positions_2d,
                cache_loc_out=verify_out_cache_loc_2d,
                mask_token_id=int(self._mask_token_id),
                peer=peer,
                ring_rows_per_req=int(ring.rows_per_req) if ring is not None else 0,
                ring_dcp_size=int(ring.dcp_size) if ring is not None else 1,
            )
        else:
            _prepare_dflash_draft_block_unchecked(
                bonus_tokens=draft_input.bonus_tokens.view(-1),
                prefix_lens=prefix_lens.view(-1),
                req_pool_indices=batch.req_pool_indices.view(-1),
                req_to_token=target_runner.req_to_token_pool.req_to_token,
                block_ids_out=block_ids,
                positions_out=positions_2d,
                cache_loc_out=verify_out_cache_loc_2d,
                mask_token_id=int(self._mask_token_id),
            )
            noise_embedding = self._embed_module(block_ids)
            if self._noise_embed_scale != 1.0:
                noise_embedding = noise_embedding * self._noise_embed_scale
            input_embeds = noise_embedding.view(-1, noise_embedding.shape[-1])
        positions = positions_2d.reshape(-1)
        verify_out_cache_loc = verify_out_cache_loc_2d.reshape(-1)
        iteration_ids = target_runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix_lens,
            seq_lens_cpu=(
                batch.seq_lens_cpu
                if batch.seq_lens_cpu is not None
                else draft_input.nxt_kv_lens_cpu
            ),
            write_virtual=verify_out_cache_loc,
            read_extent=block_size,
        )
        if self._compact_draft_cache:
            # Rebuild the draft-local sliding-window view from committed target state.
            draft_prefix_lens = self._compute_compact_draft_seq_lens(prefix_lens)
            self._fill_compact_seq_lens_cpu_bound(
                batch_seq_lens_cpu=batch.seq_lens_cpu,
                nxt_kv_lens_cpu=draft_input.nxt_kv_lens_cpu,
                out=seq_lens_cpu,
            )
            self._rebuild_compact_draft_cache(
                req_pool_indices=batch.req_pool_indices,
                prefix_lens=prefix_lens,
                draft_prefix_lens=draft_prefix_lens,
                verify_out_cache_loc_2d=verify_out_cache_loc_2d,
                bs=bs,
                block_size=block_size,
            )
            draft_seq_lens = draft_prefix_lens
            draft_seq_lens_sum = int(seq_lens_cpu.sum().item())
        else:
            # Non-windowed path uses the shared overallocated mapping directly.
            # Backend planning only needs a safe upper bound for the committed
            # prefix lengths, not the full allocator reservation length.
            draft_seq_lens = prefix_lens
            if batch.seq_lens_cpu is not None:
                # Host bound = committed prefix + one verify block.
                seq_lens_cpu.copy_(batch.seq_lens_cpu)
                seq_lens_cpu.add_(block_size)
                draft_seq_lens_sum = int(seq_lens_cpu.sum())
            elif draft_input.nxt_kv_lens_cpu is not None:
                # GPU-only backend: reserved is a safe over-estimate.
                seq_lens_cpu.copy_(draft_input.nxt_kv_lens_cpu)
                draft_seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
            else:
                # Allocated lengths include the in-flight verify reservation.
                for i, req in enumerate(batch.reqs):
                    seq_lens_cpu[i] = req.kv.kv_allocated_len
                draft_seq_lens_sum = int(seq_lens_cpu.sum())
        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=block_ids.flatten(),
            req_pool_indices=batch.req_pool_indices,
            seq_lens=draft_seq_lens,
            out_cache_loc=verify_out_cache_loc,
            seq_lens_sum=draft_seq_lens_sum,
            seq_lens_cpu=seq_lens_cpu,
            positions=positions,
            input_embeds=input_embeds,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            spec_info=self._draft_block_spec_info,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            num_token_non_padded=(
                torch.full((), bs * block_size, dtype=torch.int32, device=device)
                if enable_num_token_non_padded()
                else None
            ),
            global_num_token_non_padded_cpu=bs * block_size,
            can_run_decode_cuda_graph=batch.can_run_decode_cuda_graph,
        )
        # The draft block writes the whole window. A compact draft reads its
        # own `req_to_token` rows over its own lengths.
        draft_translator = self._draft_runner.runner_ids
        draft_plan = (
            iteration_ids.reads_from(
                draft_translator,
                seq_lens=draft_seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                read_extent=block_size,
            )
            if self._compact_draft_cache
            else iteration_ids
        )
        draft_plan.bind(forward_batch, draft_translator)
        ring_locs = window_ring_locs = None
        if self._ring is not None:
            # The draft forward writes the block's KV rows at the ring's locations.
            ring_locs = (
                fused_ring
                if fused_ring is not None
                else self._ring.block_locs(batch.req_pool_indices, positions, block_size)
            )
            forward_batch.out_cache_loc = ring_locs
            forward_batch.out_cache_loc_virtual = None
        elif self._window_ring is not None:
            # A request slot's first round (once per allocation: a prefill, a PD
            # transfer, a prefix hit, a retraction) brings its window into the ring, a
            # DCP collective on the same batch on every rank. SGLang's last aux append
            # may still write a freed slot's rows: joined first.
            self._window_ring.fill_new_requests(
                batch.reqs,
                batch.req_pool_indices,
                prefix_lens,
                target_runner.req_to_token_pool.req_generation,
                before_fill=self._join_aux,
            )
            # The draft attention reads and writes the ring: the draft block writes
            # its rows there; the aux writes the committed ones there and to the pool.
            window_ring_locs = self._window_ring.block_locs(
                batch.req_pool_indices, positions, block_size
            )
            forward_batch.out_cache_loc = window_ring_locs
            forward_batch.out_cache_loc_virtual = None
        return _DraftBlock(
            prefix_lens=prefix_lens,
            req_pool_indices=batch.req_pool_indices,
            block_ids=block_ids,
            positions=positions,
            verify_out_cache_loc=verify_out_cache_loc,
            verify_out_cache_loc_2d=verify_out_cache_loc_2d,
            draft_tokens=draft_tokens,
            iteration_ids=iteration_ids,
            ring_locs=ring_locs,
            window_ring_locs=window_ring_locs,
            forward_batch=forward_batch,
            draft_input=draft_input,
        )

    def _fused_block_prep(self):
        """The embedding's peer table where _prepare_block runs the one-launch block prep (L2), else None:
        SGLang offers the op and the peer-gather table, no noise scale, and the ring (if any) is unpaged.
        SGLANG_NVIDIA_MEGAKERNEL_BLOCK_PREP=0 (development A/B switch) keeps the separate ops."""
        if self._block_prep is None:
            peer = getattr(self._embed_module, "_peer_gather", None)
            ring = self._ring
            ok = (
                prepare_dflash_draft_block_embed is not None
                and peer is not None
                and self._noise_embed_scale == 1.0
                and (ring is None or not getattr(ring, "paged", True))
                and os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_BLOCK_PREP", "1").strip() != "0"
            )
            self._block_prep = (peer,) if ok else (None,)
            if self._target_tp_rank == 0:
                logger.info(
                    "DFLASH draft block prep: %s",
                    "one launch (ids, positions, slots, ring locs, peer-gathered noise embedding)"
                    if ok
                    else "separate ops",
                )
        return self._block_prep[0]

    def _draft(self, block: _DraftBlock, sampling_info, *, bs, sampled, draft_ready=None):
        """The draft graph (megakernel chain + head, or SGLang's draft with its sampler)
        proposes the block into ``block.draft_tokens``; returns the selector's or the
        corrector's (candidate ids, q rows) for a sampled batch, else None (a greedy
        batch: _unserved hands back a sampled one whose draft proposes no q)."""
        block_size = int(self.block_size)
        sampler = self._draft_sampler()
        # Consumed by the in-graph sample; must be staged before the replay.
        sampler.stage_sampling_params(bs=bs, sampling_info=sampling_info)
        # The draft forward's metadata, planned on the plan stream (_plan_round).
        if draft_ready is not None:
            torch.cuda.current_stream(self.device).wait_event(draft_ready)
        # An aux append SGLang's round left on its side stream writes the draft KV.
        self._join_aux()
        with (
            torch.inference_mode(),
            draft_tp_context(self._draft_parallel_layout),
        ):
            draft_out = self._draft_runner.forward(block.forward_batch)
        if not draft_out.can_run_graph:
            raise RuntimeError(f"K3.1 DFlash runtime: the draft ran eager at bs={bs}")
        draft_next = sampler.out[: bs * (block_size - 1)].view(bs, block_size - 1)
        selector_sample = (
            (sampler.candidate_out[:bs], sampler.q_out[:bs])
            if sampled and self._proposes_q()
            else None
        )
        draft_tokens, block_ids = block.draft_tokens, block.block_ids
        # try_small_copy declines what it cannot copy in one launch.
        if not (
            self._batched_small_copy
            and try_small_copy(
                [draft_tokens[:, 0], draft_tokens[:, 1:]], [block_ids[:, 0], draft_next]
            )
        ):
            draft_tokens[:, 0].copy_(block_ids[:, 0])
            draft_tokens[:, 1:].copy_(draft_next)
        return selector_sample

    @property
    def plans_verify_beside_draft(self) -> bool:
        """Read by SGLang before the draft graph captures: the verify's inputs are
        filled while the draft graph replays (R4-D), so the draft runner must keep
        its graph inputs out of the process-wide input-buffer pool."""
        return self._plan_stream is not None and "verify" in self._plan_parts

    def _plan_round(self, batch, block: _DraftBlock) -> tuple:
        """The draft's and the verify's forward metadata and graph inputs, planned on
        the plan stream behind the block's preparation: (the draft's ready event or
        None, the verify's planned (forward batch, pre-verify lengths)). Neither reads
        the drafted tokens; the replays copy their inputs again on the current stream
        (the marked batch's pre-planned load), the verify's after the draft wrote them.
        No collective runs here."""
        current = torch.cuda.current_stream(self.device)
        plan = self._plan_stream
        # The previous round's planned tensors were last used on the current stream
        # before this point, so the plan stream may reuse their memory past the wait.
        self._planned_prev = None
        plan.wait_stream(current)
        draft_ready, planned_verify = None, None
        parts = self._plan_parts
        if not getattr(self._draft_runner, "private_graph_inputs", False):
            # The draft graph reads the verify's pooled inputs: plan the draft only.
            parts = parts & {"draft"}
        with torch.cuda.stream(plan):
            fb = block.forward_batch
            runner = self._draft_runner.decode_cuda_graph_runner
            if "draft" in parts and runner is not None and runner.can_run_graph(fb):
                with draft_tp_context(self._draft_parallel_layout):
                    runner.load_batch(fb)
                fb.mark_forward_metadata_ready()
                if "verify_early" not in parts:
                    draft_ready = torch.cuda.Event()
                    draft_ready.record(plan)
            if "verify" in parts or "verify_early" in parts:
                planned_verify = self._prepare_verify(batch, block)
            if "verify_early" in parts:
                # The draft replay waits for the whole plan.
                draft_ready = torch.cuda.Event()
                draft_ready.record(plan)
        return draft_ready, planned_verify

    def _verify(self, batch, block: _DraftBlock, planned=None) -> tuple:
        """The target verify graph over the drafted block: (its output, the committed
        lengths before it)."""
        if planned is None:
            verify_forward_batch, seq_lens_pre_verify = self._prepare_verify(
                batch, block
            )
        else:
            verify_forward_batch, seq_lens_pre_verify = planned
            torch.cuda.current_stream(self.device).wait_stream(self._plan_stream)
            # Kept until the next round's plan stream waits behind this replay.
            self._planned_prev = planned
        target_out = self._target_worker.forward_batch_generation(
            batch=None,
            forward_batch=verify_forward_batch,
            is_verify=True,
            skip_attn_backend_init=True,
        )
        return target_out, seq_lens_pre_verify

    def _prepare_verify(self, batch, block: _DraftBlock) -> tuple:
        """The verify's forward batch with its metadata and graph inputs loaded (the
        tokens are copied again at the replay): (it, the committed lengths before it)."""
        block_size = int(self.block_size)
        draft_input = batch.spec_info
        verify_input = DFlashVerifyInput(
            draft_token=block.draft_tokens.reshape(-1),
            positions=block.positions,
            draft_token_num=block_size,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            iteration_ids=block.iteration_ids,
        )
        batch.out_cache_loc = block.verify_out_cache_loc
        seq_lens_pre_verify = batch.seq_lens.clone() if self._recurrent_commit else None
        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        if seq_lens_cpu_backup is not None:
            # Verify host bound = committed prefix + one verify block (matches draft).
            verify_host_seq_lens = seq_lens_cpu_backup + block_size
            batch.seq_lens_cpu = verify_host_seq_lens
            batch.seq_lens_sum = int(verify_host_seq_lens.sum())
        elif draft_input.nxt_kv_lens_cpu is not None:
            batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
            batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
        verify_forward_batch, _ = verify_input.prepare_for_verify(
            batch, self._target_worker, defer_metadata_init=False
        )
        batch.seq_lens_cpu = seq_lens_cpu_backup
        batch.seq_lens_sum = seq_lens_sum_backup
        return verify_forward_batch, seq_lens_pre_verify

    def _accept(
        self,
        batch,
        block,
        logits_output,
        sampling_info,
        selector_sample,
        *,
        bs,
        after_sample=None,
    ) -> tuple:
        """(accept_len, commit_lens, bonus, out_tokens, new_seq_lens or None) from the
        verify's logits: the kept vocab shard, or the gathered logits of a greedy batch
        when the plain deferral is refused or of SGLang's sampled accept.
        ``after_sample``: called once the sampling kernel (argmax, top-p accept or the
        megakernel's sampled accept) is queued, before the broadcast and bookkeeping."""
        after_sample = after_sample or (lambda: None)
        draft_tokens, prefix_lens = block.draft_tokens, block.prefix_lens
        shard = logits_output.next_token_logits
        target_lp = self._target_logits_processor
        deferred = target_lp is not None and target_lp.is_deferred_shard(shard)
        if selector_sample is None:
            # A greedy batch: SGLang's greedy accept on the target's argmax, from the
            # kept vocab shard or (deferral refused) the gathered logits.
            if deferred:
                target_predict = target_lp.deferred_argmax(shard)
                logits_output.next_token_logits = None
                after_sample()
            else:
                # SGLang's round adjusts gathered logits before its greedy argmax
                # (its shared verify stage; no grammar mask: _unserved).
                if sampling_info is not None:
                    adjust_verify_logits(
                        shard,
                        sampling_info=sampling_info,
                        grammar_mask=None,
                        draft_tokens=draft_tokens,
                        has_custom_logit_processor=sampling_info.has_custom_logit_processor,
                    )
                target_predict = torch.argmax(shard, dim=-1)
                after_sample()
            return self._accept_block(
                candidates=draft_tokens,
                next_token_logits=logits_output.next_token_logits,
                sampling_info=sampling_info,
                draft_input=block.draft_input,
                prefix_lens=prefix_lens,
                bs=bs,
                target_predict=target_predict,
                cutoff_verify_lens=None,
            )[:5]
        selector_candidate_ids, selector_q_rows = selector_sample
        sampled = self._megakernel_sampled
        # (out_tokens, commit_lens) where the accept committed its decision itself.
        committed = None
        if (
            sampled is not None
            and deferred
            and not sampling_info.need_top_k_sampling
            and not sampling_info.need_top_p_sampling
            and sampled.sampled_accept_fits(bs, shard)
        ):
            # The megakernel's, armed with the deferral, reads the shard and samples on
            # the vocab shards; every rank gets rank 0's decision.
            logits_output.next_token_logits = None
            accept_len, bonus, target_predict = sampled.sampled_accept(
                logits=shard,
                temperatures=sampling_info.temperatures,
                candidates=draft_tokens,
                candidate_ids=selector_candidate_ids,
                q_rows=selector_q_rows,
            )
            after_sample()
            logits = None
        else:
            # SGLang's (top-k/top-p, block verification) on the gathered logits, as its
            # round: the shard gathered, the adjustments (none: _unserved), the accept.
            _require(
                self._stock_sampled_accept is not None,
                "a verify shard the megakernel sampled accept does not take",
            )
            if deferred:
                shard = target_lp.finish_deferred_gather(shard)
                logits_output.next_token_logits = shard
            adjust_verify_logits(
                shard,
                sampling_info=sampling_info,
                grammar_mask=None,
                draft_tokens=draft_tokens,
                has_custom_logit_processor=sampling_info.has_custom_logit_processor,
            )
            topp = self._topp_accept
            if topp is not None and topp.serves(
                sampling_info, shard, selector_candidate_ids, selector_q_rows, bs=bs
            ):
                # The same accept in one launch on the gathered logits (topp_accept.py).
                decided = topp.run(
                    logits=shard,
                    sampling_info=sampling_info,
                    candidates=draft_tokens,
                    candidate_ids=selector_candidate_ids,
                    q_rows=selector_q_rows,
                )
                accept_len, bonus = decided[:2]
                if not topp.broadcast and len(decided) == 4:
                    # Every rank decided the same block and committed it in the launch.
                    committed = decided[2:]
            else:
                accept_len, bonus, _ = self._stock_sampled_accept(
                    candidates=draft_tokens,
                    next_token_logits=shard,
                    candidate_ids=selector_candidate_ids,
                    q_rows=selector_q_rows,
                    sampling_info=sampling_info,
                    draft_input=block.draft_input,
                )
            after_sample()
            # Rank 0's decision on every rank (in place), one multicast hop.
            if self._broadcast is not None and committed is None:
                self._broadcast(accept_len, bonus)
            target_predict, logits = None, shard
        if committed is None:
            out_tokens, commit_lens = _commit_accept(draft_tokens, accept_len, bonus)
        else:
            out_tokens, commit_lens = committed
        new_seq_lens = None
        if SIMULATE_ACC_LEN > 0:
            new_seq_lens = apply_dflash_simulated_acceptance(
                candidates=draft_tokens,
                target_predict=target_predict,
                accept_len=accept_len,
                commit_lens=commit_lens,
                bonus=bonus,
                out_tokens=out_tokens,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_method=SIMULATE_ACC_METHOD,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                next_token_logits=logits,
                generator=self._simulated_acc_len_rng,
                prefix_lens=prefix_lens,
                new_seq_lens=new_seq_lens,
            )
        return accept_len, commit_lens, bonus, out_tokens, new_seq_lens

    def _commit(self, batch, block, seq_lens_pre_verify, commit_lens, new_seq_lens):
        """The recurrent-state commit of the accepted steps; returns the new lengths.
        The megakernel commit writes them (prefix + commit, int64) in its own launch
        instead of a cast and an add before it."""
        prefix_lens = block.prefix_lens
        if not (self._recurrent_commit and self._kda_on_megakernel):
            if new_seq_lens is None:
                new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
            if self._recurrent_commit:
                self._commit_state(
                    batch=batch,
                    seq_lens_pre_verify=seq_lens_pre_verify,
                    seq_lens_post_verify=new_seq_lens,
                    commit_lens=commit_lens,
                )
            return new_seq_lens
        fused = new_seq_lens is None and prefix_lens.dtype == torch.int64
        if new_seq_lens is None and not fused:
            new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
        # Simulated acceptance may have set the lengths: the launch's go to a scratch.
        lens = torch.empty_like(prefix_lens, dtype=torch.int64)
        self._commit_on_megakernel(
            batch=batch,
            seq_lens_pre_verify=seq_lens_pre_verify,
            commit_lens=commit_lens,
            base_lens=prefix_lens.to(torch.int64),
            new_lens=lens,
        )
        return lens if fused else new_seq_lens

    def _commit_on_megakernel(
        self, *, batch, seq_lens_pre_verify, commit_lens, base_lens, new_lens
    ) -> None:
        """The KDA commit, as SGLang's update_target_mamba_state_after_verify; its launch
        also writes ``new_lens`` = ``base_lens`` + ``commit_lens``."""
        _require(
            self._kda._megakernel_kda_commit(
                batch=batch,
                seq_lens_pre_verify=seq_lens_pre_verify,
                commit_lens=commit_lens,
                base_lens=base_lens,
                new_lens=new_lens,
            ),
            "the KDA commit declined the target's recurrent state",
        )

    def _project_aux(self, block: _DraftBlock, logits_output, *, bs) -> bool:
        """SGLang's aux projection of the verify block on its side stream, right after
        the verify (the split aux, R4-C); False, launching nothing, where the round's
        aux is the megakernel's or SGLang does not split it."""
        if self._aux_project is None or bs * int(self.block_size) in self._aux_rows:
            return False
        hidden = logits_output.hidden_states
        if hidden is None:
            return False
        return bool(
            self._aux_project(
                target_hidden=hidden.reshape(-1, hidden.shape[-1]),
                positions=block.positions,
                bs=bs,
            )
        )

    def _append_aux(
        self, block: _DraftBlock, logits_output, commit_lens, *, bs, split=False
    ):
        """The committed rows' target hidden states into the draft KV: the megakernel
        aux graph on the main stream (a collective) where the chain offers the rows,
        else SGLang's aux graph, which also writes the corrector's window and the draft
        KV ring's rows, or the draft window ring's beside the draft pool's. Returns
        SGLang's side-stream event when it ran there."""
        block_size = int(self.block_size)
        hidden = logits_output.hidden_states
        if hidden is None:
            raise RuntimeError(
                "DFLASH verify requires target hidden states, but got None."
            )
        hidden = hidden.view(bs, block_size, -1)
        # Consume in this step: every decode graph size shares one aux output,
        # which the next target forward overwrites (resolve_aux_hidden_states_width).
        runner_ids = self._draft_runner.runner_ids
        ring_locs = block.ring_locs
        cache_loc = (
            ring_locs
            if ring_locs is not None
            else block.iteration_ids.write_ids(runner_ids)
        )
        if split:
            return self._store_split_aux(block, cache_loc, commit_lens)
        if bs * block_size not in self._aux_rows:
            # An SGLang without the corrector takes no corrector_locs, one without the
            # window ring no ring_cache_loc (none binds them).
            corrector = {}
            if block.window_ring_locs is not None:
                corrector["ring_cache_loc"] = block.window_ring_locs
            if self._corrector is not None:
                # The committed rows of the block's last window: its next proposal
                # reads them (SGLang's round's locations).
                corrector["corrector_locs"] = self._corrector_context.verify_locs(
                    block.req_pool_indices,
                    block.positions.view(bs, block_size),
                    commit_lens,
                )
            self._stock_aux(
                target_hidden=hidden.reshape(-1, hidden.shape[-1]),
                cache_loc=cache_loc,
                cache_loc_2d=cache_loc.view(block.verify_out_cache_loc_2d.shape),
                positions=block.positions,
                commit_lens=commit_lens,
                swa_cache_loc=(
                    None
                    if ring_locs is not None
                    else block.iteration_ids.write_ids(
                        runner_ids, kind=IdSpaceKind.SLIDING_WINDOW
                    )
                ),
                **corrector,
            )
            return self._binding.pull("aux_done") if self._aux_overlap else None
        self._aux._append_target_hidden_megakernel(
            target_hidden=hidden.reshape(-1, hidden.shape[-1]),
            positions=block.positions,
            cache_loc=cache_loc,
            cache_loc_2d=cache_loc.view(block.verify_out_cache_loc_2d.shape),
            commit_lens=commit_lens,
        )
        return None

    def _store_split_aux(self, block: _DraftBlock, cache_loc, commit_lens):
        """The split aux's store (_project_aux ran): the committed rows (and the window
        ring's, at its locations), and the corrector's window at SGLang's round's
        locations (in its graph). Returns SGLang's side-stream event."""
        corrector = {}
        if block.window_ring_locs is not None:
            corrector["ring_cache_loc"] = block.window_ring_locs
        if self._corrector is not None:
            corrector["corrector_req_pool_indices"] = block.req_pool_indices
        self._aux_store(
            cache_loc=cache_loc,
            cache_loc_2d=cache_loc.view(block.verify_out_cache_loc_2d.shape),
            commit_lens=commit_lens,
            **corrector,
        )
        return self._binding.pull("aux_done")

    # ---- start-up

    def prewarm(
        self, *, max_bs: int, sampling_info, target_hidden, draft_input
    ) -> Optional[str]:
        """SGLang's start-up pre-warm (after the KV pools are sized and the graphs are
        captured, before the server reports ready): a sampled round's phases past the
        verify, for every round batch size up to ``max_bs``, largest first, so their
        first-use work (graph captures, JIT compiles, first launches) lands here and
        not on the first request of each size. That is SGLang's split aux projection
        and store graphs, the gathered sampled accept (the top-p kernel), the rank-0
        broadcast and the KDA commit.

        ``sampling_info(bs)`` is a sampled batch of ``bs`` requests (SGLang's rehearsal:
        temperature 1, top-p 0.95); ``target_hidden(rows)`` a zero verify hidden-state
        block of ``rows`` rows in the verify's layout (the aux's input); ``draft_input``
        an idle draft input, for SGLang's sampled accept where the top-p kernel hands a
        round back.

        Changes no request state: the draft and verify graphs (captured at start-up)
        are not replayed (a TP all-reduce stands in for the verify's, which keep the
        ranks in step for the rank-0 broadcast); the block's slots and request indices are 0 and every commit
        length is 0, so the store writes no row and the KDA commit's slots are padded
        (-1); the top-p kernel's Philox offset is restored. Returns a summary for
        SGLang's log line, or None where no round of a sampled batch runs here.
        Collective: every rank runs the same sizes in the same order."""
        if self._stock_reason is not None or not self._stock:
            return None
        sizes = sorted((bs for bs in self._round_bs if bs <= int(max_bs)), reverse=True)
        # A sampled batch on a draft that proposes no q goes to SGLang (_unserved).
        if not sizes or not self._proposes_q():
            return None
        topp = self._topp_accept
        rng = None if topp is None else topp.rng_state()
        done = []
        for bs in sizes:
            done.append(
                self._prewarm_round(bs, sampling_info(bs), target_hidden, draft_input)
            )
        self._join_aux()
        if rng is not None:
            topp.set_rng_state(rng)
        split = sum(1 for d in done if d["split_aux"])
        return (
            f"sampled rounds at bs {sizes[-1]}..{sizes[0]} (accept="
            f"{'topp' if topp is not None else 'sglang'}, split aux at {split} sizes, "
            f"kda_commit={'mk' if any(d['kda'] for d in done) else '-'})"
        )

    def _prewarm_round(
        self, bs: int, sampling_info, target_hidden, draft_input
    ) -> dict:
        """One sampled round of ``bs`` requests past the verify, as _round runs it
        (project, accept, store, commit), on a zero block."""
        block_size = int(self.block_size)
        rows = bs * block_size
        device = self.device

        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.int64, device=device)

        positions = zeros(rows)
        req_pool_indices = zeros(bs)  # int64, as ScheduleBatch's
        block = _DraftBlock(
            prefix_lens=zeros(bs),
            req_pool_indices=req_pool_indices,
            block_ids=zeros(bs, block_size),
            positions=positions,
            verify_out_cache_loc=zeros(rows),
            verify_out_cache_loc_2d=zeros(bs, block_size),
            draft_tokens=zeros(bs, block_size),
            iteration_ids=None,
            ring_locs=None,
            # The ring's own locations (and dtype, which keys SGLang's store inputs).
            window_ring_locs=(
                None
                if self._window_ring is None
                else self._window_ring.block_locs(req_pool_indices, positions, block_size)
            ),
            forward_batch=None,
            draft_input=draft_input,
        )
        logits_output = _PrewarmVerifyOutput(
            next_token_logits=self._prewarm_logits(rows),
            hidden_states=target_hidden(rows),
        )
        # The draft graph's candidates and q, in its output buffers' layout: candidate 0
        # with q 1, so the accept stops at the first draft.
        sampler = self._draft_sampler()
        candidate_ids = torch.zeros_like(sampler.candidate_out[:bs])
        q_rows = torch.ones_like(sampler.q_out[:bs])
        # In place of the verify's collectives (the rank-0 broadcast below needs them).
        _ranks_in_step(device)
        split = self._project_aux(block, logits_output, bs=bs)
        self._accept(
            None,
            block,
            logits_output,
            sampling_info,
            (candidate_ids, q_rows),
            bs=bs,
        )
        commit_lens = torch.zeros(bs, dtype=torch.int32, device=device)
        early = split and "early" in self._r5b
        if early:
            self._store_split_aux(block, block.verify_out_cache_loc, commit_lens)
        kda = self._recurrent_commit and self._kda_on_megakernel
        if kda:
            _require(
                self._kda.prewarm(bs, tree_page=self._tree_page()),
                "the KDA commit declined its start-up launch",
            )
        if split and not early:
            self._store_split_aux(block, block.verify_out_cache_loc, commit_lens)
        return {"split_aux": split, "kda": kda}

    def _tree_page(self) -> int:
        """The page the radix tree allocates on, which keys the KDA commit's track
        interval (a round passes ``batch.tree_cache.page_size``): under DCP the KV
        allocator's widened page, else the server's (SGLang's kv_cache_builder pages
        the tree so; the tree is built after the pre-warm)."""
        if get_parallel().dcp_enabled:
            runner = self._target_worker.model_runner
            return int(runner.token_to_kv_pool_allocator.page_size)
        return int(get_schedule().page_size)

    def _prewarm_logits(self, rows: int) -> torch.Tensor:
        """Zero verify logits as the verify hands them to the accept: this rank's
        vocab shard where the plain gather is deferred, else the gathered FP32 rows."""
        target_lp = self._target_logits_processor
        if target_lp.defer_plain_gather and not target_lp.final_logit_softcapping:
            lm_head = unwrap_lora_layer(self._target_model.lm_head)
            fp32 = getattr(target_lp, "use_fp32_lm_head", False) or getattr(
                target_lp, "use_fp32_lm_head_output", False
            )
            return torch.zeros(
                (rows, int(lm_head.num_embeddings_per_partition)),
                dtype=torch.float32 if fp32 else lm_head.weight.dtype,
                device=self.device,
            )
        return torch.zeros(
            (rows, int(target_lp.vocab_size)), dtype=torch.float32, device=self.device
        )

    def _result(
        self, target_out, out_tokens, commit_lens, bonus, new_seq_lens, aux_done
    ):
        logits_output = target_out.logits_output
        # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
        logits_output.hidden_states = None
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens.reshape(-1),
            accept_lens=commit_lens,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            next_draft_input=make_draft_input_v2(
                bonus_tokens=bonus, new_seq_lens=new_seq_lens
            ),
            side_stream_done=aux_done,
            speculative_num_draft_tokens=int(self.block_size),
            new_seq_lens=new_seq_lens,
            block_accept_lens=None,
            cap_lens=None,
            routed_experts_output=target_out.routed_experts_output,
            indexer_topk_output=target_out.indexer_topk_output,
            kv_weight_version_record=target_out.kv_weight_version_record,
        )


def _ranks_in_step(device) -> None:
    """A TP all-reduce on the current stream, before a pre-warm round's phases. A round's
    verify keeps the ranks within one round of each other; the pre-warm replays no verify,
    and the rank-0 broadcast's box holds one round, so without this rank 0 could publish
    the next round's decision before another rank read the last (that rank then waits out
    the broadcast's deadline)."""
    group = get_parallel().tp_group
    if int(group.world_size) < 2:
        return
    torch.distributed.all_reduce(
        torch.zeros(1, dtype=torch.int32, device=device), group=group.device_group
    )


def _require(ok: bool, what: str) -> None:
    if not ok:
        raise RuntimeError(f"K3.1 DFlash runtime: {what}")
