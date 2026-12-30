"""--speculative-adaptive for DSPARK: one runtime state per block length, chosen per decode step by load.

The tiers and the choice are in dspark_block_tiers. A block length is the whole step, draft and verify: the
draft attends in both directions inside its block, so the first tokens of a long block are not those of a short
one, and cutting a long draft would keep most of its cost. The state of a shorter block is what a server launched
with that block runs: an attention backend and decode graphs for the target and for the draft, the draft sampler,
and the worker's helpers that hold the width. Models, KV pools and the logits buffer are shared and sized for the
launch block. Verification accepts against the target in every state, so the output distribution is the same.
Every step result carries its own stride, so steps of different blocks can be in flight under overlap scheduling.

All ranks must run the same block in a step: the expert exchange and the graph bucket need equal shapes. The block
is a function of the per-rank request counts every rank gathered for the step and of the previous block, and every
rank runs the same decode steps, idle ranks included. Prefill steps run with the launch block and leave the choice
as it was. get_spec() keeps the launch values at run time.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import TYPE_CHECKING, Any, Optional

import msgspec
import torch

from sglang.kernels.ops.embeddings.engram_hash import (
    MODE_VERIFY,
    engram_commit_history,
    engram_hash_ids,
)
from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
    make_rejection_noise,
)
from sglang.kernels.ops.speculative.reject_sampling import (
    chain_launch_config,
    speculative_sampling_classic,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    capture_decode_graph,
)
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.adaptive_runtime_state import AdaptiveController
from sglang.srt.speculative.draft_worker_common import (
    build_block_pos_offsets,
    make_draft_block_spec_info,
    make_draft_sampler_capture_hook,
)
from sglang.srt.speculative.dspark_components.dspark_block_accept_estimator import (
    block_accept_estimate_enabled,
)
from sglang.srt.speculative.dspark_components.dspark_block_tiers import (
    DSparkBlockPolicy,
    load_dspark_block_tiers,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockProposer,
    DraftBlockResult,
)
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    DraftSamplerBuffers,
)
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_observability import (
    DsparkStepObservers,
    resolve_enabled_components,
)
from sglang.srt.speculative.dspark_components.dspark_planner import DSparkVerifyPlanner
from sglang.srt.speculative.dspark_components.dspark_verify import accept_draft_tokens
from sglang.srt.speculative.spec_utils import draft_pp_context
from sglang.srt.utils.log_utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.layers.engram import EngramHasher
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.base_runner import BaseRunner
    from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
        DsparkDraftSampler,
    )
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
        DSparkWorkerV2,
    )

logger = logging.getLogger(__name__)

_REPORT_INTERVAL_S = 60.0
_MAX_STEP_GAP_S = 1.0  # a longer gap between two decode steps is idle time

# The DSparkWorkerV2 attributes the block length decides.
WORKER_STATE = (
    "gamma",
    "verify_num_draft_tokens",
    "query_token_num",
    "speculative_num_draft_tokens",
    "_block_pos_offsets",
    "_draft_block_spec_info",
    "_verify_planner",
    "_kv_injector",
    "_proposer",
    "_draft_sampler",
    "_verify_executor",
    "_observers",
    "_commit_attention_state",
    "_commit_after_verify",
)
RUNNER_STATE = ("attn_backend", "decode_cuda_graph_runner")


class DSparkBlockState(msgspec.Struct, frozen=True):
    """Runtime state of one block length; speculative_num_steps is the block length."""

    speculative_num_steps: int
    speculative_num_draft_tokens: int
    # (owner, attribute, value) for every WORKER_STATE / RUNNER_STATE entry
    bindings: tuple[tuple[Any, str, Any], ...]
    target_graph_runner: Any
    cuda_graph_runner: Any  # the draft's decode graphs
    cuda_graph_runner_for_draft_extend: None = None


def _unsupported_reason(worker: DSparkWorkerV2) -> Optional[str]:
    from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

    for ok, why in (
        (
            isinstance(worker.draft_model, DeepseekV4ForCausalLMDSpark)
            and worker.sample_from_anchor,
            "the DeepSeek-V4 draft",
        ),
        (worker._verify_planner.mode_value == "static", "static verify"),
        (worker._decode_graph_allowed, "decode CUDA graphs"),
        (
            not worker.enable_dp_spec_prefill_coordination,
            "no DP spec/prefill coordination",
        ),
        (worker._simulate_acc_len <= 0, "real acceptance"),
        (
            worker._verify_epilogue is None and worker._acceptance_estimator is None,
            "the eager accept (no verify epilogue, no online acceptance estimator)",
        ),
        (worker._vp_shard is None, "no LM-head vocabulary parallelism"),
        (worker.model_runner.lora_manager is None, "no LoRA"),
        (worker._runtime is None, "SGLang's own decode round, no bound runtime"),
        (not get_spec().speculative_dflash_draft_kv_ring, "no draft KV ring"),
        (
            not get_spec().speculative_dspark_confidence_sts_path,
            "no confidence STS calibration (fit for one block length)",
        ),
        (
            not (
                envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD.get()
                or envs.SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE.get()
                or envs.SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS.get()
            ),
            "none of SGLANG_OPT_DSV41_DSPARK_{MID_FOLD,PREPARE_INPUTS_ONCE,"
            "SKIP_PREFILLED_INPUTS} (they bind one verify graph set)",
        ),
        (
            not block_accept_estimate_enabled()
            and not envs.SGLANG_DSPARK_STS_COLLECT_PATH.get(),
            "no per-request observer (block-accept estimate, STS collection)",
        ),
        (
            not resolve_enabled_components(),
            "no DSpark step records (SGLANG_DSPARK_DEBUG_DUMP, "
            "SGLANG_DSPARK_ENABLE_SPS_RECORD)",
        ),
    ):
        if not ok:
            return why
    return None


def build_adaptive_controller(worker: DSparkWorkerV2) -> Optional[AdaptiveController]:
    """At the end of DSparkWorkerV2.__init__; None unless --speculative-adaptive."""
    if not get_spec().speculative_adaptive:
        return None
    tiers = load_dspark_block_tiers(
        cfg_path=get_spec().speculative_adaptive_config, launch_block=worker.gamma
    )
    if len(tiers.candidate_blocks) == 1:
        log_info_on_rank0(
            logger,
            f"DSPARK adaptive: every tier allows only block {worker.gamma}, "
            "running it fixed",
        )
        return None
    why = _unsupported_reason(worker)
    if why is not None:
        raise ValueError(f"--speculative-adaptive with DSPARK needs {why}")
    return AdaptiveController(
        DSparkBlockStates(worker),
        DSparkBlockPolicy(tiers=tiers, launch_block=worker.gamma),
    )


def init_block_states(controller: AdaptiveController) -> None:
    """After the launch block's graphs: build the other blocks' states, then go back to the launch block."""
    controller.worker.check_launch_graphs()
    controller.worker.warm_kernels()
    controller.register(controller.worker.snapshot())
    # The decode graph runners prune their own sizes by width (dspark_adaptive_graph_bs).
    controller.init_states(cuda_graph_bs=None)
    if get_spec().speculative_adaptive_config is None:
        largest_graph, max_requests = controller.worker.graph_and_running_limits()
        controller.params.keep_launch_block_past_graphs(
            largest_graph=largest_graph, max_requests=max_requests
        )


def activate_launch_block(controller: AdaptiveController) -> None:
    """In every prefill step; the next decode step goes back to the block the tiers chose."""
    controller.activate_steps(controller.worker.launch_block)
    controller.worker.note_prefill_step()


def activate_block_by_load(
    controller: AdaptiveController, *, global_num_tokens: Optional[list[int]]
) -> None:
    """First in every decode step of every rank, idle ranks included."""
    if (
        global_num_tokens is None
        or len(global_num_tokens) != get_parallel().attn_dp_size
    ):
        raise RuntimeError(
            "DSPARK adaptive: a decode step without the request counts of all "
            f"ranks: {global_num_tokens}"
        )
    controller.activate_step_by_batch(max(global_num_tokens))
    controller.worker.note_decode_step()


# One batch size per class Triton compiles an integer argument for: 1, a multiple of 16, any other.
_WARM_BATCH_SIZES = (1, 2, 16)


def warm_accept_kernels(
    *,
    gamma: int,
    vocab_size: int,
    device: torch.device,
    block_verification: bool,
    blockwise_rejection: bool,
    draft_step_logits: Optional[torch.Tensor],
) -> None:
    """Sampled and greedy accepts of requests of zeros: the eager accept's Triton kernels take the block's
    slot count as a constexpr, so each block length compiles its own on its first step.
    draft_step_logits: the draft sampler's [max_bs, gamma, vocab] logits, None for an argmax draft."""
    # The sampled accept draws its coins from the process RNG: a seeded server draws the same ones after this.
    with torch.random.fork_rng(devices=[device]):
        for bs in _WARM_BATCH_SIZES:
            _accept_zeros(
                bs=bs,
                gamma=gamma,
                vocab_size=vocab_size,
                device=device,
                block_verification=block_verification,
                blockwise_rejection=blockwise_rejection,
                draft_step_logits=draft_step_logits,
            )
    # The accept takes the classic kernel only from 128 requests (one per multiprocessor without block
    # verification); the batch size is only its grid, so one request compiles it.
    _classic_accept_zeros(
        gamma=gamma,
        vocab_size=vocab_size,
        draft_width=(
            vocab_size if draft_step_logits is None else draft_step_logits.shape[-1]
        ),
        device=device,
        block_verification=block_verification,
    )


def _accept_zeros(
    *,
    bs: int,
    gamma: int,
    vocab_size: int,
    device: torch.device,
    block_verification: bool,
    blockwise_rejection: bool,
    draft_step_logits: Optional[torch.Tensor],
) -> None:
    zeros = functools.partial(torch.zeros, dtype=torch.float32, device=device)
    ones = functools.partial(torch.ones, dtype=torch.float32, device=device)
    draft_block = DraftBlockResult(
        draft_tokens=zeros((bs, gamma), dtype=torch.int64),
        corrected_logits=(
            None
            if draft_step_logits is None
            else draft_step_logits.new_zeros((bs, *draft_step_logits.shape[1:]))
        ),
        greedy_mask=zeros((bs,), dtype=torch.bool),
        temperatures=ones((bs,)),
        greedy_draft=draft_step_logits is None,
    )
    for sampling_info in (
        SamplingBatchInfo(
            vocab_size=vocab_size, device=device, temperatures=ones((bs, 1))
        ),
        SamplingBatchInfo.greedy(bs, vocab_size=vocab_size, device=device),
    ):
        accept_draft_tokens(
            candidates=zeros((bs, gamma + 1), dtype=torch.int64),
            target_logits=zeros((bs * (gamma + 1), vocab_size)),
            draft_block=draft_block,
            sampling_info=sampling_info,
            draft_input=None,
            gamma=gamma,
            verify_num_draft_tokens=gamma + 1,
            block_verification=block_verification,
            # A counter of its own: the served one must not advance.
            rejection_noise=(
                make_rejection_noise(0, device) if blockwise_rejection else None
            ),
        )


def _classic_accept_zeros(
    *,
    gamma: int,
    vocab_size: int,
    draft_width: int,
    device: torch.device,
    block_verification: bool,
) -> None:
    zeros = functools.partial(torch.zeros, dtype=torch.float32, device=device)
    num_slots = gamma + 1
    block_reduce, block_v, num_warps = chain_launch_config(
        vocab_size, block_verification
    )
    speculative_sampling_classic(
        predicts=zeros((num_slots,), dtype=torch.int32),
        accept_index=zeros((1, num_slots), dtype=torch.int32),
        accept_token_num=zeros((1,), dtype=torch.int32),
        candidates=zeros((1, num_slots), dtype=torch.int64),
        retrive_index=torch.arange(num_slots, device=device).view(1, num_slots),
        uniform_samples=zeros((1, gamma)),
        uniform_samples_for_final_sampling=zeros((1,)),
        target_probs=zeros((1, num_slots, vocab_size)),
        draft_probs=zeros((1, gamma, draft_width)),
        block_verification=block_verification,
        block_reduce=block_reduce,
        block_v=block_v,
        num_warps=num_warps,
    )


def warm_step_kernels(
    runner: ModelRunner, *, width: int, kv_injector: TargetHiddenKvInjector
) -> None:
    """The step's other eager kernels that specialize on the verify width or run only
    past the verify graphs: the verify window's cache locations, the committed draft
    SWA rows, an eager target verify's attention metadata and engram hashes, and the
    engram history commit. They read the pools and write only tensors made here."""
    backend = runner.attn_backend
    hasher = runner.ngram_embedding_manager.engram_hasher
    zeros = functools.partial(torch.zeros, dtype=torch.int64, device=runner.device)
    for bs in _WARM_BATCH_SIZES:
        req_pool_indices, seq_lens = zeros(bs), zeros(bs, dtype=torch.int32)
        commit_lens, tokens = zeros(bs, dtype=torch.int32), zeros((bs, width))
        window = runner.runner_ids.plan_uniform_extend(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens.long(),
            seq_lens_cpu=seq_lens.cpu(),
            width=width,
        )
        if kv_injector.swa_ring_size is None:
            cache_loc = kv_injector.ids_for(window).long()
            kv_injector.committed_swa_loc(
                pool=kv_injector.draft_model_runner.token_to_kv_pool,
                cache_loc=cache_loc,
                positions=tokens.view(-1),
                cache_loc_2d=cache_loc.view(bs, width),
                commit_lens=commit_lens,
            )
        backend.make_forward_metadata_from_raw_verify(
            backend.init_forward_metadata_target_verify(
                max_seq_len=backend.max_kv_len,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens.cpu(),
                out_cache_loc=window.write_physical,
            ),
            online_c128_state_slot_offset=backend.online_c128_mtp.state_slot_offset(),
        )
        if hasher is not None and hasher.history.is_cuda:
            _engram_verify_zeros(hasher, tokens, req_pool_indices, commit_lens)


def _engram_verify_zeros(
    hasher: EngramHasher,
    tokens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    commit_lens: torch.Tensor,
) -> None:
    bs, width = tokens.shape
    engram_hash_ids(
        tokens.view(-1),
        tokens.view(-1),
        mode=MODE_VERIFY,
        history=hasher.history,
        token_map=hasher.token_map,
        multipliers=hasher.multipliers,
        primes=hasher.primes,
        offsets=hasher.offsets,
        pad_id=hasher.pad_id,
        num_real=bs * width,
        req_slots=req_pool_indices,
        block=width,
        image_token_id=hasher.image_token_id,
        mm_pad_shift=MM_PAD_SHIFT_VALUE,
    )
    # Into a history of its own: the served one keeps its rows.
    engram_commit_history(
        hasher.history.new_zeros((bs, hasher.history.shape[1])),
        tokens,
        torch.arange(bs, device=tokens.device),
        commit_lens,
    )


def _capture_decode_graphs(runner: ModelRunner) -> BaseRunner:
    """A new attention backend and decode graphs of the current width, on the runner's model and pools."""
    workspace = runner.init_new_workspace
    try:
        runner.attn_backend = runner._get_attention_backend(init_new_workspace=True)
    finally:
        runner.init_new_workspace = workspace
    runner.runner_ids.bind_and_verify_backends([runner.attn_backend])
    # As ModelRunner.init_cuda_graphs: the runner's constructor reads per-model leaves.
    with runner.model_context():
        graph_runner = capture_decode_graph(model_runner=runner)
    if graph_runner is None:
        raise RuntimeError("DSPARK adaptive: no decode graphs for a block length")
    runner.decode_cuda_graph_runner = graph_runner
    return graph_runner


def _build_worker_state(
    worker: DSparkWorkerV2, *, block: int, launch_proposer: DraftBlockProposer
) -> dict[str, Any]:
    """The width-dependent part of DSparkWorkerV2.__init__, for a block of this length."""
    w, rank = worker, get_parallel().tp_rank
    num_draft_tokens = block + 1
    block_pos_offsets = build_block_pos_offsets(
        length=num_draft_tokens, device=w.device
    )
    draft_block_spec_info = make_draft_block_spec_info(
        draft_token_num=block,
        device=w.device,
        draft_context_window_size=w._draft_block_spec_info.draft_context_window_size,
    )
    planner = DSparkVerifyPlanner(
        draft_model=w.draft_model,
        gamma=block,
        model_runner=w.model_runner,
        device=w.device,
        tp_rank=rank,
        verify_num_draft_tokens=num_draft_tokens,
        tp_sync=w._tp_sync,
    )
    kv_injector = TargetHiddenKvInjector(
        draft_model=w.draft_model,
        draft_model_runner=w.draft_model_runner,
        model_runner=w.model_runner,
        device=w.device,
        verify_num_draft_tokens=num_draft_tokens,
        block_pos_offsets=block_pos_offsets,
    )
    proposer = DraftBlockProposer(
        draft_model=w.draft_model,
        draft_model_runner=w.draft_model_runner,
        gamma=block,
        mask_token_id=w._mask_token_id,
        draft_block_spec_info=draft_block_spec_info,
        tp_sync=w._tp_sync,
        random_seed=w.target_worker.random_seed,
        greedy_draft=w._greedy_draft,
        sharded_accept=w._sharded_accept,
        dp_moe_sync=w._draft_requires_dp_sync,
        noise=launch_proposer.noise,
    )
    verify_executor = w._build_verify_executor(
        target_worker=w.target_worker,
        gamma=block,
        verify_num_draft_tokens=num_draft_tokens,
        model_runner=w.model_runner,
        kv_injector=kv_injector,
        tp_sync=w._tp_sync,
        block_verification=get_spec().speculative_use_block_verification,
        rejection_noise=w._rejection_noise,
        split_accept_group=w._split_accept_group,
        # _build_shard_verify() is None under attention DP.
        shard_verify=None,
    )
    observers = DsparkStepObservers(
        planner=planner,
        gamma=block,
        verify_num_draft_tokens=num_draft_tokens,
        tp_rank=rank,
        device=w.device,
        simulate_acc_len=w._simulate_acc_len,
    )
    return {
        "gamma": block,
        "verify_num_draft_tokens": num_draft_tokens,
        "query_token_num": block,
        "speculative_num_draft_tokens": num_draft_tokens,
        "_block_pos_offsets": block_pos_offsets,
        "_draft_block_spec_info": draft_block_spec_info,
        "_verify_planner": planner,
        "_kv_injector": kv_injector,
        "_proposer": proposer,
        "_verify_executor": verify_executor,
        "_observers": observers,
    }


def _shared_sampler_buffers(
    launch_sampler: DsparkDraftSampler, *, gamma: int
) -> Optional[DraftSamplerBuffers]:
    """The launch sampler's params and step logits for a shorter block: one block runs per step,
    on the same stream, so the shorter block's [rows, gamma, width] logits can live in the launch
    block's storage."""
    logits = launch_sampler.step_logits
    if (
        launch_sampler.greedy_draft
        or logits is None
        or logits.dtype != launch_sampler.markov_head.step_logits_dtype(torch.bfloat16)
    ):
        return None
    rows, _, width = logits.shape
    return DraftSamplerBuffers(
        params=launch_sampler.params,
        step_logits=logits.view(-1)[: rows * gamma * width].view(rows, gamma, width),
        greedy_draft=False,
    )


class DSparkBlockStates:
    """AdaptiveSpecWorker over a DSparkWorkerV2: builds and swaps the per-block states."""

    def __init__(self, worker: DSparkWorkerV2) -> None:
        self._worker = worker
        self.launch_block = worker.gamma
        self.speculative_num_steps = worker.gamma
        self._reports_steps = get_parallel().tp_rank == 0
        self._steps = {}
        self._timed_steps = {}
        self._step_seconds = {}
        self._last_step: Optional[tuple[int, float]] = None
        self._reported_at = time.perf_counter()

    def snapshot(self) -> DSparkBlockState:
        w = self._worker
        target, draft = w.model_runner, w.draft_model_runner
        return DSparkBlockState(
            speculative_num_steps=w.gamma,
            speculative_num_draft_tokens=w.verify_num_draft_tokens,
            bindings=(
                *((w, name, getattr(w, name)) for name in WORKER_STATE),
                *(
                    (runner, name, getattr(runner, name))
                    for runner in (target, draft)
                    for name in RUNNER_STATE
                ),
            ),
            target_graph_runner=target.decode_cuda_graph_runner,
            cuda_graph_runner=draft.decode_cuda_graph_runner,
        )

    def build_adaptive_runtime_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs: Optional[list[int]] = None,
    ) -> DSparkBlockState:
        w, tic = self._worker, time.perf_counter()
        launch = self.snapshot()
        with get_spec().override(
            speculative_num_draft_tokens=speculative_num_draft_tokens
        ):
            for name, value in _build_worker_state(
                w, block=speculative_num_steps, launch_proposer=w._proposer
            ).items():
                setattr(w, name, value)
            verify = _capture_decode_graphs(w.model_runner)
            # A backend that commits verify state commits from its own workspaces.
            w._bind_verify_commit()
            drafts = self._capture_draft_graphs()
        self.warm_kernels()
        target = w.model_runner
        # /get_internal_state reports these for a PD role switch to capture: every block's.
        target.decode_cuda_graph_capture_bs = sorted(
            {*target.decode_cuda_graph_capture_bs, *verify.capture_bs}
        )
        state = self.snapshot()
        self.apply_runtime_state(launch)
        log_info_on_rank0(
            logger,
            f"DSPARK adaptive: built block {speculative_num_steps} in "
            f"{time.perf_counter() - tic:.1f} s, verify graphs bs={verify.capture_bs} "
            f"({verify.capture_usage.memory_gb:.2f} GB), draft graphs "
            f"bs={drafts.capture_bs} ({drafts.capture_usage.memory_gb:.2f} GB)",
        )
        return state

    def check_launch_graphs(self) -> None:
        w = self._worker
        for graphs in (
            w.model_runner.decode_cuda_graph_runner,
            w.draft_model_runner.decode_cuda_graph_runner,
        ):
            # The tiers count the busiest rank's requests, so every graph must pad to it.
            # A low-memory start-up leaves the draft on its eager runner.
            if (
                not isinstance(graphs, DecodeCudaGraphRunner)
                or not graphs.require_mlp_tp_gather
            ):
                raise ValueError(
                    "--speculative-adaptive with DSPARK needs target and draft decode "
                    "graphs that pad to the busiest attention-DP rank"
                )
        if w._draft_sampler is None:
            raise ValueError(
                "--speculative-adaptive with DSPARK needs the folded draft proposal "
                "(SGLANG_DSPARK_FOLDED_PROPOSAL)"
            )

    def graph_and_running_limits(self) -> tuple[int, int]:
        """The largest launch-block verify graph of target and draft, and the per-rank running limit."""
        w = self._worker
        largest_graph = min(
            w.model_runner.decode_cuda_graph_runner.max_bs,
            w.draft_model_runner.decode_cuda_graph_runner.max_bs,
        )
        return largest_graph, w.model_runner.max_running_requests

    def warm_kernels(self) -> None:
        w = self._worker
        warm_step_kernels(
            w.model_runner,
            width=w.gamma + 1,
            kv_injector=w._kv_injector,
        )
        warm_accept_kernels(
            gamma=w.gamma,
            vocab_size=w.model_runner.model_config.vocab_size,
            device=w.device,
            block_verification=get_spec().speculative_use_block_verification,
            blockwise_rejection=w._rejection_noise is not None,
            draft_step_logits=(
                None if w._greedy_draft else w._draft_sampler.step_logits
            ),
        )

    def _capture_draft_graphs(self) -> BaseRunner:
        w = self._worker
        draft = w.draft_model_runner
        hooks = draft.capture_tail_hooks
        if len(hooks) != 1:
            raise RuntimeError(
                "DSPARK adaptive: the draft graphs are expected to carry only the "
                f"draft sampler's capture hook, got {len(hooks)} hooks"
            )
        with draft_pp_context(), w._draft_context():
            w._draft_sampler = w._maybe_build_draft_sampler(
                buffers=_shared_sampler_buffers(w._draft_sampler, gamma=w.gamma)
            )
            w._proposer.attach_draft_sampler(w._draft_sampler)
            draft.capture_tail_hooks = [
                make_draft_sampler_capture_hook(w._draft_sampler)
            ]
            try:
                return _capture_decode_graphs(draft)
            finally:
                draft.capture_tail_hooks = hooks

    def apply_runtime_state(self, state: DSparkBlockState) -> None:
        for owner, name, value in state.bindings:
            setattr(owner, name, value)
        self.speculative_num_steps = state.speculative_num_steps

    def note_decode_step(self) -> None:
        if not self._reports_steps:
            return
        block, now = self.speculative_num_steps, time.perf_counter()
        self._steps[block] = self._steps.get(block, 0) + 1
        last, self._last_step = self._last_step, (block, now)
        if last is not None and last[0] == block and now - last[1] < _MAX_STEP_GAP_S:
            self._timed_steps[block] = self._timed_steps.get(block, 0) + 1
            self._step_seconds[block] = (
                self._step_seconds.get(block, 0.0) + now - last[1]
            )
        if now - self._reported_at > _REPORT_INTERVAL_S:
            self._reported_at = now
            log_info_on_rank0(logger, f"DSPARK adaptive: {self.summary()}")

    def note_prefill_step(self) -> None:
        self._last_step = None

    def summary(self) -> str:
        return "; ".join(
            f"block {block}: {self._steps[block]} decode steps, "
            f"{1e3 * self._step_seconds.get(block, 0.0) / max(self._timed_steps.get(block, 0), 1):.2f} ms"
            for block in sorted(self._steps, reverse=True)
        )
