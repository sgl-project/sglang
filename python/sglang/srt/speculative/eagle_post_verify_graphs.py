# SPDX-License-Identifier: Apache-2.0
"""SGLang's post-verify CUDA graphs for the EAGLE verify
(SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH): sampling and acceptance, the commit
outputs and, on a side stream, the mamba state commit, for every batch a graph can
reproduce; any other batch runs SGLang's eager path.

The side-stream commit may run after the scheduler reused a finished request's
row, so it writes the verify forward's slots, staged with the round's inputs.

Every capture shares one graph pool, so a capture's temporaries, freed when it ends,
may back a later capture's tensors, which every replay of the earlier graph then
rewrites. A round's outputs must outlive the next round's replay: the host copy
(copy_stream, or the async D2H worker under Confidential Computing) may read them
after that replay is enqueued. So each slot keeps its outputs in static buffers
allocated outside the pool, which its graph fills with one grouped copy; only
temporaries live in the pool."""

from __future__ import annotations

import gc
import logging
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch
from torch.utils._pytree import tree_flatten, tree_map_only

from sglang.kernels.ops.memory.small_field_copy import SmallFieldCopyPlan
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.speculative_runtime import (
    STOCK_SPECULATIVE_RUNTIME_HOOKS,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.eagle_utils import eagle_sample
from sglang.srt.utils.log_utils import print_info_once, print_warning_once

if TYPE_CHECKING:
    from sglang.kernels.plugin_kernels.megakernel.spec import LocalKeysFn
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)

# Eager rounds per post-verify key before its graphs are captured.
_NUM_WARMUP = 2
# Bound on post-verify graph sets (key x verify logits buffer); a batch past it runs
# SGLang's eager path. Main's 64 while the pool grows per key: not presized, or a
# capture outgrew the presize.
_MAX_POST_VERIFY_STATES = 256
_MAX_UNPRESIZED_POST_VERIFY_STATES = 64
# SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD: a round's inputs and its forced length staged in one launch.
_ONE_LAUNCH_LOAD = envs.SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD.get()


# Headroom for the body's other large temporaries besides its fp32 vocab-wide buffers.
_PRESIZE_MARGIN = 64 << 20
# Device memory left outside the pool after presizing, for the rest of the process.
_PRESIZE_SPARE = 1 << 30


def pool_presize_bytes(
    *,
    max_requests: int,
    tokens_per_request: int,
    vocab: int,
    num_buffers: int,
    reserved: int,
    free_bytes: Callable[[], int],
) -> int:
    """num_buffers fp32 [requests * tokens, vocab] buffers plus a margin; 0 when the
    largest segment reserved holds them, or (the pool grows per key) without
    _PRESIZE_SPARE to spare."""
    nbytes = num_buffers * max_requests * tokens_per_request * vocab * 4
    nbytes += _PRESIZE_MARGIN
    if nbytes <= reserved:
        return 0
    free_bytes = free_bytes()
    if free_bytes < nbytes + _PRESIZE_SPARE:
        logger.warning(
            "The post-verify graph pool is not presized: %.2f GiB free for %.2f GiB",
            free_bytes / 2**30,
            nbytes / 2**30,
        )
        return 0
    logger.info(
        "The post-verify graph pool is presized to %.2f GiB (%d buffers of %d requests "
        "x %d tokens, vocab %d)",
        nbytes / 2**30,
        num_buffers,
        max_requests,
        tokens_per_request,
        vocab,
    )
    return nbytes


def allocator_keeps_presize_unsplit() -> bool:
    """Whether PYTORCH_CUDA_ALLOC_CONF / PYTORCH_ALLOC_CONF set expandable segments (the
    pool already stays small) or max_split_size_mb (the presized block is never split)."""
    conf = ",".join(
        os.environ.get(var, "")
        for var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
    )
    conf = conf.replace(" ", "").lower()
    return "expandable_segments:true" in conf or "max_split_size_mb" in conf


class EaglePostVerifyGraphs:
    """The verify's post-section in SGLang's own CUDA graphs, one set per key: batch
    size, sampling mode, forced acceptance, tracking and the verify logits buffer."""

    def __init__(
        self,
        *,
        target_worker: Any,
        simulated_acc_len_rng: torch.Generator,
        speculative_runtime_hooks: Any = STOCK_SPECULATIVE_RUNTIME_HOOKS,
    ):
        self._target_worker = target_worker
        self._speculative_runtime_hooks = speculative_runtime_hooks
        # Whether the commit writes recurrent state slots; resolved at first use.
        self._stages_state_slots: Optional[bool] = None
        self._graphs = _PostVerifyGraphs(
            body=self._body,
            commit=self._commit,
            sim_rng=simulated_acc_len_rng,
        )
        # A private pool never returns segments: a capture that needs more than the
        # largest segment reserved takes and frees its largest-batch scratch, so later
        # keys split that segment.
        self._graphs.presize = self._pool_presize_bytes

    def run(
        self,
        *,
        batch: ScheduleBatch,
        verify_input: Any,
        logits_output: Any,
        can_run_cuda_graph: bool,
        max_top_k: Optional[int] = None,
    ) -> Optional[tuple]:
        """(predict, accept_lens, accept_index, new_seq_lens, bonus_tokens,
        draft-extend inputs) from the post-verify graphs, or None when the eager
        accept runs instead. max_top_k: the compact top-k branch's support
        (compact_verify_max_top_k), None for the dense branch."""
        self.join()
        key = self._key(
            batch, verify_input, logits_output, can_run_cuda_graph, max_top_k
        )
        if key is None:
            return None
        return self._graphs.run(
            key=key,
            inputs=_post_verify_inputs(
                batch, verify_input, self._verify_state_slots(batch)
            ),
            make_slot=lambda staged: self._make_slot(
                staged, batch, verify_input, logits_output, max_top_k
            ),
            sim_max_len=verify_input.max_tree_depth,
        )

    def _verify_state_slots(self, batch: ScheduleBatch) -> Optional[ForwardStateSlots]:
        """The verify forward's state slots, which the mamba commit writes; None
        for a model without recurrent state."""
        model_runner = self._target_worker.model_runner
        if self._stages_state_slots is None:
            self._stages_state_slots = (
                mambaish_config(model_runner.model_config) is not None
            )
        if not self._stages_state_slots:
            return None
        return model_runner.attn_backend.forward_state_slots(
            len(batch.seq_lens), batch.mamba_track_indices
        )

    def eager_simulated_accept_length(
        self, *, max_tree_depth: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        """A forced acceptance length (SGLANG_SIMULATE_ACC_LEN) for a round these graphs
        do not replay, drawn from their stream and staged on the device as a replay
        would, so the eager verify takes the same fused chain; None when off."""
        return self._graphs.draw_sim_len_on(max_tree_depth, device)

    def join(self) -> None:
        """Order the current stream after the last side-stream mamba state commit; the
        worker calls it once the draft extend is enqueued."""
        self._graphs.join()

    def _pool_presize_bytes(self, slot: SimpleNamespace, reserved: int) -> int:
        if slot.facts.all_greedy or slot.sampled_vocab == 0:
            return 0
        # Dense: target_probs and draft_probs. Compact on SM10x: the clusters branch of
        # flashinfer.top_k(sorted=True), one int32 [rows, 4 * vocab] overflow buffer.
        if slot.max_top_k is None:
            num_buffers = 2
        elif torch.cuda.get_device_capability(slot.device)[0] == 10:
            num_buffers = 4
        else:
            num_buffers = 0  # radix top-k
        # a sharded body that sampled the vocabulary keeps the fp32 logits it gathered
        if slot.logits_layout is not None and slot.logits_layout.kind == "vocab":
            num_buffers += 1
        if num_buffers == 0:
            return 0
        if allocator_keeps_presize_unsplit():
            print_info_once(
                "The post-verify graph pool is not presized: allocator config"
            )
            return 0

        def free_bytes() -> int:
            torch.cuda.empty_cache()  # so the free reading counts cached blocks
            return torch.cuda.mem_get_info()[0]

        graph_sizes = self._target_worker.model_runner.decode_cuda_graph_capture_bs
        return pool_presize_bytes(
            max_requests=max([slot.num_requests, *graph_sizes]),
            tokens_per_request=slot.tokens_per_request,
            vocab=slot.sampled_vocab,
            num_buffers=num_buffers,
            reserved=reserved,
            free_bytes=free_bytes,
        )

    def _key(
        self,
        batch: ScheduleBatch,
        verify_input: Any,
        logits_output: Any,
        can_run_cuda_graph: bool,
        max_top_k: Optional[int] = None,
    ) -> Optional[tuple]:
        from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN

        info = batch.sampling_info
        logits_layout = logits_output.next_token_logits_layout
        is_vocab_sharded = logits_layout is not None and logits_layout.kind == "vocab"
        if (
            not can_run_cuda_graph
            or batch.forward_mode.is_idle()
            or verify_input.topk != 1
            or batch.hisparse_coordinator is not None
            or verify_input.draft_probs is not None
            or info.facts.edits_logits
            # the replayed sampling info carries no seeds and no min-p
            or info.facts.seeded
            or info.facts.need_min_p
            # compute_spec_logprobs reads the gathered logits off logits_output
            or (batch.return_logprob and is_vocab_sharded)
        ):
            return None
        return (
            len(batch.seq_lens),
            bool(info.facts.all_greedy),
            bool(info.facts.need_top_k),
            bool(info.facts.need_top_p),
            max_top_k,
            SIMULATE_ACC_LEN > 0,
            batch.mamba_track_indices is not None,
            verify_input.draft_token_num,
            verify_input.max_tree_depth,
            # the graphs read the verify logits in place; a runner may own several
            logits_output.next_token_logits.data_ptr(),
            # shards borrow the full logits storage, so the pointer alone is ambiguous
            is_vocab_sharded,
        )

    def _make_slot(
        self,
        staged: dict[str, torch.Tensor],
        batch: ScheduleBatch,
        verify_input: Any,
        logits_output: Any,
        max_top_k: Optional[int] = None,
    ) -> SimpleNamespace:
        from sglang.srt.runtime_context import mamba_track_grid

        info = batch.sampling_info
        return SimpleNamespace(
            num_requests=len(batch.seq_lens),
            tokens_per_request=verify_input.draft_token_num,
            max_tree_depth=verify_input.max_tree_depth,
            # Only the facts the key holds: a replay never reads the capture
            # round's any_greedy, npu eligibility, or max_top_k (the slot's own
            # max_top_k below is the compact target support's bound).
            facts=SamplingFacts(
                all_greedy=info.facts.all_greedy,
                need_top_k=info.facts.need_top_k,
                need_top_p=info.facts.need_top_p,
            ),
            max_top_k=max_top_k,
            unused_sampling_tensor=torch.empty(0, device=batch.device),
            return_logprob=bool(batch.return_logprob),
            logits=logits_output.next_token_logits,
            logits_layout=logits_output.next_token_logits_layout,
            staged=staged,
            device=batch.device,
            forward_mode=batch.forward_mode,
            tree_cache=batch.tree_cache,
            track_interval=(
                mamba_track_grid(batch.tree_cache.page_size)
                if batch.mamba_track_indices is not None
                else 0
            ),
        )

    def _body(self, slot: SimpleNamespace) -> tuple:
        """Sampling and acceptance, then the commit outputs; recorded in SGLang's
        post-verify graph."""
        from sglang.kernels.ops.speculative.eagle import prepare_verify_commit_outputs

        predict, accept_lens, accept_index, slot.sampled_vocab = _sample(
            slot, self._speculative_runtime_hooks.local_keys
        )
        new_seq_lens, bonus_tokens, commit_steps, draft_extend_inputs = (
            prepare_verify_commit_outputs(
                predict,
                accept_index,
                accept_lens,
                slot.staged["seq_lens"],
                num_draft_tokens=slot.tokens_per_request,
                mamba_track_interval=slot.track_interval,
            )
        )
        return (
            predict,
            accept_lens,
            accept_index,
            new_seq_lens,
            bonus_tokens,
            draft_extend_inputs,
            commit_steps,
        )

    def _commit(self, slot: SimpleNamespace, outputs: tuple) -> None:
        from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

        # the batch fields the commit reads, on the slot's staged copies
        staged = slot.staged
        batch_view = SimpleNamespace(
            forward_mode=slot.forward_mode,
            seq_lens=staged["seq_lens"],
            req_pool_indices=staged["req_pool_indices"],
            mamba_track_indices=staged.get("track_indices"),
            tree_cache=slot.tree_cache,
        )
        state_slots = None
        if "state_slots" in staged:
            state_slots = ForwardStateSlots(
                staged["state_slots"],
                staged.get("track_state_slots"),
                staged.get("request_units"),
            )
        commit_mamba_states_after_verify(
            self._target_worker,
            batch_view,
            outputs[1],
            outputs[2],
            slot.tokens_per_request,
            prepared_step_indices=outputs[6],
            state_slots=state_slots,
        )


def _sample(slot: SimpleNamespace, local_keys: LocalKeysFn) -> tuple:
    """eagle_sample over the slot's staged inputs with the hooks' local keys, and the
    vocabulary width it sampled over."""
    staged = slot.staged
    unused = slot.unused_sampling_tensor
    # Only the staged tensors change between replays; the rest stay empty or None
    # so a stray read fails rather than seeing the capture round's values.
    assert slot.facts.all_greedy or "temperatures" in staged
    sampling_info = SimpleNamespace(
        penalties=None,
        logit_bias=None,
        sampling_seeds=None,
        watermark=None,
        facts=slot.facts,
        temperatures=staged.get("temperatures", unused),
        top_ks=staged.get("top_ks", unused),
        top_ps=staged.get("top_ps", unused),
        min_ps=unused,
    )
    verify_view = SimpleNamespace(
        draft_token=staged["draft_tokens"],
        draft_token_num=slot.tokens_per_request,
        max_tree_depth=slot.max_tree_depth,
        retrieve_index=staged["retrieve_index"],
        retrieve_next_token=staged["retrieve_next_token"],
        retrieve_next_sibling=staged["retrieve_next_sibling"],
        tree_topk=1,
        draft_probs=None,
        custom_mask=None,
        positions=None,
    )
    batch = SimpleNamespace(
        device=slot.device,
        forward_mode=ForwardMode.TARGET_VERIFY,
        seq_lens=staged["seq_lens"],
        sampling_info=sampling_info,
        req_pool_indices=staged["req_pool_indices"],
        return_logprob=slot.return_logprob,
    )
    logits_output = LogitsProcessorOutput(
        next_token_logits=slot.logits,
        next_token_logits_layout=slot.logits_layout,
    )
    predict, accept_lens, accept_index = eagle_sample(
        verify_view,
        batch,
        logits_output,
        slot.logits,
        sampling_info,
        watermark=False,
        uno_target_max_top_k=slot.max_top_k,
        simulated_acc_len=staged.get("sim_accept_len"),
        sparse_bonus_argmax=slot.max_top_k is not None,
        local_keys=local_keys,
    )
    # a sharded body gathers the full vocabulary unless it sampled on the shards (0)
    layout = logits_output.next_token_logits_layout
    sampled_vocab = (
        0
        if layout is not None and layout.kind == "vocab"
        else logits_output.next_token_logits.shape[-1]
    )
    return predict, accept_lens, accept_index, sampled_vocab


class _PostVerifyGraphs:
    """SGLang-owned post-verify graphs: per key, two slots of fixed staging buffers
    and outputs alternate, so one round's outputs stay valid while the host consumes
    them; the mamba state commit replays on a side stream until join()."""

    def __init__(self, *, body: Callable, commit: Callable, sim_rng: torch.Generator):
        self._body, self._commit = body, commit
        # forced acceptance lengths: the worker's one stream, from which SGLang's eager
        # verify draws too; once per round, whatever else uses the global RNG
        self._sim_rng = sim_rng
        self._states: dict[tuple, SimpleNamespace] = {}
        self._max_states = _MAX_POST_VERIFY_STATES
        self._pool = None
        # (slot, largest segment reserved) -> bytes of a new segment its capture takes
        # and frees, 0 when that segment holds the key's buffers
        self.presize: Optional[Callable] = None
        self._reserved = 0
        self._side_stream = self._main_done = self._commit_done = None
        self._commit_pending = False
        # The host runs up to ~2 rounds ahead; a pinned slot is rewritten only after
        # the event behind its last copy has completed.
        self._sim_host: list[torch.Tensor] = []
        self._sim_done: list[Optional[torch.cuda.Event]] = []
        self._sim_turn = 0

    def run(
        self, *, key: tuple, inputs: dict, make_slot: Callable, sim_max_len: int
    ) -> Optional[tuple]:
        state = self._states.get(key)
        if state is None:
            if len(self._states) >= self._max_states:
                shrunk = self._max_states < _MAX_POST_VERIFY_STATES
                print_warning_once(
                    f"{len(self._states)} post-verify graph keys: new ones run eagerly"
                    + (" (a capture grew the graph pool)" if shrunk else "")
                )
                return None
            state = self._states[key] = SimpleNamespace(
                warmups=0, turn=0, slots=[None, None]
            )
        turn, state.turn = state.turn, state.turn ^ 1
        sim_len, sim_turn = self._draw_sim_len(sim_max_len)
        slot = state.slots[turn]
        if slot is None:
            staged = {name: src.clone() for name, src in inputs.items()}
            if sim_len is not None:
                staged["sim_accept_len"] = sim_len.to(
                    inputs["seq_lens"].device, copy=True
                )
            slot = state.slots[turn] = make_slot(staged)
            slot.staged, slot.graph, slot.commit_graph = staged, None, None
            slot.outputs = None
            slot.load_plan = (
                SmallFieldCopyPlan(allow_pinned_src=True) if _ONE_LAUNCH_LOAD else None
            )
        self._load(slot, inputs, sim_len)
        if sim_len is not None:
            self._record_sim_done(sim_turn)
        if slot.graph is None:
            if state.warmups < _NUM_WARMUP * 2:
                state.warmups += 1
                outputs = self._body(slot)
                self._commit(slot, outputs)
                if slot.outputs is None:
                    # the slot's static outputs, outside the graph pool
                    slot.outputs = tree_map_only(
                        torch.Tensor,
                        lambda t: torch.empty_like(
                            t, memory_format=torch.contiguous_format
                        ),
                        outputs,
                    )
                # the copy the graph will run, compiled outside the capture
                _copy_outputs(slot.outputs, outputs)
                return outputs[:6]
            self._capture(slot)
        slot.graph.replay()
        self._main_done.record()
        self._side_stream.wait_event(self._main_done)
        with torch.cuda.stream(self._side_stream):
            slot.commit_graph.replay()
        self._commit_done.record(self._side_stream)
        self._commit_pending = True
        return slot.outputs[:6]

    def join(self) -> None:
        if self._commit_pending:
            torch.cuda.current_stream().wait_event(self._commit_done)
            self._commit_pending = False

    @staticmethod
    def _load(slot: SimpleNamespace, inputs: dict, sim_len) -> None:
        staged = slot.staged
        if slot.load_plan is not None:
            dsts, srcs = [staged[name] for name in inputs], list(inputs.values())
            if sim_len is not None:
                dsts.append(staged["sim_accept_len"])
                srcs.append(sim_len)
            # one launch for the round's inputs and the pinned host draw
            if slot.load_plan(dsts, srcs):
                return
        # One multi-tensor copy per dtype; one copy per input costs ~4 us of GPU time.
        groups: dict = {}
        for name, src in inputs.items():
            dsts, srcs = groups.setdefault(src.dtype, ([], []))
            dsts.append(staged[name])
            srcs.append(src)
        for dsts, srcs in groups.values():
            torch._foreach_copy_(dsts, srcs, non_blocking=True)
        if sim_len is not None:
            staged["sim_accept_len"].copy_(sim_len, non_blocking=True)

    def _draw_sim_len(
        self, max_len: int
    ) -> tuple[Optional[torch.Tensor], Optional[int]]:
        from sglang.srt.speculative.spec_utils import (
            SIMULATE_ACC_LEN,
            SIMULATE_ACC_METHOD,
            sample_simulated_acc_len,
        )

        if SIMULATE_ACC_LEN <= 0:
            return None, None
        if not self._sim_host:
            self._sim_host = [
                torch.zeros((1,), dtype=torch.int64, pin_memory=True) for _ in range(4)
            ]
            self._sim_done = [None] * len(self._sim_host)
        turn = self._sim_turn
        self._sim_turn = (turn + 1) % len(self._sim_host)
        done = self._sim_done[turn]
        if done is not None and not done.query():
            done.synchronize()
        host = self._sim_host[turn]
        host[0] = sample_simulated_acc_len(
            SIMULATE_ACC_LEN, SIMULATE_ACC_METHOD, max_len, generator=self._sim_rng
        )
        return host, turn

    def draw_sim_len_on(
        self, max_len: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        sim_len, turn = self._draw_sim_len(max_len)
        if sim_len is None:
            return None
        staged = sim_len.to(device, non_blocking=True)
        self._record_sim_done(turn)
        return staged

    def _record_sim_done(self, turn: int) -> None:
        if self._sim_done[turn] is None:
            self._sim_done[turn] = torch.cuda.Event()
        self._sim_done[turn].record()

    def _capture(self, slot: SimpleNamespace) -> None:
        from sglang.srt.distributed.parallel_state import graph_capture

        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
            self._side_stream = torch.cuda.Stream()
            self._main_done, self._commit_done = torch.cuda.Event(), torch.cuda.Event()
        # the eager warm-ups allocated the slot's static outputs
        assert slot.outputs is not None, "post-verify capture before a warm-up"
        presize = 0
        # past main's bound the pool grows per key anyway
        if (
            self.presize is not None
            and self._max_states > _MAX_UNPRESIZED_POST_VERIFY_STATES
        ):
            presize = self.presize(slot, self._reserved)
            self._reserved = max(self._reserved, presize)
        gc_was_enabled = gc.isenabled()
        # A collection here can destroy an unreachable older graph, which is not
        # permitted on a capturing stream and aborts the process.
        gc.disable()
        try:
            graph = torch.cuda.CUDAGraph()
            with graph_capture(stream=torch.cuda.current_stream()) as ctx:
                with torch.cuda.graph(
                    graph,
                    pool=self._pool,
                    stream=ctx.stream,
                    capture_error_mode="thread_local",
                ):
                    if presize:  # one segment for the largest key; later keys split it
                        scratch = torch.empty(
                            presize, dtype=torch.uint8, device=slot.device
                        )
                        del scratch
                    reserved = _large_pool_reserved()
                    _copy_outputs(slot.outputs, self._body(slot))
                    growth = _large_pool_reserved() - reserved
            # Captured after the main graph in the same pool and replayed after it.
            commit_graph = torch.cuda.CUDAGraph()
            self._side_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.graph(
                commit_graph,
                pool=self._pool,
                stream=self._side_stream,
                capture_error_mode="thread_local",
            ):
                self._commit(slot, slot.outputs)
            torch.cuda.current_stream().wait_stream(self._side_stream)
        finally:
            if gc_was_enabled:
                gc.enable()
        # e.g. no presize, a larger adaptive draft, or a padded sharded body's gather
        if self._max_states > _MAX_UNPRESIZED_POST_VERIFY_STATES and _on_any_tp_rank(
            growth > 0
        ):
            self._max_states = _MAX_UNPRESIZED_POST_VERIFY_STATES
            if growth > 0:
                self._warn_grown(slot, growth)
        slot.graph, slot.commit_graph = graph, commit_graph
        logger.info(
            "Captured the EAGLE post-verify graphs for batch size %d",
            slot.num_requests,
        )

    def _warn_grown(self, slot: SimpleNamespace, growth: int) -> None:
        if self._reserved:
            state = f"has a {self._reserved >> 20} MiB reserve but"
            advice = " Fewer requests per rank or draft tokens take less memory."
        else:  # any growth lowers the bound, whatever the batch
            state, advice = "is not presized and", ""
        logger.warning(
            "The post-verify graph pool %s grew by %d MiB in the capture of %d rows (%d "
            "requests x %d tokens), vocab %d. At most %d graph keys are kept now, not "
            "%d: batch sizes past them run without CUDA graphs, which is slower.%s",
            state,
            growth >> 20,
            slot.num_requests * slot.tokens_per_request,
            slot.num_requests,
            slot.tokens_per_request,
            # 0: sampled on the shards
            slot.sampled_vocab or slot.logits.shape[-1],
            _MAX_UNPRESIZED_POST_VERIFY_STATES,
            _MAX_POST_VERIFY_STATES,
            advice,
        )


def _large_pool_reserved() -> int:
    return torch.cuda.memory_stats()["reserved_bytes.large_pool.current"]


def _on_any_tp_rank(flag: bool) -> bool:
    """So every TP rank keeps one key bound: a key one rank captures and another runs
    eagerly hangs the capture's collectives."""
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().tp_size == 1:
        return flag
    flag = torch.tensor([flag], dtype=torch.int32)
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MAX, group=get_parallel().tp_group.cpu_group
    )
    return bool(flag.item())


def _copy_outputs(dsts: tuple, srcs: tuple) -> None:
    """Copy a round's outputs into a slot's static ones of the same structure, shapes
    and dtypes, as the graph runners fill their static buffers: one grouped copy, a
    single launch while every output has at most 8192 elements."""
    from sglang.srt.model_executor.runner_utils.buffers import _grouped_foreach_copy_

    dst_leaves, dst_spec = tree_flatten(dsts)
    src_leaves, src_spec = tree_flatten(srcs)
    assert dst_spec == src_spec, "post-verify outputs changed structure"
    pairs = [(d, s) for d, s in zip(dst_leaves, src_leaves) if s is not None]
    for d, s in pairs:
        assert d.shape == s.shape and d.dtype == s.dtype, (
            f"post-verify output changed: {tuple(s.shape)} {s.dtype}, "
            f"static buffer {tuple(d.shape)} {d.dtype}"
        )
    _grouped_foreach_copy_([d for d, _ in pairs], [s for _, s in pairs])


def _post_verify_inputs(
    batch: ScheduleBatch,
    verify_input: Any,
    state_slots: Optional[ForwardStateSlots] = None,
) -> dict[str, torch.Tensor]:
    """The round's inputs the post-verify graphs read, staged into fixed buffers.
    ``state_slots``: the verify forward's own, which the mamba commit writes."""
    info = batch.sampling_info
    inputs = {
        "draft_tokens": verify_input.draft_token,
        "retrieve_index": verify_input.retrieve_index,
        "retrieve_next_token": verify_input.retrieve_next_token,
        "retrieve_next_sibling": verify_input.retrieve_next_sibling,
        "seq_lens": batch.seq_lens,
        "req_pool_indices": batch.req_pool_indices,
    }
    if not info.facts.all_greedy:
        inputs.update(
            temperatures=info.temperatures, top_ks=info.top_ks, top_ps=info.top_ps
        )
    if batch.mamba_track_indices is not None:
        inputs["track_indices"] = batch.mamba_track_indices
    if state_slots is not None:
        inputs["state_slots"] = state_slots.working
        if state_slots.track is not None:
            inputs["track_state_slots"] = state_slots.track
        if state_slots.request_units is not None:
            inputs["request_units"] = state_slots.request_units
    return inputs
