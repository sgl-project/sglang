from __future__ import annotations

import logging
from array import array
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from sglang.srt.layers.dp_attention import require_mlp_sync, require_mlp_tp_gather
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.dp_attn import prepare_mlp_sync_batch_raw
from sglang.srt.mem_cache.allocation_sizing import (
    get_max_decode_ahead,
    get_spec_decode_headroom,
)
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
from sglang.srt.model_executor.model_runner import _all_ranks
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.runtime_context import get_disagg, get_parallel, get_schedule
from sglang.srt.sampling.sampling_params import SamplingParams

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)


class _ProbeTreeCache(SimpleNamespace):
    """Allocation-only stand-in: the speculative step runs before the prefix cache
    exists and frees its rows by clearing the pools."""

    def supports_swa(self) -> bool:
        return False

    def supports_mamba(self) -> bool:
        return False

    def supports_prefix_sharing(self) -> bool:
        return True

    def evict_for_alloc(self, demand) -> None:
        pass

    def maybe_hand_to_session(self, req) -> None:
        pass


def _backed_prefix_ctx(model_runner, num_tokens: int):
    pool = getattr(model_runner, "token_to_kv_pool", None)
    if pool is not None and getattr(pool, "post_capture_active", False):
        return pool.backed_prefix_view(num_tokens)
    return nullcontext()


def _back_used_slots(
    scheduler: Scheduler, batch: ScheduleBatch, decode_step: bool = False
) -> int:
    # Before finalization a post-capture pool backs only its first page. A decode
    # step may allocate inside the worker, after this; after a clear the allocator
    # hands out the lowest free pages, so back the most a request can hold past
    # its committed tokens, for every request, after the used slots.
    page_size = batch.token_to_kv_pool_allocator.page_size
    if isinstance(batch.token_to_kv_pool_allocator, ChainAllocator):
        # probe_capacity_ctx already backed [0, probe_bytes) for every band.
        return page_size
    new_pages = 0
    if decode_step:
        ahead = get_max_decode_ahead(page_size) + get_spec_decode_headroom(page_size)
        new_pages = len(batch.reqs) * -(-ahead // page_size)
    rows = batch.req_to_token_pool.req_to_token[batch.req_pool_indices]
    num_tokens = int(rows.max()) + 1 + (new_pages + 1) * page_size
    runners = [scheduler.tp_worker.model_runner]
    if scheduler.draft_worker is not None:
        runners += list(scheduler.draft_worker._draft_model_runners())
    for runner in runners:
        if runner.token_to_kv_pool.post_capture_active:
            runner.token_to_kv_pool.ensure_backed_tokens(num_tokens)
    seen_backings = set()
    for runner in runners:
        req_pool = getattr(runner, "req_to_token_pool", None)
        backing = getattr(req_pool, "mamba_backing", None)
        if backing is None or id(backing) in seen_backings:
            continue
        seen_backings.add(id(backing))
        max_slot = 0
        mapping = getattr(req_pool, "req_index_to_mamba_index_mapping", None)
        if mapping is not None and len(batch.req_pool_indices) > 0:
            max_slot = max(max_slot, int(mapping[batch.req_pool_indices].max()))
        track = getattr(
            req_pool, "req_index_to_mamba_ping_pong_track_buffer_mapping", None
        )
        if track is not None and len(batch.req_pool_indices) > 0:
            max_slot = max(max_slot, int(track[batch.req_pool_indices].max()))
        allocator = getattr(req_pool, "mamba_allocator", None)
        if allocator is not None:
            # After clear() slots are allocated sequentially from 1; leave room
            # for any extra tracking slots allocated inside the decode step.
            used = allocator.size - allocator.available_size()
            extra = len(batch.reqs) if decode_step else 0
            max_slot = max(max_slot, used + extra)
        if max_slot > 0:
            backing.ensure_backed_slots(max_slot)
    return num_tokens


@contextmanager
def _backed_slots_ctx(
    scheduler: Scheduler, batch: ScheduleBatch, decode_step: bool = False
):
    num_tokens = _back_used_slots(scheduler, batch, decode_step=decode_step)
    runners = [scheduler.tp_worker.model_runner]
    if scheduler.draft_worker is not None:
        runners += list(scheduler.draft_worker._draft_model_runners())
    with ExitStack() as stack:
        for runner in runners:
            stack.enter_context(_backed_prefix_ctx(runner, num_tokens))
        yield


def _prepare_launch(batch: ScheduleBatch, model_runner) -> None:
    """As the scheduler does at each launch."""
    batch.sampling_info.set_launch_state(
        batch.reqs,
        model_runner.sampling_params_pool.gather(
            batch.req_pool_indices, batch.req_pool_indices_cpu
        ),
        num_prefill_rows=batch.num_prefill_rows(),
    )
    if require_mlp_sync():
        # Every rank probes the same shape, so the gathered counts agree.
        prepare_mlp_sync_batch_raw(
            batch,
            model_runner=model_runner,
            get_idle_batch=None,
            disable_cuda_graph=cuda_graph_fully_disabled(),
            require_mlp_tp_gather=require_mlp_tp_gather(),
            offload_tags=set(),
        )


def _peak_growth(step) -> int:
    """Allocator growth of ``step`` from an empty cache: the resize reads free memory
    with the cache emptied, so blocks cached by an earlier step must not hide this
    one's need."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base_bytes = torch.cuda.memory_stats()["reserved_bytes.all.current"]
    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    return torch.cuda.memory_stats()["reserved_bytes.all.peak"] - base_bytes


def _speculative_step(scheduler: Scheduler) -> int:
    """Allocator growth of one speculative decode step at the largest decode graph
    batch, through the speculative worker's own forward.

    N short requests are prefilled first, so the step starts from the draft input
    the worker produced itself; their rows are freed by clearing the pools. That
    prefill is one batch the scheduler could form: its tokens stay within the
    per-rank chunked prefill size, so N page-sized prompts are shortened when they
    would exceed it. Only the decode step is measured; the largest prefill bucket
    is measured on its own."""
    model_runner = scheduler.tp_worker.model_runner
    decode_runner = model_runner.decode_cuda_graph_runner
    assert isinstance(decode_runner, DecodeCudaGraphRunner)
    page_size = get_schedule().page_size
    prompt_len = page_size
    chunked_prefill_size = get_schedule().chunked_prefill_size
    if chunked_prefill_size is not None and chunked_prefill_size > 0:
        prompt_len = max(
            1, min(page_size, chunked_prefill_size // decode_runner.max_bs)
        )
    sampling_params = SamplingParams(temperature=0.7, top_p=0.9, max_new_tokens=1 << 20)
    reqs = []
    for i in range(decode_runner.max_bs):
        req = Req(
            rid=f"spec-step-probe-{i}",
            origin_input_text="",
            origin_input_ids=array("q", [1 + i % 1000] * prompt_len),
            sampling_params=sampling_params,
        )
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.logprob_start_len = -1
        req.extend_end = len(req.origin_input_ids)
        reqs.append(req)
    batch = ScheduleBatch.init_new(
        reqs=reqs,
        req_to_token_pool=model_runner.req_to_token_pool,
        token_to_kv_pool_allocator=model_runner.token_to_kv_pool_allocator,
        tree_cache=_ProbeTreeCache(
            page_size=page_size,
            device=model_runner.device,
            req_to_token_pool=model_runner.req_to_token_pool,
            token_to_kv_pool_allocator=model_runner.token_to_kv_pool_allocator,
        ),
        model_config=model_runner.model_config,
        spec_algorithm=scheduler.spec_algorithm,
        device=model_runner.device,
    )
    worker = scheduler.draft_worker
    allocator = model_runner.token_to_kv_pool_allocator
    if (
        isinstance(allocator, ChainAllocator)
        and model_runner.token_to_kv_pool.post_capture_active
    ):
        ahead = get_max_decode_ahead(page_size) + get_spec_decode_headroom(page_size)
        probe_bytes = allocator.probe_bytes_for(
            num_reqs=decode_runner.max_bs,
            prompt_len=prompt_len,
            decode_ahead_tokens=ahead,
        )
        probe_ctx = allocator.probe_capacity_ctx(probe_bytes)
    else:
        probe_ctx = nullcontext()
    with probe_ctx:
        try:
            batch.prepare_for_extend()
            model_runner.sampling_params_pool.write(reqs)
            _prepare_launch(batch, model_runner)
            if batch.input_ids is None and batch.prefill_input_ids_cpu is not None:
                batch.input_ids = batch.prefill_input_ids_cpu.to(
                    batch.device, non_blocking=True
                )
                batch.prefill_input_ids_cpu = None
            with _backed_slots_ctx(scheduler, batch):
                result = worker.forward_batch_generation(batch)
            # As the scheduler carries a round's result into the next decode round.
            batch.spec_info = result.next_draft_input
            if (
                result.new_seq_lens is not None
                and result.new_seq_lens is not batch.seq_lens
            ):
                batch.seq_lens = result.new_seq_lens
                if batch.seq_lens_cpu is not None:
                    batch.seq_lens_cpu = result.new_seq_lens.to("cpu")
                    batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            batch.input_ids = None
            batch.prepare_for_decode()
            _prepare_launch(batch, model_runner)
            with _backed_slots_ctx(scheduler, batch, decode_step=True):
                return _peak_growth(lambda: worker.forward_batch_generation(batch))
        finally:
            model_runner.req_to_token_pool.clear()
            model_runner.token_to_kv_pool_allocator.clear()
            worker.clear_cache_pool()


@torch.no_grad()
def measure_post_capture_transient(scheduler: Scheduler) -> None:
    """Record the largest allocator growth of the worst shapes serving reaches, before
    the post-capture KV resize: the largest prefill bucket, then the largest decode
    batch, or one full speculative step at that batch when there is a draft (the
    target verify replays inside it).

    The recorded size is the largest any launch rank measured, so all ranks
    size the same KV pool."""
    model_runner = scheduler.tp_worker.model_runner
    # Capture drops batch sizes off the attention alignment, so the largest
    # graph can be below the configured max_bs.
    decode_runner = getattr(model_runner, "decode_cuda_graph_runner", None)
    model_runner.post_capture_decode_max_bs = (
        decode_runner.max_bs
        if isinstance(decode_runner, DecodeCudaGraphRunner)
        else None
    )
    page_size = getattr(getattr(model_runner, "token_to_kv_pool", None), "page_size", 1)
    with _backed_prefix_ctx(model_runner, page_size):
        prefill = _peak_growth(
            lambda: model_runner.replay_post_capture_shape("prefill")
        )
    eager_prefill = 0
    if get_parallel().attn_dp_size > 1 and isinstance(
        getattr(model_runner, "prefill_cuda_graph_runner", None),
        PrefillCudaGraphRunner,
    ):
        # Under DP attention a step replays the prefill graph only when every
        # rank votes for it. A rank whose batch cannot (a decode batch without
        # the 1-token-extend view: grammar, logprobs, speculative decoding, a2a
        # MoE, SSM state) makes every rank run that step eagerly, so the eager
        # chunk is a served shape too.
        with _backed_prefix_ctx(model_runner, page_size):
            eager_prefill = _peak_growth(
                lambda: model_runner.replay_post_capture_shape(
                    "prefill", replay_graph=False
                )
            )
    if (
        scheduler.draft_worker is not None
        and get_disagg().disaggregation_mode != "prefill"
    ):
        decode_label, decode = "speculative step", _speculative_step(scheduler)
    else:
        decode_label = "decode"
        decode = _peak_growth(lambda: model_runner.replay_post_capture_shape("decode"))
    (model_runner.post_capture_transient_bytes,) = _all_ranks(
        [max(prefill, eager_prefill, decode)], op=dist.ReduceOp.MAX
    )
    eager_note = (
        f", eager prefill {eager_prefill / (1 << 30):.2f} GB" if eager_prefill else ""
    )
    logger.info(
        "Post-capture KV sizing: transient %.2f GB (prefill %.2f GB%s, %s %.2f GB)",
        model_runner.post_capture_transient_bytes / (1 << 30),
        prefill / (1 << 30),
        eager_note,
        decode_label,
        decode / (1 << 30),
    )
