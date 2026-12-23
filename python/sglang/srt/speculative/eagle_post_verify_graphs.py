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

import contextlib
import logging
import math
import os
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch
from torch.utils._pytree import tree_flatten, tree_map_only

from sglang.kernels.ops.memory.small_field_copy import SmallFieldCopyPlan
from sglang.srt import runtime_context
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.speculative_runtime import (
    STOCK_SPECULATIVE_RUNTIME_HOOKS,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import spec_utils
from sglang.srt.speculative.eagle_utils import _VERIFY_RENORM_CHUNK_ROWS, eagle_sample

if TYPE_CHECKING:
    from sglang.kernels.plugin_kernels.megakernel.spec import LocalKeysFn
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)

# Eager rounds per post-verify key before its graphs are captured.
_NUM_WARMUP = 2
# Bounded by target verify capture_bs buckets across greedy / compact / dense modes.
_MAX_POST_VERIFY_STATES = 256
_PRECAPTURE_HEADROOM_BYTES = 512 << 20
# flashinfer.topk.topk_clusters_exact allocates a (rows, 4 * vocab) int32 overflow buffer.
_TOPK_OVERFLOW_BYTES_PER_ELEM = 16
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
    free_bytes: int,
    extra_bytes: int = 0,
) -> int:
    """num_buffers fp32 [requests * tokens, vocab] buffers plus extra_bytes and a
    margin; 0 (the pool grows per key) without _PRESIZE_SPARE to spare."""
    nbytes = num_buffers * max_requests * tokens_per_request * vocab * 4 + extra_bytes
    nbytes += _PRESIZE_MARGIN
    if free_bytes < nbytes + _PRESIZE_SPARE:
        logger.warning(
            "The post-verify graph pool is not presized: %.2f GiB free for %.2f GiB",
            free_bytes / 2**30,
            nbytes / 2**30,
        )
        return 0
    logger.info(
        "The post-verify graph pool is presized to %.2f GiB (%d buffers + %.2f MiB "
        "for %d requests x %d tokens, vocab %d)",
        nbytes / 2**30,
        num_buffers,
        extra_bytes / 2**20,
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
        # A private pool never returns segments: the first dense sampled capture takes and
        # frees the largest key's scratch, so later keys split that segment.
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
        state_slots = self._verify_state_slots(batch)
        raw_bs = len(batch.seq_lens)
        padded_bs, padded_logits = self._resolve_padded_view(
            raw_bs=raw_bs,
            tokens_per_request=verify_input.draft_token_num,
            logits=logits_output.next_token_logits,
            can_run_cuda_graph=can_run_cuda_graph,
        )
        key = self._key(
            batch,
            verify_input,
            logits_output,
            can_run_cuda_graph,
            max_top_k,
            padded_bs=padded_bs,
        )
        if key is None:
            return None
        out = self._graphs.run(
            key=key,
            inputs=_post_verify_inputs(batch, verify_input, state_slots),
            make_slot=lambda staged: self._make_slot(
                staged,
                batch,
                verify_input,
                logits_output,
                max_top_k,
                padded_bs=padded_bs,
                padded_logits=padded_logits,
            ),
            sim_max_len=verify_input.max_tree_depth,
            padded_bs=padded_bs,
            tokens_per_request=verify_input.draft_token_num,
        )
        if out is None or raw_bs == padded_bs:
            return out
        return _slice_post_verify_outputs(out, raw_bs, verify_input.draft_token_num)

    def _resolve_padded_view(
        self,
        *,
        raw_bs: int,
        tokens_per_request: int,
        logits: torch.Tensor,
        can_run_cuda_graph: bool,
    ) -> tuple[int, torch.Tensor]:
        if not can_run_cuda_graph or self._stages_state_slots:
            return raw_bs, logits
        runner = getattr(
            self._target_worker.model_runner, "decode_cuda_graph_runner", None
        )
        if (
            runner is None
            or getattr(runner, "ragged_verify_mode", False)
            or getattr(runner, "raw_bs", None) != raw_bs
        ):
            return raw_bs, logits
        padded_bs = int(getattr(runner, "bs", 0) or 0)
        if padded_bs <= raw_bs or logits.ndim != 2 or not logits.is_contiguous():
            return raw_bs, logits
        padded_rows = padded_bs * tokens_per_request
        vocab_width = logits.shape[-1]
        needed = logits.storage_offset() + padded_rows * vocab_width
        capacity = logits.untyped_storage().nbytes() // logits.element_size()
        if needed > capacity:
            return raw_bs, logits
        padded_logits = torch.empty(0, dtype=logits.dtype, device=logits.device).set_(
            logits.untyped_storage(),
            logits.storage_offset(),
            (padded_rows, vocab_width),
            (vocab_width, 1),
        )
        return padded_bs, padded_logits

    def pre_capture(self, *, draft_token_num: int, max_tree_depth: int) -> None:
        """Pre-capture greedy and compact-sampled post-verify graphs across the
        target runner's decode buckets so serving takes zero live capture stalls."""
        from sglang.srt.runtime_context import get_spec
        from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN

        if SIMULATE_ACC_LEN > 0:
            return
        model_runner = getattr(self._target_worker, "model_runner", None)
        if model_runner is None:
            return
        if (
            getattr(
                getattr(model_runner, "server_args", None),
                "disaggregation_mode",
                None,
            )
            == "prefill"
        ):
            return
        if self._stages_state_slots is None:
            self._stages_state_slots = (
                mambaish_config(getattr(model_runner, "model_config", None)) is not None
            )
        if self._stages_state_slots:
            return
        runner = getattr(model_runner, "decode_cuda_graph_runner", None)
        if runner is None or getattr(runner, "ragged_verify_mode", False):
            return
        capture_bs = list(getattr(runner, "capture_bs", None) or ())
        backing = getattr(
            getattr(runner, "buffers", None), "next_token_logits_buffer", None
        )
        if (
            not capture_bs
            or backing is None
            or not backing.is_cuda
            or backing.shape[0] < max(capture_bs) * draft_token_num
        ):
            return

        t0 = time.perf_counter()
        # Avoid uninitialized NaNs in the shared logits buffer before any forward runs.
        backing.zero_()
        device = backing.device
        sorted_bs = sorted(set(capture_bs))
        buckets_desc = list(reversed(sorted_bs))
        padded_buckets_desc = [
            bs
            for idx, bs in enumerate(sorted_bs)
            if (bs > 1 if idx == 0 else bs > sorted_bs[idx - 1] + 1)
        ]
        padded_buckets_desc.reverse()

        sharded_spec = self._resolve_sharded_logits_spec(runner, model_runner, backing)
        modes: list[tuple[bool, bool, bool, Optional[int], bool, list[int], int]] = [
            (True, False, False, None, sharded_spec is not None, buckets_desc, 0)
        ]

        if (
            envs.SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING.get()
            and not get_spec().speculative_use_rejection_sampling
            and backing.shape[-1] >= 2
        ):
            compact_k = min(64, backing.shape[-1])
            # Capture sharded compact before unsharded so the larger (gather + overflow)
            # high-water mark enters the shared graph pool first without splitting segments.
            if sharded_spec is not None and padded_buckets_desc:
                _, out_dtype, _ = sharded_spec
                modes.append(
                    (
                        False,
                        True,
                        True,
                        compact_k,
                        True,
                        padded_buckets_desc,
                        out_dtype.itemsize + _TOPK_OVERFLOW_BYTES_PER_ELEM,
                    )
                )
            modes.append(
                (
                    False,
                    True,
                    True,
                    compact_k,
                    False,
                    buckets_desc,
                    _TOPK_OVERFLOW_BYTES_PER_ELEM,
                )
            )

        from sglang.srt.model_executor.runner_utils.pool import (
            get_or_create_global_graph_capture_stream,
        )
        from sglang.srt.runtime_context import get_parallel

        try:
            tp_group = get_parallel().tp_group
        except RuntimeError:
            tp_group = None

        caller_stream = torch.cuda.current_stream(device)
        capture_stream = (
            get_or_create_global_graph_capture_stream()
            if caller_stream == torch.cuda.default_stream(device)
            else caller_stream
        )
        if capture_stream is not caller_stream:
            capture_stream.wait_stream(caller_stream)

        def _make_for_bs(
            bs: int,
            all_greedy: bool,
            need_top_k: bool,
            need_top_p: bool,
            max_top_k: Optional[int],
            sharded: bool,
        ):
            if sharded and sharded_spec is not None:
                local_vocab, out_dtype, layout = sharded_spec
                flat = backing.view(out_dtype).reshape(-1)
                numel = bs * draft_token_num * local_vocab
                if flat.numel() < numel:
                    return None
                logits = flat[:numel].view(bs * draft_token_num, local_vocab)
            else:
                logits = backing[: bs * draft_token_num]
                layout = None
            key = (
                bs,
                all_greedy,
                need_top_k,
                need_top_p,
                max_top_k,
                False,
                False,
                draft_token_num,
                max_tree_depth,
                logits.data_ptr(),
                layout is not None and layout.kind == "vocab",
            )
            inputs = _default_staged_inputs(
                padded_bs=bs,
                tokens_per_request=draft_token_num,
                device=device,
                all_greedy=all_greedy,
            )
            facts = SamplingFacts(
                all_greedy=all_greedy,
                need_top_k=need_top_k,
                need_top_p=need_top_p,
            )

            def _make(
                staged,
                _bs=bs,
                _facts=facts,
                _max_top_k=max_top_k,
                _logits=logits,
                _layout=layout,
            ):
                return SimpleNamespace(
                    num_requests=_bs,
                    tokens_per_request=draft_token_num,
                    max_tree_depth=max_tree_depth,
                    facts=_facts,
                    max_top_k=_max_top_k,
                    unused_sampling_tensor=torch.empty(0, device=device),
                    return_logprob=False,
                    logits=_logits,
                    logits_layout=_layout,
                    staged=staged,
                    device=device,
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    tree_cache=None,
                    track_interval=0,
                )

            return key, inputs, _make

        captured = 0
        pool_overflow_bytes = 0
        with torch.cuda.stream(capture_stream):
            for (
                all_greedy,
                need_top_k,
                need_top_p,
                max_top_k,
                sharded,
                bs_list,
                elem_bytes,
            ) in modes:
                if len(self._graphs._states) >= _MAX_POST_VERIFY_STATES:
                    break
                candidates = [
                    bs
                    for bs in bs_list
                    if not (
                        sharded
                        and sharded_spec is not None
                        and backing.numel() * backing.element_size()
                        < bs
                        * draft_token_num
                        * sharded_spec[0]
                        * sharded_spec[1].itemsize
                    )
                ]
                if not candidates:
                    continue
                mode_vocab = (
                    sharded_spec[2].vocab.vocab_size
                    if sharded and sharded_spec is not None
                    else int(backing.shape[-1])
                )
                warmup_set = [candidates[-1]]
                above_one = [bs for bs in candidates if bs > 1]
                if above_one and above_one[-1] != warmup_set[0]:
                    warmup_set.append(above_one[-1])
                if sharded:
                    mc_cands = [
                        bs
                        for bs in candidates
                        if 64 < bs * draft_token_num <= 1024 and bs not in warmup_set
                    ]
                    if mc_cands:
                        warmup_set.append(mc_cands[-1])
                max_warmup_bs = max(warmup_set)
                if elem_bytes > 0:
                    capture_stream.synchronize()
                    torch.cuda.empty_cache()
                    min_free = _min_free_cuda_bytes(device, tp_group)
                    warmup_need = (
                        max_warmup_bs * draft_token_num * mode_vocab * elem_bytes
                        + _PRECAPTURE_HEADROOM_BYTES
                    )
                    if warmup_need > min_free:
                        continue
                template_bs = None
                template_outputs = None
                for w_bs in warmup_set:
                    warm_entry = _make_for_bs(
                        w_bs,
                        all_greedy,
                        need_top_k,
                        need_top_p,
                        max_top_k,
                        sharded,
                    )
                    if warm_entry is None:
                        continue
                    _, warm_inputs, warm_make = warm_entry
                    template_outputs = self._graphs.warmup_outputs(
                        inputs=warm_inputs, make_slot=warm_make
                    )
                    template_bs = w_bs
                    del warm_entry, warm_inputs, warm_make
                if template_outputs is None or template_bs is None:
                    continue
                if elem_bytes > 0:
                    capture_stream.synchronize()
                    torch.cuda.empty_cache()
                    min_free = _min_free_cuda_bytes(device, tp_group)
                    filtered = []
                    for bs in candidates:
                        need_bytes = bs * draft_token_num * mode_vocab * elem_bytes
                        extra_bytes = (
                            0
                            if (not sharded and need_bytes <= pool_overflow_bytes)
                            else need_bytes
                        )
                        if extra_bytes + _PRECAPTURE_HEADROOM_BYTES <= min_free:
                            filtered.append(bs)
                    candidates = filtered
                    if not candidates:
                        continue

                mode_max_bs = 0
                for bs in candidates:
                    if len(self._graphs._states) >= _MAX_POST_VERIFY_STATES:
                        break
                    built = _make_for_bs(
                        bs,
                        all_greedy,
                        need_top_k,
                        need_top_p,
                        max_top_k,
                        sharded,
                    )
                    if built is None:
                        continue
                    key, inputs, _make = built
                    if key in self._graphs._states:
                        continue
                    self._graphs.pre_capture_key(
                        key=key,
                        inputs=inputs,
                        make_slot=_make,
                        template=(template_bs, template_outputs),
                    )
                    captured += 1
                    mode_max_bs = max(mode_max_bs, bs)
                del template_outputs
                if elem_bytes > 0 and mode_max_bs > 0:
                    pool_overflow_bytes = max(
                        pool_overflow_bytes,
                        mode_max_bs
                        * draft_token_num
                        * mode_vocab
                        * _TOPK_OVERFLOW_BYTES_PER_ELEM,
                    )

        if capture_stream is not caller_stream:
            caller_stream.wait_stream(capture_stream)
        if captured:
            capture_stream.synchronize()
            torch.cuda.empty_cache()
            logger.info(
                "Pre-captured %d EAGLE post-verify graph states (%d decode buckets) in %.2f s.",
                captured,
                len(buckets_desc),
                time.perf_counter() - t0,
            )

    @staticmethod
    def _resolve_sharded_logits_spec(
        runner: Any, model_runner: Any, backing: torch.Tensor
    ):
        from sglang.srt.layers.logits_layout import LogitsLayout, VocabSlice
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        proc = getattr(runner, "_verify_logits_processor", None)
        lm_head = getattr(getattr(model_runner, "model", None), "lm_head", None)
        if (
            proc is None
            or lm_head is None
            or not isinstance(lm_head, VocabParallelEmbedding)
            or not getattr(proc, "sharded_verify", False)
            or getattr(proc, "defer_verify_gather", False)
            or getattr(proc, "final_logit_softcapping", None) is not None
            or lm_head.shard_indices.num_added_elements_padded != 0
            or not hasattr(lm_head, "weight")
            or not backing.is_contiguous()
        ):
            return None
        indices = lm_head.shard_indices
        start = indices.org_vocab_start_index
        valid = proc._shard_valid_width(start, indices.num_org_elements)
        vocab_slice = VocabSlice(start=start, valid=valid, vocab_size=proc.vocab_size)
        layout = LogitsLayout(
            kind="vocab",
            group="tp",
            vocab=vocab_slice,
            valid_vocab_size=proc.valid_vocab_size,
        )
        out_dtype = (
            torch.float32
            if proc.use_fp32_lm_head or proc.use_fp32_lm_head_output
            else lm_head.weight.dtype
        )
        return lm_head.weight.shape[0], out_dtype, layout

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

    def _pool_presize_bytes(self, slot: SimpleNamespace) -> int:
        if allocator_keeps_presize_unsplit():
            logger.info("The post-verify graph pool is not presized: allocator config")
            return 0
        torch.cuda.empty_cache()  # so the free reading counts cached blocks
        model_runner = self._target_worker.model_runner
        graph_sizes = model_runner.decode_cuda_graph_capture_bs
        max_requests = max([slot.num_requests, *graph_sizes])
        max_rows = max_requests * slot.tokens_per_request
        vocab = slot.sampled_vocab
        runner = getattr(model_runner, "decode_cuda_graph_runner", None)
        backing = getattr(
            getattr(runner, "buffers", None), "next_token_logits_buffer", None
        )
        # An exact-bucket capture (e.g. bs=1) may arrive dense while padded buckets on
        # the same runner arrive vocab-sharded into this pool.
        sharded_spec = (
            self._resolve_sharded_logits_spec(runner, model_runner, backing)
            if runner is not None and backing is not None
            else None
        )
        slot_is_sharded = (
            slot.logits_layout is not None and slot.logits_layout.kind == "vocab"
        )
        is_sharded = slot_is_sharded or sharded_spec is not None
        retains_gathered_logits = is_sharded and (
            "sim_accept_len" in getattr(slot, "staged", ())
            or spec_utils.SIMULATE_ACC_LEN > 0
            or (slot_is_sharded and bool(getattr(slot, "return_logprob", False)))
        )
        num_buffers = 2 if retains_gathered_logits else 1
        renorm_bytes = min(max_rows, _VERIFY_RENORM_CHUNK_ROWS) * vocab * 4
        gather_extra_bytes = 0
        if is_sharded and not retains_gathered_logits:
            if slot_is_sharded:
                logits = getattr(slot, "logits", None)
                shard_width = (
                    logits.shape[-1] if logits is not None and logits.ndim >= 1 else 0
                )
                dtype_bytes = logits.element_size() if logits is not None else 2
            else:
                shard_width, out_dtype, _ = sharded_spec
                dtype_bytes = out_dtype.itemsize
            gathered_cols = (
                math.ceil(vocab / shard_width) * shard_width
                if shard_width > 0
                else vocab
            )
            # gather_full_logits holds the all-gather buffer alongside fp32 dst before freeing it
            gather_extra_bytes = max_rows * gathered_cols * dtype_bytes
        free_bytes = int(torch.cuda.mem_get_info()[0])
        try:
            tp_group = runtime_context.get_parallel().tp_group
        except (RuntimeError, ValueError):
            tp_group = None
        cpu_group = getattr(tp_group, "cpu_group", None)
        if (
            tp_group is not None
            and tp_group.world_size > 1
            and cpu_group is not None
            and torch.distributed.is_initialized()
        ):
            # Rank 0 carries extra scheduler/comm allocations; take the TP-wide min so every
            # rank presizes identically instead of leaving rank 0 to fragment per bucket.
            min_free = torch.tensor(free_bytes, dtype=torch.int64)
            torch.distributed.all_reduce(
                min_free,
                op=torch.distributed.ReduceOp.MIN,
                group=cpu_group,
            )
            free_bytes = int(min_free.item())
        return pool_presize_bytes(
            max_requests=max_requests,
            tokens_per_request=slot.tokens_per_request,
            vocab=vocab,
            num_buffers=num_buffers,
            extra_bytes=max(renorm_bytes, gather_extra_bytes),
            free_bytes=free_bytes,
        )

    def _key(
        self,
        batch: ScheduleBatch,
        verify_input: Any,
        logits_output: Any,
        can_run_cuda_graph: bool,
        max_top_k: Optional[int] = None,
        *,
        padded_bs: Optional[int] = None,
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
        all_greedy = bool(info.facts.all_greedy)
        return (
            len(batch.seq_lens) if padded_bs is None else padded_bs,
            all_greedy,
            False if all_greedy else bool(info.facts.need_top_k),
            False if all_greedy else bool(info.facts.need_top_p),
            None if all_greedy else max_top_k,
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
        *,
        padded_bs: Optional[int] = None,
        padded_logits: Optional[torch.Tensor] = None,
    ) -> SimpleNamespace:
        from sglang.srt.runtime_context import mamba_track_grid

        info = batch.sampling_info
        all_greedy = bool(info.facts.all_greedy)
        return SimpleNamespace(
            num_requests=len(batch.seq_lens) if padded_bs is None else padded_bs,
            tokens_per_request=verify_input.draft_token_num,
            max_tree_depth=verify_input.max_tree_depth,
            # Only the facts the key holds: a replay never reads the capture
            # round's any_greedy, npu eligibility, or max_top_k (the slot's own
            # max_top_k below is the compact target support's bound).
            facts=SamplingFacts(
                all_greedy=all_greedy,
                need_top_k=False if all_greedy else info.facts.need_top_k,
                need_top_p=False if all_greedy else info.facts.need_top_p,
            ),
            max_top_k=None if all_greedy else max_top_k,
            unused_sampling_tensor=torch.empty(0, device=batch.device),
            return_logprob=bool(batch.return_logprob),
            logits=(
                logits_output.next_token_logits
                if padded_logits is None
                else padded_logits
            ),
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
    # a sharded body gathers the full vocabulary unless it sampled on the shards (0);
    # eagle_sample may release gathered logits when logprobs are not needed, so fall
    # back to the original shard metadata or slot width.
    layout = logits_output.next_token_logits_layout
    if layout is not None and layout.kind == "vocab":
        sampled_vocab = 0
    elif logits_output.next_token_logits is not None:
        sampled_vocab = logits_output.next_token_logits.shape[-1]
    elif slot.logits_layout is not None and slot.logits_layout.kind == "vocab":
        sampled_vocab = slot.logits_layout.vocab.vocab_size
    else:
        sampled_vocab = slot.logits.shape[-1]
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
        self._pool = None
        self._commit_pool = None
        self._uses_global_pool = False
        # slot -> bytes the first sampled key's capture takes and frees
        self.presize: Optional[Callable] = None
        self._side_stream = self._main_done = self._commit_done = None
        self._commit_pending = False
        # The host runs up to ~2 rounds ahead; a pinned slot is rewritten only after
        # the event behind its last copy has completed.
        self._sim_host: list[torch.Tensor] = []
        self._sim_done: list[Optional[torch.cuda.Event]] = []
        self._sim_turn = 0

    def run(
        self,
        *,
        key: tuple,
        inputs: dict,
        make_slot: Callable,
        sim_max_len: int,
        padded_bs: Optional[int] = None,
        tokens_per_request: Optional[int] = None,
    ) -> Optional[tuple]:
        state = self._states.get(key)
        if state is None:
            if len(self._states) >= _MAX_POST_VERIFY_STATES:
                return None
            state = self._states[key] = SimpleNamespace(
                warmups=0, turn=0, slots=[None, None]
            )
        turn, state.turn = state.turn, state.turn ^ 1
        sim_len, sim_turn = self._draw_sim_len(sim_max_len)
        slot = state.slots[turn]
        if slot is None:
            staged = _alloc_staged_inputs(
                inputs,
                padded_bs=padded_bs,
                tokens_per_request=tokens_per_request,
            )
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
            slot.load_plans = {} if _ONE_LAUNCH_LOAD else None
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
        if self._uses_global_pool:
            from sglang.srt.model_executor.runner_utils.pool import (
                graph_pool_replay_scope,
            )

            with graph_pool_replay_scope():
                slot.graph.replay()
        else:
            slot.graph.replay()
        self._main_done.record()
        self._side_stream.wait_event(self._main_done)
        with torch.cuda.stream(self._side_stream):
            slot.commit_graph.replay()
        self._commit_done.record(self._side_stream)
        self._commit_pending = True
        return slot.outputs[:6]

    def warmup_outputs(self, *, inputs: dict, make_slot: Callable) -> tuple:
        staged = {name: src.clone() for name, src in inputs.items()}
        slot = make_slot(staged)
        outputs = None
        for _ in range(_NUM_WARMUP):
            outputs = self._body(slot)
            self._commit(slot, outputs)
        dst = _alloc_scaled_outputs(outputs, 1, 1)
        _copy_outputs(dst, outputs)
        return dst

    def pre_capture_key(
        self,
        *,
        key: tuple,
        inputs: dict,
        make_slot: Callable,
        warmups: int = 0,
        template: Optional[tuple[int, tuple]] = None,
    ) -> None:
        state = SimpleNamespace(warmups=_NUM_WARMUP * 2, turn=0, slots=[None, None])
        self._states[key] = state
        for turn in range(2):
            staged = {name: src.clone() for name, src in inputs.items()}
            slot = state.slots[turn] = make_slot(staged)
            slot.staged, slot.graph, slot.commit_graph = staged, None, None
            slot.outputs = None
            slot.load_plan = (
                SmallFieldCopyPlan(allow_pinned_src=True) if _ONE_LAUNCH_LOAD else None
            )
            slot.load_plans = {} if _ONE_LAUNCH_LOAD else None
            if template is not None:
                ref_bs, ref_outputs = template
                slot.outputs = _alloc_scaled_outputs(
                    ref_outputs, ref_bs, slot.num_requests
                )
            else:
                runs = max(1, warmups) if turn == 0 else 1
                outputs = None
                for _ in range(runs):
                    outputs = self._body(slot)
                    self._commit(slot, outputs)
                slot.outputs = tree_map_only(
                    torch.Tensor,
                    lambda t: torch.empty_like(
                        t, memory_format=torch.contiguous_format
                    ),
                    outputs,
                )
                _copy_outputs(slot.outputs, outputs)
            self._capture(slot)

    def join(self) -> None:
        if self._commit_pending:
            torch.cuda.current_stream().wait_event(self._commit_done)
            self._commit_pending = False

    @staticmethod
    def _load(slot: SimpleNamespace, inputs: dict, sim_len) -> None:
        staged = slot.staged
        raw_bs = inputs["seq_lens"].shape[0]
        load_plans = getattr(slot, "load_plans", None)
        plan = None
        if load_plans is not None:
            plan = load_plans.get(raw_bs)
            if plan is None:
                plan = load_plans[raw_bs] = SmallFieldCopyPlan(allow_pinned_src=True)
        else:
            plan = getattr(slot, "load_plan", None)
        if plan is not None:
            dsts = [
                staged[name]
                if staged[name].shape[0] == src.shape[0]
                else staged[name][: src.shape[0]]
                for name, src in inputs.items()
            ]
            srcs = list(inputs.values())
            if sim_len is not None:
                dsts.append(staged["sim_accept_len"])
                srcs.append(sim_len)
            # one launch for the round's inputs and the pinned host draw
            if plan(dsts, srcs):
                return
        # One multi-tensor copy per dtype; one copy per input costs ~4 us of GPU time.
        groups: dict = {}
        for name, src in inputs.items():
            dst = staged[name]
            if dst.shape[0] != src.shape[0]:
                dst = dst[: src.shape[0]]
            if dst.dtype != src.dtype:
                dst.copy_(src, non_blocking=True)
            else:
                dsts, srcs = groups.setdefault(src.dtype, ([], []))
                dsts.append(dst)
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
        from sglang.srt.model_executor.runner_utils.pool import (
            get_global_graph_memory_pool,
            graph_pool_capture_scope,
        )

        if self._pool is None:
            global_pool = get_global_graph_memory_pool()
            if global_pool is not None:
                self._pool = global_pool
                self._uses_global_pool = True
            else:
                self._pool = torch.cuda.graph_pool_handle()
                self._uses_global_pool = False
            self._commit_pool = torch.cuda.graph_pool_handle()
            self._side_stream = torch.cuda.Stream()
            self._main_done, self._commit_done = torch.cuda.Event(), torch.cuda.Event()
        # the eager warm-ups allocated the slot's static outputs
        assert slot.outputs is not None, "post-verify capture before a warm-up"
        presize = 0
        if (
            self.presize is not None
            and not slot.facts.all_greedy
            and slot.max_top_k is None
            and slot.sampled_vocab > 0
        ):
            # once, at the first dense sampled key: greedy, compact top-k and
            # shard-local bodies need no vocab-wide sampling scratch
            presize, self.presize = self.presize(slot), None
        graph = torch.cuda.CUDAGraph()
        capture_scope = (
            graph_pool_capture_scope()
            if self._uses_global_pool
            else contextlib.nullcontext()
        )
        with capture_scope, graph_capture(stream=torch.cuda.current_stream()) as ctx:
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
                _copy_outputs(slot.outputs, self._body(slot))
        # Captured after the main graph in a dedicated pool so concurrent side-stream
        # commit replay never shares memory with main-stream graphs.
        commit_graph = torch.cuda.CUDAGraph()
        self._side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(
            commit_graph,
            pool=self._commit_pool,
            stream=self._side_stream,
            capture_error_mode="thread_local",
        ):
            self._commit(slot, slot.outputs)
        torch.cuda.current_stream().wait_stream(self._side_stream)
        slot.graph, slot.commit_graph = graph, commit_graph
        logger.info(
            "Captured the EAGLE post-verify graphs for batch size %d",
            slot.num_requests,
        )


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


def _default_staged_inputs(
    *,
    padded_bs: int,
    tokens_per_request: int,
    device: torch.device,
    all_greedy: bool,
) -> dict[str, torch.Tensor]:
    next_tok = torch.arange(1, tokens_per_request + 1, dtype=torch.long, device=device)
    next_tok[-1] = -1
    staged = {
        "draft_tokens": torch.zeros(
            (padded_bs * tokens_per_request,), dtype=torch.long, device=device
        ),
        "retrieve_index": torch.arange(
            padded_bs * tokens_per_request, dtype=torch.long, device=device
        ).view(padded_bs, tokens_per_request),
        "retrieve_next_token": next_tok.expand(
            padded_bs, tokens_per_request
        ).contiguous(),
        "retrieve_next_sibling": torch.full(
            (padded_bs, tokens_per_request), -1, dtype=torch.long, device=device
        ),
        "seq_lens": torch.ones((padded_bs,), dtype=torch.long, device=device),
        "req_pool_indices": torch.zeros((padded_bs,), dtype=torch.long, device=device),
    }
    if not all_greedy:
        staged.update(
            temperatures=torch.ones((padded_bs, 1), dtype=torch.float32, device=device),
            top_ks=torch.ones((padded_bs,), dtype=torch.int32, device=device),
            top_ps=torch.ones((padded_bs,), dtype=torch.float32, device=device),
        )
    return staged


def _alloc_staged_inputs(
    inputs: dict[str, torch.Tensor],
    *,
    padded_bs: Optional[int],
    tokens_per_request: Optional[int],
) -> dict[str, torch.Tensor]:
    raw_bs = inputs["seq_lens"].shape[0]
    if padded_bs is None or padded_bs == raw_bs:
        return {name: src.clone() for name, src in inputs.items()}
    assert tokens_per_request is not None
    device = inputs["seq_lens"].device
    next_tok = torch.arange(
        1,
        tokens_per_request + 1,
        dtype=inputs["retrieve_next_token"].dtype,
        device=device,
    )
    next_tok[-1] = -1
    staged: dict[str, torch.Tensor] = {}
    for name, src in inputs.items():
        if name == "draft_tokens":
            buf = torch.zeros(
                (padded_bs * tokens_per_request,), dtype=src.dtype, device=device
            )
        elif name == "retrieve_index":
            buf = torch.arange(
                padded_bs * tokens_per_request, dtype=src.dtype, device=device
            ).view(padded_bs, tokens_per_request)
        elif name == "retrieve_next_token":
            buf = next_tok.expand(padded_bs, tokens_per_request).contiguous()
        elif name == "retrieve_next_sibling":
            buf = torch.full(
                (padded_bs, tokens_per_request), -1, dtype=src.dtype, device=device
            )
        elif name in ("seq_lens", "temperatures", "top_ks", "top_ps"):
            buf = torch.ones(
                (padded_bs, *src.shape[1:]), dtype=src.dtype, device=device
            )
        else:
            buf = torch.zeros(
                (padded_bs, *src.shape[1:]), dtype=src.dtype, device=device
            )
        buf[: src.shape[0]].copy_(src)
        staged[name] = buf
    return staged


def _min_free_cuda_bytes(device: torch.device, tp_group: Any) -> int:
    free_bytes = int(torch.cuda.mem_get_info(device)[0])
    if tp_group is not None and getattr(tp_group, "world_size", 1) > 1:
        buf = torch.tensor(free_bytes, dtype=torch.int64)
        torch.distributed.all_reduce(
            buf,
            op=torch.distributed.ReduceOp.MIN,
            group=tp_group.cpu_group,
        )
        free_bytes = int(buf.item())
    return free_bytes


def _alloc_scaled_outputs(ref_outputs: tuple, ref_bs: int, bs: int) -> tuple:
    def _alloc(t: torch.Tensor) -> torch.Tensor:
        assert t.ndim >= 1 and t.shape[0] % ref_bs == 0
        rows = (t.shape[0] // ref_bs) * bs
        return torch.empty(
            (rows, *t.shape[1:]),
            dtype=t.dtype,
            device=t.device,
            memory_format=torch.contiguous_format,
        )

    return tree_map_only(torch.Tensor, _alloc, ref_outputs)


def _slice_post_verify_outputs(
    out: tuple, raw_bs: int, tokens_per_request: int
) -> tuple:
    predict, accept_lens, accept_index, new_seq_lens, bonus_tokens, extend = out
    raw_tokens = raw_bs * tokens_per_request
    if extend is not None:
        correct, select, ids = extend
        extend = (correct[:raw_bs], select[:raw_bs], ids[:raw_tokens])
    return (
        predict[:raw_tokens],
        accept_lens[:raw_bs],
        accept_index[:raw_bs],
        new_seq_lens[:raw_bs],
        bonus_tokens[:raw_bs],
        extend,
    )
