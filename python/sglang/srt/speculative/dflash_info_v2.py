"""DFLASH spec-v2 overlap scheduling data structures."""

import contextlib
import functools
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

import torch

from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocation import alloc_for_spec_decode
from sglang.srt.mem_cache.allocation_sizing import (
    decode_alloc_targets,
    get_decode_ahead,
    spec_decode_headroom_pages,
)
from sglang.srt.mem_cache.capacity import tokens_fit
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.srt.utils import is_npu
from sglang.srt.utils.device import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

_is_npu = is_npu()

logger = logging.getLogger(__name__)

_OVERLAP_PLAN_STREAMS: dict[str, torch.cuda.Stream] = {}


def _get_overlap_plan_stream(
    device: torch.device | str,
) -> tuple[Optional[torch.cuda.Stream], contextlib.AbstractContextManager]:
    """Return an optional plan stream/context for overlap scheduling prep kernels."""
    if not envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get():
        return None, contextlib.nullcontext()

    device_str = str(device)
    stream = _OVERLAP_PLAN_STREAMS.get(device_str)
    if stream is None:
        stream = torch.get_device_module(device_str).Stream()
        _OVERLAP_PLAN_STREAMS[device_str] = stream
    return stream, torch.get_device_module(device_str).stream(stream)


@functools.cache
def _prealloc_pages(hisparse: bool) -> int:
    pages = spec_decode_headroom_pages()
    if pages == 0:
        return 0
    if hisparse:
        if envs.SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES.is_set():
            logger.warning(
                "SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES is ignored under HiSparse."
            )
        return 0
    return pages


def _add_prealloc_pages(
    batch: ScheduleBatch,
    nxt_kv_lens: List[int],
    num_needed_tokens: int,
) -> tuple[List[int], int]:
    """On a step that allocates anyway, extend every request to the configured
    pages beyond its page-aligned need in the same allocation."""
    page_size = batch.token_to_kv_pool_allocator.page_size
    if num_needed_tokens == 0 or page_size == 1:
        return nxt_kv_lens, num_needed_tokens
    pages = _prealloc_pages(batch.hisparse_coordinator is not None)
    if pages == 0:
        return nxt_kv_lens, num_needed_tokens
    row_cap = batch.req_to_token_pool.row_width // page_size * page_size
    ahead = get_decode_ahead()
    lens = list(nxt_kv_lens)
    extra = 0
    for i, req in enumerate(batch.reqs):
        need = req.kv.kv_committed_len + ahead
        target = min(
            row_cap,
            (need + page_size - 1) // page_size * page_size + pages * page_size,
        )
        if target > lens[i]:
            extra += target - lens[i]
            lens[i] = target
    if extra == 0:
        return nxt_kv_lens, num_needed_tokens
    # Paged extend evicts up to needed + bs pages; stay clear of that demand.
    if not tokens_fit(
        batch.token_to_kv_pool_allocator,
        num_needed_tokens + len(lens) * page_size + 4 * extra,
    ):
        return nxt_kv_lens, num_needed_tokens
    return lens, num_needed_tokens + extra


@dataclass
class DFlashDraftInputV2(SpecInput):
    """Draft-side state carried across overlap iterations (spec-v2)."""

    # Legacy Eagle-shaped fields; DFLASH relays via FutureMap so these are unused.
    topk_p: torch.Tensor
    topk_index: torch.Tensor
    bonus_tokens: torch.Tensor
    new_seq_lens: torch.Tensor
    hidden_states: torch.Tensor
    max_top_k: int = 1
    uniform_top_k_value: Optional[int] = None
    nxt_kv_lens_cpu: Optional[torch.Tensor] = None
    nxt_kv_lens_sum: Optional[int] = None
    _prepare_batch_seq_lens_cpu_buf: Optional[torch.Tensor] = None
    _prepare_cur_kv_lens_cpu_buf: Optional[torch.Tensor] = None
    _prepare_nxt_kv_lens_cpu_buf: Optional[torch.Tensor] = None
    _prepare_cur_kv_lens_gpu_buf: Optional[torch.Tensor] = None
    _prepare_nxt_kv_lens_gpu_buf: Optional[torch.Tensor] = None

    # Filled by scheduler after dispatch.
    future_indices: Optional[torch.Tensor] = None

    verify_token_budget: Optional[int] = None

    def __post_init__(self):
        super().__init__(spec_input_type=SpecInputType.DFLASH_DRAFT)
        # Spec v2 draft state itself does not change token accounting.
        self.num_tokens_per_req = 1
        self.num_tokens_for_logprob_per_req = 1

    def _ensure_prepare_length_buffers(
        self, bs: int, device: torch.device | str
    ) -> None:
        pin_memory = is_pin_memory_available(device)

        def needs_cpu_alloc(buf: Optional[torch.Tensor]) -> bool:
            return buf is None or buf.numel() < bs

        def needs_gpu_alloc(buf: Optional[torch.Tensor]) -> bool:
            if buf is None or buf.numel() < bs:
                return True
            # "cuda" names the current device, which a buffer reports by index.
            target = torch.device(device)
            return buf.device.type != target.type or (
                target.index is not None and buf.device.index != target.index
            )

        def grown_capacity(buf: Optional[torch.Tensor]) -> int:
            current = 0 if buf is None else int(buf.numel())
            return max(bs, 32, current * 2 if current > 0 else 0)

        # The three CPU scratch buffers grow together; capacity is the only
        # invariant (batch is int64 non-pinned, cur/nxt are int32 pinned).
        if needs_cpu_alloc(self._prepare_batch_seq_lens_cpu_buf):
            capacity = grown_capacity(self._prepare_batch_seq_lens_cpu_buf)
            self._prepare_batch_seq_lens_cpu_buf = torch.empty(
                (capacity,), dtype=torch.int64, device="cpu"
            )
            self._prepare_cur_kv_lens_cpu_buf = torch.empty(
                (capacity,), dtype=torch.int32, device="cpu", pin_memory=pin_memory
            )
            self._prepare_nxt_kv_lens_cpu_buf = torch.empty(
                (capacity,), dtype=torch.int32, device="cpu", pin_memory=pin_memory
            )

        if needs_gpu_alloc(self._prepare_cur_kv_lens_gpu_buf):
            capacity = grown_capacity(self._prepare_cur_kv_lens_gpu_buf)
            self._prepare_cur_kv_lens_gpu_buf = torch.empty(
                (capacity,), dtype=torch.int32, device=device
            )
            self._prepare_nxt_kv_lens_gpu_buf = torch.empty(
                (capacity,), dtype=torch.int32, device=device
            )

    @classmethod
    def create_idle_input(cls, device: torch.device) -> "DFlashDraftInputV2":
        return cls(
            topk_p=torch.empty((0, 0), device=device, dtype=torch.float32),
            topk_index=torch.empty((0, 0), device=device, dtype=torch.int64),
            bonus_tokens=torch.empty((0,), device=device, dtype=torch.int64),
            new_seq_lens=torch.empty((0,), device=device, dtype=torch.int64),
            hidden_states=torch.empty((0, 0), device=device, dtype=torch.float16),
        )

    def prepare_for_decode(self, batch: ScheduleBatch):
        """Allocate headroom in the shared req_to_token pool for the next DFLASH step.

        DFLASH spec-v2 uses overlap scheduling's "over-allocation" approach: we reserve
        future KV slots ahead of time so the worker can gather `out_cache_loc` directly
        from `req_to_token` without allocator backup/restore. CPU metadata intentionally
        lags by one iteration; keep it separate from the reserved upper bound that backs
        the overallocated mapping.
        """
        plan_stream, plan_stream_ctx = _get_overlap_plan_stream(batch.device)

        bs = batch.batch_size()
        if bs == 0:
            return

        batch.maybe_evict_swa()

        self._ensure_prepare_length_buffers(bs, batch.device)
        assert self._prepare_batch_seq_lens_cpu_buf is not None
        assert self._prepare_cur_kv_lens_cpu_buf is not None
        assert self._prepare_nxt_kv_lens_cpu_buf is not None
        assert self._prepare_cur_kv_lens_gpu_buf is not None
        assert self._prepare_nxt_kv_lens_gpu_buf is not None
        batch_seq_lens_cpu_t = self._prepare_batch_seq_lens_cpu_buf[:bs]
        cur_kv_lens_cpu_t = self._prepare_cur_kv_lens_cpu_buf[:bs]
        nxt_kv_lens_cpu_t = self._prepare_nxt_kv_lens_cpu_buf[:bs]

        allocated_lens, target_lens, num_new_tokens = decode_alloc_targets(
            batch.reqs, page_size=batch.token_to_kv_pool_allocator.page_size
        )
        target_lens, num_new_tokens = _add_prealloc_pages(
            batch, target_lens, num_new_tokens
        )

        committed_lens = [int(req.kv.kv_committed_len) for req in batch.reqs]
        top_ks = [int(req.sampling_params.top_k) for req in batch.reqs]
        batch_seq_lens_cpu_t.numpy()[:] = committed_lens
        cur_kv_lens_cpu_t.numpy()[:] = allocated_lens
        nxt_kv_lens_cpu_t.numpy()[:] = target_lens
        # Host upper bound of the over-allocated KV lengths (>= committed +
        # decode-ahead): bounds the NPU backend's mirrorless replay
        # page-table copies without a D2H sync, mirroring
        # eagle_utils.eagle_prepare_for_decode. Backend consumers gate on
        # seq_lens_cpu, so leaving this set in mirror mode is a no-op.
        batch.max_seq_len_host = max(allocated_lens)
        committed_seq_lens_sum = sum(committed_lens)
        nxt_kv_lens_sum = sum(target_lens)
        max_top_k = max(top_ks)
        uniform_top_k = top_ks.count(top_ks[0]) == bs
        uniform_top_k_value = top_ks[0]

        self.max_top_k = max(max_top_k, 1)
        self.uniform_top_k_value = uniform_top_k_value if uniform_top_k else None

        caller_stream = None
        if plan_stream is not None:
            caller_stream = torch.get_device_module(batch.device).current_stream()

        with plan_stream_ctx:
            if plan_stream is not None and caller_stream is not None:
                # `batch.seq_lens`, `batch.req_pool_indices`, and related tensors may
                # have just been rebuilt on the scheduler stream by filter/merge ops.
                # The plan stream must wait for those writes before reading them.
                plan_stream.wait_stream(caller_stream)

            cur_kv_lens = self._prepare_cur_kv_lens_gpu_buf[:bs]
            nxt_kv_lens = self._prepare_nxt_kv_lens_gpu_buf[:bs]
            # Only the allocation below reads the device copies, and only when
            # it allocates (most steps stay inside the reserved pages).
            if num_new_tokens > 0:
                cur_kv_lens.copy_(cur_kv_lens_cpu_t, non_blocking=True)
                nxt_kv_lens.copy_(nxt_kv_lens_cpu_t, non_blocking=True)

            alloc_for_spec_decode(
                batch.tree_cache,
                batch.req_to_token_pool,
                reqs=batch.reqs,
                req_pool_indices=batch.req_pool_indices,
                cur_kv_lens=cur_kv_lens,
                cur_kv_lens_cpu=cur_kv_lens_cpu_t,
                nxt_kv_lens=nxt_kv_lens,
                nxt_kv_lens_cpu=nxt_kv_lens_cpu_t,
                num_needed_tokens=num_new_tokens,
                batch=batch,
            )
        if caller_stream is not None:
            # Enqueue the dependency on the caller's stream, not inside the
            # plan-stream context, so forward work cannot observe partially
            # prepared req_to_token / KV allocation state.
            caller_stream.wait_stream(plan_stream)
        for req in batch.reqs:
            req.decode_batch_idx += 1
        # Seed committed; overlap's resolve overwrites it with the published value.
        batch.seq_lens_cpu = batch_seq_lens_cpu_t
        batch.seq_lens_sum = committed_seq_lens_sum
        self.nxt_kv_lens_cpu = nxt_kv_lens_cpu_t
        self.nxt_kv_lens_sum = nxt_kv_lens_sum

    def filter_batch(
        self,
        new_indices: torch.Tensor,
        new_indices_cpu: Optional[List[int]] = None,
    ):
        if self.nxt_kv_lens_cpu is not None:
            if new_indices_cpu is not None:
                self.nxt_kv_lens_cpu = self.nxt_kv_lens_cpu[new_indices_cpu]
            else:
                self.nxt_kv_lens_cpu = self.nxt_kv_lens_cpu[new_indices.cpu()]
            self.nxt_kv_lens_sum = int(self.nxt_kv_lens_cpu.sum().item())

        if self.future_indices is not None:
            self.future_indices = self.future_indices[new_indices]
            return

        self.topk_p = self.topk_p[new_indices]
        self.topk_index = self.topk_index[new_indices]
        self.bonus_tokens = self.bonus_tokens[new_indices]
        self.new_seq_lens = self.new_seq_lens[new_indices]
        self.hidden_states = self.hidden_states[new_indices]

    def merge_batch(self, spec_info: "DFlashDraftInputV2"):
        if self.nxt_kv_lens_cpu is not None:
            assert spec_info.nxt_kv_lens_cpu is not None
            self.nxt_kv_lens_cpu = torch.cat(
                [self.nxt_kv_lens_cpu, spec_info.nxt_kv_lens_cpu]
            )
            self.nxt_kv_lens_sum = int(self.nxt_kv_lens_cpu.sum().item())
        elif spec_info.nxt_kv_lens_cpu is not None:
            self.nxt_kv_lens_cpu = spec_info.nxt_kv_lens_cpu
            self.nxt_kv_lens_sum = spec_info.nxt_kv_lens_sum

        if self.future_indices is not None:
            assert spec_info.future_indices is not None
            self.future_indices = torch.cat(
                [self.future_indices, spec_info.future_indices]
            )
            return

        self.topk_p = torch.cat([self.topk_p, spec_info.topk_p], dim=0)
        self.topk_index = torch.cat([self.topk_index, spec_info.topk_index], dim=0)
        self.bonus_tokens = torch.cat(
            [self.bonus_tokens, spec_info.bonus_tokens], dim=0
        )
        self.new_seq_lens = torch.cat(
            [self.new_seq_lens, spec_info.new_seq_lens], dim=0
        )
        self.hidden_states = torch.cat(
            [self.hidden_states, spec_info.hidden_states], dim=0
        )


def prepare_block_verify_forward(
    batch: ScheduleBatch,
    target_worker: "TpModelWorker",
    verify_input: DFlashVerifyInput,
    draft_input: DFlashDraftInputV2,
    *,
    defer_metadata_init: bool = False,
) -> tuple["ForwardBatch", bool]:
    """The target forward that verifies one block, over ``batch.out_cache_loc``.
    Returns the forward batch and whether it can run a CUDA graph."""
    seq_lens_cpu, seq_lens_sum = batch.seq_lens_cpu, batch.seq_lens_sum
    if seq_lens_cpu is not None:
        # Verify host bound = committed prefix + one verify block (matches draft).
        batch.seq_lens_cpu = seq_lens_cpu + verify_input.draft_token_num
        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
    elif draft_input.nxt_kv_lens_cpu is not None:
        batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
        batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
    verify_forward_batch, can_run_cuda_graph = verify_input.prepare_for_verify(
        batch, target_worker, defer_metadata_init=defer_metadata_init
    )
    batch.seq_lens_cpu, batch.seq_lens_sum = seq_lens_cpu, seq_lens_sum
    if not (_is_npu or defer_metadata_init):
        verify_forward_batch.mark_forward_metadata_ready()
    return verify_forward_batch, can_run_cuda_graph


def block_accept_index(accept_lens: torch.Tensor, block_size: int) -> torch.Tensor:
    """The verify steps each row accepts, [bs, block_size] padded with -1:
    row i's block is steps ``i * block_size`` onwards of the verify forward."""
    device = accept_lens.device
    steps = _block_steps(block_size, device, torch.int32)
    row_starts = torch.arange(
        0, len(accept_lens) * block_size, block_size, dtype=torch.int32, device=device
    )
    return torch.where(
        steps < accept_lens.unsqueeze(1), row_starts.unsqueeze(1) + steps, -1
    )


@functools.lru_cache(maxsize=None)
def _block_steps(
    block_size: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """The offsets of a block's steps, built once: every round reads them."""
    return torch.arange(block_size, dtype=dtype, device=device)


_PREPARE_BUFFERS = (
    "_prepare_batch_seq_lens_cpu_buf",
    "_prepare_cur_kv_lens_cpu_buf",
    "_prepare_nxt_kv_lens_cpu_buf",
    "_prepare_cur_kv_lens_gpu_buf",
    "_prepare_nxt_kv_lens_gpu_buf",
)


class DFlashPPRelayInput(PPSpecRelayInput):
    """DFLASH's rows between pipeline-parallel rounds: ``tokens`` is the block
    the last stage drafted, [bs, block_size] with the bonus token in column 0.

    Only the last stage holds the draft, and the earlier stages need a round's
    block before they run their layers over it. So the last stage drafts the
    next round's block right after it accepts the current one, and every stage
    verifies the relayed block. A request fresh out of prefill carries the
    degenerate row, whose drafts are rejected.
    """

    # The round's ordinary DFLASH draft input. Preparing the decode builds it,
    # so every stage reserves the same KV slots for the block.
    draft_input: Optional[DFlashDraftInputV2] = None
    # The last draft input this relay prepared. The next round reuses its scratch
    # buffers: they only grow, and a round reads only what it wrote itself.
    _buffer_donor: Optional[DFlashDraftInputV2] = None

    def prepare_for_decode(self, batch: ScheduleBatch) -> None:
        # draft_worker_common imports this module.
        from sglang.srt.speculative.draft_worker_common import make_draft_input_v2

        draft_input = make_draft_input_v2(
            bonus_tokens=self.tokens[:, 0].contiguous(), new_seq_lens=batch.seq_lens
        )
        donor = self._buffer_donor
        if donor is not None:
            # The donor's round has been verified before this one is prepared,
            # so its copies out of these buffers are done.
            for name in _PREPARE_BUFFERS:
                setattr(draft_input, name, getattr(donor, name))
        draft_input.prepare_for_decode(batch)
        self.draft_input = self._buffer_donor = draft_input

    def filter_batch(
        self, new_indices: torch.Tensor, new_indices_cpu: Optional[List[int]] = None
    ) -> None:
        super().filter_batch(new_indices, new_indices_cpu)
        # Sized for the rows before the change; the next prepare rebuilds it.
        self.draft_input = None

    def merge_batch(self, other: PPSpecRelayInput) -> None:
        super().merge_batch(other)
        self.draft_input = None

    def block_layout(
        self, batch: ScheduleBatch, req_to_token: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Where the block verifies, [bs, block_size] each: its positions, from
        the committed lengths onwards, and the KV slots reserved for them."""
        bs, block_size = self.tokens.shape
        prefix_lens = batch.seq_lens
        positions = prefix_lens.unsqueeze(1) + _block_steps(
            block_size, prefix_lens.device, torch.int64
        )
        cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=req_to_token,
            start_offset=prefix_lens,
            end_offset=prefix_lens + block_size,
            batch_size=bs,
            draft_token_num=block_size,
            device=prefix_lens.device,
        )
        return positions, cache_loc.view(bs, block_size)

    def prepare_for_verify(
        self, batch: ScheduleBatch, target_worker: "TpModelWorker"
    ) -> tuple["ForwardBatch", bool]:
        """The verify forward of a stage that holds no draft."""
        positions, cache_loc = self.block_layout(
            batch, target_worker.model_runner.req_to_token_pool.req_to_token
        )
        batch.out_cache_loc = cache_loc.reshape(-1)
        verify_input = DFlashVerifyInput(
            draft_token=self.tokens.to(positions.device).reshape(-1),
            positions=positions.reshape(-1),
            draft_token_num=self.tokens.shape[1],
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        return prepare_block_verify_forward(
            batch, target_worker, verify_input, self.draft_input
        )
