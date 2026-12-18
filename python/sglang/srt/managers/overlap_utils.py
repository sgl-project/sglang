from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Sequence

import msgspec
import torch

from sglang.kernels.ops.speculative.gather_spec_extras import (
    gather_seq_lens_and_bonus,
    gather_spec_extras,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_exec,
    get_schedule,
    get_spec,
)
from sglang.srt.utils import is_cuda, is_hip, is_npu

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.speculative.eagle_info import EagleDraftInput
    from sglang.srt.speculative.ngram_info import NgramVerifyInput
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)


def decide_needs_cpu_seq_lens(
    attn_backends: Sequence[AttentionBackend],
) -> bool:
    """Whether FutureMap must publish seq_lens_cpu / sum.

    OR over per-backend needs_cpu_seq_lens; force True under TBO (it reads the
    CPU mirror outside the backend layer to split the batch) or NGRAM (it
    needs host lengths even when the attention backend opts out).
    """
    # Local import: keep overlap_utils' module-level deps leaf-only so it stays
    # importable everywhere; spec_info pulls in the spec/schedule_batch graph.
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    if get_exec().overlap.enable_two_batch_overlap:
        # FIXME: support TBO without seq lens cpu value
        return True
    algo = SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm)
    if algo.is_ngram():
        # Full-mask backends use host lengths to size masks. Ascend uses them
        # to compute the KV lengths for FIA verification.
        return True
    # Skip unset slots (e.g. draft_extend_attn_backend on some spec configs);
    # missing flag -> True so undeclared backends stay on the legacy path.
    return any(
        getattr(b, "needs_cpu_seq_lens", True) for b in attn_backends if b is not None
    )


def decide_needs_confidence_relay() -> bool:
    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    algo = SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm)
    if not algo.is_dflash_family():
        return False
    return read_ragged_verify_mode() is not RaggedVerifyMode.STATIC


_is_cuda = is_cuda()
_is_hip = is_hip()
_is_npu = is_npu()

# Token-buf consume tracking: init to -1, assert non-negative on gather,
# write -1 back. Catches "gather without intermediate stash" bugs. CI enables
# via the existing SGLANG_IS_IN_CI; off in production.
_DEBUG_ASSERT = envs.SGLANG_IS_IN_CI.get()


def spec_relay_bypass_enabled(
    spec_algo: SpeculativeAlgorithm | None = None,
) -> bool:
    """Whether an unchanged top-k-1 EAGLE batch may keep its relay in place.

    ``spec_algo`` is omitted by the EAGLE-only draft-extend runner.
    """
    return (
        envs.SGLANG_OPT_SPEC_RELAY_IN_PLACE.get()
        and (get_spec().speculative_eagle_topk or 1) == 1
        and (spec_algo is None or spec_algo.is_eagle() or spec_algo.is_standalone())
    )


@torch.compile(dynamic=True, disable=_is_npu)
def _assert_nonneg_and_invalidate(
    values: torch.Tensor, buf: torch.Tensor, indices: torch.Tensor
) -> None:
    """Fused: assert all `values >= 0` and scatter -1 into `buf[indices]`.
    Compiled so the reduction + assert + scatter run as one kernel launch."""
    torch._assert_async((values >= 0).all())
    buf[indices] = -1


class FutureRelayBuffers:
    """Seq-lens / bonus buffers a static verify graph scatters into; captured before
    the FutureMap exists, which adopts them (SGLANG_OPT_DSV41_DSPARK_POST_FOLD, or a
    megakernel's DSpark runtime)."""

    def __init__(self, *, req_pool_size: int, device) -> None:
        self.new_seq_lens = torch.empty(
            (req_pool_size,), dtype=torch.int64, device=device
        )
        self.output_tokens = torch.empty(
            (req_pool_size,), dtype=torch.int64, device=device
        )
        self.adopted = False
        # The step's accept outputs the graph already scattered: publish / stash of
        # these very tensors skip their scatter (strong refs, so ids never recycle).
        self.published_seq_lens: Optional[torch.Tensor] = None
        self.published_bonus: Optional[torch.Tensor] = None


_offered_relay: Optional[FutureRelayBuffers] = None


class SeqLensRelay(msgspec.Struct, frozen=True):
    """A decode step's ``batch.seq_lens`` (``out``) left for the DSpark step-input
    launch to gather from ``source`` (the verify's published lengths) at ``index`` on
    the forward stream; ``written`` is recorded after that write."""

    source: torch.Tensor
    index: torch.Tensor
    out: torch.Tensor
    written: Any

    def materialize(self) -> None:
        """The gather on the current stream, for a step that does not run it."""
        torch.index_select(self.source, 0, self.index, out=self.out)
        self.written.record()


def offer_future_relay_buffers(relay: FutureRelayBuffers) -> None:
    global _offered_relay
    _offered_relay = relay


def resolve_forward_inputs(
    batch: ScheduleBatch, future_map: Optional[FutureMap]
) -> bool:
    """Materialize input_ids at forward entry. Two sources:

    - Prefill: H2D copy from pinned CPU staging (prefill_input_ids_cpu).
    - Decode/spec_v2: gather from FutureMap (last iter's sampled token).

    return whether a decode graph owns input resolution and sequence-length publication
    """
    # future_map is None for standalone prefill callers (e.g. the LLaDA-Image
    # conditioning stage), which have no deferred relay to flush.
    if future_map is not None and not future_map.takes_deferred_relay(batch):
        future_map.flush_deferred_relay()
    if batch.prefill_input_ids_cpu is not None:
        prefill_gpu = batch.prefill_input_ids_cpu.to(batch.device, non_blocking=True)
        if batch.mix_running_indices is not None:
            # Keep mix_running_indices (= the mixed-in running batch's req_pool_indices, freed
            # after merge_batch) alive on the forward stream until this gather completes.
            # CPU has no cross-stream reuse hazard (and record_stream rejects CPU tensors).
            if batch.mix_running_indices.device.type != "cpu":
                batch.mix_running_indices.record_stream(
                    torch.get_device_module(batch.device).current_stream()
                )
            if (
                not batch.spec_algorithm.is_none()
                and get_schedule().launches_before_result
            ):
                future_map.resolve_mixed_spec_tails(batch)
            decode_gpu = future_map.output_tokens_buf[batch.mix_running_indices]
            if _DEBUG_ASSERT:
                _assert_nonneg_and_invalidate(
                    decode_gpu,
                    future_map.output_tokens_buf,
                    batch.mix_running_indices,
                )
            batch.input_ids = torch.cat([prefill_gpu, decode_gpu])
        else:
            batch.input_ids = prefill_gpu
        batch.prefill_input_ids_cpu = None
        batch.mix_running_indices = None
    elif batch.input_ids is None and future_map.spec_algo.is_none():
        batch.input_ids = future_map.output_tokens_buf[batch.req_pool_indices]
        if _DEBUG_ASSERT:
            _assert_nonneg_and_invalidate(
                batch.input_ids, future_map.output_tokens_buf, batch.req_pool_indices
            )

    # Only the overlap path relays spec extras through the future_map; the
    # synchronous (non-overlap) V2 path installs next_draft_input directly.
    if not batch.spec_algorithm.is_none() and get_schedule().launches_before_result:
        future_map._resolve_spec_extras(batch)
    return False


CONFIDENCE_RELAY_RING_LAG: int = 2
CONFIDENCE_RELAY_RING_DEPTH: int = CONFIDENCE_RELAY_RING_LAG + 1


class ResolvedConfidence(msgspec.Struct):
    confidence: torch.Tensor
    generation: torch.Tensor


@dataclass
class RelayPayload:
    """Per-iteration stash payload for the FutureMap bufs. Non-spec fills only
    `bonus_tokens`; which spec extras get relayed is decided by
    `FutureMap.spec_algo`, not by this payload's shape."""

    bonus_tokens: Optional[torch.Tensor]
    topk_p: Optional[torch.Tensor] = None
    topk_index: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None
    draft_probs: Optional[torch.Tensor] = None
    dsa_topk_indices: Optional[torch.Tensor] = None
    # ngram delays the draft extend (ngram update)
    accept_tokens: Optional[torch.Tensor] = None
    accept_lens: Optional[torch.Tensor] = None

    @classmethod
    def from_ngram(cls, draft_input: NgramVerifyInput) -> RelayPayload:
        return cls(
            bonus_tokens=None,
            accept_tokens=draft_input.accept_tokens.reshape(
                -1, draft_input.draft_token_num
            ),
            accept_lens=draft_input.accept_lens,
        )

    @classmethod
    def from_draft_input(cls, draft_input: EagleDraftInput) -> RelayPayload:
        return cls(
            bonus_tokens=draft_input.bonus_tokens,
            topk_p=draft_input.topk_p,
            topk_index=draft_input.topk_index,
            hidden_states=draft_input.hidden_states,
            draft_probs=getattr(draft_input, "draft_probs", None),
            dsa_topk_indices=draft_input.dsa_topk_indices,
        )


class ConfidenceRelay(msgspec.Struct):
    device: torch.device
    req_pool_size: int
    pool: Any
    confidence_buf: Optional[torch.Tensor] = None
    conf_ring: Optional[torch.Tensor] = None
    gen_ring: Optional[torch.Tensor] = None
    copy_done: Optional[list] = None
    ring_pos: int = 0
    initialized: bool = False

    def _lazy_init(self, confidence: torch.Tensor) -> None:
        self.initialized = True
        gamma = confidence.shape[-1]
        self.confidence_buf = torch.empty(
            (self.req_pool_size, gamma), dtype=torch.float32, device=self.device
        )
        if _is_cuda or _is_npu:
            depth = CONFIDENCE_RELAY_RING_DEPTH
            self.conf_ring = torch.empty(
                (depth, self.req_pool_size, gamma),
                dtype=torch.float32,
                pin_memory=True,
            )
            self.gen_ring = torch.zeros((depth, self.req_pool_size), dtype=torch.int64)
            self.copy_done = [
                torch.get_device_module(self.device).Event() for _ in range(depth)
            ]

    def scatter(self, indices: torch.Tensor, confidence: torch.Tensor) -> None:
        if not self.initialized:
            self._lazy_init(confidence)
        elif self.copy_done is not None and self.ring_pos > 0:
            # The last ring copy reads confidence_buf on another stream.
            last = (self.ring_pos - 1) % CONFIDENCE_RELAY_RING_DEPTH
            torch.get_device_module(self.device).current_stream().wait_event(
                self.copy_done[last]
            )
        self.confidence_buf[indices] = confidence.to(self.confidence_buf.dtype)

    def issue_ring_copy(self, *, stream, publish_ready) -> None:
        if not self.initialized or stream is None or publish_ready is None:
            return
        slot = self.ring_pos % CONFIDENCE_RELAY_RING_DEPTH
        stream.wait_event(publish_ready)
        with torch.get_device_module(self.device).stream(stream):
            self.conf_ring[slot].copy_(self.confidence_buf, non_blocking=True)
            self.copy_done[slot].record()
        self.gen_ring[slot].copy_(self.pool.req_generation)
        self.ring_pos += 1

    def resolve(
        self, batch: ScheduleBatch, *, stream, publish_ready
    ) -> Optional[ResolvedConfidence]:
        if not self.initialized:
            return None
        draft_input = batch.spec_info
        if draft_input is None:
            return None
        fi = draft_input.future_indices
        if fi is None or fi.shape[0] == 0:
            return None

        if stream is None or publish_ready is None:
            idx = batch.req_pool_indices
            idx_cpu = batch.req_pool_indices_cpu
            return ResolvedConfidence(
                confidence=self.confidence_buf[idx].cpu(),
                generation=self.pool.req_generation[idx_cpu].clone(),
            )

        if self.ring_pos < CONFIDENCE_RELAY_RING_LAG:
            return None
        slot = (self.ring_pos - CONFIDENCE_RELAY_RING_LAG) % CONFIDENCE_RELAY_RING_DEPTH
        self.copy_done[slot].synchronize()

        idx_cpu = batch.req_pool_indices_cpu
        return ResolvedConfidence(
            confidence=self.conf_ring[slot][idx_cpu],
            generation=self.gen_ring[slot][idx_cpu],
        )


class FutureMap:
    """Always-on pool-indexed relay for cross-iter values. Forward writes via
    publish/stash; next iter reads via resolve_forward_inputs / resolve_seq_lens_cpu.
    """

    _relay: Optional[FutureRelayBuffers] = None
    _pregathered_bonus: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    _bonus_before_publish: bool = False
    _logged_fused_relay_gather: bool = False
    fused_step_inputs = False
    _seq_lens_written = None
    _pending_seq_lens: Optional[tuple] = None
    _warned_unconsumed_seq_lens = False

    def __init__(
        self,
        device: torch.device,
        spec_algo: SpeculativeAlgorithm,
        req_to_token_pool: ReqToTokenPool,
        needs_cpu_seq_lens: bool = True,
        needs_confidence_relay: bool = False,
    ):
        # Bufs indexed by req_pool_idx; slot 0 mirrors KV padding row so
        # CUDA-graph padded batches (req_pool_idx == 0) are harmless.
        self.device = device
        self.spec_algo = spec_algo
        # Computed by decide_needs_cpu_seq_lens(); see that helper for the
        # full decision (per-backend flag + TBO / piecewise CG overrides).
        self.needs_cpu_seq_lens = needs_cpu_seq_lens
        self.needs_confidence_relay = needs_confidence_relay
        # The DSpark decode worker's step-input launch reads the bonus and the seq_lens
        # straight from an adopted verify relay instead of this map's gathers; see
        # _worker_reads_bonus_from_relay / _worker_gathers_seq_lens.
        self.fused_step_inputs = (
            spec_algo.is_dspark()
            and envs.SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE.get()
        )
        self._seq_lens_written = None  # lazy device Event; see fence_seq_lens
        self._pending_seq_lens = None
        self.req_pool_size = req_to_token_pool.req_to_token.shape[0]
        # Kept for the mixed-tail late binding (reserved-slot gather).
        self.req_to_token = req_to_token_pool.req_to_token

        if _DEBUG_ASSERT:
            # Poisoned init: every row must be written before its first gather.
            self.output_tokens_buf = torch.full(
                (self.req_pool_size,), -1, dtype=torch.int64, device=self.device
            )
            self.new_seq_lens_buf = torch.full(
                (self.req_pool_size,), -1, dtype=torch.int64, device=self.device
            )
        else:
            self.output_tokens_buf = torch.empty(
                (self.req_pool_size,), dtype=torch.int64, device=self.device
            )
            self.new_seq_lens_buf = torch.empty(
                (self.req_pool_size,), dtype=torch.int64, device=self.device
            )
        # CUDA and NPU update the pinned seq-lens mirror after publish
        # on a private D2H stream, independently of the schedule stream.
        if _is_cuda or _is_npu:
            self.new_seq_lens_cpu_pinned = torch.empty(
                (self.req_pool_size,), dtype=torch.int64, pin_memory=True
            )
            self.fwd_prepare_d2h_stream = torch.get_device_module(self.device).Stream(
                priority=envs.SGLANG_PLB_STREAM_PRIORITY.get()
            )
        else:
            self.new_seq_lens_cpu_pinned = None
            self.fwd_prepare_d2h_stream = None
        self.need_topk = False
        self.need_hidden_states = False
        self.topk_p_buf = None
        self.topk_index_buf = None
        self.hidden_states_buf = None
        self.draft_probs_buf = None
        self.dsa_topk_indices_buf = None

        # ngram-only relay bufs
        self.accept_tokens_buf: Optional[torch.Tensor] = None
        self.accept_lens_buf: Optional[torch.Tensor] = None

        self.publish_ready = None  # lazy device.Event(); only spec_v2 needs it
        # Debug consume-once state: armed by a recording publish, consumed by
        # resolve; arm/consume strictly alternate across all batch interleavings.
        self._publish_fresh = False

        self.confidence_relay = ConfidenceRelay(
            device=self.device,
            req_pool_size=self.req_pool_size,
            pool=req_to_token_pool,
        )
        # An unchanged top-k-1 batch can consume the draft extend's outputs in place.
        # Keep its relay pending until the next batch establishes whether it can.
        self.relay_bypass = spec_relay_bypass_enabled(spec_algo)
        self._deferred_relay: Optional[
            tuple[torch.Tensor, RelayPayload, EagleDraftInput]
        ] = None
        self._relay: Optional[FutureRelayBuffers] = None
        # (future_indices, bonus_tokens) gathered with the committed lengths, taken by
        # the next _resolve_spec_extras.
        self._pregathered_bonus: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        # The last stash left its bonus rows to the forward's in-graph relay, written
        # before publish_ready: a gather behind that event reads them.
        self._bonus_before_publish = False
        self._logged_fused_relay_gather = False
        if (
            _offered_relay is not None
            and _offered_relay.new_seq_lens.shape[0] == self.req_pool_size
        ):
            self._adopt_relay(_offered_relay)

    def _adopt_relay(self, relay: FutureRelayBuffers) -> None:
        if _DEBUG_ASSERT:
            relay.new_seq_lens.fill_(-1)
            relay.output_tokens.fill_(-1)
        self.new_seq_lens_buf = relay.new_seq_lens
        self.output_tokens_buf = relay.output_tokens
        relay.adopted = True
        self._relay = relay

    def defer_relay(
        self,
        future_indices: torch.Tensor,
        payload: RelayPayload,
        draft_input: EagleDraftInput,
    ) -> None:
        """Hold a decode round's stash until the next batch shows whether it reads the
        draft input in place; the payload tensors must stay unwritten until then."""
        self.flush_deferred_relay()
        self._deferred_relay = (future_indices, payload, draft_input)

    def relay(
        self,
        future_indices: torch.Tensor,
        payload: RelayPayload,
        *,
        draft_input: EagleDraftInput | None,
        accepted_lengths: torch.Tensor | None,
        allow_defer: bool = True,
    ) -> None:
        """Apply the resolved relay policy behind one unconditional API.

        With relay reuse disabled this is exactly ``stash``.  Keeping the
        policy here prevents scheduler call sites from branching on an
        optimization capability.
        """
        if (
            allow_defer
            and self.relay_bypass
            and draft_input is not None
            and accepted_lengths is not None
            and future_indices.shape[0] > 0
        ):
            self.defer_relay(future_indices, payload, draft_input)
            return
        self.stash(future_indices, payload)

    def takes_deferred_relay(self, batch: ScheduleBatch) -> bool:
        """The batch is the deferred round's own, with its rows unchanged."""
        relay = self._deferred_relay
        if relay is None:
            return False
        draft_input = batch.spec_info
        return draft_input is relay[2] and draft_input.future_indices is relay[0]

    def flush_deferred_relay(self) -> None:
        relay, self._deferred_relay = self._deferred_relay, None
        if relay is not None:
            self._stash(relay[0], relay[1])

    def _maybe_init_forward_bufs(self, payload: RelayPayload) -> None:
        # Local import (see decide_needs_cpu_seq_lens): keep module-level deps leaf.
        from sglang.srt.speculative.spec_utils import spec_need_hidden_states

        # Prefill can omit spec extras; initialize each buffer when decode first
        # carries it instead of fixing the layout from the first payload.
        if not self.need_topk and (
            self.spec_algo.is_some()
            and self.spec_algo.need_topk()
            and payload.topk_p is not None
        ):
            self.need_topk = True
            topk_p0 = payload.topk_p[0]
            topk_index0 = payload.topk_index[0]
            self.topk_p_buf = torch.empty(
                (self.req_pool_size, *topk_p0.shape),
                dtype=topk_p0.dtype,
                device=self.device,
            )
            self.topk_index_buf = torch.empty(
                (self.req_pool_size, *topk_index0.shape),
                dtype=topk_index0.dtype,
                device=self.device,
            )

        if not self.need_hidden_states and (
            self.spec_algo.is_some()
            and spec_need_hidden_states()
            and payload.hidden_states is not None
        ):
            self.need_hidden_states = True
            hidden_states0 = payload.hidden_states[0]
            self.hidden_states_buf = torch.empty(
                (self.req_pool_size, *hidden_states0.shape),
                dtype=hidden_states0.dtype,
                device=self.device,
            )

        if self.draft_probs_buf is None and payload.draft_probs is not None:
            draft_probs0 = payload.draft_probs[0]
            self.draft_probs_buf = torch.empty(
                (self.req_pool_size, *draft_probs0.shape),
                dtype=draft_probs0.dtype,
                device=self.device,
            )

    def _maybe_init_dsa_topk_indices_buf(self, payload: RelayPayload) -> None:
        if self.dsa_topk_indices_buf is not None or payload.dsa_topk_indices is None:
            return
        seed0 = payload.dsa_topk_indices[0]
        self.dsa_topk_indices_buf = torch.empty(
            (self.req_pool_size, *seed0.shape),
            dtype=payload.dsa_topk_indices.dtype,
            device=self.device,
        )

    def _maybe_init_ngram_bufs(self, payload: RelayPayload) -> None:
        if self.accept_tokens_buf is not None:
            return
        # zeros, not empty: an unstashed row resolves to accept_len 0 (empty
        # splice at draft prep) instead of a garbage length.
        self.accept_tokens_buf = torch.zeros(
            (self.req_pool_size, payload.accept_tokens.shape[1]),
            dtype=payload.accept_tokens.dtype,
            device=self.device,
        )
        self.accept_lens_buf = torch.zeros(
            (self.req_pool_size,),
            dtype=payload.accept_lens.dtype,
            device=self.device,
        )

    def make_staged_spec_input(self, future_indices: torch.Tensor):
        """Build the relay handle for a request leaving HiSparse staging."""
        self.flush_deferred_relay()
        if self.spec_algo.is_dspark():
            from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

            # The prefill already injected the draft KV and published the
            # lengths; the relay restores the bonus token.
            spec_input = DFlashDraftInputV2.create_idle_input(self.device)
            spec_input.future_indices = future_indices
            return spec_input
        if not (self.spec_algo.is_eagle() or self.spec_algo.is_standalone()):
            raise RuntimeError(
                "HiSparse staging only supports EAGLE-family and DSPARK speculative "
                "inputs."
            )

        from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
        from sglang.srt.speculative.eagle_info import EagleDraftInput

        return EagleDraftInput(
            capture_hidden_mode=(
                CaptureHiddenMode.NULL
                if self.spec_algo.is_standalone()
                else CaptureHiddenMode.LAST
            ),
            future_indices=future_indices,
            future_dsa_topk_indices_available=(self.dsa_topk_indices_buf is not None),
        )

    def resolve_confidence_cpu(
        self, batch: ScheduleBatch
    ) -> Optional[ResolvedConfidence]:
        if not self.needs_confidence_relay:
            return None
        return self.confidence_relay.resolve(
            batch,
            stream=self.fwd_prepare_d2h_stream,
            publish_ready=self.publish_ready,
        )

    def _resolve_spec_extras(self, batch: ScheduleBatch) -> None:
        if self.spec_algo.is_ngram():
            draft_input = batch.spec_info
            if draft_input is None or draft_input.future_indices is None:
                return
            indices = draft_input.future_indices
            if indices.shape[0] == 0:
                return
            draft_input.accept_tokens = self.accept_tokens_buf[indices].flatten()
            draft_input.accept_lens = self.accept_lens_buf[indices]
            return
        draft_input: EagleDraftInput = batch.spec_info
        if draft_input is None:
            # FIXME(lsyin): only prefill; not compatible with mixed mode
            return
        indices = draft_input.future_indices
        if indices.shape[0] == 0:
            return
        if self.takes_deferred_relay(batch):
            # the worker left topk / hidden / bonus on this very draft input; the
            # gather would return the bonus in the relay buffer's dtype
            self._deferred_relay = None
            draft_input.bonus_tokens = draft_input.bonus_tokens.to(
                self.output_tokens_buf.dtype
            )
            if not draft_input.future_dsa_topk_indices_available:
                draft_input.dsa_topk_indices = None
            return
        self.flush_deferred_relay()
        # FIXME: indices = batch.req_pool_indices, pinned 2 iters via
        # record_batch_in_overlap; record_stream here is redundant.
        if indices.device.type != "cpu":
            indices.record_stream(torch.get_device_module(self.device).current_stream())
        if self.need_topk:
            hidden_states_buf = (
                self.hidden_states_buf if self.need_hidden_states else None
            )
            (
                draft_input.topk_p,
                draft_input.topk_index,
                bonus_tokens,
                hidden_states,
            ) = gather_spec_extras(
                indices,
                self.topk_p_buf,
                self.topk_index_buf,
                self.output_tokens_buf,
                hidden_states_buf,
            )
            draft_input.bonus_tokens = bonus_tokens
            if hidden_states is not None:
                draft_input.hidden_states = hidden_states
            # A staged HiSparse request carries only future_indices.  The
            # rejection-sampling probabilities live in this relay buffer, so
            # checking the empty draft_input would silently drop them.
            if self.draft_probs_buf is not None:
                draft_input.draft_probs = self.draft_probs_buf[indices]
        elif self._worker_reads_bonus_from_relay(batch):
            # Filled by the DSpark worker's step-input launch from the same relay rows.
            draft_input.bonus_tokens = torch.empty(
                indices.shape[0],
                dtype=self.output_tokens_buf.dtype,
                device=self.output_tokens_buf.device,
            )
            draft_input.bonus_relay = self.output_tokens_buf
        else:
            draft_input.bonus_tokens = self._take_bonus_tokens(indices)
        if self.need_hidden_states and not self.need_topk:
            draft_input.hidden_states = self.hidden_states_buf[indices]
        if draft_input.future_dsa_topk_indices_available:
            assert self.dsa_topk_indices_buf is not None
            draft_input.dsa_topk_indices = self.dsa_topk_indices_buf[indices]
        else:
            draft_input.dsa_topk_indices = None
        if _DEBUG_ASSERT:
            _assert_nonneg_and_invalidate(
                draft_input.bonus_tokens, self.output_tokens_buf, indices
            )

    def _take_bonus_tokens(self, indices: torch.Tensor) -> torch.Tensor:
        pregathered, self._pregathered_bonus = self._pregathered_bonus, None
        if pregathered is None or pregathered[0] is not indices:
            return self.output_tokens_buf[indices]
        bonus_tokens = pregathered[1]
        if bonus_tokens.device.type != "cpu":
            bonus_tokens.record_stream(
                torch.get_device_module(self.device).current_stream()
            )
        return bonus_tokens

    def _gathers_bonus_with_seq_lens(self, batch: ScheduleBatch) -> bool:
        """The bonus gather of _resolve_spec_extras can run with the length gather,
        behind publish_ready: the bonus rows were relayed in the forward's graph, no
        stash is deferred, and no other extra is read."""
        return (
            self._bonus_before_publish
            and self.publish_ready is not None
            and self._deferred_relay is None
            and not self.spec_algo.is_ngram()
            and not self.need_topk
            and not self.need_hidden_states
            and self.dsa_topk_indices_buf is None
            and get_schedule().launches_before_result
            and batch.prefill_input_ids_cpu is None
        )

    def stash_bonus_tokens(
        self, indices: torch.Tensor, bonus_tokens: torch.Tensor
    ) -> None:
        """Write only output_tokens_buf rows; for relays carrying no draft
        extras (stash() would lazy-init the spec bufs from the payload)."""
        self.flush_deferred_relay()
        self._bonus_before_publish = False
        self._pregathered_bonus = None
        self.output_tokens_buf[indices] = bonus_tokens.to(self.output_tokens_buf.dtype)

    def resolve_mixed_spec_tails(self, batch: ScheduleBatch) -> None:
        """Late-bind a spec mixed batch's decode tails (overlap): schedule-time
        lengths lag the in-flight step's accept count, so rebuild the tail rows
        from the published committed lengths behind the publish fence."""
        self.flush_deferred_relay()
        idx = batch.mix_running_indices
        n = int(idx.shape[0])
        if n == 0:
            return
        if self.publish_ready is not None:
            if _is_hip:
                self.publish_ready.synchronize()
            else:
                self.publish_ready.wait()
        fresh = self.new_seq_lens_buf[idx]
        seq_lens = batch.seq_lens.clone()
        seq_lens[-n:] = fresh + 1
        batch.seq_lens = seq_lens
        out_cache_loc = batch.out_cache_loc.clone()
        out_cache_loc[-n:] = self.req_to_token[idx.long(), fresh.long()].to(
            out_cache_loc.dtype
        )
        batch.out_cache_loc = out_cache_loc

        if self.fwd_prepare_d2h_stream is None or self.publish_ready is None:
            fresh_cpu = fresh.cpu()  # bootstrap / non-CUDA
        else:
            self.fwd_prepare_d2h_stream.wait_event(self.publish_ready)
            with torch.get_device_module(self.device).stream(
                self.fwd_prepare_d2h_stream
            ):
                self.new_seq_lens_cpu_pinned.copy_(
                    self.new_seq_lens_buf, non_blocking=True
                )
            self.fwd_prepare_d2h_stream.synchronize()
            fresh_cpu = self.new_seq_lens_cpu_pinned[batch.mix_running_indices_cpu]
        if batch.seq_lens_cpu is not None:
            seq_lens_cpu = batch.seq_lens_cpu.clone()
            seq_lens_cpu[-n:] = fresh_cpu + 1
            batch.seq_lens_cpu = seq_lens_cpu
            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        batch.prefix_lens = batch.prefix_lens[:-n] + [
            int(x) for x in fresh_cpu.tolist()
        ]

    def fence_seq_lens(self, stream) -> None:
        """After the forward is launched: ``stream`` (the schedule stream) waits for the
        step-input launch's seq_lens before it reads them; a no-op for any other
        step."""
        pending, self._pending_seq_lens = self._pending_seq_lens, None
        if pending is None:
            return
        draft_input, relay = pending
        if draft_input.seq_lens_relay is relay:
            # The forward neither ran the step-input launch nor gathered them.
            draft_input.seq_lens_relay = None
            relay.materialize()
            if not self._warned_unconsumed_seq_lens:
                self._warned_unconsumed_seq_lens = True
                logger.warning(
                    "A decode step's deferred seq_lens were not gathered by its "
                    "forward; gathered after the launch instead."
                )
        stream.wait_event(relay.written)

    def _worker_gathers_seq_lens(self, batch: ScheduleBatch) -> bool:
        """The DSpark decode worker gathers seq_lens from the adopted verify relay on
        the forward stream; no host mirror is needed."""
        return (
            not self.needs_cpu_seq_lens
            and not self.needs_confidence_relay
            and not _is_hip
            and not batch.is_extend_in_batch
            and self._worker_reads_bonus_from_relay(batch)
        )

    def _worker_reads_bonus_from_relay(self, batch: ScheduleBatch) -> bool:
        """The DSpark decode worker reads the bonus tokens straight from the adopted
        verify relay. Not under the debug consume check, which poisons the rows that
        launch reads."""
        return (
            self.fused_step_inputs
            and not self.need_topk
            and not self.need_hidden_states
            and self._relay is not None
            and not _DEBUG_ASSERT
            and batch.forward_mode.is_decode()
        )

    def _defer_seq_lens(self, batch: ScheduleBatch, fi: torch.Tensor) -> None:
        # The forward stream published them, so the step-input launch gathers them
        # there without a cross-stream wait; fence_seq_lens orders this stream's
        # later reads behind that launch.
        draft_input = batch.spec_info
        if self._seq_lens_written is None:
            self._seq_lens_written = torch.get_device_module(self.device).Event()
        relay = SeqLensRelay(
            source=self.new_seq_lens_buf,
            index=fi,
            out=torch.empty(
                fi.shape[0],
                dtype=self.new_seq_lens_buf.dtype,
                device=self.new_seq_lens_buf.device,
            ),
            written=self._seq_lens_written,
        )
        draft_input.seq_lens_relay = relay
        self._pending_seq_lens = (draft_input, relay)
        self._publish_fresh = False
        batch.seq_lens = relay.out
        batch.seq_lens_cpu = None
        batch.seq_lens_sum = None

    def resolve_seq_lens_cpu(
        self, batch: ScheduleBatch, stream_ordered: bool = False
    ) -> None:
        # Lazy pull from new_seq_lens_buf for spec_v2 (accept_lens not known to
        # schedule). The CPU mirror is gated by needs_cpu_seq_lens; backends that
        # opt out take the GPU-only path below. A private D2H stream overlaps the copy.
        draft_input = batch.spec_info
        if draft_input is None:
            return

        fi = draft_input.future_indices
        if fi is None:
            return
        if not stream_ordered and self._worker_gathers_seq_lens(batch):
            self._defer_seq_lens(batch, fi)
            return
        if self.publish_ready is not None and stream_ordered:
            self._publish_fresh = False
        elif self.publish_ready is not None:
            if _DEBUG_ASSERT:
                # Consume-once: every event wait must be re-armed by a fresh
                # forward publish; a stale consume means a publish went missing.
                assert self._publish_fresh, "resolve without a fresh forward publish"
                self._publish_fresh = False
            if _is_hip:
                # Temporary workaround: Event.wait() regresses TPOT on AMD MI355.
                self.publish_ready.synchronize()
            else:
                self.publish_ready.wait()
        self._pregathered_bonus = None
        if self._gathers_bonus_with_seq_lens(batch):
            batch.seq_lens, bonus_tokens = gather_seq_lens_and_bonus(
                fi, self.new_seq_lens_buf, self.output_tokens_buf
            )
            self._pregathered_bonus = (fi, bonus_tokens)
            if not self._logged_fused_relay_gather:
                self._logged_fused_relay_gather = True
                logger.info(
                    "Spec relay: committed lengths and bonus tokens gathered in one "
                    "launch (first step)."
                )
        else:
            batch.seq_lens = self.new_seq_lens_buf[fi]

        if not self.needs_cpu_seq_lens:
            # GPU gather above is kept (SB.seq_lens must advance each verify);
            # skip the .cpu() D2H. Downstream takes the GPU-only path.
            batch.seq_lens_cpu = None
            batch.seq_lens_sum = None
            if _DEBUG_ASSERT:
                # Poison consumed rows: each row must be re-published/seeded
                # before the next resolve gathers it (safe here: the forward's
                # re-publish is fenced behind this stream via wait_stream).
                _assert_nonneg_and_invalidate(batch.seq_lens, self.new_seq_lens_buf, fi)
            return

        if self.fwd_prepare_d2h_stream is None or self.publish_ready is None:
            batch.seq_lens_cpu = batch.seq_lens.cpu()  # bootstrap / non-CUDA
            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            if _DEBUG_ASSERT:
                _assert_nonneg_and_invalidate(batch.seq_lens, self.new_seq_lens_buf, fi)
            return

        # Mechanism: don't sync the schedule stream; gate a private stream on the
        # publish event and copy into the static pinned buffer.
        self.fwd_prepare_d2h_stream.wait_event(self.publish_ready)
        with torch.get_device_module(self.device).stream(self.fwd_prepare_d2h_stream):
            self.new_seq_lens_cpu_pinned.copy_(self.new_seq_lens_buf, non_blocking=True)
        self.fwd_prepare_d2h_stream.synchronize()

        # FIXME: fi == batch.req_pool_indices; unify future_indices and req_pool_indices.
        batch.seq_lens_cpu = self.new_seq_lens_cpu_pinned[batch.req_pool_indices_cpu]
        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        if _DEBUG_ASSERT:
            # After the D2H copy completed (synchronize above), so the pinned
            # mirror is not poisoned.
            _assert_nonneg_and_invalidate(batch.seq_lens, self.new_seq_lens_buf, fi)

    def publish(
        self,
        future_indices: torch.Tensor,
        new_seq_lens: torch.Tensor,
        confidence: Optional[torch.Tensor] = None,
    ) -> None:
        indices = future_indices
        if indices.shape[0] == 0:
            return  # DP idle
        relay = self._relay
        if relay is not None and new_seq_lens is relay.published_seq_lens:
            relay.published_seq_lens = None
        else:
            self.new_seq_lens_buf[indices] = new_seq_lens.to(
                self.new_seq_lens_buf.dtype
            )
        publish_confidence = self.needs_confidence_relay and confidence is not None
        if publish_confidence:
            self.confidence_relay.scatter(indices, confidence)
        # Only spec_v2 needs the event; it gates the seq_lens D2H on the private stream.
        if self.spec_algo.is_some():
            if self.publish_ready is None:
                self.publish_ready = torch.get_device_module(self.device).Event()
            self.publish_ready.record()
            self._publish_fresh = True
        if publish_confidence:
            self.confidence_relay.issue_ring_copy(
                stream=self.fwd_prepare_d2h_stream,
                publish_ready=self.publish_ready,
            )

    def stash(self, future_indices: torch.Tensor, payload: RelayPayload) -> None:
        self.flush_deferred_relay()
        self._stash(future_indices, payload)

    def _stash(self, future_indices: torch.Tensor, payload: RelayPayload) -> None:
        indices = future_indices
        if indices.shape[0] == 0:
            # DP idle: payload is empty stub; lazy-init shape peek would IndexError.
            return
        if self.spec_algo.is_ngram():
            self._maybe_init_ngram_bufs(payload)
            self.accept_tokens_buf[indices] = payload.accept_tokens
            self.accept_lens_buf[indices] = payload.accept_lens
            return
        self._maybe_init_forward_bufs(payload)
        self._maybe_init_dsa_topk_indices_buf(payload)
        relay = self._relay
        self._pregathered_bonus = None
        self._bonus_before_publish = (
            relay is not None and payload.bonus_tokens is relay.published_bonus
        )
        if self._bonus_before_publish:
            relay.published_bonus = None
        else:
            self.output_tokens_buf[indices] = payload.bonus_tokens.to(
                self.output_tokens_buf.dtype
            )

        # Staging transitions refresh only the bonus token. Preserve top-k and
        # hidden state already published by the preceding target forward.
        if self.need_topk and payload.topk_p is not None:
            assert payload.topk_index is not None
            self.topk_p_buf[indices] = payload.topk_p.to(self.topk_p_buf.dtype)
            self.topk_index_buf[indices] = payload.topk_index.to(
                self.topk_index_buf.dtype
            )
        if self.need_hidden_states and payload.hidden_states is not None:
            self.hidden_states_buf[indices] = payload.hidden_states.to(
                self.hidden_states_buf.dtype
            )
        if self.draft_probs_buf is not None and payload.draft_probs is not None:
            self.draft_probs_buf[indices] = payload.draft_probs
        if (
            self.dsa_topk_indices_buf is not None
            and payload.dsa_topk_indices is not None
        ):
            self.dsa_topk_indices_buf[indices] = payload.dsa_topk_indices.to(
                self.dsa_topk_indices_buf.dtype
            )
