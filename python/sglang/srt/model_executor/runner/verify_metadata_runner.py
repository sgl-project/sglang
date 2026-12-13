"""Target verify metadata prepared ahead of the verify replay.

The verify inputs the attention metadata reads (positions, write locations, seq lens
and req pool indices) are final before the draft graph finishes. A caller that has
just launched the draft graph calls ``VerifyMetadataRunner.run``: it copies those
inputs into the verify graph's slots and replays the verify runner's metadata glue
graph on a side stream, so the GPU runs it beside the draft. The verify replay then
takes it (``prepared_for``) instead of preparing the metadata itself.

Contract:

- ``run``'s side stream first waits for ``after``, recorded on the current stream
  after the previous verify replay, which has therefore finished reading the slots
  it rewrites.
- The prepared slots are private to the verify runner (never shared through the
  process-wide input-buffer pool), so the draft graph neither reads nor writes them;
  the glue graph writes only the verify backend's metadata.
- ``prepared_for`` accepts the prepared record only for the same glue key and the
  very same source views. Either way the current stream then waits for the side
  stream before anyone refills the slots.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.graph_variants import (
    DSV41_EARLY_VERIFY_VARIANTS,
    Dsv41CandidateGraphVariants,
)
from sglang.srt.model_executor.cuda_graph_buffer_registry import same_tensor_view
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.metadata_glue_graph import (
        MetadataGlueGraph,
    )

logger = logging.getLogger(__name__)


class VerifyInputs(msgspec.Struct, frozen=True):
    # input_ids is not prepared: the draft graph may write it in place (mid fold).
    positions: torch.Tensor
    out_cache_loc: Optional[torch.Tensor]
    req_pool_indices: torch.Tensor
    seq_lens: torch.Tensor
    # The longest request before this step's verify tokens (host), or None.
    max_seq_len: Optional[int] = None
    # Builds this step's state-track ids; run calls it on the side stream. Required
    # when the verify runner tracks state (it has checkpoint ids).
    mamba_track_build: Optional[Callable[[], torch.Tensor]] = None


PREPARED_SLOTS = frozenset(
    {"positions", "out_cache_loc", "req_pool_indices", "seq_lens"}
)


class _Prepared(msgspec.Struct, frozen=True):
    key: Any
    inputs: VerifyInputs
    track: Optional[torch.Tensor] = None  # copied into the verify's checkpoint ids


class VerifyMetadataRunner:
    """Prepares a target verify runner's metadata on a side stream, one record at a
    time; the verify replay takes it or prepares the metadata itself."""

    def __init__(self, verify_runner: DecodeCudaGraphRunner, glue: MetadataGlueGraph):
        self._verify = verify_runner
        self._glue = glue
        self._stream = torch.cuda.Stream(
            device=verify_runner.device, priority=envs.SGLANG_PLB_STREAM_PRIORITY.get()
        )
        self._done = torch.cuda.Event()
        self._prepared: Optional[_Prepared] = None
        self._refusal_logged = False
        self.runs = 0
        self.taken = 0
        self.rejected = 0
        verify_runner.attn_backend.use_verify_metadata_prepared_ahead()
        logger.info(
            "Target verify metadata prepared beside the draft graph (attention "
            "variants: %s).",
            "none"
            if verify_runner.attention_graph_variants is None
            else verify_runner.attention_graph_variants.capture_labels,
        )

    def glue_key_suffix(self, attention_variant) -> tuple:
        """The attention variant picks the prep's branch; the DSV4 early variants
        install the same metadata, so they share one glue graph."""
        if attention_variant in DSV41_EARLY_VERIFY_VARIANTS:
            return ("early",)
        return (attention_variant,)

    def _variant_for(self, bs: int, max_seq_len: Optional[int]) -> Optional[str]:
        """The attention variant the replay will resolve at ``bs``; None without
        variants there or when the host length does not decide it."""
        if not self._verify._attention_varies_at(bs):
            return None
        return self._verify.attention_graph_variants.select_for_max_seq_len(max_seq_len)

    def _key(self, inputs: VerifyInputs) -> tuple:
        bs = inputs.seq_lens.shape[0]
        return self._verify._glue_key(
            bs,
            str(ForwardMode.TARGET_VERIFY),
            self._variant_for(bs, inputs.max_seq_len),
        )

    def _refusal(self, inputs: VerifyInputs) -> Optional[str]:
        verify = self._verify
        bs = inputs.seq_lens.shape[0]
        num_tokens = bs * verify.captured_req_width
        if bs not in verify.capture_bs:
            return "a bs without a captured verify graph"
        variant = self._variant_for(bs, inputs.max_seq_len)
        if isinstance(verify.attention_graph_variants, Dsv41CandidateGraphVariants):
            # DSV4 prepares only its early variants.
            if variant not in DSV41_EARLY_VERIFY_VARIANTS:
                return f"attention variant {variant!r}"
        elif variant is None and verify._attention_varies_at(bs):
            return "an attention variant the host length does not decide"
        if (
            inputs.positions.shape[0] != num_tokens
            or inputs.out_cache_loc is None
            or inputs.out_cache_loc.shape[0] != num_tokens
        ):
            return "the verify inputs' shape"
        if (
            verify._verify_checkpoint_ids is not None
            and inputs.mamba_track_build is None
        ):
            return "no state-track ids"
        return None

    def can_run(self, inputs: VerifyInputs) -> bool:
        """Whether ``run`` can prepare this batch's verify metadata ahead."""
        refusal = self._refusal(inputs)
        if refusal is not None:
            if not self._refusal_logged:
                self._refusal_logged = True
                logger.info(
                    "Target verify metadata not prepared ahead (bs %d): %s; the "
                    "replay prepares it on the main stream.",
                    inputs.seq_lens.shape[0],
                    refusal,
                )
            return False
        # Not captured yet: the glue graph's warm-up, not a refusal.
        return self._glue.is_captured(self._key(inputs))

    def run(self, inputs: VerifyInputs, *, after: torch.cuda.Event) -> None:
        """Copy ``inputs`` into the verify slots and replay the glue graph on the side
        stream after ``after``; the caller checked ``can_run``."""
        self.discard()
        key = self._key(inputs)
        sources = _slot_sources(inputs)
        checkpoint_ids = self._verify._verify_checkpoint_ids
        main = torch.cuda.current_stream()
        track = None
        self._stream.wait_event(after)
        with torch.cuda.stream(self._stream):
            self._verify.buffer_registry.copy_slots(sources)
            if checkpoint_ids is not None:
                # The glue replay reads the checkpoint ids.
                track = inputs.mamba_track_build()
                checkpoint_ids[: track.shape[0]].copy_(track, non_blocking=True)
            self._glue.replay(key)
            self._done.record()
        for src in sources.values():
            src.record_stream(self._stream)
        if track is not None:
            # Built on the side stream, read on the main stream after the replay takes it.
            track.record_stream(main)
        self._prepared = _Prepared(key=key, inputs=inputs, track=track)
        self.runs += 1

    def prepared_for(
        self,
        forward_batch: ForwardBatch,
        *,
        key,
        raw_bs: int,
        bs: int,
        is_ragged: bool,
    ) -> bool:
        """True when this replay's inputs are the prepared ones: the fill skips
        ``PREPARED_SLOTS`` and the glue graph already ran for ``key``."""
        prepared = self._prepared
        self.discard()
        if prepared is None:
            return False
        inputs = prepared.inputs
        matches = (
            not is_ragged
            and raw_bs == bs
            and prepared.key == key
            and self._glue.is_captured(key)
            and all(
                cur is not None and same_tensor_view(cur, src)
                for cur, src in (
                    (forward_batch.positions, inputs.positions),
                    (forward_batch.out_cache_loc, inputs.out_cache_loc),
                    (forward_batch.req_pool_indices, inputs.req_pool_indices),
                    (forward_batch.seq_lens, inputs.seq_lens),
                )
            )
            and (
                self._verify._verify_checkpoint_ids is None
                or forward_batch.mamba_track_indices is None
                or same_tensor_view(forward_batch.mamba_track_indices, prepared.track)
            )
        )
        if matches:
            self.taken += 1
            if self.taken == 1:
                logger.info("Prepared target verify metadata taken by the replay.")
        else:
            self.rejected += 1
            if self.rejected == 1:
                logger.info(
                    "Prepared target verify metadata did not match the replay "
                    "(key %s vs %s); preparing on the main stream.",
                    prepared.key,
                    key,
                )
        return matches

    def discard(self) -> None:
        """Order the current stream after the prepared side-stream work and drop it;
        a verify that does not replay the graph calls this before it runs."""
        if self._prepared is not None:
            torch.cuda.current_stream().wait_event(self._done)
            self._prepared = None


def _slot_sources(inputs: VerifyInputs) -> dict:
    return {
        "positions": inputs.positions,
        "out_cache_loc": inputs.out_cache_loc,
        "req_pool_indices": inputs.req_pool_indices,
        "seq_lens": inputs.seq_lens,
    }
