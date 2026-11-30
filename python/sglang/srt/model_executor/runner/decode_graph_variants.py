"""Speculative graph variants of the decode / target-verify CUDA-graph runner.

A speculative algorithm whose verify width changes from step to step (a draft
tree sized per round) returns a ``DecodeGraphVariants`` from
``create_decode_graph_variants(info)``. Instead of one graph per batch size at
its static width, the runner then captures one per ``capture_variants(bs)``
entry, at ``bs * num_tokens_per_req`` tokens and keyed by
``ShapeKey.spec_variant``, and replays the one ``replay_variant`` names.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Sequence

if TYPE_CHECKING:
    import torch

    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode


class DecodeGraphRunnerInfo(NamedTuple):
    """The runner that asks for variants."""

    is_draft_worker: bool
    # The mode it captures and its static width, the widest a variant may be.
    capture_forward_mode: ForwardMode
    max_tokens_per_req: int
    device: torch.device


class DecodeGraphVariant(NamedTuple):
    # Keys the graph.
    label: str
    # At most the runner's static width.
    num_tokens_per_req: int
    # None: the runner's capture mode. DECODE, at one token per request,
    # captures a plain decode on a speculative runner, for the batches the
    # algorithm does not speculate on.
    forward_mode: Optional[ForwardMode] = None


class DecodeGraphVariants:
    def capture_variants(self, bs: int) -> Sequence[DecodeGraphVariant]:
        """Variants to capture at batch size ``bs``, in capture order (widest
        first, so that the narrower graphs reuse its memory pool)."""
        return ()

    def replay_variant(
        self, forward_batch: ForwardBatch
    ) -> Optional[DecodeGraphVariant]:
        """The variant this batch replays, from host-side state only. None, or
        a variant not captured at the padded batch size, runs it eagerly."""
        return None

    def begin_capture(
        self,
        variant: DecodeGraphVariant,
        forward_batch: ForwardBatch,
        attn_backend: AttentionBackend,
    ) -> None:
        """Called with the capture batch of ``variant``, before ``attn_backend``
        plans its metadata; may edit ``forward_batch.spec_info`` (for example
        pin its width to the variant's)."""
