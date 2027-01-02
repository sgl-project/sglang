"""Rebuild the trailing SWA window of a cached DeepSeek-V4 prefix by replaying
its last ``swa_recompute_len`` tokens. The replay reads compressed and indexer
entries from the cache and writes only SWA rows and the 4x compressor state."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec

from sglang.srt.model_executor.encoder_swa_replay import build_replay_batch

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class SWARecomputeOutput(msgspec.Struct, frozen=True):
    # Extend-shaped view of the replayed spans: prefix_lens, extend_lens, out_cache_loc.
    batch: ScheduleBatch
    logits_output: LogitsProcessorOutput


def swa_recompute_batch(batch: ScheduleBatch, runner) -> ScheduleBatch | None:
    """One batch over every request that owes a replay, in batch order."""
    if batch.swa_recompute_starts is None:
        return None
    rows = [
        (i, start, batch.prefix_lens[i])
        for i, start in enumerate(batch.swa_recompute_starts)
        if start is not None
    ]
    if not rows:
        return None
    # Each request's window is floored at its own start, so one forward
    # matches per-request replays.
    replay = build_replay_batch(batch=batch, runner=runner, rows=rows)
    replay.swa_recompute_starts = None
    # These index the scheduled extend's tokens, not the replayed ones.
    replay.input_embeds = None
    replay.replace_embeds = None
    replay.replace_positions = None
    # The scheduled extend's prefill-graph vote does not cover the replay's rows.
    replay.can_run_dp_prefill_cuda_graph = False
    return replay


def run_swa_recompute(
    *, runner, replay: ScheduleBatch | None, capture_hidden_mode
) -> SWARecomputeOutput | None:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode

    if replay is None:
        return None
    forward_batch = ForwardBatch.init_new(
        replay,
        runner,
        capture_hidden_mode=capture_hidden_mode or CaptureHiddenMode.NULL,
        return_hidden_states_before_norm=False,
    )
    forward_batch.swa_recompute = True
    out = runner.forward(forward_batch)
    # The scheduled extend publishes its own read-done event after this.
    runner.shared_read_done_event = None
    return SWARecomputeOutput(batch=replay, logits_output=out.logits_output)
