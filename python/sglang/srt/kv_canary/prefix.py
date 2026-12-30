"""Compare sealed target KV with committed input tokens at step completion."""

from __future__ import annotations

import logging
from array import array
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.kv_canary.consts import (
    OBS_INCOMPLETE,
    OBS_PLANNED,
    OBS_STAMPED,
    U64_MASK,
    canary_chain_extend_hash,
    canary_chain_initial_hash,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import GenerationBatchResult

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ExpectedPrefix:
    length: int = 0
    digest: int = field(default_factory=canary_chain_initial_hash)

    def append(self, token: int) -> None:
        self.digest = canary_chain_extend_hash(self.digest, token, self.length)
        self.length += 1

    def through(self, prompt, outputs, end: int) -> int | None:
        """Only read the delta, even if the next sample has already committed."""
        n = len(prompt)
        if end < 0 or end > n + len(outputs):
            return None
        if end < self.length:
            self.length, self.digest = 0, canary_chain_initial_hash()
        stop = min(n, end)
        # The scheduler stores prompts as signed 64-bit arrays. Borrow the
        # new span synchronously. Avoid tensor/FFI overhead for short deltas.
        if (
            stop - self.length >= 64
            and isinstance(prompt, array)
            and prompt.typecode == "q"
            and torch.cuda.is_available()
        ):
            from sglang.kernels.ops.kv_canary.write import extend_prefix_host

            tokens = torch.frombuffer(
                prompt,
                dtype=torch.int64,
                count=stop - self.length,
                offset=self.length * 8,
            )
            self.digest = extend_prefix_host(tokens, self.digest, self.length)
            self.length = stop
        while self.length < end:
            p = self.length
            self.append(int(prompt[p] if p < n else outputs[p - n]))
        return self.digest


@dataclass(slots=True)
class PrefixStep:
    iteration: int
    generation: int
    ends: tuple[int, ...]
    retractions: tuple[int, ...]
    speculative: bool = False
    # Committed output lengths immediately before this step's result. CPU
    # launch can be ahead of the previous verify under overlap.
    output_starts: tuple[int, ...] | None = None
    mixed_tail_count: int = 0
    ends_pending: bool = False
    captured: bool = False
    consumed: bool = False


@dataclass(slots=True)
class PrefixObservation:
    step: PrefixStep
    pairs: torch.Tensor

    def map_device_tensors(self, fn) -> None:
        if self.pairs.device.type != "cpu":
            self.pairs = fn(self.pairs)


class PrefixChecker:
    """One checker per target rank. The normal scheduler queue owns all results."""

    def __init__(self, manager, rank):
        self.manager = manager
        self.rank = rank
        self.counters = [Counter() for _ in range(manager.num_prefix_bands)]
        self._pending_lanes = 0

    def launch(self, batch: ScheduleBatch) -> PrefixStep | None:
        if (
            not batch.launched_reqs
            or batch.forward_mode.is_prebuilt()
            or batch.forward_mode.is_idle()
        ):
            return None
        n_lanes = len(batch.launched_reqs)
        speculative = (
            not batch.spec_algorithm.is_none() and batch.forward_mode.is_decode()
        )
        mix_indices = getattr(batch, "mix_running_indices", None)
        mixed_tail_count = (
            int(mix_indices.shape[0])
            if (
                not speculative
                and not batch.spec_algorithm.is_none()
                and mix_indices is not None
            )
            else 0
        )
        if mixed_tail_count < 0 or mixed_tail_count > n_lanes:
            raise RuntimeError(
                f"kv-canary: invalid mixed tail count {mixed_tail_count} for {n_lanes} lanes"
            )
        ends_pending = mixed_tail_count > 0
        if speculative or ends_pending:
            ends = (-1,) * n_lanes
        else:
            seq_lens_cpu = getattr(batch, "seq_lens_cpu", None)
            if seq_lens_cpu is None or len(seq_lens_cpu) != n_lanes:
                raise RuntimeError("kv-canary: missing launch lengths")
            ends = tuple(int(x) for x in seq_lens_cpu.tolist())
        self._pending_lanes += len(ends)
        return PrefixStep(
            batch.forward_iter,
            self.manager.prefix_generation,
            ends,
            tuple(req.retraction_count for req in batch.launched_reqs),
            speculative=speculative,
            mixed_tail_count=mixed_tail_count,
            ends_pending=ends_pending,
        )

    def on_inputs_resolved(self, batch: ScheduleBatch) -> None:
        """Bind late-resolved mixed speculative lane ends once after input resolution."""
        step = getattr(batch, "prefix_step", None)
        if step is None or not step.ends_pending:
            return
        n_lanes = len(step.ends)
        n_tails = step.mixed_tail_count
        n_prefill = n_lanes - n_tails

        mirror_ends: tuple[int, ...] | None = None
        seq_lens_cpu = getattr(batch, "seq_lens_cpu", None)
        if seq_lens_cpu is not None and int(seq_lens_cpu.shape[0]) == n_lanes:
            mirror_ends = tuple(int(x) for x in seq_lens_cpu.tolist())

        derived_ends: tuple[int, ...] | None = None
        prefix_lens = getattr(batch, "prefix_lens", None)
        extend_lens = getattr(batch, "extend_lens", None)
        if (
            prefix_lens is not None
            and extend_lens is not None
            and len(prefix_lens) == n_lanes
            and len(extend_lens) in (n_prefill, n_lanes)
        ):
            if len(extend_lens) == n_lanes and any(
                int(extend_lens[i]) != 1 for i in range(n_prefill, n_lanes)
            ):
                raise RuntimeError(
                    "kv-canary: mixed decode tails must have extend_len == 1"
                )
            derived_ends = tuple(
                int(prefix_lens[i]) + (1 if i >= n_prefill else int(extend_lens[i]))
                for i in range(n_lanes)
            )

        if (
            mirror_ends is not None
            and derived_ends is not None
            and mirror_ends != derived_ends
        ):
            raise RuntimeError(
                f"kv-canary: conflicting mixed prefix ends mirror={mirror_ends} derived={derived_ends}"
            )
        resolved = mirror_ends if mirror_ends is not None else derived_ends
        if resolved is None:
            raise RuntimeError(
                "kv-canary: incomplete mixed launch lengths after input resolution"
            )
        step.ends = resolved
        step.ends_pending = False

    def on_result_ready(
        self,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        *,
        async_copy: bool,
    ) -> None:
        """Capture once, even if the producer left no payload for this step."""
        step = batch.prefix_step
        if step is None or step.captured:
            return
        step.captured = True
        pairs = self.manager.prefix_result(step.generation, len(step.ends))
        if pairs is None:
            result.prefix_observation = None
            return
        # PP copies before its stage event. Otherwise own a snapshot before
        # replay can reuse the workspace, for the normal result transfer.
        if async_copy and pairs.device.type != "cpu":
            from sglang.srt.utils.device import async_d2h

            pairs = async_d2h(pairs)
        elif pairs.shape[-1:] == (2,):
            # Candidate ranges already own their storage.
            pairs = pairs.clone(memory_format=torch.contiguous_format)
        result.prefix_observation = PrefixObservation(step, pairs)

    def _error(self, message):
        text = f"kv-canary: prefix error rank={self.rank} {message}"
        if self.manager.config.mode == "raise":
            raise RuntimeError(text)
        logger.error(text)

    def _protocol_error(self, step: PrefixStep, reason: str) -> None:
        # A malformed result cannot be paired with any lane of this launch.
        for counts in self.counters:
            counts["expected"] += len(step.ends)
            counts["protocol"] += len(step.ends)
        self._error(f"protocol step={step.iteration} {reason}")

    def drain(self) -> None:
        # At full idle all scheduler results (including PP) have committed.
        # A dropped step never reaches consume, even with an empty payload.
        if self._pending_lanes:
            lost, self._pending_lanes = self._pending_lanes, 0
            for counts in self.counters:
                counts["expected"] += lost
                counts["missing"] += lost
            self._error(f"missing {lost} launched lanes at idle")

    def consume(
        self, batch: ScheduleBatch, result: GenerationBatchResult | None
    ) -> None:
        from sglang.srt.managers.req_types import FINISH_ABORT

        step = batch.prefix_step
        payload = result.prefix_observation if result is not None else None
        if step.consumed:
            self._error(f"duplicate step={step.iteration}")
            return
        step.consumed = True
        self._pending_lanes -= len(step.ends)
        if len(batch.launched_reqs) != len(step.ends):
            return self._protocol_error(step, "changed lane count")
        if step.ends_pending:
            return self._protocol_error(step, "unresolved mixed launch lengths")
        pairs = None
        width = 0
        if payload is not None:
            if payload.step is not step:
                return self._protocol_error(step, "wrong step")
            if step.speculative and payload.pairs.ndim == 3:
                width = payload.pairs.shape[-1] - 2
                if width <= 0:
                    return self._protocol_error(step, "missing candidate boundaries")
            if payload.pairs.shape != (len(self.counters), len(step.ends), width + 2):
                return self._protocol_error(step, "unexpected result shape")
            pairs = payload.pairs.tolist()
        failures = []
        for lane, req in enumerate(batch.launched_reqs):
            cancelled = (
                req.retraction_count != step.retractions[lane]
                or req.is_retracted
                or isinstance(req.finished_reason, FINISH_ABORT)
            )
            end = step.ends[lane]
            accepted = 0
            if step.speculative:
                start = (
                    step.output_starts[lane] if step.output_starts is not None else None
                )
                if start is not None and start < 0:
                    cancelled = True
                elif start is not None:
                    # The first input is the previous sample. Normally the new
                    # bonus has no KV, but a streaming turn may keep a written
                    # stop token after trimming the rest of an accepted run.
                    visible = min(
                        len(req.output_ids),
                        req.finished_len
                        if req.finished_len is not None
                        else len(req.output_ids),
                    )
                    first_input = len(req.origin_input_ids) + start - 1
                    retained = getattr(req, "session_kv_end", None)
                    accepted = (
                        visible - start if retained is None else retained - first_input
                    )
                    if (
                        (
                            0 < accepted <= width
                            or (accepted == 0 and req.finished_len == start)
                        )
                        and start > 0
                        and result is not None
                        and result.accept_lens_cpu is not None
                        and 0 < result.accept_lens_cpu[lane] <= width
                        and accepted <= result.accept_lens_cpu[lane]
                    ):
                        end = first_input + accepted
            expected = None
            if not cancelled and req.input_embeds is None:
                if req.canary_prefix is None:
                    req.canary_prefix = ExpectedPrefix()
                expected = req.canary_prefix.through(
                    req.origin_input_ids, req.output_ids, end
                )
            for band, counts in enumerate(self.counters):
                counts["expected"] += 1
                observed, bits = OBS_PLANNED, 0
                if pairs is not None:
                    row = pairs[band][lane]
                    observed = row[0]
                    if observed >= 0 and step.speculative:
                        if end < 0 or not 0 <= accepted <= width or observed < width:
                            observed = OBS_INCOMPLETE
                        else:
                            observed = observed - width + accepted
                            bits = row[1 + accepted]
                    elif not step.speculative:
                        bits = row[1]
                if cancelled:
                    counts["cancelled"] += 1
                    continue
                if req.input_embeds is not None:
                    counts["unverifiable"] += 1
                    continue
                if observed in (OBS_PLANNED, OBS_STAMPED):
                    outcome = "missing"
                elif observed == OBS_INCOMPLETE or expected is None:
                    outcome = "incomplete"
                elif observed < 0:
                    outcome = "protocol"
                elif observed != end or bits & U64_MASK != expected:
                    outcome = "mismatched"
                else:
                    counts["matched"] += 1
                    continue
                counts[outcome] += 1
                if outcome == "mismatched":
                    outcome = (
                        "length_mismatch" if observed != end else "digest_mismatch"
                    )
                failures.append(
                    f"{outcome} step={step.iteration} band={band} lane={lane} rid={req.rid} expected_end={end} observed_end={observed}"
                )
        if failures:
            self._error(", ".join(failures))
        if step.iteration == 1 or step.iteration % 1000 == 0:
            logger.info(
                "kv-canary: prefix rank=%s step=%d bands=%s",
                self.rank,
                step.iteration,
                self.counters,
            )
