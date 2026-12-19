"""Compare sealed target KV with committed input tokens at step completion."""

from __future__ import annotations

import logging
from array import array
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.kv_canary.consts import (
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
            or not batch.spec_algorithm.is_none()
        ):
            return None
        ends = tuple(batch.seq_lens_cpu.tolist())
        if len(ends) != len(batch.launched_reqs):
            raise RuntimeError("kv-canary: missing launch lengths")
        self._pending_lanes += len(ends)
        return PrefixStep(
            batch.forward_iter,
            self.manager.prefix_generation,
            ends,
            tuple(req.retraction_count for req in batch.launched_reqs),
        )

    def capture(
        self, step: PrefixStep, *, async_copy: bool
    ) -> PrefixObservation | None:
        from sglang.srt.utils.device import async_d2h

        # Skipping the whole forward must never attach a previous graph result.
        pairs = self.manager.prefix_result(step.generation, len(step.ends))
        if pairs is None:
            return None
        # PP enqueues its local copy ahead of the stage event. Otherwise
        # take ownership on the producing stream before another replay.
        # Overlap transfers the snapshot alongside the sampled token.
        return PrefixObservation(
            step, async_d2h(pairs) if async_copy else pairs.clone()
        )

    def _error(self, message):
        text = f"kv-canary: prefix rank={self.rank} {message}"
        if self.manager.config.mode == "raise":
            raise RuntimeError(text)
        logger.error(text)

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
            self._error(f"changed lane count for step={step.iteration}")
            return
        pairs = None
        if payload is not None:
            if payload.step is not step or tuple(payload.pairs.shape) != (
                len(self.counters),
                len(step.ends),
                2,
            ):
                self._error(f"unexpected result for step={step.iteration}")
            else:
                pairs = payload.pairs.tolist()
        failures = []
        for lane, req in enumerate(batch.launched_reqs):
            cancelled = (
                req.retraction_count != step.retractions[lane]
                or req.is_retracted
                or isinstance(req.finished_reason, FINISH_ABORT)
            )
            end = step.ends[lane]
            expected = None
            if not cancelled and req.input_embeds is None:
                if req.canary_prefix is None:
                    req.canary_prefix = ExpectedPrefix()
                expected = req.canary_prefix.through(
                    req.origin_input_ids, req.output_ids, end
                )
            for band, counts in enumerate(self.counters):
                counts["expected"] += 1
                observed, bits = pairs[band][lane] if pairs is not None else (-2, 0)
                if cancelled:
                    counts["cancelled"] += 1
                    continue
                if req.input_embeds is not None:
                    counts["unverifiable"] += 1
                    continue
                if observed in (-2, -4):
                    outcome = "missing"
                elif observed == -3 or expected is None:
                    outcome = "incomplete"
                elif observed < 0:
                    outcome = "protocol"
                elif observed != end or bits & U64_MASK != expected:
                    outcome = "mismatched"
                else:
                    counts["matched"] += 1
                    continue
                counts[outcome] += 1
                detail = ""
                if observed == -3:
                    from sglang.srt.kv_canary.runner.violation_reporter import (
                        address_error_detail,
                    )

                    detail = address_error_detail(bits)
                failures.append(
                    f"{outcome} step={step.iteration} band={band} lane={lane} rid={req.rid} expected_end={end} observed_end={observed}{detail}"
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
