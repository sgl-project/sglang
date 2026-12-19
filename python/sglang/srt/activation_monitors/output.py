from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Sequence

import msgspec
import numpy as np
import torch

from sglang.srt.activation_monitors.base import OutputSpec

if TYPE_CHECKING:
    from sglang.srt.managers.auxiliary_output import CommittedTokens
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)
MonitorDescriptors = tuple[tuple[str, tuple[OutputSpec, ...]], ...]


def _widths(descriptors: MonitorDescriptors) -> tuple[int, ...]:
    if not isinstance(descriptors, tuple) or any(
        not isinstance(entry, tuple) or len(entry) != 2 for entry in descriptors
    ):
        raise ValueError("invalid monitor descriptors")
    names = [name for name, _ in descriptors]
    if (
        not names
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid monitor names")
    for _, outputs in descriptors:
        if (
            not isinstance(outputs, tuple)
            or not outputs
            or any(not isinstance(spec, OutputSpec) for spec in outputs)
            or any(
                not isinstance(spec.name, str)
                or not spec.name
                or not isinstance(spec.score_type, str)
                or not spec.score_type
                for spec in outputs
            )
            or len({spec.name for spec in outputs}) != len(outputs)
        ):
            raise ValueError("invalid monitor outputs")
    return tuple(len(outputs) for _, outputs in descriptors)


class MonitorOutputChunk(msgspec.Struct):
    """Owned row-major FP32 scores and bool validity, one flag per monitor."""

    token_start: int
    scores: bytes
    valid: bytes
    descriptors: MonitorDescriptors | None = None


class MonitorOutputBuffer(msgspec.Struct):
    scores: bytearray = msgspec.field(default_factory=bytearray)
    valid: bytearray = msgspec.field(default_factory=bytearray)
    descriptors: MonitorDescriptors = ()
    token_start: int = 0
    _warned: bool = False
    _widths: tuple[int, ...] = ()

    @property
    def token_end(self) -> int:
        return self.token_start + (
            len(self.valid) // len(self.descriptors) if self.descriptors else 0
        )

    def reject(self, reason: str) -> None:
        if not self._warned:
            logger.warning(
                "Discarding unavailable activation-monitor output: %s", reason
            )
            self._warned = True

    def append(self, chunk: MonitorOutputChunk) -> None:
        try:
            if type(chunk.token_start) is not int or chunk.token_start < 0:
                raise ValueError("invalid token offset")
            if not isinstance(chunk.scores, bytes) or not isinstance(
                chunk.valid, bytes
            ):
                raise ValueError("score chunks must own byte buffers")
            descriptors = (
                chunk.descriptors if chunk.descriptors is not None else self.descriptors
            )
            if self.descriptors and self.descriptors != descriptors:
                raise ValueError("monitor descriptors changed")
            if not self._widths:
                self._widths = _widths(descriptors)
                self.descriptors = descriptors
            widths = self._widths
            if chunk.token_start < self.token_end:
                raise ValueError("overlapping token commitments")
            if (
                len(chunk.valid) % len(widths)
                or len(chunk.scores)
                != len(chunk.valid) // len(widths) * sum(widths) * 4
                or chunk.valid.count(0) + chunk.valid.count(1) != len(chunk.valid)
            ):
                raise ValueError("score and validity shapes disagree")
        except ValueError as error:
            self.reject(str(error))
            return
        gap = chunk.token_start - self.token_end
        self.scores.extend(bytes(gap * sum(widths) * 4))
        self.valid.extend(bytes(gap * len(widths)))
        self.scores.extend(chunk.scores)
        self.valid.extend(chunk.valid)

    def chunk(self, start: int, end: int) -> MonitorOutputChunk:
        width = sum(len(outputs) for _, outputs in self.descriptors)
        scores = bytearray((end - start) * width * 4)
        valid = bytearray((end - start) * len(self.descriptors))
        left, right = max(start, self.token_start), min(end, self.token_end)
        if left < right:
            for target, source, stride in (
                (scores, self.scores, width * 4),
                (valid, self.valid, len(self.descriptors)),
            ):
                target[(left - start) * stride : (right - start) * stride] = source[
                    (left - self.token_start) * stride : (right - self.token_start)
                    * stride
                ]
        return MonitorOutputChunk(
            start, bytes(scores), bytes(valid), self.descriptors if start == 0 else None
        )

    def discard_before(self, end: int) -> None:
        rows = max(0, end - self.token_start)
        del self.scores[
            : rows * sum(len(outputs) for _, outputs in self.descriptors) * 4
        ]
        del self.valid[: rows * len(self.descriptors)]
        self.token_start += rows

    def take(self, start: int, end: int) -> MonitorOutputChunk:
        chunk = self.chunk(start, end)
        self.discard_before(end)
        return chunk


def accumulate_monitor_output(
    buffer: MonitorOutputBuffer | None, chunk: MonitorOutputChunk | None
) -> MonitorOutputBuffer | None:
    if chunk is not None:
        if buffer is None:
            buffer = MonitorOutputBuffer()
        buffer.append(chunk)
    return buffer


class DeviceMonitorOutput(msgspec.Struct):
    scores: torch.Tensor
    valid: torch.Tensor
    descriptors: tuple[tuple[str, tuple[OutputSpec, ...]], ...]

    def select_rows(self, indices: torch.Tensor):
        rows = indices.clamp_min(0).reshape(-1).long()
        return DeviceMonitorOutput(
            scores=self.scores.index_select(0, rows).view(
                *indices.shape, self.scores.shape[-1]
            ),
            valid=self.valid.index_select(0, rows).view(
                *indices.shape, self.valid.shape[-1]
            )
            & (indices >= 0).unsqueeze(-1),
            descriptors=self.descriptors,
        )

    def reshape_block(self, batch_size: int, block_size: int) -> DeviceMonitorOutput:
        return DeviceMonitorOutput(
            scores=self.scores.view(batch_size, block_size, self.scores.shape[-1]),
            valid=self.valid.view(batch_size, block_size, self.valid.shape[-1]),
            descriptors=self.descriptors,
        )

    def copy_to_host(self, copy_tensor: Callable[[torch.Tensor], torch.Tensor]):
        return HostMonitorOutput(
            copy_tensor(self.scores), copy_tensor(self.valid), self.descriptors
        )


class HostMonitorOutput(msgspec.Struct):
    scores: torch.Tensor
    valid: torch.Tensor
    descriptors: MonitorDescriptors
    _widths: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.scores.ndim == 2:
            self.scores = self.scores.unsqueeze(1)
        if self.valid.ndim == 2:
            self.valid = self.valid.unsqueeze(1)
        try:
            self._widths = _widths(self.descriptors)
        except ValueError:
            self._widths = ()

    def consume(
        self,
        batch: ScheduleBatch,
        commits: Sequence[CommittedTokens | None],
    ) -> None:
        for i, req in enumerate(batch.reqs):
            self.consume_request(i, req, commits[i] if i < len(commits) else None)
            if i >= len(commits) and req.return_activation_monitors:
                req.activation_monitor_output.reject("missing token commitment")

    def consume_request(self, i: int, req: Req, commit: CommittedTokens | None) -> None:
        if not req.return_activation_monitors:
            return
        scores, valid, widths = self.scores, self.valid, self._widths
        if req.activation_monitor_output is None:
            req.activation_monitor_output = MonitorOutputBuffer(
                descriptors=self.descriptors if widths else ()
            )
        output = req.activation_monitor_output
        if not widths:
            output.reject("invalid monitor descriptors")
            return
        if commit is None:
            return
        count = len(commit.token_ids)
        if (
            scores.ndim != 3
            or valid.ndim != 3
            or scores.dtype != torch.float32
            or valid.dtype != torch.bool
            or scores.device.type != "cpu"
            or valid.device.type != "cpu"
            or i >= scores.shape[0]
            or i >= valid.shape[0]
            or count > scores.shape[1]
            or count > valid.shape[1]
            or scores.shape[2] != sum(widths)
            or valid.shape[2] != len(self.descriptors)
        ):
            output.reject("scores do not cover committed tokens")
            return
        output.append(
            MonitorOutputChunk(
                commit.output_index,
                scores[i, :count].numpy().tobytes(),
                valid[i, :count].numpy().tobytes(),
                self.descriptors,
            )
        )


def format_monitor_output(
    meta_info: dict,
    accumulated: MonitorOutputBuffer | None,
    *,
    requested: bool,
    stream: bool,
    token_start: int,
) -> int:
    if not requested:
        return token_start
    end = meta_info["completion_tokens"]
    start = token_start if stream else 0
    output = {}
    descriptors = accumulated.descriptors if accumulated is not None else ()
    if descriptors:
        chunk = accumulated.chunk(start, end)
        scores = np.frombuffer(chunk.scores, dtype=np.float32).reshape(
            end - start, sum(len(specs) for _, specs in descriptors)
        )
        valid = np.frombuffer(chunk.valid, dtype=np.bool_).reshape(
            end - start, len(descriptors)
        )
        offset = 0
        for i, (name, specs) in enumerate(descriptors):
            values = scores[:, offset : offset + len(specs)]
            available = valid[:, i] & np.isfinite(values).all(axis=1)
            rows = [row.tolist() if ok else None for row, ok in zip(values, available)]
            count = int(available.sum())
            status = (
                "ok" if count == len(rows) else "partial" if count else "unavailable"
            )
            monitor = {"status": status, "scores": rows}
            if not stream or token_start == 0:
                monitor["outputs"] = [
                    {"name": spec.name, "score_type": spec.score_type} for spec in specs
                ]
            if stream:
                monitor["token_start"] = start
            if count < len(rows):
                monitor["reason"] = "missing_or_nonfinite_scores"
            output[name] = monitor
            offset += len(specs)
    if stream and accumulated is not None:
        accumulated.discard_before(end)
    meta_info["activation_monitors"] = output
    return end
