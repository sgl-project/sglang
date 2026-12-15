"""Dense request-local stateful probe math, independent of the serving engine.

The CPU path matches the checkpoint reference computation. CUDA uses portable
copies of the engine probe kernels over sidecar-owned dense history.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.nn.functional as F
from sglang_activation_monitor_core.covariance import covariance_scores
from sglang_activation_monitor_sidecar.checkpoint import (
    LoadedCheckpoint,
    load_checkpoint,
)
from sglang_activation_monitor_sidecar.features import FeatureProjector


@dataclass(frozen=True)
class MinGRUHistory:
    position: int
    memory: torch.Tensor
    raw_scores: torch.Tensor


@dataclass(frozen=True)
class AttentionHistory:
    position: int
    features: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    memory: torch.Tensor


@dataclass(frozen=True)
class CovarianceHistory:
    position: int
    sum_u: torch.Tensor
    sum_v: torch.Tensor
    sum_uv: torch.Tensor


@dataclass(frozen=True)
class ScoreResult:
    scores: torch.Tensor
    state_rows: dict[str, torch.Tensor]
    terminal_memory: torch.Tensor | None = None

    def memory_after(self):
        if self.terminal_memory is not None:
            return self.terminal_memory
        return self.state_rows["memory"][-1].clone()


class StatelessScorer:
    """The engine exports completed scores; no prefix state is required."""

    history_window = 0

    def __init__(self, checkpoint, device="cpu"):
        self.projector = FeatureProjector(checkpoint, device)
        self.checkpoint, self.config = self.projector.checkpoint, self.projector.config
        if self.config.architecture not in ("linear", "mlp"):
            raise ValueError("Expected a stateless checkpoint")
        self.compatibility_id = self.projector.compatibility_id
        self.device = self.projector.device
        self.dtype = torch.float32
        self.state_shapes = {}
        self.outputs = [
            {"name": output.name, "score_type": output.score_type}
            for output in self.config.outputs
        ]

    def empty_history(self):
        return 0

    def restore_history(self, position, rows):
        if position < 0 or rows:
            raise ValueError("Stateless scoring has no recurrent state")
        return position

    def history_after(self, history, result):
        return history + len(result.scores)

    def score_features(self, features, history=None):
        if (
            features.ndim != 2
            or features.shape[1] != len(self.outputs)
            or features.dtype != torch.float32
        ):
            raise ValueError("Stateless features must contain FP32 output scores")
        return ScoreResult(features, {})

    def score(self, hidden, history=None):
        return self.score_features(self.projector.project(hidden), history)

    def score_batch(self, features, histories):
        if len(features) != len(histories):
            raise ValueError("One history is required per feature sequence")
        return [self.score_features(value) for value in features]


class MinGRUCore:
    def __init__(self, weights, epsilon):
        self.weights, self.epsilon = weights, epsilon

    def terms(self, features):
        value = (
            F.rms_norm(
                features.float(),
                (features.shape[-1],),
                self.weights["memory.input_norm.weight"],
                self.epsilon,
            )
            .to(features.dtype)
            .float()
        )
        gates = F.linear(
            value, self.weights["memory.gate.weight"], self.weights["memory.gate.bias"]
        ).double()
        candidates = F.linear(
            value,
            self.weights["memory.candidate.weight"],
            self.weights["memory.candidate.bias"],
        ).double()
        candidate = torch.where(
            candidates >= 0,
            (candidates.clamp_min(0) + 0.5).log(),
            -F.softplus(-candidates),
        )
        return -F.softplus(gates), -F.softplus(-gates) + candidate

    def advance(self, features, initial):
        decay, write = self.terms(features)
        if features.is_cuda:
            from sglang_activation_monitor_sidecar.cuda import scan

            return scan(decay.exp(), write.exp(), initial)
        prefix = decay.cumsum(dim=0)
        return (
            prefix.exp() * initial.double()
            + (prefix + torch.logcumsumexp(write - prefix, dim=0)).exp()
        ).float()


class _Scorer:
    def __init__(self, checkpoint, device="cpu"):
        self.checkpoint = (
            checkpoint
            if isinstance(checkpoint, LoadedCheckpoint)
            else load_checkpoint(checkpoint)
        )
        self.config = self.checkpoint.config
        self.compatibility_id = self.checkpoint.compatibility_id
        self.projector = FeatureProjector(self.checkpoint, device)
        self.device, self.dtype = self.projector.device, self.projector.dtype
        self.weights = {
            k: v.to(self.device) for k, v in self.checkpoint.weights.items()
        }
        self.outputs = [
            {"name": o.name, "score_type": o.score_type} for o in self.config.outputs
        ]
        self._memory = MinGRUCore(self.weights, self.config.rms_epsilon)

    def _norm(self, value, name):
        return F.rms_norm(
            value.float(),
            (value.shape[-1],),
            self.weights[name + ".weight"],
            self.config.rms_epsilon,
        ).to(value.dtype)

    def _validate_features(self, features):
        if (
            features.ndim != 2
            or features.shape[1] != self.config.feature_size
            or features.dtype != self.dtype
            or features.device != self.weights["feature.weight"].device
        ):
            raise ValueError("Probe features do not match the checkpoint layout")

    def _validate_rows(self, position, rows):
        count = min(position, self.history_window)
        shapes = self.state_shapes
        if position < 0 or rows.keys() != shapes.keys():
            raise ValueError("Probe history has invalid position or state names")
        for name, (shape, dtype) in shapes.items():
            value = rows[name]
            if (
                value.shape != (count, *shape)
                or value.dtype != dtype
                or value.device != self.weights["feature.weight"].device
            ):
                raise ValueError(f"Invalid history tensor {name!r}")

    def score(self, hidden, history=None):
        return self.score_features(self.projector.project(hidden), history)

    @torch.no_grad()
    def score_batch(self, features, histories):
        if len(features) != len(histories):
            raise ValueError("One history is required per feature sequence")
        if not features:
            return []
        for value, history in zip(features, histories, strict=True):
            self._validate_features(value)
            self._validate_history(value, history)
        if len(features) == 1 or not features[0].is_cuda:
            return [
                self.score_features(value, history)
                for value, history in zip(features, histories, strict=True)
            ]
        lengths = [len(value) for value in features]
        with torch.autocast("cuda", enabled=False):
            result = self._score_cuda_batch(torch.cat(features), histories, lengths)
        terminal_memory = None
        if len(result.scores):
            memory = result.state_rows["memory"]
            terminal_memory = [
                memory.new_empty(memory.shape[1:]) if length else None
                for length in lengths
            ]
            copies = [
                (target, memory[end - 1])
                for target, end in zip(terminal_memory, accumulate(lengths))
                if target is not None
            ]
            destinations, sources = zip(*copies)
            torch._foreach_copy_(destinations, sources)
        output, start = [], 0
        for i, length in enumerate(lengths):
            end = start + length
            output.append(
                ScoreResult(
                    result.scores[start:end],
                    {name: rows[start:end] for name, rows in result.state_rows.items()},
                    terminal_memory[i] if length else None,
                )
            )
            start = end
        return output


class MinGRUScorer(_Scorer):
    def __init__(self, checkpoint, device="cpu"):
        super().__init__(checkpoint, device)
        if self.config.architecture != "mingru":
            raise ValueError("Expected a minGRU checkpoint")
        self.history_window = max(1, self.config.pool_window - 1)
        self.state_shapes = {
            "memory": ((self.config.memory_size,), torch.float32),
            "raw_scores": ((len(self.config.outputs),), torch.float32),
        }

    def empty_history(self):
        return MinGRUHistory(
            0,
            torch.zeros(self.config.memory_size, device=self.device),
            torch.empty(0, len(self.config.outputs), device=self.device),
        )

    def restore_history(self, position, rows):
        self._validate_rows(position, rows)
        if not position:
            return self.empty_history()
        suffix = min(position, self.config.pool_window - 1)
        return MinGRUHistory(
            position,
            rows["memory"][-1],
            rows["raw_scores"][-suffix:] if suffix else rows["raw_scores"][:0],
        )

    def history_after(self, history, result):
        if not result.scores.shape[0]:
            return history
        if self.config.pool_window == 1:
            return MinGRUHistory(
                history.position + result.scores.shape[0],
                result.memory_after(),
                history.raw_scores,
            )
        raw = torch.cat((history.raw_scores, result.state_rows["raw_scores"]))
        count = min(raw.shape[0], self.config.pool_window - 1)
        return MinGRUHistory(
            history.position + result.scores.shape[0],
            result.memory_after(),
            (raw[-count:] if count else raw[:0]).clone(),
        )

    def _validate_history(self, features, history):
        c = self.config
        if (
            history.position < 0
            or history.memory.shape != (c.memory_size,)
            or history.memory.dtype != torch.float32
            or history.memory.device != features.device
            or history.raw_scores.shape
            != (min(history.position, c.pool_window - 1), len(c.outputs))
            or history.raw_scores.dtype != torch.float32
            or history.raw_scores.device != features.device
        ):
            raise ValueError("minGRU history does not match its position and layout")

    @torch.no_grad()
    def score_features(self, features, history=None):
        self._validate_features(features)
        history = self.empty_history() if history is None else history
        self._validate_history(features, history)
        c = self.config
        with torch.autocast(features.device.type, enabled=False):
            memory = self._memory.advance(features, history.memory)
            raw = (
                F.linear(memory, self.weights["readout.weight"])
                + self.weights["readout.bias"]
            )
            scores = raw
            if c.pool_window > 1 and features.is_cuda:
                from sglang_activation_monitor_sidecar.cuda import pool

                scores = pool(raw, history.raw_scores, c.pool_window)
            elif c.pool_window > 1 and features.shape[0]:
                joined = torch.cat((history.raw_scores, raw))
                window = min(c.pool_window, joined.shape[0])
                values = F.pad(joined, (0, 0, window - 1, 0)).unfold(0, window, 1)
                retained = history.raw_scores.shape[0]
                counts = torch.arange(
                    retained + 1, joined.shape[0] + 1, device=self.device
                ).clamp_max(window)
                scores = values[retained:].sum(dim=-1) / counts[:, None]
        return ScoreResult(scores, {"memory": memory, "raw_scores": raw})

    def _score_cuda_batch(self, features, histories, lengths):
        from sglang_activation_monitor_sidecar.cuda import PackedRows, pool, scan

        layout = PackedRows.build(
            lengths,
            [len(h.raw_scores) for h in histories],
            [h.position for h in histories],
            features.device,
        )
        decay, write = self._memory.terms(features)
        initial = torch.stack([h.memory for h in histories])[layout.sequences]
        memory = scan(decay.exp(), write.exp(), initial, layout.starts)
        raw = (
            F.linear(memory, self.weights["readout.weight"])
            + self.weights["readout.bias"]
        )
        scores = raw
        if self.config.pool_window > 1:
            scores = pool(
                raw,
                torch.cat([h.raw_scores for h in histories]),
                self.config.pool_window,
                layout,
            )
        return ScoreResult(scores, {"memory": memory, "raw_scores": raw})


class LocalAttentionScorer(_Scorer):
    def __init__(self, checkpoint, device="cpu"):
        super().__init__(checkpoint, device)
        c = self.config
        if c.architecture != "local_attention_mingru":
            raise ValueError("Expected a local-attention checkpoint")
        self.history_window = c.window_size
        self.state_shapes = {
            "features": ((c.feature_size,), self.dtype),
            "keys": ((c.num_heads, c.head_size), self.dtype),
            "values": ((c.num_heads, c.head_size), self.dtype),
            "memory": ((c.memory_size,), torch.float32),
        }
        self._projections = {
            name: self.weights[name + ".weight"].to(self.dtype)
            for name in (
                "attention.qkv",
                "attention.output",
                "memory.key",
                "memory.value",
            )
        }

    def _project(self, value, name):
        return F.linear(value.to(self.dtype), self._projections[name])

    def empty_history(self):
        c = self.config
        return AttentionHistory(
            0,
            torch.empty(0, c.feature_size, dtype=self.dtype, device=self.device),
            torch.empty(
                0, c.num_heads, c.head_size, dtype=self.dtype, device=self.device
            ),
            torch.empty(
                0, c.num_heads, c.head_size, dtype=self.dtype, device=self.device
            ),
            torch.zeros(c.memory_size, device=self.device),
        )

    def restore_history(self, position, rows):
        self._validate_rows(position, rows)
        if not position:
            return self.empty_history()
        return AttentionHistory(
            position, rows["features"], rows["keys"], rows["values"], rows["memory"][-1]
        )

    def history_after(self, history, result):
        if not result.scores.shape[0]:
            return history
        suffix = {
            name: torch.cat((getattr(history, name), result.state_rows[name]))[
                -self.history_window :
            ]
            for name in ("features", "keys", "values")
        }
        return AttentionHistory(
            history.position + result.scores.shape[0],
            **suffix,
            memory=result.memory_after(),
        )

    def _validate_history(self, features, history):
        c = self.config
        suffix_count = min(history.position, c.window_size)
        if history.position < 0 or any(
            value.shape != shape
            or value.dtype != dtype
            or value.device != features.device
            for value, shape, dtype in (
                (history.features, (suffix_count, c.feature_size), self.dtype),
                (history.keys, (suffix_count, c.num_heads, c.head_size), self.dtype),
                (history.values, (suffix_count, c.num_heads, c.head_size), self.dtype),
                (history.memory, (c.memory_size,), torch.float32),
            )
        ):
            raise ValueError("Attention history does not match its position and layout")

    @torch.no_grad()
    def score_features(self, features, history=None):
        self._validate_features(features)
        history = self.empty_history() if history is None else history
        self._validate_history(features, history)
        with torch.autocast(features.device.type, enabled=False):
            if features.is_cuda:
                return self._score_cuda(features, history)
            return self._score(features, history)

    def _score(self, features, history):
        c, count = self.config, features.shape[0]
        positions = torch.arange(
            history.position, history.position + count, device=self.device
        )
        packed = self._project(
            self._norm(features, "attention.input_norm"), "attention.qkv"
        )
        query, gate, keys, values = packed.reshape(
            count, 4, c.num_heads, c.head_size
        ).unbind(dim=1)
        scale = (
            c.query_scale_exponent
            * torch.log1p((positions.float() + 1) / c.query_scale_reference)
        ).exp()
        query = (self._norm(query, "attention.query_norm") * scale[:, None, None]).to(
            self.dtype
        )
        keys = self._norm(keys, "attention.key_norm")
        pending = torch.cat((history.features, features))
        evicted = max(0, pending.shape[0] - c.window_size)
        trajectories, carry = [], history.memory
        for block in pending[:evicted].split(c.window_size):
            if block.shape[0]:
                trajectory = self._memory.advance(block, carry)
                trajectories.append(trajectory)
                carry = trajectory[-1]
        memory = torch.cat([history.memory.expand(count - evicted, -1), *trajectories])
        memory_keys = self._norm(
            self._project(memory, "memory.key").reshape(
                count, c.num_heads, c.head_size
            ),
            "attention.key_norm",
        )
        memory_values = self._project(memory, "memory.value").reshape(
            count, c.num_heads, c.head_size
        )
        all_keys, all_values = (
            torch.cat((history.keys, keys)),
            torch.cat((history.values, values)),
        )
        context = torch.empty_like(query)
        prefix_count = history.keys.shape[0]
        for start in range(0, count, 128):
            end = min(start + 128, count)
            left, right = (
                max(0, prefix_count + start + 1 - c.window_size),
                prefix_count + end,
            )
            q = query[start:end].float().transpose(0, 1)
            logits = q @ all_keys[left:right].float().permute(1, 2, 0)
            logits /= math.sqrt(c.head_size)
            query_positions = (
                torch.arange(start, end, device=self.device) + prefix_count
            )
            key_positions = torch.arange(left, right, device=self.device)
            visible = (key_positions[None] <= query_positions[:, None]) & (
                key_positions[None] > query_positions[:, None] - c.window_size
            )
            logits.masked_fill_(~visible, -torch.inf)
            local_lse = torch.logsumexp(logits, dim=-1).transpose(0, 1)
            local = (
                (
                    logits.softmax(dim=-1)
                    @ all_values[left:right].float().transpose(0, 1)
                )
                .transpose(0, 1)
                .to(self.dtype)
            )
            memory_logits = (
                query[start:end].float() * memory_keys[start:end].float()
            ).sum(dim=-1) / math.sqrt(c.head_size)
            memory_logits += (
                (positions[start:end] + 1)
                .clamp_max(c.window_size)
                .float()
                .log()[:, None]
            )
            memory_logits += self.weights["memory.boost"]
            memory_logits.masked_fill_(
                positions[start:end, None] < c.window_size, -torch.inf
            )
            normalizer = torch.logaddexp(local_lse, memory_logits)
            merged = (local_lse - normalizer).exp()[..., None] * local.float()
            merged += (memory_logits - normalizer).exp()[..., None] * memory_values[
                start:end
            ].float()
            context[start:end] = merged.to(self.dtype)
        gate = torch.sigmoid(
            gate.float() + self.weights["attention.gate_bias"][:, None]
        )
        gated = (
            (context * gate).to(self.dtype).reshape(count, c.num_heads * c.head_size)
        )
        output = self._norm(
            self._project(gated, "attention.output"), "attention.output_norm"
        )
        scores = F.linear(
            F.gelu(output.float()),
            self.weights["readout.weight"],
            self.weights["readout.bias"],
        )
        return ScoreResult(
            scores,
            {"features": features, "keys": keys, "values": values, "memory": memory},
        )

    def _score_cuda_batch(self, features, histories, lengths):
        from sglang_activation_monitor_sidecar.cuda import PackedRows

        c = self.config
        layout = PackedRows.build(
            lengths,
            [len(h.features) for h in histories],
            [h.position for h in histories],
            features.device,
        )
        delayed = []
        for value, history in zip(features.split(lengths), histories, strict=True):
            indices = (
                torch.arange(len(value), device=features.device)
                + len(history.features)
                - c.window_size
            )
            pending = torch.cat((history.features, value))
            delayed.append(pending[indices.clamp_min(0)])
        history = AttentionHistory(
            0,
            torch.cat([h.features for h in histories]),
            torch.cat([h.keys for h in histories]),
            torch.cat([h.values for h in histories]),
            torch.stack([h.memory for h in histories])[layout.sequences],
        )
        return self._score_cuda(features, history, layout, torch.cat(delayed))

    def _score_cuda(self, features, history, layout=None, inputs=None):
        from sglang_activation_monitor_sidecar.cuda import local_attention, scan

        c, count = self.config, features.shape[0]
        positions = (
            torch.arange(history.position, history.position + count, device=self.device)
            if layout is None
            else layout.positions
        )
        packed = self._project(
            self._norm(features, "attention.input_norm"), "attention.qkv"
        )
        query, gate, keys, values = packed.reshape(
            count, 4, c.num_heads, c.head_size
        ).unbind(dim=1)
        scale = (
            c.query_scale_exponent
            * torch.log1p((positions.float() + 1) / c.query_scale_reference)
        ).exp()
        query = (self._norm(query, "attention.query_norm") * scale[:, None, None]).to(
            self.dtype
        )
        keys = self._norm(keys, "attention.key_norm")
        if not count:
            return ScoreResult(
                features.new_empty((0, len(c.outputs)), dtype=torch.float32),
                {
                    "features": features,
                    "keys": keys,
                    "values": values,
                    "memory": features.new_empty(
                        (0, c.memory_size), dtype=torch.float32
                    ),
                },
            )
        # Retain only the local window; delayed recurrence reads each evicted
        # feature once, with identity transitions before the first eviction.
        advance = positions >= c.window_size
        if inputs is None:
            pending = torch.cat((history.features, features))
            delayed = (
                torch.arange(count, device=self.device)
                + len(history.features)
                - c.window_size
            )
            inputs = pending[delayed.clamp_min(0)]
        inputs = torch.where(advance[:, None], inputs, 0)
        log_decay, log_write = self._memory.terms(inputs)
        memory = scan(
            torch.where(advance[:, None], log_decay.exp(), 1),
            torch.where(advance[:, None], log_write.exp(), 0),
            history.memory,
            None if layout is None else layout.starts,
        )
        local, lse = local_attention(
            query, keys, values, history, c.window_size, layout
        )
        scores = []
        # Match the serving head's readout partition and rounding boundaries.
        for start in range(0, count, 128):
            end = min(start + 128, count)
            state, q = memory[start:end], query[start:end]
            memory_keys = self._norm(
                self._project(state, "memory.key").reshape(
                    -1, c.num_heads, c.head_size
                ),
                "attention.key_norm",
            )
            memory_values = self._project(state, "memory.value").reshape(
                -1, c.num_heads, c.head_size
            )
            memory_logits = (q.float() * memory_keys.float()).sum(dim=-1) / math.sqrt(
                c.head_size
            )
            memory_logits = (
                memory_logits
                + (positions[start:end] + 1)
                .clamp_max(c.window_size)
                .float()
                .log()[:, None]
            )
            memory_logits = memory_logits + self.weights["memory.boost"]
            memory_logits.masked_fill_(
                positions[start:end, None] < c.window_size, -torch.inf
            )
            normalizer = torch.logaddexp(lse[start:end], memory_logits)
            merged = (lse[start:end] - normalizer).exp()[..., None] * local[
                start:end
            ].float()
            merged += (memory_logits - normalizer).exp()[
                ..., None
            ] * memory_values.float()
            context = merged.to(self.dtype)
            gates = torch.sigmoid(
                gate[start:end].float() + self.weights["attention.gate_bias"][:, None]
            )
            gated = (
                (context * gates)
                .to(self.dtype)
                .reshape(end - start, c.num_heads * c.head_size)
            )
            output = self._norm(
                self._project(gated, "attention.output"), "attention.output_norm"
            )
            scores.append(
                F.linear(
                    F.gelu(output.float()),
                    self.weights["readout.weight"],
                    self.weights["readout.bias"],
                )
            )
        return ScoreResult(
            torch.cat(scores),
            {"features": features, "keys": keys, "values": values, "memory": memory},
        )


class CovarianceScorer:
    """Cumulative centered cross-covariance scorer over projected [u, v] pairs."""

    history_window = 1

    def __init__(self, checkpoint, device="cpu"):
        self.projector = FeatureProjector(checkpoint, device)
        self.checkpoint, self.config = self.projector.checkpoint, self.projector.config
        if self.config.architecture != "covariance":
            raise ValueError("Expected a covariance checkpoint")
        self.compatibility_id = self.projector.compatibility_id
        self.dtype = self.projector.dtype
        self.readout_weight = self.checkpoint.weights["aggregation.readout"].to(
            self.projector.device
        )
        # Tensors report the resolved device ("cuda:0" for "cuda", "cpu" for "cpu:0").
        self.device = self.readout_weight.device
        self.readout_bias = self.checkpoint.weights["aggregation.bias"].to(self.device)
        rank = self.config.rank
        # FP64: the sums never decay and every stored row is a restart point,
        # so FP32 rounding would accumulate at each scoring-call boundary.
        self.state_shapes = {
            "sum_u": ((rank,), torch.float64),
            "sum_v": ((rank,), torch.float64),
            "sum_uv": ((rank, rank), torch.float64),
        }
        self.outputs = [
            {"name": output.name, "score_type": output.score_type}
            for output in self.config.outputs
        ]

    def empty_history(self):
        rank = self.config.rank
        return CovarianceHistory(
            0,
            torch.zeros(rank, device=self.device, dtype=torch.float64),
            torch.zeros(rank, device=self.device, dtype=torch.float64),
            torch.zeros((rank, rank), device=self.device, dtype=torch.float64),
        )

    def restore_history(self, position, rows):
        count = min(position, self.history_window)
        if position < 0 or rows.keys() != self.state_shapes.keys():
            raise ValueError("Covariance history has invalid position or state names")
        for name, (shape, dtype) in self.state_shapes.items():
            value = rows[name]
            if (
                value.shape != (count, *shape)
                or value.dtype != dtype
                or value.device != self.device
            ):
                raise ValueError(f"Invalid history tensor {name!r}")
        if not position:
            return self.empty_history()
        return CovarianceHistory(
            position, rows["sum_u"][-1], rows["sum_v"][-1], rows["sum_uv"][-1]
        )

    def history_after(self, history, result):
        if not result.scores.shape[0]:
            return history
        return CovarianceHistory(
            history.position + result.scores.shape[0],
            result.state_rows["sum_u"][-1].clone(),
            result.state_rows["sum_v"][-1].clone(),
            result.state_rows["sum_uv"][-1].clone(),
        )

    @torch.no_grad()
    def score_features(self, features, history=None):
        if (
            features.ndim != 2
            or features.shape[1] != 2 * self.config.rank
            or features.dtype != self.dtype
            or features.device != self.device
        ):
            raise ValueError("Covariance features do not match the checkpoint layout")
        history = self.empty_history() if history is None else history
        rank = self.config.rank
        if (
            history.position < 0
            or history.sum_u.shape != (rank,)
            or history.sum_v.shape != (rank,)
            or history.sum_uv.shape != (rank, rank)
            or history.sum_u.dtype != torch.float64
            or history.sum_v.dtype != torch.float64
            or history.sum_uv.dtype != torch.float64
            or history.sum_u.device != self.device
            or history.sum_v.device != self.device
            or history.sum_uv.device != self.device
        ):
            raise ValueError(
                "Covariance history does not match its position and layout"
            )
        with torch.autocast(features.device.type, enabled=False):
            scores, sum_u, sum_v, sum_uv = covariance_scores(
                features,
                readout_weight=self.readout_weight,
                readout_bias=self.readout_bias,
                position=history.position,
                sum_u=history.sum_u,
                sum_v=history.sum_v,
                sum_uv=history.sum_uv,
            )
        return ScoreResult(scores, {"sum_u": sum_u, "sum_v": sum_v, "sum_uv": sum_uv})

    def score(self, hidden, history=None):
        return self.score_features(self.projector.project(hidden), history)

    def score_batch(self, features, histories):
        if len(features) != len(histories):
            raise ValueError("One history is required per feature sequence")
        return [
            self.score_features(value, history)
            for value, history in zip(features, histories, strict=True)
        ]


def build_scorer(checkpoint, device="cpu"):
    loaded = (
        checkpoint
        if isinstance(checkpoint, LoadedCheckpoint)
        else load_checkpoint(checkpoint)
    )
    cls = {
        "linear": StatelessScorer,
        "mlp": StatelessScorer,
        "covariance": CovarianceScorer,
        "mingru": MinGRUScorer,
        "local_attention_mingru": LocalAttentionScorer,
    }[loaded.config.architecture]
    return cls(loaded, device)
