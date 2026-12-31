# SPDX-License-Identifier: Apache-2.0
"""Online risk and error calibration for Cache-DiT."""

import torch
import torch.distributed as dist

# Limit each FP32 temporary to 32 MiB without flattening strided video tensors.
_CHUNK_ELEMENTS = (32 << 20) // 4


def _residual_sum(x: torch.Tensor, other: torch.Tensor | None = None, *, squared=False):
    if x.numel() <= _CHUNK_ELEMENTS:
        values = x.float()
        if other is not None:
            values = values - other.float()
        return (values.square() if squared else values.abs()).sum()

    dim = max(range(x.ndim), key=x.size)
    step = max(1, _CHUNK_ELEMENTS // (x.numel() // x.size(dim)))
    total = x.new_zeros((), dtype=torch.float32)
    for start in range(0, x.size(dim), step):
        size = min(step, x.size(dim) - start)
        part = other.narrow(dim, start, size) if other is not None else None
        total += _residual_sum(x.narrow(dim, start, size), part, squared=squared)
    return total


class AdaptiveRDT:
    def __init__(self, initial_rdt: float):
        self.initial_rdt = initial_rdt
        self.eps = 1e-9
        self.ema_lambda = 0.9
        self.tp_sp_group = None
        self.reset()

    def capture_input(self, module, args, output):
        # The previous snapshot stays immutable until the next forward.
        prev_x, self.current_x = self.current_x, output.detach().clone()
        if (
            prev_x is not None
            and self.current_g is not None
            and self.current_scale is not None
        ):
            self.delta_x = self.global_mean_abs(prev_x, self.current_x)
            self.B += (self.current_g * self.delta_x) / (self.current_scale + self.eps)

    def capture_output(self, module, args, output):
        self.current_y = output.detach().clone()
        if self.anchor_x is not None and self.anchor_y is not None:
            dy = self.global_mean_abs(self.current_y, self.anchor_y)
            dx = self.global_mean_abs(self.current_x, self.anchor_x)
            self.current_g = dy / (dx + self.eps)

        self.current_scale = self.global_mean_abs(self.current_y)
        self.anchor_y = self.current_y
        self.anchor_x = self.current_x
        self.last_B = self.B
        self.B = 0

    def global_mean_abs(self, tensor, other=None):
        total = _residual_sum(tensor, other)
        if self.tp_sp_group is None:
            return total / tensor.numel()
        # Shards can have different lengths. Reduce the sum and count together.
        stats = self.global_sum(
            torch.stack((total, total.new_full((), tensor.numel())))
        )
        return stats[0] / stats[1]

    def global_sum(self, tensor):
        if self.tp_sp_group is not None:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self.tp_sp_group)
        return tensor

    def observe_prediction(self, r_hat, buffer):
        if r_hat is None or not torch.is_tensor(self.last_B):
            return
        assert r_hat.shape == buffer.shape == self.current_y.shape

        error, norm_y = self.global_sum(
            torch.stack(
                (
                    _residual_sum(r_hat, buffer, squared=True),
                    _residual_sum(self.current_y, squared=True),
                )
            )
        ).unbind()
        self.current_error = error / (norm_y + self.eps)

        self.ratio = torch.where(
            self.last_B > self.eps,
            self.current_error / (self.last_B + self.eps),
            torch.full_like(self.last_B, float("nan")),
        )
        if self.ema_ratio is None:
            self.ema_ratio = (
                self.ema_lambda * torch.ones_like(self.ratio)
                + (1 - self.ema_lambda) * self.ratio
            )
        else:
            average = (
                self.ema_lambda * self.ema_ratio + (1 - self.ema_lambda) * self.ratio
            )
            average = torch.where(torch.isfinite(self.ema_ratio), average, self.ratio)
            self.ema_ratio = torch.where(
                torch.isfinite(self.ratio), average, self.ema_ratio
            )

        desired_rdt = (self.initial_rdt / (self.ema_ratio + self.eps)).clamp(
            min=0.01, max=1.0
        )
        self.rdt = torch.where(
            torch.isfinite(self.ema_ratio),
            desired_rdt,
            torch.full_like(self.ema_ratio, self.initial_rdt),
        )

    def reset(self):
        self.current_x = None
        self.delta_x = None
        self.current_y = None
        self.anchor_x = None
        self.anchor_y = None
        self.current_g = None
        self.current_scale = None
        self.B = 0
        self.last_B = None
        self.current_error = None
        self.ratio = None
        self.ema_ratio = None
        self.rdt = self.initial_rdt
