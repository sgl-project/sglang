# SPDX-License-Identifier: Apache-2.0
"""Dispatch a planned step with its runtime view, preserving the model signature."""

from __future__ import annotations

import functools
from typing import (
    Any,
    Callable,
    Optional,
)

import msgspec

from sglang.kernels.plugin_kernels.megakernel.spec import (
    BuiltMegakernel,
    Step,
)


class _Dispatch:
    """The installed forward: covered steps run the built megakernel."""

    def __init__(
        self,
        *,
        built: BuiltMegakernel,
        original: Callable,
        binding: Any,
        tensor_entry: Any = None,
        is_capturing: Callable[[], bool] = lambda: False,
    ):
        # MegakernelBinding, or the model-specific binding in _BINDINGS.
        self.built, self.original, self.binding = built, original, binding
        self.tensor_entry = tensor_entry
        self.is_capturing = is_capturing
        # batch size -> the step planned while capturing its decode graphs; plan reads
        # only the mode and rows, so every graph variant of a batch size plans alike
        self.captured: dict[int, Optional[Step]] = {}

    def wrapped(self) -> Callable:
        # Graph runners and supports_pp inspect the original forward's signature.
        @functools.wraps(self.original)
        def forward(input_ids, positions, forward_batch, *args, **kwargs):
            entry = self.tensor_entry
            if entry is None:
                step = self.built.plan(input_ids, forward_batch, *args, **kwargs)
            else:
                step = entry.plan(self.built, input_ids, forward_batch, *args, **kwargs)
            if self.is_capturing():
                self.captured[int(forward_batch.batch_size)] = step
            if step is None:
                return self.original(
                    input_ids, positions, forward_batch, *args, **kwargs
                )
            if entry is not None:
                return entry.forward(
                    self.built,
                    step,
                    input_ids,
                    positions,
                    forward_batch,
                    *args,
                    **kwargs,
                )
            view = (
                self.binding.prefill_view()
                if step.mode == "prefill"
                else self.binding.forward_view(forward_batch)
            )
            out = self.built.forward(
                msgspec.structs.replace(step, view=view),
                self.original,
                input_ids,
                positions,
                forward_batch,
                *args,
                **kwargs,
            )
            if step.mode == "decode" and hasattr(self.binding, "finish_step"):
                self.binding.finish_step(forward_batch)
            return out

        return forward

    def wrapped_body(self, original: Callable) -> Callable:
        # The prefill graph runner inspects the layer module's forward signature.
        @functools.wraps(original)
        def forward(input_ids, positions, forward_batch, *args, **kwargs):
            step = self.built.plan_body(input_ids, forward_batch, *args, **kwargs)
            if step is None:
                return original(input_ids, positions, forward_batch, *args, **kwargs)
            return self.built.forward_body(
                msgspec.structs.replace(step, view=self.binding.prefill_view()),
                original,
                input_ids,
                positions,
                forward_batch,
                *args,
                **kwargs,
            )

        return forward
