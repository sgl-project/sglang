from abc import ABC, abstractmethod
from typing import Tuple

import torch

from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode


class BaseMatmul(ABC):
    @abstractmethod
    def forward(
        self,
        layer: torch.nn.Module,
        weight_prefix: str,
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        output_dtype: torch.dtype,
        group_list_type: int,
        transposed: bool,
        **scale_args,
    ) -> torch.Tensor:
        pass


class GroupedMatmul(BaseMatmul):
    def forward(
        self,
        layer: torch.nn.Module,
        weight_prefix: str,
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        output_dtype: torch.dtype,
        group_list_type: int,
        transposed: bool,
        **scale_args,
    ) -> torch.Tensor:
        # Access the weight attribute directly from the layer
        weight = getattr(layer, f"{weight_prefix}_weight", None)
        if weight is None:
            raise AttributeError(
                f"Weight attribute '{weight_prefix}_weight' not found in layer"
            )
        # A2 accepts at most 1024 groups per call. Mobius has 2560 experts.
        limit = 1024
        if (
            expert_tokens.numel() > limit
            and weight.dtype == torch.bfloat16
            and not scale_args
            and group_list_type in (0, 1)
            and not get_is_capture_mode()
        ):
            # Routing sorts rows by expert. Read all block boundaries in one
            # host transfer and rebase the cumulative offsets for each call.
            ends = expert_tokens.cumsum(0) if group_list_type == 1 else expert_tokens
            boundaries = ends[limit - 1 :: limit].tolist()
            if ends.numel() % limit:
                boundaries.append(hidden_states.shape[0])
            outputs = []
            start = 0
            for i, end in enumerate(boundaries):
                if end == start:
                    continue
                block = slice(i * limit, (i + 1) * limit)
                w = weight[block]
                outputs.append(
                    torch.ops.npu.npu_grouped_matmul(
                        x=[hidden_states[start:end]],
                        weight=[w if transposed else w.transpose(1, 2)],
                        split_item=2,
                        group_list_type=0,
                        group_type=0,
                        group_list=ends[block] - start,
                        output_dtype=output_dtype,
                    )[0]
                )
                start = end
            if not outputs:
                return hidden_states.new_empty(
                    (0, weight.shape[2 if transposed else 1]), dtype=output_dtype
                )
            return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        return torch.ops.npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=[weight] if transposed else [weight.transpose(1, 2)],
            **scale_args,
            split_item=2,
            group_list_type=group_list_type,
            group_type=0,
            group_list=expert_tokens,
            output_dtype=output_dtype,
        )[0]


class GroupedMatmulSwigluQuant(BaseMatmul):
    """Grouped matmul with swiglu and requantisation fused into one kernel.

    Used for the gate/up projection (gmm1) of block-scaled MoE: the kernel emits
    activations already quantised for the following down projection, so the
    caller has no separate activation step. Unlike ``GroupedMatmul`` it returns
    ``(quantized_activations, block_scale)`` instead of a single tensor, and it
    takes no ``output_dtype`` — the output dtype is set through ``quant_dtype``
    in ``scale_args``.
    """

    def forward(
        self,
        layer: torch.nn.Module,
        weight_prefix: str,
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        output_dtype: torch.dtype = None,
        group_list_type: int = 1,
        transposed: bool = True,
        **scale_args,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        weight = getattr(layer, f"{weight_prefix}_weight", None)
        if weight is None:
            raise AttributeError(
                f"Weight attribute '{weight_prefix}_weight' not found in layer"
            )
        # This op wants a cumulative group_list while the plain grouped matmul
        # keeps the COUNT form the dispatcher produces (group_list_type=1). The
        # asymmetry is intentional.
        group_list = expert_tokens.cumsum(0) if group_list_type == 1 else expert_tokens
        return torch.ops.npu.npu_grouped_matmul_swiglu_quant_v2(
            x=hidden_states,
            weight=[weight] if transposed else [weight.transpose(1, 2)],
            group_list=group_list,
            **scale_args,
        )
