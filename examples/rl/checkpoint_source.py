# SPDX-License-Identifier: Apache-2.0
"""Materialize FSDP2 parameters and restore HF checkpoint expert names.

Every FSDP rank must iterate this generator in the same order. Only the sending
rank needs to consume each materialized tensor after its all-gather completes.
This is full-tensor all-gather, not M2N or sharded-RDT transfer.
"""

import re


def checkpoint_tensors(model):
    for name, parameter in model.named_parameters():
        tensor = parameter.detach()
        if hasattr(tensor, "full_tensor"):
            tensor = tensor.full_tensor()
        match = re.fullmatch(r"(.*\.experts)\.(gate_up_proj|down_proj)", name)
        if match is None:
            yield name, tensor
            continue
        prefix, kind = match.groups()
        if tensor.ndim != 3:
            raise ValueError(
                f"Unsupported fused expert shape for {name}: {tensor.shape}"
            )
        if kind == "gate_up_proj" and tensor.shape[1] % 2:
            raise ValueError(f"Unequal gate/up rows for {name}")
        for expert in range(tensor.shape[0]):
            if kind == "down_proj":
                yield f"{prefix}.{expert}.down_proj.weight", tensor[expert].contiguous()
            else:
                gate, up = tensor[expert].chunk(2, dim=0)
                yield f"{prefix}.{expert}.gate_proj.weight", gate.contiguous()
                yield f"{prefix}.{expert}.up_proj.weight", up.contiguous()
