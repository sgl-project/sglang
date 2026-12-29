"""Fused loop entry on gfx950."""

import torch

from sglang.kernels.ops.elementwise.glm_loop_region_entry_triton import (
    glm_loop_region_entry,
)


def try_enter_region(layer, hidden_states: torch.Tensor):
    """_enter_region's blend, damp gate and clone as one launch, or None
    when the kernel does not cover the inputs (the eager path then runs)."""

    layout, state = layer.loop_layout, layer.loop_state
    blend = layer.layer_id != layout.first_cycle_start
    in_cycle = layer.layer_id < layout.first_coda_slot
    if blend and (state.cycle_input is None or state.beta is None):
        return None
    out = glm_loop_region_entry(
        hidden_states,
        state.cycle_input if blend else None,
        state.beta if blend else None,
        (
            layer.loop_damp_gates[layout.cycle_index(layer.layer_id)]
            if in_cycle
            else None
        ),
        copy=in_cycle,
    )
    if out is None:
        return None
    blended, beta, copy = out
    if in_cycle:
        state.beta = beta
        state.cycle_input = blended
        return copy
    state.cycle_input = None
    state.beta = None
    return blended
