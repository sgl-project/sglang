"""Ling position encoding shared by attention and sparse indexer adapters."""

import torch


def build_ling_rotary(*, rope_scaling=None, **kwargs):
    from sglang.srt.configs.ling import prepare_ling_rope_scaling
    from sglang.srt.layers.rotary_embedding import get_rope

    return get_rope(rope_scaling=prepare_ling_rope_scaling(rope_scaling), **kwargs)


class LingCSARotary(torch.nn.Module):
    """Deinterleave checkpoint pairs before NeoX rotation and FP8 projection."""

    def __init__(self, rotary_emb, rotary_dim: int, input_layout: str):
        super().__init__()
        self.rotary_emb = rotary_emb
        self.rotary_dim = rotary_dim
        self.input_layout = input_layout

    def forward(self, x, positions, *, query):
        rotary = x[..., : self.rotary_dim]
        if self.input_layout == "interleaved":
            rotary = rotary.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
        else:
            # Existing kernels can update inputs in place.
            rotary = rotary.clone(memory_format=torch.contiguous_format)
        shape = rotary.shape
        rotary = rotary.reshape(x.shape[0], -1)
        dummy = torch.empty_like(rotary)
        if query:
            rotated, _ = self.rotary_emb(positions, rotary, dummy)
        else:
            _, rotated = self.rotary_emb(positions, dummy, rotary)
        return torch.cat((rotated.reshape(shape), x[..., self.rotary_dim :]), dim=-1)
