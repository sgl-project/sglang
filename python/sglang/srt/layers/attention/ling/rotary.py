"""Ling position encoding shared by attention and sparse indexer adapters."""

import torch


def _uses_mrope(rope_scaling) -> bool:
    return rope_scaling is not None and rope_scaling.get("mrope_section") is not None


def build_ling_rotary(*, rope_scaling=None, **kwargs):
    from sglang.srt.configs.ling import prepare_ling_rope_scaling
    from sglang.srt.layers.rotary_embedding import get_rope

    if _uses_mrope(rope_scaling):
        rope_scaling = prepare_ling_rope_scaling(rope_scaling)
    return get_rope(rope_scaling=rope_scaling, **kwargs)


class LingCSARotary(torch.nn.Module):
    """Source CSA pairing/layout with independently sized query and key axes.

    Native checkpoint weights are never reordered. Interleaved input channels
    are deinterleaved before the NeoX kernel, giving adjacent pairing and
    split-half output *before* Hadamard/FP8. Only the leading rotary slice is
    changed. The independent dummy prevents in-place Q/K kernel aliasing.
    """

    def __init__(self, rotary_emb, rotary_dim: int, input_layout: str):
        super().__init__()
        if input_layout not in ("interleaved", "split_half"):
            raise ValueError(
                f"Unsupported Ling CSA rotary input layout: {input_layout}"
            )
        self.rotary_emb = rotary_emb
        self.rotary_dim = rotary_dim
        self.input_layout = input_layout
        self.output_layout = "split_half"

    @property
    def cos_sin_cache(self):
        return self.rotary_emb.cos_sin_cache

    def _apply_single(self, x, positions, *, query):
        if x.shape[0] != positions.shape[-1]:
            raise ValueError(
                "Ling CSA rotary positions must match the input token axis"
            )
        rotary = x[..., : self.rotary_dim]
        if self.input_layout == "interleaved":
            rotary = rotary.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
        else:
            # Existing kernels can update inputs in place.
            rotary = rotary.contiguous().clone()
        shape = rotary.shape
        rotary = rotary.reshape(x.shape[0], -1)
        dummy = torch.empty_like(rotary)
        if query:
            rotated, _ = self.rotary_emb(positions, rotary, dummy)
        else:
            _, rotated = self.rotary_emb(positions, dummy, rotary)
        return torch.cat((rotated.reshape(shape), x[..., self.rotary_dim :]), dim=-1)

    def apply_query_rotary(self, query, positions):
        return self._apply_single(query, positions, query=True)

    def apply_key_rotary(self, key, positions):
        return self._apply_single(key, positions, query=False)

    def forward(self, positions, query, key):
        # Compatibility for tools that inspect indexer.rotary_emb directly.
        return self.apply_query_rotary(query, positions), self.apply_key_rotary(
            key, positions
        )
