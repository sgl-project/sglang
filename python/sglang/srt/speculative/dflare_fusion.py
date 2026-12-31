"""Token-adaptive variant of the cross-layer fusion in arXiv:2606.02091.

Each row of gate_weight scores one target layer at every token. The resulting
context is shared by the draft layers, unlike the static per-draft-layer
coefficients in Eq. (3).
"""

import torch
from torch import nn


class DFlareFusion(nn.Module):
    def __init__(self, *, num_layers: int, hidden_size: int):
        super().__init__()
        self.gate_weight = nn.Parameter(
            torch.empty(num_layers, hidden_size), requires_grad=False
        )

    def layer_weights(self, features: torch.Tensor) -> torch.Tensor:
        # Keep the dot products in FP32: FP16 can overflow before softmax.
        layers = features.transpose(0, 1)
        gates = self.gate_weight.unsqueeze(-1)
        if features.is_cuda and features.dtype in (torch.float16, torch.bfloat16):
            logits = torch.bmm(layers, gates, out_dtype=torch.float32)
        else:
            logits = torch.bmm(layers.float(), gates.float())
        return logits.squeeze(-1).transpose(0, 1).softmax(dim=-1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Fuse [tokens, layers * hidden] or [tokens, layers, hidden] in capture order."""
        layers, hidden = self.gate_weight.shape
        if features.ndim == 2 and features.shape[1] == layers * hidden:
            features = features.unflatten(1, (layers, hidden))
        elif features.ndim != 3 or features.shape[1:] != (layers, hidden):
            raise ValueError(
                f"DFlare expected [T, {layers * hidden}] or [T, {layers}, {hidden}], "
                f"got {tuple(features.shape)}."
            )
        weights = self.layer_weights(features).to(features.dtype)
        return torch.bmm(weights.unsqueeze(1), features).squeeze(1)
