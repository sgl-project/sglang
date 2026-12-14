from typing import List, Tuple

import torch
import torch.nn.functional as F


class FusedKDAForwardHelper:
    def __init__(self, attns: List[torch.nn.Module]) -> None:
        first = attns[0]
        self.num_layers = len(attns)
        self.qkv_size = first.split_sizes[0]
        self.f_a_end = self.qkv_size + first.head_dim
        in_proj_rows, f_b_weights = [], []
        for attn in attns:
            if attn.use_full_rank_gate:
                qkv = attn.fused_qkvg_proj.weight[: self.qkv_size]
                f_a, b = attn.f_a_proj.weight, attn.b_proj.weight
                f_b = attn.f_b_proj.weight
            else:
                weight = attn.fused_qkvbfg_a_proj.weight
                b_end = self.qkv_size + attn.split_sizes[1]
                qkv, b = weight[: self.qkv_size], weight[self.qkv_size : b_end]
                f_a = weight[b_end : b_end + attn.head_dim]
                f_b = attn.fused_fg_b_proj.weight[0]
            in_proj_rows.append(torch.cat([qkv, f_a, b]))
            f_b_weights.append(f_b)
        self.in_proj_weight = torch.cat(in_proj_rows)
        self.f_b_weight = torch.stack(f_b_weights).transpose(1, 2)

    def project(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        blocks = (
            F.linear(hidden_states, self.in_proj_weight)
            .view(hidden_states.shape[0], self.num_layers, -1)
            .transpose(0, 1)
        )
        forget_gate = torch.bmm(
            blocks[..., self.qkv_size : self.f_a_end], self.f_b_weight
        )
        return blocks[..., : self.qkv_size], forget_gate, blocks[..., self.f_a_end :]
