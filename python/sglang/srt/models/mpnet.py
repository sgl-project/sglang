# SPDX-License-Identifier: Apache-2.0
"""MPNet sentence embeddings with packed bidirectional attention."""

import torch
import triton
import triton.language as tl
from torch import nn
from transformers.models.mpnet.modeling_mpnet import MPNetEmbeddings, MPNetEncoder

from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.bert import BertLayer
from sglang.srt.runtime_context import get_parallel


def packed_position_ids(input_ids, positions, padding_idx):
    # Scheduler positions restart at zero for every complete encoder request.
    nonpad = input_ids.ne(padding_idx)
    count = nonpad.long().cumsum(0)
    start = torch.arange(input_ids.numel(), device=input_ids.device) - positions
    return (count - (count - nonpad.long())[start]) * nonpad + padding_idx


def relative_bias_table(weight):
    # MPNet saturates both tails at distance 128. Share this compact lookup
    # across every layer and request, instead of materializing [B,H,S,S].
    offsets = torch.arange(-128, 129, device=weight.device)
    buckets = MPNetEncoder.relative_position_bucket(offsets)
    return weight[buckets].T.contiguous()


@triton.jit
def _mpnet_score_mod(
    qk, q_pos, kv_pos, q_idx, head, mask, bias, stride_t, stride_h, width
):
    radius = width // 2
    offset = tl.minimum(tl.maximum(kv_pos - q_pos, -radius), radius)
    return qk + tl.load(bias + head * stride_h + radius + offset, mask=mask, other=0.0)


class MPNetLayer(BertLayer):
    def forward(self, states, forward_batch, bias):
        attn = self.attention.self_attn
        qkv, _ = attn.qkv_proj(states)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        attended = attn.attn(
            q,
            k,
            v,
            forward_batch,
            score_mod=_mpnet_score_mod,
            aux_tensors=[bias],
            use_ieee_dot=q.dtype == torch.float32,
        )
        states = self.attention.output(attended, states)
        return self.output(self.intermediate(states), states)


class MPNetModel(nn.Module):
    def __init__(self, *, config, quant_config=None, prefix=""):
        super().__init__()
        self.embeddings = MPNetEmbeddings(config)
        self.layers = nn.ModuleList(
            MPNetLayer(
                config, i, quant_config, add_prefix(f"encoder.layer.{i}", prefix)
            )
            for i in range(config.num_hidden_layers)
        )
        self.pooler = Pooler(
            PoolingType[config.mpnet_pooling_type], normalize=config.mpnet_normalize
        )
        heads = config.num_attention_heads // get_parallel().tp_size
        self.register_buffer("bias_table", torch.empty(1, heads, 257))

    @torch.no_grad()
    def forward(
        self, input_ids, positions, forward_batch, input_embeds=None, get_embedding=True
    ):
        if input_embeds is None:
            pos = packed_position_ids(input_ids, positions, self.embeddings.padding_idx)
        else:
            pos = positions + self.embeddings.padding_idx + 1
        states = self.embeddings(
            input_ids=input_ids.unsqueeze(0) if input_embeds is None else None,
            inputs_embeds=input_embeds.unsqueeze(0)
            if input_embeds is not None
            else None,
            position_ids=pos.unsqueeze(0),
        ).squeeze(0)
        for layer in self.layers:
            states = layer(states, forward_batch, self.bias_table)
        return self.pooler(states, forward_batch)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        for name, weight in weights:
            name = name.removeprefix("mpnet.")
            if name == "encoder.relative_attention_bias.weight":
                local = weight.chunk(get_parallel().tp_size, dim=1)[
                    get_parallel().tp_rank
                ]
                self.bias_table.copy_(relative_bias_table(local).unsqueeze(0))
                continue
            if (
                name.startswith(("lm_head.", "pooler."))
                or name == "embeddings.position_ids"
            ):
                continue
            name = name.replace("encoder.layer.", "layers.")
            name = name.replace(".attention.attn.o.", ".attention.output.dense.")
            name = name.replace(".attention.LayerNorm.", ".attention.output.LayerNorm.")
            if ".attention.attn." in name:
                prefix, suffix = name.split(".attention.attn.")
                shard, kind = suffix.split(".")
                param = params[f"{prefix}.attention.self_attn.qkv_proj.{kind}"]
                param.weight_loader(param, weight, shard)
            else:
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)


EntryClass = MPNetModel
