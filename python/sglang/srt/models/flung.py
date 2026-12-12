# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""FLUNG (black-forest-labs/flung-8b): a text flow model served by the FlungSDE sampler.

Every forward conditions on one noise level per request. A context pass (EXTEND)
encodes committed tokens at noise level 0 and keeps their KV; a denoising pass
(DLLM_EXTEND) runs one 128-token canvas per request in embedding space and its KV
is discarded by the scheduler.
"""

import logging
import math
from typing import Iterable, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.flung import FlungConfig
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_exec, get_parallel, get_server_args

logger = logging.getLogger(__name__)

BLOCK_SIZE = 128
NORM_EPS = 1e-6
SINUSOID_MAX_PERIOD = 10000.0


def _layer_norm(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), eps=NORM_EPS)


def _modulate(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return ((1 + scale) * _layer_norm(x) + shift).to(x.dtype)


def _sinusoid(noise_levels: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(SINUSOID_MAX_PERIOD)
        * torch.arange(half, device=noise_levels.device)
        / half
    )
    angles = noise_levels.float().unsqueeze(-1) * freqs
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


class FlungTimeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_size: int, prefix: str = ""):
        super().__init__()
        self.in_layer = ReplicatedLinear(
            in_dim, hidden_size, bias=True, prefix=add_prefix("in_layer", prefix)
        )
        self.out_layer = ReplicatedLinear(
            hidden_size,
            hidden_size,
            bias=True,
            prefix=add_prefix("out_layer", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.in_layer(x)
        x, _ = self.out_layer(F.silu(x))
        return x


class FlungTimeEmbedding(nn.Module):
    def __init__(self, config: FlungConfig, prefix: str = ""):
        super().__init__()
        self.dim = config.time_embed_dim
        self.mlp = FlungTimeMLP(
            config.time_embed_dim, config.hidden_size, prefix=add_prefix("mlp", prefix)
        )

    def forward(self, noise_levels: torch.Tensor) -> torch.Tensor:
        dtype = self.mlp.in_layer.weight.dtype
        return self.mlp(_sinusoid(noise_levels, self.dim).to(dtype))


class FlungModulation(nn.Module):
    def __init__(self, hidden_size: int, prefix: str = ""):
        super().__init__()
        self.lin = ReplicatedLinear(
            hidden_size, 3 * hidden_size, bias=False, prefix=add_prefix("lin", prefix)
        )

    def forward(self, conditioning: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        out, _ = self.lin(F.silu(conditioning))
        shift, scale, gate = out.unsqueeze(1).chunk(3, dim=-1)
        return shift, scale, gate


class FlungHeadRMSNorm(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rrms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS)
        # The reference rounds to the activation dtype before the weight multiply.
        return (x_fp32 * rrms).to(x.dtype) * self.scale


class FlungQKNorm(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.query_norm = FlungHeadRMSNorm(head_dim)
        self.key_norm = FlungHeadRMSNorm(head_dim)


class FlungAttention(nn.Module):
    def __init__(
        self,
        config: FlungConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.qkv = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.num_heads,
            self.num_heads,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("qkv", prefix),
        )
        self.norm = FlungQKNorm(self.head_dim)
        self.proj = RowParallelLinear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("proj", prefix),
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            base=config.rope_theta,
            is_neox_style=False,
        )
        # Context passes get their block-causal mask from FlungModel; denoising
        # passes are bidirectional over the canvas and its context.
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_heads,
            layer_id=layer_id,
            attn_type=AttentionType.ENCODER_ONLY,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        qkv, _ = self.qkv(hidden_states)
        q, k, v = qkv.view(-1, 3, self.num_heads, self.head_dim).unbind(dim=1)
        q = self.norm.query_norm(q).flatten(1)
        k = self.norm.key_norm(k).flatten(1)
        q, k = self.rotary_emb(positions, q, k)
        out = self.attn(q, k, v.flatten(1), forward_batch)
        out, _ = self.proj(out)
        return out


class FlungMLP(nn.Module):
    def __init__(
        self,
        config: FlungConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(self.act_fn(gate_up))
        return out


class FlungBlock(nn.Module):
    def __init__(
        self,
        config: FlungConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.mod1 = FlungModulation(
            config.hidden_size, prefix=add_prefix("mod1", prefix)
        )
        self.mod2 = FlungModulation(
            config.hidden_size, prefix=add_prefix("mod2", prefix)
        )
        self.attn = FlungAttention(
            config,
            layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.mlp = FlungMLP(
            config, quant_config=quant_config, prefix=add_prefix("mlp", prefix)
        )

    def modulation(self, conditioning: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        return (*self.mod1(conditioning), *self.mod2(conditioning))

    def forward(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
        modulation: Tuple[torch.Tensor, ...],
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = modulation
        groups, rows, hidden_size = x.shape
        h = _modulate(x, shift1, scale1).view(-1, hidden_size)
        attn_out = self.attn(positions, h, forward_batch)
        x = x + gate1 * attn_out.view(groups, rows, hidden_size)
        h = _modulate(x, shift2, scale2).view(-1, hidden_size)
        x = x + gate2 * self.mlp(h).view(groups, rows, hidden_size)
        return x


class FlungOutputHead(nn.Module):
    def __init__(self, config: FlungConfig, prefix: str = ""):
        super().__init__()
        self.proj = ReplicatedLinear(
            config.hidden_size,
            config.vocab_size,
            bias=True,
            prefix=add_prefix("proj", prefix),
        )

    def forward(self, h: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        logits, _ = self.proj(_layer_norm(h).to(dtype))
        return logits


class FlungModel(nn.Module):
    _direct_weight_update_error = (
        "load_format='direct' does not refresh FLUNG's normalized embedding "
        "table and context modulation; update weights with the default load "
        "format."
    )

    def __init__(
        self,
        config: FlungConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if get_exec().dllm.dllm_algorithm != "FlungSDE":
            raise ValueError("FLUNG is served with --dllm-algorithm FlungSDE")
        if get_parallel().tp_size != 1:
            raise ValueError("FLUNG supports tensor parallel size 1 only")
        unsupported = [
            name
            for name, value, expected in (
                ("rep_mode", config.rep_mode, "embedding"),
                ("embed_rep_dim", config.embed_rep_dim, config.hidden_size),
                ("input_norm", config.input_norm, "none"),
                ("self_conditioning", config.self_conditioning, True),
                ("flow_map", config.flow_map, True),
                ("mlp_type", config.mlp_type, "swiglu"),
                ("linear_bias", config.linear_bias, False),
            )
            if value != expected
        ]
        if unsupported:
            raise ValueError(f"Unsupported FLUNG config fields: {unsupported}")

        self.config = config
        self.quant_config = quant_config
        self.embed_scale = config.embed_scale
        self.embed_table = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_table", prefix),
        )
        self.self_cond_proj = ReplicatedLinear(
            2 * config.hidden_size,
            config.hidden_size,
            bias=True,
            prefix=add_prefix("self_cond_proj", prefix),
        )
        self.time_embed = FlungTimeEmbedding(
            config, prefix=add_prefix("time_embed", prefix)
        )
        self.ref_time_embed = FlungTimeEmbedding(
            config, prefix=add_prefix("ref_time_embed", prefix)
        )
        self.blocks = nn.ModuleList(
            [
                FlungBlock(
                    config,
                    layer_id,
                    quant_config=quant_config,
                    prefix=add_prefix(f"blocks.{layer_id}", prefix),
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        self.output_head = FlungOutputHead(
            config, prefix=add_prefix("output_head", prefix)
        )
        # Inputs of the next denoising forward, written in place by FlungSDE so
        # that a captured CUDA graph reads them: each request's noise level and
        # reference noise level, and each canvas row's previous clean estimate.
        # The dLLM request cap also bounds the captured batch sizes.
        max_requests = DllmConfig.from_server_args(
            get_server_args()
        ).max_running_requests
        self.noise_levels = torch.zeros(max_requests, 2, dtype=torch.float32)
        self.self_cond_hints = torch.zeros(
            max_requests * BLOCK_SIZE,
            config.hidden_size,
            dtype=self.embed_table.weight.dtype,
        )
        self._normalized_embed_table: Optional[torch.Tensor] = None
        self._context_modulation: Optional[List[Tuple[torch.Tensor, ...]]] = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_table

    def normalized_embed_table(self) -> torch.Tensor:
        if self._normalized_embed_table is None:
            weight = self.embed_table.weight[: self.config.vocab_size]
            self._normalized_embed_table = F.normalize(weight.float(), dim=-1).to(
                weight.dtype
            )
        return self._normalized_embed_table

    def clean_state(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.embed_table(input_ids)
        return (F.normalize(embeds.float(), dim=-1) * self.embed_scale).to(embeds.dtype)

    def expected_state(self, probs: torch.Tensor) -> torch.Tensor:
        table = self.normalized_embed_table()
        return (probs.to(table.dtype) @ table) * self.embed_scale

    def _conditioning(
        self, noise_levels: torch.Tensor, ref_noise_levels: torch.Tensor
    ) -> torch.Tensor:
        conditioning = self.time_embed(noise_levels)
        uses_ref = (noise_levels != 0).unsqueeze(-1).to(conditioning.dtype)
        return conditioning + self.ref_time_embed(ref_noise_levels) * uses_ref

    def _context_modulations(
        self, device: torch.device
    ) -> List[Tuple[torch.Tensor, ...]]:
        if self._context_modulation is None:
            conditioning = self.time_embed(torch.zeros(1, device=device))
            self._context_modulation = [
                block.modulation(conditioning) for block in self.blocks
            ]
        return self._context_modulation

    @staticmethod
    def _set_block_causal_mask(forward_batch: ForwardBatch) -> None:
        extend_lens = forward_batch.extend_seq_lens_cpu
        prefix_lens = forward_batch.extend_prefix_lens_cpu
        if extend_lens is None or prefix_lens is None:
            extend_lens = forward_batch.extend_seq_lens.tolist()
            prefix_lens = forward_batch.extend_prefix_lens.tolist()
        if max(extend_lens) <= BLOCK_SIZE:
            return
        backend = get_attn_backend().resolve(ForwardMode.EXTEND)
        if not isinstance(backend, TritonAttnBackend):
            raise RuntimeError("FLUNG context encoding requires the triton backend")

        # The 128-token grid ends at each extend's last token, so the reply
        # starts on it. Blocks see themselves and every earlier block.
        device = forward_batch.input_ids.device
        masks = []
        mask_indptr = [0]
        for extend_len, prefix_len in zip(extend_lens, prefix_lens):
            block_from_end = (
                extend_len - 1 - torch.arange(extend_len, device=device)
            ) // BLOCK_SIZE
            extend_mask = block_from_end[None, :] >= block_from_end[:, None]
            prefix_mask = torch.ones(
                extend_len, prefix_len, dtype=torch.bool, device=device
            )
            masks.append(torch.cat([prefix_mask, extend_mask], dim=1).flatten())
            mask_indptr.append(mask_indptr[-1] + extend_len * (prefix_len + extend_len))
        backend.forward_metadata.custom_mask = torch.cat(masks)
        backend.forward_metadata.mask_indptr = torch.tensor(
            mask_indptr, dtype=torch.int64, device=device
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Optional[LogitsProcessorOutput]:
        is_denoising = forward_batch.forward_mode.is_dllm_extend()
        if is_denoising:
            x_t = input_embeds
            self_cond = self.self_cond_hints[: x_t.shape[0]]
            num_requests = x_t.shape[0] // BLOCK_SIZE
            noise_levels = self.noise_levels[:num_requests]
            conditioning = self._conditioning(noise_levels[:, 0], noise_levels[:, 1])
            modulations = [block.modulation(conditioning) for block in self.blocks]
            groups = num_requests
        else:
            x_t = self_cond = self.clean_state(input_ids)
            self._set_block_causal_mask(forward_batch)
            modulations = self._context_modulations(input_ids.device)
            groups = 1

        h, _ = self.self_cond_proj(torch.cat([x_t, self_cond], dim=-1))
        h = h.view(groups, -1, h.shape[-1])
        for block, modulation in zip(self.blocks, modulations):
            h = block(positions, h, modulation, forward_batch)
        if not is_denoising:
            # Context passes only write KV; their logits are unused.
            return None

        # LogitsProcessor's unquantized head path does not add a head bias.
        logits = self.output_head(_layer_norm(h).view(-1, h.shape[-1]), h.dtype)
        return LogitsProcessorOutput(next_token_logits=None, full_logits=logits)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()
        for name, loaded_weight in weights:
            # The flow-velocity head feeds only the sampler's Euler branch, which
            # needs a noise level at or below 0.001; the grid ends at 0.01.
            if name.startswith("flow_velocity_head."):
                continue
            if ".attn.qkv." in name:
                param = params_dict[name]
                for shard_id, shard in zip("qkv", loaded_weight.chunk(3, dim=0)):
                    param.weight_loader(param, shard, shard_id)
            elif ".mlp.0." in name:
                name = name.replace(".mlp.0.", ".mlp.gate_up_proj.")
                param = params_dict[name]
                for shard_id, shard in enumerate(loaded_weight.chunk(2, dim=0)):
                    param.weight_loader(param, shard, shard_id)
            else:
                name = name.replace(".mlp.2.", ".mlp.down_proj.")
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)

        unloaded = params_dict.keys() - loaded_params
        if unloaded:
            logger.warning(
                "Some weights were not initialized from checkpoint: %s",
                sorted(unloaded),
            )
        self._normalized_embed_table = None
        self._context_modulation = None
        return loaded_params


EntryClass = FlungModel
