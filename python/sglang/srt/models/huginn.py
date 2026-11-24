# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Inference-only Huginn (Raven) recurrent-depth model.

Huginn is a prelude/core/coda looped transformer: `n_layers_in_prelude` blocks
run once, the `n_layers_in_recurrent_block` core blocks run `mean_recurrence`
times, and `n_layers_in_coda` blocks run once at the end. Every unrolled
recurrence slot owns its own KV, so a core block holds one RadixAttention per
slot and the slot index is `n_prelude + ut * n_core + i`.
`ModelConfig.num_attention_layers` must equal the unrolled total
(`n_prelude + mean_recurrence * n_core + n_coda`, 132 here); keep the two in
sync with the model's recurrence layout.

The recurrence bound is set with `set_draft_depth`, not passed as a forward
kwarg -- see the note in `ouro.py` for why neither ForwardBatch nor kwargs can
carry it. The exit path (`ln_f`, coda, `ln_f`) runs at any depth, which is what
makes a shallow readout comparable to the full-depth one and therefore what lets
this model draft for itself.
"""

import logging
import math
from typing import Iterable, Optional, Tuple

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_device, get_parallel

logger = logging.getLogger(__name__)


def recurrent_depth_max_position(config: PretrainedConfig) -> int:
    """Context length, tolerating both `block_size` and `max_position_embeddings`.

    Each fallback is a literal so nothing is evaluated eagerly: RavenConfig only
    defines `block_size`, and a nested getattr default would raise on it.
    """
    return (
        getattr(config, "block_size", None)
        or getattr(config, "max_position_embeddings", None)
        or 4096
    )


class HuginnMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        # The checkpoint stores a single fused gate/up projection.
        self.gate_up_proj = ColumnParallelLinear(
            hidden_size,
            2 * intermediate_size,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        down, _ = self.down_proj(self.act_fn(gate_up))
        return down


class HuginnAttention(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int = 0,
        kv_slots: Optional[list] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        tp_size = get_parallel().tp_size
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = getattr(
            config, "num_key_value_heads", self.total_num_heads
        )
        # Huginn states head_dim explicitly (96) and it is not hidden/heads
        # rounded, so honour the config when present.
        self.head_dim = getattr(config, "head_dim", hidden_size // self.total_num_heads)
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )

        self.use_qk_bias = bool(getattr(config, "qk_bias", False))
        if self.use_qk_bias:
            # Loaded verbatim from the checkpoint; only tensor-parallel size 1
            # is supported for this model, so no head sharding is applied.
            self.qk_bias = nn.Parameter(
                torch.zeros(2, 1, self.total_num_heads, self.head_dim)
            )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            # RavenConfig spells the context length `block_size` and has no
            # `max_position_embeddings`, so the fallbacks must be lazy -- a
            # getattr default is evaluated eagerly and would raise.
            max_position=recurrent_depth_max_position(config),
            base=getattr(config, "rope_base", 10000),
            is_neox_style=False,
        )

        self.kv_slots = kv_slots or [layer_id]
        self.attn = nn.ModuleList(
            RadixAttention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                layer_id=slot,
                quant_config=quant_config,
                prefix=add_prefix(f"attn.{i}", prefix),
            )
            for i, slot in enumerate(self.kv_slots)
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        slot: int,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.use_qk_bias:
            num_tokens = q.shape[0]
            q_bias, k_bias = self.qk_bias[0], self.qk_bias[1]
            q = (
                q.view(num_tokens, self.total_num_heads, self.head_dim) + q_bias
            ).reshape(num_tokens, self.q_size)
            k = (
                k.view(num_tokens, self.total_num_kv_heads, self.head_dim) + k_bias
            ).reshape(num_tokens, self.kv_size)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn[self.kv_slots.index(slot)](q, k, v, forward_batch)
        output, _ = self.o_proj(attn_output)
        return output


class HuginnBlock(nn.Module):
    """Sandwich block: four norms wrapping attention and the MLP."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int = 0,
        kv_slots: Optional[list] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        eps = getattr(config, "rms_norm_eps", getattr(config, "norm_eps", 1e-6))
        hidden_size = config.hidden_size
        self.norm_1 = RMSNorm(hidden_size, eps=eps)
        self.norm_2 = RMSNorm(hidden_size, eps=eps)
        self.norm_3 = RMSNorm(hidden_size, eps=eps)
        self.norm_4 = RMSNorm(hidden_size, eps=eps)
        self.attn = HuginnAttention(
            config,
            layer_id=layer_id,
            kv_slots=kv_slots,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.mlp = HuginnMLP(
            hidden_size,
            config.intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )

    def forward(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        slot: int,
    ) -> torch.Tensor:
        attn_out = self.attn(positions, self.norm_1(x), forward_batch, slot)
        x = self.norm_2(attn_out + x)
        x = self.norm_4(self.mlp(self.norm_3(x)) + x)
        return x


class HuginnModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        hidden_size = config.hidden_size
        eps = getattr(config, "rms_norm_eps", getattr(config, "norm_eps", 1e-6))
        self.n_prelude = config.n_layers_in_prelude
        self.n_core = config.n_layers_in_recurrent_block
        self.n_coda = config.n_layers_in_coda
        self.total_ut_steps = config.mean_recurrence
        # Embeddings are scaled by sqrt(hidden_size), and the initial latent
        # carries the same scale.
        self.emb_scale = math.sqrt(hidden_size)

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )

        def slots_for_prelude(i: int) -> list:
            return [i]

        def slots_for_core(i: int) -> list:
            return [
                self.n_prelude + ut * self.n_core + i
                for ut in range(self.total_ut_steps)
            ]

        coda_base = self.n_prelude + self.total_ut_steps * self.n_core

        self.prelude = nn.ModuleList(
            HuginnBlock(
                config,
                layer_id=i,
                kv_slots=slots_for_prelude(i),
                quant_config=quant_config,
                prefix=add_prefix(f"prelude.{i}", prefix),
            )
            for i in range(self.n_prelude)
        )
        self.core_block = nn.ModuleList(
            HuginnBlock(
                config,
                layer_id=self.n_prelude + i,
                kv_slots=slots_for_core(i),
                quant_config=quant_config,
                prefix=add_prefix(f"core_block.{i}", prefix),
            )
            for i in range(self.n_core)
        )
        self.coda = nn.ModuleList(
            HuginnBlock(
                config,
                layer_id=coda_base + i,
                kv_slots=[coda_base + i],
                quant_config=quant_config,
                prefix=add_prefix(f"coda.{i}", prefix),
            )
            for i in range(self.n_coda)
        )

        self.adapter = ColumnParallelLinear(
            2 * hidden_size,
            hidden_size,
            bias=bool(getattr(config, "bias", False)),
            gather_output=True,
            quant_config=quant_config,
            prefix=add_prefix("adapter", prefix),
        )
        self.ln_f = RMSNorm(hidden_size, eps=eps)

        self.register_buffer(
            "initial_latents",
            self._build_initial_latents(
                recurrent_depth_max_position(config),
                hidden_size,
                torch.float32,
            ),
            persistent=False,
        )

        # None means full depth; see set_draft_depth.
        self._draft_depth = None

    def set_draft_depth(self, depth: Optional[int]) -> None:
        """Bound the recurrence to ``depth`` iterations, or None for full depth.

        Mutable module state, so only sound while draft and verify forwards are
        issued sequentially on one stream; hence eager-only, since a captured
        CUDA graph would replay the bound in effect at capture time.
        """
        if depth is not None and not 0 < depth < self.total_ut_steps:
            raise ValueError(
                f"draft depth must be in (0, {self.total_ut_steps}), got {depth}"
            )
        self._draft_depth = depth

    def _build_initial_latents(
        self, max_len: int, hidden_size: int, dtype: torch.dtype
    ) -> torch.Tensor:
        std = math.sqrt(2.0 / (5.0 * hidden_size))
        generator = torch.Generator().manual_seed(1234)
        # Built on CPU: the model is constructed under a device context, so a
        # bare torch.empty would land on CUDA and reject the CPU generator.
        latents = torch.empty(max_len, hidden_size, dtype=dtype, device="cpu")
        latents.normal_(mean=0.0, std=1.0, generator=generator)
        latents.mul_(std).clamp_(-3 * std, 3 * std).mul_(self.emb_scale)
        # Moved explicitly: SGLang never calls .to(device) on the module, so a
        # CPU-only buffer would stay on CPU and reject CUDA `positions` indexing.
        return latents.to(device=get_device().device)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)
        if self.emb_scale != 1:
            input_embeds = input_embeds * self.emb_scale

        x = input_embeds
        for i, block in enumerate(self.prelude):
            x = block(positions, x, forward_batch, i)
        # The prelude output, not the raw token embedding, is what the
        # recurrence injects at every iteration.
        input_embeds = x
        x = self.initial_latents[positions].to(dtype=input_embeds.dtype)

        ut_end = self._draft_depth or self.total_ut_steps
        for ut in range(ut_end):
            x, _ = self.adapter(torch.cat([x, input_embeds], dim=-1))
            for i, block in enumerate(self.core_block):
                x = block(
                    positions, x, forward_batch, self.n_prelude + ut * self.n_core + i
                )

        # Exit path, shared by the full-depth target and any shallow draft.
        # ln_f really is applied twice -- once before the coda and once at the
        # end; that is the reference implementation's behaviour, not a typo.
        x = self.ln_f(x)
        coda_base = self.n_prelude + self.total_ut_steps * self.n_core
        for i, block in enumerate(self.coda):
            x = block(positions, x, forward_batch, coda_base + i)
        return self.ln_f(x)


class RavenForCausalLM(nn.Module):
    """Huginn's HF architecture string is ``RavenForCausalLM``.

    SGLang's model registry keys on the class ``__name__``, so the entry class
    has to carry that name even though the architecture is called Huginn
    everywhere else in this file.
    """

    # Checkpoint layout is `transformer.*` with fused attention/MLP names.
    _prefix_map = {
        "transformer.wte.": "model.embed_tokens.",
        "transformer.prelude.": "model.prelude.",
        "transformer.core_block.": "model.core_block.",
        "transformer.coda.": "model.coda.",
        "transformer.adapter.": "model.adapter.",
        "transformer.ln_f.": "model.ln_f.",
    }
    _substr_map = [
        (".attn.Wqkv.", ".attn.qkv_proj."),
        (".attn.proj.", ".attn.o_proj."),
        (".mlp.fc.", ".mlp.gate_up_proj."),
        (".mlp.proj.", ".mlp.down_proj."),
    ]

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config

        self.model = HuginnModel(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ):
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def _remap(self, name: str) -> str:
        for old, new in self._prefix_map.items():
            if name.startswith(old):
                name = new + name[len(old) :]
                break
        for old, new in self._substr_map:
            if old in name:
                name = name.replace(old, new)
        return name

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            # The reference checkpoint carries a precomputed rotary table; the
            # runtime builds its own, so this tensor has no destination.
            if name.startswith("freqs_cis"):
                continue
            name = self._remap(name)
            if name.endswith(".bias") and name not in params_dict:
                continue
            if name not in params_dict:
                logger.warning("Huginn: unmatched checkpoint tensor %s", name)
                continue
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)


EntryClass = RavenForCausalLM
