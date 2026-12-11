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
"""Inference-only Parcae recurrent-depth (looped) model.

Parcae runs a shared `n_layers_in_recurrent_block`-block core `mean_recurrence`
times between an 8-block prelude and an 8-block coda, reading out through
`C -> coda -> ln_f -> lm_head`.

The recurrence is unrolled for the KV cache: iteration `ut` of core block `i`
owns the slots at layer index `n_prelude + ut * n_core + i`. That makes a
partial-depth forward a plain prefix of the layer list, which is what depth-axis
speculative decoding needs; the bound is set with `set_draft_depth`, see
`ouro.py` for why it cannot travel on ForwardBatch or as a forward kwarg.

Model-specific pieces that differ from a plain transformer:
  * the recurrent injection is a diagonal SSM-style update,
    `x * exp(-dt * A) + dt * (embeds @ B^T)`, applied before every iteration,
    and what it injects is the *prelude output*, not the raw token embedding;
  * alternating layers add gated value embeddings to `v`;
  * q/k get a parameter-free RMS norm *after* rotary when `qk_norm` is set;
  * the MLP is squared ReLU scaled by 0.5;
  * the initial latent is drawn per position (`state_init="like-init"`), so it
    is materialised as a fixed table indexed by position. This matters for
    drafting: a shallow draft and the full-depth verification must start from
    the same latent, otherwise the two would be on different trajectories.
"""

import logging
from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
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
from sglang.srt.models.huginn import recurrent_depth_max_position
from sglang.srt.runtime_context import get_device, get_parallel

logger = logging.getLogger(__name__)

VE_GATE_CHANNELS = 32


def has_ve(layer_idx: int, n_layer: int) -> bool:
    """Value embeddings live on alternating layers, the last one included."""
    return layer_idx % 2 == (n_layer - 1) % 2


def _hidden_size(config: PretrainedConfig) -> int:
    # Parcae's own config stores the width as n_embd rather than hidden_size.
    return getattr(config, "hidden_size", None) or config.n_embd


def _norm_eps(config: PretrainedConfig) -> float:
    return getattr(config, "rms_norm_eps", getattr(config, "norm_eps", 1e-6))


def _rope_theta(config: PretrainedConfig) -> float:
    theta = getattr(config, "rope_base", None)
    if theta is None:
        settings = getattr(config, "rope_settings", None)
        if isinstance(settings, dict):
            theta = settings.get("rope_base")
        else:
            theta = getattr(settings, "rope_base", None)
    return theta or 10000


class ParcaeMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.fc = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("fc", prefix),
        )
        self.proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("proj", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.fc(x)
        # Squared ReLU, halved to match the reference implementation.
        hidden = F.relu(hidden).pow(2).mul(0.5)
        out, _ = self.proj(hidden)
        return out


class ParcaeAttention(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        kv_slots: Optional[list] = None,
        use_ve: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        hidden_size = _hidden_size(config)
        tp_size = get_parallel().tp_size
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = getattr(
            config, "num_key_value_heads", self.total_num_heads
        )
        assert self.total_num_heads % tp_size == 0
        assert self.total_num_kv_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.use_qk_norm = bool(getattr(config, "qk_norm", False))
        self.use_ve = use_ve

        self.c_q = ColumnParallelLinear(
            hidden_size,
            self.total_num_heads * self.head_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("c_q", prefix),
        )
        self.c_k = ColumnParallelLinear(
            hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("c_k", prefix),
        )
        self.c_v = ColumnParallelLinear(
            hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=add_prefix("c_v", prefix),
        )
        self.c_proj = RowParallelLinear(
            hidden_size,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("c_proj", prefix),
        )

        if use_ve:
            # Input is the first 32 channels of a replicated hidden state, and
            # the output is sharded over kv heads exactly like `v` is.
            self.ve_gate = ColumnParallelLinear(
                VE_GATE_CHANNELS,
                self.total_num_kv_heads,
                bias=False,
                gather_output=False,
                quant_config=quant_config,
                prefix=add_prefix("ve_gate", prefix),
            )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=recurrent_depth_max_position(config),
            base=_rope_theta(config),
            is_neox_style=False,
        )

        self.kv_slots = kv_slots or [0]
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
        ve: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        q, _ = self.c_q(hidden_states)
        k, _ = self.c_k(hidden_states)
        v, _ = self.c_v(hidden_states)

        if ve is not None and self.use_ve:
            gate, _ = self.ve_gate(hidden_states[:, :VE_GATE_CHANNELS])
            # Gate range is (0, 2), matching the reference implementation.
            gate = 2 * torch.sigmoid(gate)
            v = v.view(num_tokens, self.num_kv_heads, self.head_dim) + (
                gate.unsqueeze(-1)
                * ve.view(num_tokens, self.num_kv_heads, self.head_dim)
            )
            v = v.reshape(num_tokens, self.kv_size)

        q, k = self.rotary_emb(positions, q, k)
        if self.use_qk_norm:
            # Parameter-free RMS norm over each head, applied after rotary.
            q = F.rms_norm(
                q.view(num_tokens, self.num_heads, self.head_dim), (self.head_dim,)
            ).reshape(num_tokens, self.q_size)
            k = F.rms_norm(
                k.view(num_tokens, self.num_kv_heads, self.head_dim), (self.head_dim,)
            ).reshape(num_tokens, self.kv_size)

        attn_output = self.attn[self.kv_slots.index(slot)](q, k, v, forward_batch)
        output, _ = self.c_proj(attn_output)
        return output


class ParcaeBlock(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        kv_slots: Optional[list] = None,
        use_ve: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        hidden_size = _hidden_size(config)
        eps = _norm_eps(config)
        self.norm_1 = RMSNorm(hidden_size, eps=eps)
        self.norm_2 = RMSNorm(hidden_size, eps=eps)
        self.attn = ParcaeAttention(
            config,
            kv_slots=kv_slots,
            use_ve=use_ve,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.mlp = ParcaeMLP(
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
        ve: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.attn(positions, self.norm_1(x), forward_batch, slot, ve) + x
        return self.mlp(self.norm_2(x)) + x


class ParcaeDiagonalInjection(nn.Module):
    """`x * exp(-dt * A) + dt * (embeds @ B^T)` with `dt = softplus(dt_bias)`.

    Diagonal, so nothing here is sharded: `x` and `embeds` are both replicated
    across tensor-parallel ranks and the output stays replicated.
    """

    def __init__(self, state_dim: int, input_dim: int):
        super().__init__()
        self.A_log = nn.Parameter(torch.empty(state_dim))
        self.dt_bias = nn.Parameter(torch.empty(state_dim))
        self.B = nn.Parameter(torch.empty(state_dim, input_dim))

    def forward(self, x: torch.Tensor, embeds: torch.Tensor) -> torch.Tensor:
        dt = F.softplus(self.dt_bias)
        decay = torch.exp(-dt * torch.exp(self.A_log))
        return x * decay + dt * (embeds @ self.B.t())


class ParcaeModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        hidden_size = _hidden_size(config)
        eps = _norm_eps(config)
        self.state_dim = getattr(config, "recurrent_embedding_dimension", hidden_size)
        self.n_prelude = config.n_layers_in_prelude
        self.n_core = config.n_layers_in_recurrent_block
        self.n_coda = config.n_layers_in_coda
        self.total_ut_steps = config.mean_recurrence
        # Number of distinct (non-recurrent) layers; value embeddings are keyed
        # by this index rather than by the unrolled KV slot.
        self.n_effective = self.n_prelude + self.n_core + self.n_coda
        self.state_init_std = 0.01613743060919757
        self.coda_base = self.n_prelude + self.total_ut_steps * self.n_core

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )

        self.value_embeds = nn.ModuleDict(
            {
                str(i): VocabParallelEmbedding(
                    config.vocab_size,
                    self.total_kv_dim(config),
                    quant_config=quant_config,
                    prefix=add_prefix(f"value_embeds.{i}", prefix),
                )
                for i in range(self.n_effective)
                if has_ve(i, self.n_effective)
            }
        )

        def make_block(name: str, idx: int, eff_id: int, kv_slots: list):
            return ParcaeBlock(
                config,
                kv_slots=kv_slots,
                use_ve=has_ve(eff_id, self.n_effective),
                quant_config=quant_config,
                prefix=add_prefix(f"{name}.{idx}", prefix),
            )

        self.prelude = nn.ModuleList(
            make_block("prelude", i, i, [i]) for i in range(self.n_prelude)
        )
        self.core_block = nn.ModuleList(
            make_block(
                "core_block",
                i,
                self.n_prelude + i,
                [
                    self.n_prelude + ut * self.n_core + i
                    for ut in range(self.total_ut_steps)
                ],
            )
            for i in range(self.n_core)
        )
        self.coda = nn.ModuleList(
            make_block(
                "coda",
                i,
                self.n_prelude + self.n_core + i,
                [self.coda_base + i],
            )
            for i in range(self.n_coda)
        )

        self.adapter = ParcaeDiagonalInjection(self.state_dim, hidden_size)
        self.C = ColumnParallelLinear(
            self.state_dim,
            hidden_size,
            bias=bool(getattr(config, "bias", False)),
            gather_output=True,
            quant_config=quant_config,
            prefix=add_prefix("C", prefix),
        )
        self.ln_f = RMSNorm(hidden_size, eps=eps)
        self.use_prelude_norm = bool(getattr(config, "prelude_norm", False))
        if self.use_prelude_norm:
            self.ln_prelude = RMSNorm(hidden_size, eps=eps)

        max_len = recurrent_depth_max_position(config)
        self.register_buffer(
            "initial_latents",
            self._build_initial_latents(max_len, self.state_dim),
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

    @staticmethod
    def total_kv_dim(config: PretrainedConfig) -> int:
        return (_hidden_size(config) // config.num_attention_heads) * (
            getattr(config, "num_key_value_heads", config.num_attention_heads)
        )

    def _build_initial_latents(self, max_len: int, state_dim: int) -> torch.Tensor:
        std = self.state_init_std
        generator = torch.Generator().manual_seed(1234)
        # Built on CPU: the model is constructed under a device context, so a
        # bare torch.empty would land on CUDA and reject the CPU generator.
        latents = torch.empty(max_len, state_dim, dtype=torch.float32, device="cpu")
        latents.normal_(mean=0.0, std=1.0, generator=generator)
        latents.mul_(std).clamp_(-3 * std, 3 * std)
        # Moved explicitly: SGLang never calls .to(device) on the module, so a
        # CPU-only buffer would stay on CPU and reject CUDA `positions` indexing.
        return latents.to(device=get_device().device)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _maybe_ve(
        self, eff_id: int, input_ids: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        key = str(eff_id)
        if key not in self.value_embeds or input_ids is None:
            return None
        ve = self.value_embeds[key](input_ids)
        # The table is vocab-sharded and all-reduced, so it comes back full
        # width; `v` is head-sharded, so take this rank's contiguous slice.
        kv_dim = self.total_kv_dim(self.config)
        if ve.shape[-1] != kv_dim:
            return ve
        per_rank = kv_dim // get_parallel().tp_size
        start = get_parallel().tp_rank * per_rank
        return ve[:, start : start + per_rank]

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)

        x = input_embeds
        for i, block in enumerate(self.prelude):
            x = block(positions, x, forward_batch, i, self._maybe_ve(i, input_ids))
        if self.use_prelude_norm:
            x = self.ln_prelude(x)
        # The prelude output, not the raw token embedding, is what the
        # recurrence injects at every iteration.
        injected = x
        x = self.initial_latents[positions].to(dtype=injected.dtype)

        # Value embeddings depend only on the block index and the input tokens,
        # not on the recurrence iteration, so look them up once instead of once
        # per iteration.
        core_ve = [
            self._maybe_ve(self.n_prelude + i, input_ids) for i in range(self.n_core)
        ]

        ut_end = self._draft_depth or self.total_ut_steps
        for ut in range(ut_end):
            x = self.adapter(x, injected)
            for i, block in enumerate(self.core_block):
                slot = self.n_prelude + ut * self.n_core + i
                x = block(positions, x, forward_batch, slot, core_ve[i])

        # Exit path, shared by the full-depth target and any shallow draft.
        x, _ = self.C(x)
        for i, block in enumerate(self.coda):
            x = block(
                positions,
                x,
                forward_batch,
                self.coda_base + i,
                self._maybe_ve(self.n_prelude + self.n_core + i, input_ids),
            )
        return self.ln_f(x)


class ParcaeForCausalLM(nn.Module):
    # Checkpoint layout is `transformer.*`; attention/MLP names are kept as-is
    # (c_q/c_k/c_v/c_proj, mlp.fc/mlp.proj), so only prefixes need remapping.
    _prefix_map = {
        "transformer.wte.": "model.embed_tokens.",
        "transformer.prelude.": "model.prelude.",
        "transformer.core_block.": "model.core_block.",
        "transformer.coda.": "model.coda.",
        "transformer.adapter.": "model.adapter.",
        "transformer.C.": "model.C.",
        "transformer.ln_f.": "model.ln_f.",
        "transformer.ln_prelude.": "model.ln_prelude.",
        "value_embeds.": "model.value_embeds.",
    }

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config

        self.model = ParcaeModel(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )
        # `tie_embeddings` is true in the checkpoint but the weight is stored
        # separately, so load it into a real head rather than aliasing.
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            _hidden_size(config),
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

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        params_dict = dict(self.named_parameters())
        n_loaded = 0
        for name, loaded_weight in weights:
            # The reference checkpoint carries a precomputed rotary table; the
            # runtime builds its own, so this tensor has no destination.
            if name.startswith("freqs_cis"):
                continue
            for old, new in self._prefix_map.items():
                if name.startswith(old):
                    name = new + name[len(old) :]
                    break
            if name.endswith(".bias") and name not in params_dict:
                continue
            if name not in params_dict:
                logger.warning("Parcae: unmatched checkpoint tensor %s", name)
                continue
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            n_loaded += 1
        logger.info("Parcae: loaded %d/%d tensors", n_loaded, len(params_dict))


EntryClass = ParcaeForCausalLM
