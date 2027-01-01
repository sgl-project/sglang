from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from sglang.srt.configs.step5 import Step5Config
from sglang.srt.layers.layer_boundary import layer_stack
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.step5 import (
    _STACKED_PARAMS_MAPPING,
    Step5DecoderLayer,
    Step5RMSNorm,
    _required_shards,
    final_norm_with_pre_norm,
)
from sglang.srt.models.utils import keeps_no_quant_config
from sglang.srt.platforms import current_platform

_MTP_OWN_WEIGHTS = {
    "enorm.weight": "enorm.weight",
    "hnorm.weight": "hnorm.weight",
    "eh_proj.weight": "eh_proj.weight",
    "transformer.shared_head.norm.weight": "norm.weight",
    "transformer.shared_head.output.weight": "lm_head.weight",
}


def mtp_target_name(name: str, *, layer_id: int) -> tuple[str, str | int | None] | None:
    layer_prefix = f"model.layers.{layer_id}."
    if not name.startswith(layer_prefix):
        return None
    local = name.removeprefix(layer_prefix)
    if local in _MTP_OWN_WEIGHTS:
        return _MTP_OWN_WEIGHTS[local], None
    for param, source, shard in _STACKED_PARAMS_MAPPING:
        if f".{source}." in f".{local}":
            return f"decoder.{local.replace(source, param)}", shard
    return f"decoder.{local}", None


def load_mtp_layer_weights(
    params_dict: dict[str, nn.Parameter],
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    layer_id: int,
) -> dict[str, set]:
    loaded_shards: dict[str, set] = {}
    for name, weight in weights:
        mapped = mtp_target_name(name, layer_id=layer_id)
        if mapped is None:
            continue
        target, shard = mapped
        if target not in params_dict:
            raise ValueError(f"Unknown Step5 MTP weight: {name}")
        param = params_dict[target]
        if shard is None:
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, weight)
            loaded_shards.setdefault(target, set()).update(_required_shards(target))
        else:
            param.weight_loader(param, weight, shard)
            loaded_shards.setdefault(target, set()).add(shard)
    return loaded_shards


def missing_mtp_weights(
    params_dict: dict[str, nn.Parameter], loaded_shards: dict[str, set]
) -> list[str]:
    missing = []
    for name in sorted(params_dict.keys() - {"embed_tokens.weight"}):
        absent = _required_shards(name) - loaded_shards.get(name, set())
        if absent:
            missing.append(f"{name} {sorted(map(str, absent))}")
    return missing


class Step5MTP(nn.Module):
    mtp_layer_id_is_depth = True
    consumes_mm_input_embeds = True
    own_quant_config = staticmethod(keeps_no_quant_config)

    def __init__(
        self,
        config: Step5Config,
        quant_config: QuantizationConfig | None = None,
        draft_model_idx: int | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if draft_model_idx is None:
            raise ValueError("Step5 MTP needs a draft depth")
        self.config = config
        self.draft_model_idx = draft_model_idx
        self.layer_id = config.num_hidden_layers + draft_model_idx
        if (
            self.layer_id in config.moe_layer_list
            or draft_model_idx not in config.mtp_local_layer_ids
        ):
            raise ValueError("Step5 MTP expects dense sliding-window layers")
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.enorm = Step5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, weight_dtype=torch.float32
        )
        self.hnorm = Step5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, weight_dtype=torch.float32
        )
        self.eh_proj = ReplicatedLinear(
            2 * config.hidden_size,
            config.hidden_size,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("eh_proj", prefix),
        )
        with layer_stack():
            self.decoder = Step5DecoderLayer(
                config=config,
                layer_id=self.layer_id,
                quant_config=None,
                prefix=add_prefix("decoder", prefix),
                attn_layer_id=draft_model_idx,
            )
        self.norm = Step5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, weight_dtype=torch.float32
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)
        self._checkpoint_loaded = False

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.embed_tokens

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed: torch.Tensor, head: torch.Tensor) -> None:
        del self.embed_tokens.weight
        self.embed_tokens.weight = embed
        current_platform.empty_cache()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ):
        if input_embeds is None and forward_batch.mm_input_embeds is not None:
            input_embeds = forward_batch.mm_input_embeds
            if (
                forward_batch.forward_mode.is_extend()
                and not forward_batch.forward_mode.is_draft_extend_v2()
            ):
                last_indices = (
                    forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
                ).long()
                input_embeds[last_indices] = self.embed_tokens(input_ids[last_indices])
        embedded = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        hidden_states = embedded
        if hidden_states.shape[0] > 0:
            hidden_states, _ = self.eh_proj(
                torch.cat(
                    (
                        self.enorm(embedded),
                        self.hnorm(forward_batch.spec_info.hidden_states),
                    ),
                    dim=-1,
                )
            )
        residual_batch.start(forward_batch)
        hidden_states = self.decoder(positions, hidden_states, forward_batch)
        hidden_states, hidden_states_before_norm = final_norm_with_pre_norm(
            hidden_states,
            forward_batch,
            self.norm,
            keep_pre_norm=forward_batch.return_hidden_states_before_norm,
        )
        return self.logits_processor(
            input_ids,
            hidden_states,
            self.lm_head,
            forward_batch,
            hidden_states_before_norm=hidden_states_before_norm,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_shards = load_mtp_layer_weights(
            params_dict, weights, layer_id=self.layer_id
        )
        if not self._checkpoint_loaded:
            missing = missing_mtp_weights(params_dict, loaded_shards)
            if missing:
                raise ValueError(f"Step5 MTP weights not loaded: {missing}")
        self.post_load_weights()
        return set(loaded_shards)

    def post_load_weights(self) -> None:
        self._checkpoint_loaded = True


EntryClass = [Step5MTP]
