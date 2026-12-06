"""perplexity-ai pplx-embed-v2-late: a bidirectional Qwen3.5 text encoder that
returns one normalized vector per scored token, for late-interaction retrieval."""

from typing import Iterable, Optional, Set, Tuple

import torch
from safetensors.torch import load_file
from torch import nn
from transformers.utils import cached_file

from sglang.srt.configs.multi_vector_encoder import load_multi_vector_encoder
from sglang.srt.configs.qwen3_5 import Qwen3_5Config
from sglang.srt.layers.multi_vector_pooler import MultiVectorPooler
from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM
from sglang.srt.runtime_context import get_model

# The bare Qwen3_5Model save keeps the text backbone and the vision tower here.
_TEXT_PREFIX = "language_model."
_VISION_PREFIX = "visual."


class PplxEmbedV2LateModel(nn.Module):
    """The Qwen3.5 text backbone, whose full attention the checkpoint config makes
    bidirectional while GatedDeltaNet stays causal, under the late-interaction head."""

    def __init__(
        self,
        config: Qwen3_5Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen3_5ForCausalLM(
            config.text_config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )
        model = get_model()
        spec = load_multi_vector_encoder(model.model_path, model.revision)
        if spec.hidden_size != config.text_config.hidden_size:
            raise ValueError(
                f"The Dense projection reads {spec.hidden_size} features, but the "
                f"backbone's hidden size is {config.text_config.hidden_size}"
            )
        self.dense_weights_file = spec.dense_weights_file
        self.pooler = MultiVectorPooler(spec)

    @property
    def start_layer(self) -> int:
        return self.model.start_layer

    @property
    def end_layer(self) -> int:
        return self.model.end_layer

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> EmbeddingPoolerOutput:
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.pooler(hidden_states, forward_batch)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        def backbone_weights():
            for name, weight in weights:
                if not name.startswith(_VISION_PREFIX):
                    yield name.removeprefix(_TEXT_PREFIX), weight

        loaded = {
            f"model.{name}" for name in self.model.load_weights(backbone_weights())
        }
        self._load_projection()
        loaded.add("pooler.projection.weight")
        return loaded

    def _load_projection(self) -> None:
        """Load the Dense module's weight, which sits outside the backbone's files."""
        model = get_model()
        path = cached_file(
            model.model_path, self.dense_weights_file, revision=model.revision
        )
        default_weight_loader(
            self.pooler.projection.weight, load_file(path)["linear.weight"]
        )


EntryClass = [PplxEmbedV2LateModel]
