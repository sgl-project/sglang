import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig

from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class SparsePooler(nn.Module):
    """A layer that pools hidden states into sparse vocabulary-space embeddings.

    This layer does the following:
    1. Applies a linear transformation + ReLU to get token-level weights
    2. Maps these weights to vocabulary positions using token IDs
    3. Aggregates weights for repeated tokens using max pooling
    4. Returns sparse embeddings in vocabulary space

    Attributes:
        config: Model configuration containing vocab_size and hidden_size
        sparse_linear: Linear layer for computing token weights
        vocab_size: Size of vocabulary for output embeddings
    """

    def __init__(self, config: PretrainedConfig):
        super().__init__()

        # Validate required attributes
        if not hasattr(config, "vocab_size"):
            raise AttributeError(
                f"Config {type(config)} missing required 'vocab_size' attribute"
            )
        if not hasattr(config, "hidden_size"):
            raise AttributeError(
                f"Config {type(config)} missing required 'hidden_size' attribute"
            )

        self.vocab_size = config.vocab_size
        self.special_tokens = [
            token
            for token in (config.bos_token_id, config.eos_token_id, config.pad_token_id)
            if token is not None
        ]
        self.sparse_linear = nn.Linear(config.hidden_size, 1)
        self._weights_loaded = False

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> EmbeddingPoolerOutput:
        """
        Forward pass for sparse pooling.

        Args:
            hidden_states: Packed sequence hidden states [total_tokens, hidden_size]
            forward_batch: Batch information with sequence lengths and input_ids

        Returns:
            Coalesced sparse embeddings of shape [batch_size, vocab_size]
        """
        if not self._weights_loaded:
            raise ValueError(
                "Sparse pooling weights not loaded. Call load_weights() first"
            )

        # Apply sparse linear + ReLU to get token weights
        token_weights = F.relu(self.sparse_linear(hidden_states)).squeeze(
            -1
        )  # [total_tokens]

        # Reduce repeated (request, token) pairs without materializing the vocabulary.
        batch_size = len(forward_batch.extend_seq_lens)
        batch_indices = torch.repeat_interleave(
            torch.arange(batch_size, device=hidden_states.device),
            forward_batch.extend_seq_lens,
            output_size=hidden_states.shape[0],
        )
        flat_indices = batch_indices * self.vocab_size + forward_batch.input_ids
        unique_indices, inverse = torch.unique(flat_indices, return_inverse=True)
        weights = token_weights.new_zeros(unique_indices.shape)
        weights.scatter_reduce_(0, inverse, token_weights, reduce="amax")

        token_ids = unique_indices % self.vocab_size
        for special in self.special_tokens:
            weights.masked_fill_(token_ids == special, 0)
        keep = weights.nonzero().flatten()
        keys = unique_indices[keep]
        coordinates = torch.stack((keys // self.vocab_size, token_ids[keep]))
        embedding = torch.sparse_coo_tensor(
            coordinates,
            weights[keep],
            (batch_size, self.vocab_size),
            is_coalesced=True,
        )
        return EmbeddingPoolerOutput(embedding)

    def load_weights(self, state_dict: dict):
        """Load weights from state dict (called by the model)."""
        self.sparse_linear.load_state_dict(state_dict)
        self._weights_loaded = True
