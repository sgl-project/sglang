"""The per-token head of a Sentence Transformers MultiVectorEncoder export:
Dense without bias, MultiVectorMask, then Normalize."""

from typing import List, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.configs.multi_vector_encoder import MultiVectorEncoderSpec
from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def multi_vector_embeddings(
    *,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    seq_lens: Sequence[int],
    projection: nn.Linear,
    query_token_id: int,
    skiplist_token_ids: torch.Tensor,
) -> List[torch.Tensor]:
    """Per request, the normalized FP32 projection of each token the reference scores.

    A request that starts with the query marker is a query and keeps every token.
    Any other request is a document, as the reference treats a request without a
    task, and drops its skiplist tokens; its marker is not on the skiplist.
    """
    num_tokens = sum(seq_lens)
    # A prefill CUDA graph pads both past the batch's tokens.
    hidden_states = hidden_states[:num_tokens]
    input_ids = input_ids[:num_tokens]
    lengths = torch.tensor(seq_lens, device=input_ids.device)
    request_index = torch.repeat_interleave(
        torch.arange(len(seq_lens), device=input_ids.device),
        lengths,
        output_size=num_tokens,
    )
    is_query = input_ids[torch.cumsum(lengths, 0) - lengths] == query_token_id
    keep = is_query[request_index] | ~torch.isin(input_ids, skiplist_token_ids)
    vectors = F.normalize(projection(hidden_states[keep].float()), dim=-1)
    counts = torch.bincount(request_index[keep], minlength=len(seq_lens)).tolist()
    return list(vectors.split(counts))


class MultiVectorPooler(nn.Module):
    """Returns each request's token vectors, [num_scored_tokens, embedding_dim] in FP32."""

    def __init__(self, spec: MultiVectorEncoderSpec) -> None:
        super().__init__()
        self.query_token_id = spec.query_token_id
        # The checkpoint stores the projection in FP32 and the reference applies it so.
        self.projection = nn.Linear(
            spec.hidden_size, spec.embedding_dim, bias=False, dtype=torch.float32
        )
        self.register_buffer(
            "skiplist_token_ids",
            torch.tensor(spec.skiplist_token_ids, dtype=torch.long),
            persistent=False,
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> EmbeddingPoolerOutput:
        return EmbeddingPoolerOutput(
            embeddings=multi_vector_embeddings(
                hidden_states=hidden_states,
                input_ids=forward_batch.input_ids,
                seq_lens=forward_batch.extend_seq_lens_cpu,
                projection=self.projection,
                query_token_id=self.query_token_id,
                skiplist_token_ids=self.skiplist_token_ids,
            )
        )
