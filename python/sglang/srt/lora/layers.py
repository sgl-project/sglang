from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.distributed import (
    split_tensor_along_last_dim,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.environ import envs
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.token_dispatcher.base import CombineInput, DispatchOutput
from sglang.srt.layers.moe.topk import TopKOutput
from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.lora.backend.base_backend import BaseLoRABackend
from sglang.srt.lora.dense.plan import DenseLoraKind
from sglang.srt.lora.utils import (
    LoRABatchInfo,
    capturing_lora_graph,
    get_lm_head_lora_b_shard_size,
)
from sglang.srt.runtime_context import LoRABatchLayout, get_forward, get_parallel

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()


def unwrap_lora_layer(module: nn.Module) -> nn.Module:
    """Return the plain module behind a LoRA wrapper, or the module itself."""
    return module.base_layer if isinstance(module, BaseLayerWithLoRA) else module


class BaseLayerWithLoRA(nn.Module):
    def __init__(
        self,
        base_layer: nn.Module,
        lora_backend: BaseLoRABackend,
    ):
        super().__init__()
        self.base_layer: nn.Module = base_layer
        self.set_lora: bool = False
        self.lora_backend: BaseLoRABackend = lora_backend
        if hasattr(self.base_layer, "weight"):
            self.weight = self.base_layer.weight
        # Mirror a None bias too: callers read `layer.bias is None`.
        if hasattr(self.base_layer, "bias"):
            self.bias = self.base_layer.bias
        # Forward reduce_results so model code that inspects it on the module
        # (e.g. DeepseekV2AttentionMLA's `assert not self.o_proj.reduce_results`
        # on DP-attention idle forwards) keeps working when the layer is
        # LoRA-wrapped.
        if hasattr(self.base_layer, "reduce_results"):
            self.reduce_results = self.base_layer.reduce_results
        # Alias remaining base-layer parameters onto the wrapper so
        # `named_parameters(remove_duplicate=True)` yields them at the outer
        # path — weight loaders (e.g. FusedMoE's `w13_weight_packed`) lookup
        # names without the `.base_layer.` segment.
        for _name, _param in base_layer.named_parameters(recurse=False):
            if not hasattr(self, _name):
                setattr(self, _name, _param)

    def forward(self, x: torch.Tensor):
        return self.base_layer.forward(x)

    @property
    def lora_active(self) -> bool:
        """Whether this forward must execute LoRA kernels.

        DP-attention idle forwards have no batch metadata. Inactive batches
        may still need LoRA kernels when capturing an adapter-capable graph.
        """
        batch_info = self.lora_backend.get_batch_info()
        if not self.set_lora or batch_info is None:
            return False
        backend = self.lora_backend
        if not (backend.skip_inactive_lora_batches or backend.skip_inactive_dense_lora):
            return True
        if batch_info.has_active_lora:
            return True
        if backend.skip_inactive_lora_batches:
            return False
        return capturing_lora_graph()

    def set_lora_info(self, *args):
        pass

    # LoRA slices follow the base layer's group; attention TP can differ from TP.
    def slice_lora_a_weights(self, A: torch.Tensor):
        pass

    def slice_lora_b_weights(self, B: torch.Tensor):
        pass


class VocabParallelEmbeddingWithLoRA(BaseLayerWithLoRA):
    """
    Vocab parallel embedding layer with LoRA support (simplified for TP=1, no extra tokens).

    For embedding layers: output = base_embedding(x) + lora_B @ lora_A[x]
    where lora_A[x] is direct embedding lookup from lora_A weights.
    """

    def __init__(
        self,
        base_layer: VocabParallelEmbedding,
        lora_backend: BaseLoRABackend,
    ) -> None:
        super().__init__(base_layer, lora_backend)
        self.weight = base_layer.weight
        self.embed_dim = base_layer.embedding_dim
        self.vocab_size = base_layer.org_vocab_size
        self.num_embeddings = base_layer.num_embeddings

        # Embedding LoRA with TP > 1 keeps weights fully replicated
        # (unsharded) on every rank.  This works correctly because the
        # base VocabParallelEmbedding all-reduces its output before the
        # LoRA delta is added, but it means each rank holds the full
        # LoRA A (rank, vocab_size) and LoRA B (embed_dim, rank) tensors,
        # which may cause OOM on large vocabularies or high LoRA ranks.
        #
        # input_scattered mode (DeepSeek-v2 MLA) skips the base
        # all-reduce, making the unsharded LoRA approach mathematically
        # incorrect — a sharded LoRA kernel would be needed.
        if hasattr(base_layer, "tp_size") and base_layer.tp_size > 1:
            from sglang.srt.layers.layer_boundary import get_attn_tp_context

            assert not get_attn_tp_context().allow_input_scattered, (
                "VocabParallelEmbeddingWithLoRA with TP > 1 under input_scattered mode (e.g., DeepSeek-v2 MLA with --enable-attn-tp-input-scattered) is not fully supported and may produce incorrect results. Consider disabling input_scattered or removing embed_tokens from LoRA target modules."
            )
        offsets = [0, self.embed_dim]
        self.lora_offsets = tuple(offsets)
        self.output_offset = torch.tensor(
            offsets,
            dtype=torch.int32,
            device=next(base_layer.parameters()).device,
        )
        self.output_offset_cpu = torch.tensor(
            offsets,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )

    def set_lora_info(
        self,
        new_embeddings_buffer: Optional[torch.Tensor],  # For extra tokens
        embedding_A_buffer: torch.Tensor,
        embedding_B_buffer: torch.Tensor,
    ):
        """Set LoRA buffers for embedding layer."""
        self.set_lora = True
        self.new_embeddings_buffer = new_embeddings_buffer
        self.embedding_A_buffer = embedding_A_buffer  # (num_loras, rank, vocab_size)
        self.embedding_B_buffer = embedding_B_buffer  # (num_loras, embed_dim, rank)

    def apply_lora(
        self, base_output: torch.Tensor, input_: torch.Tensor, batch_info=None
    ) -> torch.Tensor:
        """
        Apply LoRA to base embedding output.
        Formula: output = base_output + lora_B @ lora_A_embedding(input_)
        """

        # Efficient embedding lookup for LoRA A (already support extra token embedding process)
        lora_a_output = self.run_lora_a_embedding(input_, batch_info)

        # Apply LoRA B weights using backend
        lora_output = self.lora_backend.run_lora_b_sgemm(
            x=lora_a_output,
            weights=self.embedding_B_buffer,
            output_offset=self.output_offset,
            output_offset_cpu=self.output_offset_cpu,
            base_output=base_output,
        )
        return lora_output

    def run_lora_a_embedding(
        self, input_: torch.Tensor, batch_info: LoRABatchInfo | None = None
    ) -> torch.Tensor:
        """
        Apply LoRA A weights using efficient embedding lookup with CUDA graph support.
        Maps tokens to their corresponding LoRA adapters internally.
        It also includes added/extra token processing.
        """
        # Efficient embedding lookup for LoRA A (already support extra token embedding process)
        lora_a_output = self.lora_backend.run_lora_a_embedding(
            input_ids=input_,
            weights=self.embedding_A_buffer,
            vocab_size=self.vocab_size,
            extra_embeddings=(
                self.new_embeddings_buffer
                if hasattr(self, "new_embeddings_buffer")
                and self.new_embeddings_buffer is not None
                else None
            ),
        )

        return lora_a_output

    def extra_token_embedding(
        self, input_: torch.Tensor, base_output: torch.Tensor
    ) -> torch.Tensor:
        """
        Need to impl:

        Process extra tokens (tokens >= vocab_size) by looking up their embeddings
        from the new_embeddings_buffer and replacing them in base_output.

        Args:
            input_: (s,) token IDs
            base_output: (s, embed_dim) base embedding output to be modified in-place

        Returns:
            base_output: (s, embed_dim) modified input base_output (tensor[0,0,0,...]) with extra token embeddings
        """
        # return base_output
        raise NotImplementedError(
            "Error in sglang/python/sglang/srt/lora/layers.py - VocabParallelEmbeddingWithLoRA \n"
            "Current SGLang codebase did not support tuned lora with extra/added tokens. \n"
            "[TODO]: \n"
            "1. Refer to this commit: https://github.com/yushengsu-thu/sglang/commit/90415211eee8a28a316de262583d4d33fa615d10#diff-191177438bcc223837963de63c005850371f8c8a860acb153b26744b66ecc623 to complete \n"
            "2. And then you need to modified the en/decoder tokenizer - tokenizer_manager.py to support extra_token_embedding in-place. \n"
        )

    def forward(self, input_: torch.Tensor):
        def base_fn():
            # Mask only the base lookup; LoRA still sees the original token IDs.
            base = self.base_layer.forward(
                input_.masked_fill(input_ >= self.vocab_size, 0)
            )
            if getattr(self, "new_embeddings_buffer", None) is not None:
                base = self.extra_token_embedding(input_, base)
            return base

        with get_forward().scoped(lora_batch_layout=LoRABatchLayout.DP_LOCAL):
            if self.lora_active:
                return self.lora_backend.forward_with_base(
                    self,
                    input_,
                    base_fn,
                    self.embedding_A_buffer,
                    self.embedding_B_buffer,
                    self.output_offset,
                    self.lora_offsets,
                    kind=DenseLoraKind.EMBEDDING,
                )
            return base_fn()

    def slice_lora_a_weights(self, A: torch.Tensor):
        # LoRA A weights (rank, vocab_size) are kept unsharded.
        # Each rank does a full embedding lookup; the result is complete
        # on every rank and added to the already all-reduced base output.
        return A

    def slice_lora_b_weights(self, B: torch.Tensor):
        # LoRA B weights (embedding_dim, rank) are kept unsharded.
        # The base embedding output is all-reduced (full embedding_dim),
        # so LoRA B must also produce full embedding_dim.
        return B


class ParallelLMHeadWithLoRA(BaseLayerWithLoRA):
    """
    Parallel LM Head layer with LoRA support.

    The LM head computes logits = hidden_states @ (W + B @ A)^T

    With TP > 1, lm_head is column-parallel: each rank holds
    weight (vocab_size/tp_size, hidden_size) and produces a shard
    of logits.  LoRA A is kept unsharded (rank, hidden_size) while
    LoRA B is sliced along the vocab dimension to (vocab_size/tp_size, rank).
    """

    def __init__(
        self,
        base_layer: ParallelLMHead,
        lora_backend: BaseLoRABackend,
    ) -> None:
        super().__init__(base_layer, lora_backend)
        self.weight = base_layer.weight
        self.embed_dim = base_layer.embedding_dim
        self.vocab_size = base_layer.org_vocab_size

        offsets = [0, self.vocab_size]

        tp_size = base_layer.tp_size if hasattr(base_layer, "tp_size") else 1

        # lm_head LoRA keeps A unsharded and shards B along the vocab
        # dimension, matching the column-parallel base output.  This is
        # incompatible with input_scattered mode where the all-reduce is
        # skipped.
        if tp_size > 1:
            from sglang.srt.layers.layer_boundary import get_attn_tp_context

            if get_attn_tp_context().allow_input_scattered:
                raise ValueError(
                    "ParallelLMHeadWithLoRA is not compatible with "
                    "input_scattered mode (e.g., DeepSeek-v2 MLA with "
                    "--enable-attn-tp-input-scattered). Please disable "
                    "input_scattered or remove lm_head from LoRA "
                    "target modules."
                )

            self.shard_vocab_size = get_lm_head_lora_b_shard_size(
                self.vocab_size,
                shard_indices=base_layer.shard_indices,
            )
            offsets = [0, self.shard_vocab_size]

        self.lora_offsets = tuple(offsets)
        self.output_offset = torch.tensor(
            offsets,
            dtype=torch.int32,
            device=next(base_layer.parameters()).device,
        )
        self.output_offset_cpu = torch.tensor(
            offsets,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )

    def set_lora_info(
        self,
        lm_head_A_buffer: torch.Tensor,
        lm_head_B_buffer: torch.Tensor,
    ):
        """Set LoRA buffers for LM head layer."""
        self.set_lora = True
        self.lm_head_A_buffer = lm_head_A_buffer  # (num_loras, rank, hidden_dim)
        self.lm_head_B_buffer = lm_head_B_buffer  # (num_loras, vocab_size, rank)

    def _get_lm_head_batch_info(self, num_tokens: int):
        """Resolve and validate the active lm_head batch_info.

        When the logits processor calls lm_head in multiple passes
        (chunked logprobs), _lm_head_pass_idx selects a precomputed
        per-pass batch_info.  Otherwise the full-pruned batch_info is used.

        Returns None when no separate lm_head routing applies.
        """
        pass_idx = self.lora_backend._lm_head_pass_idx
        if (
            pass_idx is not None
            and self.lora_backend.lm_head_pass_batch_infos is not None
        ):
            batch_info = self.lora_backend.lm_head_pass_batch_infos[pass_idx]
        else:
            batch_info = self.lora_backend.lm_head_batch_info

        if batch_info is not None:
            if batch_info.use_cuda_graph:
                raise RuntimeError(
                    "Pruned lm_head LoRA metadata is eager-only and must run "
                    "outside the captured model graph."
                )
            if num_tokens != batch_info.expected_tokens:
                raise RuntimeError(
                    f"lm_head LoRA input token count mismatch: got "
                    f"{num_tokens} tokens but lm_head_batch_info expects "
                    f"{batch_info.expected_tokens}. This likely means the "
                    f"routing metadata does not match the rows gathered by "
                    f"LogitsProcessor."
                )

        return batch_info

    def apply_lora(
        self,
        base_output: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply LoRA to LM head layer.

        For LM head: output = hidden @ (W + B @ A)^T
                           = hidden @ W^T + hidden @ A^T @ B^T
                           = base_output + (hidden @ A^T) @ B^T
        """
        lm_head_batch_info = self._get_lm_head_batch_info(hidden_states.shape[0])

        # Apply lora_A^T: hidden_states @ A^T
        lora_a_output = self.lora_backend.run_lora_a_sgemm(
            hidden_states,
            self.lm_head_A_buffer,
            pruned_batch_info=lm_head_batch_info,
        )

        # Apply lora_B^T: lora_a_output @ B^T
        lora_output = self.lora_backend.run_lora_b_sgemm(
            x=lora_a_output,
            weights=self.lm_head_B_buffer,
            output_offset=self.output_offset,
            output_offset_cpu=self.output_offset_cpu,
            base_output=base_output,
            pruned_batch_info=lm_head_batch_info,
        )

        return lora_output

    def forward(self, hidden_states: torch.Tensor):
        def base_fn():
            return F.linear(
                hidden_states, self.weight, bias=getattr(self.base_layer, "bias", None)
            )

        if self.lora_active:
            return self.lora_backend.forward_with_base(
                self,
                hidden_states,
                base_fn,
                self.lm_head_A_buffer,
                self.lm_head_B_buffer,
                self.output_offset,
                self.lora_offsets,
                kind=DenseLoraKind.LM_HEAD,
                pruned_batch_info=self._get_lm_head_batch_info(hidden_states.shape[0]),
            )
        return base_fn()

    # ------------------------------------------------------------------
    # Multi-pass lm_head support (chunked logprobs)
    # ------------------------------------------------------------------

    def set_lm_head_pass(self, pass_idx: int):
        """Set the active lm_head pass index before a logprobs chunk.

        Called by InputLogprobProcessor._forward_by_chunk() before
        each chunk's _get_logits call.  _get_lm_head_batch_info() will
        resolve to lm_head_pass_batch_infos[pass_idx].
        """
        self.lora_backend._lm_head_pass_idx = pass_idx

    def reset_lm_head_pass(self):
        """Reset the lm_head pass index after all passes are done."""
        self.lora_backend._lm_head_pass_idx = None

    def slice_lora_a_weights(self, A: torch.Tensor):
        # LoRA A weights (rank, hidden_size) are kept unsharded.
        # Each rank receives full hidden_states, so A operates on full input.
        return A

    def slice_lora_b_weights(self, B: torch.Tensor):
        # lm_head is column-parallel: each rank produces vocab_size/tp_size (shard_vocab_size)
        # logits.  LoRA B (vocab_size, rank) must be sliced along the vocab
        # dimension to match the sharded base output.
        # Uses the base layer's shard_indices for the actual vocab range on
        # this rank, staying consistent with base model weight sharding.
        tp_size = self.base_layer.tp_size if hasattr(self.base_layer, "tp_size") else 1
        if tp_size <= 1:
            return B
        start_idx = self.base_layer.shard_indices.org_vocab_start_index
        end_idx = self.base_layer.shard_indices.org_vocab_end_index
        return B[start_idx:end_idx, :]


class ColumnParallelLinearWithLoRA(BaseLayerWithLoRA):
    def __init__(
        self,
        base_layer: ColumnParallelLinear,
        lora_backend: BaseLoRABackend,
    ) -> None:
        super().__init__(base_layer, lora_backend)
        shard_size = self.base_layer.output_partition_sizes[0]
        offsets = [0, shard_size]
        self.output_offset = torch.tensor(
            offsets,
            dtype=torch.int32,
            device=next(self.base_layer.parameters()).device,
        )
        self.output_offset_cpu = torch.tensor(
            offsets,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )

    def set_lora_info(
        self,
        A_buffer: torch.Tensor,
        B_buffer: torch.Tensor,
    ):
        self.set_lora = True
        self.A_buffer = A_buffer
        self.B_buffer = B_buffer
        self.lora_a, self.lora_b = A_buffer, B_buffer
        self.lora_offsets = tuple(self.output_offset_cpu.tolist())

    def apply_lora(self, base_output: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        lora_a_output = self.lora_backend.run_lora_a_sgemm(x, self.A_buffer)
        lora_output = self.lora_backend.run_lora_b_sgemm(
            x=lora_a_output,
            weights=self.B_buffer,
            output_offset=self.output_offset,
            output_offset_cpu=self.output_offset_cpu,
            base_output=base_output,
        )
        return lora_output

    def start_lora_a_overlap(self, x: torch.Tensor) -> None:
        if self.lora_backend.supports_lora_a_overlap:
            self.lora_backend.start_lora_a_overlap(x, self.A_buffer)

    def apply_grouped_lora(
        self, base_output: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        """LoRA of a grouped projection, ``[tokens, groups, in]`` -> ``[tokens, groups, out]``.

        Group ``g`` meets only row block ``g`` of the weight (DeepSeek-V4's ``wo_a``),
        so its delta is ``B_g @ A @ x_g``: one ``A`` for every group, ``B`` split by group.
        """
        if not self.lora_active:
            return base_output
        num_tokens, num_groups, _ = x.shape
        a_info, b_info = self.lora_backend.grouped_sgemm_batch_infos(
            num_groups, num_tokens
        )
        # group-major rows keep each group's tokens contiguous, as the segments expect;
        # with one local group reshape would keep the sliced rows' stride
        lora_a_output = self.lora_backend.run_lora_a_sgemm(
            x.transpose(0, 1).contiguous().view(num_groups * num_tokens, -1),
            self.A_buffer,
            pruned_batch_info=a_info,
        )
        num_loras, _, rank = self.B_buffer.shape
        lora_output = self.lora_backend.run_lora_b_sgemm(
            lora_a_output,
            self.B_buffer.view(num_loras * num_groups, -1, rank),
            pruned_batch_info=b_info,
        )
        return base_output + lora_output.view(num_groups, num_tokens, -1).transpose(
            0, 1
        )

    def forward(self, input_: torch.Tensor):
        # duplicate the logic in ColumnParallelLinear
        lora_active = self.lora_active
        if lora_active:
            self.start_lora_a_overlap(input_)

        bias = self.base_layer.bias if not self.base_layer.skip_bias_add else None

        def base_fn():
            return self.base_layer.quant_method.apply(self.base_layer, input_, bias)

        if lora_active:
            output_parallel = self.lora_backend.forward_with_base(
                self,
                input_,
                base_fn,
                self.lora_a,
                self.lora_b,
                self.output_offset,
                self.lora_offsets,
            )
        else:
            output_parallel = base_fn()

        if self.base_layer.gather_output:
            output = tensor_model_parallel_all_gather(output_parallel)
        else:
            output = output_parallel
        output_bias = self.base_layer.bias if self.base_layer.skip_bias_add else None
        return output, output_bias

    def slice_lora_a_weights(self, A: torch.Tensor):
        return A

    def slice_lora_b_weights(self, B: torch.Tensor):
        local_tp_rank = get_group_rank_size(self.base_layer.tp_group)[0]
        shard_size = self.base_layer.output_partition_sizes[0]
        start_idx = local_tp_rank * shard_size
        end_idx = (local_tp_rank + 1) * shard_size
        B = B[start_idx:end_idx, :]
        return B


class MergedColumnParallelLinearWithLoRA(ColumnParallelLinearWithLoRA):
    def __init__(
        self,
        base_layer: MergedColumnParallelLinear,
        lora_backend: BaseLoRABackend,
    ) -> None:
        super().__init__(base_layer, lora_backend)
        self.n_slices = len(self.base_layer.output_partition_sizes)

    def set_lora_info(
        self,
        A_buffer: torch.Tensor,
        B_buffer: torch.Tensor,
    ):
        self.set_lora = True
        self.A_buffer = A_buffer
        self.B_buffer = B_buffer

        # Build cumulative output offsets from the first `lora_n_slices`
        # base partitions. `lora_n_slices` may be smaller than self.n_slices
        # when only a subset of partitions are LoRA'd (e.g. Mamba in_proj
        # has 5 partitions but stacked_multiply=2), so we can't precompute
        # these in __init__.
        lora_n_slices = self._get_lora_n_slices()
        if lora_n_slices <= 0 or lora_n_slices > self.n_slices:
            raise ValueError(
                f"Invalid LoRA slice count {lora_n_slices} for "
                f"{self.n_slices} base output partitions."
            )
        partition_sizes = list(self.base_layer.output_partition_sizes[:lora_n_slices])
        offsets = [0]
        for ps in partition_sizes:
            offsets.append(offsets[-1] + ps)
        if offsets[-1] != B_buffer.shape[-2]:
            raise ValueError(
                f"LoRA B output dim {B_buffer.shape[-2]} does not match "
                f"base partition prefix dim {offsets[-1]} for {lora_n_slices} slices."
            )
        self.output_offset = torch.tensor(
            offsets,
            dtype=torch.int32,
            device=next(self.base_layer.parameters()).device,
        )
        self.output_offset_cpu = self.output_offset.cpu().pin_memory()
        self.max_out_dim = max(partition_sizes)
        self.use_gate_up_lora = (
            lora_n_slices == 2 and partition_sizes[0] == partition_sizes[1]
        )
        self.lora_a, self.lora_b = A_buffer, B_buffer
        self.lora_offsets = tuple(offsets)

    def _get_lora_n_slices(self) -> int:
        """Actual number of LoRA slices from the buffer shapes.

        May differ from self.n_slices (base layer partitions) when only a
        subset of partitions are LoRA'd (e.g. Mamba in_proj has 5 partitions
        but stacked_multiply=2).
        """
        lora_rank = self.B_buffer.shape[-1]
        if lora_rank == 0:
            return self.n_slices
        return self.A_buffer.shape[-2] // lora_rank

    def apply_lora(self, base_output: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        lora_n_slices = self._get_lora_n_slices()
        if lora_n_slices == 2 and self.use_gate_up_lora:
            lora_output = self.lora_backend.run_gate_up_lora(
                x=x,
                gate_up_lora_a=self.A_buffer,
                gate_up_lora_b=self.B_buffer,
                output_offset=self.output_offset,
                output_offset_cpu=self.output_offset_cpu,
                base_output=base_output,
            )
        else:
            lora_output = self.lora_backend.run_qkv_lora(
                x=x,
                qkv_lora_a=self.A_buffer,
                qkv_lora_b=self.B_buffer,
                output_offset=self.output_offset,
                output_offset_cpu=self.output_offset_cpu,
                max_qkv_out_dim=self.max_out_dim,
                base_output=base_output,
                n_slices=lora_n_slices,
            )
        return lora_output

    def start_lora_a_overlap(self, x: torch.Tensor) -> None:
        if self.lora_backend.supports_lora_a_overlap:
            self.lora_backend.start_lora_a_overlap(
                x, self.A_buffer, num_slices=self._get_lora_n_slices()
            )

    def slice_lora_a_weights(self, A: torch.Tensor):
        return A

    def slice_lora_b_weights(self, B: torch.Tensor):
        slices = []
        offset = 0
        for member, full_size in enumerate(self.base_layer.output_sizes):
            slices.append(
                self.slice_lora_b_member(member, B[offset : offset + full_size, :])
            )
            offset += full_size
        return torch.concat(slices, dim=0)

    def lora_b_member_full_rows(self) -> Tuple[int, ...]:
        """Adapter-side lora_B rows of each member (partition), in slot order."""
        return tuple(self.base_layer.output_sizes)

    def lora_b_member_local_offsets(self) -> Tuple[int, ...]:
        """Where each member's rows start in this rank's lora_B."""
        offsets = [0]
        for part_size in self.base_layer.output_partition_sizes[:-1]:
            offsets.append(offsets[-1] + part_size)
        return tuple(offsets)

    def slice_lora_b_member(self, member: int, B: torch.Tensor) -> torch.Tensor:
        """This rank's rows of one member's full lora_B."""
        part_size = self.base_layer.output_partition_sizes[member]
        start_idx = get_group_rank_size(self.base_layer.tp_group)[0] * part_size
        return B[start_idx : start_idx + part_size, :]


class InklingQKVRLinearWithLoRA(MergedColumnParallelLinearWithLoRA):
    """LoRA wrapper for Inkling's fused q/k/v/r projection.

    The base layer replicates K/V at load when attn_tp_size > num_kv_heads. The
    adapter LoRA-B is stacked at the *unreplicated* sizes ``[q | k | v | r]`` (with
    k, v = head_dim * num_kv_heads), so we slice the K/V blocks with replication —
    each rank takes its kv-head's rows — to match the replicated base output. q and r
    are head-partitioned uniformly. LoRA-A stays unsharded (inherited).
    """

    def slice_lora_b_weights(self, B: torch.Tensor):
        members = torch.split(B, self.lora_b_member_full_rows(), dim=0)
        return torch.concat(
            [
                self.slice_lora_b_member(i, member_b)
                for i, member_b in enumerate(members)
            ],
            dim=0,
        )

    def lora_b_member_full_rows(self) -> Tuple[int, ...]:
        bl = self.base_layer
        q_size = bl.inkling_head_dim * bl.inkling_num_heads
        kv_size = bl.inkling_head_dim * bl.inkling_num_kv_heads
        return q_size, kv_size, kv_size, bl.inkling_d_rel * bl.inkling_num_heads

    def _lora_b_member_local_rows(self) -> Tuple[int, ...]:
        bl = self.base_layer
        q_size, kv_size, _, r_size = self.lora_b_member_full_rows()
        tp = get_group_rank_size(bl.tp_group)[1]
        kv_local = (
            bl.inkling_head_dim if tp > bl.inkling_num_kv_heads else kv_size // tp
        )
        return q_size // tp, kv_local, kv_local, r_size // tp

    def lora_b_member_local_offsets(self) -> Tuple[int, ...]:
        q_local, kv_local, _, _ = self._lora_b_member_local_rows()
        return 0, q_local, q_local + kv_local, q_local + 2 * kv_local

    def slice_lora_b_member(self, member: int, B: torch.Tensor) -> torch.Tensor:
        bl = self.base_layer
        tp_rank, tp = get_group_rank_size(bl.tp_group)
        local_rows = self._lora_b_member_local_rows()[member]
        if member in (1, 2) and tp > bl.inkling_num_kv_heads:
            # Replicate: each rank takes the single kv-head it shares (mirrors #15).
            shard = tp_rank // (tp // bl.inkling_num_kv_heads)
        else:
            shard = tp_rank
        return B[shard * local_rows : (shard + 1) * local_rows, :]


class QKVParallelLinearWithLoRA(ColumnParallelLinearWithLoRA):
    def __init__(
        self,
        base_layer: QKVParallelLinear,
        lora_backend: BaseLoRABackend,
    ) -> None:
        super().__init__(base_layer, lora_backend)
        q_proj_shard_size = self.base_layer.q_proj_shard_size
        kv_proj_shard_size = self.base_layer.kv_proj_shard_size
        v_proj_shard_size = self.base_layer.v_proj_shard_size
        offsets = [
            0,
            q_proj_shard_size,
            q_proj_shard_size + kv_proj_shard_size,
            q_proj_shard_size + kv_proj_shard_size + v_proj_shard_size,
        ]
        self.output_offset = torch.tensor(
            offsets,
            dtype=torch.int32,
            device=next(self.base_layer.parameters()).device,
        )
        self.output_offset_cpu = torch.tensor(
            offsets,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )

        # For computing number of launched blocks
        self.max_qkv_out_dim = max(
            q_proj_shard_size, kv_proj_shard_size, v_proj_shard_size
        )

    def set_lora_info(
        self,
        A_buffer_qkv: torch.Tensor,
        B_buffer_qkv: torch.Tensor,
    ):
        self.set_lora = True
        self.A_buffer_qkv = A_buffer_qkv
        self.B_buffer_qkv = B_buffer_qkv
        self.lora_a, self.lora_b = A_buffer_qkv, B_buffer_qkv
        self.lora_offsets = tuple(self.output_offset_cpu.tolist())

    def apply_lora(self, base_output: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        lora_output = self.lora_backend.run_qkv_lora(
            x=x,
            qkv_lora_a=self.A_buffer_qkv,
            qkv_lora_b=self.B_buffer_qkv,
            base_output=base_output,
            output_offset=self.output_offset,
            output_offset_cpu=self.output_offset_cpu,
            max_qkv_out_dim=self.max_qkv_out_dim,
        )

        return lora_output

    def start_lora_a_overlap(self, x: torch.Tensor) -> None:
        if self.lora_backend.supports_lora_a_overlap:
            self.lora_backend.start_lora_a_overlap(x, self.A_buffer_qkv, num_slices=3)

    def slice_lora_a_weights(self, A: torch.Tensor):
        return A

    def slice_lora_b_weights(self, B: torch.Tensor) -> torch.Tensor:
        members = torch.split(B, self.lora_b_member_full_rows(), dim=0)
        return torch.concat(
            [
                self.slice_lora_b_member(i, member_b)
                for i, member_b in enumerate(members)
            ],
            dim=0,
        )

    def lora_b_member_full_rows(self) -> Tuple[int, ...]:
        """Adapter-side q/k/v lora_B rows, at the unreplicated kv heads."""
        base_layer = self.base_layer
        q_size = base_layer.total_num_heads * base_layer.head_size
        k_size = base_layer.total_num_kv_heads * base_layer.head_size
        v_size = base_layer.total_num_kv_heads * base_layer.v_head_size
        return q_size, k_size, v_size

    def lora_b_member_local_offsets(self) -> Tuple[int, ...]:
        q_shard = self.base_layer.q_proj_shard_size
        kv_shard = self.base_layer.kv_proj_shard_size
        return 0, q_shard, q_shard + kv_shard

    def slice_lora_b_member(self, member: int, B: torch.Tensor) -> torch.Tensor:
        base_layer = self.base_layer
        if member == 0:
            shard_size = base_layer.q_proj_shard_size
            shard = get_group_rank_size(base_layer.tp_group)[0]
        else:
            shard_size = (
                base_layer.kv_proj_shard_size
                if member == 1
                else base_layer.v_proj_shard_size
            )
            kv_tp_rank, _ = get_group_rank_size(base_layer.kv_tp_group)
            shard = kv_tp_rank // base_layer.num_kv_head_replicas
        return B[shard * shard_size : (shard + 1) * shard_size, :]


class RowParallelLinearWithLoRA(BaseLayerWithLoRA):
    def __init__(
        self,
        base_layer: RowParallelLinear,
        lora_backend: BaseLoRABackend,
    ) -> None:
        super().__init__(base_layer, lora_backend)

    def set_lora_info(self, A_buffer: torch.Tensor, B_buffer: torch.Tensor):
        self.set_lora = True
        self.A_buffer = A_buffer
        self.B_buffer = B_buffer
        output_size = self.base_layer.output_size
        offsets = [0, output_size]
        self.output_offset = torch.tensor(
            offsets,
            dtype=torch.int32,
            device=next(self.base_layer.parameters()).device,
        )
        self.output_offset_cpu = torch.tensor(
            offsets,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lora_a, self.lora_b = A_buffer, B_buffer
        self.lora_offsets = tuple(offsets)

    def apply_lora(self, base_output: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        lora_a_output = self.lora_backend.run_lora_a_sgemm(x, self.A_buffer)
        lora_output = self.lora_backend.run_lora_b_sgemm(
            x=lora_a_output,
            weights=self.B_buffer,
            output_offset=self.output_offset,
            output_offset_cpu=self.output_offset_cpu,
            base_output=base_output,
        )
        return lora_output

    def start_lora_a_overlap(self, x: torch.Tensor) -> None:
        if self.lora_backend.supports_lora_a_overlap:
            self.lora_backend.start_lora_a_overlap(x, self.A_buffer)

    def forward(self, input_: torch.Tensor, skip_all_reduce=False, forward_batch=None):
        tp_rank, tp_size = get_group_rank_size(self.base_layer.tp_group)
        if self.base_layer.input_is_parallel:
            input_parallel = input_
        else:
            splitted_input = split_tensor_along_last_dim(input_, num_partitions=tp_size)
            input_parallel = splitted_input[tp_rank].contiguous()

        # K3 gates o_proj's input in a forward patch this path bypasses; apply it here
        if hasattr(self.base_layer, "lora_input_transform"):
            input_parallel = self.base_layer.lora_input_transform(input_parallel)

        lora_active = self.lora_active
        if lora_active:
            self.start_lora_a_overlap(input_parallel)

        bias_ = (
            None
            if (tp_rank > 0 or self.base_layer.skip_bias_add)
            else self.base_layer.bias
        )

        def base_fn():
            return self.base_layer.quant_method.apply(
                self.base_layer, input_parallel, bias=bias_
            )

        should_reduce = (
            self.base_layer.reduce_results
            and tp_size > 1
            and not skip_all_reduce
            and not should_skip_mlp_all_reduce()
        )

        # Match the base layer's reduce group: layers built with
        # use_dp_attention_reduce are sharded over the attn-TP group, so
        # reducing over the global TP group would mix tokens across DP groups.
        if self.base_layer.use_dp_attention_reduce:
            all_reduce = get_parallel().attn_tp_group.all_reduce
        else:
            all_reduce = tensor_model_parallel_all_reduce
        if lora_active:
            output_ = self.lora_backend.forward_with_base(
                self,
                input_parallel,
                base_fn,
                self.lora_a,
                self.lora_b,
                self.output_offset,
                self.lora_offsets,
                all_reduce=all_reduce if should_reduce else None,
            )
        elif should_reduce:
            output_ = all_reduce(base_fn())
        else:
            output_ = base_fn()

        output_bias = self.base_layer.bias if self.base_layer.skip_bias_add else None
        return output_, output_bias

    def slice_lora_a_weights(self, A: torch.Tensor):
        local_tp_rank, _ = get_group_rank_size(self.base_layer.tp_group)
        shard_size = self.base_layer.input_size_per_partition
        start_idx = local_tp_rank * shard_size
        end_idx = (local_tp_rank + 1) * shard_size
        A = A[:, start_idx:end_idx].contiguous()
        return A

    def slice_lora_b_weights(self, B: torch.Tensor):
        return B


class ReplicatedLinearWithLoRA(BaseLayerWithLoRA):
    """LoRA wrapper for ReplicatedLinear (no TP sharding).

    Used for DeepSeek MLA's fused_qkv_a_proj_with_mqa, which fuses
    q_a_proj and kv_a_proj_with_mqa into a single replicated linear.
    The two sub-projections have unequal output dimensions, so we use
    the N-component fused kernel (run_qkv_lora) with n_slices=2 to
    handle the split inside the triton kernel rather than in Python.

    ``first_output_dim`` (set by LoRAManager after construction) marks the
    boundary between the first and second sub-projection in the output.
    """

    first_output_dim: int = 0

    def __init__(
        self,
        base_layer: ReplicatedLinear,
        lora_backend: BaseLoRABackend,
    ) -> None:
        super().__init__(base_layer, lora_backend)
        self.output_size = base_layer.output_size

    def set_lora_info(self, A_buffer: torch.Tensor, B_buffer: torch.Tensor):
        self.set_lora = True
        self.A_buffer = A_buffer
        self.B_buffer = B_buffer
        first_dim = self.first_output_dim
        if first_dim > 0:
            second_dim = B_buffer.shape[-2] - first_dim
            self._output_offset = torch.tensor(
                [0, first_dim, first_dim + second_dim],
                dtype=torch.int32,
                device=B_buffer.device,
            )
            self._max_out_dim = max(first_dim, second_dim)
        else:
            # Single-projection path: csgmv backend requires an explicit
            # slice_offsets tensor of shape [0, output_dim].
            self._output_offset = torch.tensor(
                [0, B_buffer.shape[-2]],
                dtype=torch.int32,
                device=B_buffer.device,
            )
        self._output_offset_cpu = self._output_offset.cpu()
        self.lora_a, self.lora_b = A_buffer, B_buffer
        self.lora_offsets = tuple(self._output_offset.tolist())

    def apply_lora(self, base_output: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        first_dim = self.first_output_dim

        if first_dim == 0:
            # Simple single-projection (e.g. fc1_latent_proj, fc2_latent_proj)
            lora_a_output = self.lora_backend.run_lora_a_sgemm(x, self.A_buffer)
            lora_output = self.lora_backend.run_lora_b_sgemm(
                x=lora_a_output,
                weights=self.B_buffer,
                output_offset=self._output_offset,
                output_offset_cpu=self._output_offset_cpu,
                base_output=base_output,
            )
            return lora_output

        # Use the fused N-component kernel with n_slices=2 to handle the
        # split inside the triton kernel, avoiding Python-level splitting
        # which breaks when adapter rank < max_lora_rank.
        lora_output = self.lora_backend.run_qkv_lora(
            x=x,
            qkv_lora_a=self.A_buffer,
            qkv_lora_b=self.B_buffer,
            output_offset=self._output_offset,
            output_offset_cpu=self._output_offset_cpu,
            max_qkv_out_dim=self._max_out_dim,
            base_output=base_output,
            n_slices=2,
        )
        return lora_output

    def forward(self, x: torch.Tensor):
        bias = self.base_layer.bias if not self.base_layer.skip_bias_add else None

        def base_fn():
            return self.base_layer.quant_method.apply(self.base_layer, x, bias)

        if self.lora_active:
            output = self.lora_backend.forward_with_base(
                self,
                x,
                base_fn,
                self.lora_a,
                self.lora_b,
                self._output_offset,
                self.lora_offsets,
            )
        else:
            output = base_fn()
        output_bias = self.base_layer.bias if self.base_layer.skip_bias_add else None
        return output, output_bias

    def slice_lora_a_weights(self, A: torch.Tensor):
        return A

    def slice_lora_b_weights(self, B: torch.Tensor):
        return B

    def lora_b_member_full_rows(self) -> Tuple[int, ...]:
        return self.first_output_dim, self.output_size - self.first_output_dim

    def lora_b_member_local_offsets(self) -> Tuple[int, ...]:
        return 0, self.first_output_dim

    def slice_lora_b_member(self, member: int, B: torch.Tensor) -> torch.Tensor:
        return B


class FusedMoEWithLoRA(BaseLayerWithLoRA):
    """
    Wrapper around FusedMoE that integrates LoRA into the MoE computation.

    Design: LoRA deltas are added at specific points in the MoE forward pass:
    1. After gate_up projection, BEFORE activation (halfway through)
    2. After down projection, BEFORE final reduction

    This follows the vLLM/HF approach where LoRA is fused into the computation
    rather than computed independently and added at the end.
    """

    def __init__(
        self,
        base_layer: FusedMoE,
        lora_backend: BaseLoRABackend,
        *,
        experts_shared_outer_loras: bool = False,
        max_lora_rank: Optional[int] = None,
    ):
        # initializes FusedMoE with its own moe_runner for base path
        super().__init__(base_layer, lora_backend)

        lora_backend.is_moe_lora = True

        # Match the factor layout and physical rank allocated by the memory pool.
        self.experts_shared_outer_loras: bool = experts_shared_outer_loras
        self.lora_use_virtual_experts: bool = False
        # Forward for the model's own forward-path dispatch — the outer model
        # reads several FusedMoE attributes (e.g. `self.experts.moe_runner_config`,
        # `self.experts.dispatcher`, `self.experts.num_local_experts`,
        # `self.experts.quant_method`) directly on the wrapper. Quant
        # post-processing iterators skip LoRA wrappers via
        # `isinstance(module, BaseLayerWithLoRA)` so the packed params on the
        # inner FusedMoE get processed there, not here.
        self.quant_method = base_layer.quant_method
        self.runner = base_layer.runner
        self.moe_runner_config = base_layer.moe_runner_config
        # Don't let the MoE runner overwrite hidden_states with its output:
        # dual-stream forwards (e.g. DeepseekV2MoE.forward_normal_dual_stream)
        # read hidden_states for the shared experts on the alt stream, and
        # losing that race corrupts long generations.
        self.moe_runner_config.inplace = False
        self.dispatcher = base_layer.dispatcher
        self.num_local_experts = base_layer.num_local_experts
        self.should_fuse_routed_scaling_factor_in_topk = (
            base_layer.should_fuse_routed_scaling_factor_in_topk
        )
        # The LoRA forward has no deferred-finalize variant.
        self.supports_deferred_finalize = False
        self.supports_routed_deferred_finalize = False
        if hasattr(base_layer, "scheme"):
            self.scheme = base_layer.scheme

        # Model weight loaders read the owner partitions off `self.experts`, i.e. this wrapper.
        self.moe_tp_size = base_layer.moe_tp_size
        self.moe_tp_rank = base_layer.moe_tp_rank
        self.moe_ep_size = base_layer.moe_ep_size
        self.moe_ep_rank = base_layer.moe_ep_rank

        self.tp_size = base_layer.moe_tp_size
        self.tp_rank = base_layer.moe_tp_rank
        self.intermediate_size_per_partition = (
            base_layer.intermediate_size_per_partition
        )
        # K3 sets gemm1_alpha (SiTU beta) but loads w1/w3 contiguously (gate_up_interleaved=False)
        self._uses_interleaved_gate_up = (
            base_layer.moe_runner_config.gemm1_alpha is not None
            and base_layer.moe_runner_config.gate_up_interleaved
        )

        from sglang.srt.layers.moe import MoeRunnerBackend
        from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
        from sglang.srt.layers.moe.utils import get_moe_runner_backend

        # Explicit LoRA engines take precedence over the base layer's vendor runner.
        global_backend = get_moe_runner_backend()
        if (
            global_backend.is_lora()
            or global_backend.is_experimental_sgl_trtllm()
            or global_backend.is_experimental_sgl_marlin()
        ):
            runner_backend = global_backend
        elif base_layer.runner is not None:
            runner_backend = base_layer.runner.runner_backend
        elif not global_backend.is_auto():
            runner_backend = global_backend
        else:
            runner_backend = MoeRunnerBackend.TRITON

        # Unquantized layers have no marlin-repacked weights, so run their LoRA
        # on Triton. Inkling shared experts use InklingBatchDenseMLP directly
        # and never reach this wrapper.
        if runner_backend.is_marlin():
            from sglang.srt.layers.quantization.unquant import (
                UnquantizedFusedMoEMethod,
            )

            if isinstance(base_layer.quant_method, UnquantizedFusedMoEMethod):
                runner_backend = MoeRunnerBackend.TRITON

        self._lora_runner_backend = runner_backend
        if (lora_backend.name == "triton_v2") != runner_backend.is_lora():
            raise ValueError(
                "Routed MoE LoRA must pair --lora-backend triton_v2 with "
                "--moe-runner-backend lora_cutedsl, lora_triton, or lora_marlin; "
                "mixing new and legacy LoRA backends is unsupported"
            )
        if runner_backend.is_lora():
            from sglang.srt.lora.moe.runner import MoeLoraRunner

            self._moe_lora_runner = MoeLoraRunner.from_layer(
                base_layer,
                workspace=lora_backend.lora_workspace,
                is_shared_outer=experts_shared_outer_loras,
                physical_rank=max_lora_rank,
            )
            derived = self._moe_lora_runner.derived_base_weights
            if derived is not None:
                self._derived_weight_cache_error = (
                    "Online weight updates are not supported while the MoE LoRA "
                    f"runner holds {derived} derived from the base weights; "
                    "restart to change the base weights."
                )
            # Keep dispatch, combine, and distributed reduction in the base layer.
            self._base_run_moe_core = base_layer.run_moe_core
            base_layer.run_moe_core = (
                self._run_moe_core_base_only
                if max_lora_rank is None
                else self._run_moe_core_with_lora
            )
            return

        if runner_backend.is_experimental_sgl_trtllm():
            from sglang.srt.lora.trtllm_lora_temp.lora_layer import (
                init_experimental_sgl_trtllm_lora,
            )

            init_experimental_sgl_trtllm_lora(self, base_layer)
            return
        if runner_backend.is_experimental_sgl_marlin():
            from sglang.srt.lora.marlin_lora_temp.lora_layer import (
                init_experimental_sgl_marlin_lora,
            )

            init_experimental_sgl_marlin_lora(self, base_layer)
            return
        # ===== END TO BE REFACTORED ====

        self._lora_runner = MoeRunner(
            runner_backend,
            base_layer.moe_runner_config,
            lora_enabled=True,
        )

        if runner_backend.is_marlin():
            assert hasattr(base_layer.quant_method, "get_marlin_quant_info"), (
                f"Marlin MoE backend requires a quant method exposing "
                f"get_marlin_quant_info, got {type(base_layer.quant_method).__name__}"
            )
            self._quant_info = base_layer.quant_method.get_marlin_quant_info(base_layer)
        elif runner_backend.is_triton():
            assert base_layer.quant_method is not None, "Quant method must be set"
            self._quant_info = base_layer.quant_method.get_triton_quant_info(base_layer)
        else:
            assert base_layer.quant_method is not None, "Quant method must be set"
            self._quant_info = base_layer.quant_method.get_moe_quant_info(
                base_layer, runner_backend
            )
            if runner_backend.is_deep_gemm():
                from sglang.srt.layers.moe.moe_runner.deep_gemm import (
                    DeepGemmRunnerCore,
                )

                DeepGemmRunnerCore.check_lora_supported(
                    base_layer.moe_runner_config, self._quant_info.w13_weight.dtype
                )

    def reserve_lora_stage_slab(self, **kwargs) -> None:
        """MoeLoraRunner.reserve_stage_slab; other runners keep no stage slab."""
        if self._lora_runner_backend.is_lora():
            self._moe_lora_runner.reserve_stage_slab(**kwargs)

    def set_lora_info(
        self,
        gate_up_lora_a_weights: torch.Tensor,
        gate_up_lora_b_weights: torch.Tensor,
        down_lora_a_weights: torch.Tensor = None,
        down_lora_b_weights: torch.Tensor = None,
    ):
        """Set LoRA weight tensors from memory pool."""
        self.set_lora = True
        self.gate_up_lora_a_weights = gate_up_lora_a_weights
        self.gate_up_lora_b_weights = gate_up_lora_b_weights
        self.down_lora_a_weights = down_lora_a_weights
        self.down_lora_b_weights = down_lora_b_weights

    def _get_lora_info(self):
        """Build the legacy engine's batch payload."""
        from sglang.srt.lora.lora_moe_runners import LoRAInfo

        batch_info = self.lora_backend.get_batch_info(LoRABatchLayout.TP_GLOBAL)
        assert batch_info is not None

        lora_ranks = batch_info.lora_ranks
        max_lora_rank = self.down_lora_a_weights.shape[2]
        cg_buffers = (
            self.lora_backend.prefill_moe_cg_buffers
            if batch_info is self.lora_backend.prefill_cuda_graph_batch_info
            else getattr(self.lora_backend, "moe_cg_buffers", None)
        )
        moe_lora_info = batch_info.moe_lora_info
        assert moe_lora_info is not None

        # Single source of truth: lora_manager precomputes this per-batch from
        # the Python weight_indices list, no GPU sync needed.
        has_active_lora = bool(getattr(batch_info, "has_active_lora", False))

        if self._lora_runner_backend.is_experimental_sgl_trtllm() or (
            self._lora_runner_backend.is_experimental_sgl_marlin()
        ):
            num_experts = (
                self.down_lora_a_weights.shape[1]
                if self.down_lora_a_weights is not None
                else self.base_layer.num_local_experts
            )
        else:
            num_experts = self.base_layer.num_experts

        return LoRAInfo(
            gate_up_lora_a_weights=self.gate_up_lora_a_weights,
            gate_up_lora_b_weights=self.gate_up_lora_b_weights,
            down_lora_a_weights=self.down_lora_a_weights,
            down_lora_b_weights=self.down_lora_b_weights,
            seg_indptr=moe_lora_info.seg_indptr,
            req_to_lora=moe_lora_info.req_to_lora,
            lora_ranks=lora_ranks,
            adapter_enabled=moe_lora_info.adapter_enabled,
            token_lora_mapping=moe_lora_info.token_lora_mapping,
            max_lora_rank=max_lora_rank,
            num_experts=num_experts,
            has_active_lora=has_active_lora,
            experts_shared_outer_loras=self.experts_shared_outer_loras,
            cg_buffers=cg_buffers,
            lora_use_virtual_experts=self.lora_use_virtual_experts,
        )

    def forward(self, hidden_states: torch.Tensor, topk_output: TopKOutput, **kwargs):
        """
        Forward pass with integrated LoRA computation.

        LoRA deltas are added at the correct points inside the MoE computation:
        1. After gate_up projection, before activation
        2. After down projection, before final reduction
        """
        # The lora_* path replaces run_moe_core inside the base forward.
        if (
            self.lora_backend.get_batch_info(LoRABatchLayout.TP_GLOBAL) is None
            or self._lora_runner_backend.is_lora()
        ):
            return self.base_layer.forward(hidden_states, topk_output, **kwargs)

        # Build LoRA info for this batch
        lora_info = self._get_lora_info()

        # run lora moe_runner
        return self._forward_with_lora(hidden_states, topk_output, lora_info, **kwargs)

    def run_moe_core(self, dispatch_output: DispatchOutput) -> CombineInput:
        """The expert computation between dispatch and combine, for models
        that dispatch and combine themselves."""
        if (
            self._lora_runner_backend.is_lora()
            or self.lora_backend.get_batch_info(LoRABatchLayout.TP_GLOBAL) is None
        ):
            # The lora_* backends patched the base layer's run_moe_core.
            return self.base_layer.run_moe_core(dispatch_output=dispatch_output)
        if (
            self._lora_runner_backend.is_experimental_sgl_trtllm()
            or self._lora_runner_backend.is_experimental_sgl_marlin()
        ):
            raise NotImplementedError(
                "Experimental MoE LoRA engines run only through forward()"
            )
        return self._lora_runner.run(
            dispatch_output, self._quant_info, lora_info=self._get_lora_info()
        )

    def _run_moe_core_base_only(self, dispatch_output):
        batch_info = self.lora_backend.get_batch_info(LoRABatchLayout.TP_GLOBAL)
        return self._moe_lora_runner.run_base_only(
            dispatch_output,
            is_prefill=batch_info is not None and batch_info.is_prefill,
            use_cuda_graph=batch_info is not None and batch_info.use_graph_workspace,
        )

    def _run_moe_core_with_lora(self, dispatch_output):
        batch_info = self.lora_backend.get_batch_info(LoRABatchLayout.TP_GLOBAL)
        if batch_info is None:
            if dispatch_output.hidden_states.shape[0] == 0:
                return self._moe_lora_runner.run_base_only(
                    dispatch_output, is_prefill=False, use_cuda_graph=False
                )
            return self._base_run_moe_core(dispatch_output=dispatch_output)
        from sglang.srt.lora.moe.runner import MoeLoraBatch

        return self._moe_lora_runner.run(
            dispatch_output,
            MoeLoraBatch(
                gate_up_lora_a=self.gate_up_lora_a_weights,
                gate_up_lora_b=self.gate_up_lora_b_weights,
                down_lora_a=self.down_lora_a_weights,
                down_lora_b=self.down_lora_b_weights,
                token_lora_mapping=batch_info.token_slots[: batch_info.num_tokens],
                use_cuda_graph=batch_info.use_graph_workspace,
                is_prefill=batch_info.is_prefill,
            ),
        )

    def _forward_with_lora(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        lora_info,
        **kwargs,
    ):
        """
        Run MoE forward with LoRA integration at the correct points.
        """
        # Get the base layer's dispatch and combine logic
        base_layer = self.base_layer

        # Dispatch tokens (doesn't do much in the LoRA case)
        dispatch_output = base_layer.dispatcher.dispatch(
            hidden_states=hidden_states, topk_output=topk_output
        )

        # Use pre-computed quant info (doesn't change so not sure why we need to pass it in every time)
        quant_info = self._quant_info
        quant_info.expert_map = getattr(
            base_layer.dispatcher, "local_expert_mapping", None
        )

        # ===== TO BE REFACTORED ====
        if self._lora_runner_backend.is_experimental_sgl_trtllm():
            from sglang.srt.lora.trtllm_lora_temp.lora_layer import (
                dispatch_experimental_sgl_trtllm_lora,
            )

            combine_input = dispatch_experimental_sgl_trtllm_lora(
                dispatch_output, quant_info, base_layer, lora_info
            )
        elif self._lora_runner_backend.is_experimental_sgl_marlin():
            from sglang.srt.lora.marlin_lora_temp.lora_layer import (
                dispatch_experimental_sgl_marlin_lora,
            )

            combine_input = dispatch_experimental_sgl_marlin_lora(
                dispatch_output,
                quant_info,
                base_layer,
                lora_info,
            )
        # ===== END TO BE REFACTORED ====
        else:
            combine_input = self._lora_runner.run(
                dispatch_output, quant_info, lora_info=lora_info
            )

        final_hidden_states = base_layer.dispatcher.combine(combine_input=combine_input)

        return final_hidden_states

    def slice_lora_a_weights(self, A: torch.Tensor):
        return A

    def slice_lora_b_weights(self, B: torch.Tensor):
        return B

    def slice_moe_lora_a_weights(
        self,
        A: Union[torch.Tensor, Dict[int, torch.Tensor]],
        tp_rank: int,
        target_module: str,
    ):
        """Slice LoRA A weights for MoE with TP.

        Accepts:
          - 2D tensor [rank, hidden] (single expert)
          - 3D tensor [num_experts_or_1, rank, hidden]
          - dict {expert_id: 2D tensor}

        Per-expert weight shapes:
          gate_up_proj_moe A: [rank, hidden_size]  — input is full hidden_states, no slice
          down_proj_moe A:    [rank, intermediate_size] — input is sharded intermediate
        """
        if self.tp_size <= 1:
            return A
        if target_module != "down_proj_moe":
            return A
        if isinstance(A, dict):
            return {
                eid: self._slice_moe_a(w, tp_rank, target_module)
                for eid, w in A.items()
            }
        return self._slice_moe_a(A, tp_rank, target_module)

    def _slice_moe_a(
        self, A: torch.Tensor, tp_rank: int, target_module: str
    ) -> torch.Tensor:
        shard_size = self.intermediate_size_per_partition
        start = tp_rank * shard_size
        end = start + shard_size
        return A[..., start:end].contiguous()

    def slice_moe_lora_b_weights(
        self,
        B: Union[torch.Tensor, Dict[int, torch.Tensor]],
        tp_rank: int,
        target_module: str,
    ):
        """Slice LoRA B weights for MoE with TP.

        Accepts:
          - 2D tensor [output_dim, rank] (single expert)
          - 3D tensor [num_experts_or_1, output_dim, rank]
          - dict {expert_id: 2D tensor}

        Per-expert weight shapes:
          gate_up_proj_moe B: [intermediate_size*2, rank] — output matches sharded base w13
          down_proj_moe B:    [hidden_size, rank] — output is all-reduced, no slice
        """
        needs_processing = (self.tp_size > 1) or (
            target_module == "gate_up_proj_moe" and self._uses_interleaved_gate_up
        )
        if not needs_processing:
            return B
        if target_module != "gate_up_proj_moe":
            return B
        if isinstance(B, dict):
            return {
                eid: self._slice_moe_b_2d(w, tp_rank, target_module)
                for eid, w in B.items()
            }
        if isinstance(B, torch.Tensor) and B.dim() == 3:
            return torch.stack(
                [
                    self._slice_moe_b_2d(B[i], tp_rank, target_module)
                    for i in range(B.shape[0])
                ]
            )
        return self._slice_moe_b_2d(B, tp_rank, target_module)

    def _slice_moe_b_2d(
        self, B: torch.Tensor, tp_rank: int, target_module: str
    ) -> torch.Tensor:
        if target_module == "gate_up_proj_moe":
            # Non-gated MoE (e.g. Nemotron-H): only w1, no w3.
            # B has shape [intermediate_size, rank] — TP-shard directly.
            is_gated = self.base_layer.moe_runner_config.is_gated
            if not is_gated:
                if self.tp_size > 1:
                    shard_size = self.intermediate_size_per_partition
                    start = tp_rank * shard_size
                    end = start + shard_size
                    return B[start:end, :]
                return B

            shard_size = self.intermediate_size_per_partition
            start = tp_rank * shard_size
            end = start + shard_size
            full_inter = B.shape[0] // 2
            gate_b = B[start:end, :]
            up_b = B[full_inter + start : full_inter + end, :]
            if self._uses_interleaved_gate_up:
                return torch.stack([gate_b, up_b], dim=1).reshape(-1, B.shape[-1])
            return torch.cat([gate_b, up_b], dim=0).contiguous()
        return B


def get_lora_layer(
    layer: nn.Module,
    lora_backend: BaseLoRABackend,
    *,
    experts_shared_outer_loras: bool = False,
    max_lora_rank: Optional[int] = None,
) -> BaseLayerWithLoRA:
    if isinstance(layer, FusedMoE):
        return FusedMoEWithLoRA(
            layer,
            lora_backend,
            experts_shared_outer_loras=experts_shared_outer_loras,
            max_lora_rank=max_lora_rank,
        )
    # Inkling QKVR needs custom LoRA-B slicing despite being a merged linear.
    if getattr(layer, "is_inkling_qkvr", False):
        return InklingQKVRLinearWithLoRA(layer, lora_backend)

    supported_layer_types = {
        # the order matters
        ParallelLMHead: ParallelLMHeadWithLoRA,
        VocabParallelEmbedding: VocabParallelEmbeddingWithLoRA,
        ReplicatedLinear: ReplicatedLinearWithLoRA,
        QKVParallelLinear: QKVParallelLinearWithLoRA,
        MergedColumnParallelLinear: MergedColumnParallelLinearWithLoRA,
        ColumnParallelLinear: ColumnParallelLinearWithLoRA,
        RowParallelLinear: RowParallelLinearWithLoRA,
    }
    for src_layer_type, lora_layer_type in supported_layer_types.items():
        if isinstance(layer, src_layer_type):  # pylint: disable=unidiomatic-typecheck
            return lora_layer_type(layer, lora_backend)
    raise Exception(f"No corresponding LoRA layer supported for {type(layer)}.")


# ===== TO BE REFACTORED ====
# Experimental two-stream LoRA overlap; installed only under the master switch, else no-op.
if _SGLANG_EXPERIMENTAL_LORA_OPTI:
    from sglang.srt.lora.trtllm_lora_temp import (  # noqa: E402
        install_two_stream_overrides as _install_lora_two_stream,
    )

    _install_lora_two_stream()
# ===== END TO BE REFACTORED ====
