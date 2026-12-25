"""Embedding adapters preserving native checkpoint names and TP partitioning."""

import torch

from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.layers.dp_attention import attn_tp_all_reduce, is_allocation_symmetric
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
from sglang.srt.mem_cache.engram import _parse_config, create_storage
from sglang.srt.runtime_context import get_memory, get_parallel


class HiCacheVocabParallelEmbedding(VocabParallelEmbedding):
    """Preserve embedding weight loading and TP semantics over byte-row storage."""

    def __init__(self, *args, **kwargs):
        config = get_memory()
        bounds = kwargs.pop("engram_head_bounds", None)
        namespace = kwargs.pop("engram_namespace", None)
        remote = _parse_config(config.hi_engram_config).get("backend") == "deepep_rdma"
        # Resolve the quant method on meta first so an unsupported quantized
        # table fails without allocating its (potentially huge) weights.
        with torch.device("meta"):
            super().__init__(*args, **kwargs)
        if not isinstance(self.quant_method, UnquantizedEmbeddingMethod):
            raise ValueError("HiCache Engram requires an uncompressed row tensor")
        rows = create_storage(
            config.hi_engram_config,
            head_bounds=bounds,
            namespace=namespace,
            row_bytes=self.embedding_dim * self.weight.element_size(),
        )
        # This method has no post-load work. Avoid the loader staging the CPU
        # table to CUDA for quantization postprocessing.
        self.quant_method = None
        self._remote = remote
        self._rows = rows
        self._rows_initialized = False
        old_weight = self.weight
        shape = (
            (rows.row_end - rows.row_start, self.embedding_dim)
            if remote
            else old_weight.shape
        )
        self.weight = torch.nn.Parameter(
            torch.empty(shape, dtype=old_weight.dtype, device="cpu"),
            requires_grad=old_weight.requires_grad,
        )
        self.weight.__dict__.update(old_weight.__dict__)
        if remote:
            self.storage_row_start, self.storage_row_end = rows.row_start, rows.row_end

    def weight_loader(self, param, loaded_weight):
        if self._remote:
            param.data.copy_(
                loaded_weight[self.storage_row_start : self.storage_row_end]
            )
            return
        return super().weight_loader(param, loaded_weight)

    def _embed_local_shard(self, input_):
        if not self._rows_initialized:
            self._rows.initialize(self.weight.detach().view(torch.uint8))
            # Storage owns the rows now; keep only the parameter's dtype/metadata.
            self.weight.data = self.weight.new_empty(0)
            self._rows_initialized = True
        if self._remote:
            # Computational ownership stays unchanged; Mooncake routes storage.
            mask = (input_ < self.shard_indices.org_vocab_start_index) | (
                input_ >= self.shard_indices.org_vocab_end_index
            )
            ids = input_.masked_fill(mask, -1)
            with use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            ):
                out = self._rows.lookup(ids).view(self.weight.dtype)
                return (
                    out.to(self.output_dtype) if self.output_dtype is not None else out
                )
        if self.tp_size > 1:
            ids, mask = get_masked_input_and_mask(
                input_,
                self.shard_indices.org_vocab_start_index,
                self.shard_indices.org_vocab_end_index,
                self.shard_indices.num_org_vocab_padding,
                self.shard_indices.added_vocab_start_index,
                self.shard_indices.added_vocab_end_index,
            )
            ids = ids.masked_fill(mask, -1)
        else:
            ids = input_
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            out = self._rows.lookup(ids).view(self.weight.dtype)
            if self.output_dtype is not None:
                out = out.to(self.output_dtype)
        return out

    def allocate_output(self, shape, device):
        with (
            use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            ),
            torch.inference_mode(False),
        ):
            return torch.empty(
                shape, dtype=self.output_dtype or self.weight.dtype, device=device
            )

    def gather(self, ids, out=None):
        if out is not None and (
            out.shape != (*ids.shape, self.embedding_dim)
            or out.dtype != (self.output_dtype or self.weight.dtype)
            or out.device != ids.device
        ):
            raise ValueError("Invalid Engram prefetch output shape, dtype or device")
        values = self._embed_local_shard(ids)
        if out is not None:
            out.copy_(values)
            return out
        return values

    def reduce(self, output):
        if (
            output.numel()
            and self.tp_size > 1
            and not get_attn_tp_context().input_scattered
        ):
            if self.use_attn_tp_group:
                return attn_tp_all_reduce(output)
            return tensor_model_parallel_all_reduce(output)
        return output
