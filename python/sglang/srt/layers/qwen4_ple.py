"""Packed NVFP4 PLE storage and tensor-parallel checkpoint loading."""

import math
import re

import torch
from torch import nn

from sglang.kernels.ops.embeddings.nvfp4_embedding import nvfp4_embedding
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.dp_attention import attn_tp_all_reduce
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding


class Qwen4ExpNvFp4Embedding(nn.Module):
    def __init__(
        self,
        embedding: VocabParallelEmbedding,
        *,
        num_shards: int,
        offload: bool,
        device: torch.device,
    ):
        super().__init__()
        self.embedding_dim = embedding.embedding_dim
        if self.embedding_dim % 16:
            raise ValueError("NVFP4 PLE embedding dimension must be divisible by 16")
        if device.type != "cuda" or torch.version.hip is not None:
            raise NotImplementedError("NVFP4 PLE lookup currently requires CUDA")
        self.org_vocab_size = embedding.org_vocab_size
        self.shard_indices = embedding.shard_indices
        self.tp_size = embedding.tp_size
        self.use_attn_tp_group = embedding.use_attn_tp_group
        self.num_shards = num_shards
        self.quant_method = None
        self._loaded_parts: set[tuple[int, str]] = set()
        self._loaded_global_scale = False
        rows = embedding.weight.shape[0]
        storage_device = torch.device("cpu") if offload else device
        for name, width in (
            ("weight", self.embedding_dim // 2),
            ("block_scales", self.embedding_dim // 16),
        ):
            data = torch.empty(
                (rows, width),
                dtype=torch.uint8,
                device=storage_device,
                pin_memory=offload,
            )
            self.register_parameter(name, nn.Parameter(data, requires_grad=False))
        self.register_buffer(
            "global_scale", torch.ones(1, dtype=torch.float32, device=device)
        )
        # The caller applies the ordinary BF16/FP8 table's scalar after lookup.
        self.register_buffer(
            "weight_scale", torch.ones(1, dtype=torch.bfloat16, device=device)
        )

    def begin_load(self) -> None:
        self._loaded_parts.clear()
        self._loaded_global_scale = False

    def load_checkpoint_part(self, suffix: str, tensor: torch.Tensor) -> None:
        if suffix == "weight_scale_2":
            if tensor.numel() != 1 or tensor.dtype != torch.float32:
                raise ValueError("NVFP4 PLE global scale must be one FP32 value")
            value = tensor.item()
            if not math.isfinite(value) or value <= 0:
                raise ValueError("NVFP4 PLE global scale must be finite and positive")
            self.global_scale.copy_(tensor.reshape(1))
            self._loaded_global_scale = True
            return
        match = re.fullmatch(r"shard_(\d+)\.(weight|weight_scale)", suffix)
        if match is None:
            raise ValueError(f"Unsupported NVFP4 PLE checkpoint tensor: {suffix}")
        shard, kind = int(match[1]), match[2]
        if not 0 <= shard < self.num_shards:
            raise ValueError(f"NVFP4 PLE shard index out of range: {shard}")
        shard_rows = (self.org_vocab_size + self.num_shards - 1) // self.num_shards
        start = shard * shard_rows
        rows = min(shard_rows, self.org_vocab_size - start)
        target = self.weight if kind == "weight" else self.block_scales
        dtype = torch.uint8 if kind == "weight" else torch.float8_e4m3fn
        if tensor.dtype != dtype or tensor.shape != (rows, target.shape[1]):
            raise ValueError(
                f"Invalid NVFP4 PLE {suffix}: expected {(rows, target.shape[1])} "
                f"{dtype}, got {tuple(tensor.shape)} {tensor.dtype}"
            )
        local_start = self.shard_indices.org_vocab_start_index
        first = max(start, local_start)
        last = min(start + rows, self.shard_indices.org_vocab_end_index)
        if first < last:
            target.data[first - local_start : last - local_start].copy_(
                tensor[first - start : last - start].view(torch.uint8)
            )
        self._loaded_parts.add((shard, kind))

    def validate_loaded(self) -> None:
        expected = {
            (i, part)
            for i in range(self.num_shards)
            for part in ("weight", "weight_scale")
        }
        missing = expected - self._loaded_parts
        if missing or not self._loaded_global_scale:
            raise ValueError(
                f"Incomplete NVFP4 PLE checkpoint: {len(missing)} missing shard "
                f"tensors, global scale loaded={self._loaded_global_scale}"
            )

    def allocate_output(
        self, shape: tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        with torch.inference_mode(False):
            return torch.empty(shape, dtype=torch.bfloat16, device=device)

    def gather(
        self, input_ids: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        shape = (*input_ids.shape, self.embedding_dim)
        output = self.allocate_output(shape, input_ids.device) if out is None else out
        if output.shape != shape or output.dtype != torch.bfloat16:
            raise ValueError(
                "NVFP4 PLE output must have the lookup shape and BF16 dtype"
            )
        nvfp4_embedding(
            weight=self.weight,
            block_scales=self.block_scales,
            global_scale=self.global_scale,
            ids=input_ids.reshape(-1).contiguous(),
            output=output,
            vocab_start=self.shard_indices.org_vocab_start_index,
            vocab_end=self.shard_indices.org_vocab_end_index,
        )
        return output

    def reduce(self, output: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
            if self.use_attn_tp_group:
                return attn_tp_all_reduce(output)
            return tensor_model_parallel_all_reduce(output)
        return output

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.gather(input_ids))
