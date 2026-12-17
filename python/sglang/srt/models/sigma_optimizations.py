"""Optional Sigma serving optimizations; no optimizer or training capture."""

import torch
from torch import nn
from torch.nn import functional as F

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import MergedColumnParallelLinear, RowParallelLinear


class SigmaRMSNorm(RMSNorm):
    def forward(self, x, residual=None):
        # Preserve autograd when these modules are exercised outside serving.
        if torch.is_grad_enabled():
            return self.forward_native(x, residual)
        return super().forward(x, residual)


class SigmaPackedMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size, config.intermediate_size],
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        if x.is_cuda and not torch.is_grad_enabled():
            from sglang.srt.layers.activation import silu_and_mul

            intermediate = silu_and_mul(gate_up)
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            intermediate = F.silu(gate) * up
        output, _ = self.down_proj(intermediate)
        return output


class SigmaBlockGraph:
    """One block's encode graph. Never reused across prefixes or requests.

    Attention metadata and batch objects are retained for pointer lifetime.
    Input embeddings change on each replay; prefix/positions/slot mapping do not.
    Graph creation is deliberately outside the sampler update and noise draw.
    """

    def __init__(self, function, inputs, keepalive):
        if not inputs.is_cuda or torch.is_grad_enabled():
            raise ValueError("SigmaBlockGraph requires CUDA inference/no_grad")
        self.inputs = inputs.clone()
        self.keepalive = keepalive
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=inputs.device)
        current = torch.cuda.current_stream(inputs.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                function(self.inputs)
        current.wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = function(self.inputs)
        current.wait_stream(stream)
        self.replays = 0

    def __call__(self, inputs):
        if inputs.shape != self.inputs.shape or inputs.dtype != self.inputs.dtype:
            raise ValueError("Sigma graph input shape/dtype changed within a block")
        self.inputs.copy_(inputs)
        self.graph.replay()
        self.replays += 1
        return self.output


# Only plain TP1 BF16 MHA is supported by this snapshot. Attention kernel
# bounds come from refreshed CUDA indptrs, never the padded capacity itself.
class SigmaGraphSnapshot:
    tensor_exclusions = {"input_embeds", "sigma_step_inputs"}

    @staticmethod
    def metadata_key(value):
        import dataclasses

        if isinstance(value, torch.Tensor):
            return (tuple(value.shape), value.dtype, value.device)
        if dataclasses.is_dataclass(value):
            return tuple(
                (f.name, SigmaGraphSnapshot.metadata_key(getattr(value, f.name)))
                for f in dataclasses.fields(value)
            )
        if isinstance(value, dict):
            return tuple(
                (k, SigmaGraphSnapshot.metadata_key(v))
                for k, v in sorted(value.items())
            )
        if value is None or isinstance(value, (int, float, bool, str)):
            return value
        raise ValueError("Unsupported Sigma graph metadata: " + str(type(value)))

    @staticmethod
    def eligible(backend, batch, *, max_batch_size=2):
        meta = backend.forward_metadata
        return (
            getattr(backend, "dcp_size", 1) == 1
            and not getattr(backend, "enable_deterministic", False)
            and getattr(backend, "dllm_attention", None) is None
            and not meta.windows
            and meta.custom_mask is None
            and not batch.mha_one_shot
            and not batch.attn_attend_prefix_cache
            and batch.extend_seq_lens_cpu is not None
            and batch.extend_prefix_lens_cpu is not None
            and meta.kv_indices is not None
            and batch.batch_size <= max_batch_size
        )

    @classmethod
    def key(cls, backend, batch, positions):
        import dataclasses

        meta = backend.forward_metadata
        capacity = 1 << max(0, (max(1, meta.kv_indices.numel()) - 1).bit_length())
        metadata = []
        for f in dataclasses.fields(meta):
            v = getattr(meta, f.name)
            metadata.append(
                (
                    f.name,
                    ((capacity,), v.dtype, v.device)
                    if f.name == "kv_indices"
                    else cls.metadata_key(v),
                )
            )
        tensors = tuple(
            (k, cls.metadata_key(v))
            for k, v in sorted(vars(batch).items())
            if isinstance(v, torch.Tensor) and k not in cls.tensor_exclusions
        )
        flags = (
            batch.batch_size,
            batch.forward_mode,
            batch.out_cache_loc_is_physical,
            tuple(batch.extend_seq_lens_cpu),
            batch.mha_one_shot,
            batch.attn_attend_prefix_cache,
        )
        return (capacity, tuple(metadata), tensors, flags, cls.metadata_key(positions))

    def __init__(self, backend, batch, positions):
        import copy
        import dataclasses

        self.batch = copy.copy(batch)
        self.positions = positions.clone()
        self.capacity = self.key(backend, batch, positions)[0]
        self.batch_tensors = {}
        for name, value in vars(batch).items():
            if isinstance(value, torch.Tensor) and name not in self.tensor_exclusions:
                self.batch_tensors[name] = value.clone()
                setattr(self.batch, name, self.batch_tensors[name])
        self.batch.input_embeds = None
        self.batch.sigma_step_inputs = None
        # Bound addresses use cloned out_cache_loc, not a prior iteration plan.
        self.batch.iteration_ids = None
        self.batch.iteration_cols = None
        self.metadata = copy.copy(backend.forward_metadata)
        for f in dataclasses.fields(self.metadata):
            value = getattr(self.metadata, f.name)
            if isinstance(value, torch.Tensor):
                value = (
                    torch.empty(self.capacity, device=value.device, dtype=value.dtype)
                    if f.name == "kv_indices"
                    else value.clone()
                )
                setattr(self.metadata, f.name, value)
        self.update(backend, batch, positions)

    def update(self, backend, batch, positions):
        import dataclasses

        self.positions.copy_(positions)
        for name, target in self.batch_tensors.items():
            target.copy_(getattr(batch, name))
        for f in dataclasses.fields(self.metadata):
            target, source = (
                getattr(self.metadata, f.name),
                getattr(backend.forward_metadata, f.name),
            )
            if isinstance(target, torch.Tensor):
                if f.name == "kv_indices":
                    if source.numel() > target.numel():
                        raise ValueError("Sigma prefix bucket overflow")
                    target.zero_()
                    target[: source.numel()].copy_(source)
                else:
                    target.copy_(source)
        # The query widths are fixed within a graph; prefix lengths can change.
        self.batch.extend_prefix_lens_cpu = list(batch.extend_prefix_lens_cpu)
        self.batch.extend_seq_lens_cpu = list(batch.extend_seq_lens_cpu)


class SigmaTensorGraph:
    """Persistent multi-input graph; arguments are copied before each replay."""

    def __init__(self, function, inputs, keepalive):
        if not all(x.is_cuda for x in inputs) or torch.is_grad_enabled():
            raise ValueError("SigmaTensorGraph requires CUDA inference")
        self.inputs = tuple(x.clone() for x in inputs)
        self.keepalive = keepalive
        self.graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(inputs[0].device)
        stream = torch.cuda.Stream(device=inputs[0].device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                function(*self.inputs)
        current.wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = function(*self.inputs)
        current.wait_stream(stream)
        self.replays = 0

    def __call__(self, *inputs):
        if len(inputs) != len(self.inputs):
            raise ValueError("Graph argument count changed")
        for target, source in zip(self.inputs, inputs):
            if target.shape != source.shape or target.dtype != source.dtype:
                raise ValueError("Graph input shape/dtype changed")
            target.copy_(source)
        self.graph.replay()
        self.replays += 1
        return self.output
