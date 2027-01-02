"""Storage-free construction of rank-local model and cache payloads."""

from contextlib import nullcontext
from itertools import chain
from unittest.mock import patch

import torch
from torch.overrides import TorchFunctionMode


class MetaFactories(TorchFunctionMode):
    def __init__(self, *, payload_only=False):
        self.payload_only = payload_only

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if self.payload_only:
            # Native KV descriptors take their device from the uint64 buffer
            # pointer tables. Keep the tables on the same device as the rows.
            redirect = func in (torch.zeros, torch.empty, torch.ones, torch.full) or (
                func is torch.tensor and kwargs.get("dtype") == torch.uint64
            )
        else:
            redirect = kwargs.get("device") is not None
        requested_device = kwargs.get("device")
        if redirect:
            kwargs["device"] = "meta"
            kwargs.pop("pin_memory", None)
        result = func(*args, **kwargs)
        if (
            not self.payload_only
            and str(requested_device) == "cpu"
            and isinstance(result, torch.Tensor)
        ):
            result.untyped_storage()._simulated_host_storage = True
        return result


def build_meta_model(config, device):
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.model_loader.loader import (
        _get_quantization_config,
        _initialize_model,
    )
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.runtime_context import get_exec

    # The native weight loader publishes the runtime PLE placement into the
    # model config before construction. Both host backends have the same
    # resident footprint; a pinned meta table avoids creating a backing file.
    host_table_context = nullcontext()
    if getattr(config.hf_text_config, "ple_offload_embedding", None) is not None:
        config.hf_text_config.ple_offload_embedding = (
            get_exec().offload.ple_offload_embedding
        )
        config.hf_text_config.ple_offload_backend = "pinned"
        if config.hf_text_config.ple_offload_embedding:
            from sglang.srt.models import qwen4_exp

            # Native pinned tables can allocate through cudaHostAlloc instead
            # of torch. Route construction through the meta factory so the
            # offloaded storage remains excluded from accelerator accounting.
            def host_table(shape, dtype, **kwargs):
                return torch.empty(tuple(shape), dtype=dtype, device="cpu")

            host_table_context = patch.object(
                qwen4_exp, "allocate_ple_host_table", host_table
            )

    # DeepSeek-V4.1 Engram host tables (placement="cpu") bypass torch meta
    # allocation via mmap + pre-fault + cudaHostRegister + cuda.current_device.
    # Mirror the PLE host-table stub above so CPU simulation builds zero-RAM
    # meta views tagged _simulated_host_storage=True (excluded from HBM sizing).
    engram_host_table_context = nullcontext()
    if getattr(config.hf_text_config, "model_type", None) == "deepseek_v41":
        try:
            from sglang.srt.layers import engram
        except ImportError:
            engram = None
        if engram is not None and hasattr(engram, "EngramEmbedding"):

            class _MetaEngramHostTable:
                def __init__(self, replication: str, nbytes: int, group):
                    self.replication = replication
                    self.nbytes = nbytes
                    self.group = group
                    self.dirty = False
                    self.fd = None
                    self.mm = None
                    self.bytes = torch.empty((nbytes,), dtype=torch.uint8, device="cpu")
                    self.device_ptr = 0

            def _meta_init_host_table(
                self, num_embeddings: int, dim: int, layer_id: int, replication: str
            ):
                from torch import nn

                from sglang.srt.runtime_context import get_parallel

                per_node = replication == engram.EngramReplication.PER_NODE
                n = num_embeddings if per_node else self.rows
                w_bytes = n * self.row_bytes
                s_bytes = n * (dim // engram.FP8_BLOCK_SIZE)
                self.host_table = _MetaEngramHostTable(
                    replication, max(1, w_bytes + s_bytes), get_parallel().tp_group
                )
                weight, scale = engram._table_views(
                    self.host_table.bytes, n, dim, self.mxfp4
                )
                self.weight = nn.Parameter(weight, requires_grad=False)
                self.scale = nn.Parameter(scale, requires_grad=False)
                self._host_table_ptrs = (0, w_bytes)
                self._sort_host_reads = False

            engram_host_table_context = patch.object(
                engram.EngramEmbedding, "_init_host_table", _meta_init_host_table
            )

    # On CPU simulation, DeepseekV4ForCausalLM._v41_vision_a2a_supported checks
    # module-cached _is_cuda when MegaMoE is restored for Meta weight sizing.
    dsv4_vision_context = nullcontext()
    if (
        device == "cpu"
        and getattr(config.hf_text_config, "model_type", None) == "deepseek_v41"
    ):
        try:
            from sglang.srt.models import deepseek_v4
        except ImportError:
            deepseek_v4 = None
        if deepseek_v4 is not None and hasattr(
            deepseek_v4, "_v41_vision_a2a_supported"
        ):
            dsv4_vision_context = patch.object(
                deepseek_v4, "_v41_vision_a2a_supported", lambda: True
            )

    load = LoadConfig(load_format="dummy")
    rope_context = nullcontext()
    device_context = nullcontext()
    same_node_context = nullcontext()
    if device == "cpu":
        from sglang.srt.configs.update_config import adjust_tp_num_heads_if_necessary
        from sglang.srt.layers.rotary_embedding import factory
        from sglang.srt.runtime_context import get_parallel

        # CPU linear-attention constructors read these derived fields. Preserve
        # accelerator dimensions, including replicated single-head MQA.
        adjust_tp_num_heads_if_necessary(
            config.hf_text_config, get_parallel().tp_size, True
        )

        # The CPU execution kernel accepts only DeepSeek YaRN. Build the
        # target accelerator's native rotary buffers for every layer instead.
        def build_rotary(*args):
            return factory.get_rope(*args[:-1])  # final argument selects the CPU kernel

        rope_context = patch.object(factory, "get_rope_cpu", build_rotary)
        # CUDA-enabled PyTorch defaults stream construction to CUDA even
        # inside torch.device("meta"). Explicit device queries stay intact.
        native_device_module = torch.get_device_module

        def get_device_module(device=None):
            return torch.cpu if device is None else native_device_module(device)

        device_context = patch.object(torch, "get_device_module", get_device_module)
    else:
        # Cross-node CUDA PP folds intra-stage TP to 1 process per stage while
        # model_parallel_layout overrides tp_group.world_size to the deployment
        # TP width; short-circuit collective same-node topology probes during
        # meta construction so layers do not call all_gather across non-existent ranks.
        from sglang.srt.distributed import parallel_state

        if hasattr(parallel_state, "in_the_same_node_as"):
            same_node_context = patch.object(
                parallel_state,
                "in_the_same_node_as",
                lambda pg, source_rank: [True] * pg.size(),
            )
    quant = _get_quantization_config(config, load)
    with (
        set_default_torch_dtype(config.dtype),
        torch.device("meta"),
        MetaFactories(),
        rope_context,
        host_table_context,
        engram_host_table_context,
        dsv4_vision_context,
        device_context,
        same_node_context,
    ):
        return _initialize_model(config, load, quant)


def storage_bytes(model, additional_tensors=()):
    storages = {}
    for tensor in chain(model.parameters(), model.buffers(), additional_tensors):
        storage = tensor.untyped_storage()
        if not getattr(storage, "_simulated_host_storage", False):
            storages[storage._cdata] = storage
    return sum(storage.nbytes() for storage in storages.values())
