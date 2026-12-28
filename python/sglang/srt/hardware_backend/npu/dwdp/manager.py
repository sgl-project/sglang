"""NPU DWDP with resident expert shards and two remote-only VMM page slots.

All ranks keep their own tokens. Peer shards are immutable for the manager's
lifetime; only local stream events coordinate slot readers and writers.
"""

import logging

import torch
import torch.distributed as dist

from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)
_WEIGHTS = ("w13_weight", "w2_weight")
_DTYPES = (torch.bfloat16, torch.float16, torch.int8)


class NpuDwdpManager:
    def __init__(self, server_args):
        parallel = get_parallel()
        self.dwdp_size = parallel.dwdp_size
        self.dwdp_rank = parallel.tp_rank
        self._group = parallel.tp_group
        self.device = torch.device("npu", torch.npu.current_device())
        self._transport = None
        self._setup_complete = False
        self._imports_started = False
        self._pending = [None, None]

    def _collect_weight_specs(self, model):
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUMXFP8MoEMethod,
            NPUW4A8Int8MoEMethod,
        )
        from sglang.srt.layers.moe.dwdp.layout import build_layer_weight_specs
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        layers = {}
        for li, layer in enumerate(getattr(model, "model", model).layers):
            for module in layer.modules():
                if isinstance(module, FusedMoE):
                    layers[li] = module
                    break
        if not layers:
            raise ValueError("NPU DWDP found no FusedMoE layers")
        counts = {experts.num_global_routed_experts for experts in layers.values()}
        if len(counts) != 1 or next(iter(counts)) % self.dwdp_size:
            raise ValueError("NPU DWDP requires uniform experts divisible by dwdp_size")
        num_experts = counts.pop()
        self._local_experts = num_experts // self.dwdp_size
        params = {}
        for li, experts in layers.items():
            for name in _WEIGHTS:
                weight = getattr(experts, name)
                kernel = getattr(experts, name.replace("_weight", "_kernel"), None)
                if weight.dtype == torch.float8_e4m3fn and isinstance(
                    kernel, NPUMXFP8MoEMethod
                ):
                    # Describe the loader's [E, N, K] storage, not its GMM view.
                    weight = weight.transpose(1, 2)
                elif weight.dtype not in _DTYPES and not (
                    weight.dtype == torch.int32
                    and isinstance(kernel, NPUW4A8Int8MoEMethod)
                ):
                    raise ValueError(
                        f"NPU DWDP unsupported {name} dtype: {weight.dtype}"
                    )
                if (
                    weight.device != self.device
                    or weight.ndim != 3
                    or weight.shape[0] != self._local_experts
                ):
                    raise ValueError(
                        f"NPU DWDP invalid {name} shard: {weight.shape} on {weight.device}"
                    )
                params[li, name] = weight
        return layers, build_layer_weight_specs(params, num_experts)

    def _setup_stage(self, function, *args):
        value, error = None, None
        try:
            value = function(*args)
        except Exception as exc:  # noqa: BLE001 - all ranks must exchange failures
            error = f"{type(exc).__name__}: {exc}"
        errors = self._group.all_gather_object(error)
        if any(errors):
            raise RuntimeError(f"NPU DWDP {function.__name__} failed: {errors}")
        return value

    def setup(self, model) -> None:
        if self._setup_complete:
            return
        from sglang.srt.hardware_backend.npu.dwdp.transport import NpuWeightTransport
        from sglang.srt.model_executor.cuda_graph_config import (
            cuda_graph_fully_disabled,
        )

        # Explicit phase configuration can override the automatic graph-off
        # flag. DCP would introduce collectives between independent DWDP ranks.
        if not cuda_graph_fully_disabled():
            raise ValueError("NPU DWDP requires graphs disabled")
        if get_parallel().attn_dcp_size != 1:
            raise ValueError("NPU DWDP requires DCP1")
        layers, specs = self._setup_stage(self._collect_weight_specs, model)
        self._layer_indices = list(layers)
        self._positions = {li: i for i, li in enumerate(layers)}
        try:
            transport = self._setup_stage(
                NpuWeightTransport, self.device, self.dwdp_rank
            )
            self._transport = transport
            identity = self._setup_stage(transport.identity)
            identities = self._group.all_gather_object(identity)
            peer_pids = [
                pid for r, (_, _, pid) in enumerate(identities) if r != self.dwdp_rank
            ]
            tensors = self._setup_stage(self._publish_weights, layers, specs, peer_pids)
            metadata = self._group.all_gather_object(transport.exports)
            self._imports_started = True
            self._setup_stage(transport.import_peers, metadata, identities, tensors)
            self._allgather_small_params(layers)
            self._copy_streams = [
                torch.npu.Stream(device=self.device) for _ in range(self.dwdp_size - 1)
            ]
            # Each slot has one reader and one independent writer per remote rank.
            self._ready = [
                [torch.npu.Event() for _ in self._copy_streams] for _ in range(2)
            ]
            logger.info("DWDP peer streams: %d", len(self._copy_streams))
            self._consumed = [torch.npu.Event() for _ in range(2)]
            for event in self._consumed:
                event.record(torch.npu.current_stream(self.device))
            torch.npu.synchronize(self.device)
            self._group.barrier()
            self._setup_complete = True
            logger.info(
                "NPU DWDP ready: %d ranks, %d MoE layers, native ACL prefetch, "
                "two remote-only VMM slots, NZ weights: %d/%d",
                self.dwdp_size,
                len(layers),
                sum(fmt != 2 for _, _, _, fmt in transport.handles.values()),
                len(transport.handles),
            )
        except Exception:
            self.cleanup()
            raise

    def _publish_weights(self, layers, specs, peer_pids):
        from sglang.srt.hardware_backend.npu.dwdp.buffer import bind_expert_weights

        for li, experts in layers.items():
            for name in _WEIGHTS:
                weight = getattr(experts, name)
                data = weight.data
                if data.dtype == torch.float8_e4m3fn:
                    data = data.transpose(1, 2)
                data = data.contiguous()
                torch.npu.current_stream(self.device).synchronize()
                local = self._transport.publish((li, name), data, peer_pids)
                # Drop loader storage one weight at a time. This temporary
                # view aliases the resident shard until full views are bound.
                experts.replace_expert_tensor(name, local)
            # ACL allocations cannot reuse cached PyTorch blocks. Release each
            # layer's loader storage before publishing the next one.
            del data
            torch.npu.empty_cache()

        return bind_expert_weights(layers, specs, self._transport)

    def _allgather_small_params(self, layers) -> None:
        for experts in layers.values():
            for name, data in experts.named_per_expert_tensors(self._local_experts):
                # MX GMM requires matching transpose flags on weights and scales.
                mx_scale = (
                    name in ("w13_weight_scale", "w2_weight_scale")
                    and getattr(experts, name.removesuffix("_scale")).dtype
                    == torch.float8_e4m3fn
                )
                if mx_scale:
                    data = data.transpose(1, 2)
                data = torch.ops.npu.npu_format_cast(data, 2).contiguous()
                shards = [torch.empty_like(data) for _ in range(self.dwdp_size)]
                dist.all_gather(shards, data, group=self._group.device_group)
                full = torch.cat(shards, dim=0)
                if mx_scale:
                    full = full.transpose(1, 2)
                if (
                    name in ("w13_weight_bias", "w2_weight_bias")
                    and experts.w13_weight.dtype == torch.float16
                ):
                    full = full.to(torch.float16)
                experts.replace_expert_tensor(name, full)

    def _prefetch_layer(self, position: int) -> None:
        layer = self._layer_indices[position]
        slot = position % 2
        for i, stream in enumerate(self._copy_streams):
            stream.wait_event(self._consumed[slot])
            self._transport.prefetch(layer, stream.npu_stream, i)
            self._ready[slot][i].record(stream)
        self._pending[slot] = layer

    def prefetch_first_layers(self) -> None:
        if not self._setup_complete:
            raise RuntimeError("NPU DWDP is not initialized")
        self._pending = [None, None]
        for position in range(min(2, len(self._layer_indices))):
            self._prefetch_layer(position)

    def _slot_for_current_layer(self, layer: int) -> int:
        slot = self._positions[layer] % 2
        if self._pending[slot] != layer:
            raise RuntimeError(f"NPU DWDP layer {layer} has no current-batch prefetch")
        return slot

    def wait_prefetch(self, layer_idx: int) -> None:
        slot = self._slot_for_current_layer(layer_idx)
        current = torch.npu.current_stream(self.device)
        for event in self._ready[slot]:
            current.wait_event(event)

    def record_compute_and_prefetch_next(self, layer_idx: int) -> None:
        slot = self._slot_for_current_layer(layer_idx)
        self._consumed[slot].record(torch.npu.current_stream(self.device))
        self._pending[slot] = None
        following = self._positions[layer_idx] + 2
        if following < len(self._layer_indices):
            self._prefetch_layer(following)

    def cleanup(self) -> None:
        if self._transport is None:
            return
        torch.npu.synchronize(self.device)
        self._transport.close_imports()
        # Every consumer must drop imported mappings before any owner releases
        # immutable source weights. This is teardown, never a forward barrier.
        if self._imports_started:
            self._group.barrier()
            self._imports_started = False
        self._transport.close()
        self._transport = None
        self._setup_complete = False
