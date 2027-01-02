import copy
import json
import os
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open


@lru_cache(maxsize=1)
def index(root):
    return json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


class LayerStream:
    buffers = None
    copy_stream = None
    ready_events = None
    done_events = None
    layers = {}
    num_slots = 2
    prefetched_layer = -1

    def __init__(self, wrapper, layer):
        from sglang.srt.eplb.expert_location_dispatch import get_global_expert_location_metadata
        phys_to_log = get_global_expert_location_metadata().physical_to_logical_map_cpu[wrapper.kt_config.layer_idx].tolist()
        root = Path(wrapper.kt_config.weight_path)
        mapping = index(root)
        total = wrapper.global_num_experts
        self.layer_idx = wrapper.kt_config.layer_idx
        weights = {}
        names = ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv")
        with ExitStack() as stack:
            shards = {}
            for name in names:
                reference = getattr(layer, name)
                host = torch.empty((total, *reference.shape[1:]), dtype=reference.dtype, device="cpu", pin_memory=True)
                projections = ("gate_proj", "up_proj") if name.startswith("w13") else ("down_proj",)
                suffix = "weight_scale_inv" if "scale" in name else "weight"
                for expert in range(total):
                    slices = host[expert].chunk(len(projections), dim=0)
                    for dest, projection in zip(slices, projections):
                        key = f"model.language_model.layers.{self.layer_idx}.mlp.experts.{phys_to_log[expert]}.{projection}.{suffix}"
                        path = mapping[key]
                        if path not in shards:
                            shards[path] = stack.enter_context(safe_open(root / path, framework="pt", device="cpu"))
                        src = shards[path].get_tensor(key)
                        assert src.shape == dest.shape and src.dtype == dest.dtype, key
                        dest.copy_(src)
                if not torch.equal(host[0].view(torch.uint8), reference[0].cpu().view(torch.uint8)):
                    raise RuntimeError(f"GPU prefill weight layout mismatch: {name}")
                weights[name] = host
        self.weights = weights
        self._phys_to_log = list(phys_to_log)
        if LayerStream.buffers is None:
            LayerStream.num_slots = int(os.environ.get("QWEN4_STREAM_SLOTS", "2"))
            LayerStream.buffers = [
                {name: torch.empty_like(w, device="cuda") for name, w in weights.items()}
                for _ in range(LayerStream.num_slots)
            ]
            LayerStream.copy_stream = torch.cuda.Stream()
            LayerStream.ready_events = [torch.cuda.Event() for _ in range(LayerStream.num_slots)]
            LayerStream.done_events = [torch.cuda.Event() for _ in range(LayerStream.num_slots)]
        self.gpu_slots = [
            SimpleNamespace(**slot, w13_input_scale=None, w2_input_scale=None)
            for slot in LayerStream.buffers
        ]
        self.method = copy.copy(wrapper.gpu_method)
        config = copy.copy(wrapper.moe_runner_config)
        config.num_local_experts = total
        self.method.create_moe_runner(layer, config)
        LayerStream.layers[self.layer_idx] = self

    def _maybe_refresh_eplb(self):
        from sglang.srt.eplb.expert_location_dispatch import get_global_expert_location_metadata

        cur_map = get_global_expert_location_metadata().physical_to_logical_map_cpu[self.layer_idx].tolist()
        if cur_map == self._phys_to_log:
            return
        old_pos = {logical: phys for phys, logical in enumerate(self._phys_to_log)}
        perm = torch.tensor([old_pos[logical] for logical in cur_map], dtype=torch.long)
        if LayerStream.copy_stream is not None:
            LayerStream.copy_stream.synchronize()
        for host in self.weights.values():
            host.copy_(host.index_select(0, perm))
        self._phys_to_log = cur_map
        LayerStream.prefetched_layer = -1

    def _enqueue_copy(self, slot_idx):
        self._maybe_refresh_eplb()
        cs = LayerStream.copy_stream
        cs.wait_event(LayerStream.done_events[slot_idx])
        buf = LayerStream.buffers[slot_idx]
        with torch.cuda.stream(cs):
            for name, host in self.weights.items():
                buf[name].copy_(host, non_blocking=True)
        LayerStream.ready_events[slot_idx].record(cs)

    def run(self, dispatched):
        n_slots = LayerStream.num_slots
        slot_idx = self.layer_idx % n_slots
        compute_stream = torch.cuda.current_stream()

        if LayerStream.prefetched_layer != self.layer_idx:
            self._enqueue_copy(slot_idx)

        compute_stream.wait_event(LayerStream.ready_events[slot_idx])

        next_idx = self.layer_idx + 1
        if n_slots > 1 and next_idx in LayerStream.layers:
            LayerStream.layers[next_idx]._enqueue_copy(next_idx % n_slots)
            LayerStream.prefetched_layer = next_idx
        else:
            LayerStream.prefetched_layer = -1

        out = self.method.apply(self.gpu_slots[slot_idx], dispatched)
        LayerStream.done_events[slot_idx].record(compute_stream)
        return out
