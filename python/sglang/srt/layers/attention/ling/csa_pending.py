"""Request-owned, unnormalized members of unfinished Ling CSA blocks."""

from weakref import WeakMethod

import msgspec
import torch


class LingCSAPending(msgspec.Struct):
    raw_key: torch.Tensor
    raw_gate: torch.Tensor | None
    block_start_position: torch.Tensor
    valid_count: torch.Tensor
    expected_prefix: torch.Tensor
    generation: torch.Tensor


def ling_csa_pending_bytes(config, num_req_slots: int, num_layers: int) -> int:
    # BF16 projections, int64 anchors, counters and per-layer generation.
    projections = config.compress_ratio * config.index_head_dim * 2
    per_layer = projections * (2 if config.weighted_pooling else 1)
    per_layer += (config.position_axes + 3) * 8
    # One device mirror of the request pool generations shared across layers.
    return num_req_slots * (num_layers * per_layer + 8)


class LingCSAPendingCache:
    def __init__(self, config, full_attention_layer_ids, req_pool, device):
        self.config = config
        self.generations = req_pool.req_generation.to(device, copy=True)
        slots = self.generations.numel()
        shape = (slots, config.compress_ratio, config.index_head_dim)
        self.pending = {}
        for layer in sorted(full_attention_layer_ids):
            keys = torch.zeros(shape, dtype=torch.bfloat16, device=device)
            self.pending[layer] = LingCSAPending(
                raw_key=keys,
                raw_gate=torch.zeros_like(keys) if config.weighted_pooling else None,
                block_start_position=self.generations.new_zeros(
                    (slots, config.position_axes)
                ),
                valid_count=torch.zeros_like(self.generations),
                expected_prefix=torch.full_like(self.generations, -1),
                generation=torch.full_like(self.generations, -1),
            )
        self.first_layer = next(iter(self.pending), None)
        self._alloc_hooks = []
        req_pool.register_on_alloc_rows(self._on_alloc_rows)

    def register_on_alloc_rows(self, hook):
        # The request pool accepts a single hook. Share its device slot indices
        # without retaining attention backends across graph rebuilds.
        self._alloc_hooks.append(WeakMethod(hook))

    def _on_alloc_rows(self, rows):
        slots = torch.as_tensor(rows, device=self.generations.device, dtype=torch.long)
        self.generations[slots] += 1
        for ref in self._alloc_hooks:
            if (hook := ref()) is not None:
                hook(slots)

    @property
    def nbytes(self) -> int:
        return ling_csa_pending_bytes(
            self.config, self.generations.numel(), len(self.pending)
        )

    def pending_rows(self):
        # Wire order is global layer ID then field. Generations are local.
        for layer, tail in self.pending.items():
            yield layer, tail.raw_key
            if tail.raw_gate is not None:
                yield layer, tail.raw_gate
            yield layer, tail.block_start_position
            yield layer, tail.valid_count
            yield layer, tail.expected_prefix

    def cpu_copy(self, req_pool_index: int):
        return {
            "csa_pending": [
                buf[req_pool_index].to("cpu", non_blocking=True, copy=True)
                for _, buf in self.pending_rows()
            ]
        }

    def load_cpu_copy(self, saved, req_pool_index: int):
        for (_, buf), row in zip(
            self.pending_rows(), saved["csa_pending"], strict=True
        ):
            buf[req_pool_index].copy_(row, non_blocking=True)
        self.bind_received_tail(req_pool_index)

    def qsa_pending_state_entries(self):
        ptrs, lens, item_lens, layer_ids = [], [], [], []
        for layer, buf in self.pending_rows():
            ptrs.append(buf.data_ptr())
            lens.append(buf.nbytes)
            item_lens.append(buf[0].nbytes)
            layer_ids.append(layer)
        return ptrs, lens, item_lens, layer_ids

    def bind_received_tail(self, slot: int):
        for tail in self.pending.values():
            tail.generation[slot] = self.generations[slot]

    def on_disagg_decode_commit(
        self, *, slot: int, seq_len: int, is_fake_transfer: bool
    ):
        if is_fake_transfer:
            count = seq_len % self.config.compress_ratio
            for tail in self.pending.values():
                tail.raw_key[slot].zero_()
                if tail.raw_gate is not None:
                    tail.raw_gate[slot].zero_()
                tail.block_start_position[slot] = seq_len - count
                tail.valid_count[slot] = count
                tail.expected_prefix[slot] = seq_len
        self.bind_received_tail(slot)
