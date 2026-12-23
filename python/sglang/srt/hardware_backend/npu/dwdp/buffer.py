"""Composite ND views: resident local shards plus two remote-only page slots.

Remote bytes sharing a resident boundary page are copied into that page's
padding. Only the owning rank's logical expert slice is exposed to peers.
"""

import torch

from sglang.srt.layers.moe.dwdp.layout import PageAlignedLayout


def tensor_from_pointer(pointer, nbytes, *, shape, dtype, device):
    import torch_npu

    # Non-owning storage: the buffer/transport must outlive every tensor view.
    storage = torch_npu._C._construct_storage_from_data_pointer(pointer, device, nbytes)
    stride, steps = [], 1
    for dimension in reversed(shape):
        stride.append(steps)
        steps *= dimension
    return torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
        dict(
            size=shape,
            stride=tuple(reversed(stride)),
            nbytes=nbytes,
            dtype=dtype,
            data_ptr=pointer,
            storage_offset=0,
            device=device,
            npu_format=2,
            layout=torch.strided,
            requires_grad=False,
        ),
        storage,
    )


class NpuWeightBuffer:
    def __init__(self, specs, transport, rank):
        self.layer_indices = sorted(specs)
        self._slots = {li: i % 2 for i, li in enumerate(self.layer_indices)}
        self._transport = transport
        self.tensors = {li: {} for li in specs}
        self._reservations, self._mappings = [], []
        layouts = {}
        page_size = 8 * transport.granularity
        slot_sizes = [0, 0]
        for li, weights in specs.items():
            total = 0
            for name, spec in weights.items():
                local = spec.local_experts
                layout = PageAlignedLayout.compute(
                    expert_bytes=spec.expert_bytes,
                    num_experts=spec.num_experts,
                    local_start=rank * local,
                    local_end=(rank + 1) * local,
                    granularity=transport.granularity,
                    pool_granularity=page_size,
                    handle_phys_size=transport.local_allocations[li, name].size,
                )
                layouts[li, name] = layout
                total += layout.pre_size + layout.post_size
            slot = self._slots[li]
            slot_sizes[slot] = max(slot_sizes[slot], total)
        # Physical pages belong to the transport; all composite mappings are
        # removed before it frees either pool pages or resident source handles.
        self.slot_sizes = slot_sizes
        pool = [
            [transport.allocate(page_size) for _ in range(size // page_size)]
            for size in slot_sizes
        ]
        try:
            for li, weights in specs.items():
                pages = iter(pool[self._slots[li]])
                for name, spec in weights.items():
                    layout = layouts[li, name]
                    pointer = transport.reserve(layout.total_size)
                    self._reservations.append(pointer)
                    for offset, size in (
                        (0, layout.pre_size),
                        (layout.pre_size + layout.mnnvl_size, layout.post_size),
                    ):
                        for page in range(size // page_size):
                            address = pointer + offset + page * page_size
                            allocation = next(pages)
                            transport.map(address, page_size, allocation.handle)
                            self._mappings.append(address)
                    address = pointer + layout.pre_size
                    allocation = transport.local_allocations[li, name]
                    transport.map(address, layout.mnnvl_size, allocation.handle)
                    self._mappings.append(address)
                    self.tensors[li][name] = tensor_from_pointer(
                        pointer + layout.pre_padding,
                        layout.expert_bytes * layout.num_experts,
                        shape=spec.full_shape,
                        dtype=spec.dtype,
                        device=transport.device,
                    )
        except Exception:
            self.release()
            raise

    def buffer_index_for_layer(self, layer):
        return self._slots[layer]

    def release(self):
        self.tensors.clear()
        while self._mappings:
            self._transport.unmap(self._mappings[-1])
            self._mappings.pop()
        while self._reservations:
            self._transport.release_address(self._reservations[-1])
            self._reservations.pop()
