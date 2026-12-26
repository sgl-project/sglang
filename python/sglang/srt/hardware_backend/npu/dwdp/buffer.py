"""Composite ND/NZ expert views with resident local shards and two remote page pools."""

import torch

from sglang.srt.layers.moe.dwdp.layout import PageAlignedLayout


def shard_layout(tensor):
    """Get the physical size, including padding within each NZ expert."""
    from sglang.srt.hardware_backend.npu.eplb import _expert_storage_layout

    fmt = torch.ops.npu.get_npu_format(tensor)
    if fmt in (0, 2):
        return tensor.nbytes, 2
    layout = _expert_storage_layout(tensor)
    return layout.expert_byte_shape[1] * tensor.shape[0], layout.npu_format


def tensor_from_pointer(pointer, nbytes, shape, dtype, device, fmt):
    import torch_npu

    # ModelSlim packs four INT8 storage bytes into each W4A8 INT32 element.
    # Rebuild the NZ descriptor in its storage dtype before restoring the view.
    packed = fmt != 2 and dtype == torch.int32
    if packed:
        shape = (*shape[:-1], shape[-1] * 4)
        dtype = torch.int8
    storage = torch_npu._C._construct_storage_from_data_pointer(pointer, device, nbytes)
    tensor = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
        {
            "size": tuple(shape),
            "stride": torch.empty(shape, device="meta").stride(),
            "dtype": dtype,
            "storage_offset": 0,
            "npu_format": fmt,
        },
        storage,
    )
    if (
        torch.ops.npu.get_npu_format(tensor) != fmt
        or torch_npu.get_storage_size(tensor) * tensor.element_size() != nbytes
    ):
        raise ValueError("NPU DWDP: incompatible physical weight layout")
    return tensor.view(torch.int32) if packed else tensor


def bind_expert_weights(layers, specs, transport):
    """Grow each slot to its largest layer, reusing pages in mapping order."""
    page_size = 8 * transport.granularity
    pools = ([], [])
    tensors = {}
    for i, (layer, experts) in enumerate(layers.items()):
        pool = pools[i % 2]
        used = 0
        weights = {}
        for name, spec in specs[layer].items():
            handle, size, nbytes, fmt = transport.handles[layer, name]
            start = transport.rank * spec.local_experts
            layout = PageAlignedLayout.compute(
                expert_bytes=nbytes // spec.local_experts,
                num_experts=spec.num_experts,
                local_start=start,
                local_end=start + spec.local_experts,
                granularity=transport.granularity,
                pool_granularity=page_size,
                handle_phys_size=size,
            )
            ptr = transport.views.reserve(layout.total_size)
            local = ptr + layout.pre_size
            transport.views.map(local, layout.mnnvl_size, handle)
            for base, count in (
                (ptr, layout.pre_pages),
                (local + layout.mnnvl_size, layout.post_pages),
            ):
                for page in range(count):
                    if used == len(pool):
                        pool.append(transport.allocate(page_size))
                    transport.views.map(base + page * page_size, page_size, pool[used])
                    used += 1
            weights[name] = tensor_from_pointer(
                ptr + layout.pre_padding,
                layout.expert_bytes * spec.num_experts,
                spec.full_shape,
                spec.dtype,
                transport.device,
                fmt,
            )
            if spec.dtype == torch.float8_e4m3fn:
                weights[name] = weights[name].transpose(1, 2)
        experts.bind_full_expert_weights(weights)
        tensors[layer] = weights
    return tensors
