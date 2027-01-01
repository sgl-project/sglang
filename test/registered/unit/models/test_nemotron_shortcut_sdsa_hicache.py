"""SDSA index keys round-trip through the HiCache host pool beside the KV."""

import sys

import pytest
import torch

from sglang.srt.managers.cache_controller import LayerDoneCounter
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
    prepare_host_pool_config,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _build_sidecar_host_pool,
)
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.sdsa_kv_pool import SdsaTokenToKVPool
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

PAGE = 64
HEAD_DIM = 128
LAYERS = [0, 3, 7]  # the full-attention layers of a hybrid; 0, 1, 2 on the device


def make_device_pool(dtype):
    return SdsaTokenToKVPool(
        size=PAGE * 8,
        dtype=dtype,
        page_size=PAGE,
        head_num=1,
        head_dim=HEAD_DIM,
        full_attention_layer_ids=LAYERS,
        device="cuda",
        mamba_pool=None,
        sdsa_index_head_dim=128,
    )


def make_draft_pool(dtype):
    return MHATokenToKVPool(
        size=PAGE * 8,
        page_size=PAGE,
        dtype=dtype,
        head_num=1,
        head_dim=HEAD_DIM,
        layer_num=1,
        device="cuda",
        enable_memory_saver=False,
    )


def slots(pages, device="cpu"):
    return (
        torch.tensor(pages, device=device)[:, None] * PAGE
        + torch.arange(PAGE, device=device)
    ).reshape(-1)


@pytest.fixture
def pools(request):
    layout, backend, dtype, with_draft = request.param
    publish(ServerArgs(model_path="dummy"), role="test")
    device = make_device_pool(dtype)
    drafts = (make_draft_pool(dtype),) if with_draft else ()
    config = prepare_host_pool_config(
        root=device,
        full_layer_mapping={0: 0, 3: 1, 7: 2},
        transfer_layer_id_max=8,
        transfer_page_size=PAGE,
        packed_draft_device_pools=drafts,
    )
    # A dense draft has no index keys, so the sidecar holds the target layers only.
    (sidecar,) = config.sidecars
    assert sidecar.pool_name is PoolName.INDEXER
    assert sidecar.device_to_host_layer == {0: 0, 1: 1, 2: 2}
    full = config.root
    anchor = MHATokenToKVPoolHost(
        full.get_device_pool_infos()[0].buffer_info,
        2,
        0,
        PAGE,
        layout,
        device_capacity_tokens=full.size,
        start_layer=full.start_layer,
        end_layer=full.end_layer,
        draft_buffer_infos=tuple(
            d.get_device_pool_infos()[0].buffer_info for d in drafts
        ),
        write_back_staging=full.hicache_write_back_staging,
    )
    host = _build_sidecar_host_pool(
        config=sidecar, root=config.root, root_host_pool=anchor
    )
    try:
        yield device, anchor, host, backend, config
    finally:
        torch.cuda.synchronize()
        host.destroy()
        anchor.destroy()
        reset_context()


@pytest.mark.parametrize(
    "pools",
    [
        ("layer_first", "kernel", torch.bfloat16, False),
        ("page_first", "kernel", torch.bfloat16, False),
        ("page_first_direct", "direct", torch.bfloat16, False),
        ("page_first", "kernel", torch.float8_e4m3fn, True),
    ],
    indirect=True,
)
def test_sdsa_index_keys_roundtrip(pools):
    device, anchor, host, backend, config = pools
    # Reordered physical pages on both sides.
    source = slots([3, 1], "cuda")
    destination = slots([4, 2], "cuda")
    host_indices = slots([2, 0])
    if backend == "kernel" and not host.can_use_write_back_jit:
        host_indices = host_indices.cuda()
    torch.manual_seed(42)
    device.sdsa_index_k_flat.normal_()
    expected = [b[source].clone() for b in device.sdsa_index_k_buffer_pool]
    mapping = {0: 0, 3: 1, 7: 2}
    engine = L2TransferEngine(backend)
    transfer = L2Transfer(
        host,
        device,
        host_indices,
        source.cpu() if backend == "direct" else source,
        mapping.get,
    )
    engine.submit_device_to_host([transfer]).finish_event.synchronize()
    device.sdsa_index_k_flat.fill_(-99)
    counter = LayerDoneCounter(8)
    producer = counter.update_producer()
    counter.set_consumer(producer)
    device.register_layer_transfer_counter(counter)
    with torch.cuda.stream(engine.host_to_device_stream):
        torch.cuda._sleep(20_000_000)
    engine.submit_host_to_device(
        [
            transfer._replace(
                host_indices=(
                    host_indices.cuda() if backend == "kernel" else host_indices
                ),
                device_indices=(
                    destination.cpu() if backend == "direct" else destination
                ),
            )
        ],
        transfer_layer_id_max=8,
        on_layer_done=counter.events[producer].complete,
    )
    # The production accessor must wait for its layer's load event.
    for layer, saved in zip(LAYERS, expected):
        restored = device.get_index_k_buffer(layer)[destination]
        torch.testing.assert_close(restored, saved, rtol=0, atol=0)
    assert host.size == anchor.size
    # 12 SDSA layers x 256 B/token in production: bytes per token per layer.
    assert host.size_per_token * PAGE == sum(x[0].nbytes for x in host.device_buffers)
    assert host.size_per_token == len(LAYERS) * HEAD_DIM * 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
