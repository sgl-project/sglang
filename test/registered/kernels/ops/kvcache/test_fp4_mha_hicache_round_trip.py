"""Evict token-scaled FP4 KV pages to host and restore them into other device slots."""

import sys

import pytest
import torch

from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4MXBlock16KVCacheMethod,
)
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.mha import get_mha_host_pool_cls
from sglang.srt.mem_cache.pool_host.mha_fp4 import MHATokenToKVPoolFP4Host
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="FP4 HiCache transfers run on CUDA",
)

HEAD_DIM = 128
LAYER_NUM = 2
# Device page 0 is the pool's padding page.
DEVICE_PAGES = 8
# (device pages evicted, host pages, device pages restored into);
# a write that ignores the host index lets the second batch overwrite the first.
BATCHES = (
    ([3, 1], [2, 5], [6, 4]),
    ([7, 2], [0, 6], [1, 5]),
)
# (page_size, head_num); a layer's scale page is page_size * head_num * 8 bytes.
SCALES_2K = (64, 4)
# 40 KiB is over the JIT kernels' 32 KiB TMA stage.
SCALES_40K = (128, 40)
# 8 bytes is not a multiple of the staged write-back's 16-byte rows.
SCALES_8B = (1, 1)


def _rows(pages, page_size, device):
    return torch.cat(
        [torch.arange(p * page_size, (p + 1) * page_size) for p in pages]
    ).to(device)


def _make_pools(page_size, head_num, layout, io_backend):
    pool = MHATokenToKVPool(
        size=(DEVICE_PAGES - 1) * page_size,
        page_size=page_size,
        dtype=torch.float4_e2m1fn_x2,
        head_num=head_num,
        head_dim=HEAD_DIM,
        layer_num=LAYER_NUM,
        device="cuda",
        enable_memory_saver=False,
        quant_method=FP4MXBlock16KVCacheMethod(),
    )
    info = pool.get_device_pool_infos()[0].buffer_info
    host_cls = get_mha_host_pool_cls(info)
    assert host_cls is MHATokenToKVPoolFP4Host
    host = host_cls(
        buffer_info=info,
        host_to_device_ratio=2.0,
        host_size=0,
        page_size=page_size,
        layout=layout,
        device_capacity_tokens=pool.size,
        start_layer=0,
        end_layer=LAYER_NUM,
        write_back_staging=pool.hicache_write_back_staging,
        io_backend=io_backend,
    )
    return pool, host


def _fill_random(buffers):
    gen = torch.Generator(device="cuda").manual_seed(0)
    for layers in buffers.values():
        for buf in layers:
            buf.view(torch.uint8).copy_(
                torch.randint(
                    0, 256, buf.shape, dtype=torch.uint8, device="cuda", generator=gen
                )
            )
    return {
        name: [buf.view(torch.uint8).clone() for buf in layers]
        for name, layers in buffers.items()
    }


def _transfers(host, pool, io_backend, host_pages, device_pages, *, write_back):
    # Same placement as the controller: kernel IO reads host indices on the GPU,
    # except the staged write-back; direct IO reads them on the CPU.
    on_cpu = io_backend == "direct" or (write_back and host.can_use_write_back_jit)
    return [
        L2Transfer(
            host_pool=host,
            device_pool=pool,
            host_indices=_rows(host_pages, host.page_size, "cpu" if on_cpu else "cuda"),
            device_indices=_rows(
                device_pages,
                host.page_size,
                "cpu" if io_backend == "direct" else "cuda",
            ),
        )
    ]


def _host_scale_pages(host):
    # [page, layer, scale page bytes] views; get_page_buffer_meta hands L3 these pages.
    return {
        name: scales.transpose(0, 1) if host.layout == "layer_first" else scales
        for name, scales in (
            ("k_scale", host.k_scale_host),
            ("v_scale", host.v_scale_host),
        )
    }


def _check_host_scales(host, before, host_before):
    written = [p for _, host_pages, _ in BATCHES for p in host_pages]
    others = [p for p in range(host.page_num) if p not in written]
    for name, pages in _host_scale_pages(host).items():
        assert torch.equal(pages[others], host_before[name][others]), (
            f"host {name}: stray write outside {written}"
        )
        for evicted, host_pages, _ in BATCHES:
            for layer_id, device_scales in enumerate(before[name]):
                want = device_scales[_rows(evicted, host.page_size, "cuda")]
                assert torch.equal(
                    pages[host_pages, layer_id], want.reshape(len(evicted), -1).cpu()
                ), f"host {name} layer {layer_id}: pages {evicted} -> {host_pages}"


def _check_device(buffers, before, page_size):
    untouched = [p for p in range(DEVICE_PAGES) if all(p not in b[2] for b in BATCHES)]
    for name, layers in buffers.items():
        for layer_id, buf in enumerate(layers):
            got = buf.view(torch.uint8)
            for evicted, _, restored in BATCHES:
                assert torch.equal(
                    got[_rows(restored, page_size, "cuda")],
                    before[name][layer_id][_rows(evicted, page_size, "cuda")],
                ), f"{name} layer {layer_id}: pages {evicted} -> {restored}"
            assert not got[_rows(untouched, page_size, "cuda")].any(), (
                f"{name} layer {layer_id}: stray write outside {untouched}"
            )


@pytest.mark.parametrize(
    "geometry, layout, io_backend, scale_jit, scale_staged",
    [
        (SCALES_2K, "layer_first", "kernel", True, False),
        (SCALES_2K, "page_first", "kernel", True, True),
        (SCALES_40K, "layer_first", "kernel", False, False),
        (SCALES_40K, "page_first", "kernel", False, True),
        (SCALES_8B, "page_first", "kernel", False, False),
        (SCALES_2K, "layer_first", "direct", False, False),
        (SCALES_2K, "page_first_direct", "direct", False, False),
    ],
)
def test_fp4_pages_restore_into_other_slots(
    geometry, layout, io_backend, scale_jit, scale_staged
):
    page_size, head_num = geometry
    pool, host = _make_pools(page_size, head_num, layout, io_backend)
    try:
        # Pin the scale copy each case names; the payload stages on page_first.
        assert host.can_use_scale_jit == scale_jit
        assert host.scale_can_use_write_back_jit == scale_staged
        assert host.can_use_write_back_jit == (layout == "page_first")

        buffers = {
            "k": pool.k_buffer,
            "v": pool.v_buffer,
            "k_scale": pool.k_scale_buffer,
            "v_scale": pool.v_scale_buffer,
        }
        before = _fill_random(buffers)
        host_before = {
            name: pages.clone() for name, pages in _host_scale_pages(host).items()
        }
        engine = L2TransferEngine(io_backend)
        for evicted, host_pages, _ in BATCHES:
            engine.submit_device_to_host(
                _transfers(
                    host=host,
                    pool=pool,
                    io_backend=io_backend,
                    host_pages=host_pages,
                    device_pages=evicted,
                    write_back=True,
                )
            ).finish_event.synchronize()
        _check_host_scales(host, before, host_before)

        for layers in buffers.values():
            for buf in layers:
                buf.zero_()
        for _, host_pages, restored in BATCHES:
            engine.submit_host_to_device(
                _transfers(
                    host=host,
                    pool=pool,
                    io_backend=io_backend,
                    host_pages=host_pages,
                    device_pages=restored,
                    write_back=False,
                ),
                transfer_layer_id_max=LAYER_NUM,
            ).finish_event.synchronize()
        _check_device(buffers, before, page_size)
    finally:
        torch.cuda.synchronize()
        host.destroy()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
