"""NVFP4 KV and its native block scales round-trip through the SDSA HiCache host pool."""

import sys

import pytest
import torch

from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    NVFP4KVCacheMethod,
)
from sglang.srt.mem_cache.device_pool_info import KVScaleLayout
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
    prepare_host_pool_config,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.mha import get_mha_host_pool_cls
from sglang.srt.mem_cache.sdsa_kv_pool import SdsaTokenToKVPool
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

PAGE = 64
LAYERS = [0, 3, 7]


def _tokens(pages):
    return (
        torch.tensor(pages, device="cuda")[:, None] * PAGE
        + torch.arange(PAGE, device="cuda")
    ).reshape(-1)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="native NVFP4 KV requires SM100",
)
@pytest.mark.parametrize("with_draft", [False, True])
def test_sdsa_nvfp4_kv_pages_roundtrip(with_draft):
    publish(ServerArgs(model_path="dummy"), role="test")
    try:
        method = NVFP4KVCacheMethod(
            num_layers=len(LAYERS),
            device="cuda",
            page_size=PAGE,
            native_scale_layout=True,
        )
        method.configure_attention_backends("trtllm_mha", "trtllm_mha")
        pool = SdsaTokenToKVPool(
            size=PAGE * 8,
            dtype=torch.float4_e2m1fn_x2,
            page_size=PAGE,
            head_num=1,
            head_dim=128,
            full_attention_layer_ids=LAYERS,
            device="cuda",
            mamba_pool=None,
            sdsa_index_head_dim=128,
            sdsa_index_dtype="nvfp4",
            quant_method=method,
        )
        drafts = (
            (
                MHATokenToKVPool(
                    size=PAGE * 8,
                    page_size=PAGE,
                    dtype=torch.float8_e4m3fn,
                    head_num=1,
                    head_dim=128,
                    layer_num=1,
                    device="cuda",
                    enable_memory_saver=False,
                ),
            )
            if with_draft
            else ()
        )
        config = prepare_host_pool_config(
            root=pool,
            full_layer_mapping={0: 0, 3: 1, 7: 2},
            transfer_layer_id_max=8,
            transfer_page_size=PAGE,
            packed_draft_device_pools=drafts,
        )
        assert [c.pool_name for c in config.sidecars] == [
            PoolName.INDEXER,
            PoolName.INDEXER_SCALE,
        ]
        full = config.root
        info = full.get_device_pool_infos()[0].buffer_info
        assert info.scales.layout == KVScaleLayout.NVFP4_NATIVE
        host = get_mha_host_pool_cls(info)(
            buffer_info=info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=PAGE,
            layout="page_first",
            device_capacity_tokens=full.size,
            start_layer=full.start_layer,
            end_layer=full.end_layer,
            draft_buffer_infos=tuple(
                d.get_device_pool_infos()[0].buffer_info for d in drafts
            ),
        )
        bufs = [
            b.view(torch.uint8)
            for group in (
                full.k_buffer,
                full.v_buffer,
                full.native_k_scale_buffer,
                full.native_v_scale_buffer,
            )
            for b in group
        ]
        rows = [PAGE] * (2 * len(LAYERS)) + [1] * (2 * len(LAYERS))
        for d in drafts:
            bufs += [d.k_buffer[0].view(torch.uint8), d.v_buffer[0].view(torch.uint8)]
            rows += [PAGE, PAGE]
        torch.manual_seed(0)
        for b in bufs:
            b.copy_(torch.randint(0, 256, b.shape, dtype=torch.uint8, device="cuda"))
        want = [b.clone() for b in bufs]
        dev_pages, host_pages = [1, 3], [2, 0]
        host.backup_from_device_all_layer(
            full, _tokens(host_pages).cpu(), _tokens(dev_pages), io_backend="kernel"
        )
        torch.cuda.synchronize()
        for b in bufs:
            b.zero_()
        for layer in range(len(LAYERS)):
            host.load_to_device_per_layer(
                full, _tokens(host_pages), _tokens(dev_pages), layer, "kernel"
            )
        for depth in range(len(drafts)):
            host.load_to_device_per_layer(
                full,
                _tokens(host_pages),
                _tokens(dev_pages),
                len(LAYERS) + depth,
                "kernel",
                is_draft=True,
            )
        torch.cuda.synchronize()
        for b, r, w in zip(bufs, rows, want):
            for page in range(b.shape[0] // r):
                got = b[page * r : (page + 1) * r]
                if page in dev_pages:
                    assert torch.equal(got, w[page * r : (page + 1) * r])
                else:
                    assert not got.any()
        host.destroy()
    finally:
        reset_context()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
