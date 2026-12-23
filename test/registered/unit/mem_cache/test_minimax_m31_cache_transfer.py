"""NVFP4 cache transport preserves every payload byte, block scale and cached prefix."""

import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.minimax import minimax_index_transfer_pages
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.utils import (
    build_kv_layer_ids,
    get_kv_transfer_buf_infos,
    setup_state_kv_args,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.minimax_m3_nvfp4_pool import MiniMaxM3Nvfp4KVPool
from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS
from sglang.srt.mem_cache.pool_host.minimax_m3_nvfp4 import (
    MiniMaxM3Nvfp4IndexKPoolHost,
    MiniMaxM3Nvfp4MainKVPoolHost,
)
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def token_mapping(pages, length):
    return (torch.tensor(pages)[:, None] * 128 + torch.arange(128)).flatten()[:length]


def make_pool(start_layer=0, layer_num=2):
    layers = list(range(start_layer, start_layer + layer_num))
    return MiniMaxM3Nvfp4KVPool(
        size=768,
        page_size=128,
        dtype=torch.float8_e4m3fn,
        head_num=2,
        head_dim=128,
        idx_head_dim=128,
        dense_layer_ids=[],
        sparse_layer_ids=layers,
        disable_value_sparse_layer_ids=layers,
        device="cpu",
        start_layer=start_layer,
        end_layer=start_layer + layer_num,
    )


def make_main_host(main_pool, layout):
    return MiniMaxM3Nvfp4MainKVPoolHost(
        main_pool.get_device_pool_infos()[0].buffer_info,
        2,
        0,
        128,
        layout,
        pin_memory=False,
        device_capacity_tokens=main_pool.size,
        start_layer=main_pool.start_layer,
        end_layer=main_pool.end_layer,
    )


def make_host_pools(pool, layout):
    main = make_main_host(pool.main_pool, layout)
    index = MiniMaxM3Nvfp4IndexKPoolHost(
        pool.index_k_pool.get_device_pool_infos()[0].buffer_info,
        main,
        layout,
        pin_memory=False,
        start_layer=pool.index_k_pool.start_layer,
        end_layer=pool.index_k_pool.end_layer,
    )
    return main, index


def fill_pool(pool):
    for sub_pool in (pool.main_pool, pool.index_k_pool):
        sub_pool.slab.random_(0, 256)


class CopyingKVManager:
    get_mha_kv_ptrs_with_pp = CommonKVManager.get_mha_kv_ptrs_with_pp
    get_mla_kv_ptrs_with_pp = CommonKVManager.get_mla_kv_ptrs_with_pp
    _generic_entry_pairs = MooncakeKVManager._generic_entry_pairs
    _transfer_copies = MooncakeKVManager._transfer_copies
    is_mla_backend = False
    is_hybrid_mla_backend = False
    enable_custom_mem_pool = False
    pp_size = 1
    max_transfer_batch_indices = 0
    max_transfer_batch_descriptors = 0
    kv_args = SimpleNamespace(prefill_start_layer=0)

    def __init__(self, src_ptrs, dst_ptrs):
        attach_mooncake_transport(
            self,
            engine_writes(self._copy),
            kv=src_ptrs,
            peer_kv=dst_ptrs,
            sessions=("cpu-test",),
        )

    @staticmethod
    def _copy(session, blocks):
        for src, dst, size in blocks:
            ctypes.memmove(dst, src, size)
        return 0


def static_storage(pool) -> StaticKVStorage:
    """The storage a static pool registers with PD peers through."""
    allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
    return StaticKVStorage(None, allocator)


@pytest.mark.parametrize("length,prefix", [(257, 0), (257, 128), (256, 256)])
def test_pd_transfer_sends_the_suffix_with_all_scales(length, prefix):
    src, dst = make_pool(), make_pool()
    fill_pool(src)
    for sub_pool in (dst.main_pool, dst.index_k_pool):
        sub_pool.slab.fill_(173)
    source_pages = minimax_index_transfer_pages(
        token_mapping([1, 3, 2], length), page_size=128, prefix_len=prefix
    )
    destination_slots = token_mapping([4, 5, 6], length)
    destination_slots[:prefix] = -1  # L2-hit slots may not be restored yet.
    destination_pages = minimax_index_transfer_pages(
        destination_slots, page_size=128, prefix_len=prefix
    )
    src_storage, dst_storage = static_storage(src), static_storage(dst)
    src_args, dst_args = KVArgs(), KVArgs()
    setup_state_kv_args(src_args, src_storage)
    setup_state_kv_args(dst_args, dst_storage)
    assert src_args.state_types == [StateType.MINIMAX_INDEX_K]

    def state(args):
        return args.state_data_ptrs[0], args.state_data_lens[0], args.state_item_lens[0]

    def kv_layer_ids(pool, storage):
        return build_kv_layer_ids(
            token_to_kv_pool=pool,
            draft_token_to_kv_pool=None,
            num_draft_entries=0,
            num_hidden_layers=2,
            storage=storage,
        )

    # Main rows pair by layer id like production; the index state is flat.
    channels = [
        (
            get_kv_transfer_buf_infos(src_storage),
            get_kv_transfer_buf_infos(dst_storage),
            False,
            kv_layer_ids(src, src_storage),
            kv_layer_ids(dst, dst_storage),
        ),
        (state(src_args), state(dst_args), True, None, None),
    ]
    assert channels[0][3] == [0, 1]
    for (sp, sl, si), (dp, dl, di), flat, src_ids, dst_ids in channels:
        assert si == di and sl == dl
        manager = CopyingKVManager(sp, dp)
        assert (
            MooncakeKVManager._send_kvcache_generic(
                manager,
                mooncake_session_id="cpu-test",
                item_lens=si,
                prefill_data_indices=source_pages,
                dst_data_indices=destination_pages,
                executor=None,
                force_flat=flat,
                src_layer_ids=src_ids,
                dst_layer_ids=dst_ids,
                src_keys=manager._local_keys.kv,
                dst_keys=manager._peers["cpu-test"].keys.kv,
            )
            == 0
        )
    copied = dict(zip(destination_pages.tolist(), source_pages.tolist()))
    for sub in ("main_pool", "index_k_pool"):
        before, after = getattr(src, sub).slab, getattr(dst, sub).slab
        for page in range(after.shape[1]):
            if page in copied:
                assert torch.equal(before[:, copied[page]], after[:, page])
            else:
                assert torch.all(after[:, page] == 173)


@pytest.mark.parametrize("start_layer", [0, 4])
def test_retraction_round_trip_preserves_unaligned_rows_and_scales(start_layer):
    pool = make_pool(start_layer)
    fill_pool(pool)
    src = torch.tensor([127, 128, 131, 259, 514])
    dst = torch.tensor([520, 600, 621, 700, 750])
    for sub_pool in (pool.main_pool, pool.index_k_pool):
        sub_pool.cpu_offloading_chunk_size = 2
    with patch(
        "sglang.srt.mem_cache.minimax_m3_nvfp4_pool.current_platform.synchronize"
    ):
        snapshot = pool.get_cpu_copy(src, req_pool_index=0)
        pool.load_cpu_copy(snapshot, dst, req_pool_index=0)
    for sub_pool in (pool.main_pool, pool.index_k_pool):
        for layer in range(
            sub_pool.start_layer, sub_pool.start_layer + sub_pool.layer_num
        ):
            expected = sub_pool.get_quantized_rows(layer, src)
            actual = sub_pool.get_quantized_rows(layer, dst)
            for left, right in zip(expected, actual):
                assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))


@pytest.mark.parametrize("layout", ["layer_first", "page_first", "page_first_direct"])
@pytest.mark.parametrize("backend", ["kernel", "direct"])
def test_host_round_trip_preserves_pages_and_other_layers(layout, backend):
    pool = make_pool()
    fill_pool(pool)
    sub_pools = (pool.main_pool, pool.index_k_pool)
    originals = [sub.slab[:, [1, 3]].clone() for sub in sub_pools]
    main, index = make_host_pools(pool, layout)
    try:
        device_indices = torch.cat([torch.arange(128, 256), torch.arange(384, 512)])
        host_indices = torch.cat([torch.arange(256, 384), torch.arange(640, 768)])
        target_indices = torch.arange(512, 768)
        for host, device in ((main, pool.main_pool), (index, pool.index_k_pool)):
            host.backup_from_device_all_layer(
                device, host_indices, device_indices, backend
            )
        for sub in sub_pools:
            sub.slab.zero_()
        for host, device in ((main, pool.main_pool), (index, pool.index_k_pool)):
            load = host.prepare_layer_loader(
                device, host_indices, target_indices, backend
            )
            load(1)
            assert torch.count_nonzero(device.rows[0]) == 0
            load(0)
        # Whole rows, padding included, land on the target pages only.
        for expected, sub in zip(originals, sub_pools):
            assert torch.equal(expected, sub.slab[:, [4, 5]])
            assert torch.count_nonzero(sub.slab[:, [0, 1, 2, 3, 6]]) == 0
    finally:
        index.destroy()
        main.destroy()


def test_invalid_host_pages_fail_before_writing():
    pool = make_pool()
    host = make_main_host(pool.main_pool, "layer_first")
    try:
        valid = torch.arange(128)
        bad_indices = [
            torch.arange(127),
            torch.arange(1, 129),
            valid.flip(0),
            valid - 128,
            valid + host.size,
            valid.float(),
        ]
        for indices in bad_indices:
            with pytest.raises(ValueError):
                host.backup_from_device_all_layer(
                    pool.main_pool, indices, valid, "kernel"
                )
        assert torch.count_nonzero(pool.main_pool.slab) == 0
    finally:
        host.destroy()


def storage_config(model_name="m31-nvfp4"):
    return HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=model_name,
    )


@pytest.mark.parametrize("layout", ["layer_first", "page_first", "page_first_direct"])
def test_file_storage_round_trip_restores_main_and_index_rows(layout, tmp_path):
    pool = make_pool()
    fill_pool(pool)
    sub_pools = (pool.main_pool, pool.index_k_pool)
    originals = [sub.slab[:, [1, 3]].clone() for sub in sub_pools]
    keys = ["first", "second"]
    main, index = make_host_pools(pool, layout)
    try:
        device_indices = torch.cat([torch.arange(128, 256), torch.arange(384, 512)])
        host_indices = torch.cat([torch.arange(256, 384), torch.arange(640, 768)])
        for host, device in ((main, pool.main_pool), (index, pool.index_k_pool)):
            host.backup_from_device_all_layer(
                device, host_indices, device_indices, "kernel"
            )
        writer = HiCacheFile(storage_config(), file_path=str(tmp_path))
        writer.register_mem_host_pool_v2(index, PoolName.INDEXER)
        # The controller writes the KV anchor page by page and the KV-derived
        # index sidecar through the v2 pool transfers.
        for i, key in enumerate(keys):
            assert writer.set(key, main.get_data_page(host_indices[i * 128]))
        transfer = PoolTransfer(PoolName.INDEXER, host_indices=host_indices, keys=keys)
        assert all(writer.batch_set_v2([transfer])[PoolName.INDEXER])

        for host in (main, index):
            host.kv_buffer.zero_()
        for sub in sub_pools:
            sub.slab.zero_()

        reader = HiCacheFile(storage_config(), file_path=str(tmp_path))
        reader.register_mem_host_pool_v2(index, PoolName.INDEXER)
        assert reader.batch_exists_v2(keys, [transfer]).kv_hit_pages == len(keys)
        restore_indices = torch.cat([torch.arange(0, 128), torch.arange(384, 512)])
        for i, key in enumerate(keys):
            page = reader.get(key, main.get_dummy_flat_data_page())
            main.set_from_flat_data_page(restore_indices[i * 128], page)
        transfer.host_indices = restore_indices
        assert all(reader.batch_get_v2([transfer])[PoolName.INDEXER])

        target_indices = torch.arange(512, 768)
        for host, device in ((main, pool.main_pool), (index, pool.index_k_pool)):
            load = host.prepare_layer_loader(
                device, restore_indices, target_indices, "kernel"
            )
            for layer in range(host.layer_num):
                load(layer)
        # Whole rows, padding included, land on the target pages only.
        for expected, sub in zip(originals, sub_pools):
            assert torch.equal(expected, sub.slab[:, [4, 5]])
            assert torch.count_nonzero(sub.slab[:, [0, 1, 2, 3, 6]]) == 0
    finally:
        index.destroy()
        main.destroy()


def dspark_params(target, draft):
    return CacheInitParams(
        False,
        # A request table without recurrent-state slots.
        SimpleNamespace(holds_state_slots=False),
        # A static allocator: no unified KV storage.
        SimpleNamespace(get_kvcache=lambda: target, storage=None),
        128,
        sidecar_draft_device_pools=(draft,),
    )


def build_stack(params, target, storage_backend=None):
    return assembler.build_minimax_sparse_hicache_stack(
        params=params,
        sparse_pool=target,
        load_cache_event=None,
        storage_backend=storage_backend,
    )


def make_draft_pool(size=768, page_size=128, layer_num=5):
    return MHATokenToKVPool(
        size=size,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=128,
        layer_num=layer_num,
        device="cpu",
        enable_memory_saver=False,
    )


@pytest.fixture
def cpu_host_allocation(monkeypatch):
    # Keep CPU tests independent of CUDA host registration and DMA streams.
    monkeypatch.setattr(
        "sglang.srt.mem_cache.pool_host.base._cuda_host_unregister", lambda buffer: None
    )
    monkeypatch.setitem(
        ALLOC_MEMORY_FUNCS,
        "cpu",
        lambda dims, dtype, device, **kwargs: torch.empty(
            dims, dtype=dtype, device=device
        ),
    )
    monkeypatch.setattr(
        assembler,
        "HybridCacheController",
        lambda allocator, group, page_size, tp_group, **kwargs: SimpleNamespace(
            mem_pool_host=group,
            page_size=page_size,
            transfer_layer_id_max=kwargs["transfer_layer_id_max"],
        ),
    )


def test_minimax_nvfp4_rejects_direct_io_on_hip():
    """ROCm must reject CUDA-only direct copies before allocating the host pool."""
    target = make_pool()
    with (
        published_topology(device="cpu", hicache_io_backend="direct"),
        patch("sglang.srt.utils.is_hip", return_value=True),
        patch.object(
            MiniMaxM3Nvfp4MainKVPoolHost,
            "__init__",
            side_effect=AssertionError("unexpected host pool allocation"),
        ),
        pytest.raises(ValueError, match="hicache-io-backend kernel"),
    ):
        build_stack(CacheInitParams(False, None, None, target.page_size), target)


def test_page_row_host_table_uses_device_aliases(monkeypatch):
    """ROCm maps registered host memory at a distinct device address, so the
    page-row kernel's host table must hold each layer's device alias."""
    from sglang.kernels.ops.kvcache import nvfp4_hicache
    from sglang.srt.mem_cache.pool_host import common
    from sglang.srt.mem_cache.pool_host import minimax_m3_nvfp4 as module

    alias_offset = 1 << 40
    monkeypatch.setattr(module, "_is_hip", True)
    monkeypatch.setattr(nvfp4_hicache, "warmup_page_row_transfer", lambda: None)
    monkeypatch.setattr(
        common,
        "_resolve_device_accessible_ptr_fn",
        lambda: lambda tensor, device_index: tensor.data_ptr() + alias_offset,
    )
    tensor = torch.tensor
    monkeypatch.setattr(
        torch, "tensor", lambda data, *, dtype, device: tensor(data, dtype=dtype)
    )
    pool = object.__new__(MiniMaxM3Nvfp4IndexKPoolHost)
    pool.layout, pool.pin_memory, pool.layer_num = "page_first", True, 2
    pool.kv_buffer = torch.empty((3, 2, 1, 128), dtype=torch.uint8)
    device_rows = SimpleNamespace(device=torch.device("cuda", 0), data_ptr=lambda: 0)
    pool.device_rows = [device_rows] * 2

    pool._init_page_row_transfer()

    assert pool._page_row_tables[0].tolist() == [
        pool._host_layer_pages(i).data_ptr() + alias_offset for i in range(2)
    ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
