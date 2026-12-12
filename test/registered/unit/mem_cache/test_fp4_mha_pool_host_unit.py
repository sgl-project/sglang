"""Unit tests for the FP4 token-scaled MHA host pool (fp4_e4m3_block16)."""

import ctypes
import unittest
from unittest import mock

import torch

from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4MXBlock16KVCacheMethod,
)
from sglang.srt.mem_cache.device_pool_info import (
    KVBufferLayout,
    KVBuffers,
    KVScaleBuffers,
    KVScaleLayout,
    MHABufferInfo,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKVPoolHost,
    get_mha_host_pool_cls,
)
from sglang.srt.mem_cache.pool_host.mha_fp4 import MHATokenToKVPoolFP4Host
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE_SIZE = 4
LAYER_NUM = 2
HEAD_NUM = 2
LOGICAL_HEAD_DIM = 32
PHYS_HEAD_DIM = LOGICAL_HEAD_DIM // 2
SF_DIM = LOGICAL_HEAD_DIM // 16
SF_TOKEN_BYTES = HEAD_NUM * SF_DIM
SF_PAGE_BYTES = PAGE_SIZE * SF_TOKEN_BYTES


def _make_host(layout: str = "page_first"):
    host = MHATokenToKVPoolFP4Host.__new__(MHATokenToKVPoolFP4Host)
    host.layout = layout
    host.page_size = PAGE_SIZE
    host.layer_num = LAYER_NUM
    host.target_layer_num = LAYER_NUM
    host.page_num = 4
    host.size = host.page_num * PAGE_SIZE
    host.head_num = HEAD_NUM
    host.head_dim = PHYS_HEAD_DIM
    host.v_head_dim = PHYS_HEAD_DIM
    host.dtype = torch.uint8
    host.k_sf_token_bytes = SF_TOKEN_BYTES
    host.v_sf_token_bytes = SF_TOKEN_BYTES
    host.k_sf_page_bytes = SF_PAGE_BYTES
    host.v_sf_page_bytes = SF_PAGE_BYTES
    scale_shape = (
        (LAYER_NUM, host.page_num, SF_PAGE_BYTES)
        if layout == "layer_first"
        else (host.page_num, LAYER_NUM, SF_PAGE_BYTES)
    )
    host.k_scale_host = torch.zeros(scale_shape, dtype=torch.uint8)
    host.v_scale_host = torch.zeros(scale_shape, dtype=torch.uint8)
    if layout == "layer_first":
        host.k_scale_host_layers = [host.k_scale_host[i] for i in range(LAYER_NUM)]
        host.v_scale_host_layers = [host.v_scale_host[i] for i in range(LAYER_NUM)]
    else:
        host.k_scale_host_layers = list(host.k_scale_host.transpose(0, 1))
        host.v_scale_host_layers = list(host.v_scale_host.transpose(0, 1))
    host.k_scale_device_rows = []
    host.v_scale_device_rows = []
    return host


def _make_fp4_buffer_info(
    layer_num: int = LAYER_NUM, total_slots: int = 16, recipe: str | None = None
):
    k_bufs = tuple(
        torch.zeros((total_slots, HEAD_NUM, PHYS_HEAD_DIM), dtype=torch.uint8)
        for _ in range(layer_num)
    )
    v_bufs = tuple(
        torch.zeros((total_slots, HEAD_NUM, PHYS_HEAD_DIM), dtype=torch.uint8)
        for _ in range(layer_num)
    )
    k_scales = tuple(
        torch.zeros((total_slots, HEAD_NUM, SF_DIM), dtype=torch.uint8)
        for _ in range(layer_num)
    )
    v_scales = tuple(
        torch.zeros((total_slots, HEAD_NUM, SF_DIM), dtype=torch.uint8)
        for _ in range(layer_num)
    )
    ptrs = torch.zeros(layer_num, dtype=torch.uint64)
    return MHABufferInfo(
        buffers=KVBuffers(
            k=k_bufs,
            v=v_bufs,
            k_data_ptrs=ptrs,
            v_data_ptrs=ptrs,
            layout=KVBufferLayout.NHD,
        ),
        page_size=PAGE_SIZE,
        head_num=HEAD_NUM,
        head_dim=PHYS_HEAD_DIM,
        v_head_dim=PHYS_HEAD_DIM,
        dtype=torch.uint8,
        device=torch.device("cpu"),
        scales=KVScaleBuffers(
            k=k_scales, v=v_scales, layout=KVScaleLayout.TOKEN, recipe=recipe
        ),
    )


class TestFP4MHATokenToKVPoolHost(CustomTestCase):
    def test_get_mha_host_pool_cls_routes_token_scales(self):
        info = _make_fp4_buffer_info()
        self.assertIs(get_mha_host_pool_cls(info), MHATokenToKVPoolFP4Host)
        with self.assertRaises(ValueError):
            MHATokenToKVPoolHost(
                info,
                1.0,
                0,
                PAGE_SIZE,
                "page_first",
                pin_memory=False,
                device_capacity_tokens=16,
                start_layer=0,
                end_layer=LAYER_NUM,
            )

    def test_size_per_token_and_packed_draft_accounting(self):
        target_info = _make_fp4_buffer_info(layer_num=2)
        draft_info = _make_fp4_buffer_info(layer_num=1)
        host = MHATokenToKVPoolFP4Host(
            target_info,
            1.0,
            0,
            PAGE_SIZE,
            "page_first",
            pin_memory=False,
            device_capacity_tokens=16,
            start_layer=0,
            end_layer=2,
            draft_buffer_infos=(draft_info,),
        )
        try:
            expected_payload_per_layer = 2 * HEAD_NUM * PHYS_HEAD_DIM
            expected_scale_per_layer = 2 * HEAD_NUM * SF_DIM
            self.assertEqual(
                host.get_size_per_token(),
                3 * (expected_payload_per_layer + expected_scale_per_layer),
            )
            self.assertEqual(
                host.get_mapping_lengths(),
                [
                    host.size * 3 * expected_payload_per_layer,
                    host.page_num * 3 * SF_PAGE_BYTES,
                    host.page_num * 3 * SF_PAGE_BYTES,
                ],
            )
        finally:
            host.destroy()

    def test_storage_objects_round_trip_payload_and_scales(self):
        def read(ptrs, sizes):
            return b"".join(ctypes.string_at(p, s) for p, s in zip(ptrs, sizes))

        def to_indices(pages):
            return torch.cat(
                [torch.arange(p * PAGE_SIZE, (p + 1) * PAGE_SIZE) for p in pages]
            )

        for layout in ("page_first", "page_first_direct", "layer_first"):
            with self.subTest(layout=layout):

                def make(seed):
                    host = _make_host(layout=layout)
                    gen = torch.Generator().manual_seed(seed)
                    host.kv_buffer = torch.randint(
                        0,
                        256,
                        (2 * host.size * LAYER_NUM * HEAD_NUM * PHYS_HEAD_DIM,),
                        dtype=torch.uint8,
                        generator=gen,
                    )
                    for scales in (host.k_scale_host, host.v_scale_host):
                        scales.copy_(
                            torch.randint(
                                0, 256, scales.shape, dtype=torch.uint8, generator=gen
                            )
                        )
                    return host

                src, dst = make(0), make(1)
                src_pages, dst_pages = [2, 0], [1, 3]
                src_ptrs, src_sizes = src.get_page_buffer_meta(to_indices(src_pages))
                objects = [read(p, s) for p, s in zip(src_ptrs, src_sizes)]
                dst_ptrs, dst_sizes = dst.get_page_buffer_meta(to_indices(dst_pages))
                for obj, ptrs, sizes in zip(objects, dst_ptrs, dst_sizes):
                    offset = 0
                    for ptr, size in zip(ptrs, sizes):
                        ctypes.memmove(ptr, obj[offset : offset + size], size)
                        offset += size
                for sp, dp in zip(src_pages, dst_pages):
                    if layout == "layer_first":
                        self.assertTrue(
                            torch.equal(
                                dst.k_scale_host[:, dp], src.k_scale_host[:, sp]
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                dst.v_scale_host[:, dp], src.v_scale_host[:, sp]
                            )
                        )
                    else:
                        self.assertTrue(
                            torch.equal(dst.k_scale_host[dp], src.k_scale_host[sp])
                        )
                        self.assertTrue(
                            torch.equal(dst.v_scale_host[dp], src.v_scale_host[sp])
                        )

    def test_device_pool_mha_buffer_info_reports_packed_fp4_head_dim(self):
        pool = MHATokenToKVPool(
            size=12,
            page_size=PAGE_SIZE,
            dtype=torch.uint8,
            head_num=HEAD_NUM,
            head_dim=LOGICAL_HEAD_DIM,
            layer_num=LAYER_NUM,
            device="cpu",
            enable_memory_saver=False,
            quant_method=FP4MXBlock16KVCacheMethod(),
        )
        info = pool._mha_buffer_info()
        self.assertEqual(info.head_dim, PHYS_HEAD_DIM)
        self.assertEqual(info.v_head_dim, PHYS_HEAD_DIM)
        self.assertIs(get_mha_host_pool_cls(info), MHATokenToKVPoolFP4Host)

    def test_validation_rejects_asymmetric_strided_and_unaligned_inputs(self):
        base = _make_fp4_buffer_info()
        asym = MHABufferInfo(
            buffers=base.buffers,
            page_size=base.page_size,
            head_num=base.head_num,
            head_dim=PHYS_HEAD_DIM,
            v_head_dim=PHYS_HEAD_DIM + 2,
            dtype=base.dtype,
            device=base.device,
            scales=base.scales,
        )
        with self.assertRaises(NotImplementedError):
            get_mha_host_pool_cls(asym)

        strided_k = torch.zeros((16, HEAD_NUM, SF_DIM * 2), dtype=torch.uint8)[
            :, :, :SF_DIM
        ]
        strided_info = MHABufferInfo(
            buffers=base.buffers,
            page_size=base.page_size,
            head_num=base.head_num,
            head_dim=PHYS_HEAD_DIM,
            v_head_dim=PHYS_HEAD_DIM,
            dtype=base.dtype,
            device=base.device,
            scales=KVScaleBuffers(
                k=(strided_k, strided_k),
                v=base.scales.v,
                layout=KVScaleLayout.TOKEN,
            ),
        )
        with self.assertRaisesRegex(ValueError, "contiguous"):
            MHATokenToKVPoolFP4Host(
                strided_info,
                1.0,
                0,
                PAGE_SIZE,
                "page_first",
                pin_memory=False,
                device_capacity_tokens=16,
                start_layer=0,
                end_layer=LAYER_NUM,
            )

        host = _make_host("page_first")
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            host._scale_page_ids(
                torch.tensor([0, 1, 2], dtype=torch.int64),
                torch.tensor([0, 1, 2], dtype=torch.int64),
            )

    def test_scale_transfer_dispatch_preserves_scales_across_layouts(self):
        host_indices = torch.tensor([8, 9, 10, 11, 0, 1, 2, 3], dtype=torch.int64)
        device_indices = torch.tensor([4, 5, 6, 7, 12, 13, 14, 15], dtype=torch.int64)

        def copy_lf_pf(*, src_layers, dst, src_indices, dst_indices, **_):
            for layer_id, src in enumerate(src_layers):
                dst[dst_indices, layer_id] = src[src_indices]

        def copy_pf_lf(*, src, dst, src_indices, dst_indices, layer_id, **_):
            dst[dst_indices] = src[src_indices, layer_id]

        def copy_all_lf(*, src_layers, dst_layers, src_indices, dst_indices, **_):
            for src, dst in zip(src_layers, dst_layers):
                dst[dst_indices] = src[src_indices]

        def copy_one_lf(*, src, dst, src_indices, dst_indices, **_):
            dst[dst_indices] = src[src_indices]

        def copy_direct(*, src_layers, dst_layers, src_indices, dst_indices, **_):
            for src, dst in zip(src_layers, dst_layers):
                dst[dst_indices] = src[src_indices]

        def copy_direct_all_pf(*, src_ptrs, dst_ptrs, src_indices, dst_indices, **_):
            dst = dst_ptrs[0]
            self.assertEqual(dst.ndim, 4)
            self.assertEqual(dst.shape[2], 1)
            for layer_id, src in enumerate(src_ptrs):
                dst[dst_indices, layer_id, 0] = src[src_indices]

        def copy_direct_one_pf(
            *, src_ptrs, dst_ptrs, src_indices, dst_indices, layer_id, **_
        ):
            src = src_ptrs[0]
            self.assertEqual(src.ndim, 4)
            self.assertEqual(src.shape[2], 1)
            dst_ptrs[0][dst_indices] = src[src_indices, layer_id, 0]

        cases = (
            ("page_first", "kernel"),
            ("layer_first", "kernel"),
            ("page_first_direct", "direct"),
            ("layer_first", "direct"),
        )
        for layout, io_backend in cases:
            with self.subTest(layout=layout, io_backend=io_backend):
                info = _make_fp4_buffer_info()
                gen = torch.Generator().manual_seed(42)
                for buf in (*info.scales.k, *info.scales.v):
                    buf.copy_(
                        torch.randint(
                            0, 256, buf.shape, dtype=torch.uint8, generator=gen
                        )
                    )
                expected_k = [b[device_indices].clone() for b in info.scales.k]
                expected_v = [b[device_indices].clone() for b in info.scales.v]
                host = MHATokenToKVPoolFP4Host(
                    info,
                    1.0,
                    0,
                    PAGE_SIZE,
                    layout,
                    pin_memory=False,
                    device_capacity_tokens=16,
                    start_layer=0,
                    end_layer=LAYER_NUM,
                )
                try:
                    # Force the mocked fallback scale-transfer path on GPU runners as well as CPU.
                    host.scale_can_use_write_back_jit = False
                    host.can_use_scale_jit = False
                    ptrs_map = {
                        tuple(
                            host.k_scale_device_ptrs.tolist()
                        ): host.k_scale_device_rows,
                        tuple(
                            host.v_scale_device_ptrs.tolist()
                        ): host.v_scale_device_rows,
                        tuple(
                            host.k_scale_host_ptrs.tolist()
                        ): host.k_scale_host_layers,
                        tuple(
                            host.v_scale_host_ptrs.tolist()
                        ): host.v_scale_host_layers,
                    }

                    def _resolve_lf_pf(
                        *, src_layers, dst, src_indices, dst_indices, **_
                    ):
                        copy_lf_pf(
                            src_layers=ptrs_map[tuple(src_layers.tolist())],
                            dst=dst,
                            src_indices=src_indices,
                            dst_indices=dst_indices,
                        )

                    def _resolve_all_lf(
                        *, src_layers, dst_layers, src_indices, dst_indices, **_
                    ):
                        copy_all_lf(
                            src_layers=ptrs_map[tuple(src_layers.tolist())],
                            dst_layers=ptrs_map[tuple(dst_layers.tolist())],
                            src_indices=src_indices,
                            dst_indices=dst_indices,
                        )

                    with (
                        mock.patch.object(
                            MHATokenToKVPoolHost, "backup_from_device_all_layer"
                        ),
                        mock.patch.object(
                            MHATokenToKVPoolHost, "load_to_device_per_layer"
                        ),
                        mock.patch(
                            "sglang.srt.mem_cache.pool_host.mha_fp4.transfer_kv_all_layer_mla_lf_pf",
                            side_effect=_resolve_lf_pf,
                            create=True,
                        ),
                        mock.patch(
                            "sglang.srt.mem_cache.pool_host.mha_fp4.transfer_kv_per_layer_mla_pf_lf",
                            side_effect=copy_pf_lf,
                            create=True,
                        ),
                        mock.patch(
                            "sglang.srt.mem_cache.pool_host.mha_fp4.transfer_kv_all_layer_mla",
                            side_effect=_resolve_all_lf,
                            create=True,
                        ),
                        mock.patch(
                            "sglang.srt.mem_cache.pool_host.mha_fp4.transfer_kv_per_layer_mla",
                            side_effect=copy_one_lf,
                            create=True,
                        ),
                        mock.patch(
                            "sglang.srt.mem_cache.pool_host.mha_fp4.transfer_kv_direct",
                            side_effect=copy_direct,
                            create=True,
                        ),
                        mock.patch(
                            "sglang.srt.mem_cache.pool_host.mha_fp4.transfer_kv_all_layer_direct_lf_pf",
                            side_effect=copy_direct_all_pf,
                            create=True,
                        ),
                        mock.patch(
                            "sglang.srt.mem_cache.pool_host.mha_fp4.transfer_kv_per_layer_direct_pf_lf",
                            side_effect=copy_direct_one_pf,
                            create=True,
                        ),
                    ):
                        host.backup_from_device_all_layer(
                            None, host_indices, device_indices, io_backend
                        )
                        for buf in (*info.scales.k, *info.scales.v):
                            buf.zero_()
                        for layer_id in range(LAYER_NUM):
                            host.load_to_device_per_layer(
                                None,
                                host_indices,
                                device_indices,
                                layer_id,
                                io_backend,
                            )
                    for layer_id in range(LAYER_NUM):
                        self.assertTrue(
                            torch.equal(
                                info.scales.k[layer_id][device_indices],
                                expected_k[layer_id],
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                info.scales.v[layer_id][device_indices],
                                expected_v[layer_id],
                            )
                        )
                finally:
                    host.destroy()

    def test_get_raw_kv_buffer_waits_for_layer_transfer(self):
        from types import SimpleNamespace

        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        waited = []
        pool = MHATokenToKVPool.__new__(MHATokenToKVPool)
        pool.start_layer = 2
        pool.layer_transfer_counter = SimpleNamespace(
            wait_until=lambda lid: waited.append(lid)
        )
        pool.k_buffer = [torch.zeros(4, 2, 4, dtype=torch.uint8)]
        pool.v_buffer = [torch.zeros(4, 2, 4, dtype=torch.uint8)]
        pool.k_scale_buffer = [torch.zeros(4, 2, 1, dtype=torch.uint8)]
        pool.v_scale_buffer = [torch.zeros(4, 2, 1, dtype=torch.uint8)]
        pool.quant_method = SimpleNamespace(scale_buffer_view_dtype=lambda: None)

        pool.get_raw_kv_buffer(2)
        self.assertEqual(waited, [0])

    def test_storage_format_tag_includes_fp4_recipe(self):
        import msgspec

        from sglang.srt.mem_cache.device_pool_info import KVScaleBuffers

        info_nv = _make_fp4_buffer_info()
        info_nv = msgspec.structs.replace(
            info_nv,
            scales=KVScaleBuffers(
                k=info_nv.scales.k,
                v=info_nv.scales.v,
                layout=info_nv.scales.layout,
                recipe="nvfp4",
            ),
        )
        info_mx = msgspec.structs.replace(
            info_nv,
            scales=KVScaleBuffers(
                k=info_nv.scales.k,
                v=info_nv.scales.v,
                layout=info_nv.scales.layout,
                recipe="fp4_mx_block16",
            ),
        )
        host_nv = MHATokenToKVPoolFP4Host(
            info_nv,
            1.0,
            0,
            PAGE_SIZE,
            "page_first",
            pin_memory=False,
            device_capacity_tokens=16,
            start_layer=0,
            end_layer=LAYER_NUM,
        )
        host_mx = MHATokenToKVPoolFP4Host(
            info_mx,
            1.0,
            0,
            PAGE_SIZE,
            "page_first",
            pin_memory=False,
            device_capacity_tokens=16,
            start_layer=0,
            end_layer=LAYER_NUM,
        )
        try:
            self.assertEqual(host_nv.storage_format_tag, "nvfp4")
            self.assertEqual(host_mx.storage_format_tag, "fp4_mx_block16")
            self.assertNotEqual(host_nv.storage_format_tag, host_mx.storage_format_tag)
        finally:
            host_nv.destroy()
            host_mx.destroy()

    def test_tma_stage_limit_disables_scale_jit(self):
        from sglang.srt.mem_cache.pool_host import mha_fp4

        info = _make_fp4_buffer_info()
        with (
            mock.patch.object(mha_fp4, "_is_cuda", True),
            mock.patch.object(mha_fp4, "can_use_hicache_jit_kernel", return_value=True),
        ):
            host = MHATokenToKVPoolFP4Host(
                info,
                1.0,
                0,
                PAGE_SIZE,
                "page_first",
                pin_memory=False,
                device_capacity_tokens=16,
                start_layer=0,
                end_layer=LAYER_NUM,
            )
            try:
                self.assertTrue(host.can_use_scale_jit)
            finally:
                host.destroy()

            with mock.patch.object(mha_fp4, "TMA_STAGE_BYTES", 1):
                host_big = MHATokenToKVPoolFP4Host(
                    info,
                    1.0,
                    0,
                    PAGE_SIZE,
                    "page_first",
                    pin_memory=False,
                    device_capacity_tokens=16,
                    start_layer=0,
                    end_layer=LAYER_NUM,
                )
                try:
                    self.assertFalse(host_big.can_use_scale_jit)
                finally:
                    host_big.destroy()

    def test_fast_file_flattens_segments_and_file_rejects_fp4_host(self):
        from types import SimpleNamespace

        from sglang.srt.mem_cache.hicache_storage import HiCacheFile, PoolName
        from sglang.srt.mem_cache.storage.fast_file.fast_file_store import (
            HiCacheFastFile,
        )

        info = _make_fp4_buffer_info()
        host = MHATokenToKVPoolFP4Host(
            info,
            1.0,
            0,
            PAGE_SIZE,
            "page_first",
            pin_memory=False,
            device_capacity_tokens=16,
            start_layer=0,
            end_layer=LAYER_NUM,
        )
        try:
            fast = HiCacheFastFile.__new__(HiCacheFastFile)
            fast._unified_chunk_spans = None
            fast._unified_pool_plans = None
            fast._unified_suffixes = None
            fast._vector_io_supported = True
            fast._pool_direct_io = {}
            fast._sidecar_key_tags = {}
            fast._evictor = SimpleNamespace(configured=False)
            fast._is_rank_replicated = False
            fast._tp_size = 1
            fast.register_mem_pool_host(host)
            self.assertTrue(fast._pool_direct_io["kv"])
            host.storage_format_tag = "nvfp4"
            fast.register_mem_host_pool_v2(host, "draft")
            self.assertEqual(fast._log_key("draft", "k1"), "k1.draft.nvfp4")
            self.assertEqual(fast._log_key("kv", "k1"), "k1")
            # An untagged sidecar keeps the key HiCacheFile writes.
            self.assertEqual(
                fast._log_key(PoolName.MAMBA, "k1"),
                HiCacheFile._log_key(fast, PoolName.MAMBA, "k1"),
            )
            # KV keys never take a sidecar tag; the namespace carries the KV format.
            fast.register_mem_host_pool_v2(host, PoolName.KV)
            self.assertNotIn(PoolName.KV, fast._sidecar_key_tags)
            self.assertEqual(fast._log_key(PoolName.KV, "k1"), "k1")
            pages = fast._pool_page_buffers(
                host, torch.arange(PAGE_SIZE, dtype=torch.int64), page_count=1
            )
            self.assertEqual(len(pages), 1)
            self.assertEqual(len(pages[0]), 4)

            host_lf = MHATokenToKVPoolFP4Host(
                info,
                1.0,
                0,
                PAGE_SIZE,
                "layer_first",
                pin_memory=False,
                device_capacity_tokens=16,
                start_layer=0,
                end_layer=LAYER_NUM,
            )
            try:
                with self.assertRaises(NotImplementedError):
                    fast.register_mem_pool_host(host_lf)
            finally:
                host_lf.destroy()

            file_backend = HiCacheFile.__new__(HiCacheFile)
            file_backend._unified_chunk_spans = None
            file_backend._unified_pool_plans = None
            file_backend._unified_suffixes = None
            with self.assertRaises(NotImplementedError):
                file_backend.register_mem_pool_host(host)
            with self.assertRaises(NotImplementedError):
                file_backend.register_mem_host_pool_v2(host, "kv")
        finally:
            host.destroy()

    def test_hashed_draft_tag_mooncake_draft_keys_and_attach_precheck(self):
        from types import SimpleNamespace

        from sglang.srt.mem_cache.hicache_storage import PoolName
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )

        target_info = _make_fp4_buffer_info(recipe="fp4_e4m3_block16")
        d1 = _make_fp4_buffer_info(layer_num=1, recipe="fp4_e4m3_block16")
        d2 = _make_fp4_buffer_info(layer_num=1, recipe="fp4_mx_block16")
        host_a = MHATokenToKVPoolFP4Host(
            target_info,
            1.0,
            0,
            PAGE_SIZE,
            "page_first",
            pin_memory=False,
            device_capacity_tokens=16,
            start_layer=0,
            end_layer=LAYER_NUM,
            draft_buffer_infos=[d1, d1, d1],
        )
        host_b = MHATokenToKVPoolFP4Host(
            target_info,
            1.0,
            0,
            PAGE_SIZE,
            "page_first",
            pin_memory=False,
            device_capacity_tokens=16,
            start_layer=0,
            end_layer=LAYER_NUM,
            draft_buffer_infos=[d1, d2, d1],
        )
        try:
            self.assertLess(len(host_a.storage_format_tag), 40)
            self.assertNotEqual(host_a.storage_format_tag, host_b.storage_format_tag)

            store = MooncakeStore.__new__(MooncakeStore)
            store.unified_suffixes = None
            store.mha_suffix = "r0"
            store.mla_suffix = "mla"
            store.is_mla_backend = False
            store.registered_pools = {
                PoolName.DRAFT: SimpleNamespace(storage_format_tag=None)
            }
            draft_transfer = SimpleNamespace(name=PoolName.DRAFT)
            bf16_keys, _ = store._get_hybrid_page_component_keys(["k1"], draft_transfer)
            store.registered_pools[PoolName.DRAFT] = host_a
            fp4_keys, _ = store._get_hybrid_page_component_keys(["k1"], draft_transfer)
            self.assertEqual(bf16_keys, ["k1_r0_draft_k", "k1_r0_draft_v"])
            self.assertNotEqual(fp4_keys, bf16_keys)
            self.assertIn(host_a.storage_format_tag, fp4_keys[0])

            ctrl = HybridCacheController.__new__(HybridCacheController)
            ctrl.mem_pool_host = SimpleNamespace(entry_map={})
            with mock.patch.object(
                HybridCacheController.__mro__[1], "attach_storage_backend"
            ) as base_attach:
                with self.assertRaises(NotImplementedError):
                    ctrl.attach_storage_backend(
                        "file",
                        None,
                        host_pools=[SimpleNamespace(host_pool=host_a, name="draft")],
                    )
                base_attach.assert_not_called()
        finally:
            host_a.destroy()
            host_b.destroy()

    def test_direct_io_backend_forwarded_and_skips_scale_jit_probes(self):
        from sglang.srt.mem_cache.pool_host import mha_fp4

        info = _make_fp4_buffer_info()
        with (
            mock.patch.object(mha_fp4, "_is_cuda", True),
            mock.patch.object(
                mha_fp4, "can_use_hicache_jit_kernel", return_value=True
            ) as jit_probe,
            mock.patch.object(
                mha_fp4, "can_use_write_back_jit_kernel", return_value=True
            ) as wb_probe,
        ):
            direct_host = MHATokenToKVPoolFP4Host(
                info,
                1.0,
                0,
                PAGE_SIZE,
                "page_first",
                pin_memory=False,
                device_capacity_tokens=16,
                start_layer=0,
                end_layer=LAYER_NUM,
                io_backend="direct",
            )
            try:
                self.assertEqual(direct_host.io_backend, "direct")
                self.assertFalse(direct_host.can_use_scale_jit)
                self.assertFalse(direct_host.scale_can_use_write_back_jit)
                self.assertIsNone(direct_host.k_scale_staging)
                jit_probe.assert_not_called()
                wb_probe.assert_not_called()
            finally:
                direct_host.destroy()

            kernel_host = MHATokenToKVPoolFP4Host(
                info,
                1.0,
                0,
                PAGE_SIZE,
                "page_first",
                pin_memory=False,
                device_capacity_tokens=16,
                start_layer=0,
                end_layer=LAYER_NUM,
                io_backend="kernel",
            )
            try:
                self.assertEqual(kernel_host.io_backend, "kernel")
                self.assertTrue(kernel_host.can_use_scale_jit)
                self.assertEqual(jit_probe.call_count, 2)
            finally:
                kernel_host.destroy()


if __name__ == "__main__":
    unittest.main()
