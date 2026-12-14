"""Unit tests for the FP4 token-scaled MHA host pool (fp4_e4m3_block16)."""

import ctypes
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    FP4MXBlock16KVCacheMethod,
    NVFP4KVCacheMethod,
)
from sglang.srt.managers.cache_controller import HiCacheController, storage_model_name
from sglang.srt.mem_cache.device_pool_info import (
    KVBufferLayout,
    KVBuffers,
    KVScaleBuffers,
    KVScaleLayout,
    MHABufferInfo,
)
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host import mha_fp4
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKVPoolHost,
    get_mha_host_pool_cls,
)
from sglang.srt.mem_cache.pool_host.mha_fp4 import MHATokenToKVPoolFP4Host
from sglang.srt.mem_cache.storage.fast_file.fast_file_store import (
    HiCacheFastFile,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeStore,
)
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


def _read_segments(ptrs, sizes):
    return b"".join(ctypes.string_at(p, s) for p, s in zip(ptrs, sizes))


def _page_indices(pages):
    return torch.cat([torch.arange(p * PAGE_SIZE, (p + 1) * PAGE_SIZE) for p in pages])


def _random_host(layout, seed):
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
            torch.randint(0, 256, scales.shape, dtype=torch.uint8, generator=gen)
        )
    return host


def _payload_pages(host):
    if host.layout == "layer_first":
        return host.kv_buffer.view(2, LAYER_NUM, host.page_num, -1).movedim(2, 0)
    return host.kv_buffer.view(2, host.page_num, -1).movedim(1, 0)


class _ScaleTransfers:
    def __init__(self, host):
        self.layers = {
            tuple(ptrs.tolist()): layers
            for ptrs, layers in (
                (host.k_scale_device_ptrs, host.k_scale_device_rows),
                (host.v_scale_device_ptrs, host.v_scale_device_rows),
                (host.k_scale_host_ptrs, host.k_scale_host_layers),
                (host.v_scale_host_ptrs, host.v_scale_host_layers),
            )
        }

    def copy_lf_pf(self, *, src_layers, dst, src_indices, dst_indices, **_):
        for layer_id, src in enumerate(self.layers[tuple(src_layers.tolist())]):
            dst[dst_indices, layer_id] = src[src_indices]

    def copy_all_lf(self, *, src_layers, dst_layers, src_indices, dst_indices, **_):
        self.copy_direct(
            src_layers=self.layers[tuple(src_layers.tolist())],
            dst_layers=self.layers[tuple(dst_layers.tolist())],
            src_indices=src_indices,
            dst_indices=dst_indices,
        )

    @staticmethod
    def copy_pf_lf(*, src, dst, src_indices, dst_indices, layer_id, **_):
        dst[dst_indices] = src[src_indices, layer_id]

    @staticmethod
    def copy_one_lf(*, src, dst, src_indices, dst_indices, **_):
        dst[dst_indices] = src[src_indices]

    @staticmethod
    def copy_direct(*, src_layers, dst_layers, src_indices, dst_indices, **_):
        for src, dst in zip(src_layers, dst_layers):
            dst[dst_indices] = src[src_indices]

    @staticmethod
    def copy_direct_all_pf(*, src_ptrs, dst_ptrs, src_indices, dst_indices, **_):
        dst = dst_ptrs[0]
        assert dst.ndim == 4
        assert dst.shape[2] == 1
        for layer_id, src in enumerate(src_ptrs):
            dst[dst_indices, layer_id, 0] = src[src_indices]

    @staticmethod
    def copy_direct_one_pf(
        *, src_ptrs, dst_ptrs, src_indices, dst_indices, layer_id, **_
    ):
        src = src_ptrs[0]
        assert src.ndim == 4
        assert src.shape[2] == 1
        dst_ptrs[0][dst_indices] = src[src_indices, layer_id, 0]

    def patch(self):
        return mock.patch.multiple(
            mha_fp4,
            create=True,
            transfer_kv_all_layer_mla_lf_pf=self.copy_lf_pf,
            transfer_kv_per_layer_mla_pf_lf=self.copy_pf_lf,
            transfer_kv_all_layer_mla=self.copy_all_lf,
            transfer_kv_per_layer_mla=self.copy_one_lf,
            transfer_kv_direct=self.copy_direct,
            transfer_kv_all_layer_direct_lf_pf=self.copy_direct_all_pf,
            transfer_kv_per_layer_direct_pf_lf=self.copy_direct_one_pf,
        )


class TestFP4MHATokenToKVPoolHost(CustomTestCase):
    def _create_host(self, info, layout="page_first", **kwargs):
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
            **kwargs,
        )
        self.addCleanup(host.destroy)
        return host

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
        host = self._create_host(target_info, draft_buffer_infos=(draft_info,))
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

    def test_storage_objects_round_trip_payload_and_scales(self):
        for layout in ("page_first", "page_first_direct", "layer_first"):
            with self.subTest(layout=layout):
                src = _random_host(layout, seed=0)
                dst = _random_host(layout, seed=1)
                src_pages, dst_pages = [2, 0], [1, 3]
                src_ptrs, src_sizes = src.get_page_buffer_meta(_page_indices(src_pages))
                objects = [_read_segments(p, s) for p, s in zip(src_ptrs, src_sizes)]
                dst_ptrs, dst_sizes = dst.get_page_buffer_meta(_page_indices(dst_pages))
                for obj, ptrs, sizes in zip(objects, dst_ptrs, dst_sizes):
                    offset = 0
                    for ptr, size in zip(ptrs, sizes):
                        ctypes.memmove(ptr, obj[offset : offset + size], size)
                        offset += size

                self.assertTrue(
                    torch.equal(
                        _payload_pages(dst)[dst_pages], _payload_pages(src)[src_pages]
                    )
                )
                for src_layers, dst_layers in (
                    (src.k_scale_host_layers, dst.k_scale_host_layers),
                    (src.v_scale_host_layers, dst.v_scale_host_layers),
                ):
                    for src_layer, dst_layer in zip(src_layers, dst_layers):
                        self.assertTrue(
                            torch.equal(dst_layer[dst_pages], src_layer[src_pages])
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

    def test_native_nvfp4_scales_require_a_native_host_transfer(self):
        method = NVFP4KVCacheMethod(
            LAYER_NUM, "cpu", PAGE_SIZE, native_scale_layout=True
        )
        for linear in (False, True):
            with (
                self.subTest(linear=linear),
                mock.patch.object(method, "has_native_fp4_access", return_value=True),
                mock.patch.object(
                    method, "needs_linear_scale_buffer", return_value=linear
                ),
            ):
                pool = MHATokenToKVPool(
                    size=12,
                    page_size=PAGE_SIZE,
                    dtype=torch.uint8,
                    head_num=HEAD_NUM,
                    head_dim=64,
                    layer_num=LAYER_NUM,
                    device="cpu",
                    enable_memory_saver=False,
                    quant_method=method,
                )
                info = pool._mha_buffer_info()
                self.assertEqual(info.scales is not None, linear)
                with self.assertRaisesRegex(NotImplementedError, "native NVFP4"):
                    get_mha_host_pool_cls(info)

    def test_packed_draft_rejects_native_nvfp4_scales(self):
        draft = msgspec.structs.replace(
            _make_fp4_buffer_info(layer_num=1, recipe="nvfp4"),
            has_native_fp4_scales=True,
        )
        with self.assertRaisesRegex(NotImplementedError, "native NVFP4"):
            self._create_host(_make_fp4_buffer_info(), draft_buffer_infos=[draft])

    def test_validation_rejects_asymmetric_strided_and_unaligned_inputs(self):
        base = _make_fp4_buffer_info()
        asym = msgspec.structs.replace(base, v_head_dim=PHYS_HEAD_DIM + 2)
        with self.assertRaises(NotImplementedError):
            get_mha_host_pool_cls(asym)

        strided_k = torch.zeros((16, HEAD_NUM, SF_DIM * 2), dtype=torch.uint8)[
            :, :, :SF_DIM
        ]
        scales = msgspec.structs.replace(base.scales, k=(strided_k, strided_k))
        strided_info = msgspec.structs.replace(base, scales=scales)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self._create_host(strided_info)

        host = _make_host("page_first")
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            host._scale_page_ids(
                torch.tensor([0, 1, 2], dtype=torch.int64),
                torch.tensor([0, 1, 2], dtype=torch.int64),
            )

    def test_scale_transfer_dispatch_preserves_scales_across_layouts(self):
        host_indices = torch.tensor([8, 9, 10, 11, 0, 1, 2, 3], dtype=torch.int64)
        device_indices = torch.tensor([4, 5, 6, 7, 12, 13, 14, 15], dtype=torch.int64)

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
                host = self._create_host(info, layout)
                host.scale_can_use_write_back_jit = False
                host.can_use_scale_jit = False
                with (
                    mock.patch.object(
                        MHATokenToKVPoolHost, "backup_from_device_all_layer"
                    ),
                    mock.patch.object(MHATokenToKVPoolHost, "load_to_device_per_layer"),
                    _ScaleTransfers(host).patch(),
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

    def test_get_raw_kv_buffer_waits_for_layer_transfer(self):
        waited = []
        pool = MHATokenToKVPool.__new__(MHATokenToKVPool)
        pool.start_layer = 2
        pool.layer_transfer_counter = SimpleNamespace(wait_until=waited.append)
        pool.k_buffer = [torch.zeros(4, 2, 4, dtype=torch.uint8)]
        pool.v_buffer = [torch.zeros(4, 2, 4, dtype=torch.uint8)]
        pool.k_scale_buffer = [torch.zeros(4, 2, 1, dtype=torch.uint8)]
        pool.v_scale_buffer = [torch.zeros(4, 2, 1, dtype=torch.uint8)]
        pool.quant_method = SimpleNamespace(scale_buffer_view_dtype=lambda: None)

        pool.get_raw_kv_buffer(2)
        self.assertEqual(waited, [0])

    @mock.patch("os.getpid", new=lambda: 1234567)
    def test_fast_file_direct_write_with_long_model_name(self):
        """Temporary and final page names must fit a 255-byte filename limit."""
        host = self._create_host(
            _make_fp4_buffer_info(recipe="fp4_mx_block16"),
            "page_first_direct",
            io_backend="direct",
        )
        config = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name=storage_model_name("m" * 81, host, torch.float4_e2m1fn_x2),
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(None),
            envs.SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE.override("0"),
            envs.SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE.override("0"),
        ):
            backend = HiCacheFastFile(config, file_path=directory)
            try:
                backend.register_mem_pool_host(host)
                self.assertEqual(
                    backend.batch_set_v1(["a" * 64], torch.arange(PAGE_SIZE)),
                    [True],
                )
            finally:
                backend.close()

    def test_storage_format_tag_includes_fp4_recipe(self):
        host_nv = self._create_host(_make_fp4_buffer_info(recipe="nvfp4"))
        host_mx = self._create_host(_make_fp4_buffer_info(recipe="fp4_mx_block16"))
        self.assertEqual(host_nv.storage_format_tag, "nvfp4")
        self.assertEqual(host_mx.storage_format_tag, "fp4_mx_block16")

    def test_tma_stage_limit_disables_scale_jit(self):
        info = _make_fp4_buffer_info()
        with (
            mock.patch.object(mha_fp4, "_is_cuda", True),
            mock.patch.object(mha_fp4, "can_use_hicache_jit_kernel", return_value=True),
        ):
            host = self._create_host(info)
            self.assertTrue(host.can_use_scale_jit)
            with mock.patch.object(mha_fp4, "TMA_STAGE_BYTES", 1):
                host_big = self._create_host(info)
                self.assertFalse(host_big.can_use_scale_jit)

    def test_fast_file_flattens_segments(self):
        info = _make_fp4_buffer_info()
        host = self._create_host(info)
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

        host_lf = self._create_host(info, "layer_first")
        with self.assertRaises(NotImplementedError):
            fast.register_mem_pool_host(host_lf)

    def test_file_rejects_fp4_host(self):
        host = self._create_host(_make_fp4_buffer_info())
        file_backend = HiCacheFile.__new__(HiCacheFile)
        file_backend._unified_chunk_spans = None
        file_backend._unified_pool_plans = None
        file_backend._unified_suffixes = None
        with self.assertRaises(NotImplementedError):
            file_backend.register_mem_pool_host(host)
        with self.assertRaises(NotImplementedError):
            file_backend.register_mem_host_pool_v2(host, "kv")

    def test_draft_tag_distinguishes_packed_recipes(self):
        target_info = _make_fp4_buffer_info(recipe="fp4_e4m3_block16")
        d1 = _make_fp4_buffer_info(layer_num=1, recipe="fp4_e4m3_block16")
        d2 = _make_fp4_buffer_info(layer_num=1, recipe="fp4_mx_block16")
        host_a = self._create_host(target_info, draft_buffer_infos=[d1, d1, d1])
        host_b = self._create_host(target_info, draft_buffer_infos=[d1, d2, d1])
        self.assertLess(len(host_a.storage_format_tag), 40)
        self.assertNotEqual(host_a.storage_format_tag, host_b.storage_format_tag)

    def test_mooncake_draft_keys_include_format_tag(self):
        host = self._create_host(_make_fp4_buffer_info(recipe="nvfp4"))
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
        store.store = mock.Mock()
        store.store.register_buffer.return_value = 0
        store.register_mem_host_pool_v2(host, PoolName.DRAFT)
        self.assertCountEqual(
            store.store.register_buffer.call_args_list,
            [
                mock.call(buf.data_ptr(), buf.nbytes)
                for buf in (host.kv_buffer, host.k_scale_host, host.v_scale_host)
            ],
        )
        fp4_keys, _ = store._get_hybrid_page_component_keys(["k1"], draft_transfer)
        self.assertEqual(bf16_keys, ["k1_r0_draft_k", "k1_r0_draft_v"])
        self.assertNotEqual(fp4_keys, bf16_keys)
        self.assertIn(host.storage_format_tag, fp4_keys[0])

        store.registered_pools[PoolName.DRAFT] = self._create_host(
            _make_fp4_buffer_info(recipe="nvfp4"),
            "page_first_direct",
            io_backend="direct",
        )
        direct_keys, _ = store._get_hybrid_page_component_keys(["k1"], draft_transfer)
        self.assertTrue(set(fp4_keys).isdisjoint(direct_keys))

    def test_file_attach_rejects_fp4_draft_before_base_attach(self):
        host = self._create_host(_make_fp4_buffer_info())
        ctrl = HybridCacheController.__new__(HybridCacheController)
        ctrl.mem_pool_host = SimpleNamespace(entry_map={})
        with (
            mock.patch.object(
                HiCacheController, "attach_storage_backend"
            ) as base_attach,
            mock.patch.object(
                HiCacheFastFile, "supports_vector_io", return_value=False
            ),
        ):
            for backend in ("file", "fast_file"):
                with (
                    self.subTest(backend=backend),
                    self.assertRaises(NotImplementedError),
                ):
                    ctrl.attach_storage_backend(
                        backend,
                        host_pools=[SimpleNamespace(host_pool=host, name="draft")],
                    )
            base_attach.assert_not_called()

    def test_direct_io_backend_forwarded_and_skips_scale_jit_probes(self):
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
            direct_host = self._create_host(info, io_backend="direct")
            self.assertEqual(direct_host.io_backend, "direct")
            self.assertFalse(direct_host.can_use_scale_jit)
            self.assertFalse(direct_host.scale_can_use_write_back_jit)
            self.assertIsNone(direct_host.k_scale_staging)
            jit_probe.assert_not_called()
            wb_probe.assert_not_called()

            kernel_host = self._create_host(info, io_backend="kernel")
            self.assertEqual(kernel_host.io_backend, "kernel")
            self.assertTrue(kernel_host.can_use_scale_jit)
            self.assertEqual(jit_probe.call_count, 2)


if __name__ == "__main__":
    unittest.main()
