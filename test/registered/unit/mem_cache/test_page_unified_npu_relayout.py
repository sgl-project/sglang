"""NPU (torch) page_unified relayout, staging and argument resolution."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.arg_groups.hicache_hook import (
    handle_hicache,
    handle_hicache_ratio_default,
)
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache import kv_cache_builder
from sglang.srt.mem_cache.device_pool_info import MLABufferInfo, MLASplitBuffers
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host import mla as mla_pool_host
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout
from sglang.srt.mem_cache.pool_host.page_unified_relayout import (
    mha_load_layer,
    mha_write_back_chunk,
    mla_load_layer,
    mla_write_back_chunk,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE_SIZE = 4


def _mha_layout(layer_num=2):
    # fp32 keeps byte comparisons exact; 2*2*4 = 16-byte head-group rows.
    return PageUnifiedLayout(
        page_size=PAGE_SIZE,
        layer_num=layer_num,
        head_num=4,
        head_group_num=2,
        head_dim=2,
        itemsize=4,
    )


def _mla_layout(layer_num=2, head_dim=12):
    return PageUnifiedLayout(
        page_size=PAGE_SIZE,
        layer_num=layer_num,
        head_num=1,
        head_group_num=1,
        head_dim=head_dim,
        itemsize=4,
        is_mla=True,
    )


class TestMhaTorchRelayout(CustomTestCase):
    def test_round_trip(self):
        layout = _mha_layout()
        device_pages = [5, 1, 6]
        host_pages = [2, 7, 4]
        head_num, head_dim = layout.head_num, layout.head_dim
        page_total = 8

        # Device buffers are page-major, like the pool's contiguous exchange
        # tensors: (pages, page_size, head_num, head_dim) per layer.
        device_k = [
            torch.arange(
                page_total * PAGE_SIZE * head_num * head_dim, dtype=torch.float32
            ).reshape(page_total, PAGE_SIZE, head_num, head_dim)
            + layer * 1000
            for layer in range(layout.layer_num)
        ]
        device_v = [tensor + 500_000 for tensor in device_k]
        staging = torch.zeros(layout.page_dims(len(device_pages)), dtype=torch.float32)
        host_buffer = torch.zeros(layout.page_dims(page_total), dtype=torch.float32)

        mha_write_back_chunk(
            layout=layout,
            device_k_layers=device_k,
            device_v_layers=device_v,
            device_page_ids=torch.tensor(device_pages),
            host_page_ids=torch.tensor(host_pages),
            staging=staging,
            host_buffer=host_buffer,
        )

        # Byte order: (page, head_group, layer, 2, page_size, head_in_group, dim).
        for page_index, host_page in enumerate(host_pages):
            device_page = device_pages[page_index]
            for layer in range(layout.layer_num):
                for component, source in ((0, device_k), (1, device_v)):
                    expected = (
                        source[layer][device_page]
                        .reshape(
                            PAGE_SIZE,
                            layout.head_group_num,
                            layout.heads_per_group,
                            head_dim,
                        )
                        .permute(1, 0, 2, 3)
                    )
                    self.assertTrue(
                        torch.equal(
                            host_buffer[host_page][:, layer, component], expected
                        )
                    )

        # Load back into freshly zeroed device buffers; only the transferred
        # pages are written, so compare just those.
        restored_k = [torch.zeros_like(tensor) for tensor in device_k]
        restored_v = [torch.zeros_like(tensor) for tensor in device_v]
        for layer in range(layout.layer_num):
            mha_load_layer(
                layout=layout,
                device_k_layer=restored_k[layer],
                device_v_layer=restored_v[layer],
                device_page_ids=torch.tensor(device_pages),
                host_page_ids=torch.tensor(host_pages),
                host_buffer=host_buffer,
                host_layer_id=layer,
            )
        pages = torch.tensor(device_pages)
        for layer in range(layout.layer_num):
            self.assertTrue(
                torch.equal(
                    restored_k[layer].index_select(0, pages),
                    device_k[layer].index_select(0, pages),
                )
            )
            self.assertTrue(
                torch.equal(
                    restored_v[layer].index_select(0, pages),
                    device_v[layer].index_select(0, pages),
                )
            )

    def test_chunked_write_back(self):
        # More pages than one staging chunk, so the caller's chunk loop runs.
        layout = _mha_layout()
        device_pages = list(range(7))
        host_pages = [6, 0, 5, 1, 4, 2, 3]
        head_num, head_dim = layout.head_num, layout.head_dim
        page_total = 8

        device_k = [
            torch.arange(
                page_total * PAGE_SIZE * head_num * head_dim, dtype=torch.float32
            ).reshape(page_total, PAGE_SIZE, head_num, head_dim)
            for _ in range(layout.layer_num)
        ]
        device_v = [tensor + 500_000 for tensor in device_k]
        host_buffer = torch.zeros(layout.page_dims(page_total), dtype=torch.float32)
        chunk = 3
        staging = torch.zeros(layout.page_dims(chunk), dtype=torch.float32)

        for begin in range(0, len(host_pages), chunk):
            end = min(begin + chunk, len(host_pages))
            mha_write_back_chunk(
                layout=layout,
                device_k_layers=device_k,
                device_v_layers=device_v,
                device_page_ids=torch.tensor(device_pages[begin:end]),
                host_page_ids=torch.tensor(host_pages[begin:end]),
                staging=staging[: end - begin],
                host_buffer=host_buffer,
            )

        for page_index, host_page in enumerate(host_pages):
            device_page = device_pages[page_index]
            for layer in range(layout.layer_num):
                for component, source in ((0, device_k), (1, device_v)):
                    expected = (
                        source[layer][device_page]
                        .reshape(
                            PAGE_SIZE,
                            layout.head_group_num,
                            layout.heads_per_group,
                            head_dim,
                        )
                        .permute(1, 0, 2, 3)
                    )
                    self.assertTrue(
                        torch.equal(
                            host_buffer[host_page][:, layer, component], expected
                        )
                    )


class TestMlaTorchRelayout(CustomTestCase):
    def _run_round_trip(self, v_width):
        k_width = 8
        layout = _mla_layout(head_dim=k_width + v_width)
        device_pages = [3, 0, 7]
        host_pages = [1, 6, 2]
        page_total = 8

        # Native NPU shape: (layer, pages, page_size, 1, width).
        native_k = torch.arange(
            layout.layer_num * page_total * PAGE_SIZE * k_width, dtype=torch.float32
        ).reshape(layout.layer_num, page_total, PAGE_SIZE, 1, k_width)
        native_v = torch.arange(
            layout.layer_num * page_total * PAGE_SIZE * max(v_width, 1),
            dtype=torch.float32,
        ).reshape(layout.layer_num, page_total, PAGE_SIZE, 1, max(v_width, 1))
        if v_width == 0:
            native_v = native_v[..., :0]
        staging = torch.zeros(layout.page_dims(len(device_pages)), dtype=torch.float32)
        host_buffer = torch.zeros(layout.page_dims(page_total), dtype=torch.float32)

        mla_write_back_chunk(
            layout=layout,
            native_k_layers=[native_k[layer] for layer in range(layout.layer_num)],
            native_v_layers=[native_v[layer] for layer in range(layout.layer_num)],
            k_width=k_width,
            v_width=v_width,
            device_page_ids=torch.tensor(device_pages),
            host_page_ids=torch.tensor(host_pages),
            staging=staging,
            host_buffer=host_buffer,
        )

        for page_index, host_page in enumerate(host_pages):
            device_page = device_pages[page_index]
            for layer in range(layout.layer_num):
                self.assertTrue(
                    torch.equal(
                        host_buffer[host_page][layer, :, :k_width],
                        native_k[layer, device_page, :, 0, :],
                    )
                )
                if v_width > 0:
                    self.assertTrue(
                        torch.equal(
                            host_buffer[host_page][layer, :, k_width:],
                            native_v[layer, device_page, :, 0, :],
                        )
                    )

        restored_k = torch.zeros_like(native_k)
        restored_v = torch.zeros_like(native_v)
        for layer in range(layout.layer_num):
            mla_load_layer(
                layout=layout,
                native_k_layer=restored_k[layer],
                native_v_layer=restored_v[layer] if v_width > 0 else None,
                k_width=k_width,
                v_width=v_width,
                device_page_ids=torch.tensor(device_pages),
                host_page_ids=torch.tensor(host_pages),
                host_buffer=host_buffer,
                host_layer_id=layer,
            )
        for layer in range(layout.layer_num):
            for device_page in device_pages:
                self.assertTrue(
                    torch.equal(
                        restored_k[layer, device_page],
                        native_k[layer, device_page],
                    )
                )
                if v_width > 0:
                    self.assertTrue(
                        torch.equal(
                            restored_v[layer, device_page],
                            native_v[layer, device_page],
                        )
                    )

    def test_round_trip_split_kv(self):
        self._run_round_trip(v_width=4)

    def test_round_trip_packed_v(self):
        self._run_round_trip(v_width=0)

    def test_chunked_write_back(self):
        # More pages than one staging chunk, so the caller's chunk loop runs.
        k_width, v_width = 8, 4
        layer_num = 3
        layout = _mla_layout(layer_num=layer_num, head_dim=k_width + v_width)
        device_pages = list(range(7))
        host_pages = [6, 0, 5, 1, 4, 2, 3]
        page_total = 8

        native_k = torch.arange(
            layer_num * page_total * PAGE_SIZE * k_width, dtype=torch.float32
        ).reshape(layer_num, page_total, PAGE_SIZE, 1, k_width)
        native_v = torch.arange(
            layer_num * page_total * PAGE_SIZE * v_width, dtype=torch.float32
        ).reshape(layer_num, page_total, PAGE_SIZE, 1, v_width)
        host_buffer = torch.zeros(layout.page_dims(page_total), dtype=torch.float32)
        chunk = 3
        staging = torch.zeros(layout.page_dims(chunk), dtype=torch.float32)

        for begin in range(0, len(host_pages), chunk):
            end = min(begin + chunk, len(host_pages))
            mla_write_back_chunk(
                layout=layout,
                native_k_layers=[native_k[layer] for layer in range(layer_num)],
                native_v_layers=[native_v[layer] for layer in range(layer_num)],
                k_width=k_width,
                v_width=v_width,
                device_page_ids=torch.tensor(device_pages[begin:end]),
                host_page_ids=torch.tensor(host_pages[begin:end]),
                staging=staging[: end - begin],
                host_buffer=host_buffer,
            )

        for page_index, host_page in enumerate(host_pages):
            device_page = device_pages[page_index]
            for layer in range(layer_num):
                self.assertTrue(
                    torch.equal(
                        host_buffer[host_page][layer],
                        torch.cat(
                            (
                                native_k[layer, device_page, :, 0],
                                native_v[layer, device_page, :, 0],
                            ),
                            dim=-1,
                        ),
                    )
                )


class TestMlaNativeLayerRows(CustomTestCase):
    """Draft layers must resolve to their own pool's native rows.

    The controller numbers drafts after the full target layer range; resolving
    a draft against the target buffer hits an out-of-range slot, so the
    write-back and load-back both route through this map.
    """

    def test_slot_map_numbers_drafts_after_the_target(self):
        target = SimpleNamespace(layer_indices=(0, 1))
        draft = SimpleNamespace(layer_indices=(0,))
        self.assertEqual(
            mla_pool_host._native_layer_slots((target, draft), 2),
            {0: (0, 0), 1: (0, 1), 2: (1, 0)},
        )

    def test_rows_route_each_pool_to_its_host_rows(self):
        layout = _mla_layout(layer_num=3, head_dim=12)
        target_k = torch.full((2, 1, 1, 1), 1.0)
        draft_k = torch.full((1, 1, 1, 1), 2.0)
        target = SimpleNamespace(k=target_k, v=None, v_width=0)
        draft = SimpleNamespace(k=draft_k, v=None, v_width=0)
        host = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
        host.page_unified_layout = layout
        host._native_buffers_by_info = (target, draft)
        host._native_slot_by_layer = {0: (0, 0), 1: (0, 1), 2: (1, 0)}
        host._host_layer_by_controller = {0: 0, 1: 1, 2: 2}
        k_layers, v_layers = host._page_unified_native_layers()
        self.assertEqual(len(k_layers), layout.layer_num)
        self.assertTrue(torch.equal(k_layers[0], target_k[0]))
        self.assertTrue(torch.equal(k_layers[1], target_k[1]))
        self.assertTrue(torch.equal(k_layers[2], draft_k[0]))
        self.assertEqual(v_layers, [None, None, None])


class TestMlaShardHole(CustomTestCase):
    """A layer shard reserves the largest shard's rows but owns fewer.

    Rows the rank does not own have no device buffer; the write-back must skip
    them instead of dereferencing None.
    """

    def test_unowned_layer_cells_are_skipped(self):
        k_width, v_width = 8, 4
        layout = _mla_layout(layer_num=3, head_dim=k_width + v_width)
        page_total = 4
        native_k = [
            torch.full((page_total, PAGE_SIZE, 1, k_width), float(layer + 1))
            for layer in range(layout.layer_num)
        ]
        native_v = [
            torch.full((page_total, PAGE_SIZE, 1, v_width), float(layer + 1))
            for layer in range(layout.layer_num)
        ]
        native_k[1] = None
        native_v[1] = None
        staging = torch.full(layout.page_dims(2), -1.0)
        host_buffer = torch.full(layout.page_dims(page_total), -1.0)
        device_pages = [2, 0]
        host_pages = [1, 3]

        mla_write_back_chunk(
            layout=layout,
            native_k_layers=native_k,
            native_v_layers=native_v,
            k_width=k_width,
            v_width=v_width,
            device_page_ids=torch.tensor(device_pages),
            host_page_ids=torch.tensor(host_pages),
            staging=staging,
            host_buffer=host_buffer,
        )

        for page_index, host_page in enumerate(host_pages):
            device_page = device_pages[page_index]
            for layer in (0, 2):
                self.assertTrue(
                    torch.equal(
                        host_buffer[host_page][layer],
                        torch.cat(
                            (
                                native_k[layer][device_page, :, 0],
                                native_v[layer][device_page, :, 0],
                            ),
                            dim=-1,
                        ),
                    )
                )
            # The unowned row keeps its untouched staging value.
            self.assertTrue((host_buffer[host_page][1] == -1).all())


class TestMlaLayerShardBackup(CustomTestCase):
    """A layer-sharded page_unified pool backs up through the all-layer relayout.

    The shard loop visits every owned layer, but one relayout writes the whole
    page, so only the first owned layer triggers it.
    """

    def _host(self):
        host = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
        host._is_dummy = False
        host.layout = "page_unified"
        host.can_use_write_back_jit = True
        host._host_layer_by_controller = {0: 0, 1: 1}
        host._page_unified_write_back_torch = mock.Mock()
        return host

    def test_first_owned_layer_writes_the_whole_page(self):
        host = self._host()
        host_indices = torch.arange(0, 16, PAGE_SIZE)
        device_indices = torch.arange(64, 80, PAGE_SIZE)
        platform = SimpleNamespace(
            capabilities=SimpleNamespace(
                hicache_device_kernels=False,
                hicache_page_unified_torch=True,
            )
        )
        with mock.patch.object(base, "current_platform", platform):
            for layer_id in (0, 1):
                host._backup_from_device_per_layer(
                    host_indices, device_indices, layer_id, "kernel_ascend"
                )
            host._backup_from_device_per_layer(
                host_indices, device_indices, 0, "kernel_ascend", is_draft=True
            )
        host._page_unified_write_back_torch.assert_called_once_with(
            host_indices, device_indices
        )


class TestMlaPageUnifiedStagingRefusals(CustomTestCase):
    """Configs a unified MLA page cannot represent fail at startup."""

    def _host(self, native):
        host = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
        host.layout = "page_unified"
        host.dtype = torch.float32
        host._native_buffers = native
        return host

    def _platform(self):
        return SimpleNamespace(
            capabilities=SimpleNamespace(
                hicache_device_kernels=False,
                hicache_page_unified_torch=True,
            )
        )

    def _split(self, index_k=None):
        return MLASplitBuffers(
            k=torch.zeros(1, 2, PAGE_SIZE, 1, 8),
            v=torch.zeros(1, 2, PAGE_SIZE, 1, 4),
            index_k=index_k,
            index_scales=None,
            index_layer_indices=(0,) if index_k is not None else (),
            k_width=8,
            v_width=4,
            index_width=0,
        )

    def test_combined_buffer_is_refused(self):
        # Without the native split buffers there is no device page to gather.
        host = self._host(None)
        with (
            mock.patch.object(mla_pool_host, "current_platform", self._platform()),
            self.assertRaisesRegex(NotImplementedError, "native MLA split buffers"),
        ):
            host._init_write_back_staging_buffers()

    def test_in_pool_dsa_indexer_is_refused(self):
        # A unified page has no cell for the compressed indexer rows, so a
        # pool that carries them in-pool cannot back them up.
        host = self._host(self._split(index_k=torch.zeros(1, 2, 2, 1, 4)))
        with (
            mock.patch.object(mla_pool_host, "current_platform", self._platform()),
            self.assertRaisesRegex(NotImplementedError, "DSA indexer"),
        ):
            host._init_write_back_staging_buffers()


class TestNpuStaging(CustomTestCase):
    def _platform(self, torch_available):
        return SimpleNamespace(
            capabilities=SimpleNamespace(
                hicache_device_kernels=False,
                hicache_page_unified_torch=torch_available,
            )
        )

    def test_torch_capability_prepares_staging(self):
        layout = _mha_layout()
        with (
            mock.patch.object(base, "current_platform", self._platform(True)),
            mock.patch.object(base, "_is_cuda", False),
            mock.patch.object(base, "_is_hip", False),
        ):
            staging = base.prepare_page_unified_write_back_staging(
                layout,
                dtype=torch.float32,
                device=torch.device("cpu"),
                page_capacity=5,
            )
        self.assertEqual(tuple(staging.shape), layout.page_dims(5))

    def test_no_relayout_backend_is_refused(self):
        layout = _mha_layout()
        with (
            mock.patch.object(base, "current_platform", self._platform(False)),
            mock.patch.object(base, "_is_cuda", False),
            mock.patch.object(base, "_is_hip", False),
            self.assertRaisesRegex(ValueError, "torch relayout"),
        ):
            base.prepare_page_unified_write_back_staging(
                layout,
                dtype=torch.float32,
                device=torch.device("cpu"),
            )

    def _enter_prepare(self, layout):
        memory = SimpleNamespace(
            hicache_mem_layout=layout, enable_hierarchical_cache=True
        )
        stack = ExitStack()
        stack.enter_context(
            mock.patch.object(kv_cache_builder, "get_memory", return_value=memory)
        )
        stack.enter_context(
            mock.patch.object(
                kv_cache_builder, "get_disagg", return_value=SimpleNamespace()
            )
        )
        stack.enter_context(
            mock.patch.object(kv_cache_builder, "is_npu", return_value=True)
        )
        return stack

    def test_npu_page_unified_keeps_going_past_the_guard(self):
        # A sentinel in get_schedule proves the NPU guard no longer returns
        # before the page_unified preparation path.
        with (
            self._enter_prepare("page_unified"),
            mock.patch.object(
                kv_cache_builder,
                "get_schedule",
                side_effect=RuntimeError("reached page_unified preparation"),
            ),
        ):
            worker = SimpleNamespace(model_runner=SimpleNamespace())
            with self.assertRaisesRegex(RuntimeError, "page_unified preparation"):
                kv_cache_builder.prepare_hicache_staging(tp_worker=worker)

    def test_npu_other_layouts_still_return_early(self):
        with (
            self._enter_prepare("page_first"),
            mock.patch.object(
                kv_cache_builder,
                "get_schedule",
                side_effect=AssertionError("NPU guard did not return"),
            ),
        ):
            worker = SimpleNamespace(model_runner=SimpleNamespace())
            kv_cache_builder.prepare_hicache_staging(tp_worker=worker)


class TestNpuUnifiedArgs(CustomTestCase):
    def _resolve(self, **overrides):
        fields = dict(
            model_path="dummy",
            enable_hierarchical_cache=True,
            hicache_storage_backend="file",
            hicache_storage_key_scheme="unified",
        )
        fields.update(overrides)
        args = ServerArgs(**fields)
        handle_hicache_ratio_default(args)
        handle_hicache(args)
        return args

    def test_npu_resolves_kernel_ascend(self):
        with override_platform(is_npu=True):
            args = self._resolve()
        self.assertEqual(resolution_result(args, "hicache_io_backend"), "kernel_ascend")
        self.assertEqual(resolution_result(args, "hicache_mem_layout"), "page_unified")

    def test_gpu_resolves_kernel(self):
        with override_platform(is_npu=False):
            args = self._resolve()
        self.assertEqual(resolution_result(args, "hicache_io_backend"), "kernel")

    def test_kernel_ascend_page_unified_rejected_off_npu(self):
        with (
            override_platform(is_npu=False),
            self.assertRaisesRegex(ValueError, "requires --hicache-io-backend kernel"),
        ):
            self._resolve(
                hicache_storage_key_scheme="rank-suffix",
                hicache_mem_layout="page_unified",
                hicache_storage_backend=None,
                hicache_io_backend="kernel_ascend",
            )

    def test_kernel_ascend_page_unified_accepted_on_npu(self):
        with override_platform(is_npu=True):
            args = self._resolve(
                hicache_storage_key_scheme="rank-suffix",
                hicache_mem_layout="page_unified",
                hicache_storage_backend=None,
                hicache_io_backend="kernel_ascend",
            )
        self.assertEqual(resolution_result(args, "hicache_mem_layout"), "page_unified")

    def test_kernel_page_unified_rejected_on_npu(self):
        # The CUDA JIT kernels do not exist on Ascend; only the torch relayout
        # under kernel_ascend can produce this byte order.
        with (
            override_platform(is_npu=True),
            self.assertRaisesRegex(
                ValueError, "requires --hicache-io-backend kernel_ascend"
            ),
        ):
            self._resolve(
                hicache_storage_key_scheme="rank-suffix",
                hicache_mem_layout="page_unified",
                hicache_storage_backend=None,
                hicache_io_backend="kernel",
            )


class TestMlaUnifiedHostWidth(CustomTestCase):
    """The legacy builder must size a unified MLA page by the fused row."""

    def _build(self, layout):
        latent = 16
        rope = 8
        info = MLABufferInfo(
            buffers=(),
            data_ptrs=None,
            layer_indices=(0, 1),
            device_layer_num=2,
            page_size=PAGE_SIZE,
            kv_lora_rank=latent,
            qk_rope_head_dim=rope,
            kv_cache_dim=latent + rope,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            packed_fp8=False,
        )
        pool = SimpleNamespace(
            host_capacity_tokens=None,
            size=PAGE_SIZE * 8,
            start_layer=0,
            end_layer=2,
            layer_num=2,
            layer_shard_enabled=False,
            hicache_write_back_staging=None,
            kv_cache_dim=latent,
            get_device_pool_infos=lambda: [SimpleNamespace(buffer_info=info)],
        )
        recorded = {}

        class _Recorder:
            def __init__(self, buffer_info, *args, **kwargs):
                recorded["kwargs"] = kwargs

        memory = SimpleNamespace(
            hicache_mem_layout=layout,
            hicache_ratio=2.0,
            hicache_size=0,
        )
        with (
            mock.patch.object(hybrid_pool_assembler, "get_memory", return_value=memory),
            mock.patch.object(
                hybrid_pool_assembler,
                "get_parallel",
                return_value=SimpleNamespace(
                    dcp_enabled=False, attn_dcp_size=1, attn_dcp_rank=0
                ),
            ),
            mock.patch.object(
                hybrid_pool_assembler, "_get_allocator_type", return_value="default"
            ),
            mock.patch.object(hybrid_pool_assembler, "MLATokenToKVPoolHost", _Recorder),
        ):
            hybrid_pool_assembler.build_kv_host_pool(kv_pool=pool, page_size=PAGE_SIZE)
        return recorded["kwargs"], info

    def test_unified_uses_fused_width(self):
        kwargs, info = self._build("page_unified")
        self.assertEqual(kwargs["override_kv_cache_dim"], info.kv_cache_dim)
        self.assertEqual(kwargs["page_unified_layout"].head_dim, info.kv_cache_dim)

    def test_split_layout_keeps_legacy_width(self):
        kwargs, _ = self._build("page_first_kv_split")
        self.assertEqual(kwargs["override_kv_cache_dim"], 16)


class TestMlaDraftHostWidth(CustomTestCase):
    """The draft builder must size a unified MLA page by the fused row too."""

    def _build(self, layout):
        latent = 16
        rope = 8
        info = MLABufferInfo(
            buffers=(),
            data_ptrs=None,
            layer_indices=(0,),
            device_layer_num=1,
            page_size=PAGE_SIZE,
            kv_lora_rank=latent,
            qk_rope_head_dim=rope,
            kv_cache_dim=latent + rope,
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
            packed_fp8=False,
        )
        pool = SimpleNamespace(
            host_capacity_tokens=None,
            size=PAGE_SIZE * 8,
            start_layer=0,
            end_layer=1,
            layer_num=1,
            hicache_write_back_staging=None,
            kv_cache_dim=latent,
        )
        recorded = {}

        class _Recorder:
            def __init__(self, buffer_info, *args, **kwargs):
                recorded["kwargs"] = kwargs

        with mock.patch.object(
            hybrid_pool_assembler, "MLATokenToKVPoolHost", _Recorder
        ):
            hybrid_pool_assembler._build_mha_mla_host_pool(
                pool=pool,
                buffer_info=info,
                host_to_device_ratio=2.0,
                page_size=PAGE_SIZE,
                layout=layout,
                allocator_type="default",
                pool_label="kv",
            )
        return recorded["kwargs"], info

    def test_unified_uses_fused_width(self):
        kwargs, info = self._build("page_unified")
        self.assertEqual(kwargs["override_kv_cache_dim"], info.kv_cache_dim)

    def test_split_layout_keeps_legacy_width(self):
        kwargs, _ = self._build("page_first_kv_split")
        self.assertEqual(kwargs["override_kv_cache_dim"], 16)


class TestNpuExplicitLayout(CustomTestCase):
    def test_explicit_page_unified_survives_npu_defaults(self):
        from sglang.srt.arg_groups.cuda_graph_hook import handle_cuda_graph_config
        from sglang.srt.hardware_backend.npu import utils as npu_utils

        args = ServerArgs(
            model_path="dummy",
            enable_hierarchical_cache=True,
            hicache_mem_layout="page_unified",
            hicache_io_backend="kernel_ascend",
        )
        handle_cuda_graph_config(args)
        with (
            mock.patch.object(
                npu_utils, "get_npu_memory_capacity", return_value=64 * 1024
            ),
            mock.patch.object(
                npu_utils,
                "model_config_of",
                side_effect=AssertionError("rewrote the pinned layout"),
            ),
        ):
            npu_utils.set_default_server_args(args)
        self.assertEqual(resolution_result(args, "hicache_mem_layout"), "page_unified")


class TestNpuIndexPlacement(CustomTestCase):
    """The torch page_unified transfer's indices stay where they already are.

    Uploading the host ids (or moving the device ids off the device) would
    make every L2 transfer sync, which the AscendC path avoids by keeping
    its indices on the device.
    """

    device = torch.device("meta")  # the CPU indices below are never this

    def _controller(self, layout, can_stage):
        controller = HiCacheController.__new__(HiCacheController)
        controller.io_backend = "kernel_ascend"
        controller.device = self.device
        controller.mem_pool_host = SimpleNamespace(
            layout=layout, can_use_write_back_jit=can_stage
        )
        return controller

    def _npu_platform(self):
        return SimpleNamespace(
            capabilities=SimpleNamespace(
                hicache_device_kernels=False,
                hicache_page_unified_torch=True,
            )
        )

    def test_unified_keeps_indices_in_place(self):
        controller = self._controller("page_unified", True)
        host_indices = torch.arange(0, 16, 4)
        device_indices = torch.arange(64, 80, 4)
        with (
            mock.patch.object(base, "current_platform", self._npu_platform()),
            mock.patch(
                "sglang.srt.mem_cache.pool_host.npu_host_memory.ascendc_io_enabled",
                return_value=True,
            ),
            mock.patch(
                "sglang.srt.mem_cache.pool_host.npu_host_memory.to_device_no_sync",
                side_effect=AssertionError("uploaded unified indices"),
            ),
        ):
            moved_host, moved_device = controller.move_indices(
                host_indices, device_indices
            )
        self.assertIs(moved_host, host_indices)
        self.assertIs(moved_device, device_indices)

    def test_other_layouts_still_upload_host_indices(self):
        controller = self._controller("page_first_kv_split", False)
        host_indices = torch.arange(0, 16, 4)
        device_indices = torch.arange(64, 80, 4)
        uploaded = torch.zeros_like(host_indices)
        with (
            mock.patch(
                "sglang.srt.mem_cache.pool_host.npu_host_memory.ascendc_io_enabled",
                return_value=True,
            ),
            mock.patch(
                "sglang.srt.mem_cache.pool_host.npu_host_memory.to_device_no_sync",
                return_value=uploaded,
            ) as upload,
        ):
            moved_host, moved_device = controller.move_indices(
                host_indices, device_indices
            )
        upload.assert_called_once_with(host_indices, self.device)
        self.assertIs(moved_host, uploaded)
        self.assertIs(moved_device, device_indices)


if __name__ == "__main__":
    unittest.main()
