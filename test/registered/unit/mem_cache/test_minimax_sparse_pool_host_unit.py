import unittest
from unittest.mock import patch

import psutil
import torch

from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseMHAMainPool
from sglang.srt.mem_cache.memory_pool import MHATokenToKOnlyPool, MiniMaxSparseKVPool
from sglang.srt.mem_cache.pool_host.base import HICACHE_HOST_MEMORY_RESERVE_BYTES
from sglang.srt.mem_cache.pool_host.mha import (
    HiSparseMHATokenToKVPoolHost,
    MHATokenToKOnlyPoolHost,
    MHATokenToKVPoolHost,
)
from sglang.srt.utils import is_cuda, is_hip, is_npu, is_xpu
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=9, stage="base-b", runner_config="1-gpu-small-amd")


def _cuda_major() -> int:
    cuda = getattr(torch.version, "cuda", None)
    try:
        return int(cuda.split(".")[0]) if cuda else 0
    except ValueError:
        return 0


# direct+page_first_direct routes to transfer_kv_all_layer_direct_lf_pf, which on
# CUDA 13 throws (cudaErrorInvalidValue) instead of falling back. M3 uses kernel+layer_first.
_DIRECT_PF_BATCHCOPY_BROKEN_CUDA13 = _cuda_major() >= 13


class _FakeLayerTransferCounter:
    def __init__(self):
        self.waited_layers = []

    def wait_until(self, layer_id: int):
        self.waited_layers.append(layer_id)


def _make_cpu_minimax_sparse_pool(start_layer: int = 4) -> MiniMaxSparseKVPool:
    end_layer = start_layer + 4
    return MiniMaxSparseKVPool(
        size=8,
        page_size=4,
        dtype=torch.float32,
        head_num=1,
        head_dim=2,
        idx_head_dim=3,
        dense_layer_ids=[start_layer, start_layer + 2],
        sparse_layer_ids=[start_layer + 1, start_layer + 3],
        disable_value_sparse_layer_ids=[start_layer + 1, start_layer + 3],
        device="cpu",
        start_layer=start_layer,
        end_layer=end_layer,
    )


class TestMiniMaxSparseHiCacheIntegration(CustomTestCase):
    def test_k_only_page_axes_keep_token_addresses(self):
        """Paged and FIA index views preserve token addresses and model layers."""
        from sglang.srt.hardware_backend.npu.memory_pool_npu import (
            NPUMHATokenToKOnlyPool,
        )

        for fia in (None, False, True):
            with (
                self.subTest(fia=fia),
                patch(
                    "sglang.srt.hardware_backend.npu.memory_pool_npu.get_bool_env_var",
                    return_value=fia,
                ),
            ):
                pool_type = (
                    MHATokenToKOnlyPool if fia is None else NPUMHATokenToKOnlyPool
                )
                pool = pool_type(
                    size=8,
                    page_size=4,
                    dtype=torch.float32,
                    head_num=2,
                    head_dim=3,
                    layer_num=2,
                    device="cpu",
                    enable_memory_saver=False,
                    start_layer=12,
                    end_layer=14,
                )
                originals = pool.k_buffer if fia is None else pool.k_buffer_tensor
                for layer, buffer in enumerate(originals):
                    buffer.copy_(
                        torch.arange(buffer.numel()).reshape(buffer.shape)
                        + layer * 1000
                    )
                (info,) = pool.get_device_pool_infos()
                info.buffer_info.validate(layer_ids=info.layer_ids)
                self.assertEqual(info.layer_ids, (12, 13))
                for layer, buffer in enumerate(info.buffer_info.buffers):
                    original = originals[layer]
                    pages = original.reshape(3, 4, 2, 3)
                    self.assertEqual(buffer.data_ptr(), original.data_ptr())
                    for token in (0, 3, 4, 11):
                        torch.testing.assert_close(
                            buffer[token], pages[token // 4, token % 4]
                        )
                    buffer[4, 0, 0] = -1
                    self.assertEqual(pages[1, 0, 0, 0].item(), -1)

    def test_index_k_waits_for_full_local_layer(self):
        pool = _make_cpu_minimax_sparse_pool()
        counter = _FakeLayerTransferCounter()
        pool.register_layer_transfer_counter(counter)

        pool.get_index_k_buffer(7)

        self.assertEqual(counter.waited_layers, [3])
        self.assertIsNone(pool.main_pool.layer_transfer_counter)
        self.assertIsNone(pool.index_k_pool.layer_transfer_counter)

    def test_main_kv_waits_on_minimax_wrapper(self):
        pool = _make_cpu_minimax_sparse_pool()
        counter = _FakeLayerTransferCounter()
        pool.register_layer_transfer_counter(counter)

        pool.get_kv_buffer(6)

        self.assertEqual(counter.waited_layers, [2])
        self.assertIsNone(pool.main_pool.layer_transfer_counter)
        self.assertIsNone(pool.index_k_pool.layer_transfer_counter)

    def test_k_only_host_pool_layout_contracts(self):
        if psutil.virtual_memory().available <= HICACHE_HOST_MEMORY_RESERVE_BYTES:
            self.skipTest("Not enough spare host memory for HiCache host pool tests.")

        for layout in ("layer_first", "page_first", "page_first_direct"):
            with self.subTest(layout=layout):
                pool = _make_cpu_minimax_sparse_pool(start_layer=0)
                kv_host = MHATokenToKVPoolHost(
                    buffer_info=pool.main_pool.get_device_pool_infos()[0].buffer_info,
                    host_to_device_ratio=2.0,
                    host_size=0,
                    page_size=pool.page_size,
                    layout=layout,
                    pin_memory=False,
                    device="cpu",
                    allocator_type="default",
                    device_capacity_tokens=pool.main_pool.size
                    if pool.main_pool.host_capacity_tokens is None
                    else pool.main_pool.host_capacity_tokens,
                    start_layer=pool.main_pool.start_layer,
                    end_layer=pool.main_pool.end_layer,
                    write_back_staging=pool.main_pool.hicache_write_back_staging,
                )
                index_host = MHATokenToKOnlyPoolHost(
                    buffer_info=pool.index_k_pool.get_device_pool_infos()[
                        0
                    ].buffer_info,
                    anchor_host=kv_host,
                    layout=layout,
                    pin_memory=False,
                    device="cpu",
                    allocator_type="default",
                )

                self.addCleanup(kv_host.destroy)
                self.addCleanup(index_host.destroy)

                if layout == "layer_first":
                    self.assertEqual(
                        index_host.k_buffer.shape,
                        (
                            index_host.layer_num,
                            index_host.size,
                            index_host.head_num,
                            index_host.head_dim,
                        ),
                    )
                elif layout == "page_first":
                    self.assertEqual(
                        index_host.k_buffer.shape,
                        (
                            index_host.size,
                            index_host.layer_num,
                            index_host.head_num,
                            index_host.head_dim,
                        ),
                    )
                else:
                    self.assertEqual(
                        index_host.k_buffer.shape,
                        (
                            index_host.page_num,
                            index_host.layer_num,
                            index_host.page_size,
                            index_host.head_num,
                            index_host.head_dim,
                        ),
                    )

                page_start = pool.page_size
                flat_page = torch.arange(
                    index_host.layer_num
                    * index_host.page_size
                    * index_host.head_num
                    * index_host.head_dim,
                    dtype=index_host.dtype,
                )
                index_host.set_from_flat_data_page(page_start, flat_page)
                self.assertTrue(
                    torch.equal(index_host.get_data_page(page_start), flat_page)
                )
                self.assertEqual(
                    index_host.get_dummy_flat_data_page().numel(), flat_page.numel()
                )
                self.assertIs(
                    index_host.get_hybrid_pool_buffer()[0], index_host.k_buffer
                )

                indices = torch.arange(
                    page_start,
                    page_start + pool.page_size,
                    dtype=torch.int64,
                )
                if layout == "layer_first":
                    with self.assertRaisesRegex(ValueError, "layer_first"):
                        index_host.get_page_buffer_meta(indices)
                    continue

                ptrs, sizes = index_host.get_page_buffer_meta(indices)
                self.assertEqual(len(ptrs), 1)
                expected_size = (
                    index_host.layer_num
                    * index_host.page_size
                    * index_host.head_num
                    * index_host.head_dim
                    * index_host.dtype.itemsize
                )
                self.assertEqual(sizes, [expected_size] * len(ptrs))


class TestMiniMaxSparseHiCacheTransfer(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for MiniMax sparse host transfer tests.")
        if is_npu() or is_xpu():
            self.skipTest("MiniMax sparse host transfer tests only support CUDA/ROCm.")
        if not (is_cuda() or is_hip()):
            self.skipTest("CUDA/ROCm not available.")

    @staticmethod
    def _token_indices_for_pages(pages: torch.Tensor, page_size: int, device: str):
        parts = [
            torch.arange(
                int(page_id) * page_size,
                (int(page_id) + 1) * page_size,
                device=device,
                dtype=torch.int64,
            )
            for page_id in pages.tolist()
        ]
        return torch.cat(parts, dim=0)

    @staticmethod
    def _host_k_page(host_pool, layer_id: int, page_id: int, page_size: int):
        start = page_id * page_size
        if host_pool.layout == "layer_first":
            return host_pool.k_buffer[layer_id][start : start + page_size]
        if host_pool.layout == "page_first":
            return host_pool.k_buffer[start : start + page_size, layer_id]
        if host_pool.layout == "page_first_direct":
            return host_pool.k_buffer[page_id, layer_id]
        raise ValueError(f"Unsupported layout: {host_pool.layout}")

    @staticmethod
    def _host_v_page(host_pool, layer_id: int, page_id: int, page_size: int):
        start = page_id * page_size
        if host_pool.layout == "layer_first":
            return host_pool.v_buffer[layer_id][start : start + page_size]
        if host_pool.layout == "page_first":
            return host_pool.v_buffer[start : start + page_size, layer_id]
        if host_pool.layout == "page_first_direct":
            return host_pool.v_buffer[page_id, layer_id]
        raise ValueError(f"Unsupported layout: {host_pool.layout}")

    def _run_device_to_host_copy(
        self, io_backend: str, layout: str, index_dtype=torch.bfloat16
    ):
        page_size = 64
        layer_num = 4
        size = page_size * 4
        dense_layer_ids = [0, 1]
        sparse_layer_ids = [2, 3]

        device_pool = MiniMaxSparseKVPool(
            size=size,
            page_size=page_size,
            dtype=torch.bfloat16,
            index_dtype=index_dtype,
            head_num=4,
            head_dim=64,
            idx_head_dim=128,
            dense_layer_ids=dense_layer_ids,
            sparse_layer_ids=sparse_layer_ids,
            disable_value_sparse_layer_ids=sparse_layer_ids,
            device="cuda",
            start_layer=0,
            end_layer=layer_num,
        )
        assert device_pool.index_kv_pool is None
        assert device_pool.index_k_pool is not None

        pin_memory = io_backend == "kernel"
        kv_host = MHATokenToKVPoolHost(
            buffer_info=device_pool.main_pool.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=page_size,
            layout=layout,
            pin_memory=pin_memory,
            device="cpu",
            allocator_type="default",
            device_capacity_tokens=device_pool.main_pool.size
            if device_pool.main_pool.host_capacity_tokens is None
            else device_pool.main_pool.host_capacity_tokens,
            start_layer=device_pool.main_pool.start_layer,
            end_layer=device_pool.main_pool.end_layer,
            write_back_staging=device_pool.main_pool.hicache_write_back_staging,
        )
        index_host = MHATokenToKOnlyPoolHost(
            buffer_info=device_pool.index_k_pool.get_device_pool_infos()[0].buffer_info,
            anchor_host=kv_host,
            layout=layout,
            pin_memory=pin_memory,
            device="cpu",
            allocator_type="default",
        )

        self.addCleanup(kv_host.destroy)
        self.addCleanup(index_host.destroy)

        index_host.k_buffer.fill_(13)

        for layer_id in range(layer_num):
            k_main, v_main = device_pool.get_kv_buffer(layer_id)
            k_main.copy_(torch.randn_like(k_main) + float(layer_id))
            v_main.copy_(torch.randn_like(v_main) + float(layer_id))

        for local_id, global_id in enumerate(sparse_layer_ids):
            idx_k = device_pool.index_k_pool.k_buffer[local_id]
            values = torch.arange(idx_k.numel(), device="cuda").reshape(idx_k.shape)
            idx_k.copy_((values + global_id) % 127)

        device_pages = torch.tensor([1, 2, 3], device="cuda", dtype=torch.int64)
        host_pages = torch.tensor(
            [0, 1, 2],
            device="cuda" if io_backend == "kernel" else "cpu",
            dtype=torch.int64,
        )
        device_indices = self._token_indices_for_pages(
            device_pages, page_size, device="cuda"
        )
        host_indices = self._token_indices_for_pages(
            host_pages,
            page_size,
            device="cuda" if io_backend == "kernel" else "cpu",
        )
        # page_first main-KV backup (staged_write_back.cuh) needs CPU dst_indices,
        # index-k backup (hicache.cuh) needs CUDA indices — feed a CPU copy to main only.
        kv_host_indices = (
            host_indices.cpu()
            if (io_backend, layout) == ("kernel", "page_first")
            else host_indices
        )

        kv_host.backup_from_device_all_layer(
            device_pool.main_pool, kv_host_indices, device_indices, io_backend
        )
        index_host.backup_from_device_all_layer(
            object(), host_indices, device_indices, io_backend
        )

        for layer_id in range(layer_num):
            for host_page, device_page in zip(
                host_pages.tolist(), device_pages.tolist()
            ):
                device_start = device_page * page_size
                got_k = self._host_k_page(kv_host, layer_id, host_page, page_size).cpu()
                expected_k = device_pool.main_pool.k_buffer[layer_id][
                    device_start : device_start + page_size
                ].cpu()
                self.assertTrue(torch.equal(got_k, expected_k))
                got_v = self._host_v_page(kv_host, layer_id, host_page, page_size).cpu()
                expected_v = device_pool.main_pool.v_buffer[layer_id][
                    device_start : device_start + page_size
                ].cpu()
                self.assertTrue(torch.equal(got_v, expected_v))

        for local_id, global_id in enumerate(sparse_layer_ids):
            for host_page, device_page in zip(
                host_pages.tolist(), device_pages.tolist()
            ):
                got = self._host_k_page(
                    index_host, local_id, host_page, page_size
                ).cpu()
                expected = device_pool.index_k_pool.k_buffer[local_id][
                    device_page * page_size : (device_page + 1) * page_size
                ].cpu()
                self.assertTrue(
                    torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
                )

        for host_page in range(3, index_host.page_num):
            got = index_host.get_data_page(host_page * page_size)
            expected = torch.full_like(got, 13)
            self.assertTrue(
                torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
            )

        # Check full allocations, including rows not selected for restore.
        reload_pages = torch.tensor([0, 1], device="cuda", dtype=torch.int64)
        host_device = "cuda" if io_backend == "kernel" else "cpu"
        reload_host_pages = torch.tensor([2, 0], device=host_device, dtype=torch.int64)
        reload_device_indices = self._token_indices_for_pages(
            reload_pages, page_size, device="cuda"
        )
        reload_host_indices = self._token_indices_for_pages(
            reload_host_pages, page_size, device=host_device
        )
        for local_id, buffer in enumerate(device_pool.index_k_pool.k_buffer):
            buffer.zero_()
            index_host.load_to_device_per_layer(
                object(),
                reload_host_indices,
                reload_device_indices,
                local_id,
                io_backend,
            )
            expected = torch.zeros_like(buffer, device="cpu")
            for host_page, device_page in zip(
                reload_host_pages.tolist(), reload_pages.tolist()
            ):
                expected[device_page * page_size : (device_page + 1) * page_size] = (
                    self._host_k_page(index_host, local_id, host_page, page_size)
                )
            got = buffer.cpu()
            self.assertTrue(
                torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
            )

    def test_fp8_index_restore_with_bf16_main(self):
        self._run_device_to_host_copy(
            io_backend="kernel", layout="layer_first", index_dtype=torch.float8_e4m3fn
        )

    def test_device_to_host_kernel_layer_first(self):
        self._run_device_to_host_copy(io_backend="kernel", layout="layer_first")

    @unittest.skipIf(
        is_hip(),
        "ROCm sgl-kernel transfer_kv_all_layer_lf_pf requires a CUDA dst-indices "
        "tensor for the kernel+page_first combo, while CUDA accepts the CPU "
        "dst-indices this combo feeds. The production io_backend=kernel + "
        "layer_first path is covered by test_device_to_host_kernel_layer_first.",
    )
    def test_device_to_host_kernel_page_first(self):
        self._run_device_to_host_copy(io_backend="kernel", layout="page_first")

    def test_device_to_host_direct_layer_first(self):
        self._run_device_to_host_copy(io_backend="direct", layout="layer_first")

    @unittest.skipIf(
        _DIRECT_PF_BATCHCOPY_BROKEN_CUDA13,
        "direct+page_first_direct host transfer hits cudaMemcpyBatchAsync "
        "cudaErrorInvalidValue on CUDA 13 (sgl-kernel transfer_kv_all_layer_direct_lf_pf "
        "throws instead of falling back to per-page copy); M3 production uses "
        "io_backend=kernel + layer_first, not this combo.",
    )
    def test_device_to_host_direct_page_first_direct(self):
        self._run_device_to_host_copy(io_backend="direct", layout="page_first_direct")

    def _make_hisparse_mha_pools(
        self,
        *,
        size: int = 256,
        page_size: int = 1,
        start_layer: int = 3,
        layer_num: int = 4,
    ):
        end_layer = start_layer + layer_num
        device_pool = HiSparseMHAMainPool(
            size=size,
            page_size=page_size,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=128,
            layer_num=layer_num,
            device="cuda",
            enable_memory_saver=False,
            start_layer=start_layer,
            end_layer=end_layer,
        )
        host_pool = HiSparseMHATokenToKVPoolHost(
            buffer_info=device_pool.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            page_size=page_size,
            device_capacity_tokens=device_pool.size,
            start_layer=start_layer,
            end_layer=end_layer,
        )
        self.addCleanup(host_pool.destroy)
        return device_pool, host_pool

    def test_hisparse_mha_all_layer_backup_scattered_and_nonzero_start_layer(self):
        """Batched all-layer D2H matches every layer byte-for-byte with nonzero start_layer."""
        for page_size, n_tokens in ((1, 8), (64, 64)):
            with self.subTest(page_size=page_size, n_tokens=n_tokens):
                device_pool, host_pool = self._make_hisparse_mha_pools(
                    size=512, page_size=page_size, start_layer=3, layer_num=4
                )
                for local_id in range(host_pool.layer_num):
                    global_id = device_pool.start_layer + local_id
                    k_buf = device_pool.get_key_buffer(global_id)
                    v_buf = device_pool.get_value_buffer(global_id)
                    k_buf.copy_(torch.randn_like(k_buf) + float(global_id))
                    v_buf.copy_(torch.randn_like(v_buf) - float(global_id))

                host_pool.kv_buffer.view(torch.uint8).fill_(0x5A)
                gen = torch.Generator().manual_seed(42 + page_size)
                dev_idx = (
                    torch.randperm(device_pool.size - 1, generator=gen)[:n_tokens] + 1
                ).to(device="cuda", dtype=torch.int64)
                host_idx = (
                    torch.randperm(host_pool.size - 1, generator=gen)[:n_tokens] + 1
                ).to(device="cuda", dtype=torch.int64)

                with (
                    patch(
                        "sglang.srt.mem_cache.pool_host.mha.transfer_kv_per_layer",
                        side_effect=AssertionError("expected batched all-layer path"),
                    ),
                    patch.object(
                        MHATokenToKVPoolHost,
                        "backup_from_device_all_layer",
                        autospec=True,
                        side_effect=MHATokenToKVPoolHost.backup_from_device_all_layer,
                    ) as mock_parent,
                ):
                    host_pool.backup_from_device_all_layer(
                        device_pool, host_idx, dev_idx, "kernel"
                    )
                    self.assertEqual(mock_parent.call_count, 1)

                torch.cuda.synchronize()
                host_cpu = host_idx.cpu()
                unselected = torch.ones(host_pool.size, dtype=torch.bool)
                unselected[host_cpu] = False

                for local_id in range(host_pool.layer_num):
                    global_id = device_pool.start_layer + local_id
                    exp_k = (
                        device_pool.get_key_buffer(global_id)[dev_idx]
                        .cpu()
                        .view(torch.uint8)
                    )
                    exp_v = (
                        device_pool.get_value_buffer(global_id)[dev_idx]
                        .cpu()
                        .view(torch.uint8)
                    )
                    got_k = host_pool.k_buffer[local_id][host_cpu].view(torch.uint8)
                    got_v = host_pool.v_buffer[local_id][host_cpu].view(torch.uint8)
                    self.assertTrue(torch.equal(got_k, exp_k))
                    self.assertTrue(torch.equal(got_v, exp_v))
                    self.assertTrue(
                        bool(
                            (
                                host_pool.k_buffer[local_id][unselected].view(
                                    torch.uint8
                                )
                                == 0x5A
                            ).all()
                        )
                    )
                    self.assertTrue(
                        bool(
                            (
                                host_pool.v_buffer[local_id][unselected].view(
                                    torch.uint8
                                )
                                == 0x5A
                            ).all()
                        )
                    )

    def test_hisparse_mha_all_layer_backup_empty_indices_noop(self):
        """Both-empty batch is a no-op; one-sided empty indices still raise."""
        device_pool, host_pool = self._make_hisparse_mha_pools()
        empty = torch.empty(0, device="cuda", dtype=torch.int64)
        non_empty = torch.tensor([1], device="cuda", dtype=torch.int64)

        with self.subTest("both_empty"):
            with (
                patch(
                    "sglang.srt.mem_cache.pool_host.mha.transfer_kv_per_layer",
                    side_effect=AssertionError(
                        "empty batch must not launch per-layer transfer"
                    ),
                ),
                patch.object(
                    MHATokenToKVPoolHost,
                    "backup_from_device_all_layer",
                    side_effect=AssertionError(
                        "empty batch must not launch all-layer transfer"
                    ),
                ),
            ):
                host_pool.backup_from_device_all_layer(
                    device_pool, empty, empty, "kernel"
                )

        for name, h_idx, d_idx in (
            ("empty_host_nonempty_device", empty, non_empty),
            ("nonempty_host_empty_device", non_empty, empty),
        ):
            with self.subTest(name):
                with self.assertRaises((RuntimeError, ValueError, AssertionError)):
                    host_pool.backup_from_device_all_layer(
                        device_pool, h_idx, d_idx, "kernel"
                    )

    def test_hisparse_mha_all_layer_backup_async_stream_ordering(self):
        """Async backup stream preserves KV bytes when device slots are overwritten after event wait."""
        device_pool, host_pool = self._make_hisparse_mha_pools(
            size=256, page_size=1, start_layer=3, layer_num=4
        )
        dev_idx = torch.tensor(
            [5, 17, 42, 99, 131, 200], device="cuda", dtype=torch.int64
        )
        host_idx = torch.tensor(
            [11, 23, 64, 105, 180, 240], device="cuda", dtype=torch.int64
        )
        expected_k = []
        expected_v = []
        pinned_k = []
        pinned_v = []
        for _ in range(host_pool.layer_num):
            k_cpu = torch.randn(
                (dev_idx.numel(), 1, 128), dtype=torch.bfloat16
            ).pin_memory()
            v_cpu = torch.randn(
                (dev_idx.numel(), 1, 128), dtype=torch.bfloat16
            ).pin_memory()
            pinned_k.append(k_cpu)
            pinned_v.append(v_cpu)
            expected_k.append(k_cpu.view(torch.uint8))
            expected_v.append(v_cpu.view(torch.uint8))

        backup_stream = torch.cuda.Stream()
        ready_event = torch.cuda.Event()
        done_event = torch.cuda.Event()

        for local_id in range(host_pool.layer_num):
            global_id = device_pool.start_layer + local_id
            device_pool.get_key_buffer(global_id)[dev_idx] = pinned_k[local_id].to(
                device="cuda", non_blocking=True
            )
            device_pool.get_value_buffer(global_id)[dev_idx] = pinned_v[local_id].to(
                device="cuda", non_blocking=True
            )

        ready_event.record(torch.cuda.current_stream())
        with torch.cuda.stream(backup_stream):
            backup_stream.wait_event(ready_event)
            host_pool.backup_from_device_all_layer(
                device_pool, host_idx, dev_idx, "kernel"
            )
            done_event.record(backup_stream)

        torch.cuda.current_stream().wait_event(done_event)
        for local_id in range(host_pool.layer_num):
            global_id = device_pool.start_layer + local_id
            device_pool.get_key_buffer(global_id).index_fill_(0, dev_idx, 0)
            device_pool.get_value_buffer(global_id).index_fill_(0, dev_idx, 0)
        torch.cuda.synchronize()

        host_cpu = host_idx.cpu()
        for local_id in range(host_pool.layer_num):
            global_id = device_pool.start_layer + local_id
            self.assertTrue(
                bool((device_pool.get_key_buffer(global_id)[dev_idx] == 0).all())
            )
            self.assertTrue(
                bool((device_pool.get_value_buffer(global_id)[dev_idx] == 0).all())
            )
            self.assertTrue(
                torch.equal(
                    host_pool.k_buffer[local_id][host_cpu].view(torch.uint8),
                    expected_k[local_id],
                )
            )
            self.assertTrue(
                torch.equal(
                    host_pool.v_buffer[local_id][host_cpu].view(torch.uint8),
                    expected_v[local_id],
                )
            )

    def test_hisparse_mha_all_layer_backup_falls_back_on_different_device_pool(self):
        """Passing a distinct same-shape device pool falls back and copies from the passed pool."""
        pool_a, host_pool = self._make_hisparse_mha_pools(
            size=128, page_size=1, start_layer=3, layer_num=4
        )
        pool_b = HiSparseMHAMainPool(
            size=128,
            page_size=1,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=128,
            layer_num=4,
            device="cuda",
            enable_memory_saver=False,
            start_layer=3,
            end_layer=7,
        )
        for local_id in range(host_pool.layer_num):
            global_id = pool_a.start_layer + local_id
            pool_a.get_key_buffer(global_id).fill_(1.0)
            pool_a.get_value_buffer(global_id).fill_(2.0)
            pool_b.get_key_buffer(global_id).copy_(
                torch.randn_like(pool_b.get_key_buffer(global_id))
                + 10.0
                + float(local_id)
            )
            pool_b.get_value_buffer(global_id).copy_(
                torch.randn_like(pool_b.get_value_buffer(global_id))
                - 10.0
                - float(local_id)
            )

        dev_idx = torch.tensor([3, 19, 47, 88], device="cuda", dtype=torch.int64)
        host_idx = torch.tensor([7, 25, 61, 102], device="cuda", dtype=torch.int64)

        with patch.object(
            MHATokenToKVPoolHost,
            "backup_from_device_all_layer",
            side_effect=AssertionError(
                "must fall back when device_pool pointer tables differ"
            ),
        ):
            host_pool.backup_from_device_all_layer(pool_b, host_idx, dev_idx, "kernel")

        torch.cuda.synchronize()
        host_cpu = host_idx.cpu()
        for local_id in range(host_pool.layer_num):
            global_id = pool_b.start_layer + local_id
            exp_k = pool_b.get_key_buffer(global_id)[dev_idx].cpu().view(torch.uint8)
            exp_v = pool_b.get_value_buffer(global_id)[dev_idx].cpu().view(torch.uint8)
            got_k = host_pool.k_buffer[local_id][host_cpu].view(torch.uint8)
            got_v = host_pool.v_buffer[local_id][host_cpu].view(torch.uint8)
            self.assertTrue(torch.equal(got_k, exp_k))
            self.assertTrue(torch.equal(got_v, exp_v))

    def test_hisparse_mha_all_layer_backup_falls_back_with_layer_transfer_counter(self):
        """Presence of layer_transfer_counter keeps per-layer wait semantics."""
        device_pool, host_pool = self._make_hisparse_mha_pools(
            size=128, page_size=1, start_layer=3, layer_num=4
        )
        counter = _FakeLayerTransferCounter()
        device_pool.register_layer_transfer_counter(counter)
        dev_idx = torch.tensor([1, 2, 3], device="cuda", dtype=torch.int64)
        host_idx = torch.tensor([4, 5, 6], device="cuda", dtype=torch.int64)

        with patch.object(
            MHATokenToKVPoolHost,
            "backup_from_device_all_layer",
            side_effect=AssertionError(
                "must fall back to per-layer path when counter is set"
            ),
        ):
            host_pool.backup_from_device_all_layer(
                device_pool, host_idx, dev_idx, "kernel"
            )

        torch.cuda.synchronize()
        # Each local layer calls get_key_buffer + get_value_buffer, both waiting on local_id.
        self.assertEqual(counter.waited_layers, [0, 0, 1, 1, 2, 2, 3, 3])


if __name__ == "__main__":
    unittest.main()
