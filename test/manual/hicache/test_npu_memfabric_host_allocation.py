"""CPU regressions for NPU HiCache mapping sizes and MemFabric ownership."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _dsv4_host_mapping_lengths,
)
from sglang.srt.mem_cache.pool_host import base, mla, npu_host_memory


class TestMemfabricHostAllocation(unittest.TestCase):
    def test_independent_owners_preserve_default(self):
        owners = [Mock() for _ in range(3)]
        for owner in owners:
            owner.initialize.return_value = 0
            owner.empty.side_effect = torch.empty
        offload = SimpleNamespace(
            Offload=Mock(side_effect=owners),
            OffloadConfig=SimpleNamespace,
            Scene=SimpleNamespace(LOCAL=0),
            Executor=SimpleNamespace(AICPU=1),
        )
        kernel = Mock()
        with (
            patch.dict(
                sys.modules,
                {
                    "memfabric_hybrid": SimpleNamespace(offload=offload),
                    "sgl_kernel_npu.operators.mem_cache.memfabric.host_memory": kernel,
                },
            ),
            patch.dict(os.environ, SGLANG_HICACHE_HOST_MEM_BACKEND="memfabric"),
            patch.object(npu_host_memory, "_backend", None),
            patch.object(npu_host_memory, "_MEMFABRIC_GB", 64),
            patch.object(
                torch, "npu", SimpleNamespace(current_device=lambda: 0), create=True
            ),
            patch.object(
                base, "host_memory_preflight", return_value=(0, 64)
            ) as preflight,
        ):
            default = npu_host_memory.get_host_memory_backend()
            default.ensure_capacity(64, 0)
            first = npu_host_memory.create_memfabric_host_backend(
                [17, 1], allocator=None, device="npu"
            )
            second = npu_host_memory.create_memfabric_host_backend(
                [25], allocator=None, device="npu"
            )
            data = first.alloc(
                (17,), torch.uint8, "cpu", True, None, registration_granularity_bytes=17
            )
            scale = first.alloc((1,), torch.uint8, "cpu", True, None)
            draft = second.alloc((25,), torch.uint8, "cpu", True, None)
            self.assertIs(npu_host_memory.get_host_memory_backend(), default)

        self.assertEqual(
            [o.initialize.call_args.args[0].reserve_size for o in owners], [64, 48, 32]
        )
        self.assertEqual([c.args[0] for c in preflight.call_args_list], [[46], [39]])
        kernel.set_memfabric_pool.assert_called_once_with(owners[0])
        self.assertEqual(
            [c.args for c in kernel.register_host_memory_for_pool.call_args_list],
            [(data, owners[1]), (scale, owners[1]), (draft, owners[2])],
        )

    def test_mla_mapping_lengths_match_split_buffers(self):
        host = mla.MLATokenToKVPoolHost.__new__(mla.MLATokenToKVPoolHost)
        host.page_num, host.layer_num, host.page_size = 8, 3, 128
        host.kv_lora_rank, host.qk_rope_head_dim = 4, 2
        host.kv_cache_dim, host.storage_page_align = 6, 1
        host.device, host.pin_memory, host.allocator = "cpu", False, None
        host._transfer_device = SimpleNamespace(type="npu")
        host._native_buffers = SimpleNamespace(
            k=torch.empty(0, dtype=torch.bfloat16),
            v=torch.empty(0, dtype=torch.bfloat16),
            k_width=6,
            v_width=2,
            index_width=4,
            index_layer_indices=(0, 2),
            index_k=torch.empty((2, 8, 32, 1, 4), dtype=torch.int8),
            index_scales=torch.empty((2, 8, 32, 1), dtype=torch.float32),
        )

        def allocate(dims, *, dtype, device, **kwargs):
            return torch.empty(dims, dtype=dtype, device=device)

        for layout in ("layer_first_kv_split", "page_first_kv_split"):
            for packed in (False, True):
                host.layout, host.dsa_kv_cache_store_fp8 = layout, packed
                host.dtype = host._v_dtype = torch.uint8 if packed else torch.bfloat16
                for use_mf in (False, True):
                    backend = Mock()
                    backend.alloc.side_effect = allocate
                    with (
                        self.subTest(layout=layout, packed=packed, use_mf=use_mf),
                        patch.object(mla, "_is_npu", True),
                        patch.object(
                            mla, "memfabric_host_memory_enabled", return_value=use_mf
                        ),
                        patch.object(
                            mla, "create_memfabric_host_backend", return_value=backend
                        ) as create,
                        patch.dict(mla.ALLOC_MEMORY_FUNCS, {"npu": allocate}),
                    ):
                        host.init_kv_buffer()
                        buffers = [
                            host.k_buffer,
                            host.v_buffer,
                            host.index_k_buffer,
                            host.index_k_scale_buffer,
                        ]
                        lengths = [t.nbytes for t in buffers]
                        self.assertEqual(host.get_mapping_lengths(), lengths)
                        self.assertEqual(
                            host.index_k_buffer.shape,
                            (2, 8, 32, 1, 4)
                            if layout.startswith("layer_first")
                            else (8, 2, 32, 1, 4),
                        )
                        self.assertEqual(host.v_buffer.shape[-1], 0 if packed else 2)
                        if use_mf:
                            create.assert_called_once_with(
                                lengths, allocator=None, device=host._transfer_device
                            )
                            self.assertEqual(
                                backend.alloc.call_count, 3 if packed else 4
                            )
                        else:
                            create.assert_not_called()

    def test_dsv4_paged_and_state_mappings(self):
        def paged(layers, width):
            return SimpleNamespace(
                layer_ids=tuple(range(layers)),
                buffer_info=SimpleNamespace(
                    buffers=(object(),) * layers, page_bytes=width
                ),
            )

        def checkpoint(layers, width):
            state = SimpleNamespace(pages=SimpleNamespace(shape=(1, width)))
            return SimpleNamespace(
                buffer_info=SimpleNamespace(states=(state,) * layers)
            )

        infos = {
            PoolName.SWA: paged(2, 6),
            PoolName.DEEPSEEK_V4_C4: paged(2, 4),
            PoolName.DEEPSEEK_V4_C4_INDEXER: paged(1, 3),
            PoolName.DEEPSEEK_V4_C4_ROPE: paged(2, 2),
            PoolName.DEEPSEEK_V4_C4_STATE: checkpoint(2, 8),
            PoolName.DEEPSEEK_V4_C4_INDEXER_STATE: checkpoint(2, 16),
            PoolName.DEEPSEEK_V4_C128: paged(1, 5),
            PoolName.DEEPSEEK_V4_C128_ROPE: paged(1, 7),
        }
        for layout, expected in {
            "layer_first": [18, 18, 18, 16, 16, 12, 8, 8, 24, 24, 48, 48, 10, 14],
            "page_first": [54, 32, 12, 16, 48, 96, 10, 14],
            "page_first_direct": [54, 32, 12, 16, 48, 96, 10, 14],
        }.items():
            with self.subTest(layout=layout):
                lengths = _dsv4_host_mapping_lengths(infos, (4, 3, 2), 1, layout)
                self.assertEqual(lengths, expected)

    def test_zero_capacity_and_acl_skip_reservation(self):
        with patch.object(npu_host_memory, "get_host_memory_backend") as get_backend:
            with patch.dict(os.environ, SGLANG_HICACHE_HOST_MEM_BACKEND="memfabric"):
                npu_host_memory.ensure_memfabric_host_capacity(0)
            with patch.dict(os.environ, SGLANG_HICACHE_HOST_MEM_BACKEND="acl"):
                npu_host_memory.ensure_memfabric_host_capacity(48)
            get_backend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
