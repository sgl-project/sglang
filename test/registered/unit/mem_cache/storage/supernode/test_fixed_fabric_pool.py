"""CPU contracts for fixed FABRIC KV pools; these do not prove CUDA/RDMA."""

import json
import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.storage.supernode import fixed_fabric_pool as ffp
from sglang.srt.runtime_context import get_context, get_memory
from sglang.srt.utils import cuda_vmm_utils
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

DSA_POOL = {
    "size": 64,
    "page_size": 64,
    "kv_lora_rank": 512,
    "dtype": torch.float8_e4m3fn,
    "qk_rope_head_dim": 64,
    "layer_num": 6,
    "device": "cpu",
    "index_head_dim": 128,
    "enable_memory_saver": False,
    "kv_cache_dim": 576,
    "index_buf_size": 64,
    "fixed_fabric_pool": True,
}

FABRIC_SUPERNODE_CFG = json.dumps({"peers": {"w0": ["ep0"]}, "transport": "fabric"})


class FixedBufferOwnerTests(CustomTestCase):
    def test_buffers_are_256_byte_aligned_views_of_one_allocation(self):
        # A CPU root stands in for the FABRIC mapping; 0xA5 marks bytes never zeroed.
        roots = []

        def as_tensor(allocation, **kwargs):
            roots.append(torch.full((allocation.nbytes,), 0xA5, dtype=torch.uint8))
            return roots[-1]

        with (
            patch.object(
                ffp, "_FabricAllocation", lambda nbytes, device_id: NS(nbytes=nbytes)
            ),
            patch.object(ffp.torch, "as_tensor", new=as_tensor),
        ):
            owner = ffp.FixedFabricBufferOwner(
                device="cuda:0", dtype=torch.float32, shapes=[(3,), (257,), (2,)]
            )
        (root,) = roots
        self.assertEqual(owner.allocation.nbytes, 1544)
        self.assertEqual(owner.buffer_slices, [(0, 12), (256, 1028), (1536, 8)])
        for tensor, (offset, _), shape in zip(
            owner.tensors, owner.buffer_slices, [(3,), (257,), (2,)], strict=True
        ):
            self.assertEqual((tensor.shape, tensor.dtype), (shape, torch.float32))
            self.assertEqual(tensor.data_ptr(), root.data_ptr() + offset)
            self.assertTrue(torch.all(tensor == 0))
        self.assertTrue(torch.all(root[12:256] == 0xA5))
        self.assertTrue(torch.all(root[1284:1536] == 0xA5))

    def test_zero_row_placeholders_do_not_advance_the_allocation(self):
        roots = []

        def as_tensor(allocation, **kwargs):
            roots.append(torch.full((allocation.nbytes,), 0xA5, dtype=torch.uint8))
            return roots[-1]

        shapes = [(0, 8448), (2, 8448), (0, 8448), (3,), (0, 8448)]
        with (
            patch.object(
                ffp, "_FabricAllocation", lambda nbytes, device_id: NS(nbytes=nbytes)
            ),
            patch.object(ffp.torch, "as_tensor", new=as_tensor),
        ):
            owner = ffp.FixedFabricBufferOwner(
                device="cuda:0", dtype=torch.uint8, shapes=shapes
            )
        nbytes = 2 * 8448
        aligned = (nbytes + 255) // 256 * 256
        self.assertEqual(owner.allocation.nbytes, aligned + 3)
        self.assertEqual(
            owner.buffer_slices,
            [(0, 0), (0, nbytes), (nbytes, 0), (aligned, 3), (aligned + 3, 0)],
        )
        for tensor, shape in zip(owner.tensors, shapes, strict=True):
            self.assertEqual(tuple(tensor.shape), shape)
            if tensor.numel():
                self.assertTrue(torch.all(tensor == 0))


class FabricConfigDetectionTests(CustomTestCase):
    def test_needs_fixed_fabric_pool_detects_fabric_sharing_configs(self):
        cases = [
            (
                False,
                "supernode",
                {"peers": {"w0": ["ep0"]}, "transport": "fabric"},
                False,
            ),
            (True, "mooncake", {"transport": "fabric"}, False),
            (True, "supernode", {"peers": {"w0": ["ep0"]}}, False),
            (True, "supernode", {"peers": {"w0": ["ep0"]}, "transport": "ipc"}, False),
            (
                True,
                "supernode",
                {"peers": {"w0": ["ep0"]}, "transport": "fabric"},
                True,
            ),
            (
                True,
                "supernode",
                {"peer": {"transport": "nvlink_fabric"}},
                True,
            ),
            (
                True,
                "supernode",
                {"peer": {"transport": {"backend": "fabric"}}},
                True,
            ),
            (
                True,
                "supernode",
                {"peer": {"enabled": False, "transport": "fabric"}},
                False,
            ),
            (
                True,
                "supernode",
                {
                    "peer": {"enabled": False},
                    "fallback_linker": {
                        "backend": "dynamic",
                        "config": {"linker_extra_config": {"transport": "fabric"}},
                    },
                },
                True,
            ),
            (
                True,
                "dynamic",
                {"linker_extra_config": {"transport": "nvlink_fabric"}},
                True,
            ),
            (
                True,
                "dynamic",
                {"linker_extra_config": {"fixed_fabric_pool": True}},
                True,
            ),
            (
                True,
                "dynamic",
                {"linker_extra_config": {"fixed_fabric_pool": "false"}},
                False,
            ),
            (
                True,
                "supernode",
                {
                    "peer": {
                        "backend": "dynamic",
                        "config": {"fixed_fabric_pool": True},
                    }
                },
                True,
            ),
            (
                True,
                "dynamic",
                {"linker_extra_config": {"prefetch_fanout": True}},
                False,
            ),
        ]
        for enabled, backend, cfg, expected in cases:
            with (
                self.subTest(enabled=enabled, backend=backend, cfg=cfg),
                get_context().override_server_args(
                    enable_unified_cache_external_linker=enabled,
                    unified_cache_external_linker_backend=backend,
                    unified_cache_external_linker_config=json.dumps(cfg),
                ),
            ):
                self.assertIs(ffp.needs_fixed_fabric_pool(get_memory()), expected)


class FabricAllocationTests(CustomTestCase):
    """_FabricAllocation against a recording CUDA driver/VMM boundary."""

    def setUp(self):
        self.calls = calls = []

        class Reservation:
            def __init__(self, size, prop, device, alignment):
                calls.append(("reserve", size, device, alignment))
                self.base = 4 << 20

            def map(self, offset, size, retain_handle):
                calls.append(("map", offset, size, retain_handle))
                return 123

            def close(self):
                calls.append(("close",))

        def prop(device_id, **kwargs):
            calls.append(("prop", device_id, kwargs))
            return kwargs

        self.driver = NS(
            CUmemAllocationHandleType=NS(CU_MEM_HANDLE_TYPE_FABRIC=8),
            cuMemExportToShareableHandle=lambda *args: (0, b"fabric"),
        )
        for patcher in (
            patch.multiple(
                cuda_vmm_utils,
                _get_cuda_driver=lambda: self.driver,
                make_device_allocation_prop=prop,
                get_allocation_granularity=lambda prop: 2 << 20,
                VmmReservation=Reservation,
                check_drv=lambda result, label: result[1],
            ),
            patch.object(torch.cuda, "device", new=lambda device: nullcontext()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_fabric_and_rdma_without_fallback(self):
        allocation = ffp._FabricAllocation(3 << 20, 2)
        self.assertEqual(
            self.calls,
            [
                ("prop", 2, {"handle_types": 8, "gpu_direct_rdma": True}),
                ("reserve", 4 << 20, 2, 2 << 20),
                ("map", 0, 4 << 20, True),
            ],
        )
        self.assertEqual(allocation.__cuda_array_interface__["shape"], (3 << 20,))

        def unsupported(*args):
            raise RuntimeError("FABRIC unavailable")

        self.calls.clear()
        self.driver.cuMemExportToShareableHandle = unsupported
        with self.assertRaisesRegex(RuntimeError, "FABRIC unavailable"):
            ffp._FabricAllocation(8448, 0)
        self.assertEqual(
            [call[0] for call in self.calls], ["prop", "reserve", "map", "close"]
        )
        with self.assertRaisesRegex(ValueError, "nbytes > 0"):
            ffp._FabricAllocation(0, 0)


class DsaPoolStartupTests(CustomTestCase):
    """The real DSA pool constructor with only the FABRIC owner replaced."""

    def setUp(self):
        self.owners = owners = []

        class RecordingOwner:
            def __init__(self, device, dtype, shapes):
                self.shapes = list(shapes)
                self.dtype = dtype
                self.tensors = [torch.empty(shape, dtype=dtype) for shape in shapes]
                owners.append(self)

        patcher = patch.object(ffp, "FixedFabricBufferOwner", RecordingOwner)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_kv_and_index_buffers_come_from_fixed_owners(self):
        pool = DSATokenToKVPool(**DSA_POOL)
        kv, index = self.owners
        self.assertEqual((kv.shapes, kv.dtype), ([(128, 1, 576)] * 6, torch.uint8))
        self.assertEqual((index.shapes, index.dtype), ([(2, 8448)] * 6, torch.uint8))
        self.assertTrue(
            all(a is b for a, b in zip(pool.kv_buffer, kv.tensors, strict=True))
        )
        self.assertTrue(
            all(
                a is b
                for a, b in zip(pool.index_key_cache.buffer, index.tensors, strict=True)
            )
        )
        self.assertEqual(
            pool.data_ptrs.view(torch.int64).tolist(),
            [t.data_ptr() for t in kv.tensors],
        )

    def test_compact_skip_topk_index_buffers_use_zero_row_placeholders(self):
        skip = [False, True, False, True, False, True]
        pool = DSATokenToKVPool(**(DSA_POOL | {"skip_topk_layers": skip}))
        kv, index = self.owners
        self.assertEqual(kv.shapes, [(128, 1, 576)] * 6)
        self.assertEqual(
            index.shapes,
            [(0, 8448) if skip[i] else (2, 8448) for i in range(6)],
        )
        self.assertEqual(
            [tuple(buf.shape) for buf in pool.index_key_cache.buffer],
            index.shapes,
        )

    def test_unsupported_layouts_fail_before_allocating(self):
        for change in (
            {"use_fp4_indexer": True},
            {"index_kpool_compress": True},
            {"dcp_replicated": True},
            {"skip_topk_layers": [True] * 5},
            {"skip_topk_layers": [True] * 6},
        ):
            with self.subTest(**change), self.assertRaises(ValueError):
                DSATokenToKVPool(**(DSA_POOL | change))
        self.assertEqual(self.owners, [])

    def test_fixed_backing_is_refused_outside_the_dsa_pool(self):
        dsa_only = ("index_head_dim", "index_buf_size", "kv_cache_dim")
        mla = {k: v for k, v in DSA_POOL.items() if k not in dsa_only}
        for build in (
            lambda: MLATokenToKVPool(**mla),
            lambda: type("SubPool", (DSATokenToKVPool,), {})(**DSA_POOL),
        ):
            with self.assertRaisesRegex(ValueError, "built-in DSA"):
                build()
        self.assertEqual(self.owners, [])


class MhaPoolStartupTests(CustomTestCase):
    """The plain MHA constructor with a CPU carving stand-in for FABRIC memory."""

    def setUp(self):
        self.owners = owners = []

        class CpuCarvingOwner:
            def __init__(self, device, dtype, shapes):
                self.device = device
                self.dtype = dtype
                self.shapes = list(shapes)
                self.buffer_slices, total = ffp._plan_buffers(
                    self.shapes, dtype.itemsize
                )
                root = torch.empty(total, dtype=torch.uint8)
                self.tensors = [
                    root.narrow(0, offset, nbytes).view(dtype).reshape(shape)
                    for shape, (offset, nbytes) in zip(
                        self.shapes, self.buffer_slices, strict=True
                    )
                ]
                owners.append(self)

        patcher = patch.object(ffp, "FixedFabricBufferOwner", CpuCarvingOwner)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _pool_kwargs(**changes):
        kwargs = {
            "size": 61,
            "page_size": 16,
            "dtype": torch.bfloat16,
            "head_num": 2,
            "head_dim": 8,
            "layer_num": 2,
            "device": "cpu",
            "enable_memory_saver": False,
            "enable_alt_stream": False,
            "fixed_fabric_pool": True,
        }
        return kwargs | changes

    def _assert_non_overlapping(self, tensors):
        intervals = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in tensors)
        for (_, end), (next_start, _) in zip(intervals, intervals[1:]):
            self.assertLessEqual(end, next_start)

    def test_fused_and_unfused_kv_buffers_come_from_owner(self):
        pool = MHATokenToKVPool(**self._pool_kwargs())
        (owner,) = self.owners
        rows = 61 + 16
        padded = 80
        self.assertEqual(owner.shapes, [(2, padded, 2, 8)] * 2)
        self.assertIs(pool._fixed_fabric_owner, owner)
        self.assertTrue(
            all(a is b for a, b in zip(pool._kv_fused, owner.tensors, strict=True))
        )
        for layer in range(2):
            self.assertEqual(tuple(pool.k_buffer[layer].shape), (rows, 2, 8))
            self.assertEqual(tuple(pool.v_buffer[layer].shape), (rows, 2, 8))
        self._assert_non_overlapping([*pool.k_buffer, *pool.v_buffer])

        self.owners.clear()
        asym = MHATokenToKVPool(**self._pool_kwargs(v_head_dim=4))
        (owner,) = self.owners
        self.assertEqual(owner.shapes, [(rows, 2, 8)] * 2 + [(rows, 2, 4)] * 2)
        self.assertTrue(
            all(a is b for a, b in zip(asym.k_buffer, owner.tensors[:2], strict=True))
        )
        self.assertTrue(
            all(a is b for a, b in zip(asym.v_buffer, owner.tensors[2:], strict=True))
        )
        self._assert_non_overlapping([*asym.k_buffer, *asym.v_buffer])

    def test_incompatible_pool_modes_fail_before_allocating(self):
        subclass = type("SubMHAPool", (MHATokenToKVPool,), {})
        cases = [
            (
                "post-capture",
                self._pool_kwargs(post_capture_active=True),
                "post-capture",
            ),
            (
                "memory-saver",
                self._pool_kwargs(enable_memory_saver=True),
                "memory saver",
            ),
            (
                "quantized",
                self._pool_kwargs(quant_method=object()),
                "quantized KV cache",
            ),
            (
                "hnd",
                self._pool_kwargs(size=64, kv_cache_layout="hnd"),
                "hnd layout",
            ),
            ("subclass", self._pool_kwargs(), "MHATokenToKVPool"),
        ]
        for name, kwargs, message in cases:
            memory_saver_patch = (
                patch.object(TorchMemorySaverAdapter, "create", return_value=NS())
                if name == "memory-saver"
                else nullcontext()
            )
            with (
                memory_saver_patch,
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, message),
            ):
                cls = subclass if name == "subclass" else MHATokenToKVPool
                cls(**kwargs)
        self.assertEqual(self.owners, [])


class ConfiguratorTests(CustomTestCase):
    def test_dsa_and_mha_builders_enable_fabric_only_when_linker_uses_fabric(self):
        class Pool:
            def __init__(self, size, **kwargs):
                self.kwargs = kwargs

        dsa_kvc = NS(
            kv_shard_rank=None,
            kv_shard_spec=None,
            kv_shard_group=None,
            is_draft_worker=False,
            post_capture_kv_active=False,
            loc_space_scale=1,
            pool_page_size=64,
            kv_cache_dtype=torch.float8_e4m3fn,
            device="cuda:0",
            model_config=NS(
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                hf_config=NS(architectures=["GlmMoeDsaForCausalLM"]),
            ),
            layer_info=NS(start_layer=0, end_layer=6, num_effective_layers=6),
        )
        mha_kvc = NS(
            kv_cache_dtype_str="auto",
            post_capture_kv_active=False,
            kv_shard_rank=None,
            kv_shard_spec=None,
            kv_shard_group=None,
            is_draft_worker=False,
            pool_page_size=16,
            kv_cache_dtype=torch.bfloat16,
            device="cpu",
            model_config=NS(
                head_dim=8,
                v_head_dim=8,
                get_num_kv_heads=lambda tp, dcp: 2,
            ),
            layer_info=NS(start_layer=0, end_layer=2, num_effective_layers=2),
        )

        def build_dsa(fabric):
            with (
                get_context().override_server_args(
                    page_size=64,
                    enable_hisparse=False,
                    enable_memory_saver=False,
                    enable_fp4_indexer=False,
                    disaggregation_mode="null",
                    enable_unified_cache_external_linker=fabric,
                    unified_cache_external_linker_backend="supernode",
                    unified_cache_external_linker_config=FABRIC_SUPERNODE_CFG,
                ),
                patch(
                    "sglang.srt.layers.cp.utils.get_glm_dsa_cp_layer_shard_info",
                    return_value=(None, 1),
                ),
                patch.multiple(
                    kcc,
                    _should_elide_dsa_index_k=lambda **kw: False,
                    calculate_mla_kv_cache_dim=lambda **kw: 576,
                    get_dsa_index_head_dim=lambda config: 128,
                    max_speculative_num_draft_tokens=lambda: 0,
                ),
            ):
                return kcc.KVCacheConfigurator._build_dsa_kv_pool(
                    dsa_kvc,
                    max_total_num_tokens=64,
                    max_running_requests=2,
                    dsa_pool_class=Pool,
                ).kwargs

        def build_mha(fabric, mha_pool_class=None):
            def recording_init(self, size, **kwargs):
                self.kwargs = kwargs

            with (
                get_context().override_server_args(
                    page_size=16,
                    prefill_only_disable_kv_cache=False,
                    enable_memory_saver=False,
                    speculative_algorithm=None,
                    enable_unified_cache_external_linker=fabric,
                    unified_cache_external_linker_backend="supernode",
                    unified_cache_external_linker_config=FABRIC_SUPERNODE_CFG,
                ),
                patch.object(kcc.MHATokenToKVPool, "__init__", recording_init),
            ):
                return kcc.KVCacheConfigurator._build_mha_kv_pool(
                    mha_kvc,
                    max_total_num_tokens=61,
                    mha_pool_class=mha_pool_class or kcc.MHATokenToKVPool,
                    quant_method=None,
                ).kwargs

        self.assertNotIn("fixed_fabric_pool", build_dsa(False))
        self.assertIs(build_dsa(True)["fixed_fabric_pool"], True)
        self.assertNotIn("fixed_fabric_pool", build_mha(False))
        self.assertIs(build_mha(True)["fixed_fabric_pool"], True)
        with self.assertRaisesRegex(ValueError, "built-in MHATokenToKVPool"):
            build_mha(True, mha_pool_class=type("OtherPool", (), {}))

    def test_fixed_pool_launch_validation(self):
        def validate(
            speculative_enabled=False,
            kv_sharded=False,
            post_capture=False,
            server_overrides=None,
            use_hnd=False,
        ):
            with (
                get_context().override_server_args(**(server_overrides or {})),
                envs.SGLANG_USE_HND_KVCACHE.override(use_hnd),
            ):
                ffp.validate_fixed_fabric_launch(
                    speculative_enabled=speculative_enabled,
                    kv_sharded=kv_sharded,
                    post_capture_active=post_capture,
                )

        validate()

        for name, kwargs in (
            ("speculative decoding", {"speculative_enabled": True}),
            ("context parallelism", {"server_overrides": {"attn_cp_size": 2}}),
            ("pipeline parallelism", {"server_overrides": {"pp_size": 2}}),
            ("KV cache sharding", {"kv_sharded": True}),
            ("the HND KV layout", {"use_hnd": True}),
            ("memory saver", {"server_overrides": {"enable_memory_saver": True}}),
            ("post-capture KV sizing", {"post_capture": True}),
            (
                "CUDA graph persistence",
                {"server_overrides": {"cuda_graph_persistence": "load"}},
            ),
        ):
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, name):
                validate(**kwargs)

    def test_fixed_pool_whitelist_validation(self):
        class CpuOwner:
            def __init__(self, device, dtype, shapes):
                self.tensors = [torch.empty(shape, dtype=dtype) for shape in shapes]

        mha_kwargs = {
            "size": 16,
            "page_size": 16,
            "dtype": torch.bfloat16,
            "head_num": 1,
            "head_dim": 8,
            "layer_num": 1,
            "device": "cpu",
            "enable_memory_saver": False,
            "enable_alt_stream": False,
        }
        mla_kwargs = {
            k: v
            for k, v in DSA_POOL.items()
            if k
            not in (
                "index_head_dim",
                "index_buf_size",
                "kv_cache_dim",
                "fixed_fabric_pool",
            )
        }
        with patch.object(ffp, "FixedFabricBufferOwner", CpuOwner):
            dsa = DSATokenToKVPool(**DSA_POOL)
            mha = MHATokenToKVPool(**(mha_kwargs | {"fixed_fabric_pool": True}))
        ffp.validate_fixed_fabric_pool(dsa)
        ffp.validate_fixed_fabric_pool(mha)

        non_fabric_mha = MHATokenToKVPool(**mha_kwargs)
        mla = MLATokenToKVPool(**mla_kwargs)
        sub_mha = type("SubMHAPool", (MHATokenToKVPool,), {})(**mha_kwargs)
        sub_mha.fixed_fabric_pool = True
        for pool in (non_fabric_mha, mla, sub_mha, NS(fixed_fabric_pool=True)):
            with self.assertRaisesRegex(
                ValueError, "built-in DSA and plain NHD MHA pools"
            ):
                ffp.validate_fixed_fabric_pool(pool)


if __name__ == "__main__":
    unittest.main()
