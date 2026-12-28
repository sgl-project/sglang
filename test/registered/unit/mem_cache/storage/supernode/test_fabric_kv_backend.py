"""CPU tests for the FABRIC KV backend with mocked CUDA calls."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv_cache_configurator import configurator as kcc
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.storage.supernode import fabric_kv_backend as fabric
from sglang.srt.mem_cache.unified_cache.linker_config import requires_fabric_backend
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
    "use_fabric_backend": True,
}

FABRIC_SUPERNODE_CFG = {"peers": {"w0": ["ep0"]}, "transport": "nvlink_fabric"}


class FabricBufferOwnerTests(CustomTestCase):
    def test_buffers_are_256_byte_aligned_views_of_one_allocation(self):
        # A CPU root stands in for the FABRIC mapping; 0xA5 marks bytes never zeroed.
        roots = []

        def as_tensor(allocation, **kwargs):
            roots.append(torch.full((allocation.nbytes,), 0xA5, dtype=torch.uint8))
            return roots[-1]

        with (
            patch.object(
                fabric, "_FabricAllocation", lambda nbytes, device_id: NS(nbytes=nbytes)
            ),
            patch.object(fabric.torch, "as_tensor", new=as_tensor),
        ):
            owner = fabric.FabricBufferOwner(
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
                fabric, "_FabricAllocation", lambda nbytes, device_id: NS(nbytes=nbytes)
            ),
            patch.object(fabric.torch, "as_tensor", new=as_tensor),
        ):
            owner = fabric.FabricBufferOwner(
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
    def test_linker_allocation_requirements(self):
        fallback = {
            "backend": "dynamic",
            "config": {"linker_extra_config": {"transport": "fabric"}},
        }
        disabled = {"enabled": False, "transport": "fabric"}
        cases = [
            (False, "supernode", FABRIC_SUPERNODE_CFG, False),
            (True, "mooncake", {"transport": "fabric"}, False),
            (True, "supernode", {"peers": {"w0": ["ep0"]}}, False),
            (True, "supernode", FABRIC_SUPERNODE_CFG, True),
            (True, "supernode", {"peer": disabled}, False),
            (True, "supernode", {"transport": "fabric", "peer": {}}, True),
            (
                True,
                "supernode",
                {"transport": "fabric", "peer": {"transport": "ipc"}},
                False,
            ),
            (True, "supernode", {"peer": disabled, "fallback_linker": fallback}, True),
            (
                True,
                "supernode",
                {"fallback_linkers": [{"backend": "mooncake"}, fallback]},
                True,
            ),
            (
                True,
                "dynamic",
                {"linker_extra_config": {"use_fabric_backend": True}},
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
                {"linker_extra_config": {"use_fabric_backend": "false"}},
                False,
            ),
            (
                True,
                "dynamic",
                {"linker_extra_config": {"prefetch_fanout": True}},
                False,
            ),
            (
                True,
                "supernode",
                {
                    "peer": {
                        "backend": "dynamic",
                        "config": {"use_fabric_backend": True},
                    }
                },
                True,
            ),
        ]
        for enabled, backend, cfg, expected in cases:
            with (
                self.subTest(enabled=enabled, backend=backend, cfg=cfg),
                get_context().override_server_args(
                    enable_unified_cache_external_linker=enabled,
                    unified_cache_external_linker_backend=backend,
                    unified_cache_external_linker_config=cfg,
                ),
            ):
                self.assertIs(requires_fabric_backend(get_memory()), expected)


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
        allocation = fabric._FabricAllocation(3 << 20, 2)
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
            fabric._FabricAllocation(8448, 0)
        self.assertEqual(
            [call[0] for call in self.calls], ["prop", "reserve", "map", "close"]
        )
        with self.assertRaisesRegex(ValueError, "nbytes > 0"):
            fabric._FabricAllocation(0, 0)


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

        patcher = patch.object(fabric, "FabricBufferOwner", RecordingOwner)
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

    def test_fabric_backend_is_refused_outside_the_dsa_pool(self):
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
                self.buffer_slices, total = fabric._plan_buffers(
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

        patcher = patch.object(fabric, "FabricBufferOwner", CpuCarvingOwner)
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
            "use_fabric_backend": True,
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
        self.assertIs(pool._fabric_owner, owner)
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
    def test_configurator_resolves_backing_once_for_both_builders(self):
        hf = NS(
            architectures=["GlmMoeDsaForCausalLM"],
            index_topk=2048,
            index_head_dim=128,
            get_text_config=lambda: hf,
        )
        model_config = NS(
            hf_config=hf,
            linear_attn_registry_result=None,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            head_dim=8,
            v_head_dim=8,
            get_num_kv_heads=lambda tp, dcp: 2,
        )
        for enabled in (False, True):
            with (
                self.subTest(enabled=enabled),
                get_context().override_server_args(
                    page_size=64,
                    enable_unified_cache_external_linker=enabled,
                    unified_cache_external_linker_backend="supernode",
                    unified_cache_external_linker_config=FABRIC_SUPERNODE_CFG,
                ) as args,
                patch.object(
                    kcc, "requires_fabric_backend", wraps=requires_fabric_backend
                ) as resolve,
                patch.object(
                    kcc.sizing_helpers, "calculate_mla_kv_cache_dim", return_value=576
                ),
                patch.object(MHATokenToKVPool, "__init__", return_value=None) as mha,
                patch.object(DSATokenToKVPool, "__init__", return_value=None) as dsa,
            ):
                kvc = kcc.KVCacheConfigurator(
                    device="cpu",
                    gpu_id=0,
                    attn_dp_size=1,
                    pp_size=1,
                    pp_group=None,
                    model=None,
                    model_config=model_config,
                    server_args=args,
                    kv_cache_dtype=torch.bfloat16,
                    model_dtype=torch.bfloat16,
                    page_size=64,
                    sliding_window_size=None,
                    spec_algorithm=kcc.SpeculativeAlgorithm.NONE,
                    is_draft_worker=False,
                    post_capture_kv_active=False,
                    spec_aux_config=None,
                    is_hybrid_swa=False,
                    is_hybrid_swa_compress=False,
                    use_mla_backend=True,
                    layer_info=NS(
                        start_layer=0,
                        end_layer=6,
                        num_effective_layers=6,
                        draft_owns_its_depth=False,
                    ),
                    forward_stream=None,
                    req_to_token_pool=None,
                    sampling_params_pool=None,
                    token_to_kv_pool_allocator=None,
                    memory_pool_config=None,
                )
                kvc._build_dsa_kv_pool(
                    max_total_num_tokens=64,
                    max_running_requests=2,
                )
                kvc._build_mha_kv_pool(max_total_num_tokens=64)
                resolve.assert_called_once()
                for constructor in (mha, dsa):
                    self.assertIs(
                        constructor.call_args.kwargs.get("use_fabric_backend"),
                        True if enabled else None,
                    )
                if enabled:

                    class CustomMHAPool(MHATokenToKVPool):
                        pass

                    with (
                        patch.object(kcc, "current_platform") as platform,
                        self.assertRaisesRegex(ValueError, "built-in MHATokenToKVPool"),
                    ):
                        platform.get_kv_pool_cls.return_value = CustomMHAPool
                        kvc._build_mha_kv_pool(max_total_num_tokens=64)

    def test_fabric_pool_launch_validation(self):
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
                fabric.validate_fabric_launch(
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

    def test_fabric_pool_whitelist_validation(self):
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
                "use_fabric_backend",
            )
        }
        with patch.object(fabric, "FabricBufferOwner", CpuOwner):
            dsa = DSATokenToKVPool(**DSA_POOL)
            mha = MHATokenToKVPool(**(mha_kwargs | {"use_fabric_backend": True}))
        fabric.validate_fabric_pool(dsa)
        fabric.validate_fabric_pool(mha)

        non_fabric_mha = MHATokenToKVPool(**mha_kwargs)
        mla = MLATokenToKVPool(**mla_kwargs)
        sub_mha = type("SubMHAPool", (MHATokenToKVPool,), {})(**mha_kwargs)
        sub_mha.use_fabric_backend = True
        for pool in (non_fabric_mha, mla, sub_mha, NS(use_fabric_backend=True)):
            with self.assertRaisesRegex(
                ValueError, "built-in DSA and plain NHD MHA pools"
            ):
                fabric.validate_fabric_pool(pool)


if __name__ == "__main__":
    unittest.main()
